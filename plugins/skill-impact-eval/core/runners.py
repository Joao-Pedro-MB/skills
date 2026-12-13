"""Control-arm execution runners for Claude Code, OpenCode, Hermes, and deterministic mock tests."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from .transcripts import prepare_claude_fork_session, prepare_hermes_fork_session


def _build_control_env(
    pair_id: str,
    sandbox_cwd: str,
    blocked_skills: list[str],
    ablation_scope: str,
    block_external: bool,
    data_dir: str,
) -> dict[str, str]:
    env = dict(os.environ)
    env["SKILL_EVAL_ARM"] = "control"
    env["SKILL_EVAL_PAIR_ID"] = pair_id
    env["SKILL_EVAL_SANDBOX_DIR"] = sandbox_cwd
    env["SKILL_EVAL_BLOCKED_SKILLS"] = ",".join(blocked_skills)
    env["SKILL_EVAL_ABLATION_SCOPE"] = ablation_scope
    env["SKILL_EVAL_BLOCK_EXTERNAL"] = "1" if block_external else "0"
    env["SKILL_EVAL_DATA_DIR"] = data_dir
    return env


def _parse_claude_json_output(raw_stdout: str) -> dict[str, Any]:
    text = (raw_stdout or "").strip()
    if not text:
        return {"assistant_response": "", "tokens": {}, "cost_usd": 0.0, "tool_calls": []}
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return {"assistant_response": text, "tokens": {}, "cost_usd": 0.0, "tool_calls": []}
    usage = obj.get("usage") or {}
    return {
        "assistant_response": str(obj.get("result") or obj.get("text") or ""),
        "tokens": {
            "input": int(usage.get("input_tokens") or 0),
            "output": int(usage.get("output_tokens") or 0),
            "cache_read": int(usage.get("cache_read_input_tokens") or 0),
            "cache_write": int(usage.get("cache_creation_input_tokens") or 0),
        },
        "cost_usd": float(obj.get("total_cost_usd") or obj.get("cost_usd") or 0.0),
        "tool_calls": list(obj.get("tool_calls") or []),
        "raw": obj,
    }


def _parse_opencode_json_output(raw_stdout: str) -> dict[str, Any]:
    texts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    tokens = {"input": 0, "output": 0, "cache_read": 0, "reasoning": 0}
    cost_usd = 0.0
    for line in (raw_stdout or "").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            texts.append(line)
            continue
        if isinstance(obj, dict):
            if isinstance(obj.get("text"), str):
                texts.append(obj["text"])
            elif isinstance(obj.get("content"), str):
                texts.append(obj["content"])
            if obj.get("type") == "tool" and obj.get("name"):
                tool_calls.append({"name": obj["name"], "input": obj.get("input") or {}, "status": "completed"})
            if isinstance(obj.get("tokens"), dict):
                for k in tokens:
                    tokens[k] += int(obj["tokens"].get(k) or 0)
            if isinstance(obj.get("cost"), (int, float)):
                cost_usd += float(obj["cost"])
    return {
        "assistant_response": "\n".join(texts).strip(),
        "tokens": tokens,
        "cost_usd": cost_usd,
        "tool_calls": tool_calls,
    }


def run_control_arm(
    pair: dict[str, Any],
    sandbox_cwd: str,
    plugin_root: Path,
    data_dir: Path,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Execute the counterfactual control arm inside sandbox_cwd for the pair's harness."""
    harness = str(pair.get("harness") or "claude")
    pair_id = str(pair["pair_id"])
    blocked_skills = list(pair.get("skills_invoked") or [])
    ablation_scope = str(pair.get("ablation_scope") or cfg.get("ablation_scope", "target_skills"))
    block_external = bool(cfg.get("block_external_side_effects", True))
    timeout_sec = int(cfg.get("control_timeout_seconds", 300))
    canonical_prompt = str(pair.get("canonical_prompt") or pair.get("raw_prompt") or "")
    model = pair.get("model")

    env = _build_control_env(
        pair_id=pair_id,
        sandbox_cwd=sandbox_cwd,
        blocked_skills=blocked_skills,
        ablation_scope=ablation_scope,
        block_external=block_external,
        data_dir=str(data_dir),
    )

    started = time.monotonic()

    # Deterministic mock runner hook for offline/CI integration testing
    mock_cmd = os.environ.get("SKILL_EVAL_MOCK_RUNNER_CMD") or cfg.get("mock_runner_cmd")
    if mock_cmd:
        cmd_list = shlex.split(str(mock_cmd))
        proc = subprocess.run(
            cmd_list,
            input=json.dumps({
                "pair_id": pair_id,
                "harness": harness,
                "sandbox_cwd": sandbox_cwd,
                "canonical_prompt": canonical_prompt,
                "blocked_skills": blocked_skills,
                "ablation_scope": ablation_scope,
                "model": model,
            }),
            cwd=sandbox_cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        duration_ms = int((time.monotonic() - started) * 1000)
        parsed = {}
        try:
            parsed = json.loads(proc.stdout or "{}")
        except json.JSONDecodeError:
            parsed = {"assistant_response": (proc.stdout or "").strip()}
        return {
            "status": "completed" if proc.returncode == 0 else "failed",
            "exit_code": proc.returncode,
            "duration_ms": duration_ms,
            "assistant_response": str(parsed.get("assistant_response") or ""),
            "tool_calls": list(parsed.get("tool_calls") or []),
            "tokens": dict(parsed.get("tokens") or {}),
            "cost_usd": float(parsed.get("cost_usd") or 0.0),
            "stderr_tail": (proc.stderr or "")[-1000:],
            "runner": "mock",
        }

    if harness == "claude":
        claude_bin = shutil.which("claude")
        if not claude_bin:
            return {"status": "failed", "exit_code": 127, "duration_ms": 0, "stderr_tail": "claude CLI not found on PATH"}
        fork_info = prepare_claude_fork_session(
            transcript_path=pair.get("transcript_path") or "",
            pre_turn_line_count=int(pair.get("pre_turn_line_count") or 0),
            sandbox_cwd=sandbox_cwd,
            trigger_prompt=str(pair.get("raw_prompt") or ""),
        )
        cmd = [
            claude_bin,
            "-p",
            "--output-format",
            "json",
            "--system-prompt-snapshot",
            "off",
            "--disable-slash-commands",
            "--disallowedTools",
            "Skill",
            "--plugin-dir",
            str(plugin_root),
            "--permission-mode",
            "acceptEdits",
            "--permission-prompts",
            "none",
        ]
        if fork_info["resume"]:
            cmd.extend(["--resume", fork_info["fork_session_id"]])
        else:
            cmd.extend(["--session-id", fork_info["fork_session_id"]])
        if model:
            cmd.extend(["--model", str(model)])
        cmd.append(canonical_prompt)

        proc = subprocess.run(
            cmd,
            cwd=sandbox_cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        parsed = _parse_claude_json_output(proc.stdout)
        return {
            "status": "completed" if proc.returncode == 0 else "failed",
            "exit_code": proc.returncode,
            "duration_ms": int((time.monotonic() - started) * 1000),
            "assistant_response": parsed["assistant_response"],
            "tool_calls": parsed["tool_calls"],
            "tokens": parsed["tokens"],
            "cost_usd": parsed["cost_usd"],
            "fork_session_id": fork_info["fork_session_id"],
            "stderr_tail": (proc.stderr or "")[-1000:],
            "runner": "claude-cli",
        }

    if harness == "hermes":
        hermes_bin = shutil.which("hermes")
        if not hermes_bin:
            return {"status": "failed", "exit_code": 127, "duration_ms": 0, "stderr_tail": "hermes CLI not found on PATH"}
        hermes_home = Path(os.environ.get("HERMES_HOME") or (Path.home() / ".hermes"))
        fork_info = prepare_hermes_fork_session(
            hermes_home=hermes_home,
            parent_session_id=str(pair.get("session_id") or ""),
            pre_turn_messages=list(pair.get("pre_turn_messages") or []),
            sandbox_cwd=sandbox_cwd,
            model=model,
        )
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".txt", delete=False) as tf:
            tf.write(canonical_prompt)
            prompt_file = tf.name
        try:
            cmd = [
                hermes_bin,
                "chat",
                "-Q",
                "--oneshot",
                "--source",
                "tool",
                "--in",
                sandbox_cwd,
                "--query-file",
                prompt_file,
            ]
            if fork_info["resume"]:
                cmd.extend(["--resume", fork_info["fork_session_id"]])
            if model:
                cmd.extend(["-m", str(model)])
            proc = subprocess.run(
                cmd,
                cwd=sandbox_cwd,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=timeout_sec,
                check=False,
            )
        finally:
            try:
                os.unlink(prompt_file)
            except OSError:
                pass
        return {
            "status": "completed" if proc.returncode == 0 else "failed",
            "exit_code": proc.returncode,
            "duration_ms": int((time.monotonic() - started) * 1000),
            "assistant_response": (proc.stdout or "").strip(),
            "tool_calls": [],
            "tokens": {},
            "cost_usd": 0.0,
            "fork_session_id": fork_info["fork_session_id"],
            "stderr_tail": (proc.stderr or "")[-1000:],
            "runner": "hermes-cli",
        }

    if harness == "opencode":
        opencode_bin = shutil.which("opencode")
        if not opencode_bin:
            return {"status": "failed", "exit_code": 127, "duration_ms": 0, "stderr_tail": "opencode CLI not found on PATH"}
        cmd = [
            opencode_bin,
            "run",
            "--standalone",
            "--format",
            "json",
            "--title",
            f"[skill-eval control] {pair_id}",
        ]
        if model:
            cmd.extend(["--model", str(model)])
        cmd.append(canonical_prompt)
        proc = subprocess.run(
            cmd,
            cwd=sandbox_cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        parsed = _parse_opencode_json_output(proc.stdout)
        return {
            "status": "completed" if proc.returncode == 0 else "failed",
            "exit_code": proc.returncode,
            "duration_ms": int((time.monotonic() - started) * 1000),
            "assistant_response": parsed["assistant_response"],
            "tool_calls": parsed["tool_calls"],
            "tokens": parsed["tokens"],
            "cost_usd": parsed["cost_usd"],
            "stderr_tail": (proc.stderr or "")[-1000:],
            "runner": "opencode-cli",
        }

    return {
        "status": "failed",
        "exit_code": 2,
        "duration_ms": int((time.monotonic() - started) * 1000),
        "stderr_tail": f"Unsupported harness: {harness}",
    }


def spawn_background_worker(skill_eval_cli: Path, pair_id: str, data_dir: Path) -> int:
    """Spawn detached background worker to execute a queued control fork without blocking the user."""
    cmd = [
        sys.executable,
        str(skill_eval_cli),
        "--data-dir",
        str(data_dir),
        "_run-pair",
        pair_id,
    ]
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
        close_fds=True,
    )
    return int(proc.pid)
