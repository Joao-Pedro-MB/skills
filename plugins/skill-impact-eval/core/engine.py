"""Lifecycle orchestrator connecting harness hooks, workspace isolation, control forks, and pair storage."""

from __future__ import annotations

import json
import os
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

from .config import get_data_dir, load_config, record_fork_in_ledger, should_sample_turn
from .firewall import (
    collect_skill_fingerprints,
    control_env_policy,
    has_external_side_effect,
    scan_control_contamination,
)
from .runners import run_control_arm, spawn_background_worker
from .transcripts import (
    canonicalize_prompt,
    classify_next_turn_user_signal,
    count_jsonl_lines,
    extract_claude_prior_skills,
    extract_claude_turn_metrics,
    extract_hermes_prior_skills,
    extract_opencode_prior_skills,
)
from .workspace import (
    capture_post_turn_diff,
    capture_pre_turn_snapshot,
    cleanup_control_sandbox,
    materialize_control_sandbox,
    run_verifiers,
)


def _plugin_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _safe_id(raw: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in str(raw))[:96] or "unknown"


def _staging_dir(data_dir: Path, harness: str, session_id: str) -> Path:
    d = data_dir / "staging" / _safe_id(harness) / _safe_id(session_id)
    d.mkdir(parents=True, exist_ok=True)
    return d


def _pairs_dir(data_dir: Path) -> Path:
    d = data_dir / "pairs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _pair_file(data_dir: Path, pair_id: str) -> Path:
    return _pairs_dir(data_dir) / _safe_id(pair_id) / "pair.json"


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _normalize_skill(name: str) -> str:
    s = (name or "").strip()
    if ":" in s:
        s = s.split(":")[-1]
    if "/" in s:
        s = s.split("/")[-1]
    return s.lower()


def _attach_next_turn_user_signal(data_dir: Path, harness: str, session_id: str, next_prompt: str) -> None:
    """Update previous sampled pair in this session with passive turn-(k+1) user feedback."""
    last_ref = _staging_dir(data_dir, harness, session_id) / "last_pair.json"
    ref = _read_json(last_ref)
    if not ref or not ref.get("pair_id"):
        return
    pfile = _pair_file(data_dir, str(ref["pair_id"]))
    pair = _read_json(pfile)
    if not pair or pair.get("next_turn_user_signal") is not None:
        return
    pair["next_turn_user_signal"] = classify_next_turn_user_signal(next_prompt)
    _write_json(pfile, pair)
    try:
        last_ref.unlink()
    except OSError:
        pass


def turn_start(
    *,
    harness: str,
    session_id: str,
    cwd: str,
    prompt: str,
    transcript_path: str | None = None,
    pre_turn_messages: list[dict[str, Any]] | None = None,
    trigger_message_id: str | None = None,
    explicit_skills: list[str] | None = None,
    model: str | None = None,
    data_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Begin turn k: record passive turn-(k-1) user signal, snapshot workspace, and mark H_{k-1}."""
    if control_env_policy() is not None:
        return {"ok": True, "ignored": "control_arm"}

    root = get_data_dir(data_dir)
    cfg = load_config(cwd=cwd, data_dir=root)
    if not cfg.get("enabled", True):
        return {"ok": True, "ignored": "disabled"}

    _attach_next_turn_user_signal(root, harness, session_id, prompt)

    stage = _staging_dir(root, harness, session_id)
    snap_dir = stage / "pre_turn_snapshot"
    if snap_dir.exists():
        shutil.rmtree(snap_dir, ignore_errors=True)
    snap_meta = capture_pre_turn_snapshot(cwd, snap_dir)

    prompt_info = canonicalize_prompt(prompt)
    skills_invoked: list[dict[str, Any]] = []
    if prompt_info["explicit_skill"]:
        skills_invoked.append({
            "skill": prompt_info["explicit_skill"],
            "invocation_mode": "explicit_slash",
            "timestamp": time.time(),
        })
    for sk in explicit_skills or []:
        norm = _normalize_skill(sk)
        if norm and not any(x["skill"] == norm for x in skills_invoked):
            skills_invoked.append({
                "skill": norm,
                "invocation_mode": "explicit_prompt",
                "timestamp": time.time(),
            })

    pre_turn_line_count = 0
    prior_skills: list[str] = []
    if harness == "claude" and transcript_path:
        pre_turn_line_count = count_jsonl_lines(transcript_path)
        prior_skills = extract_claude_prior_skills(transcript_path, before_line=pre_turn_line_count)
    elif harness == "hermes" and pre_turn_messages is not None:
        prior_skills = extract_hermes_prior_skills(pre_turn_messages)
    elif harness == "opencode" and pre_turn_messages is not None:
        prior_skills = extract_opencode_prior_skills(pre_turn_messages)

    turn_id = f"turn-{int(time.time() * 1000)}-{uuid.uuid4().hex[:6]}"
    state = {
        "turn_id": turn_id,
        "harness": harness,
        "session_id": session_id,
        "cwd": str(Path(cwd).expanduser().resolve()),
        "started_at": time.time(),
        "raw_prompt": prompt_info["raw_prompt"],
        "canonical_prompt": prompt_info["canonical_prompt"],
        "invocation_mode": prompt_info["invocation_mode"],
        "prompt_only_slash": prompt_info["prompt_only_slash"],
        "transcript_path": transcript_path,
        "pre_turn_line_count": pre_turn_line_count,
        "pre_turn_messages": pre_turn_messages or [],
        "trigger_message_id": trigger_message_id,
        "prior_skills": prior_skills,
        "skills_invoked": skills_invoked,
        "external_side_effects": [],
        "model": model,
        "snapshot_mode": snap_meta.get("mode"),
    }
    _write_json(stage / "turn_state.json", state)
    return {"ok": True, "turn_id": turn_id, "prior_skills": prior_skills}


def record_skill(
    *,
    harness: str,
    session_id: str,
    skill_name: str,
    invocation_mode: str = "autonomous_tool",
    data_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Record a skill activation during active turn k."""
    if control_env_policy() is not None:
        return {"ok": True, "ignored": "control_arm"}

    root = get_data_dir(data_dir)
    stage = _staging_dir(root, harness, session_id)
    state_path = stage / "turn_state.json"
    state = _read_json(state_path)
    if not state:
        return {"ok": False, "error": "no_active_turn"}

    norm = _normalize_skill(skill_name)
    if norm and not any(x.get("skill") == norm for x in state.get("skills_invoked", [])):
        state.setdefault("skills_invoked", []).append({
            "skill": norm,
            "invocation_mode": invocation_mode,
            "timestamp": time.time(),
        })
        _write_json(state_path, state)
    return {"ok": True, "skill": norm}


def record_tool(
    *,
    harness: str,
    session_id: str,
    tool_name: str,
    tool_input: Any,
    data_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Record external side effects observed in the live treatment turn."""
    if control_env_policy() is not None:
        return {"ok": True, "ignored": "control_arm"}

    is_ext, reason = has_external_side_effect(tool_name, tool_input)
    if not is_ext:
        return {"ok": True, "external_side_effect": False}

    root = get_data_dir(data_dir)
    stage = _staging_dir(root, harness, session_id)
    state_path = stage / "turn_state.json"
    state = _read_json(state_path)
    if not state:
        return {"ok": True, "external_side_effect": True}
    state.setdefault("external_side_effects", []).append({
        "tool": tool_name,
        "reason": reason,
        "timestamp": time.time(),
    })
    _write_json(state_path, state)
    return {"ok": True, "external_side_effect": True, "reason": reason}


def _copy_snapshot_to_pair(src_snap: Path, dest_snap: Path) -> None:
    if dest_snap.exists():
        shutil.rmtree(dest_snap, ignore_errors=True)
    shutil.copytree(src_snap, dest_snap)


def turn_end(
    *,
    harness: str,
    session_id: str,
    assistant_response: str = "",
    tool_calls: list[dict[str, Any]] | None = None,
    tokens: dict[str, Any] | None = None,
    cost_usd: float = 0.0,
    model: str | None = None,
    transcript_path: str | None = None,
    completed: bool = True,
    defer_runner: bool = False,
    data_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Finalize turn k: apply eligibility & sampling gates, capture treatment arm, launch/queue control fork."""
    if control_env_policy() is not None:
        return {"ok": True, "ignored": "control_arm"}

    root = get_data_dir(data_dir)
    stage = _staging_dir(root, harness, session_id)
    state_path = stage / "turn_state.json"
    state = _read_json(state_path)
    if not state:
        return {"ok": True, "skipped": "no_active_turn"}
    if not completed:
        return {"ok": True, "skipped": "turn_incomplete"}

    cwd = state["cwd"]
    cfg = load_config(cwd=cwd, data_dir=root)
    if not cfg.get("enabled", True):
        return {"ok": True, "skipped": "disabled"}

    exclude = {_normalize_skill(s) for s in (cfg.get("exclude_skills") or [])}
    include = {_normalize_skill(s) for s in (cfg.get("include_skills") or [])}

    invoked = [
        x["skill"]
        for x in (state.get("skills_invoked") or [])
        if x.get("skill") and x["skill"] not in exclude
    ]
    if include:
        invoked = [s for s in invoked if s in include]

    is_shadow = len(invoked) == 0
    if is_shadow and float(cfg.get("shadow_sample_rate", 0.0)) <= 0.0:
        return {"ok": True, "skipped": "no_target_skill_invoked"}

    # Eligibility Gate 1: Prior-turn carry-over contamination check
    prior_skills = set(state.get("prior_skills") or [])
    overlap = sorted(set(invoked) & prior_skills)
    pair_id = f"pair-{int(time.time() * 1000)}-{uuid.uuid4().hex[:8]}"

    if overlap:
        pair_record = {
            "pair_id": pair_id,
            "status": "skipped_contaminated_history",
            "reason": f"Skills {overlap} already present in H_(k-1) prior conversation history.",
            "harness": harness,
            "session_id": session_id,
            "turn_id": state["turn_id"],
            "skills_invoked": invoked,
            "prior_skills": sorted(prior_skills),
            "created_at": time.time(),
        }
        _write_json(_pair_file(root, pair_id), pair_record)
        return {"ok": True, "sampled": False, "status": "skipped_contaminated_history", "pair_id": pair_id}

    # Eligibility Gate 2: Irreversible external side effects
    ext_effects = state.get("external_side_effects") or []
    if ext_effects and cfg.get("block_external_side_effects", True):
        pair_record = {
            "pair_id": pair_id,
            "status": "skipped_external_side_effect",
            "reason": f"Treatment turn performed external mutation(s): {ext_effects}",
            "harness": harness,
            "session_id": session_id,
            "turn_id": state["turn_id"],
            "skills_invoked": invoked,
            "created_at": time.time(),
        }
        _write_json(_pair_file(root, pair_id), pair_record)
        return {"ok": True, "sampled": False, "status": "skipped_external_side_effect", "pair_id": pair_id}

    # Eligibility Gate 3: Sampling & Budget
    sampled, inclusion_prob, sample_reason = should_sample_turn(
        cfg=cfg,
        data_dir=root,
        session_id=session_id,
        turn_id=state["turn_id"],
        skills=invoked,
        is_shadow=is_shadow,
    )
    if not sampled:
        return {"ok": True, "sampled": False, "reason": sample_reason}

    # Enrich treatment metrics from Claude JSONL if available
    t_path = transcript_path or state.get("transcript_path")
    if harness == "claude" and t_path and not assistant_response:
        extracted = extract_claude_turn_metrics(t_path, start_line=int(state.get("pre_turn_line_count") or 0))
        assistant_response = extracted["assistant_response"]
        if tool_calls is None:
            tool_calls = extracted["tool_calls"]
        if not tokens:
            tokens = extracted["tokens"]
        if not model:
            model = extracted["model"]

    # Copy pre-turn snapshot into durable pair directory and compute treatment turn-only diff
    pair_dir = _pairs_dir(root) / _safe_id(pair_id)
    pair_snap = pair_dir / "pre_turn_snapshot"
    _copy_snapshot_to_pair(stage / "pre_turn_snapshot", pair_snap)

    snap_meta = _read_json(pair_snap / "metadata.json") or {}
    diff_target = snap_meta.get("git_root") or cwd
    treat_diff = capture_post_turn_diff(pair_snap, diff_target)

    verify_cmds = list(cfg.get("verify_commands") or [])
    treat_verifiers = run_verifiers(cwd, verify_cmds, isolate_copy=True) if verify_cmds else {
        "ran": False, "all_passed": None, "commands": []
    }

    duration_ms = int((time.time() - float(state.get("started_at") or time.time())) * 1000)
    fingerprints = collect_skill_fingerprints(invoked, search_roots=[Path(cwd) / "skills"])

    pair_record = {
        "pair_id": pair_id,
        "status": "queued",
        "harness": harness,
        "session_id": session_id,
        "turn_id": state["turn_id"],
        "cwd": cwd,
        "created_at": time.time(),
        "is_shadow": is_shadow,
        "skills_invoked": invoked,
        "invocation_mode": state.get("invocation_mode", "autonomous_tool"),
        "ablation_scope": cfg.get("ablation_scope", "target_skills"),
        "inclusion_probability": inclusion_prob,
        "raw_prompt": state.get("raw_prompt", ""),
        "canonical_prompt": state.get("canonical_prompt", ""),
        "model": model or state.get("model"),
        "transcript_path": t_path,
        "pre_turn_line_count": int(state.get("pre_turn_line_count") or 0),
        "pre_turn_messages": state.get("pre_turn_messages") or [],
        "trigger_message_id": state.get("trigger_message_id"),
        "verify_commands": verify_cmds,
        "skill_fingerprints": fingerprints,
        "next_turn_user_signal": None,
        "treatment": {
            "assistant_response": assistant_response,
            "tool_calls": tool_calls or [],
            "tokens": tokens or {},
            "cost_usd": float(cost_usd or 0.0),
            "duration_ms": duration_ms,
            "workspace_diff": treat_diff,
            "verifier_results": treat_verifiers,
        },
        "control": None,
        "contamination": None,
        "judgment": None,
    }
    _write_json(_pair_file(root, pair_id), pair_record)
    _write_json(stage / "last_pair.json", {"pair_id": pair_id, "created_at": time.time()})
    record_fork_in_ledger(root, session_id)

    exec_mode = "deferred" if defer_runner else str(cfg.get("execution_mode", "background"))
    if exec_mode == "sync":
        final_pair = execute_control_pair(pair_id, data_dir=root)
        return {"ok": True, "sampled": True, "pair_id": pair_id, "status": final_pair.get("status"), "pair": final_pair}

    if exec_mode == "background":
        cli_path = _plugin_root() / "scripts" / "skill_eval.py"
        pid = spawn_background_worker(cli_path, pair_id, root)
        return {"ok": True, "sampled": True, "pair_id": pair_id, "status": "queued_background", "worker_pid": pid}

    # Deferred (used by OpenCode in-server native fork or manual `run-queued`)
    sandbox_root = pair_dir / "control_sandbox"
    sandbox_info = materialize_control_sandbox(pair_snap, sandbox_root)
    pair_record["control_sandbox_info"] = sandbox_info
    pair_record["control_sandbox_cwd"] = sandbox_info["sandbox_cwd"]
    _write_json(_pair_file(root, pair_id), pair_record)
    return {
        "ok": True,
        "sampled": True,
        "pair_id": pair_id,
        "status": "queued",
        "sandbox_cwd": sandbox_info["sandbox_cwd"],
        "canonical_prompt": pair_record["canonical_prompt"],
        "skills_invoked": invoked,
        "ablation_scope": pair_record["ablation_scope"],
        "trigger_message_id": pair_record["trigger_message_id"],
    }


def execute_control_pair(pair_id: str, data_dir: str | Path | None = None, cleanup_sandbox: bool = True) -> dict[str, Any]:
    """Materialize isolated pre-turn sandbox, execute control arm, diff, verify, and audit contamination."""
    root = get_data_dir(data_dir)
    pfile = _pair_file(root, pair_id)
    pair = _read_json(pfile)
    if not pair:
        raise FileNotFoundError(f"Pair not found: {pair_id}")

    cfg = load_config(cwd=pair.get("cwd"), data_dir=root)
    pair_dir = pfile.parent
    pair_snap = pair_dir / "pre_turn_snapshot"
    sandbox_root = pair_dir / "control_sandbox"

    sandbox_info = pair.get("control_sandbox_info")
    if not sandbox_info or not Path(sandbox_info.get("sandbox_cwd", "")).is_dir():
        sandbox_info = materialize_control_sandbox(pair_snap, sandbox_root)
        pair["control_sandbox_info"] = sandbox_info
        pair["control_sandbox_cwd"] = sandbox_info["sandbox_cwd"]

    pair["status"] = "running_control"
    _write_json(pfile, pair)

    try:
        ctrl_out = run_control_arm(
            pair=pair,
            sandbox_cwd=sandbox_info["sandbox_cwd"],
            plugin_root=_plugin_root(),
            data_dir=root,
            cfg=cfg,
        )
        return finalize_control_pair(
            pair_id=pair_id,
            control_result=ctrl_out,
            data_dir=root,
            cleanup_sandbox=cleanup_sandbox,
        )
    except Exception as exc:
        pair["status"] = "failed_control"
        pair["control_error"] = str(exc)
        _write_json(pfile, pair)
        if cleanup_sandbox and sandbox_info:
            cleanup_control_sandbox(pair_snap, sandbox_info)
        return pair


def finalize_control_pair(
    *,
    pair_id: str,
    control_result: dict[str, Any],
    data_dir: str | Path | None = None,
    cleanup_sandbox: bool = True,
) -> dict[str, Any]:
    """Finalize a control arm (called by CLI runner OR OpenCode in-server native fork)."""
    root = get_data_dir(data_dir)
    pfile = _pair_file(root, pair_id)
    pair = _read_json(pfile)
    if not pair:
        raise FileNotFoundError(f"Pair not found: {pair_id}")

    pair_dir = pfile.parent
    pair_snap = pair_dir / "pre_turn_snapshot"
    sandbox_info = pair.get("control_sandbox_info") or {}
    sandbox_root = sandbox_info.get("sandbox_root") or str(pair_dir / "control_sandbox")
    sandbox_cwd = sandbox_info.get("sandbox_cwd") or sandbox_root

    ctrl_diff = capture_post_turn_diff(pair_snap, sandbox_root) if Path(sandbox_root).is_dir() else {
        "files_changed": [], "file_count": 0, "insertions": 0, "deletions": 0, "patch_text": ""
    }

    verify_cmds = list(pair.get("verify_commands") or [])
    ctrl_verifiers = run_verifiers(sandbox_cwd, verify_cmds, isolate_copy=False) if (
        verify_cmds and Path(sandbox_cwd).is_dir()
    ) else {"ran": False, "all_passed": None, "commands": []}

    contamination = scan_control_contamination(
        transcript_text=str(control_result.get("assistant_response") or ""),
        tool_calls=list(control_result.get("tool_calls") or []),
        blocked_skills=list(pair.get("skills_invoked") or []),
        skill_fingerprints=pair.get("skill_fingerprints") or {},
        ablation_scope=str(pair.get("ablation_scope") or "target_skills"),
    )

    pair["control"] = {
        "assistant_response": str(control_result.get("assistant_response") or ""),
        "tool_calls": list(control_result.get("tool_calls") or []),
        "tokens": dict(control_result.get("tokens") or {}),
        "cost_usd": float(control_result.get("cost_usd") or 0.0),
        "duration_ms": int(control_result.get("duration_ms") or 0),
        "exit_code": int(control_result.get("exit_code") or 0),
        "runner": str(control_result.get("runner") or "external"),
        "fork_session_id": control_result.get("fork_session_id"),
        "stderr_tail": str(control_result.get("stderr_tail") or ""),
        "workspace_diff": ctrl_diff,
        "verifier_results": ctrl_verifiers,
    }
    pair["contamination"] = contamination
    pair["status"] = "completed" if control_result.get("status", "completed") == "completed" else "failed_control"
    pair["completed_at"] = time.time()
    _write_json(pfile, pair)

    if cleanup_sandbox and sandbox_info:
        cleanup_control_sandbox(pair_snap, sandbox_info)
    return pair


def list_pairs(data_dir: str | Path | None = None, status: str | None = None) -> list[dict[str, Any]]:
    root = get_data_dir(data_dir)
    out: list[dict[str, Any]] = []
    for pfile in sorted(_pairs_dir(root).glob("*/pair.json")):
        rec = _read_json(pfile)
        if not rec:
            continue
        if status and rec.get("status") != status:
            continue
        out.append(rec)
    return out


def load_pair(pair_id: str, data_dir: str | Path | None = None) -> dict[str, Any]:
    root = get_data_dir(data_dir)
    rec = _read_json(_pair_file(root, pair_id))
    if not rec:
        raise FileNotFoundError(f"Pair not found: {pair_id}")
    return rec


def save_pair(pair: dict[str, Any], data_dir: str | Path | None = None) -> None:
    root = get_data_dir(data_dir)
    _write_json(_pair_file(root, str(pair["pair_id"])), pair)
