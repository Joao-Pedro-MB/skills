"""Cross-harness transcript slicers, pre-turn session fork builders, and blind trajectory scrubber."""

from __future__ import annotations

import json
import os
import re
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Any

SLASH_SKILL_RE = re.compile(r"^\s*(?:/|\$)([a-zA-Z0-9_.:-]+)(?:\s+(.*))?$", re.S)

USER_CORRECTION_RE = re.compile(
    r"\b(?:no[,!.\s]|wrong|broken|doesn'?t work|didn'?t work|failed|failing|fix that|try again|undo|revert|actually[,\s]+(?:don'?t|do not|that'?s not)|still fails)\b|^\s*/(?:undo|retry)\b",
    re.I,
)


def canonicalize_prompt(raw_prompt: str, known_skills: set[str] | None = None) -> dict[str, Any]:
    """Strip explicit /skill-name or $skill-name invocation wrappers for control-arm parity."""
    text = (raw_prompt or "").strip()
    m = SLASH_SKILL_RE.match(text)
    if not m:
        return {
            "raw_prompt": text,
            "canonical_prompt": text,
            "explicit_skill": None,
            "invocation_mode": "autonomous_tool",
            "prompt_only_slash": False,
        }

    token = m.group(1).strip()
    rest = (m.group(2) or "").strip()
    short_name = token.split(":")[-1].lower()
    # Ignore built-in non-skill commands like /help, /clear, /compact, /model
    builtin_commands = {
        "help", "clear", "compact", "model", "status", "exit", "quit",
        "undo", "retry", "resume", "config", "plugins", "plugin", "new",
    }
    if short_name in builtin_commands:
        return {
            "raw_prompt": text,
            "canonical_prompt": text,
            "explicit_skill": None,
            "invocation_mode": "autonomous_tool",
            "prompt_only_slash": False,
        }

    if known_skills is not None and short_name not in {s.lower() for s in known_skills} and token.lower() not in {s.lower() for s in known_skills}:
        # Still record as potential slash command only if rest exists or looks like skill slug
        pass

    return {
        "raw_prompt": text,
        "canonical_prompt": rest if rest else "Complete the task requested in the conversation context.",
        "explicit_skill": short_name,
        "invocation_mode": "explicit_slash",
        "prompt_only_slash": not bool(rest),
    }


def classify_next_turn_user_signal(next_prompt: str) -> str:
    """Classify passive turn-(k+1) live user prompt as correction_or_retry vs continuation."""
    text = (next_prompt or "").strip()
    if not text:
        return "unknown"
    if USER_CORRECTION_RE.search(text):
        return "correction_or_retry"
    return "continuation"


def claude_project_slug(cwd: str | Path) -> str:
    """Match Claude Code's ~/.claude/projects/<slug> directory naming."""
    abs_path = os.path.abspath(str(cwd))
    return re.sub(r"[^a-zA-Z0-9-]", "-", abs_path)


def extract_claude_prior_skills(transcript_path: str | Path, before_line: int | None = None) -> list[str]:
    """Scan Claude Code JSONL lines before turn k to detect already-loaded skills."""
    p = Path(transcript_path)
    if not p.is_file():
        return []
    skills: set[str] = set()
    with p.open("r", encoding="utf-8", errors="ignore") as fh:
        for idx, line in enumerate(fh):
            if before_line is not None and idx >= before_line:
                break
            if '"Skill"' not in line and "<command-name>" not in line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            msg = obj.get("message")
            if not isinstance(msg, dict):
                continue
            content = msg.get("content")
            if isinstance(content, list):
                for blk in content:
                    if isinstance(blk, dict) and blk.get("type") == "tool_use" and blk.get("name") == "Skill":
                        inp = blk.get("input") or {}
                        sk = str(inp.get("skill") or "").strip().lower()
                        if sk:
                            skills.add(sk.split(":")[-1])
            elif isinstance(content, str) and "<command-name>" in content:
                for cm in re.findall(r"<command-name>\s*/?([^<\s]+)\s*</command-name>", content):
                    skills.add(cm.strip().lower().split(":")[-1])
    return sorted(skills)


def count_jsonl_lines(transcript_path: str | Path) -> int:
    p = Path(transcript_path)
    if not p.is_file():
        return 0
    with p.open("rb") as fh:
        return sum(1 for _ in fh)


def prepare_claude_fork_session(
    transcript_path: str | Path,
    pre_turn_line_count: int,
    sandbox_cwd: str | Path,
    *,
    claude_projects_dir: str | Path | None = None,
    fork_session_id: str | None = None,
    trigger_prompt: str = "",
) -> dict[str, Any]:
    """Create a clean pre-turn forked Claude Code JSONL session under sandbox_cwd's project dir."""
    fork_id = fork_session_id or str(uuid.uuid4())
    src = Path(transcript_path) if transcript_path else None
    if not src or not src.is_file() or pre_turn_line_count <= 0:
        return {"fork_session_id": fork_id, "resume": False, "jsonl_path": None, "copied_lines": 0}

    projects_root = Path(claude_projects_dir) if claude_projects_dir else (Path.home() / ".claude" / "projects")
    dest_dir = projects_root / claude_project_slug(sandbox_cwd)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / f"{fork_id}.jsonl"

    copied: list[str] = []
    has_prior_user_or_assistant = False
    with src.open("r", encoding="utf-8", errors="ignore") as fh:
        for idx, line in enumerate(fh):
            if idx >= pre_turn_line_count:
                break
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except Exception:
                continue
            # Exclude a trailing user prompt matching turn k if already queued before hook ran
            if idx == pre_turn_line_count - 1 and obj.get("type") == "user" and trigger_prompt:
                msg = obj.get("message") or {}
                c = msg.get("content")
                if isinstance(c, str) and trigger_prompt.strip() in c:
                    continue
            if obj.get("type") in ("user", "assistant"):
                has_prior_user_or_assistant = True
            if "sessionId" in obj:
                obj["sessionId"] = fork_id
            if "cwd" in obj:
                obj["cwd"] = str(Path(sandbox_cwd).resolve())
            copied.append(json.dumps(obj))

    if not has_prior_user_or_assistant:
        return {"fork_session_id": fork_id, "resume": False, "jsonl_path": None, "copied_lines": 0}

    dest_path.write_text("\n".join(copied) + "\n", encoding="utf-8")
    return {
        "fork_session_id": fork_id,
        "resume": True,
        "jsonl_path": str(dest_path),
        "copied_lines": len(copied),
    }


def extract_claude_turn_metrics(transcript_path: str | Path, start_line: int = 0) -> dict[str, Any]:
    """Extract assistant response, tool calls, model, and token usage from Claude JSONL lines[start_line:]."""
    p = Path(transcript_path)
    if not p.is_file():
        return {"assistant_response": "", "tool_calls": [], "tokens": {}, "model": None}

    assistant_texts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    tokens = {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0}
    model: str | None = None

    with p.open("r", encoding="utf-8", errors="ignore") as fh:
        for idx, line in enumerate(fh):
            if idx < start_line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if obj.get("type") != "assistant":
                continue
            if obj.get("requestedModel"):
                model = str(obj["requestedModel"])
            msg = obj.get("message")
            if not isinstance(msg, dict):
                continue
            if not model and msg.get("model"):
                model = str(msg["model"])
            usage = msg.get("usage")
            if isinstance(usage, dict):
                tokens["input"] += int(usage.get("input_tokens") or 0)
                tokens["output"] += int(usage.get("output_tokens") or 0)
                tokens["cache_read"] += int(usage.get("cache_read_input_tokens") or 0)
                tokens["cache_write"] += int(usage.get("cache_creation_input_tokens") or 0)
            content = msg.get("content")
            if isinstance(content, str) and content.strip():
                assistant_texts.append(content.strip())
            elif isinstance(content, list):
                for blk in content:
                    if not isinstance(blk, dict):
                        continue
                    btype = blk.get("type")
                    if btype == "text" and isinstance(blk.get("text"), str) and blk["text"].strip():
                        assistant_texts.append(blk["text"].strip())
                    elif btype == "tool_use":
                        tool_calls.append({
                            "name": blk.get("name", ""),
                            "input": blk.get("input") or {},
                            "status": "completed",
                        })

    return {
        "assistant_response": "\n\n".join(assistant_texts).strip(),
        "tool_calls": tool_calls,
        "tokens": tokens,
        "model": model,
    }


def extract_hermes_prior_skills(conversation_history: list[dict[str, Any]] | None) -> list[str]:
    """Detect skills already loaded in Hermes pre-turn conversation_history."""
    if not conversation_history:
        return []
    skills: set[str] = set()
    for msg in conversation_history:
        if not isinstance(msg, dict):
            continue
        tcs = msg.get("tool_calls") or []
        if isinstance(tcs, list):
            for tc in tcs:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                name = str(fn.get("name") or "")
                if name == "skill_view":
                    raw_args = fn.get("arguments")
                    if isinstance(raw_args, str):
                        try:
                            raw_args = json.loads(raw_args)
                        except Exception:
                            raw_args = {}
                    if isinstance(raw_args, dict) and raw_args.get("name"):
                        skills.add(str(raw_args["name"]).strip().lower().split("/")[-1])
        content = msg.get("content")
        if isinstance(content, str) and "[Skill directory:" in content:
            for m in re.findall(r"\[Skill directory:\s*[^\]]+/([^/\]]+)\]", content):
                skills.add(m.strip().lower())
    return sorted(skills)


def prepare_hermes_fork_session(
    hermes_home: str | Path,
    parent_session_id: str,
    pre_turn_messages: list[dict[str, Any]],
    sandbox_cwd: str | Path,
    model: str | None = None,
) -> dict[str, Any]:
    """Clone pre-turn Hermes messages into a child session row in HERMES_HOME/state.db."""
    fork_id = f"skilleval-{uuid.uuid4().hex[:12]}"
    if not pre_turn_messages:
        return {"fork_session_id": fork_id, "resume": False, "copied_messages": 0}

    db_path = Path(hermes_home).expanduser().resolve() / "state.db"
    if not db_path.is_file():
        return {"fork_session_id": fork_id, "resume": False, "copied_messages": 0}

    now = time.time()
    conn = sqlite3.connect(str(db_path), timeout=10.0)
    try:
        cols = {row[1] for row in conn.execute("PRAGMA table_info(sessions)").fetchall()}
        msg_cols = {row[1] for row in conn.execute("PRAGMA table_info(messages)").fetchall()}
        if "id" not in cols or "session_id" not in msg_cols:
            return {"fork_session_id": fork_id, "resume": False, "copied_messages": 0}

        session_values: dict[str, Any] = {
            "id": fork_id,
            "source": "tool",
            "started_at": now,
            "parent_session_id": parent_session_id,
            "cwd": str(Path(sandbox_cwd).resolve()),
            "model": model or "",
            "title": f"[skill-eval control] {parent_session_id}",
            "message_count": len(pre_turn_messages),
            "tool_call_count": 0,
            "input_tokens": 0,
            "output_tokens": 0,
        }
        insert_cols = [k for k in session_values if k in cols]
        placeholders = ", ".join("?" for _ in insert_cols)
        conn.execute(
            f"INSERT INTO sessions ({', '.join(insert_cols)}) VALUES ({placeholders})",
            [session_values[k] for k in insert_cols],
        )

        copied = 0
        for idx, m in enumerate(pre_turn_messages):
            if not isinstance(m, dict):
                continue
            role = str(m.get("role") or "user")
            content = m.get("content")
            if not isinstance(content, str):
                content = json.dumps(content)
            tc_json = json.dumps(m["tool_calls"]) if m.get("tool_calls") else None
            row_vals: dict[str, Any] = {
                "session_id": fork_id,
                "role": role,
                "content": content,
                "tool_call_id": m.get("tool_call_id"),
                "tool_calls": tc_json,
                "tool_name": m.get("name") or m.get("tool_name"),
                "timestamp": now + idx * 0.001,
            }
            m_cols = [k for k in row_vals if k in msg_cols]
            m_ph = ", ".join("?" for _ in m_cols)
            conn.execute(
                f"INSERT INTO messages ({', '.join(m_cols)}) VALUES ({m_ph})",
                [row_vals[k] for k in m_cols],
            )
            copied += 1

        conn.commit()
        return {"fork_session_id": fork_id, "resume": copied > 0, "copied_messages": copied}
    finally:
        conn.close()


def extract_opencode_prior_skills(messages: list[dict[str, Any]] | None) -> list[str]:
    """Detect skills already loaded in OpenCode pre-turn session context messages."""
    if not messages:
        return []
    skills: set[str] = set()
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        if msg.get("type") == "skill":
            sk = str(msg.get("skill") or msg.get("name") or "").strip().lower()
            if sk:
                skills.add(sk)
        for part in msg.get("content") or msg.get("parts") or []:
            if isinstance(part, dict) and part.get("type") == "tool" and part.get("name") == "skill":
                st = part.get("state") or {}
                inp = st.get("input") or {}
                sk = str(inp.get("id") or inp.get("name") or "").strip().lower()
                if sk:
                    skills.add(sk)
    return sorted(skills)


def scrub_for_blind_review(
    arm_data: dict[str, Any],
    skills_to_redact: list[str],
    paths_to_normalize: list[str] | None = None,
) -> dict[str, Any]:
    """Scrub skill names, skill tool calls, and sandbox paths so judges cannot identify treatment vs control."""
    response = str(arm_data.get("assistant_response") or "")
    patch_text = str((arm_data.get("workspace_diff") or {}).get("patch_text") or "")

    # Strip skill-directory / slash-command provenance markers
    scrub_patterns = [
        re.compile(r"\[Skill directory:[^\]]*\]", re.I),
        re.compile(r"\[IMPORTANT: The user has invoked the[^\]]*\]", re.I),
        re.compile(r"<command-name>.*?</command-name>", re.I | re.S),
        re.compile(r"(?:using|following|per|loaded|invoked)\s+the\s+`?[a-z0-9_.:-]+`?\s+skill\b", re.I),
    ]
    for pat in scrub_patterns:
        response = pat.sub("[REDACTED_METHOD]", response)

    for skill in skills_to_redact:
        if not skill:
            continue
        s_re = re.compile(rf"\b{re.escape(skill)}\b", re.I)
        response = s_re.sub("[REDACTED_SKILL]", response)

    # Normalize workspace / temp sandbox paths so neither arm leaks /tmp/.../control_sandbox
    norm_paths = sorted(
        {str(Path(p).resolve()) for p in (paths_to_normalize or []) if p}
        | {str(p) for p in (paths_to_normalize or []) if p},
        key=len,
        reverse=True,
    )
    for p in norm_paths:
        response = response.replace(p, "<WORKSPACE>")
        patch_text = patch_text.replace(p, "<WORKSPACE>")

    response = re.sub(r"/[^\s'\"]*control_sandbox(?:/[^\s'\"]*)?", "<WORKSPACE>", response)
    patch_text = re.sub(r"/[^\s'\"]*control_sandbox", "<WORKSPACE>", patch_text)

    # Filter out skill tool invocations from the blind tool summary
    clean_tools = [
        t.get("name", "")
        for t in (arm_data.get("tool_calls") or [])
        if isinstance(t, dict) and str(t.get("name", "")) not in ("Skill", "skill", "skill_view", "skills_list", "skill_manage")
    ]

    return {
        "assistant_response": response.strip(),
        "workspace_diff": patch_text.strip(),
        "files_changed": list((arm_data.get("workspace_diff") or {}).get("files_changed") or []),
        "tool_count": len(clean_tools),
        "verifier_results": arm_data.get("verifier_results") or {"ran": False, "all_passed": None, "commands": []},
    }
