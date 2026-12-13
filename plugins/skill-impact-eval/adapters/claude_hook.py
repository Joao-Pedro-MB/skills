#!/usr/bin/env python3
"""Claude Code lifecycle hook adapter for skill-impact-eval.

Handles UserPromptSubmit, PreToolUse, PostToolUse, and Stop events.
Always exits 0 and emits valid JSON on stdout so hook errors never disrupt user sessions.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

PLUGIN_ROOT = Path(__file__).resolve().parent.parent
if str(PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(PLUGIN_ROOT))

from core.engine import record_skill, record_tool, turn_end, turn_start
from core.firewall import control_env_policy, evaluate_control_tool_call


def _read_stdin_json() -> dict:
    try:
        raw = sys.stdin.read()
        if not raw.strip():
            return {}
        data = json.loads(raw)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _emit(payload: dict) -> None:
    print(json.dumps(payload), file=sys.stdout)


def handle_event(event_kind: str, payload: dict) -> dict:
    # Skip subagent events to keep pairing anchored to top-level user turns
    if payload.get("agent_id"):
        return {}

    session_id = str(payload.get("session_id") or "")
    cwd = str(payload.get("cwd") or os.getcwd())
    transcript_path = payload.get("transcript_path")

    # Control-arm firewall mode: enforce hard skill/path/side-effect isolation, never sample
    ctrl_policy = control_env_policy()
    if ctrl_policy is not None:
        if event_kind == "pre-tool-use":
            tool_name = str(payload.get("tool_name") or "")
            tool_input = payload.get("tool_input") or {}
            blocked, reason = evaluate_control_tool_call(
                tool_name,
                tool_input,
                blocked_skills=ctrl_policy["blocked_skills"],
                ablation_scope=ctrl_policy["ablation_scope"],
                sandbox_dir=ctrl_policy["sandbox_dir"] or None,
                block_external_side_effects=ctrl_policy["block_external_side_effects"],
            )
            if blocked:
                return {
                    "hookSpecificOutput": {
                        "permissionDecision": "deny",
                        "permissionDecisionReason": reason,
                    },
                    "systemMessage": f"[skill-impact-eval control] {reason}",
                }
        return {}

    if not session_id:
        return {}

    if event_kind == "prompt-submit":
        prompt = str(payload.get("prompt") or payload.get("user_prompt") or "")
        turn_start(
            harness="claude",
            session_id=session_id,
            cwd=cwd,
            prompt=prompt,
            transcript_path=str(transcript_path) if transcript_path else None,
        )
        return {}

    if event_kind == "pre-tool-use":
        tool_name = str(payload.get("tool_name") or "")
        tool_input = payload.get("tool_input") or {}
        if tool_name == "Skill" and isinstance(tool_input, dict):
            sk = str(tool_input.get("skill") or "").strip()
            if sk:
                record_skill(
                    harness="claude",
                    session_id=session_id,
                    skill_name=sk,
                    invocation_mode="autonomous_tool",
                )
        else:
            record_tool(
                harness="claude",
                session_id=session_id,
                tool_name=tool_name,
                tool_input=tool_input,
            )
        return {}

    if event_kind == "post-tool-use":
        tool_name = str(payload.get("tool_name") or "")
        tool_input = payload.get("tool_input") or {}
        if tool_name == "Skill" and isinstance(tool_input, dict):
            sk = str(tool_input.get("skill") or "").strip()
            if sk:
                record_skill(
                    harness="claude",
                    session_id=session_id,
                    skill_name=sk,
                    invocation_mode="autonomous_tool",
                )
        return {}

    if event_kind == "stop":
        turn_end(
            harness="claude",
            session_id=session_id,
            transcript_path=str(transcript_path) if transcript_path else None,
            completed=True,
        )
        return {}

    return {}


def main() -> int:
    event_kind = sys.argv[1] if len(sys.argv) > 1 else ""
    payload = _read_stdin_json()
    try:
        out = handle_event(event_kind, payload)
        _emit(out)
    except Exception as exc:
        # Fail-open: never break the user's Claude Code session
        sys.stderr.write(f"[skill-impact-eval] hook error ({event_kind}): {exc}\n")
        _emit({})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
