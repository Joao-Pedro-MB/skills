"""Hermes Agent plugin for counterfactual paired skill impact evaluation.

Hooks into pre_llm_call, pre_tool_call, post_tool_call, on_skill_lifecycle, post_llm_call,
and on_session_end without injecting extra tools into the LLM schema.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

_PLUGIN_ROOT = Path(__file__).resolve().parent.parent
_ACTIVE_TURNS: dict[str, dict[str, Any]] = {}


def _load_core():
    if str(_PLUGIN_ROOT) not in sys.path:
        sys.path.insert(0, str(_PLUGIN_ROOT))
    from core import engine, firewall
    return engine, firewall


def _on_pre_llm_call(**kwargs: Any) -> None:
    engine, firewall = _load_core()
    if firewall.control_env_policy() is not None:
        return

    session_id = str(kwargs.get("session_id") or "")
    if not session_id:
        return

    user_message = str(kwargs.get("user_message") or "")
    existing = _ACTIVE_TURNS.get(session_id)
    if existing and existing.get("user_message") == user_message:
        return

    history = kwargs.get("conversation_history")
    pre_turn_messages = list(history) if isinstance(history, list) else []
    model = kwargs.get("model")
    cwd = str(kwargs.get("cwd") or os.getcwd())

    _ACTIVE_TURNS[session_id] = {
        "user_message": user_message,
        "assistant_response": "",
        "model": str(model) if model else None,
        "tool_calls": [],
    }
    try:
        engine.turn_start(
            harness="hermes",
            session_id=session_id,
            cwd=cwd,
            prompt=user_message,
            pre_turn_messages=pre_turn_messages,
            model=str(model) if model else None,
        )
    except Exception:
        pass


def _on_pre_tool_call(**kwargs: Any) -> dict[str, Any] | None:
    engine, firewall = _load_core()
    tool_name = str(kwargs.get("tool_name") or "")
    args = kwargs.get("args") or {}

    ctrl_policy = firewall.control_env_policy()
    if ctrl_policy is not None:
        blocked, reason = firewall.evaluate_control_tool_call(
            tool_name,
            args,
            blocked_skills=ctrl_policy["blocked_skills"],
            ablation_scope=ctrl_policy["ablation_scope"],
            sandbox_dir=ctrl_policy["sandbox_dir"] or None,
            block_external_side_effects=ctrl_policy["block_external_side_effects"],
        )
        if blocked:
            return {"action": "block", "message": f"[skill-impact-eval control] {reason}"}
        return None

    session_id = str(kwargs.get("session_id") or "")
    if session_id:
        turn_rec = _ACTIVE_TURNS.get(session_id)
        if turn_rec is not None:
            turn_rec["tool_calls"].append({"name": tool_name, "input": args, "status": "completed"})
        try:
            engine.record_tool(
                harness="hermes",
                session_id=session_id,
                tool_name=tool_name,
                tool_input=args,
            )
        except Exception:
            pass
    return None


def _on_post_tool_call(**kwargs: Any) -> None:
    engine, firewall = _load_core()
    if firewall.control_env_policy() is not None:
        return
    tool_name = str(kwargs.get("tool_name") or "")
    if tool_name != "skill_view":
        return
    session_id = str(kwargs.get("session_id") or "")
    args = kwargs.get("args") or {}
    skill_name = str(args.get("name") or "") if isinstance(args, dict) else ""
    if session_id and skill_name:
        try:
            engine.record_skill(
                harness="hermes",
                session_id=session_id,
                skill_name=skill_name,
                invocation_mode="autonomous_tool",
            )
        except Exception:
            pass


def _on_skill_lifecycle(**kwargs: Any) -> None:
    engine, firewall = _load_core()
    if firewall.control_env_policy() is not None:
        return
    if kwargs.get("action") != "loaded":
        return
    session_id = str(kwargs.get("session_id") or "")
    skill_name = str(kwargs.get("skill_name") or "")
    if session_id and skill_name:
        try:
            engine.record_skill(
                harness="hermes",
                session_id=session_id,
                skill_name=skill_name,
                invocation_mode="lifecycle_hook",
            )
        except Exception:
            pass


def _on_post_llm_call(**kwargs: Any) -> None:
    session_id = str(kwargs.get("session_id") or "")
    if not session_id:
        return
    turn_rec = _ACTIVE_TURNS.get(session_id)
    if turn_rec is None:
        return
    resp = kwargs.get("assistant_response")
    if isinstance(resp, str) and resp:
        turn_rec["assistant_response"] = resp
    if kwargs.get("model"):
        turn_rec["model"] = str(kwargs["model"])


def _on_session_end(**kwargs: Any) -> None:
    engine, firewall = _load_core()
    if firewall.control_env_policy() is not None:
        return
    session_id = str(kwargs.get("session_id") or "")
    if not session_id:
        return
    turn_rec = _ACTIVE_TURNS.pop(session_id, None) or {}
    completed = bool(kwargs.get("completed", True)) and not bool(kwargs.get("interrupted", False))
    try:
        engine.turn_end(
            harness="hermes",
            session_id=session_id,
            assistant_response=str(turn_rec.get("assistant_response") or ""),
            tool_calls=list(turn_rec.get("tool_calls") or []),
            model=str(kwargs.get("model") or turn_rec.get("model") or "") or None,
            completed=completed,
        )
    except Exception:
        pass


def register(ctx: Any) -> None:
    """Register all declared lifecycle hooks on Hermes PluginContext."""
    ctx.register_hook("pre_llm_call", _on_pre_llm_call)
    ctx.register_hook("pre_tool_call", _on_pre_tool_call)
    ctx.register_hook("post_tool_call", _on_post_tool_call)
    ctx.register_hook("on_skill_lifecycle", _on_skill_lifecycle)
    ctx.register_hook("post_llm_call", _on_post_llm_call)
    ctx.register_hook("on_session_end", _on_session_end)
