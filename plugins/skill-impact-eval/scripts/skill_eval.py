#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Unified CLI for skill-impact-eval (Claude Code, OpenCode, and Hermes).

Subcommands:
  config                 View or update evaluation configuration
  status                 Show data directory, budget ledger, and pair counts
  pairs                  List collected counterfactual pairs
  run-queued             Execute any deferred/queued control forks
  prepare-blind          Export scrubbed blind AB review bundle (separate sealed key)
  record-judgment        Record human or agent blind judgment against sealed key
  judge                  Run automated bidirectional AB/BA LLM judge on completed pairs
  report                 Compute clustered paired CIs, McNemar p-values, CST, and verdicts
  doctor                 Verify harness binaries, manifests, and methodology invariants
  simulate-methodology   Run Monte Carlo proof comparing naive vs. fixed methodology

Exit codes:
  0  Success
  1  Check failed or error
  2  Invalid arguments
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

PLUGIN_ROOT = Path(__file__).resolve().parent.parent
if str(PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(PLUGIN_ROOT))

from core.config import get_data_dir, load_budget_ledger, load_config, save_config
from core.engine import (
    execute_control_pair,
    finalize_control_pair,
    list_pairs,
    load_pair,
    record_skill,
    record_tool,
    save_pair,
    turn_end,
    turn_start,
)
from core.stats_and_judge import (
    compute_skill_report,
    prepare_blind_bundle,
    resolve_ab_ba_judgments,
    run_bidirectional_judge,
    simulate_methodology,
)


def _read_stdin_json() -> dict[str, Any]:
    raw = sys.stdin.read()
    if not raw.strip():
        return {}
    obj = json.loads(raw)
    return obj if isinstance(obj, dict) else {}


def _out(data: Any, as_json: bool = True) -> None:
    if as_json:
        print(json.dumps(data, indent=2, sort_keys=True))
    else:
        print(data)


def cmd_config(args: argparse.Namespace) -> int:
    data_dir = get_data_dir(args.data_dir)
    updates: dict[str, Any] = {}
    if args.enable:
        updates["enabled"] = True
    if args.disable:
        updates["enabled"] = False
    if args.sample_rate is not None:
        updates["sample_rate"] = float(args.sample_rate)
    if args.shadow_sample_rate is not None:
        updates["shadow_sample_rate"] = float(args.shadow_sample_rate)
    if args.seed is not None:
        updates["seed"] = int(args.seed)
    if args.ablation_scope:
        updates["ablation_scope"] = args.ablation_scope
    if args.execution_mode:
        updates["execution_mode"] = args.execution_mode
    if args.cooldown_seconds is not None:
        updates["cooldown_seconds"] = int(args.cooldown_seconds)
    if args.max_daily_forks is not None:
        updates["max_daily_forks"] = int(args.max_daily_forks)
    if args.verify_cmd:
        updates["verify_commands"] = list(args.verify_cmd)

    cfg = save_config(updates, data_dir=data_dir) if updates else load_config(data_dir=data_dir)
    _out(cfg, True)
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    data_dir = get_data_dir(args.data_dir)
    cfg = load_config(data_dir=data_dir)
    ledger = load_budget_ledger(data_dir)
    pairs = list_pairs(data_dir=data_dir)
    counts: dict[str, int] = {}
    for p in pairs:
        st = str(p.get("status") or "unknown")
        counts[st] = counts.get(st, 0) + 1
    _out({
        "data_dir": str(data_dir),
        "enabled": cfg["enabled"],
        "sample_rate": cfg["sample_rate"],
        "shadow_sample_rate": cfg["shadow_sample_rate"],
        "execution_mode": cfg["execution_mode"],
        "ablation_scope": cfg["ablation_scope"],
        "pair_counts_by_status": counts,
        "total_pairs": len(pairs),
        "daily_counts": ledger["daily_counts"],
    }, True)
    return 0


def cmd_pairs(args: argparse.Namespace) -> int:
    pairs = list_pairs(data_dir=args.data_dir, status=args.status)
    rows = [
        {
            "pair_id": p.get("pair_id"),
            "status": p.get("status"),
            "harness": p.get("harness"),
            "skills_invoked": p.get("skills_invoked"),
            "invocation_mode": p.get("invocation_mode"),
            "contamination_passed": (p.get("contamination") or {}).get("passed"),
            "judged": p.get("judgment") is not None,
            "next_turn_user_signal": p.get("next_turn_user_signal"),
        }
        for p in pairs
    ]
    _out({"count": len(rows), "pairs": rows}, True)
    return 0


def cmd_run_queued(args: argparse.Namespace) -> int:
    queued = list_pairs(data_dir=args.data_dir, status="queued")
    results = []
    for p in queued:
        done = execute_control_pair(str(p["pair_id"]), data_dir=args.data_dir)
        results.append({"pair_id": done["pair_id"], "status": done.get("status")})
    _out({"ran": len(results), "results": results}, True)
    return 0


def cmd_prepare_blind(args: argparse.Namespace) -> int:
    data_dir = get_data_dir(args.data_dir)
    pair = load_pair(args.pair_id, data_dir=data_dir)
    bundle, key = prepare_blind_bundle(pair, seed=args.seed)
    pair_dir = data_dir / "pairs" / args.pair_id
    bundle_path = pair_dir / "blind_review.json"
    key_path = pair_dir / "blind_key.json"
    bundle_path.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
    key_path.write_text(json.dumps(key, indent=2) + "\n", encoding="utf-8")
    _out({
        "pair_id": args.pair_id,
        "blind_review_path": str(bundle_path),
        "blind_key_path": str(key_path),
        "bundle": bundle,
    }, True)
    return 0


def cmd_record_judgment(args: argparse.Namespace) -> int:
    data_dir = get_data_dir(args.data_dir)
    pair = load_pair(args.pair_id, data_dir=data_dir)
    key_path = data_dir / "pairs" / args.pair_id / "blind_key.json"
    if key_path.is_file():
        key = json.loads(key_path.read_text(encoding="utf-8"))
        arm_a = key["Candidate_A"]
        arm_b = key["Candidate_B"]
    else:
        arm_a, arm_b = "treatment", "control"

    pass1 = {
        "preference": args.preference,
        "A_quality": args.a_quality,
        "B_quality": args.b_quality,
        "A_completed": args.a_completed,
        "B_completed": args.b_completed,
        "rationale": args.rationale or "",
    }
    # If single blind human review without swap, mirror symmetrically for consistent resolution
    inv_pref = "B" if args.preference.upper() == "A" else ("A" if args.preference.upper() == "B" else "tie")
    pass2 = {
        "preference": inv_pref,
        "A_quality": args.b_quality,
        "B_quality": args.a_quality,
        "A_completed": args.b_completed,
        "B_completed": args.a_completed,
        "rationale": args.rationale or "",
    }
    resolved = resolve_ab_ba_judgments(pass1, pass2, arm_a_label=arm_a, arm_b_label=arm_b)
    if args.trigger_appropriate is not None:
        pair["trigger_appropriate"] = args.trigger_appropriate == "true"
    pair["judgment"] = resolved
    save_pair(pair, data_dir=data_dir)
    _out({"pair_id": args.pair_id, "judgment": resolved}, True)
    return 0


def cmd_judge(args: argparse.Namespace) -> int:
    data_dir = get_data_dir(args.data_dir)
    targets = [load_pair(args.pair_id, data_dir=data_dir)] if args.pair_id else list_pairs(data_dir=data_dir, status="completed")
    judged = []
    for pair in targets:
        if pair.get("judgment") is not None and not args.force:
            continue
        res = run_bidirectional_judge(
            pair,
            model=args.model,
            base_url=args.base_url,
            api_key_env=args.api_key_env,
        )
        pair["judgment"] = res
        save_pair(pair, data_dir=data_dir)
        judged.append({"pair_id": pair["pair_id"], "winner": res["winner"], "swap_consistent": res["swap_consistent"]})
    _out({"judged": len(judged), "results": judged}, True)
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    data_dir = get_data_dir(args.data_dir)
    cfg = load_config(data_dir=data_dir)
    pairs = list_pairs(data_dir=data_dir)
    min_eff = args.min_effective_sample if args.min_effective_sample is not None else cfg["min_effective_sample"]
    rep = compute_skill_report(pairs, min_effective_sample=min_eff)
    _out(rep, True)
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    data_dir = get_data_dir(args.data_dir)
    harnesses = {
        "claude": shutil.which("claude"),
        "opencode": shutil.which("opencode"),
        "hermes": shutil.which("hermes"),
        "git": shutil.which("git"),
        "node": shutil.which("node"),
    }
    files_ok = {
        "claude_manifest": (PLUGIN_ROOT / ".claude-plugin" / "plugin.json").is_file(),
        "claude_hooks": (PLUGIN_ROOT / "hooks" / "hooks.json").is_file(),
        "opencode_plugin": (PLUGIN_ROOT / "opencode" / "index.js").is_file(),
        "hermes_manifest": (PLUGIN_ROOT / "hermes" / "plugin.yaml").is_file(),
        "hermes_plugin": (PLUGIN_ROOT / "hermes" / "__init__.py").is_file(),
        "methodology_doc": (PLUGIN_ROOT / "docs" / "METHODOLOGY.md").is_file(),
    }
    ok = all(files_ok.values()) and bool(harnesses["git"])
    _out({
        "ok": ok,
        "plugin_root": str(PLUGIN_ROOT),
        "data_dir": str(data_dir),
        "harnesses": harnesses,
        "files": files_ok,
    }, True)
    return 0 if ok else 1


def cmd_simulate_methodology(args: argparse.Namespace) -> int:
    res = simulate_methodology(seed=args.seed)
    _out(res, True)
    return 0


def _cmd_internal(args: argparse.Namespace) -> int:
    data_dir = get_data_dir(args.data_dir)
    if args.cmd == "_run-pair":
        done = execute_control_pair(args.pair_id, data_dir=data_dir)
        _out({"ok": True, "pair_id": done["pair_id"], "status": done.get("status")}, True)
        return 0

    payload = _read_stdin_json()
    if args.cmd == "_turn-start":
        res = turn_start(
            harness=str(payload.get("harness") or "opencode"),
            session_id=str(payload.get("session_id") or ""),
            cwd=str(payload.get("cwd") or "."),
            prompt=str(payload.get("prompt") or ""),
            transcript_path=payload.get("transcript_path"),
            pre_turn_messages=payload.get("pre_turn_messages"),
            trigger_message_id=payload.get("trigger_message_id"),
            explicit_skills=payload.get("explicit_skills"),
            model=payload.get("model"),
            data_dir=data_dir,
        )
        _out(res, True)
        return 0
    if args.cmd == "_record-skill":
        res = record_skill(
            harness=str(payload.get("harness") or "opencode"),
            session_id=str(payload.get("session_id") or ""),
            skill_name=str(payload.get("skill_name") or ""),
            invocation_mode=str(payload.get("invocation_mode") or "autonomous_tool"),
            data_dir=data_dir,
        )
        _out(res, True)
        return 0
    if args.cmd == "_record-tool":
        res = record_tool(
            harness=str(payload.get("harness") or "opencode"),
            session_id=str(payload.get("session_id") or ""),
            tool_name=str(payload.get("tool_name") or ""),
            tool_input=payload.get("tool_input"),
            data_dir=data_dir,
        )
        _out(res, True)
        return 0
    if args.cmd == "_turn-end":
        res = turn_end(
            harness=str(payload.get("harness") or "opencode"),
            session_id=str(payload.get("session_id") or ""),
            assistant_response=str(payload.get("assistant_response") or ""),
            tool_calls=payload.get("tool_calls"),
            tokens=payload.get("tokens"),
            cost_usd=float(payload.get("cost_usd") or 0.0),
            model=payload.get("model"),
            transcript_path=payload.get("transcript_path"),
            completed=bool(payload.get("completed", True)),
            defer_runner=bool(payload.get("defer_runner", False)),
            data_dir=data_dir,
        )
        _out(res, True)
        return 0
    if args.cmd == "_finalize-control":
        done = finalize_control_pair(
            pair_id=str(payload["pair_id"]),
            control_result=dict(payload.get("control_result") or {}),
            data_dir=data_dir,
        )
        _out({"ok": True, "pair_id": done["pair_id"], "status": done.get("status")}, True)
        return 0
    return 2


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Counterfactual skill impact evaluation CLI.")
    p.add_argument("--data-dir", default=None, help="Override data storage directory.")
    sub = p.add_subparsers(dest="cmd", required=True)

    pc = sub.add_parser("config", help="View or update evaluation configuration.")
    pc.add_argument("--enable", action="store_true")
    pc.add_argument("--disable", action="store_true")
    pc.add_argument("--sample-rate", type=float)
    pc.add_argument("--shadow-sample-rate", type=float)
    pc.add_argument("--seed", type=int)
    pc.add_argument("--ablation-scope", choices=["target_skills", "all_skills"])
    pc.add_argument("--execution-mode", choices=["background", "sync", "deferred"])
    pc.add_argument("--cooldown-seconds", type=int)
    pc.add_argument("--max-daily-forks", type=int)
    pc.add_argument("--verify-cmd", action="append", help="Deterministic verification command (repeatable).")
    pc.set_defaults(func=cmd_config)

    ps = sub.add_parser("status", help="Show evaluator status and pair counts.")
    ps.set_defaults(func=cmd_status)

    pl = sub.add_parser("pairs", help="List recorded pairs.")
    pl.add_argument("--status", default=None)
    pl.set_defaults(func=cmd_pairs)

    pq = sub.add_parser("run-queued", help="Execute queued/deferred control forks.")
    pq.set_defaults(func=cmd_run_queued)

    pb = sub.add_parser("prepare-blind", help="Export scrubbed blind review bundle for a pair.")
    pb.add_argument("pair_id")
    pb.add_argument("--seed", type=int, default=None)
    pb.set_defaults(func=cmd_prepare_blind)

    prj = sub.add_parser("record-judgment", help="Record blind judgment for a pair.")
    prj.add_argument("pair_id")
    prj.add_argument("--preference", required=True, choices=["A", "B", "tie"])
    prj.add_argument("--a-quality", type=float, required=True)
    prj.add_argument("--b-quality", type=float, required=True)
    prj.add_argument("--a-completed", type=int, choices=[0, 1], required=True)
    prj.add_argument("--b-completed", type=int, choices=[0, 1], required=True)
    prj.add_argument("--trigger-appropriate", choices=["true", "false"], default=None)
    prj.add_argument("--rationale", default="")
    prj.set_defaults(func=cmd_record_judgment)

    pj = sub.add_parser("judge", help="Run automated bidirectional AB/BA judge.")
    pj.add_argument("--pair-id", default=None)
    pj.add_argument("--model", default="gpt-4o-mini")
    pj.add_argument("--base-url", default=None)
    pj.add_argument("--api-key-env", default="OPENAI_API_KEY")
    pj.add_argument("--force", action="store_true")
    pj.set_defaults(func=cmd_judge)

    pr = sub.add_parser("report", help="Generate statistical impact report and skill verdicts.")
    pr.add_argument("--min-effective-sample", type=int, default=None)
    pr.set_defaults(func=cmd_report)

    pd = sub.add_parser("doctor", help="Check harness binaries and plugin integrity.")
    pd.add_argument("--json", action="store_true", help="Emit JSON output (default).")
    pd.set_defaults(func=cmd_doctor)

    pm = sub.add_parser("simulate-methodology", help="Run naive vs. fixed methodology Monte Carlo proof.")
    pm.add_argument("--seed", type=int, default=2026)
    pm.add_argument("--json", action="store_true", help="Emit JSON output (default).")
    pm.set_defaults(func=cmd_simulate_methodology)

    # Internal hook bridge commands
    for internal in ("_turn-start", "_record-skill", "_record-tool", "_turn-end", "_finalize-control"):
        pi = sub.add_parser(internal)
        pi.set_defaults(func=_cmd_internal)

    prp = sub.add_parser("_run-pair")
    prp.add_argument("pair_id")
    prp.set_defaults(func=_cmd_internal)

    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
