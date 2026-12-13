"""Configuration, deterministic/crypto sampling, cooldowns, and budget controls."""

from __future__ import annotations

import hashlib
import json
import os
import random
import time
from pathlib import Path
from typing import Any

DEFAULT_CONFIG: dict[str, Any] = {
    "enabled": True,
    "sample_rate": 0.25,
    "shadow_sample_rate": 0.0,
    "seed": None,
    "ablation_scope": "target_skills",
    "replicates": 1,
    "cooldown_seconds": 60,
    "max_daily_forks": 25,
    "execution_mode": "background",
    "verify_commands": [],
    "block_external_side_effects": True,
    "include_skills": [],
    "exclude_skills": ["skill-impact-eval"],
    "control_timeout_seconds": 300,
    "per_skill_rates": {},
    "min_effective_sample": 10,
}


def get_data_dir(override: str | Path | None = None) -> Path:
    """Resolve persistent storage root for staging, pairs, ledger, and config."""
    if override:
        base = Path(override).expanduser().resolve()
    elif os.environ.get("SKILL_EVAL_DATA_DIR"):
        base = Path(os.environ["SKILL_EVAL_DATA_DIR"]).expanduser().resolve()
    else:
        xdg = os.environ.get("XDG_DATA_HOME")
        if xdg:
            base = Path(xdg).expanduser().resolve() / "skill-impact-eval"
        else:
            base = Path.home() / ".local" / "share" / "skill-impact-eval"
    base.mkdir(parents=True, exist_ok=True)
    return base


def _read_json_file(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def load_config(cwd: str | Path | None = None, data_dir: str | Path | None = None) -> dict[str, Any]:
    """Load merged config: defaults < global data_dir/config.json < project .skill-eval.json < env."""
    cfg = dict(DEFAULT_CONFIG)
    root = get_data_dir(data_dir)
    cfg.update(_read_json_file(root / "config.json"))

    if cwd:
        cur = Path(cwd).expanduser().resolve()
        for parent in [cur, *cur.parents]:
            proj_cfg = parent / ".skill-eval.json"
            if proj_cfg.is_file():
                cfg.update(_read_json_file(proj_cfg))
                break

    if os.environ.get("SKILL_EVAL_DISABLED", "").strip().lower() in ("1", "true", "yes"):
        cfg["enabled"] = False
    if os.environ.get("SKILL_EVAL_SAMPLE_RATE"):
        try:
            cfg["sample_rate"] = float(os.environ["SKILL_EVAL_SAMPLE_RATE"])
        except ValueError:
            pass
    if os.environ.get("SKILL_EVAL_SHADOW_SAMPLE_RATE"):
        try:
            cfg["shadow_sample_rate"] = float(os.environ["SKILL_EVAL_SHADOW_SAMPLE_RATE"])
        except ValueError:
            pass
    if os.environ.get("SKILL_EVAL_SEED"):
        try:
            cfg["seed"] = int(os.environ["SKILL_EVAL_SEED"])
        except ValueError:
            pass
    if os.environ.get("SKILL_EVAL_EXECUTION_MODE") in ("background", "sync", "deferred"):
        cfg["execution_mode"] = os.environ["SKILL_EVAL_EXECUTION_MODE"]
    if os.environ.get("SKILL_EVAL_ABLATION_SCOPE") in ("target_skills", "all_skills"):
        cfg["ablation_scope"] = os.environ["SKILL_EVAL_ABLATION_SCOPE"]
    if os.environ.get("SKILL_EVAL_COOLDOWN_SECONDS"):
        try:
            cfg["cooldown_seconds"] = int(os.environ["SKILL_EVAL_COOLDOWN_SECONDS"])
        except ValueError:
            pass

    cfg["sample_rate"] = max(0.0, min(1.0, float(cfg.get("sample_rate", 0.25))))
    cfg["shadow_sample_rate"] = max(0.0, min(1.0, float(cfg.get("shadow_sample_rate", 0.0))))
    cfg["replicates"] = max(1, int(cfg.get("replicates", 1)))
    cfg["cooldown_seconds"] = max(0, int(cfg.get("cooldown_seconds", 60)))
    cfg["max_daily_forks"] = max(0, int(cfg.get("max_daily_forks", 25)))
    cfg["min_effective_sample"] = max(2, int(cfg.get("min_effective_sample", 10)))
    return cfg


def save_config(updates: dict[str, Any], data_dir: str | Path | None = None) -> dict[str, Any]:
    """Persist configuration updates to data_dir/config.json."""
    root = get_data_dir(data_dir)
    path = root / "config.json"
    current = _read_json_file(path)
    current.update(updates)
    path.write_text(json.dumps(current, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return load_config(data_dir=root)


def _ledger_path(data_dir: Path) -> Path:
    return data_dir / "budget_ledger.json"


def load_budget_ledger(data_dir: Path) -> dict[str, Any]:
    data = _read_json_file(_ledger_path(data_dir))
    return {
        "daily_counts": data.get("daily_counts", {}),
        "session_last_fork": data.get("session_last_fork", {}),
    }


def record_fork_in_ledger(data_dir: Path, session_id: str, now: float | None = None) -> None:
    ts = time.time() if now is None else now
    day_key = time.strftime("%Y-%m-%d", time.gmtime(ts))
    ledger = load_budget_ledger(data_dir)
    daily = ledger["daily_counts"]
    daily[day_key] = int(daily.get(day_key, 0)) + 1
    ledger["session_last_fork"][session_id] = ts
    _ledger_path(data_dir).write_text(json.dumps(ledger, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _deterministic_draw(seed: int, session_id: str, turn_id: str) -> float:
    digest = hashlib.sha256(f"{seed}:{session_id}:{turn_id}".encode("utf-8")).digest()
    val = int.from_bytes(digest[:8], "big")
    return val / float(1 << 64)


def resolve_rate_for_skills(cfg: dict[str, Any], skills: list[str], is_shadow: bool) -> float:
    if is_shadow:
        return float(cfg.get("shadow_sample_rate", 0.0))
    per_skill = cfg.get("per_skill_rates") or {}
    rates = [float(per_skill[s]) for s in skills if s in per_skill]
    if rates:
        return max(0.0, min(1.0, max(rates)))
    return float(cfg.get("sample_rate", 0.25))


def should_sample_turn(
    cfg: dict[str, Any],
    data_dir: Path,
    session_id: str,
    turn_id: str,
    skills: list[str],
    is_shadow: bool = False,
    now: float | None = None,
) -> tuple[bool, float, str]:
    """Decide whether to fork a turn, returning (sampled, inclusion_probability, reason)."""
    if not cfg.get("enabled", True):
        return False, 0.0, "disabled"

    rate = resolve_rate_for_skills(cfg, skills, is_shadow=is_shadow)
    if rate <= 0.0:
        return False, 0.0, "zero_sample_rate"

    ts = time.time() if now is None else now
    day_key = time.strftime("%Y-%m-%d", time.gmtime(ts))
    ledger = load_budget_ledger(data_dir)

    max_daily = int(cfg.get("max_daily_forks", 25))
    if max_daily > 0 and int(ledger["daily_counts"].get(day_key, 0)) >= max_daily:
        return False, rate, "daily_budget_exhausted"

    cooldown = int(cfg.get("cooldown_seconds", 60))
    last_ts = ledger["session_last_fork"].get(session_id)
    if cooldown > 0 and isinstance(last_ts, (int, float)) and (ts - last_ts) < cooldown:
        return False, rate, "session_cooldown_active"

    if rate >= 1.0:
        return True, 1.0, "sampled"

    seed = cfg.get("seed")
    if seed is not None:
        u = _deterministic_draw(int(seed), session_id, turn_id)
    else:
        u = random.SystemRandom().random()

    if u < rate:
        return True, rate, "sampled"
    return False, rate, "not_sampled"
