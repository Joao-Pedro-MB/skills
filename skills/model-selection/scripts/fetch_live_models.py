#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Fetch live LLM specs, pricing, reasoning controls, and benchmarks via OpenRouter.

Queries OpenRouter's public unauthenticated endpoints to inspect current models,
long-context pricing cliffs, reasoning effort parameters, Artificial Analysis
indexes, and per-provider open-weight price and quantization spreads.

Exit codes:
  0  Success
  2  Invalid arguments or filter combination
  3  Network or API error
  4  Requested model not found (endpoints mode)
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import statistics
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

CATALOG_URL = "https://openrouter.ai/api/v1/models"
ENDPOINTS_URL_TEMPLATE = "https://openrouter.ai/api/v1/models/{model_id}/endpoints"
CACHE_PATH = Path(tempfile.gettempdir()) / "model_selection_openrouter_cache.json"

AA_SORT_FIELDS = {
    "intelligence_index",
    "engineering_index",
    "finance_and_accounting_index",
    "legal_index",
    "healthcare_and_medical_index",
    "cyber_index",
    "multilingual_index",
    "strategy_and_ops_index",
    "economics_index",
    "decision_index",
    "openness_index",
}
ALL_SORT_FIELDS = sorted(AA_SORT_FIELDS | {"prompt_price", "completion_price", "created"})
TRACKED_CAPABILITIES = ("tools", "structured_outputs", "reasoning_effort", "response_format")


def eprint(msg: str) -> None:
    print(msg, file=sys.stderr)


def parse_price_per_1m(raw: Any) -> float | None:
    """Convert per-token string/number price to USD per 1M tokens; None for invalid/negative."""
    if raw is None or raw == "":
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    if val < 0:
        return None
    return round(val * 1_000_000.0, 6)


def fetch_json(url: str, timeout: float = 15.0) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "model-selection-skill/1.0",
            "Accept": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            eprint(f"Error: HTTP 404 from {url}")
            sys.exit(4)
        eprint(f"Error: HTTP {exc.code} fetching {url}: {exc.reason}")
        sys.exit(3)
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
        eprint(f"Error: failed to fetch {url}: {exc}")
        sys.exit(3)


def load_catalog(ttl_seconds: int, no_cache: bool) -> list[dict[str, Any]]:
    now = time.time()
    if not no_cache and ttl_seconds > 0 and CACHE_PATH.exists():
        age = now - CACHE_PATH.stat().st_mtime
        if age <= ttl_seconds:
            try:
                cached = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
                if isinstance(cached, dict) and isinstance(cached.get("data"), list):
                    eprint(f"Loaded {len(cached['data'])} models from cache (age: {int(age)}s).")
                    return cached["data"]
            except (OSError, json.JSONDecodeError):
                pass

    eprint(f"Fetching live model catalog from {CATALOG_URL} ...")
    payload = fetch_json(CATALOG_URL)
    models = payload.get("data")
    if not isinstance(models, list):
        eprint("Error: unexpected OpenRouter API response shape (missing 'data' list).")
        sys.exit(3)

    if ttl_seconds > 0:
        try:
            CACHE_PATH.write_text(json.dumps(payload), encoding="utf-8")
        except OSError as exc:
            eprint(f"Warning: could not write cache {CACHE_PATH}: {exc}")
    eprint(f"Fetched {len(models)} live models.")
    return models


def normalize_model(raw: dict[str, Any]) -> dict[str, Any]:
    pricing = raw.get("pricing") or {}
    raw_overrides = pricing.get("overrides") or []
    overrides = []
    if isinstance(raw_overrides, list):
        for ov in raw_overrides:
            if not isinstance(ov, dict):
                continue
            overrides.append(
                {
                    "min_prompt_tokens": ov.get("min_prompt_tokens"),
                    "prompt": parse_price_per_1m(ov.get("prompt")),
                    "completion": parse_price_per_1m(ov.get("completion")),
                    "cache_read": parse_price_per_1m(ov.get("input_cache_read")),
                    "cache_write": parse_price_per_1m(ov.get("input_cache_write")),
                }
            )

    created_ts = raw.get("created")
    created_date = None
    if isinstance(created_ts, (int, float)) and created_ts > 0:
        created_date = dt.datetime.fromtimestamp(created_ts, tz=dt.timezone.utc).strftime("%Y-%m-%d")

    reasoning_raw = raw.get("reasoning")
    reasoning_info = None
    if isinstance(reasoning_raw, dict):
        reasoning_info = {
            "supported_efforts": reasoning_raw.get("supported_efforts") or [],
            "default_effort": reasoning_raw.get("default_effort"),
            "mandatory": reasoning_raw.get("mandatory"),
        }

    supported_params = raw.get("supported_parameters") or []
    if not isinstance(supported_params, list):
        supported_params = []
    capabilities = [c for c in TRACKED_CAPABILITIES if c in supported_params]

    arch = raw.get("architecture") or {}
    benchmarks = raw.get("benchmarks") or {}
    aa_raw = benchmarks.get("artificial_analysis") or {}
    aa_clean = {
        k: v
        for k, v in aa_raw.items()
        if isinstance(aa_raw, dict) and v is not None
    }

    design_arena_raw = benchmarks.get("design_arena")
    design_arena = None
    if isinstance(design_arena_raw, list) and design_arena_raw:
        design_arena = [
            {
                "arena": item.get("arena"),
                "category": item.get("category"),
                "elo": item.get("elo"),
                "rank": item.get("rank"),
            }
            for item in design_arena_raw
            if isinstance(item, dict)
        ]

    return {
        "id": raw.get("id"),
        "name": raw.get("name"),
        "is_open_weight": raw.get("is_open_weight"),
        "created_ts": created_ts,
        "created_date": created_date,
        "expiration_date": raw.get("expiration_date"),
        "context_length": raw.get("context_length"),
        "pricing_per_1m": {
            "prompt": parse_price_per_1m(pricing.get("prompt")),
            "completion": parse_price_per_1m(pricing.get("completion")),
            "cache_read": parse_price_per_1m(pricing.get("input_cache_read")),
            "cache_write": parse_price_per_1m(pricing.get("input_cache_write")),
            "long_context_overrides": overrides,
        },
        "reasoning": reasoning_info,
        "capabilities": capabilities,
        "input_modalities": arch.get("input_modalities") or [],
        "output_modalities": arch.get("output_modalities") or [],
        "artificial_analysis": aa_clean,
        "design_arena": design_arena,
        "_has_reasoning": bool(
            reasoning_info
            or "reasoning" in supported_params
            or "reasoning_effort" in supported_params
        ),
        "_supported_params": supported_params,
    }


def inspect_endpoints(model_id: str, limit: int) -> dict[str, Any]:
    encoded_id = "/".join(urllib.parse.quote(part, safe="") for part in model_id.split("/"))
    url = ENDPOINTS_URL_TEMPLATE.format(model_id=encoded_id)
    eprint(f"Fetching live provider endpoints from {url} ...")
    payload = fetch_json(url)
    data = payload.get("data") or {}
    endpoints = data.get("endpoints") or []
    if not isinstance(endpoints, list):
        eprint("Error: unexpected endpoints response shape.")
        sys.exit(3)

    parsed = []
    prompt_prices: list[float] = []
    completion_prices: list[float] = []
    quantizations: set[str] = set()

    for ep in endpoints:
        if not isinstance(ep, dict):
            continue
        pr = ep.get("pricing") or {}
        p_in = parse_price_per_1m(pr.get("prompt"))
        p_out = parse_price_per_1m(pr.get("completion"))
        p_cache = parse_price_per_1m(pr.get("input_cache_read"))
        quant = ep.get("quantization")
        if p_in is not None:
            prompt_prices.append(p_in)
        if p_out is not None:
            completion_prices.append(p_out)
        if quant:
            quantizations.add(str(quant))
        parsed.append(
            {
                "provider_name": ep.get("provider_name"),
                "tag": ep.get("tag"),
                "quantization": quant,
                "context_length": ep.get("context_length"),
                "max_completion_tokens": ep.get("max_completion_tokens"),
                "pricing_per_1m": {
                    "prompt": p_in,
                    "completion": p_out,
                    "cache_read": p_cache,
                },
                "supports_implicit_caching": ep.get("supports_implicit_caching"),
                "uptime_last_1d": ep.get("uptime_last_1d"),
                "status": ep.get("status"),
            }
        )

    parsed.sort(
        key=lambda x: (
            x["pricing_per_1m"]["completion"] is None,
            x["pricing_per_1m"]["completion"] if x["pricing_per_1m"]["completion"] is not None else float("inf"),
        )
    )

    def summarize_prices(vals: list[float]) -> dict[str, Any]:
        if not vals:
            return {"min": None, "median": None, "max": None, "spread_ratio": None}
        lo, hi = min(vals), max(vals)
        ratio = round(hi / lo, 2) if lo > 0 else None
        return {
            "min": round(lo, 6),
            "median": round(statistics.median(vals), 6),
            "max": round(hi, 6),
            "spread_ratio": ratio,
        }

    cheapest_quant = parsed[0]["quantization"] if parsed else None
    low_bit_warning = bool(
        cheapest_quant and any(tok in str(cheapest_quant).lower() for tok in ("int4", "fp4", "int3", "q4", "q3"))
    )
    if low_bit_warning:
        eprint(
            f"Warning: cheapest endpoint for {model_id} uses low-bit quantization ({cheapest_quant}). "
            "Verify reasoning accuracy and long-context recall on this exact checkpoint before selecting."
        )

    shown = parsed if limit == 0 else parsed[:limit]
    return {
        "model_id": model_id,
        "provider_count": len(parsed),
        "prompt_price_per_1m_summary": summarize_prices(prompt_prices),
        "completion_price_per_1m_summary": summarize_prices(completion_prices),
        "quantizations_observed": sorted(quantizations),
        "cheapest_endpoint_low_bit_warning": low_bit_warning,
        "endpoints_returned": len(shown),
        "endpoints": shown,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fetch live LLM specs, pricing, reasoning controls, and benchmarks from OpenRouter.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python3 scripts/fetch_live_models.py --require-tools --require-reasoning --limit 10\n"
            "  python3 scripts/fetch_live_models.py --open-weight --min-context 128000 --sort-by engineering_index\n"
            "  python3 scripts/fetch_live_models.py --search claude,gpt-6,gemini-4 --limit 15\n"
            "  python3 scripts/fetch_live_models.py --endpoints moonshotai/kimi-k3.1-pro\n\n"
            "Exit codes: 0=ok, 2=invalid arguments, 3=network/API error, 4=model not found."
        ),
    )
    parser.add_argument(
        "--endpoints",
        metavar="MODEL_ID",
        help="Inspect live hosting providers, price spread, and quantization for a single OpenRouter model ID.",
    )
    parser.add_argument(
        "--search",
        action="append",
        default=[],
        help="Case-insensitive substring filter on model id or name (repeatable or comma-separated).",
    )
    weight_group = parser.add_mutually_exclusive_group()
    weight_group.add_argument("--open-weight", action="store_true", help="Include only open-weight models.")
    weight_group.add_argument("--closed-only", action="store_true", help="Include only closed-weight API models.")
    parser.add_argument("--min-context", type=int, default=0, help="Minimum context_length in tokens.")
    parser.add_argument("--require-tools", action="store_true", help="Require tool/function calling support.")
    parser.add_argument(
        "--require-structured-outputs",
        action="store_true",
        help="Require structured_outputs parameter support.",
    )
    parser.add_argument(
        "--require-reasoning",
        action="store_true",
        help="Require reasoning / thinking support.",
    )
    parser.add_argument(
        "--input-modality",
        help="Require an input modality (e.g., image, audio, file, video).",
    )
    parser.add_argument(
        "--max-age-days",
        type=int,
        default=0,
        help="Only include models created within the last N days (0 disables filter).",
    )
    parser.add_argument(
        "--include-batch",
        action="store_true",
        help="Include ':batch' duplicate entries (excluded by default).",
    )
    parser.add_argument(
        "--sort-by",
        choices=ALL_SORT_FIELDS,
        default="intelligence_index",
        help="Sort order (default: intelligence_index descending, fallback to created).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=15,
        help="Max results to return (default: 15; 0 returns all matches).",
    )
    parser.add_argument("--offset", type=int, default=0, help="Offset for pagination (default: 0).")
    parser.add_argument(
        "--cache-ttl-seconds",
        type=int,
        default=3600,
        help="Catalog cache TTL in seconds (default: 3600; 0 disables writing cache).",
    )
    parser.add_argument("--no-cache", action="store_true", help="Bypass local catalog cache.")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if args.limit < 0 or args.offset < 0 or args.min_context < 0 or args.max_age_days < 0:
        eprint("Error: --limit, --offset, --min-context, and --max-age-days must be >= 0.")
        return 2

    if args.endpoints:
        result = inspect_endpoints(args.endpoints.strip(), args.limit)
        print(json.dumps(result, indent=2))
        return 0

    raw_models = load_catalog(args.cache_ttl_seconds, args.no_cache)
    models = [normalize_model(m) for m in raw_models if isinstance(m, dict)]

    search_terms: list[str] = []
    for entry in args.search:
        for part in entry.split(","):
            term = part.strip().lower()
            if term:
                search_terms.append(term)

    now_ts = time.time()
    filtered: list[dict[str, Any]] = []
    for m in models:
        mid = str(m.get("id") or "")
        name = str(m.get("name") or "")
        if not args.include_batch and mid.endswith(":batch"):
            continue
        if search_terms and not any(t in mid.lower() or t in name.lower() for t in search_terms):
            continue
        if args.open_weight and m.get("is_open_weight") is not True:
            continue
        if args.closed_only and m.get("is_open_weight") is not False:
            continue
        if args.min_context and (m.get("context_length") or 0) < args.min_context:
            continue
        if args.require_tools and "tools" not in m["_supported_params"]:
            continue
        if args.require_structured_outputs and "structured_outputs" not in m["_supported_params"]:
            continue
        if args.require_reasoning and not m["_has_reasoning"]:
            continue
        if args.input_modality:
            mods = [str(x).lower() for x in m.get("input_modalities") or []]
            if args.input_modality.strip().lower() not in mods:
                continue
        if args.max_age_days:
            cts = m.get("created_ts")
            if not isinstance(cts, (int, float)) or (now_ts - cts) > args.max_age_days * 86400:
                continue
        filtered.append(m)

    if args.sort_by in AA_SORT_FIELDS:
        filtered.sort(
            key=lambda m: (
                m["artificial_analysis"].get(args.sort_by) is not None,
                m["artificial_analysis"].get(args.sort_by) or -1.0,
                m.get("created_ts") or 0,
            ),
            reverse=True,
        )
    elif args.sort_by == "prompt_price":
        filtered.sort(
            key=lambda m: (
                m["pricing_per_1m"]["prompt"] is None,
                m["pricing_per_1m"]["prompt"] if m["pricing_per_1m"]["prompt"] is not None else float("inf"),
            )
        )
    elif args.sort_by == "completion_price":
        filtered.sort(
            key=lambda m: (
                m["pricing_per_1m"]["completion"] is None,
                m["pricing_per_1m"]["completion"] if m["pricing_per_1m"]["completion"] is not None else float("inf"),
            )
        )
    elif args.sort_by == "created":
        filtered.sort(key=lambda m: m.get("created_ts") or 0, reverse=True)

    total_matches = len(filtered)
    sliced = filtered[args.offset :] if args.limit == 0 else filtered[args.offset : args.offset + args.limit]
    public_rows = []
    for m in sliced:
        row = {k: v for k, v in m.items() if not k.startswith("_") and k != "created_ts"}
        public_rows.append(row)

    output = {
        "fetched_at_utc": dt.datetime.now(tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": CATALOG_URL,
        "sort_by": args.sort_by,
        "total_matches": total_matches,
        "offset": args.offset,
        "returned": len(public_rows),
        "models": public_rows,
    }
    print(json.dumps(output, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
