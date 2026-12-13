#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Fetch live LLM specs, pricing, reasoning controls, and benchmarks with provider/contract overrides.

Queries OpenRouter's public unauthenticated catalog for live public model capabilities,
effort controls, and Artificial Analysis benchmarks, and optionally scopes or overlays:
  - Environment/workspace provider discovery (--discover-env, reads env var names only)
  - Provider prefix filtering (--provider anthropic,google)
  - Inline contract price overrides (--price-override "sonnet=2/10" --only-overridden)
  - Corporate catalog/rate-card files (--catalog-overrides file.json or MODEL_SELECTION_CATALOG)
  - Live OpenAI-compatible or LiteLLM gateway discovery (--gateway-url + --gateway-api-key-env)

Exit codes:
  0  Success
  2  Invalid arguments, malformed override file, or missing gateway key env var
  3  Network or API error
  4  Requested model not found (endpoints mode)
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import fnmatch
import json
import os
import re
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

PROVIDER_ALIASES = {
    "claude": "anthropic",
    "gemini": "google",
    "vertex": "google",
    "glm": "z-ai",
    "zhipu": "z-ai",
    "kimi": "moonshotai",
    "moonshot": "moonshotai",
    "llama": "meta-llama",
    "meta": "meta-llama",
    "grok": "x-ai",
}

ENV_PROVIDER_MAP = {
    "anthropic": ("ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL"),
    "openai": ("OPENAI_API_KEY", "OPENAI_BASE_URL"),
    "google": ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GOOGLE_GENAI_USE_VERTEXAI", "VERTEX_PROJECT"),
    "openrouter": ("OPENROUTER_API_KEY",),
    "aws_bedrock": ("AWS_BEARER_TOKEN_BEDROCK", "BEDROCK_AWS_REGION"),
    "azure_openai": ("AZURE_OPENAI_API_KEY", "AZURE_OPENAI_ENDPOINT"),
    "gateway": ("LITELLM_PROXY_URL", "LITELLM_BASE_URL", "PORTKEY_API_KEY", "HELICONE_API_KEY"),
}
NON_SECRET_ENV_VARS = (
    "OPENAI_BASE_URL",
    "ANTHROPIC_BASE_URL",
    "AZURE_OPENAI_ENDPOINT",
    "LITELLM_PROXY_URL",
    "LITELLM_BASE_URL",
    "GOOGLE_GENAI_USE_VERTEXAI",
    "BEDROCK_AWS_REGION",
    "MODEL_SELECTION_CATALOG",
)
DISCOVERY_CONFIG_CANDIDATES = (
    ".model-selection.json",
    "model-catalog.json",
    "litellm_config.yaml",
    "litellm.yaml",
    ".agents/.model-selection.json",
    ".claude/.model-selection.json",
    "config/.model-selection.json",
    "config/model-catalog.json",
    "config/litellm_config.yaml",
)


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


def parse_float_or_none(raw: Any) -> float | None:
    if raw is None or raw == "":
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    if val < 0:
        return None
    return round(val, 6)


def fetch_json(url: str, headers: dict[str, str] | None = None, timeout: float = 15.0) -> Any:
    req_headers = {
        "User-Agent": "model-selection-skill/1.1",
        "Accept": "application/json",
    }
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, headers=req_headers)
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


def discover_environment(cwd: Path) -> dict[str, Any]:
    """Read-only scan of env var NAMES and non-secret workspace files (never reads secret values)."""
    env_keys = set(os.environ.keys())
    detected_signals: dict[str, list[str]] = {}
    for provider, var_names in ENV_PROVIDER_MAP.items():
        present = [v for v in var_names if v in env_keys]
        if present:
            detected_signals[provider] = present

    non_secret_endpoints = {
        v: os.environ[v]
        for v in NON_SECRET_ENV_VARS
        if v in env_keys and os.environ.get(v, "").strip()
    }

    catalog_files: list[str] = []
    gateway_config_files: list[str] = []
    env_example_provider_vars: list[str] = []

    env_catalog = os.environ.get("MODEL_SELECTION_CATALOG", "").strip()
    if env_catalog:
        catalog_files.append(env_catalog)

    for rel in DISCOVERY_CONFIG_CANDIDATES:
        candidate = cwd / rel
        if candidate.is_file():
            if candidate.suffix == ".json":
                catalog_files.append(str(candidate))
            else:
                gateway_config_files.append(str(candidate))

    env_example = cwd / ".env.example"
    if env_example.is_file():
        all_known = {v for vars_tuple in ENV_PROVIDER_MAP.values() for v in vars_tuple}
        try:
            for line in env_example.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k = line.split("=", 1)[0].strip()
                if k in all_known or k == "MODEL_SELECTION_CATALOG":
                    env_example_provider_vars.append(k)
        except OSError:
            pass

    return {
        "cwd": str(cwd),
        "detected_provider_env_signals": detected_signals,
        "non_secret_endpoints": non_secret_endpoints,
        "catalog_override_files_found": sorted(set(catalog_files)),
        "gateway_config_files_found": sorted(set(gateway_config_files)),
        "env_example_provider_vars": sorted(set(env_example_provider_vars)),
        "pricing_known": bool(catalog_files),
    }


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
        "pricing_source": "openrouter_public",
        "matched_public_id": None,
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
        "_overridden": False,
    }


def _canonical_slug(text: str) -> str:
    s = text.strip().lower()
    if "/" in s:
        s = s.split("/", 1)[1]
    s = re.sub(r"^(us|eu|ap|global)\.[a-z0-9-]+\.", "", s)
    s = re.sub(r"^[a-z0-9-]+\.", "", s) if s.startswith(("anthropic.", "amazon.", "meta.", "mistral.", "cohere.")) else s
    s = re.sub(r"-v\d+:\d+$", "", s)
    s = re.sub(r"@\d{6,}$", "", s)
    s = re.sub(r"-\d{8}$", "", s)
    s = re.sub(r"[^a-z0-9]+", "-", s).strip("-")
    return s


def resolve_public_model(target: str, catalog: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Resolve an internal or vendor model ID against the normalized public catalog."""
    non_batch = [m for m in catalog if not str(m.get("id") or "").endswith(":batch")]
    t_low = target.strip().lower()
    if not t_low:
        return None

    for m in non_batch:
        if str(m.get("id") or "").lower() == t_low:
            return m

    t_after_slash = t_low.split("/", 1)[1] if "/" in t_low else t_low
    slug_matches = [
        m for m in non_batch if str(m.get("id") or "").lower().split("/", 1)[-1] == t_after_slash
    ]
    if slug_matches:
        slug_matches.sort(key=lambda m: m.get("created_ts") or 0, reverse=True)
        return slug_matches[0]

    t_norm = _canonical_slug(t_low)
    norm_matches = [
        m for m in non_batch if _canonical_slug(str(m.get("id") or "")) == t_norm
    ]
    if norm_matches:
        norm_matches.sort(key=lambda m: m.get("created_ts") or 0, reverse=True)
        return norm_matches[0]

    sub_matches = [
        m
        for m in non_batch
        if t_norm and len(t_norm) >= 4 and t_norm in _canonical_slug(str(m.get("id") or ""))
    ]
    if sub_matches:
        sub_matches.sort(key=lambda m: m.get("created_ts") or 0, reverse=True)
        return sub_matches[0]

    return None


def apply_pricing_dict(model: dict[str, Any], pricing_override: dict[str, Any], source_label: str) -> None:
    prompt = parse_float_or_none(pricing_override.get("prompt"))
    completion = parse_float_or_none(pricing_override.get("completion"))
    if prompt is None and completion is None:
        return
    if prompt is None:
        prompt = completion
    if completion is None:
        completion = prompt
    cache_read = (
        parse_float_or_none(pricing_override["cache_read"])
        if "cache_read" in pricing_override
        else round(prompt * 0.10, 6)
    )
    cache_write = (
        parse_float_or_none(pricing_override["cache_write"])
        if "cache_write" in pricing_override
        else None
    )
    cliffs = pricing_override.get("long_context_overrides")
    if not isinstance(cliffs, list):
        cliffs = []

    model["pricing_per_1m"] = {
        "prompt": prompt,
        "completion": completion,
        "cache_read": cache_read,
        "cache_write": cache_write,
        "long_context_overrides": cliffs,
    }
    model["pricing_source"] = source_label
    model["_overridden"] = True


def parse_cli_price_override(spec: str) -> tuple[str, dict[str, Any]]:
    if "=" not in spec:
        eprint(
            f"Error: invalid --price-override {spec!r}. "
            "Expected PATTERN=PROMPT/COMPLETION[/CACHE_READ] or PATTERN=FLAT_PRICE (USD per 1M tokens)."
        )
        sys.exit(2)
    pattern, price_part = spec.split("=", 1)
    pattern = pattern.strip()
    parts = [p.strip() for p in price_part.split("/") if p.strip() != ""]
    if not pattern or not (1 <= len(parts) <= 3):
        eprint(f"Error: invalid --price-override {spec!r}. Expected 1 to 3 numeric price values.")
        sys.exit(2)
    try:
        nums = [float(x) for x in parts]
    except ValueError:
        eprint(f"Error: non-numeric price in --price-override {spec!r}.")
        sys.exit(2)
    if any(n < 0 for n in nums):
        eprint(f"Error: negative price in --price-override {spec!r}.")
        sys.exit(2)

    if len(nums) == 1:
        eprint(
            f"Note: single flat price {nums[0]} USD/1M for {pattern!r} applied to both prompt and completion."
        )
        return pattern, {"prompt": nums[0], "completion": nums[0]}
    if len(nums) == 2:
        return pattern, {"prompt": nums[0], "completion": nums[1]}
    return pattern, {"prompt": nums[0], "completion": nums[1], "cache_read": nums[2]}


def matches_pattern(model: dict[str, Any], pattern: str) -> bool:
    pat = pattern.strip().lower()
    mid = str(model.get("id") or "").lower()
    name = str(model.get("name") or "").lower()
    if "*" in pat or "?" in pat:
        return fnmatch.fnmatch(mid, pat) or fnmatch.fnmatch(name, pat)
    return pat in mid or pat in name


def apply_catalog_overrides(
    catalog: list[dict[str, Any]],
    override_path: Path,
    include_unlisted: bool,
) -> tuple[list[dict[str, Any]], str]:
    if not override_path.is_file():
        eprint(f"Error: catalog override file not found: {override_path}")
        sys.exit(2)
    try:
        cfg = json.loads(override_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        eprint(f"Error: failed to parse catalog overrides {override_path}: {exc}")
        sys.exit(2)
    if not isinstance(cfg, dict):
        eprint("Error: catalog override file must be a JSON object.")
        sys.exit(2)

    provider_name = str(cfg.get("provider_name") or override_path.name)
    allowlist_only = bool(cfg.get("allowlist_only", True)) and not include_unlisted
    allowed_providers = cfg.get("providers") or []
    entries = cfg.get("models") or []
    if not isinstance(entries, list):
        eprint("Error: 'models' in catalog override file must be a list.")
        sys.exit(2)

    working = [copy.deepcopy(m) for m in catalog]
    if allowed_providers:
        norm_provs = {PROVIDER_ALIASES.get(str(p).lower(), str(p).lower()) for p in allowed_providers}
        working = [
            m for m in working if str(m.get("id") or "").lower().split("/", 1)[0] in norm_provs
        ]

    explicit_rows: list[dict[str, Any]] = []
    matched_ids: set[str] = set()

    for entry in entries:
        if not isinstance(entry, dict):
            continue
        if "match" in entry:
            pat = str(entry["match"])
            pr = entry.get("pricing_per_1m") or {}
            for m in working:
                if str(m.get("id") or "").endswith(":batch"):
                    continue
                if matches_pattern(m, pat):
                    apply_pricing_dict(m, pr, "catalog_override")
                    if "context_length" in entry and entry["context_length"]:
                        m["context_length"] = entry["context_length"]
                    matched_ids.add(str(m.get("id")))
        elif "id" in entry:
            custom_id = str(entry["id"])
            lookup_key = str(entry.get("public_model") or custom_id)
            base = resolve_public_model(lookup_key, catalog)
            if base is not None:
                row = copy.deepcopy(base)
                row["matched_public_id"] = base.get("id")
                row["id"] = custom_id
                if entry.get("name"):
                    row["name"] = str(entry["name"])
            else:
                row = {
                    "id": custom_id,
                    "name": str(entry.get("name") or custom_id),
                    "is_open_weight": entry.get("is_open_weight"),
                    "created_ts": 0,
                    "created_date": None,
                    "expiration_date": entry.get("expiration_date"),
                    "context_length": entry.get("context_length"),
                    "pricing_per_1m": {
                        "prompt": None,
                        "completion": None,
                        "cache_read": None,
                        "cache_write": None,
                        "long_context_overrides": [],
                    },
                    "pricing_source": "catalog_override",
                    "matched_public_id": None,
                    "reasoning": None,
                    "capabilities": list(entry.get("capabilities") or []),
                    "input_modalities": list(entry.get("input_modalities") or ["text"]),
                    "output_modalities": list(entry.get("output_modalities") or ["text"]),
                    "artificial_analysis": {},
                    "design_arena": None,
                    "_has_reasoning": bool(entry.get("supported_efforts")),
                    "_supported_params": list(entry.get("capabilities") or []),
                    "_overridden": True,
                }
            if entry.get("pricing_per_1m"):
                apply_pricing_dict(row, entry["pricing_per_1m"], "catalog_override")
            if entry.get("context_length"):
                row["context_length"] = entry["context_length"]
            if entry.get("supported_efforts"):
                eff = list(entry["supported_efforts"])
                row["reasoning"] = {
                    "supported_efforts": eff,
                    "default_effort": entry.get("default_effort"),
                    "mandatory": entry.get("reasoning_mandatory", False),
                }
                row["_has_reasoning"] = True
            if entry.get("capabilities"):
                row["capabilities"] = list(entry["capabilities"])
                row["_supported_params"] = list(set(row["_supported_params"]) | set(entry["capabilities"]))
            row["_overridden"] = True
            explicit_rows.append(row)

    if allowlist_only:
        pattern_rows = [m for m in working if str(m.get("id")) in matched_ids]
        seen = {r["id"] for r in explicit_rows}
        combined = explicit_rows + [r for r in pattern_rows if r["id"] not in seen]
        return combined, provider_name

    seen = {r["id"] for r in explicit_rows}
    combined = explicit_rows + [m for m in working if m["id"] not in seen]
    return combined, provider_name


def fetch_gateway_models(
    gateway_url: str,
    api_key_env: str | None,
    gateway_kind: str,
    catalog: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], str]:
    headers: dict[str, str] = {}
    if api_key_env:
        token = os.environ.get(api_key_env)
        if not token:
            eprint(f"Error: environment variable {api_key_env!r} is not set for --gateway-api-key-env.")
            sys.exit(2)
        headers["Authorization"] = f"Bearer {token}"

    base = gateway_url.rstrip("/")
    if gateway_kind == "litellm":
        url = base if base.endswith("/model/info") else f"{base}/model/info"
    else:
        if base.endswith("/models"):
            url = base
        elif base.endswith("/v1"):
            url = f"{base}/models"
        else:
            url = f"{base}/v1/models"

    eprint(f"Fetching gateway model list from {url} ...")
    payload = fetch_json(url, headers=headers)
    items = payload.get("data") if isinstance(payload, dict) else payload
    if not isinstance(items, list):
        eprint(f"Error: unexpected gateway response from {url} (expected list under 'data').")
        sys.exit(3)

    rows: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        if gateway_kind == "litellm":
            gw_id = str(item.get("model_name") or item.get("id") or "")
            litellm_params = item.get("litellm_params") or {}
            model_info = item.get("model_info") or {}
            lookup_key = str(litellm_params.get("model") or gw_id)
            p_in = parse_price_per_1m(model_info.get("input_cost_per_token"))
            p_out = parse_price_per_1m(model_info.get("output_cost_per_token"))
        else:
            gw_id = str(item.get("id") or "")
            lookup_key = gw_id
            p_in = parse_price_per_1m((item.get("pricing") or {}).get("prompt"))
            p_out = parse_price_per_1m((item.get("pricing") or {}).get("completion"))

        if not gw_id:
            continue

        base_match = resolve_public_model(lookup_key, catalog)
        if base_match is not None:
            row = copy.deepcopy(base_match)
            row["matched_public_id"] = base_match.get("id")
            row["id"] = gw_id
        else:
            row = {
                "id": gw_id,
                "name": gw_id,
                "is_open_weight": None,
                "created_ts": item.get("created") or 0,
                "created_date": None,
                "expiration_date": None,
                "context_length": item.get("context_length"),
                "pricing_per_1m": {
                    "prompt": None,
                    "completion": None,
                    "cache_read": None,
                    "cache_write": None,
                    "long_context_overrides": [],
                },
                "pricing_source": "gateway_unpriced",
                "matched_public_id": None,
                "reasoning": None,
                "capabilities": [],
                "input_modalities": ["text"],
                "output_modalities": ["text"],
                "artificial_analysis": {},
                "design_arena": None,
                "_has_reasoning": False,
                "_supported_params": [],
                "_overridden": False,
            }

        if p_in is not None or p_out is not None:
            apply_pricing_dict(row, {"prompt": p_in, "completion": p_out}, "gateway_live")
        elif base_match is not None:
            row["pricing_source"] = "openrouter_public_reference"

        rows.append(row)

    eprint(f"Discovered {len(rows)} models from gateway {base}.")
    return rows, f"gateway:{base}"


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
        description="Fetch live LLM specs, pricing, reasoning controls, and benchmarks with custom provider overrides.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python3 scripts/fetch_live_models.py --discover-env\n"
            "  python3 scripts/fetch_live_models.py --require-tools --require-reasoning --limit 10\n"
            "  python3 scripts/fetch_live_models.py --provider anthropic --price-override 'sonnet=2/10' --price-override 'opus=3/15' --only-overridden\n"
            "  python3 scripts/fetch_live_models.py --catalog-overrides assets/catalog-overrides.example.json\n"
            "  python3 scripts/fetch_live_models.py --gateway-url https://llm.corp.internal/v1 --gateway-api-key-env CORP_LLM_KEY\n"
            "  python3 scripts/fetch_live_models.py --endpoints moonshotai/kimi-k3.1-pro\n\n"
            "Exit codes: 0=ok, 2=invalid arguments/config, 3=network/API error, 4=model not found."
        ),
    )
    parser.add_argument(
        "--discover-env",
        action="store_true",
        help="Scan env var names (never secret values) and workspace files to detect active provider and catalog configs.",
    )
    parser.add_argument(
        "--endpoints",
        metavar="MODEL_ID",
        help="Inspect live hosting providers, price spread, and quantization for a single OpenRouter model ID.",
    )
    parser.add_argument(
        "--provider",
        action="append",
        default=[],
        help="Filter by provider prefix before '/' (repeatable or comma-separated, e.g., anthropic,google).",
    )
    parser.add_argument(
        "--catalog-overrides",
        metavar="FILE",
        help="Path to JSON catalog/rate-card overlay (also auto-read from MODEL_SELECTION_CATALOG env var).",
    )
    parser.add_argument(
        "--ignore-env-catalog",
        action="store_true",
        help="Ignore MODEL_SELECTION_CATALOG env var even if set.",
    )
    parser.add_argument(
        "--include-unlisted",
        action="store_true",
        help="Keep public models not listed in --catalog-overrides or --gateway-url.",
    )
    parser.add_argument(
        "--price-override",
        action="append",
        default=[],
        metavar="PATTERN=PRICE",
        help="Override model prices inline: PATTERN=PROMPT/COMPLETION[/CACHE_READ] or PATTERN=FLAT (USD/1M). Repeatable.",
    )
    parser.add_argument(
        "--only-overridden",
        action="store_true",
        help="Return only models matched by --price-override or --catalog-overrides.",
    )
    parser.add_argument(
        "--gateway-url",
        metavar="URL",
        help="Discover allowed models from an OpenAI-compatible (/v1/models) or LiteLLM (/model/info) gateway.",
    )
    parser.add_argument(
        "--gateway-api-key-env",
        metavar="ENV_VAR",
        help="Name of environment variable holding Bearer token for --gateway-url (never pass raw secrets).",
    )
    parser.add_argument(
        "--gateway-kind",
        choices=("openai", "litellm"),
        default="openai",
        help="Gateway API style for --gateway-url (default: openai).",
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

    if args.discover_env:
        print(json.dumps(discover_environment(Path.cwd()), indent=2))
        return 0

    if args.limit < 0 or args.offset < 0 or args.min_context < 0 or args.max_age_days < 0:
        eprint("Error: --limit, --offset, --min-context, and --max-age-days must be >= 0.")
        return 2

    if args.endpoints:
        result = inspect_endpoints(args.endpoints.strip(), args.limit)
        print(json.dumps(result, indent=2))
        return 0

    raw_models = load_catalog(args.cache_ttl_seconds, args.no_cache)
    public_catalog = [normalize_model(m) for m in raw_models if isinstance(m, dict)]

    models = public_catalog
    provider_scope = "openrouter_public"

    if args.gateway_url:
        gw_models, provider_scope = fetch_gateway_models(
            args.gateway_url, args.gateway_api_key_env, args.gateway_kind, public_catalog
        )
        if args.include_unlisted:
            seen = {m["id"] for m in gw_models}
            models = gw_models + [m for m in public_catalog if m["id"] not in seen]
        else:
            models = gw_models

    override_file = args.catalog_overrides
    if not override_file and not args.ignore_env_catalog:
        env_cat = os.environ.get("MODEL_SELECTION_CATALOG", "").strip()
        if env_cat:
            override_file = env_cat
            eprint(f"Using catalog overrides from MODEL_SELECTION_CATALOG={override_file}")

    if override_file:
        models, scope_label = apply_catalog_overrides(models, Path(override_file), args.include_unlisted)
        provider_scope = scope_label

    provider_filters: set[str] = set()
    for entry in args.provider:
        for part in entry.split(","):
            p = part.strip().lower()
            if p:
                provider_filters.add(PROVIDER_ALIASES.get(p, p))

    if provider_filters and provider_scope == "openrouter_public":
        provider_scope = f"provider_filter:{','.join(sorted(provider_filters))}"

    cli_overrides = [parse_cli_price_override(spec) for spec in args.price_override]
    if cli_overrides:
        for m in models:
            if not args.include_batch and str(m.get("id") or "").endswith(":batch"):
                continue
            for pat, price_dict in cli_overrides:
                if matches_pattern(m, pat):
                    apply_pricing_dict(m, price_dict, "cli_override")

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
        if provider_filters:
            prefix = mid.lower().split("/", 1)[0]
            pub_prefix = str(m.get("matched_public_id") or "").lower().split("/", 1)[0]
            if prefix not in provider_filters and pub_prefix not in provider_filters:
                continue
        if args.only_overridden and not m.get("_overridden"):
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
        "provider_scope": provider_scope,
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
