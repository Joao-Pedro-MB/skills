#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Deterministic calculators for LLM model selection, effort sweeps, TCO, and eval statistics.

Subcommands:
  task-cost       Cost per Successful Task and optional verify-then-escalate cascade math
  tco-breakeven   Self-hosting vs. serverless open-weight API break-even utilization
  paired-diff     Evan Miller question-level paired differences, cluster DEFF, negative flips
  sample-size     MDE sample-size power math and Rule of Three zero-failure safety bounds
  judge-kappa     Cohen's kappa calibration gate and bidirectional swap consistency

Exit codes:
  0  Success
  2  Invalid arguments or malformed input data
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


def eprint(msg: str) -> None:
    print(msg, file=sys.stderr)


def normal_ppf(p: float) -> float:
    """Acklam's rational approximation to the standard normal inverse CDF."""
    if not (0.0 < p < 1.0):
        raise ValueError(f"Probability must be in (0, 1), got {p}")
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    plow = 0.02425
    phigh = 1.0 - plow
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p <= phigh:
        q = p - 0.5
        r = q * q
        return (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
        ) / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
    )


def student_t_ppf(p: float, df: int) -> float:
    """Cornish-Fisher expansion for Student's t quantile (accurate for df >= 2)."""
    if df <= 0:
        raise ValueError("df must be >= 1")
    if df == 1:
        return math.tan(math.pi * (p - 0.5))
    z = normal_ppf(p)
    z2 = z * z
    g1 = (z * (z2 + 1.0)) / (4.0 * df)
    g2 = (z * (5.0 * z2 * z2 + 16.0 * z2 + 3.0)) / (96.0 * df * df)
    g3 = (z * (3.0 * z2**3 + 19.0 * z2 * z2 + 17.0 * z2 - 15.0)) / (384.0 * df**3)
    g4 = (z * (79.0 * z2**4 + 776.0 * z2**3 + 1482.0 * z2 * z2 - 1920.0 * z2 - 945.0)) / (
        92160.0 * df**4
    )
    return z + g1 + g2 + g3 + g4


def load_rows(path_str: str) -> list[dict[str, Any]]:
    if path_str == "-":
        text = sys.stdin.read()
        is_csv = False
    else:
        p = Path(path_str)
        if not p.exists():
            eprint(f"Error: input file not found: {path_str}")
            sys.exit(2)
        text = p.read_text(encoding="utf-8")
        is_csv = p.suffix.lower() == ".csv"

    stripped = text.strip()
    if not stripped:
        eprint("Error: input file is empty.")
        sys.exit(2)

    if not is_csv and stripped.startswith("{"):
        rows = []
        for idx, line in enumerate(stripped.splitlines(), start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                eprint(f"Error: invalid JSON on line {idx}: {exc}")
                sys.exit(2)
            if not isinstance(obj, dict):
                eprint(f"Error: expected JSON object on line {idx}.")
                sys.exit(2)
            rows.append(obj)
        return rows

    if not is_csv and stripped.startswith("["):
        try:
            arr = json.loads(stripped)
        except json.JSONDecodeError as exc:
            eprint(f"Error: invalid JSON array: {exc}")
            sys.exit(2)
        if not isinstance(arr, list):
            eprint("Error: expected JSON array.")
            sys.exit(2)
        return arr

    reader = csv.DictReader(stripped.splitlines())
    return list(reader)


def cmd_task_cost(args: argparse.Namespace) -> int:
    if not (0.0 < args.pass_rate <= 1.0):
        eprint("Error: --pass-rate must be in (0, 1].")
        return 2
    if not (0.0 <= args.batch_discount < 1.0):
        eprint("Error: --batch-discount must be in [0, 1).")
        return 2
    if not (0.0 <= args.human_escalation_rate <= 1.0):
        eprint("Error: --human-escalation-rate must be in [0, 1].")
        return 2

    cached_price = (
        args.cached_input_price_1m
        if args.cached_input_price_1m is not None
        else args.input_price_1m * 0.10
    )
    discount_mult = 1.0 - args.batch_discount

    per_step_llm = (
        (args.uncached_input_tokens / 1_000_000.0) * args.input_price_1m
        + (args.cached_input_tokens / 1_000_000.0) * cached_price
        + (args.output_tokens / 1_000_000.0) * args.output_price_1m
    ) * discount_mult

    llm_cost_per_attempt = per_step_llm * args.steps_per_attempt * args.avg_attempts
    run_cost_per_attempt = llm_cost_per_attempt + args.tool_cost_per_attempt * args.avg_attempts
    human_cost_per_attempt = (
        args.human_escalation_rate * (args.human_minutes / 60.0) * args.human_hourly_usd
    )
    other_cost_per_attempt = (
        args.tool_cost_per_attempt * args.avg_attempts
        + args.overhead_per_attempt
        + args.amortized_build_per_attempt
    )
    total_cost_per_attempt = (
        run_cost_per_attempt + human_cost_per_attempt + args.overhead_per_attempt + args.amortized_build_per_attempt
    )
    cost_per_successful_task = total_cost_per_attempt / args.pass_rate

    denom = total_cost_per_attempt if total_cost_per_attempt > 0 else 1.0
    result: dict[str, Any] = {
        "pass_rate": args.pass_rate,
        "llm_cost_per_attempt_usd": round(llm_cost_per_attempt, 6),
        "human_cost_per_attempt_usd": round(human_cost_per_attempt, 6),
        "other_cost_per_attempt_usd": round(other_cost_per_attempt, 6),
        "total_cost_per_attempt_usd": round(total_cost_per_attempt, 6),
        "cost_per_successful_task_usd": round(cost_per_successful_task, 6),
        "cost_shares": {
            "llm_token_share": round(llm_cost_per_attempt / denom, 4),
            "human_rework_share": round(human_cost_per_attempt / denom, 4),
            "other_share": round(other_cost_per_attempt / denom, 4),
        },
    }

    if args.escalate_pass_rate is not None:
        if not (0.0 < args.escalate_pass_rate <= 1.0):
            eprint("Error: --escalate-pass-rate must be in (0, 1].")
            return 2
        esc_in_price = (
            args.escalate_input_price_1m
            if args.escalate_input_price_1m is not None
            else args.input_price_1m
        )
        esc_out_price = (
            args.escalate_output_price_1m
            if args.escalate_output_price_1m is not None
            else args.output_price_1m
        )
        esc_out_toks = (
            args.escalate_output_tokens
            if args.escalate_output_tokens is not None
            else args.output_tokens
        )
        esc_cached_price = esc_in_price * 0.10
        esc_step_llm = (
            (args.uncached_input_tokens / 1_000_000.0) * esc_in_price
            + (args.cached_input_tokens / 1_000_000.0) * esc_cached_price
            + (esc_out_toks / 1_000_000.0) * esc_out_price
        ) * discount_mult
        esc_attempt_cost = (
            esc_step_llm * args.steps_per_attempt
            + args.tool_cost_per_attempt
            + args.overhead_per_attempt
            + args.amortized_build_per_attempt
        )
        escalation_rate = 1.0 - args.pass_rate
        combined_pass_rate = args.pass_rate + escalation_rate * args.escalate_pass_rate
        cascade_cost_per_attempt = total_cost_per_attempt + escalation_rate * esc_attempt_cost
        cascade_cost_per_solved = cascade_cost_per_attempt / combined_pass_rate
        always_high_cost_per_solved = (esc_attempt_cost + human_cost_per_attempt) / args.escalate_pass_rate
        savings_vs_always_high = (
            (always_high_cost_per_solved - cascade_cost_per_solved) / always_high_cost_per_solved
            if always_high_cost_per_solved > 0
            else 0.0
        )
        result["verify_then_escalate_cascade"] = {
            "escalation_rate": round(escalation_rate, 4),
            "combined_pass_rate": round(combined_pass_rate, 4),
            "cascade_cost_per_attempt_usd": round(cascade_cost_per_attempt, 6),
            "cascade_cost_per_successful_task_usd": round(cascade_cost_per_solved, 6),
            "always_high_cost_per_successful_task_usd": round(always_high_cost_per_solved, 6),
            "savings_vs_always_high": round(savings_vs_always_high, 4),
        }

    print(json.dumps(result, indent=2))
    return 0


def cmd_tco_breakeven(args: argparse.Namespace) -> int:
    if args.gpu_count <= 0 or args.gpu_hourly_usd <= 0 or args.headroom_factor < 1.0:
        eprint("Error: --gpu-count > 0, --gpu-hourly-usd > 0, and --headroom-factor >= 1.0 required.")
        return 2
    if not (0.0 <= args.input_fraction <= 1.0):
        eprint("Error: --input-fraction must be in [0, 1].")
        return 2

    if args.monthly_eng_ops_usd == 0.0:
        eprint(
            "Note: --monthly-eng-ops-usd is 0. Remember 10-20% senior engineering time or dedicated "
            "GPU ops typically adds $1,500-$11,000/month to self-hosting TCO."
        )

    hours_per_month = 730.0
    raw_hourly_rent = args.gpu_count * args.gpu_hourly_usd
    raw_monthly_gpu = raw_hourly_rent * hours_per_month
    effective_monthly_fixed = raw_monthly_gpu * args.headroom_factor + args.monthly_eng_ops_usd
    effective_hourly_fixed = effective_monthly_fixed / hours_per_month

    out: dict[str, Any] = {
        "comparator_label": args.comparator_label,
        "gpu_count": args.gpu_count,
        "gpu_hourly_usd": args.gpu_hourly_usd,
        "headroom_factor": args.headroom_factor,
        "monthly_eng_ops_usd": args.monthly_eng_ops_usd,
        "raw_monthly_gpu_rent_usd": round(raw_monthly_gpu, 2),
        "effective_monthly_fixed_cost_usd": round(effective_monthly_fixed, 2),
    }

    blended_price_per_1m = (
        args.input_fraction * args.api_input_price_1m
        + (1.0 - args.input_fraction) * args.api_output_price_1m
    )
    if blended_price_per_1m > 0:
        breakeven_tokens_month = (effective_monthly_fixed / blended_price_per_1m) * 1_000_000.0
        out["blended_api_price_per_1m_usd"] = round(blended_price_per_1m, 6)
        out["breakeven_tokens_per_day"] = round(breakeven_tokens_month / (hours_per_month / 24.0), 0)
        out["breakeven_tokens_per_month"] = round(breakeven_tokens_month, 0)

    if args.throughput_tok_per_sec is not None:
        if args.throughput_tok_per_sec <= 0:
            eprint("Error: --throughput-tok-per-sec must be > 0.")
            return 2
        toks_per_hour = args.throughput_tok_per_sec * 3600.0
        api_cost_fully_loaded_hr = (toks_per_hour / 1_000_000.0) * blended_price_per_1m
        raw_util = raw_hourly_rent / api_cost_fully_loaded_hr if api_cost_fully_loaded_hr > 0 else float("inf")
        eff_util = effective_hourly_fixed / api_cost_fully_loaded_hr if api_cost_fully_loaded_hr > 0 else float("inf")
        out["api_cost_of_fully_loaded_gpu_hour_usd"] = round(api_cost_fully_loaded_hr, 4)
        out["raw_breakeven_utilization"] = round(raw_util, 4) if math.isfinite(raw_util) else None
        out["effective_breakeven_utilization"] = round(eff_util, 4) if math.isfinite(eff_util) else None
        out["verdict"] = "NEVER_BREAKS_EVEN" if eff_util > 1.0 else "BREAK_EVEN_ACHIEVABLE"

    req_cost = args.api_cost_per_req
    if req_cost is None and (args.avg_input_tokens_per_req or args.avg_output_tokens_per_req):
        req_cost = (
            (args.avg_input_tokens_per_req / 1_000_000.0) * args.api_input_price_1m
            + (args.avg_output_tokens_per_req / 1_000_000.0) * args.api_output_price_1m
        )
    if req_cost is not None and req_cost > 0:
        out["api_cost_per_request_usd"] = round(req_cost, 6)
        out["breakeven_requests_per_month"] = round(effective_monthly_fixed / req_cost, 1)
        out["raw_hardware_breakeven_requests_per_month"] = round(raw_monthly_gpu / req_cost, 1)

    print(json.dumps(out, indent=2))
    return 0


def cmd_paired_diff(args: argparse.Namespace) -> int:
    rows = load_rows(args.input)
    if len(rows) < 2:
        eprint("Error: paired-diff requires at least 2 rows.")
        return 2

    scores_a: list[float] = []
    scores_b: list[float] = []
    diffs: list[float] = []
    clusters: dict[str, list[float]] = defaultdict(list)
    has_cluster = False
    negative_flip_ids: list[str] = []
    neg_flips = 0
    pos_flips = 0

    for idx, row in enumerate(rows):
        try:
            sa = float(row["score_a"])
            sb = float(row["score_b"])
        except (KeyError, TypeError, ValueError) as exc:
            eprint(f"Error: row {idx + 1} missing numeric score_a / score_b: {exc}")
            return 2
        d = sb - sa
        scores_a.append(sa)
        scores_b.append(sb)
        diffs.append(d)

        cid = row.get("cluster_id")
        if cid is not None and str(cid).strip() != "":
            has_cluster = True
            clusters[str(cid)].append(d)

        item_id = str(row.get("item_id", idx + 1))
        a_pass = sa >= args.pass_threshold
        b_pass = sb >= args.pass_threshold
        if a_pass and not b_pass:
            neg_flips += 1
            if len(negative_flip_ids) < 20:
                negative_flip_ids.append(item_id)
        elif not a_pass and b_pass:
            pos_flips += 1

    n = len(diffs)
    mean_a = statistics.fmean(scores_a)
    mean_b = statistics.fmean(scores_b)
    mean_d = statistics.fmean(diffs)
    sd_d = statistics.stdev(diffs)
    naive_se = sd_d / math.sqrt(n)

    # Pearson correlation between score_a and score_b
    var_a = sum((x - mean_a) ** 2 for x in scores_a)
    var_b = sum((x - mean_b) ** 2 for x in scores_b)
    corr = None
    if var_a > 0 and var_b > 0:
        cov = sum((a - mean_a) * (b - mean_b) for a, b in zip(scores_a, scores_b))
        corr = round(cov / math.sqrt(var_a * var_b), 4)

    se_used = naive_se
    df = n - 1
    deff = 1.0
    icc_est = 0.0
    effective_n = float(n)
    cluster_info = None

    if has_cluster and 1 < len(clusters) < n:
        g = len(clusters)
        sizes = [len(v) for v in clusters.values()]
        mean_m = statistics.fmean(sizes)

        # Cluster-robust SE (Liang-Zeger / Taylor linearization for ratio estimator)
        cluster_dev_sq = sum((sum(v) - len(v) * mean_d) ** 2 for v in clusters.values())
        se_cluster = math.sqrt((g / (g - 1)) * cluster_dev_sq) / n

        # One-way random-effects ANOVA ICC estimator
        ss_between = sum(len(v) * (statistics.fmean(v) - mean_d) ** 2 for v in clusters.values())
        ss_within = sum(
            sum((x - statistics.fmean(v)) ** 2 for x in v) for v in clusters.values()
        )
        ms_between = ss_between / (g - 1)
        ms_within = ss_within / (n - g) if (n - g) > 0 else 0.0
        m0 = (n - sum(s * s for s in sizes) / n) / (g - 1)
        denom = ms_between + (m0 - 1.0) * ms_within
        icc_est = max(0.0, min(1.0, (ms_between - ms_within) / denom)) if denom > 0 else 0.0
        deff = 1.0 + (mean_m - 1.0) * icc_est
        effective_n = n / deff if deff > 0 else float(n)
        se_used = se_cluster
        df = g - 1
        cluster_info = {
            "n_clusters": g,
            "mean_cluster_size": round(mean_m, 3),
            "estimated_icc": round(icc_est, 4),
            "design_effect": round(deff, 4),
            "effective_n": round(effective_n, 2),
            "cluster_se": round(se_cluster, 6),
            "se_inflation_vs_naive": round(se_cluster / naive_se, 3) if naive_se > 0 else None,
        }

    alpha = 1.0 - args.confidence
    t_crit = student_t_ppf(1.0 - alpha / 2.0, df)
    ci_low = mean_d - t_crit * se_used
    ci_high = mean_d + t_crit * se_used
    small_sample_warning = effective_n < 200.0
    if small_sample_warning:
        eprint(
            f"Warning: effective sample size ({effective_n:.1f}) < 200. "
            "Normal CLT intervals can be anti-conservative; verify with bootstrap or larger eval sets."
        )

    out = {
        "n_items": n,
        "mean_a": round(mean_a, 6),
        "mean_b": round(mean_b, 6),
        "mean_diff_b_minus_a": round(mean_d, 6),
        "cross_item_correlation": corr,
        "naive_paired_se": round(naive_se, 6),
        "se_used": round(se_used, 6),
        "degrees_of_freedom": df,
        "confidence": args.confidence,
        "ci_low": round(ci_low, 6),
        "ci_high": round(ci_high, 6),
        "statistically_distinct_from_zero": bool(ci_low > 0.0 or ci_high < 0.0),
        "small_sample_clt_warning": small_sample_warning,
        "clustering": cluster_info,
        "instance_flips": {
            "pass_threshold": args.pass_threshold,
            "positive_flips": pos_flips,
            "negative_flips": neg_flips,
            "negative_flip_rate": round(neg_flips / n, 4),
            "sample_negative_flip_ids": negative_flip_ids,
        },
    }
    print(json.dumps(out, indent=2))
    return 0


def cmd_sample_size(args: argparse.Namespace) -> int:
    out: dict[str, Any] = {}

    if args.mde is not None:
        if args.mde <= 0 or not (0.0 < args.alpha < 1.0) or not (0.0 < args.power < 1.0):
            eprint("Error: --mde > 0, --alpha in (0,1), and --power in (0,1) required.")
            return 2
        if args.k_a <= 0 or args.k_b <= 0 or args.cluster_size < 1.0 or not (0.0 <= args.icc <= 1.0):
            eprint("Error: --k-a > 0, --k-b > 0, --cluster-size >= 1, --icc in [0,1] required.")
            return 2

        omega_sq = args.paired_std ** 2 if args.paired_std is not None else args.omega_sq
        z_alpha = normal_ppf(1.0 - args.alpha / 2.0)
        z_beta = normal_ppf(args.power)
        total_var = omega_sq + (args.sigma_a_sq / args.k_a) + (args.sigma_b_sq / args.k_b)
        n_indep = ((z_alpha + z_beta) ** 2 * total_var) / (args.mde ** 2)
        deff = 1.0 + (args.cluster_size - 1.0) * args.icc
        n_clustered = n_indep * deff

        out["mde_power_analysis"] = {
            "mde": args.mde,
            "alpha": args.alpha,
            "power": args.power,
            "omega_sq": round(omega_sq, 6),
            "sigma_a_sq": args.sigma_a_sq,
            "sigma_b_sq": args.sigma_b_sq,
            "k_a": args.k_a,
            "k_b": args.k_b,
            "design_effect": round(deff, 4),
            "required_independent_items": math.ceil(n_indep),
            "required_total_items_with_clustering": math.ceil(n_clustered),
        }

    if args.max_failure_rate is not None:
        if not (0.0 < args.max_failure_rate <= 1.0):
            eprint("Error: --max-failure-rate must be in (0, 1].")
            return 2
        out["rule_of_three_required_trials"] = {
            "target_max_failure_rate_95pct_upper": args.max_failure_rate,
            "required_zero_failure_trials": math.ceil(3.0 / args.max_failure_rate),
        }

    if args.zero_failure_trials is not None:
        if args.zero_failure_trials <= 0:
            eprint("Error: --zero-failure-trials must be > 0.")
            return 2
        out["rule_of_three_upper_bound"] = {
            "zero_failure_trials": args.zero_failure_trials,
            "failure_rate_95pct_upper_bound": round(min(1.0, 3.0 / args.zero_failure_trials), 6),
        }

    if not out:
        eprint("Error: provide at least one of --mde, --max-failure-rate, or --zero-failure-trials.")
        return 2

    print(json.dumps(out, indent=2))
    return 0


def cmd_judge_kappa(args: argparse.Namespace) -> int:
    rows = load_rows(args.input)
    if not rows:
        eprint("Error: no rows found in input.")
        return 2

    out: dict[str, Any] = {"n_rows": len(rows)}

    if "human" in rows[0] and "judge" in rows[0]:
        human_vals = [str(r["human"]).strip() for r in rows]
        judge_vals = [str(r["judge"]).strip() for r in rows]
        n = len(rows)
        agree = sum(1 for h, j in zip(human_vals, judge_vals) if h == j)
        p_o = agree / n
        labels = sorted(set(human_vals) | set(judge_vals))
        p_e = sum(
            (human_vals.count(lbl) / n) * (judge_vals.count(lbl) / n) for lbl in labels
        )
        kappa = (p_o - p_e) / (1.0 - p_e) if (1.0 - p_e) > 0 else 1.0
        if kappa < 0.60:
            gate = "FAIL"
        elif kappa < 0.70:
            gate = "BORDERLINE"
        else:
            gate = "PASS"
        out["cohens_kappa"] = {
            "observed_agreement": round(p_o, 4),
            "chance_agreement": round(p_e, 4),
            "kappa": round(kappa, 4),
            "calibration_gate": gate,
            "threshold_rule": "FAIL < 0.60, BORDERLINE 0.60-0.69, PASS >= 0.70",
        }

    if "verdict_ab" in rows[0] and "verdict_ba" in rows[0]:
        n = len(rows)
        strict_rev = 0
        tie_flip = 0
        resolved_a = 0
        resolved_b = 0
        resolved_tie = 0
        for r in rows:
            v1 = str(r["verdict_ab"]).strip().upper()
            v2 = str(r["verdict_ba"]).strip().upper()
            if v1 == v2:
                if v1 == "A":
                    resolved_a += 1
                elif v1 == "B":
                    resolved_b += 1
                else:
                    resolved_tie += 1
            else:
                resolved_tie += 1
                if {v1, v2} == {"A", "B"}:
                    strict_rev += 1
                else:
                    tie_flip += 1
        out["bidirectional_swap_audit"] = {
            "strict_reversal_rate": round(strict_rev / n, 4),
            "tie_flip_rate": round(tie_flip / n, 4),
            "total_order_disagreement_rate": round((strict_rev + tie_flip) / n, 4),
            "resolved_rates": {
                "A": round(resolved_a / n, 4),
                "B": round(resolved_b / n, 4),
                "tie": round(resolved_tie / n, 4),
            },
        }

    if len(out) == 1:
        eprint("Error: input must contain ('human', 'judge') and/or ('verdict_ab', 'verdict_ba') columns.")
        return 2

    print(json.dumps(out, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Deterministic economics and statistical calculators for AI model and effort selection.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Exit codes: 0=ok, 2=invalid arguments or input.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_tc = sub.add_parser("task-cost", help="Compute Cost per Successful Task and optional cascade savings.")
    p_tc.add_argument("--pass-rate", type=float, required=True, help="Task success rate in (0, 1].")
    p_tc.add_argument("--avg-attempts", type=float, default=1.0, help="Average attempts/retries per task (default: 1.0).")
    p_tc.add_argument("--steps-per-attempt", type=float, default=1.0, help="LLM calls per attempt (default: 1.0).")
    p_tc.add_argument("--uncached-input-tokens", type=float, default=0.0, help="Uncached input tokens per step.")
    p_tc.add_argument("--cached-input-tokens", type=float, default=0.0, help="Cached input tokens read per step.")
    p_tc.add_argument("--output-tokens", type=float, default=0.0, help="Output tokens per step (visible + hidden reasoning).")
    p_tc.add_argument("--input-price-1m", type=float, default=0.0, help="Input price in USD per 1M tokens.")
    p_tc.add_argument("--cached-input-price-1m", type=float, default=None, help="Cached input price/1M (default: 10%% of input).")
    p_tc.add_argument("--output-price-1m", type=float, default=0.0, help="Output price in USD per 1M tokens.")
    p_tc.add_argument("--batch-discount", type=float, default=0.0, help="Batch API discount fraction (e.g., 0.5 for 50%% off).")
    p_tc.add_argument("--tool-cost-per-attempt", type=float, default=0.0, help="External tool/API cost per attempt in USD.")
    p_tc.add_argument("--human-escalation-rate", type=float, default=0.0, help="Fraction of tasks escalated to human review.")
    p_tc.add_argument("--human-minutes", type=float, default=0.0, help="Average human review minutes per escalated task.")
    p_tc.add_argument("--human-hourly-usd", type=float, default=40.0, help="Human reviewer hourly rate in USD (default: 40).")
    p_tc.add_argument("--overhead-per-attempt", type=float, default=0.0, help="Infra/platform overhead per attempt in USD.")
    p_tc.add_argument("--amortized-build-per-attempt", type=float, default=0.0, help="Amortized build cost per attempt in USD.")
    p_tc.add_argument("--escalate-pass-rate", type=float, default=None, help="Pass rate of high-tier escalation model.")
    p_tc.add_argument("--escalate-output-tokens", type=float, default=None, help="Output tokens per step for high-tier escalation.")
    p_tc.add_argument("--escalate-input-price-1m", type=float, default=None, help="Input price/1M for high-tier escalation.")
    p_tc.add_argument("--escalate-output-price-1m", type=float, default=None, help="Output price/1M for high-tier escalation.")
    p_tc.set_defaults(func=cmd_task_cost)

    p_tco = sub.add_parser("tco-breakeven", help="Compute self-hosting vs. serverless open-weight API break-even.")
    p_tco.add_argument("--gpu-count", type=int, required=True, help="Number of GPUs in cluster.")
    p_tco.add_argument("--gpu-hourly-usd", type=float, required=True, help="Rental cost per GPU-hour in USD.")
    p_tco.add_argument("--api-input-price-1m", type=float, default=0.0, help="Serverless open-weight API input price/1M.")
    p_tco.add_argument("--api-output-price-1m", type=float, default=0.0, help="Serverless open-weight API output price/1M.")
    p_tco.add_argument("--input-fraction", type=float, default=0.85, help="Share of total tokens that are input (default: 0.85).")
    p_tco.add_argument("--throughput-tok-per-sec", type=float, default=None, help="Sustained cluster throughput (tokens/sec).")
    p_tco.add_argument("--monthly-eng-ops-usd", type=float, default=0.0, help="Monthly GPU engineering ops overhead in USD.")
    p_tco.add_argument("--headroom-factor", type=float, default=1.3, help="Peak burst headroom multiplier (default: 1.3; 1.0 raw).")
    p_tco.add_argument("--avg-input-tokens-per-req", type=float, default=0.0, help="Average input tokens per request.")
    p_tco.add_argument("--avg-output-tokens-per-req", type=float, default=0.0, help="Average output tokens per request.")
    p_tco.add_argument("--api-cost-per-req", type=float, default=None, help="Direct API cost per request in USD.")
    p_tco.add_argument(
        "--comparator-label",
        default="serverless-open-weight-api",
        help="Label for the API comparator (default: serverless-open-weight-api).",
    )
    p_tco.set_defaults(func=cmd_tco_breakeven)

    p_pd = sub.add_parser("paired-diff", help="Evan Miller paired differences, cluster SE/DEFF, and negative flips.")
    p_pd.add_argument("--input", required=True, help="Path to JSONL/CSV file (or '-' for stdin) with score_a, score_b.")
    p_pd.add_argument("--confidence", type=float, default=0.95, help="Confidence level (default: 0.95).")
    p_pd.add_argument("--pass-threshold", type=float, default=0.5, help="Score threshold for pass/fail flip count (default: 0.5).")
    p_pd.set_defaults(func=cmd_paired_diff)

    p_ss = sub.add_parser("sample-size", help="MDE power analysis and Rule of Three safety gate sample size.")
    p_ss.add_argument("--mde", type=float, default=None, help="Minimum detectable effect delta (e.g., 0.03 for 3pp).")
    p_ss.add_argument("--alpha", type=float, default=0.05, help="Two-sided significance level (default: 0.05).")
    p_ss.add_argument("--power", type=float, default=0.80, help="Statistical power 1-beta (default: 0.80).")
    p_ss.add_argument("--omega-sq", type=float, default=0.111, help="Paired question-level variance omega^2 (default: 0.111).")
    p_ss.add_argument("--paired-std", type=float, default=None, help="Optional paired difference std dev (overrides --omega-sq).")
    p_ss.add_argument("--sigma-a-sq", type=float, default=0.0, help="Within-question resampling variance for model A.")
    p_ss.add_argument("--sigma-b-sq", type=float, default=0.0, help="Within-question resampling variance for model B.")
    p_ss.add_argument("--k-a", type=int, default=1, help="Resamples per question for model A (default: 1).")
    p_ss.add_argument("--k-b", type=int, default=1, help="Resamples per question for model B (default: 1).")
    p_ss.add_argument("--cluster-size", type=float, default=1.0, help="Mean items per cluster m (default: 1.0).")
    p_ss.add_argument("--icc", type=float, default=0.0, help="Intra-cluster correlation rho (default: 0.0).")
    p_ss.add_argument("--max-failure-rate", type=float, default=None, help="Rule of Three target 95%% upper bound (e.g., 0.01).")
    p_ss.add_argument("--zero-failure-trials", type=int, default=None, help="Observed 0-failure trials to compute 3/n bound.")
    p_ss.set_defaults(func=cmd_sample_size)

    p_jk = sub.add_parser("judge-kappa", help="Cohen's kappa judge calibration and bidirectional swap audit.")
    p_jk.add_argument("--input", required=True, help="Path to JSONL/CSV (or '-') with human/judge and/or verdict_ab/verdict_ba.")
    p_jk.set_defaults(func=cmd_judge_kappa)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
