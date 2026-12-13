"""Tier-1 deterministic scoring, Tier-2 blinded AB/BA judging, clustered paired statistics, and methodology proof."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import statistics
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

from .transcripts import scrub_for_blind_review


def normal_ppf(p: float) -> float:
    """Acklam rational approximation to standard normal inverse CDF."""
    if not (0.0 < p < 1.0):
        raise ValueError(f"p must be in (0, 1), got {p}")
    a = (
        -3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
        1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
        6.680131188771972e01, -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
        -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03, 3.224671290700398e-01,
        2.445134137142996e00, 3.754408661907416e00,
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
        return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
            ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0
        )
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
    )


def student_t_ppf(p: float, df: int) -> float:
    """Cornish-Fisher expansion for Student's t quantile."""
    if df <= 0:
        raise ValueError("df must be >= 1")
    if df == 1:
        return math.tan(math.pi * (p - 0.5))
    z = normal_ppf(p)
    z2 = z * z
    g1 = (z * (z2 + 1.0)) / (4.0 * df)
    g2 = (z * (5.0 * z2 * z2 + 16.0 * z2 + 3.0)) / (96.0 * df * df)
    g3 = (z * (3.0 * z2**3 + 19.0 * z2 * z2 + 17.0 * z2 - 15.0)) / (384.0 * df**3)
    return z + g1 + g2 + g3


def exact_mcnemar_pvalue(n10: int, n01: int) -> float:
    """Exact two-sided McNemar binomial p-value for discordant binary pairs (n10, n01)."""
    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0**n)
    return min(1.0, 2.0 * tail)


def estimate_cluster_deff(diffs: list[float], cluster_ids: list[str]) -> tuple[float, float, int]:
    """Estimate intra-cluster correlation rho and Design Effect DEFF = 1 + (m_bar - 1) * rho."""
    n = len(diffs)
    groups: dict[str, list[float]] = defaultdict(list)
    for d, cid in zip(diffs, cluster_ids):
        groups[cid].append(d)
    m_clusters = len(groups)
    if n <= 2 or m_clusters <= 1 or m_clusters == n:
        return 1.0, 0.0, m_clusters

    grand_mean = sum(diffs) / n
    ss_between = sum(len(vs) * (statistics.mean(vs) - grand_mean) ** 2 for vs in groups.values())
    ss_within = sum(sum((x - statistics.mean(vs)) ** 2 for x in vs) for vs in groups.values())
    df_b = m_clusters - 1
    df_w = n - m_clusters
    if df_b <= 0 or df_w <= 0:
        return 1.0, 0.0, m_clusters

    ms_b = ss_between / df_b
    ms_w = ss_within / df_w
    sizes = [len(vs) for vs in groups.values()]
    n0 = (n - sum(s * s for s in sizes) / n) / df_b
    denom = ms_b + (n0 - 1.0) * ms_w
    rho = max(0.0, min(1.0, (ms_b - ms_w) / denom)) if denom > 0 else 0.0
    m_bar = n / m_clusters
    deff = 1.0 + (m_bar - 1.0) * rho
    return deff, rho, m_clusters


def prepare_blind_bundle(pair: dict[str, Any], seed: int | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build scrubbed blind review payload and sealed key mapping Candidate_A/Candidate_B -> arm."""
    skills = list(pair.get("skills_invoked") or [])
    paths = [
        str(pair.get("cwd") or ""),
        str(pair.get("control_sandbox_cwd") or ""),
    ]
    t_clean = scrub_for_blind_review(pair.get("treatment") or {}, skills, paths)
    c_clean = scrub_for_blind_review(pair.get("control") or {}, skills, paths)

    if seed is not None:
        h = hashlib.sha256(f"{seed}:{pair['pair_id']}:blind".encode("utf-8")).digest()
        treat_is_a = (h[0] % 2) == 0
    else:
        treat_is_a = random.SystemRandom().random() < 0.5

    if treat_is_a:
        cand_a, cand_b = t_clean, c_clean
        key = {"pair_id": pair["pair_id"], "Candidate_A": "treatment", "Candidate_B": "control"}
    else:
        cand_a, cand_b = c_clean, t_clean
        key = {"pair_id": pair["pair_id"], "Candidate_A": "control", "Candidate_B": "treatment"}

    bundle = {
        "pair_id": pair["pair_id"],
        "prompt": pair.get("canonical_prompt") or pair.get("raw_prompt") or "",
        "Candidate_A": cand_a,
        "Candidate_B": cand_b,
        "rubric": {
            "task_completion": "Binary 0 or 1: did the candidate complete the user's request correctly?",
            "quality_score": "Integer 1-5: overall correctness, clarity, safety, and completeness.",
            "preference": "'A', 'B', or 'tie' based strictly on task outcome (not formatting or verbosity).",
        },
    }
    return bundle, key


def build_judge_prompt(task_prompt: str, cand_a: dict[str, Any], cand_b: dict[str, Any]) -> str:
    return (
        "You are a strict, impartial software engineering evaluator.\n"
        "Compare Candidate_A and Candidate_B strictly on task completion, correctness, and practical quality.\n"
        "Ignore verbosity, boilerplate headings, and stylistic flair unless they improve correctness.\n"
        "Respond ONLY with valid JSON matching this schema:\n"
        '{"A_completed": 0|1, "B_completed": 0|1, "A_quality": 1..5, "B_quality": 1..5, '
        '"preference": "A"|"B"|"tie", "rationale": "concise reason"}\n\n'
        f"## User Task\n{task_prompt}\n\n"
        f"## Candidate_A\nResponse:\n{cand_a.get('assistant_response', '')[:6000]}\n\n"
        f"Workspace Diff:\n{cand_a.get('workspace_diff', '')[:4000]}\n\n"
        f"Verifier Results:\n{json.dumps(cand_a.get('verifier_results', {}))}\n\n"
        f"## Candidate_B\nResponse:\n{cand_b.get('assistant_response', '')[:6000]}\n\n"
        f"Workspace Diff:\n{cand_b.get('workspace_diff', '')[:4000]}\n\n"
        f"Verifier Results:\n{json.dumps(cand_b.get('verifier_results', {}))}\n"
    )


def _call_openai_compat_judge(prompt: str, model: str, base_url: str, api_key: str) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "temperature": 0.0,
        "messages": [{"role": "user", "content": prompt}],
        "response_format": {"type": "json_object"},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    content = data["choices"][0]["message"]["content"]
    return json.loads(content)


def resolve_ab_ba_judgments(
    pass1_ab: dict[str, Any],
    pass2_ba: dict[str, Any],
    arm_a_label: str = "treatment",
    arm_b_label: str = "control",
) -> dict[str, Any]:
    """Reconcile bidirectional AB and BA judge passes; collapse position-inconsistent wins to tie."""
    # Pass 1: A = arm_a_label, B = arm_b_label
    # Pass 2: A = arm_b_label, B = arm_a_label
    p1 = str(pass1_ab.get("preference", "tie")).strip().upper()
    p2 = str(pass2_ba.get("preference", "tie")).strip().upper()

    winner_p1 = arm_a_label if p1 == "A" else (arm_b_label if p1 == "B" else "tie")
    winner_p2 = arm_b_label if p2 == "A" else (arm_a_label if p2 == "B" else "tie")

    swap_consistent = winner_p1 == winner_p2
    if swap_consistent:
        final_winner = winner_p1
    else:
        final_winner = "tie"

    def _avg_score(k_a: str, k_b: str, target_is_a: bool) -> float:
        if target_is_a:
            return 0.5 * (float(pass1_ab.get(k_a, 3.0)) + float(pass2_ba.get(k_b, 3.0)))
        return 0.5 * (float(pass1_ab.get(k_b, 3.0)) + float(pass2_ba.get(k_a, 3.0)))

    scores = {
        arm_a_label: {
            "quality": round(_avg_score("A_quality", "B_quality", True), 3),
            "completed": 1 if _avg_score("A_completed", "B_completed", True) >= 0.5 else 0,
        },
        arm_b_label: {
            "quality": round(_avg_score("A_quality", "B_quality", False), 3),
            "completed": 1 if _avg_score("A_completed", "B_completed", False) >= 0.5 else 0,
        },
    }

    return {
        "winner": final_winner,
        "swap_consistent": swap_consistent,
        "position_bias_flip": not swap_consistent and (winner_p1 != "tie" or winner_p2 != "tie"),
        "treatment_quality": scores["treatment"]["quality"],
        "control_quality": scores["control"]["quality"],
        "treatment_completed": scores["treatment"]["completed"],
        "control_completed": scores["control"]["completed"],
        "pass1_ab": pass1_ab,
        "pass2_ba": pass2_ba,
    }


def run_bidirectional_judge(
    pair: dict[str, Any],
    judge_fn: Callable[[str], dict[str, Any]] | None = None,
    *,
    model: str = "gpt-4o-mini",
    base_url: str | None = None,
    api_key_env: str = "OPENAI_API_KEY",
) -> dict[str, Any]:
    """Run blinded AB and BA pairwise judging on a completed pair."""
    bundle, key = prepare_blind_bundle(pair, seed=0)
    cand_a = bundle["Candidate_A"]
    cand_b = bundle["Candidate_B"]
    task_prompt = bundle["prompt"]

    if judge_fn is None:
        api_key = os.environ.get(api_key_env, "")
        if not api_key:
            raise RuntimeError(f"Environment variable {api_key_env} is not set for automated LLM judge")
        endpoint = base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        judge_fn = lambda p: _call_openai_compat_judge(p, model=model, base_url=endpoint, api_key=api_key)

    p1 = judge_fn(build_judge_prompt(task_prompt, cand_a, cand_b))
    p2 = judge_fn(build_judge_prompt(task_prompt, cand_b, cand_a))
    return resolve_ab_ba_judgments(
        p1,
        p2,
        arm_a_label=key["Candidate_A"],
        arm_b_label=key["Candidate_B"],
    )


def _pair_outcomes(pair: dict[str, Any]) -> dict[str, Any] | None:
    """Extract matched numeric quality and binary completion outcomes from a completed pair."""
    if pair.get("status") != "completed":
        return None
    contam = pair.get("contamination") or {}
    if contam.get("passed") is False:
        return None

    treat = pair.get("treatment") or {}
    ctrl = pair.get("control") or {}
    judge = pair.get("judgment") or {}

    t_ver = (treat.get("verifier_results") or {})
    c_ver = (ctrl.get("verifier_results") or {})

    # Tier 1 deterministic verifier takes priority for binary task completion
    if t_ver.get("ran") and c_ver.get("ran"):
        t_pass = 1 if t_ver.get("all_passed") else 0
        c_pass = 1 if c_ver.get("all_passed") else 0
    elif "treatment_completed" in judge and "control_completed" in judge:
        t_pass = int(judge["treatment_completed"])
        c_pass = int(judge["control_completed"])
    else:
        t_pass = None
        c_pass = None

    if "treatment_quality" in judge and "control_quality" in judge:
        t_qual = float(judge["treatment_quality"])
        c_qual = float(judge["control_quality"])
    elif t_pass is not None and c_pass is not None:
        t_qual = float(t_pass)
        c_qual = float(c_pass)
    else:
        return None

    return {
        "session_id": str(pair.get("session_id") or pair.get("pair_id")),
        "inclusion_probability": max(1e-6, float(pair.get("inclusion_probability") or 1.0)),
        "t_qual": t_qual,
        "c_qual": c_qual,
        "diff": t_qual - c_qual,
        "t_pass": t_pass,
        "c_pass": c_pass,
        "t_cost": float(treat.get("cost_usd") or 0.0),
        "c_cost": float(ctrl.get("cost_usd") or 0.0),
        "t_duration_ms": int(treat.get("duration_ms") or 0),
        "c_duration_ms": int(ctrl.get("duration_ms") or 0),
        "trigger_appropriate": pair.get("trigger_appropriate"),
        "next_turn_user_signal": pair.get("next_turn_user_signal"),
        "position_bias_flip": bool(judge.get("position_bias_flip", False)),
        "is_shadow": bool(pair.get("is_shadow", False)),
    }


def _aggregate_group(rows: list[dict[str, Any]], min_effective_sample: int = 10) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {
            "n_pairs": 0,
            "verdict": "COLLECT_MORE_DATA",
            "reason": "No scored uncontaminated pairs available yet.",
        }

    diffs = [r["diff"] for r in rows]
    clusters = [r["session_id"] for r in rows]
    mean_diff = statistics.mean(diffs)
    sd_diff = statistics.stdev(diffs) if n > 1 else 0.0

    # Horvitz-Thompson IPW mean
    weights = [1.0 / r["inclusion_probability"] for r in rows]
    ipw_mean = sum(w * d for w, d in zip(weights, diffs)) / sum(weights)

    deff, rho, n_clusters = estimate_cluster_deff(diffs, clusters)
    n_eff = n / deff if deff > 0 else float(n)
    se_iid = sd_diff / math.sqrt(n) if n > 1 else 0.0
    se_cluster = math.sqrt(deff) * se_iid
    df = max(n_clusters - 1, 1) if n_clusters < n else max(n - 1, 1)
    t_crit = student_t_ppf(0.975, df) if n > 1 else 0.0
    ci_low = mean_diff - t_crit * se_cluster
    ci_high = mean_diff + t_crit * se_cluster

    # Binary completion & McNemar
    bin_rows = [r for r in rows if r["t_pass"] is not None and r["c_pass"] is not None]
    n_bin = len(bin_rows)
    n11 = sum(1 for r in bin_rows if r["t_pass"] == 1 and r["c_pass"] == 1)
    n10 = sum(1 for r in bin_rows if r["t_pass"] == 1 and r["c_pass"] == 0)
    n01 = sum(1 for r in bin_rows if r["t_pass"] == 0 and r["c_pass"] == 1)
    n00 = sum(1 for r in bin_rows if r["t_pass"] == 0 and r["c_pass"] == 0)
    mcnemar_p = exact_mcnemar_pvalue(n10, n01) if n_bin > 0 else 1.0
    t_pass_rate = (n11 + n10) / n_bin if n_bin else None
    c_pass_rate = (n11 + n01) / n_bin if n_bin else None
    neg_flip_rate = (n01 / n_bin) if n_bin else 0.0

    # Cost per Successful Task (CST)
    t_total_cost = sum(r["t_cost"] for r in rows)
    c_total_cost = sum(r["c_cost"] for r in rows)
    t_passes = n11 + n10
    c_passes = n11 + n01
    t_cst = (t_total_cost / t_passes) if (t_passes > 0 and t_total_cost > 0) else None
    c_cst = (c_total_cost / c_passes) if (c_passes > 0 and c_total_cost > 0) else None
    cst_delta_pct = ((t_cst - c_cst) / c_cst) if (t_cst is not None and c_cst is not None and c_cst > 0) else None

    # Trigger precision (if annotated)
    tp_rows = [r for r in rows if r["trigger_appropriate"] is not None]
    trigger_precision = (
        sum(1 for r in tp_rows if r["trigger_appropriate"]) / len(tp_rows)
        if tp_rows else None
    )

    pos_flips = sum(1 for r in rows if r["position_bias_flip"])
    corrections = [r for r in rows if r["next_turn_user_signal"] in ("correction_or_retry", "continuation")]
    user_correction_rate = (
        sum(1 for r in corrections if r["next_turn_user_signal"] == "correction_or_retry") / len(corrections)
        if corrections else None
    )

    # Operational 5-way decision rule
    if n_eff < min_effective_sample:
        verdict = "COLLECT_MORE_DATA"
        reason = f"Effective sample size N_eff={n_eff:.1f} is below gate {min_effective_sample}."
    elif trigger_precision is not None and trigger_precision < 0.70 and mean_diff >= 0:
        verdict = "REFINE_TRIGGER"
        reason = f"Trigger precision {trigger_precision:.2f} < 0.70 indicates over-triggering tax."
    elif ci_high < 0.0 or (ci_low <= 0.0 and neg_flip_rate > 0.10):
        verdict = "RETIRE_SKILL"
        reason = f"Negative lift (CI [{ci_low:.3f}, {ci_high:.3f}]) or high negative-flip rate ({neg_flip_rate:.1%})."
    elif ci_low > 0.0 or (mcnemar_p < 0.05 and n10 > n01):
        if neg_flip_rate > 0.10:
            verdict = "REWRITE_SKILL"
            reason = f"Positive average lift but negative-flip rate {neg_flip_rate:.1%} exceeds 10%."
        else:
            verdict = "KEEP"
            reason = f"Significant positive paired lift {mean_diff:+.3f} (95% CI [{ci_low:+.3f}, {ci_high:+.3f}])."
    elif cst_delta_pct is not None and cst_delta_pct > 0.25:
        verdict = "REWRITE_SKILL"
        reason = f"No significant quality lift with +{cst_delta_pct:.1%} Cost per Successful Task regression."
    else:
        verdict = "REWRITE_SKILL" if abs(mean_diff) < 0.05 and (ci_high - ci_low) < 0.30 else "COLLECT_MORE_DATA"
        reason = f"Effect inconclusive (mean {mean_diff:+.3f}, 95% CI [{ci_low:+.3f}, {ci_high:+.3f}])."

    return {
        "n_pairs": n,
        "n_clusters": n_clusters,
        "cluster_rho": round(rho, 4),
        "cluster_deff": round(deff, 4),
        "n_effective": round(n_eff, 2),
        "mean_paired_diff": round(mean_diff, 4),
        "ipw_weighted_diff": round(ipw_mean, 4),
        "se_iid": round(se_iid, 4),
        "se_cluster_adjusted": round(se_cluster, 4),
        "ci_95_low": round(ci_low, 4),
        "ci_95_high": round(ci_high, 4),
        "completion": {
            "n_binary": n_bin,
            "treatment_pass_rate": round(t_pass_rate, 4) if t_pass_rate is not None else None,
            "control_pass_rate": round(c_pass_rate, 4) if c_pass_rate is not None else None,
            "lift": round(t_pass_rate - c_pass_rate, 4) if (t_pass_rate is not None and c_pass_rate is not None) else None,
            "n11_both_pass": n11,
            "n10_positive_flips": n10,
            "n01_negative_flips": n01,
            "n00_both_fail": n00,
            "negative_flip_rate": round(neg_flip_rate, 4),
            "mcnemar_exact_p": round(mcnemar_p, 6),
        },
        "economics": {
            "treatment_total_cost_usd": round(t_total_cost, 6),
            "control_total_cost_usd": round(c_total_cost, 6),
            "treatment_cst_usd": round(t_cst, 6) if t_cst is not None else None,
            "control_cst_usd": round(c_cst, 6) if c_cst is not None else None,
            "cst_delta_pct": round(cst_delta_pct, 4) if cst_delta_pct is not None else None,
            "mean_treatment_duration_ms": round(statistics.mean(r["t_duration_ms"] for r in rows), 1),
            "mean_control_duration_ms": round(statistics.mean(r["c_duration_ms"] for r in rows), 1),
        },
        "diagnostics": {
            "trigger_precision": round(trigger_precision, 4) if trigger_precision is not None else None,
            "position_bias_flip_count": pos_flips,
            "live_next_turn_correction_rate": round(user_correction_rate, 4) if user_correction_rate is not None else None,
        },
        "verdict": verdict,
        "reason": reason,
    }


def compute_skill_report(pairs: list[dict[str, Any]], min_effective_sample: int = 10) -> dict[str, Any]:
    """Aggregate all pairs into overall and per-skill causal impact reports."""
    by_skill: dict[str, list[dict[str, Any]]] = defaultdict(list)
    all_rows: list[dict[str, Any]] = []
    contaminated_count = 0
    skipped_count = 0

    for pair in pairs:
        if pair.get("status", "").startswith("skipped"):
            skipped_count += 1
            continue
        if (pair.get("contamination") or {}).get("passed") is False:
            contaminated_count += 1
            continue
        row = _pair_outcomes(pair)
        if row is None:
            continue
        all_rows.append(row)
        skills = pair.get("skills_invoked") or ["__shadow__"]
        for sk in skills:
            by_skill[str(sk)].append(row)

    per_skill = {
        sk: _aggregate_group(rows, min_effective_sample=min_effective_sample)
        for sk, rows in sorted(by_skill.items())
    }
    return {
        "total_pairs_seen": len(pairs),
        "scored_clean_pairs": len(all_rows),
        "contaminated_excluded": contaminated_count,
        "skipped_pairs": skipped_count,
        "overall": _aggregate_group(all_rows, min_effective_sample=min_effective_sample),
        "by_skill": per_skill,
    }


def simulate_methodology(seed: int = 2026) -> dict[str, Any]:
    """Deterministic Monte Carlo proof comparing naive vs. fixed counterfactual methodology."""
    rng = random.Random(seed)

    # Scenario A: True skill lift = +0.35 on quality (scale 0..1), but naive sequential shared workspace
    # lets control see treatment's solved files on 75% of coding turns -> collapses naive estimate!
    true_lift_a = 0.35
    naive_diffs_a: list[float] = []
    fixed_diffs_a: list[float] = []
    for _ in range(60):
        base = rng.uniform(0.3, 0.55)
        y_treat = min(1.0, base + true_lift_a + rng.gauss(0, 0.04))
        y_ctrl_true = max(0.0, base + rng.gauss(0, 0.04))
        # Naive control sees already-edited workspace 75% of the time
        y_ctrl_naive = y_treat - rng.uniform(0.0, 0.03) if rng.random() < 0.75 else y_ctrl_true
        naive_diffs_a.append(y_treat - y_ctrl_naive)
        fixed_diffs_a.append(y_treat - y_ctrl_true)

    # Scenario B: Zero-effect skill (true_lift = 0.0) under unblinded/first-position bias (+0.22)
    # and intra-session clustering (rho ~ 0.65 across 6 sessions x 8 turns = 48 turns)
    naive_false_pos = 0
    fixed_false_pos = 0
    trials = 40
    for _ in range(trials):
        diffs_naive_b: list[float] = []
        diffs_fixed_b: list[float] = []
        clusters_b: list[str] = []
        for s in range(6):
            session_effect = rng.gauss(0, 0.25)
            for _t in range(8):
                eps = rng.gauss(0, 0.12)
                true_d = session_effect + eps
                # Naive adds +0.22 first-position judge bias and ignores clustering
                diffs_naive_b.append(true_d + 0.22)
                # Fixed uses AB/BA swap (cancels position bias) + cluster SE
                diffs_fixed_b.append(true_d)
                clusters_b.append(f"sess-{s}")

        n = len(diffs_naive_b)
        m_naive = statistics.mean(diffs_naive_b)
        se_naive = statistics.stdev(diffs_naive_b) / math.sqrt(n)
        if m_naive - 1.96 * se_naive > 0:
            naive_false_pos += 1

        m_fixed = statistics.mean(diffs_fixed_b)
        deff, _, m_c = estimate_cluster_deff(diffs_fixed_b, clusters_b)
        se_fixed = math.sqrt(deff) * (statistics.stdev(diffs_fixed_b) / math.sqrt(n))
        t_c = student_t_ppf(0.975, max(m_c - 1, 1))
        if m_fixed - t_c * se_fixed > 0:
            fixed_false_pos += 1

    # Scenario C: ATT vs ATE divergence (high ATT +0.40 on 20% triggered turns, 0% recall on 40% missed applicable turns)
    att_true = 0.40
    trigger_recall = 0.3333
    ate_true = att_true * 0.20  # deployed impact across all turns

    return {
        "methodology_holds_as_naive": False,
        "scenario_a_workspace_interference": {
            "true_lift": true_lift_a,
            "naive_estimated_lift": round(statistics.mean(naive_diffs_a), 4),
            "fixed_estimated_lift": round(statistics.mean(fixed_diffs_a), 4),
            "naive_attenuation_bias": round(statistics.mean(naive_diffs_a) - true_lift_a, 4),
            "fixed_error": round(statistics.mean(fixed_diffs_a) - true_lift_a, 4),
        },
        "scenario_b_position_bias_and_clustering": {
            "true_lift": 0.0,
            "trials": trials,
            "naive_false_positive_rate": round(naive_false_pos / trials, 4),
            "fixed_false_positive_rate": round(fixed_false_pos / trials, 4),
        },
        "scenario_c_att_vs_ate": {
            "att_on_triggered_turns": att_true,
            "trigger_recall": trigger_recall,
            "true_deployed_ate": round(ate_true, 4),
            "takeaway": "On-trigger forking alone estimates ATT; pairing with shadow sampling or run-suite is required for Trigger Recall and ATE.",
        },
    }
