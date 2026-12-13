---
name: skill-impact-eval
description: Evaluates the causal impact of Agent Skills on task completion, output quality, latency, and Cost per Successful Task using counterfactual conversation forks, isolated pre-turn workspace sandboxes, and blinded AB/BA statistical analysis. Use this skill when the user wants to measure whether a skill actually improves agent results, audit an A/B or forked-conversation skill evaluation methodology, configure counterfactual skill sampling in OpenCode, Claude Code, or Hermes, grade paired with-skill vs. without-skill trajectories blindly, or decide whether to keep, refine triggers, rewrite, or retire a skill. Do not use for selecting which base LLM or reasoning effort to buy (use model-selection), writing generic unit tests unrelated to skill evaluation, or authoring a brand-new skill from scratch without evaluation data.
license: MIT
compatibility: Requires Python 3.10+ for bundled zero-dependency statistical analysis and blinding scripts.
metadata:
  version: "1.2"
  domain: "ai-engineering"
---

# Counterfactual Skill Impact Evaluation

Measuring whether an Agent Skill improves real work requires isolating the causal effect $Y_{s,k}(1) - Y_{s,k}(0)$ on the exact same pre-turn conversation history $H_{s,k-1}$ and workspace state $W_{s,k-1}$. Naive "fork when a skill runs and compare after" protocols fail silently due to shared-workspace mutation races, backdoor `SKILL.md` reads, ATT vs. ATE estimand confusion, unblinded position bias, and intra-session clustering.

## Branch Router

Load only the reference file(s) needed for the current request:

- **Auditing or designing a counterfactual skill evaluation methodology, preventing leakage, or separating ATT from ATE:** read [references/methodology-and-threats.md](references/methodology-and-threats.md).
- **Scoring pairs blindly (AB/BA swap), computing clustered paired CIs, McNemar exact p-values, CST deltas, or issuing KEEP/RETIRE verdicts:** read [references/scoring-and-statistics.md](references/scoring-and-statistics.md).

## Bundled Script

Run `scripts/analyze_skill_eval.py` from the skill root (`--help` documents every subcommand and exit code):

- `report <pairs_dir_or_json>`: Computes cluster-adjusted paired 95% CIs ($\text{DEFF}$), Horvitz-Thompson IPW lift, exact two-sided McNemar $p$-values, Negative-Flip Rate, Cost per Successful Task (CST) delta, and per-skill operational verdicts.
- `resolve-blind --pass1 <json> --pass2 <json>`: Reconciles bidirectional AB and BA judge passes, collapsing position-inconsistent verdicts to `tie`.
- `verify-methodology`: Runs a deterministic Monte Carlo check quantifying workspace-interference bias, position bias, and cluster false-positive inflation under naive vs. fixed evaluation.

## Core Evaluation Workflow

Execute these five steps in order:

### Step 1: Verify Isolation and Eligibility Gates
Confirm that the evaluation setup enforces all five pre-run causal invariants from [references/methodology-and-threats.md](references/methodology-and-threats.md):
1. **Pre-turn workspace isolation:** Control forks execute in an isolated pre-turn git worktree or directory copy, never the live working directory.
2. **Pre-turn transcript boundary:** History is forked strictly before user turn $u_k$ ($H_{k-1}$ only), with explicit `/skill-name` wrappers canonicalized to clean task text.
3. **Prior-turn carry-over gate:** Turns where skill $S$ was already loaded in $H_{k-1}$ are excluded as `skipped_contaminated_history`.
4. **Triple-locked control ablation:** Skill tools are disabled, frozen system-prompt snapshots are turned off or scrubbed, and direct `Read`/`Grep`/`Bash` access to `SKILL.md` and skill directories is blocked and audited post-run.
5. **External side-effect guardrail:** Irreversible remote mutations (`git push`, `gh pr create`, deploys, external `POST`s) are skipped or blocked in control forks.

*Done when:* every isolation invariant and eligibility gate is verified or gaps are explicitly flagged before interpreting results.

### Step 2: Match the Estimand to the Question
State explicitly which causal quantity the collected data estimates:
- **On-trigger sampling (`sample_rate` on $D_k = 1$):** Estimates **ATT** (conditional lift when the skill activates) plus **Trigger Precision** and over-trigger token tax.
- **Unconditional / shadow sampling (`shadow_sample_rate`) or paired offline suite:** Required to measure **Trigger Recall** (missed activations) and deployed **ITT / ATE**.

*Done when:* the estimand (ATT vs. ATE) and exact inclusion probabilities $p_i$ are documented.

### Step 3: Run Tier-1 Deterministic Verification
Whenever the task has objective checks (tests, typechecks, linters, schema validators), execute identical verification commands on both post-treatment and post-control isolated states. Record binary pass/fail, diff size, latency, token spend, and Cost per Successful Task ($\text{CST} = \bar{C} / \hat{p}_{\text{pass}}$).

*Done when:* deterministic pass/fail and CST metrics are recorded for all verifiable pairs.

### Step 4: Run Tier-2 Double-Blind AB/BA Grading
Scrub all `Skill`/`skill`/`skill_view` tool calls, skill names, and temporary sandbox paths from both arms, randomize `Candidate_A` / `Candidate_B` labels against a sealed key, and grade in both `(A, B)` and `(B, A)` orders anchored strictly to task outcomes. Collapse swap-inconsistent preferences to `tie` and track position-bias flip rate.

*Done when:* all pairs have scrubbed, position-swap-reconciled judgments with contamination checks passing.

### Step 5: Compute Clustered Statistics and Issue an Operational Verdict
Run the bundled analyzer on the scored pairs:

```bash
python3 scripts/analyze_skill_eval.py report <pairs_dir_or_json>
```

Assign one of five verdicts per skill using [references/scoring-and-statistics.md](references/scoring-and-statistics.md):
- **`KEEP`**: Significant positive lift (or CST reduction with non-inferior quality) and Negative-Flip Rate $\le 10\%$.
- **`REFINE_TRIGGER`**: Positive on-domain lift, but Trigger Precision or Recall $< 0.70$.
- **`REWRITE_SKILL`**: Acceptable trigger precision, but neutral/negative lift or Negative-Flip Rate $> 10\%$.
- **`RETIRE_SKILL`**: Statistically significant negative lift or severe CST regression with no quality gain.
- **`COLLECT_MORE_DATA`**: Effective sample size $N_{\text{eff}} = N / \text{DEFF}$ is below the power gate (default `10`).

*Done when:* every evaluated skill has a quantitative summary table (N, $N_{\text{eff}}$, clustered 95% CI, McNemar $p$, Negative-Flip Rate, CST delta) and an explicit operational verdict.
