---
name: model-selection
description: Selects the optimal AI model, hosting path (closed API, serverless open-weight, or self-hosted), and test-time reasoning effort for a task using live benchmarks, production telemetry, pricing cliffs, and statistical evaluation rules. Use this skill whenever the user asks which LLM or subagent model to pick, what reasoning effort or thinking level to configure, whether a model is overkill or underpowered, how to route or cascade across models, how to compare open-weight vs. closed APIs or calculate self-hosting break-even TCO, how to design a statistically powered model bake-off or calibrate an LLM judge, or when and how to upgrade or migrate a production model. Do not use for implementing model fine-tuning or RL training loops, generic prompt copywriting, or debugging application code unrelated to model choice or evaluation.
license: MIT
compatibility: Requires Python 3.10+ for bundled scripts and internet access for live benchmark and model catalog lookups.
metadata:
  version: "1.0"
  domain: "ai-engineering"
---

# Model and Reasoning Effort Selection

Inference prices for fixed capability drop roughly 13x per year (up to 75x right after frontier debuts), and over 80% of production traffic runs on models released in the last 90 days. Treat memorized model rankings, effort defaults, and token prices as stale: fetch live catalog, benchmark, and pricing data on every run, and rank candidates on **Cost per Successful Task** rather than sticker token rates.

## Branch Router

Load only the reference file(s) required for the user's request:

- **Shortlisting models or subagents from public benchmarks and telemetry:** follow the Core Decision Workflow below and read [references/pre-test-intelligence-stack.md](references/pre-test-intelligence-stack.md).
- **Tuning reasoning effort, diagnosing overkill/underpower, or designing routing/cascades:** read [references/effort-and-routing.md](references/effort-and-routing.md).
- **Running a statistical bake-off, calibrating an LLM judge, or evaluating open-weight / self-hosted TCO:** read [references/bakeoff-stats-and-tco.md](references/bakeoff-stats-and-tco.md).
- **Deciding whether to upgrade a production model, auditing deprecation risk, or migrating without regressions:** read [references/lifecycle-and-migration.md](references/lifecycle-and-migration.md).

## Bundled Scripts

Run scripts from the skill root using relative paths (`--help` documents every flag and exit code):

- **`scripts/fetch_live_models.py`** fetches live models, pricing (including long-context cliffs and cache discounts), supported reasoning effort levels, deprecation dates, and Artificial Analysis domain indexes from OpenRouter's public API. Use `--endpoints <model_id>` to inspect open-weight provider price spreads and served quantizations (`fp8`, `bf16`, `fp4`, `int4`).
- **`scripts/eval_economics.py`** computes deterministic quantitative outputs:
  - `task-cost`: Cost per Successful Task (retries, agentic step multipliers, cache ratios, human rework) and verify-then-escalate cascade savings.
  - `tco-breakeven`: Self-hosting vs. serverless open-weight API break-even utilization and monthly volume.
  - `paired-diff`: Evan Miller question-level paired differences, cluster-adjusted SEs (`DEFF`), small-sample CLT warnings, and MUSCLE negative-flip counts.
  - `sample-size`: MDE power analysis and Rule of Three zero-failure safety-gate trial counts.
  - `judge-kappa`: Cohen's kappa gold-set calibration gate (`>= 0.70` pass) and bidirectional swap consistency.

## Core Decision Workflow

Execute these five steps in order when selecting a model and reasoning effort for a task:

### Step 1: Lock Hard Constraints and Task Regime
Extract hard attributes that filter out candidates before benchmarking:
- Hosting and policy constraints (open-weight requirement, data residency, zero-data-retention, license terms).
- Technical requirements (required modalities, tool calling, structured outputs, p95 context length, interactive latency SLA).
- Complexity regime and verifier availability: classify as *low-complexity routine* (extraction, routing, formatting), *moderate reasoning* (single-task coding, analysis, math), or *long-horizon agentic* (multi-step planning, tool loops), and note whether a deterministic verifier exists (tests, compiler, schema, SQL).

*Done when:* hard filters, complexity regime, and verifier availability are listed explicitly.

### Step 2: Pull Live Catalog, Pricing, and Triangulated Benchmarks
Run `scripts/fetch_live_models.py` with the task's hard filters:

```bash
python3 scripts/fetch_live_models.py --require-tools --require-reasoning --min-context 128000 --sort-by intelligence_index --limit 15
```

Cross-check the top candidates across at least three independent layers from [references/pre-test-intelligence-stack.md](references/pre-test-intelligence-stack.md):
1. **Layer 1 (Multi-axis evaluators):** Artificial Analysis cost-per-task vs. Intelligence/domain Index by explicit effort level, Epoch AI, Stanford HELM, or METR Time Horizons (for multi-hour agents).
2. **Layer 2 (Contamination-resistant CIs):** Scale AI SEAL, LiveBench, Terminal-Bench, or Aider Polyglot, confirming 95% confidence intervals separate leaders from cheaper runners-up.
3. **Layer 3 & 5 (Telemetry and primary artifacts):** OpenRouter category rankings, `fetch_live_models.py --endpoints <id>` for open-weight quantization/price spreads, vendor System Cards/pricing docs, and practitioner failure reports.

*Done when:* 3 to 5 pinned candidate snapshots have live verified pricing, context-cliff rules, and multi-layer evidence (with any cross-layer disagreement explicitly diagnosed).

### Step 3: Pair Reasoning Effort and Orchestration Architecture
Assign an explicit starting effort parameter per candidate using [references/effort-and-routing.md](references/effort-and-routing.md):
- Low-complexity routine steps: standard non-thinking model or `minimal`/`low` effort.
- Complex reasoning or agent planning: start at `medium`/`high`, step down first during testing, and escalate to `xhigh`/`max` only when evals prove positive ROI.
- Check orchestration before committing to a single monolithic model: apply **frontier-first downgrade** for new workflows, a **verify-then-escalate** effort or model cascade whenever an automated verifier exists, or **session-boundary routing** when traffic mixes trivial and hard tasks.

*Done when:* every shortlisted candidate has a named provider effort setting, a non-truncating `max_output_tokens` headroom rule, and an orchestration posture that respects prompt-cache boundaries.

### Step 4: Model Cost per Successful Task (and Open-Weight TCO if Applicable)
Compute realistic unit economics with `scripts/eval_economics.py task-cost`, incorporating retry multipliers, agentic step counts, cached vs. uncached input ratios, long-context pricing cliffs, and human escalation rework. If self-hosting is on the table, run `scripts/eval_economics.py tco-breakeven` comparing dedicated GPUs (with headroom and ops overhead) against **the exact same open-weight model on a serverless API**.

*Done when:* candidates are ranked by Cost per Successful Task (and break-even utilization when self-hosting is evaluated), not per-token sticker price.

### Step 5: Deliver the Decision Brief and Verification Plan
Present the recommendation using the Output Template below. Include a statistically sized bake-off plan (`scripts/eval_economics.py sample-size`) for new workloads, or the seven-step zero-regression migration checklist ([references/lifecycle-and-migration.md](references/lifecycle-and-migration.md)) for production upgrades.

*Done when:* the final reply includes pinned model snapshots, explicit effort settings, live sources with check dates, Cost per Successful Task numbers, integration/failure traps, and concrete verification next steps.

## High-Value Gotchas

- **Verify live data first:** Never recommend model rankings, effort defaults, or prices from training memory; run `scripts/fetch_live_models.py` and fetch current leaderboard/vendor docs.
- **Ignore saturated and gamed single leaderboards:** MMLU, GSM8K, HumanEval, MATH L5, and retired SWE-bench Verified do not separate current frontier models. Scaffolding swings SWE-bench by 10 to >28pp. Treat Arena gaps under 20 Elo or overlapping CIs as ties and exclude Arena for factual or coding work.
- **Normalize past sticker prices:** Tokenizer counts can jump ~30% across point releases, long-context cliffs (e.g., >272K) can double input rates, and human rework on escalations dwarfs token savings. Always compare Cost per Successful Task.
- **Prevent thinking truncation and inverse scaling:** Reserve generous `max_output_tokens` (>=25,000 on OpenAI reasoning sweeps) so thinking never truncates mid-derivation. Clean noisy context rather than cranking effort (noisy distractors trigger inverse scaling).
- **Check provider effort API traps:** Anthropic deprecates `budget_tokens` (HTTP 400 on Claude 4.7+) in favor of `output_config.effort` + adaptive thinking and shifts default effort across releases; Gemini drops `minimal` on newer non-Flash tiers and bills full internal thought tokens; OpenAI `reasoning.context` can inflate multi-turn bills.
- **Respect prompt-cache boundaries when routing:** Never switch models mid-conversation on warm long-context agent caches (up to 90% read discount); route only at task, session, or subagent boundaries.
- **Audit open-weight quantization and self-host comparators:** Compare self-hosting against serverless APIs serving the *same* open-weight model, not closed flagships. Inspect `--endpoints` for `fp4`/`int4` reasoning drops and verify serving kernels at max production context.
- **Pin snapshots and log returned IDs:** Never deploy floating aliases in production, and always log the exact model ID *returned* by the API to detect silent fallbacks or auto-upgrades.

## Recommendation Output Template

Adapt sections as needed while preserving every evidence field:

```markdown
# Model & Effort Recommendation: [Task Name]

**Date Checked:** YYYY-MM-DD | **Task Regime:** [Low-Complexity / Moderate Reasoning / Long-Horizon Agent] | **Verifier Available:** [Yes (type) / No]

## Shortlist Comparison
| Role / Tier | Pinned Model ID | Effort Setting | Live Benchmark Evidence (Layer 1 & 2) | Est. Cost / Successful Task | Key Caveat / Trap |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Primary / Frontier | ... | ... | ... | $... | ... |
| Cost-Efficient / Downgrade | ... | ... | ... | $... | ... |
| Open-Weight Option | ... | ... | ... | $... | ... |

## Recommended Architecture
- **Selected Model & Effort:** [Pinned ID, exact effort parameter, max_output_tokens headroom]
- **Orchestration:** [Single model / Frontier-first downgrade / Verify-then-escalate cascade / Session-boundary router]
- **Economic Summary:** [Key Cost per Successful Task and/or TCO break-even numbers from `eval_economics.py`]

## Integration & Failure Traps to Guard Against
- [Tokenizer/context cliff, quantization/kernel check, effort API gotcha, refusal posture, or deprecation window]

## Verification Next Step
- [Two-stage frozen-harness bake-off size via `sample-size`, paired-diff + negative-flip audit, or 7-step migration gate]
```
