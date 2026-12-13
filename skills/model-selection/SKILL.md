---
name: model-selection
description: Selects the optimal AI model, hosting path (closed API, serverless open-weight, or self-hosted), and test-time reasoning effort for a task using live benchmarks, production telemetry, custom provider catalogs or contract pricing, and statistical evaluation rules. Use this skill whenever the user asks which LLM or subagent model to pick, what reasoning effort or thinking level to configure, whether a model is overkill or underpowered, how to route or cascade across models, how to compare open-weight vs. closed APIs or calculate self-hosting break-even TCO, how to design a statistically powered model bake-off or calibrate an LLM judge, or when and how to upgrade or migrate a production model. Do not use for implementing model fine-tuning or RL training loops, generic prompt copywriting, or debugging application code unrelated to model choice or evaluation.
license: MIT
compatibility: Requires Python 3.10+ for bundled scripts and internet access for live benchmark and model catalog lookups.
metadata:
  version: "1.1"
  domain: "ai-engineering"
---

# Model and Reasoning Effort Selection

Inference prices for fixed capability drop roughly 13x per year (up to 75x right after frontier debuts), and over 80% of production traffic runs on models released in the last 90 days. Treat memorized model rankings, effort defaults, and token prices as stale: discover the user's active provider catalog and effective pricing first, fetch live public capability benchmarks, and rank eligible candidates on **Cost per Successful Task** rather than sticker token rates.

## Branch Router

Load only the reference file(s) required for the user's request:

- **Shortlisting models or subagents from public benchmarks and telemetry:** follow the Core Decision Workflow below and read [references/pre-test-intelligence-stack.md](references/pre-test-intelligence-stack.md).
- **Tuning reasoning effort, diagnosing overkill/underpower, or designing routing/cascades:** read [references/effort-and-routing.md](references/effort-and-routing.md).
- **Running a statistical bake-off, calibrating an LLM judge, or evaluating open-weight / self-hosted TCO:** read [references/bakeoff-stats-and-tco.md](references/bakeoff-stats-and-tco.md).
- **Deciding whether to upgrade a production model, auditing deprecation risk, or migrating without regressions:** read [references/lifecycle-and-migration.md](references/lifecycle-and-migration.md).
- **Structuring an enterprise contract rate-card file:** copy [assets/catalog-overrides.example.json](assets/catalog-overrides.example.json).

## Bundled Scripts

Run scripts from the skill root using relative paths (`--help` documents every flag and exit code):

- **`scripts/fetch_live_models.py`** discovers workspace/env provider signals (`--discover-env`), fetches live public model specs, reasoning effort controls, deprecation dates, and Artificial Analysis domain indexes, overlays custom provider filters (`--provider`), inline contract prices (`--price-override`), corporate catalog files (`--catalog-overrides` / `MODEL_SELECTION_CATALOG`), or live internal gateways (`--gateway-url` + `--gateway-api-key-env`), and audits open-weight provider price/quantization spreads (`--endpoints <model_id>`).
- **`scripts/eval_economics.py`** computes deterministic quantitative outputs:
  - `task-cost`: Cost per Successful Task (retries, agentic step multipliers, cache ratios, human rework) and verify-then-escalate cascade savings.
  - `tco-breakeven`: Self-hosting vs. serverless open-weight API break-even utilization and monthly volume.
  - `paired-diff`: Evan Miller question-level paired differences, cluster-adjusted SEs (`DEFF`), small-sample CLT warnings, and MUSCLE negative-flip counts.
  - `sample-size`: MDE power analysis and Rule of Three zero-failure safety-gate trial counts.
  - `judge-kappa`: Cohen's kappa gold-set calibration gate (`>= 0.70` pass) and bidirectional swap consistency.

## Core Decision Workflow

Execute these six steps in order when selecting a model and reasoning effort for a task:

### Step 1: Discover or Confirm Provider Scope and Effective Pricing
Identical public benchmarks yield different optimal models under different provider deals (a single-vendor Anthropic contract, a 100+ model OpenRouter setup, and a corporate gateway with discounted open-weight deals each have a different Cost per Successful Task frontier). Determine the active conditions before ranking models:

1. Run read-only environment discovery (inspects env var *names* and non-secret config files only; never read or print secret API keys):
   ```bash
   python3 scripts/fetch_live_models.py --discover-env
   ```
2. Check the user's prompt and workspace docs (`AGENTS.md`, `.model-selection.json`, `MODEL_SELECTION_CATALOG`) for:
   - **Eligible providers / models:** single vendor (e.g., Anthropic-only, OpenAI-only, Gemini-only), cloud reseller (Bedrock, Vertex, Azure), multi-model aggregator (OpenRouter), or internal corporate gateway.
   - **Effective pricing:** standard public retail rates vs. negotiated contract prices or internal chargeback rates.
3. If provider scope or public vs. custom pricing is still unknown, ask the user concisely which provider(s)/gateway are available and whether custom contract token prices apply before proceeding to Step 3.

*Done when:* eligible provider/model scope and effective pricing source (public retail, inline contract overrides, rate-card JSON, or live gateway) are explicitly confirmed.

### Step 2: Lock Hard Constraints and Task Regime
Extract hard attributes that filter out candidates before benchmarking:
- Hosting and policy constraints (open-weight requirement, data residency, zero-data-retention, license terms).
- Technical requirements (required modalities, tool calling, structured outputs, p95 context length, interactive latency SLA).
- Complexity regime and verifier availability: classify as *low-complexity routine* (extraction, routing, formatting), *moderate reasoning* (single-task coding, analysis, math), or *long-horizon agentic* (multi-step planning, tool loops), and note whether a deterministic verifier exists (tests, compiler, schema, SQL).

*Done when:* hard filters, complexity regime, and verifier availability are listed explicitly.

### Step 3: Pull Scoped Catalog, Effective Pricing, and Triangulated Benchmarks
Run `scripts/fetch_live_models.py` scoped to the provider and pricing discovered in Step 1:

```bash
# Public multi-provider aggregator (e.g., OpenRouter retail)
python3 scripts/fetch_live_models.py --require-tools --require-reasoning --min-context 128000 --sort-by intelligence_index --limit 15

# Single vendor with inline contract prices (prompt/completion USD per 1M tokens, or single flat rate)
python3 scripts/fetch_live_models.py --provider anthropic --price-override "sonnet=2/10" --price-override "opus=3/15" --price-override "fable=4/20" --only-overridden

# Corporate contract file or live internal OpenAI/LiteLLM gateway
python3 scripts/fetch_live_models.py --catalog-overrides .model-selection.json
python3 scripts/fetch_live_models.py --gateway-url https://llm.corp.internal/v1 --gateway-api-key-env CORP_LLM_KEY
```

Cross-check the top eligible candidates across at least three independent layers from [references/pre-test-intelligence-stack.md](references/pre-test-intelligence-stack.md):
1. **Layer 1 (Multi-axis evaluators):** Artificial Analysis capability by explicit effort level (re-evaluating the cost knee against the user's *effective* contract prices when overrides apply), Epoch AI, Stanford HELM, or METR Time Horizons (for multi-hour agents).
2. **Layer 2 (Contamination-resistant CIs):** Scale AI SEAL, LiveBench, Terminal-Bench, or Aider Polyglot, confirming 95% confidence intervals separate leaders from cheaper runners-up.
3. **Layer 3 & 5 (Telemetry and primary artifacts):** OpenRouter category rankings, `fetch_live_models.py --endpoints <id>` for open-weight quantization/price spreads, vendor System Cards/pricing docs, and practitioner failure reports.

*Done when:* 3 to 5 pinned eligible snapshots have verified effective pricing, context-cliff rules, and multi-layer capability evidence (with any cross-layer disagreement explicitly diagnosed).

### Step 4: Pair Reasoning Effort and Orchestration Architecture
Assign an explicit starting effort parameter per candidate using [references/effort-and-routing.md](references/effort-and-routing.md):
- Low-complexity routine steps: standard non-thinking model or `minimal`/`low` effort.
- Complex reasoning or agent planning: start at `medium`/`high`, step down first during testing, and escalate to `xhigh`/`max` only when evals prove positive ROI.
- Check orchestration before committing to a single monolithic model: apply **frontier-first downgrade** for new workflows, a **verify-then-escalate** effort or model cascade whenever an automated verifier exists, or **session-boundary routing** when traffic mixes trivial and hard tasks.

*Done when:* every shortlisted candidate has a named provider effort setting, a non-truncating `max_output_tokens` headroom rule, and an orchestration posture that respects prompt-cache boundaries.

### Step 5: Model Cost per Successful Task (and Open-Weight TCO if Applicable)
Compute realistic unit economics with `scripts/eval_economics.py task-cost` using the user's **effective pricing** (contract overrides or public retail), incorporating retry multipliers, agentic step counts, cached vs. uncached input ratios, long-context pricing cliffs, and human escalation rework. If self-hosting is on the table, run `scripts/eval_economics.py tco-breakeven` comparing dedicated GPUs (with headroom and ops overhead) against **the exact same open-weight model on a serverless API**.

*Done when:* eligible candidates are ranked by Cost per Successful Task (and break-even utilization when self-hosting is evaluated), not per-token sticker price.

### Step 6: Deliver the Decision Brief and Verification Plan
Present the recommendation using the Output Template below. Include a statistically sized bake-off plan (`scripts/eval_economics.py sample-size`) for new workloads, or the seven-step zero-regression migration checklist ([references/lifecycle-and-migration.md](references/lifecycle-and-migration.md)) for production upgrades.

*Done when:* the final reply includes provider/pricing scope, pinned model snapshots, explicit effort settings, live sources with check dates, Cost per Successful Task numbers, integration/failure traps, and concrete verification next steps.

## High-Value Gotchas

- **Verify provider scope and live data first:** Never assume public OpenRouter availability or retail prices, and never recommend rankings or prices from training memory. Scope the catalog to the user's actual provider/contracts first, then overlay live public capability benchmarks.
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

**Date Checked:** YYYY-MM-DD | **Provider & Pricing Scope:** [Provider/Gateway | Public Retail vs. Custom Contract] | **Task Regime:** [Low-Complexity / Moderate Reasoning / Long-Horizon Agent] | **Verifier Available:** [Yes (type) / No]

## Shortlist Comparison
| Role / Tier | Pinned Model ID | Effort Setting | Live Benchmark Evidence (Layer 1 & 2) | Est. Cost / Successful Task | Key Caveat / Trap |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Primary / Frontier | ... | ... | ... | $... | ... |
| Cost-Efficient / Downgrade | ... | ... | ... | $... | ... |
| Open-Weight Option | ... | ... | ... | $... | ... |

## Recommended Architecture
- **Selected Model & Effort:** [Pinned ID, exact effort parameter, max_output_tokens headroom]
- **Orchestration:** [Single model / Frontier-first downgrade / Verify-then-escalate cascade / Session-boundary router]
- **Economic Summary:** [Key Cost per Successful Task and/or TCO break-even numbers from `eval_economics.py` using effective pricing]

## Integration & Failure Traps to Guard Against
- [Tokenizer/context cliff, quantization/kernel check, effort API gotcha, refusal posture, or deprecation window]

## Verification Next Step
- [Two-stage frozen-harness bake-off size via `sample-size`, paired-diff + negative-flip audit, or 7-step migration gate]
```
