# Pre-Test Intelligence Stack: Live Benchmarks, Telemetry, and Signal Triangulation

Use this reference when building a **triangulated shortlist** of 3 to 5 candidate models and starting effort levels before spending evaluation budget.

## Why Single Leaderboards Mislead

Never select a model from a single leaderboard or vendor press release. Four structural distortions invalidate naive leaderboard shopping:

1. **Benchmark saturation (<2-year discrimination shelf life).** Static academic evals lose ranking separation rapidly. Discount saturated benchmarks: MMLU, GSM8K, HumanEval, and MATH Level 5. Even GPQA Diamond (~96% frontier) and MMLU-Pro (88% to 94% frontier cluster) provide minimal separation among top models.
2. **The harness multiplier (10 to >28 percentage point swings).** On agentic suites like SWE-bench, scaffolding differences alone swing scores by 10 to over 28 percentage points relative to a production harness. SWE-bench Verified is retired due to contamination and structurally broken tasks (99 of 100 top scores were self-reported). A meta-audit of 46,559 benchmark records (arXiv:2612.11906) found 74% of cross-source collisions differed by >1pp and 58% by >5pp, with the harness unrecorded in 98% of >1pp disagreements. Always verify whether compared scores used the same harness.
3. **Crowdsourced arena gaming (*The Leaderboard Illusion*, arXiv:2504.20879).** Best-of-N private variant testing and selective retraction can inflate Elo by ~50 points; provider prompt-access asymmetry favors labs with higher Arena share; style and verbosity bias rewards confident bulleted formatting over factual accuracy; coordinated vote rigging is documented. **Rule:** treat Arena gaps under 20 Elo points or with overlapping confidence intervals as statistical ties, and never use Arena for factual, coding, or formal reasoning decisions.
4. **Adoption volume is not accuracy.** Usage leaderboards like OpenRouter Rankings reflect price competitiveness, promotional free tiers, and tokenizer verbosity. A cheap, chatty model wired into bulk apps can rank #1 in token volume without matching frontier accuracy.

## The Five-Layer Triangulated Intelligence Stack

Cross-check candidates across at least three layers (always including Layer 1, Layer 2, and Layer 3 or 5).

| Layer | Authoritative Sources | What to Extract (Model + Effort + Cost) | Key Blind Spot |
| :--- | :--- | :--- | :--- |
| **1. Independent Multi-Axis Evaluators** | **Artificial Analysis** (`https://artificialanalysis.ai/models`, `https://artificialanalysis.ai/indexes`); **Epoch AI** (`https://epoch.ai`, Capabilities Index via IRT, FrontierMath, price Pareto); **Stanford HELM** (`https://crfm.stanford.edu/helm/`, Capabilities, MedHELM, Finance, Long Context, Safety); **METR Time Horizons** (`https://metr.org/time-horizons/`) | Best pre-test filter for **model + effort + cost**. Artificial Analysis benchmarks explicit effort levels (`low`, `medium`, `high`, `xhigh`, `max`) and reports weighted USD cost per Intelligence/domain Index task plus provider speed. METR 50% and 80% human-equivalent task-duration horizons gauge multi-hour agent reliability. | Composite indexes may not match your vertical; METR horizons track verifiable software/cyber tasks rather than ambiguous business workflows. |
| **2. Contamination-Resistant & Dynamic Suites** | **Scale AI SEAL** (`https://labs.scale.com/leaderboard`: SWE-Bench Pro, HLE, MultiChallenge, Professional Reasoning); **LiveBench** (`https://livebench.ai`); **Terminal-Bench**; **Aider Polyglot** | Strongest guard against memorization and scaffold inflation. SEAL runs identical tooling across models with explicit effort tags and 95% CIs. LiveBench refreshes objective ground-truth items monthly with no LLM judge. Aider surfaces real diff-edit `pass@2` and run cost. | Dynamic pools like LiveBench drift slightly in cross-month comparability as questions rotate. |
| **3. Real-World Production Telemetry** | **OpenRouter Rankings** (`https://openrouter.ai/rankings`) and live catalog (`python3 scripts/fetch_live_models.py`) | Separates bulk production workhorses from high-spend coding/reasoning leaders; filterable by category, tool calling, and context length. `fetch_live_models.py --endpoints <id>` exposes open-weight provider price spreads (up to 13x) and quantization tags (`fp8` vs `fp4`/`int4`). | Skews toward developer and multi-model apps; measures adoption and cost efficiency rather than raw accuracy. |
| **4. Crowdsourced Human Preference** | **Arena** (formerly LMArena; topic-filtered leaderboards with confidence intervals) | Secondary sanity check strictly for conversational voice, creative drafting, and open-ended helpfulness when filtered to your topic and read by CI bands. | Best-of-N private testing, style/verbosity bias, and data asymmetry. Never use standalone. |
| **5. Primary Artifacts & Practitioner Channels** | Official **Model / System Cards** and vendor docs (pricing, context cliffs, effort matrices, deprecations); **Interconnects** (Nathan Lambert), **Simon Willison**, **Hamel Husain**, **Eugene Yan**, **Chip Huyen**, **Latent Space / AINews**, `r/LocalLLaMA`, Hacker News, **ZenML LLMOps Database** | Exposes failure modes leaderboards miss: quantization breakage, multilingual quirks, over-refusal rates, tokenizer inflation (~30% jumps across versions), silent API drift, and production architecture trade-offs. | Anecdotal and vulnerable to hype or sample bias; treat reports as hypotheses to test on your eval set. |

## Four-Step Pre-Test Shortlisting Procedure

1. **Pull live catalog scoped to the user's provider and effective pricing:**
   ```bash
   # Public multi-provider aggregator (OpenRouter retail)
   python3 scripts/fetch_live_models.py --require-tools --require-reasoning --min-context 128000 --sort-by intelligence_index --limit 15

   # Single vendor with negotiated contract prices
   python3 scripts/fetch_live_models.py --provider anthropic --price-override "sonnet=2/10" --price-override "opus=3/15" --only-overridden

   # Corporate rate-card JSON or live internal gateway
   python3 scripts/fetch_live_models.py --catalog-overrides .model-selection.json
   python3 scripts/fetch_live_models.py --gateway-url https://llm.corp.internal/v1 --gateway-api-key-env CORP_LLM_KEY
   ```
   Use `--open-weight` or `--closed-only`, `--input-modality`, `--max-age-days 90`, or domain sort keys (`engineering_index`, `finance_and_accounting_index`, `legal_index`, `healthcare_and_medical_index`, `cyber_index`, `multilingual_index`).
2. **Locate the cost-effort knee using effective prices (Layer 1):** Check Artificial Analysis for Intelligence or domain Index across explicit effort levels (`low`, `medium`, `high`, `xhigh`). When custom contract prices apply, keep the public capability scores and effort behavior from Layer 1, but recompute the cost-effort knee against the user's *effective contract rates* rather than public retail prices: identical public benchmarks shift the Pareto winner across different provider deals. Check METR Time Horizons for multi-hour agent workflows, or Stanford HELM for regulated verticals (medical, finance, safety).
3. **Verify contamination-resistant confidence intervals (Layer 2):** Cross-check your top 3 to 5 candidates on Scale SEAL, LiveBench, Terminal-Bench, or Aider Polyglot. Confirm that 95% confidence intervals actually separate the leader from cheaper runners-up before paying a frontier premium.
4. **Audit telemetry, provider spread, and system-card traps (Layers 3 & 5):** Check OpenRouter category rankings; for open-weight candidates run:
   ```bash
   python3 scripts/fetch_live_models.py --endpoints <model_id>
   ```
   Read the candidate's System Card and scan practitioner channels for tokenizer expansion, changed default effort levels, 4-bit quantization drops, or over-refusal rates.

## Diagnosing Cross-Layer Disagreements

Treat disagreement between layers as a primary diagnostic signal rather than averaging scores blindly:

| Disagreement Pattern | Likely Root Cause | Action |
| :--- | :--- | :--- |
| **High Arena Elo, weak SEAL / LiveBench** | Style/verbosity inflation, private best-of-N selection, or prompt-distribution mismatch | Discount Arena for technical or factual tasks; keep candidate only for tone/copywriting tests. |
| **High OpenRouter volume, mid Intelligence Index** | Strong price-efficiency, free tier, or bulk workflow adoption | Prime candidate for routine workflow steps, classification, extraction, or the cheap tier of a cascade. |
| **High vendor model-card score, lower independent SEAL / Aider** | Proprietary agent scaffold lift or benchmark-specific tuning | Budget for your own harness performance, not vendor headline numbers; test in your actual scaffold. |
| **High Artificial Analysis score, poor practitioner reports on `r/LocalLLaMA` / HN** | Quantization sensitivity, silent API/effort default shift, over-refusal, or long-context KV-cache bug | Inspect exact served quantization (`--endpoints`), check refusal rates, and test at full production context length. |
