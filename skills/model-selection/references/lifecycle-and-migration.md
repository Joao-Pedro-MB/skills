# Production Model Lifecycle, Update Triggers, and Zero-Regression Migration

Use this reference when deciding whether to switch a production model, auditing deprecation risk, investigating silent model drift, or planning a safe cutover.

## 1. Market Forces and Architectural Priority

- **Rapid capability deflation:** Reaching a fixed benchmark capability has dropped roughly **47% per quarter (~13x/year)** since 2023, peaking at **66% per quarter (~75x/year)** right after a capability debuts at the frontier before moderating to ~32% per quarter (~4.7x/year) two years later (Epoch AI, Sept 2026; conservative MIT FutureTech modeling estimates 5x to 10x/year). OpenRouter production telemetry shows **84% of token volume runs on models under 3 months old** (<6% on models older than 6 months).
- **Architectural optimizations beat model churn:** In OpenRouter's 2026 decomposition of an 84% blended token price drop, **prompt caching (+33pp)** and **routing traffic to open-weight models (+28pp)** drove most savings, while cheaper new model launches contributed only **+3pp**. Tightening context compaction (e.g., 150K to 90K tokens on 10K-token turns) can cut per-request cost by 70% without changing models. Capture caching, compaction, and effort-sweep wins before churning model IDs for minor list-price discounts.

## 2. Quarterly Cadence vs. Off-Cycle Event Triggers

Run a **quarterly portfolio review** (every 60 to 90 days across product, engineering, and finance; monthly light checks for fast-moving teams) paired with strict off-cycle triggers:

| Trigger Category | Threshold That Justifies Switching | Threshold That Favors Staying Put | Cadence |
| :--- | :--- | :--- | :--- |
| **Provider Lifecycle / Deprecation** | Formal retirement notice issued, or model moves to higher extended-access pricing. | Active GA model comfortably inside its support window. | **Immediate / Off-cycle** (start >=4 to 6 weeks before shutdown). |
| **Unit Economics & Pricing Cliffs** | >=15% to 20% reduction in **Cost per Successful Task** that shifts margins, or an introductory pricing cliff expires. | Marginal per-token discount erased by migration engineering days or tokenizer expansion. | **Quarterly** (or **Off-cycle** on sudden vendor price hikes). |
| **Capability Unlock** | Candidate resolves tracked production failure slices or removes brittle prompt/orchestration workarounds. | Gains appear only on public leaderboards with flat performance on your eval set. | **Quarterly**. |
| **Quality Drift or Reliability Incident** | Continuous production evals detect regression beyond normal 2-week baseline variance, or sustained 429/latency SLA breaches occur. | Anecdotal complaints inside normal run-to-run variance. | **Immediate / Off-cycle**. |
| **Distilled / Small-Model Gap** | Weekly frontier spot checks on >=20 live edge cases show unacceptable divergence. | Small model remains within pre-set quality delta on the edge-case slice. | **Monthly / Quarterly**. |

## 3. Deprecation Windows, Silent Drift, and Pinning Rules

Model lifecycles have compressed to **6 to 12 months**, and a safe production cutover requires a **28-day minimum migration floor** (14 days baseline/prep + 7 days shadow + 7 days canary/rollback):

- **OpenAI:** >=180 days policy for GA (though observed exceptions such as GPT-4o gave ~92 days), >=90 days for specialized variants, >=14 days for previews.
- **Anthropic:** >=60 days on the Claude API (e.g., 61 days observed on Sonnet 4.5).
- **Google Vertex AI / Gemini:** >=12 months for Vertex standard models, >=45 days for short-term releases, >=14 days for Gemini API previews (some endpoints auto-redirect).
- **Cloud resellers (AWS Bedrock, Azure OpenAI, Vertex AI):** Maintain independent retirement calendars and may apply higher extended-access pricing prior to EOL.
- **Preview model rule:** Any model with a 14-day deprecation window is below the 28-day safe migration floor; never deploy it on critical paths without a tested hot-swap fallback.

**Silent drift and infrastructure bugs:** Hosted models can shift behavior without a version bump (formatting shifts wrapping code in Markdown fences, sycophancy regressions, vendor infra bugs, shifting default effort levels across point releases, Azure standard auto-upgrades, or safety fallbacks answering with an older model under HTTP 200).
- **Always pin exact version snapshot IDs** (never deploy floating aliases in production).
- **Always log the exact model ID *returned* by the API** alongside cached/uncached/reasoning/output token counts and p95 latency.
- Keep prompts and model IDs decoupled behind an AI gateway so switching takes less than one sprint.

## 4. Seven-Step Zero-Regression Migration Protocol

Even strictly higher-scoring upgrades create **negative flips** (instance regressions, *MUSCLE*, arXiv:2407.09435) that break previously passing parsers, tool arguments, or tone. Execute all seven steps:

1. **Establish a two-week baseline and normal variance:** Record the returned model ID, topic-level pass rates, p95 latency, retries, human handoffs, and token counts across two ordinary weeks to quantify normal week-to-week swing.
2. **Run a matched offline bake-off:** Test pinned incumbent and candidate on identical prompts, tools, retrieval context, and pinned graders (change only the model first). Evaluate with `python3 scripts/eval_economics.py paired-diff` and `task-cost`.
3. **Inspect negative flips and failure slices:** Read raw outputs and traces for every item where the incumbent passed and the candidate failed (`sample_negative_flip_ids` from `paired-diff`), auditing tool arguments, refusals, citations, JSON formatting, and stop reasons. A +2pp overall gain can mask a -10pp collapse on a high-value customer slice.
4. **Verify the integration contract:** Audit tokenizer token-count delta, default reasoning effort, `max_output_tokens` headroom, tool-calling endpoint requirements (e.g., Responses API), stop reasons, caching rules, and rate limits.
5. **Shadow deploy on live traffic:** Mirror sampled live requests asynchronously to the candidate with side effects stripped and PII protected. Grade offline with deterministic checks, calibrated judges ($\kappa \ge 0.70$), or Sequential Probability Ratio Tests (SPRT) before exposing users.
6. **Canary rollout with pre-written rollback gates:** Ramp traffic incrementally (internal staff -> 1% -> 5% -> 10% -> 100%) behind an automated rollback rule triggered if any topic's failure or escalation rate worsens beyond the 2-week baseline swing. On low-volume or regulated workflows, review every conversation during week one.
7. **Preserve a >=7-day pre-retirement rollback window:** Complete 100% cutover at least 7 days *before* the legacy model's shutdown date. Until shutdown, the old snapshot is an instant fallback; after shutdown, rollback disappears permanently.
