# Reasoning Effort Calibration, Provisioning Diagnostics, and Dynamic Routing

Use this reference when diagnosing whether a model is over- or under-provisioned, choosing test-time reasoning effort parameters, or designing routing and cascading architectures.

## 1. Cost per Successful Task and Provisioning Diagnostics

Raw per-token rate cards mislead because frontier models cost 10x to 30x more per token than compact models, yet downgrading prematurely often *raises* total spend and latency once failure recovery is counted. Always optimize **Cost per Successful Task**:

```text
Cost per Successful Task = (Total Run Cost + Human Cost + Overhead + Amortized Build Cost) / Number of Successful Tasks
```

Compute this deterministically with:

```bash
python3 scripts/eval_economics.py task-cost \
  --pass-rate 0.85 --steps-per-attempt 12 \
  --uncached-input-tokens 4000 --cached-input-tokens 60000 --output-tokens 1200 \
  --input-price-1m 3.0 --output-price-1m 15.0 \
  --human-escalation-rate 0.15 --human-minutes 8 --human-hourly-usd 40
```

Three hidden channels make weak models expensive:
- **Retry and verification loops:** Failing JSON/schema checks or unit tests twice multiplies token spend and latency.
- **Agentic step multipliers:** Simple agent tasks run 5 to 15 LLM calls; complex workflows run 15 to 50+; production agent keys average ~112 turns and invoke tools on ~80% of requests (3x to 10x costlier per task than single-turn chat). Weak planners mis-call tools and burn external API fees.
- **Human rework dominance:** If 20% of tasks escalate for 8 minutes of a $40/hour reviewer, human rework adds $1.07 per attempted task, dwarfing fractions of a cent saved on tokens.

Conversely, because 70% to 80% of subtasks in multi-step systems (intent classification, safety filtering, formatting, memory retrieval) have low cognitive load, running a monolithic frontier model inflates per-turn cost by 80% to 95% (up to a 37x rate spread on routine classification).

| Diagnostic Signal | Model Too Weak (Under-Provisioned) | Model Too Powerful (Over-Provisioned) | Primary Engineering Remedy |
| :--- | :--- | :--- | :--- |
| **Retry & Escalation Rate** | High schema parse failures, retry storms, or human escalations inflating Cost per Successful Task. | Near-100% eval pass rate with zero edge-case failures (evals may be too easy or model over-specced). | Upgrade failing steps; shadow-test one tier lower for over-specced flows. |
| **Agent Trajectory** | Excessive tool calls, looping without convergence, or abandoning valid solution paths. | Verbose reasoning traces on routine lookups/extractions ("overthinking") adding latency with zero accuracy lift. | Upgrade planner model; lower effort or route simple execution subagents to fast/compact models. |
| **Cost vs. Edge-Case Value** | Failed edge cases cause churn or compliance errors exceeding token savings. | >60% of traffic is routine classification, formatting, or lookup paying 10x to 37x frontier token rates. | Deploy rule/semantic routing or a verify-then-escalate cascade; reserve frontier for hard/ambiguous slices. |
| **Latency & Context Fit** | Long-context degradation or output truncation cutting off reasoning before final answer. | p95 latency breaches interactive SLAs because heavy reasoning models handle chat or routing. | Route at task boundaries, enable context compaction, or shift latency-critical steps to faster tiers. |

### Frontier-First Downgrade and Distillation Blind Spots

1. **Establish feasibility and accuracy target on the strongest model first**, then systematically downgrade individual workflow steps or traffic slices until quality drops past a pre-committed delta.
2. **Respect complexity regimes:** On low-complexity tasks, standard non-thinking models match or outperform reasoning models with better token efficiency; on moderate-complexity tasks, reasoning models pull ahead decisively; on very high-complexity tasks, both classes degrade without decomposition and external verifiers.
3. **Guard against distillation edge-case erosion:** Compact and distilled models capture the teacher's average distribution well (high-volume extraction, drafting) but fail systematically on overlapping policy exceptions. Sample at least 20 live edge-case conversations monthly, score weekly against a frontier baseline, and revert slices where failed edge cases cost more than token savings.

## 2. Test-Time Compute Failure Modes

Scaling reasoning effort is non-monotonic. Guard against three documented failure modes:
- **Overthinking:** Reasoning models reach the correct answer early on simple inputs, then emit redundant checks (up to ~18x more tokens on basic math), sometimes flipping to wrong answers. Bluntly clamping output tokens can cut accuracy by up to 36%.
- **Underthinking and budget exhaustion:** LRMs abandon viable paths via thought-switch tokens ("alternatively"), and hitting `max_output_tokens` mid-derivation causes catastrophic accuracy collapse (e.g., 90.3% accuracy on converged AIME traces vs. 6.6% when truncated).
- **Inverse scaling in test-time compute (arXiv:2507.14417):** Longer reasoning chains actively *degrade* accuracy on simple tasks containing distractors (models fixate on irrelevant math/code distractors), drift toward spurious correlations in regression, suffer constraint amnesia on deduction puzzles, and can amplify undesirable safety behaviors.
- **Avoid naive `"Wait"` sequential forcing:** Replications (arXiv:2612.02436) show forcing longer traces with `"Wait"` adds minimal accuracy while bloating tokens. Prefer adaptive effort controls, verify-then-escalate cascades, or parallel sampling with early halting (e.g., Think@n, arXiv:2602.13517) optimizing net value $J_\lambda(x, b) = \text{Acc}(x, b) - \lambda C(b)$.

## 3. Provider Effort Controls and Production Gotchas

Always verify the exact model's `reasoning.supported_efforts` and `default_effort` via `python3 scripts/fetch_live_models.py --search <model>` and official provider docs.

| Provider & Parameter | Supported Levels (Model-Dependent) | What It Controls | Critical Production Gotchas |
| :--- | :--- | :--- | :--- |
| **OpenAI** `reasoning.effort` (+ `reasoning.mode`) | `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max` | Pre-answer thinking depth; `reasoning.mode` (`standard` vs. `pro`) is a separate axis on GPT-5.6+. | Hidden reasoning tokens are billed as output tokens and count against `max_output_tokens` (reserve >=25,000 during sweeps to prevent empty truncated replies). Check `reasoning.context` (`current_turn` vs. `all_turns` multi-turn cost spikes). Use the Responses API for tool calling on newer models. |
| **Anthropic** `output_config.effort` + `thinking: {type: "adaptive"}` | `low`, `medium`, `high`, `xhigh`, `max` | Steers **all** output tokens: internal thinking, visible text, and tool-call granularity (lower effort makes fewer, combined tool calls). | Legacy `budget_tokens` is deprecated and returns HTTP 400 on Claude 4.7+. Defaults shift across releases (e.g., Opus 5 defaulted to `high`, Opus 5.5 to `medium`): always set `effort` explicitly. Remove legacy `"think hard"` prompt text on 4.7+/5+. `thinking: disabled` is rejected at `xhigh`/`max` on Opus 5 and entirely on Fable 5. |
| **Google Gemini** `thinking_level` (Gemini 3/4) / `thinking_budget` (Gemini 2.5) | `minimal` (Flash/Flash-Lite only), `low`, `medium`, `high`, `xhigh` | Internal thinking depth; dynamic thinking is on by default (`thinking_budget: -1` on Gemini 2.5). | `minimal` is unsupported on Gemini 4 models and `gemini-3.8-flash`. Full internal thought tokens are billed even when only thought summaries are returned. OpenAI-compatibility shims have mis-mapped newer levels such as `minimal`; prefer native SDK parameters. |

## 4. Four-Step Effort Calibration Protocol

1. **Run a full effort sweep without truncation:** Evaluate every supported effort level with a generous `max_output_tokens` cap so truncation never masquerades as low capability. Rank strictly on **Cost per Successful Task** (e.g., raising effort from `medium` at 86.6% pass / $0.84 = $0.97 per solved task to `xhigh` at 91.1% pass / $4.11 = $4.51 per solved task multiplies cost 4.6x for +4.5pp, justified only when unsolved tasks carry high business loss).
2. **Start in the middle, step down first, step up only with ROI proof:** Default complex tasks to `medium` or `high`. Step down to `low` or `minimal` for formatting, translation, classification, and routine subagent lookups (audit for skipped searches on long agent prompts at `low`). Reserve `xhigh` and `max` strictly for deep coding, research, and long-horizon agentic tasks where evals prove positive ROI.
3. **Deploy verify-then-escalate cascades on verifiable workloads:** When an automated verifier exists (unit tests, compiler, SQL/schema validator), run the first pass at `low` effort and escalate only failed outputs to `high`. Verify savings with `python3 scripts/eval_economics.py task-cost --escalate-pass-rate ...` (Anthropic internal tests observed ~40% cost reduction at identical pass rate).
4. **Separate effort from context hygiene and latency engineering:** Never raise effort to compensate for noisy context or vague prompts (noisy context triggers inverse-scaling distraction). Conversely, for interactive latency SLAs without room to drop accuracy, enable **streaming** or **Fast Mode / Priority Inference** (identical weights at up to ~2.5x output tokens/sec) rather than blindly slashing effort.

## 5. Dynamic Routing, Cascading, and Cache Boundaries

When traffic mixes trivial and hard queries, choose among three dynamic mechanisms:
- **Pre-inference routing** (rules, embedding classifiers, RouteLLM, BEST-Route joint model + best-of-n, activation routers): dispatches once with zero sequential latency penalty, but misrouting hard queries downward silently hurts quality.
- **Post-inference cascading** (FrugalGPT, AutoMix): runs cheap model first, verifies output, escalates only low-confidence or failed outputs. Eliminates blind misclassification but pays cheap-tier cost on every call and adds sequential latency on escalations.
- **Unified cascade routing** (ETH Zurich / RouterBench, StR, CRE-Router): routes obvious easy/hard requests directly and cascades only ambiguous queries; dominates standalone routing or cascading across multi-model pools.

Two mandatory production routing rules:
1. **Asymmetric thresholding with frontier as default:** Because the quality estimator is the bottleneck, route down to the cheap tier *only* when confidence is high that the task is easy. Misrouting an easy query upward costs pennies; misrouting a hard query downward silently damages quality.
2. **Respect prompt-cache boundaries (when NOT to route):** Agentic requests average ~86,200 tokens and prompt caching discounts repeated reads by up to 90%. Switching mid-conversation from a warm-cache frontier model to a cheaper model triggers a cold cache write that can *increase* total cost while breaking conversational voice. Route only at **task, session, or subagent boundaries**, and skip routing infrastructure entirely on homogeneous or low-volume workloads.
