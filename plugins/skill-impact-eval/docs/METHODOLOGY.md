# Counterfactual Skill Impact Evaluation: Methodology Audit and Corrected Protocol

## 1. Executive Verdict: Does the Naive Methodology Hold?

**Proposed naive protocol:** *"Sometimes, when we run a skill, fork the conversation and run the same request without the skill so we can compare results after."*

**Verdict:** **No. The naive protocol does not hold as stated.**

In potential-outcomes causal inference, each interactive coding turn $(s, k)$ (session $s$, turn $k$) has two potential outcomes:

- $Y_{s,k}(1)$: task completion, quality, cost, and latency when skill set $\mathcal{S}$ is available and active.
- $Y_{s,k}(0)$: task completion, quality, cost, and latency on the exact same pre-turn state $(H_{s,k-1}, W_{s,k-1}, u_{s,k})$ when the skill is ablated.

The naive protocol violates **SUTVA (no interference)**, **treatment compliance (no leakage)**, **estimand identification (ATT vs. ATE)**, **matched horizon**, **blinding**, and **valid variance estimation**. Below are all **9 verified failure modes** and the exact **9 fixes** implemented in `skill-impact-eval`.

---

## 2. The 9 Failure Modes and Their Fixes

| # | Threat Category | Failure Mode in Naive Protocol | Bias / Failure Impact | Fix Implemented in `skill-impact-eval` |
| :--- | :--- | :--- | :--- | :--- |
| 1 | **SUTVA / Filesystem Interference** | Treatment and forked control run in the same working directory (concurrently or sequentially). | Concurrent runs corrupt edits/builds; sequential runs show the control arm files already edited by treatment, collapsing $\hat{\tau} \to 0$ or inverting the sign. | Capture a fast **pre-turn workspace snapshot** at Turn Start (Git `HEAD` + binary diff patch + untracked file archive, or directory tree copy for non-Git folders). Materialize an isolated **pre-turn sandbox** (`git worktree add --detach` + patch/untracked restore) at Turn End for the control fork. |
| 2 | **Fork Boundary & Prompt Asymmetry** | Forking when the skill tool fires (or resuming after turn completion) leaks turn-$k$ assistant messages; replaying raw `/skill-name <task>` when skills are disabled fails or leaks the skill name. | Non-equivalent starting context $H^{\text{ctrl}} \neq H^{\text{treat}}$ or broken control prompt execution. | Always slice/fork conversation history strictly **before user turn $u_k$** ($H_{k-1}$ only: OpenCode `session.fork({ sessionID, before })`, Claude Code pre-turn JSONL slice, Hermes `SessionDB` child session copy). Canonicalize `/skill-name <args>` to `<args>` and record `invocation_mode` (`explicit_slash` vs. `autonomous_tool`). |
| 3 | **3-Channel Control Leakage (Non-Compliance)** | (a) Skill already loaded in $H_{k-1}$; (b) multiple skills invoked in turn $k$ causing duplicate forks and misattribution; (c) frozen system-prompt snapshots (`--system-prompt-snapshot on`) or direct `Read`/`Grep`/`Bash` reads of `SKILL.md`. | Control arm secretly reads the skill instructions, attenuating $\hat{\tau}$ toward zero and hiding real skill lift. | (a) Prior-turn contamination gate (`skipped_contaminated_history` if $\mathcal{S}_k \cap \mathcal{S}_{<k} \neq \emptyset$); (b) Turn-end skill-set consolidation over full $\mathcal{S}_k$ with configurable `ablation_scope` (`target_skills` vs. `all_skills`); (c) Triple-locked firewall (tool disable + system-prompt snapshot off/scrub + path firewall blocking `SKILL.md` & skill dirs) + automated post-run **Contamination Scanner**. |
| 4 | **Recursive Fork Loop** | Control forks load the same harness plugin and can recursively sample and fork themselves. | Infinite process/API spend bomb. | Stamp control runs with `SKILL_EVAL_ARM=control`, `SKILL_EVAL_PAIR_ID`, and in-memory `controlSessions` tags; hooks enforce firewall rules and never sample control arms. |
| 5 | **Estimand Confusion (ATT vs. ATE)** | Forking only when a skill fires ($D = 1$) estimates **ATT** ($\mathbb{E}[Y(1)-Y(0) \mid D=1]$), completely ignoring **False Negatives** (Trigger Recall misses where $D = 0$ on applicable tasks) and over-triggering tax unless Trigger Precision is measured. | A skill with 10% recall looks great on ATT; an over-triggering skill wastes tokens silently. | Explicitly separate **ATT** (`sample_rate` on skill-triggered turns + Trigger Precision + Negative-Flip Rate + CST delta) from **ITT/ATE & Trigger Recall** (optional `shadow_sample_rate` on non-skill turns + offline paired benchmark runner `run-suite`). Store exact `inclusion_probability` $p_i$ for Horvitz-Thompson IPW aggregation. |
| 6 | **Horizon Mismatch & Cluster Correlation** | Live sessions receive turn-$k+1$ human steering while control forks stop at turn $k$; multiple turns from one session share difficulty and codebase ($\rho > 0$). | Unfair multi-turn comparison and understated i.i.d. standard errors by $\sqrt{\text{DEFF}}$, inflating false positives. | Evaluate both arms at the **exact matched single-turn horizon** (end of turn $k$). Log passive turn-$k+1$ user acceptance/correction cues separately as an observational metric. Compute **session-clustered paired CIs** with $\text{DEFF} = 1 + (\bar{m} - 1)\hat{\rho}$, exact two-sided **McNemar** test on discordant completion pairs $(n_{10}, n_{01})$, and sign/Wilcoxon checks. |
| 7 | **Unblinded & Position-Biased Comparison** | Reviewing "With Skill" vs. "Without Skill" unblinded or in fixed `(Treatment, Control)` order introduces confirmation bias, 10-40% first-position judge bias, and skill-jargon circularity. | Judges reward skill boilerplate over actual task correctness. | **Two-tier blinded pipeline:** Tier 1 runs deterministic `verify_commands` (tests/linters/typechecks) identically in isolated sandboxes + Cost per Successful Task ($\text{CST} = \bar{C}/\hat{p}_{\text{pass}}$). Tier 2 scrubs all skill traces and temp sandbox paths, randomizes blind labels (`Candidate_A`/`Candidate_B`), and runs **bidirectional AB and BA** grading (collapsing inconsistent swaps to `tie`). |
| 8 | **Stochastic Variance & Early Peeking** | Single-draw variance at $T > 0$ and stopping as soon as 3-5 pairs look positive produce high false-discovery rates. | Noisy decisions on whether to keep or retire a skill. | Support `replicates >= 1`, enforce a minimum effective sample gate ($N_{\text{eff}} \ge 10$ by default) before non-provisional verdicts, and report MDE/Rule-of-Three bounds. |
| 9 | **Irreversible External Side Effects** | Re-running a PR, deployment, or webhook prompt in a background control fork executes external mutations twice. | Duplicate PRs, duplicate deploys, external state corruption. | Detect irreversible external side effects (`git push`, `gh pr create`, `npm publish`, `aws` mutations, `terraform apply`, `kubectl apply/delete`, external `POST/PUT/DELETE`) and skip unsafe turns (`skipped_external_side_effect`) while enforcing a hard command blocker inside control sandboxes. |

---

## 3. Formal Estimands and Statistical Decision Rules

### 3.1 Estimands
Let $D_{s,k} \in \{0, 1\}$ indicate whether target skill $S$ was activated in session $s$, turn $k$, and let $Z_{s,k} \in \{0, 1\}$ indicate whether $S$ was applicable to prompt $u_{s,k}$:

- **Paired Turn Lift:** $d_i = Y_i(1) - Y_i(0)$ for each clean, uncontaminated pair $i = (s, k)$.
- **ATT (Online Triggered Pairs):** $\hat{\tau}_{\text{ATT}} = \frac{\sum_{i: D_i=1} w_i d_i}{\sum_{i: D_i=1} w_i}$, where $w_i = 1 / p_i$ is the Horvitz-Thompson inverse inclusion probability.
- **ITT / ATE (Paired Suite or Triggered + Shadow Pairs):** Evaluates the total deployment effect of having skill $S$ installed across both triggered and non-triggered turns.
- **Cluster-Adjusted Standard Error:** With $M$ unique sessions, mean turns per session $\bar{m} = N / M$, and intra-cluster correlation $\hat{\rho} \ge 0$ estimated via one-way ANOVA on paired differences $d_{s,k}$:
  $$\text{DEFF} = 1 + (\bar{m} - 1)\max(0, \hat{\rho}), \quad \text{SE}_{\text{cluster}} = \sqrt{\text{DEFF}} \cdot \frac{s_d}{\sqrt{N}}, \quad N_{\text{eff}} = \frac{N}{\text{DEFF}}$$
- **Binary Task Completion & Negative Flips:** For binary pass/fail outcomes $(Y_i^{\text{treat}}, Y_i^{\text{ctrl}}) \in \{0, 1\}^2$:
  - $n_{10}$ = positive flips (skill turned failure into pass)
  - $n_{01}$ = **negative flips** (skill turned pass into failure)
  - Exact two-sided McNemar $p$-value from $\text{Binomial}(n_{10} + n_{01}, 0.5)$
  - Negative-Flip Rate $= n_{01} / N$
- **Cost per Successful Task (CST):**
  $$\text{CST}_{\text{arm}} = \frac{\sum_i \text{cost}_{i,\text{arm}}}{\sum_i \mathbb{I}[\text{pass}_{i,\text{arm}}]}$$

### 3.2 Operational Verdict Taxonomy
Each evaluated skill receives one of five deterministic verdicts:

1. **`COLLECT_MORE_DATA`**: Effective sample size $N_{\text{eff}} < n_{\min}$ (default `10`), or confidence interval is wide and spans both practical gain and loss.
2. **`RETIRE_SKILL`**: Statistically significant negative quality/completion lift ($\text{CI}_{\text{upper}} < 0$), or zero lift paired with Negative-Flip Rate $> 10\%$ or severe CST regression ($> 25\%$).
3. **`REFINE_TRIGGER`**: Positive lift on on-domain turns, but Trigger Precision $< 0.70$ (over-triggering token/latency tax) or Trigger Recall $< 0.70$ (missed activations in suite/shadow audits).
4. **`REWRITE_SKILL`**: Acceptable trigger precision, but neutral or negative lift on quality/completion despite activating on the right prompts.
5. **`KEEP`**: Positive quality or completion lift ($\text{CI}_{\text{lower}} > 0$ or significant McNemar gain, or non-inferior quality with meaningful CST reduction) and Negative-Flip Rate $\le 10\%$.

---

## 4. Harness-Specific Execution Architecture

| Harness | Pre-Turn Capture | Skill Detection | Pre-Turn Fork Mechanism | Control Isolation Locks |
| :--- | :--- | :--- | :--- | :--- |
| **Claude Code** | `UserPromptSubmit` hook snapshots workspace + pre-turn JSONL line count. | `PreToolUse` / `PostToolUse` on `Skill` + `/skill` parser. | Slice `~/.claude/projects/<slug>/<id>.jsonl` strictly before turn $k$ into `<sandbox_slug>/<fork_uuid>.jsonl` (or fresh `--session-id` on Turn 1). | `--system-prompt-snapshot off`, `--disable-slash-commands`, `--disallowedTools Skill`, `SKILL_EVAL_ARM=control`, `PreToolUse` `permissionDecision: "deny"` on `Skill`, `SKILL.md` paths, out-of-sandbox writes, and external side effects. |
| **OpenCode (V2 & V1)** | V2 `session.hook("prompt")` (V1 `"chat.message"`) snapshots workspace + pre-turn message boundary. | V2 `tool.hook("execute.before")` on `skill` + `session.skill.activated` event + `prompt.skills` (V1 `"tool.execute.before"`). | Native in-server `ctx.session.fork({ sessionID, before: triggerMessageID })` -> `ctx.session.move({ sessionID: forkID, directory: sandboxDir })`. | V2 `session.hook("context")` deletes `tools.skill` & scrubs blocked skills from `system`; `tool.hook("execute.before")` & `permission.hook("evaluate")` block `SKILL.md` reads, live-checkout edits, and external side effects. |
| **Hermes Agent** | `pre_llm_call` snapshots workspace + pre-turn `conversation_history`. | `on_skill_lifecycle` (`action == "loaded"`) + `post_tool_call` on `skill_view` + `/skill` parser. | Clone pre-turn active messages into a child row in `HERMES_HOME/state.db` (`parent_session_id`, `source="tool"`, `cwd=sandbox_dir`), then run `hermes chat -Q --oneshot --source tool --in <sandbox> --resume <fork_id>`. | `SKILL_EVAL_ARM=control` + `pre_tool_call` returning `{"action": "block", "message": "..."}` on `skill_view`/`skills_list`/`skill_manage`, `SKILL.md` reads, out-of-sandbox writes, and external side effects. |

---

## 5. Verification via Deterministic Simulation

Run the bundled methodology verification simulation to see the quantitative failure of the naive design vs. the corrected protocol:

```bash
python3 plugins/skill-impact-eval/scripts/skill_eval.py simulate-methodology --json
```
