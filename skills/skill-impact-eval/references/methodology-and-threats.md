# Methodology Audit and Causal Validity Threats

## Potential Outcomes Setup
For session $s$ and user turn $k$:
- Pre-turn state: $(H_{s,k-1}, W_{s,k-1}, u_{s,k})$ (prior conversation history, pre-turn workspace bytes, canonical user task).
- Treatment arm ($A = 1$): live agent turn with skill set $\mathcal{S}_k$ available and active.
- Control arm ($A = 0$): counterfactual fork starting from $(H_{s,k-1}, W_{s,k-1}, u_{s,k}^{\text{clean}})$ with target skill(s) ablated.

## Nine Failure Modes in Naive Forking and Their Fixes

1. **Workspace interference (SUTVA violation):** Running treatment and control in the same directory causes concurrent file races or lets sequential control see already-solved files.
   - *Fix:* Snapshot the workspace at Turn Start (Git `HEAD` + binary diff + untracked archive, or tree copy) and materialize an isolated pre-turn `git worktree` / copy sandbox at Turn End.
2. **Post-invocation fork boundary & `/skill` prompt asymmetry:** Forking mid-turn leaks assistant reasoning; replaying raw `/skill-name <args>` fails when slash commands are disabled.
   - *Fix:* Fork strictly before user message $u_k$ ($H_{k-1}$ only) and strip `/skill-name` wrappers while stratifying by `invocation_mode`.
3. **Three-channel control leakage (non-compliance):**
   - Prior-turn carry-over ($\mathcal{S}_k \cap \mathcal{S}_{<k} \neq \emptyset$): exclude as `skipped_contaminated_history`.
   - Multi-skill turns ($\{S_1, S_2\}$ in one turn): consolidate the full set $\mathcal{S}_k$ at Turn End instead of firing per tool call.
   - Frozen system-prompt snapshots and filesystem backdoors (`Read`/`Grep`/`Bash` on `SKILL.md`): disable snapshots (`--system-prompt-snapshot off`), scrub system/tool catalogs, block skill-directory paths at runtime, and run a post-hoc Contamination Scanner.
4. **Recursive fork loops:** Control forks loading the same plugin could re-trigger sampling.
   - *Fix:* Propagate `SKILL_EVAL_ARM=control` and in-memory control session sets so hooks enforce firewall mode and never fork control runs.
5. **ATT vs. ATE estimand confusion:** Sampling only when a skill fires ($D = 1$) estimates ATT and misses False Negatives (Trigger Recall).
   - *Fix:* Pair online on-trigger sampling (ATT + Trigger Precision) with optional shadow non-trigger sampling or offline paired suites (Trigger Recall + ITT/ATE) and store exact inclusion probabilities $p_i$ for IPW weighting.
6. **Multi-turn horizon mismatch & intra-session clustering:** Live turns get turn-$(k+1)$ user feedback while forks stop at turn $k$; multiple turns in one session correlate ($\rho > 0$).
   - *Fix:* Compare at the exact matched single-turn horizon (end of turn $k$), log turn-$(k+1)$ user corrections separately, and inflate SEs by $\sqrt{\text{DEFF}}$.
7. **Unblinded, position-biased, jargon-circular judging:** Knowing which arm used the skill or presenting `(Treatment, Control)` in fixed order introduces 10-40% bias.
   - *Fix:* Prioritize Tier-1 deterministic tests/verifiers; for Tier-2 judging, scrub skill traces and sandbox paths, randomize labels, and require AB/BA swap consistency.
8. **Stochastic temperature variance and early peeking:** Small samples ($N < 10$) produce high false-discovery rates.
   - *Fix:* Support replicates $K \ge 1$ and enforce an effective sample size gate ($N_{\text{eff}} \ge 10$) before issuing `KEEP` or `RETIRE_SKILL`.
9. **Irreversible external side effects:** Re-running `git push`, `gh pr create`, deploys, or external `POST`s in a background control fork duplicates real-world mutations.
   - *Fix:* Skip turns that executed external mutations (`skipped_external_side_effect`) and block external mutation commands inside control sandboxes.
