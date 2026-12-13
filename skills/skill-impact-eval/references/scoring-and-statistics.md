# Blinded AB/BA Scoring, Clustered Paired Statistics, and Verdicts

## Two-Tier Evaluation Hierarchy

### Tier 1: Deterministic Objective Verification
When deterministic checks exist (`pytest`, `npm test`, `cargo test`, `tsc`, `ruff`, schema validators):
- Run the exact same commands on both post-treatment and post-control isolated workspace states.
- Treat `all_passed` (0/1) as the authoritative binary task-completion outcome.
- Track Cost per Successful Task:
  $$\text{CST}_{\text{arm}} = \frac{\sum_i \text{cost}_{i,\text{arm}}}{\sum_i \mathbb{I}[\text{pass}_{i,\text{arm}}]}$$

### Tier 2: Double-Blind Bidirectional AB/BA Judging
Before showing trajectories to any human or LLM judge:
1. Strip all `Skill`, `skill`, `skill_view`, `skills_list`, and `skill_manage` tool calls and provenance headers.
2. Redact target skill names and normalize temp sandbox paths (`control_sandbox` -> `<WORKSPACE>`).
3. Randomize `Candidate_A` / `Candidate_B` assignment with a sealed key file.
4. For LLM judges, execute Pass 1 `(A, B)` and Pass 2 `(B, A)`:
   - If both passes select the same underlying arm, record that winner.
   - If the passes select opposite underlying arms (position-bias flip), collapse the final preference to `tie` and increment `position_bias_flip_count`.

## Statistical Estimators
- **Paired Quality Delta:** $\bar{d} = \frac{1}{N}\sum_{i=1}^N (Y_i(1) - Y_i(0))$.
- **Horvitz-Thompson IPW Lift:** $\hat{\tau}_{\text{IPW}} = \frac{\sum (d_i / p_i)}{\sum (1 / p_i)}$ for unequal per-skill sampling rates $p_i$.
- **Session-Clustered Design Effect:** With $M$ unique sessions and mean turns per session $\bar{m} = N / M$, estimate intra-cluster correlation $\hat{\rho} \ge 0$ via one-way ANOVA:
  $$\text{DEFF} = 1 + (\bar{m} - 1)\hat{\rho}, \quad N_{\text{eff}} = \frac{N}{\text{DEFF}}, \quad \text{SE}_{\text{cluster}} = \sqrt{\text{DEFF}} \cdot \frac{s_d}{\sqrt{N}}$$
- **Binary Task Completion:** Report discordant pairs $(n_{10}, n_{01})$, exact two-sided McNemar binomial $p$-value, and **Negative-Flip Rate** $n_{01} / N$.

## Operational Verdict Decision Table

| Verdict | Criteria | Recommended Action |
| :--- | :--- | :--- |
| `COLLECT_MORE_DATA` | $N_{\text{eff}} < n_{\min}$ (default `10`), or wide CI straddling 0. | Keep sampling or run an offline paired suite. |
| `KEEP` | $\text{CI}_{\text{low}} > 0$ (or McNemar $p < 0.05$ with $n_{10} > n_{01}$) and Negative-Flip Rate $\le 10\%$. | Keep skill enabled; monitor drift periodically. |
| `REFINE_TRIGGER` | Positive on-domain lift, but Trigger Precision $< 0.70$ or Trigger Recall $< 0.70$. | Tighten `SKILL.md` description positive/negative boundaries. |
| `REWRITE_SKILL` | Acceptable trigger precision, but neutral lift, Negative-Flip Rate $> 10\%$, or $> 25\%$ CST regression. | Inspect negative-flip diffs and simplify instructions/scripts. |
| `RETIRE_SKILL` | $\text{CI}_{\text{high}} < 0$ or zero lift with high Negative-Flip Rate ($> 10\%$). | Disable or remove skill; base model outperforms it. |
