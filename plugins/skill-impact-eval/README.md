# `skill-impact-eval` Plugin (OpenCode, Claude Code, and Hermes)

Counterfactual paired evaluation plugin that measures the real causal impact of Agent Skills on task completion, quality, latency, and Cost per Successful Task (CST).

Before implementing, we audited the naive "sometimes fork the conversation without the skill" design and resolved **9 causal and systems failure modes** (shared-workspace SUTVA races, mid-turn fork leakage, backdoor `SKILL.md` reads, recursive fork bombs, ATT vs. ATE estimand bias, intra-session cluster correlation, position-biased unblinded judging, underpowered peeking, and irreversible external side effects). See [docs/METHODOLOGY.md](docs/METHODOLOGY.md) for the formal audit and mathematical proofs.

## Quick Installation

Preview installation without modifying files:

```bash
python3 plugins/skill-impact-eval/scripts/install.py --target all --scope project --dry-run
```

### Claude Code

Install from the marketplace in one step:

```text
/plugin install skill-impact-eval --marketplace Joao-Pedro-MB/skills
```

Or load directly for a session (zero config edits):

```bash
claude --plugin-dir ./plugins/skill-impact-eval
```

Or install project/user hooks via the installer:

```bash
python3 plugins/skill-impact-eval/scripts/install.py --target claude --scope project
```

### OpenCode (V2 and V1)

Symlink into `.opencode/plugins/` (project) or `~/.config/opencode/plugins/` (user):

```bash
python3 plugins/skill-impact-eval/scripts/install.py --target opencode --scope user
```

Or reference `./plugins/skill-impact-eval/opencode` inside `opencode.json`.

### Hermes Agent

Symlink into `~/.hermes/plugins/skill-impact-eval`:

```bash
python3 plugins/skill-impact-eval/scripts/install.py --target hermes --scope user
```

Validate with Hermes's native admission gate:

```bash
hermes plugins validate plugins/skill-impact-eval/hermes
```

## Usage & Evaluation Workflow

1. **Configure sampling, ablation scope, and deterministic verifiers:**

   ```bash
   python3 plugins/skill-impact-eval/scripts/skill_eval.py config \
     --sample-rate 0.25 \
     --ablation-scope target_skills \
     --execution-mode background \
     --verify-cmd "pytest -q"
   ```

2. **Work normally.** Whenever a skill activates on an eligible turn (no prior-turn skill carry-over, no irreversible external side effects), the plugin captures the pre-turn workspace snapshot and $H_{k-1}$ transcript boundary, lets your live turn finish untouched, and spawns the control fork inside an isolated detached git worktree with triple-locked skill ablation.

3. **Review pairs & run blinded AB/BA grading:**

   ```bash
   python3 plugins/skill-impact-eval/scripts/skill_eval.py pairs
   python3 plugins/skill-impact-eval/scripts/skill_eval.py prepare-blind <pair_id>
   python3 plugins/skill-impact-eval/scripts/skill_eval.py judge --model gpt-4o-mini
   ```

4. **Compute clustered paired statistics & operational verdicts (`KEEP`, `REFINE_TRIGGER`, `REWRITE_SKILL`, `RETIRE_SKILL`, `COLLECT_MORE_DATA`):**

   ```bash
   python3 plugins/skill-impact-eval/scripts/skill_eval.py report
   ```

5. **Run the methodology Monte Carlo proof & health check:**

   ```bash
   python3 plugins/skill-impact-eval/scripts/skill_eval.py simulate-methodology --json
   python3 plugins/skill-impact-eval/scripts/skill_eval.py doctor --json
   ```
