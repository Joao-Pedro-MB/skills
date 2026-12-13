# Agent Skills

Portable [Agent Skills](https://agentskills.io/specification) for evidence-driven AI engineering. Every skill in this repository uses portable 6-key `SKILL.md` frontmatter, progressive disclosure under 500 lines, and zero-dependency Python 3.10+ scripts that run cleanly in non-interactive agent environments.

## Available Skills

| Skill | What It Does | Bundled Tooling |
| :--- | :--- | :--- |
| [`model-selection`](skills/model-selection/SKILL.md) | Discovers your active provider catalog and effective pricing (single-vendor, OpenRouter, or custom enterprise gateway), then selects the optimal LLM, hosting path, and test-time reasoning effort using live benchmarks, telemetry, and statistical eval rules. | [`fetch_live_models.py`](skills/model-selection/scripts/fetch_live_models.py) (`--discover-env`, `--provider`, `--price-override`, `--catalog-overrides`, `--gateway-url`, `--endpoints`), [`eval_economics.py`](skills/model-selection/scripts/eval_economics.py) (`task-cost`, `tco-breakeven`, `paired-diff`, `sample-size`, `judge-kappa`), 4 references, and [`catalog-overrides.example.json`](skills/model-selection/assets/catalog-overrides.example.json). |
| [`skill-impact-eval`](skills/skill-impact-eval/SKILL.md) | Evaluates the causal impact of Agent Skills on task completion, quality, latency, and Cost per Successful Task using pre-turn isolated counterfactual forks and double-blind AB/BA clustered statistics. | [`analyze_skill_eval.py`](skills/skill-impact-eval/scripts/analyze_skill_eval.py) (`report`, `resolve-blind`, `verify-methodology`), 2 references, plus the cross-harness runtime plugin in [`plugins/skill-impact-eval/`](plugins/skill-impact-eval/README.md) for OpenCode (V2/V1), Claude Code, and Hermes. |

## Custom Providers & Enterprise Rate Cards

`model-selection` separates **public model capability benchmarks** from **your organization's allowed models and negotiated token prices**, so the same skill adapts automatically across single-vendor contracts, public aggregators, and internal gateways:

```bash
# Single vendor with negotiated prices (prompt/completion USD per 1M tokens)
python3 skills/model-selection/scripts/fetch_live_models.py \
  --provider anthropic --price-override "sonnet=2/10" --price-override "opus=3/15" --only-overridden

# Corporate rate-card JSON (or set MODEL_SELECTION_CATALOG=.model-selection.json)
python3 skills/model-selection/scripts/fetch_live_models.py \
  --catalog-overrides skills/model-selection/assets/catalog-overrides.example.json

# Live internal OpenAI-compatible or LiteLLM gateway (pass env var NAME, never raw secrets)
python3 skills/model-selection/scripts/fetch_live_models.py \
  --gateway-url https://llm.corp.internal/v1 --gateway-api-key-env CORP_LLM_KEY
```

## Installation

Install across your preferred AI coding assistant or skill manager:

### Vercel `skills` CLI ([skills.sh](https://skills.sh))

```bash
# List available skills
npx skills add Joao-Pedro-MB/skills --list

# Install a specific skill
npx skills add Joao-Pedro-MB/skills --skill model-selection
```

### Antigravity

```bash
agy plugin install https://github.com/Joao-Pedro-MB/skills
```

### Claude Code

```text
/plugin marketplace add Joao-Pedro-MB/skills
/plugin install jp-skills@jp-skills
```

### OpenAI Codex

```bash
codex plugin marketplace add https://github.com/Joao-Pedro-MB/skills
codex plugin add jp-skills@jp-skills
```

### Cursor

```text
/add-plugin Joao-Pedro-MB/skills
```

### Local Symlink Setup (Multi-Agent Development)

Clone once and symlink every skill into `~/.agents/skills` and `~/.claude/skills` so `git pull` updates every local harness at once:

```bash
git clone https://github.com/Joao-Pedro-MB/skills.git
./skills/scripts/link-skills.sh
```

## Repository Structure

```text
.
├── skills/                  # Self-contained Agent Skills (skills/<name>/SKILL.md)
│   ├── model-selection/
│   │   ├── SKILL.md         # Concise core workflow, gotchas, and output template
│   │   ├── references/      # On-demand deep references (one level deep)
│   │   └── scripts/         # Non-interactive Python 3.10+ stdlib calculators & live lookups
│   └── skill-impact-eval/   # Portable skill for counterfactual skill impact evaluation
├── plugins/
│   └── skill-impact-eval/   # Cross-harness plugin for OpenCode (V2/V1), Claude Code, and Hermes
├── template/SKILL.md        # Copy-ready starter template for new skills
├── scripts/
│   ├── validate_skills.py   # Spec, link, script, and plugin manifest validator
│   └── link-skills.sh       # Local symlink helper for ~/.agents/skills and ~/.claude/skills
├── plugin.json              # Root plugin manifest (Antigravity / universal)
├── .claude-plugin/          # Claude Code plugin and marketplace manifests
├── .codex-plugin/           # OpenAI Codex plugin manifest
├── .cursor-plugin/          # Cursor plugin manifest
├── .agents/plugins/         # Generic Agent Skills marketplace manifest
└── .github/workflows/       # CI validation workflow
```

## Validation & Contributing

Run the repository validator locally before committing:

```bash
python3 scripts/validate_skills.py
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for authoring standards and review criteria.

## License

[MIT](LICENSE)
