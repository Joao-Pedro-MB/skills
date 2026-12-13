# Agent Skills

Portable [Agent Skills](https://agentskills.io/specification) for evidence-driven AI engineering. Every skill in this repository uses portable 6-key `SKILL.md` frontmatter, progressive disclosure under 500 lines, and zero-dependency Python 3.10+ scripts that run cleanly in non-interactive agent environments.

## Available Skills

| Skill | What It Does | Bundled Tooling |
| :--- | :--- | :--- |
| [`model-selection`](skills/model-selection/SKILL.md) | Selects the optimal LLM, hosting path (closed API, serverless open-weight, or self-hosted GPUs), and test-time reasoning effort using live benchmarks, telemetry, pricing cliffs, and statistical evaluation rules. | [`fetch_live_models.py`](skills/model-selection/scripts/fetch_live_models.py) (live OpenRouter catalog, Artificial Analysis indexes, effort controls, provider price/quantization spreads), [`eval_economics.py`](skills/model-selection/scripts/eval_economics.py) (`task-cost`, `tco-breakeven`, `paired-diff`, `sample-size`, `judge-kappa`), and 4 domain references. |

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
│   └── model-selection/
│       ├── SKILL.md         # Concise core workflow, gotchas, and output template
│       ├── references/      # On-demand deep references (one level deep)
│       └── scripts/         # Non-interactive Python 3.10+ stdlib calculators & live lookups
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
