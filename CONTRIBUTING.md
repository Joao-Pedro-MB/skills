# Contributing Agent Skills

Every skill in this repository follows the open [Agent Skills specification](https://agentskills.io/specification) so it runs portably across Antigravity, Claude Code, OpenAI Codex, Cursor, and `skills.sh`.

## Authoring Standards

1. **Portable frontmatter only:** Use only the six spec-defined YAML keys (`name`, `description`, `license`, `compatibility`, `metadata`, `allowed-tools`). Omit client-specific frontmatter keys that break portable validators.
2. **Naming and versioning:** `name` must be 1 to 64 lowercase alphanumeric characters and hyphens, match its parent directory under `skills/<name>/`, avoid reserved words (`anthropic`, `claude`), and declare `metadata.version`.
3. **Sharp trigger boundaries:** Keep `description` under 1,024 characters with zero XML angle brackets. State both **when to use** the skill and a **negative boundary** (`Do not use for...`) to prevent false triggers on adjacent tasks.
4. **Progressive disclosure:** Keep `SKILL.md` under 500 lines. Move branch-specific detail into `references/*.md` linked directly from `SKILL.md` (one level deep, with no reference-to-reference chains).
5. **Agent-friendly scripts:** Bundle deterministic calculations or live API lookups under `scripts/` using zero-dependency stdlib code (or PEP 723 inline dependencies). Scripts must be executable (`chmod +x`), non-interactive, provide `--help` with exit codes, emit structured JSON to `stdout`, and write diagnostics to `stderr`.
6. **Clean prose:** End workflow steps with checkable completion criteria (`Done when: ...`), keep high-value gotchas inline in `SKILL.md`, and avoid em-dashes.

## Adding a New Skill

1. Copy `template/SKILL.md` into `skills/<new-skill-name>/SKILL.md`.
2. Add any focused `references/` and `scripts/` folders needed.
3. Add the new skill to the **Available Skills** table in [README.md](README.md).
4. Validate locally before opening a pull request:

```bash
python3 scripts/validate_skills.py
```

If you have Claude Code installed, also run:

```bash
claude plugin validate . --strict
```
