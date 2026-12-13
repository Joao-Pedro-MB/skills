---
name: your-skill-name
description: Concise summary of what this skill achieves. Use this skill when [specific user intents, tasks, or trigger branches]. Do not use for [explicit out-of-scope adjacent tasks to prevent false triggers].
license: MIT
compatibility: Requires Python 3.10+ (omit if no runtime requirements).
metadata:
  version: "1.0"
  domain: "ai-engineering"
---

# Skill Title

One-paragraph framing of the core operating principle and why the agent needs this procedure.

## Branch Router

Load only the reference file(s) required for the current task (keep links one level deep):

- **Branch A:** read [references/topic-a.md](references/topic-a.md).
- **Branch B:** read [references/topic-b.md](references/topic-b.md).

## Bundled Scripts

- **`scripts/example.py`**: brief description of inputs, structured JSON stdout, and exit codes. Run `--help` for flags.

## Workflow

### Step 1: Gather Inputs and Constraints
List the exact facts or inputs to collect before acting.

*Done when:* all hard constraints and inputs are explicitly recorded.

### Step 2: Execute Core Procedure
State concrete, reproducible commands or decision rules.

*Done when:* verifiable intermediate output is produced.

### Step 3: Validate and Deliver Output
Verify the output against the criteria below and format using the template.

*Done when:* every required field in the output template is populated with verified evidence.

## High-Value Gotchas

- **Concrete trap 1:** what agents get wrong by default and the exact positive action to take instead.
- **Concrete trap 2:** environment, API, or edge-case constraint that is not obvious from general knowledge.

## Output Template

```markdown
# [Deliverable Title]

## Summary
- ...

## Evidence & Checks
- ...

## Next Steps
- ...
```
