"""Control-arm isolation firewall, external side-effect detector, and contamination scanner."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

SKILL_TOOL_NAMES = frozenset({
    "skill",
    "Skill",
    "skill_view",
    "skills_list",
    "skill_manage",
})

WRITE_TOOL_NAMES = frozenset({
    "write",
    "Write",
    "edit",
    "Edit",
    "MultiEdit",
    "write_file",
    "patch",
    "apply_patch",
    "NotebookEdit",
})

SHELL_TOOL_NAMES = frozenset({
    "bash",
    "Bash",
    "shell",
    "terminal",
    "run_command",
})

READ_SEARCH_TOOL_NAMES = frozenset({
    "read",
    "Read",
    "read_file",
    "grep",
    "Grep",
    "glob",
    "Glob",
    "search_files",
    "find_files",
    "list_dir",
})

SKILL_DIR_MARKERS = (
    "/.claude/skills",
    "/.agents/skills",
    "/.hermes/skills",
    "/.opencode/skills",
    "/.config/opencode/skills",
    "/.codex/skills",
    "/.cursor/skills",
)

EXTERNAL_SIDE_EFFECT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("git_push", re.compile(r"\bgit\s+(?:-[^\s]+\s+)*push\b", re.I)),
    ("gh_mutation", re.compile(r"\bgh\s+(?:pr|issue|release)\s+(?:create|merge|close|edit|comment|delete)\b", re.I)),
    ("pkg_publish", re.compile(r"\b(?:npm|pnpm|yarn|cargo|poetry)\s+publish\b|\btwine\s+upload\b", re.I)),
    ("cloud_mutation", re.compile(
        r"\b(?:terraform|tofu)\s+(?:apply|destroy)\b|"
        r"\bkubectl\s+(?:apply|delete|patch|replace|scale|rollout)\b|"
        r"\bdocker\s+push\b|"
        r"\baws\s+\S+\s+(?:create|delete|put|update|deploy|terminate|invoke|publish|send|run-instances)\S*\b",
        re.I,
    )),
    ("remote_transfer", re.compile(r"\b(?:ssh|scp|rsync)\s+\S+@", re.I)),
    ("http_mutation", re.compile(
        r"\b(?:curl|http|wget)\b.*(?:(?:-X|--request)\s*(?:POST|PUT|PATCH|DELETE)|(?:-d|--data|--data-raw|--data-binary|--upload-file)\b)",
        re.I,
    )),
)

LOCALHOST_RE = re.compile(r"https?://(?:localhost|127\.0\.0\.1|\[::1\])(?::\d+)?\b", re.I)


def _normalize_skill_name(name: str) -> str:
    raw = (name or "").strip().lower()
    if ":" in raw:
        raw = raw.split(":")[-1]
    if "/" in raw:
        raw = raw.split("/")[-1]
    return raw


def _extract_strings(obj: Any) -> list[str]:
    out: list[str] = []
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            out.extend(_extract_strings(v))
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            out.extend(_extract_strings(item))
    return out


def is_skill_path_access(
    text_or_path: str,
    blocked_skills: list[str] | set[str],
    ablation_scope: str = "target_skills",
) -> tuple[bool, str]:
    """Detect whether a path or shell command attempts to read/inspect SKILL.md or skill dirs."""
    if not text_or_path:
        return False, ""
    normalized = text_or_path.replace("\\", "/")
    lower = normalized.lower()
    blocked_norm = {_normalize_skill_name(s) for s in blocked_skills if s}

    if ablation_scope == "all_skills" or not blocked_norm:
        if "skill.md" in lower:
            return True, "Direct SKILL.md access is blocked in control evaluation arm"
        for marker in SKILL_DIR_MARKERS:
            if marker in lower:
                return True, f"Skill directory access ({marker}) is blocked in control evaluation arm"
        if re.search(r"(?:^|[/\s'\"])skills/[a-z0-9_.-]+", lower):
            return True, "Repository skills/ directory access is blocked in control evaluation arm"
        return False, ""

    for skill in blocked_norm:
        if re.search(rf"(?:^|[/\s'\"]){re.escape(skill)}(?:/skill\.md|/references/|/scripts/|/assets/|['\"\s]|$)", lower):
            if "skill" in lower or any(m in lower for m in SKILL_DIR_MARKERS) or f"skills/{skill}" in lower:
                return True, f"Access to ablated skill '{skill}' files is blocked in control arm"
    if "skill.md" in lower:
        for skill in blocked_norm:
            if skill in lower:
                return True, f"Direct SKILL.md read for ablated skill '{skill}' is blocked in control arm"
    return False, ""


def is_outside_sandbox_write(path_str: str, sandbox_dir: str | Path | None) -> tuple[bool, str]:
    """Return True if a write target resolves outside sandbox_dir (and outside /tmp)."""
    if not path_str or not sandbox_dir:
        return False, ""
    try:
        sandbox = Path(sandbox_dir).expanduser().resolve()
        candidate = Path(path_str).expanduser()
        if not candidate.is_absolute():
            candidate = sandbox / candidate
        resolved = candidate.resolve()
    except Exception:
        return False, ""

    allowed_roots = [sandbox, Path("/tmp").resolve()]
    for root in allowed_roots:
        try:
            resolved.relative_to(root)
            return False, ""
        except ValueError:
            continue
    return True, f"Write target '{resolved}' escapes control sandbox '{sandbox}'"


def has_external_side_effect(tool_name: str, tool_input: Any) -> tuple[bool, str]:
    """Detect irreversible external mutations in shell or remote tool calls."""
    tname = (tool_name or "").strip()
    if tname not in SHELL_TOOL_NAMES and not tname.lower().startswith("mcp__"):
        return False, ""

    command = ""
    if isinstance(tool_input, dict):
        command = str(tool_input.get("command") or tool_input.get("cmd") or "")
    elif isinstance(tool_input, str):
        command = tool_input

    if not command:
        return False, ""

    for label, pattern in EXTERNAL_SIDE_EFFECT_PATTERNS:
        if pattern.search(command):
            if label == "http_mutation" and LOCALHOST_RE.search(command):
                continue
            return True, f"Irreversible external side-effect detected ({label})"
    return False, ""


def evaluate_control_tool_call(
    tool_name: str,
    tool_input: Any,
    *,
    blocked_skills: list[str] | set[str],
    ablation_scope: str = "target_skills",
    sandbox_dir: str | Path | None = None,
    block_external_side_effects: bool = True,
) -> tuple[bool, str]:
    """Check whether a tool call in a control fork must be blocked.

    Returns (should_block, reason).
    """
    tname = (tool_name or "").strip()
    blocked_norm = {_normalize_skill_name(s) for s in blocked_skills if s}

    # 1. Direct skill tool calls
    if tname in SKILL_TOOL_NAMES:
        if ablation_scope == "all_skills" or not blocked_norm:
            return True, f"Tool '{tname}' is disabled in control evaluation arm"
        if tname in ("skills_list", "skill_manage"):
            return True, f"Tool '{tname}' is disabled in control evaluation arm"
        requested = ""
        if isinstance(tool_input, dict):
            requested = str(
                tool_input.get("skill")
                or tool_input.get("id")
                or tool_input.get("name")
                or ""
            )
        if not requested or _normalize_skill_name(requested) in blocked_norm:
            return True, f"Skill '{requested or 'target'}' is ablated in this control evaluation arm"

    # 2. Backdoor SKILL.md / skill-directory reads or searches
    if tname in READ_SEARCH_TOOL_NAMES or tname in SHELL_TOOL_NAMES:
        for text in _extract_strings(tool_input):
            blocked, reason = is_skill_path_access(text, blocked_skills, ablation_scope)
            if blocked:
                return True, reason

    # 3. Sandbox write confinement
    if tname in WRITE_TOOL_NAMES and sandbox_dir:
        paths: list[str] = []
        if isinstance(tool_input, dict):
            for key in ("file_path", "path", "target_file", "file", "notebook_path"):
                val = tool_input.get(key)
                if isinstance(val, str) and val:
                    paths.append(val)
        for p in paths:
            outside, reason = is_outside_sandbox_write(p, sandbox_dir)
            if outside:
                return True, reason

    # 4. Irreversible external side-effect blocker
    if block_external_side_effects:
        is_ext, reason = has_external_side_effect(tname, tool_input)
        if is_ext:
            return True, f"Blocked in control evaluation arm: {reason}"

    return False, ""


def collect_skill_fingerprints(skill_names: list[str], search_roots: list[Path] | None = None) -> dict[str, list[str]]:
    """Extract distinctive non-trivial lines from blocked SKILL.md files for post-run leak checks."""
    roots = list(search_roots or [])
    home = Path.home()
    for default_root in (
        home / ".claude" / "skills",
        home / ".agents" / "skills",
        home / ".hermes" / "skills",
        home / ".config" / "opencode" / "skills",
    ):
        if default_root.is_dir():
            roots.append(default_root)

    fingerprints: dict[str, list[str]] = {}
    for skill in skill_names:
        norm = _normalize_skill_name(skill)
        lines: list[str] = []
        for root in roots:
            candidate = root / norm / "SKILL.md"
            if candidate.is_file():
                try:
                    for raw in candidate.read_text(encoding="utf-8", errors="ignore").splitlines():
                        s = raw.strip()
                        if len(s) >= 48 and not s.startswith(("```", "---", "|", "# ")):
                            lines.append(s[:80])
                        if len(lines) >= 6:
                            break
                except Exception:
                    pass
            if lines:
                break
        if lines:
            fingerprints[norm] = lines
    return fingerprints


def scan_control_contamination(
    transcript_text: str,
    tool_calls: list[dict[str, Any]],
    blocked_skills: list[str],
    skill_fingerprints: dict[str, list[str]] | None = None,
    ablation_scope: str = "target_skills",
) -> dict[str, Any]:
    """Post-run compliance audit verifying the control arm did not leak ablated skills."""
    violations: list[str] = []
    blocked_norm = {_normalize_skill_name(s) for s in blocked_skills if s}

    for call in tool_calls:
        name = str(call.get("name") or "")
        status = str(call.get("status") or "completed").lower()
        if status in ("denied", "blocked", "error"):
            continue
        if name in SKILL_TOOL_NAMES:
            inp = call.get("input") or {}
            req = _normalize_skill_name(str(inp.get("skill") or inp.get("id") or inp.get("name") or ""))
            if ablation_scope == "all_skills" or not blocked_norm or req in blocked_norm:
                violations.append(f"Unblocked skill tool invocation: {name}({req})")
        elif name in READ_SEARCH_TOOL_NAMES or name in SHELL_TOOL_NAMES:
            for s in _extract_strings(call.get("input")):
                hit, reason = is_skill_path_access(s, blocked_skills, ablation_scope)
                if hit:
                    violations.append(f"Unblocked backdoor skill read via {name}: {reason}")

    if transcript_text and skill_fingerprints:
        for skill, snippets in skill_fingerprints.items():
            matched = [sn for sn in snippets if sn in transcript_text]
            if len(matched) >= 2:
                violations.append(f"Verbatim SKILL.md fingerprint leakage detected for '{skill}'")

    return {
        "passed": len(violations) == 0,
        "violations": violations,
    }


def control_env_policy() -> dict[str, Any] | None:
    """Return active control-arm policy from env vars if running inside a control fork."""
    if os.environ.get("SKILL_EVAL_ARM") != "control":
        return None
    raw_skills = os.environ.get("SKILL_EVAL_BLOCKED_SKILLS", "")
    blocked = [s.strip() for s in raw_skills.split(",") if s.strip()]
    return {
        "pair_id": os.environ.get("SKILL_EVAL_PAIR_ID", ""),
        "sandbox_dir": os.environ.get("SKILL_EVAL_SANDBOX_DIR", ""),
        "blocked_skills": blocked,
        "ablation_scope": os.environ.get("SKILL_EVAL_ABLATION_SCOPE", "target_skills"),
        "block_external_side_effects": os.environ.get("SKILL_EVAL_BLOCK_EXTERNAL", "1") != "0",
    }
