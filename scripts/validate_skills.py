#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Validate all Agent Skills and plugin manifests in this repository.

Checks each skills/<name>/SKILL.md against the agentskills.io open specification:
  - Portable frontmatter keys only (name, description, license, compatibility, metadata, allowed-tools)
  - Valid kebab-case name matching parent directory and avoiding reserved words
  - Description within 1-1024 chars, no XML tags, positive and negative trigger boundaries
  - metadata.version present, compatibility <= 500 chars, body <= 500 lines
  - Valid one-level-deep relative links and no reference-to-reference chaining
  - Bundled Python scripts compile cleanly and have executable permissions
  - Plugin manifests parse cleanly and share synchronized name and version
  - Zero em-dashes across Markdown and Python files

Exit codes:
  0  All checks passed
  1  One or more validation errors found
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

ALLOWED_FRONTMATTER_KEYS = {
    "name",
    "description",
    "license",
    "compatibility",
    "metadata",
    "allowed-tools",
}
RESERVED_NAME_TOKENS = ("anthropic", "claude")
NAME_PATTERN = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
MANIFEST_FILES = (
    "plugin.json",
    ".claude-plugin/plugin.json",
    ".claude-plugin/marketplace.json",
    ".codex-plugin/plugin.json",
    ".cursor-plugin/plugin.json",
    ".agents/plugins/marketplace.json",
)


def parse_frontmatter(text: str) -> tuple[dict[str, Any] | None, str, str | None]:
    match = re.match(r"^---\n(.*?)\n---\n?(.*)$", text, re.S)
    if not match:
        return None, text, "Missing or malformed YAML frontmatter delimiters ('---')."

    fm_text, body = match.group(1), match.group(2)
    data: dict[str, Any] = {}
    current_map_key: str | None = None
    current_scalar_key: str | None = None

    for raw_line in fm_text.splitlines():
        if not raw_line.strip() or raw_line.lstrip().startswith("#"):
            continue
        if raw_line.startswith((" ", "\t")):
            stripped = raw_line.strip()
            if current_map_key is not None and ":" in stripped:
                k, v = stripped.split(":", 1)
                data[current_map_key][k.strip()] = v.strip().strip('"').strip("'")
            elif current_scalar_key is not None:
                prev = data[current_scalar_key]
                data[current_scalar_key] = f"{prev} {stripped}".strip()
            else:
                return None, body, f"Unexpected indented YAML line: {raw_line!r}"
            continue

        current_map_key = None
        current_scalar_key = None
        if ":" not in raw_line:
            return None, body, f"Malformed frontmatter line: {raw_line!r}"
        key, val = raw_line.split(":", 1)
        key = key.strip()
        val = val.strip()
        if val == "":
            data[key] = {}
            current_map_key = key
        elif val in (">", ">-", "|", "|-"):
            data[key] = ""
            current_scalar_key = key
        else:
            data[key] = val.strip('"').strip("'")

    return data, body, None


def validate_skill(skill_dir: Path, errors: list[str]) -> dict[str, Any]:
    skill_md = skill_dir / "SKILL.md"
    rel = str(skill_md)
    text = skill_md.read_text(encoding="utf-8")
    fm, body, parse_err = parse_frontmatter(text)
    if parse_err or fm is None:
        errors.append(f"{rel}: {parse_err}")
        return {"skill": skill_dir.name, "ok": False}

    extra_keys = sorted(set(fm.keys()) - ALLOWED_FRONTMATTER_KEYS)
    if extra_keys:
        errors.append(f"{rel}: non-portable frontmatter keys {extra_keys}; allowed: {sorted(ALLOWED_FRONTMATTER_KEYS)}")

    name = str(fm.get("name", ""))
    if not name:
        errors.append(f"{rel}: missing required 'name' field")
    else:
        if len(name) > 64 or not NAME_PATTERN.fullmatch(name):
            errors.append(f"{rel}: invalid name {name!r} (must be 1-64 lowercase alphanumeric/hyphen chars)")
        if name != skill_dir.name:
            errors.append(f"{rel}: frontmatter name {name!r} does not match folder {skill_dir.name!r}")
        for token in RESERVED_NAME_TOKENS:
            if token in name:
                errors.append(f"{rel}: name {name!r} contains reserved word {token!r}")

    desc = str(fm.get("description", ""))
    if not (1 <= len(desc) <= 1024):
        errors.append(f"{rel}: description length {len(desc)} must be between 1 and 1024 chars")
    if "<" in desc or ">" in desc:
        errors.append(f"{rel}: description must not contain XML angle brackets")
    if not re.search(r"\buse (this skill )?(when|whenever|for)\b", desc, re.I):
        errors.append(f"{rel}: description should state when to use the skill")
    if not re.search(r"\b(do not use|don't use)\b", desc, re.I):
        errors.append(f"{rel}: description should state a negative boundary ('Do not use for...')")

    compat = fm.get("compatibility")
    if compat is not None and not (1 <= len(str(compat)) <= 500):
        errors.append(f"{rel}: compatibility length must be 1-500 chars")

    meta = fm.get("metadata")
    if not isinstance(meta, dict) or not str(meta.get("version", "")).strip():
        errors.append(f"{rel}: metadata.version must be set to a non-empty string")

    body_lines = len(body.splitlines())
    if body_lines > 500:
        errors.append(f"{rel}: body has {body_lines} lines (spec recommends <= 500)")

    for target in re.findall(r"\[[^\]]+\]\(([^)]+)\)", body):
        if target.startswith(("http://", "https://", "mailto:", "#")):
            continue
        clean_target = target.split("#", 1)[0]
        if not clean_target:
            continue
        if clean_target.count("/") > 1 or clean_target.startswith(("/", "..")):
            errors.append(f"{rel}: relative link {target!r} must stay one level deep inside the skill folder")
        elif not (skill_dir / clean_target).exists():
            errors.append(f"{rel}: broken relative link {target!r}")

    refs_dir = skill_dir / "references"
    if refs_dir.is_dir():
        for ref_file in sorted(refs_dir.glob("*.md")):
            rtext = ref_file.read_text(encoding="utf-8")
            if re.search(r"references/[a-zA-Z0-9._-]+\.md", rtext):
                errors.append(f"{ref_file}: references must not chain to other files in references/")

    scripts_dir = skill_dir / "scripts"
    if scripts_dir.is_dir():
        for py_file in sorted(scripts_dir.glob("*.py")):
            try:
                ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            except SyntaxError as exc:
                errors.append(f"{py_file}: Python syntax error: {exc}")
            if not os.access(py_file, os.X_OK):
                errors.append(f"{py_file}: bundled script should be executable (chmod +x)")

    assets_dir = skill_dir / "assets"
    if assets_dir.is_dir():
        for json_file in sorted(assets_dir.glob("*.json")):
            try:
                json.loads(json_file.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                errors.append(f"{json_file}: invalid JSON asset: {exc}")

    return {
        "skill": skill_dir.name,
        "version": meta.get("version") if isinstance(meta, dict) else None,
        "body_lines": body_lines,
        "description_chars": len(desc),
    }


def validate_manifests(repo_root: Path, errors: list[str]) -> dict[str, Any]:
    names: set[str] = set()
    versions: set[str] = set()
    checked: list[str] = []

    for rel in MANIFEST_FILES:
        path = repo_root / rel
        if not path.exists():
            errors.append(f"Missing expected manifest: {rel}")
            continue
        try:
            obj = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            errors.append(f"{rel}: invalid JSON: {exc}")
            continue
        checked.append(rel)
        if isinstance(obj.get("name"), str):
            names.add(obj["name"])
        if isinstance(obj.get("version"), str):
            versions.add(obj["version"])
        elif isinstance(obj.get("metadata"), dict) and isinstance(obj["metadata"].get("version"), str):
            versions.add(obj["metadata"]["version"])
        elif isinstance(obj.get("plugins"), list) and obj["plugins"]:
            first = obj["plugins"][0]
            if isinstance(first, dict) and isinstance(first.get("version"), str):
                versions.add(first["version"])

    if len(names) > 1:
        errors.append(f"Manifest name mismatch across files: {sorted(names)}")
    if len(versions) > 1:
        errors.append(f"Manifest version mismatch across files: {sorted(versions)}")

    return {
        "checked": checked,
        "name": sorted(names)[0] if len(names) == 1 else sorted(names),
        "version": sorted(versions)[0] if len(versions) == 1 else sorted(versions),
    }


def validate_no_em_dashes(repo_root: Path, errors: list[str]) -> None:
    for path in sorted(repo_root.rglob("*")):
        if not path.is_file():
            continue
        if ".git" in path.parts or "__pycache__" in path.parts:
            continue
        if path.suffix in {".md", ".py", ".sh", ".json", ".yml", ".yaml"}:
            if "\u2014" in path.read_text(encoding="utf-8"):
                errors.append(f"{path.relative_to(repo_root)}: contains em-dash character")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validate Agent Skills and multi-harness plugin manifests in this repository.",
    )
    parser.add_argument(
        "--repo-root",
        default=str(Path(__file__).resolve().parent.parent),
        help="Repository root directory (default: parent of scripts/).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit validation report as JSON.",
    )
    args = parser.parse_args()
    repo_root = Path(args.repo_root).resolve()

    errors: list[str] = []
    skills_root = repo_root / "skills"
    skill_dirs = sorted(p.parent for p in skills_root.glob("*/SKILL.md")) if skills_root.is_dir() else []
    if not skill_dirs:
        errors.append("No skills found under skills/*/SKILL.md")

    skill_reports = [validate_skill(d, errors) for d in skill_dirs]
    manifest_report = validate_manifests(repo_root, errors)
    validate_no_em_dashes(repo_root, errors)

    report = {
        "ok": len(errors) == 0,
        "skills_checked": len(skill_reports),
        "skills": skill_reports,
        "manifests": manifest_report,
        "errors": errors,
    }

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        if errors:
            print(f"VALIDATION FAILED ({len(errors)} issue(s)):", file=sys.stderr)
            for err in errors:
                print(f"  - {err}", file=sys.stderr)
        else:
            print(
                f"VALIDATION PASSED: {len(skill_reports)} skill(s), "
                f"{len(manifest_report['checked'])} manifest(s), 0 issues."
            )
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
