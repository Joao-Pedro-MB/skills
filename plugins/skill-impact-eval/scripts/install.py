#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Cross-harness installer/uninstaller for skill-impact-eval (OpenCode, Claude Code, Hermes).

Safely symlinks or registers the plugin without overwriting existing user integrations
(such as herdr). Always backs up any JSON config file before editing.

Exit codes:
  0  Success
  1  Error
  2  Invalid arguments
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

PLUGIN_ROOT = Path(__file__).resolve().parent.parent
PLUGIN_NAME = "skill-impact-eval"


def _backup_file(path: Path) -> Path | None:
    if not path.is_file():
        return None
    ts = int(time.time())
    backup = path.with_name(f"{path.name}.bak-{ts}")
    shutil.copy2(path, backup)
    return backup


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _install_opencode(scope: str, project_dir: Path, dry_run: bool, uninstall: bool) -> dict[str, Any]:
    src = PLUGIN_ROOT / "opencode"
    if scope == "user":
        cfg_path = Path.home() / ".config" / "opencode" / "opencode.json"
        dest_link = Path.home() / ".config" / "opencode" / "plugins" / PLUGIN_NAME
    else:
        cfg_path = project_dir / ".opencode" / "opencode.json"
        dest_link = project_dir / ".opencode" / "plugins" / PLUGIN_NAME

    if uninstall:
        actions = []
        if dest_link.is_symlink() or dest_link.exists():
            actions.append(f"remove {dest_link}")
            if not dry_run:
                if dest_link.is_symlink() or dest_link.is_file():
                    dest_link.unlink()
                else:
                    shutil.rmtree(dest_link)
        return {"target": "opencode", "scope": scope, "uninstall": True, "dry_run": dry_run, "actions": actions}

    actions = [f"symlink {dest_link} -> {src}"]
    if not dry_run:
        dest_link.parent.mkdir(parents=True, exist_ok=True)
        if dest_link.is_symlink() or dest_link.is_file():
            dest_link.unlink()
        elif dest_link.is_dir():
            shutil.rmtree(dest_link)
        dest_link.symlink_to(src)
    return {
        "target": "opencode",
        "scope": scope,
        "dry_run": dry_run,
        "plugin_path": str(dest_link),
        "config_hint": str(cfg_path),
        "actions": actions,
    }


def _install_hermes(scope: str, project_dir: Path, dry_run: bool, uninstall: bool) -> dict[str, Any]:
    src = PLUGIN_ROOT / "hermes"
    hermes_home = Path(os.environ.get("HERMES_HOME") or (Path.home() / ".hermes"))
    dest_link = (hermes_home / "plugins" / PLUGIN_NAME) if scope == "user" else (project_dir / ".hermes" / "plugins" / PLUGIN_NAME)

    if uninstall:
        actions = []
        if dest_link.is_symlink() or dest_link.exists():
            actions.append(f"remove {dest_link}")
            if not dry_run:
                if dest_link.is_symlink() or dest_link.is_file():
                    dest_link.unlink()
                else:
                    shutil.rmtree(dest_link)
        return {"target": "hermes", "scope": scope, "uninstall": True, "dry_run": dry_run, "actions": actions}

    actions = [f"symlink {dest_link} -> {src}"]
    if not dry_run:
        dest_link.parent.mkdir(parents=True, exist_ok=True)
        if dest_link.is_symlink() or dest_link.is_file():
            dest_link.unlink()
        elif dest_link.is_dir():
            shutil.rmtree(dest_link)
        dest_link.symlink_to(src)
    return {
        "target": "hermes",
        "scope": scope,
        "dry_run": dry_run,
        "plugin_path": str(dest_link),
        "actions": actions,
    }


def _install_claude(scope: str, project_dir: Path, dry_run: bool, uninstall: bool) -> dict[str, Any]:
    settings_path = (
        Path.home() / ".claude" / "settings.json"
        if scope == "user"
        else project_dir / ".claude" / "settings.local.json"
    )
    hook_cmd_base = f'python3 "{PLUGIN_ROOT / "adapters" / "claude_hook.py"}"'
    hook_map = {
        "UserPromptSubmit": f"{hook_cmd_base} prompt-submit",
        "PreToolUse": f"{hook_cmd_base} pre-tool-use",
        "PostToolUse": f"{hook_cmd_base} post-tool-use",
        "Stop": f"{hook_cmd_base} stop",
    }

    data = _read_json(settings_path)
    hooks = data.setdefault("hooks", {})
    actions: list[str] = []

    if uninstall:
        for ev, cmd in hook_map.items():
            entries = hooks.get(ev)
            if not isinstance(entries, list):
                continue
            filtered = [
                e for e in entries
                if not any(
                    isinstance(h, dict) and "adapters/claude_hook.py" in str(h.get("command", ""))
                    for h in (e.get("hooks") or [])
                )
            ]
            if len(filtered) != len(entries):
                actions.append(f"remove {ev} hook from {settings_path}")
                hooks[ev] = filtered
        if actions and not dry_run:
            _backup_file(settings_path)
            _write_json(settings_path, data)
        return {"target": "claude", "scope": scope, "uninstall": True, "dry_run": dry_run, "actions": actions}

    for ev, cmd in hook_map.items():
        entries = hooks.setdefault(ev, [])
        already = any(
            isinstance(h, dict) and "adapters/claude_hook.py" in str(h.get("command", ""))
            for e in entries if isinstance(e, dict)
            for h in (e.get("hooks") or [])
        )
        if not already:
            entry: dict[str, Any] = {"hooks": [{"type": "command", "command": cmd, "timeout": 15}]}
            if ev == "PreToolUse":
                entry["matcher"] = "*"
            elif ev == "PostToolUse":
                entry["matcher"] = "Skill"
            entries.append(entry)
            actions.append(f"add {ev} hook to {settings_path}")

    if actions and not dry_run:
        _backup_file(settings_path)
        _write_json(settings_path, data)

    return {
        "target": "claude",
        "scope": scope,
        "dry_run": dry_run,
        "settings_path": str(settings_path),
        "plugin_dir_cli": f'claude --plugin-dir "{PLUGIN_ROOT}"',
        "actions": actions or ["already installed"],
    }


def _status(scope: str, project_dir: Path) -> dict[str, Any]:
    hermes_home = Path(os.environ.get("HERMES_HOME") or (Path.home() / ".hermes"))
    opencode_link = (
        Path.home() / ".config" / "opencode" / "plugins" / PLUGIN_NAME
        if scope == "user"
        else project_dir / ".opencode" / "plugins" / PLUGIN_NAME
    )
    hermes_link = (
        hermes_home / "plugins" / PLUGIN_NAME
        if scope == "user"
        else project_dir / ".hermes" / "plugins" / PLUGIN_NAME
    )
    claude_settings = (
        Path.home() / ".claude" / "settings.json"
        if scope == "user"
        else project_dir / ".claude" / "settings.local.json"
    )
    claude_installed = False
    if claude_settings.is_file():
        claude_installed = "adapters/claude_hook.py" in claude_settings.read_text(encoding="utf-8", errors="ignore")

    return {
        "scope": scope,
        "opencode_installed": opencode_link.exists() or opencode_link.is_symlink(),
        "hermes_installed": hermes_link.exists() or hermes_link.is_symlink(),
        "claude_hooks_installed": claude_installed,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Install or uninstall skill-impact-eval across agent harnesses.")
    parser.add_argument("--target", choices=["opencode", "claude", "hermes", "all"], default="all")
    parser.add_argument("--scope", choices=["project", "user"], default="project")
    parser.add_argument("--project-dir", default=".", help="Project directory when --scope project.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--uninstall", action="store_true")
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()

    project_dir = Path(args.project_dir).expanduser().resolve()
    if args.status:
        print(json.dumps(_status(args.scope, project_dir), indent=2))
        return 0

    targets = ["opencode", "claude", "hermes"] if args.target == "all" else [args.target]
    results = []
    for t in targets:
        if t == "opencode":
            results.append(_install_opencode(args.scope, project_dir, args.dry_run, args.uninstall))
        elif t == "hermes":
            results.append(_install_hermes(args.scope, project_dir, args.dry_run, args.uninstall))
        elif t == "claude":
            results.append(_install_claude(args.scope, project_dir, args.dry_run, args.uninstall))

    print(json.dumps({"ok": True, "results": results}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
