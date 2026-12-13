"""Tests for pre-turn workspace snapshotting, isolated control sandboxes, diffs, and control firewall."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

PLUGIN_ROOT = Path(__file__).resolve().parent.parent
if str(PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(PLUGIN_ROOT))

from core.firewall import (
    evaluate_control_tool_call,
    has_external_side_effect,
    scan_control_contamination,
)
from core.workspace import (
    capture_post_turn_diff,
    capture_pre_turn_snapshot,
    cleanup_control_sandbox,
    materialize_control_sandbox,
    run_verifiers,
)


def _git(args: list[str], cwd: Path) -> None:
    subprocess.run(["git", *args], cwd=str(cwd), check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


class TestWorkspaceIsolation(unittest.TestCase):
    def test_git_dirty_repo_pre_turn_isolation_and_turn_only_diff(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo = root / "repo"
            repo.mkdir()
            _git(["init"], repo)
            _git(["config", "user.email", "test@example.com"], repo)
            _git(["config", "user.name", "Tester"], repo)

            (repo / "app.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
            (repo / "test_app.py").write_text(
                "from app import add\nassert add(2, 3) == 5\n", encoding="utf-8"
            )
            _git(["add", "."], repo)
            _git(["commit", "-m", "initial"], repo)

            # Create pre-turn dirty edit and pre-turn untracked file BEFORE turn starts
            (repo / "app.py").write_text("# pre-turn comment\ndef add(a, b):\n    return a - b\n", encoding="utf-8")
            (repo / "notes.txt").write_text("pre-turn untracked\n", encoding="utf-8")

            snap_dir = root / "snapshot"
            meta = capture_pre_turn_snapshot(repo, snap_dir)
            self.assertEqual(meta["mode"], "git")

            # Treatment arm solves the bug in the live repo
            (repo / "app.py").write_text("# pre-turn comment\ndef add(a, b):\n    return a + b\n", encoding="utf-8")
            treat_diff = capture_post_turn_diff(snap_dir, repo)
            self.assertEqual(treat_diff["files_changed"], ["app.py"])
            self.assertIn("+    return a + b", treat_diff["patch_text"])
            self.assertNotIn("# pre-turn comment\n-", treat_diff["patch_text"])

            # Control sandbox MUST start from pre-turn buggy state, NOT treatment's fix!
            sandbox_root = root / "control_sandbox"
            sb = materialize_control_sandbox(snap_dir, sandbox_root)
            sb_cwd = Path(sb["sandbox_cwd"])
            self.assertIn("return a - b", (sb_cwd / "app.py").read_text(encoding="utf-8"))
            self.assertEqual((sb_cwd / "notes.txt").read_text(encoding="utf-8"), "pre-turn untracked\n")

            # Control makes a different (wrong) edit inside sandbox; live repo stays untouched
            (sb_cwd / "app.py").write_text("# pre-turn comment\ndef add(a, b):\n    return a * b\n", encoding="utf-8")
            self.assertIn("return a + b", (repo / "app.py").read_text(encoding="utf-8"))

            t_ver = run_verifiers(repo, ["python3 test_app.py"], isolate_copy=True)
            c_ver = run_verifiers(sb_cwd, ["python3 test_app.py"], isolate_copy=False)
            self.assertTrue(t_ver["all_passed"])
            self.assertFalse(c_ver["all_passed"])

            ctrl_diff = capture_post_turn_diff(snap_dir, sb_cwd)
            self.assertEqual(ctrl_diff["files_changed"], ["app.py"])
            self.assertIn("+    return a * b", ctrl_diff["patch_text"])

            cleanup_control_sandbox(snap_dir, sb)
            self.assertFalse(sandbox_root.exists())

    def test_non_git_directory_snapshot_and_diff(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ws = root / "plain_dir"
            ws.mkdir()
            (ws / "hello.txt").write_text("before\n", encoding="utf-8")
            snap_dir = root / "snap"
            meta = capture_pre_turn_snapshot(ws, snap_dir)
            self.assertEqual(meta["mode"], "tree")

            (ws / "hello.txt").write_text("after-treatment\n", encoding="utf-8")
            sb = materialize_control_sandbox(snap_dir, root / "sb")
            self.assertEqual((Path(sb["sandbox_cwd"]) / "hello.txt").read_text(encoding="utf-8"), "before\n")
            cleanup_control_sandbox(snap_dir, sb)


class TestFirewallAndContamination(unittest.TestCase):
    def test_blocks_skill_tools_backdoor_reads_escapes_and_external_mutations(self) -> None:
        sandbox = "/tmp/eval-sandbox-123"
        # 1. Skill tool blocked
        b, _ = evaluate_control_tool_call("Skill", {"skill": "model-selection"}, blocked_skills=["model-selection"], sandbox_dir=sandbox)
        self.assertTrue(b)
        b_hermes, _ = evaluate_control_tool_call("skill_view", {"name": "model-selection"}, blocked_skills=["model-selection"], sandbox_dir=sandbox)
        self.assertTrue(b_hermes)

        # 2. Backdoor SKILL.md read blocked
        b_read, _ = evaluate_control_tool_call(
            "Read",
            {"file_path": "/home/j/.claude/skills/model-selection/SKILL.md"},
            blocked_skills=["model-selection"],
            sandbox_dir=sandbox,
        )
        self.assertTrue(b_read)
        b_bash, _ = evaluate_control_tool_call(
            "Bash",
            {"command": "cat ~/.agents/skills/model-selection/SKILL.md"},
            blocked_skills=["model-selection"],
            sandbox_dir=sandbox,
        )
        self.assertTrue(b_bash)

        # 3. Normal repo read allowed
        b_ok, _ = evaluate_control_tool_call(
            "Read",
            {"file_path": f"{sandbox}/src/app.py"},
            blocked_skills=["model-selection"],
            sandbox_dir=sandbox,
        )
        self.assertFalse(b_ok)

        # 4. Out-of-sandbox write blocked
        b_esc, _ = evaluate_control_tool_call(
            "Write",
            {"file_path": "/home/j/live-repo/app.py"},
            blocked_skills=["model-selection"],
            sandbox_dir=sandbox,
        )
        self.assertTrue(b_esc)

        # 5. External side effects blocked, localhost curl allowed
        b_push, _ = has_external_side_effect("Bash", {"command": "git push origin main"})
        self.assertTrue(b_push)
        b_pr, _ = has_external_side_effect("terminal", {"command": "gh pr create --title test"})
        self.assertTrue(b_pr)
        b_local, _ = has_external_side_effect("Bash", {"command": "curl -X POST http://127.0.0.1:8080/health -d '{}'"})
        self.assertFalse(b_local)

    def test_contamination_scanner_catches_fingerprint_leak(self) -> None:
        fps = {"model-selection": ["unique-line-one-for-model-selection-fingerprint-check", "unique-line-two-for-model-selection-fingerprint-check"]}
        clean = scan_control_contamination("Normal answer without skill text", [], ["model-selection"], fps)
        self.assertTrue(clean["passed"])

        leaked = scan_control_contamination(
            "Here is unique-line-one-for-model-selection-fingerprint-check and unique-line-two-for-model-selection-fingerprint-check",
            [],
            ["model-selection"],
            fps,
        )
        self.assertFalse(leaked["passed"])
        self.assertTrue(leaked["violations"])


if __name__ == "__main__":
    unittest.main()
