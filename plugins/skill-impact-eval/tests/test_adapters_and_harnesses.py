"""End-to-end tests for Claude Code hooks, Hermes plugin hooks, JSONL/SQLite fork slicing, and installer."""

from __future__ import annotations

import importlib.util
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

PLUGIN_ROOT = Path(__file__).resolve().parent.parent
if str(PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(PLUGIN_ROOT))

from adapters import claude_hook
from core.config import save_config
from core.engine import list_pairs
from core.transcripts import prepare_claude_fork_session, prepare_hermes_fork_session


def _git(args: list[str], cwd: Path) -> None:
    subprocess.run(["git", *args], cwd=str(cwd), check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


class _StubHermesCtx:
    def __init__(self) -> None:
        self.hooks: dict[str, list] = {}

    def register_hook(self, name: str, cb) -> None:
        self.hooks.setdefault(name, []).append(cb)


class TestClaudeAndHermesAdapters(unittest.TestCase):
    def _make_mock_runner(self, directory: Path) -> Path:
        script = directory / "mock_control_runner.py"
        script.write_text(
            "#!/usr/bin/env python3\n"
            "import json, os, sys\n"
            "from pathlib import Path\n"
            "payload = json.load(sys.stdin)\n"
            "assert os.environ.get('SKILL_EVAL_ARM') == 'control'\n"
            "cwd = Path(payload['sandbox_cwd'])\n"
            "if (cwd / 'calc.py').exists():\n"
            "    (cwd / 'calc.py').write_text('def f(x):\\n    return x * 2\\n')\n"
            "print(json.dumps({'assistant_response': 'Control baseline answer', 'tool_calls': [], 'tokens': {'input': 100, 'output': 40}, 'cost_usd': 0.01}))\n",
            encoding="utf-8",
        )
        script.chmod(0o755)
        return script

    def test_claude_full_turn_lifecycle_and_control_firewall(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_dir = root / "eval_data"
            repo = root / "repo"
            repo.mkdir()
            _git(["init"], repo)
            _git(["config", "user.email", "t@example.com"], repo)
            _git(["config", "user.name", "T"], repo)
            (repo / "calc.py").write_text("def f(x):\n    return x\n", encoding="utf-8")
            (repo / "test_calc.py").write_text("from calc import f\nassert f(3) == 9\n", encoding="utf-8")
            _git(["add", "."], repo)
            _git(["commit", "-m", "init"], repo)

            mock_runner = self._make_mock_runner(root)
            save_config(
                {
                    "enabled": True,
                    "sample_rate": 1.0,
                    "cooldown_seconds": 0,
                    "execution_mode": "sync",
                    "verify_commands": ["python3 test_calc.py"],
                    "mock_runner_cmd": f"{sys.executable} {mock_runner}",
                },
                data_dir=data_dir,
            )

            old_env = dict(os.environ)
            try:
                os.environ["SKILL_EVAL_DATA_DIR"] = str(data_dir)
                os.environ.pop("SKILL_EVAL_ARM", None)

                # Turn 1: User submits prompt -> Skill invoked -> Treatment edits file -> Stop
                claude_hook.handle_event(
                    "prompt-submit",
                    {"session_id": "sess-claude-1", "cwd": str(repo), "prompt": "/math-skill make f square x"},
                )
                claude_hook.handle_event(
                    "pre-tool-use",
                    {"session_id": "sess-claude-1", "cwd": str(repo), "tool_name": "Skill", "tool_input": {"skill": "math-skill"}},
                )
                (repo / "calc.py").write_text("def f(x):\n    return x * x\n", encoding="utf-8")
                claude_hook.handle_event(
                    "stop",
                    {"session_id": "sess-claude-1", "cwd": str(repo)},
                )

                pairs = list_pairs(data_dir=data_dir)
                self.assertEqual(len(pairs), 1)
                pair = pairs[0]
                self.assertEqual(pair["status"], "completed")
                self.assertEqual(pair["canonical_prompt"], "make f square x")
                self.assertEqual(pair["invocation_mode"], "explicit_slash")
                self.assertTrue(pair["treatment"]["verifier_results"]["all_passed"])
                self.assertFalse(pair["control"]["verifier_results"]["all_passed"])
                self.assertTrue(pair["contamination"]["passed"])
                # Live repo must still have treatment's edit, untouched by control fork
                self.assertIn("return x * x", (repo / "calc.py").read_text(encoding="utf-8"))

                # Turn 2 passive user signal attached to Turn 1 pair
                claude_hook.handle_event(
                    "prompt-submit",
                    {"session_id": "sess-claude-1", "cwd": str(repo), "prompt": "Great, now add docs"},
                )
                updated_pair = list_pairs(data_dir=data_dir)[0]
                self.assertEqual(updated_pair["next_turn_user_signal"], "continuation")

                # Verify control firewall blocks Skill & SKILL.md reads when SKILL_EVAL_ARM=control
                os.environ["SKILL_EVAL_ARM"] = "control"
                os.environ["SKILL_EVAL_BLOCKED_SKILLS"] = "math-skill"
                os.environ["SKILL_EVAL_SANDBOX_DIR"] = str(root / "sb")
                deny_resp = claude_hook.handle_event(
                    "pre-tool-use",
                    {"session_id": "ctrl-1", "cwd": str(root / "sb"), "tool_name": "Skill", "tool_input": {"skill": "math-skill"}},
                )
                self.assertEqual(deny_resp["hookSpecificOutput"]["permissionDecision"], "deny")
            finally:
                os.environ.clear()
                os.environ.update(old_env)

    def test_hermes_plugin_lifecycle_and_sqlite_fork(self) -> None:
        hermes_mod_path = PLUGIN_ROOT / "hermes" / "__init__.py"
        spec = importlib.util.spec_from_file_location("hermes_skill_eval_test", str(hermes_mod_path))
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        ctx = _StubHermesCtx()
        mod.register(ctx)
        self.assertEqual(
            sorted(ctx.hooks.keys()),
            sorted(["pre_llm_call", "pre_tool_call", "post_tool_call", "on_skill_lifecycle", "post_llm_call", "on_session_end"]),
        )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_dir = root / "eval_data"
            ws = root / "ws"
            ws.mkdir()
            (ws / "calc.py").write_text("def f(x):\n    return x\n", encoding="utf-8")
            mock_runner = self._make_mock_runner(root)
            save_config(
                {
                    "enabled": True,
                    "sample_rate": 1.0,
                    "cooldown_seconds": 0,
                    "execution_mode": "sync",
                    "mock_runner_cmd": f"{sys.executable} {mock_runner}",
                },
                data_dir=data_dir,
            )

            # Create a temp Hermes state.db and test pre-turn session cloning
            hermes_home = root / "hermes_home"
            hermes_home.mkdir()
            conn = sqlite3.connect(str(hermes_home / "state.db"))
            conn.execute(
                "CREATE TABLE sessions (id TEXT PRIMARY KEY, source TEXT, started_at REAL, parent_session_id TEXT, cwd TEXT, model TEXT, title TEXT, message_count INT, tool_call_count INT, input_tokens INT, output_tokens INT)"
            )
            conn.execute(
                "CREATE TABLE messages (id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, role TEXT, content TEXT, tool_call_id TEXT, tool_calls TEXT, tool_name TEXT, timestamp REAL)"
            )
            conn.commit()
            conn.close()

            fork_res = prepare_hermes_fork_session(
                hermes_home=hermes_home,
                parent_session_id="parent-1",
                pre_turn_messages=[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}],
                sandbox_cwd=ws,
                model="test-model",
            )
            self.assertTrue(fork_res["resume"])
            self.assertEqual(fork_res["copied_messages"], 2)

            old_env = dict(os.environ)
            try:
                os.environ["SKILL_EVAL_DATA_DIR"] = str(data_dir)
                os.environ.pop("SKILL_EVAL_ARM", None)

                # Test prior-turn carry-over skip when skill was ALREADY in conversation_history
                ctx.hooks["pre_llm_call"][0](
                    session_id="h-contam",
                    user_message="do another thing",
                    conversation_history=[{"role": "assistant", "content": "[Skill directory: /home/j/.hermes/skills/model-selection]"}],
                    cwd=str(ws),
                )
                ctx.hooks["on_skill_lifecycle"][0](action="loaded", skill_name="model-selection", session_id="h-contam")
                ctx.hooks["on_session_end"][0](session_id="h-contam", completed=True)

                pairs = list_pairs(data_dir=data_dir)
                self.assertEqual(len(pairs), 1)
                self.assertEqual(pairs[0]["status"], "skipped_contaminated_history")

                # Test clean Hermes turn with skill_view -> completed pair
                ctx.hooks["pre_llm_call"][0](
                    session_id="h-clean",
                    user_message="solve calc",
                    conversation_history=[],
                    cwd=str(ws),
                )
                ctx.hooks["post_tool_call"][0](tool_name="skill_view", args={"name": "calc-skill"}, session_id="h-clean")
                ctx.hooks["post_llm_call"][0](session_id="h-clean", assistant_response="Solved with skill")
                ctx.hooks["on_session_end"][0](session_id="h-clean", completed=True)

                completed = list_pairs(data_dir=data_dir, status="completed")
                self.assertEqual(len(completed), 1)
                self.assertEqual(completed[0]["harness"], "hermes")

                # Test Hermes control firewall block return shape
                os.environ["SKILL_EVAL_ARM"] = "control"
                os.environ["SKILL_EVAL_BLOCKED_SKILLS"] = "calc-skill"
                block = ctx.hooks["pre_tool_call"][0](tool_name="skill_view", args={"name": "calc-skill"})
                self.assertIsInstance(block, dict)
                self.assertEqual(block["action"], "block")
            finally:
                os.environ.clear()
                os.environ.update(old_env)

    def test_claude_jsonl_pre_turn_slicer(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "live.jsonl"
            lines = [
                json.dumps({"type": "user", "sessionId": "old", "cwd": "/live", "message": {"role": "user", "content": "turn 1"}}),
                json.dumps({"type": "assistant", "sessionId": "old", "cwd": "/live", "message": {"role": "assistant", "content": "reply 1"}}),
                json.dumps({"type": "user", "sessionId": "old", "cwd": "/live", "message": {"role": "user", "content": "turn 2 trigger"}}),
            ]
            src.write_text("\n".join(lines) + "\n", encoding="utf-8")
            projects = root / "projects"
            res = prepare_claude_fork_session(
                transcript_path=src,
                pre_turn_line_count=2,
                sandbox_cwd=root / "sandbox",
                claude_projects_dir=projects,
                fork_session_id="fork-uuid-1",
            )
            self.assertTrue(res["resume"])
            self.assertEqual(res["copied_lines"], 2)
            out_lines = [json.loads(l) for l in Path(res["jsonl_path"]).read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(out_lines), 2)
            self.assertTrue(all(o["sessionId"] == "fork-uuid-1" for o in out_lines))
            self.assertTrue(all(o["cwd"] == str((root / "sandbox").resolve()) for o in out_lines))


if __name__ == "__main__":
    unittest.main()
