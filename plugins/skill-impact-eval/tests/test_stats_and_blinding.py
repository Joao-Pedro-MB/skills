"""Tests for blind trajectory scrubbing, AB/BA swap reconciliation, clustered paired stats, and verdicts."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PLUGIN_ROOT = Path(__file__).resolve().parent.parent
if str(PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(PLUGIN_ROOT))

from core.stats_and_judge import (
    compute_skill_report,
    exact_mcnemar_pvalue,
    prepare_blind_bundle,
    resolve_ab_ba_judgments,
)


class TestBlindingAndStatistics(unittest.TestCase):
    def test_blind_scrubber_redacts_skill_names_and_sandbox_paths(self) -> None:
        pair = {
            "pair_id": "pair-1",
            "cwd": "/home/j/my-repo",
            "control_sandbox_cwd": "/tmp/eval/pair-1/control_sandbox",
            "skills_invoked": ["model-selection"],
            "canonical_prompt": "Pick the cheapest model",
            "treatment": {
                "assistant_response": "Using the model-selection skill at /home/j/my-repo, I recommend Sonnet.",
                "tool_calls": [{"name": "Skill", "input": {"skill": "model-selection"}}, {"name": "Read", "input": {}}],
                "workspace_diff": {"patch_text": "--- a/x.py\n+++ b/x.py\n", "files_changed": ["x.py"]},
            },
            "control": {
                "assistant_response": "Looking at /tmp/eval/pair-1/control_sandbox, I recommend Opus.",
                "tool_calls": [{"name": "Read", "input": {}}],
                "workspace_diff": {"patch_text": "", "files_changed": []},
            },
        }
        bundle, key = prepare_blind_bundle(pair, seed=42)
        blob = str(bundle)
        self.assertNotIn("model-selection", blob)
        self.assertNotIn("control_sandbox", blob)
        self.assertIn("<WORKSPACE>", blob)
        self.assertEqual(set(key.values()), {"pair-1", "treatment", "control"})

    def test_ab_ba_swap_inconsistency_collapses_to_tie(self) -> None:
        # Judge always picks "A" regardless of content (pure position bias!)
        p1 = {"preference": "A", "A_quality": 4, "B_quality": 3, "A_completed": 1, "B_completed": 1}
        p2 = {"preference": "A", "A_quality": 4, "B_quality": 3, "A_completed": 1, "B_completed": 1}
        res = resolve_ab_ba_judgments(p1, p2, arm_a_label="treatment", arm_b_label="control")
        self.assertFalse(res["swap_consistent"])
        self.assertTrue(res["position_bias_flip"])
        self.assertEqual(res["winner"], "tie")
        self.assertAlmostEqual(res["treatment_quality"], 3.5)
        self.assertAlmostEqual(res["control_quality"], 3.5)

        # Consistent judge picks treatment in both positions
        p1_c = {"preference": "A", "A_quality": 5, "B_quality": 3, "A_completed": 1, "B_completed": 0}
        p2_c = {"preference": "B", "A_quality": 3, "B_quality": 5, "A_completed": 0, "B_completed": 1}
        res_c = resolve_ab_ba_judgments(p1_c, p2_c, arm_a_label="treatment", arm_b_label="control")
        self.assertTrue(res_c["swap_consistent"])
        self.assertEqual(res_c["winner"], "treatment")
        self.assertEqual(res_c["treatment_completed"], 1)
        self.assertEqual(res_c["control_completed"], 0)

    def test_report_verdicts_and_mcnemar_and_cst(self) -> None:
        self.assertLess(exact_mcnemar_pvalue(12, 1), 0.005)
        self.assertEqual(exact_mcnemar_pvalue(5, 5), 1.0)

        pairs = []
        # 14 independent sessions where good-skill clearly wins
        for i in range(14):
            pairs.append({
                "pair_id": f"good-{i}",
                "status": "completed",
                "session_id": f"sess-g-{i}",
                "skills_invoked": ["good-skill"],
                "inclusion_probability": 0.25,
                "contamination": {"passed": True, "violations": []},
                "treatment": {"cost_usd": 0.04, "duration_ms": 2000, "verifier_results": {"ran": True, "all_passed": True}},
                "control": {"cost_usd": 0.03, "duration_ms": 1800, "verifier_results": {"ran": True, "all_passed": i < 3}},
                "judgment": {"treatment_quality": 4.8, "control_quality": 3.1, "treatment_completed": 1, "control_completed": 1 if i < 3 else 0},
            })
        # 12 independent sessions where bad-skill hurts quality and causes negative flips
        for i in range(12):
            pairs.append({
                "pair_id": f"bad-{i}",
                "status": "completed",
                "session_id": f"sess-b-{i}",
                "skills_invoked": ["bad-skill"],
                "inclusion_probability": 0.5,
                "contamination": {"passed": True, "violations": []},
                "treatment": {"cost_usd": 0.08, "duration_ms": 4000, "verifier_results": {"ran": True, "all_passed": i < 2}},
                "control": {"cost_usd": 0.02, "duration_ms": 1500, "verifier_results": {"ran": True, "all_passed": True}},
                "judgment": {"treatment_quality": 2.2, "control_quality": 4.4, "treatment_completed": 1 if i < 2 else 0, "control_completed": 1},
            })
        # 1 contaminated pair MUST be excluded from scoring
        pairs.append({
            "pair_id": "contam-1",
            "status": "completed",
            "session_id": "sess-c-1",
            "skills_invoked": ["good-skill"],
            "contamination": {"passed": False, "violations": ["leaked"]},
            "treatment": {},
            "control": {},
            "judgment": {"treatment_quality": 1.0, "control_quality": 5.0},
        })

        rep = compute_skill_report(pairs, min_effective_sample=10)
        self.assertEqual(rep["contaminated_excluded"], 1)
        self.assertEqual(rep["by_skill"]["good-skill"]["verdict"], "KEEP")
        self.assertEqual(rep["by_skill"]["bad-skill"]["verdict"], "RETIRE_SKILL")
        self.assertGreater(rep["by_skill"]["bad-skill"]["completion"]["negative_flip_rate"], 0.5)
        self.assertLess(rep["by_skill"]["good-skill"]["economics"]["cst_delta_pct"], 0.0)


if __name__ == "__main__":
    unittest.main()
