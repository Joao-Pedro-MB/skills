"""Tests verifying the Monte Carlo proof that naive forking fails and the fixed protocol recovers truth."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PLUGIN_ROOT = Path(__file__).resolve().parent.parent
if str(PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(PLUGIN_ROOT))

from core.stats_and_judge import simulate_methodology


class TestMethodologySimulation(unittest.TestCase):
    def test_naive_fails_and_fixed_recovers_ground_truth(self) -> None:
        res = simulate_methodology(seed=2026)
        self.assertFalse(res["methodology_holds_as_naive"])

        # Scenario A: Shared-workspace contamination severely attenuates naive lift
        sc_a = res["scenario_a_workspace_interference"]
        self.assertLess(sc_a["naive_estimated_lift"], 0.15)
        self.assertAlmostEqual(sc_a["fixed_estimated_lift"], sc_a["true_lift"], delta=0.05)

        # Scenario B: Position bias + ignoring session clustering inflates naive false positive rate
        sc_b = res["scenario_b_position_bias_and_clustering"]
        self.assertGreater(sc_b["naive_false_positive_rate"], 0.50)
        self.assertLess(sc_b["fixed_false_positive_rate"], 0.20)

        # Scenario C: ATT vs ATE separation documented
        sc_c = res["scenario_c_att_vs_ate"]
        self.assertGreater(sc_c["att_on_triggered_turns"], sc_c["true_deployed_ate"])


if __name__ == "__main__":
    unittest.main()
