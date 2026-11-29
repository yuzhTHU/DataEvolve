import unittest

import numpy as np

from src.core import BrainNeuronData
from src.evaluator import WeightedEvaluator
from src.metrics import state_increment_r2
from src.search.report import scoring_metrics


class StatePredictabilityTests(unittest.TestCase):
    def test_repeated_orbits_and_segment_boundary(self):
        phase = np.arange(31) / 31 * 2 * np.pi
        cycle = np.column_stack((np.cos(phase), np.sin(phase)))
        run = np.tile(cycle, (25, 1))
        x = np.concatenate((run, run + 500))
        data = BrainNeuronData.from_array(x).with_data(x, breaks=(len(run),))
        result = state_increment_r2(data, theiler=20, spacing=10, block_frames=100)
        self.assertAlmostEqual(result["r2"], 1.0)
        np.testing.assert_allclose(result["ci95"], [1, 1])
        self.assertLess(result["relative_median_radius"], 1e-12)

    def test_search_scores_the_same_estimate_over_all_segments(self):
        phase = np.arange(31) / 31 * 2 * np.pi
        run = np.tile(np.column_stack((np.cos(phase), np.sin(phase))), (30, 1))
        x = np.concatenate((run, run[::-1]))
        data = BrainNeuronData.from_array(x).with_data(x, breaks=(len(run),))
        target = scoring_metrics(4)["state_increment_r2"]
        evaluator = WeightedEvaluator(data, {"state_increment_r2": target}, metric_timeout=None)
        score, details = evaluator.evaluate(lambda x: x)
        self.assertAlmostEqual(score, state_increment_r2(data)["r2"])
        self.assertEqual(details["values"]["state_increment_r2"], score)
        self.assertEqual(details["shape"], [len(x), 2])

        mixed = WeightedEvaluator(data, {"state_increment_r2": target, "length": len}, metric_timeout=None)
        total, details = mixed.evaluate(lambda x: x)
        self.assertAlmostEqual(total, score + len(run))
        self.assertEqual(mixed.measured_metrics(details)["state_increment_r2"], score)

    def test_independent_states_explain_half_the_increment_variance(self):
        # In iid states, E[X(t+1) - X(t) | X(t)] = -X(t).
        x = np.random.default_rng(8).normal(size=6000)
        result = state_increment_r2(x, neighbors=16, theiler=24, spacing=8)
        self.assertAlmostEqual(result["r2"], 0.5, delta=0.08)
        lo, hi = result["ci95"]
        self.assertLess(lo, result["r2"])
        self.assertLess(result["r2"], hi)

    def test_too_few_blocks_and_zero_variance(self):
        x = np.tile(np.array([0.0, 1.0, -1.0]), 20)
        result = state_increment_r2(x, theiler=0, spacing=0, block_frames=40)
        self.assertAlmostEqual(result["r2"], 1.0)
        self.assertIsNone(result["ci95"])
        with self.assertRaisesRegex(ValueError, "增量总方差"):
            state_increment_r2(np.ones(80), theiler=0, spacing=0)
