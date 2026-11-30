"""Finite-design RMS bounds against analytic projections on nested cells."""
import json
import unittest

import numpy as np

from playground.legacy.revisit import rms_ceiling


def calibration(budgets):
    # Square side lengths 1, 2, 4 give diameters sqrt(2), 2 sqrt(2), 4 sqrt(2).
    diameter = np.sqrt(2)
    return dict(status="ok", state_mean_raw=[0., 0.], state_rms=1., radius_raw=diameter,
                shell_profile=[dict(inner_rms=diameter * 2**j, fold_contrast_rms_over_sqrt2_raw=a)
                               for j, a in enumerate(budgets)])


class EpsilonRmsTest(unittest.TestCase):
    def setUp(self):
        self.x = np.column_stack([np.arange(.125, 4, .5), np.zeros(8)])
        self.fine = np.tile([-1., 1.], 4)
        self.medium = np.tile([-1., -1., 1., 1.], 2)
        self.coarse = np.repeat([-1., 1.], 4)
        self.y = 2 * self.fine + 2 * self.medium + 3 * self.coarse

    def check_interval(self, result, expected):
        self.assertEqual(result["status"], "ok")
        self.assertLessEqual(result["lower"], expected + 1e-12)
        self.assertGreaterEqual(result["upper"], expected - 1e-12)
        self.assertLess(result["gap"], 1e-8)
        json.dumps(result, allow_nan=False)

    def test_three_binding_budgets_and_witness(self):
        budgets = np.sqrt(np.cumsum(np.square([1., 1.5, 2.4])))
        fitted = self.fine + 1.5 * self.medium + 2.4 * self.coarse
        expected = 1 - (1 + .5**2 + .6**2) / 17
        # The independent detail shrinkages 1/2, 3/4, 4/5 imply positive
        # Lagrange multipliers for all three binding prefix constraints.
        result = rms_ceiling(self.x, self.y, calibration(budgets), fitted)
        self.check_interval(result, expected)
        self.assertTrue(result["witness_applicable"])
        self.assertAlmostEqual(result["max_ratio"], 1.)
        self.assertTrue(all(row["single_scale_upper"] > expected for row in result["per_scale"]))
        audit = rms_ceiling(self.x, self.y, calibration(budgets), self.y)
        self.assertFalse(audit["witness_applicable"])
        self.assertAlmostEqual(audit["max_ratio"], 2.)
        self.assertEqual(audit["upper"], result["upper"])

    def test_zero_budget_and_unconstrained_vector_component(self):
        vector_y = np.column_stack([self.y, self.coarse])
        feasible = np.column_stack([2 * self.medium + 3 * self.coarse, self.coarse])
        result = rms_ceiling(self.x, vector_y, calibration([0.]), feasible)
        self.check_interval(result, 1 - 4 / 18)
        self.assertTrue(result["witness_applicable"])
        invalid = rms_ceiling(self.x, vector_y, calibration([0.]), vector_y)
        self.assertFalse(invalid["witness_applicable"])
        self.assertIsNone(invalid["max_ratio"])  # No finite ratio at a zero budget.
        self.check_interval(invalid, 1 - 4 / 18)

    def test_duplicate_states_keep_irreducible_loss(self):
        x = np.repeat(self.x, 2, axis=0)
        signal = np.repeat(self.y, 2)
        y = signal + np.tile([-1., 1.], 8)
        result = rms_ceiling(x, y, calibration([100.]), signal)
        self.check_interval(result, 17 / 18)
        self.assertAlmostEqual(result["duplicate_loss_raw"], 1.)
        self.assertEqual(result["unique_states"], 8)
        self.assertTrue(result["witness_applicable"])
        invalid = rms_ceiling(x, y, calibration([100.]), y)
        self.assertFalse(invalid["witness_consistent_at_duplicate_states"])
        self.assertFalse(invalid["witness_applicable"])

    def test_missing_support_and_constant_response(self):
        for args in [(self.x, self.y, {"status": "unsupported", "reason": "training support"}),
                     (self.x, self.y, calibration([])),
                     (self.x, np.ones(8), calibration([1.]))]:
            with self.subTest():
                result = rms_ceiling(*args)
                self.assertEqual(result["status"], "unsupported")
                self.assertIsNone(result["upper"])
                self.assertIsNone(result["witness_applicable"])
