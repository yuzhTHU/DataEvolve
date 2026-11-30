import unittest

import numpy as np

from src.metrics.revisit._resolution_audit import _assess_reveal, _forecast, hidden_resolution_audit
from src.metrics.revisit._resolution_ceiling import revisit_resolution_ceiling


class HiddenResolutionTest(unittest.TestCase):
    def setUp(self):
        self.block = 16
        self.x = np.tile(np.arange(4), 256)

    def test_verified_and_contradicted_hidden_refinements(self):
        for values, status in [([-4, -2, 2, 4], "supported"), ([-1, 1, -1, 1], "contradicted")]:
            y = np.take(values, self.x)
            audit = hidden_resolution_audit(self.x, y, block=self.block)
            self.assertEqual(audit["status"], status)
            self.assertEqual(audit["hidden_depth"], 2)
            row, = audit["tests"]
            np.testing.assert_allclose(row["hidden_bracket"], [1., 1.])
            self.assertEqual(audit["nominal_miss"], status == "contradicted")
            base = revisit_resolution_ceiling(self.x, y, block=self.block)
            self.assertAlmostEqual(audit["base_upper"], base["r2_upper"])

    def test_permuting_responses_inside_coarse_cells_changes_reveal_only(self):
        y = np.take([-1., 1., -1., 1.], self.x)
        observed = hidden_resolution_audit(self.x, y, block=self.block)["tests"][-1]
        starts = range(len(y)//2+self.block, len(y)-self.block+1, 2*self.block)
        for i, start in enumerate(starts):
            if i % 2:
                # Same means and second moments in every middle cell and time block.
                y[start:start+self.block] *= -1
        revised = hidden_resolution_audit(self.x, y, block=self.block)["tests"][-1]
        self.assertEqual(observed["forecast_point"], revised["forecast_point"])
        self.assertEqual(observed["forecast_upper"], revised["forecast_upper"])
        self.assertGreater(observed["hidden_bracket"][0] - revised["hidden_bracket"][0], .9)

    def test_paired_deletions_and_missing_cell_endpoints(self):
        # All fluctuations cancel in the paired contrast. Separate uncertainty
        # intervals for the three scales would lose this fact.
        z = np.array([0., .02, -.02, .03, -.03])
        def level(low, width, perturb):
            a = low + perturb*z
            return np.column_stack((a, a+width, np.ones_like(z)))
        coarse = level(.8, .03, 1)
        middle = level(.6, .02, 2)
        hidden = level(.3, .01, 3)
        variance = np.ones_like(z)
        forecast = _forecast(coarse, middle, variance)
        result = _assess_reveal(coarse, middle, hidden, variance, forecast, .95)
        # S_h in [.69,.70]; 2 S_m - S_c in [.56,.63].
        np.testing.assert_allclose(result["delta_bracket"], [.06, .14])
        self.assertAlmostEqual(result["delta_lower"], .06)
        self.assertAlmostEqual(result["delta_upper"], .14)
        self.assertTrue(result["point_miss"])
        self.assertEqual(result["status"], "contradicted")

    def test_absent_hidden_triple_abstains(self):
        binary = self.x % 2
        audit = hidden_resolution_audit(binary, np.sin(self.x), block=self.block)
        self.assertEqual(audit["tests"], [])
        self.assertEqual(audit["status"], "unavailable")
        self.assertIsNone(audit["point_miss"])
        self.assertEqual(audit["guarded_upper"], 1.)
        self.assertAlmostEqual(audit["base_upper"],
                               revisit_resolution_ceiling(binary, np.sin(self.x),
                                                          block=self.block)["r2_upper"])
