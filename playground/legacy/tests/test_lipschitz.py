"""Check empirical slope bounds against analytically known optima."""

import unittest

import numpy as np

from playground.legacy.revisit.lipschitz import lipschitz_slope_interval


class LipschitzSlopeTest(unittest.TestCase):
    def check_optimum(self, x, y, target, expected):
        result = lipschitz_slope_interval(x, y, target)
        self.assertLessEqual(result["lower"], expected + 1e-12)
        self.assertGreaterEqual(result["upper"], expected - 1e-12)
        self.assertLess(result["upper"] - result["lower"], 5e-5)

    def test_affine_vector_response_and_endpoints(self):
        x = np.array([-2., 0., 3., 4.])
        y = np.column_stack((3*x + 8, 2*x - 9))
        for target in (0., .55, np.nextafter(1., 0.), 1.):
            with self.subTest(target=target):
                self.check_optimum(x, y, target, 1 - np.sqrt(1 - target))

    def test_symmetric_three_point_turn(self):
        # The optimal centered fit is a contraction of these labels by symmetry.
        # Their largest pair slope in RMS units is sqrt(3).
        self.check_optimum([-1, 0, 1], [1, -2, 1], .55,
                           np.sqrt(3) * (1 - np.sqrt(.45)))

    def test_conflicting_replicates(self):
        # Four units of within-state SSE are unavoidable out of eight total.
        x, y = [0, 0, 1, 1], [-1, 1, 1, 3]
        self.check_optimum(x, y, .5, 1 / np.sqrt(2))
        self.check_optimum(x, y, .375, 1 / np.sqrt(8))
        with self.assertRaises(ValueError):
            lipschitz_slope_interval(x, y, .6)

    def test_perfect_fit_with_almost_equal_replicate_labels(self):
        with self.assertRaises(ValueError):
            lipschitz_slope_interval([0, 0, 1], [0, 1e-10, 1], 1.)
