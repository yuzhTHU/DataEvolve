import unittest

import numpy as np

from src.metrics.revisit._prediction_witness import _fit_witness, _nearest_visits
from src.metrics.revisit import assess_revisit_ceiling


class PredictionWitnessTest(unittest.TestCase):
    def test_one_different_block_per_neighbor(self):
        x = np.arange(12.)[:, None]
        g = np.repeat(np.arange(4), 3)
        d, i = _nearest_visits(x, x, g, g)
        np.testing.assert_array_equal(np.sort(g[i], axis=1), np.tile(np.arange(4), (len(x), 1)))
        self.assertTrue(np.isinf(d[:, -1]).all())
        self.assertTrue(np.all(g[i[:, :-1]] != g[:, None]))

    def test_selection_is_independent_of_query_geometry(self):
        rng = np.random.default_rng(77)
        g = np.repeat(np.arange(10), 32)
        x = rng.normal(size=(len(g), 2))
        y = (3*x[:, 0]-x[:, 1])[:, None]
        a, first = _fit_witness(x, y, g, x[:17])
        _, second = _fit_witness(x, y, g, x[-8:]+5.)
        self.assertEqual(first, second)
        self.assertEqual(first["method"], "local_affine")
        np.testing.assert_allclose(a, y[:17], atol=1e-11)

    def test_joint_report_abstains_if_blocks_are_missing(self):
        report = assess_revisit_ceiling(np.arange(50), np.arange(50))
        self.assertEqual(report["status"], "unavailable")
        self.assertEqual(report["conservative_upper"], 1.)
        self.assertEqual(report["screened_upper"], 1.)
