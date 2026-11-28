import unittest

import numpy as np

from src.metrics import kaplan_glass
from src.metrics._kaplan_glass import wide_score


class WideKaplanGlassTest(unittest.TestCase):
    def test_matches_direct_grid_for_repeated_and_incomplete_visits(self):
        rng = np.random.default_rng(23)
        patterns = rng.normal(size=(7, 263)).astype(np.float32)
        indices = rng.integers(0, len(patterns), size=80)
        # Consecutive frames can move within a box; the end visits are incomplete.
        data = np.repeat(patterns[indices], 2, axis=0)
        data[1::2] += rng.normal(scale=0.001, size=data[1::2].shape)
        for x in (data, data[::-1, ::2], np.ones_like(data), patterns):
            for bins, visits in ((2, 2), (4, 3), (8, 5)):
                expected = kaplan_glass(x, bins=bins, min_visits=visits)
                with self.subTest(shape=x.shape, bins=bins, visits=visits):
                    np.testing.assert_allclose(wide_score(x, bins, visits), expected, atol=1e-13)
        self.assertTrue(np.isfinite(kaplan_glass(data)))

    def test_separate_visits_inside_a_single_projected_run(self):
        x = np.zeros((40, 257))
        # The first projection skips column 1, where the trajectory repeatedly changes boxes.
        x[:, 1] = np.tile([0, 1, 2, 3, 2, 1, 0, -1], 5)
        expected = kaplan_glass(x, bins=4)
        self.assertTrue(np.isfinite(expected))
        self.assertAlmostEqual(wide_score(x, 4, 2), expected)

    def test_nonfinite_in_unprojected_coordinate_is_rejected(self):
        x = np.zeros((40, 257), dtype=np.float32)
        x[-1, 1] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            wide_score(x, 4, 2)
