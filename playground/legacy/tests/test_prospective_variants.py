"""Analytic values and causal alignment for the prospective two-coordinate inputs."""
import unittest

import numpy as np

from playground.legacy.scripts.narrowband_sr.prospective_variants import CASES, _states


class ProspectiveVariantsTest(unittest.TestCase):
    def test_ramp_offsets_and_coordinates_with_median_ties(self):
        t = np.arange(141, dtype=float)
        offsets = np.array([1., -2., 4., 3., -1.])
        values = (5 + 2*t[:, None]) + offsets
        positions = np.array([[0, 2], [1, 1], [1, 1], [2, 0], [4, 3]])
        x, geometry = _states(values, positions)
        m = values.mean(axis=1)
        self.assertEqual(tuple(x), CASES)
        self.assertEqual(geometry["high_nodes_by_axis"], [2, 2])
        self.assertEqual(geometry["low_nodes_by_axis"], [3, 3])
        np.testing.assert_allclose(x["global_delay8"][:, 0], m)
        np.testing.assert_allclose(x["global_delay8"][:, 1], m[np.maximum(0, t.astype(int)-8)])
        np.testing.assert_allclose(x["population_moments"][:, 1], np.std(offsets))
        np.testing.assert_allclose(x["trailing_level_slope25"][24:, 0], m[12:-12])
        np.testing.assert_allclose(x["trailing_level_slope25"][24:, 1], 24.)
        np.testing.assert_allclose(x["trailing_level_slope25"][0], [m[0], 0.], atol=1e-12)
        expected = np.column_stack([
            values[:, positions[:, j] > 1].mean(axis=1) - values[:, positions[:, j] <= 1].mean(axis=1)
            for j in range(2)
        ])
        np.testing.assert_allclose(x["spatial_dipole_xy"], expected)

    def test_prefix_unchanged_by_tail_or_recording_length(self):
        rng = np.random.default_rng(184)
        original = rng.normal(size=(302, 13))
        positions = rng.normal(size=(13, 2))
        changed = original.copy()
        changed[181:] += rng.normal(1000, 34, changed[181:].shape)
        long, _ = _states(original, positions)
        altered, _ = _states(changed, positions)
        prefix, _ = _states(original[:181], positions)
        for name in CASES:
            np.testing.assert_allclose(long[name][:181], prefix[name], atol=1e-13)
            np.testing.assert_array_equal(long[name][:181], altered[name][:181])


if __name__ == "__main__":
    unittest.main()
