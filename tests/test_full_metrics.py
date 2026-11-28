import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree

from src.metrics import increment_r2, spectral_entropy, wayland
from src.metrics._analogues import analogue_neighbors


class FullMetricTests(unittest.TestCase):
    def test_pooled_spectrum_even_odd_and_dc(self):
        rng = np.random.default_rng(7)
        for length in (1, 2, 3, 255, 256):
            x = rng.normal(size=(length, 7))[:, ::2] + 1e10
            x[:, 0] = 2
            centered = x - x[0]
            centered -= centered.mean(axis=0)
            power = (abs(np.fft.rfft(centered, axis=0)[1:]) ** 2).sum(axis=1)
            if len(power) <= 1:
                expected = 0.0
            else:
                if length % 2 == 0:
                    power[-1] /= 2
                p = power / power.sum()
                expected = -(p * np.log2(p)).sum() / np.log2(len(p))
            self.assertAlmostEqual(spectral_entropy(x), expected, places=12)

    def test_wide_rank_matches_original_tree_on_tied_and_close_distances(self):
        rng = np.random.default_rng(4)
        x = rng.integers(-2, 3, (83, 20)).astype(float)
        queries = np.arange(0, len(x), 6)
        for data in (x, x % 2, np.tile(x[:3], (28, 1))[:83], 1e10 + x * 1e-4):
            for spacing in (None, 4):
                with self.subTest(spacing=spacing):
                    lib = np.arange(0, len(data), 1 if spacing is None else 2)
                    tree = cKDTree(data[lib])
                    expected = []
                    for t in queries:
                        count = 3 + 2*5 + 1 if spacing is None else 32
                        selected = []
                        for idx in np.atleast_1d(tree.query(data[t], k=count)[1]):
                            frame = lib[idx]
                            if abs(frame-t) <= 5:
                                continue
                            if spacing is None or all(abs(frame-i) > spacing for i in selected):
                                selected.append(frame)
                                if len(selected) == 3:
                                    break
                        expected.append(selected)
                    with patch("src.metrics._analogues.wide", return_value=True):
                        actual = analogue_neighbors(data, lib, queries, 3, 5, spacing)
                    np.testing.assert_array_equal(actual, expected)

    def test_undefined_and_nonfinite_inputs(self):
        x = np.ones((201, 5), dtype="f")
        self.assertEqual(spectral_entropy(x), 0.)
        self.assertTrue(np.isnan(increment_r2(x)))
        self.assertTrue(np.isnan(wayland(x)))
        for f in (spectral_entropy, increment_r2, wayland):
            for bad in (np.inf, np.nan, -np.inf):
                x[-1, -1] = bad
                with self.assertRaisesRegex(ValueError, "finite"):
                    f(x)

    def test_impossible_temporal_spacing(self):
        x = np.random.default_rng(5).normal(size=(70, 64))
        with patch("src.metrics._analogues.wide", return_value=True):
            with self.assertRaisesRegex(ValueError, "time-separated"):
                increment_r2(x, theiler=2, spacing=100, library_size=None, max_points=None)
