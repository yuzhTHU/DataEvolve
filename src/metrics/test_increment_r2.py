"""Check centered increment prediction against a direct time-separated search."""

import unittest

import numpy as np

from .neighbors import increment_r2


class IncrementR2Test(unittest.TestCase):
    def test_matches_direct_search(self):
        rng = np.random.default_rng(12)
        x = np.cumsum(rng.normal(loc=[0.8, -0.3], size=(95, 2)), axis=0)
        increments = np.diff(x, axis=0)
        library = np.rint(np.linspace(0, len(increments)-1, 43)).astype(int)
        queries = np.rint(np.linspace(0, len(increments)-1, 31)).astype(int)
        predicted = []
        for t in queries:
            ranked = library[np.argsort(np.linalg.norm(x[library]-x[t], axis=1))]
            picks = []
            for j in ranked:
                if abs(t-j) > 5 and all(abs(i-j) > 3 for i in picks):
                    picks.append(j)
                    if len(picks) == 3:
                        break
            predicted.append(increments[picks].mean(axis=0))
        actual = increments[queries]
        expected = 1 - np.square(actual-predicted).sum()/np.square(actual-actual.mean(axis=0)).sum()
        self.assertAlmostEqual(increment_r2(x, neighbors=3, theiler=5, spacing=3,
                                            library_size=43, max_points=31), expected)

    def test_constant_increments_are_undefined(self):
        self.assertTrue(np.isnan(increment_r2(np.arange(500.0))))
