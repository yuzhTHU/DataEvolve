from dataclasses import replace
import unittest

import numpy as np

from playground.legacy.revisit._nugget import fit_shells, gather_shells, shell_profile


class RevisitNuggetTest(unittest.TestCase):
    def test_counts_match_explicit_temporally_separated_pairs(self):
        x = np.sin(np.arange(34, dtype=float))
        y = np.column_stack((x, 2*x))
        cache = gather_shells(x, y, block=2, n_anchors=len(x))
        for i in (0, 3, 4, 11, 19, 31):
            for b, start in enumerate(cache.block_start):
                keep = (i < start-2 or i >= start+4)
                partner = np.arange(start, start+2) if keep else np.array([], int)
                d = abs(x[i]-x[partner])/cache.state_rms
                expected = .5*np.sum((y[i]-y[partner])**2, axis=1)
                for j, (left, right) in enumerate(zip(cache.bounds, cache.bounds[1:])):
                    ok = (left <= d) & (d < right)
                    self.assertEqual(cache.count[i, b, j], ok.sum())
                    self.assertAlmostEqual(cache.sum_semivariance[i, b, j], expected[ok].sum())
                    self.assertAlmostEqual(cache.sum_distance[i, b, j], d[ok].sum())
                    self.assertAlmostEqual(cache.sum_squared_distance[i, b, j], (d[ok]**2).sum())

    def test_local_quadratic_and_untrimmed_intercepts(self):
        rng = np.random.default_rng(318)
        x = rng.normal(size=4096)
        y = np.column_stack((3*x + .4, -x))
        cache = gather_shells(x, y, block=32, n_anchors=128)
        fit = fit_shells(cache)
        self.assertGreater(fit["coverage"], .95)
        # With a 1D state and affine vector response the identity holds exactly
        # for each single pair at its own distance, including at the boundaries.
        np.testing.assert_allclose(fit["slope"][fit["support"]], 5*cache.state_rms**2, rtol=1e-12)
        self.assertAlmostEqual(fit["noise"], 0., places=12)
        # Inject zero-mean local intercept offsets in the cached shell totals
        # to check that negatives aren't clamped before anchor averaging.
        offsets = np.linspace(-.25, .25, len(cache.anchor_index))
        modified = replace(cache, sum_semivariance=cache.sum_semivariance + cache.count*offsets[:, None, None])
        shifted = fit_shells(modified)
        np.testing.assert_allclose(shifted["intercept"][shifted["support"]], offsets[shifted["support"]], atol=1e-12)
        self.assertAlmostEqual(shifted["noise"], offsets[shifted["support"]].mean())

    def test_formal_smooth_counterexamples_with_supported_shells(self):
        # A single anchor at zero and many separated visits to each radius.
        partners = [1., -1., np.sqrt(2), -np.sqrt(2), 2., -2.]
        x = np.r_[0., np.tile(partners, 128)]
        for y, expected in [(x**2, -2.5), (x*(3-x**2), 1.5)]:
            with self.subTest(expected=expected):
                shells = gather_shells(x, y, block=8, n_anchors=1)
                fit = fit_shells(shells)
                self.assertTrue(fit["support"][0])
                np.testing.assert_allclose(fit["predictor"][0]*shells.state_rms**2, [1, 2, 4])
                self.assertAlmostEqual(fit["noise"], expected)

    def test_sparse_visits_and_reuse_of_frozen_shells(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=3072)
        y = rng.normal(size=len(x))
        cache = gather_shells(x, y, block=48, n_anchors=127)
        fit = fit_shells(cache, skip=1)
        reused = fit_shells(cache, start_shell=fit["start_shell"])
        np.testing.assert_allclose(fit["intercept"], reused["intercept"], equal_nan=True)
        visit0 = (cache.fold == 0).astype(float)
        gone = fit_shells(cache, partner_weights=visit0)
        self.assertFalse(gone["support"].any())
        self.assertTrue(np.isnan(gone["noise"]))
        profile = shell_profile(cache)
        for j, info in enumerate(profile):
            ids = cache.count[:, :, j] > 0
            supported = np.minimum(ids[:, cache.fold==0].sum(axis=1), ids[:, cache.fold==1].sum(axis=1)) >= 4
            self.assertEqual(info["anchors"], int(supported.sum()))
            if not supported.any():
                continue
            balanced = []
            for i in np.flatnonzero(supported):
                means = cache.sum_semivariance[i, ids[i], j] / cache.count[i, ids[i], j]
                balanced.append(means.mean())
            self.assertAlmostEqual(info["semivariance"], np.mean(balanced))
