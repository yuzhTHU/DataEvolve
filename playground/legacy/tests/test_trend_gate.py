"""Recovery, temporal separation and local evidence for the trend shrinkage rule."""
import unittest

import numpy as np

from playground.legacy.revisit._trend_gate import _fold_moments, _weight, gated_local_trend


class TestTrendGate(unittest.TestCase):
    def test_reproducible_linear_field_retained_and_far_query_suppressed(self):
        # Repeated nearby states are distributed through every validation fold.
        rng = np.random.default_rng(2026)
        x = rng.uniform(-1, 1, (1600, 2))
        y = np.column_stack((x[:, 0] + .4*x[:, 1], 3*x[:, 1]))
        q = np.array([[.1, .2], [100., 100.], [.1, .2]])
        ans = gated_local_trend(x, y, q, block=30)
        self.assertAlmostEqual(ans["global_weight"], 1., places=10)
        self.assertEqual(ans["fold_count"][0], 4)
        self.assertAlmostEqual(ans["weight"][0], ans["overlap"][0], places=10)
        self.assertGreater(ans["weight"][0], .8)
        self.assertEqual(ans["weight"][1], 0.)
        np.testing.assert_allclose(ans["gated_prediction"][1], y.mean(axis=0))
        np.testing.assert_allclose(ans["gated_prediction"][2], ans["gated_prediction"][0])

    def test_time_varying_sign_fails_cross_validation(self):
        # Each contiguous time fold has the same state distribution but an
        # opposite slope to the pooled other three folds.
        rng = np.random.default_rng(31)
        n_fold = 320
        x = np.tile(rng.normal(size=(n_fold, 1)), (4, 1))
        sign = np.repeat([1, -1, 1, -1], n_fold)
        y = sign[:, None] * x
        # Equal-weight affine predictor across training rows simplifies this
        # exact sign-reversal control. Geometric validation is unchanged.
        def affine(a, b, q):
            design = np.column_stack((np.ones(len(a)), a))
            m = np.linalg.lstsq(design, b, rcond=None)[0]
            return m[:1] + q @ m[1:], {}
        a = gated_local_trend(x, y, np.array([[-1.],[1.]]), block=16, local_fit=affine)
        np.testing.assert_array_equal(a["weight"], [0., 0.])
        self.assertEqual(a["global_weight"], 0.)

    def test_delete_group_does_not_join_separated_times(self):
        original = np.arange(200)
        times = original[(original < 22) | (original >= 48)]
        x = np.column_stack((times, times % 13))
        y = np.column_stack((times % 5, np.cos(times)))
        train_calls = []
        def mock(train, target, query):
            train_calls.append((train[:, 0], query[:, 0]))
            return np.broadcast_to(target.mean(axis=0), (len(query), 2)), {}
        gated_local_trend(x, y, x[:2], pilot_time=times, pilot_length=200, block=10,
                          local_fit=mock)
        self.assertEqual(len(train_calls), 5)
        for fold, (train, check) in enumerate(train_calls[1:]):
            lo, hi = 50*fold, 50*(fold+1)
            np.testing.assert_array_equal(check, times[(times>=lo) & (times<hi)])
            np.testing.assert_array_equal(train, times[(times<lo-10) | (times>=hi+10)])

    def test_block_weight_and_one_standard_error(self):
        # sqrt(9)=3 validation neighbours, all identical in distance/kernel
        # weight; two are in block zero and one in block one.
        x = np.array([0., 0., 4., 0., 5., 6., 7., 8., 9.])[:, None]
        num = np.array([2., 4., 0., 9., 0., 0., 0., 0., 0.])
        n, d, ov, ok = _fold_moments(x, np.arange(9), num, np.ones(9),
                                      np.ones(9), [[0.]], 3, 0)
        self.assertTrue(ok[0])
        self.assertAlmostEqual(n[0], 6.)
        self.assertAlmostEqual(d[0], 1.)
        self.assertAlmostEqual(ov[0], 1.)
        num = np.array([1., .8, .4, -.2])[:,None]
        den = np.ones_like(num)
        w, w0, _, _ = _weight(num, den, den, den.astype(bool))
        self.assertAlmostEqual(w0[0], .5)
        self.assertAlmostEqual(w[0], .5 - np.std(num, ddof=1)/2)
