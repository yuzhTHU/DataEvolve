"""A fixed formula supplies a finite-sample floor and a separate block estimate."""

import unittest

import numpy as np
from scipy.stats import t

from src.metrics.predictability.achievable import formula_r2_bound


def pooled_r2(y, pred):
    return 1 - np.square(y - pred).sum() / np.square(y - y.mean(axis=0)).sum()


class AchievableR2Test(unittest.TestCase):
    def test_matches_explicit_delete_block_recentered_ratio_on_vector_targets(self):
        rng = np.random.default_rng(41)
        y = rng.normal(size=(54, 2)) * [1, 30]
        pred = y + rng.normal(size=y.shape) * [1, 10]
        result = formula_r2_bound(y, pred, block=4, run_lengths=[13, 0, 18, 4, 19])
        self.assertEqual(result["block_starts"], [0, 8, 16, 24, 35, 43])
        self.assertEqual(result["status"], "ok")
        blocks = np.asarray(result["block_starts"])[:, None] + np.arange(4)
        score = pooled_r2(y[blocks.ravel()], pred[blocks.ravel()])
        deleted = []
        for i in range(len(blocks)):
            keep = np.delete(blocks, i, axis=0).ravel()
            deleted.append(pooled_r2(y[keep], pred[keep]))
        se = np.std(deleted, ddof=1) * (len(blocks) - 1) / np.sqrt(len(blocks))
        self.assertAlmostEqual(result["empirical_r2"], pooled_r2(y, pred))
        self.assertAlmostEqual(result["audit_r2"], score)
        self.assertAlmostEqual(result["jackknife_se"], se)
        self.assertAlmostEqual(result["population_lower"], score - t.ppf(.95, 5) * se)

    def test_short_holdout_keeps_full_score_and_zero_variance_stays_undefined(self):
        y = np.arange(17.)
        short = formula_r2_bound(y, y, block=4, run_lengths=[5, 5, 7])
        self.assertEqual(short["empirical_r2"], 1.)
        self.assertIsNone(short["population_lower"])
        self.assertEqual(short["status"], "insufficient_blocks")
        flat = formula_r2_bound(np.ones(40), np.zeros(40), block=4)
        self.assertIsNone(flat["empirical_r2"])
        self.assertEqual(flat["status"], "zero_target_variance")
        exact = formula_r2_bound(y, y, block=2)
        self.assertEqual(exact["empirical_r2"], 1.)
        self.assertEqual(exact["status"], "no_observed_block_variation")

    def test_negative_scores_are_not_truncated_and_runs_must_align(self):
        y = np.random.default_rng(13).normal(size=128)
        bad = formula_r2_bound(y, np.full_like(y, 9), block=8)
        self.assertLess(bad["population_lower"], bad["audit_r2"])
        self.assertLess(bad["empirical_r2"], 0.)
        with self.assertRaisesRegex(ValueError, "run_lengths"):
            formula_r2_bound(y, y, block=8, run_lengths=[100, 27])
