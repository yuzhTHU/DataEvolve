import unittest

import numpy as np

from playground.legacy.revisit._nugget import fit_shells, gather_shells
from playground.legacy.revisit._trend_gate_uncertainty import trend_gate_jackknife


class TestTrendGateUncertainty(unittest.TestCase):
    def test_delete_group_refits_the_pilot_and_masks_both_pair_ends(self):
        rng = np.random.default_rng(2432)
        x = rng.uniform(-1, 1, (1024, 1))
        y = (2 + np.sin(np.arange(len(x)) / 90))[:, None] + x + rng.normal(size=x.shape)
        parts = ((0, 504), (520, 1024))
        calls = []

        def gate(xp, yp, xq, *, pilot_time, pilot_length, block):
            # Distinct pilot subsamples give different fields and shrinkage.
            calls.append(pilot_time.copy())
            pred = yp.mean() * xq
            w = .5 + .1 * np.tanh(yp.mean()) * xq[:, 0]
            return dict(raw_prediction=pred, gated_prediction=w[:, None] * pred, weight=w)

        args = dict(parts=parts, block=8, n_anchors=48, group_frames=128, visits_per_fold=2)
        out = trend_gate_jackknife(x, y, gate_fit=gate, **args)
        self.assertEqual(out["group_count"], 8)
        self.assertEqual(len(calls), 10)
        self.assertTrue(any(np.any(np.diff(c) == 129) for c in calls))
        self.assertEqual(out["intervals"]["gated_minus_raw"]["valid_replicates"], 8)
        for group in (1, 5):
            rep = out["replicates"][group]
            left, right = rep["start"], rep["stop"]
            mask = (np.arange(len(y)) < left) | (np.arange(len(y)) >= right)
            variance = y[mask].var()
            self.assertAlmostEqual(rep["variance"], variance)
            handled = {"raw": [], "full": [], "gated": []}
            for i, (a, b) in enumerate(parts):
                c, d = parts[1-i]
                mean = np.mean(y[c:d][mask[c:d]])
                pred = mean*x[a:b]
                weight = .5 + .1*np.tanh(mean)*x[a:b]
                for name, yf in (("raw", y[a:b]), ("full", y[a:b]-pred), ("gated", y[a:b]-pred*weight)):
                    cache = gather_shells(x[a:b], yf, n_anchors=48, block=8)
                    # Check every frame of a retained block, not just its start.
                    block_is_retained = np.array([mask[a+s:a+s+8].all() for s in cache.block_start])
                    fit = fit_shells(cache, visits_per_fold=2, anchor_keep=mask[a+cache.anchor_index],
                                     partner_weights=block_is_retained)
                    handled[name].extend(fit["intercept"][fit["support"]])
            for name, values in handled.items():
                expected_r2 = 1 - np.mean(values) / variance
                self.assertAlmostEqual(rep[name + "_r2"], expected_r2)
            self.assertAlmostEqual(rep["gated_minus_raw"], rep["gated_r2"] - rep["raw_r2"])

    def test_default_gate_runs_through_an_entire_deleted_validation_fold(self):
        rng = np.random.default_rng(1103)
        x = rng.normal(size=(1040, 2))
        y = x + .3*rng.normal(size=x.shape)
        out = trend_gate_jackknife(x, y, parts=((0, 512), (528, 1040)), block=8,
                                   n_anchors=32, group_frames=128, visits_per_fold=2)
        self.assertEqual(out["group_count"], 8)
        self.assertEqual(out["intervals"]["gated_r2"]["status"], "ok")
        for rep in out["replicates"]:
            self.assertGreaterEqual(rep["mean_gate"], 0.)
            self.assertLessEqual(rep["mean_gate"], 1.)
            self.assertTrue(np.isfinite(rep["gated_noise"]))

    def test_constant_gate_gives_paired_zero_difference(self):
        rng = np.random.default_rng(72)
        x = rng.normal(size=(1024, 1))
        y = x + rng.normal(size=x.shape)

        def identity_gate(xp, yp, xq, **kw):
            return dict(raw_prediction=xq, gated_prediction=xq, weight=np.ones(len(xq)))

        out = trend_gate_jackknife(x, y, gate_fit=identity_gate, block=8, group_frames=128,
                                   n_anchors=48, visits_per_fold=2)
        self.assertEqual(out["intervals"]["gated_minus_full"]["low"], 0.)
        self.assertEqual(out["intervals"]["gated_minus_full"]["high"], 0.)
        self.assertTrue(all(r["gated_minus_full"] == 0. for r in out["replicates"]))


if __name__ == "__main__":
    unittest.main()
