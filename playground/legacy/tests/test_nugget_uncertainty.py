import unittest

import numpy as np
from scipy.stats import t

from playground.legacy.revisit._nugget import gather_shells
from playground.legacy.revisit._nugget_uncertainty import _interval, block_jackknife


class NuggetUncertaintyTest(unittest.TestCase):
    def test_mean_pseudovalues_reduce_to_block_mean_standard_error(self):
        group_means = np.array([1., 4., 3., 7., 3.])
        values = np.repeat(group_means, 12)
        weights = np.full(len(group_means), 1/len(group_means))
        left_out = [(values.sum()-12*mu)/(len(values)-12) for mu in group_means]
        result = _interval(values.mean(), left_out, weights, .95)
        se = np.std(group_means, ddof=1)/np.sqrt(len(group_means))
        self.assertAlmostEqual(result["se"], se)
        self.assertAlmostEqual(result["low"], values.mean()-t.ppf(.975, 4)*se)
        self.assertEqual(result["valid_replicates"], 5)
        self.assertEqual(_interval(1., [None, 0., 0., 0.], np.full(4,.25), .95)["high"], None)
        self.assertIsNone(_interval(1., [1.,1.], [.5,.5], .95)["low"])

    def test_joint_deletion_agrees_with_direct_pair_enumeration(self):
        rng = np.random.default_rng(57)
        n, block, group = 1003, 16, 128
        x = rng.normal(size=n)
        y = np.column_stack([x + rng.normal(size=n), .2*x**2])
        shells = gather_shells(x, y, n_anchors=48, block=block)
        out = block_jackknife(shells, y, group_frames=group, visits_per_fold=2)
        self.assertEqual(out["group_count"], 8)
        rep = out["replicates"][2]
        begin, stop = rep["start"], rep["stop"]
        self.assertEqual((begin, stop), (256,384))
        self.assertAlmostEqual(rep["fraction_deleted"], group/n)
        left = (np.arange(n)<begin) | (np.arange(n)>=stop)
        self.assertAlmostEqual(rep["variance"], np.var(y[left], axis=0).sum())
        intercepts, support = [], []
        for anchor in shells.anchor_index:
            if not left[anchor]:
                continue
            # Directly enumerate retained raw observations with both endpoint
            # exclusions and the original Theiler window and partner folds.
            shells_per_fold = [[] for _ in range(len(shells.bounds)-1)]
            for k, start in enumerate(shells.block_start):
                if begin <= start < stop or start-block <= anchor < start+2*block:
                    continue
                rows = np.arange(start,start+block)
                d = abs(x[rows]-x[anchor])/shells.state_rms
                bins = np.searchsorted(shells.bounds[1:], d, side="right")
                for j in np.unique(bins):
                    selected = bins==j
                    semivar = np.sum((y[rows[selected]]-y[anchor])**2, axis=1)/2
                    shells_per_fold[j].append((k%2,np.mean(d[selected]**2),np.mean(semivar)))
            for k in range(len(shells_per_fold)-2):
                shell_triplet = [np.asarray(a).reshape(-1,3) for a in shells_per_fold[k:k+3]]
                if all(np.min(np.bincount(a[:,0].astype(int), minlength=2)) >= 2 for a in shell_triplet):
                    data = np.array([a[:,1:].mean(axis=0) for a in shell_triplet])
                    line = np.linalg.lstsq(np.column_stack([np.ones(3),data[:,0]]), data[:,1], rcond=None)[0]
                    intercepts.append(line[0])
                    support.append(anchor)
                    break
        self.assertGreater(len(support), 20)
        self.assertEqual(rep["n_supported"], len(support))
        self.assertAlmostEqual(rep["noise"], np.mean(intercepts))
        self.assertAlmostEqual(rep["supported_variance"], np.var(y[support], axis=0).sum())
        self.assertAlmostEqual(rep["r2"], 1-rep["noise"]/rep["variance"])
        self.assertEqual(out["intervals"]["noise"]["status"], "ok")
        with self.assertRaisesRegex(ValueError, "multiple"):
            block_jackknife(shells, y, group_frames=111)


if __name__ == "__main__":
    unittest.main()
