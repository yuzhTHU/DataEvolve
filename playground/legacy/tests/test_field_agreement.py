import unittest

import numpy as np

from playground.legacy.revisit._agreement import agreement_local_trend, field_agreement


class TestFieldAgreement(unittest.TestCase):
    def setUp(self):
        # A dense repeat of the same set of states in all four equal quarters.
        grid = np.linspace(-2., 2., 17)
        self.x = np.tile(grid, 32)[:, None]
        self.y = np.column_stack((3*self.x[:, 0] + 1, -2*self.x[:, 0]))
        self.query = np.array([[-1.25], [.75], [100.]])
        self.block = 8

    def test_stable_and_uncovered_query(self):
        w, k = field_agreement(self.x, self.y, self.query, block=self.block)
        np.testing.assert_allclose(w, [1., 1., 0.], atol=1e-12)
        np.testing.assert_array_equal(k, [4, 4, 0])
        out = agreement_local_trend(self.x, self.y, self.query, block=self.block)
        self.assertAlmostEqual(out["global_weight"], 1., places=10)
        np.testing.assert_allclose(out["weight"], w, atol=1e-12)
        np.testing.assert_allclose(out["gated_prediction"][:2], out["raw_prediction"][:2], atol=1e-12)
        np.testing.assert_allclose(out["gated_prediction"][2], self.y.mean(axis=0))

    def test_opposite_slopes_with_equal_support(self):
        signs = np.repeat([1., -1., 1., -1.], len(self.x)//4)
        w, k = field_agreement(self.x, signs[:, None]*self.x, self.query[:2], block=self.block)
        np.testing.assert_allclose(w, [0., 0.])
        np.testing.assert_array_equal(k, [4, 4])

    def test_original_time_indices_and_trim_after_deletion(self):
        t = np.arange(len(self.x))
        quarter = len(self.x)//4
        keep = (t < quarter) | (t >= 2*quarter)
        keep[7:12] = False
        received_times = []

        def record_training_rows(xp, yp, xq):
            received_times.append(yp[:, 0].astype(int))
            return np.full((len(xq), 1), yp.mean()), {}

        _, count = field_agreement(self.x[keep], t[keep], self.query[:2], block=self.block,
                                   pilot_time=t[keep], pilot_length=len(t), local_fit=record_training_rows)
        self.assertEqual(len(received_times), 3)
        d = self.block//2
        expected = [(0, quarter-d), (2*quarter+d, 3*quarter-d), (3*quarter+d, 4*quarter)]
        for received, (left, right) in zip(received_times, expected):
            np.testing.assert_array_equal(received, t[keep & (t >= left) & (t < right)])
        np.testing.assert_array_equal(count, [3, 3])
        result = agreement_local_trend(self.x[keep], self.y[keep], self.query, block=self.block,
                                       pilot_time=t[keep], pilot_length=len(t))
        np.testing.assert_array_equal(result["fold_count"], [3, 3, 0])
        self.assertTrue(np.isfinite(result["weight"]).all())
        with self.assertRaises(ValueError):
            field_agreement(self.x[keep], self.y[keep], self.query, pilot_time=t[keep][::-1],
                            pilot_length=len(t))


if __name__ == "__main__":
    unittest.main()
