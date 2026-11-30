import unittest

import numpy as np

from playground.legacy.revisit._support import _radius_means, query_support


class EpsilonSupportTest(unittest.TestCase):
    def test_later_query_counts_block_visits_and_weights_blocks_equally(self):
        # Retain [0,2), [4,6), [8,10), [12,14), alternating between folds.
        # Samples 2,3 match the first query but lie in a gap.
        x = np.full((16, 1), 100.)
        x[[0, 1, 2, 3, 4, 8, 12, 13]] = 0.
        x[9] = 2.
        y = np.arange(16.)
        mask, prediction, counts = query_support(
            x, y, np.array([0., 2., 15.]), .1, block=2, visits_per_fold=2
        )
        np.testing.assert_array_equal(counts, [[2, 2], [1, 0], [0, 0]])
        np.testing.assert_array_equal(mask, [True, False, False])
        # The four visited block means at x=0 are 0.5, 4, 8, and 12.5.
        np.testing.assert_allclose(prediction[:, 0], [6.25, y.mean(), y.mean()])

    def test_training_queries_exclude_blocks_within_temporal_gap(self):
        # Every state matches. Moving the anchor from time 3 to 4 makes the
        # block [0,2) eligible as its nearest sample is then 3 frames away.
        x = np.zeros((18, 1))
        y = np.arange(18.)[:, None]
        means, counts, starts = _radius_means(
            x, y, np.array([3, 4]), np.array([.1]), block=2
        )
        np.testing.assert_array_equal(starts, [0, 4, 8, 12, 16])
        np.testing.assert_array_equal(counts[0], [[2, 1], [3, 1]])
        np.testing.assert_allclose(means[0, :, :, 0], [[12.5, 12.5], [8.5, 12.5]])
