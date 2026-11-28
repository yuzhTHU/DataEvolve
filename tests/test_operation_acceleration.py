import unittest
from unittest.mock import patch

import numpy as np
from scipy.ndimage import gaussian_filter1d
from sklearn.cluster import kmeans_plusplus
from sklearn.decomposition import PCA

from src.operations import run_operation, zscore
from src.operations._accelerated import gaussian, variance_pca
from src.operations._clustering import greedy_centers, standardized_traces
from src.utils.cuda import try_cuda


class AcceleratedOperationTests(unittest.TestCase):
    def test_gpu_smoothing_and_pca_match_reference(self):
        # Keep the CUDA context out of the parent that forks search workers.
        def compare(x):
            smoothed = try_cuda(gaussian, x, 2.0)
            if smoothed is None:
                return False
            np.testing.assert_allclose(smoothed, gaussian_filter1d(x, 2.0, axis=0), atol=1e-6)
            traces = try_cuda(standardized_traces, x)
            self.assertTrue(traces.flags.c_contiguous)
            np.testing.assert_allclose(traces, zscore(x).T, atol=1e-6)
            scores = try_cuda(variance_pca, x, 0.9)
            expected = PCA(n_components=0.9).fit_transform(x)
            np.testing.assert_allclose(scores, expected, atol=2e-3, rtol=2e-3)
            x[0, 1] = np.nan
            with self.assertRaisesRegex(ValueError, "finite"):
                try_cuda(variance_pca, x, 0.9)
            return True
        x = np.random.default_rng(27).standard_normal((32, 96)).astype(np.float32)
        if not run_operation(compare, x, timeout=30):
            self.skipTest("CuPy device unavailable")

    def test_seeds_match_sklearn_with_repeated_traces(self):
        rng = np.random.default_rng(11)
        for dtype in (np.float32, np.float64):
            x = rng.normal(size=(90, 48)).astype(dtype)
            x[70:] = x[:20]
            for seed in (17, 23):
                expected = kmeans_plusplus(x, 21, random_state=seed)[0]
                with patch("src.operations._clustering.try_cuda", return_value=None):
                    centers = greedy_centers(x, 21, random_state=np.random.RandomState(seed))
                np.testing.assert_array_equal(centers, expected)
