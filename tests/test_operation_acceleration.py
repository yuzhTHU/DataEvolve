import unittest
from unittest.mock import patch

import numpy as np
from scipy.ndimage import gaussian_filter1d
from sklearn.cluster import MiniBatchKMeans, kmeans_plusplus
from sklearn.decomposition import PCA

from src.operations import causal_narrowband, run_operation, zscore
from src.operations._accelerated import gaussian, randomized_pca, variance_pca
from src.operations._clustering import greedy_centers, standardized_traces
from src.operations._clustering_gpu import minibatch_labels
from src.operations._temporal_gpu import causal_filter, detrend, interpolate
from src.utils.cuda import try_cuda


class AcceleratedOperationTests(unittest.TestCase):
    def test_gpu_smoothing_and_pca_match_reference(self):
        # Keep the CUDA context out of the parent that forks search workers.
        def compare(x):
            smoothed = try_cuda(gaussian, x, 2.0)
            if smoothed is None:
                return False
            np.testing.assert_allclose(smoothed, gaussian_filter1d(x, 2.0, axis=0), atol=1e-6)
            traces = try_cuda(lambda cp, x: standardized_traces(cp, x).get(), x)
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

    def test_gpu_minibatch_preserves_labels_with_duplicates(self):
        def compare(x):
            labels = try_cuda(minibatch_labels, x, 32, 42)
            if labels is None:
                return False
            model = MiniBatchKMeans(n_clusters=32, n_init=3, random_state=42)
            np.testing.assert_array_equal(labels, model.fit_predict(zscore(x).T))
            return True

        x = np.random.default_rng(12).normal(size=(128, 1400)).astype(np.float32)
        x[:, 1200:] = x[:, :200]
        if not run_operation(compare, x, timeout=30):
            self.skipTest("CuPy device unavailable")

    def test_gpu_causal_filter_and_detrend_match_reference(self):
        def compare(x):
            exponent = -np.log(2.0) / 16 + 2j * np.pi / 32
            gain = -np.expm1(exponent.real)
            steady = (gain / -np.expm1(exponent))**3
            filtered = try_cuda(causal_filter, x, gain, np.exp(exponent), steady, 3)
            if filtered is None:
                return False
            np.testing.assert_allclose(filtered, causal_narrowband(x, 32, 16, stages=3), atol=1e-12)
            t = np.arange(len(x), dtype=float)
            for trend in (t, np.expm1(-t / 20), np.zeros(len(t))):
                design = np.column_stack((np.ones(len(t)), trend))
                expected = x - design @ np.linalg.lstsq(design, x, rcond=None)[0]
                np.testing.assert_allclose(try_cuda(detrend, x, design), expected, atol=1e-12)
            target = np.sort(np.r_[t, t[:-1] + 0.35])
            expected = np.column_stack([np.interp(target, t, col) for col in x.T])
            np.testing.assert_allclose(try_cuda(interpolate, x, t, target), expected, atol=1e-12)
            return True

        x = np.random.default_rng(27).standard_normal((768, 120)).astype(np.float32)
        if not run_operation(compare, x, timeout=30):
            self.skipTest("CuPy device unavailable")

    def test_gpu_randomized_pca_matches_sklearn(self):
        def compare(x):
            for matrix in (x, x.T):
                actual = try_cuda(randomized_pca, matrix, 24, 42)
                if actual is None:
                    return False
                expected = PCA(n_components=24, svd_solver="randomized", random_state=42).fit_transform(matrix)
                np.testing.assert_allclose(actual, expected, atol=4e-3, rtol=4e-3)
            return True

        x = np.random.default_rng(42).normal(size=(200, 1200)).astype(np.float32)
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
