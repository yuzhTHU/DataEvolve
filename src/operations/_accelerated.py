"""GPU implementations for independent Gaussian traces and wide variance-target PCA."""

import numpy as np

from ..utils.cuda import device_matrix


def gaussian(cp, x, sigma):
    from cupyx.scipy.ndimage import gaussian_filter1d
    return gaussian_filter1d(device_matrix(cp, x), sigma, axis=0, mode="reflect").get()


def variance_pca(cp, x, fraction):
    # The time Gram matrix has the same nonzero eigenvalues as X.T @ X.
    # Reuse device memory between the eigensolve and the sign calculation.
    pool = cp.cuda.MemoryPool()
    with cp.cuda.using_allocator(pool.malloc):
        z = device_matrix(cp, x)
        mean = z.mean(axis=0, dtype=cp.float64).astype(z.dtype)
        if not bool(cp.isfinite(mean).all()):
            raise ValueError("PCA requires finite input")
        z -= mean
        gram = z @ z.T
        del z
        pool.free_all_blocks()
        eigenvalues, vectors = cp.linalg.eigh(gram)
        del gram
        eigenvalues = np.maximum(eigenvalues.get()[::-1], 0)
        cumulative = np.cumsum(eigenvalues, dtype=float)
        if not np.isfinite(cumulative[-1]):
            return None
        if cumulative[-1] == 0:
            return np.zeros((len(x), 1), dtype=x.dtype)
        k = min(len(x), 1 + np.searchsorted(cumulative, fraction * cumulative[-1], side="right"))
        # Squaring the condition number loses weak directions. Use SVD when
        # the requested cutoff reaches the numerical noise floor of the Gram matrix.
        if eigenvalues[k - 1] <= 32 * np.finfo(x.dtype).eps * eigenvalues[0]:
            return None
        u = cp.ascontiguousarray(vectors[:, -k:][:, ::-1])
        del vectors
        pool.free_all_blocks()

        # sklearn orients each component by its largest absolute feature loading.
        z = device_matrix(cp, x)
        z -= mean
        peak = cp.zeros(k, dtype=z.dtype)
        columns = cp.arange(k)
        width = max(1, 8_000_000 // k)
        for first in range(0, x.shape[1], width):
            loadings = z[:, first:first + width].T @ u
            best = loadings[cp.abs(loadings).argmax(axis=0), columns]
            peak = cp.where(cp.abs(best) > cp.abs(peak), best, peak)
        scales = cp.asarray(np.sqrt(eigenvalues[:k])) * cp.where(peak < 0, -1, 1).astype(z.dtype)
        return (u * scales).get()
