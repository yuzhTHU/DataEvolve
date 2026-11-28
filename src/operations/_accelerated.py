"""GPU implementations for independent Gaussian traces and wide variance-target PCA."""

import numpy as np
from scipy.linalg import svd
from sklearn.utils import check_random_state

from ..utils.cuda import device_matrix
from ._timeout import allocate_output


def gaussian(cp, x, sigma):
    from cupyx.scipy.ndimage import gaussian_filter1d
    filtered = gaussian_filter1d(device_matrix(cp, x), sigma, axis=0, mode="reflect")
    result = allocate_output(x.shape, x.dtype)
    rows = max(1, 16_000_000 // x.shape[1])
    for first in range(0, len(x), rows):
        cp.ascontiguousarray(filtered[first:first + rows]).get(out=result[first:first + rows])
    return result


def randomized_pca(cp, x, components, seed):
    from cupyx.scipy.linalg import lu

    values = device_matrix(cp, x)
    mean = values.mean(axis=0, dtype=cp.float64).astype(values.dtype)
    if not bool(cp.isfinite(mean).all()):
        raise ValueError("PCA requires finite input")
    values -= mean
    transpose = x.shape[0] < x.shape[1]
    a = values.T if transpose else values
    rng = check_random_state(seed)
    q = cp.asarray(rng.normal(size=(a.shape[1], components + 10)).astype(x.dtype))
    iterations = 7 if components < 0.1 * min(x.shape) else 4
    for _ in range(iterations):
        q, _ = lu(a @ q, permute_l=True, overwrite_a=True, check_finite=False)
        q, _ = lu(a.T @ q, permute_l=True, overwrite_a=True, check_finite=False)
    q, _ = cp.linalg.qr(a @ q, mode="reduced")
    # A thin LAPACK SVD matches sklearn's randomized solver after projection.
    u, singular, vt = svd((q.T @ a).get(), full_matrices=False, check_finite=False)
    if transpose:
        scores = cp.asarray(vt[:components].T)
        loadings = (q @ cp.asarray(u[:, :components])).T
    else:
        scores = q @ cp.asarray(u[:, :components])
        loadings = cp.asarray(vt[:components])
    peak = loadings[cp.arange(components), cp.abs(loadings).argmax(axis=1)]
    signs = cp.where(peak < 0, -1, 1).astype(x.dtype)
    return (scores * (cp.asarray(singular[:components]) * signs)).get()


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
