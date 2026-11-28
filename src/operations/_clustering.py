"""Greedy k-means++ seeding for many groups of long activity traces."""

import numpy as np
from sklearn.cluster import kmeans_plusplus
from sklearn.metrics.pairwise import euclidean_distances

from ..utils.cuda import device_matrix, try_cuda


def standardized_traces(cp, x):
    """Return standardized node traces in contiguous rows on the device."""
    z = cp.ascontiguousarray(device_matrix(cp, x).T)
    z -= z[:, :1].copy()
    z -= z.mean(axis=1, dtype=cp.float64)[:, None]
    sum_squares = cp.ReductionKernel(
        "T x", "float64 s", "(double)x * (double)x", "a + b", "s = a", "0",
        "dataevolve_trace_sum_squares")
    rms = cp.sqrt(sum_squares(z, axis=1) / len(x))
    z /= cp.where(rms == 0, 1, rms)[:, None]
    return z


def _squared_distances(cp, x):
    # Like sklearn, accumulate float32 input distances in float64.
    z = cp.asarray(x, dtype=cp.float64)
    norms = cp.einsum("ij,ij->i", z, z)
    distances = z @ z.T
    distances *= -2
    distances += norms[:, None]
    distances += norms
    cp.maximum(distances, 0, out=distances)
    cp.fill_diagonal(distances, 0)
    return distances.astype(x.dtype, copy=False).get()


def greedy_centers(x, n_clusters, *, random_state):
    """Reuse distances on sklearn's initialization subsample for greedy k-means++."""
    if len(x) > 4096:
        return kmeans_plusplus(x, n_clusters, random_state=random_state)[0]
    distances = try_cuda(_squared_distances, x)
    if distances is None:
        distances = euclidean_distances(x, squared=True)
    return x[_greedy_indices(distances, n_clusters, random_state)]


def _greedy_indices(distances, n_clusters, random_state):
    # sklearn uses unit sample weights and this same sequence of RNG draws.
    weights = np.ones(len(distances), dtype=distances.dtype)
    indices = np.empty(n_clusters, dtype=np.intp)
    indices[0] = random_state.choice(len(distances), p=weights / weights.sum())
    closest = distances[indices[0]]
    potential = closest @ weights
    trials = 2 + int(np.log(n_clusters))
    for i in range(1, n_clusters):
        draws = random_state.uniform(size=trials) * potential
        candidates = np.minimum(np.searchsorted(np.cumsum(closest), draws), len(distances) - 1)
        trial_distances = np.minimum(closest, distances[candidates])
        potentials = trial_distances @ weights
        best = potentials.argmin()
        indices[i] = candidates[best]
        closest, potential = trial_distances[best], potentials[best]
    return indices
