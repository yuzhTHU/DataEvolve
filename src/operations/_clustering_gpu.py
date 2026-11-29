"""CUDA MiniBatchKMeans for unweighted activity traces."""

import logging

import numpy as np
from sklearn.cluster import kmeans_plusplus
from sklearn.cluster._kmeans import _labels_inertia
from threadpoolctl import threadpool_limits
from sklearn.utils import check_random_state

from ._clustering import _greedy_indices, _squared_distances, standardized_traces

logger = logging.getLogger(__name__)


def _assign(cp, x, centers):
    # The squared norm of x is constant across candidate centers.
    distances = x @ centers.T
    distances *= -2
    center_norms = cp.einsum("ij,ij->i", centers, centers)
    distances += center_norms
    labels = distances.argmin(axis=1, dtype=cp.int32)
    # A single near-tied label can change later low-count reassignments and RNG draws.
    # Use sklearn's original Lloyd chunks for assignments sensitive to roundoff.
    rows = cp.arange(len(x))
    best = distances[rows, labels]
    tolerance = 8 * np.finfo(x.dtype).eps * (cp.abs(best) + center_norms.max())
    nearby = distances <= (best + tolerance)[:, None]
    nearby[rows, labels] = False
    row, candidate = cp.nonzero(nearby)
    affected = np.empty(0, dtype=np.intp)
    if row.size > 4 * len(x):
        affected = np.unique(row.get() // 256)
    elif row.size:
        # Identical centers tie exactly. Keep their lowest index without copying
        # all the centers to the host in early minibatches with many duplicates.
        different = cp.empty(len(row), dtype=cp.bool_)
        for first in range(0, len(row), 256):
            subset = slice(first, first + 256)
            different[subset] = cp.any(centers[candidate[subset]] != centers[labels[row[subset]]], axis=1)
        cp.minimum.at(labels, row[~different], candidate[~different].astype(cp.int32))
        affected = np.unique(row[different].get() // 256)
    if len(affected):
        cpu_centers = centers.get()
        with threadpool_limits(limits=1, user_api="blas"):
            for chunk in affected:
                first = int(chunk) * 256
                sample = x[first:first + 256].get()
                weights = np.ones(len(sample), dtype=sample.dtype)
                labels[first:first + len(sample)] = cp.asarray(
                    _labels_inertia(sample, weights, cpu_centers, n_threads=1, return_inertia=False))
    return labels


def _inertia(cp, x, centers, labels):
    residual = x - centers[labels]
    return float(cp.einsum("ij,ij->", residual, residual))


def _update_kernel(cp):
    return cp.ElementwiseKernel(
        "raw T batch, raw int32 order, raw int32 offsets, raw T counts, int32 width",
        "T center",
        """
        int group = i / width;
        int feature = i % width;
        int first = offsets[group], stop = offsets[group + 1];
        if (stop > first) {
            T total = center * counts[group];
            for (int pos = first; pos < stop; ++pos) {
                total += batch[(long long) order[pos] * width + feature];
            }
            center = total * (T(1) / (counts[group] + (stop - first)));
        }
        """,
        "dataevolve_minibatch_centers",
        options=("--fmad=false",),
    )


def _initialize(cp, traces, n_groups, batch_size, rng):
    n_nodes = len(traces)
    init_size = min(n_nodes, 3 * max(batch_size, n_groups))
    validation = traces[rng.randint(0, n_nodes, init_size)]
    centers, best_inertia = None, np.inf
    for _ in range(3):
        subset = traces[rng.randint(0, n_nodes, init_size)] if init_size < n_nodes else traces
        if init_size <= 4096:
            distances = _squared_distances(cp, subset)
            selected = subset[_greedy_indices(distances, n_groups, rng)]
        else:
            initial, _ = kmeans_plusplus(subset.get(), n_groups, random_state=rng)
            selected = cp.asarray(initial)
        inertia = _inertia(cp, validation, selected, _assign(cp, validation, selected))
        if inertia < best_inertia:
            centers, best_inertia = selected, inertia
    return centers


def minibatch_labels(cp, x, n_groups, seed):
    """Fit sklearn's default unweighted MiniBatchKMeans schedule on the device."""
    logger.debug("CUDA MiniBatchKMeans standardizing %s", x.shape)
    traces = standardized_traces(cp, x)
    n_nodes, n_frames = traces.shape
    norms = cp.einsum("ij,ij->i", traces, traces)
    if not bool(cp.isfinite(norms).all()):
        raise ValueError("activity clustering requires finite input")
    if n_groups == 1 or not bool(norms.any()):
        return np.zeros(n_nodes, dtype=np.int32)
    batch_size = min(1024, n_nodes)
    rng = check_random_state(seed)
    centers = _initialize(cp, traces, n_groups, batch_size, rng)
    logger.debug("CUDA MiniBatchKMeans initialized %d centers", n_groups)
    update = _update_kernel(cp)
    counts = np.zeros(n_groups, dtype=x.dtype)
    probabilities = np.full(n_nodes, 1 / n_nodes, dtype=x.dtype)
    alpha = min(1, 2 * batch_size / (n_nodes + 1))
    since_reassign = no_improvement = 0
    smoothed_inertia, best_inertia = None, np.inf
    for step in range(100 * n_nodes // batch_size):
        batch = traces[rng.choice(n_nodes, batch_size, p=probabilities)]
        labels = _assign(cp, batch, centers)
        inertia = _inertia(cp, batch, centers, labels) / batch_size if step else 0
        labels = labels.get()
        sizes = np.bincount(labels, minlength=n_groups)
        offsets = np.r_[0, sizes.cumsum()].astype(np.int32)
        order = np.argsort(labels, kind="stable").astype(np.int32)
        update(batch, cp.asarray(order), cp.asarray(offsets), cp.asarray(counts), np.int32(n_frames), centers)

        since_reassign += batch_size
        reassign = (counts == 0).any() or since_reassign >= 10 * n_groups
        counts += sizes
        if reassign:
            since_reassign = 0
            small = counts < 0.01 * counts.max()
            if small.sum() > batch_size // 2:
                small[np.argsort(counts)[batch_size // 2:]] = False
            if small.any():
                replacements = rng.choice(batch_size, size=small.sum(), replace=False)
                centers[cp.asarray(np.flatnonzero(small))] = batch[replacements]
                counts[small] = counts[~small].min()

        if step == 0:
            continue
        smoothed_inertia = inertia if smoothed_inertia is None else (1 - alpha) * smoothed_inertia + alpha * inertia
        if smoothed_inertia < best_inertia:
            best_inertia, no_improvement = smoothed_inertia, 0
        else:
            no_improvement += 1
            if no_improvement == 10:
                break
    logger.debug("CUDA MiniBatchKMeans converged after %d minibatches", step + 1)
    labels = np.empty(n_nodes, dtype=np.int32)
    for first in range(0, n_nodes, 4096):
        rows = traces[first:first + 4096]
        labels[first:first + len(rows)] = _assign(cp, rows, centers).get()
    return labels
