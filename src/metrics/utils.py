"""Array, grid and time-separated neighbor utilities for the metrics package."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np
from scipy.spatial import cKDTree


def matrix(data):
    x = np.asarray(data)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or 0 in x.shape or x.dtype.kind not in "biuf":
        raise ValueError("expected finite data of shape (time, variables)")
    return x


def series(data):
    x = matrix(data)
    if not np.isfinite(x).all():
        raise ValueError("expected finite data of shape (time, variables)")
    return np.asarray(x, dtype=float)


def finite_matrix(data):
    """Validate a large matrix in bounded row blocks and preserve its native dtype."""
    x = matrix(data)
    if x.nbytes < 32_000_000:
        valid = np.isfinite(x).all()
    else:
        blocks = np.array_split(x, min(len(x), max(8, (x.nbytes + 15_999_999) // 16_000_000)))
        with ThreadPoolExecutor(8) as pool:
            valid = all(pool.map(lambda b: np.isfinite(b).all(), blocks))
    if not valid:
        raise ValueError("expected finite data of shape (time, variables)")
    return x


def scalar_input(metric, data):
    """Keep native dtype for metrics that validate it directly; otherwise use float64."""
    base = metric.func if isinstance(metric, partial) else metric
    if getattr(base, "accepts_native_matrix", False) or getattr(base, "accepts_recording", False):
        return metric(data)
    return metric(series(data))


def integer(value, name, minimum=1):
    if not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def positive(value, name):
    if not np.isscalar(value) or not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return float(value)


def lagged(data, lag):
    x = series(data)
    lag = integer(lag, "lag")
    if len(x) <= lag:
        raise ValueError("lag must be shorter than the segment")
    return x[:-lag], x[lag:]


def grid(x, bins):
    bins = integer(bins, "bins", 2)
    origin = x.min(axis=0)
    span = x.max(axis=0) - origin
    width = np.where(span > 0, span, 1.0) / bins
    boxes = np.minimum(np.floor((x - origin) / width), bins - 1).astype(np.int64)
    return boxes, origin, width


def symbols(x, bins):
    boxes, _, _ = grid(x, bins)
    return np.unique(boxes, axis=0, return_inverse=True)[1].reshape(-1)


def centers(n, k, theiler, max_points):
    k = integer(k, "neighbors")
    w = integer(theiler, "theiler", 0)
    ids = np.arange(n)
    eligible = np.maximum(ids - w, 0) + np.maximum(n - 1 - ids - w, 0)
    ids = ids[eligible >= k]
    if not len(ids):
        raise ValueError("too few time-separated neighbors for these parameters")
    if max_points is not None and len(ids) > integer(max_points, "max_points"):
        ids = np.sort(np.random.default_rng(0).choice(ids, max_points, replace=False))
    return ids


def time_neighbors(x, k, theiler, max_points):
    ids = centers(len(x), k, theiler, max_points)
    tree = cKDTree(x)
    # At most 2*theiler+1 candidates can be excluded for a reference frame.
    count = min(len(x), k + 2 * theiler + 1)
    near = np.empty((len(ids), k), dtype=int)
    for row, i in enumerate(ids):
        candidates = np.atleast_1d(tree.query(x[i], k=count)[1])
        near[row] = candidates[np.abs(candidates - i) > theiler][:k]
    return ids, near


def library_neighbors(library, points, k):
    k = integer(k, "neighbors")
    if k > len(library) or library.shape[1] != points.shape[1]:
        raise ValueError("check the number of library frames and the feature dimensions")
    return cKDTree(library).query(points, k=k)[1].reshape(len(points), k)
