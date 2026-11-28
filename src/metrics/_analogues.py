"""Euclidean analogues with the same time exclusions and tie ordering as cKDTree."""

import numpy as np
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

from ..utils.cuda import device_matrix, try_cuda


GPU_MIN_PRODUCTS = 75_000_000_000


def wide(x):
    return x.shape[1] >= 64 and x.size >= 1_000_000


def _squared_distances(xp, x, library, queries):
    # Translate both sets first to avoid cancellation from large common offsets.
    origin = xp.asarray(x[0], dtype=float)
    q = xp.asarray(x[queries], dtype=float) - origin
    q2 = xp.einsum("ij,ij->i", q, q)
    distances = xp.empty((len(queries), len(library)))
    max_norm = 0.0
    block = max(1, 512_000_000 // (8 * x.shape[1]))
    contiguous = library[-1] - library[0] + 1 == len(library)
    for start in range(0, len(library), block):
        idx = library[start:start+block]
        rows = x[idx[0]:idx[-1]+1] if contiguous else x[idx]
        b = xp.subtract(xp.asarray(rows), origin, dtype=float)
        b2 = xp.einsum("ij,ij->i", b, b)
        dot = q @ b.T
        dot *= -2
        dot += b2
        dot += q2[:, None]
        distances[:, start:start+len(b)] = dot
        max_norm = xp.maximum(max_norm, b2.max())
    # Covers dot products, norms, subtraction and the original tree's direct sums.
    tolerance = 32 * np.finfo(float).eps * x.shape[1] * (q2 + max_norm)
    if xp is np:
        return distances, tolerance
    return distances.get(), tolerance.get()


def _dense_neighbors(xp, x, library, queries, k, select):
    if xp is not np:
        x = device_matrix(xp, x)
    result = np.empty((len(queries), k), dtype=int)
    batch = max(1, min(768, 16_000_000 // len(library), 64_000_000 // x.shape[1]))
    for start in range(0, len(queries), batch):
        rows = queries[start:start+batch]
        distances, tolerances = _squared_distances(xp, x, library, rows)
        for i, (t, row, tol) in enumerate(zip(rows, distances, tolerances)):
            result[start+i] = select(t, row, tol)
    return result


def analogue_neighbors(x, library, queries, k, gap, spacing=None):
    """Return frame indices. spacing=None uses Wayland's original query size."""
    tree = None

    def tree_order(t, count):
        nonlocal tree
        if tree is None:
            contiguous = library[-1] - library[0] + 1 == len(library)
            points = x[library[0]:library[-1]+1] if contiguous else x[library]
            tree = cKDTree(points)
        return np.atleast_1d(tree.query(x[t], k=count)[1])

    def select(t, row=None, tol=None):
        order = None if row is None else np.argsort(row)
        count = min(len(library), k + 2*gap + 1 if spacing is None else max(32, 4*k))
        while True:
            positions = None
            if order is not None:
                # Check the boundary as well as internal ties, including after widening.
                prefix = row[order[:count+1]]
                if np.isfinite(prefix).all() and (np.diff(prefix) > tol).all():
                    positions = order[:count]
            if positions is None:
                positions = tree_order(t, count)
            frames = library[positions]
            eligible = frames[np.abs(frames - t) > gap]
            if spacing is None:
                return eligible[:k]
            selected = []
            for frame in eligible:
                if all(abs(frame - previous) > spacing for previous in selected):
                    selected.append(frame)
                    if len(selected) == k:
                        return selected
            if count == len(library):
                raise ValueError("too few time-separated analogues for the requested parameters")
            count = min(len(library), 2 * count)

    if not wide(x):
        return np.asarray([select(t) for t in queries])
    work = len(library) * len(queries) * x.shape[1]
    if work >= GPU_MIN_PRODUCTS and x.dtype in (np.float32, np.float64):
        result = try_cuda(_dense_neighbors, x, library, queries, k, select)
        if result is not None:
            return result
    with threadpool_limits(limits=32, user_api="blas"):
        return _dense_neighbors(np, x, library, queries, k, select)
