"""Predictability and embedding diagnostics using Euclidean neighborhoods."""

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import binom
from threadpoolctl import threadpool_limits

from ..utils.cuda import device_matrix, try_cuda
from .registry import report_scope
from .utils import centers, finite_matrix, integer, lagged, library_neighbors, positive, series, time_neighbors


GPU_MIN_PRODUCTS = 75_000_000_000


def _wide(x):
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


@report_scope(None)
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

    if not _wide(x):
        return np.asarray([select(t) for t in queries])
    work = len(library) * len(queries) * x.shape[1]
    if work >= GPU_MIN_PRODUCTS and x.dtype in (np.float32, np.float64):
        result = try_cuda(_dense_neighbors, x, library, queries, k, select)
        if result is not None:
            return result
    with threadpool_limits(limits=32, user_api="blas"):
        return _dense_neighbors(np, x, library, queries, k, select)


@report_scope("full")
def wayland(data, *, lag=1, neighbors=5, theiler=1, max_points=512):
    """Median local translation error including the reference displacement (lower is better)."""
    x = finite_matrix(data)
    lag = integer(lag, "lag")
    if len(x) <= lag:
        raise ValueError("lag must be shorter than the segment")
    n = len(x) - lag
    ids = centers(n, neighbors, theiler, max_points)
    near = analogue_neighbors(x, np.arange(n), ids, neighbors, theiler)
    groups = np.column_stack((ids, near))
    batch = max(1, 2_000_000 // (groups.shape[1] * x.shape[1]))
    errors = []
    for start in range(0, len(ids), batch):
        rows = groups[start:start+batch]
        steps = np.subtract(x[rows+lag], x[rows], dtype=float)
        mean = steps.mean(axis=1)
        steps -= mean[:, None]
        scatter = np.sqrt(np.einsum("ijk,ijk->ij", steps, steps)).mean(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            errors.extend(scatter / np.linalg.norm(mean, axis=1))
    errors = np.asarray(errors)
    defined = errors[~np.isnan(errors)]
    return float(np.median(defined)) if defined.size else np.nan


wayland.accepts_native_matrix = True


def pecora_continuity(data, epsilon, *, delta=None, lag=1, theiler=1, max_points=256) -> float:
    """Mean Pecora–Carroll–Heagy continuity confidence at a fixed output radius.

    The input ball shrinks to exclude the first neighbor outside the output ball.
    An optional delta caps its radius. Scores range from zero to one.
    """
    now, future = lagged(data, lag)
    epsilon = positive(epsilon, "epsilon")
    limit = np.inf if delta is None else positive(delta, "delta")
    frames = np.arange(len(now))
    scores = []
    for i in centers(len(now), 1, theiler, max_points):
        eligible = np.abs(frames - i) > theiler
        distance = np.linalg.norm(now[eligible] - now[i], axis=1)
        hit = np.linalg.norm(future[eligible] - future[i], axis=1) <= epsilon
        p = hit.mean()
        first_miss = distance[~hit].min(initial=np.inf)
        n = np.count_nonzero((distance < first_miss) & (distance <= limit))
        if n == 0 or p == 1:
            scores.append(0.0)
            continue
        mode = min(n, int((n + 1) * p))
        log_ratio = n * np.log(p) - binom.logpmf(mode, n, p)
        scores.append(-np.expm1(min(0.0, log_ratio)))
    return float(np.mean(scores))


def prediction_errors(train, test=None, *, lag=1, neighbors=5):
    """Held-out analogue and persistence RMSE, plus skill = 1 - MSE / persistence MSE.

    With one segment, the first 70% trains and the remaining frames test.
    Each lagged pair stays wholly inside its own block.
    """
    train = series(train)
    if test is None:
        cut = int(0.7 * len(train))
        train, test = train[:cut], train[cut:]
    library, targets = lagged(train, lag)
    now, future = lagged(test, lag)
    near = library_neighbors(library, now, neighbors)
    error = np.mean((targets[near].mean(axis=1) - future) ** 2)
    baseline = np.mean((now - future) ** 2)
    return {"rmse": float(np.sqrt(error)), "persistence_rmse": float(np.sqrt(baseline)),
            "skill": float(1 - error / baseline) if baseline > 0 else np.nan}


@report_scope("full")
def increment_r2(data, *, neighbors=8, theiler=96, spacing=40, library_size=3072, max_points=768):
    """Predict one-frame increments from current-state analogues on one continuous segment.

    Library and scoring origins are uniformly spaced over frames with a successor.
    Exclude neighbors within theiler frames of the query or spacing frames of
    previously selected neighbors. Pool errors over coordinates after centering
    each coordinate's true increments on the scoring origins. None scores all origins.
    """
    x = finite_matrix(data)
    n = len(x) - 1
    k = integer(neighbors, "neighbors")
    gap = integer(theiler, "theiler", 0)
    separation = integer(spacing, "spacing", 0)
    if n <= k:
        raise ValueError("too few one-step origins for the requested neighbors")

    def origins(limit):
        count = n if limit is None else min(n, integer(limit, "origin count"))
        return np.rint(np.linspace(0, n - 1, count)).astype(int)

    library, queries = origins(library_size), origins(max_points)
    if len(library) < k:
        raise ValueError("library contains fewer than the requested neighbors")
    # Center observed increments by coordinate across all the original scoring origins.
    width = max(1, 2_000_000 // len(queries))
    denominator = 0.0
    for j in range(0, x.shape[1], width):
        cols = slice(j, j+width)
        observed = np.subtract(x[queries+1, cols], x[queries, cols], dtype=float)
        observed -= observed.mean(axis=0)
        denominator += np.einsum("ij,ij->", observed, observed)
    if denominator == 0:
        return np.nan
    near = analogue_neighbors(x, library, queries, k, gap, separation)
    error = 0.0
    batch = max(1, 2_000_000 // (k * x.shape[1]))
    for start in range(0, len(queries), batch):
        t = queries[start:start+batch]
        idx = near[start:start+batch]
        predicted = np.subtract(x[idx+1], x[idx], dtype=float).mean(axis=1)
        residual = np.subtract(x[t+1], x[t], dtype=float) - predicted
        error += np.einsum("ij,ij->", residual, residual)
    return float(1 - error / denominator)


increment_r2.accepts_native_matrix = True


@report_scope(None)
def delay_embed(data, dimension, *, delay=1):
    """Return rows [x(t), x(t-delay), ...] beginning at frame (dimension-1)*delay."""
    x = series(data)
    dimension = integer(dimension, "dimension")
    delay = integer(delay, "delay")
    start = (dimension - 1) * delay
    if start >= len(x):
        raise ValueError("embedding spans the entire segment")
    return np.concatenate([x[start - j*delay : len(x) - j*delay] for j in range(dimension)], axis=1)


def false_nearest_neighbors(data, dimension, *, delay=1, theiler=1, rtol=10, atol=2, max_points=512) -> float:
    """Fraction false after adding one delay block, using both Kennel distance criteria."""
    x = series(data)
    z = delay_embed(x, integer(dimension, "dimension") + 1, delay=delay)
    base, extra = z[:, :-x.shape[1]], z[:, -x.shape[1]:]
    ids, near = time_neighbors(base, 1, theiler, max_points)
    j = near[:, 0]
    old = np.linalg.norm(base[ids] - base[j], axis=1)
    added = np.linalg.norm(extra[ids] - extra[j], axis=1)
    scale = np.sqrt(np.var(x - x[0], axis=0).sum())
    false = (added > positive(rtol, "rtol") * old) | (np.hypot(old, added) > positive(atol, "atol") * scale)
    return float(false.mean()) if scale > 0 else np.nan
