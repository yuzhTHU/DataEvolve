"""Predictability and embedding diagnostics using Euclidean neighborhoods."""

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import binom

from ._discovery import report_scope
from .utils import centers, integer, lagged, library_neighbors, positive, series, time_neighbors


@report_scope("full")
def wayland(data, *, lag=1, neighbors=5, theiler=1, max_points=512):
    """Median local translation error including the reference displacement (lower is better)."""
    now, future = lagged(data, lag)
    ids, near = time_neighbors(now, neighbors, theiler, max_points)
    steps = (future - now)[np.column_stack((ids, near))]
    mean = steps.mean(axis=1)
    scatter = np.linalg.norm(steps - mean[:, None], axis=2).mean(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        errors = scatter / np.linalg.norm(mean, axis=1)
    defined = errors[~np.isnan(errors)]
    return float(np.median(defined)) if defined.size else np.nan


def pecora_continuity(data, epsilon, *, delta=None, lag=1, theiler=1, max_points=256):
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
    x = series(data)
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
    tree = cKDTree(x[library])
    observed = x[queries+1] - x[queries]
    denominator = np.square(observed - observed.mean(axis=0)).sum()
    if denominator == 0:
        return np.nan
    library_delta = x[library+1] - x[library]
    error = 0.0
    for t, delta in zip(queries, observed):
        count = min(len(library), max(32, 4*k))
        while True:
            positions = np.atleast_1d(tree.query(x[t], k=count)[1])
            selected = []
            for j in positions:
                if abs(library[j]-t) > gap and all(abs(library[j]-library[s]) > separation for s in selected):
                    selected.append(j)
                    if len(selected) == k:
                        break
            if len(selected) == k:
                break
            if count == len(library):
                raise ValueError("too few time-separated analogues for the requested parameters")
            count = min(2*count, len(library))
        error += np.square(delta - library_delta[selected].mean(axis=0)).sum()
    return float(1 - error / denominator)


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


def false_nearest_neighbors(data, dimension, *, delay=1, theiler=1, rtol=10, atol=2, max_points=512):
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
