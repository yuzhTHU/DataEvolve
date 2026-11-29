"""Divergence, correlation sums and recurrence in a reconstructed state space."""

import numpy as np
from scipy.spatial import cKDTree

from ._discovery import report_scope
from ._kaplan_glass import crossing as _crossing, wide_score as _wide_score
from .utils import grid, centers, integer, lagged, positive, series, time_neighbors


def divergence_curve(data, max_lag, *, theiler=1, max_points=512):
    """Rosenstein mean log distance for future offsets 0..max_lag."""
    x = series(data)
    starts, _ = lagged(x, max_lag)
    i, neighbors = time_neighbors(starts, 1, theiler, max_points)
    j = neighbors[:, 0]
    distinct = np.any(x[i] != x[j], axis=1)
    i, j = i[distinct], j[distinct]
    curve = np.full(max_lag + 1, np.nan)
    for lag in range(len(curve)):
        distance = np.linalg.norm(x[i + lag] - x[j + lag], axis=1)
        positive_distances = distance[distance > 0]
        if positive_distances.size:
            curve[lag] = np.log(positive_distances).mean()
    return curve


def lyapunov_exponent(data, fit, *, dt=1.0, theiler=1, max_points=512) -> float:
    """Slope of the divergence curve on an explicit inclusive (first, last) frame range."""
    first, last = fit
    integer(first, "first", 0)
    integer(last, "last", first + 1)
    times = np.arange(first, last + 1) * positive(dt, "dt")
    curve = divergence_curve(data, last, theiler=theiler, max_points=max_points)[first:]
    return float(np.polyfit(times, curve, 1)[0]) if np.isfinite(curve).all() else np.nan


def finite_size_lyapunov(data, separation, *, max_lag, ratio=2.0, dt=1.0, theiler=1, max_points=256):
    """First-passage rate for pairs starting in a distance band [low, high].

    Each sampled center contributes at most one pair. An uncrossed pair censors
    the mean passage time, in which case exponent is NaN and counts report coverage.
    """
    low, high = separation
    positive(low, "lower separation")
    positive(high, "upper separation")
    if high < low or positive(ratio, "ratio") <= 1:
        raise ValueError("require low <= high and ratio > 1")
    dt = positive(dt, "dt")
    x = series(data)
    starts, _ = lagged(x, max_lag)
    tree = cKDTree(starts)
    rng = np.random.default_rng(0)
    times = []
    pairs = 0
    for i in centers(len(starts), 1, theiler, max_points):
        near = np.asarray(tree.query_ball_point(starts[i], high), dtype=int)
        near = near[(np.abs(near - i) > theiler) & (np.linalg.norm(starts[near] - starts[i], axis=1) >= low)]
        if near.size:
            j = rng.choice(near)
            lengths = np.linalg.norm(x[i:i+max_lag+1] - x[j:j+max_lag+1], axis=1)
            crossed = np.flatnonzero(lengths[1:] >= ratio * lengths[0])
            pairs += 1
            if crossed.size:
                times.append((crossed[0] + 1) * dt)
    rate = np.log(ratio) / np.mean(times) if times and len(times) == pairs else np.nan
    return {"exponent": float(rate), "pairs": pairs, "crossed": len(times)}


def correlation_sum(data, radii, *, theiler=1):
    """Grassberger–Procaccia C(r) for each radius, excluding |i-j| <= theiler."""
    x = series(data)
    r = np.atleast_1d(np.asarray(radii, dtype=float))
    if r.ndim != 1 or not r.size or not np.isfinite(r).all() or np.any(r <= 0) or np.any(np.diff(r) <= 0):
        raise ValueError("radii must be positive, finite and strictly increasing")
    w = integer(theiler, "theiler", 0)
    if len(x) <= w + 1:
        raise ValueError("no time-separated pairs")
    tree = cKDTree(x)
    counts = (tree.count_neighbors(tree, r) - len(x)) // 2
    for lag in range(1, w + 1):
        distance = np.sort(np.linalg.norm(x[lag:] - x[:-lag], axis=1))
        counts -= np.searchsorted(distance, r, side="right")
    eligible = (len(x) - w) * (len(x) - w - 1) // 2
    return counts / eligible


def correlation_dimension(data, radii, *, theiler=1) -> float:
    """Log-log slope on the supplied scaling range. Zero or saturated C gives NaN."""
    c = correlation_sum(data, radii, theiler=theiler)
    if len(c) < 2 or np.any((c <= 0) | (c >= 1)):
        return np.nan
    return float(np.polyfit(np.log(radii), np.log(c), 1)[0])


def recurrence_stats(data, epsilon, *, theiler=1, min_line=2):
    """Recurrence rate and fraction of recurrent points on diagonals of length >= min_line."""
    x = series(data)
    epsilon = positive(epsilon, "epsilon")
    w = integer(theiler, "theiler", 0)
    integer(min_line, "min_line", 2)
    eligible = (len(x) - w) * (len(x) - w - 1) // 2
    if len(x) <= w + 1:
        raise ValueError("no time-separated pairs")
    recurrent = on_lines = 0
    for lag in range(w + 1, len(x)):
        hits = np.linalg.norm(x[lag:] - x[:-lag], axis=1) <= epsilon
        edges = np.flatnonzero(np.diff(hits, prepend=False, append=False))
        lengths = edges[1::2] - edges[::2]
        recurrent += int(lengths.sum())
        on_lines += int(lengths[lengths >= min_line].sum())
    return {"rate": recurrent / eligible, "determinism": on_lines / recurrent if recurrent else np.nan}


@report_scope("full")
def kaplan_glass(data, *, bins=8, min_visits=2):
    """Visit-weighted mean direction length in revisited boxes (0..1, or NaN).

    Entry/exit points of complete sampled visits are linearly interpolated.
    Consecutive frames in one box count as one visit.
    """
    x = np.asarray(data)
    integer(min_visits, "min_visits", 2)
    integer(bins, "bins", 2)
    if x.ndim == 2 and x.dtype.kind in "biuf" and x.shape[1] >= 128 and x.size >= 1_000_000:
        return _wide_score(x, bins, min_visits)
    x = series(x)
    boxes, origin, width = grid(x, bins)
    switches = np.flatnonzero(np.any(boxes[1:] != boxes[:-1], axis=1)) + 1
    start, end = switches[:-1], switches[1:] - 1
    lower = origin + boxes[start] * width
    entry = _crossing(x[start], x[start - 1], lower, width)
    exit_point = _crossing(x[end], x[end + 1], lower, width)
    direction = exit_point - entry
    lengths = np.linalg.norm(direction, axis=1)
    moving = lengths > 0
    _, labels, visits = np.unique(boxes[start[moving]], axis=0, return_inverse=True, return_counts=True)
    sums = np.zeros((len(visits), x.shape[1]))
    np.add.at(sums, labels.reshape(-1), direction[moving] / lengths[moving, None])
    repeated = visits >= min_visits
    if not repeated.any():
        return np.nan
    return float(np.linalg.norm(sums[repeated], axis=1).sum() / visits[repeated].sum())


kaplan_glass.accepts_native_matrix = True
