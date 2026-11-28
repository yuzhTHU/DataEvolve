"""Exact grid pruning for wide Kaplan–Glass trajectories."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np


def numpy_bounds(x):
    """Read all coordinates, reducing independent frame blocks in parallel."""
    def bounds(block):
        return block.min(axis=0), block.max(axis=0)

    with ThreadPoolExecutor(max_workers=8) as pool:
        blocks = list(pool.map(bounds, np.array_split(x, min(8, len(x)))))
    return (np.min([lo for lo, hi in blocks], axis=0).astype(float),
            np.max([hi for lo, hi in blocks], axis=0).astype(float))


def _boxes(values, origin, width, bins):
    return np.minimum(np.floor((np.asarray(values, dtype=float) - origin) / width), bins - 1).astype(np.int64)


def crossing(inside, outside, lower, width):
    step = outside - inside
    face = np.where(step > 0, lower + width, lower)
    fraction = np.divide(face - inside, step, out=np.full_like(step, np.inf), where=step != 0)
    return inside + np.clip(fraction.min(axis=1), 0, 1)[:, None] * step


def _refine(frames, labels, boxes, min_visits):
    # Equal previous label and equal new coordinates mean equal refined box.
    keys = np.ascontiguousarray(np.column_stack((labels, boxes)))
    records = keys.view(np.dtype((np.void, keys.strides[0]))).ravel()
    _, labels = np.unique(records, return_inverse=True)
    labels = labels.ravel()
    cuts = np.flatnonzero((np.diff(frames) != 1) | (np.diff(labels) != 0)) + 1
    edges = np.r_[0, cuts, len(frames)]
    # Separate visits to a single full box must use nonadjacent frames.
    # A consecutive projected run of length L can contain at most ceil(L/2) such visits.
    capacity = np.bincount(labels[edges[:-1]], weights=(np.diff(edges) + 1) // 2)
    keep = capacity[labels] >= min_visits
    return frames[keep], labels[keep]


def wide_score(x, bins, min_visits, bounds=numpy_bounds):
    origin, high = bounds(x)
    if not (np.isfinite(origin).all() and np.isfinite(high).all()):
        raise ValueError("expected finite data of shape (time, variables)")
    if np.array_equal(high, origin):
        return np.nan
    width = np.where(high > origin, high - origin, 1.0) / bins
    dims = x.shape[1]
    cols = np.linspace(0, dims - 1, min(128, dims), dtype=int)
    frames = np.arange(len(x))
    frames, labels = _refine(frames, np.zeros(len(x), dtype=int),
                             _boxes(x[:, cols], origin[cols], width[cols], bins), min_visits)

    # Refine surviving rows on every coordinate before scoring; compare exact keys.
    first = 0
    while len(frames) and first < dims:
        stop = min(dims, first + max(1, 1_000_000 // len(frames)))
        part = slice(first, stop)
        boxes = _boxes(x[frames, part], origin[part], width[part], bins)
        frames, labels = _refine(frames, labels, boxes, min_visits)
        first = stop
    if not len(frames):
        return np.nan

    timeline = np.full(len(x), -1)
    timeline[frames] = labels
    switches = np.flatnonzero(np.diff(timeline)) + 1
    start, end = switches[:-1], switches[1:] - 1
    visit_labels = timeline[start]
    order = np.argsort(visit_labels, kind="stable")
    total = 0.0
    visits = 0
    for group in np.split(order, np.flatnonzero(np.diff(visit_labels[order])) + 1):
        if len(group) < min_visits or visit_labels[group[0]] < 0:
            continue
        lower = origin + _boxes(x[start[group[0]]], origin, width, bins) * width
        vector = np.zeros(dims)
        count = 0
        batch = max(1, 1_000_000 // dims)
        for offset in range(0, len(group), batch):
            indices = group[offset:offset + batch]
            a, b = start[indices], end[indices]
            entry = crossing(x[a].astype(float, copy=False), x[a - 1].astype(float, copy=False), lower, width)
            leave = crossing(x[b].astype(float, copy=False), x[b + 1].astype(float, copy=False), lower, width)
            direction = leave - entry
            lengths = np.linalg.norm(direction, axis=1)
            moving = lengths > 0
            vector += (direction[moving] / lengths[moving, None]).sum(axis=0)
            count += np.count_nonzero(moving)
        if count >= min_visits:
            total += np.linalg.norm(vector)
            visits += count
    return float(total / visits) if visits else np.nan
