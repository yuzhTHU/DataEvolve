"""Estimate the variance of finite increments explainable from the current state."""

import numpy as np

from ..core import BrainNeuronData
from ._analogues import analogue_neighbors
from ._discovery import report_scope
from .utils import finite_matrix, integer


@report_scope(None)
def state_increment_r2(data, *, lag=1, neighbors=8, theiler=96, spacing=40,
                       library_size=3072, max_points=768, block_frames=None, n_bootstrap=999, seed=0,
                       score_only=False):
    """Estimate 1 - E[tr Cov(increment | state)] / tr Cov(increment) by local variance.

    Use the closest time-separated states, a sample covariance in each
    neighborhood, and uniformly spaced query origins. For segmented recordings,
    pool states across runs while keeping increments inside each run. Resampling
    contiguous query blocks gives a percentile interval conditional on the fixed
    neighborhoods, lag and winning preprocessing pipeline. Set score_only for
    the same scalar estimate without interval or neighborhood-size diagnostics.
    """
    x = finite_matrix(data.data if isinstance(data, BrainNeuronData) else data)
    lag = integer(lag, "lag")
    neighbors = integer(neighbors, "neighbors", 2)
    theiler = integer(theiler, "theiler", 0)
    spacing = integer(spacing, "spacing", 0)
    n_bootstrap = integer(n_bootstrap, "n_bootstrap", 0)
    segments = data.segments if isinstance(data, BrainNeuronData) else (slice(0, len(x)),)
    origins = np.concatenate([np.arange(s.start, s.stop - lag) for s in segments])
    if len(origins) <= neighbors:
        raise ValueError("有效增量不足，无法估计邻域方差")

    def sample(limit):
        count = len(origins) if limit is None else min(len(origins), integer(limit, "origin count", 2))
        return origins[np.rint(np.linspace(0, len(origins) - 1, count)).astype(int)]

    library, queries = sample(library_size), sample(max_points)
    if len(library) < neighbors:
        raise ValueError("近邻库中的有效增量不足")
    nearby = analogue_neighbors(x, library, queries, neighbors, theiler, spacing)
    if score_only:
        blocks = np.zeros(len(queries), dtype=int)
    else:
        if block_frames is None:
            stride = int(np.ceil(len(origins) / len(queries)))
            block_frames = max(2 * theiler + 1, lag + 1, int(np.ceil(np.cbrt(len(queries)))) * stride)
        block_frames = integer(block_frames, "block_frames", lag + 1)
        starts = np.array([s.start for s in segments])
        run = np.searchsorted(starts, queries, side="right") - 1
        _, blocks = np.unique(np.column_stack((run, (queries - starts[run]) // block_frames)),
                              axis=0, return_inverse=True)
    counts = np.bincount(blocks)

    squares, residuals = np.zeros(len(counts)), np.zeros(len(counts))
    sums_gram = np.zeros((len(counts), len(counts))) if n_bootstrap and len(counts) >= 8 else None
    sum_norm = state_var = 0.0
    radii_sq = np.zeros(len(queries))
    # Process coordinates in bounded chunks. Squared matrix norms add over coordinates.
    width = max(1, 2_000_000 // (len(queries) * neighbors))
    for first in range(0, x.shape[1], width):
        cols = slice(first, first + width)
        increments = np.subtract(x[queries + lag, cols], x[queries, cols], dtype=float)
        increments -= increments[0].copy()
        squares += np.bincount(blocks, weights=np.einsum("ij,ij->i", increments, increments))
        block_sums = np.zeros((len(counts), increments.shape[1]))
        np.add.at(block_sums, blocks, increments)
        total = block_sums.sum(axis=0)
        sum_norm += total @ total
        if sums_gram is not None:
            sums_gram += block_sums @ block_sums.T

        local = np.subtract(x[nearby + lag, cols], x[nearby, cols], dtype=float)
        local -= local[:, :1].copy()
        residuals += np.bincount(blocks, weights=local.var(axis=1, ddof=1).sum(axis=1))

        if not score_only:
            states = x[queries, cols]
            state_var += np.subtract(states, states[0], dtype=float).var(axis=0).sum()
            edges = np.subtract(x[nearby[:, -1], cols], states, dtype=float)
            radii_sq += np.einsum("ij,ij->i", edges, edges)

    count = len(queries)
    variance = squares.sum() / count - sum_norm / count**2
    if not np.isfinite(variance) or variance <= 0:
        raise ValueError("增量总方差为零或未定义")
    conditional_variance = residuals.sum() / count
    if not np.isfinite(conditional_variance):
        raise ValueError("邻域增量方差未定义")
    raw = 1 - conditional_variance / variance
    estimate = float(np.clip(raw, 0, 1))
    if score_only:
        return estimate
    interval = None
    if sums_gram is not None:
        rng = np.random.default_rng(seed)
        weights = rng.multinomial(len(counts), np.full(len(counts), 1 / len(counts)), size=n_bootstrap).astype(float)
        sizes = weights @ counts
        means_sq = np.einsum("ij,ij->i", weights @ sums_gram, weights) / sizes**2
        variances = weights @ squares / sizes - means_sq
        valid = variances > 0
        if valid.sum() >= 0.95 * n_bootstrap:
            boot = 1 - (weights[valid] @ residuals / sizes[valid]) / variances[valid]
            interval = np.clip(np.quantile(boot, [0.025, 0.975]), 0, 1).tolist()

    labels = ("几乎无可预测性", "低可预测性", "中可预测性", "高可预测性")
    return {"r2": estimate, "raw_r2": float(raw), "ci95": interval,
            "level": labels[np.searchsorted([0.10, 0.30, 0.60], estimate, side="right")],
            "lag_frames": lag, "queries": count, "library_size": len(library), "neighbors": neighbors,
            "theiler_frames": theiler, "spacing_frames": spacing, "block_frames": block_frames,
            "blocks": len(counts), "n_bootstrap": n_bootstrap,
            "relative_median_radius": float(np.median(np.sqrt(radii_sq / state_var))) if state_var > 0 else None,
            "ci_method": "query_block_bootstrap_fixed_neighborhoods"}


state_increment_r2.accepts_recording = True
