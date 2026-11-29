"""Estimate a zero-distance semivariance by extrapolating supported recurrence shells."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist


@dataclass
class Shells:
    """Pair statistics on the anchor × partner block × distance shell grid.

    Distances are normalized by the training state RMS. Semivariances retain
    squared response units, summed over output components. Each retained
    partner block carries at most one visit per anchor and shell.
    """
    count: np.ndarray
    sum_distance: np.ndarray
    sum_squared_distance: np.ndarray
    sum_semivariance: np.ndarray
    bounds: np.ndarray
    anchor_index: np.ndarray
    block_start: np.ndarray
    anchor_epoch: np.ndarray
    block_epoch: np.ndarray
    fold: np.ndarray
    state_rms: float
    target_variance: float


def gather_shells(x, y, *, n_anchors=512, block=256):
    """Gather distant pairs from alternating, disjoint blocks of one time series."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    if y.ndim == 1:
        y = y[:, None]
    if (x.ndim != 2 or y.ndim != 2 or len(x) != len(y) or not len(x)
            or not np.isfinite(x).all() or not np.isfinite(y).all()
            or n_anchors <= 0 or block <= 0):
        raise ValueError("Expected equally many finite states and responses, and positive sizes")
    sx = float(np.sqrt(np.mean(np.sum((x - x.mean(axis=0))**2, axis=1))))
    variance = float(np.mean(np.sum((y - y.mean(axis=0))**2, axis=1)))
    if sx == 0:
        raise ValueError("Distinct state distances are needed for extrapolation")
    bounds = np.r_[0., 2.**(np.arange(-16, 9) / 2)]
    n_shells = len(bounds) - 1
    anchors = np.rint(np.linspace(0, len(x)-1, min(len(x), n_anchors))).astype(int)
    starts = np.arange(0, len(x)-block+1, 2*block)
    shape = (len(anchors), len(starts), n_shells)
    count = np.zeros(shape, dtype=np.int32)
    sum_d = np.zeros(shape)
    sum_d2 = np.zeros(shape)
    sum_g = np.zeros(shape)
    offsets = np.arange(len(anchors))[:, None] * n_shells
    for b, start in enumerate(starts):
        stop = start + block
        d = cdist(x[anchors], x[start:stop]) / sx
        g = .5 * cdist(y[anchors], y[start:stop], metric="sqeuclidean")
        # The adjacent block-length interval on each side is excluded.
        far = (anchors < start-block) | (anchors >= stop+block)
        labels = np.searchsorted(bounds[1:], d, side="right")
        keep = far[:, None] & (labels < n_shells)
        index = (offsets + labels)[keep]
        def total(weights):
            flat = np.bincount(index, weights, minlength=len(anchors)*n_shells)
            return flat.reshape(len(anchors), n_shells)
        count[:, b] = total(None)
        sum_d[:, b] = total(d[keep])
        sum_d2[:, b] = total(d[keep]**2)
        sum_g[:, b] = total(g[keep])
    epoch_width = 2*block
    return Shells(count, sum_d, sum_d2, sum_g, bounds, anchors, starts,
                  anchors//epoch_width, starts//epoch_width,
                  np.arange(len(starts)) % 2, sx, variance)


def fit_shells(shells, *, power=2, width=3, skip=0, visits_per_fold=4,
               partner_weights=None, anchor_keep=None, start_shell=None):
    """OLS intercept within each anchor, followed by an untrimmed anchor average.

    Each visit block gets equal weight within a shell; each selected shell
    gets equal weight in the local regression. Only the support decision uses
    the two temporal folds. With start_shell, reuse the first *fitted* shell
    of each anchor (returned start_shell already includes skip).
    """
    if power not in (1, 2) or width < 2 or skip < 0 or visits_per_fold < 1:
        raise ValueError("Expected power 1 or 2, width >=2, skip >=0 and at least one visit per fold")
    n, blocks, ns = shells.count.shape
    if width+skip > ns:
        raise ValueError("Requested fit exceeds the distance grid")
    weights = np.ones(blocks) if partner_weights is None else np.asarray(partner_weights, dtype=float)
    if weights.shape != (blocks,) or np.any(weights < 0) or not np.isfinite(weights).all():
        raise ValueError("One finite nonnegative weight is required per partner block")
    eligible = np.ones(n, dtype=bool) if anchor_keep is None else np.asarray(anchor_keep, dtype=bool).copy()
    if eligible.shape != (n,):
        raise ValueError("Expected one inclusion flag per anchor")

    visits = (shells.count > 0) & (weights[None, :, None] > 0)
    per_fold = [visits[:, shells.fold == k].sum(axis=1) for k in (0, 1)]
    supported = np.minimum(*per_fold) >= visits_per_fold
    if start_shell is None:
        run = np.lib.stride_tricks.sliding_window_view(supported, width+skip, axis=1).all(axis=2)
        eligible &= run.any(axis=1)
        first = np.argmax(run, axis=1) + skip
    else:
        first = np.asarray(start_shell, dtype=int)
        if first.shape != (n,):
            raise ValueError("Expected one starting shell per anchor")
        eligible &= (first >= 0) & (first + width <= ns)
        first = np.clip(first, 0, ns - width)
    columns = first[:, None] + np.arange(width)
    rows = np.arange(n)[:, None]
    eligible &= np.all(supported[rows, columns], axis=1)

    # Restrict to the fitted shells before aggregating. The operation is also
    # used in time-block resampling, with different partner block weights.
    subset = np.broadcast_to(columns[:, None], (n, blocks, width))
    sizes = np.take_along_axis(shells.count, subset, axis=2)
    occupied = sizes > 0
    block_weights = np.divide(weights[None, :, None], sizes,
                              out=np.zeros(sizes.shape), where=occupied)
    total_weight = np.sum(occupied * weights[None, :, None], axis=1)
    def means(values):
        weighted = block_weights * np.take_along_axis(values, subset, axis=2)
        return weighted.sum(axis=1) / np.maximum(total_weight, np.finfo(float).tiny)
    distance = means(shells.sum_distance)
    predictor = means(shells.sum_squared_distance) if power == 2 else distance
    response = means(shells.sum_semivariance)
    delta = predictor - predictor.mean(axis=1, keepdims=True)
    energy = np.sum(delta**2, axis=1)
    eligible &= energy > 0
    slopes = np.divide(np.sum(delta*response, axis=1), energy, out=np.full(n, np.nan), where=eligible)
    intercept = response.mean(axis=1) - slopes * predictor.mean(axis=1)
    first = np.where(eligible, first, -1)
    noise = float(intercept[eligible].mean()) if eligible.any() else float("nan")
    return dict(noise=noise, coverage=float(eligible.mean()), support=eligible, intercept=intercept,
                slope=slopes, start_shell=first, mean_distance=np.where(eligible[:, None], distance, np.nan),
                predictor=np.where(eligible[:, None], predictor, np.nan),
                semivariance=np.where(eligible[:, None], response, np.nan),
                points_per_shell=np.where(eligible[:, None], (sizes*(weights[None, :, None]>0)).sum(axis=1), 0),
                blocks_per_shell=np.where(eligible[:, None], (per_fold[0]+per_fold[1])[rows, columns], 0))


def shell_profile(shells, *, visits_per_fold=4):
    """Summarize each fixed distance shell over its own supported anchors.

    Counts and coverage reveal changes in the sampled region across shells.
    Only the local fits from fit_shells average intercepts over common sets of
    distances for each individual anchor.
    """
    visits = shells.count > 0
    fold_count = [visits[:, shells.fold == k].sum(axis=1) for k in (0, 1)]
    supported = np.minimum(*fold_count) >= visits_per_fold
    n_blocks = fold_count[0] + fold_count[1]
    def anchor_means(total):
        block_means = np.divide(total, shells.count, out=np.zeros_like(total), where=visits)
        return block_means.sum(axis=1) / np.maximum(n_blocks, 1)
    distances = anchor_means(shells.sum_distance)
    predictors = anchor_means(shells.sum_squared_distance)
    responses = anchor_means(shells.sum_semivariance)
    rows = []
    for idx, active in enumerate(supported.T):
        profile = dict(lower_rms=float(shells.bounds[idx]), upper_rms=float(shells.bounds[idx+1]),
                       anchors=int(active.sum()), coverage=float(active.mean()))
        if active.any():
            profile.update(mean_distance_rms=float(distances[active, idx].mean()),
                           mean_distance_squared_rms=float(predictors[active, idx].mean()),
                           semivariance=float(responses[active, idx].mean()),
                           median_blocks=float(np.median(n_blocks[active, idx])))
        rows.append(profile)
    return rows
