"""Joint temporal delete-group uncertainty for zero-distance shell extrapolation."""

import numpy as np
from scipy.stats import t

from ._nugget import fit_shells


def _trace_variance(y):
    if len(y) == 0:
        return None
    return float(np.mean(np.sum((y - y.mean(axis=0))**2, axis=1)))


def _summary(fit, y, rows, anchors, retained_anchors):
    supported = fit["support"] & retained_anchors
    noise = float(fit["intercept"][supported].mean()) if supported.any() else None
    variance = _trace_variance(y[rows])
    supported_variance = _trace_variance(y[anchors[supported]])
    return dict(noise=noise, variance=variance, supported_variance=supported_variance,
                r2=1-noise/variance if noise is not None and variance else None,
                supported_r2=1-noise/supported_variance if noise is not None and supported_variance else None,
                n_anchors=int(retained_anchors.sum()), n_supported=int(supported.sum()),
                coverage=float(supported.sum()/max(1, retained_anchors.sum())))


def _interval(full, deleted, fractions, confidence):
    """For a row mean, pseudovalues equal the individual group means."""
    valid = sum(v is not None and np.isfinite(v) for v in deleted)
    entry = dict(low=None, high=None, se=None, valid_replicates=int(valid))
    if full is None or not np.isfinite(full):
        return dict(entry, status="missing_full_estimate")
    if len(deleted) < 4:
        return dict(entry, status="fewer_than_four_groups")
    if valid != len(deleted):
        return dict(entry, status="missing_delete_group_estimate")

    weights = np.asarray(fractions)
    pseudovalues = full + (1 - weights)/weights * (full - np.asarray(deleted))
    center = np.average(pseudovalues, weights=weights)
    # The group-mean analogue is exact in expectation for independent rows
    # of equal variance, even when the final group has a different length.
    se = float(np.sqrt(np.dot(weights, (pseudovalues-center)**2) / (len(deleted)-1)))
    margin = t.ppf((1+confidence)/2, len(deleted)-1) * se
    return dict(entry, se=se, low=float(full-margin), high=float(full+margin), status="ok")


def block_jackknife(shells, y, *, group_frames=1024, power=2, width=3, skip=0,
                    visits_per_fold=4, confidence=.95):
    """Refit after deleting both endpoints in each contiguous group of increment origins.

    The state scale, distance grid, original anchor times and visit fold labels
    are fixed. Each deletion rechecks support, reselects the fitted shells and
    recomputes both variance denominators. Distances to deleted rows cannot
    contribute through the remaining anchor or partner sets. Consecutive
    nonoverlapping groups give a time-block dispersion diagnostic. Approximate
    t intervals require enough weakly dependent groups and a stable estimator.
    Neither scale-extrapolation error nor future distribution shift is covered.
    Intervals are reported on the unconstrained scale. A deleted group with an
    undefined estimate invalidates the interval for that quantity.
    """
    y = np.asarray(y, dtype=float)
    if y.ndim == 1:
        y = y[:, None]
    if y.ndim != 2 or not len(y) or not np.isfinite(y).all():
        raise ValueError("Expected a nonempty finite response array")
    if not 0 < confidence < 1 or not isinstance(group_frames, (int, np.integer)) or group_frames < 1:
        raise ValueError("Expected a positive integer group size and 0 < confidence < 1")
    anchors, starts = np.asarray(shells.anchor_index), np.asarray(shells.block_start)
    if (not len(anchors) or np.any(anchors < 0) or np.max(anchors) >= len(y)
            or np.any(starts < 0) or np.any(starts >= len(y))):
        raise ValueError("Cached anchors and partner blocks must index these response rows")
    # Each alternating-visit epoch contains one retained block and one gap.
    # Align deletions to these epochs so no retained block straddles a boundary.
    if len(starts) >= 2:
        epoch = int(starts[1] - starts[0])
        if group_frames % epoch:
            raise ValueError("Group size must be a multiple of the retained-block plus gap length")

    options = dict(power=power, width=width, skip=skip, visits_per_fold=visits_per_fold)
    keep = np.ones(len(anchors), dtype=bool)
    whole_fit = fit_shells(shells, **options)
    full = _summary(whole_fit, y, slice(None), anchors, keep)
    # Absorb very short trailing groups rather than giving a handful of last
    # observations a large delete-group influence multiplier.
    cuts = list(range(0, len(y), group_frames))
    if len(cuts) > 1 and (len(y)-cuts[-1])*2 < group_frames:
        cuts.pop()
    cuts.append(len(y))
    times = np.arange(len(y))
    reps = []
    for left, right in zip(cuts, cuts[1:]):
        keep_anchors = (anchors < left) | (anchors >= right)
        keep_partners = (starts < left) | (starts >= right)
        rows = (times < left) | (times >= right)
        fit = fit_shells(shells, anchor_keep=keep_anchors, partner_weights=keep_partners, **options)
        values = _summary(fit, y, rows, anchors, keep_anchors)
        common = fit["support"] & whole_fit["support"] & keep_anchors
        values.update(start=int(left), stop=int(right),
                      fraction_deleted=float((right-left)/len(y)),
                      active_partner_blocks=int(keep_partners.sum()),
                      reselected_shells=int(np.sum(common & (fit["start_shell"] != whole_fit["start_shell"]))))
        reps.append(values)

    fractions = [r["fraction_deleted"] for r in reps]
    names = ("noise", "variance", "supported_variance", "r2", "supported_r2")
    intervals = {k: _interval(full[k], [r[k] for r in reps], fractions, confidence) for k in names}
    coverages = [r["coverage"] for r in reps]
    return dict(estimate=full, confidence=float(confidence), group_frames=int(group_frames),
                group_count=len(reps), intervals=intervals, replicates=reps,
                coverage_range=[min(coverages), max(coverages)])
