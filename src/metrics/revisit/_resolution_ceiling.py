"""Select a revisit-supported spatial partition and estimate a conditional R² ceiling."""
import numpy as np
from scipy.stats import t


def _matrix(values):
    a = np.asarray(values, dtype=float)
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2 or not len(a) or not a.shape[1] or not np.isfinite(a).all():
        raise ValueError("Expected a nonempty finite matrix")
    return a


def _retain(start, stop, block):
    starts = np.arange(start, stop - block + 1, 2 * block, dtype=int)
    rows = (starts[:, None] + np.arange(block)).ravel()
    return rows, np.repeat(np.arange(len(starts)), block), starts


def _stats(labels, groups, values, cells):
    """Counts, vector sums and sums of squared norms within each block and cell."""
    idx = groups * cells + labels
    shape = (groups[-1] + 1, cells)
    size = np.prod(shape)
    def totals(weights):
        return np.bincount(idx, weights, minlength=size).reshape(shape)
    return (totals(None), np.stack([totals(col) for col in values.T], axis=-1),
            totals(np.einsum("ij,ij->i", values, values)))


def _cell_pair_risks(count, sums, squares):
    """Per-cell mean half squared distance over all cross-block pairs."""
    n, s, q = count.sum(axis=0), sums.sum(axis=0), squares.sum(axis=0)
    pairs = n * n - np.sum(count * count, axis=0)  # ordered cross-block pairs
    within = n * q - np.sum(s * s, axis=1)
    within -= np.sum(count * squares - np.sum(sums * sums, axis=2), axis=0)
    # within is a sum of nonnegative *unordered* pair distances squared.
    w = np.divide(np.maximum(within, 0.), pairs, out=np.zeros_like(q), where=pairs > 0)
    return n, s, q, pairs, w


def _risks(stats, reference, omit=None):
    """Within-cell semivariance of pairs whose observations come from different blocks.

    A cell with only one observed block contributes zero to the optimistic risk
    and the squared error of its fixed pilot prediction to the pessimistic risk.
    Both sums use *all* held-out observations in the denominator.
    """
    count, sums, squares = stats
    if omit is not None:
        keep = np.arange(len(count)) != omit
        count, sums, squares = count[keep], sums[keep], squares[keep]
    n, s, q, pairs, w = _cell_pair_risks(count, sums, squares)
    mass = n.sum()
    low = np.dot(n, w) / mass
    missing = (pairs == 0) & (n > 0)
    ref = reference[missing]
    err = q[missing] - 2 * np.sum(s[missing] * ref, axis=1) + n[missing] * np.sum(ref * ref, axis=1)
    high = low + np.sum(np.maximum(0., err)) / mass
    return float(low), float(high), float(1. - n[missing].sum() / mass)


def _divide(x, labels, cells, sd):
    """Split all leaves at a median along their largest standardized-variance axis."""
    cuts = []
    for cell in range(cells):
        v = x[labels == cell]
        axis = int(np.argmax(np.var((v - v[0]) / sd, axis=0)))
        values = np.sort(v[:, axis])
        gaps = np.flatnonzero(values[:-1] < values[1:])
        if not len(gaps):
            return None
        cut = gaps[np.argmin(abs(2 * (gaps + 1) - len(v)))]
        lower, upper = values[cut:cut+2]
        mid = .5 * lower + .5 * upper
        cuts.append(dict(axis=axis, threshold=float(mid if lower <= mid < upper else lower)))
    return cuts


def _children(x, labels, cuts):
    axes = np.array([c["axis"] for c in cuts])
    thresholds = np.array([c["threshold"] for c in cuts])
    return 2 * labels + (x[np.arange(len(x)), axes[labels]] > thresholds[labels])


def _pilot_levels(x, y, groups):
    # A scalar RMS retains physical Euclidean distance in the radius summary.
    # Coordinate-wise scaling only chooses the split axis.
    sd = x.std(axis=0)
    sd[sd == 0] = 1.
    rms = np.sqrt(np.mean(np.sum((x - x.mean(axis=0)) ** 2, axis=1)))
    labels = np.zeros(len(x), dtype=int)
    cuts, preds, losses, profile, leaf_details = [], [], [], [], []
    depth = 0
    while True:
        cells = 2**depth
        count, sums, _ = _stats(labels, groups, y, cells)
        visits = (count > 0).sum(axis=0)
        if visits.min() < 4:
            break
        total_n, total_y = count.sum(axis=0), sums.sum(axis=0)
        pred = total_y / total_n[:, None]
        centered = y - (total_y[labels] - sums[groups, labels]) / (
            total_n[labels] - count[groups, labels])[:, None]
        row_loss = np.einsum("ij,ij->i", centered, centered)
        per_block = np.bincount(groups, row_loss) / np.bincount(groups)
        xstats = _stats(labels, groups, x - x.mean(axis=0), cells)
        radii2 = 2 * _cell_pair_risks(*xstats)[-1]
        spatial = np.average(radii2, weights=total_n)
        leaf_details.append([dict(cell=i, observations=int(total_n[i]),
                                  visited_blocks=int(visits[i]),
                                  radius_rms=float(np.sqrt(radii2[i])/rms) if rms else 0.)
                             for i in range(cells)])
        profile.append(dict(depth=depth, min_visited_blocks=int(visits.min()),
                            radius_rms=float(np.sqrt(spatial) / rms) if rms else 0.,
                            mean_cv_loss=float(per_block.mean())))
        preds.append(pred)
        losses.append(per_block)
        if total_n.min() < 8:  # each of the two children needs four separate visits
            break
        candidate = _divide(x, labels, cells, sd)
        if candidate is None:
            break
        child = _children(x, labels, candidate)
        child_visits = np.bincount(groups * (2*cells) + child,
                                   minlength=(groups[-1]+1)*2*cells).reshape(-1, 2*cells)
        if (child_visits > 0).sum(axis=0).min() < 4:
            break
        cuts.append(candidate)
        labels = child
        depth += 1

    best = int(np.argmin([p["mean_cv_loss"] for p in profile]))
    for p, loss in zip(profile, losses):
        diff = loss - losses[best]
        se = diff.std(ddof=1) / np.sqrt(len(diff))
        p.update(paired_loss_difference=float(diff.mean()), paired_se=float(se),
                 within_one_se=bool(diff.mean() <= se))
    selected = next(p["depth"] for p in profile if p["within_one_se"])
    for d in {selected, len(cuts)}:
        profile[d]["leaves"] = leaf_details[d]
    return cuts, preds, profile, selected, best


def _jack_upper(point, deleted, confidence):
    if not np.isfinite(point) or not np.all(np.isfinite(deleted)):
        return 1., None
    b = len(deleted)
    se = np.std(deleted, ddof=1) * (b-1) / np.sqrt(b)
    return float(np.clip(point + t.ppf(confidence, b-1) * se, 0., 1.)), float(se)


def revisit_resolution_ceiling(x, y, *, block=256, confidence=.95):
    """Estimate predictable R² from separated training visits, with no slope parameter.

    Only the first half selects the partition and prediction scale. The later
    half measures within-cell variability by cross-block pairs. An approximate
    one-sided block-jackknife upper limit for the unrestricted population oracle
    additionally assumes that its unresolved variance at the finest supported
    partition is at most the last observed refinement gain. The gain compares
    depths d and d-p with p the number of nonconstant pilot input coordinates.
    The intervals require a representative stationary visit distribution,
    representative within-cell pairs and sufficiently independent time blocks.
    They condition on the frozen pilot. If the octave is unavailable the
    original-state upper limit is 1. No test inputs, labels or formulas enter.
    """
    x, y = _matrix(x), _matrix(y)
    if len(x) != len(y) or not isinstance(block, (int, np.integer)) or block < 1:
        raise ValueError("Expected aligned training rows and a positive integer block")
    if not .5 < confidence < 1.:
        raise ValueError("Expected a one-sided confidence level strictly between .5 and 1")
    mid = len(x) // 2
    pilot, g, ps = _retain(0, mid, block)
    audit, h, hs = _retain(mid + block, len(x), block)
    result = dict(status="insufficient_time_blocks", r2_upper=1., r2_estimate=None,
                  r2_resolved_upper=None, conditional_point=None, r2_coarse=None, r2_fine_bracket=None,
                  r2_fine=None, fine_depth=None, coarse_depth=None, selected_depth=None,
                  radius_rms=None, fine_radius_rms=None, coarse_radius_rms=None,
                  root_predictive_r2=None, selected_predictive_r2=None, fine_predictive_r2=None,
                  formula_class=None, evaluation_profile=[], pilot_profile=[], tree_splits=[],
                  block=int(block), confidence=float(confidence), pilot_block_starts=ps.tolist(),
                  evaluation_block_starts=hs.tolist(), n_pilot=len(pilot), n_evaluation=len(audit))
    if len(ps) < 4 or len(hs) < 4:
        return result
    yp = y[pilot] - y[pilot].mean(axis=0)
    ya = y[audit] - y[pilot].mean(axis=0)
    cuts, preds, profile, selected, best = _pilot_levels(x[pilot], yp, g)
    fine = len(cuts)
    steps = int(np.sum(np.ptp(x[pilot], axis=0) > 0))
    coarse = max(0, fine - steps)
    result.update(selected_depth=selected, fine_depth=fine, coarse_depth=coarse,
                  octave_levels=steps, best_predictive_depth=best,
                  tree_splits=cuts, pilot_profile=profile, radius_rms=profile[selected]["radius_rms"],
                  fine_radius_rms=profile[fine]["radius_rms"], coarse_radius_rms=profile[coarse]["radius_rms"])
    labels = np.zeros(len(audit), dtype=int)
    stats, risks = [], []
    predictive_total = np.sum((ya - ya.mean(axis=0))**2)
    for depth, pred in enumerate(preds):
        s = _stats(labels, h, ya, 2**depth)
        stats.append(s)
        low, high, cov = _risks(s, pred)
        risks.append((low, high, cov))
        v = risks[0][0]
        prediction_loss = np.sum((ya - pred[labels])**2)
        score = float(1. - prediction_loss/predictive_total) if predictive_total > 0 else None
        result["evaluation_profile"].append(dict(
            depth=depth, coverage=cov, optimistic_risk=low, pessimistic_risk=high,
            r2=float(1.-low/v) if cov == 1. and v > 0 else None,
            r2_optimistic=float(1.-low/v) if v > 0 else None, predictive_r2=score))
        if depth == coarse:
            coarse_ids = labels
        if depth < fine:
            labels = _children(x[audit], labels, cuts[depth])
    curve = result["evaluation_profile"]
    result.update(selected_predictive_r2=curve[selected]["predictive_r2"],
                  fine_predictive_r2=curve[fine]["predictive_r2"],
                  root_predictive_r2=curve[0]["predictive_r2"])
    variance = risks[0][0]
    if np.all(y[audit] == y[audit][0]) or variance <= 0.:
        return dict(result, status="zero_evaluation_variance")
    rf, rc = 1.-risks[fine][0]/variance, 1.-risks[coarse][1]/variance
    result.update(r2_estimate=curve[fine]["r2"], r2_fine=rf, r2_coarse=rc,
                  r2_fine_bracket=[1.-risks[fine][1]/variance, rf],
                  evaluation_variance=variance, fine_coverage=risks[fine][2],
                  coarse_coverage=risks[coarse][2])
    if steps < 1 or fine < steps:
        return dict(result, status="no_full_refinement")
    from ._resolution_formula import resolution_formula_bound
    result["formula_class"] = resolution_formula_bound(y[audit], coarse_ids, labels)
    if risks[fine][2] <= 0.:
        return dict(result, status="no_evaluation_revisits")
    deleted_upper, deleted_fine = [], []
    for group in range(len(hs)):
        v = _risks(stats[0], preds[0], group)[0]
        wf = _risks(stats[fine], preds[fine], group)[0]
        wc = _risks(stats[coarse], preds[coarse], group)[1]
        deleted_upper.append(1.+(wc-2*wf)/v if v > 0. else np.nan)
        deleted_fine.append(1.-wf/v if v > 0. else np.nan)
    point = 2*rf-rc
    upper, se = _jack_upper(point, deleted_upper, confidence)
    resolved, resolved_se = _jack_upper(rf, deleted_fine, confidence)
    return dict(result, status="ok" if se is not None else "jackknife_unavailable",
                conditional_point=float(np.clip(point, 0., 1.)), conditional_point_raw=point,
                r2_upper=upper, conditional_se=se, r2_resolved_upper=resolved,
                resolved_se=resolved_se)
