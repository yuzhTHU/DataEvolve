"""Estimate a spatial resolution and repeated-visit response contrasts from training data."""
import numpy as np
from scipy.spatial.distance import cdist
from scipy.spatial.distance import pdist, squareform


def _radius_means(x, y, anchors, radii, block):
    """One mean per visited block; alternate retained blocks between the two folds."""
    n, m = len(anchors), len(radii)
    counts = np.zeros((m, n, 2), dtype=int)
    sums = np.zeros((m, n, 2, y.shape[1]))
    starts = np.arange(0, len(x) - block + 1, 2 * block)
    row = np.arange(n)[:, None]
    for b, start in enumerate(starts):
        stop = start + block
        far = (anchors < start - block) | (anchors >= stop + block)
        distances = cdist(x[anchors], x[start:stop])
        order = np.argsort(distances, axis=1)
        sorted_d = np.take_along_axis(distances, order, axis=1)
        cum_y = np.cumsum(y[start:stop][order], axis=1)
        sizes = np.array([np.searchsorted(d, radii, side="right") for d in sorted_d])
        sizes[~far] = 0
        means = cum_y[row, np.maximum(sizes - 1, 0)] / np.maximum(sizes, 1)[..., None]
        sums[:, :, b % 2] += np.swapaxes(means * (sizes > 0)[..., None], 0, 1)
        counts[:, :, b % 2] += (sizes > 0).T
    return sums / np.maximum(counts, 1)[..., None], counts, starts


def _paired_error_se(errors, epochs):
    """Standard error across epoch-average paired losses, weighted by anchor count."""
    _, groups = np.unique(epochs, return_inverse=True)
    n = len(errors)
    residual = np.bincount(groups, weights=errors-errors.mean())
    return np.linalg.norm(residual) / n * np.sqrt(len(residual)/(len(residual)-1))


def _quantile(values, weights, q):
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    k = np.searchsorted(cumulative, q * cumulative[-1], side="left")
    return float(values[order[k]])


def _peer_counts(mask, epochs):
    return np.sum([mask[:, epochs == group].any(axis=1) for group in np.unique(epochs)], axis=0)


def _shells(mu, distance, far, epochs, h, scale_y, min_visits):
    """For each anchor, give equal weight to its eligible partner epochs inside a shell."""
    change_a = squareform(pdist(mu[:, 0]))
    change_b = squareform(pdist(mu[:, 1]))
    change_mean = squareform(pdist(mu.mean(axis=1)))
    cross = 2 * change_mean**2 - (change_a**2 + change_b**2)/2
    amplitude = np.maximum(change_a, change_b)
    profile = []
    left = h
    while left <= distance.max():
        mask = (distance >= left) & (distance < 2*left) & far
        support = _peer_counts(mask, epochs)
        eligible = support >= min_visits
        record = dict(inner_rms=float(left), outer_rms=float(2*left),
                      supported_anchors=int(eligible.sum()), anchors=len(support),
                      pair_mass_coverage=float(eligible.mean()))
        if eligible.sum() >= max(24, np.ceil(.15*len(support))):
            weights = np.zeros_like(distance)
            for group in np.unique(epochs):
                group_mask = mask[:, epochs == group]
                weights[:, epochs == group] = group_mask / np.maximum(1, group_mask.sum(axis=1)[:, None])
            weights = weights[eligible]/support[eligible, None]
            active = weights > 0
            w = weights[active]
            amp = amplitude[eligible][active]
            cross_values = cross[eligible][active]
            cross_mean = np.average(cross_values, weights=w)
            disagreement_sq = change_a[eligible][active]**2 + change_b[eligible][active]**2 - 2*cross_values
            disagreement = np.sqrt(max(0., np.average(disagreement_sq, weights=w)))
            fold_semivar = [.5 * np.average(changes[eligible][active]**2, weights=w) * scale_y**2
                            for changes in (change_a, change_b)]
            record.update(directed_pairs=int(len(w)),
                          fold_semivariances_raw=[float(value) for value in fold_semivar],
                          fold_contrast_rms_over_sqrt2_raw=float(np.sqrt(np.mean(fold_semivar))),
                          repeated_contrast_sq_raw=float(cross_mean * scale_y**2),
                          typical_amplitude_raw=float(np.sqrt(max(cross_mean, 0)) * scale_y),
                          fold_contrast_disagreement_rms_raw=float(disagreement * scale_y),
                          amplitude_quantiles_raw={})
            for q in (.9, .95, .99):
                key = str(q)
                record["amplitude_quantiles_raw"][key] = _quantile(amp, w, q) * scale_y
        profile.append(record)
        left *= 2
    return profile


def calibrate_support(x_train, y_train, *, block=256, n_anchors=512, visits_per_fold=4, coverage=.8):
    """Use separated repeated visits and leave-block-out comparison across ball radii.

    Each shell quantile describes the magnitude of differences between training local
    means. Using it to bound all supported prediction pairs in that distance range
    places an additional assumption on the function being evaluated.
    """
    x, y = np.asarray(x_train, dtype=float), np.asarray(y_train, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    if y.ndim == 1:
        y = y[:, None]
    if len(x) != len(y) or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Expected finite state and response arrays of equal length")
    center_x, center_y = x.mean(axis=0), y.mean(axis=0)
    x, y = x-center_x, y-center_y
    sx, sy = np.sqrt(np.sum(x*x)/len(x)), np.sqrt(np.sum(y*y)/len(y))
    if not min(sx, sy) > 0:
        raise ValueError("Positive state and response total variation is required")
    x, y = x / sx, y / sy
    anchors = np.rint(np.linspace(0, len(x)-1, min(n_anchors, len(x)))).astype(int)
    radii = 2.**(np.arange(-14,9)/2)
    mu, counts, starts = _radius_means(x, y, anchors, radii, block)
    supported = counts.min(axis=2) >= visits_per_fold
    fractions = supported.mean(axis=1)
    radius_profile = [dict(radius_rms=float(r), core_coverage=float(frac),
                           median_visits=float(np.median(k.sum(axis=1))))
                      for r, frac, k in zip(radii, fractions, counts)]
    result = dict(state_rms=float(sx), response_rms=float(sy), state_mean_raw=center_x.tolist(),
                  response_mean_raw=center_y.tolist(), n_train=len(x), anchors=len(anchors),
                  block_frames=block, retained_blocks=len(starts), visits_per_fold=visits_per_fold,
                  support_target=coverage, radius_profile=radius_profile,
                  shell_profile=[], modulus_bins=[],
                  status="unsupported")
    ok = np.flatnonzero(fractions >= coverage)
    if len(ok) == 0:
        result["reason"] = "No radius covers the required fraction of repeated visits"
        return result
    first = ok[0]
    core = supported[first]
    result.update(support_radius_raw=float(radii[first]*sx), support_radius_rms=float(radii[first]),
                  core_anchors=int(core.sum()), core_fraction=float(core.mean()))
    ids = anchors[core]
    distance = squareform(pdist(x[ids]))
    far = abs(ids[:, None]-ids) > block
    epochs = ids // (2*block)
    # Candidate h must also support a comparison beyond h. Exclude radii extending beyond
    # almost the entire design, even if a nearly constant predictor would prefer them.
    losses = {}
    for k in ok:
        r = radii[k]
        partners = _peer_counts((distance >= r) & (distance < 4*r) & far, epochs)
        usable = np.mean(partners >= 2*visits_per_fold)
        residual = y[ids] - mu[k, core].mean(axis=1)
        losses[k] = np.sum(residual**2, axis=1)
        radius_profile[k].update(peer_epoch_coverage=float(usable),
                                 common_core_mse_rms=float(losses[k].mean()))
    candidates = [k for k in ok if radius_profile[k]["peer_epoch_coverage"] >= coverage]
    if not candidates or len(np.unique(epochs)) < 2:
        result["reason"] = "No radius supports both repeated visits and separated contrasts"
        return result
    best = min(candidates, key=lambda k: losses[k].mean())
    near_best = []
    for k in candidates:
        paired = losses[k] - losses[best]
        se = float(_paired_error_se(paired, epochs))
        radius_profile[k].update(paired_delta_mse=float(paired.mean()), paired_epoch_se=se)
        if paired.mean() <= se + 1e-12:
            near_best.append(k)
    selected = max(near_best)
    h = radii[selected]
    shell = _shells(mu[selected, core], distance, far, epochs, h, sy, 2*visits_per_fold)
    result.update(radius_raw=float(h*sx), radius_in_state_rms=float(h),
                  selected_coverage=float(fractions[selected]), best_mse_radius_rms=float(radii[best]),
                  selected_core_mse_rms=float(losses[selected].mean()),
                  selected_core_r2=float(1 - losses[selected].sum()/np.sum((y[ids]-y[ids].mean(axis=0))**2)),
                  shell_profile=shell)
    # Only consecutive shells starting at h can support the plateau and its continuation.
    amplitude = dict.fromkeys(("0.9", "0.95", "0.99"), 0.)
    bins = []
    for row in shell:
        if "amplitude_quantiles_raw" not in row:
            break
        amplitude = {q: max(amplitude[q], row["amplitude_quantiles_raw"][q]) for q in amplitude}
        bins.append(dict(max_distance_raw=float(row["outer_rms"]*sx), amplitudes_raw=amplitude))
    if not bins:
        result["reason"] = "The first annulus lacks enough eligible contrasts for a sub-h plateau"
        return result
    result.update(status="ok", modulus_bins=bins)
    return result


def make_modulus(calibration, quantile="0.95"):
    """Return a step allowance on raw distances, unrestricted beyond supported training shells."""
    key = str(float(quantile))
    bins = calibration["modulus_bins"]
    if not bins or calibration["status"] != "ok":
        raise ValueError("Calibration did not identify an adequately supported modulus")
    right = np.array([row["max_distance_raw"] for row in bins])
    amplitude = np.array([row["amplitudes_raw"][key] for row in bins] + [np.inf])

    def modulus(distance):
        distance = np.asarray(distance)
        if np.any(distance < 0):
            raise ValueError("Distances must be nonnegative")
        allowance = amplitude[np.searchsorted(right, distance)]
        return np.where(distance == 0, 0., allowance)

    return modulus


def query_support(x_train, y_train, x_query, radius_raw, *, block=256, visits_per_fold=4):
    """Assess later query states with a pre-frozen raw radius and two separated training folds.

    Query-to-training time separation is supplied by the chronological split. An unsupported
    query receives the training-mean prediction. Counts give the number of visited blocks
    in each fold. Temporal dependence can persist across the gaps between blocks.
    """
    x, y, q = (np.asarray(a, dtype=float) for a in (x_train, y_train, x_query))
    if x.ndim == 1:
        x = x[:, None]
    if y.ndim == 1:
        y = y[:, None]
    if q.ndim == 1:
        q = q[:, None]
    counts = np.zeros((len(q), 2), dtype=int)
    sums = np.zeros((len(q), 2, y.shape[1]))
    for b, start in enumerate(range(0, len(x) - block + 1, 2*block)):
        match = cdist(q, x[start:start + block]) <= radius_raw
        size = match.sum(axis=1)
        sums[:, b % 2] += (match @ y[start:start + block]) / np.maximum(1, size[:, None])
        counts[:, b % 2] += size > 0
    mask = np.all(counts >= visits_per_fold, axis=1)
    prediction = np.tile(y.mean(axis=0), (len(q), 1))
    prediction[mask] = (sums[mask] / counts[mask, :, None]).mean(axis=1)
    return mask, prediction, counts
