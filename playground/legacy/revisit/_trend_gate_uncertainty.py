"""Paired time-block sensitivity of cross-fitted raw, full and gated nugget estimates."""
import numpy as np

from ._nugget import fit_shells, gather_shells
from ._nugget_uncertainty import _interval


def _groups(parts, group_frames):
    """Split each half along its own visit epochs; share the central guard between groups."""
    (_, first_stop), (second_start, last_stop) = parts
    middle = (first_stop + second_start) // 2
    edges = [0]
    for half, (start, stop) in enumerate(parts):
        local = list(range(start + group_frames, stop, group_frames))
        if local and 2 * (stop - local[-1]) < group_frames:
            local.pop()
        edges.extend(local)
        edges.append(middle if half == 0 else last_stop)
    return list(zip(edges, edges[1:]))


def _direction(x, y, prediction, block, n_anchors):
    corrections = (("raw", np.zeros_like(y)), ("full", prediction["raw_prediction"]),
                   ("gated", prediction["gated_prediction"]))
    caches = {}
    for name, correction in corrections:
        if np.shape(correction) != y.shape or not np.isfinite(correction).all():
            raise ValueError("Each trend must match the held response shape and be finite")
        caches[name] = gather_shells(x, y - correction, block=block, n_anchors=n_anchors)
    weights = np.asarray(prediction["weight"])
    if weights.shape != (len(y),) or not np.isfinite(weights).all():
        raise ValueError("Expected one finite gate weight per held row")
    return caches, weights


def _estimate(cache_pair, keep_pair, measured_y, visits):
    noise_sums = dict(raw=0., full=0., gated=0.)
    n_supported = n_anchors = n_kept = 0
    weight_sum = 0.
    half_support = []
    for (caches, weights), keep in zip(cache_pair, keep_pair):
        geometry = caches["raw"]
        anchors = keep[geometry.anchor_index]
        partners = keep[geometry.block_start]
        baseline = None
        for name, cache in caches.items():
            fit = fit_shells(cache, anchor_keep=anchors, partner_weights=partners,
                             visits_per_fold=visits)
            if baseline is None:
                baseline = fit["start_shell"]
            elif not np.array_equal(baseline, fit["start_shell"]):
                raise ValueError("Raw and corrected responses used different fitted shells")
            noise_sums[name] += float(np.sum(fit["intercept"][fit["support"]]))
        supported = int(np.sum(baseline >= 0))
        half_support.append(supported)
        n_supported += supported
        n_anchors += int(anchors.sum())
        weight_sum += float(weights[keep].sum())
        n_kept += int(keep.sum())

    variance = float(np.var(measured_y, axis=0).sum())
    out = dict(variance=variance, n_supported=n_supported, support_coverage=n_supported / n_anchors,
               half_support=half_support, mean_gate=weight_sum / n_kept)
    for name, total in noise_sums.items():
        noise = total / n_supported if n_supported else None
        out[name + "_noise"] = noise
        out[name + "_r2"] = 1 - noise / variance if noise is not None and variance > 0 else None
    for name in ("raw", "full"):
        out["gated_minus_" + name] = (
            out["gated_r2"] - out[name + "_r2"] if out["gated_r2"] is not None else None
        )
    return out


def trend_gate_jackknife(x, y, *, parts=None, group_frames=2048, block=256, n_anchors=256,
                         visits_per_fold=4, confidence=.95, gate_fit=None, local_fit=None):
    """Refit the opposite direction after deleting each time group in the training recording.

    The period in the central guard contributes only to the common response variance.
    Anchor times, distance-grid normalization and visit epochs of each evaluation half
    remain fixed. Deletions reselect shell support, retrain the opposite-half pilot
    and gate with their original temporal coordinates, and recompute the common
    variance. The paired t intervals summarize temporal sampling variation under a
    weak-dependence approximation. Extrapolation bias and a future change of law
    lie outside their scope.
    """
    if gate_fit is None:
        from ._trend_gate import gated_local_trend
        gate_fit = gated_local_trend
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if y.ndim == 1:
        y = y[:, None]
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or y.ndim != 2 or len(x) != len(y):
        raise ValueError("Expected aligned states and responses")
    if parts is None:
        mid = len(x) // 2
        parts = ((0, mid - block // 2), (mid + block // 2, len(x)))
    if (parts[0][0] != 0 or parts[1][1] != len(x)
            or not 0 < parts[0][1] <= parts[1][0] < len(x)
            or group_frames <= 0 or block <= 0 or group_frames % (2 * block)
            or not 0 < confidence < 1):
        raise ValueError("Expected two ordered halves and deletion lengths aligned with visit epochs")
    times = np.arange(len(x))
    indices = [times[a:b] for a, b in parts]
    full_keep = [np.ones(len(idx), dtype=bool) for idx in indices]

    def train(i, pilot_keep):
        query = indices[i]
        pilot = indices[1 - i][pilot_keep]
        opts = {"local_fit": local_fit} if local_fit is not None else {}
        pred = gate_fit(x[pilot], y[pilot], x[query], pilot_time=np.flatnonzero(pilot_keep),
                        pilot_length=len(pilot_keep), block=block, **opts)
        return _direction(x[query], y[query], pred, block, n_anchors)

    caches = [train(i, full_keep[1 - i]) for i in (0, 1)]
    full = _estimate(caches, full_keep, y, visits_per_fold)
    reps = []
    for left, right in _groups(parts, group_frames):
        keep = (times < left) | (times >= right)
        keep_pair = [keep[idx] for idx in indices]
        refitted = list(caches)
        for i in (0, 1):
            if not keep_pair[1 - i].all():
                refitted[i] = train(i, keep_pair[1 - i])
        estimate = _estimate(refitted, keep_pair, y[keep], visits_per_fold)
        reps.append(dict(estimate, start=left, stop=right, fraction_deleted=(right - left) / len(x)))
    frac = [r["fraction_deleted"] for r in reps]
    keys = ("raw_noise", "full_noise", "gated_noise", "raw_r2", "full_r2", "gated_r2",
            "gated_minus_raw", "gated_minus_full", "mean_gate")
    intervals = {k: _interval(full[k], [r[k] for r in reps], frac, confidence) for k in keys}
    return dict(estimate=full, intervals=intervals, replicates=reps, group_count=len(reps),
                group_frames=group_frames, confidence=confidence, parts=parts)
