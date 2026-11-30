"""Back-test the conditional revisit ceiling on a finer, initially hidden scale."""
import numpy as np
from scipy.stats import t

from ._resolution_ceiling import (
    _children, _jack_upper, _matrix, _pilot_levels, _retain, _risks, _stats,
)


def _level_risks(labels, groups, centered_y, cells, reference):
    """Rows: full sample, then delete each block. Columns: low/high risk and coverage."""
    stats = _stats(labels, groups, centered_y, cells)
    return np.array([_risks(stats, reference)] + [
        _risks(stats, reference, omitted) for omitted in range(groups[-1] + 1)
    ])


def _forecast(coarse, middle, variance):
    """Missing-cell favorable upper extrapolation using *only* two revealed scales."""
    return 1. + (coarse[:, 1] - 2*middle[:, 0]) / variance


def _assess_reveal(coarse, middle, hidden, variance, forecast, confidence):
    """Propagate missing-cell imputations and delete the same blocks on all scales."""
    hidden_lo = 1. - hidden[:, 1] / variance
    hidden_hi = 1. - hidden[:, 0] / variance
    forecast_low = 1. + (coarse[:, 0] - 2*middle[:, 1]) / variance
    delta_lo, delta_hi = hidden_lo - forecast, hidden_hi - forecast_low
    upper, _ = _jack_upper(forecast[0], forecast[1:], confidence)
    nblocks = len(variance) - 1
    factor = t.ppf(confidence, nblocks-1) * (nblocks-1) / np.sqrt(nblocks)
    # These are two separate one-sided limits; their joint coverage is not 95%.
    low = delta_lo[0] - factor*np.std(delta_lo[1:], ddof=1)
    high = delta_hi[0] + factor*np.std(delta_hi[1:], ddof=1)
    usable = all(np.min(level[:, 2]) > 0. for level in (coarse, middle, hidden))
    if not usable:
        status = "unavailable"
    elif high <= 0.:
        status = "supported"
    elif low > 0.:
        status = "contradicted"
    else:
        status = "inconclusive"
    return dict(forecast_point=float(forecast[0]), forecast_upper=upper,
                hidden_bracket=[float(hidden_lo[0]), float(hidden_hi[0])],
                delta_bracket=[float(delta_lo[0]), float(delta_hi[0])],
                delta_lower=float(low), delta_upper=float(high), status=status,
                point_miss=bool(delta_lo[0] > 0.) if usable else None,
                nominal_miss=bool(hidden_lo[0] > upper) if usable else None,
                revisit_coverage=[float(z[0, 2]) for z in (coarse, middle, hidden)])


def hidden_resolution_audit(x, y, *, block=256, confidence=.95):
    """Hide one last spatial refinement, then test its predictable R² using training only.

    A refinement spans p binary tree levels for p nonconstant pilot coordinates.
    Before scoring each hidden level h, predict its ceiling from h-p and h-2p.
    The primary gate uses only the finest complete triple. A paired delete-block
    one-sided upper limit on D = S_hidden - 2*S_middle + S_coarse must be at
    most zero to keep the old conditional cap. Less conservative screening
    policies are reported separately. A pass tests observed-scale transfer;
    inference below the finest resolution still requires the original tail
    assumption, stable laws and representative, weakly dependent time blocks.
    """
    x, y = _matrix(x), _matrix(y)
    if len(x) != len(y) or not isinstance(block, (int, np.integer)) or block < 1:
        raise ValueError("Expected aligned training rows and a positive integer block")
    if not .5 < confidence < 1.:
        raise ValueError("Expected a one-sided confidence level strictly between .5 and 1")
    mid = len(x) // 2
    pilot, g, ps = _retain(0, mid, block)
    audit, h, hs = _retain(mid + block, len(x), block)
    result = dict(status="unavailable", base_upper=1., guarded_upper=1.,
                  point_guarded_upper=1., rejection_guarded_upper=1., hidden_depth=None,
                  point_miss=None, nominal_miss=None, tests=[], confidence=float(confidence))
    if len(ps) < 4 or len(hs) < 4 or np.all(y[audit] == y[audit][0]):
        return result
    center = y[pilot].mean(axis=0)
    cuts, preds, _, _, _ = _pilot_levels(x[pilot], y[pilot] - center, g)
    finest = len(cuts)
    stride = int(np.sum(np.ptp(x[pilot], axis=0) > 0))
    if stride < 1 or finest < stride:
        return result
    centered_y = y[audit] - center
    labels = np.zeros(len(audit), dtype=int)
    levels = []
    for depth, pred in enumerate(preds):
        # At this point no within-cell response information at this depth has
        # entered the forecast. Both prediction and reveal use the same held rows.
        if depth >= 2*stride:
            coarse, middle = levels[depth-2*stride], levels[depth-stride]
            forecast = _forecast(coarse, middle, variance)
        level = _level_risks(labels, h, centered_y, 2**depth, pred)
        levels.append(level)
        if depth == 0:
            variance = level[:, 0]
            if np.any(variance <= 0.) or not np.all(np.isfinite(variance)):
                return result
        if depth >= 2*stride:
            row = _assess_reveal(coarse, middle, level, variance, forecast, confidence)
            row.update(coarse_depth=depth-2*stride, middle_depth=depth-stride, hidden_depth=depth)
            result["tests"].append(row)
        if depth < finest:
            labels = _children(x[audit], labels, cuts[depth])
    if levels[-1][0, 2] > 0.:
        base = _forecast(levels[finest-stride], levels[finest], variance)
        result["base_upper"], _ = _jack_upper(base[0], base[1:], confidence)
    if result["tests"]:
        primary = result["tests"][-1]
        result.update({k: primary[k] for k in ("status", "point_miss", "nominal_miss", "hidden_depth")})
        if primary["status"] == "supported":
            result["guarded_upper"] = result["base_upper"]
        if primary["status"] in ("supported", "inconclusive"):
            result["rejection_guarded_upper"] = result["base_upper"]
        if primary["point_miss"] is False:
            result["point_guarded_upper"] = result["base_upper"]
    return result
