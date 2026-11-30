"""Falsify a proposed population ceiling with an independently fitted predictor."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import t

from ._resolution_ceiling import _children, _matrix, _retain, revisit_resolution_ceiling


def _nearest_visits(x, query, groups, exclude):
    distances, indices = [], []
    for block_id in np.unique(groups):
        rows = np.flatnonzero(groups == block_id)
        d, i = cKDTree(x[rows]).query(query)
        if exclude is not None:
            d[exclude == block_id] = np.inf
        distances.append(d)
        indices.append(rows[i])
    distances = np.stack(distances, axis=1)
    order = np.argsort(distances, axis=1, kind="stable")
    return (np.take_along_axis(distances, order, axis=1),
            np.take_along_axis(np.stack(indices, axis=1), order, axis=1))


def _local_predictions(x, y, q, distances, indices, k, affine):
    ids = indices[:, :k]
    radius = distances[:, k-1:k]
    scale = np.where(radius > 0, radius, 1.)
    # Same Gaussian weighting as the existing query-centered local linear fit.
    weights = np.exp(-(distances[:, :k]/scale)**2)
    if not affine:
        return np.einsum("ij,ijk->ik", weights**2, y[ids]) / (weights**2).sum(axis=1)[:, None]
    offsets = (x[ids] - q[:, None, :]) / scale[:, :, None]
    design = np.concatenate((np.ones((*ids.shape, 1)), offsets), axis=2)
    inverse = np.linalg.pinv(weights[:, :, None]*design, rcond=1e-10)
    return np.einsum("ij,ijk->ik", inverse[:, 0, :]*weights, y[ids])


def _fit_witness(x, y, groups, query):
    """Choose input projection, neighbors, and local averaging or affine fit using pilot CV."""
    nblocks = len(np.unique(groups))
    means = np.stack([y[groups != i].mean(axis=0) for i in range(nblocks)])
    best_loss = np.square(y - means[groups]).sum(axis=1).mean()
    selected = dict(method="constant")
    best_prediction = np.broadcast_to(y.mean(axis=0), (len(query), y.shape[1]))
    columns = tuple(np.flatnonzero(np.ptp(x, axis=0)))
    projections = list(dict.fromkeys([(j,) for j in columns] + ([columns] if columns else [])))
    for cols in projections:
        z = x[:, cols]
        sd = z.std(axis=0)
        z, q = z/sd, query[:, cols]/sd
        distances, indices = _nearest_visits(z, z, groups, groups)
        choice = None
        k = 4
        while k < nblocks:
            for affine in (False, True):
                if affine and k < len(cols) + 2:
                    continue
                pred = _local_predictions(z, y, z, distances, indices, k, affine)
                loss = np.square(y-pred).sum(axis=1).mean()
                if loss < best_loss:
                    best_loss, choice = loss, (k, affine)
            k *= 2
        if choice is not None:
            k, affine = choice
            selected = dict(method="local_affine" if affine else "local_mean",
                            columns=list(map(int, cols)), blocks=k)
            dist, idx = _nearest_visits(z, q, groups, None)
            best_prediction = _local_predictions(z, y, q, dist, idx, k, affine)
    return best_prediction, selected


def revisit_witness_audit(x, y, *, block=256, confidence=.95):
    """Return a training-only falsification of the last-octave budget.

    The predictor is chosen on the pilot only. A positive one-sided lower endpoint
    for (2 W_f - W_c - MSE_predictor) / V challenges the population tail assumption.
    An undetected contradiction leaves the original *conditional* ceiling in force.
    The delete-block t calculation is approximate for representative, weakly
    dependent visits. It does not turn a negative test into a coverage certificate.
    """
    from ._resolution_audit import _level_risks

    x, y = _matrix(x), _matrix(y)
    base = revisit_resolution_ceiling(x, y, block=block, confidence=confidence)
    result = dict(status=base["status"], original_upper=base["r2_upper"],
                  screened_upper=1., witness=None, detected=None)
    if base["status"] != "ok":
        return result
    mid = len(x)//2
    pilot, g, _ = _retain(0, mid, block)
    audit, h, starts = _retain(mid+block, len(x), block)
    xp, xa = x[pilot], x[audit]
    center = y[pilot].mean(axis=0)
    yp, ya = y[pilot]-center, y[audit]-center
    pred, method = _fit_witness(xp, yp, g, xa)
    errors = np.sum((ya-pred)**2, axis=1)
    block_loss = np.bincount(h, errors) / block
    n = len(starts)
    mse = np.r_[block_loss.mean(), (block_loss.sum()-block_loss)/(n-1)]
    ids_p, ids_a = np.zeros(len(pilot), dtype=int), np.zeros(len(audit), dtype=int)
    levels = {}
    for depth in range(base["fine_depth"]+1):
        if depth in (0, base["coarse_depth"], base["fine_depth"]):
            cells = 2**depth
            counts = np.bincount(ids_p, minlength=cells)
            ref = np.stack([np.bincount(ids_p, col, minlength=cells) / counts for col in yp.T], axis=1)
            levels[depth] = _level_risks(ids_a, h, ya, cells, ref)
        if depth < base["fine_depth"]:
            cuts = base["tree_splits"][depth]
            ids_p, ids_a = _children(xp, ids_p, cuts), _children(xa, ids_a, cuts)
    v = levels[0][:, 0]
    if np.any(v <= 0) or not np.isfinite(mse).all():
        return dict(result, status="insufficient_witness_support")
    diff = (2*levels[base["fine_depth"]][:, 0]-levels[base["coarse_depth"]][:, 1]-mse)/v
    se = float((n-1)*np.std(diff[1:], ddof=1)/np.sqrt(n))
    lower = float(diff[0]-t.ppf(confidence,n-1)*se)
    detected = lower > 0
    return dict(result, witness=method, detected=detected, witness_r2=float(1-mse[0]/v[0]),
                base_extrapolation=base["conditional_point_raw"], margin=float(diff[0]),
                margin_se=se, margin_lower=lower,
                screened_upper=1. if detected else base["r2_upper"])
