"""Shrink a local trend using predictions validated in other time blocks of its pilot."""
import numpy as np
from scipy.spatial import cKDTree

from ._local_linear import local_linear


def _taper(distance, radius):
    """A validation state supports queries within twice its own training bandwidth."""
    ratio = np.divide(distance, radius, out=np.full_like(distance, np.inf), where=radius > 0)
    ratio[distance == 0] = 0.
    return .5 * (1 + np.cos(np.pi * np.clip(ratio - 1, 0, 1)))


def _fold_moments(x_val, time_val, num, den, radius, query, block, origin):
    """Within each visit block average nearby scores, then give occupied blocks equal weight."""
    k = max(1, int(np.ceil(np.sqrt(len(x_val)))))
    distance, ids = cKDTree(x_val).query(query, k=np.arange(1, k + 1))
    relative = np.divide(distance, distance[:, -1:], out=np.zeros_like(distance),
                         where=distance[:, -1:] > 0)
    base = np.exp(-2 * relative**2)
    weights = base * _taper(distance, radius[ids])
    overlap = weights.sum(axis=1) / base.sum(axis=1)
    labels = (time_val - origin) // block
    nearby = labels[ids]
    numer = np.zeros(len(query))
    denom = np.zeros(len(query))
    visits = np.zeros(len(query), dtype=int)
    for b in np.unique(labels):
        w = np.where(nearby == b, weights, 0.)
        mass = w.sum(axis=1)
        active = mass > 0
        visits += active
        numer += np.divide((w * num[ids]).sum(axis=1), mass, out=np.zeros_like(mass), where=active)
        denom += np.divide((w * den[ids]).sum(axis=1), mass, out=np.zeros_like(mass), where=active)
    # An isolated visit cannot validate a local trend for this fold.
    valid = visits >= 2
    return (numer / np.maximum(visits, 1), denom / np.maximum(visits, 1),
            np.where(valid, overlap, 0.), valid)


def _weight(num, den, overlaps, valid):
    count = valid.sum(axis=0)
    mean_n = np.where(valid, num, 0.).sum(axis=0) / np.maximum(count, 1)
    mean_d = np.where(valid, den, 0.).sum(axis=0) / np.maximum(count, 1)
    allowed = (count >= 3) & (mean_d > 0)
    w0 = np.clip(np.divide(mean_n, mean_d, out=np.zeros_like(mean_n), where=allowed), 0., 1.)
    residual = num - w0[None, :] * den
    center = mean_n - w0 * mean_d
    spread = np.where(valid, (residual - center[None, :])**2, 0.).sum(axis=0)
    se = np.sqrt(spread / np.maximum(count*(count-1), 1))
    lower = np.clip(np.divide(mean_n - se, mean_d, out=np.zeros_like(mean_n), where=allowed),
                    0., 1.)
    overlap = overlaps.mean(axis=0)
    return overlap * lower, overlap * w0, overlap, count


def gated_local_trend(x_pilot, y_pilot, x_query, *, pilot_time=None, pilot_length=None,
                      block=256, local_fit=local_linear):
    """Fit the raw pilot field and a state-dependent shrinkage toward its constant mean.

    Query responses and query times do not enter this function. For delete-group fits
    pass original pilot row numbers and original length to retain the time partition.
    Four contiguous inner validation folds omit the closest block-length guard on either
    side from their training sets. Only locally verified folds enter shrinkage.
    """
    x = np.asarray(x_pilot, dtype=float)
    y = np.asarray(y_pilot, dtype=float)
    q = np.asarray(x_query, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    if y.ndim == 1:
        y = y[:, None]
    if q.ndim == 1:
        q = q[:, None]
    if (x.ndim != 2 or y.ndim != 2 or q.ndim != 2 or len(x) != len(y) or len(x) < 2 or
            q.shape[1] != x.shape[1] or not len(q) or not all(np.isfinite(a).all() for a in (x,y,q))):
        raise ValueError("Expected aligned finite pilot states, responses and query states")
    times = np.arange(len(x)) if pilot_time is None else np.asarray(pilot_time)
    length = len(x) if pilot_length is None else pilot_length
    if (not isinstance(length, (int, np.integer)) or not isinstance(block, (int, np.integer)) or
            block < 1 or times.shape != (len(x),) or times.dtype.kind not in "iu" or
            np.any(np.diff(times.astype(float)) <= 0) or times.min() < 0 or times.max() >= length):
        raise ValueError("Expected ordered integer pilot times within the original window")
    local_fit = local_linear if local_fit is None else local_fit
    mu = y.mean(axis=0)
    num, den, overlaps = np.zeros((3, 4, len(q)))
    valid = np.zeros((4, len(q)), dtype=bool)
    global_n = np.zeros((4, 1))
    global_d = np.zeros((4, 1))
    global_valid = np.zeros((4, 1), dtype=bool)
    cuts = np.linspace(0, length, 5, dtype=int)
    sizes = []
    if np.all(y == y[0]):
        raw = np.broadcast_to(y[0], (len(q), y.shape[1])).copy()
    else:
        raw, _ = local_fit(x, y, q)
        for fold, (lo, hi) in enumerate(zip(cuts[:-1], cuts[1:])):
            inside = (times >= lo) & (times < hi)
            train = (times < lo - block) | (times >= hi + block)
            n_train = int(train.sum())
            sizes.append(dict(validation=int(inside.sum()), training=n_train))
            if not inside.any() or n_train <= x.shape[1]:
                continue
            xv, xt, yt = x[inside], x[train], y[train]
            center = yt.mean(axis=0)
            # Each validation row uses a prediction and a baseline trained without that fold.
            if np.all(yt == yt[0]):
                continue
            pred, _ = local_fit(xt, yt, xv)
            proposal = pred - center
            numerator = np.einsum("ij,ij->i", proposal, y[inside]-center)
            denominator = np.einsum("ij,ij->i", proposal, proposal)
            # The secondary comparator pools the OOF scores over the validation
            # fold, giving each visited time block equal weight.
            labels = (times[inside] - lo) // block
            groups = np.unique(labels)
            global_valid[fold] = len(groups) >= 2
            global_n[fold] = np.mean([numerator[labels == b].mean() for b in groups])
            global_d[fold] = np.mean([denominator[labels == b].mean() for b in groups])
            k = min(n_train, max(x.shape[1]+1, int(np.ceil(np.sqrt(n_train)))))
            radius = cKDTree(xt).query(xv, k=[k])[0][:, 0]
            num[fold], den[fold], overlaps[fold], valid[fold] = _fold_moments(
                xv, times[inside], numerator, denominator, radius, q, block, lo)
    w, w0, overlap, count = _weight(num, den, overlaps, valid)
    global_w, _, _, _ = _weight(global_n, global_d, np.ones_like(global_n), global_valid)
    gated = mu + w[:, None]*(raw-mu)
    diagnostic = dict(block=int(block), pilot_length=int(length), fold_sizes=sizes,
                      query_count=len(q), supported_count=int((count >= 3).sum()),
                      positive_count=int((w>0).sum()), weight_mean=float(w.mean()),
                      weight_quantiles=np.quantile(w,[0,.1,.5,.9,1]).tolist(),
                      without_se_weight_mean=float(w0.mean()), overlap_mean=float(overlap.mean()))
    return dict(raw_prediction=raw, gated_prediction=gated, weight=w, without_se_weight=w0,
                overlap=overlap, fold_count=count, global_weight=float(global_w[0]),
                global_folds=int(global_valid.sum()), diagnostics=diagnostic)
