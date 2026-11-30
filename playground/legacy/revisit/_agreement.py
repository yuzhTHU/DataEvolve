"""Compare the local fields learned independently from disjoint pilot periods."""
import numpy as np
from scipy.spatial import cKDTree

from ._local_linear import local_linear
from ._trend_gate import gated_local_trend


def field_agreement(x, y, query, *, block=256, pilot_time=None, pilot_length=None, local_fit=None):
    """Return the reproducible fraction of field energy at each query.

    Trim the ends of adjacent quarters to separate their samples. Exclude
    predictions with no pilot observation in the inner half of the fitted ball.
    For a temporal deletion, times and length refer to the uncut pilot window.
    """
    x, y, query = (np.asarray(z, dtype=float) for z in (x, y, query))
    if x.ndim == 1:
        x = x[:, None]
    if y.ndim == 1:
        y = y[:, None]
    if query.ndim == 1:
        query = query[:, None]
    if (x.ndim != 2 or y.ndim != 2 or query.ndim != 2 or len(x) != len(y) or len(x) < 2
            or x.shape[1] != query.shape[1] or not len(query)
            or not all(np.isfinite(a).all() for a in (x, y, query))):
        raise ValueError("Expected aligned finite pilot states, responses and query states")
    times = np.arange(len(x)) if pilot_time is None else np.asarray(pilot_time)
    length = len(x) if pilot_length is None else pilot_length
    if (not isinstance(length, (int, np.integer)) or not isinstance(block, (int, np.integer))
            or block < 1 or times.shape != (len(x),) or times.dtype.kind not in "iu"
            or np.any(np.diff(times.astype(float)) <= 0) or times.min() < 0 or times.max() >= length):
        raise ValueError("Expected ordered integer pilot times inside the uncut period")
    local_fit = local_linear if local_fit is None else local_fit
    cuts = np.linspace(0, length, 5, dtype=int)
    center = y.mean(axis=0)
    fields = np.zeros((4, len(query), y.shape[1]))
    supported = np.zeros((4, len(query)), dtype=bool)
    for b, (start, stop) in enumerate(zip(cuts[:-1], cuts[1:])):
        start += block // 2 if b > 0 else 0
        stop -= block // 2 if b < 3 else 0
        select = (times >= start) & (times < stop)
        subx, suby = x[select], y[select]
        if len(subx) <= x.shape[1]:
            continue
        k = min(len(subx), max(x.shape[1]+1, int(np.ceil(np.sqrt(len(subx))))))
        distance, _ = cKDTree(subx).query(query, k=[1, k])
        supported[b] = distance[:, 0] <= .5 * distance[:, 1]
        pred = (np.broadcast_to(suby[0], (len(query), y.shape[1])) if np.all(suby == suby[0])
                else local_fit(subx, suby, query)[0])
        fields[b] = (pred-center)*supported[b, :, None]
    count = supported.sum(axis=0)
    energy = np.einsum("bnd,bnd->n", fields, fields)
    total = np.sum(fields, axis=0)
    cross = np.einsum("nd,nd->n", total, total) - energy
    ratio = np.divide(cross, (count-1)*energy, out=np.zeros_like(energy),
                      where=(count >= 3) & (energy > 0))
    return np.clip(ratio, 0., 1.), count


def agreement_local_trend(x_pilot, y_pilot, x_query, *, pilot_time=None, pilot_length=None,
                          block=256, local_fit=None):
    """Scale the all-pilot trend by global held-period skill and local field agreement."""
    args = dict(pilot_time=pilot_time, pilot_length=pilot_length, block=block, local_fit=local_fit)
    base = gated_local_trend(x_pilot, y_pilot, x_query, **args)
    agreement, count = field_agreement(x_pilot, y_pilot, x_query, **args)
    weight = base["global_weight"] * agreement
    mean = np.asarray(y_pilot, dtype=float).mean(axis=0)
    gated = mean + weight[:, None] * (base["raw_prediction"] - mean)
    diag = dict(query_count=len(weight), supported_count=int((count >= 3).sum()),
                positive_count=int((weight > 0).sum()), weight_mean=float(weight.mean()),
                weight_quantiles=np.quantile(weight, [0, .1, .5, .9, 1]).tolist(),
                agreement_mean=float(agreement.mean()), global_weight=base["global_weight"])
    return dict(raw_prediction=base["raw_prediction"], gated_prediction=gated, weight=weight,
                agreement=agreement, fold_count=count, global_weight=base["global_weight"],
                global_folds=base["global_folds"], diagnostics=diag)
