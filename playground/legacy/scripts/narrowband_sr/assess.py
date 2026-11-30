"""Pre-search affine forecast and finite-design Lipschitz R² bounds for the two-dimensional state."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist, squareform


def _r2(y, prediction):
    centered = y - y.mean(axis=0)
    return float(1 - np.sum((y - prediction) ** 2) / np.sum(centered ** 2))


def _top_incident(scores, edge_ids, k=4):
    """Choose some violated constraints at each point; all edges remain in feasibility checks."""
    distances = squareform(scores)
    np.fill_diagonal(distances, -np.inf)
    cols = np.argpartition(distances, -k, axis=1)[:, -k:]
    ids = np.unique(edge_ids[np.arange(len(distances))[:, None], cols])
    return ids[scores[ids] > 0]


def _fixed_slope(xdist, y, slope, affine, edge_ids, rows, cols):
    """Dual ascent on selected edges, with a primal feasibility check on all pairs.

    For D the directed edge difference matrix and any vector of edge multipliers P,
    2<P,Dy> - ||D.T P||² - 2 sum_e radius_e ||P_e|| is a lower bound on SSE.
    Projecting the predicted amplitudes to a common scale gives feasible sample
    values when all pairs satisfy their Lipschitz constraints (Kirszbraun).
    """
    n = len(y)
    sst = float(np.sum(y ** 2))
    radius = slope * xdist
    ydist = pdist(y)
    affine_r2 = _r2(y, affine)
    # Shifting a training fit to the audit mean preserves its slope. Keep the
    # training-only score separate from the more permissive oracle witness.
    centered_affine = affine - affine.mean(axis=0)
    max_affine_slope = float(np.max(pdist(centered_affine) / xdist))
    affine_scale = min(1., slope / max_affine_slope) if max_affine_slope else 1.
    lower = max(0., _r2(y, affine_scale * centered_affine))
    upper = 1.
    used_edges = 0
    phases = 0
    dy_excess = ydist - radius
    if np.max(dy_excess) <= 0:
        return dict(lower=1., upper=1., affine_r2=affine_r2, active_edges=0, phases=0)

    def edges_for(excess):
        return np.union1d(_top_incident(excess, edge_ids), _top_incident(excess / xdist, edge_ids))

    edges = edges_for(dy_excess)
    multipliers = np.zeros((len(edges), y.shape[1]))
    for phases in range(1, 7):
        left, right = rows[edges], cols[edges]
        indices = np.column_stack((left, right)).ravel()
        differences = csr_matrix((np.tile([1., -1.], len(edges)), indices,
                                  2 * np.arange(len(edges) + 1)), shape=(len(edges), n))
        transpose = differences.T.tocsr()
        degree = np.bincount(indices, minlength=n)
        step = 1. / (2 * degree.max())
        jumps = differences @ y
        radii = radius[edges]
        momentum = multipliers.copy()
        factor = 1.
        for iteration in range(400):
            tentative = momentum + step * (jumps - differences @ (transpose @ momentum))
            norm = np.linalg.norm(tentative, axis=1)
            shrink = np.maximum(0., 1 - step * radii / np.maximum(norm, 1e-300))
            updated = shrink[:, None] * tentative
            next_factor = (1 + np.sqrt(1 + 4 * factor ** 2)) / 2
            momentum = updated + (factor - 1) / next_factor * (updated - multipliers)
            multipliers, factor = updated, next_factor
            if (iteration + 1) % 50 == 0:
                displacement = transpose @ multipliers
                dual = (2 * np.sum(multipliers * jumps) - np.sum(displacement ** 2)
                        - 2 * radii @ np.linalg.norm(multipliers, axis=1))
                upper = min(upper, 1 - dual / sst)
        used_edges = len(edges)
        z = y - transpose @ multipliers
        z -= z.mean(axis=0)
        zdist = pdist(z)
        witness_scale = min(1., float(slope / np.max(zdist / xdist)))
        lower = max(lower, _r2(y, z * witness_scale))
        if upper - lower <= 5e-4:
            break
        next_edges = np.union1d(edges, edges_for(zdist - radius))
        if len(next_edges) == len(edges):
            # Extra iterations still refine the dual on a fixed graph.
            continue
        next_multipliers = np.zeros((len(next_edges), y.shape[1]))
        next_multipliers[np.searchsorted(next_edges, edges)] = multipliers
        edges, multipliers = next_edges, next_multipliers
    if lower > upper + 1e-8:
        raise ArithmeticError("The primal and dual bounds crossed")
    return dict(lower=max(0., lower - 1e-10), upper=min(1., upper + 1e-10),
                affine_r2=affine_r2, active_edges=used_edges, phases=phases)


def audit_profile(x_audit, y_audit, raw_caps, affine_matrix, affine_intercept):
    """Bound the best empirical R² at fixed *raw* Euclidean slopes on these rows."""
    x = np.asarray(x_audit, dtype=float)
    observed = np.asarray(y_audit, dtype=float)
    mean_y = observed.mean(axis=0)
    sx = np.sqrt(np.mean(np.sum((x - x.mean(axis=0)) ** 2, axis=1)))
    sy = np.sqrt(np.mean(np.sum((observed - mean_y) ** 2, axis=1)))
    dx = pdist(x) / sx
    if len(x) < 5 or np.any(dx <= 0) or sy <= 0:
        raise ValueError("This audit requires at least five distinct states and nonconstant labels")
    y = (observed - mean_y) / sy
    affine = (x @ np.asarray(affine_matrix).T + affine_intercept - mean_y) / sy
    rows, cols = np.triu_indices(len(x), k=1)
    ids = squareform(np.arange(len(dx)))
    profile = []
    for cap in raw_caps:
        normalized = float(cap * sx / sy)
        bounds = _fixed_slope(dx, y, normalized, affine, ids, rows, cols)
        profile.append(dict(raw_cap=float(cap), normalized_cap=normalized, **bounds))
    return dict(points=len(x), pair_count=len(dx), state_rms=float(sx), increment_rms=float(sy),
                raw_interpolation_slope=float(np.max(pdist(observed) / pdist(x))), profile=profile)


def preassess(x_tr, y_tr, x_val, y_val):
    """Use only the training and validation intervals, before PySR sees any target."""
    x_tr, y_tr, x_val, y_val = (np.asarray(a, dtype=float) for a in (x_tr, y_tr, x_val, y_val))
    center_x, center_y = x_tr.mean(axis=0), y_tr.mean(axis=0)
    matrix = np.linalg.lstsq(x_tr - center_x, y_tr - center_y, rcond=None)[0].T
    intercept = center_y - matrix @ center_x
    slope = float(np.linalg.norm(matrix, ord=2))
    raw_caps = [slope * multiple for multiple in (1., 1.25, 2.)]
    pred = x_val @ matrix.T + intercept
    indices = np.rint(np.linspace(0, len(x_val) - 1, 512)).astype(int)
    audit = audit_profile(x_val[indices], y_val[indices], raw_caps, matrix, intercept)
    chunks = np.array_split(np.arange(len(y_val)), 5)
    # Keep one of each two adjacent 256-frame training blocks. Nearest distances
    # from different retained blocks are separated by at least 257 frame origins.
    distances, neighbors = [], []
    for start in range(0, len(x_tr) - 255, 512):
        block = cKDTree(x_tr[start:start + 256])
        nearest_dist, nearest = block.query(x_val)
        distances.append(nearest_dist)
        neighbors.append(nearest + start)
    distances, neighbors = np.array(distances).T, np.array(neighbors).T
    best = np.argsort(distances, axis=1)[:, :8]
    chosen = np.take_along_axis(neighbors, best, axis=1)
    analogue = y_tr[chosen].mean(axis=1)
    x_radius = np.sqrt(np.mean(np.sum((x_tr - center_x) ** 2, axis=1)))
    eighth = np.take_along_axis(distances, best[:, -1:], axis=1).ravel() / x_radius
    revisit = dict(alternating_train_block_frames=256, retained_blocks=distances.shape[1],
                   min_separation_frames=257, neighbors=8, analogue_r2=_r2(y_val, analogue),
                   median_eighth_radius_in_train_rms=float(np.median(eighth)),
                   eight_visit_coverage={str(r): float(np.mean(eighth <= r)) for r in (.05, .1, .25, .5)})
    return dict(affine_matrix=matrix.tolist(), affine_intercept=intercept.tolist(),
                affine_raw_slope=slope, raw_caps=raw_caps, cap_multipliers=[1., 1.25, 2.],
                validation_forecast_r2=_r2(y_val, pred),
                validation_chunks_r2=[_r2(y_val[i], pred[i]) for i in chunks],
                validation_audit=audit, validation_revisit=revisit,
                validation_audit_index_method="rint(linspace(0,n-1,512))")
