"""Finite-sample Lipschitz bounds for Euclidean regression with squared loss."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.spatial.distance import pdist, squareform

from ._discovery import report_scope
from .utils import integer, positive, series


def _normalize(values, name):
    values = series(values)
    centered = values - values[0]
    centered -= centered.mean(axis=0)
    scale = np.linalg.norm(centered) / np.sqrt(len(centered))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"{name} must have positive, finite total variance")
    return centered / scale, float(scale)


def _steep_edges(pair_slopes, n, per_row):
    """Select the largest incident slopes per state, merging undirected edges."""
    slopes = squareform(pair_slopes)
    np.fill_diagonal(slopes, -np.inf)
    k = min(per_row, n - 1)
    cols = np.argpartition(slopes, -k, axis=1)[:, -k:]
    rows = np.arange(n)[:, None]
    return np.unique(np.minimum(rows, cols) * n + np.maximum(rows, cols))


@report_scope(None)
def lipschitz_slope_interval(x, y, target_r2, *, tolerance=5e-5, max_rounds=24):
    """Bound the smallest Lipschitz constant achieving a given empirical R².

    Inputs and labels each have one row per observation and use a Euclidean
    norm. Each array is centered and divided by its own root-mean-square
    distance from its mean. Multiply a returned slope by y_scale / x_scale
    for the original units. Both arrays must have positive total variance,
    and target_r2 must be in [0, 1]. Repeated states share one fitted value.
    A target above the fraction of variation between distinct states raises
    ValueError. pair_count counts pairs of distinct states.

    The lower bound uses nonnegative multipliers on selected pairs. The upper
    bound uses a feasible fit checked on every pair. Both include a small
    outward floating-point margin. tolerance is an absolute slope interval
    width. A wider interval after max_rounds is still informative. Storage
    scales quadratically with sample count due to dense linear solves.
    """
    original_x, original_y = x, y
    x, x_scale = _normalize(x, "x")
    y, y_scale = _normalize(y, "y")
    sample_count = len(x)
    if sample_count != len(y):
        raise ValueError("x and y must have equal numbers of observations")
    target = float(target_r2)
    if not 0 <= target <= 1:
        raise ValueError("target_r2 must be between 0 and 1")
    tolerance = positive(tolerance, "tolerance")
    max_rounds = integer(max_rounds, "max_rounds")
    total = np.sum(y**2)
    counts = np.ones(sample_count, dtype=int)
    distances = pdist(x)
    within = 0.0
    conflicting_replicates = False
    if np.any(distances == 0):
        x, first, group, counts = np.unique(
            series(original_x), axis=0, return_index=True, return_inverse=True, return_counts=True)
        # Accumulate deviations from a representative: identical labels have
        # exactly zero within-group loss even for nonbinary floating values.
        raw_y = series(original_y)
        representatives = raw_y[first][group]
        conflicting_replicates = np.any(raw_y != representatives)
        offsets = (raw_y - representatives) / y_scale
        mean_offsets = np.zeros((len(x), y.shape[1]))
        np.add.at(mean_offsets, group, offsets)
        mean_offsets /= counts[:, None]
        within = np.sum((offsets - mean_offsets[group]) ** 2)
        y = y[first] + mean_offsets
        distances = pdist(x) / x_scale
        if np.any(distances == 0):
            raise ValueError("distinct states are too close to resolve their distance")
    n = len(x)
    slopes = pdist(y) / distances
    max_slope = float(slopes.max())
    between = np.sum(counts[:, None] * y**2)
    # Use the smaller variance component to avoid cancellation near 0 or 1.
    if within <= total / 2:
        max_target = 1 - within / total
        budget = (1 - target) * total - within
    else:
        max_target = between / total
        budget = between - target * total
    if (target == 1 and conflicting_replicates) or target > max_target:
        raise ValueError(f"target R² is unattainable with repeated states "
                         f"(within-state fraction of total SSE {within / total:.9g})")
    budget = max(0.0, budget)
    at_maximum = target > 0 and budget == 0
    rhs = counts[:, None] * y

    def fit_error(z):
        return np.sum(counts[:, None] * (z - y) ** 2)

    # The centered fitted values have weighted RMS <= L by the pairwise
    # variance identity. Uniform shrinkage of group means achieves the target.
    rms_error_ratio = np.sqrt(budget / between) if between > 0 else 0.0
    fraction = min(1.0, target / max_target) if max_target else 0.0
    shrink = fraction / (1 + rms_error_ratio)
    margin = 1e-10
    lower = max(0.0, shrink * np.sqrt(between / sample_count) - margin)
    feasible = (shrink + 1e-12 * rms_error_ratio) * y
    upper = max_slope
    if fit_error(feasible) <= budget:
        upper = min(upper, np.max(pdist(feasible) / distances))
    upper += margin * max(1.0, upper)
    rounds = active = 0

    if target == 0:
        lower = upper = 0.0
    elif at_maximum:
        lower = max(0.0, max_slope - margin * max(1.0, max_slope))
    if target > 0 and not at_maximum and upper - lower > tolerance:
        x_squared = squareform(distances ** 2)
        edges = _steep_edges(slopes, n, 9)
        weights = np.zeros(len(edges))
        for rounds in range(1, max_rounds + 1):
            trial = lower + 0.35 * (upper - lower)
            if 0 < lower < upper / 4:
                trial = np.sqrt(lower * upper)
            rows, cols = np.divmod(edges, n)
            edge_costs = x_squared[rows, cols]

            def fit(w):
                # Each count is >= 1, so H = diag(counts) + Laplacian >= I.
                hessian = np.zeros((n, n))
                hessian[rows, cols] = hessian[cols, rows] = -w
                np.fill_diagonal(hessian, counts - hessian.sum(axis=1))
                factor = cho_factor(hessian, check_finite=False)
                return cho_solve(factor, rhs, check_finite=False), hessian

            def objective(w):
                z, _ = fit(w)
                gram = z @ z.T
                diag = gram.diagonal()
                jumps = diag[rows] + diag[cols] - 2 * gram[rows, cols]
                gradient = jumps - trial**2 * edge_costs
                value = fit_error(z) + w @ gradient
                return -value, -gradient

            best = minimize(objective, weights, jac=True, method="L-BFGS-B",
                            bounds=[(0, None)] * len(edges),
                            options={"maxiter": 45 if rounds <= 3 else 90,
                                     "maxcor": 6, "ftol": 1e-14, "gtol": 1e-8})
            weights = np.maximum(best.x, 0)
            active = int(np.count_nonzero(weights))
            if not active:
                break

            # Evaluate certificates with direct pair differences. For any z,
            # F(z) - ||Hz-rhs||² <= min_v F(v), where F is SSE plus weighted
            # squared jumps. This covers the residual of the linear solve.
            z, hessian = fit(weights)
            error = fit_error(z)
            jump_cost = squareform(pdist(z, metric="sqeuclidean"))[rows, cols]
            residual = hessian @ z - rhs
            minimum = error + weights @ jump_cost - np.sum(residual**2)
            slope_sq = (minimum - budget) / (weights @ edge_costs)
            dual_slope = np.sqrt(max(0.0, slope_sq))
            lower = max(lower, dual_slope - margin * max(1.0, dual_slope))
            if error <= 0:
                break
            trial_fit = y + (1 - 1e-12) * np.sqrt(budget / error) * (z - y)
            feasible_slopes = pdist(trial_fit) / distances
            feasible_max = feasible_slopes.max()
            if fit_error(trial_fit) <= budget:
                upper = min(upper, feasible_max + margin * max(1.0, feasible_max))
            # A smaller multiple of z can also meet the target. This matters
            # when only a few nearly coincident states set the largest slope.
            squared_norm = np.sum(counts[:, None] * z**2)
            alignment = np.sum(rhs * z)
            discriminant = alignment**2 - squared_norm * (between - budget)
            if squared_norm > 0 and discriminant > 0:
                scale = (between - budget) / (alignment + np.sqrt(discriminant))
                scale += 1e-12 * np.sqrt(discriminant) / squared_norm
                scaled = scale * z
                scaled_slopes = pdist(scaled) / distances
                scaled_max = scaled_slopes.max()
                if fit_error(scaled) <= budget:
                    upper = min(upper, scaled_max + margin * max(1.0, scaled_max))
                    if scaled_max < feasible_max:
                        feasible_slopes = scaled_slopes
            if upper - lower <= tolerance:
                break

            # Carry nonzero multipliers and add the steepest pairs of this fit.
            next_edges = np.union1d(edges[weights > 0], _steep_edges(feasible_slopes, n, 4))
            next_weights = np.zeros(len(next_edges))
            next_weights[np.searchsorted(next_edges, edges[weights > 0])] = weights[weights > 0]
            edges, weights = next_edges, next_weights

    if lower > upper:
        raise ArithmeticError("floating-point bounds crossed")
    return {"lower": float(lower), "upper": float(upper), "rounds": rounds,
            "converged": bool(upper - lower <= tolerance), "target_r2": target,
            "units": "centered unit-RMS Euclidean x and y",
            "x_scale": x_scale, "y_scale": y_scale, "pair_count": len(distances),
            "active_edges": active, "sample_count": sample_count, "state_count": n,
            "max_achievable_r2": float(max_target), "within_state_fraction": float(within / total)}
