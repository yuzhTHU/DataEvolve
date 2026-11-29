"""Tighten a finite-design increment certificate by ball projection and paired losses."""
import numpy as np
from scipy.optimize import linear_sum_assignment, minimize
from scipy.spatial.distance import cdist


def _pair_losses(x, y, modulus):
    """Return squared unavoidable jump corrections and the smallest positive-distance cap."""
    n = len(x)
    weights = np.empty((n, n))
    min_cap = np.inf
    for start in range(0, n, 128):
        rows = slice(start, start+128)
        distances = cdist(x[rows], x)
        cap = np.where(distances == 0, 0., modulus(distances))
        if np.isnan(cap).any() or (cap < 0).any():
            raise ValueError("Expected nonnegative pair allowances")
        min_cap = min(min_cap, np.min(cap, where=distances > 0, initial=np.inf))
        excess = np.maximum(cdist(y[rows], y) - cap, 0.)
        weights[rows] = excess**2
    return weights, min_cap


def _ball_sse(x, y, radius):
    """Project group means into one ball, which bounds all pairwise output distances."""
    _, group, counts = np.unique(x, axis=0, return_inverse=True, return_counts=True)
    means = np.zeros((len(counts), y.shape[1]))
    np.add.at(means, group, y)
    means /= counts[:, None]
    within = np.sum((y-means[group])**2)
    if np.isinf(radius):
        return within

    def loss(center):
        delta = means-center
        norm = np.linalg.norm(delta, axis=1)
        outside = np.maximum(norm-radius, 0.)
        weighted = counts*outside
        gradient = -2*((weighted/np.maximum(norm, 1e-200)) @ delta)
        return weighted @ outside, gradient

    result = minimize(loss, np.zeros(y.shape[1]), method="L-BFGS-B", jac=True,
                      options={"ftol": 1e-14, "gtol": 1e-9})
    return within + loss(result.x)[0]


def _assignment_sse(weights, y):
    """Each permutation uses each observation twice. Half the summed pair losses is valid."""
    n = len(y)
    order = np.argsort(-np.sum(y*y, axis=1), kind="stable")
    free = np.ones(n, dtype=bool)
    partner = np.arange(n)
    for i in order:
        if not free[i]:
            continue
        free[i] = False
        j = np.argmax(np.where(free, weights[i], -1.))
        if free[j]:
            partner[i], partner[j] = j, i
            free[j] = False

    # All updates preserve the permutation; global optimality is optional for the bound.
    rng = np.random.default_rng(20261129)
    for _ in range(4):
        order = rng.permutation(n)
        for start in range(0, n, 192):
            rows = order[start:start+192]
            destinations = partner[rows]
            _, cols = linear_sum_assignment(weights[np.ix_(rows, destinations)], maximize=True)
            partner[rows] = destinations[cols]
    return .25*np.sum(weights[np.arange(n), partner])


def refine_ceiling(x, y, modulus, certificate):
    """Return an improved supported-design interval under the original allowances.

    For each pair, triangle inequality and Cauchy–Schwarz force at least half
    its squared positive jump excess as summed residual SSE. Permutation edges
    count each endpoint twice, giving one quarter of their total squared excess.
    For the attainable score, clip state-specific response means into a common
    output ball of diameter at most the smallest distinct-state allowance.
    All distances use raw units, and duplicate states share a prediction.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    if y.ndim == 1:
        y = y[:, None]
    if (x.ndim != 2 or y.ndim != 2 or len(x) != len(y) or len(x) < 2
            or not np.isfinite(x).all() or not np.isfinite(y).all()):
        raise ValueError("Expected finite, aligned states and responses")
    y = y - y.mean(axis=0)
    total = np.sum(y*y)
    if not total > 0:
        raise ValueError("Expected a variable response")
    weights, min_cap = _pair_losses(x, y, modulus)
    feasible_sse = _ball_sse(x, y, min_cap/2)
    forced_sse = _assignment_sse(weights, y)
    ball_lower = max(0., float(1-feasible_sse/total-1e-9))
    assignment_upper = min(1., float(1-forced_sse/total+1e-9))
    lower = max(certificate["lower"], ball_lower)
    upper = min(certificate["upper"], assignment_upper)
    if lower > upper:
        raise ArithmeticError("Refined primal and dual bounds crossed")
    return dict(certificate, initial_lower=certificate["lower"], initial_upper=certificate["upper"],
                ball_lower=ball_lower, assignment_upper=assignment_upper,
                lower=lower, upper=upper, solver_gap=upper-lower)
