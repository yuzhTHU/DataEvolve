"""Choose only bounds justified by the supplied search specification."""
from fractions import Fraction

import numpy as np

from ._lipschitz_ceiling import lipschitz_ceiling


def _unrestricted(x, y):
    """Exact within-identical-state noise, rounded towards a larger score."""
    _, groups, counts = np.unique(x, axis=0, return_inverse=True, return_counts=True)
    if len(counts) == len(x):
        return 1.
    total = Fraction(0)
    residual = Fraction(0)
    for col in y.T:
        sums = [Fraction(0)] * len(counts)
        ss = Fraction(0)
        for i, v in zip(groups.reshape(-1), col):
            r = Fraction(float(v))
            sums[i] += r
            ss += r*r
        total += ss - sum(sums)**2/len(y)
        residual += ss - sum(v*v/int(n) for v,n in zip(sums, counts))
    value = 1 - residual/total
    out = float(value)
    return float(np.nextafter(out, np.inf)) if Fraction(out) < value else out


def symbolic_r2_ceiling(x, y, *, arithmetic_tree_nodes=None, lipschitz=None):
    """Sample R² ceiling, pooled over coordinates in the given units.

    Omit both restrictions for arbitrary smooth formulas. Set arithmetic_tree_nodes
    only for two inputs, binary +,-,* and unit-cost tree nodes (budget per output).
    Set lipschitz only for a known Euclidean slope cap on the supplied coordinates.
    Pass the actual input representation used by the search. Every reported bound
    uses labels on the scored sample. The Horner lower bound is available for the
    arithmetic-only class with real coefficients.
    """
    x, y = np.asarray(x,dtype=float), np.asarray(y,dtype=float)
    if x.ndim == 1:
        x = x[:,None]
    if y.ndim == 1:
        y = y[:,None]
    if (x.ndim != 2 or y.ndim != 2 or not x.shape[1] or not y.shape[1]
            or len(x) != len(y) or len(x) < 2 or not np.all(np.isfinite(x))
            or not np.all(np.isfinite(y)) or not np.any(y != y[0])):
        raise ValueError("R² requires finite aligned rows and positive pooled target variance")
    bounds = {"unrestricted": _unrestricted(x, y)}
    result = {"bounds": bounds}
    if arithmetic_tree_nodes is not None:
        from ._grammar_ceiling import grammar_ceiling
        tree = grammar_ceiling(x, y, maxsize=arithmetic_tree_nodes, constructive_lower=lipschitz is None)
        bounds["grammar"] = tree["upper"]
        if lipschitz is None:
            result["constructive_lower"] = tree["constructive_lower"]
            result["witness_coefficients"] = tree["witness_coefficients"]
    if lipschitz is not None:
        bounds["lipschitz"] = lipschitz_ceiling(x, y, lipschitz)["upper"]
    result["upper"] = min(bounds.values())
    return result
