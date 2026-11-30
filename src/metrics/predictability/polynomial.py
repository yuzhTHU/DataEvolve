"""Training-frozen multivariate Chebyshev formulas for a quick attainable R² floor."""

from itertools import combinations_with_replacement
from math import comb

import numpy as np
from numpy.polynomial.chebyshev import chebvander

from .resolution import _matrix


# Per-candidate work limits for the search loop. Four varying inputs and
# degree three use 35 terms. Four million float64 design entries use 32 MB.
_MAX_TERMS = 64
_MAX_DESIGN_ENTRIES = 4_000_000


def _powers(dimension, degree):
    """Multi-indices in order of increasing total degree, including the intercept."""
    powers = []
    for order in range(degree + 1):
        for axes in combinations_with_replacement(range(dimension), order):
            exponent = [0] * dimension
            for axis in axes:
                exponent[axis] += 1
            powers.append(exponent)
    return powers


def _design(x, columns, center, scale, powers, degree):
    u = (x[:, columns] - center) / scale
    basis = chebvander(u, degree)
    design = np.ones((len(x), len(powers)), order="F")
    for j, exponent in enumerate(powers):
        for axis, order in enumerate(exponent):
            if order:
                design[:, j] *= basis[:, axis, order]
    return design


def predict_chebyshev(formula, x_query):
    """Evaluate the exported sum of products of first-kind Chebyshev polynomials."""
    x = _matrix(x_query)
    if x.shape[1] != formula["input_dim"]:
        raise ValueError("Expected the same input coordinates as the fitted Chebyshev formula")
    powers = formula["powers"]
    coefficients = np.asarray(formula["coefficients"], dtype=float)
    result = np.empty((len(x), coefficients.shape[1]))
    chunk = max(1, _MAX_DESIGN_ENTRIES // len(powers))
    with np.errstate(over="ignore", invalid="ignore"):
        for start in range(0, len(x), chunk):
            rows = slice(start, start + chunk)
            design = _design(x[rows], formula["columns"], formula["center"], formula["scale"],
                             powers, formula["degree"])
            result[rows] = design @ coefficients
    if not np.isfinite(result).all():
        raise ValueError("Chebyshev extrapolation produced nonfinite predictions")
    return result


def chebyshev_witnesses(x_train, y_train, x_query, *, degrees=(2, 3)):
    """Fit total-degree two/three polynomials, including mixed terms, on training rows.

    Each varying coordinate is mapped to [-1,1] using its training extrema.
    This map is frozen for prediction and can extrapolate outside the interval.
    Witnesses require full column rank, a residual degree of freedom, and a
    design within the search work limits. Unavailable degrees are omitted.
    """
    x, y, query = map(_matrix, (x_train, y_train, x_query))
    if len(x) != len(y) or x.shape[1] != query.shape[1]:
        raise ValueError("Incompatible coordinates for training and query states")
    degrees = sorted(set(degrees))
    if any(d not in (2, 3) or not isinstance(d, (int, np.integer)) for d in degrees):
        raise ValueError("Expected Chebyshev degrees drawn from 2 and 3")
    low, high = x.min(axis=0), x.max(axis=0)
    half_range = 0.5 * high - 0.5 * low
    columns = np.flatnonzero(half_range > 0)
    sizes = {int(d): comb(len(columns) + int(d), int(d)) for d in degrees}
    eligible = {d: size for d, size in sizes.items() if size <= _MAX_TERMS and size < len(x)
                and len(x) * size <= _MAX_DESIGN_ENTRIES}
    if not len(columns) or not eligible:
        return {}
    center = 0.5 * high[columns] + 0.5 * low[columns]
    scale = half_range[columns]
    degree = max(eligible)
    powers = _powers(len(columns), degree)
    design = _design(x, columns, center, scale, powers, degree)
    offset = y.mean(axis=0)
    centered = y - offset
    witnesses = {}
    for d, size in eligible.items():
        try:
            coefficients, _, rank, _ = np.linalg.lstsq(design[:, :size], centered, rcond=None)
        except np.linalg.LinAlgError:
            continue
        if rank != size:
            continue
        coefficients[0] += offset
        formula = {"basis": "Chebyshev T", "degree": d, "input_dim": x.shape[1],
                   "expression": "sum_k coefficients[k] * product_j T(powers[k,j], (x[columns[j]] - center[j]) / scale[j])",
                   "columns": columns.tolist(), "center": center.tolist(), "scale": scale.tolist(),
                   "powers": powers[:size], "coefficients": coefficients.tolist()}
        try:
            prediction = predict_chebyshev(formula, query)
        except ValueError:
            # A finite query far outside the training range may overflow in
            # this degree while the other explicit witnesses remain usable.
            continue
        witnesses[f"chebyshev{d}"] = (formula, prediction)
    return witnesses
