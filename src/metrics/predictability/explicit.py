"""Constructive R² floors supplied by explicit, training-frozen formulas."""

import numpy as np

from .achievable import formula_r2_bound
from .polynomial import chebyshev_witnesses
from .resolution import _matrix


def constant_affine_witnesses(x_train, y_train, x_query):
    """Fit two explicit vector formulas, then predict with their saved parameters."""
    x, y, query = map(_matrix, (x_train, y_train, x_query))
    if len(x) != len(y) or x.shape[1] != query.shape[1]:
        raise ValueError("Incompatible coordinates for the training and query states")
    origin, offset = x.mean(axis=0), y.mean(axis=0)
    coefficients = np.linalg.lstsq(x - origin, y - offset, rcond=None)[0]
    affine = {"expression": "offset + (x - origin) @ coefficients",
              "origin": origin.tolist(), "offset": offset.tolist(), "coefficients": coefficients.tolist()}
    return {"constant": ({"value": offset.tolist()}, np.broadcast_to(offset, (len(query), y.shape[1]))),
            "affine": (affine, offset + (query - origin) @ coefficients)}


def pooled_r2(target, prediction):
    """Standard test R² with one mean per output and pooled SSE and SST."""
    target, prediction = map(_matrix, (target, prediction))
    if target.shape != prediction.shape:
        raise ValueError("Frozen formula predictions must match the target shape")
    centered = target - target[0]
    denominator = np.square(centered - centered.mean(axis=0)).sum()
    if denominator <= 0 or not np.isfinite(denominator):
        raise ValueError("Test increments must have positive finite total variance")
    score = float(1 - np.square(target - prediction).sum() / denominator)
    if not np.isfinite(score):
        raise ValueError("Nonfinite formula R²")
    return score


def polynomial_degrees(formula_degree):
    if (isinstance(formula_degree, bool) or not isinstance(formula_degree, (int, np.integer))
            or formula_degree not in (1, 2, 3)):
        raise ValueError("formula_degree must be 1, 2 or 3")
    return range(2, formula_degree + 1)


def simple_formula_witnesses(x_train, y_train, x_query, *, formula_degree=3):
    """Fit the predeclared explicit formulas using only training states and targets."""
    degrees = polynomial_degrees(formula_degree)
    witnesses = constant_affine_witnesses(x_train, y_train, x_query)
    if degrees:
        witnesses.update(chebyshev_witnesses(x_train, y_train, x_query, degrees=degrees))
    return witnesses


def empirical_formula_floor(x_train, y_train, x_test, y_test, *, formula_degree=3):
    """Best held-block R² among individual training-frozen explicit formulas."""
    witnesses = simple_formula_witnesses(x_train, y_train, x_test, formula_degree=formula_degree)
    scores = {}
    for name, (_, prediction) in witnesses.items():
        try:
            with np.errstate(over="raise", invalid="raise"):
                scores[name] = pooled_r2(y_test, prediction)
        except (ValueError, FloatingPointError):
            continue
    if not scores:
        raise ValueError("No finite formula R² on the audit rows")
    best = max(scores, key=scores.get)
    return {"empirical_lower": scores[best], "empirical_witness": best, "scores": scores,
            "formula": witnesses[best][0]}


def score_formula_floor(y_true, witnesses, *, include_pysr, block, confidence, run_lengths, formula_degree=3):
    """Score a predeclared family, reserving its error budget even for unavailable witnesses."""
    names = ["constant", "affine", *(f"chebyshev{d}" for d in polynomial_degrees(formula_degree))]
    if include_pysr:
        names.append("pysr")
    if not .5 < confidence < 1.:
        raise ValueError("Expected a one-sided confidence level strictly between .5 and 1")
    marginal = 1 - (1 - confidence) / len(names)
    readings = {}
    for name in names:
        if name not in witnesses:
            readings[name] = {"status": "no_frozen_formula", "empirical_r2": None, "population_lower": None}
            continue
        formula, prediction = witnesses[name]
        try:
            with np.errstate(over="raise", invalid="raise"):
                reading = formula_r2_bound(y_true, prediction, block=block, confidence=marginal, run_lengths=run_lengths)
        except FloatingPointError:
            # Extrapolation can overflow even when the simpler formulas are usable.
            with np.errstate(over="ignore", invalid="ignore"):
                try:
                    empirical = pooled_r2(y_true, prediction)
                except ValueError:
                    empirical = None
            reading = {"status": "numerical_overflow", "empirical_r2": empirical, "population_lower": None}
        readings[name] = dict(reading, formula=formula)
    result = {"confidence": float(confidence), "formula_degree": int(formula_degree),
              "family_size": len(names), "per_witness_confidence": marginal,
              "correction": "bonferroni", "witnesses": readings}
    for field, value_key, witness_key in (("empirical_r2", "empirical_lower", "empirical_witness"),
                                          ("population_lower", "population_lower", "population_witness")):
        available = {name: row[field] for name, row in readings.items() if row[field] is not None}
        winner = max(available, key=available.get) if available else None
        result[witness_key] = winner
        result[value_key] = available.get(winner)
    return result


def explicit_formula_floor(x_train, y_train, x_test, y_test, *, block=256, confidence=.95, run_lengths=None,
                           pysr_prediction=None, pysr_equations=None, include_pysr=False, formula_degree=3):
    """Evaluate explicit witnesses; one PySR vector formula may be supplied from a frozen run."""
    witnesses = simple_formula_witnesses(x_train, y_train, x_test, formula_degree=formula_degree)
    if pysr_prediction is not None:
        if not include_pysr or not pysr_equations:
            raise ValueError("Supply the frozen PySR equations and declare PySR in the family")
        witnesses["pysr"] = (pysr_equations, pysr_prediction)
    return score_formula_floor(y_test, witnesses, include_pysr=include_pysr, block=block,
                               confidence=confidence, run_lengths=run_lengths, formula_degree=formula_degree)
