"""Numerical diagnostics for the output of a winning preprocessing pipeline."""

from functools import cache, partial

import numpy as np

from . import geometry, information, neighbors, stochastic, surrogates
from .utils import integer, series


def scoring_metrics(bins):
    """Scalar metrics available to the search objective, before weighting."""
    return {
        "increment_r2": neighbors.increment_r2,
        "kaplan_glass": partial(geometry.kaplan_glass, bins=bins),
        "spectral_entropy": information.spectral_entropy,
        "wayland": neighbors.wayland,
    }


def _json_value(value):
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    return np.where(np.isfinite(value), value, None).tolist()


def _measure(calls, errors):
    values = {}
    for name, call in calls.items():
        try:
            values[name] = _json_value(call())
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
            values[name] = None
            errors[name] = str(exc)
    return values


def metric_report(data, *, bins=4, frames=2048, variables=16):
    """Measure search metrics on the full output and other diagnostics on a contiguous prefix."""
    full = series(data)
    frames = None if frames is None else integer(frames, "frames")
    variables = None if variables is None else integer(variables, "variables")
    x = full[:frames, :variables]
    cut = int(0.7 * len(x))
    train, test = x[:cut], x[cut:]
    scale = np.sqrt(np.var(x - x[0], axis=0).sum())
    radii = scale * np.array([0.1, 0.2, 0.4])
    epsilon = radii[1]
    max_lag, fit, lags = 20, (2, 8), (1, 2, 4)
    dimension = 3
    surrogate_options = {"alternative": "less", "method": "ft", "n_surrogates": 19, "seed": 0}

    @cache
    def residuals():
        return stochastic.innovation_residuals(train, test)

    errors = {}
    full_values = _measure({name: partial(metric, full) for name, metric in scoring_metrics(bins).items()}, errors)
    window_values = _measure({
        "pecora_continuity": lambda: neighbors.pecora_continuity(x, epsilon),
        "prediction_errors": lambda: neighbors.prediction_errors(train, test),
        "false_nearest_neighbors": lambda: neighbors.false_nearest_neighbors(x, dimension),
        "surrogate_test": lambda: surrogates.surrogate_test(x, neighbors.wayland, **surrogate_options),
        "divergence_curve": lambda: geometry.divergence_curve(x, max_lag),
        "lyapunov_exponent": lambda: geometry.lyapunov_exponent(x, fit),
        "finite_size_lyapunov": lambda: geometry.finite_size_lyapunov(x, radii[:2], max_lag=max_lag),
        "correlation_sum": lambda: geometry.correlation_sum(x, radii),
        "correlation_dimension": lambda: geometry.correlation_dimension(x, radii),
        "recurrence_stats": lambda: geometry.recurrence_stats(x, epsilon),
        "state_entropy": lambda: information.state_entropy(x, bins=bins),
        "conditional_entropy": lambda: information.conditional_entropy(x, bins=bins),
        "markov_error": lambda: information.markov_error(x, bins=bins),
        "structure_function": lambda: stochastic.structure_function(x, lags),
        "quadratic_variation": lambda: stochastic.quadratic_variation(x),
        "conditional_moments": lambda: stochastic.conditional_moments(train, test[:1]),
        "innovation_residuals": residuals,
        "residual_correlations": lambda: stochastic.residual_correlations(residuals()),
    }, errors)
    return {
        "full_shape": list(full.shape), "window_shape": list(x.shape),
        "parameters": {
            "bins": bins, "dt": 1, "test_start": cut, "conditional_moments_query": cut,
            "radii": _json_value(radii), "epsilon": _json_value(epsilon), "separation": _json_value(radii[:2]),
            "max_lag": max_lag, "lyapunov_fit": fit, "structure_lags": lags, "embedding_dimension": dimension,
            "surrogate_test": {"statistic": "wayland", **surrogate_options},
        },
        "full": full_values, "window": window_values, "errors": errors,
    }
