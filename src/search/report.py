"""Diagnostics for the output and method of a winning preprocessing pipeline."""

from functools import cache, partial
from inspect import signature
from math import isfinite

import numpy as np

from ..core import BrainNeuronData
from ..core.solution import merge_metric_errors
from ..metrics.registry import discover_metrics
from ..metrics.runtime import DEFAULT_METRIC_TIMEOUT, metric_error, run_metric, timeout_seconds
from ..metrics.neighbors import wayland
from ..metrics.state_predictability import state_increment_r2
from ..metrics.utils import integer, matrix, scalar_input, series


def _with_bins(metric, bins):
    return partial(metric, bins=bins) if "bins" in signature(metric).parameters else metric


def scoring_metrics(bins):
    """Scalar metrics available to the search objective, before weighting."""
    return {**{name: _with_bins(metric, bins) for name, metric in discover_metrics()["full"].items()},
            "state_increment_r2": partial(state_increment_r2, score_only=True)}


def _json_value(value):
    if isinstance(value, (np.ndarray, np.generic)):
        value = value.tolist()
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, float) and not isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Unsupported metric result: {type(value).__name__}")


def _measure(metrics, calculate, errors):
    values = {}
    for name, metric in metrics.items():
        try:
            values[name] = _json_value(calculate(metric))
        except Exception as exc:
            values[name] = None
            errors[name] = metric_error(exc)
    return values


def _radii(window):
    x = series(window)
    return np.sqrt(np.var(x - x[0], axis=0).sum()) * np.array([0.1, 0.2, 0.4])


def _segment_report(data, bins, frames, variables, metrics, timeout):
    full = matrix(data)
    frames = None if frames is None else integer(frames, "frames")
    variables = None if variables is None else integer(variables, "variables")
    x = full[:frames, :variables]
    cut = int(0.7 * len(x))
    train, test = x[:cut], x[cut:]
    errors = {}
    try:
        radii = run_metric(_radii, x, name="diagnostic_radii", timeout=timeout)
    except Exception as exc:
        errors["diagnostic_radii"] = metric_error(exc)
        radii = [None, None, None]
    surrogate_options = {"alternative": "less", "method": "ft", "n_surrogates": 19, "seed": 0}
    inputs = {
        "train": train, "test": test, "points": test[:1], "bins": bins, "dt": 1,
        "radii": radii, "epsilon": radii[1], "separation": radii[:2], "max_lag": 20,
        "fit": (2, 8), "lags": (1, 2, 4), "dimension": 3,
        "statistic": wayland, "alternative": surrogate_options["alternative"],
    }

    @cache
    def window_value(metric):
        first, *others = signature(metric).parameters
        source = inputs.get(first, x)
        if first == "residuals":
            if "innovation_residuals" in errors:
                raise ValueError("innovation_residuals: " + errors["innovation_residuals"])
            source = window_value(metrics["window"]["innovation_residuals"])
        if "diagnostic_radii" in errors and {"radii", "epsilon", "separation"}.intersection(others):
            raise ValueError(errors["diagnostic_radii"])
        kwargs = {key: inputs[key] for key in others if key in inputs}
        def calculate():
            # Residuals may contain intentional gaps from singular local covariances.
            return metric(source if first == "residuals" else series(source), **kwargs)
        return run_metric(calculate, name=metric.__name__, timeout=timeout)

    def full_value(metric):
        return run_metric(scalar_input, _with_bins(metric, bins), full, name=metric.__name__, timeout=timeout)

    full_values = _measure(metrics["full"], full_value, errors)
    window_values = _measure(metrics["window"], window_value, errors)
    return {
        "full_shape": list(full.shape), "window_shape": list(x.shape),
        "parameters": {
            "bins": bins, "dt": inputs["dt"], "test_start": cut, "conditional_moments_query": cut,
            "radii": _json_value(radii), "epsilon": _json_value(inputs["epsilon"]),
            "separation": _json_value(inputs["separation"]),
            "max_lag": inputs["max_lag"], "lyapunov_fit": inputs["fit"], "structure_lags": inputs["lags"],
            "embedding_dimension": inputs["dimension"], "surrogate_test": {"statistic": "wayland", **surrogate_options},
        },
        "full": full_values, "window": window_values, "errors": errors,
    }


def scalar_catalog():
    """Full-output scoring metrics and scalar-returning window diagnostics."""
    groups = discover_metrics()
    return {"full": groups["full"], "window": {
        name: metric for name, metric in groups["window"].items()
        if signature(metric).return_annotation is float
    }}


def fill_scalar_metrics(solution, evaluator, catalog, *, bins, frames, variables):
    missing = {scope: {name: metric for name, metric in group.items() if name not in solution.metrics}
               for scope, group in catalog.items()}
    if not any(missing.values()):
        return
    output = evaluator.process(solution.processor, validate=False)
    segments = [output.data[s] for s in output.segments] if isinstance(output, BrainNeuronData) else [output]
    readings = []
    segment_errors = []
    for segment in segments:
        report = _segment_report(segment, bins, frames, variables, missing, evaluator.metric_timeout)
        reading = {**report["full"], **report["window"]}
        readings.append(reading)
        segment_errors.append({name: reason for name, reason in report["errors"].items() if name in reading})
    solution.metric_errors.update(merge_metric_errors(segment_errors))
    lengths = [len(s) for s in segments]
    for name in readings[0]:
        values = [reading[name] for reading in readings]
        solution.metrics[name] = float("nan") if None in values else float(np.average(values, weights=lengths))


def metric_report(data, *, bins=4, frames=2048, variables=16, processor=None, evaluation=None, api=None,
                  metric_timeout=DEFAULT_METRIC_TIMEOUT, include_state_r2=False, include_review=True):
    """Compute diagnostics within each run and request one review for the winning pipeline."""
    errors = {}
    timeout = timeout_seconds(metric_timeout)
    metrics = discover_metrics(errors)
    if isinstance(data, BrainNeuronData) and data.breaks:
        segments = [_segment_report(data.data[s], bins, frames, variables, metrics, timeout) for s in data.segments]
        lengths = [segment["full_shape"][0] for segment in segments]
        full = {}
        for name in metrics["full"]:
            values = [segment["full"][name] for segment in segments]
            full[name] = None if None in values else float(np.average(values, weights=lengths))
        report = {"full_shape": list(data.shape), "aggregation": "frame_weighted_mean",
                  "full": full, "segments": segments, "errors": {}}
    else:
        values = data.data if isinstance(data, BrainNeuronData) else data
        report = _segment_report(values, bins, frames, variables, metrics, timeout)

    if isinstance(data, BrainNeuronData):
        report["recording"] = data.summary()
    if include_state_r2:
        report.update(_measure({"state_increment_r2": state_increment_r2},
                               lambda metric: run_metric(metric, data, timeout=timeout), errors))
    evaluation = {} if evaluation is None else evaluation

    def review_value(metric):
        if evaluation.get("metric") == metric.__name__ and evaluation.get("review") is not None:
            return evaluation["review"]
        if api is None or processor is None:
            raise ValueError("Model review requires a processor description and an API client")
        evidence = {"objective": evaluation, "full_shape": report["full_shape"], "full": report["full"]}
        if "recording" in report:
            evidence["recording"] = report["recording"]
        if "segments" in report:
            evidence["aggregation"] = report["aggregation"]
            evidence["segment_lengths"] = lengths
        return run_metric(metric, processor, evidence, api=api, timeout=timeout)

    if include_review:
        report.update(_measure(metrics["review"], review_value, errors))
    else:
        report.update(dict.fromkeys(metrics["review"]))
        report["llm_review_status"] = "skipped"
    report["errors"].update(errors)
    return report
