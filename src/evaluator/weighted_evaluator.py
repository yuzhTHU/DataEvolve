"""Combine scalar trajectory metrics and reuse their measured values across objectives."""

import math
import numpy as np
from collections.abc import Callable, Mapping
from functools import partial

from ..metrics._timeout import DEFAULT_METRIC_TIMEOUT, MetricTimeout, MetricWorkerError, metric_error, run_metric
from ..metrics.utils import scalar_input
from .base_evaluator import BaseEvaluator, DataProcessor, Evaluation


class WeightedEvaluator(BaseEvaluator):
    """Evaluate all named metrics on the same processed segment, once per metric."""

    def __init__(self, data, metrics: Mapping[str, Callable[[np.ndarray], float]], *, weights=None,
                 metric_timeout=DEFAULT_METRIC_TIMEOUT):
        super().__init__(data, metric_timeout=metric_timeout)
        self.metrics = dict(metrics)
        names_ok = all(isinstance(name, str) and name for name in self.metrics)
        if not self.metrics or not names_ok or not all(map(callable, self.metrics.values())):
            raise ValueError("metrics must map nonempty names to scalar metric functions")
        self.weights = self._weights(self.metrics, weights)

    def measured_metrics(self, details):
        segments = details.get("segments", [details])
        lengths = [segment["shape"][0] for segment in segments]
        return {
            name: float(np.average([s["values"][name] for s in segments], weights=lengths))
            if all(s["values"][name] is not None for s in segments) else math.nan
            for name in self.metrics
        }

    def evaluate(self, data_processor: DataProcessor) -> Evaluation:
        recording_metrics = {name: metric for name, metric in self.metrics.items()
                             if getattr(getattr(metric, "func", metric), "accepts_recording", False)}
        if not recording_metrics:
            return self.score_segments(data_processor, self._score_segment)
        output = self.process(data_processor, validate=False)
        whole = self._measure_metrics(recording_metrics, output)
        remaining = {name: metric for name, metric in self.metrics.items() if name not in recording_metrics}
        if not remaining:
            return self._result(output.shape, *whole)
        return self.score_output_segments(output, partial(self._score_segment, metrics=remaining, whole=whole))

    def _measure_metric(self, name, metric, x):
        raw = run_metric(scalar_input, metric, x, name=name, timeout=self.metric_timeout)
        return self._value(raw, name)

    def _measure_metrics(self, metrics, x):
        values, errors = {}, {}
        for name, metric in metrics.items():
            try:
                values[name] = self._measure_metric(name, metric, x)
            except (MetricTimeout, MetricWorkerError) as exc:
                values[name] = None
                errors[name] = metric_error(exc)
        return values, errors

    def _score_segment(self, x, *, metrics=None, whole=None):
        values, errors = self._measure_metrics(self.metrics if metrics is None else metrics, x)
        if whole is not None:
            values.update(whole[0])
            errors.update(whole[1])
        return self._result(x.shape, values, errors)

    def _result(self, shape, values, errors):
        score = self.weighted_score(values, self.weights)
        return self.result(score, metric="weighted_sum", shape=list(shape),
                           values=values, weights=self.weights.copy(), errors=errors)

    @staticmethod
    def _weights(values, weights):
        if weights is None:
            return dict.fromkeys(values, 1.0)
        if values.keys() != weights.keys():
            raise ValueError("weights must have exactly the same names as the metrics")
        result = {name: float(w) for name, w in weights.items()}
        if not all(math.isfinite(w) for w in result.values()):
            raise ValueError("weights must be finite")
        return result

    @staticmethod
    def _value(raw, name):
        if raw is None:
            return None
        x = np.asarray(raw)
        if x.ndim != 0 or x.dtype.kind not in "biuf":
            raise ValueError(f"metric {name!r} must return a real scalar (select a field for structured metrics)")
        value = float(x)
        return value if math.isfinite(value) else None

    @staticmethod
    def weighted_score(values: Mapping[str, float | None], weights: Mapping[str, float]) -> float:
        """Sum signed weight * value. An undefined active term makes the objective undefined."""
        total = 0.0
        for name, weight in WeightedEvaluator._weights(values, weights).items():
            if weight:
                value = WeightedEvaluator._value(values[name], name)
                if value is None:
                    return -math.inf
                total += weight * value
        return total if math.isfinite(total) else -math.inf
