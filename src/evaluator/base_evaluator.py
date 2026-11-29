"""Common interface for evaluating a candidate preprocessing function h(x)."""

import inspect
import json
import math
from abc import ABC, abstractmethod
from dataclasses import replace
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from ..core import BrainNeuronData
from ..core.solution import DataProcessor, merge_metric_errors
from ..metrics._timeout import DEFAULT_METRIC_TIMEOUT, timeout_seconds
from ..metrics.utils import matrix, series

Evaluation = tuple[float, dict[str, Any]]


class BaseEvaluator(ABC):
    """Bind an input recording and format the score and details of each candidate."""

    def __init__(self, data: ArrayLike | BrainNeuronData, *, metric_timeout=DEFAULT_METRIC_TIMEOUT):
        self.metric_timeout = timeout_seconds(metric_timeout)
        x = data.data if isinstance(data, BrainNeuronData) else np.asarray(data)
        if x.ndim not in (1, 2) or 0 in x.shape or x.dtype.kind not in "biuf":
            raise ValueError("data must be a nonempty real time series or (time, nodes) matrix")
        x = x.view()
        x.flags.writeable = False
        self.data = replace(data, data=x) if isinstance(data, BrainNeuronData) else x

    def __call__(self, data_processor: DataProcessor) -> tuple[float, dict[str, Any], str]:
        if not self.check_validity(data_processor):
            raise ValueError("data_processor must be callable with one positional input")
        score, details = self.evaluate(data_processor)
        return score, details, self.format_details(details)

    def measured_metrics(self, details):
        """Extract scalar readings already computed by this evaluator."""
        name = details.get("metric")
        if not name or "score" not in details:
            return {}
        score = details["score"]
        return {name: score if score is not None else math.nan}

    def check_validity(self, data_processor: DataProcessor) -> bool:
        """Check the call signature without running the candidate."""
        if not callable(data_processor):
            return False
        try:
            signature = inspect.signature(data_processor)
        except (TypeError, ValueError):  # Some NumPy callables have no Python signature.
            return True
        try:
            signature.bind(self.data)
        except TypeError:
            return False
        return True

    def process(self, data_processor: DataProcessor, *, validate=True) -> np.ndarray | BrainNeuronData:
        """Apply h once and preserve run boundaries for scoring and winner replay."""
        if isinstance(self.data, BrainNeuronData):
            source = replace(self.data, data=self.data.data.view(), node_info=self.data.node_info.copy(),
                             time_info=self.data.time_info.copy())
        else:
            source = self.data.view()
        output = data_processor(source)
        if isinstance(source, BrainNeuronData) and not isinstance(output, BrainNeuronData):
            raise TypeError("a recording processor must return BrainNeuronData with aligned metadata")
        if isinstance(output, BrainNeuronData) and not output.time_num:
            raise ValueError("the processor selected no frames for evaluation")
        values = output.data if isinstance(output, BrainNeuronData) else output
        # The scoring path performs the full scan and conversion under the metric deadline.
        processed = (series(values) if validate else matrix(values)).view()
        processed.flags.writeable = False
        return replace(output, data=processed) if isinstance(output, BrainNeuronData) else processed

    def score_segments(self, data_processor, score_segment):
        """Evaluate each continuous trajectory and weight its score by its frame count."""
        output = self.process(data_processor, validate=False)
        return self.score_output_segments(output, score_segment)

    def score_output_segments(self, output, score_segment):
        if not isinstance(output, BrainNeuronData):
            return score_segment(output)
        if not output.breaks:
            return score_segment(output.data)
        results = [score_segment(output.data[s]) for s in output.segments]
        scores, details = zip(*results)
        lengths = [s.stop - s.start for s in output.segments]
        score = np.average(scores, weights=lengths)
        return self.result(score, metric=details[0]["metric"], shape=list(output.shape),
                           aggregation="frame_weighted_mean", segments=list(details),
                           errors=merge_metric_errors(segment.get("errors", {}) for segment in details))

    @abstractmethod
    def evaluate(self, data_processor: DataProcessor) -> Evaluation:
        """Return a higher-is-better score and its details."""

    @staticmethod
    def result(score: float, **details: Any) -> Evaluation:
        """An undefined objective ranks last and is represented by null in the report."""
        if math.isfinite(score):
            return float(score), {**details, "status": "ok", "score": float(score)}
        return -math.inf, {**details, "status": "undefined", "score": None}

    def format_details(self, details: dict[str, Any]) -> str:
        return json.dumps(details, ensure_ascii=False, indent=2, default=str)
