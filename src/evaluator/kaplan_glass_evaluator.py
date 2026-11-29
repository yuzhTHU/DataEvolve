""" ... """
import math

from ..metrics import kaplan_glass
from ..metrics._timeout import DEFAULT_METRIC_TIMEOUT, MetricTimeout, MetricWorkerError, metric_error, run_metric
from ..metrics.utils import integer
from .base_evaluator import BaseEvaluator, DataProcessor, Evaluation


class KaplanGlassEvaluator(BaseEvaluator):
    """Score a processed trajectory by its direction consistency in revisited boxes."""

    def __init__(self, data, *, bins=8, min_visits=2, metric_timeout=DEFAULT_METRIC_TIMEOUT):
        super().__init__(data, metric_timeout=metric_timeout)
        self.bins = integer(bins, "bins", 2)
        self.min_visits = integer(min_visits, "min_visits", 2)

    def measured_metrics(self, details):
        value = details["score"]
        return {"kaplan_glass": value if value is not None else math.nan}

    def evaluate(self, data_processor: DataProcessor) -> Evaluation:
        return self.score_segments(data_processor, self._score_segment)

    def _score_segment(self, x):
        details = {"metric": "Kaplan-Glass", "shape": list(x.shape),
                   "bins": self.bins, "min_visits": self.min_visits}
        try:
            score = run_metric(kaplan_glass, x, timeout=self.metric_timeout,
                               bins=self.bins, min_visits=self.min_visits)
        except (MetricTimeout, MetricWorkerError) as exc:
            return self.result(math.nan, **details, reason=str(exc), errors={"kaplan_glass": metric_error(exc)})
        if math.isnan(score):
            details["reason"] = "No cell had enough complete nonzero traversals."
        return self.result(score, **details)
