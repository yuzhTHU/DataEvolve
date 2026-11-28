""" ... """
import math

from ..metrics import kaplan_glass
from ..metrics.utils import integer
from .base_evaluator import BaseEvaluator, DataProcessor, Evaluation


class KaplanGlassEvaluator(BaseEvaluator):
    """Score a processed trajectory by its direction consistency in revisited boxes."""

    def __init__(self, data, *, bins=8, min_visits=2):
        super().__init__(data)
        self.bins = integer(bins, "bins", 2)
        self.min_visits = integer(min_visits, "min_visits", 2)

    def evaluate(self, data_processor: DataProcessor) -> Evaluation:
        return self.score_segments(data_processor, self._score_segment)

    def _score_segment(self, x):
        score = kaplan_glass(x, bins=self.bins, min_visits=self.min_visits)
        details = {"metric": "Kaplan-Glass", "shape": list(x.shape),
                   "bins": self.bins, "min_visits": self.min_visits}
        if math.isnan(score):
            details["reason"] = "No cell had enough complete nonzero traversals."
        return self.result(score, **details)
