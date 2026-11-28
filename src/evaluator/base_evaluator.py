"""Common interface for evaluating a candidate preprocessing function h(x)."""

import inspect
import json
import math
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from ..metrics.utils import series

DataProcessor = Callable[[np.ndarray], ArrayLike]
Evaluation = tuple[float, dict[str, Any]]


class BaseEvaluator(ABC):
    """Bind one continuous input segment; calling the evaluator also formats its report."""

    def __init__(self, data: ArrayLike):
        x = np.asarray(data)
        if x.ndim not in (1, 2) or 0 in x.shape or x.dtype.kind not in "biuf":
            raise ValueError("data must be a nonempty real time series or (time, nodes) matrix")
        self.data = x.view()
        self.data.flags.writeable = False

    def __call__(self, data_processor: DataProcessor) -> tuple[float, dict[str, Any], str]:
        if not self.check_validity(data_processor):
            raise ValueError("data_processor must be callable with one positional input")
        score, details = self.evaluate(data_processor)
        return score, details, self.format_details(details)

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

    def process(self, data_processor: DataProcessor) -> np.ndarray:
        """Apply h once and expose its finite (time, variables) result to metrics."""
        output = data_processor(self.data.view())
        processed = series(output).view()
        processed.flags.writeable = False
        return processed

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
