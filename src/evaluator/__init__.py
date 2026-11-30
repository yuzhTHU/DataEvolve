"""Evaluate a preprocessing callable on one continuous activity segment."""

from .base_evaluator import BaseEvaluator
from .kaplan_glass_evaluator import KaplanGlassEvaluator
from .llm_evaluator import LLMEvaluator
from .revisit_ceiling_evaluator import RevisitCeilingEvaluator, chronological_holdout, one_step_pairs
from .weighted_evaluator import WeightedEvaluator

_EVALUATORS = {
    KaplanGlassEvaluator.__name__: KaplanGlassEvaluator,
    LLMEvaluator.__name__: LLMEvaluator,
    RevisitCeilingEvaluator.__name__: RevisitCeilingEvaluator,
    WeightedEvaluator.__name__: WeightedEvaluator,
}

def load_evaluator(name: str) -> type[BaseEvaluator]:
    if name not in _EVALUATORS:
        raise ValueError(f"Unknown evaluator {name!r}. Available evaluators: {', '.join(_EVALUATORS)}")
    return _EVALUATORS[name]

__all__ = ["BaseEvaluator", "KaplanGlassEvaluator", "LLMEvaluator", "RevisitCeilingEvaluator", "WeightedEvaluator",
           "chronological_holdout", "one_step_pairs", "load_evaluator"]
