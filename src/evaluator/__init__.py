"""Evaluate a preprocessing callable on one continuous activity segment."""

from typing import Type
from .base_evaluator import BaseEvaluator
from .kaplan_glass_evaluator import KaplanGlassEvaluator
from .llm_evaluator import LLMEvaluator
from .weighted_evaluator import WeightedEvaluator


def load_evaluator(name: str) -> Type[BaseEvaluator]:
    return eval(name)
