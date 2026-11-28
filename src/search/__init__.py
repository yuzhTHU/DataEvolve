"""Score-guided search over composable preprocessing operations."""

from .evolve import DataProcessorEvolver, Solution
from .pipeline import build_processor

__all__ = ["DataProcessorEvolver", "Solution", "build_processor"]
