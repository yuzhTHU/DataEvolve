"""Score-guided search over composable preprocessing operations."""

from .evolve import DataProcessorEvolver, Solution
from .pipeline import DEFAULT_OPERATIONS, build_processor

__all__ = ["DataProcessorEvolver", "Solution", "DEFAULT_OPERATIONS", "build_processor"]
