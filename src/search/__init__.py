"""Score-guided search over composable preprocessing operations."""

from .evolve import DataEvolver, DataProcessorEvolver, Solution
from .pipeline import DEFAULT_OPERATIONS, build_processor

__all__ = ["DataEvolver", "DataProcessorEvolver", "Solution", "DEFAULT_OPERATIONS", "build_processor"]
