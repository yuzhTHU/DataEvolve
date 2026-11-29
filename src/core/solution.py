"""A scored candidate and its measured scalar metrics."""

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike

from .data import BrainNeuronData

DataProcessor = Callable[[np.ndarray | BrainNeuronData], ArrayLike | BrainNeuronData]


@dataclass
class Solution:
    round: int
    steps: list[dict]
    score: float
    details: dict
    processor: DataProcessor = field(repr=False)
    metrics: dict[str, float] = field(default_factory=dict)
