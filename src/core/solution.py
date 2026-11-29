"""A scored candidate and its measured scalar metrics."""

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike

from .data import BrainNeuronData

DataProcessor = Callable[[np.ndarray | BrainNeuronData], ArrayLike | BrainNeuronData]


def merge_metric_errors(groups):
    """Keep distinct failure reasons when aggregating continuous segments."""
    reasons = {}
    for group in groups:
        for name, message in group.items():
            messages = reasons.setdefault(name, [])
            if message not in messages:
                messages.append(message)
    return {name: "；".join(messages) for name, messages in reasons.items()}


@dataclass
class Solution:
    round: int
    steps: list[dict]
    score: float
    details: dict
    processor: DataProcessor = field(repr=False)
    metrics: dict[str, float] = field(default_factory=dict)
    metric_errors: dict[str, str] = field(default_factory=dict)
