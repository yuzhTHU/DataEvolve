"""Turn a JSON list of preprocessing steps into an evaluator-compatible h(x)."""

import inspect
import json
from functools import partial

import numpy as np

from ..operations import activity_groups, detrend, group_mean, pca, sample_node_indices, smooth, zscore


def sample_nodes(data, count, *, seed=0):
    """Select count distinct columns in recording order."""
    return data[:, sample_node_indices(data.shape[1], count, seed=seed)]


def activity_group_mean(data, n_groups, *, seed=0):
    """Cluster columns by activity and average each group."""
    return group_mean(data, activity_groups(data, n_groups, seed=seed))


DEFAULT_OPERATIONS = {
    f.__name__: f for f in (pca, sample_nodes, activity_group_mean, smooth, detrend, zscore)
}


def _apply(transforms, data):
    x = np.asarray(data)
    if x.ndim == 1:
        x = x[:, None]
    for transform in transforms:
        x = transform(x)
    return x


def build_processor(steps, operations=None):
    """Compose steps in order, e.g. [{"op": "smooth", "sigma": 2}, {"op": "zscore"}]."""
    operations = DEFAULT_OPERATIONS if operations is None else operations
    if not isinstance(steps, list):
        raise ValueError("a candidate must be a list of steps")

    transforms = []
    for step in steps:
        if not isinstance(step, dict) or not isinstance(step.get("op"), str):
            raise ValueError("each step needs an 'op' name")
        name = step["op"]
        if name not in operations:
            raise ValueError(f"unknown operation: {name!r}")
        operation = operations[name]
        params = {k: v for k, v in step.items() if k != "op"}
        inspect.signature(operation).bind(None, **params)
        transforms.append(partial(operation, **params))

    processor = partial(_apply, transforms)
    # LLMEvaluator reads this description when reviewing a callable without source.
    processor.__doc__ = json.dumps(steps, ensure_ascii=False)
    return processor
