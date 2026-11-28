"""Turn a JSON list of preprocessing steps into an evaluator-compatible h(x)."""

import json
import inspect
import numpy as np
from functools import partial

from ..operations import activity_groups, group_mean, sample_node_indices, OPERATIONS


def sample_nodes(data, count, *, seed=0):
    """Return a random subset of node columns in their original order.

    Args:
        data: Activity matrix of shape (time, nodes).
        count: Number of distinct nodes to select, from 1 through the number of nodes.
        seed: Random seed for uniform sampling without replacement.

    Returns:
        An activity matrix of shape (time, count) containing the selected columns.
    """
    return data[:, sample_node_indices(data.shape[1], count, seed=seed)]


def activity_group_mean(data, n_groups, *, seed=0):
    """Cluster nodes by their z-scored traces and return each cluster's mean time series.

    Args:
        data: Activity matrix of shape (time, nodes) with at least two frames.
        n_groups: Number of clusters to fit, from 1 through the number of nodes.
        seed: Random seed for mini-batch k-means.

    Returns:
        A (time, groups) matrix of mean activity in the original units, with
        one column per occupied cluster in ascending label order.
    """
    return group_mean(data, activity_groups(data, n_groups, seed=seed))


DEFAULT_OPERATIONS = OPERATIONS | {
    'sample_nodes': sample_nodes,
    'activity_group_mean': activity_group_mean,
}


def start_name(operations):
    name = "start"
    while name in operations:
        name = "_" + name
    return name


def describe_start(start):
    name = getattr(start, "__name__", type(start).__name__)
    summary = (inspect.getdoc(start) or "").partition("\n")[0]
    return f"{name} {summary}".rstrip()


def _apply(transforms, start, data):
    if start is not None:
        data = start(data)
    if not transforms:
        return data
    x = np.asarray(data)
    if x.ndim == 1:
        x = x[:, None]
    for transform in transforms:
        x = transform(x)
    return x


def build_processor(steps, operations=None, *, start=None) -> callable:
    """Compose JSON steps. [] is the identity. Supply the same start callable to replay its step."""
    operations = DEFAULT_OPERATIONS if operations is None else operations
    if not isinstance(steps, list):
        raise ValueError("a candidate must be a list of steps")

    transforms = []
    prefix = None
    prefix_name = start_name(operations) if callable(start) else None
    for index, step in enumerate(steps):
        if not isinstance(step, dict) or not isinstance(step.get("op"), str):
            raise ValueError("each step needs an 'op' name")
        name = step["op"]
        if name == prefix_name:
            if index != 0 or len(step) != 1:
                raise ValueError(f"{name!r} must be the first step and takes no parameters")
            prefix = start
            continue
        if name in operations:
            pass
        elif name in DEFAULT_OPERATIONS:
            raise ValueError(f"operation {name!r} is not allowed")
        else:
            raise ValueError(f"unknown operation: {name!r}")
        operation = operations[name]
        params = {k: v for k, v in step.items() if k != "op"}
        inspect.signature(operation).bind(None, **params)
        transforms.append(partial(operation, **params))

    if prefix is not None and not transforms:
        return prefix
    processor = partial(_apply, transforms, prefix)
    # LLMEvaluator reads this description when reviewing a callable without source.
    description = steps if prefix is None else {"steps": steps, "start": describe_start(prefix)}
    processor.__doc__ = json.dumps(description, ensure_ascii=False)
    return processor
