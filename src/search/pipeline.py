"""Turn a JSON list of preprocessing steps into an evaluator-compatible h(x)."""

import json
import inspect
import numpy as np
from functools import partial, wraps

from ..core.data import BrainNeuronData
from ..operations import DEFAULT_OPERATION_TIMEOUT, OPERATIONS, run_operation
from ..utils.deadline import timeout_seconds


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
    if isinstance(data, BrainNeuronData):
        operations = transforms if start is None else [start, *transforms]
        for operation in operations:
            data = operation(data)
            if not isinstance(data, BrainNeuronData):
                raise TypeError("a recording operation must return BrainNeuronData with aligned metadata")
        return data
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


def build_processor(steps, operations=None, *, start=None, operation_timeout=DEFAULT_OPERATION_TIMEOUT) -> callable:
    """Compose JSON steps. [] is the identity. Supply the same start callable to replay its step."""
    operations = OPERATIONS if operations is None else operations
    if not isinstance(steps, list):
        raise ValueError('a candidate must be a list of steps, e.g. [{"op":"name"}] even for one step')

    timeout = timeout_seconds(operation_timeout)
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
            if hasattr(start, "_with_operation_timeout"):
                prefix = start._with_operation_timeout(operation_timeout=timeout)
            else:
                prefix = partial(run_operation, start, name=name, timeout=timeout)
            continue
        if name in operations:
            pass
        elif name in OPERATIONS:
            raise ValueError(f"operation {name!r} is not allowed")
        else:
            raise ValueError(f"unknown operation: {name!r}")
        operation = operations[name]
        params = {k: v for k, v in step.items() if k != "op"}
        signature = inspect.signature(operation)
        input_name = next(iter(signature.parameters), None)
        if input_name in params:
            raise ValueError(f"{name}: omit {input_name!r}; the framework supplies the current recording")
        signature.bind(None, **params)
        transforms.append(partial(run_operation, partial(operation, **params), name=name, timeout=timeout))

    processor = partial(_apply, transforms, prefix)
    if prefix is not None and not transforms:
        wraps(start)(processor)
    else:
        # LLMEvaluator reads this description when reviewing a callable without source.
        description = steps if prefix is None else {"steps": steps, "start": describe_start(start)}
        processor.__doc__ = json.dumps(description, ensure_ascii=False)
    # A replayed pipeline applies the caller's current deadline to each original step.
    processor._with_operation_timeout = partial(build_processor, steps, operations, start=start)
    return processor
