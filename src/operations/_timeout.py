"""Per-step deadlines for preprocessing. Large results use anonymous shared memory."""

import logging
import os
from time import monotonic

import numpy as np

from ..core import BrainNeuronData
from ..utils.deadline import run_bounded, timeout_seconds

DEFAULT_OPERATION_TIMEOUT = 60.0
logger = logging.getLogger(__name__)


class OperationTimeout(TimeoutError):
    """A preprocessing step exceeded its wall-clock budget."""


class OperationWorkerError(ValueError):
    """The operation worker exited without a usable result."""


def _compute_operation(storage, operation, data, params):
    output = operation(data, **params)
    recording = isinstance(output, BrainNeuronData)
    x = output.data if recording else np.asarray(output)
    if x.nbytes < 1024 * 1024 or x.dtype.hasobject:
        return output, None
    # Preserve the layout of column-major PCA and sampled outputs. The mapping
    # outlives the descriptor in the parent and disappears after its last user.
    order = "F" if x.flags.f_contiguous and not x.flags.c_contiguous else "C"
    storage.truncate(x.nbytes)
    shared = np.memmap(storage, mode="r+", dtype=x.dtype, shape=x.shape, order=order)
    np.copyto(shared, x)
    metadata = {k: v for k, v in vars(output).items() if k != "data"} if recording else None
    return metadata, (x.dtype, x.shape, order)


def run_operation(operation, data, *, name=None, timeout=DEFAULT_OPERATION_TIMEOUT, **params):
    """Run one operation with a Linux worker deadline, or inline when timeout is None."""
    name = name or getattr(operation, "__name__", type(operation).__name__)
    seconds = timeout_seconds(timeout)
    if seconds is None:
        return operation(data, **params)
    start = monotonic()
    status = "error"
    try:
        with os.fdopen(os.memfd_create("dataevolve-operation"), "w+b") as storage:
            value, layout = run_bounded("operation", OperationTimeout, OperationWorkerError,
                                        _compute_operation, storage, operation, data, params, timeout=seconds, name=name)
            if layout is not None:
                dtype, shape, order = layout
                x = np.memmap(storage, mode="c", dtype=dtype, shape=shape, order=order)
                value = BrainNeuronData(data=x, **value) if value is not None else x
        status = "ok"
        return value
    except OperationTimeout:
        status = "timeout"
        raise
    finally:
        elapsed = monotonic() - start
        logger.info("操作 %s %s，耗时 %.3f 秒", name, status, elapsed,
                    extra={"operation_timing": {"operation": name, "status": status, "seconds": elapsed}})
