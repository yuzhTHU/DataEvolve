"""Per-step deadlines for preprocessing. Large results use anonymous shared memory."""

import logging
import os
from time import monotonic

import numpy as np

from ..core import BrainNeuronData
from ..utils.deadline import run_bounded, timeout_seconds

_output_storage = None
_output_array = None

DEFAULT_OPERATION_TIMEOUT = 60.0
logger = logging.getLogger(__name__)


class OperationTimeout(TimeoutError):
    """A preprocessing step exceeded its wall-clock budget."""


class OperationWorkerError(ValueError):
    """The operation worker exited without a usable result."""


def allocate_output(shape, dtype, *, order="C"):
    """Allocate an operation's final array directly in its worker result storage."""
    global _output_array
    size = int(np.prod(shape)) * np.dtype(dtype).itemsize
    if _output_storage is None or _output_array is not None or size < 1024 * 1024:
        return np.empty(shape, dtype=dtype, order=order)
    _output_storage.truncate(size)
    _output_array = np.memmap(_output_storage, mode="r+", dtype=dtype, shape=shape, order=order)
    return _output_array


def _compute_operation(storage, operation, data, params):
    global _output_storage, _output_array
    _output_storage, _output_array = storage, None
    try:
        output = operation(data, **params)
        direct_result = _output_array
    finally:
        _output_storage = _output_array = None
    recording = isinstance(output, BrainNeuronData)
    x = output.data if recording else np.asarray(output)
    if x.nbytes < 1024 * 1024 or x.dtype.hasobject:
        return output, None
    # Preserve the layout of column-major PCA and sampled outputs. The mapping
    # outlives the descriptor in the parent and disappears after its last user.
    order = "F" if x.flags.f_contiguous and not x.flags.c_contiguous else "C"
    direct = (direct_result is not None and x.shape == direct_result.shape
              and x.strides == direct_result.strides and np.shares_memory(x, direct_result))
    offset = 0
    if not direct:
        if direct_result is not None and np.shares_memory(x, direct_result):
            # Keep a returned view's source pages intact throughout the copy.
            offset = direct_result.nbytes
        storage.truncate(offset + x.nbytes)
        shared = np.memmap(storage, mode="r+", dtype=x.dtype, shape=x.shape, order=order, offset=offset)
        np.copyto(shared, x)
    metadata = {k: v for k, v in vars(output).items() if k != "data"} if recording else None
    return metadata, (x.dtype, x.shape, order, offset)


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
                dtype, shape, order, offset = layout
                x = np.memmap(storage, mode="c", dtype=dtype, shape=shape, order=order, offset=offset)
                value = BrainNeuronData(data=x, **value) if value is not None else x
        status = "ok"
        return value
    except OperationTimeout:
        status = "timeout"
        raise
    finally:
        elapsed = monotonic() - start
        logger.debug("操作 %s %s，耗时 %.3f 秒", name, status, elapsed,
                    extra={"operation_timing": {"operation": name, "status": status, "seconds": elapsed}})
