from functools import wraps

import numpy as np

from ..core.data import BrainNeuronData


def recording_operation(operation):
    """Also accept plain arrays for transforms that can run without metadata."""
    @wraps(operation)
    def apply(data, *args, **kwargs):
        if isinstance(data, BrainNeuronData):
            return operation(data, *args, **kwargs)
        return operation(BrainNeuronData.from_array(data), *args, **kwargs).data
    return apply


def activity_matrix(data):
    """Return a floating (time, nodes) matrix, preserving float32 recordings."""
    x = np.asarray(data)
    if x.ndim != 2 or x.shape[1] == 0 or x.dtype.kind not in "biuf":
        raise ValueError("data must be a real matrix of shape (time, nodes) with at least one node")
    return x.astype(np.result_type(x.dtype, np.float32), copy=False)
