import numpy as np


def activity_matrix(data):
    """Return a floating (time, nodes) matrix, preserving float32 recordings."""
    x = np.asarray(data)
    if x.ndim != 2 or 0 in x.shape or x.dtype.kind not in "biuf":
        raise ValueError("data must be a nonempty real matrix of shape (time, nodes)")
    return x.astype(np.result_type(x.dtype, np.float32), copy=False)
