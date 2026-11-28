"""Time-axis operations on a single continuous recording segment."""

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .utils import activity_matrix


def _time_grid(time):
    t = np.asarray(time, dtype=float)
    if t.ndim != 1 or not len(t) or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("time must be a finite, strictly increasing 1-D grid")
    return t


def smooth(data, sigma):
    """Gaussian-smooth each node in time. Sigma is in frames, with reflected ends."""
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be positive and finite")
    return gaussian_filter1d(activity_matrix(data), sigma, axis=0, mode="reflect")


def interpolate(data, time, new_time):
    """Linearly interpolate each node onto new_time within the input time range."""
    x = activity_matrix(data)
    t, target = _time_grid(time), _time_grid(new_time)
    if len(t) != len(x) or len(t) < 2:
        raise ValueError("time must match the data rows and contain at least two frames")
    if target[0] < t[0] or target[-1] > t[-1]:
        raise ValueError("new_time lies outside the input time range")
    return np.column_stack([np.interp(target, t, trace) for trace in x.T])


def zscore(data):
    """Standardize each node across time (ddof=0). Constant traces become zero."""
    x = activity_matrix(data)
    centered = x - x[0]  # Constant traces then center exactly, even in float32.
    centered -= centered.mean(axis=0, dtype=np.float64)
    rms = np.sqrt(np.einsum("tn,tn->n", centered, centered, dtype=np.float64) / len(x))
    centered /= np.where(rms == 0, 1, rms)
    return centered


def detrend(data, *, time=None, tau=None):
    """Fit and subtract an offset plus a linear slope or exponential per node.

    A supplied tau fixes the decay time. It uses the units of time (frames by default).
    """
    x = activity_matrix(data)
    t = np.arange(len(x), dtype=float) if time is None else _time_grid(time)
    if len(t) != len(x):
        raise ValueError("time must match the data rows")
    trend = t - t[0]
    if tau is not None:
        if not np.isfinite(tau) or tau <= 0:
            raise ValueError("tau must be positive and finite")
        trend = np.expm1(-trend / tau)  # The fitted offset absorbs the constant shift.
    design = np.column_stack((np.ones(len(t)), trend))
    coefficients = np.linalg.lstsq(design, x, rcond=None)[0]
    return x - design @ coefficients


def state_slices(states, state):
    """Return one half-open slice per contiguous occurrence of state, in time order."""
    states = np.asarray(states)
    if states.ndim != 1:
        raise ValueError("states must have one label per frame")
    edges = np.flatnonzero(np.diff(states == state, prepend=False, append=False))
    return [slice(start, stop) for start, stop in edges.reshape(-1, 2)]
