"""Time-axis operations on a single continuous recording segment."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import lfilter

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


def causal_narrowband(data, period, half_life, *, stages=1):
    """Causal narrowband real/imaginary output. Vary period and half_life (frames) and stages (1, 2, 3, ...); more stages narrow the band.

    Each stage uses z[t] = a*z[t-1] + b*u[t], with a = 2**(-1/half_life)
    * exp(2πi/period) and b = 1 - abs(a). A later stage receives the complex
    output of the preceding stage. Column order is [all real, all imaginary].
    Initialize at the steady state of the first observation in the segment.
    """
    if not np.isfinite(period) or period <= 2:
        raise ValueError("period must be finite and greater than two frames")
    if not np.isfinite(half_life) or half_life <= 0:
        raise ValueError("half_life must be finite and positive")
    if isinstance(stages, (bool, np.bool_)) or not isinstance(stages, (int, np.integer)) or stages < 1:
        raise ValueError("stages must be a positive integer")

    x = activity_matrix(data)
    decay = -np.log(2.0) / half_life
    exponent = decay + 2j * np.pi / period
    pole = np.exp(exponent)
    gain = -np.expm1(decay)
    dc_gain = gain / -np.expm1(exponent)
    n = x.shape[1]
    out = np.empty((len(x), 2*n), dtype=np.float64)
    for first in range(0, n, 64):
        stop = min(first + 64, n)
        block = np.asarray(x[:, first:stop], dtype=np.float64)
        # Filtering changes from the first frame keeps constant inputs exactly constant.
        z = block - block[0]
        for _ in range(stages):
            z = lfilter([gain], [1, -pole], z, axis=0)
        z += dc_gain**stages * block[0]
        out[:, first:stop] = z.real
        out[:, n+first:n+stop] = z.imag
    return out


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
