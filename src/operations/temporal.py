"""Time-axis operations on a single continuous recording segment."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import lfilter

from ._discovery import operation_helper
from .utils import activity_matrix


def _time_grid(time):
    t = np.asarray(time, dtype=float)
    if t.ndim != 1 or not len(t) or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("time must be a finite, strictly increasing 1-D grid")
    return t


def smooth(data, sigma):
    """Smooth each node's time series with a centered Gaussian kernel (sigma in frames).

    Args:
        data: Activity matrix of shape (time, nodes).
        sigma: Positive, finite standard deviation of the kernel in frames.

    Returns:
        Smoothed activity of shape (time, nodes), with reflection at both ends.
    """
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be positive and finite")
    return gaussian_filter1d(activity_matrix(data), sigma, axis=0, mode="reflect")


def causal_narrowband(data, period, half_life, *, stages=1):
    """Causally filter each node near a target period and return real and imaginary traces.

    Each stage computes z[t] = a*z[t-1] + (1 - abs(a))*u[t], where
    a = 2**(-1/half_life) * exp(2πi/period). The filter starts at steady
    state for the segment's first observation.

    Args:
        data: Activity matrix of shape (time, nodes) for one continuous segment.
        period: Center period in frames, finite and greater than two.
        half_life: Positive, finite decay half-life of each stage in frames.
        stages: Number of stages to cascade (a positive integer). More stages
            narrow the band.

    Returns:
        A (time, 2 * nodes) matrix with all real columns followed by all
        imaginary columns, each in the original node order.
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
    """Linearly resample each node at new times within the original time range.

    Args:
        data: Activity matrix of shape (time, nodes) with at least two frames.
        time: Strictly increasing, finite sample times, one per input frame.
        new_time: Nonempty, strictly increasing finite target times within the
            input time range.

    Returns:
        Interpolated activity of shape (len(new_time), nodes).
    """
    x = activity_matrix(data)
    t, target = _time_grid(time), _time_grid(new_time)
    if len(t) != len(x) or len(t) < 2:
        raise ValueError("time must match the data rows and contain at least two frames")
    if target[0] < t[0] or target[-1] > t[-1]:
        raise ValueError("new_time lies outside the input time range")
    return np.column_stack([np.interp(target, t, trace) for trace in x.T])


def zscore(data):
    """Z-score each node across time, mapping constant traces to zero.

    Args:
        data: Activity matrix of shape (time, nodes).

    Returns:
        A (time, nodes) matrix centered and scaled using each node's mean and
        population standard deviation (ddof=0).
    """
    x = activity_matrix(data)
    centered = x - x[0]  # Constant traces then center exactly, even in float32.
    centered -= centered.mean(axis=0, dtype=np.float64)
    rms = np.sqrt(np.einsum("tn,tn->n", centered, centered, dtype=np.float64) / len(x))
    centered /= np.where(rms == 0, 1, rms)
    return centered


def detrend(data, *, time=None, tau=None):
    """Remove each node's linear trend, or its exponential decay when tau is set.

    Args:
        data: Activity matrix of shape (time, nodes).
        time: Strictly increasing, finite sample times, one per frame. Defaults
            to frame indices.
        tau: Fixed positive, finite decay time in the units of time. None
            selects a linear fit.

    Returns:
        A (time, nodes) matrix of residuals after fitting an offset and trend
        to each node by least squares.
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


@operation_helper
def state_slices(states, state):
    """Return a frame slice for each contiguous run of the requested state.

    Args:
        states: Sequence of state labels, one per frame in time order.
        state: Label to match.

    Returns:
        A list of half-open slices in time order, empty if the state is absent.
    """
    states = np.asarray(states)
    if states.ndim != 1:
        raise ValueError("states must have one label per frame")
    edges = np.flatnonzero(np.diff(states == state, prepend=False, append=False))
    return [slice(start, stop) for start, stop in edges.reshape(-1, 2)]
