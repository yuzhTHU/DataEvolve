"""Time-axis operations respecting the continuous segments of a recording."""

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.signal import lfilter

from ..utils.cuda import try_cuda
from ._accelerated import gaussian
from ._temporal_gpu import causal_filter
from ._temporal_gpu import detrend as gpu_detrend
from ._temporal_gpu import interpolate as gpu_interpolate
from ._temporal_gpu import zscore as gpu_zscore
from .utils import activity_matrix, metadata_columns, recording_operation


def _time_grid(time):
    t = np.asarray(time, dtype=float)
    if t.ndim != 1 or not len(t) or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("time must be a finite, strictly increasing 1-D grid")
    return t


@recording_operation
def smooth(data, sigma):
    """Smooth each node's time series with a centered Gaussian kernel (sigma in frames).

    Args:
        data: Activity matrix or annotated (time, nodes) recording.
        sigma: Positive, finite standard deviation of the kernel in frames.

    Returns:
        Smoothed activity of shape (time, nodes), with reflection at both ends of each run.
    """
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be positive and finite")

    def filter_segment(segment):
        x = activity_matrix(data.data[segment])
        if _large_float_matrix(x):
            result = try_cuda(gaussian, x, sigma)
            if result is not None:
                return result
        return gaussian_filter1d(x, sigma, axis=0, mode="reflect")

    return data.map_segments(filter_segment)


@recording_operation
def causal_narrowband(data, period, half_life, *, stages=1):
    """Causally filter each node near a target period and return real and imaginary traces.

    Each stage computes z[t] = a*z[t-1] + (1 - abs(a))*u[t], where
    a = 2**(-1/half_life) * exp(2πi/period). The filter starts at steady
    state for the segment's first observation.

    Args:
        data: Activity matrix or annotated recording. Each continuous run starts a fresh filter.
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

    nodes = pd.concat([data.node_info, data.node_info], keys=["real", "imag"], names=["quadrature"])
    return data.map_segments(lambda s: _filter_run(data.data[s], period, half_life, stages), node_info=nodes)


def _filter_run(values, period, half_life, stages):
    x = activity_matrix(values)
    decay = -np.log(2.0) / half_life
    exponent = decay + 2j * np.pi / period
    pole = np.exp(exponent)
    gain = -np.expm1(decay)
    dc_gain = gain / -np.expm1(exponent)
    if _large_float_matrix(x):
        output = try_cuda(causal_filter, x, gain, pole, dc_gain**stages, stages)
        if output is not None:
            return output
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


@recording_operation
def interpolate(data, time, new_time):
    """Linearly resample nodes within each continuous run.

    Args:
        data: Activity matrix or annotated recording.
        time: Strictly increasing finite sample times, a time_info column name,
            or None to use the numeric time_info index (frame indices on bare arrays).
        new_time: Increasing finite target times inside the overall input range.

    Returns:
        Activity at targets covered by a run. The time_info index records the
        target times. Frame annotations follow the most recent source frame.
    """
    target = _time_grid(new_time)
    if isinstance(time, str):
        source = metadata_columns(data, "time_info", time, "interpolate")
    else:
        source = data.time_info.index if time is None else time
    if not data.time_num:
        return data
    t = _time_grid(source)
    if len(t) != data.time_num:
        raise ValueError("time must match the data rows")
    if target[0] < t[0] or target[-1] > t[-1]:
        raise ValueError("new_time lies outside the input time range")

    parts, grids = [], []
    for s in data.segments:
        first = target.searchsorted(t[s.start])
        stop = target.searchsorted(t[s.stop - 1], side="right")
        grid = target[first:stop]
        if len(grid):
            x = activity_matrix(data.data[s])
            values = try_cuda(gpu_interpolate, x, t[s], grid) if _large_float_matrix(x) else None
            if values is None:
                values = np.column_stack([np.interp(grid, t[s], trace) for trace in data.data[s].T])
            parts.append(values)
            grids.append(grid)
    times = np.concatenate(grids) if grids else target[:0]
    if not parts:
        values = np.empty((0, data.node_num))
    else:
        values = parts[0] if len(parts) == 1 else np.concatenate(parts)
    frames = data.time_info.iloc[t.searchsorted(times, side="right") - 1].copy()
    frames.index = pd.Index(times, name=time if isinstance(time, str) else data.time_info.index.name)
    if isinstance(time, str):
        frames[time] = times
    breaks = tuple(np.cumsum([len(grid) for grid in grids[:-1]], dtype=int))
    rate = data.sampling_rate
    if rate is not None and not np.array_equal(t, times):
        source_steps = np.concatenate([np.diff(t[s]) for s in data.segments])
        target_steps = np.concatenate([np.diff(grid) for grid in grids]) if grids else np.array([])
        if (source_steps.size and target_steps.size
                and np.allclose(source_steps, source_steps[0], atol=0)
                and np.allclose(target_steps, target_steps[0], atol=0)):
            rate *= source_steps[0] / target_steps[0]
        else:
            rate = None
    return data.with_data(values, time_info=frames, breaks=breaks, sampling_rate=rate)


@recording_operation
def zscore(data):
    """Z-score each node within each continuous run, mapping constant traces to zero.

    Args:
        data: Activity matrix of shape (time, nodes).

    Returns:
        A (time, nodes) matrix centered and scaled using each node's mean and
        population standard deviation (ddof=0).
    """
    return data.map_segments(lambda s: _zscore_run(data.data[s]))


def _large_float_matrix(x):
    return x.size >= 8_000_000 and x.dtype in (np.float32, np.float64)


def _zscore_run(values):
    x = activity_matrix(values)
    if _large_float_matrix(x):
        result = try_cuda(gpu_zscore, x)
        if result is not None:
            return result
    return _zscore_cpu(x)


def _zscore_cpu(x):
    centered = x - x[0]  # Constant traces then center exactly, even in float32.
    centered -= centered.mean(axis=0, dtype=np.float64)
    rms = np.sqrt(np.einsum("tn,tn->n", centered, centered, dtype=np.float64) / len(x))
    centered /= np.where(rms == 0, 1, rms)
    return centered


@recording_operation
def detrend(data, *, time=None, tau=None):
    """Remove each node's linear trend, or its exponential decay when tau is set.

    Args:
        data: Activity matrix of shape (time, nodes).
        time: Strictly increasing, finite sample times or a time_info column name.
            Defaults to frame positions. Each continuous run gets its own fit.
        tau: Fixed positive, finite decay time in the units of time. None
            selects a linear fit.

    Returns:
        A (time, nodes) matrix of residuals after fitting an offset and trend
        to each node by least squares.
    """
    if isinstance(time, str):
        time = metadata_columns(data, "time_info", time, "detrend")
    t = np.arange(data.time_num, dtype=float) if time is None else _time_grid(time)
    if len(t) != data.time_num:
        raise ValueError("time must match the data rows")
    if tau is not None and (not np.isfinite(tau) or tau <= 0):
        raise ValueError("tau must be positive and finite")
    return data.map_segments(lambda s: _detrend_run(data.data[s], t[s], tau))


def _detrend_run(values, t, tau):
    x = activity_matrix(values)
    trend = t - t[0]
    if tau is not None:
        trend = np.expm1(-trend / tau)  # The fitted offset absorbs the constant shift.
    design = np.column_stack((np.ones(len(t)), trend))
    if _large_float_matrix(x):
        result = try_cuda(gpu_detrend, x, design)
        if result is not None:
            return result
    coefficients = np.linalg.lstsq(design, x, rcond=None)[0]
    return x - design @ coefficients


@recording_operation
def state_slices(data, state, *, column="stimuli"):
    """Select all continuous runs of a state and retain their boundaries.

    Args:
        data: Recording with one row of time_info for each activity frame.
        state: Label to keep, such as "REM", "NREM" or "Awake".
        column: Name of the state label column in time_info.

    Returns:
        A recording in acquisition order, with aligned metadata and one segment
        per matching run. An absent label selects zero frames.
    """
    labels = metadata_columns(data, "time_info", column, "state_slices")
    mask = labels.eq(state).fillna(False).to_numpy(dtype=bool)
    return data.select_frames(mask)
