"""Parallel CUDA kernels for long temporal transforms."""

import numpy as np

from ..utils.cuda import device_matrix
from ._clustering import standardized_traces
from ._timeout import allocate_output


def zscore(cp, x):
    traces = standardized_traces(cp, x)
    result = allocate_output(x.shape, x.dtype)
    rows = max(1, 16_000_000 // x.shape[1])
    for first in range(0, len(x), rows):
        block = cp.ascontiguousarray(traces[:, first:first + rows].T)
        block.get(out=result[first:first + len(block)])
    return result


def detrend(cp, x, design):
    # Use the same numerical rank cutoff as np.linalg.lstsq(rcond=None).
    basis, singular, directions = np.linalg.svd(design, full_matrices=False)
    rank = np.count_nonzero(singular > max(design.shape) * np.finfo(float).eps * singular[0])
    solve = (directions[:rank].T / singular[:rank]) @ basis[:, :rank].T
    solve = cp.asarray(solve)
    design = cp.asarray(design)
    source = device_matrix(cp, x)
    result = allocate_output(x.shape, np.float64, order="F")
    block = max(1, 8_000_000 // len(x))
    for first in range(0, x.shape[1], block):
        tail = result[:, first:first + block]
        values = cp.asfortranarray(source[:, first:first + block], dtype=cp.float64)
        values -= design @ (solve @ values)
        values.get(out=tail)
    return result


def interpolate(cp, x, time, target):
    values = cp.ascontiguousarray(device_matrix(cp, x))
    if not bool(cp.isfinite(values).all()):
        return None
    # Match NumPy's slope calculation and copy values at exact sample times.
    left = np.searchsorted(time, target, side="right") - 1
    right = np.minimum(left + 1, len(time) - 1)
    delta = target - time[left]
    interval = time[right] - time[left]
    kernel = cp.ElementwiseKernel(
        "raw T x, raw int64 left, raw int64 right, raw float64 delta, raw float64 interval, int32 width",
        "float64 value",
        """
        int row = i / width, col = i % width;
        double first = x[left[row] * width + col];
        value = first;
        if (delta[row] != 0) {
            double second = x[right[row] * width + col];
            value += (second - first) / interval[row] * delta[row];
        }
        """,
        "dataevolve_linear_interpolation",
        options=("--fmad=false",),
    )
    width = x.shape[1]
    result = allocate_output((len(target), width), np.float64)
    rows = max(1, 16_000_000 // width)
    for start in range(0, len(target), rows):
        chunk = result[start:start + rows]
        window = slice(start, start + len(chunk))
        indices = [cp.asarray(a[window]) for a in (left, right, delta, interval)]
        block = kernel(values, *indices, np.int32(width), size=chunk.size)
        block.reshape(chunk.shape).get(out=chunk)
    return result


def causal_filter(cp, x, gain, pole, steady, stages):
    # Assign one thread to each node. Independent blocks of frames are copied
    # to the host while each stage's filter state stays on the device.
    kernel = cp.RawKernel(r"""
    template<class T>
    __device__ void filter_nodes(const T* input, double* output, double* states,
                                 int begin, int length, int nodes, int stages,
                                 double gain, double a, double b, double dc_r, double dc_i) {
        int node = blockIdx.x * blockDim.x + threadIdx.x;
        if (node >= nodes) return;
        double first = input[node];
        for (int row = 0; row < length; ++row) {
            long long src = (long long)(begin + row) * nodes + node;
            double real = (double) input[src] - first, imag = 0;
            for (int stage = 0; stage < stages; ++stage) {
                long long pos = (long long)(2 * stage) * nodes + node;
                double old_real = states[pos], old_imag = states[pos + nodes];
                real = gain * real + old_real;
                imag = gain * imag + old_imag;
                states[pos] = a * real - b * imag;
                states[pos + nodes] = a * imag + b * real;
            }
            long long dst = (long long)row * 2 * nodes + node;
            output[dst] = real + dc_r * first;
            output[dst + nodes] = imag + dc_i * first;
        }
    }

    extern "C" __global__ void run_filter(
        const INPUT_TYPE* input, double* output, double* states, int begin,
        int length, int nodes, int stages, double gain, double a, double b,
        double dc_r, double dc_i
    ) {
        filter_nodes(input, output, states, begin, length, nodes, stages, gain, a, b, dc_r, dc_i);
    }
    """, "run_filter", options=("-DINPUT_TYPE=" + ("float" if x.dtype == np.float32 else "double"),))
    source = cp.ascontiguousarray(device_matrix(cp, x))
    nodes = x.shape[1]
    states = cp.zeros((stages, 2, nodes), dtype=cp.float64)
    result = allocate_output((len(x), 2 * nodes), np.float64)
    block = min(len(x), max(1, 16_000_000 // (2 * nodes)))
    buffer = cp.empty((block, 2 * nodes), dtype=cp.float64)
    for first in range(0, len(x), block):
        rows = result[first:first + block]
        kernel(((nodes + 127) // 128,), (128,),
               (source, buffer, states, np.int32(first), np.int32(len(rows)), np.int32(nodes),
                np.int32(stages), gain, pole.real, pole.imag, steady.real, steady.imag))
        buffer[:len(rows)].get(out=rows)
    return result
