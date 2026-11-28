"""Pooled double-precision power spectra, batched along the independent node axis."""

import numpy as np
from scipy import fft

from ..utils.cuda import device_matrix, try_cuda


def _gpu_power(cp, x):
    device = device_matrix(cp, x)
    power = cp.zeros(len(x)//2, dtype=cp.float64)
    width = max(1, min(1024, 32_000_000 // len(x)))
    for j in range(0, x.shape[1], width):
        block = cp.array(device[:, j:j+width].T, dtype=cp.float64, order="C", copy=True)
        block -= block[:, :1].copy()
        block -= block.mean(axis=1, keepdims=True)
        f = cp.fft.rfft(block, axis=1)[:, 1:]
        power += (f.real**2 + f.imag**2).sum(axis=0)
    return power.get()


def pooled_power(x):
    if x.size >= 8_000_000 and x.dtype in (np.float32, np.float64):
        power = try_cuda(_gpu_power, x)
        if power is not None:
            return power
    power = np.zeros(len(x)//2)
    width = max(1, 4_000_000 // len(x))
    for j in range(0, x.shape[1], width):
        block = np.array(x[:, j:j+width].T, dtype=float, order="C", copy=True)
        block -= block[:, :1].copy()
        block -= block.mean(axis=1, keepdims=True)
        f = fft.rfft(block, axis=1, workers=min(16, len(block)))[:, 1:]
        power += (f.real**2 + f.imag**2).sum(axis=0)
    return power
