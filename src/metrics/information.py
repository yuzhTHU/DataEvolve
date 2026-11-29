"""Grid, frequency and transition statistics for a single continuous segment."""

import numpy as np
from scipy.sparse import csr_matrix, diags

from ._discovery import report_scope
from ._spectrum import pooled_power
from .utils import finite_matrix, integer, positive, series, symbols


def _entropy(counts):
    p = counts / counts.sum()
    return float(-np.sum(p * np.log2(p)))


def state_entropy(data, *, bins=8) -> float:
    """Shannon entropy (bits) of the occupied joint grid cells."""
    ids = symbols(series(data), bins)
    return _entropy(np.bincount(ids))


def conditional_entropy(data, *, bins=8, history=1, delay=1, dt=1.0) -> float:
    """Empirical H(next symbol | history) in bits per unit time, on matched words."""
    ids = symbols(series(data), bins)
    history = integer(history, "history")
    delay = integer(delay, "delay")
    dt = positive(dt, "dt")
    if history * delay >= len(ids):
        raise ValueError("history is longer than the available segment")
    words = np.lib.stride_tricks.sliding_window_view(ids, history * delay + 1)[:, ::delay]
    counts = np.unique(words, axis=0, return_counts=True)[1]
    contexts = np.unique(words[:, :-1], axis=0, return_counts=True)[1]
    return max(0.0, _entropy(counts) - _entropy(contexts)) / (delay * dt)


@report_scope("full")
def spectral_entropy(data):
    """Normalized entropy of pooled one-sided non-DC power (0..1). Constants score zero."""
    x = finite_matrix(data)
    power = pooled_power(x)
    if len(power) <= 1 or not power.any():
        return 0.0
    if len(x) % 2 == 0:
        power[-1] *= 0.5  # The Nyquist bin has no negative-frequency partner.
    return float(_entropy(power[power > 0]) / np.log2(len(power)))


spectral_entropy.accepts_native_matrix = True


def _transition(a, b, n):
    counts = csr_matrix((np.ones(len(a)), (a, b)), shape=(n, n))
    totals = np.bincount(a, minlength=n)
    return diags(1 / np.maximum(totals, 1)) @ counts


def markov_error(data, *, bins=8, lag=1) -> float:
    """Weighted total variation between observed two-step and composed one-step transitions."""
    ids = symbols(series(data), bins)
    lag = integer(lag, "lag")
    if 2 * lag >= len(ids):
        raise ValueError("two lags must fit in the segment")
    a, b, c = ids[:-2*lag], ids[lag:-lag], ids[2*lag:]
    n = int(ids.max()) + 1
    direct = _transition(a, c, n)
    composed = _transition(a, b, n) @ _transition(b, c, n)
    row_error = np.asarray(abs(direct - composed).sum(axis=1)).ravel() / 2
    return float(np.average(row_error, weights=np.bincount(a, minlength=n)))
