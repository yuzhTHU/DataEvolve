"""Multichannel Fourier surrogates and one-sided Monte Carlo rank tests."""

import numpy as np

from ._discovery import report_scope
from .utils import integer, series


def _random_phase(x, rng):
    spectrum = np.fft.rfft(x, axis=0)
    phase = rng.uniform(-np.pi, np.pi, len(spectrum))
    phase[0] = 0
    if len(x) % 2 == 0:
        phase[-1] = 0
    return np.fft.irfft(spectrum * np.exp(1j * phase[:, None]), n=len(x), axis=0)


def _match_ranks(sorted_values, reference):
    order = np.argsort(reference, axis=0, kind="stable")
    out = np.empty_like(sorted_values)
    np.put_along_axis(out, order, sorted_values, axis=0)
    return out


@report_scope(None)
def surrogate(data, *, method="ft", seed=0, max_iter=100):
    """One (time, variables) FT, AAFT or IAAFT surrogate with shared Fourier phases."""
    x = series(data)
    rng = np.random.default_rng(seed)
    if method == "ft":
        return _random_phase(x, rng)
    ordered = np.sort(x, axis=0)
    if method == "aaft":
        normal = _match_ranks(np.sort(rng.standard_normal(x.shape), axis=0), x)
        return _match_ranks(ordered, _random_phase(normal, rng))
    if method != "iaaft":
        raise ValueError("method must be 'ft', 'aaft' or 'iaaft'")
    target = np.fft.rfft(x, axis=0)
    current = x[rng.permutation(len(x))]
    for _ in range(integer(max_iter, "max_iter")):
        spectrum = np.fft.rfft(current, axis=0)
        # The best common rotation retains relative phase between channels.
        rotation = np.angle((spectrum * target.conj()).sum(axis=1))
        rotation[0] = 0
        projected = np.fft.irfft(target * np.exp(1j * rotation[:, None]), n=len(x), axis=0)
        updated = _match_ranks(ordered, projected)
        if np.array_equal(current, updated):
            break
        current = updated
    return current


def surrogate_test(data, statistic, *, alternative, n_surrogates=19, method="ft", seed=0, max_iter=100):
    """One-sided rank test. Returns observed value, null draws and a tie-inclusive p-value."""
    if alternative not in ("greater", "less"):
        raise ValueError("alternative must be 'greater' or 'less'")
    n = integer(n_surrogates, "n_surrogates")
    x = series(data)
    rng = np.random.default_rng(seed)
    observed = float(statistic(x))
    null = np.array([float(statistic(surrogate(x, method=method, seed=rng, max_iter=max_iter)))
                     for _ in range(n)])
    pvalue = np.nan
    if np.isfinite(observed) and np.isfinite(null).all():
        extreme = null >= observed if alternative == "greater" else null <= observed
        tied = np.isclose(null, observed, rtol=64 * np.finfo(float).eps, atol=0)
        pvalue = (1 + np.count_nonzero(extreme | tied)) / (n + 1)
    return {"observed": observed, "surrogates": null, "pvalue": pvalue}
