"""Finite-lag increments, conditional moments and held-out innovation diagnostics."""

import numpy as np

from .utils import integer, lagged, library_neighbors, positive, series


def structure_function(data, lags):
    """Mean squared Euclidean displacement for each requested frame lag."""
    x = series(data)
    values = []
    for lag in np.atleast_1d(lags):
        integer(lag, "lag")
        if lag >= len(x):
            raise ValueError("lag must be shorter than the segment")
        values.append(np.mean(np.sum((x[lag:] - x[:-lag]) ** 2, axis=1)))
    return np.asarray(values)


def quadratic_variation(data, *, lag=1):
    """Sum of outer products of non-overlapping increments starting at frame zero."""
    now, future = lagged(data, lag)
    increments = future[::lag] - now[::lag]
    return increments.T @ increments


def conditional_moments(train, points, *, lag=1, dt=1.0, neighbors=32):
    """Local drift, covariance rate and raw fourth coefficient at each query point.

    With h = lag*dt, the estimates are E[dx]/h, Cov(dx)/h and E[dx**4]/(24h).
    The last quantity is componentwise. Points have shape (queries, variables).
    """
    now, future = lagged(train, lag)
    h = lag * positive(dt, "dt")
    points = np.asarray(points)
    if points.ndim == 1 and now.shape[1] > 1:
        points = points[None, :]
    idx = library_neighbors(now, series(points), neighbors)
    increments = future[idx] - now[idx]
    mean = increments.mean(axis=1)
    centered = increments - mean[:, None]
    cov = np.einsum("qki,qkj->qij", centered, centered) / neighbors
    return {"drift": mean / h, "covariance_rate": cov / h,
            "fourth": (increments ** 4).mean(axis=1) / (24 * h)}


def innovation_residuals(train, test, *, lag=1, neighbors=32):
    """Whiten disjoint test increments with local training means and covariances.

    Rows with singular estimated covariance are NaN and keep their time positions.
    """
    now, future = lagged(test, lag)
    now, future = now[::lag], future[::lag]
    moments = conditional_moments(train, now, lag=lag, neighbors=neighbors)
    centered = future - now - moments["drift"] * lag
    eigenvalues, basis = np.linalg.eigh(moments["covariance_rate"] * lag)
    ok = eigenvalues[:, 0] > np.finfo(float).eps * now.shape[1] * eigenvalues[:, -1]
    residuals = np.full_like(now, np.nan)
    axes = basis[ok]
    projected = (axes.transpose(0, 2, 1) @ centered[ok, :, None])[:, :, 0]
    residuals[ok] = (axes @ (projected / np.sqrt(eigenvalues[ok]))[:, :, None])[:, :, 0]
    return residuals


def residual_correlations(residuals, *, lag=1):
    """Per-variable lag correlations for innovations and their squares; keep gaps in place."""
    r = np.asarray(residuals, dtype=float)
    if r.ndim == 1:
        r = r[:, None]
    lag = integer(lag, "lag")
    if r.ndim != 2 or lag >= len(r):
        raise ValueError("expected a residual matrix longer than lag")
    results = {}
    for name, values in (("linear", r), ("squared", r ** 2)):
        coef = np.full(r.shape[1], np.nan)
        for j, column in enumerate(values.T):
            a, b = column[:-lag], column[lag:]
            ok = np.isfinite(a) & np.isfinite(b)
            if ok.sum() >= 2 and np.ptp(a[ok]) > 0 and np.ptp(b[ok]) > 0:
                coef[j] = np.corrcoef(a[ok], b[ok])[0, 1]
        results[name] = coef
    return results
