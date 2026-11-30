"""A finite-design ceiling for formulas whose variation respects two nested resolutions."""
from fractions import Fraction
from math import inf, nextafter, sqrt

import numpy as np


def _group_ss(sums, counts):
    return sum(Fraction(s*s, int(n)) for s, n in zip(sums, counts, strict=True))


def _energies(values, coarse, fine, counts_c, counts_f):
    """Return exact total, octave and within-leaf sums of squares in common units."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 1:
        values = values[:, None]
    if (values.ndim != 2 or len(values) != len(fine) or not values.shape[1]
            or not np.isfinite(values).all()):
        raise ValueError("Expected aligned finite scalar or vector responses")
    total, octave, within = Fraction(0), Fraction(0), Fraction(0)
    for col in values.T:
        ratios = [float(x).as_integer_ratio() for x in col]
        den = max(d for _, d in ratios)
        ints = [n * (den // d) for n, d in ratios]
        fine_sums = [0] * len(counts_f)
        coarse_sums = [0] * len(counts_c)
        for v, c, f in zip(ints, coarse, fine, strict=True):
            fine_sums[f] += v
            coarse_sums[c] += v
        raw_ss = sum(v*v for v in ints)
        fine_ss = _group_ss(fine_sums, counts_f)
        coarse_ss = _group_ss(coarse_sums, counts_c)
        total += (raw_ss - Fraction(sum(ints)**2, len(ints))) / den**2
        octave += (fine_ss - coarse_ss) / den**2
        within += (raw_ss - fine_ss) / den**2
    return total, octave, within


def resolution_formula_bound(y, coarse_ids, fine_ids, *, prediction=None):
    """Bound same-row R² when prediction within-cell energy ≤ last refinement's energy.

    The two partitions are supplied in increasing resolution. Optionally audit a
    formula's actual predictions on precisely these rows. No labels from another
    time segment enter. The ceiling is rounded upward for binary64 input data.
    """
    coarse, fine = np.asarray(coarse_ids), np.asarray(fine_ids)
    if coarse.ndim != 1 or coarse.shape != fine.shape or len(coarse) < 2:
        raise ValueError("Expected two aligned label vectors")
    _, coarse, counts_c = np.unique(coarse, return_inverse=True, return_counts=True)
    _, fine, counts_f = np.unique(fine, return_inverse=True, return_counts=True)
    parent = np.empty(len(counts_f), dtype=int)
    parent[fine] = coarse
    if not np.array_equal(parent[fine], coarse):
        raise ValueError("Fine partition must refine coarse partition")
    total, octave, within = _energies(y, coarse, fine, counts_c, counts_f)
    if total == 0:
        raise ValueError("R² requires positive pooled target variance")
    a, b = octave/total, within/total
    if len(counts_c) == len(counts_f):
        base, radicand = 1-b, Fraction(0)
    elif b <= a:
        base, radicand = Fraction(1), Fraction(0)
    else:
        base, radicand = 1-(a+b)/2, a*b
    upper = min(1., float(base) + sqrt(float(radicand)))
    # Compare with base + sqrt(radicand) using only rational arithmetic.
    delta = Fraction(upper) - base
    while delta < 0 or delta**2 < radicand:
        upper = nextafter(upper, inf)
        delta = Fraction(upper) - base
    result = {"upper": upper, "octave_fraction": float(a), "within_fraction": float(b)}
    if prediction is not None:
        p = np.asarray(prediction)
        target = np.asarray(y)
        if p.ndim == 1:
            p = p[:, None]
        if target.ndim == 1:
            target = target[:, None]
        if p.shape != target.shape:
            raise ValueError("Prediction must match the response dimensions")
        _, p_octave, p_within = _energies(p, coarse, fine, counts_c, counts_f)
        result["formula_eligible"] = p_within <= p_octave
    return result
