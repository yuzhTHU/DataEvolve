"""Exact finite-design upper bounds for two-input +,-,* expression trees."""
from math import comb, isfinite
from operator import index

import numpy as np
from flint import fmpq, fmpz_mat


def _dyadic_columns(a):
    """Translate each coordinate and scale all columns by one common power of two."""
    ratios = [[float(v).as_integer_ratio() for v in column] for column in a.T]
    scale = max(den for col in ratios for _, den in col)
    columns = []
    for column in ratios:
        vals = [num * (scale // den) for num, den in column]
        columns.append(np.array([v - vals[0] for v in vals], dtype=object))
    return columns, scale


def _powers(column, degree):
    powers = [np.ones(len(column), dtype=object)]
    for _ in range(degree):
        powers.append(powers[-1] * column)
    return powers


def _ceil_float(value):
    """An IEEE float at or above the exact rational value."""
    candidate = float(value)
    if not isfinite(candidate):
        raise ArithmeticError("Nonfinite score")
    if fmpq(*candidate.as_integer_ratio()) < value:
        return float(np.nextafter(candidate, np.inf))
    return candidate


def _staircases(boxes, max_row):
    """Integer partitions indexing translation-invariant bivariate monomial sets."""
    if boxes == 0:
        yield ()
    for row in range(1, min(boxes, max_row)+1):
        for tail in _staircases(boxes-row, row):
            yield (row, *tail)


def grammar_ceiling(x, y, *, maxsize=15, degree_ablation=False, constructive_lower=False):
    """Bound each scalar output tree separately, pooling raw SSE across coordinates.

    Inputs are the supplied binary64 data. Leaves may be constants or either
    variable; every node costs one, with only binary +,-,* operations. Independent
    affine input/output rescaling is allowed. No bound for other grammars is implied.
    """
    maxsize = index(maxsize)
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if y.ndim == 1:
        y = y[:, None]
    if (x.ndim != 2 or x.shape[1] != 2 or y.ndim != 2 or len(x) != len(y)
            or not len(x) or not y.shape[1] or maxsize < 1
            or not np.isfinite(x).all() or not np.isfinite(y).all()):
        raise ValueError("Expected finite aligned two-input data and a positive node budget")
    m = (maxsize + 1) // 2
    xs, sx = _dyadic_columns(x)
    ys, sy = _dyadic_columns(y)
    px, py = (_powers(z, 2*m) for z in xs)
    gram = {(i,j): int(px[i] @ py[j]) for i in range(2*m+1) for j in range(2*m+1-i)}
    terms = [(i,j) for i in range(m+1) for j in range(m+1-i)]
    rhs = {}
    for i,j in terms:
        feature = px[i] * py[j]
        rhs[i,j] = [int(feature @ v) for v in ys]
    yy = [int(v @ v) for v in ys]
    total = sum(z - fmpq(int(v.sum())**2, len(x)) for z,v in zip(yy,ys))
    if total == 0:
        raise ValueError("R² requires positive total output variance")

    def projection(basis):
        G = fmpz_mat([[gram[i+k,j+l] for k,l in basis] for i,j in basis])
        B = fmpz_mat([rhs[t] for t in basis])
        try:
            coef = G.solve(B)
        except ZeroDivisionError:
            # Drop exactly dependent columns only. A Gram matrix and its design
            # have the same kernel, so their pivot columns span the same features.
            reduced, _, rank = G.rref()
            pivots = [next(j for j in range(len(basis)) if reduced[r,j]) for r in range(rank)]
            return projection([basis[j] for j in pivots])
        error = [z - sum(B[i,k]*coef[i,k] for i in range(len(basis))) for k,z in enumerate(yy)]
        return error, basis, coef

    errors = [projection([(i,j) for i in range(a+1) for j in range(m-a+1)])[0] for a in range(m+1)]
    splits = [min(range(m+1), key=lambda a: errors[a][k]) for k in range(len(ys))]
    upper = 1 - sum(errors[a][k] for k,a in enumerate(splits)) / total
    out = dict(upper=_ceil_float(upper), best_x_leaf_allocations=splits, leaf_budget=m)
    if constructive_lower:
        # A row polynomial in x is written in Horner form; combine the rows in
        # Horner form in y. k coefficients and k-1 variable leaves suffice.
        boxes = (m+1)//2
        shapes = list(_staircases(boxes, boxes))
        witness = [projection([(i,j) for j,row in enumerate(shape) for i in range(row)])
                   for shape in shapes]
        best = [min(range(len(shapes)), key=lambda t: witness[t][0][k]) for k in range(len(ys))]
        lower = 1 - sum(witness[t][0][k] for k,t in enumerate(best))/total
        assert lower <= upper
        # Expand the translated integer features back into the caller's two
        # coordinates. Downward-closed row shapes preserve the Horner budget.
        x0, x1 = [fmpq(*float(v).as_integer_ratio()) for v in x[0]]
        coefficients = []
        for k, t in enumerate(best):
            terms_out = {(0, 0): fmpq(*float(y[0,k]).as_integer_ratio())}
            _, basis, coef = witness[t]
            for n,(i,j) in enumerate(basis):
                beta = coef[n,k] * fmpq(sx**(i+j), sy)
                for u in range(i+1):
                    for v in range(j+1):
                        z = beta * comb(i,u) * comb(j,v) * (-x0)**(i-u) * (-x1)**(j-v)
                        terms_out[u,v] = terms_out.get((u,v), 0) + z
            coefficients.append([dict(powers=[u,v], rational=str(z)) for (u,v),z in
                                 sorted(terms_out.items()) if z])
        out["witness_coefficients"] = coefficients
        out.update(constructive_lower=-_ceil_float(-lower),
                   witness_row_lengths=[shapes[t] for t in best])
    if degree_ablation:
        relaxed = 1 - sum(projection(terms)[0])/total
        assert upper <= relaxed <= 1
        out["degree_only_upper"] = _ceil_float(relaxed)
    return out
