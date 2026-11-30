"""Finite-design R² certificates for arbitrary pairwise increment allowances."""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist


def _scan(z, radii, counts, *, select=False):
    """Check all distinct pairs, optionally proposing the strongest violated edges."""
    n = len(z)
    maximum = max_excess = 0.
    bad = 0
    selected = []
    for start in range(0, n, 128):
        stop = min(start + 128, n)
        rows = np.arange(start, stop)
        jump = cdist(z[rows], z)
        bound = radii[rows]
        ratios = np.divide(jump, bound, out=np.zeros_like(jump), where=bound > 0)
        ratios[(bound == 0) & (jump > 0)] = np.inf
        ratios[np.arange(len(rows)), rows] = 0.
        maximum = max(maximum, float(ratios.max()))
        # Count original sample pairs; repeated identical inputs share a fitted value.
        bad += int(counts[rows] @ ((ratios > 1 + 1e-10) @ counts))
        excess = jump - bound
        max_excess = max(max_excess, float(excess.max()))
        if not select:
            continue
        excess[np.arange(len(rows)), rows] = -np.inf
        k = min(4, n - 1)
        for metric in (excess, ratios):
            cols = np.argpartition(metric, -k, axis=1)[:, -k:]
            keep = np.take_along_axis(excess, cols, axis=1) > 0
            i, j = np.broadcast_arrays(rows[:, None], cols)
            selected.append((np.minimum(i, j)*n + np.maximum(i, j))[keep])
    edges = np.unique(np.concatenate(selected)) if selected else np.empty(0, dtype=int)
    return maximum, bad // 2, max_excess, edges


def _fit_along_ray(z, y, counts, ratio, within, total):
    """Choose the best centered multiple of z whose fitted jumps are all feasible."""
    z = z - np.average(z, axis=0, weights=counts)
    norm = np.einsum("i,ij,ij->", counts, z, z)
    if not norm or np.isinf(ratio):
        return 0.
    factor = max(0., np.einsum("i,ij,ij->", counts, z, y) / norm)
    if ratio:
        factor = min(factor, (1 - 1e-12)/ratio)
    err = y - factor*z
    return float(1 - (within + np.einsum("i,ij,ij->", counts, err, err))/total)


def _envelope(z, radii):
    """Scalar envelope midpoints provide a vector proposal. Verify every pair afterward."""
    n, m = z.shape
    corrected = np.empty_like(z)
    for start in range(0, n, 128):
        rows = slice(start, min(start+128, n))
        budget = radii[rows] / np.sqrt(m)
        for j in range(m):
            upper = (z[:, j] + budget).min(axis=1)
            lower = (z[:, j] - budget).max(axis=1)
            corrected[rows, j] = (lower + upper)/2
    return corrected


def _radii(x, modulus, scale):
    radii = np.empty((len(x), len(x)), dtype=float)
    for start in range(0, len(x), 128):
        rows = slice(start, min(start + 128, len(x)))
        distances = cdist(x[rows], x)
        radii[rows] = np.asarray(modulus(distances)) / scale
        radii[rows][distances == 0] = 0.
    if np.isnan(radii).any() or (radii < 0).any():
        raise ValueError("The modulus must return nonnegative allowances")
    return radii


def _witness_report(z, radii, counts, pairs, finite_pairs, scale):
    ratio, bad, max_excess, _ = _scan(z, radii, counts)
    return dict(witness_max_ratio=float(ratio) if np.isfinite(ratio) else None,
                witness_violations=bad, witness_violation_fraction=bad/pairs,
                witness_fraction_of_finite_violated=(bad/finite_pairs if finite_pairs else None),
                witness_max_excess_raw=float(max_excess*scale), witness_feasible=bool(bad == 0))


def audit_witness(x, prediction, modulus):
    """Post-fit all-pair membership check, independent of response labels and optimizer."""
    x = np.asarray(x, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    if prediction.ndim == 1:
        prediction = prediction[:, None]
    if (x.ndim != 2 or prediction.ndim != 2 or len(x) != len(prediction) or len(x) < 2
            or not np.isfinite(x).all() or not np.isfinite(prediction).all()):
        raise ValueError("Expected aligned, finite states and predicted responses")
    n = len(x)
    radii = _radii(x, modulus, 1.)
    pairs = n*(n-1)//2
    finite_pairs = (int(np.isfinite(radii).sum()) - n)//2
    diagnostics = _witness_report(prediction, radii, np.ones(n, dtype=int), pairs, finite_pairs, 1.)
    return dict(pair_count=pairs, finite_constraint_pairs=finite_pairs, **diagnostics)


def epsilon_ceiling(x, y, modulus, *, witness=None, max_rounds=5, iterations=300):
    """Bracket the sample pairwise oracle under ||z_i-z_j|| <= modulus(||x_i-x_j||).

    The callable accepts an array of distances, in raw input units, and returns
    nonnegative allowances in raw response units. Infinite allowances omit those
    pairs. The dual provides an upper bound for every function obeying the
    allowances. Primal scores certify assignments on this finite design.
    A vector-valued global extension for a general modulus is not assumed.
    The optional witness is scored independently and checked against every pair.
    """
    x, target = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    if target.ndim == 1:
        target = target[:, None]
    if (x.ndim != 2 or target.ndim != 2 or len(x) != len(target) or len(x) < 2
            or not np.isfinite(x).all() or not np.isfinite(target).all()):
        raise ValueError("Expected aligned finite design and response arrays")
    if max_rounds < 1 or iterations < 1:
        raise ValueError("Solver iteration counts must be positive")
    sample_count = len(x)
    centered = target - target.mean(axis=0)
    scale = np.linalg.norm(centered) / np.sqrt(sample_count)
    if scale == 0 or not np.isfinite(scale):
        raise ValueError("The response must have positive total variance")
    observed = centered / scale
    unique, first, group, counts = np.unique(x, axis=0, return_index=True, return_inverse=True,
                                              return_counts=True)
    n = len(unique)
    means = np.zeros((n, target.shape[1]))
    np.add.at(means, group, observed)
    means /= counts[:, None]
    within = np.sum((observed-means[group])**2)
    total = np.sum(observed**2)
    duplicate_upper = 1 - within/total
    radii = _radii(unique, modulus, scale)
    pairs = sample_count * (sample_count - 1) // 2
    finite_pairs = (int(counts @ (np.isfinite(radii) @ counts)) - sample_count) // 2
    result = dict(points=sample_count, distinct_states=n, pair_count=pairs,
                  finite_constraint_pairs=finite_pairs)
    lower = 0.
    if witness is not None:
        prediction = np.asarray(witness, dtype=float).reshape(target.shape)
        if not np.isfinite(prediction).all() or not np.array_equal(prediction[first][group], prediction):
            raise ValueError("The witness must be a finite single-valued function of the design")
        z = (prediction[first]-target.mean(axis=0))/scale
        diagnostics = _witness_report(z, radii, counts, pairs, finite_pairs, scale)
        result.update(witness_r2=float(1-np.sum((target-prediction)**2)/(total*scale**2)), **diagnostics)
        ratio = diagnostics["witness_max_ratio"]
        if ratio is None:
            ratio = np.inf
        lower = max(lower, _fit_along_ray(z, means, counts, ratio, within, total))
    if n == 1:
        return dict(**result, lower=0., upper=0., solver_gap=0., rounds=0, active_edges=0)

    ratio, _, _, edges = _scan(means, radii, counts, select=True)
    lower = max(lower, _fit_along_ray(means, means, counts, ratio, within, total))
    upper = duplicate_upper
    if not len(edges):
        return dict(**result, lower=float(upper), upper=float(upper), solver_gap=0.,
                    rounds=0, active_edges=0)

    multipliers = np.zeros((len(edges), target.shape[1]))
    for round_no in range(1, max_rounds+1):
        left, right = np.divmod(edges, n)
        indices = np.column_stack((left, right)).ravel()
        diff = csr_matrix((np.tile([1., -1.], len(edges)), indices, 2*np.arange(len(edges)+1)),
                          shape=(len(edges), n))
        transpose = diff.T.tocsr()
        jumps = diff @ means
        allowance = radii[left, right]
        step = 1/(2*np.max(np.bincount(indices, minlength=n)/counts))
        momentum = multipliers
        factor = 1.
        for i in range(iterations):
            residual = (transpose @ momentum)/counts[:, None]
            tentative = momentum + step*(jumps - diff @ residual)
            norm = np.sqrt(np.einsum("ij,ij->i", tentative, tentative))
            updated = np.maximum(0., 1 - step*allowance/np.maximum(norm, 1e-300))[:, None] * tentative
            next_factor = (1+np.sqrt(1+4*factor**2))/2
            momentum = updated + ((factor-1)/next_factor)*(updated-multipliers)
            multipliers, factor = updated, next_factor
            if (i + 1) % 50 == 0 or i + 1 == iterations:
                residual = transpose @ multipliers
                # A feasible dual vector gives a lower bound on SSE, even before convergence.
                dual = (within + 2*np.sum(multipliers*jumps) - np.sum(residual**2/counts[:, None])
                        - 2*allowance @ np.linalg.norm(multipliers, axis=1))
                upper = min(upper, 1-dual/total)
        z = means - (transpose @ multipliers)/counts[:, None]
        ratio, _, _, add = _scan(z, radii, counts, select=True)
        lower = max(lower, _fit_along_ray(z, means, counts, ratio, within, total))
        used_edges = len(edges)
        if upper-lower <= 5e-4 or round_no == max_rounds:
            break
        new = np.union1d(edges, add)
        if len(new) > len(edges):
            values = np.zeros((len(new), target.shape[1]))
            values[np.searchsorted(new, edges)] = multipliers
            edges, multipliers = new, values

    if upper-lower > 5e-4:
        prop = _envelope(z, radii)
        ratio, _, _, _ = _scan(prop, radii, counts)
        lower = max(lower, _fit_along_ray(prop, means, counts, ratio, within, total))
    lower = max(0., lower - 1e-9)
    upper = min(1., upper + 1e-9)
    if lower > upper:
        raise ArithmeticError("Finite-design primal and dual bounds crossed")
    return dict(**result, lower=float(lower), upper=float(upper), solver_gap=float(upper-lower),
                rounds=round_no, active_edges=used_edges)
