"""Check a PySR fit's Euclidean slopes in the original state and increment units."""

from itertools import product

import numpy as np
from scipy.spatial.distance import cdist

from .search import predict_selected


def _products(a, b, c, d):
    """Enclose products of one value in [a, b] and one in [c, d]."""
    vertices = np.broadcast_arrays(a * c, a * d, b * c, b * d)
    return (np.nextafter(np.minimum.reduce(vertices), -np.inf),
            np.nextafter(np.maximum.reduce(vertices), np.inf))


def _box_slope(selected, x, subdivisions=8):
    """On each input rectangle enclose every Jacobian entry, then bound its norm."""
    xscale = np.asarray(selected["input_scale"])
    yscale = np.asarray(selected["output_scale"])
    standardized = (x - selected["input_center"]) / xscale
    bounds = np.linspace(np.nextafter(standardized.min(axis=0), -np.inf),
                         np.nextafter(standardized.max(axis=0), np.inf), subdivisions + 1)
    u, v = np.meshgrid(np.arange(subdivisions), np.arange(subdivisions), indexing="ij")
    boxes = [(bounds[u, 0], bounds[u + 1, 0]), (bounds[v, 1], bounds[v + 1, 1])]
    lo = np.zeros((*u.shape, 2, 2))
    hi = np.zeros_like(lo)
    affine = True
    for output, component in enumerate(selected["components"]):
        for term in component["terms"]:
            powers = term["powers"]
            if sum(powers) > 1:
                affine = False
            for axis, order in enumerate(powers):
                if not order:
                    continue
                factor = term["coefficient"] * order
                c, d = _products(np.nextafter(factor, -np.inf), np.nextafter(factor, np.inf),
                                 yscale[output], yscale[output])
                c, d = np.nextafter(c / xscale[axis], -np.inf), np.nextafter(d / xscale[axis], np.inf)
                for dim in range(2):
                    for _ in range(powers[dim] - int(dim == axis)):
                        c, d = _products(c, d, *boxes[dim])
                lo[:, :, output, axis] = np.nextafter(lo[:, :, output, axis] + c, -np.inf)
                hi[:, :, output, axis] = np.nextafter(hi[:, :, output, axis] + d, np.inf)
    # Spectral norm is convex, so the largest norm over an interval matrix
    # is attained at one of its 16 vertices (entry extrema need not co-occur).
    maximum = 0.
    for vertex in product([False, True], repeat=4):
        matrices = np.where(np.reshape(vertex, (2, 2)), hi, lo)
        maximum = max(maximum, float(np.linalg.norm(matrices, ord=2, axis=(-2, -1)).max()))
    outward = maximum * (1 + 32 * np.finfo(float).eps)
    return outward, affine


def formula_slopes(selected, x):
    """Maximum observed secant slope, and a derivative upper bound on the bounding box."""
    x = np.asarray(x, dtype=float)
    predicted = predict_selected(selected, x)
    if len(x) < 2 or not np.isfinite(predicted).all():
        raise ValueError("Slope comparison requires at least two states with finite predictions.")
    maximum = 0.
    pair = None
    for start in range(0, len(x) - 1, 128):
        stop = min(start + 128, len(x) - 1)
        distances = cdist(x[start:stop], x[start + 1:])
        jumps = cdist(predicted[start:stop], predicted[start + 1:])
        # Within a row, skip earlier states, self pairs, and exact replicates.
        jumps = np.divide(jumps, distances, out=np.zeros_like(jumps), where=distances > 0)
        jumps[np.tril_indices(stop - start, k=-1)] = 0.
        i, j = np.unravel_index(jumps.argmax(), jumps.shape)
        if jumps[i, j] > maximum:
            maximum = float(jumps[i, j])
            pair = [int(start + i), int(start + 1 + j)]
    box_upper, affine = _box_slope(selected, x)
    if maximum > box_upper + 1e-8 * max(1., box_upper):
        raise ArithmeticError("An observed secant exceeded the bounding-box Jacobian enclosure.")
    return dict(max_pair_slope=maximum, max_pair_indices=pair, pair_count=len(x) * (len(x) - 1) // 2,
                box_jacobian_upper=box_upper, affine_global_slope=box_upper if affine else None)
