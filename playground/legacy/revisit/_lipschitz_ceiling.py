"""Sparse finite-design R² upper bounds for Euclidean Lipschitz predictors.

Let B map node values to oriented edge differences, and r = y - f(x). For
arbitrary vector currents p on the selected edges, the Lipschitz constraint
gives <B r, p> >= <B y, p> - L * sum_e distance_e * norm(p_e). Expanding
norm(r - B.T @ p)^2 >= 0 therefore gives a lower bound on SSE. The optimizer
selects p along the observed jump on each edge; the final checker uses the
full vector inequality on those actual floating-point currents. On an IEEE
binary64 platform its sums, norms and ratio are enclosed outwards.

An empirical bound for the supplied sample and fixed L has no stochastic
independence requirement. A separate assumption or check is needed to place
a formula in the class, or to transfer the guarantee to another sample.
"""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree


def _rows(values):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2 or not values.shape[1] or not np.isfinite(values).all():
        raise ValueError("Expected a finite matrix with one row per observation")
    return values


def _budget(value, name, minimum):
    if not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _up(values):
    return np.nextafter(values, np.inf)


def _down(values):
    return np.nextafter(values, -np.inf)


def _sum_out(values, rounding):
    """Pairwise sum with directed enclosure at every addition."""
    values = np.asarray(values)
    while len(values) > 1:
        pairs = len(values) // 2
        combined = rounding(values[:2*pairs:2] + values[1:2*pairs:2])
        values = np.concatenate((combined, values[2*pairs:]))
    return float(values[0]) if len(values) else 0.


def _row_sum_out(values, rounding):
    total = values[:, 0]
    for j in range(1, values.shape[1]):
        total = rounding(total + values[:, j])
    return total


def _norm_upper(values):
    return _up(np.sqrt(_row_sum_out(_up(values*values), _up)))


def _divergence_norm_squared_upper(nodes, currents):
    """Enclose each node's signed sum by pairwise reduction within that node."""
    order = np.argsort(nodes, kind="stable")
    nodes = nodes[order]
    low = high = currents[order]
    while len(nodes) > 1:
        starts = np.r_[0, np.flatnonzero(nodes[:-1] != nodes[1:]) + 1]
        if len(starts) == len(nodes):
            break
        lengths = np.diff(np.r_[starts, len(nodes)])
        local_index = np.arange(len(nodes)) - np.repeat(starts, lengths)
        even = np.flatnonzero(local_index % 2 == 0)
        right = np.flatnonzero(local_index % 2)
        paired = np.searchsorted(even, right - 1)
        new_low, new_high = low[even].copy(), high[even].copy()
        new_low[paired] = _down(low[right-1] + low[right])
        new_high[paired] = _up(high[right-1] + high[right])
        nodes, low, high = nodes[even], new_low, new_high
    magnitude = np.maximum(abs(low), abs(high))
    return _sum_out(_up(magnitude*magnitude).ravel(), _up)


class LipschitzDesign:
    """Reusable candidate graph. L is expressed in the units of the supplied arrays.

    Unlike a support threshold, neighbors is only a computational budget. The
    guarantee holds on all supplied rows even if many pairs are never examined.
    """
    def __init__(self, x, y, *, neighbors=16):
        x, y = _rows(x), _rows(y)
        if len(x) != len(y) or len(x) < 2 or not np.any(y != y[0]):
            raise ValueError("Need aligned rows, at least two observations, and positive target variance")
        neighbors = _budget(neighbors, "neighbors", 1)
        self.x, self.y = x.copy(), y.copy()
        self.n, self.dimension = y.shape
        # The sum of squared differences to ANY center bounds centered SST from above.
        center = y[0] + (y-y[0]).mean(axis=0)
        deviation = _up(np.abs(y-center))
        self.sst_upper = _sum_out(_up(deviation*deviation).ravel(), _up)
        if not np.isfinite(self.sst_upper) or self.sst_upper <= 0:
            raise ValueError("Rescale y to a numerically representable variance")

        k = min(neighbors + 1, self.n)
        near = cKDTree(x).query(x, k=k)[1]
        rows = np.arange(self.n)[:, None]
        codes = np.unique(np.minimum(rows, near)*self.n + np.maximum(rows, near))
        left, right = np.divmod(codes, self.n)
        distinct = left != right
        left, right = left[distinct], right[distinct]
        delta = y[left] - y[right]
        jump = np.linalg.norm(delta, axis=1)
        self.left, self.right = left, right
        self.unit = np.divide(delta, jump[:, None], out=np.zeros_like(delta), where=jump[:, None] > 0)
        self.jump = jump
        self.distance = np.linalg.norm(x[left]-x[right], axis=1)
        if not (np.isfinite(jump).all() and np.isfinite(self.distance).all()):
            raise ValueError("Rescale x and y to avoid overflow")
        # Projection A returns the scalar jump along each observed output difference.
        coords = np.arange(self.dimension)
        columns = np.column_stack((left[:, None]*self.dimension + coords,
                                   right[:, None]*self.dimension + coords))
        values = np.column_stack((self.unit, -self.unit))
        self.A = csr_matrix((values.ravel(), columns.ravel(), np.arange(len(left)+1)*2*self.dimension),
                            shape=(len(left), self.n*self.dimension))
        self.AT = self.A.T.tocsr()
        degree = np.bincount(np.r_[left, right], minlength=self.n)
        self.step = 1/(2*max(degree.max(), 1))

    def _certify(self, L, weights):
        """Weak duality for arbitrary vector currents. Enclose binary64 roundoff."""
        active = np.flatnonzero(weights > 0)
        if not len(active):
            return 1.
        i, j = self.left[active], self.right[active]
        current = weights[active, None] * self.unit[active]
        # Actual floating currents can be viewed as exact choices of dual vectors;
        # the proof does not require the approximate unit directions to be unit.
        delta = self.y[i] - self.y[j]
        signed_delta = np.where(current >= 0, _down(delta), _up(delta))
        gain = _sum_out(_down(current*signed_delta).ravel(), _down)
        distance = _norm_upper(_up(abs(self.x[i] - self.x[j])))
        cost = _sum_out(_up(_up(L*distance)*_norm_upper(current)), _up)
        energy = _divergence_norm_squared_upper(np.r_[i, j], np.vstack((current, -current)))
        lower_sse = _down(_down(2*_down(gain-cost)) - energy)
        if not np.isfinite(lower_sse):
            raise ValueError("Rescale inputs to avoid overflow in the certificate")
        return float(min(1., _up(1 - _down(max(0., lower_sse)/self.sst_upper))))

    def ceiling(self, L, *, iterations=80):
        """Compare greedy disjoint-pair and shared-endpoint dual certificates."""
        L = float(L)
        if not np.isfinite(L) or L < 0:
            raise ValueError("L must be finite and nonnegative")
        iterations = _budget(iterations, "iterations", 0)
        info = dict(points=self.n, edge_count=len(self.left), iterations=iterations)
        gap = self.jump - L*self.distance
        order = np.flatnonzero(gap > 0)
        order = order[np.argsort(-gap[order], kind="stable")]
        initial = np.zeros_like(gap)
        unused = np.ones(self.n, bool)
        for edge in order:
            i, j = self.left[edge], self.right[edge]
            if unused[i] and unused[j]:
                unused[i] = unused[j] = False
                initial[edge] = gap[edge]/2
        matching = self._certify(L, initial)
        if L == 0 or not np.any(self.x != self.x[0]):
            return dict(**info, upper=0., matching_upper=matching)
        if not len(order) or iterations == 0:
            return dict(**info, upper=matching, matching_upper=matching)

        best = weights = momentum = initial
        residual = self.AT @ weights
        best_value = 2*(weights @ gap) - residual @ residual
        factor = 1.
        for epoch in range(1, iterations+1):
            gradient = gap - self.A @ (self.AT @ momentum)
            updated = np.maximum(0., momentum + self.step*gradient)
            new_factor = (1 + np.sqrt(1+4*factor**2))/2
            momentum = updated + ((factor-1)/new_factor)*(updated-weights)
            weights, factor = updated, new_factor
            if epoch % 10 == 0 or epoch == iterations:
                residual = self.AT @ weights
                value = 2*(weights @ gap) - residual @ residual
                if value > best_value:
                    best, best_value = weights, value
        return dict(**info, upper=min(matching, self._certify(L, best)), matching_upper=matching)


def lipschitz_ceiling(x, y, L, *, neighbors=16, iterations=80):
    """Upper-bound empirical pooled R² on x,y for all Euclidean L-Lipschitz functions."""
    return LipschitzDesign(x, y, neighbors=neighbors).ceiling(L, iterations=iterations)
