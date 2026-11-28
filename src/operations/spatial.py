"""Spatial projections, node selection and group averaging."""

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA

from .utils import activity_matrix
from .temporal import zscore


def node_mean(data):
    """Average all input nodes equally at each frame, returning one time series (T, 1)."""
    return activity_matrix(data).mean(axis=1, dtype=np.float64, keepdims=True)


def pca(data, n_components, *, seed=0):
    """Return centered PCA scores of shape (time, components), in variance order."""
    model = PCA(n_components=n_components, random_state=seed)
    return model.fit_transform(activity_matrix(data))


def sample_node_indices(n_nodes, count, *, seed=0):
    """Sample distinct columns and return their indices in recording order."""
    if not 1 <= count <= n_nodes:
        raise ValueError("count must be between 1 and n_nodes")
    return np.sort(np.random.default_rng(seed).choice(n_nodes, count, replace=False))


def spatial_bins(xy, bins):
    """Assign each (x, y) node to an equal-width grid. IDs are ix * ny + iy."""
    xy = np.asarray(xy, dtype=float)
    if xy.ndim != 2 or xy.shape[1] != 2 or not len(xy) or not np.isfinite(xy).all():
        raise ValueError("xy must contain a finite (x, y) pair for each node")
    counts = np.broadcast_to(bins, (2,))
    if counts.dtype.kind not in "iu" or np.any(counts < 1):
        raise ValueError("bins must be a positive integer or a pair (nx, ny)")

    indices = []
    for coord, count in zip(xy.T, counts):
        edges = np.histogram_bin_edges(coord, bins=count)
        indices.append(np.searchsorted(edges[1:-1], coord, side="right"))
    return np.ravel_multi_index(indices, counts)


def activity_groups(data, n_groups, *, seed=0):
    """Cluster nodes by the shape of their time-z-scored traces on the given frames."""
    x = activity_matrix(data)
    if len(x) < 2 or not 1 <= n_groups <= x.shape[1]:
        raise ValueError("need at least two frames and 1 <= n_groups <= number of nodes")
    model = MiniBatchKMeans(n_clusters=n_groups, n_init=3, random_state=seed)
    return model.fit_predict(zscore(x).T)


def group_mean(data, labels):
    """Average nodes within each label. Output columns follow np.unique(labels)."""
    x = activity_matrix(data)
    labels = np.asarray(labels)
    if labels.shape != (x.shape[1],):
        raise ValueError("labels must have one entry per data column")
    _, group, counts = np.unique(labels, return_inverse=True, return_counts=True)
    result = np.empty((len(x), len(counts)), dtype=x.dtype)
    for i, frame in enumerate(x):
        result[i] = np.bincount(group, weights=frame) / counts
    return result
