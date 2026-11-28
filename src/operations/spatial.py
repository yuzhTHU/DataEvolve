"""Spatial projections, node selection and group averaging."""

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA

from ._discovery import operation_helper
from .utils import activity_matrix
from .temporal import zscore


def node_mean(data):
    """Average all nodes equally at each frame to produce one population time series.

    Args:
        data: Activity matrix of shape (time, nodes).

    Returns:
        A float64 array of shape (time, 1).
    """
    return activity_matrix(data).mean(axis=1, dtype=np.float64, keepdims=True)


def pca(data, n_components, *, seed=0):
    """Project centered node activity onto principal components ranked by variance.

    Args:
        data: Activity matrix of shape (time, nodes).
        n_components: Number of components or a scikit-learn PCA selection rule,
            such as a target fraction of total variance.
        seed: Random seed for PCA solvers that use randomness.

    Returns:
        A (time, components) matrix of scores in decreasing order of explained
        variance.
    """
    model = PCA(n_components=n_components, random_state=seed)
    return model.fit_transform(activity_matrix(data))


@operation_helper
def sample_node_indices(n_nodes, count, *, seed=0):
    """Return sorted indices of nodes sampled uniformly without replacement.

    Args:
        n_nodes: Total number of node columns.
        count: Number of nodes to sample, from 1 through n_nodes.
        seed: Random seed for sampling.

    Returns:
        An integer array of length count for indexing activity or node metadata.
    """
    if not 1 <= count <= n_nodes:
        raise ValueError("count must be between 1 and n_nodes")
    return np.sort(np.random.default_rng(seed).choice(n_nodes, count, replace=False))


def sample_nodes(data, count, *, seed=0):
    """Return a random subset of node columns in their original order.

    Args:
        data: Activity matrix of shape (time, nodes).
        count: Number of distinct nodes to select, from 1 through the number of nodes.
        seed: Random seed for uniform sampling without replacement.

    Returns:
        An activity matrix of shape (time, count) containing the selected columns.
    """
    return data[:, sample_node_indices(data.shape[1], count, seed=seed)]


@operation_helper
def spatial_bins(xy, bins):
    """Bin node coordinates on an equal-width 2D grid and return one cell ID per node.

    Args:
        xy: Array of shape (nodes, 2) with finite (x, y) coordinates.
        bins: Positive integer bin count for both axes or a pair (nx, ny).

    Returns:
        An integer array of shape (nodes,). Cell (ix, iy) has ID ix * ny + iy
        for zero-based bin indices.
    """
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


@operation_helper
def activity_groups(data, n_groups, *, seed=0):
    """Cluster nodes by their z-scored time series and return one label per node.

    Args:
        data: Activity matrix of shape (time, nodes) with at least two frames.
        n_groups: Number of clusters to fit, from 1 through the number of nodes.
        seed: Random seed for mini-batch k-means.

    Returns:
        An integer array of shape (nodes,) that can be passed to group_mean.
    """
    x = activity_matrix(data)
    if len(x) < 2 or not 1 <= n_groups <= x.shape[1]:
        raise ValueError("need at least two frames and 1 <= n_groups <= number of nodes")
    model = MiniBatchKMeans(n_clusters=n_groups, n_init=3, random_state=seed)
    return model.fit_predict(zscore(x).T)


def group_mean(data, labels):
    """Average nodes that share a label to produce one time series per group.

    Args:
        data: Activity matrix of shape (time, nodes).
        labels: One group label per node, in the same order as the columns.

    Returns:
        A (time, groups) matrix with columns ordered by np.unique(labels).
    """
    x = activity_matrix(data)
    labels = np.asarray(labels)
    if labels.shape != (x.shape[1],):
        raise ValueError("labels must have one entry per data column")
    _, group, counts = np.unique(labels, return_inverse=True, return_counts=True)
    result = np.empty((len(x), len(counts)), dtype=x.dtype)
    for i, frame in enumerate(x):
        result[i] = np.bincount(group, weights=frame) / counts
    return result


def activity_group_mean(data, n_groups, *, seed=0):
    """Cluster nodes by their z-scored traces and return each cluster's mean time series.

    Args:
        data: Activity matrix of shape (time, nodes) with at least two frames.
        n_groups: Number of clusters to fit, from 1 through the number of nodes.
        seed: Random seed for mini-batch k-means.

    Returns:
        A (time, groups) matrix of mean activity in the original units, with
        one column per occupied cluster in ascending label order.
    """
    return group_mean(data, activity_groups(data, n_groups, seed=seed))
