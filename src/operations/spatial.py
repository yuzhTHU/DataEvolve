"""Spatial projections, node selection and group averaging."""

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA

from ..utils.cuda import try_cuda
from ._accelerated import randomized_pca, variance_pca
from ._clustering import greedy_centers
from ._clustering_gpu import minibatch_labels
from ._discovery import operation_helper
from .utils import activity_matrix, metadata_columns, recording_operation
from .temporal import zscore


@recording_operation
def node_mean(data):
    """Average all nodes equally at each frame to produce one population time series.

    Args:
        data: Recording or activity matrix of shape (time, nodes).

    Returns:
        A float64 array of shape (time, 1).
    """
    values = data.data.mean(axis=1, dtype=np.float64, keepdims=True)
    return data.with_data(values, node_info=pd.DataFrame(index=pd.Index(["mean"], name="variable")))


@recording_operation
def pca(data, n_components, *, seed=0):
    """Project all retained frames onto a shared PCA basis ranked by variance.

    Args:
        data: Recording or activity matrix of shape (time, nodes).
        n_components: Number of components or a scikit-learn PCA selection rule,
            such as a target fraction of total variance.
        seed: Random seed for PCA solvers that use randomness.

    Returns:
        A (time, components) matrix of scores in decreasing order of explained
        variance. On recordings, the node_info index gives the component number.
    """
    x = activity_matrix(data.data)
    scores = None
    if (isinstance(n_components, (float, np.floating)) and 0 < n_components < 1
            and x.size >= 8_000_000 and 1 < len(x) <= x.shape[1] and x.dtype in (np.float32, np.float64)):
        scores = try_cuda(variance_pca, x, n_components)
    if (isinstance(n_components, (int, np.integer)) and 1 <= n_components <= 1024
            and n_components < 0.8 * min(x.shape) and x.size >= 64_000_000
            and x.dtype in (np.float32, np.float64)
            and (x.shape[1] > 1000 or len(x) < 10 * x.shape[1])):
        scores = try_cuda(randomized_pca, x, n_components, seed)
    if scores is None:
        scores = PCA(n_components=n_components, random_state=seed).fit_transform(x)
    nodes = pd.DataFrame(index=pd.RangeIndex(1, scores.shape[1] + 1, name="component"))
    return data.with_data(scores, node_info=nodes)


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


@recording_operation
def sample_nodes(data, count, *, seed=0):
    """Return a random subset of node columns in their original order.

    Args:
        data: Recording or activity matrix of shape (time, nodes).
        count: Number of distinct nodes to select, from 1 through the number of nodes.
        seed: Random seed for uniform sampling without replacement.

    Returns:
        The selected columns and their corresponding node_info rows on a recording.
    """
    return data.select_nodes(sample_node_indices(data.node_num, count, seed=seed))


@operation_helper
def spatial_bin_ids(xy, bins):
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
        raise ValueError("spatial binning requires finite numeric (x, y) coordinates for every node")
    counts = np.asarray(bins)
    if counts.ndim == 0:
        counts = counts.repeat(2)
    if counts.shape != (2,) or counts.dtype.kind not in "iu" or np.any(counts < 1):
        raise ValueError("bins must be a positive integer or a pair (nx, ny)")

    indices = []
    for coord, count in zip(xy.T, counts):
        low, high = coord.min(), coord.max()
        if high == low:
            indices.append(np.full(len(coord), int(count) // 2, dtype=np.intp))
            continue
        width = (high - low) / count
        fraction = (coord - low) / (high - low)
        cell = np.minimum((fraction * count).astype(np.intp), int(count) - 1)
        # Match the grid edges at floating-point boundaries without allocating all bins.
        cell -= coord < low + cell * width
        cell += (cell < count - 1) & (coord >= low + (cell + 1) * width)
        indices.append(cell)
    return np.ravel_multi_index(indices, counts)


@recording_operation
def spatial_bins(data, bins, *, x_col="coords_2d_x", y_col="coords_2d_y"):
    """Average the current nodes in each occupied cell of an equal-width 2D grid.

    Args:
        data: Recording with finite x and y coordinates in its current node_info.
        bins: Positive integer for both axes or [nx, ny]. The grid spans these nodes.
        x_col: Node metadata column containing x coordinates.
        y_col: Node metadata column containing y coordinates.

    Returns:
        One mean trace per occupied cell, sorted by zero-based cell ID ix * ny + iy.
        node_info records that ID and the mean x and y of the nodes in the cell.
    """
    if x_col == y_col:
        raise ValueError("spatial_bins requires distinct x and y coordinate columns")
    xy = metadata_columns(data, "node_info", [x_col, y_col], "spatial_bins")
    xy = xy.apply(pd.to_numeric, errors="coerce")
    labels = spatial_bin_ids(xy.to_numpy(dtype=float, na_value=np.nan), bins)
    nodes = xy.groupby(labels, sort=True).mean().rename_axis("spatial_bin")
    return data.with_data(group_mean(data, labels).data, node_info=nodes)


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
    if x.size >= 8_000_000 and x.dtype in (np.float32, np.float64):
        labels = try_cuda(minibatch_labels, x, n_groups, seed)
        if labels is not None:
            return labels
    init = greedy_centers if n_groups >= 128 and len(x) >= 1024 and x.size >= 8_000_000 else "k-means++"
    return MiniBatchKMeans(n_clusters=n_groups, init=init, n_init=3, random_state=seed).fit_predict(zscore(x).T)


@recording_operation
def group_mean(data, labels):
    """Average nodes that share a label to produce one time series per group.

    Args:
        data: Recording or activity matrix of shape (time, nodes).
        labels: A node_info column name, or one group label per current node.
            Every node needs a non-missing label.

    Returns:
        One output column per group, with its label in node_info for recordings.
    """
    x = activity_matrix(data.data)
    name = labels if isinstance(labels, str) else "group"
    if isinstance(labels, str):
        labels = metadata_columns(data, "node_info", labels, "group_mean")
    labels = np.asarray(labels)
    if labels.shape != (x.shape[1],):
        raise ValueError("labels must have one entry per data column")
    if pd.isna(labels).any():
        raise ValueError("group_mean requires a non-missing label for every node")
    names, group, counts = np.unique(labels, return_inverse=True, return_counts=True)
    result = np.empty((len(x), len(counts)), dtype=x.dtype)
    for i, frame in enumerate(x):
        result[i] = np.bincount(group, weights=frame) / counts
    return data.with_data(result, node_info=pd.DataFrame({name: names}))


@recording_operation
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
    return group_mean(data, activity_groups(data.data, n_groups, seed=seed))
