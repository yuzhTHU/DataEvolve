"""Composable preprocessing for activity matrices with shape (time, nodes)."""

from ._timeout import DEFAULT_OPERATION_TIMEOUT, OperationTimeout, run_operation
from ._discovery import discover_operations, operation_helper
from .spatial import (
    activity_group_mean, activity_groups, group_mean, node_mean, pca,
    sample_node_indices, sample_nodes, spatial_bin_ids, spatial_bins,
)
from .temporal import causal_narrowband, detrend, interpolate, smooth, state_slices, zscore

OPERATIONS = discover_operations()
