"""Composable preprocessing for activity matrices with shape (time, nodes)."""

from .spatial import (
    activity_group_mean, activity_groups, group_mean, node_mean, pca,
    sample_node_indices, sample_nodes, spatial_bins,
)
from .temporal import causal_narrowband, detrend, interpolate, smooth, state_slices, zscore

OPERATIONS = {
    'node_mean': node_mean,
    'causal_narrowband': causal_narrowband,
    'activity_groups': activity_groups,
    'pca': pca,
    'group_mean': group_mean,
    'sample_node_indices': sample_node_indices,
    'spatial_bins': spatial_bins,
    'detrend': detrend,
    'interpolate': interpolate,
    'smooth': smooth,
    'state_slices': state_slices,
    'zscore': zscore,
    'sample_nodes': sample_nodes,
    'activity_group_mean': activity_group_mean,
}
