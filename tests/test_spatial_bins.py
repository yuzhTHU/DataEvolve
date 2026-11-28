"""Metadata-dependent search steps use the output of the preceding step."""

import json
import unittest
from unittest.mock import Mock

import numpy as np
import pandas as pd

from src.core import BrainNeuronData
from src.evaluator import WeightedEvaluator
from src.operations import detrend, group_mean, interpolate, spatial_bin_ids, spatial_bins, state_slices
from src.search import DataProcessorEvolver, build_processor


class SpatialBinsTest(unittest.TestCase):
    def setUp(self):
        nodes = pd.DataFrame({"coords_2d_x": [4, 0, 0.5, 2], "coords_2d_y": [2, 0, 0, 0],
                              "acs": ["A", "B", "B", "A"]}, index=[8, 3, 19, 2])
        frames = pd.DataFrame({"stimuli": ["REM"] * 6}, index=[0, 1, 2, 7, 8, 9])
        self.recording = BrainNeuronData(np.arange(24).reshape(6, 4), nodes, frames, sampling_rate=4, breaks=(3,))
        self.step = {"op": "spatial_bins", "bins": [2, 2]}

    def test_occupied_cells_have_aligned_means_and_centroids(self):
        result = build_processor([self.step])(self.recording)
        x = self.recording.data
        np.testing.assert_allclose(result.data, np.column_stack(((x[:, 1] + x[:, 2]) / 2, x[:, 3], x[:, 0])))
        self.assertEqual(result.node_info.index.tolist(), [0, 2, 3])
        np.testing.assert_allclose(result.node_info.to_numpy(), [[0.25, 0], [2, 0], [4, 2]])
        self.assertEqual(result.node_info.columns.tolist(), ["coords_2d_x", "coords_2d_y"])
        pd.testing.assert_frame_equal(result.time_info, self.recording.time_info)
        self.assertEqual(result.breaks, (3,))
        self.assertEqual(result.sampling_rate, 4)

    def test_cell_ids_at_floating_point_boundaries(self):
        coord = np.array([0, 0.3, np.nextafter(0.3, 1), 0.6, 1])
        edges = np.histogram_bin_edges(coord, bins=10)
        expected = np.searchsorted(edges[1:-1], coord, side="right")
        np.testing.assert_array_equal(spatial_bin_ids(np.column_stack((coord, coord)), [10, 1]), expected)

    def test_custom_coordinates_single_axis_and_invalid_values(self):
        nodes = pd.DataFrame({"x": [1, 1, 1, 1], "y": [0, 1, 2, 2]})
        data = self.recording.with_data(self.recording.data, node_info=nodes)
        result = spatial_bins(data, [3, 2], x_col="x", y_col="y")
        self.assertEqual(result.node_info.index.tolist(), [2, 3])
        np.testing.assert_array_equal(spatial_bin_ids(nodes, [3, 2]), [2, 3, 3, 3])
        self.assertEqual(spatial_bins(result, 1, x_col="x", y_col="y").shape, (6, 1))
        for invalid in (np.nan, np.inf, "unknown"):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "finite numeric"):
                broken = data.with_data(data.data, node_info=nodes.assign(x=[1, 1, 1, invalid]))
                spatial_bins(broken, 2, x_col="x", y_col="y")

    def test_search_skips_pca_then_binning_and_returns_feedback(self):
        pca = {"op": "pca", "n_components": 2}
        bad, good = [pca, self.step], [self.step, pca]
        api = Mock(spec=["ask"])
        api.ask.side_effect = [json.dumps({"candidates": [bad, good]}), json.dumps({"candidates": [[self.step]]})]
        search = DataProcessorEvolver(self.recording, api, WeightedEvaluator(self.recording, {"mean": np.mean}))
        search.evolve(rounds=2, candidates_per_round=2)
        self.assertEqual([trial.steps for trial in search.history], [[], good, [self.step]])
        failure, count_warning = search.failures
        self.assertEqual(count_warning["error"], "Expected 2 candidate arrays, got 1.")
        self.assertEqual(failure["steps"], bad)
        for required in ("spatial_bins", "node_info", "coords_2d_x", "coords_2d_y"):
            self.assertIn(required, failure["error"])
        self.assertIn(failure["error"], api.ask.call_args.args[0][-1]["content"])

    def test_partially_missing_metadata(self):
        data = self.recording
        nodes = data.node_info.drop(columns="coords_2d_y")
        with self.assertRaisesRegex(ValueError, "spatial_bins requires node_info column 'coords_2d_y'"):
            spatial_bins(data.with_data(data.data, node_info=nodes), 2)
        with self.assertRaisesRegex(ValueError, "non-missing label for every node"):
            group_mean(data, ["A", "B", None, "A"])

    def test_other_operations_explain_missing_metadata(self):
        data = spatial_bins(self.recording, 2)
        for operation, params, table, column in (
            (group_mean, {"labels": "acs"}, "node_info", "acs"),
            (detrend, {"time": "clock"}, "time_info", "clock"),
            (interpolate, {"time": "clock", "new_time": [0, 1]}, "time_info", "clock"),
            (state_slices, {"state": "REM", "column": "stage"}, "time_info", "stage"),
        ):
            with self.subTest(operation=operation.__name__), self.assertRaisesRegex(
                    ValueError, f"{operation.__name__} requires {table} column '{column}'"):
                operation(data, **params)
