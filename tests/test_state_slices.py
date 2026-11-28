"""State selection composes through preprocessing, search, and winner diagnostics."""

import json
import unittest
from unittest.mock import Mock

import numpy as np
import pandas as pd

from src.core import BrainNeuronData
from src.evaluator import KaplanGlassEvaluator, WeightedEvaluator
from src.metrics import kaplan_glass
from src.operations import causal_narrowband, detrend, group_mean, interpolate, node_mean, pca
from src.operations import sample_node_indices, sample_nodes, smooth, state_slices, zscore
from src.search import DataProcessorEvolver, build_processor
from src.search.report import metric_report


class StateSlicesTest(unittest.TestCase):
    def setUp(self):
        values = np.array([0, 2, -500, -500, 100, 103, 107, 109], dtype=float)
        nodes = pd.DataFrame({"area": ["A", "B", "A"]}, index=[12, 7, 21])
        frames = pd.DataFrame({"stimuli": ["REM", "REM", pd.NA, "Awake", "REM", "REM", "REM", "REM"],
                               "clock": np.arange(8) / 2}, index=np.arange(10, 18))
        self.source = BrainNeuronData(np.column_stack([values, values + 1, values * 2]), nodes, frames)
        self.runs = [self.source.data[:2], self.source.data[4:]]

    def test_selection_composes_and_preserves_both_axes(self):
        steps = [{"op": "sample_nodes", "count": 2, "seed": 1}, {"op": "state_slices", "state": "REM"},
                 {"op": "state_slices", "state": "REM"}, {"op": "smooth", "sigma": 2}]
        result = build_processor(steps)(self.source)
        indices = sample_node_indices(3, 2, seed=1)
        expected = np.concatenate([smooth(run[:, indices], 2) for run in self.runs])
        np.testing.assert_allclose(result.data, expected)
        self.assertEqual(result.segments, (slice(0, 2), slice(2, 6)))
        pd.testing.assert_frame_equal(result.node_info, self.source.node_info.iloc[indices])
        pd.testing.assert_frame_equal(result.time_info, self.source.time_info.iloc[[0, 1, 4, 5, 6, 7]])
        self.assertEqual(self.source.shape, (8, 3))

        selected = state_slices(self.source, "REM")
        for transform in (zscore, detrend, lambda x: causal_narrowband(x, period=4, half_life=2)):
            with self.subTest(transform=transform):
                actual = transform(selected)
                np.testing.assert_allclose(actual.data, np.concatenate([transform(run) for run in self.runs]))
                self.assertEqual(actual.breaks, (2,))
                self.assertEqual(len(actual.node_info), actual.node_num)
        sampled = sample_nodes(selected, 2, seed=1)
        grouped = group_mean(sampled, "area")
        np.testing.assert_allclose(grouped.data, group_mean(sampled.data, sampled.node_info["area"]))
        projected = pca(selected, 2)
        np.testing.assert_allclose(projected.data, pca(selected.data, 2))
        self.assertEqual(projected.breaks, (2,))
        self.assertEqual(projected.node_info.index.name, "component")

    def test_absent_state_single_frame_and_missing_column(self):
        selected = state_slices(self.source, 1.5, column="clock")
        np.testing.assert_array_equal(selected.data, self.source.data[3:4])
        empty = smooth(state_slices(self.source, "NREM"), 1)
        self.assertEqual(empty.shape, (0, 3))
        self.assertEqual(empty.segments, ())
        self.assertTrue(empty.time_info.empty)
        with self.assertRaisesRegex(ValueError, "no frames"):
            KaplanGlassEvaluator(self.source)(lambda x: state_slices(x, "NREM"))
        with self.assertRaisesRegex(ValueError, "time_info column 'stimuli'"):
            state_slices(self.source.data, "REM")
        with self.assertRaisesRegex(ValueError, "time_info"):
            BrainNeuronData(self.source.data, self.source.node_info, self.source.time_info.iloc[:-1])

    def test_resampling_keeps_labels_and_avoids_gaps(self):
        selected = state_slices(self.source, "REM")
        grid = [10, 10.5, 11, 12, 13.5, 14, 14.5, 17]
        result = interpolate(selected, None, grid)
        np.testing.assert_allclose(result.data[:, 0], [0, 1, 2, 100, 101.5, 109])
        self.assertEqual(result.time_info.index.tolist(), [10, 10.5, 11, 14, 14.5, 17])
        self.assertEqual(state_slices(result, "REM").breaks, (3,))
        gap = interpolate(selected, None, [12, 13])
        self.assertEqual(gap.segments, ())
        self.assertEqual(gap.shape, (0, 3))

        resampled = interpolate(self.source, "clock", [0, 0.25, 1, 1.5, 2.25, 3.5])
        selected = state_slices(resampled, "REM")
        self.assertEqual(selected.time_info["clock"].tolist(), [0, 0.25, 2.25, 3.5])
        self.assertEqual(selected.breaks, (2,))

    def test_search_and_diagnostics_measure_each_run(self):
        def squared_increment(x):
            return np.square(np.diff(x[:, 0])).mean()

        steps = [{"op": "state_slices", "state": "REM"}, {"op": "node_mean"}]
        evaluator = WeightedEvaluator(self.source, {"increment": squared_increment}, weights={"increment": -1})
        proposal = Mock(spec=["ask"])
        proposal.ask.return_value = json.dumps({"candidates": [steps]})
        search = DataProcessorEvolver(self.source, proposal, evaluator)
        winner = search.evolve(rounds=1)
        self.assertEqual(winner.steps, steps)
        self.assertEqual(winner.round, 1)
        proposal.ask.assert_called_once()
        self.assertIn('"states": ["REM", "Awake"]', proposal.ask.call_args.args[0][-1]["content"])
        runs = [node_mean(run) for run in self.runs]
        expected = np.average([squared_increment(run) for run in runs], weights=[2, 4])
        self.assertAlmostEqual(winner.score, -expected)
        self.assertNotAlmostEqual(winner.score, -squared_increment(np.concatenate(runs)))
        self.assertEqual([s["shape"] for s in winner.details["segments"]], [[2, 1], [4, 1]])

        api = Mock()
        api.ask.return_value = '{"score":0.5,"reason":"逐段计算"}'
        report = metric_report(evaluator.process(winner.processor), processor=steps, evaluation=winner.details, api=api, metric_timeout=None)
        self.assertEqual(report["full_shape"], [6, 1])
        self.assertEqual([part["window_shape"] for part in report["segments"]], [[2, 1], [4, 1]])
        entropy = [part["full"]["spectral_entropy"] for part in report["segments"]]
        self.assertAlmostEqual(report["full"]["spectral_entropy"], np.average(entropy, weights=[2, 4]))
        api.ask.assert_called_once()

    def test_kaplan_glass_uses_independent_trajectories(self):
        x = np.sin(np.arange(260) / 3)[:, None]
        labels = np.where((np.arange(260) >= 80) & (np.arange(260) < 120), "Awake", "REM")
        recording = BrainNeuronData(x, pd.DataFrame(index=[0]), pd.DataFrame({"stimuli": labels}))
        score, details, _ = KaplanGlassEvaluator(recording, bins=4)(lambda data: state_slices(data, "REM"))
        expected = [kaplan_glass(run, bins=4) for run in (x[:80], x[120:])]
        np.testing.assert_allclose([part["score"] for part in details["segments"]], expected)
        self.assertAlmostEqual(score, np.average(expected, weights=[80, 140]))
