"""Integration of annotated recordings with dataset loading and search callables."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from src.core import BrainNeuronData, load_brain_neuron_data
from src.operations import interpolate
from src.search import build_processor


class RecordingTest(unittest.TestCase):
    def test_load_and_select_annotations_by_position(self):
        values = np.arange(15).reshape(5, 3)
        nodes = pd.DataFrame({"acs": ["A", "B", "A"]}, index=[42, 3, 7])
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            np.save(directory / "data.npy", values)
            nodes.to_csv(directory / "node_info.csv")
            recording = load_brain_neuron_data(directory, sampling_rate=4, data_description="test")
            self.assertEqual((recording.time_num, recording.node_num), values.shape)
            self.assertFalse(recording.data.flags.writeable)
            pd.testing.assert_frame_equal(recording.node_info, nodes)
            self.assertEqual(recording.time_info.index.tolist(), list(range(5)))
            selected = recording.select_frames(slice(1, 4)).select_nodes(nodes.acs == "A")
            np.testing.assert_array_equal(selected.data, values[1:4, [0, 2]])
            self.assertEqual(selected.node_info.index.tolist(), [42, 7])
            self.assertEqual(selected.time_info.index.tolist(), [1, 2, 3])
            self.assertEqual(selected.sampling_rate, 4)
            self.assertEqual(selected.data_description, "test")
            nodes.iloc[:2].to_csv(directory / "node_info.csv")
            with self.assertRaisesRegex(ValueError, "node_info"):
                load_brain_neuron_data(directory)

    def test_interpolation_updates_sampling_rate_and_frame_labels(self):
        recording = BrainNeuronData(np.arange(8).reshape(4, 2), pd.DataFrame(index=[2, 3]),
                                    pd.DataFrame({"state": ["A", "A", "B", "B"]}), sampling_rate=4)
        regular = interpolate(recording, None, np.arange(7) / 2)
        self.assertEqual(regular.sampling_rate, 8)
        self.assertEqual(regular.time_info.state.tolist(), ["A", "A", "A", "A", "B", "B", "B"])
        irregular = interpolate(recording, None, [0, 0.5, 2, 3])
        self.assertIsNone(irregular.sampling_rate)

    def test_callable_start_must_preserve_recording(self):
        source = BrainNeuronData.from_array(np.arange(12).reshape(6, 2))
        steps = [{"op": "start"}]
        for pipeline in (steps, steps + [{"op": "node_mean"}]):
            with self.subTest(pipeline=pipeline), self.assertRaisesRegex(TypeError, "BrainNeuronData"):
                build_processor(pipeline, start=lambda x: x.data)(source)
        result = build_processor(steps, start=lambda x: x.select_nodes(1))(source)
        np.testing.assert_array_equal(result.data[:, 0], source.data[:, 1])
        self.assertEqual(result.node_info.index.tolist(), [1])
