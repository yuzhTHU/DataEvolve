import ctypes
import json
import os
import signal
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from src.core import BrainNeuronData
from src.evaluator import WeightedEvaluator
from src.operations import OperationTimeout, run_operation, smooth
from src.operations._timeout import allocate_output
from src.search import DataProcessorEvolver, build_processor
from src.utils.deadline import _start_worker


class OperationDeadlineTests(unittest.TestCase):
    def test_interrupt_during_worker_start_is_delivered_after_registration(self):
        registered = []

        def start():
            signal.raise_signal(signal.SIGINT)
            registered.append(True)

        with self.assertRaises(KeyboardInterrupt):
            _start_worker(Mock(start=start))
        self.assertEqual(registered, [True])
        self.assertIs(signal.getsignal(signal.SIGINT), signal.default_int_handler)

    def test_worker_is_reaped_after_native_timeout_and_interrupt(self):
        with tempfile.TemporaryDirectory() as tmp:
            pidfile = Path(tmp) / "pid"
            def hang(x, *, interrupt=False):
                pidfile.write_text(str(os.getpid()))
                if interrupt:
                    os.kill(os.getppid(), signal.SIGINT)
                ctypes.CDLL(None).sleep(4)
            for interrupt, error in ((False, OperationTimeout), (True, KeyboardInterrupt)):
                with self.assertRaises(error):
                    run_operation(hang, None, interrupt=interrupt, timeout=0.2)
                with self.assertRaises(ProcessLookupError):
                    os.kill(int(pidfile.read_text()), 0)

    def test_each_step_gets_a_new_budget(self):
        def step(x):
            time.sleep(0.16)
            return x + 1
        pipeline = build_processor([{"op": "step"}]*2, {"step": step}, operation_timeout=0.27)
        np.testing.assert_equal(pipeline(np.array([[1]])), [[3]])

    def test_composed_start_uses_current_per_step_budget(self):
        def slow(x):
            time.sleep(1)
            return x
        start = build_processor([{"op": "slow"}], {"slow": slow}, operation_timeout=None)
        bounded = build_processor([{"op": "start"}], {}, start=start, operation_timeout=0.15)
        with self.assertRaisesRegex(OperationTimeout, "'slow'"):
            bounded(np.ones((4, 1)))

    def test_large_result_outlives_worker_with_its_metadata_and_layout(self):
        x = np.arange(300_000, dtype=float).reshape(1000, 300)
        recording = BrainNeuronData.from_array(x).with_data(x, breaks=(432,), sampling_rate=4)
        recording.node_info["id"] = np.arange(300)
        def transform(r):
            return r.with_data(np.asfortranarray(r.data + 1))
        y = run_operation(transform, recording, timeout=5)
        self.assertTrue(y.data.flags.f_contiguous)
        np.testing.assert_equal(y.data, x + 1)
        self.assertTrue(y.node_info.equals(recording.node_info))
        self.assertEqual((y.breaks, y.sampling_rate), ((432,), 4))
        np.testing.assert_allclose(run_operation(smooth, x[:10], sigma=0.5), smooth(x[:10], 0.5))

    def test_direct_output_and_strided_view_survive_worker(self):
        x = np.arange(400_000, dtype=np.float64).reshape(1000, 400)

        def transform(x, *, stride):
            result = allocate_output(x.shape, x.dtype)
            result[:] = x + 1
            return np.asarray(result)[:, ::stride]

        for stride in (1, 2):
            result = run_operation(transform, x, stride=stride, timeout=10)
            np.testing.assert_array_equal(result, x[:, ::stride] + 1)

    def test_evolve_skips_timed_out_operation_and_feeds_back_its_name(self):
        api = Mock()
        api.ask_json.side_effect = [json.dumps({"candidates": [[{"op": "slow"}]]}),
                                    json.dumps({"candidates": [[{"op": "fast"}]]})]
        x = np.zeros((20, 1))
        search = DataProcessorEvolver(x, api, WeightedEvaluator(x, {"mean": np.mean}),
                                      operations={"slow": lambda x: time.sleep(4), "fast": lambda x: x + 1},
                                      operation_timeout=0.2)
        winner = search.evolve(rounds=2, candidates_per_round=1)
        self.assertEqual(winner.score, 1)
        self.assertIn("operation 'slow' timed out", search.failures[0]["error"])
        self.assertIn("operation 'slow' timed out", api.ask_json.call_args.args[0][1]["content"])
