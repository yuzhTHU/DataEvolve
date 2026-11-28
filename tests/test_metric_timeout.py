import ctypes
import json
import os
import signal
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np

from src.evaluator import LLMEvaluator, WeightedEvaluator
from src.metrics import MetricTimeout, run_metric
from src.search import DataProcessorEvolver
from src.search.report import metric_report


def slow(data):
    ctypes.CDLL(None).sleep(20)


def mean(data):
    return data.mean()


class MetricTimeoutTest(unittest.TestCase):
    def test_native_timeout_and_keyboard_interrupt_reap_the_worker(self):
        with TemporaryDirectory() as directory:
            pidfile = Path(directory) / "pid"

            def wait(interrupt):
                pidfile.write_text(str(os.getpid()))
                if interrupt:
                    os.kill(os.getppid(), signal.SIGINT)
                slow(None)

            for interrupt, error in [(False, MetricTimeout), (True, KeyboardInterrupt)]:
                with self.subTest(interrupt=interrupt), self.assertRaises(error):
                    run_metric(wait, interrupt, timeout=0.3)
                with self.assertRaises(ProcessLookupError):
                    os.kill(int(pidfile.read_text()), 0)

    def test_evolve_continues_after_timed_out_start(self):
        x = np.ones((8, 2))
        def objective(data):
            return slow(data) if data.shape[1] == 2 else mean(data)
        api = Mock()
        api.ask_json.return_value = json.dumps({"candidates": [[{"op": "first"}]]})
        evaluator = WeightedEvaluator(x, {"objective": objective}, metric_timeout=0.3)
        search = DataProcessorEvolver(x, api, evaluator, operations={"first": lambda data: data[:, :1]})
        self.assertEqual(search.evolve(rounds=1, candidates_per_round=1).score, 1)
        self.assertIn("timed out", search.failures[0]["error"])
        self.assertIn("timed out", api.ask_json.call_args.args[0][1]["content"])

    def test_zero_weight_and_review_timeouts(self):
        x = np.ones((8, 2))
        evaluator = WeightedEvaluator(x, {"slow": slow, "mean": mean}, weights={"slow": 0, "mean": 1},
                                      metric_timeout=0.2)
        score, details = evaluator.evaluate(lambda data: data)
        self.assertEqual(score, 1)
        self.assertIsNone(details["values"]["slow"])
        self.assertIn("timed out", details["errors"]["slow"])
        api = Mock()
        api.ask.side_effect = slow
        numeric = WeightedEvaluator(x, {"mean": mean}, metric_timeout=0.2)
        for weight in (0, 0.2):
            review = LLMEvaluator(numeric, api, weight=weight)
            score, details = review.evaluate(lambda data: data)
            self.assertEqual(score, 1 if weight == 0 else -np.inf)
            self.assertIsNone(details["review"])
            self.assertIn("llm_review", details["review_error"])

    def test_report_continues_across_scopes(self):
        def review(processor, evaluation, api):
            return slow(processor)
        metrics = {"full": {"slow": slow, "mean": mean}, "window": {"slow_window": slow, "mean": mean},
                   "review": {"llm_review": review}}
        with patch("src.search.report.discover_metrics", return_value=metrics):
            report = metric_report(np.ones((8, 2)), processor=[], api=object(), metric_timeout=0.2)
        self.assertEqual(report["full"], {"slow": None, "mean": 1})
        self.assertEqual(report["window"], {"slow_window": None, "mean": 1})
        self.assertIsNone(report["llm_review"])
        for key in ("slow", "slow_window", "llm_review"):
            self.assertIn("timed out", report["errors"][key])
        json.dumps(report, allow_nan=False)
