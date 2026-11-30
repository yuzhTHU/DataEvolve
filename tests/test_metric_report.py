"""Regression tests for metric discovery and winner reviews."""

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np

from src import metrics
from src.search.report import metric_report


class MetricReportTest(unittest.TestCase):
    def setUp(self):
        self.data = np.random.default_rng(42).normal(size=(80, 2))
        self.steps = [{"op": "node_mean"}]
        self.review = {"score": 0.75, "reason": "保留了整体活动"}
        self.api = Mock()
        self.api.ask.return_value = json.dumps(self.review)

    def test_discovers_new_module_and_reviews_numeric_winner(self):
        with TemporaryDirectory() as tmp, patch.object(metrics, "__path__", [*metrics.__path__, tmp]):
            Path(tmp, "example_metrics.py").write_text(
                "from src.metrics import wayland\n\n"
                "def window_length(signal):\n    return len(signal)\n\n"
                "def needs_reference(data, reference):\n    return 0.0\n"
            )
            Path(tmp, "unavailable_metric.py").write_text("raise ImportError('optional dependency unavailable')\n")
            self.addCleanup(sys.modules.pop, "src.metrics.example_metrics", None)
            report = metric_report(self.data, frames=40, variables=1, processor=self.steps,
                                   evaluation={"score": 0.5}, api=self.api, metric_timeout=None)

        self.assertEqual(report["window"]["window_length"], 40)
        self.assertIsNone(report["window"]["needs_reference"])
        self.assertIn("reference", report["errors"]["needs_reference"])
        self.assertIn("optional dependency", report["errors"]["src.metrics.unavailable_metric"])
        for helper in ("wayland", "delay_embed", "surrogate", "describe_processor"):
            self.assertNotIn(helper, report["window"])
        self.assertNotIn("assess_revisit_ceiling", report["window"])
        self.assertNotIn("assess_revisit_ceiling", report["errors"])
        self.assertEqual(report["llm_review"], self.review)
        self.api.ask.assert_called_once()
        message = json.loads(self.api.ask.call_args.args[0][1]["content"])
        self.assertEqual(message["processor"], self.steps)
        self.assertEqual(message["evaluation"]["objective"]["score"], 0.5)
        self.assertEqual(message["evaluation"]["full"], report["full"])

    def test_reuses_winning_review_at_zero_weight(self):
        evaluation = {"metric": "llm_review", "review_weight": 0.0, "score": 0.5, "review": self.review}
        report = metric_report(self.data, evaluation=evaluation, api=self.api)
        self.assertEqual(report["llm_review"], self.review)
        self.api.ask.assert_not_called()

    def test_residual_correlations_preserve_gaps_from_singular_covariances(self):
        def innovation_residuals(train, test):
            return np.array([[np.nan], [1.0], [2.0], [3.0]])
        registry = {"full": {}, "review": {}, "window": {
            "innovation_residuals": innovation_residuals,
            "residual_correlations": metrics.residual_correlations}}
        with patch("src.search.report.discover_metrics", return_value=registry):
            report = metric_report(self.data)
        self.assertAlmostEqual(report["window"]["residual_correlations"]["linear"][0], 1.0)
        self.assertEqual(report["errors"], {})

    def test_unavailable_review_preserves_numerical_results(self):
        self.api.ask.side_effect = RuntimeError("service unavailable")
        report = metric_report(self.data, processor=self.steps, api=self.api)
        self.assertIsNone(report["llm_review"])
        self.assertEqual(report["errors"]["llm_review"], "service unavailable")
        self.assertAlmostEqual(report["full"]["spectral_entropy"], metrics.spectral_entropy(self.data))
        json.dumps(report, allow_nan=False)
