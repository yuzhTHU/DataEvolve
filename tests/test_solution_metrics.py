import json
import unittest
from unittest.mock import Mock, patch

import numpy as np

from src.evaluator import LLMEvaluator, WeightedEvaluator
from src.search import DataProcessorEvolver


class SolutionMetricsTest(unittest.TestCase):
    def test_round_winners_fill_only_missing_metrics_against_identity(self):
        data = np.full((8, 1), -4.)
        calls = []

        def diagnostic(x):
            calls.append(x.mean())
            return x.mean()

        def offset(x, amount):
            return x + amount

        catalog = {"full": {"mean": Mock(side_effect=AssertionError), "extra": diagnostic}, "window": {}}
        objective = WeightedEvaluator(data, {"mean": np.mean, "zero": lambda x: 0}, metric_timeout=None)
        api = Mock(spec=["ask"])
        api.ask.side_effect = [
            json.dumps({"candidates": [[{"op": "offset", "amount": i}] for i in (1, 2)]}),
            json.dumps({"candidates": [[], [{"op": "offset", "amount": 4}]]}),
        ]
        with patch("src.search.evolve.scalar_catalog", return_value=catalog):
            search = DataProcessorEvolver(data, api, objective, operations={"offset": offset}, operation_timeout=None)
        with self.assertLogs("src.search.evolve", level="INFO") as logs:
            winner = search.evolve(start=[{"op": "offset", "amount": 3}], rounds=2, candidates_per_round=2)
        self.assertEqual(calls, [-4, -1, -2, 0])
        catalog["full"]["mean"].assert_not_called()
        self.assertEqual(search.history[1].metrics, {"mean": -3., "zero": 0.})
        self.assertEqual(winner.metrics, {"mean": 0., "extra": 0., "zero": 0.})
        for line in logs.output:
            self.assertIn("extra=-1 (+75.00%)", line)
            self.assertIn("zero=0 (未定义)", line)
        self.assertIn("extra=0 (+100.00%)", search.metric_summary(winner))

    def test_review_score_cached_separately_from_weighted_objective(self):
        data = np.ones((4, 1))
        objective = WeightedEvaluator(data, {"mean": np.mean}, metric_timeout=None)
        api = Mock()
        api.ask.return_value = '{"score": 0.5, "reason": "example"}'
        search = DataProcessorEvolver(data, None, LLMEvaluator(objective, api, weight=0.5))
        best = search.evolve(rounds=0)
        self.assertEqual(best.score, 0.75)
        self.assertEqual(best.metrics["llm_review"], 0.5)
        self.assertEqual(best.metrics["mean"], 1)
        self.assertIn("state_entropy", best.metrics)
        api.ask.assert_called_once()
