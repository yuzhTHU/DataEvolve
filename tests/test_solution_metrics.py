import json
import unittest
from unittest.mock import Mock, patch

import numpy as np

from src.evaluator import LLMEvaluator, WeightedEvaluator
from src.metrics import MetricTimeout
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
        rows = [record.getMessage() for record in logs.records]
        self.assertEqual(rows.count("extra  original=-4  best=-1  变化=+75.00%"), 2)
        self.assertEqual(rows.count("zero  original=0  best=0  变化=—（original 为 0）"), 2)
        with self.assertLogs("src.search.evolve", level="INFO") as final:
            search.log_metric_comparison(winner)
        self.assertIn("extra  original=-4  best=0  变化=+100.00%", [r.getMessage() for r in final.records])

    def test_comparison_distinguishes_missing_undefined_and_timeouts(self):
        def timeout(x):
            raise MetricTimeout("deadline")

        data = np.ones((4, 1))
        evaluator = WeightedEvaluator(data, {"score": np.mean, "slow": timeout},
                                      weights={"score": 1, "slow": 0}, metric_timeout=None)
        catalog = {"full": {"diagnostic": timeout, "undefined": lambda x: np.nan}, "window": {}}
        with patch("src.search.evolve.scalar_catalog", return_value=catalog):
            search = DataProcessorEvolver(data, None, evaluator)
        best = search.evolve(rounds=0)
        with self.assertLogs("src.search.evolve", level="INFO") as logs:
            search.log_metric_comparison(best)
        rows = [r.getMessage() for r in logs.records]
        for name in ("slow", "diagnostic"):
            self.assertIn(f"{name}  original=—  best=—  变化=—（original 计算超时（deadline），best 计算超时（deadline））", rows)
        self.assertIn("undefined  original=—  best=—  变化=—（original 指标本身未定义，best 指标本身未定义）", rows)
        search.original = None
        with self.assertLogs("src.search.evolve", level="INFO") as missing:
            search.log_metric_comparison(best)
        self.assertIn("score  original=—  best=1  变化=—（original 不存在）", [r.getMessage() for r in missing.records])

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
