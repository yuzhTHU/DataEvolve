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
        self.assertEqual(len(rows), 3)  # One summary per round, including the start.
        self.assertIn("第 2/2 轮结束  |  有效 2/2  |  历史最高分 0", rows[-1])
        with self.assertLogs("src.search.evolve", level="INFO") as final:
            search.log_metric_comparison(winner)
        self.assertEqual(len(final.records), 1)
        self.assertRegex(final.records[0].getMessage(), r"extra\s+-4\s+0\s+\+100.00%")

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
        table = " ".join(logs.records[0].getMessage().split())
        for name in ("slow", "diagnostic"):
            self.assertIn(f"{name} — — —（原始 计算超时（deadline），最佳 计算超时（deadline））", table)
        self.assertIn("undefined — — —（原始 指标本身未定义，最佳 指标本身未定义）", table)
        search.original = None
        with self.assertLogs("src.search.evolve", level="INFO") as missing:
            search.log_metric_comparison(best)
        self.assertIn("score — 1 —（原始 不存在）", " ".join(missing.records[0].getMessage().split()))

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
