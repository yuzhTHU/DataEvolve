import json
import unittest
from unittest.mock import Mock, patch

import numpy as np

from src.evaluator import LLMEvaluator, RevisitCeilingEvaluator, WeightedEvaluator
from src.metrics import MetricTimeout
from src.search import DataProcessorEvolver


class SolutionMetricsTest(unittest.TestCase):
    def test_all_initial_baselines_compete_with_identity_before_any_model_request(self):
        data = np.arange(10.)[:, None]
        objective = WeightedEvaluator(data, {"mean": np.mean}, metric_timeout=None)
        weaker = [{"op": "shift", "offset": -1}]
        stronger = [{"op": "shift", "offset": 2}]
        api = Mock(spec=["ask"])
        with patch("src.search.evolve.scalar_catalog", return_value={}):
            search = DataProcessorEvolver(data, api, objective, operations={"shift": lambda x, offset: x + offset},
                                          operation_timeout=None)
            winner = search.evolve(initial_candidates=[weaker, stronger, []], rounds=0, candidates_per_round=1)
        self.assertEqual([s.steps for s in search.history], [[], weaker, stronger])
        self.assertEqual(winner.steps, stronger)
        self.assertEqual(search.original.score, data.mean())
        self.assertIn("already tried", search.failures[0]["error"])
        api.ask.assert_not_called()
        self.assertEqual(search.evolve(initial_candidates=[weaker], rounds=0).steps, [])
        with self.assertRaisesRegex(ValueError, "default identity"):
            search.evolve(start=weaker, initial_candidates=[stronger], rounds=0)

    def test_revisit_feedback_shows_witness_and_abstention_without_unrelated_metrics(self):
        data = np.arange(20.)[:, None]
        evaluator = RevisitCeilingEvaluator(data)
        ceiling = {"status": "inconclusive", "conditional_upper": 0.7,
                   "screened_upper": 0.7, "conservative_upper": 1.0}
        details = {"score": 0.2, "witness_r2": 0.2, "ceiling": ceiling}
        api = Mock(spec=["ask"])
        api.ask.return_value = '{"candidates":[[{"op":"node_mean"}]]}'
        with patch.object(evaluator, "evaluate", return_value=(0.2, details)), \
             patch("src.search.evolve.scalar_catalog", side_effect=AssertionError), \
             self.assertLogs("src.search.evolve", level="INFO") as logs:
            search = DataProcessorEvolver(data, api, evaluator)
            search.evolve(rounds=1, candidates_per_round=1)
        feedback = api.ask.call_args.args[0][1]["content"]
        self.assertIn('"status": "inconclusive"', feedback)
        self.assertIn("回退到 1", feedback)
        self.assertEqual(len(logs.records), 2)
        messages = [r.getMessage() for r in logs.records]
        self.assertTrue(all("最高训练预测 R² 0.2" in msg and "\n" not in msg for msg in messages))
        self.assertIn("领先方案 原始输入", messages[0])
        self.assertNotIn("领先方案", messages[1])

    def test_all_rejected_round_logs_one_reason_and_retains_failed_proposals(self):
        data = np.arange(12.)[:, None]
        objective = WeightedEvaluator(data, {"mean": np.mean}, metric_timeout=None)
        api = Mock(spec=["ask"])
        api.ask.return_value = '{"candidates":[[],[{"op":"unknown_op"}]]}'
        with patch("src.search.evolve.scalar_catalog", return_value={}):
            search = DataProcessorEvolver(data, api, objective)
        with self.assertLogs("src.search.evolve", level="DEBUG") as logs:
            search.evolve(rounds=1, candidates_per_round=2)
        warnings = [r.getMessage() for r in logs.records if r.levelname == "WARNING"]
        self.assertEqual(len(warnings), 1)
        self.assertIn("有效 0/2", warnings[0])
        self.assertIn("already tried", warnings[0])
        self.assertNotIn("unknown_op", warnings[0])
        self.assertTrue(any("unknown_op" in r.getMessage() for r in logs.records if r.levelname == "DEBUG"))
        self.assertEqual(len(search.failures), 2)

    def test_undefined_score_explains_the_failure_without_dumping_metric_json(self):
        data = np.ones((8, 1))
        evaluator = WeightedEvaluator(data, {"empty": lambda x: np.nan}, metric_timeout=None)
        search = DataProcessorEvolver(data, None, evaluator)
        with self.assertLogs("src.search.evolve", level="DEBUG") as logs, \
             self.assertRaisesRegex(RuntimeError, "未产生有效数值"):
            search.evolve(rounds=0)
        warnings = [r.getMessage() for r in logs.records if r.levelname == "WARNING"]
        self.assertEqual(len(warnings), 1)
        self.assertIn("weighted_sum", warnings[0])
        self.assertNotIn("{", warnings[0])
        self.assertTrue(any("empty" in r.getMessage() for r in logs.records if r.levelname == "DEBUG"))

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
        self.assertIn("第 2/2 轮 · 有效 2/2 · 最高得分 0", rows[-1])
        self.assertIn("offset(amount=4)", rows[-1])
        with self.assertLogs("src.search.evolve", level="DEBUG") as final:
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
        with self.assertLogs("src.search.evolve", level="DEBUG") as logs:
            search.log_metric_comparison(best)
        table = " ".join(logs.records[0].getMessage().split())
        for name in ("slow", "diagnostic"):
            self.assertIn(f"{name} — — —（原始 计算超时（deadline），最佳 计算超时（deadline））", table)
        self.assertIn("undefined — — —（原始 指标本身未定义，最佳 指标本身未定义）", table)
        search.original = None
        with self.assertLogs("src.search.evolve", level="DEBUG") as missing:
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
