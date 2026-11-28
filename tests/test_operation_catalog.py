"""Regression tests for the operation catalog in a search prompt."""

import inspect
import json
import unittest

import numpy as np

from src.evaluator import WeightedEvaluator
from src.operations import OPERATIONS, node_mean
from src.search import DataProcessorEvolver, Solution


class OperationCatalogTest(unittest.TestCase):
    def test_signatures_and_full_docstrings(self):
        def identity(data):
            return data

        data = np.ones((3, 2))
        evaluator = WeightedEvaluator(data, {"mean": np.mean})
        operations = {**OPERATIONS, "start": identity}
        evolver = DataProcessorEvolver(data, None, evaluator, operations=operations)
        messages = evolver.get_prompt([], start=node_mean)
        context, catalog = messages[-1]["content"].split("\n\noperations:\n", 1)

        self.assertEqual(context.split("\n\n"), [
            "shape: [3, 2]\nevaluator: WeightedEvaluator\ncandidates_requested: 3",
            "top_solutions:\n[]",
            "last_round_failures:\n[]",
        ])
        entries = [
            f"{name}{inspect.signature(operation)}\n{inspect.getdoc(operation)}"
            for name, operation in OPERATIONS.items()
        ]
        entries.extend(["start(data)", f"_start(data)\n{inspect.getdoc(node_mean)}"])
        self.assertEqual(catalog, "\n\n".join(entries))
        rules = messages[0]["content"].splitlines()
        self.assertIn("从左到右组合操作。", rules)
        self.assertIn("同轮候选也要互不相同。", rules)
        self.assertEqual(rules[-1], '要沿用用户的起点函数 node_mean，请以 {"op": "_start"} 作为第一步，再追加其他操作。')

    def test_lists_solutions_and_failures_in_separate_sections(self):
        data = np.arange(3.)
        evaluator = WeightedEvaluator(data, {"mean": np.mean})
        evolver = DataProcessorEvolver(data, None, evaluator)
        records = [
            {"round": 1, "steps": [{"op": "node_mean"}], "score": 0.75, "details": {"metric": "均值"}},
            {"round": 0, "steps": [], "score": 0.5, "details": {}},
        ]
        solutions = [Solution(**record, processor=node_mean) for record in records]
        feedback = [{"error": "first line\nsecond line"}, {"steps": [], "error": "重复方案"}]
        messages = evolver.get_prompt(solutions, candidates_per_round=2, feedback=feedback)
        header, leaders, failures, _ = messages[-1]["content"].split("\n\n", 3)

        self.assertEqual(header.splitlines(), ["shape: [3, 1]", "evaluator: WeightedEvaluator", "candidates_requested: 2"])
        self.assertTrue(leaders.startswith("top_solutions:\n[\n"))
        self.assertTrue(failures.startswith("last_round_failures:\n[\n"))
        self.assertEqual(json.loads(leaders.split("\n", 1)[1]), records)
        self.assertEqual(json.loads(failures.split("\n", 1)[1]), feedback)
