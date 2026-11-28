"""Regression tests for the operation catalog in a search prompt."""

import inspect
import json
import unittest

import numpy as np

from src.evaluator import WeightedEvaluator
from src.operations import OPERATIONS, node_mean
from src.search import DataProcessorEvolver


class OperationCatalogTest(unittest.TestCase):
    def test_signatures_and_full_docstrings(self):
        def identity(data):
            return data

        data = np.ones((3, 2))
        evaluator = WeightedEvaluator(data, {"mean": np.mean})
        operations = {**OPERATIONS, "start": identity}
        evolver = DataProcessorEvolver(data, None, evaluator, operations=operations)
        feedback = [{"error": "first line\nsecond line"}]
        messages = evolver.get_prompt([], feedback=feedback, start=node_mean)
        context, catalog = messages[-1]["content"].split("\n\noperations:\n", 1)

        self.assertEqual(json.loads(context), {
            "shape": [3, 2], "evaluator": "WeightedEvaluator", "candidates_requested": 3,
            "top_solutions": [], "last_round_failures": feedback,
        })
        entries = [
            f"{name}{inspect.signature(operation)}\n{inspect.getdoc(operation)}"
            for name, operation in OPERATIONS.items()
        ]
        entries.extend(["start(data)", f"_start(data)\n{inspect.getdoc(node_mean)}"])
        self.assertEqual(catalog, "\n\n".join(entries))
        self.assertIn("起点函数 node_mean", messages[0]["content"])
