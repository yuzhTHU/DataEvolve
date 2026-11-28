"""Regression tests for the operation catalog in a search prompt."""

import inspect
import json
import unittest

import numpy as np

from src.evaluator import WeightedEvaluator
from src.operations import node_mean
from src.search import DEFAULT_OPERATIONS, DataProcessorEvolver


class OperationCatalogTest(unittest.TestCase):
    def test_signatures_and_full_docstrings(self):
        def identity(data):
            return data

        data = np.ones((3, 2))
        evaluator = WeightedEvaluator(data, {"mean": np.mean})
        operations = {**DEFAULT_OPERATIONS, "start": identity}
        evolver = DataProcessorEvolver(data, None, evaluator, operations=operations)
        messages = evolver.get_prompt([], start=node_mean)
        catalog = json.loads(messages[-1]["content"])["operations"]

        for name, operation in DEFAULT_OPERATIONS.items():
            with self.subTest(operation=name):
                doc = inspect.getdoc(operation)
                self.assertEqual(catalog[name], f"{name}{inspect.signature(operation)}\n{doc}")
        self.assertEqual(catalog["start"], "start(data)")
        self.assertEqual(catalog["_start"], f"_start(data) node_mean\n{inspect.getdoc(node_mean)}")
