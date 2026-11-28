"""Search operation discovery and composition."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from src import operations as package
from src.evaluator import WeightedEvaluator
from src.operations import OPERATIONS, discover_operations, node_mean
from src.search import DataProcessorEvolver, build_processor


class OperationDiscoveryTest(unittest.TestCase):
    def test_new_operation_is_discovered_and_composes_in_a_plan(self):
        with TemporaryDirectory() as tmp, patch.object(package, "__path__", [*package.__path__, tmp]):
            subpackage = Path(tmp, "example_operations")
            subpackage.mkdir()
            (subpackage / "__init__.py").touch()
            (subpackage / "transforms.py").write_text(
                "from src.operations import operation_helper, smooth as imported_smooth\n"
                "def scale(x, *, factor=1):\n    return x * factor\n"
                "@operation_helper\ndef labels(data):\n    return list(range(data.shape[1]))\n"
                "def _private(x):\n    return x\n"
            )
            for suffix in (".transforms", ""):
                self.addCleanup(sys.modules.pop, "src.operations.example_operations" + suffix, None)
            registry = discover_operations()
        self.assertEqual(registry.keys() - OPERATIONS.keys(), {"scale"})
        excluded = {"activity_groups", "sample_node_indices", "spatial_bin_ids", "activity_matrix"}
        self.assertTrue(excluded.isdisjoint(registry))
        self.assertIn("state_slices", registry)
        self.assertIn("spatial_bins", registry)

        data = np.arange(12).reshape(4, 3)
        steps = [{"op": "scale", "factor": 2}, {"op": "node_mean"}]
        with patch.dict(OPERATIONS, registry):
            np.testing.assert_array_equal(build_processor(steps)(data), 2 * node_mean(data))
            evaluator = WeightedEvaluator(data, {"mean": np.mean})
            messages = DataProcessorEvolver(data, None, evaluator).get_prompt([])
            self.assertIn("scale(x, *, factor=1)", messages[-1]["content"])

    def test_duplicate_operation_names_identify_both_modules(self):
        with TemporaryDirectory() as tmp, patch.object(package, "__path__", [*package.__path__, tmp]):
            Path(tmp, "duplicate_operations.py").write_text("def node_mean(data):\n    return data\n")
            self.addCleanup(sys.modules.pop, "src.operations.duplicate_operations", None)
            with self.assertRaisesRegex(ValueError, "Duplicate operation 'node_mean'") as error:
                discover_operations()
        self.assertIn("src.operations.duplicate_operations", str(error.exception))
        self.assertIn("src.operations.spatial", str(error.exception))
