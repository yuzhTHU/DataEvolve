import unittest

from src.search.revisit_starts import revisit_initial_candidates


class RevisitStartsTest(unittest.TestCase):
    def test_baselines_share_an_unfiltered_input_with_the_filter(self):
        starts = revisit_initial_candidates(4, {"node_mean", "sample_nodes", "causal_narrowband"})
        self.assertEqual([p[0]["op"] for p in starts], ["node_mean", "sample_nodes", "node_mean"])
        self.assertEqual(starts[-1][:-1], starts[0])
        self.assertEqual(starts[-1][-1], {"op": "causal_narrowband", "period": 32, "half_life": 8})

    def test_respects_allowed_operations_and_avoids_duplicate_scalar_identity(self):
        self.assertEqual(revisit_initial_candidates(4, {"causal_narrowband"}), [])
        self.assertEqual(revisit_initial_candidates(1, {"node_mean", "sample_nodes"}), [])
        self.assertEqual(len(revisit_initial_candidates(1, {"causal_narrowband"})[0]), 1)
