import unittest
from unittest.mock import patch

import numpy as np

from src.core import BrainNeuronData
from src.evaluator import RevisitCeilingEvaluator, chronological_holdout, one_step_pairs


class RevisitSearchTests(unittest.TestCase):
    def test_raw_split_and_increment_alignment(self):
        data = BrainNeuronData.from_array(np.arange(24.) ** 2)
        data = data.select_frames([0, 1, 2, 8, 9, 10, 11, 16, 17, 18, 19, 20])
        train, test = chronological_holdout(data, train_fraction=.5, gap=2)
        self.assertEqual(train.time_info.index.tolist(), [0, 1, 2, 8, 9, 10])
        self.assertEqual(test.time_info.index.tolist(), [17, 18, 19, 20])
        x, y = one_step_pairs(train)
        np.testing.assert_array_equal(x[:, 0], [0, 1, 64, 81])
        np.testing.assert_array_equal(y[:, 0], [1, 3, 17, 19])

    def test_ceiling_abstention_does_not_boost_or_discard_observed_score(self):
        report = dict(status="predictor_challenges_tail", conditional_upper=.25,
                      screened_upper=1., conservative_upper=1.,
                      witness=dict(witness={"method": "local_mean"}, witness_r2=.63))
        evaluator = RevisitCeilingEvaluator(np.arange(128.), block=4, metric_timeout=None)
        with patch("src.evaluator.revisit_ceiling_evaluator.assess_revisit_ceiling", return_value=report):
            score, details = evaluator.evaluate(lambda x: x)
        self.assertEqual(score, .63)
        self.assertEqual(details["ceiling"]["status"], "predictor_challenges_tail")

    def test_missing_prediction_ranks_last(self):
        data = np.arange(200)
        evaluator = RevisitCeilingEvaluator(data, metric_timeout=None)
        score, details = evaluator.evaluate(lambda x: x)
        self.assertEqual(score, -np.inf)
        self.assertIsNone(details["witness_r2"])
        self.assertEqual(details["ceiling"]["conservative_upper"], 1.)
        self.assertIn("insufficient_time_blocks", details["reason"])

    def test_wide_output_can_be_proved_unsupported_before_copying_matrix(self):
        z = np.random.default_rng(1).normal(size=(512, 32))
        evaluator = RevisitCeilingEvaluator(z, block=8, metric_timeout=None)
        with patch("src.evaluator.revisit_ceiling_evaluator.one_step_pairs",
                   side_effect=AssertionError("allocated an unresolvable matrix")):
            score, details = evaluator.evaluate(lambda x: x)
        self.assertEqual(score, -np.inf)
        self.assertIn("no_full_refinement", details["reason"])
        self.assertEqual(details["ceiling"]["status"], "unavailable")
