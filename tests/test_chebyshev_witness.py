import json
import unittest
from unittest.mock import patch

import numpy as np

from src.metrics.predictability.polynomial import chebyshev_witnesses, predict_chebyshev


class ChebyshevWitnessTests(unittest.TestCase):
    def test_mixed_cubic_in_original_units_replays_outside_the_training_range(self):
        rng = np.random.default_rng(31)
        x = rng.uniform(-1, 1, (250, 2)) * [3, 0.1] + [7, -10]
        query = np.array([[12., -10.2], [1., -9.8]])

        def target(z):
            a, b = (z - [7, -10]).T
            return np.column_stack((2 + a*b - 5*b*b, 0.25*a*a*b + b*b*b))

        x = np.column_stack((x, np.full(len(x), 4.)))
        query = np.column_stack((query, [8., 14.]))
        witnesses = chebyshev_witnesses(x, target(x[:, :2]), query)
        form, cubic = witnesses["chebyshev3"]
        self.assertEqual(form["columns"], [0, 1])
        self.assertEqual(len(form["powers"]), 10)
        np.testing.assert_allclose(cubic, target(query[:, :2]), atol=1e-10)
        np.testing.assert_allclose(witnesses["chebyshev2"][1][:, 0], cubic[:, 0], atol=1e-10)
        self.assertFalse(np.allclose(witnesses["chebyshev2"][1][:, 1], cubic[:, 1]))
        np.testing.assert_array_equal(predict_chebyshev(json.loads(json.dumps(form)), query), cubic)

    def test_formula_and_supported_degree_depend_on_training_rows(self):
        x = np.array([-3., -2., -1., 0.])
        y = x**2
        with_near = chebyshev_witnesses(x, y, [0.])
        with_far = chebyshev_witnesses(x, y, [4., 8.])
        self.assertEqual(set(with_far), {"chebyshev2"})
        self.assertEqual(with_near["chebyshev2"][0], with_far["chebyshev2"][0])
        np.testing.assert_allclose(with_far["chebyshev2"][1][:, 0], [16., 64.])
        collinear = np.column_stack((np.arange(20.), 2*np.arange(20.)))
        self.assertEqual(chebyshev_witnesses(collinear, collinear, collinear), {})

    def test_large_total_degree_design_is_skipped_before_allocation(self):
        rng = np.random.default_rng(9)
        x = rng.normal(size=(150, 20))
        with patch("src.metrics.predictability.polynomial._design", side_effect=AssertionError("oversize design")):
            self.assertEqual(chebyshev_witnesses(x, x[:, 0], x), {})
        with self.assertRaisesRegex(ValueError, "degrees"):
            chebyshev_witnesses(x, x[:, 0], x, degrees=(8,))
