from fractions import Fraction
import unittest

import numpy as np

from src.metrics.predictability.formula_bound import resolution_formula_bound


class ResolutionFormulaTest(unittest.TestCase):
    def test_octave_bound_is_attained_and_rounded_up(self):
        coarse, fine = [0]*4, [1, 1, 2, 2]
        octave = np.array([-1, -1, 1, 1])
        fine_detail = np.array([1, -1, 1, -1])
        y = octave + 3*fine_detail
        prediction = 2*octave + 2*fine_detail
        result = resolution_formula_bound(y, coarse, fine, prediction=prediction)
        self.assertTrue(result["formula_eligible"])
        self.assertGreaterEqual(Fraction(result["upper"]), Fraction(4, 5))
        self.assertAlmostEqual(result["upper"], 1 - np.var(y-prediction)/np.var(y))
        self.assertFalse(resolution_formula_bound(y, coarse, fine, prediction=y)["formula_eligible"])


    def test_degenerate_octave_and_vector_units(self):
        ids = [9, 9, 7, 7]
        y = np.array([[0, 0], [2, 0], [0, 4], [2, 4]])
        result = resolution_formula_bound(y+2**40, ids, ids)
        self.assertAlmostEqual(result["upper"], .8)
        self.assertEqual(resolution_formula_bound(y, ids, np.arange(4))["upper"], 1)
        with self.assertRaisesRegex(ValueError, "refine"):
            resolution_formula_bound(y, ids, [1, 2, 1, 2])
        with self.assertRaisesRegex(ValueError, "dimensions"):
            resolution_formula_bound(y, ids, ids, prediction=y[:, 0])
