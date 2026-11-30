"""Finite-design witnesses and analytic optima for the sparse Lipschitz certificate."""
from fractions import Fraction
import unittest

import numpy as np

from playground.legacy.revisit import LipschitzDesign, lipschitz_ceiling


class SparseLipschitzCeilingTest(unittest.TestCase):
    def test_chain_uses_overlapping_constraints(self):
        # The exact L=2.5 optimum for this slope-5 affine target is 1-(1-2.5/5)^2.
        # Half its centered slope attains the bound; pairwise Lipschitz constraints
        # bound the fitted standard deviation by half the label standard deviation.
        x = np.arange(6.)
        y = np.column_stack((3*x, 4*x))
        graph = LipschitzDesign(x, y, neighbors=2)
        fast = graph.ceiling(2.5, iterations=0)
        tight = graph.ceiling(2.5, iterations=200)
        self.assertEqual(fast["matching_upper"], fast["upper"])
        self.assertGreaterEqual(tight["upper"], .75)
        self.assertLess(tight["upper"], .750001)
        self.assertLess(tight["upper"], fast["upper"]-.1)

    def test_ceiling_dominates_explicit_nonlinear_prediction_at_every_budget(self):
        x = np.arange(-12., 13.)
        y = abs(x) + (np.arange(len(x)) % 3)-1
        # An exact rational SSE/SST ratio, avoiding a floating point score oracle.
        observed = [Fraction(float(v)) for v in y]
        prediction = [abs(Fraction(float(v))) for v in x]
        center = sum(observed)/len(observed)
        sse = sum((y0-f)**2 for y0, f in zip(observed, prediction))
        sst = sum((y0-center)**2 for y0 in observed)
        score = 1 - sse/sst
        for neighbors in (1, 5, 24):
            design = LipschitzDesign(x, y, neighbors=neighbors)
            for iterations in (0, 5, 80):
                result = design.ceiling(1., iterations=iterations)
                self.assertGreaterEqual(Fraction(result["upper"]), score)
                self.assertLessEqual(result["upper"], result["matching_upper"])

    def test_conflicting_duplicates_and_exact_constant_cases(self):
        x = np.array([0., 0., 2., 2.])
        y = np.array([-1., 1., 1., 3.])
        result = lipschitz_ceiling(x, y, 2.)
        # Within-group SSE=4 and total SSE=8; f(0)=0, f(2)=2 is feasible.
        self.assertGreaterEqual(result["upper"], .5)
        self.assertLess(result["upper"], .500001)
        self.assertEqual(lipschitz_ceiling(x, y, 0.)["upper"], 0.)
        self.assertEqual(lipschitz_ceiling(x*0, y, 9.)["upper"], 0.)
        self.assertEqual(lipschitz_ceiling(x, [1,1,2,2], 1.)["upper"], 1.)

    def test_r2_undefined_for_constant_target_and_invalid_budgets(self):
        with self.assertRaises(ValueError):
            lipschitz_ceiling([0, 1], [1, 1], 2)
        for L in (-1., np.nan, np.inf):
            with self.assertRaises(ValueError):
                lipschitz_ceiling([0, 1], [0, 1], L)
        with self.assertRaises(ValueError):
            lipschitz_ceiling([0, 1], [0, 1], 1, neighbors=0)
        with self.assertRaises(ValueError):
            lipschitz_ceiling([0, 1], [0, 1], 1, iterations=-1)
