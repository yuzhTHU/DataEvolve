"""Check multiscale finite-design certificates with independent optimizations."""
import unittest

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import pdist

from playground.legacy.revisit import audit_witness, epsilon_ceiling


class EpsilonCeilingTest(unittest.TestCase):
    def test_staircase_against_full_primal(self):
        def modulus(d):
            return np.select([d == 0, d <= .85, d <= 1.65], [0., .24, .38], default=np.inf)

        rng = np.random.default_rng(1234)
        for n, dimension in [(7, 1), (10, 2)]:
            with self.subTest(dimension=dimension):
                x = rng.normal(size=(n, 2))
                y = rng.normal(size=(n, dimension))
                bounds = modulus(pdist(x))
                finite = np.isfinite(bounds)

                def constraints(z):
                    return bounds[finite]**2 - pdist(z.reshape(y.shape), "sqeuclidean")[finite]

                optimum = minimize(
                    lambda z: np.sum((z.reshape(y.shape)-y)**2), np.zeros(y.size),
                    method="SLSQP", constraints=[{"type": "ineq", "fun": constraints}],
                    options={"ftol": 1e-12, "maxiter": 300},
                )
                self.assertTrue(optimum.success, optimum.message)
                exact = 1 - optimum.fun/np.sum((y-y.mean(axis=0))**2)
                interval = epsilon_ceiling(x, y, modulus)
                self.assertLessEqual(interval["lower"], exact + 1e-7)
                self.assertGreaterEqual(interval["upper"], exact - 1e-7)
                self.assertLess(interval["solver_gap"], 1e-4)

    def test_zero_infinite_and_duplicate_pairs(self):
        x = np.array([0., 0., 1., 1.])
        y = np.array([-1., 1., 1., 3.])
        # Within-state SSE is four and total SSE is eight.
        for budget, expected, finite, bad in [(0., 0., 6, 4), (2., .5, 6, 0), (np.inf, .5, 2, 0)]:
            with self.subTest(budget=budget):
                def modulus(d):
                    return np.where(d == 0, 0., budget)

                interval = epsilon_ceiling(x, y, modulus)
                self.assertLessEqual(interval["lower"], expected + 1e-9)
                self.assertGreaterEqual(interval["upper"], expected - 1e-9)
                self.assertLess(interval["solver_gap"], 1e-6)
                audit = audit_witness(x, x, modulus)
                self.assertEqual(audit["finite_constraint_pairs"], finite)
                self.assertEqual(audit["witness_violations"], bad)

    def test_refined_interval_for_two_states_and_replicates(self):
        from playground.legacy.revisit import refine_ceiling

        # The endpoints are 10 units apart. To leave a jump of 4, both move by 3.
        x = [0., 1.]
        y = [[-3., -4.], [3., 4.]]
        trivial = {"lower": 0., "upper": 1.}
        ref = refine_ceiling(x, y, lambda d: np.broadcast_to(4., d.shape), trivial)
        optimum = 1 - 18/50
        self.assertLessEqual(ref["lower"], optimum)
        self.assertGreaterEqual(ref["upper"], optimum)
        self.assertLess(ref["solver_gap"], 3e-9)
        # For unrestricted different states, duplicate inputs still share one output.
        ref = refine_ceiling([0, 0, 1, 1], [-1, 1, 1, 3], lambda d: np.inf, trivial)
        self.assertAlmostEqual(ref["lower"], .5, places=8)
        self.assertAlmostEqual(ref["upper"], .5, places=8)
