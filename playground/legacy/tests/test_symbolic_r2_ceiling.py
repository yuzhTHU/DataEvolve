from fractions import Fraction
import unittest

import numpy as np

from playground.legacy.revisit import symbolic_r2_ceiling
from playground.legacy.revisit._grammar_ceiling import grammar_ceiling


class SymbolicCeilingTests(unittest.TestCase):
    def test_leaf_allocation_eliminates_impossible_linear_combination(self):
        x = np.array([[-1,-1], [-1,1], [1,-1], [1,1]])
        y = x.sum(axis=1)
        fit = grammar_ceiling(x, y, maxsize=1, degree_ablation=True)
        self.assertEqual(fit["degree_only_upper"], 1)
        self.assertEqual(fit["upper"], .5)  # the variable x₁ alone attains this
        self.assertEqual(symbolic_r2_ceiling(x,y)["upper"], 1)

    def test_rank_deficient_noisy_design_known_oracle(self):
        u = np.repeat([-1.,1.], 2)
        x = np.column_stack([u,2*u])
        y = 2*u + np.tile([-1.,1.],2)
        r = symbolic_r2_ceiling(x,y,arithmetic_tree_nodes=15)
        exact = Fraction(4,5)
        self.assertGreaterEqual(Fraction(r["upper"]),exact)
        self.assertLessEqual(Fraction(r["constructive_lower"]),exact)
        self.assertAlmostEqual(r["upper"],r["constructive_lower"],places=14)
        self.assertAlmostEqual(symbolic_r2_ceiling(x,y)["upper"],.8)

    def test_two_outputs_can_use_different_budgets(self):
        x = np.array([(a,b) for a in range(5) for b in range(5)])
        y = x**2
        r = grammar_ceiling(x,y,maxsize=3)
        self.assertEqual(r["upper"],1)
        self.assertEqual(r["best_x_leaf_allocations"],[2,0])
        both = symbolic_r2_ceiling(x,y,arithmetic_tree_nodes=3,lipschitz=0)
        self.assertEqual(both["upper"],0)
        self.assertNotIn("constructive_lower",both)

    def test_default_budget_orthogonal_degree_eight_signal(self):
        # On an equally weighted 9-by-9 grid this fourth difference repeated
        # twice annihilates all monomials of degree <8 (binomial identity).
        from math import comb
        x = np.array([(a,b) for a in range(9) for b in range(9)])
        values = np.array([(-1)**j*comb(8,j) for j in range(9)])
        y = values[x[:,0]] + values[x[:,1]]
        r = grammar_ceiling(x,y,degree_ablation=True)
        self.assertEqual(r["degree_only_upper"],1)
        self.assertEqual(r["upper"],.5)

    def test_exported_lower_formula_on_shifted_inputs(self):
        x = np.array([(i/4+3,j/2-5) for i in range(6) for j in range(5)])
        y = 2 + x[:,0]*.5 + x[:,0]*x[:,1]/8
        r = grammar_ceiling(x,y,constructive_lower=True)
        self.assertEqual(r["constructive_lower"], 1)
        coefficients = {tuple(t["powers"]): Fraction(t["rational"]) for t in r["witness_coefficients"][0]}
        self.assertEqual(coefficients,{(0,0): 2,(1,0): Fraction(1,2),(1,1): Fraction(1,8)})

    def test_constant_variance_is_undefined(self):
        with self.assertRaises(ValueError):
            symbolic_r2_ceiling([1.,2.],[0.,0.])
