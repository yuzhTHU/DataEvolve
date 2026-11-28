"""Regression for roundoff ties in Fourier-surrogate rank tests."""

import unittest

import numpy as np

from .information import spectral_entropy
from .surrogates import surrogate_test


class FourierNullTest(unittest.TestCase):
    def test_preserved_spectral_entropy_is_tied_in_both_tails(self):
        x = np.random.default_rng(150).normal(size=(63, 3))
        for tail in ("less", "greater"):
            with self.subTest(tail=tail):
                result = surrogate_test(x, spectral_entropy, alternative=tail)
                np.testing.assert_allclose(result["surrogates"], result["observed"], rtol=1e-14)
                self.assertEqual(result["pvalue"], 1.0)
