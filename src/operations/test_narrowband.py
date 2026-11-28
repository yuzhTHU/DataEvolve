"""Regression checks for a causal, complex cascade exposed as real-valued columns."""

import unittest

import numpy as np

from . import causal_narrowband, node_mean


class NarrowbandTest(unittest.TestCase):
    def test_cascade_matches_steady_initialized_recurrence(self):
        data = np.random.default_rng(20).normal(size=(83, 4)) + [0, 1, 2, 3]
        radius = 2 ** (-1/8)
        pole = radius * np.exp(2j*np.pi/13)
        drive = 1 - radius
        first = data[0] * drive / (1 - pole)
        second = first * drive / (1 - pole)
        expected = []
        for frame in data:
            first = pole * first + drive * frame
            second = pole * second + drive * first
            expected.append(np.r_[second.real, second.imag])

        actual = causal_narrowband(data, 13, 8, stages=2)
        np.testing.assert_allclose(actual, expected, atol=1e-14)
        prefix = causal_narrowband(data[:34], 13, 8, stages=2)
        np.testing.assert_allclose(prefix, actual[:34], atol=1e-14)
        np.testing.assert_allclose(node_mean(data), data.mean(axis=1, keepdims=True))

    def test_constant_and_parameters(self):
        data = np.ones((33, 2))
        filtered = causal_narrowband(data, 32, 16, stages=2)
        np.testing.assert_array_equal(np.diff(filtered, axis=0), 0)
        for period, half_life, stages in [(2, 8, 2), (32, 0, 2), (32, 8, 1.5)]:
            with self.assertRaises(ValueError):
                causal_narrowband(data, period, half_life, stages=stages)
