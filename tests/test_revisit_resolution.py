import numpy as np
import unittest

from src.metrics.revisit._resolution_ceiling import _risks, _stats, revisit_resolution_ceiling


class ResolutionCeilingTest(unittest.TestCase):
    def test_cross_block_risk_equals_explicit_pair_average_and_keeps_unvisited_mass(self):
        groups = np.repeat(np.arange(3), 3)
        leaves = np.array([0, 0, 1, 0, 0, 0, 0, 0, 0])
        values = np.column_stack((np.arange(9), np.arange(9) ** 2))
        reference = np.array([[2., 0.], [0., 1.]])
        moments = _stats(leaves, groups, values, 2)
        for omitted in [None, 1]:
            valid = np.ones(9, dtype=bool) if omitted is None else groups != omitted
            mask = valid & (leaves == 0)
            indices = np.flatnonzero(mask)
            pairs = [(i, j) for i in indices for j in indices if groups[i] < groups[j]]
            risk = np.mean([np.sum((values[i] - values[j])**2)/2 for i, j in pairs])
            expected = risk * mask.sum() / valid.sum()
            upper = expected + np.sum((values[2] - reference[1])**2) / valid.sum()
            np.testing.assert_allclose(_risks(moments, reference, omitted),
                                       [expected, upper, mask.sum() / valid.sum()])


    def test_pilot_tree_selection_and_held_sample_indices_are_separate(self):
        rng = np.random.default_rng(541)
        x = rng.uniform(-1, 1, (4096, 1))
        y = 2*x[:, 0] + rng.normal(0, .5, len(x))
        original = revisit_resolution_ceiling(x, y, block=32)
        revised = y.copy()
        revised[2048:] = rng.normal(size=2048)
        scrambled = revisit_resolution_ceiling(x, revised, block=32)
        for key in ('pilot_profile', 'tree_splits', 'selected_depth', 'fine_depth'):
            assert original[key] == scrambled[key]
        final_pilot_end = original['pilot_block_starts'][-1] + 32
        assert min(original['evaluation_block_starts']) >= final_pilot_end + 32
        assert np.diff(original['evaluation_block_starts']).min() == 64
        assert original['r2_upper'] > scrambled['r2_upper'] + .5
        assert 0 < original['selected_depth'] <= original['fine_depth']
        assert all(p['min_visited_blocks'] >= 4 for p in original['pilot_profile'])
        assert original['radius_rms'] >= original['fine_radius_rms']
        for depth in {original['selected_depth'], original['fine_depth']}:
            profile = original['pilot_profile'][depth]
            leaves = profile['leaves']
            assert len(leaves) == 2**depth
            assert all(leaf['visited_blocks'] >= 4 for leaf in leaves)
            mean_squared = sum(leaf['observations'] * leaf['radius_rms']**2 for leaf in leaves)
            np.testing.assert_allclose(profile['radius_rms']**2, mean_squared / original['n_pilot'])


    def test_no_octave_or_insufficient_independent_visits_abstains(self):
        rng = np.random.default_rng(9)
        y = rng.normal(size=512)
        for x, block, status in [(np.ones(512), 16, 'no_full_refinement'),
                                 (rng.normal(size=512), 64, 'insufficient_time_blocks')]:
            result = revisit_resolution_ceiling(x, y, block=block)
            assert result['status'] == status
            assert result['r2_upper'] == 1
        with self.assertRaises(ValueError):
            revisit_resolution_ceiling(np.ones(3), np.ones(4))


    def test_an_unresolved_deterministic_signal_can_break_the_tail_assumption(self):
        rng = np.random.default_rng(541)
        x = rng.uniform(-1., 1., (4096, 1))
        # The conditional mean determines y exactly, but oscillations are finer
        # than every supported partition on this training sample.
        y = np.sin(2*np.pi*1024*x[:, 0])
        result = revisit_resolution_ceiling(x, y, block=32)
        assert result['status'] == 'ok'
        assert result['selected_depth'] == 0
        assert result['r2_upper'] < .4
        assert result['coarse_depth'] < result['fine_depth']


    def test_unvisited_fine_cells_on_audit_return_full_bound(self):
        # Pilot can separate all 64 states. Every supported audit leaf has hits
        # in just one retained block, so there are no cross-time fine pairs.
        block, n = 16, 2048
        x = np.resize(np.arange(64), n).astype(float)
        y = np.cos(x)
        # Mix deterministic states in each pilot block, independent of time division.
        for i, start in enumerate(range(0, 1024, 2*block)):
            x[start:start+block] = np.arange((i % 4)*16, (i % 4 + 1)*16)
        for i, start in enumerate(range(1024+block, n-block+1, 2*block)):
            x[start:start+block] = 2 * i
        result = revisit_resolution_ceiling(x, y, block=block)
        assert result['fine_depth'] == 6
        assert result['fine_coverage'] == 0.
        assert result['r2_upper'] == 1.
        assert result['status'] == 'no_evaluation_revisits'
