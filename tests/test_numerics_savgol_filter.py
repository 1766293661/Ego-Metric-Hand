"""Behavioral checks for position smoothing without observation filling."""

import unittest

import numpy as np

from ego_hand_pipeline.legacy.savgol_filter import smooth_positions


class SavgolFilterTests(unittest.TestCase):
    def trajectory(self, count):
        times = np.arange(count)/60
        curve = np.stack([.2+.02*times, -.1+.03*times**2, .6+.01*times], axis=-1)
        return np.stack([curve, curve+np.array([.03,.02,0]), curve+np.array([.05,.04,.01])], axis=1)

    def test_quadratic_motion_including_real_endpoints_is_preserved(self):
        joints = self.trajectory(51)
        result = smooth_positions(joints, timestamps=np.arange(51)/60)
        np.testing.assert_allclose(result.joints_m, joints, rtol=0, atol=2e-14)
        self.assertTrue(result.covered.all())
        self.assertEqual(result.metadata['method'], 'Savitzky-Golay')
        self.assertEqual(result.metadata['boundary_mode'], 'interp')

    def test_high_frequency_noise_is_reduced_without_motion_delay(self):
        clean = self.trajectory(121)
        alternating = (-1.)**np.arange(121)*.006
        noisy = clean+alternating[:,None,None]
        filtered = smooth_positions(noisy).joints_m
        before = np.sqrt(np.mean((noisy[3:-3]-clean[3:-3])**2))
        after = np.sqrt(np.mean((filtered[3:-3]-clean[3:-3])**2))
        self.assertLess(after, before*.3)
        # The trend and center times remain unchanged; there is no causal lag.
        np.testing.assert_allclose((filtered[59]+filtered[60])/2,
                                   (clean[59]+clean[60])/2, atol=3e-6)
        self.assertGreater(np.max(abs(filtered[:,0]-noisy[:,0])), .001)

    def test_optional_relative_mode_preserves_wrist_exactly(self):
        joints = self.trajectory(31)
        joints[:,0] += ((-1.)**np.arange(31)*.01)[:,None]
        result = smooth_positions(joints, root_index=0)
        np.testing.assert_array_equal(result.joints_m[:,0], joints[:,0])
        self.assertTrue(result.covered.all())
        self.assertGreater(np.max(abs(result.joints_m[:,1]-joints[:,1])), .001)

    def test_missing_edges_and_internal_hole_remain_nan_and_separate_runs(self):
        joints = self.trajectory(35)
        valid = np.ones(35, dtype=bool)
        valid[:2] = valid[-2:] = False
        valid[17] = False
        first = smooth_positions(joints, valid)
        changed = joints.copy()
        changed[17:] += 100
        second = smooth_positions(changed, valid)
        self.assertTrue(np.isnan(first.joints_m[~valid]).all())
        np.testing.assert_array_equal(first.covered, valid)
        np.testing.assert_array_equal(first.joints_m[:17], second.joints_m[:17])
        self.assertEqual(len(first.metadata['segments']), 2)

    def test_nonfinite_coordinate_invalidates_pose_without_spreading(self):
        joints = self.trajectory(25)
        joints[12,1,0] = np.nan
        result = smooth_positions(joints)
        self.assertTrue(np.isnan(result.joints_m[12]).all())
        self.assertFalse(result.covered[12])
        self.assertTrue(np.isfinite(result.joints_m[:12]).all())
        self.assertTrue(np.isfinite(result.joints_m[13:]).all())

    def test_short_run_uses_largest_legal_odd_window_or_remains_unchanged(self):
        result = smooth_positions(self.trajectory(6))
        self.assertTrue(result.covered.all())
        self.assertEqual(result.metadata['segments'][0]['window_length'], 5)
        short = self.trajectory(4)
        result = smooth_positions(short)
        np.testing.assert_array_equal(result.joints_m, short)
        self.assertFalse(result.covered.any())

    def test_timestamp_gap_splits_filter_context_and_retains_both_boundary_poses(self):
        joints = self.trajectory(30)
        times = 1_796_000_000_000_000_000+np.arange(30,dtype=np.int64)*16_666_667
        times[15:] += 1_000_000_000
        result = smooth_positions(joints, timestamps=times)
        changed = joints.copy()
        changed[15:] += 100
        other = smooth_positions(changed, timestamps=times)
        np.testing.assert_array_equal(result.joints_m[:15], other.joints_m[:15])
        self.assertTrue(result.covered.all())
        self.assertEqual(result.metadata['timestamp_split_after_indices'], [14])
        self.assertEqual(len(result.metadata['segments']), 2)

    def test_input_validation(self):
        joints = self.trajectory(10)
        for kwargs in [dict(window_length=6), dict(window_length=3, polyorder=2),
                       dict(polyorder=-1), dict(root_index=3), dict(root_index=.5),
                       dict(cadence_tolerance=0), dict(cadence_tolerance=np.nan),
                       dict(valid=np.ones(9)), dict(timestamps=np.zeros(10)),
                       dict(timestamps=np.arange(9)),dict(window_length=True)]:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):smooth_positions(joints, **kwargs)
        with self.assertRaises(ValueError):smooth_positions(np.zeros((10,3)))


if __name__ == '__main__':unittest.main()
