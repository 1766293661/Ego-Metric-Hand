"""Regression checks for interior-only metric and SO(3) pose interpolation."""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from ego_hand_pipeline.legacy.pose_interpolation import interpolate_pose_sequence


class PoseInterpolationTests(unittest.TestCase):
    def test_interior_cubic_translation_preserves_anchors_and_missing_edges(self):
        times = np.arange(7, dtype=float)/2
        theta = np.full((7, 48), np.nan)
        translation = np.full((7, 3), np.nan)
        sources = np.array([1, 3, 5])
        theta[sources] = np.arange(48)*.001
        translation[sources] = [[0, 0, .5], [1, 2, .7], [0, 0, .5]]
        result = interpolate_pose_sequence(times, theta, translation, np.isfinite(theta).all(axis=1))
        np.testing.assert_array_equal(result['source_mask'], [False, True, False, True, False, True, False])
        np.testing.assert_array_equal(result['valid_mask'], [False, True, True, True, True, True, False])
        np.testing.assert_array_equal(result['interpolated_mask'], [False, False, True, False, True, False, False])
        np.testing.assert_array_equal(result['theta'][sources], theta[sources])
        np.testing.assert_array_equal(result['translation_m'][sources], translation[sources])
        self.assertAlmostEqual(result['translation_m'][2, 0], .6875)
        self.assertTrue(np.isnan(result['theta'][[0, 6]]).all())
        self.assertTrue(np.isnan(result['translation_m'][[0, 6]]).all())

    def test_rotation_crosses_pi_on_shortest_arc_for_all_mano_joints(self):
        theta = np.full((3, 48), np.nan)
        first = np.tile([0, 0, np.deg2rad(170)], 16)
        last = np.tile([0, 0, np.deg2rad(-170)], 16)
        theta[[0, 2]] = [first, last]
        translation = np.array([[0, 0, .5], [np.nan]*3, [0, 0, .7]])
        result = interpolate_pose_sequence([0, .25, 1], theta, translation, [True, False, True])
        angles = np.rad2deg(result['theta'][1].reshape(16, 3)[:, 2])
        np.testing.assert_allclose(angles, 175, atol=1e-10)
        for i in range(16):
            middle = Rotation.from_rotvec(result['theta'][1, i*3:(i+1)*3])
            start = Rotation.from_rotvec(first[i*3:(i+1)*3])
            self.assertAlmostEqual((start.inv()*middle).magnitude(), np.deg2rad(5))
        np.testing.assert_array_equal(result['theta'][[0, 2]], theta[[0, 2]])

    def test_zero_or_single_source_never_spreads_to_other_frames(self):
        theta, translation = np.zeros((5, 48)), np.zeros((5, 3))
        empty = interpolate_pose_sequence(np.arange(5), theta, translation, [False]*5)
        self.assertTrue(np.isnan(empty['theta']).all())
        self.assertFalse(empty['valid_mask'].any())
        single = interpolate_pose_sequence(np.arange(5), theta, translation, [False, False, True, False, False])
        np.testing.assert_array_equal(single['valid_mask'], [False, False, True, False, False])
        self.assertFalse(single['interpolated_mask'].any())
        self.assertTrue(np.isnan(single['translation_m'][[0, 1, 3, 4]]).all())

    def test_invalid_marked_anchor_and_repeated_times_are_rejected(self):
        theta, translation = np.zeros((3, 48)), np.zeros((3, 3))
        theta[1, 4] = np.nan
        result = interpolate_pose_sequence([0, 1, 2], theta, translation, [False, True, False])
        self.assertFalse(result['source_mask'].any())
        with self.assertRaises(ValueError):
            interpolate_pose_sequence([0, 1, 1], theta, translation, [True]*3)


if __name__ == '__main__':
    unittest.main()
