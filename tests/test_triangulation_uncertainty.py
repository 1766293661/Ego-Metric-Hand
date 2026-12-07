"""Metric uncertainty follows image noise, baseline and camera geometry."""
import unittest

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from ego_hand_pipeline.triangulation_uncertainty import estimate_triangulation_uncertainty


def cameras(baseline=.075, focal=500.):
    return {'K': np.tile([[focal, 0., 320.], [0., focal, 240.], [0., 0., 1.]], (2, 1, 1)),
        'D': np.zeros((2, 4)), 'R': np.tile(np.eye(3), (2, 1, 1)),
        't': np.array([[0., 0., 0.], [-baseline, 0., 0.]]), 'projection_kind': np.ones(2, int)}


class TriangulationUncertaintyTests(unittest.TestCase):
    def test_matches_rectified_stereo_depth_error_and_noise_scaling(self):
        point = np.array([0., 0., .5])
        data = cameras()
        value = estimate_triangulation_uncertainty(point, data, [0, 1])
        expected = np.sqrt(2)*point[2]**2/(500*.075)
        self.assertTrue(value['supported'])
        self.assertAlmostEqual(value['depth_sigma_m'], expected, places=12)
        self.assertEqual(value['depth_reliability'], 1.)
        noisy = estimate_triangulation_uncertainty(point, data, [0, 1], pixel_sigma_px=3.)
        self.assertAlmostEqual(noisy['depth_sigma_m'], value['depth_sigma_m']*3, places=12)
        below_floor = estimate_triangulation_uncertainty(point, data, [0, 1], pixel_sigma_px=.1)
        np.testing.assert_array_equal(below_floor['covariance_m2'], value['covariance_m2'])

    def test_small_baseline_and_farther_depth_increase_uncertainty(self):
        near = estimate_triangulation_uncertainty([0., 0., .5], cameras(), [0, 1])
        far = estimate_triangulation_uncertainty([0., 0., 1.5], cameras(), [0, 1])
        short = estimate_triangulation_uncertainty([0., 0., .5], cameras(.005), [0, 1])
        self.assertAlmostEqual(far['depth_sigma_m'], near['depth_sigma_m']*9, places=12)
        self.assertGreater(short['depth_sigma_m'], far['depth_sigma_m'])
        self.assertLess(short['parallax_deg'], near['parallax_deg'])
        self.assertEqual(short['depth_reliability'], 0.)
        self.assertLess(far['depth_reliability'], near['depth_reliability'])

    def test_metric_scale_changes_covariance_but_not_relative_uncertainty(self):
        data = cameras()
        base = estimate_triangulation_uncertainty([.02, -.03, .5], data, [0, 1])
        data['t'] *= 2
        scaled = estimate_triangulation_uncertainty([.04, -.06, 1.], data, [0, 1])
        np.testing.assert_allclose(scaled['covariance_m2'], np.asarray(base['covariance_m2'])*4, rtol=1e-10)
        self.assertAlmostEqual(scaled['relative_depth_sigma'], base['relative_depth_sigma'], places=12)

    def test_reference_camera_axis_is_coordinate_invariant(self):
        point = np.array([.02, -.03, .5])
        data = cameras()
        original = estimate_triangulation_uncertainty(point, data, [0, 1], reference_view=0)
        Q = Rotation.from_euler('xyz', [.3, -.6, .2]).as_matrix()
        offset = np.array([.2, .1, -.4])
        # X_new = Q X_old + offset, leaving every camera image unchanged.
        data['R'] = data['R']@Q.T
        data['t'] -= np.einsum('vij,j->vi', data['R'], offset)
        transformed = estimate_triangulation_uncertainty(Q@point+offset, data, [0, 1], reference_view=0)
        self.assertAlmostEqual(transformed['depth_m'], original['depth_m'], places=12)
        self.assertAlmostEqual(transformed['depth_sigma_m'], original['depth_sigma_m'], places=12)
        np.testing.assert_allclose(transformed['covariance_m2'], Q@original['covariance_m2']@Q.T, atol=1e-13)

    def test_fisheye_and_brown_projection_jacobians_are_finite(self):
        for kind in (0, 2):
            with self.subTest(kind=kind):
                data = cameras(); data['projection_kind'][:] = kind
                data['D'][:] = [.02, -.005, .0001, .0002]
                result = estimate_triangulation_uncertainty([.1, -.05, .5], data, [0, 1])
                self.assertTrue(result['supported'])
                self.assertTrue(np.isfinite(result['covariance_m2']).all())
                self.assertGreater(result['depth_sigma_m'], 0.)

    def test_residual_noise_proxy_is_explicit_and_never_uses_sdk_handedness(self):
        data = cameras()
        point = np.array([0., 0., .5])
        base = estimate_triangulation_uncertainty(point, data, [0, 1])
        data['observed_pixels'] = np.array([[320., 244.], [245., 244.]])
        snapshot = data['observed_pixels'].copy()
        data['handedness_score'] = .999
        value = estimate_triangulation_uncertainty(point, data, [0, 1])
        self.assertAlmostEqual(value['residual_noise_proxy_px'], 4/np.sqrt(2))
        self.assertAlmostEqual(value['depth_sigma_m'], base['depth_sigma_m']*4/np.sqrt(2))
        self.assertTrue(value['conditional_uncertainty'])
        np.testing.assert_array_equal(snapshot, data['observed_pixels'])
        data['observed_pixels'][1] = np.nan
        self.assertFalse(estimate_triangulation_uncertainty(point, data, [0, 1])['supported'])

    def test_one_view_coincident_centers_and_nonpositive_depth_are_unsupported(self):
        for point, data, views in (([0, 0, .5], cameras(), [0]),
                ([0, 0, .5], cameras(0), [0, 1]),
                ([0, 0, -.5], cameras(), [0, 1]),
                ([0, 0, np.nan], cameras(), [0, 1])):
            with self.subTest(point=point, views=views):
                result = estimate_triangulation_uncertainty(point, data, views)
                self.assertFalse(result['supported'])
                self.assertIsNone(result['covariance_m2'])
                self.assertEqual(result['depth_reliability'], 0.)

    def test_invalid_camera_and_noise_cannot_become_confident_geometry(self):
        data = cameras(); data['R'][1, 0, 0] = 2
        self.assertFalse(estimate_triangulation_uncertainty([0, 0, .5], data, [0, 1])['supported'])
        data = cameras(); data['K'][1, 0, 0] = np.nan
        self.assertFalse(estimate_triangulation_uncertainty([0, 0, .5], data, [0, 1])['supported'])
        for noise in (0., -1., np.nan, [1., 1., 1.]):
            with self.subTest(noise=noise), self.assertRaises(ValueError):
                estimate_triangulation_uncertainty([0, 0, .5], cameras(), [0, 1], pixel_sigma_px=noise)
        with self.assertRaises(ValueError):
            estimate_triangulation_uncertainty([0, 0, .5], cameras(), [0, 0])


if __name__ == '__main__':
    unittest.main()
