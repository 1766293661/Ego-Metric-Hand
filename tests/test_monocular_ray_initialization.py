"""Metric mono seeds from rays: known geometry, missing data and outliers."""
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
import torch

from ego_hand_pipeline.monocular_ray_initialization import initialize_from_monocular_rays, PALM


class MetricPalm(torch.nn.Module):
    def __init__(self, scale=1.2, left=False):
        super().__init__()
        self.register_buffer('betas', torch.zeros((1, 10)))
        self.register_buffer('scale', torch.tensor(scale))
        self.register_buffer('prior_pose_mean', torch.zeros(45))
        base = torch.zeros((21, 3))
        base[PALM] = torch.tensor([[0., 0., 0.], [.028, .075, .004],
            [.005, .081, -.002], [-.017, .076, .001], [-.039, .060, .004]])
        if left:
            base[:, 0] *= -1
        self.register_buffer('base', base)

    def forward(self, orient, fingers):
        return {'joints': (self.base*self.scale)[None].expand(len(orient), -1, -1)}


class MonocularRayInitializationTests(unittest.TestCase):
    def fixture(self, *, left=False, fisheye=False, external_reference=False, thin=False):
        model = MetricPalm(left=left)
        if thin:
            model.base[PALM] = torch.tensor([[0., 0., 0.], [-.032, .060, .002],
                [-.010, .070, .005], [.013, .066, .003], [.033, .052, -.002]])
        n = 8
        rotation_camera = Rotation.from_euler('xyz', [20., -25., 40.], degrees=True).as_matrix()
        shift_camera = np.c_[np.linspace(.02, .04, n), np.linspace(-.03, -.02, n), np.linspace(.35, .8, n)]
        R = Rotation.from_euler('y', .3).as_matrix() if external_reference else np.eye(3)
        camera_t = np.array([.05, -.01, .02]) if external_reference else np.zeros(3)
        rotation_reference = R.T@rotation_camera
        shift_reference = (shift_camera-camera_t)@R
        native = (model.base*model.scale).numpy()
        xyz = native[None]@rotation_camera.T+shift_camera[:, None]
        K = np.asarray([[600., 0., 320.], [0., 610., 240.], [0., 0., 1.]])
        D = np.array([.03, -.01, .001, 0.]) if fisheye else np.zeros(4)
        if fisheye:
            pixels = np.asarray([cv2.fisheye.projectPoints(row[None].astype(float),
                np.zeros(3), np.zeros(3), K, D)[0].reshape(21, 2) for row in xyz])
        else:
            projected = xyz@K.T
            pixels = projected[..., :2]/projected[..., 2:]
        valid = np.zeros((n, 1, 21), bool); valid[:, :, PALM] = True
        data = {'keypoints': pixels[:, None], 'point_valid_mask': valid,
            'K': K[None], 'D': D[None], 'R': R[None], 't': camera_t[None],
            'projection_kind': np.array([0 if fisheye else 1]),
            'frame_indices': np.arange(n)[:, None], 'detection_valid': np.ones((n, 1), bool)}
        theta = np.zeros((n, 48), np.float32); theta[:, 3:] = .012
        fallback = np.tile([0., 0., .6], (n, 1)).astype(np.float32)
        return model, data, theta, fallback, rotation_reference, shift_reference

    def test_recovers_metric_depth_and_orientation_from_wrong_fixed_depth(self):
        for left, fisheye, external in ((False, False, False), (True, False, True), (False, True, True)):
            with self.subTest(left=left, fisheye=fisheye, external=external):
                model, data, theta, fallback, rotation, truth = self.fixture(
                    left=left, fisheye=fisheye, external_reference=external)
                original_pixels = data['keypoints'].copy()
                beta, scale = model.betas.clone(), model.scale.clone()
                result, wrist, report = initialize_from_monocular_rays(data, model, theta, fallback)
                self.assertEqual(report['accepted_frames'], len(theta))
                np.testing.assert_allclose(wrist, truth, atol=2e-6)
                np.testing.assert_allclose(Rotation.from_rotvec(result[:, :3]).as_matrix(),
                    np.tile(rotation, (len(theta), 1, 1)), atol=2e-5)
                np.testing.assert_array_equal(result[:, 3:], theta[:, 3:])
                np.testing.assert_array_equal(data['keypoints'], original_pixels)
                np.testing.assert_array_equal(fallback, np.tile([0., 0., .6], (len(theta), 1)).astype(np.float32))
                self.assertTrue(torch.equal(model.betas, beta)); self.assertTrue(torch.equal(model.scale, scale))
                self.assertFalse(report['new_2d_observations_created'])
                self.assertFalse(report['monocular_ambiguity_resolved'])
                self.assertGreater(report['ray_pair_count'], 0)

    def test_fixed_context_and_unsupported_frames_are_preserved_without_filling(self):
        model, data, theta, fallback, rotation, truth = self.fixture()
        fixed = np.zeros(len(theta), bool); fixed[0] = True
        data['fixed_seed_context_mask'] = fixed
        theta[0, :3] = Rotation.from_matrix(rotation).as_rotvec()
        theta[0, 3:] = .123
        fallback[0] = truth[0]
        data['point_valid_mask'][1] = False
        data['keypoints'][1] = np.nan
        data['point_valid_mask'][2, 0, PALM[2:]] = False
        before_theta, before_t = theta.copy(), fallback.copy()
        result, wrist, report = initialize_from_monocular_rays(data, model, theta, fallback)
        np.testing.assert_array_equal(result[:3], before_theta[:3])
        np.testing.assert_array_equal(wrist[:3], before_t[:3])
        np.testing.assert_array_equal(theta, before_theta)
        np.testing.assert_array_equal(fallback, before_t)
        self.assertTrue(np.isnan(data['keypoints'][1]).all())
        self.assertEqual(report['fixed_context_frames'], 1)
        self.assertEqual(report['accepted_frames'], 5)

    def test_thin_metric_palm_refines_the_pnp_hypothesis_before_depth_fitting(self):
        model, data, theta, fallback, rotation, truth = self.fixture(thin=True)
        result, wrist, report = initialize_from_monocular_rays(data, model, theta, fallback)
        self.assertEqual(report['accepted_frames'], len(theta))
        np.testing.assert_allclose(wrist, truth, atol=3e-6)
        np.testing.assert_allclose(Rotation.from_rotvec(result[:, :3]).as_matrix(),
            np.tile(rotation, (len(theta), 1, 1)), atol=2e-5)

    def test_small_pixel_noise_has_bounded_metric_error_and_no_depth_bound_clamping(self):
        model, data, theta, fallback, _, truth = self.fixture()
        data['keypoints'][:, 0, PALM] += np.random.default_rng(17).normal(0., .15, (len(theta), 5, 2))
        _, wrist, report = initialize_from_monocular_rays(data, model, theta, fallback)
        self.assertEqual(report['accepted_frames'], len(theta))
        self.assertLess(float(np.median(np.linalg.norm(wrist-truth, axis=-1))), .015)
        self.assertLess(report['palm_reprojection_median_px'], .5)
        result, wrist, report = initialize_from_monocular_rays(data, model, theta, fallback, max_depth_m=.2)
        np.testing.assert_array_equal(result, theta); np.testing.assert_array_equal(wrist, fallback)
        self.assertEqual(report['accepted_frames'], 0)

    def test_one_outlying_knuckle_is_excluded_by_current_frame_consensus(self):
        model, data, theta, fallback, _, truth = self.fixture()
        data['keypoints'][:, 0, 9] += [100., -90.]
        original = data['keypoints'].copy()
        result, wrist, report = initialize_from_monocular_rays(data, model, theta, fallback)
        self.assertEqual(report['accepted_frames'], len(theta))
        np.testing.assert_allclose(wrist, truth, atol=3e-5)
        np.testing.assert_array_equal(data['keypoints'], original)
        self.assertEqual(report['ray_pair_count'], len(theta)*6)

    def test_rejected_depth_keeps_a_coherent_palm_seed_instead_of_neutral_flips(self):
        model, data, theta, fallback, rotation, truth = self.fixture()
        calls = []
        def alternating_failure(*args, **kwargs):
            fit = least_squares(*args, **kwargs)
            calls.append(None)
            fit.success = len(calls) % 2 == 1
            return fit
        with patch('ego_hand_pipeline.monocular_ray_initialization.least_squares',
                   side_effect=alternating_failure):
            result, wrist, report = initialize_from_monocular_rays(data, model, theta, fallback)
        self.assertEqual(report['rotation_frames'], len(theta))
        self.assertEqual(report['translation_frames'], len(theta)//2)
        self.assertEqual(report['rotation_frame_indices'], list(range(len(theta))))
        self.assertEqual(report['translation_frame_indices'], list(range(0, len(theta), 2)))
        np.testing.assert_allclose(Rotation.from_rotvec(result[:, :3]).as_matrix(),
            np.tile(rotation, (len(theta), 1, 1)), atol=2e-5)
        np.testing.assert_array_equal(wrist[1::2], fallback[1::2])
        np.testing.assert_allclose(wrist[::2], truth[::2], atol=2e-6)

    def test_fixed_context_anchors_a_contradictory_planar_candidate_branch(self):
        model, data, theta, fallback, rotation, _ = self.fixture()
        data['fixed_seed_context_mask'] = np.zeros(len(theta), bool)
        data['fixed_seed_context_mask'][0] = True
        theta[0, :3] = Rotation.from_matrix(rotation).as_rotvec()
        opposite = rotation@Rotation.from_euler('y', 170., degrees=True).as_matrix()
        def contradictory(source, target, rays, K, D, kind, limit):
            return [{'rotation': opposite, 'wrist': np.array([0., 0., .5]),
                'inliers': np.ones(len(source), bool), 'count': len(source), 'error': .1}]
        with patch('ego_hand_pipeline.monocular_ray_initialization._palm_candidates',
                   side_effect=contradictory):
            result, _, report = initialize_from_monocular_rays(data, model, theta, fallback)
        np.testing.assert_allclose(Rotation.from_rotvec(result[:, :3]).as_matrix(),
            np.tile(rotation, (len(theta), 1, 1)), atol=2e-5)
        np.testing.assert_array_equal(result[0], theta[0])
        self.assertTrue(report['context_orientation_anchor_used'])
        self.assertEqual(report['context_compatible_candidate_frames'], 0)

    def test_collapsed_or_missing_detection_preserves_fallback(self):
        model, data, theta, fallback, _, _ = self.fixture()
        data['keypoints'][0, 0, PALM] = [200., 200.]
        data['detection_valid'][1] = False
        data['frame_indices'][2] = -1
        data['observation_weight'] = np.ones((len(theta), 1, 21))
        data['observation_weight'][3] = 0
        result, wrist, report = initialize_from_monocular_rays(data, model, theta, fallback)
        np.testing.assert_array_equal(result[:4], theta[:4])
        np.testing.assert_array_equal(wrist[:4], fallback[:4])
        self.assertEqual(report['accepted_frames'], 4)

    def test_no_supported_palm_and_multiple_cameras_are_honest_fallbacks(self):
        model, data, theta, fallback, _, _ = self.fixture()
        data['point_valid_mask'][:] = False
        result, wrist, report = initialize_from_monocular_rays(data, model, theta, fallback)
        np.testing.assert_array_equal(result, theta); np.testing.assert_array_equal(wrist, fallback)
        self.assertEqual(report['accepted_frames'], 0)
        self.assertIn('fallback', report)
        data['keypoints'] = np.repeat(data['keypoints'], 2, axis=1)
        with self.assertRaisesRegex(ValueError, 'one view'):
            initialize_from_monocular_rays(data, model, theta, fallback)


if __name__ == '__main__':
    unittest.main()
