"""Safety, rotation geometry, support and trigger semantics for seed review."""
import copy
import json
import unittest

import numpy as np
import torch

from ego_hand_pipeline.legacy.optimize_multiview import MultiviewConfig, project_views
from ego_hand_pipeline.legacy.pose_model import axis_angle_to_matrix
from ego_hand_pipeline.pose_candidate_quality import (
    TEMPORAL_METRICS, evaluate_candidate, should_try_context_seed, compare_candidate_quality,
)
from tests.test_new_optimizer import ToyHand


class SurfaceToy(ToyHand):
    def forward(self, global_orient, hand_pose, *, return_vertices=False):
        result = super().forward(global_orient, hand_pose)
        if return_vertices:
            result['vertices'] = result['joints'][:, torch.arange(778)%21]
        return result


class CandidateQualityTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.model = SurfaceToy()
        self.config = MultiviewConfig(threads=1, max_inferred_gap_s=0.)
        self.n = 7
        K = np.tile([[400., 0, 320.], [0, 400., 240.], [0, 0, 1.]], (2, 1, 1)).astype(np.float32)
        D = np.zeros((2, 4), np.float32)
        R = np.tile(np.eye(3), (2, 1, 1)).astype(np.float32)
        t = np.asarray([[0., 0, 0], [-.075, 0, 0]], np.float32)
        theta = np.zeros((self.n, 48), np.float32)
        translation = np.tile([0., 0., .6], (self.n, 1)).astype(np.float32)
        with torch.inference_mode():
            xyz = self.model(torch.tensor(theta[:, :3]), torch.tensor(theta[:, 3:]))['joints']+torch.tensor(translation[:, None])
            pixels = project_views(xyz, *map(torch.tensor, (K, D, R, t)), projection_kind=[1, 1]).numpy()
        self.data = {'timestamps_ns': np.arange(self.n, dtype=np.int64)*20_000_000,
            'K': K, 'D': D, 'R': R, 't': t, 'projection_kind': np.ones(2, np.int8),
            'keypoints': pixels, 'scores': np.ones((self.n, 2, 21), np.float32),
            'point_valid_mask': np.ones((self.n, 2, 21), bool), 'detection_valid': np.ones((self.n, 2), bool),
            'frame_indices': np.tile(np.arange(self.n)[:, None], (1, 2)), 'resolution': np.tile([640, 480], (2, 1)),
            'initial_theta': theta.copy(), 'initial_translation_m': translation.copy(),
            'fixed_seed_context_mask': np.asarray([True, True, False, False, False, False, False])}
        self.result = {'theta': theta, 'translation_m': translation}

    def evaluate(self, result=None):
        return evaluate_candidate(self.data, result or self.result, self.model, self.config)

    def test_stationary_finite_geometry_and_json_safe_unknown_triangulation(self):
        before = copy.deepcopy(self.data)
        self.data['point_valid_mask'][:, 1] = False
        self.data['detection_valid'][:, 1] = False
        quality = self.evaluate()
        self.assertTrue(quality['geometry']['safe'])
        self.assertEqual(quality['geometry']['triangulated_palm']['status'], 'unknown')
        self.assertEqual(quality['temporal']['triple_count'], 5)
        self.assertEqual(quality['temporal']['mesh_acceleration_m_s2']['count'], 5*778)
        self.assertEqual(quality['temporal']['root_angular_acceleration_rad_s2']['p95'], 0.)
        json.dumps(quality, allow_nan=False)
        self.assertTrue(compare_candidate_quality(quality, copy.deepcopy(quality))[0])
        for key in ('keypoints', 'scores', 'initial_theta', 'initial_translation_m'):
            np.testing.assert_array_equal(self.data[key], before[key])

    def test_accepted_view_negative_depth_rejected_but_unobserved_view_not_penalized(self):
        self.data['R'][1] = np.diag([-1., 1., -1.])
        bad = self.evaluate()
        self.assertFalse(bad['geometry']['safe'])
        self.assertGreater(bad['geometry']['nonpositive_depth_points'], 0)
        self.data['point_valid_mask'][:, 1] = False
        self.data['detection_valid'][:, 1] = False
        self.assertTrue(self.evaluate()['geometry']['safe'])

    def test_exact_but_low_parallax_triangulation_is_unknown(self):
        # At .6m, an 8mm stereo baseline has about .76deg parallax. The
        # calibrated points triangulate exactly, but depth is too weak for
        # the >=2deg diagnostic reference. Do not label that as supported.
        self.data['t'][1, 0] = -.008
        with torch.inference_mode():
            theta = torch.tensor(self.result['theta'])
            xyz = self.model(theta[:, :3], theta[:, 3:])['joints']+torch.tensor(self.result['translation_m'][:, None])
            self.data['keypoints'] = project_views(xyz, *[torch.tensor(self.data[k]) for k in ('K', 'D', 'R', 't')],
                projection_kind=[1, 1]).numpy()
        from ego_hand_pipeline.pose_initialization import triangulate_palm
        independent, residual, parallax = triangulate_palm(self.data, max_reprojection_px=4.)
        finite = np.isfinite(independent).all(-1)
        self.assertTrue(finite.any())
        self.assertGreater(parallax[finite].min(), .5)
        self.assertLess(parallax[finite].max(), 2.)
        self.assertLess(residual[finite].max(), .001)
        quality = self.evaluate()
        self.assertTrue(quality['geometry']['safe'])
        reference = quality['geometry']['triangulated_palm']
        self.assertEqual(reference['status'], 'unknown')
        self.assertEqual(reference['supported_points'], 0)
        self.assertEqual(reference['minimum_parallax_deg'], 2.)
        self.assertEqual(reference['maximum_inlier_reprojection_px'], 4.)

    def test_strong_exact_stereo_reference_reports_explicit_geometry_thresholds(self):
        reference = self.evaluate()['geometry']['triangulated_palm']
        self.assertEqual(reference['status'], 'supported')
        self.assertGreater(reference['supported_points'], 0)
        self.assertGreaterEqual(reference['parallax_deg']['p50'], 2.)
        self.assertLessEqual(reference['measurement_reprojection_px']['max'], 4.)
        self.assertEqual(reference['required_palm_joint_indices'], [5, 17])

    def test_nan_gap_breaks_temporal_edges_and_cannot_hide_supported_pose(self):
        self.data['point_valid_mask'][3] = False
        self.data['keypoints'][3] = np.nan
        self.result['theta'][3] = np.nan
        quality = self.evaluate()
        self.assertTrue(quality['geometry']['safe'])
        self.assertEqual(quality['temporal']['edge_count'], 4)
        self.assertEqual(quality['temporal']['triple_count'], 2)
        self.result['theta'][2] = np.nan
        self.assertFalse(self.evaluate()['geometry']['safe'])

    def test_equivalent_axis_angle_branches_have_zero_angular_motion(self):
        self.result['theta'][1::2, 0] = 2*np.pi
        quality = self.evaluate()
        self.assertLess(quality['temporal']['root_angular_velocity_rad_s']['max'], 2e-5)
        # Native AA numerical branches must also not trigger an extra seed.
        self.data['initial_theta'][2:, 0] = 2*np.pi
        self.assertFalse(should_try_context_seed(self.data, self.model, self.config)[0])

    def test_timestamps_scale_speed_and_acceleration_with_correct_units(self):
        self.result['theta'][:, 0] = np.square(np.arange(self.n))*.001
        quality = self.evaluate()
        self.data['timestamps_ns'] *= 2
        slower = self.evaluate()
        self.assertAlmostEqual(quality['temporal']['root_angular_velocity_rad_s']['mean'],
            slower['temporal']['root_angular_velocity_rad_s']['mean']*2, places=8)
        self.assertAlmostEqual(quality['temporal']['root_angular_acceleration_rad_s2']['mean'],
            slower['temporal']['root_angular_acceleration_rad_s2']['mean']*4, places=8)

    def test_tradeoff_or_support_change_rejected_before_loss_is_considered(self):
        quality = self.evaluate()
        for key in TEMPORAL_METRICS:
            changed = copy.deepcopy(quality)
            changed['temporal'][key]['p95'] += .001
            ok, reason, report = compare_candidate_quality(quality, changed)
            self.assertFalse(ok)
            self.assertIn('trades', reason)
            self.assertEqual(report['regressions'][0]['metric'], key+'.p95')
        changed = copy.deepcopy(quality)
        changed['temporal']['support_signature_sha256'] = 'different'
        self.assertFalse(compare_candidate_quality(quality, changed)[0])
        changed = copy.deepcopy(quality)
        changed['temporal']['root_speed_above_sigma_count'] += 1
        self.assertFalse(compare_candidate_quality(quality, changed)[0])

    def test_roundoff_only_regression_is_allowed(self):
        quality = self.evaluate()
        changed = copy.deepcopy(quality)
        changed['temporal']['root_angular_acceleration_rad_s2']['mean'] += 1e-8
        self.assertTrue(compare_candidate_quality(quality, changed)[0])

    def test_trigger_rotation_or_measured_views_or_identity_without_using_point_confidence(self):
        self.assertFalse(should_try_context_seed(self.data, self.model, self.config)[0])
        self.data['initial_theta'][2:, 1] = np.deg2rad(61.)
        triggered, report = should_try_context_seed(self.data, self.model, self.config)
        self.assertTrue(triggered)
        self.assertIn('root_seed_rotation_gap', report['reasons'])
        self.data['initial_theta'][:] = 0.
        self.data['point_valid_mask'][2:, 1] = False
        self.data['detection_valid'][2:, 1] = False
        self.assertIn('few_measured_views', should_try_context_seed(self.data, self.model, self.config)[1]['reasons'])
        self.data['point_valid_mask'][:] = True
        self.data['detection_valid'][:] = True
        original_scores = self.data['scores'].copy()
        self.data['sdk_handedness_scores'] = np.full((self.n, 2), .7)
        self.assertIn('identity_uncertain_or_low_handedness_score', should_try_context_seed(self.data, self.model, self.config)[1]['reasons'])
        np.testing.assert_array_equal(self.data['scores'], original_scores)
        self.data.pop('sdk_handedness_scores')
        self.data['hand_identity_uncertain'] = True
        self.assertTrue(should_try_context_seed(self.data, self.model, self.config)[0])

    def test_empty_reference_frames_do_not_trigger_few_measured_views(self):
        self.data['point_valid_mask'][3] = False
        self.data['keypoints'][3] = np.nan
        triggered, report = should_try_context_seed(self.data, self.model, self.config)
        self.assertFalse(triggered)
        self.assertEqual(report['low_view_observed_new_frames'], 0)
        self.data['fixed_seed_context_mask'][:] = False
        self.data['hand_identity_uncertain'] = True
        self.assertFalse(should_try_context_seed(self.data, self.model, self.config)[0])


if __name__ == '__main__': unittest.main()
