"""Guard optional pose initialization with the unchanged measured objective."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from ego_hand_pipeline import optimization
from ego_hand_pipeline.legacy.optimize_multiview import MultiviewConfig, project_views
from ego_hand_pipeline.legacy.optimizer_observations import observation_inputs
from tests.test_new_optimizer import ToyHand, cameras, packets


class SurfaceToyHand(ToyHand):
    """Expose a deterministic surface driven by the same fixed hand pose."""
    def forward(self, global_orient, hand_pose, *, return_vertices=False):
        result = super().forward(global_orient, hand_pose)
        if return_vertices:
            result['vertices'] = result['joints'][:, torch.arange(778)%21]
        return result


class PoseSeedCandidateTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.model = SurfaceToyHand()
        self.config = MultiviewConfig(threads=1)
        n = 5
        theta = np.zeros((n, 48), np.float32)
        theta[2:, 0] = .45
        wrist = np.tile([0., 0., .6], (n, 1)).astype(np.float32)
        K = np.asarray([[[140., 0, 80.], [0, 140., 60.], [0, 0, 1.]]], np.float32)
        D = np.zeros((1, 4), np.float32)
        R = np.eye(3, dtype=np.float32)[None]
        t = np.zeros((1, 3), np.float32)
        with torch.inference_mode():
            xyz = self.model(torch.zeros((n, 3)), torch.zeros((n, 45)))['joints']+torch.tensor(wrist[:, None])
            target = project_views(xyz, *map(torch.tensor, (K, D, R, t)), projection_kind=[1]).numpy()
        self.data = {'timestamps_ns': np.arange(n, dtype=np.int64)*16_666_667,
            'initial_theta': theta, 'initial_translation_m': wrist,
            'fixed_seed_context_mask': np.asarray([True, True, False, False, False]),
            'K': K, 'D': D, 'R': R, 't': t, 'projection_kind': np.ones(1, np.int8),
            'keypoints': target, 'scores': np.ones((n, 1, 21), np.float32),
            'point_valid_mask': np.ones((n, 1, 21), bool), 'detection_valid': np.ones((n, 1), bool),
            'frame_indices': np.arange(n)[:, None], 'resolution': np.asarray([[160, 120]]),
            'pose_seed_candidates': True, 'camera_ids': ['m02']}

    def result(self, theta=None):
        theta = self.data['initial_theta'].copy() if theta is None else theta.copy()
        inputs = observation_inputs(self.data, self.config)
        return {'theta': theta, 'translation_m': self.data['initial_translation_m'].copy(),
            'frame_status': np.ones(len(theta), np.uint8), 'observed_frame_mask': inputs.measurement_frames.copy(),
            'usable_frame_mask': inputs.usable.copy(), 'input_joint_mask': inputs.input_mask.copy(),
            'optimizer_target_weights': inputs.weights.copy()}

    def fit(self, results):
        legacy = optimization._legacy()[0]
        with mock.patch.object(legacy, 'fit_multiview_sequence', side_effect=results) as solver:
            result = optimization._fit_prepared_window(self.data, self.model, self.config)
        return result, solver

    def test_lower_original_objective_selects_context_seed_without_mutating_inputs(self):
        before = copy.deepcopy(self.data)
        baseline, candidate = self.result(), self.result(np.zeros((5, 48), np.float32))
        result, solver = self.fit([baseline, candidate])
        self.assertIs(result, candidate)
        self.assertEqual(solver.call_count, 2)
        seed = solver.call_args_list[1].args[0]
        np.testing.assert_array_equal(seed['initial_theta'], np.zeros((5, 48)))
        np.testing.assert_array_equal(seed['initial_translation_m'], before['initial_translation_m'])
        for key, value in before.items():
            if isinstance(value, np.ndarray): np.testing.assert_array_equal(self.data[key], value)
        report = result['pose_seed_selection_report']
        self.assertEqual(report['selected'], 'context_theta')
        self.assertTrue(report['context_exact'])
        self.assertTrue(report['same_masks_and_weights'])
        self.assertTrue(report['quality_comparison']['accepted_by_quality'])
        self.assertTrue(report['quality_comparison']['original_loss_checked'])
        self.assertLess(report['candidates']['context_theta']['original_total'], report['candidates']['baseline']['original_total'])
        self.assertEqual(report['candidates']['context_theta']['per_view']['m02']['point_count'], 105)
        self.assertEqual(report['trigger']['low_view_observed_new_frames'], 3)

    def test_smoother_but_higher_original_objective_is_rejected(self):
        # The baseline explains the measured moving hand exactly. A smoother
        # candidate is admissible to quality comparison but explains it worse.
        self.config.temporal_weight = 0.
        baseline = self.result()
        candidate = self.result()
        candidate['theta'][2:, 0] = .1
        with torch.inference_mode():
            theta = torch.tensor(baseline['theta'])
            xyz = self.model(theta[:, :3], theta[:, 3:])['joints']+torch.tensor(baseline['translation_m'][:, None])
            self.data['keypoints'] = project_views(xyz, *[torch.tensor(self.data[k]) for k in ('K', 'D', 'R', 't')],
                projection_kind=[1]).numpy()
        result, _ = self.fit([baseline, candidate])
        self.assertIs(result, baseline)
        report = result['pose_seed_selection_report']
        self.assertTrue(report['quality_comparison']['accepted_by_quality'])
        self.assertTrue(report['quality_comparison']['original_loss_checked'])
        self.assertIn('no strict', report['selection_reason'])

    def test_lower_loss_but_new_local_rotation_acceleration_is_rejected(self):
        self.config.temporal_weight = 0.
        baseline = self.result()
        candidate = self.result(np.zeros((5, 48), np.float32))
        candidate['theta'][3, 3] = .01
        result, solver = self.fit([baseline, candidate])
        self.assertIs(result, baseline)
        self.assertEqual(solver.call_count, 2)
        report = result['pose_seed_selection_report']
        self.assertLess(report['candidates']['context_theta']['original_total'], report['candidates']['baseline']['original_total'])
        # Loss improvement must not bypass the local rotation quality stage.
        self.assertIn('temporal', report['selection_reason'].lower())
        self.assertFalse(report['quality_comparison']['accepted_by_quality'])
        self.assertFalse(report['quality_comparison']['original_loss_checked'])
        regressions = [r['metric'] for r in report['quality_comparison']['regressions']]
        self.assertIn('local_angular_acceleration_rad_s2.mean', regressions)

    def test_untriggered_window_only_runs_the_original_solver(self):
        self.data['pose_seed_minimum_views'] = 1
        baseline = self.result()
        result, solver = self.fit([baseline])
        self.assertIs(result, baseline)
        self.assertEqual(solver.call_count, 1)
        self.assertFalse(result['pose_seed_selection_report']['candidate_attempted'])
        self.assertFalse(result['pose_seed_selection_report']['trigger']['triggered'])

    def test_equal_objective_keeps_baseline(self):
        baseline = self.result()
        result, _ = self.fit([baseline, copy.deepcopy(baseline)])
        self.assertIs(result, baseline)

    def test_missing_pose_changed_context_or_changed_mask_is_rejected(self):
        for corruption in ('missing', 'context', 'mask'):
            with self.subTest(corruption=corruption):
                baseline = self.result()
                candidate = self.result(np.zeros((5, 48), np.float32))
                if corruption == 'missing': candidate['theta'][3] = np.nan
                if corruption == 'context': candidate['translation_m'][0, 0] += .001
                if corruption == 'mask': candidate['input_joint_mask'][3, 0, 2] = False
                result, _ = self.fit([baseline, candidate])
                self.assertIs(result, baseline)
                self.assertEqual(result['pose_seed_selection_report']['selected'], 'baseline')

    def test_candidate_solver_failure_keeps_successful_baseline(self):
        baseline = self.result()
        result, _ = self.fit([baseline, FloatingPointError('candidate failed')])
        self.assertIs(result, baseline)
        self.assertIn('failed', result['pose_seed_selection_report']['selection_reason'])

    def test_disabled_or_no_fixed_context_does_not_run_another_solver(self):
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                self.data['pose_seed_candidates'] = enabled
                self.data['fixed_seed_context_mask'][:] = False
                baseline = self.result()
                result, solver = self.fit([baseline])
                self.assertIs(result, baseline)
                self.assertEqual(solver.call_count, 1)
                self.assertEqual('pose_seed_selection_report' in result, enabled)

    def test_option_reaches_prepared_data_and_reports_reach_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = optimization.WindowOptimizer(cameras(), {'right': 'toy'},
                {'window_frames': 8, 'context_frames': 2, 'iterations': 1, 'outer_steps': 1,
                 'smoothing': False, 'threads': 1, 'progress': False, 'pose_seed_candidates': True},
                Path(directory), model_factory=lambda *args: SurfaceToyHand())
            result = engine.run(packets(18))
            self.assertTrue(engine.seed_selection_reports)
            self.assertEqual(result['pose_seed_selection_reports'], engine.seed_selection_reports)
            self.assertEqual(result['pose_seed_selection_reports'][0]['side'], 'right')


if __name__ == '__main__': unittest.main()
