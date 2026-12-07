"""Independent diagnostic must count excluded targets and missing predictions."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.evaluate_pose_accuracy import (evaluate, motion_summary, paired_comparison,
    sha, selection_mask, rotation_motion_summary)


def fixture(root):
    n = 4
    xyz = np.zeros((n, 1, 21, 3), np.float32)
    xyz[..., 2] = 1.
    xyz[..., 0] = .2
    ns = np.arange(n, dtype=np.int64)*10_000_000
    points = np.tile([20., 0.], (21, 1)).tolist()
    rows = root/'frames.jsonl'
    records = [{'timestamp_ns': int(ns[i]), 'frame_index': i,
        'hands': {'right': {'detected': True, 'keypoints': points, 'point_valid_mask': [True]*21}}}
        for i in range(n)]
    rows.write_text(''.join(json.dumps(row)+'\n' for row in records), encoding='utf-8')
    cal = {'K': [[100,0,0],[0,100,0],[0,0,1]], 'D': [0]*4,
        'T_camera_reference': np.eye(4).tolist(), 'projection_kind': 1}
    meta = {'camera_ids': ['m02'], 'hand_sides': ['right'],
        'camera_manifests': {'m02': {'frames_path': str(rows), 'frames_sha256': sha(rows),
            'resolution': [100,100], 'calibration': cal}}}
    arrays = {'joints_reference_m': xyz, 'theta': np.zeros((n,1,48), np.float32),
        'frame_status': np.ones((n,1), np.uint8), 'timestamps_ns': ns,
        'reference_frame_indices': np.arange(n), 'frame_indices': np.arange(n)[:,None]}
    return {'path': str(root/'manifest.json'), 'manifest_sha256': 'synthetic', 'meta': meta, 'arrays': arrays}


class PoseAccuracyEvaluationTests(unittest.TestCase):
    def test_rotation_metrics_do_not_count_equivalent_axis_angle_branches_as_flicker(self):
        theta = np.zeros((3, 48))
        theta[:, 0] = [0., 2*np.pi, 0.]
        theta[:, 3] = [np.pi-.01, -np.pi+.01, np.pi-.01]
        report = rotation_motion_summary(theta, [0, 10_000_000, 20_000_000], np.ones(3, bool))
        self.assertLess(report['root']['step_deg']['max'], 1e-10)
        self.assertAlmostEqual(report['local15']['per_joint']['index_mcp']['step_deg']['mean'],
            np.rad2deg(.02), places=9)
        self.assertEqual(report['local15']['joint_edges_gt45deg'], 0)

    def test_rotation_metrics_detect_hidden_local_twist_and_report_reference_edges(self):
        theta = np.zeros((2, 48)); theta[1, 5] = np.deg2rad(120.)
        xyz = np.zeros((2, 21, 3))
        report = motion_summary(xyz, [0, 20_000_000], np.ones(2, bool), theta, [253, 254])
        self.assertEqual(report['joint_speed_m_s']['max'], 0.)
        rotations = report['rotations_so3']
        self.assertEqual(rotations['local15']['joint_edges_gt45deg'], 1)
        self.assertEqual(rotations['local15']['joint_edges_gt90deg'], 1)
        worst = rotations['local15']['worst20_joint_edges'][0]
        self.assertEqual([worst['from_reference_frame_index'], worst['to_reference_frame_index']], [253, 254])
        self.assertEqual(worst['mano_rotation_index'], 1)
        self.assertAlmostEqual(worst['step_deg'], 120.)
        self.assertAlmostEqual(worst['angular_speed_rad_s'], np.deg2rad(120.)/.02)

    def test_rotation_metrics_never_bridge_missing_pose_or_long_capture_interval(self):
        theta = np.zeros((5, 48)); theta[1:, 4] = np.deg2rad(150.)
        valid = np.array([True, False, True, True, True])
        ns = [0, 10_000_000, 20_000_000, 220_000_000, 230_000_000]
        report = rotation_motion_summary(theta, ns, valid)
        self.assertEqual(report['consecutive_valid_rotation_edges'], 1)
        self.assertEqual(report['local15']['joint_edges_gt90deg'], 0)
        self.assertEqual(report['local15']['worst20_joint_edges'][0]['from_reference_frame_index'], 3)
    def test_excluded_only_mask_and_inlier_masks_are_equivalent(self):
        mask = np.ones((2,1,1,21), bool)
        excluded = np.zeros_like(mask); excluded[0,0,0,4] = True
        a, _ = selection_mask({'arrays': {'optimizer_excluded_mask': excluded}}, mask)
        b, _ = selection_mask({'arrays': {'optimizer_inlier_mask': ~excluded}}, mask)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(a.sum(), 41)
    def test_excluded_target_remains_in_original_error_and_missing_pose_is_counted(self):
        with tempfile.TemporaryDirectory() as directory:
            result = fixture(Path(directory))
            result['arrays']['joints_reference_m'][1,0,20,0] = .3
            result['arrays']['measurement_mask'] = np.ones((4,1,1,21), bool)
            result['arrays']['measurement_mask'][1,0,0,20] = False
            result['arrays']['joints_reference_m'][3] = np.nan
            result['arrays']['frame_status'][3] = 0
            target = np.tile([20.,0.], (4,1,1,21,1))
            mask = np.ones((4,1,1,21), bool)
            report, _ = evaluate(result, target, mask)
            scopes = report['cameras']['m02']['right']
            self.assertAlmostEqual(scopes['excluded_original_sdk']['all']['mean'], 10., places=4)
            self.assertGreater(scopes['all_original_sdk']['all']['mean'], 0.)
            self.assertEqual(scopes['all_original_sdk']['all']['no_projected_pose_items'], 21)
            self.assertEqual(report['hands']['right']['finite_pose_frames'], 3)

    def test_mismatched_sdk_bytes_cannot_be_compared(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            a = fixture(root)
            b = fixture(root)
            other = root/'other.jsonl'; other.write_text('{}\n')
            b['meta'] = json.loads(json.dumps(b['meta']))
            b['meta']['camera_manifests']['m02'].update(frames_path=str(other), frames_sha256=sha(other))
            with self.assertRaises((ValueError, KeyError)):
                paired_comparison(a, b)

    def test_motion_does_not_bridge_missing_frame(self):
        xyz = np.zeros((4,21,3))
        xyz[:, :, 0] = np.arange(4)[:,None]*.01
        ns = np.arange(4, dtype=np.int64)*10_000_000
        report = motion_summary(xyz, ns, np.array([True,False,True,True]))
        self.assertEqual(report['consecutive_valid_edges'], 1)
        self.assertEqual(report['consecutive_valid_triples'], 0)
        self.assertAlmostEqual(report['wrist_speed_m_s']['mean'], 1.)

    def test_paired_motion_uses_identical_finite_edges_instead_of_hidden_coverage_change(self):
        with tempfile.TemporaryDirectory() as directory:
            result = fixture(Path(directory))
            target = np.tile([20.,0.], (4,1,1,21,1))
            mask = np.ones((4,1,1,21), bool)
            report, _ = evaluate(result, target, mask, common=np.array([[True],[False],[True],[True]]))
            hand = report['hands']['right']
            self.assertEqual(hand['motion']['consecutive_valid_edges'], 3)
            self.assertEqual(hand['motion_common_finite']['consecutive_valid_edges'], 1)
            self.assertEqual(hand['motion_common_finite']['rotations_so3']['consecutive_valid_rotation_edges'], 1)


if __name__ == '__main__':
    unittest.main()
