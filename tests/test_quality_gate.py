"""Portable observability decisions from synthetic current-frame evidence."""
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from ego_hand_pipeline.quality_gate import evaluate_2d_quality


def skeleton():
    points = np.zeros((21, 3)); points[:, 2] = .6
    points[0, :2] = [0, .045]
    for finger, first in enumerate((1, 5, 9, 13, 17)):
        for offset in range(4):
            points[first+offset, :2] = [-.04+finger*.018, .018-offset*.016]
    return points


def camera(offset=0):
    T = np.eye(4); T[0, 3] = offset
    return {'K': [[600., 0., 320.], [0., 600., 240.], [0., 0., 1.]],
            'D': [0., 0., 0., 0.], 'T_camera_reference': T.tolist(),
            'distortion_model': 'none', 'resolution': [640, 480], 'projection_kind': 1}


def observed(calibration, side='right', *, predicted=False):
    xyz = skeleton(); xyz[:, 0] += -.1 if side == 'left' else .1
    xyz += np.asarray(calibration['T_camera_reference'])[:3, 3]
    projected = xyz@np.asarray(calibration['K']).T
    xy = projected[:, :2]/projected[:, 2:]
    return {'observed': True, 'detected': True, 'hand_detected': True,
        'predicted': predicted, 'is_prediction': predicted,
        'keypoints': xy.tolist(), 'point_valid_mask': [True]*21,
        'handedness_score': .01, 'scores': [None]*21}


class QualityGateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def manifests(self, *, count=20, views=1, sides=('right',), valid=None, mutate=None,
                  native_stamps=None, resolution=(640, 480)):
        results = []
        for view in range(views):
            cam = f'camera{view}'; cal = camera(-view*.06)
            stamps = list(range(count)) if native_stamps is None else native_stamps[view]
            rows = []
            for native, capture in enumerate(stamps):
                hands = {side: observed(cal, side) if valid is None or valid(capture, side, view)
                    else {'observed': False, 'keypoints': [[None, None]]*21,
                          'point_valid_mask': [False]*21} for side in sides}
                row = {'frame_index': native, 'timestamp_ns': capture*100_000_000,
                    'camera_id': cam, 'resolution': list(resolution), 'hands': hands}
                if mutate:
                    mutate(row, capture, view)
                rows.append(row)
            path = self.root/(cam+'.jsonl')
            path.write_text(''.join(json.dumps(r, allow_nan=False)+'\n' for r in rows), encoding='utf-8')
            results.append({'camera_id': cam, 'frames_path': str(path), 'frame_count': len(rows),
                'resolution': list(resolution), 'calibration': cal,
                'selected_hands': list(sides), 'synchronization_reference_camera': 'camera0'})
        return results

    def test_monocular_good_evidence_does_not_require_multiview_or_point_scores(self):
        inputs = self.manifests()
        inputs[0].pop('calibration')  # This gate needs no invented mono extrinsic.
        before = Path(inputs[0]['frames_path']).read_bytes()
        report = evaluate_2d_quality(inputs)
        self.assertTrue(report['passed'])
        self.assertFalse(report['skip_3d'])
        self.assertEqual(report['mode'], 'mono')
        self.assertIsNone(report['hands']['right']['multiview_support_ratio'])
        self.assertEqual(report['hands']['right']['observed_frames'], 20)
        self.assertFalse(report['handedness_scores_used_as_point_confidence'])
        self.assertEqual(before, Path(inputs[0]['frames_path']).read_bytes())
        json.dumps(report, allow_nan=False)

    def test_initial_and_trailing_absences_are_allowed_with_clip_coverage_reported(self):
        report = evaluate_2d_quality(self.manifests(count=100,
            valid=lambda frame, side, view: 20 <= frame < 40))
        hand = report['hands']['right']
        self.assertTrue(report['passed'])
        self.assertEqual(hand['active_coverage'], 1.)
        self.assertEqual(hand['clip_coverage'], .2)
        self.assertEqual(hand['longest_internal_gap_s'], 0.)
        self.assertEqual((hand['first_frame_index'], hand['last_frame_index']), (20, 39))

    def test_long_internal_blind_gap_rejects_even_if_average_coverage_is_high(self):
        report = evaluate_2d_quality(self.manifests(count=100,
            valid=lambda frame, side, view: not 40 <= frame < 55))
        self.assertFalse(report['passed'])
        self.assertEqual(report['hands']['right']['observed_frames'], 85)
        self.assertAlmostEqual(report['hands']['right']['longest_internal_gap_s'], 1.5)
        self.assertIn('long_internal_gap', [r['code'] for r in report['reasons']])

    def test_sparse_interior_evidence_is_not_densified_by_interpolation(self):
        report = evaluate_2d_quality(self.manifests(count=80,
            valid=lambda frame, side, view: frame % 5 == 0), {'max_internal_gap_s': 2.})
        self.assertFalse(report['passed'])
        self.assertEqual(report['hands']['right']['observed_frames'], 16)
        self.assertIn('low_active_coverage', [r['code'] for r in report['reasons']])

    def test_predicted_or_nan_or_invalid_mask_cannot_count_as_current_observations(self):
        def change(row, native, view):
            hand = row['hands']['right']
            if native < 5:
                hand['predicted'] = True
            elif native < 10:
                hand['keypoints'] = [[None, None]]*21
            else:
                hand['point_valid_mask'] = [False]*21
        report = evaluate_2d_quality(self.manifests(mutate=change))
        self.assertEqual(report['hands']['right']['observed_frames'], 0)
        self.assertFalse(report['passed'])
        counts = report['hands']['right']['rejected_view_observations']
        self.assertEqual(counts['predicted_only'], 5)
        self.assertEqual(counts['insufficient_current_points'], 15)

    def test_collapsed_high_score_skeleton_is_rejected(self):
        def collapse(row, native, view):
            hand = row['hands']['right']; hand['handedness_score'] = .999
            hand['keypoints'] = [[300+i*.01, 200+i*.01] for i in range(21)]
        report = evaluate_2d_quality(self.manifests(mutate=collapse))
        self.assertFalse(report['passed'])
        self.assertEqual(report['hands']['right']['rejected_view_observations']['collapsed_or_tiny_extent'], 20)

    def test_failure_of_one_requested_hand_skips_whole_3d_sequence(self):
        report = evaluate_2d_quality(self.manifests(sides=('left', 'right'),
            valid=lambda frame, side, view: side == 'right'))
        self.assertTrue(report['hands']['right']['passed'])
        self.assertFalse(report['hands']['left']['passed'])
        self.assertTrue(report['skip_3d'])
        self.assertEqual(report['decision'], '2d_only')

    def test_good_calibrated_multiview_pair_is_supported_without_handedness_confidence(self):
        report = evaluate_2d_quality(self.manifests(views=2))
        self.assertTrue(report['passed'])
        hand = report['hands']['right']
        self.assertEqual(hand['multiview_support_ratio'], 1.)
        self.assertEqual(hand['pairs_checked'], 20)
        self.assertEqual(hand['inconsistent_pairs'], 0)

    def test_current_camera_pair_disagreement_fails_geometric_quality(self):
        def wrong(row, native, view):
            if view:
                for point in row['hands']['right']['keypoints']:
                    point[1] += 40
        report = evaluate_2d_quality(self.manifests(views=2, mutate=wrong))
        self.assertFalse(report['passed'])
        self.assertEqual(report['hands']['right']['epipolar_inconsistent_pairs'], 20)
        self.assertIn('inconsistent_multiview_observations', [r['code'] for r in report['reasons']])

    def test_slow_view_not_reused_and_explicit_reference_is_respected(self):
        inputs = self.manifests(views=2, native_stamps=[list(range(20)), list(range(0, 20, 2))])
        report = evaluate_2d_quality(inputs, {'min_multiview_support_ratio': .6})
        self.assertFalse(report['passed'])
        self.assertEqual(report['hands']['right']['multiview_support_ratio'], .5)
        self.assertEqual(report['frame_count'], 20)
        other_reference = evaluate_2d_quality(inputs, {'reference_camera_id': 'camera1', 'min_observed_frames': 8})
        self.assertEqual(other_reference['reference_camera'], 'camera1')
        self.assertEqual(other_reference['frame_count'], 10)
        self.assertTrue(other_reference['passed'])

    def test_short_clip_minimum_is_explicit_not_an_implicit_success(self):
        inputs = self.manifests(count=6)
        self.assertFalse(evaluate_2d_quality(inputs)['passed'])
        self.assertTrue(evaluate_2d_quality(inputs, {'min_observed_frames': 4})['passed'])

    def test_disabled_gate_never_reads_or_validates_observations(self):
        @dataclass
        class Settings:
            enabled: bool = False
        report = evaluate_2d_quality([{'frames_path': 'missing.jsonl'}], Settings())
        self.assertTrue(report['passed'])
        self.assertFalse(report['skip_3d'])
        self.assertEqual(report['decision'], 'disabled')

    def test_threshold_and_timeline_validation_prevents_silent_repair(self):
        with self.assertRaisesRegex(ValueError, 'min_active_coverage'):
            evaluate_2d_quality([], {'min_active_coverage': 1.1})
        inputs = self.manifests(native_stamps=[[0, 1, 1, 2]])
        with self.assertRaisesRegex(ValueError, 'Nonmonotonic'):
            evaluate_2d_quality(inputs)


if __name__ == '__main__':
    unittest.main()
