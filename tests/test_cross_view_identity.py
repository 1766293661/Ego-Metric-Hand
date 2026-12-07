"""Geometry associates current candidates without guessing side from screen x."""
from __future__ import annotations

import copy
import unittest

import cv2
import numpy as np

from ego_hand_pipeline.cross_view_identity import CrossViewHandAssociator
from ego_hand_pipeline.extraction import json_safe


def setup_cameras(raw=False):
    metadata = {}
    K = np.asarray([[300., 0., 320.], [0., 300., 240.], [0., 0., 1.]])
    for cam, baseline in (('m01', .08), ('m02', 0.), ('m03', -.08)):
        T = np.eye(4);T[0, 3] = baseline
        current = {'K': K.tolist(), 'D': [0.]*4, 'distortion_model': 'none',
            'projection_kind': 1, 'T_camera_reference': T.tolist(), 'resolution': [640, 480]}
        original = {**current, 'K': [[340., 0., 320.], [0., 340., 240.], [0., 0., 1.]],
            'D': [.02, -.001, .0001, 0.], 'distortion_model': 'equidistant', 'projection_kind': 0}
        metadata[cam] = {'camera_id': cam, 'selected_hands': ['right', 'left'],
            'calibration': current, 'original_calibration': original,
            'detector_image_space': 'raw' if raw else 'rectified', 'observation_image_space': 'rectified'}
    return metadata


def hand_points(centre):
    local = np.zeros((21, 3))
    local[1:5] = np.c_[np.linspace(-.015, -.035, 4), np.linspace(-.005, .025, 4), np.zeros(4)]
    for digit in range(4):
        local[5+4*digit:9+4*digit] = np.c_[np.full(4, -.022+digit*.015), np.linspace(.025, .07, 4), np.zeros(4)]
    return local+centre


def packet(metadata, index, labels=None, centres=None):
    centres = centres or {'right': [-.10, -.10, .65], 'left': [.10, .10, .70]}
    frames = {}
    for cam, m in metadata.items():
        candidates = []
        for side in ('right', 'left'):
            if side not in centres:
                continue
            xyz = hand_points(np.asarray(centres[side]))
            T = np.asarray(m['calibration']['T_camera_reference'])
            camera = xyz@T[:3, :3].T+T[:3, 3]
            if m['detector_image_space'] == 'raw':
                original = m['original_calibration']
                uv, _ = cv2.fisheye.projectPoints(camera.reshape(-1, 1, 3), np.zeros(3), np.zeros(3),
                    np.asarray(original['K']), np.asarray(original['D']))
                uv = uv.reshape(-1, 2)
            else:
                projected = camera@np.asarray(m['calibration']['K']).T
                uv = projected[:, :2]/projected[:, 2:]
            label, score = labels.get((cam, side), (side.title(), .99)) if labels else (side.title(), .99)
            candidates.append({'normalized_landmarks': np.c_[uv/[640, 480], np.zeros(21)].tolist(),
                'handedness_label': label, 'handedness_score': score,
                'source_candidate_id': f'{cam}:{index}:{side}',
                'world_landmarks_m_diagnostic': xyz.tolist()})
        frames[cam] = {'camera_id': cam, 'frame_index': index, 'timestamp_ns': 1_000_000_000+index*16_666_667,
            'resolution': [640, 480], 'sdk_candidates': candidates, 'hands': {'right': {}, 'left': {}},
            'detector_image_space': m['detector_image_space'], 'observation_image_space': 'rectified'}
    return {'timestamp_ns': 1_000_000_000+index*16_666_667, 'reference_frame_index': index,
        'reference_camera': 'm02', 'frames': frames}


class CrossViewIdentityTests(unittest.TestCase):
    def test_two_confirmed_views_recover_duplicate_sdk_label_without_screen_rule(self):
        metadata = setup_cameras()
        associator = CrossViewHandAssociator(metadata)
        # Physical right is at screen-left; no screen-position initialization.
        labels = {('m02', 'left'): ('Right', .72)}
        original = packet(metadata, 0, labels)
        untouched = copy.deepcopy(original)
        result = associator.process(original)
        self.assertEqual(json_safe(original), json_safe(untouched))
        for row in result['frames'].values():
            self.assertTrue(row['hands']['right']['observed'])
            self.assertTrue(row['hands']['left']['observed'])
            self.assertNotEqual(row['hands']['right']['native_candidate_id'], row['hands']['left']['native_candidate_id'])
        left = result['frames']['m02']['hands']['left']
        self.assertEqual(left['handedness_label'], 'Right')
        self.assertEqual(left['assigned_side'], 'left')
        self.assertTrue(left['relabeled'])
        self.assertFalse(left['anatomical_side_verified'])
        np.testing.assert_allclose(left['keypoints'],
            np.asarray(original['frames']['m02']['sdk_candidates'][1]['normalized_landmarks'])[:, :2]*[640, 480], atol=4e-5)

    def test_reliable_opposition_is_ambiguous_before_identity_anchor(self):
        metadata = setup_cameras()
        labels = {('m01', 'left'): ('Right', .99)}
        result = CrossViewHandAssociator(metadata).process(packet(metadata, 0, labels))
        for row in result['frames'].values():
            self.assertTrue(row['hands']['right']['observed'])
            self.assertFalse(row['hands']['left']['observed'])
            self.assertTrue(row['hands']['left']['identity_uncertain'])

    def test_weak_bootstrap_does_not_guess_anatomical_side_from_image_position(self):
        metadata = setup_cameras()
        labels = {(cam, side): (side.title(), .6) for cam in metadata for side in ('right', 'left')}
        result = CrossViewHandAssociator(metadata).process(packet(metadata, 0, labels))
        self.assertTrue(all(not h['observed'] for row in result['frames'].values() for h in row['hands'].values()))

    def test_missing_camera_or_short_occlusion_never_fills_pixels(self):
        metadata = setup_cameras()
        associator = CrossViewHandAssociator(metadata)
        associator.process(packet(metadata, 0))
        current = packet(metadata, 1)
        current['frames']['m01'] = None
        current['frames']['m03'] = None
        result = associator.process(current)
        for side in ('right', 'left'):
            hand = result['frames']['m02']['hands'][side]
            self.assertFalse(hand['observed'])
            self.assertFalse(hand['is_prediction'])
            self.assertEqual(hand['keypoints'][0], [None, None])

    def test_short_track_retains_side_with_current_multiview_geometry_and_soft_labels(self):
        metadata = setup_cameras()
        associator = CrossViewHandAssociator(metadata)
        associator.process(packet(metadata, 0))
        labels = {(cam, side): (side.title(), .6) for cam in metadata for side in ('right', 'left')}
        current = packet(metadata, 1, labels)
        result = associator.process(current)
        self.assertTrue(all(h['observed'] for row in result['frames'].values() for h in row['hands'].values()))
        self.assertEqual(result['frames']['m02']['hands']['left']['identity_source'], 'multiview_temporal')

    def test_no_candidate_can_occupy_both_slots_and_same_hand_collision_is_rejected(self):
        metadata = setup_cameras()
        current = packet(metadata, 0, centres={'right': [0., 0., .7]})
        for row in current['frames'].values():
            duplicate = copy.deepcopy(row['sdk_candidates'][0])
            duplicate.update(handedness_label='Left', source_candidate_id='duplicate-'+row['camera_id'])
            row['sdk_candidates'].append(duplicate)
        result = CrossViewHandAssociator(metadata).process(current)
        # Many equally plausible groups from the same physical pixels: no
        # arbitrary tie-break may establish two anatomical identities.
        self.assertTrue(all(not h['observed'] for row in result['frames'].values() for h in row['hands'].values()))

    def test_established_hands_can_cross_screen_x_without_side_swap(self):
        metadata = setup_cameras()
        associator = CrossViewHandAssociator(metadata)
        for index in range(13):
            x = -.10+index*.017
            centres = {'right': [x, -.10, .65], 'left': [-x, .10, .70]}
            labels = None if index < 2 else {(cam, side): (side.title(), .6)
                for cam in metadata for side in ('right', 'left')}
            result = associator.process(packet(metadata, index, labels, centres))
            for cam, row in result['frames'].items():
                for side in ('right', 'left'):
                    self.assertTrue(row['hands'][side]['observed'])
                    self.assertTrue(row['hands'][side]['source_candidate_id'].endswith(':'+side))
        self.assertGreater(result['frames']['m02']['hands']['right']['keypoints'][0, 0],
                           result['frames']['m02']['hands']['left']['keypoints'][0, 0])

    def test_distinct_physical_hands_cannot_be_fused_just_because_sdk_labels_agree(self):
        metadata = setup_cameras()
        # One view supplies only the actualRight hand; the other view only
        # the actualLeft, mislabeledRight. No geometric pair supports fusion.
        current = packet(metadata, 0)
        current['frames']['m01']['sdk_candidates'] = current['frames']['m01']['sdk_candidates'][:1]
        current['frames']['m02']['sdk_candidates'] = current['frames']['m02']['sdk_candidates'][1:]
        current['frames']['m02']['sdk_candidates'][0]['handedness_label'] = 'Right'
        current['frames']['m03'] = None
        result = CrossViewHandAssociator(metadata).process(current)
        for row in result['frames'].values():
            if row is not None:
                self.assertTrue(all(not hand['observed'] for hand in row['hands'].values()))

    def test_long_occlusion_cannot_recover_a_side_from_motion_prediction_alone(self):
        metadata = setup_cameras()
        associator = CrossViewHandAssociator(metadata)
        associator.process(packet(metadata, 0))
        labels = {(cam, side): (side.title(), .6) for cam in metadata for side in ('right', 'left')}
        result = associator.process(packet(metadata, 30, labels))
        self.assertTrue(all(not hand['observed'] for row in result['frames'].values() for hand in row['hands'].values()))

    def test_missing_wrist_keeps_current_palm_pixels_without_inventing_root_observation(self):
        metadata = setup_cameras()
        current = packet(metadata, 0)
        for row in current['frames'].values():
            for item in row['sdk_candidates']:
                item['normalized_landmarks'][0][1] = 1.2
        result = CrossViewHandAssociator(metadata).process(current)
        for row in result['frames'].values():
            for hand in row['hands'].values():
                self.assertTrue(hand['observed'])
                self.assertFalse(hand['point_valid_mask'][0])
                self.assertTrue(np.isnan(hand['keypoints'][0]).all())
                self.assertGreater(hand['raw_keypoints'][0, 1], 480)

    def test_new_independent_two_view_anchor_can_reinitialize_incorrect_metric_track(self):
        metadata = setup_cameras()
        associator = CrossViewHandAssociator(metadata)
        associator.process(packet(metadata, 0))
        # Two independent reliable views confirm the same side at a location
        # incompatible with the previous metric track. It must not stay lost
        # indefinitely merely because an old depth/velocity seed was wrong.
        centres = {'right': [.12, -.10, .65], 'left': [-.12, .10, .70]}
        result = associator.process(packet(metadata, 1, centres=centres))
        self.assertTrue(all(hand['observed'] for row in result['frames'].values() for hand in row['hands'].values()))
        self.assertTrue(result['multiview_identity']['decisions']['right']['independent_same_side_anchor'])

    def test_equivalent_view_subgroups_do_not_create_false_identity_ambiguity(self):
        common = {'camera': 'm02', 'native_id': 'm02:0:1'}
        a = {'wrist': np.array([0., 0., .5]), 'members': [common, {'camera': 'm01', 'native_id': 'm01:0:1'}]}
        b = {'wrist': np.array([.001, 0., .5]), 'members': [common, {'camera': 'm03', 'native_id': 'm03:0:1'}]}
        self.assertTrue(CrossViewHandAssociator._same_physical_group(a, b))
        # Two independent detections in one camera may not be equated merely
        # because they yield a nearby palm position.
        b['members'].append({'camera': 'm01', 'native_id': 'm01:0:0'})
        self.assertFalse(CrossViewHandAssociator._same_physical_group(a, b))

    def test_raw_candidates_are_converted_to_new_K_before_pairing_and_export(self):
        metadata = setup_cameras(raw=True)
        original = packet(metadata, 0)
        result = CrossViewHandAssociator(metadata).process(original)
        for cam, row in result['frames'].items():
            for index, side in enumerate(('right', 'left')):
                hand = row['hands'][side]
                self.assertTrue(hand['observed'])
                raw = np.asarray(original['frames'][cam]['sdk_candidates'][index]['normalized_landmarks'])[:, :2]*[640, 480]
                np.testing.assert_allclose(hand['raw_keypoints'], raw, atol=4e-5)
                centre = [-.10, -.10, .65] if side == 'right' else [.10, .10, .70]
                camera = hand_points(np.asarray(centre))+np.asarray(metadata[cam]['calibration']['T_camera_reference'])[:3, 3]
                projected = camera@np.asarray(metadata[cam]['calibration']['K']).T
                np.testing.assert_allclose(hand['keypoints'], projected[:, :2]/projected[:, 2:], atol=4e-5)
                self.assertEqual(hand['raw_keypoints_image_space'], 'raw')
                self.assertEqual(row['sdk_candidates'], original['frames'][cam]['sdk_candidates'])

    def test_repeated_native_frame_or_nonincreasing_packet_time_is_rejected(self):
        metadata = setup_cameras()
        associator = CrossViewHandAssociator(metadata)
        associator.process(packet(metadata, 0))
        with self.assertRaisesRegex(ValueError, 'timestamps must strictly increase'):
            associator.process(packet(metadata, 0))
        current = packet(metadata, 1)
        current['frames']['m02']['frame_index'] = 0
        with self.assertRaisesRegex(ValueError, 'consumed more than once'):
            associator.process(current)

    def test_single_hand_manifests_cannot_enable_two_hand_identity(self):
        metadata = setup_cameras()
        metadata['m02']['selected_hands'] = ['right']
        with self.assertRaisesRegex(ValueError, 'explicit both-hand'):
            CrossViewHandAssociator(metadata)


if __name__ == '__main__':
    unittest.main()
