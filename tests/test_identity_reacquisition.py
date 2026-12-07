"""Confirm a fresh current 2D identity after an occlusion, without old depth."""
import copy
from types import SimpleNamespace
import unittest

import numpy as np

from ego_hand_pipeline.cross_view_identity import CrossViewHandAssociator
from ego_hand_pipeline.extraction import json_safe
from tests.test_cross_view_identity import packet, setup_cameras


def settings(enabled=True, **values):
    return SimpleNamespace(**{'multiview_single_view_continuation': True,
        'identity_reference_view_fallback': True, 'identity_reacquisition': enabled,
        'identity_reacquisition_confirm_frames': 3, **values})


def returned(metadata, index, camera='m02', *, centres=None):
    current = packet(metadata, index, centres=centres)
    for cam, row in current['frames'].items():
        if cam != camera:
            row['sdk_candidates'] = row['sdk_candidates'][:1]
    return current


class IdentityReacquisitionTests(unittest.TestCase):
    def confirmed(self, *, config=None, raw=False):
        metadata = setup_cameras(raw=raw)
        engine = CrossViewHandAssociator(metadata, config or settings())
        engine.process(packet(metadata, 0))
        return metadata, engine

    def assert_missing(self, hand):
        self.assertFalse(hand['observed'])
        self.assertFalse(hand['is_prediction'])
        self.assertFalse(np.isfinite(np.asarray(hand['keypoints'], float)).any())

    def test_requires_explicit_compatible_configuration(self):
        metadata = setup_cameras()
        for values in ({'identity_reacquisition': 'yes'},
            {'identity_reacquisition_confirm_frames': 2},
            {'identity_reacquisition_confirm_frames': True},
            {'identity_reacquisition_confirm_frames': 3.5},
            {'multiview_single_view_continuation': False, 'identity_reference_view_fallback': False}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                CrossViewHandAssociator(metadata, settings(**values))

    def test_reappearance_requires_three_current_frames_and_keeps_current_pixels(self):
        metadata, engine = self.confirmed()
        preserved = copy.deepcopy((engine._tracks['left'], engine._view_tracks['left', 'm02'],
            engine._multiview_support_ns['left']))
        outputs = []
        for index in range(40, 44):
            current = returned(metadata, index)
            original = json_safe(current)
            result = engine.process(current)
            self.assertEqual(json_safe(current), original)
            hand = result['frames']['m02']['hands']['left']
            outputs.append(hand)
            if index < 42:
                self.assert_missing(hand)
            else:
                self.assertTrue(hand['observed'])
                self.assertEqual(hand['identity_source'], 'single_view_reacquired')
                self.assertEqual(hand['source_candidate_id'], f'm02:{index}:left')
                self.assertFalse(hand['is_prediction'])
                self.assertTrue(hand['monocular_geometry_unverified'])
                self.assertEqual(hand['identity_reacquisition_confirmation_count'], index-39)
                expected = np.asarray(current['frames']['m02']['sdk_candidates'][1]['normalized_landmarks'])[:, :2]*[640, 480]
                np.testing.assert_allclose(hand['keypoints'], expected, atol=3e-5)
                self.assertTrue(all(not row['hands']['left']['observed'] for cam, row in result['frames'].items() if cam != 'm02'))
        self.assertEqual(json_safe(engine._tracks['left']), json_safe(preserved[0]))
        self.assertEqual(json_safe(engine._view_tracks['left', 'm02']), json_safe(preserved[1]))
        self.assertEqual(engine._multiview_support_ns['left'], preserved[2])
        self.assert_missing(outputs[0])  # Later confirmation never backfills.

    def test_single_view_cannot_bootstrap_a_never_anchored_side(self):
        metadata = setup_cameras()
        engine = CrossViewHandAssociator(metadata, settings())
        for index in range(40, 46):
            result = engine.process(returned(metadata, index))
            self.assert_missing(result['frames']['m02']['hands']['left'])
            self.assertEqual(result['multiview_identity']['identity_reacquisition']['decisions']['left']['reason'],
                'identity_never_reliably_anchored')

    def test_absent_other_current_multiview_support_prevents_reacquisition(self):
        metadata, engine = self.confirmed()
        for index in range(40, 46):
            current = returned(metadata, index)
            current['frames']['m01'] = current['frames']['m03'] = None
            result = engine.process(current)
            self.assert_missing(result['frames']['m02']['hands']['left'])
        self.assertFalse(engine._reacquisition_pending)

    def test_current_empty_detection_and_opposite_sdk_label_reset_confirmation(self):
        for interruption in ('empty', 'wrong_side', 'low_score', 'duplicate'):
            with self.subTest(interruption=interruption):
                metadata, engine = self.confirmed()
                for index in (40, 41):
                    engine.process(returned(metadata, index))
                current = returned(metadata, 42)
                left = current['frames']['m02']['sdk_candidates'][1]
                if interruption == 'empty':
                    current['frames']['m02']['sdk_candidates'] = current['frames']['m02']['sdk_candidates'][:1]
                elif interruption == 'wrong_side':
                    left['handedness_label'] = 'Right'
                elif interruption == 'low_score':
                    left['handedness_score'] = .79
                else:
                    current['frames']['m02']['sdk_candidates'].append(copy.deepcopy(left))
                result = engine.process(current)
                self.assert_missing(result['frames']['m02']['hands']['left'])
                for index in (43, 44):
                    self.assert_missing(engine.process(returned(metadata, index))['frames']['m02']['hands']['left'])
                self.assertTrue(engine.process(returned(metadata, 45))['frames']['m02']['hands']['left']['observed'])

    def test_missing_native_frame_or_large_capture_gap_restarts_current_tracklet(self):
        for jump in (1, 20):
            with self.subTest(jump=jump):
                metadata, engine = self.confirmed()
                engine.process(returned(metadata, 40))
                engine.process(returned(metadata, 41))
                result = engine.process(returned(metadata, 42+jump))
                self.assert_missing(result['frames']['m02']['hands']['left'])
                report = result['multiview_identity']['identity_reacquisition']['decisions']['left']['camera_decisions']['m02']
                self.assertEqual(report['confirmation_count'], 1)

    def test_missing_reference_exposure_does_not_fake_detection_failure_for_slow_camera(self):
        metadata, engine = self.confirmed()
        output = None
        for reference in range(40, 45):
            current = returned(metadata, reference, 'm03')
            if reference % 2:
                current['frames']['m03'] = None
            else:
                current['frames']['m03']['frame_index'] = 40+(reference-40)//2
            output = engine.process(current)
        hand = output['frames']['m03']['hands']['left']
        self.assertTrue(hand['observed'])
        self.assertEqual(hand['identity_reacquisition_native_frame_indices'], [40, 41, 42])
        self.assertEqual(hand['identity_reacquisition_confirmation_count'], 3)

    def test_wrong_candidate_cannot_be_borrowed_after_an_empty_left_detection(self):
        metadata, engine = self.confirmed()
        for index in range(40, 45):
            current = packet(metadata, index, centres={'right': [-.10, -.10, .65]})
            result = engine.process(current)
            self.assertTrue(result['frames']['m02']['hands']['right']['observed'])
            self.assert_missing(result['frames']['m02']['hands']['left'])

    def test_displaced_duplicate_current_right_is_not_reacquired_as_left(self):
        for dy in (2., 12., 20., 30.):
            with self.subTest(dy=dy):
                metadata, engine = self.confirmed()
                for index in range(40, 45):
                    current = packet(metadata, index, centres={'right': [-.10, -.10, .65]})
                    row = current['frames']['m02']
                    duplicate = copy.deepcopy(row['sdk_candidates'][0])
                    duplicate.update(handedness_label='Left', source_candidate_id='duplicate_right')
                    for point in duplicate['normalized_landmarks']:
                        point[1] += dy/480.
                    row['sdk_candidates'].append(duplicate)
                    result = engine.process(current)
                    self.assert_missing(result['frames']['m02']['hands']['left'])

    def test_same_camera_other_output_region_precedes_projected_sparse_other_region(self):
        metadata, engine = self.confirmed()
        current = returned(metadata, 40)
        item = engine._candidate('m02', current['frames']['m02'], current['frames']['m02']['sdk_candidates'][1], 1)
        other_items = [engine._candidate(cam, current['frames'][cam], current['frames'][cam]['sdk_candidates'][0], 0)
            for cam in ('m01', 'm03')]
        other_group = engine._groups(other_items)[0]
        # A current other-hand observation supplied by a previous association
        # stage can contain a larger visible region than projected MCPs. It
        # must not be ignored solely because it is not a group member.
        observed_other = {'observed': True, 'keypoints': item['points'].copy(),
            'point_valid_mask': item['valid'].copy()}
        safe, report = engine._reacquisition_other_hand_gate(item, other_group, observed_other)
        self.assertFalse(safe)
        self.assertEqual(report['other_hand_region_source'], 'current_same_camera_output_observation')
        self.assertGreater(report['current_hand_region_intersection_px2'], 0.)

    def test_reference_is_preferred_but_no_conflicting_auxiliary_views_are_fused(self):
        metadata, engine = self.confirmed()
        for index in range(40, 43):
            current = returned(metadata, index)
            extra = packet(metadata, index)['frames']['m01']['sdk_candidates'][1]
            for point in extra['normalized_landmarks']:
                point[1] += 10./480.
            current['frames']['m01']['sdk_candidates'].append(extra)
            result = engine.process(current)
        self.assertTrue(result['frames']['m02']['hands']['left']['observed'])
        self.assert_missing(result['frames']['m01']['hands']['left'])
        self.assertEqual(result['frames']['m02']['hands']['left']['identity_source'], 'single_view_reacquired')

    def test_auxiliary_current_candidate_can_reacquire_without_a_reference_candidate(self):
        metadata, engine = self.confirmed()
        for index in range(40, 43):
            result = engine.process(returned(metadata, index, 'm01'))
        self.assertTrue(result['frames']['m01']['hands']['left']['observed'])
        self.assert_missing(result['frames']['m02']['hands']['left'])

    def test_reacquisition_does_not_change_previously_successful_other_hand_or_old_states(self):
        metadata = setup_cameras()
        old, new = (CrossViewHandAssociator(metadata, settings(enabled=value)) for value in (False, True))
        for index in (0, 40, 41, 42, 43, 44):
            current = packet(metadata, 0) if not index else returned(metadata, index)
            before, after = old.process(current), new.process(current)
            for camera in metadata:
                self.assertEqual(json_safe(before['frames'][camera]['hands']['right']),
                    json_safe(after['frames'][camera]['hands']['right']))
            self.assertEqual(json_safe(old._tracks), json_safe(new._tracks))
            self.assertEqual(json_safe(old._view_tracks), json_safe(new._view_tracks))
            self.assertEqual(old._multiview_support_ns, new._multiview_support_ns)
            self.assertEqual(before['multiview_identity']['decisions'], after['multiview_identity']['decisions'])

    def test_return_to_original_multiview_fit_clears_pending_and_prefers_original_observation(self):
        metadata, engine = self.confirmed()
        for index in (40, 41, 42):
            engine.process(returned(metadata, index))
        result = engine.process(packet(metadata, 43))
        self.assertFalse(any(key[0] == 'left' for key in engine._reacquisition_pending))
        for row in result['frames'].values():
            self.assertEqual(row['hands']['left']['identity_source'], 'multiview_sdk_anchor')

    def test_raw_point_mapping_occurs_once_and_missing_wrist_stays_nan(self):
        metadata, engine = self.confirmed(raw=True)
        for index in (40, 41, 42):
            current = returned(metadata, index)
            current['frames']['m02']['sdk_candidates'][1]['normalized_landmarks'][0][1] = 1.2
            result = engine.process(current)
        hand = result['frames']['m02']['hands']['left']
        self.assertTrue(hand['observed'])
        self.assertFalse(hand['point_valid_mask'][0])
        self.assertTrue(np.isnan(hand['keypoints'][0]).all())
        self.assertGreater(np.linalg.norm(hand['raw_keypoints'][5]-hand['keypoints'][5]), 1.)


if __name__ == '__main__':
    unittest.main()
