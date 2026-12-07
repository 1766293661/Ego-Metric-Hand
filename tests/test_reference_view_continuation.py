"""Keep one genuine reference observation without fusing conflicting views."""
from __future__ import annotations

import copy
from types import SimpleNamespace
import unittest

import numpy as np

from ego_hand_pipeline.cross_view_identity import CrossViewHandAssociator
from ego_hand_pipeline.extraction import json_safe
from tests.test_cross_view_identity import packet, setup_cameras


def settings(enabled=True, **overrides):
    return SimpleNamespace(**{'multiview_single_view_continuation': True,
        'identity_single_view_max_age_s': .5, 'identity_single_view_margin': .5,
        'identity_reference_view_fallback': enabled, **overrides})


def conflicting_packet(metadata, index, *, reference='m02', both=False):
    current = packet(metadata, index, centres=None if both else {'right': [-.10, -.10, .65]})
    current['frames']['m03'] = None
    current['reference_camera'] = reference
    # Both candidates follow their own old trajectory closely enough, while
    # these vertical offsets violate the calibrated simultaneous ray geometry.
    for candidate in current['frames']['m01']['sdk_candidates']:
        for point in candidate['normalized_landmarks']:
            point[1] += 10./480.
    return current


class ReferenceViewContinuationTests(unittest.TestCase):
    def confirmed(self, config=None, raw=False, centres=None):
        metadata = setup_cameras(raw=raw)
        tracker = CrossViewHandAssociator(metadata, config or settings())
        tracker.process(packet(metadata, 0, centres=centres))
        return metadata, tracker

    def assert_missing(self, hand):
        self.assertFalse(hand['observed'])
        self.assertFalse(hand['is_prediction'])
        self.assertFalse(np.isfinite(np.asarray(hand['keypoints'], float)).any())

    def assert_current(self, hand, current, cam, side, index=0):
        candidate = current['frames'][cam]['sdk_candidates'][index]
        self.assertTrue(hand['observed'])
        self.assertFalse(hand['predicted'])
        self.assertFalse(hand['is_prediction'])
        self.assertEqual(hand['assigned_side'], side)
        self.assertEqual(hand['identity_source'], 'single_view_reference')
        self.assertTrue(hand['monocular_geometry_unverified'])
        self.assertTrue(hand['identity_current_observation_only'])
        self.assertEqual(hand['source_candidate_id'], candidate['source_candidate_id'])
        self.assertEqual(hand['normalized_landmarks'], candidate['normalized_landmarks'])
        self.assertEqual(hand['original_sdk_label'], candidate['handedness_label'])
        self.assertEqual(hand['handedness_score'], candidate['handedness_score'])
        self.assertEqual(hand['identity_reference_camera'], current['reference_camera'])
        raw = np.asarray(candidate['normalized_landmarks'], float)[:, :2]*[640, 480]
        np.testing.assert_allclose(hand['raw_keypoints'], raw, atol=4e-5)
        if current['frames'][cam]['detector_image_space'] == 'rectified':
            valid = np.asarray(hand['point_valid_mask'], bool)
            np.testing.assert_allclose(hand['keypoints'][valid], raw[valid], atol=4e-5)
            self.assertTrue(np.isnan(hand['keypoints'][~valid]).all())

    def test_disabled_option_preserves_original_all_view_rejection(self):
        metadata, tracker = self.confirmed(settings(False))
        result = tracker.process(conflicting_packet(metadata, 1))
        for camera in ('m01', 'm02'):
            self.assert_missing(result['frames'][camera]['hands']['right'])
            detail = result['multiview_identity']['single_view_continuation']['decisions'][camera]['right']
            self.assertEqual(detail['reason'], 'inconsistent_simultaneous_continuation_views')
        self.assertNotIn('reference_view_fallback', result['multiview_identity']['single_view_continuation'])

    def test_retains_only_eligible_reference_current_pixels_without_mutating_sdk(self):
        metadata, tracker = self.confirmed()
        current = conflicting_packet(metadata, 1)
        untouched = copy.deepcopy(current)
        result = tracker.process(current)
        self.assertEqual(json_safe(current), json_safe(untouched))
        self.assertEqual(result['frames']['m02']['sdk_candidates'], current['frames']['m02']['sdk_candidates'])
        self.assert_current(result['frames']['m02']['hands']['right'], current, 'm02', 'right')
        self.assert_missing(result['frames']['m01']['hands']['right'])
        self.assert_missing(result['frames']['m02']['hands']['left'])
        report = result['multiview_identity']['single_view_continuation']
        self.assertEqual(report['reference_view_fallback']['retained_hand_sides'], ['right'])
        self.assertEqual(report['decisions']['m01']['right']['reason'], 'inconsistent_views_reference_retained')
        self.assertEqual(report['decisions']['m02']['right']['inconsistent_auxiliary_camera_ids'], ['m01'])
        self.assertEqual(result['timestamp_ns'], current['timestamp_ns'])
        self.assertEqual(result['reference_frame_index'], current['reference_frame_index'])
        self.assertEqual(result['frames']['m02']['frame_index'], 1)
        self.assertEqual(tracker.summary()['reference_view_retained_hand_packets'], 1)

    def test_packet_reference_not_display_or_fixed_m02_selects_m01(self):
        metadata, tracker = self.confirmed()
        current = conflicting_packet(metadata, 1, reference='m01')
        # An unrelated display hint must not change numerical association.
        current['display_camera_id'] = 'm02'
        result = tracker.process(current)
        self.assert_current(result['frames']['m01']['hands']['right'], current, 'm01', 'right')
        self.assert_missing(result['frames']['m02']['hands']['right'])

    def test_absent_reference_never_substitutes_an_auxiliary_view(self):
        for reference in ('m03', None):
            with self.subTest(reference=reference):
                metadata, tracker = self.confirmed()
                current = conflicting_packet(metadata, 1, reference=reference)
                if reference is None:
                    del current['reference_camera']
                result = tracker.process(current)
                for camera in ('m01', 'm02'):
                    self.assert_missing(result['frames'][camera]['hands']['right'])

    def test_unconfirmed_side_does_not_bootstrap_on_reference_label(self):
        metadata = setup_cameras()
        tracker = CrossViewHandAssociator(metadata, settings())
        current = conflicting_packet(metadata, 0)
        result = tracker.process(current)
        for camera in ('m01', 'm02'):
            self.assert_missing(result['frames'][camera]['hands']['right'])
        self.assertNotIn('reference_view_retained_hand_packets', tracker.summary())

    def test_both_sides_retain_distinct_reference_candidates_without_cross_camera_fusion(self):
        metadata, tracker = self.confirmed()
        current = conflicting_packet(metadata, 1, both=True)
        result = tracker.process(current)
        native_ids = []
        for index, side in enumerate(('right', 'left')):
            hand = result['frames']['m02']['hands'][side]
            self.assert_current(hand, current, 'm02', side, index)
            self.assert_missing(result['frames']['m01']['hands'][side])
            native_ids.append(hand['native_candidate_id'])
        self.assertEqual(len(set(native_ids)), 2)
        self.assertEqual(tracker.summary()['reference_view_retained_hand_packets'], 2)

    def test_repeated_reference_continuation_never_extends_multiview_support_age(self):
        metadata, tracker = self.confirmed()
        for index in range(1, 31):
            current = conflicting_packet(metadata, index)
            result = tracker.process(current)
            hand = result['frames']['m02']['hands']['right']
            if index <= 29:
                self.assert_current(hand, current, 'm02', 'right')
                self.assertEqual(hand['identity_last_multiview_support_timestamp_ns'], 1_000_000_000)
                self.assertAlmostEqual(hand['identity_multiview_support_age_s'], index*16_666_667e-9)
            else:
                # 30 * 16,666,667ns lies just beyond the unchanged0.5s bound.
                self.assert_missing(hand)

    def test_reference_previously_rejected_for_motion_is_not_resurrected(self):
        metadata, tracker = self.confirmed()
        current = conflicting_packet(metadata, 1)
        for point in current['frames']['m02']['sdk_candidates'][0]['normalized_landmarks']:
            point[1] += 90./480.
        result = tracker.process(current)
        self.assert_missing(result['frames']['m02']['hands']['right'])
        detail = result['multiview_identity']['single_view_continuation']['decisions']['m02']['right']
        self.assertTrue(any(v['reason'] == 'palm_motion_or_shape_gate' for v in detail['candidate_rejections']))
        self.assertEqual(result['multiview_identity']['single_view_continuation']['reference_view_fallback']['retained_hand_sides'], [])

    def test_ambiguous_multiview_candidates_are_not_resurrected_by_reference(self):
        metadata, tracker = self.confirmed()
        current = packet(metadata, 1, centres={'right': [-.10, -.10, .65]})
        for row in current['frames'].values():
            duplicate = copy.deepcopy(row['sdk_candidates'][0])
            duplicate.update(source_candidate_id=row['camera_id']+':duplicate')
            row['sdk_candidates'].append(duplicate)
        result = tracker.process(current)
        for row in result['frames'].values():
            for side in ('right', 'left'):
                self.assert_missing(row['hands'][side])
        report = result['multiview_identity']['single_view_continuation']
        self.assertEqual(report['reference_view_fallback']['retained_hand_sides'], [])
        self.assertTrue(any(r['reason'] == 'current_multiview_conflict_or_ambiguity'
            for side in ('right', 'left') for r in report['decisions']['m02'][side]['candidate_rejections']))

    def test_current_other_hand_projection_exclusion_cannot_be_overridden(self):
        centres = {'right': [0., -.018, .7], 'left': [0., .04, .7]}
        metadata, tracker = self.confirmed(centres=centres)
        current = packet(metadata, 1, centres=centres)
        for row in current['frames'].values():
            row['sdk_candidates'] = row['sdk_candidates'][1:]
        for point in current['frames']['m02']['sdk_candidates'][0]['normalized_landmarks']:
            point[1] -= 10./480.
        result = tracker.process(current)
        self.assert_missing(result['frames']['m02']['hands']['right'])
        for camera in ('m01', 'm03'):
            left = result['frames'][camera]['hands']['left']
            self.assertTrue(left['observed'])
            self.assertEqual(left['source_candidate_id'], f'{camera}:1:left')
        detail = result['multiview_identity']['single_view_continuation']['decisions']['m02']['right']
        self.assertTrue(any(r['reason'] == 'competes_with_other_current_multiview_projection'
            for r in detail['candidate_rejections']))

    def test_conflicting_reference_requires_reliable_same_side_sdk_evidence(self):
        for label, score in (('Right', .79), ('Left', .99), (None, None)):
            with self.subTest(label=label, score=score):
                metadata, tracker = self.confirmed()
                current = conflicting_packet(metadata, 1)
                current['frames']['m02']['sdk_candidates'][0].update(
                    handedness_label=label, handedness_score=score)
                result = tracker.process(current)
                for camera in ('m01', 'm02'):
                    self.assert_missing(result['frames'][camera]['hands']['right'])
                report = result['multiview_identity']['single_view_continuation']
                detail = report['decisions']['m02']['right']
                self.assertGreaterEqual(detail['margin'], .5)
                self.assertEqual(detail['reason'], 'reference_candidate_lacks_reliable_same_side_sdk_evidence')
                self.assertEqual(detail['reference_candidate_sdk_label'], label)
                self.assertEqual(detail['reference_candidate_sdk_score'], score)
                self.assertEqual(report['reference_view_fallback']['sdk_evidence_rejected_hand_sides'], ['right'])

    def test_no_multiview_group_does_not_let_reference_borrow_opposite_sdk_hand(self):
        centres = {'right': [0., -.018, .7], 'left': [0., .04, .7]}
        metadata, tracker = self.confirmed(centres=centres)
        current = packet(metadata, 1, centres={'left': centres['left']})
        for camera, shift_px in (('m01', -25.), ('m02', -18.), ('m03', 0.)):
            for point in current['frames'][camera]['sdk_candidates'][0]['normalized_landmarks']:
                point[1] += shift_px/480.
        result = tracker.process(current)
        self.assertEqual(result['multiview_identity']['geometric_group_count'], 0)
        self.assert_missing(result['frames']['m02']['hands']['right'])
        report = result['multiview_identity']['single_view_continuation']
        rejected = report['decisions']['m02']['right']
        self.assertEqual(rejected['reason'], 'reference_candidate_lacks_reliable_same_side_sdk_evidence')
        self.assertEqual(rejected['reference_candidate_sdk_label'], 'Left')
        self.assertEqual(rejected['reference_candidate_sdk_score'], .99)
        self.assertTrue(result['frames']['m03']['hands']['left']['observed'])
        self.assertEqual(result['frames']['m03']['hands']['left']['source_candidate_id'], 'm03:1:left')

    def test_missing_wrist_stays_nan_when_current_mcps_continue(self):
        metadata, tracker = self.confirmed()
        current = conflicting_packet(metadata, 1)
        for row in current['frames'].values():
            if row:
                row['sdk_candidates'][0]['normalized_landmarks'][0][1] = 1.2
        result = tracker.process(current)
        hand = result['frames']['m02']['hands']['right']
        self.assert_current(hand, current, 'm02', 'right')
        self.assertFalse(hand['point_valid_mask'][0])
        self.assertTrue(np.isnan(hand['keypoints'][0]).all())

    def test_raw_reference_candidate_is_transformed_once(self):
        metadata, tracker = self.confirmed(raw=True)
        current = conflicting_packet(metadata, 1)
        result = tracker.process(current)
        hand = result['frames']['m02']['hands']['right']
        self.assert_current(hand, current, 'm02', 'right')
        expected = tracker._rectifiers['m02'].convert(np.asarray(hand['raw_keypoints'], float))
        np.testing.assert_allclose(hand['keypoints'], expected.points_px, atol=1e-5)
        np.testing.assert_array_equal(hand['point_valid_mask'], expected.valid_mask)

    def test_reference_option_requires_boolean_and_single_view_continuation(self):
        metadata = setup_cameras()
        for value in ('yes', 1, None):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'must be boolean'):
                CrossViewHandAssociator(metadata, settings(identity_reference_view_fallback=value))
        with self.assertRaisesRegex(ValueError, 'requires single-view continuation'):
            CrossViewHandAssociator(metadata, settings(multiview_single_view_continuation=False))


if __name__ == '__main__':
    unittest.main()
