"""Keep confirmed identities through brief single-view current detections.

These project calibrated synthetic palms into known cameras. Assertions cover
the identity/observation contract, not model accuracy on real images.
"""
from __future__ import annotations

import copy
from types import SimpleNamespace
import unittest

import numpy as np

from ego_hand_pipeline.cross_view_identity import CrossViewHandAssociator
from ego_hand_pipeline.extraction import json_safe
from tests.test_cross_view_identity import hand_points, packet, setup_cameras


SIDES = ('right', 'left')


def settings(enabled=True, **overrides):
    return SimpleNamespace(**{
        'multiview_single_view_continuation': enabled,
        'identity_single_view_max_age_s': .5,
        'identity_single_view_margin': .5,
        **overrides,
    })


def only_m02(metadata, index, labels=None, centres=None):
    result = packet(metadata, index, labels, centres)
    result['frames']['m01'] = None
    result['frames']['m03'] = None
    return result


class SingleViewIdentityTests(unittest.TestCase):
    def confirmed(self, *, raw=False, centres=None, config=None):
        metadata = setup_cameras(raw=raw)
        associator = CrossViewHandAssociator(metadata, config or settings())
        anchored = associator.process(packet(metadata, 0, centres=centres))
        for side in SIDES:
            self.assertTrue(anchored['frames']['m02']['hands'][side]['observed'])
        return metadata, associator, anchored

    def assert_missing(self, hand):
        self.assertFalse(hand['observed'])
        self.assertFalse(hand['is_prediction'])
        self.assertFalse(np.isfinite(np.asarray(hand['keypoints'], float)).any())

    def assert_current_candidate(self, hand, current, candidate_index, side):
        candidate = current['frames']['m02']['sdk_candidates'][candidate_index]
        self.assertTrue(hand['observed'])
        self.assertFalse(hand['is_prediction'])
        self.assertFalse(hand['predicted'])
        self.assertEqual(hand['assigned_side'], side)
        self.assertEqual(hand['track_id'], side)
        self.assertEqual(hand['identity_source'], 'single_view_temporal')
        self.assertEqual(hand['source_candidate_id'], candidate['source_candidate_id'])
        self.assertEqual(hand['handedness_label'], candidate['handedness_label'])
        self.assertEqual(hand['original_sdk_label'], candidate['handedness_label'])
        self.assertTrue(hand['identity_current_observation_only'])
        self.assertGreater(hand['identity_assignment_margin'], 0.)
        self.assertGreater(hand['identity_multiview_support_age_s'], 0.)
        self.assertLessEqual(hand['identity_multiview_support_age_s'], .5)
        self.assertEqual(hand['normalized_landmarks'], candidate['normalized_landmarks'])
        raw = np.asarray(candidate['normalized_landmarks'])[:, :2]*[640, 480]
        np.testing.assert_allclose(hand['raw_keypoints'], raw, atol=4e-5)

    def test_disabled_mode_keeps_previous_missing_single_view_behavior(self):
        metadata = setup_cameras()
        baseline = CrossViewHandAssociator(metadata)
        disabled = CrossViewHandAssociator(metadata, settings(False))
        for associator in (baseline, disabled):
            associator.process(packet(metadata, 0))
        current = only_m02(metadata, 1)
        a = baseline.process(current)
        b = disabled.process(current)
        self.assertEqual(json_safe(a['frames']), json_safe(b['frames']))
        for side in SIDES:
            self.assert_missing(b['frames']['m02']['hands'][side])

    def test_confirmed_tracks_keep_both_current_single_view_candidates(self):
        metadata, associator, _ = self.confirmed()
        current = only_m02(metadata, 1)
        untouched = copy.deepcopy(current)
        result = associator.process(current)
        self.assertEqual(json_safe(current), json_safe(untouched))
        self.assertEqual(result['frames']['m02']['sdk_candidates'], current['frames']['m02']['sdk_candidates'])
        ids = []
        for index, side in enumerate(SIDES):
            hand = result['frames']['m02']['hands'][side]
            self.assert_current_candidate(hand, current, index, side)
            np.testing.assert_allclose(hand['keypoints'], hand['raw_keypoints'], atol=1e-5)
            ids.append(hand['native_candidate_id'])
        self.assertEqual(len(ids), len(set(ids)))
        report = result['multiview_identity']['single_view_continuation']
        self.assertTrue(report['enabled'])
        self.assertTrue(all(report['decisions']['m02'][side]['accepted'] for side in SIDES))
        for side in SIDES:
            self.assertEqual(result['frames']['m02']['hands'][side]
                ['identity_last_multiview_support_timestamp_ns'], 1_000_000_000)

    def test_duplicate_sdk_right_labels_do_not_drop_confirmed_left_candidate(self):
        metadata, associator, _ = self.confirmed()
        current = only_m02(metadata, 1, {('m02', 'left'): ('Right', .99)})
        result = associator.process(current)
        for index, side in enumerate(SIDES):
            self.assert_current_candidate(result['frames']['m02']['hands'][side], current, index, side)
        left = result['frames']['m02']['hands']['left']
        self.assertTrue(left['relabeled'])
        self.assertFalse(left['anatomical_side_verified'])

    def test_reversed_candidate_order_and_transient_wrong_labels_do_not_swap_tracks(self):
        metadata, associator, _ = self.confirmed()
        labels = {('m02', 'left'): ('Right', .99), ('m02', 'right'): ('Left', .99)}
        current = only_m02(metadata, 1, labels)
        current['frames']['m02']['sdk_candidates'].reverse()
        result = associator.process(current)
        self.assert_current_candidate(result['frames']['m02']['hands']['right'], current, 1, 'right')
        self.assert_current_candidate(result['frames']['m02']['hands']['left'], current, 0, 'left')
        self.assertTrue(all(result['frames']['m02']['hands'][side]['relabeled'] for side in SIDES))

    def test_single_view_never_bootstraps_side_even_with_high_sdk_scores(self):
        metadata = setup_cameras()
        result = CrossViewHandAssociator(metadata, settings()).process(only_m02(metadata, 0))
        for side in SIDES:
            self.assert_missing(result['frames']['m02']['hands'][side])

    def test_empty_sdk_result_does_not_output_prediction_pixels(self):
        metadata, associator, _ = self.confirmed()
        current = only_m02(metadata, 1)
        current['frames']['m02']['sdk_candidates'] = []
        result = associator.process(current)
        for side in SIDES:
            self.assert_missing(result['frames']['m02']['hands'][side])

    def test_one_visible_hand_is_not_borrowed_for_the_missing_other_hand(self):
        for visible in SIDES:
            with self.subTest(visible=visible):
                metadata, associator, _ = self.confirmed()
                centres = {visible: [-.10, -.10, .65] if visible == 'right' else [.10, .10, .70]}
                # SDK is deliberately unhelpful: the visible candidate reports
                # the opposite side while its known physical track is stable.
                other = 'left' if visible == 'right' else 'right'
                current = only_m02(metadata, 1, {('m02', visible): (other.title(), .99)}, centres)
                result = associator.process(current)
                self.assert_current_candidate(result['frames']['m02']['hands'][visible], current, 0, visible)
                self.assert_missing(result['frames']['m02']['hands'][other])

    def test_duplicate_physical_detection_cannot_become_two_hands(self):
        for offset_px in (0., 1.):
            with self.subTest(offset_px=offset_px):
                metadata, associator, _ = self.confirmed()
                current = only_m02(metadata, 1, centres={'right': [-.10, -.10, .65]})
                duplicate = copy.deepcopy(current['frames']['m02']['sdk_candidates'][0])
                duplicate.update(handedness_label='Left', source_candidate_id='m02:1:duplicate')
                for point in duplicate['normalized_landmarks']:
                    point[0] += offset_px/640.
                current['frames']['m02']['sdk_candidates'].append(duplicate)
                result = associator.process(current)
                # Near-identical palm pixels make the candidates ambiguous.
                # Disagreeing SDK names cannot supply new identity evidence.
                self.assert_missing(result['frames']['m02']['hands']['left'])
                self.assert_missing(result['frames']['m02']['hands']['right'])

    def test_two_individually_plausible_but_inconsistent_views_are_not_fused(self):
        metadata, associator, _ = self.confirmed()
        current = packet(metadata, 1, centres={'right': [-.10, -.10, .65]})
        current['frames']['m03'] = None
        # A 10px vertical shift is close enough to the old m01 palm for a
        # per-view track to consider it, but violates calibrated stereo rays.
        for point in current['frames']['m01']['sdk_candidates'][0]['normalized_landmarks']:
            point[1] += 10./480.
        result = associator.process(current)
        for camera in ('m01', 'm02'):
            self.assert_missing(result['frames'][camera]['hands']['right'])
            decision = result['multiview_identity']['single_view_continuation']['decisions'][camera]['right']
            self.assertEqual(decision['reason'], 'inconsistent_simultaneous_continuation_views')

    def test_single_view_candidate_does_not_replace_or_duplicate_other_multiview_hand(self):
        metadata, associator, _ = self.confirmed()
        current = packet(metadata, 1)
        for camera in ('m01', 'm03'):
            current['frames'][camera]['sdk_candidates'] = current['frames'][camera]['sdk_candidates'][1:]
        result = associator.process(current)
        right = result['frames']['m02']['hands']['right']
        left = result['frames']['m02']['hands']['left']
        self.assert_current_candidate(right, current, 0, 'right')
        self.assertTrue(left['observed'])
        self.assertEqual(left['identity_source'], 'multiview_sdk_anchor')
        self.assertNotEqual(right['native_candidate_id'], left['native_candidate_id'])
        for camera in ('m01', 'm03'):
            self.assertTrue(result['frames'][camera]['hands']['left']['observed'])
            self.assert_missing(result['frames'][camera]['hands']['right'])

    def test_current_other_hand_projection_blocks_stale_track_from_stealing_its_candidate(self):
        # The two wrists start 58mm apart, so a slightly misplaced LEFT palm
        # can fall inside the stale RIGHT pixel-motion gate. Current stereo
        # evidence for LEFT must take precedence over that stale track.
        centres = {'right': [0., -.018, .7], 'left': [0., .04, .7]}
        for extra_mcp_error_px in (0., 25.):
            with self.subTest(extra_mcp_error_px=extra_mcp_error_px):
                metadata, associator, _ = self.confirmed(centres=centres)
                current = packet(metadata, 1, centres=centres)
                for row in current['frames'].values():
                    row['sdk_candidates'] = row['sdk_candidates'][1:]
                points = current['frames']['m02']['sdk_candidates'][0]['normalized_landmarks']
                for point in points:
                    point[1] -= 10./480.
                # One bad MCP must not let the other three supporting points
                # bypass the simultaneous-other-hand exclusion.
                points[17][1] -= extra_mcp_error_px/480.
                untouched = copy.deepcopy(current)
                result = associator.process(current)
                self.assertEqual(json_safe(current), json_safe(untouched))
                for camera in ('m01', 'm03'):
                    left = result['frames'][camera]['hands']['left']
                    self.assertTrue(left['observed'])
                    self.assertEqual(left['identity_source'], 'multiview_sdk_anchor')
                    self.assertEqual(left['source_candidate_id'], f'{camera}:1:left')
                right = result['frames']['m02']['hands']['right']
                self.assert_missing(right)
                self.assertTrue(right['identity_uncertain'])
                self.assertTrue(all(not row['hands']['right']['observed']
                    for row in result['frames'].values() if row is not None))
                rejected = result['multiview_identity']['single_view_continuation']['decisions']['m02']['right']
                self.assertTrue(any(item['reason'] == 'competes_with_other_current_multiview_projection'
                    and item['competing_side'] == 'left' for item in rejected['candidate_rejections']))

    def test_nearby_real_hands_with_current_multiview_evidence_are_both_retained(self):
        centres = {'right': [0., -.018, .7], 'left': [0., .04, .7]}
        metadata, associator, _ = self.confirmed(centres=centres)
        result = associator.process(packet(metadata, 1, centres=centres))
        for camera, row in result['frames'].items():
            for side in SIDES:
                hand = row['hands'][side]
                self.assertTrue(hand['observed'])
                self.assertEqual(hand['source_candidate_id'], f'{camera}:1:{side}')
                self.assertEqual(hand['identity_source'], 'multiview_sdk_anchor')

    def test_nearby_true_single_view_hand_can_continue_beside_other_multiview_hand(self):
        centres = {'right': [0., -.018, .7], 'left': [0., .04, .7]}
        metadata, associator, _ = self.confirmed(centres=centres)
        current = packet(metadata, 1, centres=centres)
        for camera in ('m01', 'm03'):
            current['frames'][camera]['sdk_candidates'] = current['frames'][camera]['sdk_candidates'][1:]
        result = associator.process(current)
        self.assert_current_candidate(result['frames']['m02']['hands']['right'], current, 0, 'right')
        for camera, row in result['frames'].items():
            left = row['hands']['left']
            self.assertTrue(left['observed'])
            self.assertEqual(left['source_candidate_id'], f'{camera}:1:left')
            self.assertEqual(left['identity_source'], 'multiview_sdk_anchor')

    def test_confirmed_tracks_can_cross_screen_x_with_distinct_current_palm_paths(self):
        metadata, associator, _ = self.confirmed()
        weak = {('m02', side): (side.title(), .6) for side in SIDES}
        for index in range(1, 14):
            x = -.10+index*.017
            current = only_m02(metadata, index, weak,
                {'right': [x, -.10, .65], 'left': [-x, .10, .70]})
            result = associator.process(current)
            for candidate, side in enumerate(SIDES):
                self.assert_current_candidate(result['frames']['m02']['hands'][side],
                    current, candidate, side)
        self.assertGreater(result['frames']['m02']['hands']['right']['keypoints'][0, 0],
            result['frames']['m02']['hands']['left']['keypoints'][0, 0])

    def test_converging_palm_paths_with_indistinguishable_detections_are_left_uncertain(self):
        metadata, associator, _ = self.confirmed()
        weak = {('m02', side): (side.title(), .5) for side in SIDES}
        for index in range(1, 13):
            remaining = 1-index/12
            centres = {'right': [-.10*remaining, -.10*remaining, .7],
                       'left': [.10*remaining, .10*remaining, .7]}
            result = associator.process(only_m02(metadata, index, weak, centres))
        # Once image geometry and SDK evidence are identical, neither input
        # order nor the stale trajectory is enough to distinguish the hands.
        for side in SIDES:
            self.assert_missing(result['frames']['m02']['hands'][side])

    def test_single_view_cannot_extend_multiview_support_lifetime_indefinitely(self):
        metadata, associator, _ = self.confirmed()
        for index in range(1, 30):
            result = associator.process(only_m02(metadata, index))
            for side in SIDES:
                self.assert_current_candidate(result['frames']['m02']['hands'][side],
                    only_m02(metadata, index), SIDES.index(side), side)
                self.assertEqual(result['frames']['m02']['hands'][side]
                    ['identity_last_multiview_support_timestamp_ns'], 1_000_000_000)
                self.assertAlmostEqual(result['frames']['m02']['hands'][side]
                    ['identity_multiview_support_age_s'], index*16_666_667e-9, places=8)
        result = associator.process(only_m02(metadata, 31))
        for side in SIDES:
            self.assert_missing(result['frames']['m02']['hands'][side])

    def test_missing_wrist_preserves_current_mcps_without_inventing_wrist_pixel(self):
        metadata, associator, _ = self.confirmed()
        current = only_m02(metadata, 1)
        for candidate in current['frames']['m02']['sdk_candidates']:
            candidate['normalized_landmarks'][0][1] = 1.2
        result = associator.process(current)
        for index, side in enumerate(SIDES):
            hand = result['frames']['m02']['hands'][side]
            self.assert_current_candidate(hand, current, index, side)
            self.assertFalse(hand['point_valid_mask'][0])
            self.assertTrue(np.isnan(hand['keypoints'][0]).all())
            self.assertGreater(hand['raw_keypoints'][0, 1], 480.)
            np.testing.assert_allclose(hand['keypoints'][[5, 9, 13, 17]],
                hand['raw_keypoints'][[5, 9, 13, 17]], atol=1e-5)

    def test_new_multiview_confirmation_can_restart_after_single_view_expiration(self):
        metadata, associator, _ = self.confirmed()
        expired = associator.process(only_m02(metadata, 31))
        self.assertTrue(all(not h['observed'] for h in expired['frames']['m02']['hands'].values()))
        restored = associator.process(packet(metadata, 32))
        for side in SIDES:
            self.assertTrue(restored['frames']['m02']['hands'][side]['observed'])
            self.assertNotEqual(restored['frames']['m02']['hands'][side]['identity_source'], 'single_view_temporal')
        current = only_m02(metadata, 33)
        result = associator.process(current)
        for index, side in enumerate(SIDES):
            self.assert_current_candidate(result['frames']['m02']['hands'][side], current, index, side)
            self.assertAlmostEqual(result['frames']['m02']['hands'][side]['identity_multiview_support_age_s'],
                16_666_667e-9, places=8)

    def test_raw_detector_coordinates_are_rectified_exactly_once_for_continuation(self):
        metadata, associator, _ = self.confirmed(raw=True)
        current = only_m02(metadata, 1)
        result = associator.process(current)
        for index, side in enumerate(SIDES):
            hand = result['frames']['m02']['hands'][side]
            self.assert_current_candidate(hand, current, index, side)
            centre = [-.10, -.10, .65] if side == 'right' else [.10, .10, .70]
            xyz = hand_points(np.asarray(centre))
            T = np.asarray(metadata['m02']['calibration']['T_camera_reference'])
            camera = xyz@T[:3, :3].T+T[:3, 3]
            q = camera@np.asarray(metadata['m02']['calibration']['K']).T
            expected = q[:, :2]/q[:, 2:]
            np.testing.assert_allclose(hand['keypoints'], expected, atol=4e-5)
            self.assertGreater(np.linalg.norm(hand['keypoints']-hand['raw_keypoints'], axis=-1).max(), 1.)
            self.assertEqual(hand['raw_keypoints_image_space'], 'raw')
            self.assertEqual(hand['observation_image_space'], 'rectified')
        self.assertEqual(result['frames']['m02']['sdk_candidates'], current['frames']['m02']['sdk_candidates'])


if __name__ == '__main__':
    unittest.main()
