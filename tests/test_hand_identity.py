"""Identity continuity uses detections; it never manufactures observations."""
import unittest

import numpy as np

from ego_hand_pipeline.config import TrackingConfig
from ego_hand_pipeline.hand_identity import HandIdentityTracker


def candidate(x, label, identifier, score=.99, y=.5):
    points = np.tile([x, y, 0.], (21, 1))
    points[1:, 0] += np.linspace(-.02, .02, 20)
    points[1:, 1] += np.linspace(-.01, .03, 20)
    return {'normalized_landmarks': points.tolist(), 'handedness_label': label,
        'handedness_score': score, 'source_candidate_id': identifier}


class HandIdentityTests(unittest.TestCase):
    def assign(self, tracker, candidates, frame, **kwargs):
        return tracker.assign(candidates, ('left', 'right'), (1000, 800),
            timestamp_ns=1_700_000_000_000_000_000+frame*100_000_000, **kwargs)

    def test_crossing_keeps_identity_despite_opposite_sdk_labels(self):
        tracker = HandIdentityTracker()
        for frame in range(9):
            left_x = .2+.075*frame
            left = candidate(left_x, 'Right' if frame in (3, 4) else 'Left', 'physical-L')
            right = candidate(1-left_x, 'Left' if frame in (3, 4) else 'Right', 'physical-R')
            # Detector array order is not an identity.
            points = [left, right] if frame % 2 else [right, left]
            result = self.assign(tracker, points, frame)
            if frame == 4:
                self.assertFalse(result['left']['detected'])
                self.assertIn('ambiguous_overlapping_candidates', result['left']['rejected_reasons'])
                continue
            self.assertEqual(result['left']['source_candidate_id'], 'physical-L')
            self.assertEqual(result['right']['source_candidate_id'], 'physical-R')
        self.assertGreater(result['left']['keypoints'][0, 0], result['right']['keypoints'][0, 0])

    def test_single_candidate_wrong_high_confidence_label_stays_with_motion(self):
        tracker = HandIdentityTracker()
        for frame in range(5):
            item = candidate(.6+.02*frame, 'Left' if frame == 4 else 'Right', 'same-hand')
            result = self.assign(tracker, [item], frame)
            self.assertEqual(result['right']['source_candidate_id'], 'same-hand')
            self.assertFalse(result['left']['detected'])
        right = result['right']
        self.assertEqual(right['original_sdk_label'], 'Left')
        self.assertEqual(right['original_sdk_score'], .99)
        self.assertEqual(right['assigned_side'], 'right')
        self.assertEqual(right['identity_source'], 'trajectory')
        self.assertTrue(right['relabeled'])

    def test_low_classifier_score_does_not_discard_motion_supported_pixels(self):
        tracker = HandIdentityTracker()
        for frame in range(4):
            score = .99 if frame < 2 else .1
            item = candidate(.65+.01*frame, 'Right', 'R', score)
            result = self.assign(tracker, [item], frame)
            self.assertTrue(result['right']['observed'])
            expected = np.asarray(item['normalized_landmarks'], np.float32)[:, :2]*[1000, 800]
            np.testing.assert_allclose(result['right']['keypoints'], expected, atol=1e-4)
            self.assertTrue(np.isnan(result['right']['scores']).all())

    def test_two_identical_sdk_labels_are_not_hard_filtered(self):
        tracker = HandIdentityTracker()
        result = self.assign(tracker,
            [candidate(.2, 'Right', 'screen-L'), candidate(.8, 'Right', 'screen-R')], 0)
        self.assertEqual(result['left']['source_candidate_id'], 'screen-L')
        self.assertEqual(result['right']['source_candidate_id'], 'screen-R')
        self.assertEqual(result['left']['identity_source'], 'spatial_bootstrap_unverified')
        self.assertFalse(result['left']['anatomical_side_verified'])
        self.assertEqual(tracker.last_diagnostics['initialized_tracks'], ['left', 'right'])

    def test_short_occlusion_outputs_only_missing_and_reappearance_preserves_id(self):
        tracker = HandIdentityTracker()
        for frame in range(3):
            self.assign(tracker, [candidate(.6+.02*frame, 'Right', 'R')], frame)
        for frame in (3, 4):
            result = self.assign(tracker, [], frame)
            self.assertFalse(result['right']['detected'])
            self.assertFalse(result['right']['is_prediction'])
            self.assertTrue(np.isnan(np.asarray(result['right']['keypoints'], float)).all())
            self.assertIn('right', tracker._tracks)
        result = self.assign(tracker, [candidate(.7, 'Left', 'R')], 5)
        self.assertEqual(result['right']['source_candidate_id'], 'R')
        self.assertEqual(result['right']['identity_source'], 'trajectory')

    def test_long_missing_expires_state_and_reinitializes_without_ghost(self):
        tracker = HandIdentityTracker({'max_missing_s': .4, 'max_prediction_s': .2})
        self.assign(tracker, [candidate(.7, 'Right', 'R')], 0)
        result = self.assign(tracker, [], 5)
        self.assertFalse(result['right']['observed'])
        self.assertNotIn('right', tracker._tracks)
        self.assertEqual(tracker.last_diagnostics['expired_tracks'], ['right'])
        result = self.assign(tracker, [candidate(.25, 'Right', 'R-new')], 6)
        self.assertTrue(result['right']['observed'])
        self.assertEqual(tracker.last_diagnostics['reinitialized_tracks'], ['right'])

    def test_ambiguous_bootstrap_is_rejected_without_filling(self):
        tracker = HandIdentityTracker()
        result = self.assign(tracker, [candidate(.5, None, 'unknown', score=None)], 0)
        self.assertFalse(result['left']['detected'])
        self.assertFalse(result['right']['detected'])
        self.assertEqual(len(tracker._tracks), 0)
        self.assertIn('ambiguous_assignment_margin', result['right']['rejected_reasons'])

    def test_motion_gate_rejects_teleport_instead_of_clamping_pixels(self):
        tracker = HandIdentityTracker()
        for frame in range(10):
            self.assign(tracker, [candidate(.65, 'Right', 'R')], frame)
        result = self.assign(tracker, [candidate(.05, 'Right', 'teleport')], 10)
        self.assertFalse(result['right']['observed'])
        self.assertFalse(result['right']['predicted'])

    def test_point_domain_mask_and_missing_wrist_preserve_native_pixels(self):
        tracker = HandIdentityTracker()
        self.assign(tracker, [candidate(.7, 'Right', 'R')], 0)
        self.assign(tracker, [candidate(.7, 'Right', 'R')], 1)
        self.assign(tracker, [candidate(.7, 'Right', 'R')], 2)
        item = candidate(.7, 'Right', 'R')
        item['normalized_landmarks'][2][0] = 1.2
        domain = np.ones((800, 1000), bool)
        domain[399:402, 699:702] = False
        result = self.assign(tracker, [item], 3, domain_mask=domain)['right']
        self.assertTrue(result['observed'])
        self.assertFalse(result['point_valid_mask'][0])
        self.assertFalse(result['point_valid_mask'][2])
        self.assertTrue(np.isnan(result['keypoints'][[0, 2]]).all())
        self.assertGreater(result['raw_keypoints'][2, 0], 1000)
        self.assertFalse(result['point_confidence_available'])

    def test_timestamp_order_and_resolution_changes_are_rejected(self):
        tracker = HandIdentityTracker()
        self.assign(tracker, [], 0)
        with self.assertRaisesRegex(ValueError, 'strictly increase'):
            self.assign(tracker, [], 0)
        with self.assertRaisesRegex(ValueError, 'integer capture'):
            tracker.assign([], resolution=(1000, 800), timestamp_ns=1.5)
        with self.assertRaisesRegex(ValueError, 'resolution changed'):
            tracker.assign([], resolution=(800, 1000), timestamp_ns=1_800_000_000_000_000_000)

    def test_requested_single_side_still_reserves_the_other_hand(self):
        tracker = HandIdentityTracker()
        result = tracker.assign([candidate(.2, 'Left', 'L')], ('right',), (1000, 800), 0)
        self.assertFalse(result['right']['observed'])
        self.assertIn('left', tracker._tracks)

    def test_memory_is_bounded_and_trackingconfig_aliases_are_supported(self):
        settings = TrackingConfig(identity_mode='trajectory', identity_lost_timeout_s=.8,
            identity_max_prediction_s=.3, identity_bootstrap_handedness=.85)
        tracker = HandIdentityTracker(settings)
        self.assertEqual(tracker.settings.max_missing_s, .8)
        self.assertEqual(tracker.settings.max_prediction_s, .3)
        self.assertEqual(tracker.settings.bootstrap_handedness, .85)
        for frame in range(500):
            self.assign(tracker, [candidate(.2, 'Left', 'L'), candidate(.8, 'Right', 'R')], frame)
        self.assertLessEqual(len(tracker._tracks), 2)
        self.assertEqual({side: len(track.history) for side, track in tracker._tracks.items()},
            {'left': 32, 'right': 32})
        self.assertEqual({side: len(track.label_history) for side, track in tracker._tracks.items()},
            {'left': 32, 'right': 32})

    def test_persistent_reliable_opposition_is_not_self_reinforced_by_motion(self):
        tracker = HandIdentityTracker()
        for frame in range(8):
            self.assign(tracker, [candidate(.65, 'Right', 'physical-hand')], frame)
        initial_observed = tracker._tracks['right'].observed_ns
        for frame in range(8, 13):
            result = self.assign(tracker, [candidate(.65, 'Left', 'physical-hand')], frame)
            if frame >= 9:
                self.assertFalse(result['right']['observed'])
                self.assertTrue(any('sdk_side_conflict' in reason for reason in result['right']['rejected_reasons']))
                self.assertFalse(result['right']['is_prediction'])
        # First brief conflict can be accepted; later rejected evidence must
        # not keep the wrong anatomical assignment alive indefinitely.
        self.assertEqual(tracker._tracks['right'].observed_ns,
            initial_observed+100_000_000)

    def test_new_opposite_hand_cannot_hijack_a_tentative_anatomical_track(self):
        tracker = HandIdentityTracker()
        self.assign(tracker, [candidate(.53, 'Left', 'edge-hand')], 0)
        self.assign(tracker, [candidate(.54, 'Left', 'edge-hand')], 1)
        result = self.assign(tracker, [candidate(.55, 'Right', 'new-hand')], 2)
        self.assertFalse(result['left']['observed'])
        self.assertIn('unconfirmed_track_opposed_by_reliable_sdk_side', result['left']['rejected_reasons'])
        self.assertEqual(len(tracker._tracks['left'].history), 2)

    def test_new_partial_hand_cannot_bootstrap_from_an_offscreen_wrist(self):
        tracker = HandIdentityTracker()
        item = candidate(.6, 'Left', 'partial')
        item['normalized_landmarks'][0][1] = 1.01
        result = self.assign(tracker, [item], 0)
        self.assertFalse(result['left']['observed'])
        self.assertIn('bootstrap_requires_visible_current_wrist', result['left']['rejected_reasons'])
        self.assertEqual(len(tracker._tracks), 0)

    def test_missing_wrist_does_not_switch_the_motion_measurement_reference(self):
        tracker = HandIdentityTracker()
        for frame in range(3):
            self.assign(tracker, [candidate(.7, 'Right', 'R')], frame)
        before = tracker._tracks['right'].mean[:2].copy()
        item = candidate(.7, 'Right', 'R')
        item['normalized_landmarks'][0] = [-.4, -.5, 0.]
        result = self.assign(tracker, [item], 3)['right']
        self.assertTrue(result['observed'])
        self.assertFalse(result['point_valid_mask'][0])
        np.testing.assert_allclose(tracker._tracks['right'].mean[:2], before, atol=1e-8)

    def test_missing_palm_points_remain_unsupported_for_identity(self):
        tracker = HandIdentityTracker()
        for frame in range(3):
            self.assign(tracker, [candidate(.7, 'Right', 'R')], frame)
        item = candidate(.7, 'Right', 'R')
        for index in (5, 9):
            item['normalized_landmarks'][index][0] = 1.5
        result = self.assign(tracker, [item], 3)
        self.assertFalse(result['right']['observed'])
        self.assertEqual(tracker.last_diagnostics['valid_candidate_count'], 0)

    def test_periodic_same_label_cannot_reset_majority_reliable_opposition(self):
        tracker = HandIdentityTracker()
        step = 16_666_667
        for frame in range(8):
            tracker.assign([candidate(.7, 'Right', 'physical')], ('right',), (1000, 800), frame*step)
        original_id = tracker._tracks['right'].trajectory_id
        relabeled, original_updates = 0, []
        for frame in range(200):
            label = 'Right' if frame % 4 == 3 else 'Left'
            result = tracker.assign([candidate(.7, label, 'physical')], ('right',),
                (1000, 800), (frame+8)*step)['right']
            relabeled += int(result['observed'] and result['relabeled'])
            track = tracker._tracks.get('right')
            if track is not None and track.trajectory_id == original_id:
                original_updates.append(track.observed_ns)
        # The vulnerable implementation accepted150strong opposing labels.
        self.assertLess(relabeled, 40)
        self.assertLess(max(original_updates), (8+40)*step)
        self.assertFalse('right' in tracker._tracks and tracker._tracks['right'].trajectory_id == original_id)

    def test_uncertain_identity_requires_four_consecutive_reliable_agreements(self):
        tracker = HandIdentityTracker()
        step = 16_666_667
        for frame in range(8):
            tracker.assign([candidate(.7, 'Right', 'physical')], ('right',), (1000, 800), frame*step)
        for frame in range(8, 12):
            tracker.assign([candidate(.7, 'Left', 'physical')], ('right',), (1000, 800), frame*step)
        self.assertTrue(tracker._tracks['right'].identity_uncertain)
        observed = tracker._tracks['right'].observed_ns
        for frame in range(12, 15):
            result = tracker.assign([candidate(.7, 'Right', 'physical')], ('right',), (1000, 800), frame*step)
            self.assertFalse(result['right']['observed'])
            self.assertEqual(tracker._tracks['right'].observed_ns, observed)
        # Missing and weak classifier evidence cannot complete the recovery.
        tracker.assign([], ('right',), (1000, 800), 15*step)
        result = tracker.assign([candidate(.7, 'Right', 'physical', score=.1)], ('right',), (1000, 800), 16*step)
        self.assertFalse(result['right']['observed'])
        for frame in range(17, 20):
            result = tracker.assign([candidate(.7, 'Right', 'physical')], ('right',), (1000, 800), frame*step)
            self.assertFalse(result['right']['observed'])
        result = tracker.assign([candidate(.7, 'Right', 'physical')], ('right',), (1000, 800), 20*step)
        self.assertTrue(result['right']['observed'])
        self.assertFalse(tracker._tracks['right'].identity_uncertain)
        self.assertEqual(len(tracker._tracks['right'].label_history), 4)


if __name__ == '__main__':
    unittest.main()
