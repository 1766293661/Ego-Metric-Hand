"""Pixel-centre inversion, capture integrity and bounded retry worker contracts."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from ego_hand_pipeline.detection_recovery import (
    augment_image, restore_augmented_xy, restore_recovery_candidate,
    recovery_settings, run_recovery_requests,
)


def candidate():
    xy = np.column_stack([np.linspace(.2, .8, 21), np.linspace(.3, .7, 21)])
    return {'normalized_landmarks': np.column_stack([xy, np.full(21, .13)]).tolist(),
        'handedness_label': 'Right', 'handedness_score': .97,
        'world_landmarks_m_diagnostic': np.zeros((21, 3)).tolist()}


class RecoveryGeometryTests(unittest.TestCase):
    def test_all_discrete_pixels_return_to_nonsquare_source_with_crop_offset(self):
        source = np.arange(7*11).reshape(7, 11)
        for mirrored in (False, True):
            for angle in (0, 90, 180, 270):
                image = augment_image(source, rotation_degrees=angle, mirror=mirrored)
                yy, xx = np.indices(image.shape)
                recovered = restore_augmented_xy(np.column_stack([xx.ravel(), yy.ravel()]),
                    [101, 203, 112, 210], rotation_degrees=angle, mirror=mirrored)
                rx, ry = recovered.astype(int).T
                np.testing.assert_array_equal(source[ry-203, rx-101], image.ravel())
                self.assertEqual(len({tuple(p) for p in recovered}), source.size)

    def test_current_candidate_xy_restored_once_labels_inverted_and_z_not_reused(self):
        value, variant = candidate(), {'name': 'test', 'rotation_degrees': 90, 'mirror': True,
            'scope': 'roi', 'threshold': .3}
        before = copy.deepcopy(value)
        restored = restore_recovery_candidate(value, [100, 50, 300, 150], [640, 480], variant,
            camera_id='m02', frame_index=17, variant_index=2, search_index=1, index=0)
        # Clockwise90 on a mirrored200x100 crop: (u,v)=(20,60) -> raw=(239,129).
        np.testing.assert_allclose(restored['raw_keypoints'][0], [239., 129.])
        np.testing.assert_allclose(restored['normalized_landmarks'][0][:2], [239/640, 129/480])
        self.assertTrue(all(p[2] is None for p in restored['normalized_landmarks']))
        self.assertEqual(restored['augmented_sdk_candidate'], before)
        self.assertEqual(value, before)
        self.assertEqual(restored['handedness_label'], 'Left')
        self.assertEqual(restored['handedness_score'], .97)
        self.assertIsNone(restored['world_landmarks_m_diagnostic'])
        self.assertEqual(restored['observation_source'], 'mediapipe_image_augmentation_current_frame')
        self.assertFalse(restored['identity_assigned'])
        self.assertFalse(restored['predicted'])
        self.assertFalse(restored['augmentation_transform']['undistortion_applied'])
        json.dumps(restored, allow_nan=False)

    def test_invalid_landmarks_preserved_not_clipped_or_replaced(self):
        value = candidate()
        value['normalized_landmarks'][0] = [1.5, -.1, .1]
        value['normalized_landmarks'][1] = [float('nan'), .5, .1]
        variant = {'name': 'full', 'rotation_degrees': 0, 'mirror': False, 'scope': 'full', 'threshold': .3}
        out = restore_recovery_candidate(value, [0, 0, 640, 480], [640, 480], variant,
            camera_id='m01', frame_index=0, variant_index=0, index=0)
        self.assertEqual(out['raw_keypoints'][0], [960., -48.])
        self.assertIsNone(out['raw_keypoints'][1][0])
        self.assertEqual(out['point_valid_mask'][:2], [False, False])

    def test_collapsed_high_handedness_score_never_makes_candidate_eligible(self):
        value = candidate()
        value['normalized_landmarks'] = [[.5, .5, .1]]*21
        variant = {'name': 'roi', 'rotation_degrees': 0, 'mirror': False, 'scope': 'roi', 'threshold': .3}
        out = restore_recovery_candidate(value, [10, 10, 210, 210], [640, 480], variant,
            camera_id='m02', frame_index=2, variant_index=0, index=0)
        self.assertFalse(out['candidate_quality']['geometry_eligible'])
        self.assertIn('collapsed_or_too_small_palm', out['candidate_quality']['rejection_reasons'])
        self.assertEqual(out['handedness_score'], .97)
        self.assertEqual(len(out['augmented_sdk_candidate']['normalized_landmarks']), 21)

    def test_unbounded_or_ambiguous_settings_are_rejected(self):
        values = [{'num_hands': 2.0}, {'num_hands': True}, {'max_calls_per_frame': 0},
                  {'max_calls_per_frame': 17}, {'variants': []}, {'unknown': 1},
                  {'variants': [{'rotation_degrees': 45}]}, {'variants': [{'mirror': 1}]},
                  {'variants': [{'threshold': float('nan')}]},
                  {'variants': [{'name': 'same'}, {'name': 'same'}]},
                  {'minimum_palm_width_px': -1}]
        for value in values:
            with self.subTest(value=value), self.assertRaises(ValueError):
                recovery_settings(value)


class RecoveryWorkerTests(unittest.TestCase):
    def make_request(self, root, **changes):
        (root/'source.mp4').write_bytes(b'fake-source-video')
        (root/'model.task').write_bytes(b'fake-current-model')
        (root/'timestamps.txt').write_text('1000\n2000\n3000\n4000\n', encoding='utf-8')
        data = {'camera_id': 'm02', 'source_video': 'source.mp4', 'model_path': 'model.task',
            'source_timestamps': 'timestamps.txt', 'resolution': [64, 48],
            'settings': {'variants': [
                {'name': 'full', 'mirror': True, 'threshold': .3},
                {'name': 'full_low', 'mirror': False, 'rotation_degrees': 180, 'threshold': .1},
                {'name': 'roi', 'scope': 'roi', 'threshold': .3}], 'max_calls_per_frame': 4},
            'requests': [
                {'frame_index': 1, 'timestamp_ns': 2000, 'searches': [
                    {'side': 'left', 'roi_xyxy': [10, 5, 30, 25], 'anchor': 'search-only'},
                    {'side': 'right', 'roi_xyxy': [30, 10, 60, 30]}]},
                {'frame_index': 3, 'timestamp_ns': 4000, 'missing_sides': ['left']},
            ], **changes}
        path = root/'requests.json'
        path.write_text(json.dumps(data), encoding='utf-8')
        return path, data

    def factories(self, *, empty=False, timestamp_delta=0, short=False, gap=False, mutate=None):
        state = SimpleNamespace(calls=[], decoded=[], detectors_created=[], detectors_closed=[], stream_closed=False)

        class Detector:
            def __init__(self, model, settings):
                self.settings = settings
                self.provenance = {'api': 'fake-image', 'running_mode': 'IMAGE', 'settings': settings}
                state.detectors_created.append(settings)

            def process(self, image):
                state.calls.append((state.decoded[-1], list(image.shape[1::-1]), self.settings))
                if mutate is not None:
                    mutate()
                return [] if empty else [candidate()]

            def close(self):
                state.detectors_closed.append(self.settings)

        def frames(data, resolution, last_frame):
            state.last_requested = last_frame
            try:
                for native in range(last_frame if short else last_frame+5):
                    if gap and native == 1:
                        continue
                    if native == 2 and not gap:
                        self.assertEqual(len(state.calls), 4)
                    state.decoded.append(native)
                    yield SimpleNamespace(frame_index=native, timestamp_ns=(native+1)*1000+timestamp_delta,
                        image_bgr=np.full((48, 64, 3), native, np.uint8))
            finally:
                state.stream_closed = True
        return Detector, frames, state

    def test_one_decode_per_frame_and_full_retry_not_duplicated_for_two_hands(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            request, _ = self.make_request(root)
            before = request.read_bytes()
            detector, frames, state = self.factories()
            result = run_recovery_requests(request, root/'result', progress=False,
                detector_factory=detector, frame_iterator_factory=frames)
            manifest = json.loads(result.read_text())
            rows = [json.loads(line) for line in Path(manifest['results_path']).read_text().splitlines()]
            self.assertEqual(state.decoded, [0, 1, 2, 3])
            self.assertEqual([i[0] for i in state.calls], [1, 1, 1, 1, 3, 3])
            self.assertEqual([i[1] for i in state.calls], [[64, 48], [64, 48], [20, 20], [30, 20], [64, 48], [64, 48]])
            self.assertEqual(manifest['inference_calls'], 6)
            self.assertEqual(manifest['candidate_count'], 6)
            self.assertEqual(len(state.detectors_created), 2)
            self.assertEqual(len(state.detectors_closed), 2)
            self.assertTrue(state.stream_closed)
            self.assertEqual([r['timestamp_ns'] for r in rows], [2000, 4000])
            self.assertEqual(rows[0]['searches'][0]['anchor'], 'search-only')
            self.assertEqual(rows[0]['missing_sides'], ['left', 'right'])
            self.assertEqual([len(r['recovery_candidates']) for r in rows], [4, 2])
            ids = [c['source_candidate_id'] for r in rows for c in r['recovery_candidates']]
            self.assertEqual(len(ids), len(set(ids)))
            self.assertTrue(all(not r['predicted_pixels_used'] and not r['identity_assignment_performed'] for r in rows))
            self.assertTrue(all(c['detector_input_pixels_sha256'] for r in rows for c in r['recovery_candidates']))
            self.assertEqual(manifest['streaming']['maximum_decoded_source_frames_retained'], 1)
            self.assertTrue(json.loads((result.parent/'progress.json').read_text())['complete'])
            self.assertEqual(before, request.read_bytes())
            with self.assertRaises(FileExistsError):
                run_recovery_requests(request, root/'result', progress=False,
                    detector_factory=detector, frame_iterator_factory=frames)

    def test_empty_detector_outputs_stay_missing_and_empty_requests_do_not_decode(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            request, _ = self.make_request(root)
            detector, frames, state = self.factories(empty=True)
            path = run_recovery_requests(request, root/'result', progress=False,
                detector_factory=detector, frame_iterator_factory=frames)
            meta = json.loads(path.read_text())
            rows = [json.loads(line) for line in Path(meta['results_path']).read_text().splitlines()]
            self.assertTrue(all(r['recovery_candidates'] == [] for r in rows))
            request, _ = self.make_request(root, requests=[])
            detector, frames, state = self.factories()
            path = run_recovery_requests(request, root/'empty', progress=False,
                detector_factory=detector, frame_iterator_factory=frames)
            self.assertEqual(json.loads(path.read_text())['frame_count'], 0)
            self.assertEqual(state.decoded, [])
            self.assertEqual(state.detectors_created, [])

    def test_capture_failure_closes_resources_and_does_not_publish_completion(self):
        for failure in ({'timestamp_delta': 1}, {'short': True}, {'gap': True}):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                request, _ = self.make_request(root)
                detector, frames, state = self.factories(**failure)
                with self.assertRaises(ValueError):
                    run_recovery_requests(request, root/'result', progress=False,
                        detector_factory=detector, frame_iterator_factory=frames)
                self.assertFalse((root/'result/manifest.json').exists())
                self.assertTrue(state.stream_closed)
                self.assertEqual(len(state.detectors_created), len(state.detectors_closed))

    def test_invalid_exposure_schema_and_call_budget_fail_before_inference(self):
        options = [
            {'requests': [{'frame_index': 1, 'timestamp_ns': 1000, 'missing_sides': ['left']},
                          {'frame_index': 1, 'timestamp_ns': 2000, 'missing_sides': ['right']}]},
            {'requests': [{'frame_index': 1, 'timestamp_ns': 2000, 'missing_sides': ['left']},
                          {'frame_index': 2, 'timestamp_ns': 1000, 'missing_sides': ['left']}]},
            {'requests': [{'frame_index': 1, 'timestamp_ns': 1000, 'searches': [7]}]},
            {'requests': [{'frame_index': 1, 'timestamp_ns': 1000, 'missing_sides': [['left']]}]},
            {'settings': {'variants': [{'scope': 'full'}, {'scope': 'roi'}], 'max_calls_per_frame': 1}},
        ]
        for changes in options:
            with self.subTest(changes=changes), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                request, _ = self.make_request(root, **changes)
                detector, frames, state = self.factories()
                with self.assertRaises(ValueError):
                    run_recovery_requests(request, root/'result', progress=False,
                        detector_factory=detector, frame_iterator_factory=frames)
                self.assertEqual(state.calls, [])
                self.assertFalse((root/'result/manifest.json').exists())

    def test_model_or_request_mutation_never_publishes_a_valid_checkpoint(self):
        for changed in ('model.task', 'requests.json', 'timestamps.txt'):
            with self.subTest(changed=changed), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                request, _ = self.make_request(root)
                detector, frames, state = self.factories(mutate=lambda: (root/changed).write_bytes(b'changed'))
                with self.assertRaises(ValueError):
                    run_recovery_requests(request, root/'result', progress=False,
                        detector_factory=detector, frame_iterator_factory=frames)
                self.assertFalse((root/'result/manifest.json').exists())
                self.assertTrue(state.stream_closed)
                self.assertEqual(len(state.detectors_created), len(state.detectors_closed))


if __name__ == '__main__':
    unittest.main()
