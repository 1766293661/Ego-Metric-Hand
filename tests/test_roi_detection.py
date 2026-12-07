"""Current crop detection geometry and bounded sequential worker contracts."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from ego_hand_pipeline.roi_detection import (
    normalize_roi, restore_crop_candidate, run_roi_requests,
)


def candidate():
    points = np.tile([.25, .75, .125], (21, 1))
    points[1] = [.5, .5, -.25]
    return {'normalized_landmarks': points.tolist(), 'handedness_label': 'Left',
        'handedness_score': .97, 'world_landmarks_m_diagnostic': np.zeros((21, 3)).tolist()}


class CropGeometryTests(unittest.TestCase):
    def restore(self, value=None, **options):
        return restore_crop_candidate(value or candidate(), [100, 50, 300, 150], [640, 480],
            camera_id='m02', frame_index=17, side='left', index=0, **options)

    def test_nonzero_offset_and_nonsquare_xy_mapping_once_keeps_crop_depth(self):
        original = candidate()
        before = copy.deepcopy(original)
        restored = self.restore(original)
        np.testing.assert_allclose(restored['raw_keypoints'][0], [150., 125.])
        np.testing.assert_allclose(restored['raw_keypoints'][1], [200., 100.])
        np.testing.assert_allclose(restored['normalized_landmarks'][0][:2], [150/640., 125/480.])
        self.assertTrue(all(point[2] is None for point in restored['normalized_landmarks']))
        self.assertEqual(restored['cropped_normalized_landmarks'], before['normalized_landmarks'])
        self.assertEqual(original, before)
        self.assertEqual(restored['roi_input_resolution'], [200, 100])
        self.assertFalse(restored['identity_assigned'])
        self.assertFalse(restored['is_prediction'])
        self.assertEqual(restored['handedness_label'], 'Left')
        json.dumps(restored, allow_nan=False)

    def test_invalid_or_outside_crop_points_are_preserved_and_flagged_not_clipped(self):
        value = candidate()
        value['normalized_landmarks'][0] = [1.1, .2, 0.]
        value['normalized_landmarks'][1] = [-.1, .8, 0.]
        value['normalized_landmarks'][2] = [float('nan'), .1, 0.]
        restored = self.restore(value)
        self.assertEqual(restored['roi_point_valid_mask'][:3], [False]*3)
        self.assertAlmostEqual(restored['raw_keypoints'][0][0], 320.)
        self.assertAlmostEqual(restored['raw_keypoints'][1][0], 80.)
        self.assertIsNone(restored['raw_keypoints'][2][0])
        self.assertTrue(all(restored['roi_point_valid_mask'][3:]))

    def test_clamping_expands_rounding_and_uses_actual_crop_geometry(self):
        self.assertEqual(normalize_roi([-2.4, -1., 53.1, 79.2], [100, 80]), [0, 0, 54, 80])
        self.assertEqual(normalize_roi([-1e30, -1e30, 1e30, 1e30], [100, 80]), [0, 0, 100, 80])
        for bounds in ([20, 20, 10, 30], [0, 0, 0, 2], [100, 2, 120, 20],
                       [0, 0, float('inf'), 20], [0, 1, 20], [0, 0, .1, 1.]):
            with self.subTest(bounds=bounds), self.assertRaises(ValueError):
                normalize_roi(bounds, [100, 80])
        with self.assertRaisesRegex(ValueError, 'actual integer'):
            restore_crop_candidate(candidate(), [-1, 0, 50, 50], [100, 80],
                camera_id='m01', frame_index=0, side='left', index=0)

    def test_candidate_ids_include_request_to_avoid_collisions_for_same_frame_crop_variants(self):
        self.assertNotEqual(self.restore(request_index=0)['source_candidate_id'],
                            self.restore(request_index=1)['source_candidate_id'])


class RoiWorkerTests(unittest.TestCase):
    def make_request(self, root, requests=None, with_timestamps=True):
        video, model, stamps = root/'source.mp4', root/'model.task', root/'capture.txt'
        video.write_bytes(b'fake-video-bytes')
        model.write_bytes(b'fake-model-bytes')
        stamps.write_text('1000000000\n1020000000\n1040000000\n1060000000\n', encoding='utf-8')
        value = {'camera_id': 'm02', 'source_video': str(video), 'model_path': str(model),
            'source_video_sha256': hashlib.sha256(video.read_bytes()).hexdigest(),
            'resolution': [64, 48], 'requests': requests if requests is not None else [
                {'frame_index': 1, 'timestamp_ns': 1_020_000_000, 'side': 'left', 'roi_xyxy': [10, 5, 30, 25],
                 'roi_origin': {'method': 'neighbor_box_interpolation_for_search_only'}},
                {'frame_index': 1, 'timestamp_ns': 1_020_000_000, 'side': 'right', 'roi_xyxy': [30, 10, 60, 30]},
                {'frame_index': 3, 'timestamp_ns': 1_060_000_000, 'side': 'left', 'roi_xyxy': [-2, 3, 23.2, 30]},
            ]}
        if with_timestamps:
            value['source_timestamps'] = str(stamps)
        path = root/'requests.json'
        path.write_text(json.dumps(value), encoding='utf-8')
        return path, value

    def make_factories(self, *, empty=False, wrong_timestamp=False, short=False):
        state = SimpleNamespace(calls=[], decoded=[], frame_generator_closed=False, detector_closed=False)

        class Detector:
            provenance = {'api': 'fake-image', 'running_mode': 'IMAGE'}

            def __init__(self, model, settings):
                state.model = model
                state.settings = settings

            def process(self, crop):
                # Request inference must occur before the generator advances to
                # any next native frame, rather than after building a frame list.
                state.calls.append((state.decoded[-1], crop.shape, int(crop[0, 0, 0])))
                return [] if empty else [candidate()]

            def close(self):
                state.detector_closed = True

        def frames(data, resolution, last_frame):
            self.assertEqual(resolution, (64, 48))
            self.assertEqual(last_frame, 3)
            try:
                for i in range(3 if short else last_frame+4):
                    if i == 2:
                        self.assertEqual([row[0] for row in state.calls], [1, 1])
                    state.decoded.append(i)
                    yield SimpleNamespace(frame_index=i, timestamp_ns=1_000_000_000+i*20_000_000+(1 if wrong_timestamp else 0),
                        image_bgr=np.full((48, 64, 3), i, np.uint8))
            finally:
                state.frame_generator_closed = True
        return Detector, frames, state

    def test_worker_is_sequential_processes_two_rois_without_redecoding_and_preserves_capture(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            request, original = self.make_request(root)
            before = request.read_bytes()
            detector, frames, state = self.make_factories()
            result = run_roi_requests(request, root/'results', progress=False,
                detector_factory=detector, frame_iterator_factory=frames)
            manifest = json.loads(result.read_text(encoding='utf-8'))
            values = [json.loads(line) for line in Path(manifest['results_path']).read_text(encoding='utf-8').splitlines()]
            self.assertEqual(manifest['request_count'], 3)
            self.assertEqual(manifest['candidate_count'], 3)
            self.assertEqual(state.decoded, [0, 1, 2, 3])
            self.assertEqual([row[0] for row in state.calls], [1, 1, 3])
            self.assertEqual([row[1][:2] for row in state.calls], [(20, 20), (20, 30), (27, 24)])
            self.assertEqual([row['timestamp_ns'] for row in values], [1_020_000_000, 1_020_000_000, 1_060_000_000])
            self.assertEqual([row['side_requested'] for row in values], ['left', 'right', 'left'])
            self.assertTrue(all(row['capture_timestamp_validated'] for row in values))
            self.assertEqual(values[0]['roi_origin'], original['requests'][0]['roi_origin'])
            self.assertEqual(values[2]['requested_roi_xyxy'], [-2, 3, 23.2, 30])
            self.assertEqual(values[2]['roi_xyxy'], [0, 3, 24, 30])
            self.assertTrue(state.frame_generator_closed)
            self.assertTrue(state.detector_closed)
            self.assertTrue(json.loads((result.parent/'progress.json').read_text())['complete'])
            self.assertEqual(request.read_bytes(), before)
            with self.assertRaises(FileExistsError):
                run_roi_requests(request, root/'results', progress=False,
                    detector_factory=detector, frame_iterator_factory=frames)

    def test_empty_results_stay_empty_without_prediction_or_fill(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            request, _ = self.make_request(root, with_timestamps=False)
            detector, frames, state = self.make_factories(empty=True)
            path = run_roi_requests(request, root/'results', progress=False,
                detector_factory=detector, frame_iterator_factory=frames)
            manifest = json.loads(path.read_text())
            rows = [json.loads(line) for line in Path(manifest['results_path']).read_text().splitlines()]
            self.assertTrue(all(row['candidates'] == [] for row in rows))
            self.assertTrue(all(not row['capture_timestamp_validated'] for row in rows))
            self.assertEqual(manifest['candidate_count'], 0)

    def test_timestamp_disagreement_leaves_no_complete_manifest_and_closes_resources(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            request, _ = self.make_request(root)
            detector, frames, state = self.make_factories(wrong_timestamp=True)
            with self.assertRaisesRegex(ValueError, 'timestamp disagrees'):
                run_roi_requests(request, root/'results', progress=False,
                    detector_factory=detector, frame_iterator_factory=frames)
            self.assertFalse((root/'results/manifest.json').exists())
            self.assertTrue((root/'results/candidates.partial.jsonl').exists())
            self.assertTrue(state.frame_generator_closed)
            self.assertTrue(state.detector_closed)

    def test_early_video_end_is_not_silently_completed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            request, _ = self.make_request(root)
            detector, frames, state = self.make_factories(short=True)
            with self.assertRaisesRegex(ValueError, 'ended before'):
                run_roi_requests(request, root/'results', progress=False,
                    detector_factory=detector, frame_iterator_factory=frames)
            self.assertFalse((root/'results/manifest.json').exists())
            self.assertTrue(state.detector_closed)

    def test_requests_must_be_monotonic_with_one_capture_timestamp_per_native_frame(self):
        for mode in ('out_of_order', 'same_native_different_timestamp', 'invalid_side'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                request, value = self.make_request(root)
                if mode == 'out_of_order':
                    value['requests'].reverse()
                elif mode == 'same_native_different_timestamp':
                    value['requests'][1]['timestamp_ns'] += 1
                else:
                    value['requests'][0]['side'] = 'auto'
                request.write_text(json.dumps(value), encoding='utf-8')
                with self.assertRaises(ValueError):
                    run_roi_requests(request, root/'results', progress=False)
                self.assertFalse((root/'results/manifest.json').exists())

    def test_empty_request_file_completes_without_loading_sdk_or_decoding_video(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            request, _ = self.make_request(root, requests=[])
            def forbidden(*args):
                self.fail('No IMAGE model or video needed when there are no ROI requests')
            path = run_roi_requests(request, root/'results', progress=False,
                detector_factory=forbidden, frame_iterator_factory=forbidden)
            manifest = json.loads(path.read_text())
            self.assertEqual(manifest['request_count'], 0)
            self.assertEqual(manifest['native_frames_decoded'], 0)
            self.assertEqual(Path(manifest['results_path']).read_text(), '')

    def test_video_byte_proof_is_checked_before_inference(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            request, value = self.make_request(root)
            value['source_video_sha256'] = 'incorrect'
            request.write_text(json.dumps(value), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'video bytes differ'):
                run_roi_requests(request, root/'results', progress=False)
            self.assertFalse((root/'results/manifest.json').exists())


if __name__ == '__main__':
    unittest.main()
