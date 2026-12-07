"""Frontend regressions: native time, lifetime, full support and absent hands."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from ego_hand_pipeline.config import (PipelineConfig, RectificationConfig,
    TrackingConfig, config_from_dict)
from ego_hand_pipeline.data_loader import (FramePacket, VideoSource, iter_video_frames,
    load_camera_calibration, discover_sources)
from ego_hand_pipeline.extraction import extract_camera
from ego_hand_pipeline.rectification import prepare_rectification
from ego_hand_pipeline.tracking import HandAssociator


class FakeCapture:
    def __init__(self, frames, fps=30.):
        self.frames, self.fps = iter(frames), fps
        self.reads, self.released = 0, False

    def isOpened(self):
        return True

    def get(self, code):
        return self.fps if code == cv2.CAP_PROP_FPS else 3

    def read(self):
        self.reads += 1
        frame = next(self.frames, None)
        return frame is not None, frame

    def release(self):
        self.released = True


def candidate(side, x, score=.99):
    points = np.tile([x, .4, -.01], (21, 1)).astype(np.float32)
    return {'handedness_label': side, 'handedness_score': score,
        'normalized_landmarks': points, 'world_landmarks_m_diagnostic': np.zeros((21, 3))}


class GeneratorTests(unittest.TestCase):
    def test_lazy_first_frame_exact_ns_and_close_release(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'times.txt'
            base = 1796000847039379000
            path.write_text(f'{base}\n{base+16674000}\n', encoding='utf-8')
            capture = FakeCapture([np.zeros((6, 8, 3), np.uint8)]*2)
            source = VideoSource('mock.mp4', 'm01', str(path))
            with patch('cv2.VideoCapture', return_value=capture):
                frames = iter_video_frames(source)
                self.assertEqual(capture.reads, 0)
                first = next(frames)
                self.assertEqual(capture.reads, 1)
                self.assertEqual(first.timestamp_ns, base)
                self.assertFalse(capture.released)
                frames.close()
            self.assertTrue(capture.released)

    def test_late_dimension_change_fails_when_reached_and_releases(self):
        capture = FakeCapture([np.zeros((6, 8, 3), np.uint8)]*2+[np.zeros((7, 8, 3), np.uint8)])
        with patch('cv2.VideoCapture', return_value=capture):
            frames = iter_video_frames(VideoSource('mock.mp4', 'm02'))
            self.assertEqual(next(frames).frame_index, 0)
            self.assertEqual(next(frames).frame_index, 1)
            with self.assertRaisesRegex(ValueError, 'dimensions changed at frame2'):
                next(frames)
        self.assertTrue(capture.released)

    def test_extra_capture_times_fail_instead_of_silent_trim(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)/'times.txt'
            p.write_text('1000000000\n2000000000\n', encoding='utf-8')
            capture = FakeCapture([np.zeros((6, 8, 3), np.uint8)])
            with patch('cv2.VideoCapture', return_value=capture):
                with self.assertRaisesRegex(ValueError, 'timestamps outlast'):
                    list(iter_video_frames(VideoSource('mock.mp4', 'm01', str(p))))
            self.assertTrue(capture.released)


class ConfigurationTests(unittest.TestCase):
    def test_brown_aliases_and_coefficient_lengths_are_explicit(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)/'cal.json'
            for name, length in zip(('plumb_bob', 'radtan', 'brown_conrady', 'opencv', 'opencv'), (4, 5, 8, 12, 14)):
                with self.subTest(model=name, length=length):
                    value = {'K': np.eye(3).tolist(), 'D': [0.]*length, 'distortion_model': name,
                        'camera_model': 'pinhole'}
                    p.write_text(json.dumps(value), encoding='utf-8')
                    cal = load_camera_calibration(p, 'm01')
                    self.assertEqual(cal['distortion_model'], 'opencv')
                    self.assertEqual(len(cal['D']), length)
                    self.assertEqual(cal['projection_kind'], 2)
    def test_explicit_camera_cannot_silently_use_another_filename_calibration(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)/'m01.mp4'
            p.touch()
            with self.assertRaisesRegex(ValueError, 'conflicts with video filename'):
                discover_sources(p, ('m03',))

    def test_missing_extrinsics_identity_requires_explicit_reference_or_single_camera(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)/'cal.json'
            camera = {'K': np.eye(3).tolist(), 'D': [0.]*4, 'distortion_model': 'none'}
            p.write_text(json.dumps({'cameras': {'m01': camera}}), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'explicitly declared reference_camera'):
                load_camera_calibration(p, 'm01')
            p.write_text(json.dumps({'reference_camera': 'm01', 'cameras': {'m01': camera}}), encoding='utf-8')
            np.testing.assert_array_equal(load_camera_calibration(p, 'm01')['T_camera_reference'], np.eye(4))
            p.write_text(json.dumps(camera), encoding='utf-8')
            self.assertIn('Single-camera', load_camera_calibration(p, 'm01')['extrinsics_assumption'])
            camera['translation_unit'] = 'mm'
            p.write_text(json.dumps(camera), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'translation_unit must be m'):
                load_camera_calibration(p, 'm01')

    def test_reject_thresholds_gpu_and_fake_batching(self):
        for settings in ({'min_hand_presence_confidence': 1.1}, {'device': 'cuda'}, {'batch_size': 4}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                config_from_dict({'mediapipe': settings})
        with self.assertRaises(ValueError):
            config_from_dict({'hands': 'both', 'mediapipe': {'num_hands': 1}})
        self.assertEqual(config_from_dict({'hands': 'both'}).sdk_num_hands, 2)

    def test_four_nonzero_coefficients_without_model_are_not_assumed_fisheye(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)/'cal.json'
            p.write_text(json.dumps({'K': np.eye(3).tolist(), 'D': [.1, .01, 0., 0.]}), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'explicit distortion_model'):
                load_camera_calibration(p, 'm01')


class RectificationTests(unittest.TestCase):
    def test_brown_dispatch_new_camera_and_independent_physical_projection(self):
        K = np.asarray([[500., 0., 321.], [0., 495., 238.], [0., 0., 1.]])
        D = np.asarray([-.17, .035, .001, -.002, -.005])
        T = np.eye(4)
        T[:3, 3] = [.04, .01, 0.]
        cal = {'K': K.tolist(), 'D': D.tolist(), 'T_camera_reference': T.tolist(),
            'resolution': [640, 480], 'distortion_model': 'brown_conrady'}
        # The lens model selects the undistortion function. Camera labels do
        # not imply any additional view rotation or manually chosen field of view.
        cfg = RectificationConfig()
        rect = prepare_rectification(cal, cfg, 'm01')
        self.assertEqual(rect.proof['map_function'], 'cv2.initUndistortRectifyMap')
        self.assertIn('getOptimalNewCameraMatrix', rect.proof['new_K_source'])
        self.assertTrue(rect.valid_mask.all())
        self.assertEqual(rect.original_calibration['D'], D.tolist())
        self.assertEqual(rect.calibration['D'], [0.]*4)
        new_K = np.asarray(rect.calibration['K'])
        self.assertFalse(np.allclose(new_K, K))
        np.testing.assert_array_equal(rect.proof['R_rectification'], np.eye(3))
        np.testing.assert_array_equal(rect.calibration['T_camera_reference'], T)
        pixels = np.asarray([[5., 5.], [320., 240.], [633., 473.]])
        rays = np.c_[pixels, np.ones(len(pixels))]@np.linalg.inv(new_K).T
        expected, _ = cv2.projectPoints(rays, np.zeros(3), np.zeros(3), K, D)
        actual = np.asarray([[rect.map_x[int(y), int(x)], rect.map_y[int(y), int(x)]] for x, y in pixels])
        np.testing.assert_allclose(actual, expected.reshape(-1, 2), atol=4e-5, rtol=0)
        # The new pinhole projection chain maps those same rays back into
        # destination pixels. Reusing old K in3D fitting would fail this.
        projected = rays@new_K.T
        np.testing.assert_allclose(projected[:, :2]/projected[:, 2:], pixels, atol=1e-9)
        wrong = rays@K.T
        self.assertGreater(np.linalg.norm(wrong[:, :2]/wrong[:, 2:]-pixels, axis=1).max(), 1.)

    def test_zero_brown_is_perspective_and_zero_fisheye_is_still_equidistant(self):
        base = {'K': [[80., 0., 40.], [0., 80., 30.], [0., 0., 1.]], 'D': [0.]*4,
            'T_camera_reference': np.eye(4).tolist(), 'resolution': [80, 60]}
        settings = RectificationConfig()
        brown = prepare_rectification({**base, 'distortion_model': 'opencv'}, settings, 'm03')
        fish = prepare_rectification({**base, 'distortion_model': 'equidistant'}, settings, 'm03')
        self.assertEqual(fish.proof['map_function'], 'cv2.fisheye.initUndistortRectifyMap')
        self.assertEqual(brown.proof['map_function'], 'cv2.initUndistortRectifyMap')
        self.assertGreater(abs(float(fish.map_x[5, 5]-brown.map_x[5, 5])), .2)

    def test_brown_rejects_old_nonidentity_rotation_instead_of_changing_extrinsics(self):
        T = np.eye(4)
        T[:3, 3] = [.08, .01, -.01]
        base = {'K': [[80., 0., 40.], [0., 80., 30.], [0., 0., 1.]], 'D': [0.]*8,
            'T_camera_reference': T.tolist(), 'resolution': [80, 60], 'distortion_model': 'radtan'}
        settings = RectificationConfig(cameras={'m03': {'pitch_down_deg': 5.}})
        with self.assertRaises(ValueError):
            prepare_rectification(base, settings, 'm03')
        np.testing.assert_array_equal(base['T_camera_reference'], T)

    def test_already_pinhole_is_identity_without_needless_interpolation(self):
        cal = {'K': [[8., 0., 4.], [0., 8., 3.], [0., 0., 1.]], 'D': [0.]*4,
            'T_camera_reference': np.eye(4).tolist(), 'resolution': [8, 6], 'distortion_model': 'none'}
        rect = prepare_rectification(cal, RectificationConfig(), 'm01')
        image = np.arange(8*6*3, dtype=np.uint8).reshape(6, 8, 3)
        self.assertIs(rect.apply(image), image)
        self.assertTrue(rect.valid_mask.all())
        np.testing.assert_array_equal(rect.calibration['K'], cal['K'])

    def test_real_map_full_support_no_resize_and_black_content_stays_valid(self):
        cal = {'K': [[521.7811108479574, 0., 800.4234319589438],
            [0., 521.9369960474814, 598.8686518545925], [0., 0., 1.]],
            'D': [.23141459875848586, -.012406484689848432, -.02543853355284936, .007880556369403687],
            'T_camera_reference': np.eye(4).tolist(), 'resolution': [1600, 1200], 'distortion_model': 'equidistant'}
        rect = prepare_rectification(cal, RectificationConfig(), 'm01')
        self.assertTrue(rect.valid_mask.all())
        self.assertEqual(rect.proof['white_source_remap_min'], 255)
        self.assertFalse(rect.proof['crop_applied'])
        self.assertFalse(rect.proof['resize_applied'])
        frame = np.zeros((1200, 1600, 3), np.uint8)
        self.assertEqual(rect.apply(frame).shape, frame.shape)
        self.assertTrue((rect.apply(frame) == 0).all())
        self.assertEqual(rect.calibration['projection_kind'], 1)
        transform = np.asarray(rect.calibration['T_camera_reference'])
        np.testing.assert_array_equal(rect.proof['R_rectification'], np.eye(3))
        np.testing.assert_array_equal(transform, np.eye(4))
        np.testing.assert_allclose(-transform[:3, :3].T@transform[:3, 3], np.zeros(3), atol=1e-12)


class AssociationTests(unittest.TestCase):
    def test_side_not_result_order_and_absence_never_reuses_pixels(self):
        tracker = HandAssociator()
        first = tracker.assign([candidate('Left', .2), candidate('Right', .8)], ('right', 'left'), [100, 80])
        self.assertAlmostEqual(first['right']['keypoints'][0, 0], 80)
        second = tracker.assign([candidate('Right', .7), candidate('Left', .3)], ('right', 'left'), [100, 80])
        self.assertAlmostEqual(second['left']['keypoints'][0, 0], 30, delta=1e-5)
        missing = tracker.assign([], ('right', 'left'), [100, 80])
        self.assertFalse(missing['right']['observed'])
        self.assertFalse(missing['right']['predicted'])
        self.assertTrue(all(not flag for flag in missing['right']['point_valid_mask']))
        self.assertTrue(all(point == [None, None] for point in missing['right']['keypoints']))

    def test_ambiguous_label_missing_and_outside_point_not_clipped(self):
        tracker = HandAssociator(TrackingConfig(min_handedness_confidence=.5))
        missing = tracker.assign([candidate('Right', .5, .4)], ('right',), [100, 80])
        self.assertFalse(missing['right']['detected'])
        raw = candidate('Right', .6)
        raw['normalized_landmarks'][4, 0] = 1.1
        hand = tracker.assign([raw], ('right',), [100, 80])['right']
        self.assertFalse(hand['point_valid_mask'][4])
        self.assertTrue(np.isnan(hand['keypoints'][4]).all())
        self.assertGreater(hand['raw_keypoints'][4, 0], 100)
        self.assertTrue(np.isnan(hand['scores']).all())

    def test_jsonl_streaming_missing_null_and_detector_closed(self):
        closed = []
        def frames(source, **kwargs):
            try:
                for i in range(3):
                    yield FramePacket(i, 1_000_000_000+i*33_333_333, np.zeros((8, 10, 3), np.uint8), 'capture_txt_nanoseconds')
            finally:
                closed.append('frames')
        class Detector:
            provenance = {'test_double': True}
            def __init__(self, config):
                self.i = 0
            def process(self, image, timestamp_ms):
                self.i += 1
                return [candidate('Right', .5)] if self.i < 3 else []
            def close(self):
                closed.append('detector')
        with tempfile.TemporaryDirectory() as directory:
            cfg = config_from_dict({'undistort': False, 'hands': 'both'})
            with patch('ego_hand_pipeline.extraction.iter_video_frames', frames), patch('ego_hand_pipeline.extraction.MediaPipeVideoDetector', Detector):
                path = extract_camera(VideoSource('mock.mp4', 'm01'), cfg, directory, progress=False)
            manifest = json.loads(path.read_text(encoding='utf-8'))
            text = Path(manifest['frames_path']).read_text(encoding='utf-8')
            rows = [json.loads(line) for line in text.splitlines()]
            self.assertNotIn('NaN', text)
            self.assertEqual(len(rows), 3)
            self.assertEqual(rows[2]['hands']['right']['keypoints'][0], [None, None])
            self.assertFalse(rows[0]['hands']['left']['observed'])
            self.assertEqual(manifest['frame_count'], 3)
            self.assertEqual(set(closed), {'frames', 'detector'})
            status = json.loads((path.parent/'progress.json').read_text(encoding='utf-8'))
            self.assertEqual(status['frames_processed'], 3)
            self.assertTrue(status['complete'])
            self.assertFalse((path.parent/'progress.tmp.json').exists())


if __name__ == '__main__':
    unittest.main()
