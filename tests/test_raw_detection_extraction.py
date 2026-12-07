"""The detector image and calibrated observation pixels have distinct domains."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from ego_hand_pipeline.config import config_from_dict
from ego_hand_pipeline.data_loader import FramePacket, VideoSource
from ego_hand_pipeline.extraction import extract_camera, json_safe
from ego_hand_pipeline.tracking import HandAssociator


class Probe:
    def get(self, code):
        return 2 if code == cv2.CAP_PROP_FRAME_COUNT else 30.

    def release(self):
        pass


class RawDetectionExtractionTests(unittest.TestCase):
    def extract(self, *, input_space='raw', undistort=True, all_transform_invalid=False,
                identity_mode='sdk'):
        # A nonuniform image makes accidental remapping visible to the mock
        # detector, unlike a black frame which is identical under many maps.
        image = np.arange(48*64*3, dtype=np.uint8).reshape(48, 64, 3)
        original = {'K': [[44., 0., 32.], [0., 44., 24.], [0., 0., 1.]],
            'D': [.01, -.001, .0001, 0.], 'distortion_model': 'equidistant',
            'T_camera_reference': np.eye(4).tolist(), 'resolution': [64, 48]}
        target = {**original, 'K': [[33., 0., 31.], [0., 34., 23.], [0., 0., 1.]],
            'D': [0.]*4, 'distortion_model': 'none', 'projection_kind': 1}
        source = VideoSource('mock.mp4', 'm02', calibration=original, session_id='unit-test')
        cfg = config_from_dict({'hands': 'both', 'undistort': undistort,
            'mediapipe': {'input_image_space': input_space},
            'tracking': {'identity_mode': identity_mode}})
        calls = {'apply': 0, 'images': [], 'enhance_images': [], 'domains': [],
                 'transforms': [], 'constructed': [], 'closed': []}
        sdk = []
        for label, x in (('Left', .3), ('Right', .65)):
            points = np.tile([x, .5, -.02], (21, 1)).astype(np.float32)
            points[:, 0] += np.linspace(-.03, .03, 21)
            points[:, 1] += np.linspace(-.02, .02, 21)
            points[19] = np.nan
            points[20, 0] = 1.1
            sdk.append({'normalized_landmarks': points, 'handedness_label': label,
                'handedness_score': .99, 'world_landmarks_m_diagnostic': np.arange(63).reshape(21, 3)*.001})

        class Rectification:
            calibration = target
            valid_mask = np.ones((48, 64), bool)
            proof = {'enabled': True, 'new_K': target['K'], 'R_rectification': np.eye(3).tolist()}

            def apply(self, frame):
                calls['apply'] += 1
                return np.flip(frame, axis=1).copy()

        class PointRectifier:
            metadata = {'enabled': True, 'method': 'unit-test-affine', 'no_filling': True}

            def __init__(self, raw_calibration, new_calibration, valid_mask):
                calls['constructed'].append((raw_calibration, new_calibration, valid_mask))

            def convert(self, points):
                calls['transforms'].append(np.asarray(points).copy())
                mapped = np.asarray(points).copy()+[7., -3.]
                valid = np.isfinite(mapped).all(-1)
                valid[8] = False
                if all_transform_invalid:
                    valid[:] = False
                mapped[~valid] = np.nan
                return SimpleNamespace(points_px=mapped, valid_mask=valid,
                    roundtrip_error_px=np.where(valid, 0., np.nan),
                    failure_flags=np.where(valid, 0, 1).astype(np.uint16))

        class Detector:
            provenance = {'test_double': True}

            def __init__(self, config):
                self.count = 0

            def process(self, frame, timestamp_ms):
                calls['images'].append(frame.copy())
                self.count += 1
                return copy.deepcopy(sdk) if self.count == 1 else []

            def close(self):
                calls['closed'].append('detector')

        class Associator(HandAssociator):
            def assign(self, candidates, selected_hands, resolution, domain_mask=None):
                calls['domains'].append(domain_mask)
                return super().assign(candidates, selected_hands, resolution, domain_mask)

        def frames(*args, **kwargs):
            try:
                for index in range(2):
                    yield FramePacket(index, 1_000_000_000+index*33_333_333,
                        image.copy(), 'capture_txt_nanoseconds')
            finally:
                calls['closed'].append('frames')

        def enhance(frame, settings):
            calls['enhance_images'].append(frame.copy())
            return frame

        module = ModuleType('ego_hand_pipeline.point_rectification')
        module.PointRectifier = PointRectifier
        with tempfile.TemporaryDirectory() as directory, \
                patch.dict(sys.modules, {'ego_hand_pipeline.point_rectification': module}), \
                patch('ego_hand_pipeline.extraction.iter_video_frames', frames), \
                patch('ego_hand_pipeline.extraction.MediaPipeVideoDetector', Detector), \
                patch('ego_hand_pipeline.extraction.HandAssociator', Associator), \
                patch('ego_hand_pipeline.extraction.prepare_rectification', return_value=Rectification()) as prepare, \
                patch('ego_hand_pipeline.extraction.enhance_frame', enhance), \
                patch('cv2.VideoCapture', return_value=Probe()):
            path = extract_camera(source, cfg, directory, progress=False)
            manifest = json.loads(path.read_text(encoding='utf-8'))
            text = Path(manifest['frames_path']).read_text(encoding='utf-8')
            output_rows = [json.loads(line) for line in text.splitlines()]
            self.assertNotIn('NaN', text)
            calls['prepare_count'] = prepare.call_count
        return image, sdk, calls, manifest, output_rows

    def test_model_and_enhancement_receive_raw_texture_without_image_remap(self):
        image, sdk, calls, manifest, rows = self.extract()
        self.assertEqual(calls['prepare_count'], 1)
        self.assertEqual(calls['apply'], 0)
        self.assertEqual(len(calls['constructed']), 1)
        for frame in calls['images']+calls['enhance_images']:
            np.testing.assert_array_equal(frame, image)
        self.assertTrue(all(domain is None for domain in calls['domains']))
        self.assertEqual(manifest['detector_image_space'], 'raw')
        self.assertEqual(manifest['observation_image_space'], 'rectified')
        self.assertTrue(manifest['point_transform']['enabled'])
        self.assertEqual(manifest['image_domain']['raw_keypoints'], 'raw')
        self.assertEqual(manifest['image_domain']['keypoints'], 'rectified')
        self.assertEqual(manifest['calibration']['K'], calls['constructed'][0][1]['K'])
        self.assertEqual(set(calls['closed']), {'detector', 'frames'})
        self.assertEqual(rows[0]['sdk_candidates'][0]['normalized_landmarks'], json_safe(sdk[0]['normalized_landmarks']))

    def test_both_hands_preserve_sdk_fields_and_intersect_original_availability(self):
        _, sdk, calls, manifest, rows = self.extract()
        self.assertEqual(len(calls['transforms']), 4)  # both hands, including both missing slots
        for index, side in enumerate(('left', 'right')):
            hand = rows[0]['hands'][side]
            raw = np.asarray(sdk[index]['normalized_landmarks'], np.float32)[:, :2]*[64, 48]
            np.testing.assert_allclose(np.asarray(hand['raw_keypoints'], float), raw, equal_nan=True, atol=1e-5)
            np.testing.assert_allclose(np.asarray(hand['keypoints'], float)[:8], raw[:8]+[7., -3.], atol=1e-5)
            self.assertTrue(hand['detector_point_valid_mask'][8])
            self.assertFalse(hand['point_transform_valid_mask'][8])
            self.assertFalse(hand['point_valid_mask'][8])
            self.assertEqual(hand['keypoints'][8], [None, None])
            # The transform double reports joint20 valid. Its original raw
            # point is outside the detector frame and must still be rejected.
            self.assertTrue(hand['point_transform_valid_mask'][20])
            self.assertFalse(hand['detector_point_valid_mask'][20])
            self.assertFalse(hand['point_valid_mask'][20])
            self.assertEqual(hand['keypoints'][20], [None, None])
            self.assertEqual(hand['normalized_landmarks'], json_safe(sdk[index]['normalized_landmarks']))
            self.assertEqual(hand['world_landmarks_m_diagnostic'], json_safe(sdk[index]['world_landmarks_m_diagnostic'].astype(np.float32)))
            self.assertEqual(hand['relative_z_normalized'], json_safe(sdk[index]['normalized_landmarks'][:, 2]))
            self.assertEqual(hand['raw_keypoints_image_space'], 'raw')
            absent = rows[1]['hands'][side]
            self.assertFalse(absent['observed'])
            self.assertFalse(absent['is_prediction'])
            self.assertFalse(any(absent['point_valid_mask']))
            self.assertTrue(all(point == [None, None] for point in absent['keypoints']))
        self.assertEqual(manifest['hand_observed_frame_counts'], {'left': 1, 'right': 1})

    def test_failed_point_transform_does_not_create_observed_hand(self):
        _, _, _, manifest, rows = self.extract(all_transform_invalid=True)
        for side in ('left', 'right'):
            self.assertTrue(rows[0]['hands'][side]['hand_detected'])
            self.assertFalse(rows[0]['hands'][side]['observed'])
            self.assertFalse(any(rows[0]['hands'][side]['point_valid_mask']))
            self.assertTrue(all(point == [None, None] for point in rows[0]['hands'][side]['keypoints']))
        self.assertEqual(manifest['hand_observed_frame_counts'], {'left': 0, 'right': 0})

    def test_legacy_rectified_detector_path_keeps_its_original_coordinates(self):
        image, sdk, calls, manifest, rows = self.extract(input_space='rectified')
        self.assertEqual(calls['apply'], 2)
        self.assertFalse(calls['constructed'])
        for frame in calls['images']:
            np.testing.assert_array_equal(frame, np.flip(image, axis=1))
        self.assertTrue(all(domain is not None for domain in calls['domains']))
        raw = np.asarray(sdk[1]['normalized_landmarks'], np.float32)[:, :2]*[64, 48]
        np.testing.assert_allclose(np.asarray(rows[0]['hands']['right']['keypoints'], float)[:8], raw[:8], atol=1e-5)
        self.assertEqual(manifest['detector_image_space'], 'rectified')
        self.assertEqual(manifest['observation_image_space'], 'rectified')
        self.assertFalse(manifest['point_transform']['enabled'])

    def test_undistort_disabled_has_no_point_or_image_transform(self):
        for requested_space in ('raw', 'rectified'):
            with self.subTest(input_image_space=requested_space):
                image, _, calls, manifest, rows = self.extract(input_space=requested_space, undistort=False)
                self.assertEqual(calls['prepare_count'], 0)
                self.assertEqual(calls['apply'], 0)
                self.assertFalse(calls['constructed'])
                np.testing.assert_array_equal(calls['images'][0], image)
                self.assertEqual(rows[0]['detector_image_space'], 'raw')
                self.assertEqual(rows[0]['observation_image_space'], 'raw')
                self.assertFalse(manifest['point_transform']['enabled'])

    def test_overlay_uses_converted_keypoints_not_raw_sdk_coordinates(self):
        from ego_hand_pipeline.exporting import _draw_native_observations
        _, _, _, _, rows = self.extract()
        hand = rows[0]['hands']['right']
        with patch('ego_hand_pipeline.exporting.cv2.circle') as circle:
            _, drawn = _draw_native_observations(np.zeros((48, 64, 3), np.uint8), rows[0], ('right',))
        self.assertEqual(drawn['right'], 1)
        first_drawn = circle.call_args_list[0].args[1]
        self.assertEqual(first_drawn, tuple(np.rint(hand['keypoints'][0]).astype(int)))
        self.assertNotEqual(first_drawn, tuple(np.rint(hand['raw_keypoints'][0]).astype(int)))

    def test_real_brown_and_fisheye_points_match_independent_new_K_projection(self):
        # Project known3Drays into each real raw lens model, let the whole
        # extractor map its SDK pixels, then compare with independent pinhole
        # projection of those same rays. The detector is mocked, geometry is not.
        for model, coefficients in (('equidistant', [.04, -.004, .0002, 0.]),
                                    ('opencv', [-.12, .02, .001, -.002, .001])):
            with self.subTest(model=model), tempfile.TemporaryDirectory() as directory:
                intrinsic = np.asarray([[80., 0., 60.], [0., 82., 45.], [0., 0., 1.]])
                original = {'K': intrinsic.tolist(), 'D': coefficients,
                    'distortion_model': model, 'resolution': [120, 90],
                    'T_camera_reference': np.eye(4).tolist()}
                image = np.arange(90*120*3, dtype=np.uint8).reshape(90, 120, 3)
                candidates, expected_rays, seen = [], {}, []
                for side, offset in (('Left', -.15), ('Right', .15)):
                    rays = np.c_[np.linspace(-.04, .04, 21)+offset,
                                 np.linspace(-.08, .08, 21), np.ones(21)]
                    if model == 'equidistant':
                        pixels, _ = cv2.fisheye.projectPoints(rays.reshape(-1, 1, 3),
                            np.zeros(3), np.zeros(3), intrinsic, np.asarray(coefficients))
                    else:
                        pixels, _ = cv2.projectPoints(rays, np.zeros(3), np.zeros(3),
                            intrinsic, np.asarray(coefficients))
                    normalized = np.c_[pixels.reshape(-1, 2)/[120, 90], np.zeros(21)]
                    candidates.append({'normalized_landmarks': normalized,
                        'handedness_label': side, 'handedness_score': .99,
                        'world_landmarks_m_diagnostic': rays})
                    expected_rays[side.lower()] = rays

                class Detector:
                    provenance = {'test_double': True}

                    def __init__(self, config):
                        pass

                    def process(self, frame, stamp):
                        seen.append(frame.copy())
                        return copy.deepcopy(candidates)

                    def close(self):
                        pass

                def frames(*args, **kwargs):
                    yield FramePacket(0, 1_000_000_000, image,
                        'capture_txt_nanoseconds')

                with patch('ego_hand_pipeline.extraction.iter_video_frames', frames), \
                        patch('ego_hand_pipeline.extraction.MediaPipeVideoDetector', Detector), \
                        patch('ego_hand_pipeline.rectification.RectificationMaps.apply',
                              side_effect=AssertionError('Raw detector must not receive remapped images')), \
                        patch('cv2.VideoCapture', return_value=Probe()):
                    manifest_path = extract_camera(VideoSource('mock.mp4', 'm02', calibration=original),
                        config_from_dict({'hands': 'both', 'mediapipe': {'input_image_space': 'raw'}}),
                        directory, progress=False)
                metadata = json.loads(manifest_path.read_text(encoding='utf-8'))
                row = json.loads(Path(metadata['frames_path']).read_text(encoding='utf-8'))
                new_K = np.asarray(metadata['calibration']['K'])
                np.testing.assert_array_equal(seen[0], image)
                self.assertTrue(metadata['point_transform']['physical_extrinsics_unchanged'])
                for side in ('left', 'right'):
                    hand = row['hands'][side]
                    expected = expected_rays[side]@new_K.T
                    expected = expected[:, :2]/expected[:, 2:]
                    self.assertTrue(all(hand['point_valid_mask']))
                    np.testing.assert_allclose(hand['keypoints'], expected, atol=2e-5, rtol=0.)
                    self.assertLess(max(hand['point_transform_roundtrip_error_px']), .05)


if __name__ == '__main__':
    unittest.main()
