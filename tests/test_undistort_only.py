"""Pure lens correction preserves physical camera axes and rejects old pixels."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from ego_hand_pipeline.config import PipelineConfig, RectificationConfig
from ego_hand_pipeline.data_loader import VideoSource
from ego_hand_pipeline.exporting import _processed_video_reuse, _project
from ego_hand_pipeline import pipeline
from ego_hand_pipeline.rectification import prepare_rectification


def physical_camera(model='equidistant', *, reference=False):
    rotation = cv2.Rodrigues(np.asarray([.03, -.08, .015]))[0]
    transform = np.eye(4)
    if not reference:
        transform[:3, :3] = rotation
        transform[:3, 3] = [.074, -.002, .009]
    return {'K': [[260., 0., 161.4], [0., 258., 118.7], [0., 0., 1.]],
        'D': ([.10, -.015, .003, -.0002] if model == 'equidistant'
              else [-.18, .025, .001, -.002, -.003]),
        'T_camera_reference': transform.tolist(),
        'T_camera_stereo_left': transform.tolist(), 'resolution': [320, 240],
        'distortion_model': model, 'reference_camera': 'stereo_left'}


class UndistortOnlyGeometryTests(unittest.TestCase):
    def test_reference_is_identity_and_other_physical_extrinsics_are_unchanged(self):
        for model in ('equidistant', 'opencv'):
            for reference in (False, True):
                with self.subTest(model=model, reference=reference):
                    camera = physical_camera(model, reference=reference)
                    untouched = copy.deepcopy(camera)
                    result = prepare_rectification(camera, RectificationConfig(), 'm02' if reference else 'm01')
                    self.assertEqual(camera, untouched)
                    self.assertEqual(result.original_calibration, untouched)
                    for field in ('T_camera_reference', 'T_camera_stereo_left'):
                        np.testing.assert_array_equal(result.calibration[field], untouched[field])
                    np.testing.assert_array_equal(result.proof['R_rectification'], np.eye(3))
                    if reference:
                        np.testing.assert_array_equal(result.calibration['T_camera_reference'], np.eye(4))
                    self.assertEqual(result.calibration['resolution'], [320, 240])
                    self.assertEqual(result.calibration['D'], [0.]*4)

    def test_physical_projection_matches_independent_point_undistortion(self):
        random = np.random.default_rng(132)
        reference_xyz = random.uniform([-.09, -.06, .45], [.09, .06, .9], (60, 3))
        for model in ('equidistant', 'opencv'):
            with self.subTest(model=model):
                original = physical_camera(model)
                result = prepare_rectification(original, RectificationConfig(), 'm01')
                transform = np.asarray(original['T_camera_reference'])
                xyz = reference_xyz@transform[:3, :3].T+transform[:3, 3]
                k, d = np.asarray(original['K']), np.asarray(original['D'])
                new_k = np.asarray(result.calibration['K'])
                if model == 'equidistant':
                    raw = cv2.fisheye.projectPoints(xyz.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), k, d)[0]
                    corrected = cv2.fisheye.undistortPoints(raw, k, d, R=np.eye(3), P=new_k)
                else:
                    raw = cv2.projectPoints(xyz, np.zeros(3), np.zeros(3), k, d)[0]
                    corrected = cv2.undistortPoints(raw, k, d, R=np.eye(3), P=new_k)
                actual = _project(reference_xyz, result.calibration)
                np.testing.assert_allclose(actual, corrected.reshape(-1, 2), atol=2e-5, rtol=0)
                homogeneous = xyz@new_k.T
                np.testing.assert_allclose(actual, homogeneous[:, :2]/homogeneous[:, 2:], atol=1e-10, rtol=0)

    def test_same_calibration_produces_identical_mapping_for_all_camera_labels(self):
        original = physical_camera()
        maps = [prepare_rectification(original, RectificationConfig(), camera)
            for camera in ('m00', 'm01', 'm02', 'm03', 'm04')]
        for result in maps[1:]:
            np.testing.assert_array_equal(result.calibration['K'], maps[0].calibration['K'])
            np.testing.assert_array_equal(result.map_x, maps[0].map_x)
            np.testing.assert_array_equal(result.map_y, maps[0].map_y)
            np.testing.assert_array_equal(result.calibration['T_camera_reference'], original['T_camera_reference'])

    def test_full_support_has_no_artificial_borders_and_no_shape_change(self):
        for model in ('equidistant', 'opencv'):
            with self.subTest(model=model):
                result = prepare_rectification(physical_camera(model), RectificationConfig(), 'm03')
                white = np.full((240, 320, 3), 255, np.uint8)
                corrected = result.apply(white)
                self.assertEqual(corrected.shape, white.shape)
                self.assertTrue(result.valid_mask.all())
                self.assertTrue((corrected == 255).all())
                self.assertEqual(result.proof['crop_xyxy'], [0, 0, 320, 240])
                self.assertFalse(result.proof['crop_applied'])
                self.assertFalse(result.proof['resize_applied'])

    def test_old_nonzero_pitch_is_rejected_for_every_lens_model(self):
        for model in ('equidistant', 'opencv', 'none'):
            for pitch in (20., 30., -5.):
                with self.subTest(model=model, pitch=pitch):
                    camera = physical_camera('opencv' if model == 'none' else model)
                    if model == 'none':
                        camera.update(distortion_model='none', D=[0.]*4)
                    settings = RectificationConfig(cameras={'m02': {'pitch_down_deg': pitch}})
                    with self.assertRaises(ValueError):
                        prepare_rectification(camera, settings, 'm02')

    def test_lens_scope_does_not_silently_hide_an_old_rotation_override(self):
        camera = physical_camera('opencv')
        settings = RectificationConfig(cameras={'m01': {
            'distortion_model': 'equidistant', 'pitch_down_deg': 20.}})
        with self.assertRaises(ValueError):
            prepare_rectification(camera, settings, 'm01')


class UndistortOnlyCacheTests(unittest.TestCase):
    def test_implicit_old_rotation_cannot_reuse_new_settings_with_frozen_code_override(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            model, video, rows = [folder/name for name in ('model.task', 'm02.mp4', 'frames.jsonl')]
            model.write_bytes(b'model'); video.write_bytes(b'video'); rows.write_text('{}\n')
            config = PipelineConfig()
            config.mediapipe.model_path = str(model)
            source = VideoSource(str(video), 'm02', calibration=physical_camera(reference=True))
            geometry = prepare_rectification(source.calibration, config.rectification, 'm02')
            manifest = {'complete': True, 'camera_id': 'm02', 'frames_path': str(rows),
                'frames_sha256': pipeline.file_sha(rows),
                'input_signature': pipeline.input_signature(source), 'config': config.to_dict(),
                'calibration': geometry.calibration, 'rectification': geometry.proof,
                'provenance': {'model_sha256': pipeline.file_sha(model)},
                'frontend_source_hashes': {'rectification.py': 'previous-implicit-producer'}}
            pipeline.validate_saved_observations([manifest], [source], config, explicit_frozen_reuse=True)
            q = cv2.Rodrigues(np.asarray([np.deg2rad(20.), 0., 0.]))[0]
            transform = np.eye(4); transform[:3, :3] = q
            for bad_field in ('T_camera_reference', 'T_camera_stereo_left', 'R_rectification'):
                changed = copy.deepcopy(manifest)
                if bad_field == 'R_rectification':
                    changed['rectification'][bad_field] = q.tolist()
                else:
                    changed['calibration'][bad_field] = transform.tolist()
                with self.subTest(field=bad_field), self.assertRaises(ValueError):
                    pipeline.validate_saved_observations([changed], [source], config, explicit_frozen_reuse=True)
            self.assertEqual(rows.read_text(), '{}\n')

    def test_explicit_old_pixel_reuse_is_rejected_even_if_producer_hash_is_bypassed(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            model, video, rows = [folder/name for name in ('model.task', 'm02.mp4', 'frames.jsonl')]
            model.write_bytes(b'model'); video.write_bytes(b'video'); rows.write_text('{}\n')
            config = PipelineConfig()
            config.mediapipe.model_path = str(model)
            source = VideoSource(str(video), 'm02', calibration=physical_camera(reference=True))
            old_settings = config.to_dict()
            old_settings['rectification']['cameras'] = {'m02': {'pitch_down_deg': 20.}}
            manifest = {'complete': True, 'camera_id': 'm02', 'frames_path': str(rows),
                'frames_sha256': pipeline.file_sha(rows),
                'input_signature': pipeline.input_signature(source), 'config': old_settings,
                'provenance': {'model_sha256': pipeline.file_sha(model)},
                'frontend_source_hashes': {'rectification.py': 'old-rotating-producer'}}
            with self.assertRaisesRegex(ValueError, 'settings changed'):
                pipeline.validate_saved_observations([manifest], [source], config, explicit_frozen_reuse=True)

    def test_old_rotated_video_is_rejected_before_decode_without_modifying_it(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            video = folder/'m02_undistorted.mp4'
            video.write_bytes(b'preserved-old-video')
            current = physical_camera(reference=True)
            current.update(D=[0.]*4, projection_kind=1, distortion_model='none')
            q = cv2.Rodrigues(np.asarray([np.deg2rad(20.), 0., 0.]))[0]
            transform = np.eye(4); transform[:3, :3] = q
            old = {**copy.deepcopy(current), 'T_camera_reference': transform.tolist()}
            manifest = {'same_pixel_geometry_as_2d_extraction': True,
                'original_scene_photometry': True, 'cameras': {'m02': old}}
            path = folder/'calibration.json'
            path.write_text(json.dumps(manifest), encoding='utf-8')
            before = (video.read_bytes(), path.read_bytes())
            with patch('cv2.VideoCapture') as decoder:
                self.assertIsNone(_processed_video_reuse(folder, 'm02', {'calibration': current}))
            decoder.assert_not_called()
            self.assertEqual((video.read_bytes(), path.read_bytes()), before)


if __name__ == '__main__':
    unittest.main()
