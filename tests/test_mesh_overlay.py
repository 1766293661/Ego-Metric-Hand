"""Depth/geometry and tiny 2D/joint/mesh exports; no long-video inference."""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import torch
from torch import nn

from ego_hand_pipeline.exporting import (
    ChunkedResultWriter, _prepare_mesh_chunks, _project, _rasterize_meshes_numpy,
    rasterize_meshes, render_overlays, MESH_OPACITY, _processed_video_reuse)


def camera():
    return {'K': [[100., 0., 80.], [0., 100., 60.], [0., 0., 1.]],
        'D': [0.]*4, 'distortion': [0.]*4, 'projection_kind': 1,
        'distortion_model': 'none', 'T_camera_reference': np.eye(4).tolist()}


def triangle(depth):
    # Same projected triangle at each depth, with distinct hand material.
    return np.asarray([[-.2, -.15, 1.], [.2, -.15, 1.], [0., .2, 1.]])*depth


class MeshRasterizerTests(unittest.TestCase):
    def test_default_mesh_opacity_is85_percent_in_both_renderers(self):
        image = np.full((120, 160, 3), 140, np.uint8)
        meshes = [('right', triangle(.5), np.asarray([[0, 1, 2]]))]
        self.assertEqual(MESH_OPACITY, .85)
        actual, _ = rasterize_meshes(image, meshes, camera())
        expected, _ = _rasterize_meshes_numpy(image, meshes, camera(), alpha=.85)
        np.testing.assert_array_equal(actual, expected)
        transparent, _ = rasterize_meshes(image, meshes, camera(), alpha=.45)
        self.assertGreater(np.linalg.norm(actual[60,80].astype(float)-image[60,80]),
            np.linalg.norm(transparent[60,80].astype(float)-image[60,80]))
    def test_compiled_matches_numpy_reference_with_depth_overlap_and_clipped_rois(self):
        from ego_hand_pipeline.mesh_rasterizer import JIT_AVAILABLE
        if not JIT_AVAILABLE:
            self.skipTest('Optional compiled renderer is unavailable')
        random = np.random.default_rng(19)
        image = random.integers(0, 256, (120, 160, 3), dtype=np.uint8)
        meshes = []
        for side, z in (('right', .6), ('left', .7)):
            vertices = random.normal(size=(80, 3))*[.2, .2, .07]
            vertices[:, 2] += z
            faces = random.integers(0, len(vertices), (100, 3))
            meshes.append((side, vertices, faces))
        expected, expected_counts = _rasterize_meshes_numpy(image, meshes, camera())
        actual, actual_counts = rasterize_meshes(image, meshes, camera())
        self.assertEqual(actual_counts, expected_counts)
        self.assertLessEqual(int(abs(actual.astype(int)-expected.astype(int)).max()), 1)
        np.testing.assert_array_equal(np.any(actual != image, axis=2), np.any(expected != image, axis=2))

    def test_zbuffer_is_order_independent_for_overlapping_hands(self):
        image = np.full((120, 160, 3), 140, np.uint8)
        right = ('right', triangle(.5), np.asarray([[0, 1, 2]]))
        left = ('left', triangle(.8), np.asarray([[0, 1, 2]]))
        a, count_a = rasterize_meshes(image, [right, left], camera())
        b, count_b = rasterize_meshes(image, [left, right], camera())
        np.testing.assert_array_equal(a, b)
        self.assertGreater(count_a['right'], 0)
        self.assertEqual(count_a['left'], 0)
        self.assertEqual(count_a, count_b)
        np.testing.assert_array_equal(a[0, 0], image[0, 0])
        self.assertFalse(np.array_equal(a[60, 80], image[60, 80]))

    def test_nan_or_behind_camera_mesh_does_not_draw_a_ghost(self):
        image = np.full((120, 160, 3), 140, np.uint8)
        for vertices in (np.full((3, 3), np.nan), triangle(-.5)):
            output, counts = rasterize_meshes(image, [('right', vertices, [[0, 1, 2]])], camera())
            np.testing.assert_array_equal(output, image)
            self.assertEqual(counts['right'], 0)

    def test_projection_accepts778_vertices_and_applies_extrinsics_once(self):
        vertices = np.tile([.01, .02, .6], (778, 1))
        cal = camera()
        transform = np.eye(4)
        transform[:3, 3] = [.03, -.01, .1]
        cal['T_camera_reference'] = transform.tolist()
        actual = _project(vertices, cal)
        expected = [100.*.04/.7+80., 100.*.01/.7+60.]
        self.assertEqual(actual.shape, (778, 2))
        np.testing.assert_allclose(actual, np.tile(expected, (778, 1)), atol=1e-8)


class Synthetic778TestDouble(nn.Module):
    """Only a test double for batching/encoder plumbing, never a MANO asset."""
    def __init__(self):
        super().__init__()
        self.register_buffer('betas', torch.zeros((1, 10)))
        self.register_buffer('scale', torch.tensor(1.))
        self.register_buffer('faces', torch.tensor([[0, 1, 2]], dtype=torch.long))
        self.calls = []

    def forward(self, orientation, pose, *, return_vertices=False):
        self.calls.append((len(pose), return_vertices))
        n = len(pose)
        joints = torch.zeros((n, 21, 3), dtype=self.betas.dtype)
        # Vertex test geometry depends on pose, making accidental reuse of a
        # neutral template detectable by the batch-forward assertions.
        vertices = torch.zeros((n, 778, 3), dtype=self.betas.dtype)
        vertices[:, :3] = torch.tensor([[-.1, -.08, 0.], [.1, -.08, 0.], [0., .1, 0.]])
        vertices[..., 0] += pose[:, :1]
        return {'joints': joints, 'vertices': vertices} if return_vertices else {'joints': joints}


class MeshVideoTests(unittest.TestCase):
    def fixture(self, directory):
        source = directory/'source.mp4'
        writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*'mp4v'), 30., (160, 120))
        for i in range(4):
            writer.write(np.full((120, 160, 3), 120+i, np.uint8))
        writer.release()
        frame_observations = directory/'observations.jsonl'
        with frame_observations.open('w', encoding='utf-8') as stream:
            for i in range(4):
                hand = {'detected': True, 'observed': True,
                    'keypoints': [[80., 60.]]*21, 'point_valid_mask': [True]*21}
                stream.write(json.dumps({'frame_index': i, 'timestamp_ns': i*33333333,
                    'hands': {'right': hand} if i in (1, 2) else {}})+'\n')
        states = np.asarray([[0], [1], [1], [0]], np.uint8)
        theta = np.zeros((4, 1, 48), np.float32)
        theta[[0, 3]] = np.nan
        translation = np.tile([0., 0., .6], (4, 1, 1)).astype(np.float32)
        translation[[0, 3]] = np.nan
        joints = np.repeat(translation[:, :, None], 21, axis=2)
        metadata = {'camera_id': 'm02', 'source_video': str(source),
            'resolution': [160, 120], 'frame_count': 4, 'fps': 30.,
            'frames_path': str(frame_observations), 'calibration': camera(),
            'original_calibration': camera(), 'rectification': {'enabled': False}}
        writer = ChunkedResultWriter(directory/'poses', ['m02'], ['right'])
        writer.write({'timestamps_ns': np.arange(4)*33333333,
            'reference_frame_indices': np.arange(4), 'frame_indices': np.arange(4)[:, None],
            'theta': theta, 'translation_m': translation, 'joints_reference_m': joints,
            'frame_status': states, 'keypoints_2d': np.zeros((4, 1, 1, 21, 2)),
            'point_valid_mask': np.ones((4, 1, 1, 21), bool)})
        result = writer.finish()
        result.update(camera_manifests={'m02': metadata},
            hand_assets={'right': {'calibration_path': 'synthetic-test-only.json',
                'mano_model_path': 'synthetic-test-only-model.pkl'}})
        return result, metadata

    def test_single_source_decode_creates_detection_joint_mesh_and_clean_videos(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result, meta = self.fixture(root)
            model = Synthetic778TestDouble()
            original_capture, source_opens = cv2.VideoCapture, []
            def capture(path):
                if str(path) == meta['source_video']:
                    source_opens.append(path)
                return original_capture(path)
            with patch('ego_hand_pipeline.exporting.cv2.VideoCapture', side_effect=capture):
                rendered = render_overlays(result, output_dir=root/'public',
                    log_dir=root/'private/logs', progress=False, model_factory=lambda *args: model)
            self.assertEqual(len(source_opens), 1)
            self.assertEqual(model.calls, [(2, True)])
            self.assertEqual({p.name for p in (root/'public').iterdir()},
                {'public_2d.mp4', 'public_joint.mp4', 'public_mano.mp4', 'video'})
            self.assertEqual({p.name for p in (root/'public/video').iterdir()},
                {'m02_undistorted.mp4', 'calibration.json'})
            self.assertEqual({v['kind'] for v in rendered['videos']}, {'2d', 'joint', 'mano'})
            self.assertEqual([v['pose_draws'] for v in rendered['videos']], [2, 2, 2])
            by_kind = {v['kind']: v for v in rendered['videos']}
            self.assertEqual(by_kind['mano']['mesh_opacity'], .85)
            self.assertTrue(all(v['frames'] == 4 and v['resolution'] == [160, 120]
                for v in rendered['videos']+rendered['preprocessed_videos']))
            self.assertFalse((root/'public/videos.json').exists())
            self.assertTrue((root/'poses/videos.json').is_file())
            self.assertEqual(list((root/'private/logs').glob('mesh_*')), [])
            cap = original_capture(str(root/'public/public_mano.mp4'))
            images = []
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                images.append(frame)
            cap.release()
            # Uniform endpoint frames stay uniform; current interior contains
            # a filled triangle, not the21joint skeleton of another filename.
            self.assertLess(float(images[0].std(axis=(0, 1)).max()), 1.)
            self.assertGreater(float(images[1].std(axis=(0, 1)).max()), 2.)
            self.assertLess(float(images[3].std(axis=(0, 1)).max()), 1.)
            calibration = json.loads((root/'public/video/calibration.json').read_text(encoding='utf-8'))
            self.assertEqual(calibration['cameras']['m02']['new_K'], camera()['K'])

    def test_multiview_result_renders_one_display_camera_and_retains_pose_source(self):
        """Display selection must not remove cameras from the fitted result."""
        import copy
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result, m02 = self.fixture(root)
            cameras = {}
            for cam, intensity in (('m01', 35), ('m02', 120), ('m03', 215)):
                meta = copy.deepcopy(m02)
                source = root/f'{cam}_source.mp4'
                writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*'mp4v'), 30., (160, 120))
                for _ in range(4):
                    writer.write(np.full((120, 160, 3), intensity, np.uint8))
                writer.release()
                meta.update(camera_id=cam, source_video=str(source))
                cameras[cam] = meta
            result['camera_ids'] = ['m01', 'm02', 'm03']
            result['reference_camera'] = 'm02'
            result['camera_manifests'] = cameras
            chunk = Path(result['chunks'][0]['path'])
            with np.load(chunk) as archive:
                data = {key: archive[key].copy() for key in archive.files}
            data['frame_indices'] = np.tile(data['frame_indices'], (1, 3))
            data['keypoints_2d'] = np.tile(data['keypoints_2d'], (1, 3, 1, 1, 1))
            data['point_valid_mask'] = np.tile(data['point_valid_mask'], (1, 3, 1, 1))
            np.savez_compressed(chunk, **data)
            before = chunk.read_bytes()
            native_capture = cv2.VideoCapture
            source_opens = []
            source_paths = {meta['source_video'] for meta in cameras.values()}
            def capture(path):
                if str(path) in source_paths:
                    source_opens.append(str(path))
                return native_capture(path)
            with patch('ego_hand_pipeline.exporting.cv2.VideoCapture', side_effect=capture):
                exported = render_overlays(result, output_dir=root/'ego01', progress=False,
                    log_dir=root/'logs/default', model_factory=lambda *args: Synthetic778TestDouble())
            self.assertEqual(source_opens, [cameras['m02']['source_video']])
            self.assertEqual({row['camera_id'] for row in exported['videos']}, {'m02'})
            self.assertEqual({path.name for path in (root/'ego01').glob('*.mp4')},
                {'ego01_2d.mp4', 'ego01_joint.mp4', 'ego01_mano.mp4'})
            self.assertEqual(result['camera_ids'], ['m01', 'm02', 'm03'])
            self.assertEqual(chunk.read_bytes(), before)
            calibration = json.loads((root/'ego01/video/calibration.json').read_text(encoding='utf-8'))
            self.assertEqual(set(calibration['cameras']), {'m01', 'm02', 'm03'})
            self.assertEqual({path.name for path in (root/'ego01/video').glob('*.mp4')},
                {'m02_undistorted.mp4'})
            self.assertEqual(exported['optimization_camera_ids'], ['m01', 'm02', 'm03'])
            with patch('ego_hand_pipeline.exporting.cv2.VideoCapture', side_effect=capture):
                overridden = render_overlays(result, output_dir=root/'chosen', progress=False,
                    log_dir=root/'logs/override', model_factory=lambda *args: Synthetic778TestDouble(),
                    display_camera_id='m01', annotation_prefix='take02', export_preprocessed=False)
            self.assertEqual(source_opens[-1], cameras['m01']['source_video'])
            self.assertEqual({row['camera_id'] for row in overridden['videos']}, {'m01'})
            self.assertEqual({path.name for path in (root/'chosen').glob('*.mp4')},
                {'take02_2d.mp4', 'take02_joint.mp4', 'take02_mano.mp4'})
            self.assertEqual(chunk.read_bytes(), before)

    def test_detection_video_uses_current_native_jsonl_and_does_not_fill_missing_points(self):
        """3D interpolation and optimizer masks cannot manufacture native2D."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result, meta = self.fixture(root)
            observed = {'detected': True, 'observed': True,
                'keypoints': [[25., 30.]]*21, 'point_valid_mask': [True]*21}
            partial = {'detected': True, 'observed': True,
                'keypoints': [[None, None]]+[[125., 90.]]*20,
                'point_valid_mask': [False]+[True]*20}
            predicted = {'detected': True, 'observed': False, 'is_prediction': True,
                'keypoints': [[25., 30.]]*21, 'point_valid_mask': [True]*21}
            rows = [{'frame_index': i, 'timestamp_ns': i*33333333,
                'hands': {'right': hand} if hand is not None else {}}
                for i, hand in enumerate((None, observed, partial, predicted))]
            Path(meta['frames_path']).write_text('\n'.join(json.dumps(row) for row in rows)+'\n', encoding='utf-8')
            path = Path(result['chunks'][0]['path'])
            with np.load(path) as archive:
                data = {key: archive[key].copy() for key in archive.files}
            # The chunk's stored fitting targets deliberately differ from the
            # native detector rows; the display contract is the latter.
            data['keypoints_2d'][:] = [145., 10.]
            data['optimizer_inlier_mask'] = np.zeros((4, 1, 1, 21), bool)
            data['optimizer_excluded_mask'] = np.ones((4, 1, 1, 21), bool)
            data['frame_status'][2, 0] = 2
            # Mark3D unavailable despite a current native2D measurement.
            data['frame_status'][1, 0] = 0
            data['theta'][1, 0] = np.nan
            data['translation_m'][1, 0] = np.nan
            data['joints_reference_m'][1, 0] = np.nan
            np.savez_compressed(path, **data)
            rendered = render_overlays(result, output_dir=root/'ego05', progress=False,
                log_dir=root/'logs', model_factory=lambda *args: Synthetic778TestDouble(),
                export_preprocessed=False)
            by_kind = {row['kind']: row for row in rendered['videos']}
            self.assertEqual(by_kind['2d']['pose_draws'], 2)
            self.assertEqual(by_kind['joint']['pose_draws'], 1)
            def decode(path):
                capture = cv2.VideoCapture(str(path)); frames = []
                try:
                    while True:
                        ok, image = capture.read()
                        if not ok:
                            break
                        frames.append(image)
                finally:
                    capture.release()
                return frames
            detector_frames = decode(root/'ego05/ego05_2d.mp4')
            joint_frames = decode(root/'ego05/ego05_joint.mp4')
            self.assertEqual(len(detector_frames), 4)
            for i in (0, 3):
                self.assertLess(float(detector_frames[i].std(axis=(0, 1)).max()), 1.)
            # Current detector coordinates are drawn even without3D, while a
            # sparse valid mask never resurrects the NaN wrist.
            self.assertGreater(float(detector_frames[1][23:37,18:32].std(axis=(0,1)).max()), 2.)
            self.assertGreater(float(detector_frames[2][83:97,118:132].std(axis=(0,1)).max()), 2.)
            self.assertLess(float(detector_frames[2][53:67,73:87].std(axis=(0,1)).max()), 1.)
            self.assertGreater(float(joint_frames[2][53:67,73:87].std(axis=(0,1)).max()), 2.)
            self.assertLess(float(joint_frames[1].std(axis=(0,1)).max()), 1.)
            self.assertGreater(float(np.abs(detector_frames[2].astype(float)-joint_frames[2]).mean()), .05)

    def test_default_display_falls_back_to_first_available_camera_without_m02(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result, metadata = self.fixture(root)
            metadata['camera_id'] = 'm03'
            result['camera_ids'] = ['m03']
            result['camera_manifests'] = {'m03': metadata}
            exported = render_overlays(result, output_dir=root/'ego03', progress=False,
                log_dir=root/'logs', model_factory=lambda *args: Synthetic778TestDouble(),
                export_preprocessed=False)
            self.assertEqual({row['camera_id'] for row in exported['videos']}, {'m03'})
            self.assertEqual({path.name for path in (root/'ego03').glob('*.mp4')},
                {'ego03_2d.mp4', 'ego03_joint.mp4', 'ego03_mano.mp4'})

    def test_asset_hash_mismatch_fails_before_mesh_forward(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result, _ = self.fixture(root)
            path = root/'calibration.json'
            path.write_text('{}', encoding='utf-8')
            result['hand_assets']['right'].update(calibration_path=str(path), calibration_sha256='wrong')
            with self.assertRaisesRegex(ValueError, 'changed after fitting'):
                _prepare_mesh_chunks(result, root, model_factory=lambda *args: Synthetic778TestDouble())

    def test_reuse_processed_video_skips_raw_decode_remap_and_clean_encoder(self):
        import hashlib
        import shutil
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result, meta = self.fixture(root)
            first = render_overlays(result, output_dir=root/'previous', progress=False,
                log_dir=root/'private/first', model_factory=lambda *args: Synthetic778TestDouble())
            old_video = root/'previous/video/m02_undistorted.mp4'
            old_calibration = root/'previous/video/calibration.json'
            fingerprints = [hashlib.sha256(p.read_bytes()).hexdigest() for p in (old_video, old_calibration)]
            # Force a false map path to demonstrate that reuse never loads or
            # applies remap, rather than merely passing through identity maps.
            meta['rectification_maps_path'] = str(root/'must-not-load.npz')
            native_capture = cv2.VideoCapture
            opened = []
            def capture(path):
                opened.append(str(path))
                return native_capture(path)
            from ego_hand_pipeline import exporting
            native_encoder = exporting._start_encoder
            destinations = []
            def encoder(destination, *args, **kwargs):
                destinations.append(Path(destination))
                return native_encoder(destination, *args, **kwargs)
            with patch.object(exporting.cv2, 'VideoCapture', side_effect=capture), \
                    patch.object(exporting, '_start_encoder', side_effect=encoder), \
                    patch.object(exporting.cv2, 'remap', side_effect=AssertionError('No second remap')):
                actual = render_overlays(result, output_dir=root/'updated', progress=False,
                    log_dir=root/'private/second', model_factory=lambda *args: Synthetic778TestDouble(),
                    reuse_processed_video_dir=root/'previous/video')
            self.assertNotIn(meta['source_video'], opened)
            self.assertTrue(all('undistorted' not in p.name for p in destinations))
            self.assertEqual(actual['preprocessed_videos'][0]['encoded_again'], False)
            self.assertTrue(actual['preprocessed_videos'][0]['reused_processed_video'])
            self.assertEqual((root/'updated/video/m02_undistorted.mp4').read_bytes(), old_video.read_bytes())
            self.assertEqual(fingerprints, [hashlib.sha256(p.read_bytes()).hexdigest() for p in (old_video, old_calibration)])

    def test_processed_reuse_rejects_mismatched_geometry_counts_and_enhancement(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result, meta = self.fixture(root)
            render_overlays(result, output_dir=root/'previous', progress=False,
                log_dir=root/'private/first', model_factory=lambda *args: Synthetic778TestDouble())
            directory = root/'previous/video'
            self.assertIsNotNone(_processed_video_reuse(directory, 'm02', meta))
            altered = json.loads(json.dumps(meta)); altered['calibration']['K'][0][0] += 1.
            self.assertIsNone(_processed_video_reuse(directory, 'm02', altered))
            altered = json.loads(json.dumps(meta)); altered['frame_count'] = 3
            self.assertIsNone(_processed_video_reuse(directory, 'm02', altered))
            altered = json.loads(json.dumps(meta)); altered['config'] = {'enhancement': {'enabled': True}}
            self.assertIsNone(_processed_video_reuse(directory, 'm02', altered))

    def test_failed_same_directory_reuse_does_not_export_with_stale_calibration(self):
        import hashlib
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result, meta = self.fixture(root)
            render_overlays(result, output_dir=root/'public', progress=False,
                log_dir=root/'private/first', model_factory=lambda *args: Synthetic778TestDouble())
            clean = root/'public/video/m02_undistorted.mp4'
            calibration = root/'public/video/calibration.json'
            fingerprints = [hashlib.sha256(path.read_bytes()).hexdigest() for path in (clean, calibration)]
            meta['calibration']['K'][0][0] += 1.
            with self.assertRaisesRegex(ValueError, 'use a new output directory'):
                render_overlays(result, output_dir=root/'public', progress=False,
                    log_dir=root/'private/second', model_factory=lambda *args: Synthetic778TestDouble(),
                    reuse_processed_video_dir=root/'public/video')
            self.assertEqual(fingerprints, [hashlib.sha256(path.read_bytes()).hexdigest() for path in (clean, calibration)])

    def test_optional_measurement_flags_are_preserved_in_per_hand_json(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            writer = ChunkedResultWriter(root/'poses', ['m02'], ['right'])
            arrays = {'timestamps_ns': np.asarray([1]), 'reference_frame_indices': np.asarray([0]),
                'frame_indices': np.asarray([[0]]), 'frame_status': np.asarray([[1]], np.uint8),
                'theta': np.zeros((1,1,48)), 'translation_m': np.zeros((1,1,3)),
                'joints_reference_m': np.zeros((1,1,21,3)), 'keypoints_2d': np.zeros((1,1,1,21,2)),
                'point_valid_mask': np.ones((1,1,1,21), bool),
                'optimizer_inlier_mask': np.ones((1,1,1,21), bool),
                'optimizer_excluded_mask': np.zeros((1,1,1,21), bool),
                'observation_weight': np.full((1,1,1,21), .5), 'camera_quality': np.asarray([[[4]]], np.uint8)}
            arrays['optimizer_inlier_mask'][0,0,0,4] = False
            arrays['optimizer_excluded_mask'][0,0,0,4] = True
            writer.write(arrays)
            row = json.loads((root/'poses/poses.jsonl').read_text(encoding='utf-8'))
            hand = row['hands']['right']
            self.assertTrue(hand['point_valid_mask']['m02'][4])
            self.assertTrue(hand['optimizer_excluded_mask']['m02'][4])
            self.assertFalse(hand['optimizer_inlier_mask']['m02'][4])
            self.assertEqual(hand['camera_quality']['m02'], 4)
            self.assertEqual(hand['observation_weight']['m02'][4], .5)


class RealMANOAssetTests(unittest.TestCase):
    def test_available_real_assets_return778_vertices_from_the_fixed_side_models(self):
        from ego_hand_pipeline.optimization import make_hand_model
        directory = os.environ.get('EGO_HAND_TEST_ASSETS')
        if not directory:
            self.skipTest('Set EGO_HAND_TEST_ASSETS to optional licensed MANO/profile test assets')
        root = Path(directory)
        for side in ('right', 'left'):
            profile = root/f'{side}.json'
            asset = root/f'MANO_{side.upper()}.pkl'
            if not profile.is_file() or not asset.is_file():
                self.skipTest('Licensed subject-specific MANO test assets are not present')
            with self.subTest(side=side):
                model = make_hand_model(side, profile, asset)
                with torch.inference_mode():
                    output = model(torch.zeros((2, 3)), torch.zeros((2, 45)), return_vertices=True)
                self.assertEqual(output['vertices'].shape, (2, 778, 3))
                self.assertEqual(output['joints'].shape, (2, 21, 3))
                self.assertGreater(model.faces.shape[0], 1000)
                self.assertTrue(torch.isfinite(output['vertices']).all())
                # These are the very same fixed-beta/scale wrist-relative
                # vertices returned by the real fitting models, not a skin
                # surrogate drawn around the21joint skeleton.
                np.testing.assert_allclose(output['joints'][:, 0], np.zeros((2, 3)), atol=1e-8)


if __name__ == '__main__':
    unittest.main()
