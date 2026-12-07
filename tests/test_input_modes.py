"""Portable input contracts without private data or model weights."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from ego_hand_pipeline.config import PipelineConfig, config_from_dict, normalize_camera_id
from ego_hand_pipeline.data_loader import discover_sources, iter_video_frames, load_camera_calibration
from ego_hand_pipeline import pipeline
from ego_hand_pipeline.synchronization import iter_synchronized


class PortableInputModeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.K = [[50., 0., 32.], [0., 50., 24.], [0., 0., 1.]]

    def write(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding='utf-8')
        return path

    def camera(self, translation=0.):
        transform = np.eye(4); transform[0, 3] = translation
        return {'K': self.K, 'D': [0.]*4, 'distortion_model': 'none',
            'resolution': [64, 48], 'T_camera_reference': transform.tolist()}

    def video(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 25., (64, 48))
        if not writer.isOpened():
            self.skipTest('MP4 test encoder is unavailable')
        for index in range(3):
            writer.write(np.full((48, 64, 3), 30*index, np.uint8))
        writer.release()
        return path

    def model(self):
        model = self.root/'test.task'; model.write_bytes(b'not executed')
        return str(model)

    def test_modes_have_explicit_camera_count_contracts(self):
        for mode, cameras in [('mono', ['cam0', 'cam1']), ('multiview', ['cam0'])]:
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                config_from_dict({'input_mode': mode, 'camera_ids': cameras})
        mono = config_from_dict({'input_mode': 'auto', 'camera_ids': ['cam0']})
        self.assertEqual(mono.resolved_mode, 'mono')
        self.assertEqual(mono.reference_camera, 'cam0')
        multi = config_from_dict({'input_mode': 'multiview', 'camera_ids': ['front', 'side'],
            'reference_camera_id': 'side', 'display_camera_id': 'front'})
        self.assertEqual(multi.resolved_mode, 'multiview')
        self.assertEqual(multi.reference_camera, 'side')
        self.assertEqual(multi.display_camera, 'front')
        with self.assertRaisesRegex(ValueError, 'Monocular'):
            config_from_dict({'input_mode': 'mono', 'camera_ids': ['cam0'],
                'tracking': {'multiview_identity': True}})

    def test_camera_ids_are_generic_safe_and_keep_legacy_aliases(self):
        self.assertEqual(normalize_camera_id('m2'), 'm02')
        self.assertEqual(normalize_camera_id('Desk_Left'), 'desk_left')
        for value in ('../cam0', 'a/b', 'a\\b', 'cam0.mp4', '', 'CON', 'LPT1'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                normalize_camera_id(value)

    def test_generic_cam0_filename_does_not_match_embedded_legacy_m0(self):
        video = self.video(self.root/'cam0.mp4')
        self.write(video.with_suffix('.calibration.json'), self.camera())
        self.assertEqual(discover_sources(video, ['cam0'])[0].camera_id, 'cam0')

    def test_single_video_uses_its_own_frame_and_fps_without_capture_file(self):
        video = self.video(self.root/'clip.mp4')
        calibration = self.camera(.12)
        path = self.write(video.with_suffix('.calibration.json'), calibration)
        sources = discover_sources(video, ['cam0'])
        self.assertEqual(len(sources), 1)
        self.assertIsNone(sources[0].timestamps_path)
        self.assertEqual(sources[0].calibration['reference_camera'], 'cam0')
        np.testing.assert_array_equal(sources[0].calibration['T_camera_reference'], np.eye(4))
        self.assertEqual(sources[0].calibration['source_T_camera_reference'][0][3], .12)
        frames = iter_video_frames(sources[0])
        first = next(frames)
        self.assertEqual(first.timestamp_ns, 0)
        self.assertIn('fps_fallback', first.timestamp_source)
        self.assertEqual(next(frames).timestamp_ns, 40_000_000)
        frames.close()
        config = config_from_dict({'input_mode': 'mono', 'camera_ids': ['cam0'],
                                  'mediapipe': {'model_path': self.model()}})
        pipeline.preflight(config, sources, require_3d=False)

    def test_portable_multiview_requires_real_timestamps_common_frame_and_baseline(self):
        for cam in ('front', 'side'):
            self.video(self.root/f'{cam}.mp4')
        value = {'reference_camera': 'front', 'translation_unit': 'm',
            'cameras': {'front': self.camera(), 'side': self.camera(.08)}}
        self.write(self.root/'calibration.json', value)
        config = config_from_dict({'input_mode': 'multiview', 'camera_ids': ['front', 'side'],
                                  'mediapipe': {'model_path': self.model()}})
        sources = discover_sources(self.root, config.camera_ids)
        with self.assertRaisesRegex(ValueError, 'capture timestamps'):
            pipeline.preflight(config, sources, require_3d=False)
        for cam in config.camera_ids:
            (self.root/f'{cam}.txt').write_text('1000000000\n1040000000\n1080000000\n')
        sources = discover_sources(self.root, config.camera_ids)
        pipeline.preflight(config, sources, require_3d=False)
        self.assertEqual({s.calibration['reference_camera'] for s in sources}, {'front'})
        for source in sources:
            source.calibration['T_camera_reference'] = np.eye(4).tolist()
        with self.assertRaisesRegex(ValueError, 'nonzero physical baseline'):
            pipeline.preflight(config, sources, require_3d=False)

    def test_multi_cannot_silently_treat_two_cameras_as_identity(self):
        for cam in ('cam0', 'cam1'):
            (self.root/f'{cam}.mp4').touch()
        single = self.camera(); single.pop('T_camera_reference')
        self.write(self.root/'calibration.json', single)
        with self.assertRaisesRegex(ValueError, 'cannot define extrinsics'):
            discover_sources(self.root, ['cam0', 'cam1'])

    def test_unknown_distortion_and_nonrigid_extrinsics_are_rejected(self):
        value = self.camera(); value['T_camera_reference'][0][0] = 2.
        path = self.write(self.root/'camera.json', value)
        with self.assertRaisesRegex(ValueError, 'rigid'):
            load_camera_calibration(path, 'cam0')
        value = self.camera(); value['D'][0] = .1; value.pop('distortion_model')
        self.write(path, value)
        with self.assertRaisesRegex(ValueError, 'explicit distortion_model'):
            load_camera_calibration(path, 'cam0')

    def test_custom_sync_reference_retains_that_native_timeline(self):
        manifests = []
        for cam, stamps in [('front', [100, 200]), ('side', [101, 151, 201])]:
            path = self.root/(cam+'.jsonl')
            path.write_text(''.join(json.dumps({'frame_index': i, 'timestamp_ns': t})+'\n'
                                    for i, t in enumerate(stamps)), encoding='utf-8')
            manifests.append({'camera_id': cam, 'frames_path': str(path),
                              'synchronization_reference_camera': 'side'})
        packets = list(iter_synchronized(manifests, tolerance_ns=2))
        self.assertEqual([p['timestamp_ns'] for p in packets], [101, 151, 201])
        self.assertIsNone(packets[1]['frames']['front'])
        self.assertEqual([p['reference_camera'] for p in packets], ['side']*3)

    def test_cli_mono_mode_routes_without_multiview_association(self):
        video = self.video(self.root/'clip.mp4')
        self.write(video.with_suffix('.calibration.json'), self.camera())
        config = self.write(self.root/'config.json', {'input_path': str(video),
            'input_mode': 'mono', 'camera_ids': ['cam0'], 'hands': 'both',
            'quality_gate': {'enabled': False},
            'output_dir': str(self.root/'output'), 'mediapipe': {'model_path': self.model()}})
        args = pipeline.parser().parse_args(['--config', str(config), '--stage', 'extract', '--no-progress'])
        resolved = pipeline.configuration(args)
        self.assertEqual(resolved.tracking.identity_mode, 'trajectory')
        self.assertEqual(resolved.resolved_mode, 'mono')
        def extract(sources, cfg, work, **options):
            self.assertEqual([s.camera_id for s in sources], ['cam0'])
            rows = work/'mock.jsonl'; rows.write_text('')
            return [{'camera_id': 'cam0', 'frames_path': str(rows), 'frame_count': 0}]
        with patch.object(pipeline, 'ROOT', self.root), \
                patch.object(pipeline, 'configure_logging', return_value=self.root/'mock.log'), \
                patch.object(pipeline, 'extract_parallel', side_effect=extract) as extractor, \
                patch('ego_hand_pipeline.multiview_association.associate_observations', side_effect=AssertionError('multi path')):
            self.assertEqual(pipeline.run(args), 0)
        extractor.assert_called_once()

    def test_poor_2d_skips_all_3d_and_preserves_previous_delivery(self):
        from ego_hand_pipeline.tracking import missing_hand
        video = self.video(self.root/'clip.mp4')
        self.write(video.with_suffix('.calibration.json'), self.camera())
        config_path = self.write(self.root/'poor.json', {'input_path': str(video),
            'input_mode': 'mono', 'camera_ids': ['cam0'], 'hands': 'right',
            'output_dir': str(self.root/'output'), 'mediapipe': {'model_path': self.model()}})
        args = pipeline.parser().parse_args(['--config', str(config_path), '--no-progress'])
        config = pipeline.configuration(args)
        config.output_dir = str(self.root/'output/ego01')
        public = Path(config.output_dir); public.mkdir(parents=True)
        (public/'ego01_joint.mp4').write_bytes(b'old joint')
        (public/'ego01_mano.mp4').write_bytes(b'old mesh')
        (public/'位姿记录').mkdir()
        (public/'位姿记录/poses.jsonl').write_bytes(b'old poses')
        def extract(sources, cfg, work, **options):
            path = work/'poor.jsonl'
            path.write_text(''.join(json.dumps({'frame_index': i, 'timestamp_ns': i*40_000_000,
                'hands': {'right': missing_hand('right')}})+'\n' for i in range(3)), encoding='utf-8')
            return [{'camera_id': 'cam0', 'frames_path': str(path), 'frame_count': 3,
                'selected_hands': ['right'], 'resolution': [64, 48], 'calibration': self.camera()}]
        def render(manifests, **kwargs):
            destination = Path(kwargs['output_dir'])/'ego01_2d.mp4'
            destination.write_bytes(b'new2d')
            return {'path': str(destination), 'kind': '2d'}
        with patch.object(pipeline, 'ROOT', self.root), \
                patch.object(pipeline, 'configure_logging', return_value=public/'ego01.log'), \
                patch.object(pipeline, 'extract_parallel', side_effect=extract), \
                patch('ego_hand_pipeline.exporting.render_2d_only', side_effect=render) as preview, \
                patch('ego_hand_pipeline.optimization.WindowOptimizer', side_effect=AssertionError('must skip3D')) as optimizer:
            self.assertEqual(pipeline.run_recording(args, config), 0)
        optimizer.assert_not_called(); preview.assert_called_once()
        self.assertTrue((public/'ego01_2d.mp4').exists())
        self.assertFalse((public/'ego01_joint.mp4').exists())
        self.assertFalse((public/'ego01_mano.mp4').exists())
        self.assertFalse((public/'位姿记录').exists())
        summary = json.loads(next((self.root/'.cache/runs').rglob('run_summary.json')).read_text(encoding='utf-8'))
        self.assertEqual(summary['status'], 'rejected_2d_quality')
        self.assertFalse(summary['annotation_complete'])
        self.assertFalse(summary['quality_gate']['passed'])
        records = summary['preserved_previous_outputs']
        self.assertEqual(len(records), 3)
        self.assertEqual(Path(records[0]['preserved_path']).read_bytes(), b'old joint')

    def test_public_example_configs_use_the_documented_mode_contract(self):
        project = Path(__file__).resolve().parents[1]
        for filename, mode, count in [('monocular.json', 'mono', 1), ('multiview.json', 'multiview', 3)]:
            with self.subTest(config=filename):
                args = pipeline.parser().parse_args(['--config', str(project/'configs'/filename)])
                config = pipeline.configuration(args)
                self.assertEqual(config.resolved_mode, mode)
                self.assertEqual(len(config.camera_ids), count)
                self.assertEqual(config.reference_camera, 'cam0')
                self.assertTrue(config.quality_gate.enabled)


if __name__ == '__main__':
    unittest.main()
