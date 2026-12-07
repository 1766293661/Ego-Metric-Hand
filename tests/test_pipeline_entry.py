"""Validate public CLI configuration and safe reuse of disk landmark streams."""
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

from ego_hand_pipeline.config import PipelineConfig
from ego_hand_pipeline.data_loader import VideoSource
from ego_hand_pipeline import pipeline


class UnifiedEntryTests(unittest.TestCase):
    def test_pose_candidate_triggers_validate_without_changing_2d_settings(self):
        from ego_hand_pipeline.config import config_from_dict
        baseline = PipelineConfig()
        enabled = config_from_dict({'optimizer': {'pose_seed_candidates': True,
            'pose_seed_trigger_rotation_deg': 75., 'pose_seed_minimum_views': 3,
            'pose_seed_identity_threshold': .9}})
        self.assertEqual(pipeline.extraction_settings(baseline), pipeline.extraction_settings(enabled))
        for key, values in {
            'pose_seed_trigger_rotation_deg': (True, -1, 181, float('nan')),
            'pose_seed_minimum_views': (True, 0, 1.5),
            'pose_seed_identity_threshold': (True, -.1, 1.1, float('inf')),
        }.items():
            for value in values:
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    config_from_dict({'optimizer': {key: value}})
        self.assertIn('pose_candidate_quality.py', pipeline.optimizer_source_hashes())

    def test_identity_association_and_pose_candidates_are_explicit_opt_in(self):
        import copy
        from ego_hand_pipeline.config import config_from_dict
        baseline = PipelineConfig()
        self.assertFalse(baseline.optimizer.pose_seed_candidates)
        self.assertFalse(baseline.tracking.multiview_identity)
        self.assertFalse(baseline.tracking.multiview_single_view_continuation)
        self.assertFalse(baseline.tracking.identity_reference_view_fallback)
        self.assertFalse(baseline.tracking.identity_reacquisition)
        enabled = copy.deepcopy(baseline)
        enabled.optimizer.pose_seed_candidates = True
        enabled.tracking.multiview_identity = True
        enabled.tracking.multiview_single_view_continuation = True
        enabled.tracking.identity_reference_view_fallback = True
        enabled.tracking.identity_reacquisition = True
        enabled.validate()
        # These options consume the same immutable SDK observations.
        self.assertEqual(pipeline.extraction_settings(baseline), pipeline.extraction_settings(enabled))
        for values in ({'optimizer': {'pose_seed_candidates': 'yes'}},
                       {'tracking': {'multiview_identity': 'yes'}},
                       {'tracking': {'multiview_single_view_continuation': 'yes'}},
                       {'tracking': {'multiview_single_view_continuation': True}},
                       {'tracking': {'identity_reference_view_fallback': True}},
                       {'tracking': {'identity_reference_view_fallback': 'yes'}},
                       {'tracking': {'identity_reacquisition': True}},
                       {'tracking': {'identity_reacquisition': 'yes'}},
                       {'tracking': {'identity_reacquisition_confirm_frames': 2}},
                       {'tracking': {'identity_reacquisition_confirm_frames': True}},
                       {'tracking': {'identity_reacquisition_confirm_frames': 3.5}},
                       {'tracking': {'identity_single_view_max_age_s': 0.}},
                       {'tracking': {'identity_single_view_max_age_s': 1.1}},
                       {'tracking': {'identity_single_view_margin': float('nan')}}):
            with self.assertRaises(ValueError):
                config_from_dict(values)

    def test_raw_detector_mode_does_not_reuse_legacy_rectified_image_settings(self):
        from ego_hand_pipeline.config import config_from_dict
        raw = PipelineConfig()
        self.assertEqual(raw.mediapipe.input_image_space, 'raw')
        legacy = raw.to_dict()
        legacy['mediapipe'].pop('input_image_space')
        self.assertEqual(pipeline.extraction_settings(legacy)['mediapipe']['input_image_space'], 'rectified')
        self.assertNotEqual(pipeline.extraction_settings(legacy), pipeline.extraction_settings(raw))
        args = pipeline.parser().parse_args(['--input', 'test.mp4', '--detector-image-space', 'rectified'])
        self.assertEqual(pipeline.configuration(args).mediapipe.input_image_space, 'rectified')
        with self.assertRaisesRegex(ValueError, 'input_image_space'):
            config_from_dict({'mediapipe': {'input_image_space': 'unknown'}})

    def test_display_view_selection_keeps_multiview_inputs_and_extraction_settings(self):
        args = pipeline.parser().parse_args(['--input', 'video.mp4', '--cameras', 'm01', 'm02', 'm03',
            '--display-camera', 'm3'])
        config = pipeline.configuration(args)
        self.assertEqual(config.camera_ids, ('m01', 'm02', 'm03'))
        self.assertEqual(config.display_camera, 'm03')
        original = pipeline.configuration(pipeline.parser().parse_args(['--input', 'video.mp4']))
        self.assertEqual(pipeline.extraction_settings(config), pipeline.extraction_settings(original))
        self.assertEqual(original.display_camera, 'm02')
        self.assertEqual(PipelineConfig(camera_ids=('m01',)).display_camera, 'm01')
        with self.assertRaisesRegex(ValueError, 'display_camera_id'):
            PipelineConfig(camera_ids=('m01', 'm02'), display_camera_id='m03').validate()

    def test_cli_overrides_json_without_losing_other_settings(self):
        args = pipeline.parser().parse_args(['--input', 'video.mp4', '--camera-id', 'm2',
            '--hands', 'both', '--tracker-threshold', '.42', '--enhance', '--no-smooth',
            '--hand-calibration', 'left=calibration/left.json'])
        config = pipeline.configuration(args)
        self.assertEqual(config.camera_ids, ('m02',))
        self.assertEqual(config.sdk_num_hands, 2)
        self.assertEqual(config.mediapipe.min_tracking_confidence, .42)
        self.assertEqual(config.mediapipe.min_hand_detection_confidence, .3)
        self.assertTrue(config.enhancement.enabled)
        self.assertFalse(config.optimizer.smoothing)
        self.assertIn('left', config.hand_calibrations)

    def test_gpu_batch_is_not_silently_accepted(self):
        config = PipelineConfig()
        config.mediapipe.device = 'gpu'
        with self.assertRaisesRegex(ValueError, 'CPU'):
            config.validate()
        config.mediapipe.device = 'cpu'
        config.mediapipe.batch_size = 8
        with self.assertRaisesRegex(ValueError, 'sequential'):
            config.validate()

    def test_observation_reuse_checks_bytes_settings_and_original_input(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model, video, rows = [root/name for name in ('model.task', 'm02.mp4', 'frames.jsonl')]
            model.write_bytes(b'model'); video.write_bytes(b'video'); rows.write_text('{}\n')
            config = PipelineConfig()
            config.mediapipe.model_path = str(model)
            source = VideoSource(str(video), 'm02', calibration={'K': [[1,0,0],[0,1,0],[0,0,1]]})
            manifest = {'complete': True, 'camera_id': 'm02', 'frames_path': str(rows),
                'frames_sha256': pipeline.file_sha(rows), 'input_signature': pipeline.input_signature(source),
                'config': config.to_dict(), 'frontend_source_hashes': pipeline.frontend_source_hashes(),
                'provenance': {'model_sha256': pipeline.file_sha(model)}}
            pipeline.validate_saved_observations([manifest], [source], config)
            old_hash = manifest['frontend_source_hashes']['config.py']
            manifest['frontend_source_hashes']['config.py'] = 'historical-config-schema'
            config.batch_workers = 2
            config.optimizer.threads = 6
            pipeline.validate_saved_observations([manifest], [source], config)
            self.assertEqual(manifest['frontend_source_hashes']['config.py'], 'historical-config-schema')
            image_hash = manifest['frontend_source_hashes']['extraction.py']
            manifest['frontend_source_hashes']['extraction.py'] = 'changed-image-code'
            with self.assertRaisesRegex(ValueError, 'extraction implementation changed'):
                pipeline.validate_saved_observations([manifest], [source], config)
            manifest['frontend_source_hashes']['extraction.py'] = image_hash
            manifest['frontend_source_hashes']['config.py'] = old_hash
            rows.write_text('{"changed":true}\n')
            with self.assertRaisesRegex(ValueError, 'landmark stream changed'):
                pipeline.validate_saved_observations([manifest], [source], config)
            rows.write_text('{}\n')
            config.mediapipe.min_tracking_confidence = .8
            with self.assertRaisesRegex(ValueError, 'settings changed'):
                pipeline.validate_saved_observations([manifest], [source], config)
            config.mediapipe.min_tracking_confidence = .3
            video.write_bytes(b'different video')
            with self.assertRaisesRegex(ValueError, 'changed/different video'):
                pipeline.validate_saved_observations([manifest], [source], config)

    def test_missing_left_assets_fail_before_image_processing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = PipelineConfig(hands='both', subject_id='operator_002', camera_ids=('m02',), input_mode='mono')
            model = root/'hand.task'
            model.write_bytes(b'test')
            config.mediapipe.model_path = str(model)
            person = root/'calibration/subjects/operator_002'
            person.mkdir(parents=True)
            (person/'right.json').write_text(json.dumps({'subject_id': 'operator_002', 'side': 'right'}))
            with patch.object(pipeline, 'ROOT', root), \
                    patch('ego_hand_pipeline.optimization.validate_hand_assets') as validate:
                with self.assertRaisesRegex(FileNotFoundError, 'operator_002/left.*missing'):
                    pipeline.preflight(config, [VideoSource('m02.mp4', 'm02', calibration={'resolution': [64, 48]})], require_3d=True)
                validate.assert_not_called()

    def test_subject_cli_keeps_calibration_lookup_per_person(self):
        args = pipeline.parser().parse_args(['--input', 'video.mp4', '--camera-id', 'm02', '--subject', 'operator_002'])
        config = pipeline.configuration(args)
        self.assertEqual(config.subject_id, 'operator_002')
        self.assertEqual(config.hand_calibrations, {})

    def test_hand_identity_cli_override_preserves_sdk_threshold_and_generic_default(self):
        from ego_hand_pipeline.config import TrackingConfig
        self.assertEqual(TrackingConfig().identity_mode, 'sdk')
        args = pipeline.parser().parse_args(['--input', 'video.mp4', '--camera-id', 'm02',
            '--hand-identity', 'trajectory', '--handedness-threshold', '.65'])
        config = pipeline.configuration(args)
        self.assertEqual(config.tracking.identity_mode, 'trajectory')
        self.assertEqual(config.tracking.min_handedness_confidence, .65)
        self.assertEqual(config.tracking.identity_lost_timeout_s, 1.)
        self.assertEqual(config.tracking.identity_max_prediction_s, .5)
        self.assertEqual(config.tracking.identity_bootstrap_handedness, .8)

    def test_identity_configuration_rejects_unknown_modes_and_invalid_timeouts(self):
        from ego_hand_pipeline.config import TrackingConfig
        for values in ({'identity_mode': 'automatic'}, {'identity_lost_timeout_s': 0.},
                {'identity_max_prediction_s': float('nan')}, {'identity_max_prediction_s': 2.},
                {'identity_bootstrap_handedness': 1.1}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                TrackingConfig(**values).validate()

    def test_run_tag_is_independent_of_extraction_settings_and_rejects_path_traversal(self):
        from ego_hand_pipeline.config import PipelineConfig
        from ego_hand_pipeline.run_layout import resolve_work_cache
        args = pipeline.parser().parse_args(['--input', 'video.mp4', '--camera-id', 'm02',
            '--run-tag', 'accuracy_v1', '--observations', 'frozen/camera_manifests.json'])
        tagged = pipeline.configuration(args)
        self.assertEqual(tagged.run_tag, 'accuracy_v1')
        base = pipeline.configuration(pipeline.parser().parse_args([
            '--input', 'video.mp4', '--camera-id', 'm02']))
        self.assertEqual(pipeline.extraction_settings(tagged), pipeline.extraction_settings(base))
        cache = resolve_work_cache(pipeline.ROOT, tagged, 'ego02')
        self.assertEqual(cache, pipeline.ROOT/'.cache/runs'/tagged.subject_id/'ego02/variants/accuracy_v1')
        for name in ('../baseline', 'a/b', '.', '', 'a\\b'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                PipelineConfig(run_tag=name).validate()

    def test_explicit_frozen_observations_allow_old_code_but_not_changed_pixels_or_thresholds(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model, video, rows = [root/name for name in ('model.task', 'm02.mp4', 'frames.jsonl')]
            model.write_bytes(b'model'); video.write_bytes(b'video'); rows.write_text('{}\n')
            config = PipelineConfig()
            config.mediapipe.model_path = str(model)
            source = VideoSource(str(video), 'm02', calibration={'K': [[1,0,0],[0,1,0],[0,0,1]]})
            manifest = {'complete': True, 'camera_id': 'm02', 'frames_path': str(rows),
                'frames_sha256': pipeline.file_sha(rows), 'input_signature': pipeline.input_signature(source),
                'config': config.to_dict(), 'frontend_source_hashes': {'extraction.py': 'old-producer'},
                'provenance': {'model_sha256': pipeline.file_sha(model)}}
            with self.assertRaisesRegex(ValueError, 'extraction implementation changed'):
                pipeline.validate_saved_observations([manifest], [source], config)
            pipeline.validate_saved_observations([manifest], [source], config, explicit_frozen_reuse=True)
            self.assertEqual(manifest['frontend_source_hashes'], {'extraction.py': 'old-producer'})
            config.mediapipe.min_tracking_confidence = .8
            with self.assertRaisesRegex(ValueError, 'settings changed'):
                pipeline.validate_saved_observations([manifest], [source], config, explicit_frozen_reuse=True)
            config.mediapipe.min_tracking_confidence = .3
            rows.write_text('{"changed":true}\n')
            with self.assertRaisesRegex(ValueError, 'landmark stream changed'):
                pipeline.validate_saved_observations([manifest], [source], config, explicit_frozen_reuse=True)

    def test_preview_limit_cannot_be_reused_as_a_full_recording(self):
        pipeline.validate_frame_limit([{'max_frames': 120}], 120)
        pipeline.validate_frame_limit([{'max_frames': None}], None)
        with self.assertRaisesRegex(ValueError, 'different native frame limit'):
            pipeline.validate_frame_limit([{'max_frames': 120}], None)

    def test_optimizer_thread_and_hand_worker_cli_override(self):
        args = pipeline.parser().parse_args(['--input', 'video.mp4', '--camera-id', 'm02',
            '--optimizer-threads', '3', '--hand-workers', '2', '--resume'])
        config = pipeline.configuration(args)
        self.assertEqual(config.optimizer.threads, 3)
        self.assertEqual(config.optimizer.hand_workers, 2)
        self.assertTrue(args.resume)

    def test_optimizer_checkpoint_rejects_changed_initialization_and_legacy_code(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            profile = root/'right.json'; profile.write_text('{"side":"right"}')
            checkpoint_path = root/'checkpoint.json'
            settings = {'iterations': 200, 'progress': True}
            observations = [{'camera_id': 'm02', 'frames_sha256': 'unchanged-pixels'}]
            old_hashes = {'pose_initialization.py': 'old-init', 'legacy/pose_model.py': 'old-model'}
            with patch.object(pipeline, 'optimizer_source_hashes', return_value=old_hashes):
                old = pipeline.optimizer_checkpoint(settings, {'right': profile}, observations)
            checkpoint_path.write_text(json.dumps(old), encoding='utf-8')
            pipeline.validate_optimizer_checkpoint(checkpoint_path, old)
            for name in old_hashes:
                new_hashes = {**old_hashes, name: 'changed-source'}
                with patch.object(pipeline, 'optimizer_source_hashes', return_value=new_hashes):
                    changed = pipeline.optimizer_checkpoint(settings, {'right': profile}, observations)
                with self.assertRaisesRegex(ValueError, 'implementation.*restart-fit'):
                    pipeline.validate_optimizer_checkpoint(checkpoint_path, changed)
            legacy = {k: v for k, v in old.items() if k not in ('schema', 'optimizer_source_hashes')}
            checkpoint_path.write_text(json.dumps(legacy), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'implementation'):
                pipeline.validate_optimizer_checkpoint(checkpoint_path, old)

    def test_optimizer_checkpoint_covers_all_numerical_sources_but_not_progress(self):
        hashes = pipeline.optimizer_source_hashes()
        for name in ('optimization.py', 'fast_mano.py', 'pose_initialization.py', 'exporting.py',
                'legacy/pose_model.py', 'legacy/optimize_multiview.py',
                'legacy/optimizer_observations.py', 'legacy/temporal_regularization.py',
                'legacy/final_pose_filter.py', 'legacy/pose_interpolation.py', 'legacy/savgol_filter.py'):
            self.assertIn(name, hashes)
            self.assertEqual(len(hashes[name]), 64)
        with tempfile.TemporaryDirectory() as directory:
            profile = Path(directory)/'right.json'; profile.write_text('{}')
            a = pipeline.optimizer_checkpoint({'progress': True, 'iterations': 200}, {'right': profile}, [])
            b = pipeline.optimizer_checkpoint({'progress': False, 'iterations': 200}, {'right': profile}, [])
            self.assertEqual(a, b)

    def test_status_only_routes_to_monitor_without_preflight_or_output_creation(self):
        from ego_hand_pipeline.config import PipelineConfig
        args = pipeline.parser().parse_args(['--status', '--no-progress'])
        config = PipelineConfig(input_path='missing-not-opened', output_dir='must-not-create')
        with patch.object(pipeline, 'configuration', return_value=config), \
                patch('ego_hand_pipeline.run_status.monitor_runs', return_value=0) as monitor, \
                patch.object(pipeline, 'recording_inputs') as discover, \
                patch.object(pipeline, 'preflight') as preflight, \
                patch.object(pipeline, 'configure_logging') as logging_setup:
            self.assertEqual(pipeline.run(args), 0)
        monitor.assert_called_once_with(pipeline.ROOT, config, once=True, max_frames=None)
        discover.assert_not_called()
        preflight.assert_not_called()
        logging_setup.assert_not_called()


if __name__ == '__main__':
    unittest.main()
