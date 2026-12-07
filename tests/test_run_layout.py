"""Public pose records are self-contained and caches cannot cross recordings."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from ego_hand_pipeline.data_loader import VideoSource
from ego_hand_pipeline.run_layout import (bind_recording, publish_pose_records, resolve_work_cache,
    archive_legacy_annotation_videos)


class RunLayoutTests(unittest.TestCase):
    def test_reversible_archive_only_moves_old_annotations_after_verified_replacements(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            public, cache = root/'outputs/ego02', root/'cache/runs/test_subject/ego02'
            public.mkdir(parents=True)
            videos = []
            for kind in ('2d', 'joint', 'mano'):
                path = public/f'ego02_{kind}.mp4'; path.write_bytes(b'new')
                videos.append({'kind': kind, 'camera_id': 'm02', 'path': str(path), 'full_decode_verified': True})
            old = public/'m01_joint.mp4'; old.write_bytes(b'previous')
            original = public/'original.mp4'; original.write_bytes(b'source')
            clean = public/'video'; clean.mkdir()
            (clean/'m01_undistorted.mp4').write_bytes(b'preprocessed')
            with patch('ego_hand_pipeline.run_layout.RUN_CACHE_ROOT', root/'cache/runs'):
                videos[0]['full_decode_verified'] = False
                with self.assertRaisesRegex(ValueError, 'verification'):
                    archive_legacy_annotation_videos(public, cache, videos)
                self.assertTrue(old.exists())
                videos[0]['full_decode_verified'] = True
                with self.assertRaisesRegex(ValueError, 'project run cache'):
                    archive_legacy_annotation_videos(public, root/'outside', videos)
                moved = archive_legacy_annotation_videos(public, cache, videos)
                self.assertEqual(len(moved), 1)
                self.assertEqual(Path(moved[0]['archived_path']).read_bytes(), b'previous')
                self.assertFalse(old.exists())
                self.assertEqual(archive_legacy_annotation_videos(public, cache, videos), [])
            self.assertEqual(original.read_bytes(), b'source')
            self.assertEqual((clean/'m01_undistorted.mp4').read_bytes(), b'preprocessed')
            self.assertEqual({p.name for p in public.glob('*.mp4')},
                {'ego02_2d.mp4', 'ego02_joint.mp4', 'ego02_mano.mp4', 'original.mp4'})

    def test_identity_cache_namespaces_and_preview_limits_do_not_reuse_sdk_runs(self):
        from ego_hand_pipeline.config import PipelineConfig
        root = Path('project')
        config = PipelineConfig(subject_id='test_subject')
        original = resolve_work_cache(root, config, 'ego01')
        self.assertEqual(original, root/'.cache/runs/test_subject/ego01')
        config.tracking.identity_mode = 'trajectory'
        trajectory = resolve_work_cache(root, config, 'ego01')
        self.assertEqual(trajectory, original/'identity_trajectory')
        self.assertEqual(resolve_work_cache(root, config, 'ego01', 180), trajectory/'preview_180')
        config.tracking.identity_mode = 'sdk'
        self.assertEqual(resolve_work_cache(root, config, 'ego01', 180), original/'preview_180')

    def test_recording_cache_rejects_a_different_input(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            identity = bind_recording(root/'cache', root/'source_a', 'ego01', 'test_subject')
            self.assertEqual(bind_recording(root/'cache', root/'source_a', 'ego01', 'test_subject'), identity)
            with self.assertRaisesRegex(ValueError, 'another input'):
                bind_recording(root/'cache', root/'source_b', 'ego01', 'test_subject')

    def test_publish_merges_pose_chunks_and_keeps_internal_indices_out_of_public(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result = root/'cache/result'; result.mkdir(parents=True)
            chunks = []
            for index, frames in enumerate((3, 2)):
                path = result/f'chunk{index}.npz'
                pose = np.full((frames, 2, 48), index, np.float32)
                if index == 0:
                    pose[0] = np.nan
                np.savez_compressed(path, theta=pose, frame_status=np.ones((frames, 2), np.uint8))
                chunks.append({'path': str(path), 'start': index*3, 'frames': frames})
            records = result/'poses.jsonl'; records.write_text('{}\n'*5, encoding='utf-8')
            assets = root/'right.json'; assets.write_text(json.dumps({'betas': [0]*10, 'scale': 1.}), encoding='utf-8')
            manifest = {'frames': 5, 'chunks': chunks, 'jsonl_path': str(records),
                'camera_ids': ['m02'], 'hand_sides': ['right', 'left'],
                'camera_manifests': {'m02': {'calibration': {'K': [[1,0,0],[0,1,0],[0,0,1]]},
                    'detector_image_space': 'raw', 'observation_image_space': 'rectified',
                    'point_transform': {'enabled': True}, 'all_sdk_candidates_preserved': True}},
                'hand_assets': {'right': {'calibration_path': str(assets)}},
                'compact_pose_storage': str(result/'compact')}
            (result/'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
            public = root/'outputs/test_subject/ego01'
            publish_pose_records(result, public, recording={'recording_id': 'ego01', 'input_path': 'source/1'},
                sources=[VideoSource('source/m02.mp4', 'm02')])
            folder = public/'位姿记录'
            self.assertEqual({p.name for p in folder.iterdir()}, {'poses.npz', 'poses.jsonl', 'metadata.json'})
            with np.load(folder/'poses.npz', allow_pickle=False) as arrays:
                self.assertEqual(arrays['theta'].shape, (5, 2, 48))
                self.assertTrue(np.isnan(arrays['theta'][0]).all())
                np.testing.assert_array_equal(arrays['theta'][3:], 1.)
            meta = json.loads((folder/'metadata.json').read_text(encoding='utf-8'))
            self.assertNotIn('chunks', meta)
            self.assertNotIn('compact_pose_storage', meta)
            self.assertEqual(meta['recording']['recording_id'], 'ego01')
            self.assertEqual(meta['fixed_hand_calibrations']['right']['scale'], 1.)
            self.assertEqual(meta['observation_provenance']['m02']['detector_image_space'], 'raw')
            self.assertEqual(meta['observation_provenance']['m02']['observation_image_space'], 'rectified')
            self.assertTrue(meta['observation_provenance']['m02']['point_transform']['enabled'])


if __name__ == '__main__':
    unittest.main()
