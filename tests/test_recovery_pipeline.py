"""Recovery may add current evidence but never rewrite existing hand identity."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from test_cross_view_identity import packet, setup_cameras
from ego_hand_pipeline.config import config_from_dict, RecoveryConfig, TrackingConfig
from ego_hand_pipeline.cross_view_identity import CrossViewHandAssociator
from ego_hand_pipeline.extraction import json_safe
from ego_hand_pipeline.multiview_association import associate_observations
from ego_hand_pipeline.recovery_pipeline import (make_recovery_request, recover_missing_observations,
    search_tracks, select_recovery_candidates, search_hint, _run_camera_workers)
from ego_hand_pipeline.synchronization import observation_rows
from ego_hand_pipeline.tracking import missing_hand


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_rows(path, rows):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(json_safe(r), allow_nan=False)+'\n' for r in rows), encoding='utf-8')


def candidate_for(metadata, native=1, side='left'):
    original = next(c for c in packet(metadata, native)['frames']['m02']['sdk_candidates']
                    if c['source_candidate_id'].endswith(':'+side))
    value = copy.deepcopy(original)
    xy = np.asarray(value['normalized_landmarks'])[:, :2]*[640, 480]
    value.update(raw_keypoints=xy.tolist(), normalized_landmarks=np.c_[xy/[640, 480], np.full(21, np.nan)].tolist(),
        source_candidate_id=f'image-recovery:m02:{native}:test:{side}', point_valid_mask=[True]*21,
        observation_source='mediapipe_image_augmentation_current_frame',
        candidate_quality={'geometry_eligible': True},
        augmented_sdk_candidate=copy.deepcopy(original),
        variant={'name': 'mirror', 'mirror': True, 'rotation_degrees': 0, 'scope': 'full', 'threshold': .3},
        augmentation_transform={'xy_restored_to_original_raw_image': True})
    return json_safe(value)


class RecoveryPipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.metadata = setup_cameras(raw=True)
        self.packets = [packet(self.metadata, i) for i in range(5)]
        # Real missing current candidates, not a missing drawing flag.
        self.packets[2]['frames']['m02']['sdk_candidates'] = self.packets[2]['frames']['m02']['sdk_candidates'][:1]
        self.manifests = []
        for cam, meta in self.metadata.items():
            path = self.root/'raw'/cam/'frames.jsonl'
            write_rows(path, [p['frames'][cam] for p in self.packets])
            self.manifests.append({**meta, 'frames_path': str(path), 'frame_count': 5,
                'resolution': [640, 480], 'source_video': str(self.root/(cam+'.mp4')),
                'source_timestamps': None, 'complete': True})
        self.tracking = TrackingConfig(multiview_identity=True, multiview_single_view_continuation=True,
            identity_reference_view_fallback=True, identity_reacquisition=True)
        self.baseline = associate_observations(self.manifests, self.tracking, self.root/'baseline')
        self.by_camera = {m['camera_id']: m for m in self.baseline}
        self.settings = RecoveryConfig(enabled=True)

    def test_configuration_default_off_and_invalid_activation_rejected(self):
        self.assertFalse(config_from_dict({}).recovery.enabled)
        self.assertEqual(config_from_dict({}).recovery.workers, 1)
        for workers in (True, 0, 4, 1.5):
            with self.subTest(workers=workers), self.assertRaisesRegex(ValueError, 'recovery.workers'):
                RecoveryConfig(workers=workers).validate()
        RecoveryConfig(workers=3).validate()
        with self.assertRaisesRegex(ValueError, 'Recovery requires'):
            config_from_dict({'recovery': {'enabled': True}})
        with self.assertRaisesRegex(ValueError, 'right angles'):
            RecoveryConfig(variants=[{'name': 'bad', 'mirror': False, 'scope': 'full',
                                     'threshold': .3, 'rotation_degrees': 20}]).validate()

    def test_requests_only_missing_exposures_and_no_boundary_extrapolation(self):
        request, tracks = make_recovery_request(self.by_camera['m02'], self.settings)
        self.assertEqual([r['frame_index'] for r in request['requests']], [2])
        self.assertEqual(request['requests'][0]['missing_sides'], ['left'])
        self.assertEqual(request['requests'][0]['rois'][0]['side'], 'left')
        self.assertIsNone(search_hint(tracks['left'], 0, self.packets[0]['timestamp_ns'], [640, 480], self.settings))
        self.assertIsNone(search_hint(tracks['left'], 4, self.packets[4]['timestamp_ns'], [640, 480], self.settings))
        self.assertFalse(request['requests'][0]['rois'][0]['roi_origin']['observed_pixels_created'])

    def test_separate_current_hand_is_selected_and_borrowing_other_hand_is_rejected(self):
        rows = list(observation_rows(self.by_camera['m02']['frames_path']))
        tracks = search_tracks(self.by_camera['m02'])
        geometry = CrossViewHandAssociator(self.baseline, self.tracking)
        candidate = candidate_for(self.metadata, native=2)
        selected, _ = select_recovery_candidates(rows[2], [candidate], {}, tracks, geometry, self.settings)
        self.assertEqual(len(selected), 1)
        wrong = candidate_for(self.metadata, native=2, side='right')
        selected, reasons = select_recovery_candidates(rows[2], [wrong], {}, tracks, geometry, self.settings)
        self.assertEqual(selected, [])
        self.assertGreater(reasons.get('occupied_baseline_hand_region', 0), 0)

    def test_tiny_high_score_thumb_cluster_fails_relative_palm_gate(self):
        row = list(observation_rows(self.by_camera['m02']['frames_path']))[2]
        tracks = search_tracks(self.by_camera['m02'])
        geometry = CrossViewHandAssociator(self.baseline, self.tracking)
        candidate = candidate_for(self.metadata, native=2)
        raw = np.asarray(candidate['raw_keypoints'])
        # A high-score cluster can pass loose absolute thresholds; relative
        # palm extent must still reject it against this identity's real hand.
        centre = np.median(raw, axis=0); raw = centre+(raw-centre)*.4
        candidate.update(raw_keypoints=raw.tolist(),
            normalized_landmarks=np.c_[raw/[640, 480], np.zeros(21)].tolist(), handedness_score=.999)
        loose = copy.deepcopy(self.settings); loose.minimum_palm_width_px=1; loose.minimum_bbox_span_px=1
        selected, reasons = select_recovery_candidates(row, [candidate], {}, tracks, geometry, loose)
        self.assertEqual(selected, [])
        self.assertEqual(reasons['implausible_palm_scale_vs_reliable_identity'], 1)

    def test_unassigned_wrong_side_original_does_not_hide_fresh_recovery_candidate(self):
        row = copy.deepcopy(list(observation_rows(self.by_camera['m02']['frames_path']))[2])
        candidate = candidate_for(self.metadata, native=2)
        original = copy.deepcopy(candidate)
        original.update(source_candidate_id='unassigned-wrong-side', handedness_label='Right', handedness_score=.7)
        row['sdk_candidates'].append(original)
        selected, _ = select_recovery_candidates(row, [candidate], {}, search_tracks(self.by_camera['m02']),
            CrossViewHandAssociator(self.baseline, self.tracking), self.settings)
        self.assertEqual(len(selected), 1)

    def test_strong_opposing_side_without_current_geometry_cannot_borrow_missing_slot(self):
        row = list(observation_rows(self.by_camera['m02']['frames_path']))[2]
        candidate = candidate_for(self.metadata, native=2)
        candidate.update(handedness_label='Right', handedness_score=.99)
        selected, reasons = select_recovery_candidates(row, [candidate], {}, search_tracks(self.by_camera['m02']),
            CrossViewHandAssociator(self.baseline, self.tracking), self.settings)
        self.assertEqual(selected, [])
        self.assertEqual(reasons['reliable_opposing_sdk_side_without_current_geometry'], 1)

    def test_roi_mask_cannot_reenable_out_of_crop_points_and_source_is_image(self):
        geometry = CrossViewHandAssociator(self.baseline, self.tracking)
        row = self.packets[2]['frames']['m02']
        candidate = candidate_for(self.metadata, native=2)
        candidate['point_valid_mask'][8] = False  # Still inside the full image.
        item = geometry._candidate('m02', row, candidate, 2)
        self.assertFalse(item['valid'][8])
        output = {'frames': {'m02': copy.deepcopy(row)}}
        geometry._emit_candidate(output, 'left', item, 'test_geometry')
        self.assertEqual(output['frames']['m02']['hands']['left']['observation_source'],
                         'mediapipe_image_augmentation_current_frame')
        self.assertEqual(output['frames']['m02']['hands']['left']['recovery_candidate_provenance']['variant'], candidate['variant'])
        self.assertTrue(np.isnan(output['frames']['m02']['hands']['left']['keypoints'][8]).all())
        candidate.pop('point_valid_mask')
        with self.assertRaisesRegex(ValueError, 'availability flags'):
            geometry._candidate('m02', row, candidate, 2)

    def test_pipeline_adds_true_current_candidate_preserves_baseline_and_reuses_proof(self):
        model = self.root/'hand.task'; model.write_bytes(b'model-bytes')
        config = config_from_dict({'hands': 'both', 'camera_ids': ['m01', 'm02', 'm03'],
            'tracking': {'multiview_identity': True, 'multiview_single_view_continuation': True,
                         'identity_reference_view_fallback': True, 'identity_reacquisition': True},
            'mediapipe': {'model_path': str(model)}, 'recovery': {'enabled': True}})
        def fake_worker(request_path, output, cfg, *, progress):
            request = read(request_path); rows=[]
            for r in request['requests']:
                rows.append({'frame_index': r['frame_index'], 'timestamp_ns': r['timestamp_ns'],
                    'recovery_candidates': [candidate_for(self.metadata, native=r['frame_index'])]})
            result = output/'results.jsonl'; write_rows(result, rows)
            return {'results_path': str(result)}
        protected = {m['camera_id']: Path(m['frames_path']).read_bytes() for m in self.baseline}
        with patch('ego_hand_pipeline.recovery_pipeline._run_worker', side_effect=fake_worker):
            result = recover_missing_observations(self.manifests, self.baseline, config, self.root/'recover', progress=False)
        baseline_rows = list(observation_rows(self.by_camera['m02']['frames_path']))
        updated = next(m for m in result if m['camera_id']=='m02')
        rows = list(observation_rows(updated['frames_path']))
        self.assertTrue(rows[2]['hands']['left']['observed'])
        self.assertEqual(rows[2]['hands']['left']['source_candidate_id'], candidate_for(self.metadata, native=2)['source_candidate_id'])
        for old, new in zip(baseline_rows, rows):
            self.assertEqual(old['sdk_candidates'], new['sdk_candidates'])
            for side in ('left', 'right'):
                if old['hands'][side]['observed']:
                    self.assertEqual(old['hands'][side], new['hands'][side])
        for m in self.baseline:
            self.assertEqual(protected[m['camera_id']], Path(m['frames_path']).read_bytes())
        with patch('ego_hand_pipeline.recovery_pipeline._run_worker', side_effect=AssertionError('must reuse')):
            self.assertEqual(result, recover_missing_observations(self.manifests, self.baseline, config, self.root/'recover'))
        model.write_bytes(b'changed-model')
        with self.assertRaisesRegex(ValueError, 'input or implementation changed'):
            recover_missing_observations(self.manifests, self.baseline, config, self.root/'recover')

    def test_parallel_camera_workers_overlap_and_match_serial_observations(self):
        model = self.root/'hand.task'; model.write_bytes(b'model-bytes')
        config = config_from_dict({'hands': 'both', 'camera_ids': ['m01', 'm02', 'm03'],
            'tracking': {'multiview_identity': True, 'multiview_single_view_continuation': True,
                         'identity_reference_view_fallback': True, 'identity_reacquisition': True},
            'mediapipe': {'model_path': str(model)}, 'recovery': {'enabled': True}})
        lock, barrier = threading.Lock(), None
        active, maximum_active = 0, 0
        def fake_worker(request_path, output, cfg, *, progress):
            nonlocal active, maximum_active
            with lock:
                active += 1
                maximum_active = max(active, maximum_active)
            try:
                if barrier is not None:
                    barrier.wait(timeout=5)
                request = read(request_path)
                rows = [{'frame_index': r['frame_index'], 'timestamp_ns': r['timestamp_ns'],
                    'recovery_candidates': [candidate_for(self.metadata, native=r['frame_index'])]
                    if request['camera_id'] == 'm02' else []} for r in request['requests']]
                path = output/'results.jsonl'; write_rows(path, rows)
                return {'results_path': str(path)}
            finally:
                with lock:
                    active -= 1
        with patch('ego_hand_pipeline.recovery_pipeline._run_worker', side_effect=fake_worker):
            serial = recover_missing_observations(self.manifests, self.baseline, config,
                                                 self.root/'serial', progress=False)
            self.assertEqual(maximum_active, 1)
            config.recovery.workers = 3
            maximum_active, barrier = 0, threading.Barrier(3)
            parallel = recover_missing_observations(self.manifests, self.baseline, config,
                                                   self.root/'parallel', progress=False)
        self.assertEqual(maximum_active, 3)
        self.assertEqual(active, 0)
        baseline = {m['camera_id']: list(observation_rows(m['frames_path'])) for m in self.baseline}
        for a, b in zip(serial, parallel):
            self.assertEqual(a['camera_id'], b['camera_id'])
            rows = list(observation_rows(b['frames_path']))
            self.assertEqual(list(observation_rows(a['frames_path'])), rows)
            for original, new in zip(baseline[b['camera_id']], rows):
                self.assertEqual(original['sdk_candidates'], new['sdk_candidates'])
                for side in ('left', 'right'):
                    if original['hands'][side]['observed']:
                        self.assertEqual(original['hands'][side], new['hands'][side])
        # A different scheduling configuration is explicit cache identity,
        # rather than silently reusing an output claiming another setting.
        config.recovery.workers = 1
        with self.assertRaisesRegex(ValueError, 'input or implementation changed'):
            recover_missing_observations(self.manifests, self.baseline, config, self.root/'parallel')

    def test_parallel_failure_waits_for_other_supervisors_to_finish(self):
        barrier, failed, finished = threading.Barrier(3), threading.Event(), []
        lock = threading.Lock()
        def fake_worker(request, output, config, *, progress):
            barrier.wait(timeout=5)
            if request == 'm01':
                failed.set()
                raise RuntimeError('camera worker failed')
            self.assertTrue(failed.wait(timeout=5))
            time.sleep(.03)
            with lock:
                finished.append(request)
            return {'complete': True}
        config = SimpleNamespace(recovery=RecoveryConfig(workers=3))
        with patch('ego_hand_pipeline.recovery_pipeline._run_worker', side_effect=fake_worker):
            with self.assertRaisesRegex(RuntimeError, 'camera worker failed'):
                _run_camera_workers({cam: cam for cam in ('m01', 'm02', 'm03')},
                                    self.root/'workers', config, progress=False)
        self.assertCountEqual(finished, ['m02', 'm03'])


if __name__ == '__main__':
    unittest.main()
