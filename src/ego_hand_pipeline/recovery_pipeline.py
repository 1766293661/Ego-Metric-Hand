"""Missing-only current-image recovery, with immutable baseline observations.

The only stored image buffers belong to the sequential SDK worker. This module
keeps compact numerical search tracks, streams native JSONL rows, and never
turns its trajectory/ROI hints into output landmark observations.
"""
from __future__ import annotations

from bisect import bisect_left
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
import copy
from dataclasses import asdict
import hashlib
import json
import logging
import os
from pathlib import Path
import subprocess
from threading import Lock
import time

import numpy as np

from .extraction import json_safe
from .run_layout import write_json
from .synchronization import observation_rows

LOG = logging.getLogger(__name__)
MCPS = np.asarray([5, 9, 13, 17])
SIDES = ('right', 'left')
_PROGRESS_LOCK = Lock()


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _observed(hand):
    return bool(hand.get('observed', False) and not hand.get('is_prediction', False))


def _synchronized(row):
    return row.get('multiview_identity', {}).get('applied', True) is not False


def search_tracks(metadata):
    """Only compact raw MCP samples and capture times, never image frames."""
    tracks = {side: {'indices': [], 'stamps': [], 'mcps': []} for side in SIDES}
    for row in observation_rows(metadata['frames_path']):
        if not _synchronized(row):
            continue
        for side in SIDES:
            hand = row['hands'][side]
            raw = np.asarray(hand.get('raw_keypoints', []), float)
            if not _observed(hand) or raw.shape != (21, 2) or not np.isfinite(raw[MCPS]).all():
                continue
            track = tracks[side]
            track['indices'].append(row['frame_index'])
            track['stamps'].append(row['timestamp_ns'])
            track['mcps'].append(raw[MCPS].copy())
    return tracks


def search_hint(track, native, stamp, resolution, settings):
    """Bracketed trajectory interpolation locates a search, not hand pixels."""
    stamps = track['stamps']
    if not stamps or native <= track['indices'][0] or native >= track['indices'][-1]:
        return None
    index = bisect_left(stamps, stamp)
    if index == 0 or index == len(stamps):
        return None
    before, after = index-1, index
    distance = min(stamp-stamps[before], stamps[after]-stamp)*1e-9
    if distance > settings.search_max_age_s:
        return None
    amount = (stamp-stamps[before])/(stamps[after]-stamps[before])
    mcps = (1-amount)*np.asarray(track['mcps'][before])+amount*np.asarray(track['mcps'][after])
    centre = np.median(mcps, axis=0)
    palm_span = max(float(np.max(np.linalg.norm(mcps[:, None]-mcps[None], axis=-1))), 12.)
    # A whole-hand search needs fingers and wrist outside the MCP quadrilateral.
    extent = max(64., settings.roi_padding*palm_span)
    low = np.maximum(0, np.floor(centre-extent/2)).astype(int)
    high = np.minimum(resolution, np.ceil(centre+extent/2)).astype(int)
    if np.any(high-low < 2):
        return None
    return {'roi_xyxy': [*low.tolist(), *high.tolist()], 'expected_raw_mcps': mcps.tolist(),
        'palm_span_px': palm_span, 'nearest_anchor_distance_s': distance,
        'roi_origin': {'method': 'bracketed_accepted_identity_search_only',
            'before_native': track['indices'][before], 'after_native': track['indices'][after],
            'observed_pixels_created': False, 'extrapolate': False}}


def make_recovery_request(metadata, settings):
    tracks = search_tracks(metadata)
    requests = []
    for row in observation_rows(metadata['frames_path']):
        if not _synchronized(row):
            continue
        missing, rois = [], []
        for side in SIDES:
            track = tracks[side]
            if (_observed(row['hands'][side]) or not track['indices']
                    or not track['indices'][0] < row['frame_index'] < track['indices'][-1]):
                continue
            missing.append(side)
            hint = search_hint(track, row['frame_index'], row['timestamp_ns'], metadata['resolution'], settings)
            if settings.roi_enabled and hint:
                rois.append({'side': side, 'roi_xyxy': hint['roi_xyxy'], 'roi_origin': hint['roi_origin']})
        if missing:
            requests.append({'frame_index': row['frame_index'], 'timestamp_ns': row['timestamp_ns'],
                             'missing_sides': missing, 'rois': rois})
    variants = [v for v in settings.variants if settings.roi_enabled or v['scope'] != 'roi']
    return {'camera_id': metadata['camera_id'], 'source_video': metadata['source_video'],
        'source_timestamps': metadata.get('source_timestamps'), 'resolution': metadata['resolution'],
        'requests': requests, 'settings': {'variants': variants, 'num_hands': 2,
            'max_calls_per_frame': settings.max_calls_per_frame,
            'minimum_palm_width_px': settings.minimum_palm_width_px,
            'minimum_bbox_span_px': settings.minimum_bbox_span_px}}, tracks


class _NearestRows:
    """Monotonic timestamp search retaining two lightweight native rows."""
    def __init__(self, iterator):
        self.iterator, self.before, self.after = iterator, None, next(iterator, None)

    def nearest(self, stamp, tolerance=2_000_000):
        while self.after is not None and self.after['timestamp_ns'] < stamp:
            self.before, self.after = self.after, next(self.iterator, None)
        rows = [r for r in (self.before, self.after) if r is not None
                and abs(r['timestamp_ns']-stamp) <= tolerance and _synchronized(r)]
        return min(rows, key=lambda r: (abs(r['timestamp_ns']-stamp), r['timestamp_ns'])) if rows else None


def _candidate_is_separate(raw, occupied, geometry, settings):
    for hand in occupied:
        if not _observed(hand):
            continue
        other = np.asarray(hand['raw_keypoints'], float)
        if other.shape != (21, 2):
            return False
        common = np.isfinite(raw[MCPS]).all(-1) & np.isfinite(other[MCPS]).all(-1)
        if common.sum() < 3 or np.median(np.linalg.norm(raw[MCPS][common]-other[MCPS][common], axis=1)) < settings.duplicate_distance_px:
            return False
        separated, _ = geometry._convex_area_separation(raw, other)
        if not separated:
            return False
    return True


def select_recovery_candidates(row, candidates, auxiliary, tracks, geometry, settings):
    """Choose a small, separate pool; the associator still decides identity."""
    cam, width, height = row['camera_id'], *row['resolution']
    missing = [side for side in SIDES if not _observed(row['hands'][side])]
    selected, used, rejected = [], set(), Counter()
    for side in missing:
        hint = search_hint(tracks[side], row['frame_index'], row['timestamp_ns'], [width, height], settings)
        choices = []
        for priority, candidate in enumerate(candidates):
            candidate_id = candidate.get('source_candidate_id')
            if not isinstance(candidate_id, str) or candidate_id in used:
                rejected['missing_or_reused_source_id'] += 1; continue
            raw = np.asarray(candidate.get('raw_keypoints', []), float)
            normalized = np.asarray(candidate.get('normalized_landmarks', []), float)
            if (raw.shape != (21, 2) or normalized.shape != (21, 3) or not np.isfinite(raw).all()
                    or not np.allclose(raw, normalized[:, :2]*[width, height], atol=2e-4, rtol=0)):
                rejected['invalid_or_wrong_coordinate_domain'] += 1; continue
            if (not candidate.get('candidate_quality', {}).get('geometry_eligible', True)
                    or np.linalg.norm(raw[5]-raw[17]) < settings.minimum_palm_width_px
                    or np.ptp(raw, axis=0).min() < settings.minimum_bbox_span_px):
                rejected['collapsed_or_small_candidate'] += 1; continue
            if not _candidate_is_separate(raw, list(row['hands'].values()), geometry, settings):
                rejected['occupied_baseline_hand_region'] += 1; continue
            duplicate = False
            # Unassigned VIDEO candidates may be exactly the failed side-label
            # case we are trying to repair. They remain in the immutable raw
            # pool; only already selected retry duplicates are suppressed here.
            # Accepted baseline hands were separately protected above.
            for original in selected:
                previous = np.asarray(original['normalized_landmarks'], float)[:, :2]*[width, height]
                if np.median(np.linalg.norm(raw[MCPS]-previous[MCPS], axis=1)) < settings.duplicate_distance_px:
                    duplicate = True; break
            if duplicate:
                rejected['selected_recovery_candidate_duplicate'] += 1; continue
            item = geometry._candidate(cam, row, candidate, len(row.get('sdk_candidates', []))+len(selected))
            if item is None:
                rejected['invalid_rectified_candidate'] += 1; continue
            supports, has_other_observation = [], False
            for other_cam, partner in auxiliary.items():
                if partner is None or not _observed(partner['hands'][side]):
                    continue
                has_other_observation = True
                hand = partner['hands'][side]
                source_id = hand.get('source_candidate_id')
                pool = list(partner.get('sdk_candidates', []))+list(partner.get('recovery_candidates', []))
                for index, original in enumerate(pool):
                    if original.get('source_candidate_id') != source_id:
                        continue
                    other = geometry._candidate(other_cam, partner, original, index)
                    groups = geometry._groups([item, other]) if other is not None else []
                    if groups:
                        supports.append({'camera_id': other_cam, 'source_candidate_id': source_id,
                                         'epipolar_error_px': groups[0]['epipolar_error']})
            if has_other_observation and not supports:
                rejected['inconsistent_with_current_same_side_geometry'] += 1; continue
            score = candidate.get('handedness_score')
            label = str(candidate.get('handedness_label', '')).lower()
            if not supports and label in SIDES and label != side and score is not None and score >= geometry.reliable_score:
                rejected['reliable_opposing_sdk_side_without_current_geometry'] += 1; continue
            distance = 0.
            if hint:
                # Crops may confidently put21 points on one thumb. Absolute
                # extent alone does not distinguish this from a small hand.
                current_span = float(np.max(np.linalg.norm(raw[MCPS, None]-raw[None, MCPS], axis=-1)))
                ratio = current_span/hint['palm_span_px']
                if not .5 <= ratio <= 2.0:
                    rejected['implausible_palm_scale_vs_reliable_identity'] += 1; continue
                distance = float(np.median(np.linalg.norm(raw[MCPS]-np.asarray(hint['expected_raw_mcps']), axis=1)))
                if distance > max(32., 3*hint['palm_span_px']):
                    rejected['outside_identity_search_region'] += 1; continue
            elif not supports:
                rejected['no_bracketed_identity_search_or_current_geometry'] += 1; continue
            weak = score is None or score < geometry.reliable_score
            choices.append(((not bool(supports), weak, priority, distance), candidate,
                {'search_side_hint_only': side, 'search_distance_px': distance,
                 'palm_scale_ratio_to_search_anchor': ratio if hint else None,
                 'current_same_side_geometry': supports, 'identity_assigned_by_selector': False}))
        for _, candidate, detail in sorted(choices, key=lambda value: value[0])[:settings.maximum_candidates_per_missing_hand]:
            candidate = copy.deepcopy(candidate)
            candidate['observation_source'] = 'mediapipe_image_augmentation_current_frame'
            candidate['recovery_selection'] = detail
            selected.append(candidate); used.add(candidate['source_candidate_id'])
    return selected, dict(rejected)


def _validate_complete(index, proof_path, expected):
    if not index.exists():
        return None
    if not proof_path.exists() or _read(proof_path) != expected:
        raise ValueError('Recovery input or implementation changed; select a new run tag')
    completed = _read(index)
    if any(not m.get('complete') or _sha(m['frames_path']) != m['frames_sha256'] for m in completed):
        raise ValueError('Recovered observation stream changed after completion')
    return completed


def _run_worker(request, output, config, *, progress):
    worker_manifest = output/'manifest.json'
    if worker_manifest.exists():
        manifest = _read(worker_manifest)
        worker_hashes = {name: _sha(Path(__file__).with_name(name))
            for name in ('detection_recovery.py', 'roi_detection.py')}
        if (not manifest.get('complete') or manifest.get('requests_sha256') != _sha(request)
                or manifest.get('model_sha256') != _sha(config.mediapipe.model_path)
                or _sha(manifest['results_path']) != manifest['results_sha256']
                or manifest.get('worker_source_hashes') != worker_hashes):
            raise ValueError('Completed recovery worker input/model/output changed')
        return manifest
    project = Path(__file__).resolve().parents[2]
    command = [config.mediapipe_python or os.sys.executable, '-m', 'ego_hand_pipeline.detection_recovery',
               '--requests', str(request), '--output', str(output), '--model', config.mediapipe.model_path]
    if not progress:
        command.append('--no-progress')
    environment = os.environ.copy()
    environment['PYTHONPATH'] = str(project/'src')+os.pathsep+environment.get('PYTHONPATH', '')
    log_dir = output.parent/'logs'; log_dir.mkdir(parents=True, exist_ok=True)
    with (log_dir/(output.name+'.log')).open('w', encoding='utf-8') as log:
        process = subprocess.Popen(command, cwd=project, env=environment, stdout=log, stderr=log,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        try:
            while process.poll() is None:
                try:
                    snapshot = _read(output/'progress.json')
                    from .run_status import write_pipeline_status
                    # Camera supervisors share this PID, and therefore the
                    # status writer's temporary filename. Serialize only the
                    # tiny status update; decoding/inference stay independent.
                    with _PROGRESS_LOCK:
                        write_pipeline_status(output.parents[2], stage='recover',
                            label=f'{output.name} missing-hand IMAGE recovery',
                            completed=snapshot['frames_processed'], total=snapshot['total_frames'],
                            duration_s=snapshot.get('elapsed_s'),
                            details={'camera_id': output.name, 'current_candidates': snapshot.get('candidate_count'),
                                     'inference_calls': snapshot.get('inference_calls'), 'worker_pid': process.pid})
                except (OSError, ValueError, KeyError, TypeError):
                    pass  # A progress snapshot is never a numerical input.
                time.sleep(.5)
            if process.returncode:
                raise subprocess.CalledProcessError(process.returncode, command)
        except BaseException:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=30)
            raise
    return _read(worker_manifest)


def _run_camera_workers(requests, output_dir, config, *, progress):
    """Supervise independent processes; retain no decoded image in this pool.

    Await workers in deterministic camera order. The executor waits for every
    running supervisor on failure, so successful or failed calls cannot leave
    detached camera subprocesses writing after the parent reports an error.
    Each supervisor closes its own subprocess before it returns or raises.
    """
    workers = min(config.recovery.workers, len(requests))
    if workers <= 1:
        return {cam: _run_worker(request, output_dir/cam, config, progress=progress)
                for cam, request in requests.items()}
    LOG.info('IMAGE recovery: %s independent camera processes', workers)
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix='image-recovery') as pool:
        futures = {cam: pool.submit(_run_worker, request, output_dir/cam, config, progress=progress)
                   for cam, request in requests.items()}
        return {cam: future.result() for cam, future in futures.items()}


def recover_missing_observations(raw_manifests, baseline_manifests, config, output_dir, *, progress=True):
    """Publish current recovered pixels, freezing every baseline hand exactly."""
    from .cross_view_identity import CrossViewHandAssociator
    from .multiview_association import associate_observations
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    proof = {'schema': 'ego-missing-hand-recovery-input/v1', 'settings': asdict(config.recovery),
        'tracking': asdict(config.tracking), 'model_sha256': _sha(config.mediapipe.model_path),
        'baseline': {m['camera_id']: {'path': m['frames_path'], 'sha256': _sha(m['frames_path'])}
                     for m in baseline_manifests},
        'raw': {m['camera_id']: _sha(m['frames_path']) for m in raw_manifests},
        'camera_geometry': {m['camera_id']: {key: m.get(key) for key in
            ('calibration', 'original_calibration', 'resolution', 'source_video', 'source_timestamps',
             'detector_image_space', 'observation_image_space', 'input_signature')} for m in baseline_manifests},
        'implementation': {name: _sha(Path(__file__).with_name(name)) for name in
            ('recovery_pipeline.py', 'detection_recovery.py', 'roi_detection.py', 'point_rectification.py',
             'cross_view_identity.py', 'multiview_association.py')}}
    index, proof_path = output/'camera_manifests.json', output/'recovery_input.json'
    existing = _validate_complete(index, proof_path, proof)
    if existing is not None:
        return existing
    if proof_path.exists() and _read(proof_path) != proof:
        raise ValueError('Incomplete recovery belongs to different input; select a new run tag')
    write_json(proof_path, proof)
    by_camera = {m['camera_id']: m for m in baseline_manifests}
    geometry = CrossViewHandAssociator(baseline_manifests, config.tracking)
    selected_manifests, selection_counts = [], Counter()
    requests, tracks_by_camera = {}, {}
    for cam, metadata in by_camera.items():
        request, tracks = make_recovery_request(metadata, config.recovery)
        request_path = output/'requests'/f'{cam}.json'
        if request_path.exists() and _read(request_path) != request:
            raise ValueError('Recovery requests changed after publication')
        write_json(request_path, request)
        LOG.info('%s: bounded IMAGE retries requested for %s native frames', cam, len(request['requests']))
        requests[cam], tracks_by_camera[cam] = request_path, tracks
    recovered_by_camera = _run_camera_workers(requests, output/'workers', config, progress=progress)
    for cam, metadata in by_camera.items():
        recovered, tracks = recovered_by_camera[cam], tracks_by_camera[cam]
        path = output/'selected_candidates'/cam/'frames.jsonl'
        path.parent.mkdir(parents=True, exist_ok=True)
        with ExitStack() as stack:
            candidates = stack.enter_context(closing(observation_rows(recovered['results_path'])))
            cursor = _NearestRows(candidates)
            auxiliary = {other: _NearestRows(stack.enter_context(closing(observation_rows(m['frames_path']))))
                         for other, m in by_camera.items() if other != cam}
            stream = stack.enter_context(path.open('w', encoding='utf-8'))
            for row in observation_rows(metadata['frames_path']):
                record = copy.deepcopy(row)
                retry = cursor.nearest(row['timestamp_ns'], tolerance=0)
                pool = []
                if retry is not None:
                    if retry['frame_index'] != row['frame_index']:
                        raise ValueError('Recovery exposure disagrees with original native frame')
                    pool = retry.get('recovery_candidates', [])
                partners = {other: c.nearest(row['timestamp_ns']) for other, c in auxiliary.items()}
                selected, rejected = select_recovery_candidates(row, pool, partners, tracks, geometry, config.recovery)
                record['recovery_candidates'] = selected
                record['recovery_selection'] = {'current_candidates': len(pool), 'selected_candidates': len(selected),
                    'rejections': rejected, 'baseline_hands_frozen_later': True}
                selection_counts['generated_candidates'] += len(pool)
                selection_counts['selected_candidates'] += len(selected)
                selection_counts.update(rejected)
                stream.write(json.dumps(json_safe(record), separators=(',', ':'), allow_nan=False)+'\n')
        meta = copy.deepcopy(metadata)
        meta.update(frames_path=str(path.resolve()), frames_sha256=_sha(path),
                    recovery_worker_manifest=str((output/'workers'/cam/'manifest.json').resolve()))
        selected_manifests.append(meta)
    write_json(output/'selected_candidates/camera_manifests.json', selected_manifests)
    proposed = associate_observations(selected_manifests, config.tracking, output/'proposed_association')
    completed, additions = [], Counter()
    for proposal in proposed:
        cam = proposal['camera_id']; baseline = by_camera[cam]
        baseline_tracks = search_tracks(baseline)
        path = output/'observations'/cam/'frames.jsonl'
        path.parent.mkdir(parents=True, exist_ok=True)
        observed = Counter(); rows = 0
        with closing(observation_rows(proposal['frames_path'])) as proposed_rows, \
                closing(observation_rows(baseline['frames_path'])) as original_rows, \
                path.open('w', encoding='utf-8') as stream:
            for original in original_rows:
                current = next(proposed_rows, None)
                if current is None or any(current[key] != original[key] for key in ('frame_index', 'timestamp_ns')):
                    raise ValueError('Recovery changed native observation timeline')
                record = copy.deepcopy(current)
                occupied = [hand for hand in original['hands'].values() if _observed(hand)]
                used = {h.get('source_candidate_id') for h in occupied}
                for side in SIDES:
                    base, new = original['hands'][side], current['hands'][side]
                    if _observed(base):
                        record['hands'][side] = copy.deepcopy(base)
                    elif _observed(new):
                        raw = np.asarray(new['raw_keypoints'], float)
                        bounds = baseline_tracks[side]['indices']
                        within = bool(bounds and bounds[0] < original['frame_index'] < bounds[-1])
                        if (not within or not _synchronized(original) or new.get('source_candidate_id') in used
                                or not _candidate_is_separate(raw, occupied, geometry, config.recovery)):
                            record['hands'][side] = copy.deepcopy(base)
                            additions['occupied_hand_or_unsynchronized_rejected'] += 1
                        else:
                            occupied.append(new); used.add(new.get('source_candidate_id'))
                            additions[f'{cam}:{side}'] += 1
                            additions['source:'+new.get('observation_source', 'mediapipe_video')] += 1
                            additions['identity:'+str(new.get('identity_source'))] += 1
                    else:
                        record['hands'][side] = copy.deepcopy(base)
                    observed[side] += int(_observed(record['hands'][side]))
                record['recovery_freeze_policy'] = {'baseline_observed_hands_unchanged': True,
                    'only_missing_slots_may_be_added': True, 'predicted_pixels_used': False}
                if record.get('sdk_candidates') != original.get('sdk_candidates'):
                    raise ValueError('Recovery modified original VIDEO SDK candidates')
                stream.write(json.dumps(json_safe(record), separators=(',', ':'), allow_nan=False)+'\n')
                rows += 1
            if next(proposed_rows, None) is not None or rows != baseline['frame_count']:
                raise ValueError('Recovery changed native frame count')
        meta = copy.deepcopy(baseline)
        meta.update(frames_path=str(path.resolve()), frames_sha256=_sha(path),
            hand_observed_frame_counts={s: observed[s] for s in SIDES},
            detection_recovery={'enabled': True, 'input_proof': str(proof_path.resolve()),
                'baseline_frames_path': baseline['frames_path'], 'baseline_frames_sha256': _sha(baseline['frames_path']),
                'worker_manifest': str((output/'workers'/cam/'manifest.json').resolve()),
                'baseline_observed_hands_frozen': True, 'new_observations_are_current_pixels': True})
        write_json(path.parent/'manifest.json', meta)
        completed.append(meta)
    write_json(output/'recovery_report.json', {'selection': dict(selection_counts), 'additions': dict(additions),
        'original_video_candidates_unchanged': True, 'original_observed_hand_slots_unchanged': True,
        'interpolation_used_as_observations': False, 'ground_truth_accuracy_verified': False})
    if (_sha(config.mediapipe.model_path) != proof['model_sha256']
            or any(_sha(m['frames_path']) != proof['baseline'][m['camera_id']]['sha256'] for m in baseline_manifests)
            or any(_sha(m['frames_path']) != proof['raw'][m['camera_id']] for m in raw_manifests)):
        raise ValueError('Recovery source observations or model changed while processing')
    write_json(index, completed)
    return completed
