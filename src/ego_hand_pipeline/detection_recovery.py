"""Bounded current-image MediaPipe retries, separate from VIDEO observations.

Only requested native exposures are inferred. Crop/rotation/reflection are
inference inputs, not camera transforms; every measured xy is restored before
it can enter calibrated association. This worker never assigns hand identity,
fills pixels, modifies the source candidate stream, or extrapolates a pose.
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import os
from pathlib import Path
import time

import numpy as np

from .roi_detection import (MediaPipeImageDetector, normalize_roi, _resolution,
                            _safe, _sha, _write_json)


LOG = logging.getLogger(__name__)
DEFAULT_VARIANTS = [
    {'name': 'mirror0_t03', 'rotation_degrees': 0, 'mirror': True, 'threshold': .3, 'scope': 'full'},
    {'name': 'mirror0_t01', 'rotation_degrees': 0, 'mirror': True, 'threshold': .1, 'scope': 'full'},
    {'name': 'normal0_t01', 'rotation_degrees': 0, 'mirror': False, 'threshold': .1, 'scope': 'full'},
    {'name': 'normal180_t01', 'rotation_degrees': 180, 'mirror': False, 'threshold': .1, 'scope': 'full'},
    {'name': 'mirror180_t01', 'rotation_degrees': 180, 'mirror': True, 'threshold': .1, 'scope': 'full'},
    {'name': 'normal90_t01', 'rotation_degrees': 90, 'mirror': False, 'threshold': .1, 'scope': 'full'},
    {'name': 'roi0_t03', 'rotation_degrees': 0, 'mirror': False, 'threshold': .3, 'scope': 'roi'},
]


def recovery_settings(value=None):
    """Validate bounded, explicit retries; scores remain classification only."""
    value = dict(value or {})
    allowed = {'variants', 'num_hands', 'max_calls_per_frame',
               'minimum_palm_width_px', 'minimum_bbox_span_px'}
    if set(value)-allowed:
        raise ValueError(f'Unknown recovery settings: {sorted(set(value)-allowed)}')
    settings = {'variants': copy.deepcopy(DEFAULT_VARIANTS), 'num_hands': 2,
                'max_calls_per_frame': 8, 'minimum_palm_width_px': 12.,
                'minimum_bbox_span_px': 20., **value}
    if (isinstance(settings['num_hands'], bool) or not isinstance(settings['num_hands'], int)
            or settings['num_hands'] not in (1, 2)):
        raise ValueError('Recovery num_hands must be1 or2')
    limit = settings['max_calls_per_frame']
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 16:
        raise ValueError('max_calls_per_frame must be an integer in[1,16]')
    for key in ('minimum_palm_width_px', 'minimum_bbox_span_px'):
        number = settings[key]
        if isinstance(number, bool) or not isinstance(number, (int, float)) or not math.isfinite(number) or number <= 0:
            raise ValueError(f'{key} must be finite and positive')
    variants, seen = settings['variants'], set()
    if not isinstance(variants, list) or not 1 <= len(variants) <= 8:
        raise ValueError('Recovery variants must contain1..8 bounded retries')
    normalized = []
    for index, variant in enumerate(variants):
        if not isinstance(variant, dict) or set(variant)-{'name', 'rotation_degrees', 'mirror', 'threshold', 'scope'}:
            raise ValueError('Each recovery variant has name/rotation_degrees/mirror/threshold/scope only')
        v = {'name': f'variant{index}', 'rotation_degrees': 0, 'mirror': False,
             'threshold': .3, 'scope': 'full', **variant}
        if not isinstance(v['name'], str) or not v['name'] or v['name'] in seen:
            raise ValueError('Recovery variant names must be nonempty and unique')
        seen.add(v['name'])
        angle = v['rotation_degrees']
        if isinstance(angle, bool) or not isinstance(angle, int) or angle not in (0, 90, 180, 270):
            raise ValueError('rotation_degrees must be0/90/180/270 clockwise')
        if not isinstance(v['mirror'], bool) or v['scope'] not in ('full', 'roi'):
            raise ValueError('mirror must be boolean; scope must be full or roi')
        threshold = v['threshold']
        if (isinstance(threshold, bool) or not isinstance(threshold, (int, float))
                or not math.isfinite(threshold) or not 0 <= threshold <= 1):
            raise ValueError('Recovery threshold must be finite in[0,1]')
        normalized.append(v)
    if sum(v['scope'] == 'full' for v in normalized) > limit:
        raise ValueError('max_calls_per_frame cannot truncate configured full-image retries')
    settings['variants'] = normalized
    return settings


def augment_image(image_bgr, *, rotation_degrees=0, mirror=False):
    """Reflect horizontally first, then rotate clockwise about pixel centres."""
    if rotation_degrees not in (0, 90, 180, 270) or not isinstance(mirror, bool):
        raise ValueError('Unsupported discrete image augmentation')
    image = image_bgr[:, ::-1] if mirror else image_bgr
    return np.ascontiguousarray(np.rot90(image, -(rotation_degrees//90)))


def restore_augmented_xy(augmented_xy, roi_xyxy, *, rotation_degrees=0, mirror=False):
    """Invert discrete array operations exactly; do not clip floating pixels."""
    x0, y0, x1, y1 = roi_xyxy
    width, height = x1-x0, y1-y0
    points = np.asarray(augmented_xy, float)
    if points.ndim != 2 or points.shape[-1] != 2 or width < 2 or height < 2:
        raise ValueError('Expected Nx2 augmented pixels and an actual nonempty crop')
    u, v = points.T
    if rotation_degrees == 0:
        x, y = u, v
    elif rotation_degrees == 90:
        x, y = v, height-1-u
    elif rotation_degrees == 180:
        x, y = width-1-u, height-1-v
    elif rotation_degrees == 270:
        x, y = width-1-v, u
    else:
        raise ValueError('rotation_degrees must be0/90/180/270 clockwise')
    if not isinstance(mirror, bool):
        raise ValueError('mirror must be boolean')
    if mirror:
        x = width-1-x
    return np.stack([x+x0, y+y0], axis=-1)


def restore_recovery_candidate(candidate, roi_xyxy, resolution, variant, *,
                               camera_id, frame_index, variant_index, index,
                               search_index=None, settings=None):
    """Expose raw full-image xy plus immutable diagnostics in their own domain."""
    width, height = _resolution(resolution)
    if list(roi_xyxy) != normalize_roi(roi_xyxy, resolution):
        raise ValueError('Candidate restoration needs the actual clamped integer crop')
    xyz = np.asarray(candidate['normalized_landmarks'], dtype=np.float64)
    if xyz.shape != (21, 3):
        raise ValueError('A current IMAGE candidate must contain21normalized xyz landmarks')
    x0, y0, x1, y1 = roi_xyxy
    crop_width, crop_height = x1-x0, y1-y0
    aug_size = ([crop_height, crop_width] if variant['rotation_degrees'] in (90, 270)
                else [crop_width, crop_height])
    augmented_xy = xyz[:, :2]*aug_size
    raw_xy = restore_augmented_xy(augmented_xy, roi_xyxy,
        rotation_degrees=variant['rotation_degrees'], mirror=variant['mirror'])
    valid = (np.isfinite(xyz[:, :2]).all(-1) & (xyz[:, 0] >= 0) & (xyz[:, 0] < 1)
             & (xyz[:, 1] >= 0) & (xyz[:, 1] < 1)
             & (raw_xy[:, 0] >= x0) & (raw_xy[:, 0] < x1)
             & (raw_xy[:, 1] >= y0) & (raw_xy[:, 1] < y1)
             & (raw_xy[:, 0] >= 0) & (raw_xy[:, 0] < width)
             & (raw_xy[:, 1] >= 0) & (raw_xy[:, 1] < height))
    full_xyz = np.full((21, 3), np.nan)
    full_xyz[:, :2] = raw_xy/[width, height]
    original_label = candidate.get('handedness_label')
    label = ({'left': 'Right', 'right': 'Left'}.get(str(original_label).lower(), original_label)
             if variant['mirror'] else original_label)
    palm_width = float(np.linalg.norm(raw_xy[5]-raw_xy[17])) if valid[[5, 17]].all() else None
    bbox_span = np.ptp(raw_xy[valid], axis=0) if valid.any() else np.full(2, np.nan)
    quality_settings = recovery_settings(settings)
    reasons = []
    if valid.sum() < 6 or valid[[5, 9, 13, 17]].sum() < 3:
        reasons.append('insufficient_finite_current_palm_points')
    if palm_width is None or palm_width < quality_settings['minimum_palm_width_px']:
        reasons.append('collapsed_or_too_small_palm')
    if not np.isfinite(bbox_span).all() or bbox_span.max() < quality_settings['minimum_bbox_span_px']:
        reasons.append('collapsed_or_too_small_landmark_extent')
    source = f'image-recovery:{camera_id}:{frame_index}:{variant_index}:{search_index}:{index}'
    return _safe({'normalized_landmarks': full_xyz,
        'raw_keypoints': raw_xy, 'full_image_normalized_xy': full_xyz[:, :2],
        'point_valid_mask': valid, 'roi_point_valid_mask': valid,
        'handedness_label': label, 'handedness_score': candidate.get('handedness_score'),
        'augmented_sdk_candidate': copy.deepcopy(candidate),
        'world_landmarks_m_diagnostic': None,
        'source_candidate_id': source, 'observation_source': 'mediapipe_image_augmentation_current_frame',
        'recovery_observation_source': 'mediapipe_image_augmentation_current_frame',
        'variant': dict(variant), 'variant_index': variant_index, 'search_index': search_index,
        'roi_xyxy': list(roi_xyxy), 'input_resolution': aug_size,
        'original_resolution': [width, height],
        'candidate_quality': {'geometry_eligible': not reasons, 'rejection_reasons': reasons,
            'valid_point_count': int(valid.sum()), 'palm_width_px': palm_width,
            'bbox_span_px': bbox_span, 'semantic_joint_accuracy_verified': False},
        'identity_assigned': False, 'predicted': False, 'is_prediction': False,
        'handedness_is_classification_not_point_confidence': True,
        'coordinate_domains': {'normalized_landmarks_xy': 'original_raw_full_image',
            'normalized_landmarks_z': 'unavailable', 'raw_keypoints': 'original_raw_full_image_pixels',
            'augmented_sdk_candidate': 'actual_augmented_detector_input',
            'world_landmarks_m_diagnostic': 'unavailable_in_original_camera_axes'},
        'augmentation_transform': {'order': 'crop_then_horizontal_reflection_then_clockwise_rotation',
            'pixel_centre_inverse': True, 'xy_restored_to_original_raw_image': True,
            'virtual_camera_rotation': False, 'undistortion_applied': False},
    })


def _requests(data, resolution):
    requests = data.get('requests')
    if not isinstance(requests, list):
        raise ValueError('requests must be a list')
    validated, previous_native, previous_stamp = [], -1, -1
    for request in requests:
        if not isinstance(request, dict):
            raise ValueError('Each request must describe one native exposure')
        native, stamp = request.get('frame_index'), request.get('timestamp_ns')
        if (isinstance(native, bool) or not isinstance(native, int) or native < 0 or native <= previous_native):
            raise ValueError('Requested native frames must be unique and strictly increasing')
        if isinstance(stamp, bool) or not isinstance(stamp, int) or stamp < 0 or stamp <= previous_stamp:
            raise ValueError('Requested capture timestamps must be integer nanoseconds and strictly increasing')
        searches = request.get('searches', request.get('rois', []))
        if not isinstance(searches, list) or len(searches) > 2:
            raise ValueError('An exposure supports at most two per-hand searches')
        if any(not isinstance(search, dict) for search in searches):
            raise ValueError('Each search must be a dictionary naming a hand')
        searches = copy.deepcopy(searches)
        missing = request.get('missing_sides', [s.get('side') for s in searches])
        if (not isinstance(missing, list) or not missing
                or any(not isinstance(side, str) or side not in ('left', 'right') for side in missing)
                or len(set(missing)) != len(missing)):
            raise ValueError('missing_sides/searches must name unique left/right search hints')
        sides_seen = set()
        for search in searches:
            if not isinstance(search, dict) or search.get('side') not in missing or search['side'] in sides_seen:
                raise ValueError('Each requested hand supports one optional current-image ROI')
            sides_seen.add(search['side'])
            if search.get('roi_xyxy') is not None:
                search['requested_roi_xyxy'] = copy.deepcopy(search['roi_xyxy'])
                search['roi_xyxy'] = normalize_roi(search['roi_xyxy'], resolution)
        validated.append({**request, 'missing_sides': missing, 'searches': searches})
        previous_native, previous_stamp = native, stamp
    return validated


def _frames(data, resolution, last_frame):
    from .data_loader import VideoSource, iter_video_frames
    return iter_video_frames(VideoSource(data['source_video'], data['camera_id'],
        data.get('source_timestamps'), {'resolution': list(resolution)}), max_frames=last_frame+1)


def run_recovery_requests(request_path, output_dir, model_path=None, *, progress=True,
                          detector_factory=None, frame_iterator_factory=None):
    """Run bounded current-image retries and publish an immutable candidate stream.

    Injection contracts match roi_detection: detector_factory(model, settings)
    supplies process(BGR)/close/provenance; the frame factory yields sequential
    data_loader.FramePacket objects from native0 to last_requested_frame.
    """
    request_path, output_dir = Path(request_path).resolve(), Path(output_dir).resolve()
    data = json.loads(request_path.read_text(encoding='utf-8-sig'))
    resolution = _resolution(data.get('resolution'))
    if not isinstance(data.get('camera_id'), str) or not data['camera_id']:
        raise ValueError('camera_id is required')
    for key in ('source_video', 'source_timestamps', 'model_path'):
        if data.get(key):
            p = Path(data[key])
            data[key] = str((request_path.parent/p).resolve() if not p.is_absolute() else p.resolve())
    if not data.get('source_video') or not Path(data['source_video']).is_file():
        raise FileNotFoundError(data.get('source_video'))
    if data.get('source_timestamps') and not Path(data['source_timestamps']).is_file():
        raise FileNotFoundError(data['source_timestamps'])
    model_path = Path(model_path or data.get('model_path', '')).resolve()
    if not model_path.is_file():
        raise FileNotFoundError('A local MediaPipe hand_landmarker.task model is required')
    settings, requests = recovery_settings(data.get('settings')), _requests(data, resolution)
    for request in requests:
        calls = sum(1 if variant['scope'] == 'full' else
                    sum(s.get('roi_xyxy') is not None for s in request['searches'])
                    for variant in settings['variants'])
        if calls > settings['max_calls_per_frame']:
            raise ValueError('Configured requests exceed max_calls_per_frame; no retries are silently truncated')
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError('Recovery results already exist; preserve them and use a new output directory')
    output_dir.mkdir(parents=True, exist_ok=True)
    # The function API is also called outside the CLI. Keep SDK's optional
    # matplotlib imports from creating a cache in the project root on Windows.
    mpl_cache = output_dir.parent/'matplotlib'
    mpl_cache.mkdir(exist_ok=True)
    os.environ.setdefault('MPLCONFIGDIR', str(mpl_cache.resolve()))
    stat = Path(data['source_video']).stat()
    signature = {'path': data['source_video'], 'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns,
        'timestamps_path': data.get('source_timestamps'),
        'timestamps_sha256': _sha(data['source_timestamps']) if data.get('source_timestamps') else None}
    if data.get('source_video_sha256'):
        signature['sha256'] = _sha(data['source_video'])
        if signature['sha256'] != data['source_video_sha256']:
            raise ValueError('Source video SHA256 disagrees with recovery request')
    request_sha, model_sha = _sha(request_path), _sha(model_path)
    worker_hashes = {'detection_recovery.py': _sha(__file__),
        'roi_detection.py': _sha(Path(__file__).with_name('roi_detection.py'))}
    started, inference_s, decoded, processed, calls, candidate_count = time.perf_counter(), 0., 0, 0, 0, 0
    detectors, frames, bar = {}, None, None
    result_path = output_dir/'recovery_candidates.jsonl'
    partial = output_dir/'recovery_candidates.partial.jsonl'
    last_progress = 0.

    def update(complete=False):
        nonlocal last_progress
        elapsed = time.perf_counter()-started
        _write_json(output_dir/'progress.json', {'frames_processed': processed,
            'total_frames': len(requests), 'native_frames_decoded': decoded,
            'inference_calls': calls, 'candidate_count': candidate_count,
            'elapsed_s': elapsed, 'inference_elapsed_s': inference_s,
            'frames_per_second': processed/elapsed if elapsed else 0., 'complete': complete})
        last_progress = time.perf_counter()

    update()
    try:
        if requests:
            factory = frame_iterator_factory or _frames
            frames = factory(data, resolution, requests[-1]['frame_index'])
            from tqdm import tqdm
            bar = tqdm(total=len(requests), desc=f"{data['camera_id']} recovery", unit='frame', disable=not progress)
        with partial.open('w', encoding='utf-8') as output:
            previous_native = -1
            for packet in frames or ():
                native = packet.frame_index
                decoded += 1
                if native != previous_native+1:
                    raise ValueError('Recovery decoder must yield sequential native frames from zero')
                previous_native = native
                if list(packet.image_bgr.shape[1::-1]) != list(resolution):
                    raise ValueError('Decoded recovery frame dimensions disagree with calibrated request')
                request = requests[processed]
                if native < request['frame_index']:
                    continue
                if native != request['frame_index']:
                    raise ValueError('Recovery decoder passed an unprocessed request')
                if packet.timestamp_ns != request['timestamp_ns']:
                    raise ValueError('Recovery request timestamp disagrees with decoded native capture')
                candidates, trials = [], []
                for variant_index, variant in enumerate(settings['variants']):
                    targets = [(None, [0, 0, *resolution], None)] if variant['scope'] == 'full' else [
                        (i, search['roi_xyxy'], search['side']) for i, search in enumerate(request['searches'])
                        if search.get('roi_xyxy') is not None]
                    for search_index, roi, side_hint in targets:
                        x0, y0, x1, y1 = roi
                        image = augment_image(packet.image_bgr[y0:y1, x0:x1],
                            rotation_degrees=variant['rotation_degrees'], mirror=variant['mirror'])
                        key = float(variant['threshold'])
                        if key not in detectors:
                            options = {'num_hands': settings['num_hands'],
                                'min_hand_detection_confidence': key, 'min_hand_presence_confidence': key}
                            detectors[key] = (detector_factory or MediaPipeImageDetector)(model_path, options)
                        detector = detectors[key]
                        tick = time.perf_counter()
                        outputs = detector.process(image)
                        seconds = time.perf_counter()-tick
                        inference_s += seconds
                        calls += 1
                        restored = [restore_recovery_candidate(candidate, roi, resolution, variant,
                            camera_id=data['camera_id'], frame_index=native, variant_index=variant_index,
                            search_index=search_index, index=i, settings=settings)
                            for i, candidate in enumerate(outputs)]
                        pixel_sha = __import__('hashlib').sha256(image.tobytes()).hexdigest()
                        for candidate in restored:
                            candidate.update(timestamp_ns=request['timestamp_ns'], camera_id=data['camera_id'],
                                frame_index=native, search_side_hint=side_hint,
                                detector_provenance=detector.provenance, detector_input_pixels_sha256=pixel_sha,
                                model_sha256=model_sha, side_requested_is_search_hint_only=True)
                        candidates.extend(restored)
                        trials.append({'variant_index': variant_index, 'variant': variant, 'search_index': search_index,
                            'roi_xyxy': roi, 'side_hint': side_hint, 'candidate_count': len(restored),
                            'input_resolution': list(image.shape[1::-1]), 'input_pixels_sha256': pixel_sha,
                            'detector_provenance': detector.provenance, 'inference_elapsed_s': seconds})
                candidate_count += len(candidates)
                row = {'camera_id': data['camera_id'], 'frame_index': native, 'timestamp_ns': request['timestamp_ns'],
                    'resolution': list(resolution), 'missing_sides': request['missing_sides'],
                    'searches': request['searches'], 'request_index': processed,
                    'recovery_candidates': candidates, 'trials': trials,
                    'capture_timestamp_validated': bool(data.get('source_timestamps')),
                    'request_input_sha256': request_sha, 'identity_assignment_performed': False,
                    'original_sdk_observations_modified': False, 'predicted_pixels_used': False}
                output.write(json.dumps(_safe(row), ensure_ascii=False, allow_nan=False, separators=(',', ':'))+'\n')
                processed += 1
                if bar is not None:
                    bar.update(1)
                if time.perf_counter()-last_progress > .5:
                    update()
                if processed == len(requests):
                    break
            if processed != len(requests):
                raise ValueError('Source video ended before every requested recovery exposure')
        if _sha(request_path) != request_sha or _sha(model_path) != model_sha:
            raise ValueError('Request or model bytes changed during recovery')
        new_stat = Path(data['source_video']).stat()
        if (new_stat.st_size, new_stat.st_mtime_ns) != (stat.st_size, stat.st_mtime_ns):
            raise ValueError('Source video changed during recovery')
        if signature['timestamps_sha256'] and _sha(data['source_timestamps']) != signature['timestamps_sha256']:
            raise ValueError('Source capture timestamps changed during recovery')
        partial.replace(result_path)
        manifest = {'schema': 'ego-image-recovery-candidates/v1', 'complete': True,
            'camera_id': data['camera_id'], 'request_count': len(requests), 'frame_count': processed,
            'candidate_count': candidate_count, 'inference_calls': calls,
            'results_path': str(result_path), 'results_sha256': _sha(result_path),
            'requests_path': str(request_path), 'requests_sha256': request_sha,
            'source_signature': signature, 'resolution': list(resolution), 'settings': settings,
            'model_path': str(model_path), 'model_sha256': model_sha,
            'worker_source_hashes': worker_hashes, 'worker_source_sha256': worker_hashes['detection_recovery.py'],
            'detector_provenance': [detector.provenance for detector in detectors.values()],
            'elapsed_s': time.perf_counter()-started, 'inference_elapsed_s': inference_s,
            'native_frames_decoded': decoded,
            'streaming': {'all_frames_in_memory': False, 'maximum_decoded_source_frames_retained': 1},
            'identity_assignment_performed': False, 'original_sdk_observations_modified': False,
            'coordinate_semantics': 'Current IMAGE xy restored to original raw full-image pixels; normalized full-image z null. No clipping/filling, virtual camera rotation or undistortion.'}
        _write_json(output_dir/'manifest.json', manifest)
        update(complete=True)
        LOG.info('Completed current-image recovery: %s frames/%s calls in %.2fs', processed, calls, manifest['elapsed_s'])
        return output_dir/'manifest.json'
    finally:
        if frames is not None and hasattr(frames, 'close'):
            frames.close()
        for detector in detectors.values():
            detector.close()
        if bar is not None:
            bar.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--requests', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model', type=Path)
    parser.add_argument('--no-progress', action='store_true')
    args = parser.parse_args(argv)
    from .logging_utils import configure_logging
    args.output.parent.mkdir(parents=True, exist_ok=True)
    mpl_cache = args.output.parent/'matplotlib'
    mpl_cache.mkdir(exist_ok=True)
    os.environ.setdefault('MPLCONFIGDIR', str(mpl_cache.resolve()))
    configure_logging(args.output.parent, filename=args.output.name+'_worker.log')
    run_recovery_requests(args.requests, args.output, args.model.resolve() if args.model else None,
                          progress=not args.no_progress)


if __name__ == '__main__':
    main()
