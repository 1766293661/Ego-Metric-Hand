"""Detect hands on requested current-image crops, keeping pixel provenance.

This worker never assigns anatomical identity or fills missing landmarks. ROI
coordinates describe where to search in the current original image; only a
new IMAGE-mode detector output becomes a candidate. Images are decoded once,
sequentially, and are not collected into a frame list.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import logging
import math
import os
from pathlib import Path
import time

import numpy as np


LOGGER = logging.getLogger(__name__)


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _safe(value):
    if isinstance(value, dict):
        return {key: _safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _safe(value.tolist())
    if isinstance(value, np.generic):
        return _safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _write_json(path, value):
    Path(path).write_text(json.dumps(_safe(value), indent=2, ensure_ascii=False,
                                    allow_nan=False)+'\n', encoding='utf-8')


def _resolution(value):
    if (not isinstance(value, (tuple, list)) or len(value) != 2
            or any(isinstance(x, bool) or not isinstance(x, int) or x < 2 for x in value)):
        raise ValueError('resolution must be two positive integer pixel dimensions >=2')
    return tuple(value)


def normalize_roi(bounds, resolution):
    """Return the actual clamped integer crop; never adjust detector points.

    Rounding expands the requested search rectangle outwards to pixel edges.
    An empty or inverted request is rejected before/after bounds clamping.
    """
    width, height = _resolution(resolution)
    rectangle = np.asarray(bounds, dtype=float)
    if rectangle.shape != (4,) or not np.isfinite(rectangle).all():
        raise ValueError('roi_xyxy must contain four finite pixel bounds')
    if rectangle[2] <= rectangle[0] or rectangle[3] <= rectangle[1]:
        raise ValueError('roi_xyxy must have positive width and height')
    x0, y0 = (math.floor(value) for value in rectangle[:2])
    x1, y1 = (math.ceil(value) for value in rectangle[2:])
    x0, x1 = max(0, x0), min(width, x1)
    y0, y1 = max(0, y0), min(height, y1)
    if x1-x0 < 2 or y1-y0 < 2:
        raise ValueError('Clamped ROI must cover at least2x2 pixels')
    return [x0, y0, x1, y1]


def restore_crop_candidate(candidate, roi_xyxy, resolution, *, camera_id,
                           frame_index, side, index, request_index=0):
    """Map crop xy to the original raw image exactly once, keeping crop z.

    Full-image z is intentionally absent: the detector's crop-normalized depth
    cannot be silently renamed a depth normalized by the full image width.
    Original crop/world outputs remain diagnostic fields with clear domains.
    Out-of-crop/out-of-image xy are preserved, flagged, and never clipped.
    """
    width, height = _resolution(resolution)
    rectangle = normalize_roi(roi_xyxy, resolution)
    if list(roi_xyxy) != rectangle:
        raise ValueError('Candidate restoration requires the actual integer crop bounds')
    xyz = np.asarray(candidate['normalized_landmarks'], dtype=np.float64)
    if xyz.shape != (21, 3):
        raise ValueError('A crop candidate must contain21normalized xyz landmarks')
    x0, y0, x1, y1 = rectangle
    raw_xy = xyz[:, :2]*np.asarray([x1-x0, y1-y0])+[x0, y0]
    valid = (np.isfinite(xyz[:, :2]).all(-1)
        & (xyz[:, 0] >= 0) & (xyz[:, 0] < 1)
        & (xyz[:, 1] >= 0) & (xyz[:, 1] < 1)
        & (raw_xy[:, 0] >= 0) & (raw_xy[:, 0] < width)
        & (raw_xy[:, 1] >= 0) & (raw_xy[:, 1] < height))
    full_xyz = np.full((21, 3), np.nan)
    full_xyz[:, :2] = raw_xy/[width, height]
    return _safe({
        'normalized_landmarks': full_xyz,
        'cropped_normalized_landmarks': xyz,
        'raw_keypoints': raw_xy,
        'roi_point_valid_mask': valid,
        'handedness_label': candidate.get('handedness_label'),
        'handedness_score': candidate.get('handedness_score'),
        'world_landmarks_m_diagnostic': candidate.get('world_landmarks_m_diagnostic'),
        'source_candidate_id': f'roi:{camera_id}:{frame_index}:{side}:{request_index}:{index}',
        'roi_observation_source': 'mediapipe_image_roi',
        'roi_xyxy': rectangle, 'roi_input_resolution': [x1-x0, y1-y0],
        'full_image_resolution': [width, height],
        'coordinate_domains': {'normalized_landmarks_xy': 'original_raw_full_image',
            'normalized_landmarks_z': 'unavailable',
            'cropped_normalized_landmarks': 'current_raw_crop',
            'raw_keypoints': 'original_raw_full_image_pixels',
            'roi_point_valid_mask': 'finite_inside_current_crop_and_full_image',
            'world_landmarks_m_diagnostic': 'crop_model_hand_relative_estimate_not_camera_translation'},
        'depth_semantics': 'Full-image normalized z is null; original crop xyz and model-relative world landmarks are diagnostics only.',
        'predicted': False, 'is_prediction': False,
        'identity_assigned': False, 'side_requested_is_search_hint_only': True,
    })


class MediaPipeImageDetector:
    """One stateless IMAGE-mode official CPU detector, reused across crops."""

    def __init__(self, model_path, settings=None):
        from mediapipe.tasks.python import BaseOptions, vision
        import mediapipe as mp
        model_path = Path(model_path).resolve()
        settings = _detector_settings(settings)
        self._mp = mp
        self._detector = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(model_path),
                                         delegate=BaseOptions.Delegate.CPU),
                running_mode=vision.RunningMode.IMAGE,
                num_hands=settings['num_hands'],
                min_hand_detection_confidence=settings['min_hand_detection_confidence'],
                min_hand_presence_confidence=settings['min_hand_presence_confidence']))
        self.provenance = {'api': 'mediapipe.tasks.python.vision.HandLandmarker',
            'mediapipe_version': importlib.metadata.version('mediapipe'),
            'running_mode': 'IMAGE', 'delegate': 'CPU', 'settings': settings,
            'model_path': str(model_path), 'model_sha256': _sha(model_path),
            'external_resize': False, 'input_image_space': 'raw_crop',
            'handedness_is_classification_not_point_confidence': True}

    def process(self, image_bgr):
        import cv2
        rgb = np.ascontiguousarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
        result = self._detector.detect(self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB, data=rgb))
        candidates = []
        for index, hand in enumerate(result.hand_landmarks):
            categories = result.handedness[index] if index < len(result.handedness) else []
            category = max(categories, key=lambda item: item.score) if categories else None
            world = result.hand_world_landmarks[index] if index < len(result.hand_world_landmarks) else []
            candidates.append({'normalized_landmarks': [[p.x, p.y, p.z] for p in hand],
                'handedness_label': category.category_name if category else None,
                'handedness_score': float(category.score) if category else None,
                'world_landmarks_m_diagnostic': [[p.x, p.y, p.z] for p in world] if world else None})
        return candidates

    def close(self):
        self._detector.close()


def _detector_settings(value):
    settings = dict(value or {})
    allowed = {'num_hands', 'min_hand_detection_confidence', 'min_hand_presence_confidence'}
    unknown = set(settings)-allowed
    if unknown:
        raise ValueError(f'Unsupported ROI IMAGE detector settings: {sorted(unknown)}')
    settings = {'num_hands': 2, 'min_hand_detection_confidence': .3,
                'min_hand_presence_confidence': .3, **settings}
    n = settings['num_hands']
    if isinstance(n, bool) or not isinstance(n, int) or n not in (1, 2):
        raise ValueError('ROI num_hands must be1 or2')
    for key in ('min_hand_detection_confidence', 'min_hand_presence_confidence'):
        number = settings[key]
        if isinstance(number, bool) or not math.isfinite(number) or not 0 <= number <= 1:
            raise ValueError(f'{key} must be finite in [0,1]')
    return settings


def _validated_requests(data, resolution):
    requests = data.get('requests')
    if not isinstance(requests, list):
        raise ValueError('requests must be a list of numerical ROI requests')
    validated, previous = [], -1
    timestamps_by_frame = {}
    for index, request in enumerate(requests):
        native, stamp = request.get('frame_index'), request.get('timestamp_ns')
        if isinstance(native, bool) or not isinstance(native, int) or native < previous or native < 0:
            raise ValueError('ROI request native frame IDs must be nonnegative and nondecreasing')
        if isinstance(stamp, bool) or not isinstance(stamp, int) or stamp < 0:
            raise ValueError('ROI requests require exact nonnegative integer capture timestamps')
        if native in timestamps_by_frame and timestamps_by_frame[native] != stamp:
            raise ValueError('Requests for the same exposure disagree on capture timestamp')
        if native > previous and validated and stamp <= validated[-1]['timestamp_ns']:
            raise ValueError('ROI native capture timestamps must increase across frames')
        side = request.get('side')
        if side not in ('right', 'left'):
            raise ValueError('ROI side is an explicit left/right search hint')
        roi = normalize_roi(request['roi_xyxy'], resolution)
        validated.append({**request, 'side': side, 'roi_xyxy': roi,
                          'requested_roi_xyxy': list(request['roi_xyxy']), 'request_index': index})
        timestamps_by_frame[native] = stamp
        previous = native
    return validated


def _frames(data, resolution, last_frame):
    from .data_loader import VideoSource, iter_video_frames
    source = VideoSource(data['source_video'], data['camera_id'],
        data.get('source_timestamps'), {'resolution': list(resolution)})
    return iter_video_frames(source, max_frames=last_frame+1)


def run_roi_requests(request_path, output_dir, model_path=None, *, progress=True,
                     detector_factory=None, frame_iterator_factory=None):
    """Write one auditable result per ROI; never reuse an existing result.

    ``detector_factory(model_path, settings)`` and
    ``frame_iterator_factory(data, resolution, last_frame)`` are injection
    points for tests. Their frames follow data_loader.FramePacket's contract.
    """
    request_path, output_dir = Path(request_path).resolve(), Path(output_dir).resolve()
    data = json.loads(request_path.read_text(encoding='utf-8-sig'))
    resolution = _resolution(data.get('resolution', data.get('resolutions')))
    if not isinstance(data.get('camera_id'), str) or not data['camera_id']:
        raise ValueError('camera_id is required')
    for key in ('source_video', 'source_timestamps'):
        if data.get(key):
            path = Path(data[key])
            data[key] = str((request_path.parent/path).resolve() if not path.is_absolute() else path.resolve())
    if not Path(data['source_video']).is_file():
        raise FileNotFoundError(data['source_video'])
    supplied_model = model_path or data.get('model_path')
    if supplied_model is None:
        raise ValueError('Provide --model or model_path in the ROI request file')
    model_path = Path(supplied_model)
    if not model_path.is_absolute():
        # Embedded paths belong to the request file; an explicit CLI path is
        # resolved from its normal working directory by main below.
        model_path = request_path.parent/model_path
    model_path = model_path.resolve()
    if not model_path.is_file():
        raise FileNotFoundError(model_path)
    settings = _detector_settings(data.get('settings'))
    requests = _validated_requests(data, resolution)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError('ROI results already exist; preserve them and use a new output directory')
    output_dir.mkdir(parents=True, exist_ok=True)
    source_stat = Path(data['source_video']).stat()
    source_signature = {'path': data['source_video'], 'bytes': source_stat.st_size,
        'mtime_ns': source_stat.st_mtime_ns,
        'timestamps_path': data.get('source_timestamps'),
        'timestamps_sha256': _sha(data['source_timestamps']) if data.get('source_timestamps') else None}
    if data.get('source_video_sha256'):
        actual = _sha(data['source_video'])
        if actual != data['source_video_sha256']:
            raise ValueError('ROI source video bytes differ from the requested SHA256')
        source_signature['sha256'] = actual
    request_sha, model_sha, source_sha = _sha(request_path), _sha(model_path), _sha(__file__)
    started, inference_s, count, native_count, candidate_count = time.perf_counter(), 0., 0, 0, 0
    result_path = output_dir/'candidates.jsonl'
    partial = output_dir/'candidates.partial.jsonl'
    detector = frames = bar = None
    provenance = None

    def update(complete=False):
        elapsed = time.perf_counter()-started
        _write_json(output_dir/'progress.json', {'requests_processed': count,
            'total_requests': len(requests), 'native_frames_decoded': native_count,
            'elapsed_s': elapsed, 'inference_elapsed_s': inference_s,
            'requests_per_second': count/elapsed if elapsed else 0.,
            'inference_requests_per_second': count/inference_s if inference_s else 0.,
            'complete': complete})

    update()
    try:
        if requests:
            detector = (detector_factory or MediaPipeImageDetector)(model_path, settings)
            provenance = detector.provenance
            factory = frame_iterator_factory or _frames
            frames = factory(data, resolution, requests[-1]['frame_index'])
            from tqdm import tqdm
            bar = tqdm(total=len(requests), desc=f"{data['camera_id']} ROI", unit='crop', disable=not progress)
        with partial.open('w', encoding='utf-8') as output:
            next_request = 0
            previous_native = -1
            for packet in frames or ():
                native = packet.frame_index
                native_count += 1
                if native != previous_native+1:
                    raise ValueError('ROI decoder must yield every native frame sequentially from zero')
                previous_native = native
                if list(packet.image_bgr.shape[1::-1]) != list(resolution):
                    raise ValueError('Decoded ROI source dimensions differ from request resolution')
                if native < requests[next_request]['frame_index']:
                    continue
                if native > requests[next_request]['frame_index']:
                    raise ValueError('Decoder passed an unprocessed requested exposure')
                while next_request < len(requests) and requests[next_request]['frame_index'] == native:
                    request = requests[next_request]
                    if data.get('source_timestamps') and packet.timestamp_ns != request['timestamp_ns']:
                        raise ValueError('Requested ROI timestamp disagrees with original decoded capture')
                    x0, y0, x1, y1 = request['roi_xyxy']
                    crop = np.ascontiguousarray(packet.image_bgr[y0:y1, x0:x1])
                    tick = time.perf_counter()
                    raw_candidates = detector.process(crop)
                    inference_s += time.perf_counter()-tick
                    candidates = [restore_crop_candidate(candidate, request['roi_xyxy'], resolution,
                        camera_id=data['camera_id'], frame_index=native, side=request['side'],
                        request_index=request['request_index'], index=index)
                        for index, candidate in enumerate(raw_candidates)]
                    candidate_count += len(candidates)
                    row = {'camera_id': data['camera_id'], 'frame_index': native,
                        'timestamp_ns': request['timestamp_ns'], 'side_requested': request['side'],
                        'request_index': request['request_index'], 'request_id': request.get('request_id'),
                        'roi_xyxy': request['roi_xyxy'], 'requested_roi_xyxy': request['requested_roi_xyxy'],
                        'roi_input_resolution': [x1-x0, y1-y0], 'resolution': list(resolution),
                        'roi_origin': request.get('roi_origin'), 'candidates': candidates,
                        'capture_timestamp_validated': bool(data.get('source_timestamps')),
                        'request_input_sha256': request_sha, 'detector_provenance': provenance}
                    output.write(json.dumps(_safe(row), ensure_ascii=False, allow_nan=False,
                                            separators=(',', ':'))+'\n')
                    count += 1
                    next_request += 1
                    bar.update(1)
                    update()
                if next_request == len(requests):
                    break
            if count != len(requests):
                raise ValueError('Source video ended before all requested ROI exposures were decoded')
        if _sha(request_path) != request_sha or _sha(model_path) != model_sha:
            raise ValueError('Request file or detector model changed during ROI inference')
        final_stat = Path(data['source_video']).stat()
        if final_stat.st_size != source_stat.st_size or final_stat.st_mtime_ns != source_stat.st_mtime_ns:
            raise ValueError('Source video changed during ROI inference')
        if data.get('source_timestamps') and _sha(data['source_timestamps']) != source_signature['timestamps_sha256']:
            raise ValueError('Original capture timestamps changed during ROI inference')
        partial.replace(result_path)
        manifest = {'schema': 'ego-roi-image-candidates/v1', 'complete': True,
            'camera_id': data['camera_id'], 'request_count': count, 'candidate_count': candidate_count,
            'results_path': str(result_path), 'results_sha256': _sha(result_path),
            'requests_path': str(request_path), 'requests_sha256': request_sha,
            'source_signature': source_signature, 'resolution': list(resolution),
            'model_path': str(model_path), 'model_sha256': model_sha,
            'worker_source_sha256': source_sha, 'detector_provenance': provenance,
            'elapsed_s': time.perf_counter()-started, 'inference_elapsed_s': inference_s,
            'native_frames_decoded': native_count,
            'streaming': {'all_frames_in_memory': False, 'maximum_decoded_source_frames_retained': 1},
            'identity_assignment_performed': False, 'original_sdk_observations_modified': False,
            'coordinate_semantics': 'Crop xy restored once to original raw full-image pixels; full-image normalized z unavailable; no keypoint clipping or filling.'}
        _write_json(output_dir/'manifest.json', manifest)
        update(complete=True)
        LOGGER.info('Completed ROI IMAGE detection: %s requests in %.2fs', count, manifest['elapsed_s'])
        return output_dir/'manifest.json'
    finally:
        if frames is not None and hasattr(frames, 'close'):
            frames.close()
        if detector is not None:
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
    args.output.mkdir(parents=True, exist_ok=True)
    environment_cache = args.output.parent/'matplotlib'
    environment_cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('MPLCONFIGDIR', str(environment_cache.resolve()))
    # Keep the worker's log outside the immutable result folder.
    configure_logging(args.output.parent, filename=args.output.name+'_worker.log')
    run_roi_requests(args.requests, args.output, args.model.resolve() if args.model else None,
                     progress=not args.no_progress)


if __name__ == '__main__':
    main()
