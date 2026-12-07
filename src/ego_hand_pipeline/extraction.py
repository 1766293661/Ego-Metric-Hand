"""Independent MediaPipe VIDEO worker with bounded-memory JSONL output."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import logging
import math
from pathlib import Path
import time
from typing import Any

from .config import PipelineConfig, load_config
from .data_loader import VideoSource, iter_video_frames, canonical_distortion_model
from .rectification import enhance_frame, prepare_rectification
from .tracking import HandAssociator, missing_hand


LOG = logging.getLogger(__name__)


def _write_progress(path, *, frames_processed, total_frames, started, complete=False):
    value = {'frames_processed': frames_processed, 'total_frames': total_frames,
        'elapsed_s': time.perf_counter()-started, 'complete': complete}
    temporary = path.with_name('progress.tmp.json')
    temporary.write_text(json.dumps(value, allow_nan=False), encoding='utf-8')
    # Windows can briefly deny replacement while the parent reads status.
    # A progress update must never invalidate otherwise completed observations.
    for attempt in range(10):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt < 9:
                time.sleep(.01)
    LOG.warning('Progress status is temporarily locked; observations continue: %s', path)


def json_safe(value):
    """JSON null is the sole missing coordinate representation on disk."""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if hasattr(value, 'tolist'):
        return json_safe(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


class MediaPipeVideoDetector:
    """Official synchronous CPU SDK; one instance must belong to one stream."""

    def __init__(self, config: PipelineConfig):
        config.validate()
        if not config.mediapipe.enabled:
            raise ValueError('Detector disabled')
        model = Path(config.mediapipe.model_path).resolve()
        if not model.is_file():
            raise FileNotFoundError(model)
        # Importing configuration, file loading or package CLI does not load SDK.
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        self._mp, self._last_ms = mp, None
        settings = config.mediapipe
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model), delegate=BaseOptions.Delegate.CPU),
            running_mode=vision.RunningMode.VIDEO, num_hands=config.sdk_num_hands,
            min_hand_detection_confidence=settings.min_hand_detection_confidence,
            min_hand_presence_confidence=settings.min_hand_presence_confidence,
            min_tracking_confidence=settings.min_tracking_confidence)
        self._detector = vision.HandLandmarker.create_from_options(options)
        self.provenance = {'api': 'mediapipe.tasks.python.vision.HandLandmarker',
            'mediapipe_version': importlib.metadata.version('mediapipe'), 'device': 'CPU',
            'model_path': str(model), 'model_sha256': hashlib.sha256(model.read_bytes()).hexdigest(),
            'running_mode': 'VIDEO', 'num_hands': config.sdk_num_hands,
            'min_hand_detection_confidence': settings.min_hand_detection_confidence,
            'min_hand_presence_confidence': settings.min_hand_presence_confidence,
            'min_tracking_confidence': settings.min_tracking_confidence,
            'requested_input_image_space': settings.input_image_space,
            'external_prediction_or_pixel_fill': False,
            'scores_semantics': 'SDK does not expose per-landmark localization confidence; handedness score is classification only.'}

    def process(self, image_bgr, timestamp_ms: int) -> list[dict]:
        import cv2
        import numpy as np
        if timestamp_ms < 0 or (self._last_ms is not None and timestamp_ms <= self._last_ms):
            raise ValueError('MediaPipe VIDEO requires strictly increasing native millisecond timestamps')
        rgb = np.ascontiguousarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self._detector.detect_for_video(image, int(timestamp_ms))
        self._last_ms = timestamp_ms
        candidates = []
        for index, hand in enumerate(result.hand_landmarks):
            category = (max(result.handedness[index], key=lambda item: item.score)
                if index < len(result.handedness) and result.handedness[index] else None)
            world = (result.hand_world_landmarks[index]
                if index < len(result.hand_world_landmarks) else [])
            candidates.append({'normalized_landmarks': [[p.x, p.y, p.z] for p in hand],
                'handedness_label': category.category_name if category else None,
                'handedness_score': float(category.score) if category else None,
                'world_landmarks_m_diagnostic': [[p.x, p.y, p.z] for p in world] if world else np.full((21, 3), np.nan)})
        return candidates

    def close(self):
        self._detector.close()


def _observation_coordinates(hands, point_rectifier, *, detector_image_space,
                             observation_image_space):
    """Keep SDK fields intact and expose only current, valid fitting pixels.

    Identity association always sees detector pixels. Only accepted hand slots
    are mapped to the calibrated observation domain, with no new observations
    created by the transform and no coordinate filling.
    """
    import numpy as np
    for hand in hands.values():
        hand['raw_keypoints_image_space'] = detector_image_space
        hand['detector_image_space'] = detector_image_space
        hand['observation_image_space'] = observation_image_space
        if point_rectifier is None:
            continue
        detector_mask = np.asarray(hand['point_valid_mask'], bool).copy()
        transformed = point_rectifier.convert(np.asarray(hand['raw_keypoints'], np.float64))
        available = detector_mask & transformed.valid_mask
        points = np.asarray(transformed.points_px).copy()
        points[~available] = np.nan
        hand['detector_point_valid_mask'] = detector_mask
        hand['point_transform_valid_mask'] = transformed.valid_mask
        hand['point_transform_roundtrip_error_px'] = transformed.roundtrip_error_px
        hand['point_transform_failure_flags'] = transformed.failure_flags
        hand['keypoints'] = points
        hand['point_valid_mask'] = available
        hand['observed'] = bool(available.any())
    return hands


def extract_camera(source: VideoSource, config: PipelineConfig,
                   output_dir: str | Path, *, max_frames: int | None = None,
                   progress: bool = True, position: int = 0) -> Path:
    """Write current decoded observations; never reuse a previous frame/cache.

    The final manifest appears only after all frames and timestamps validate.
    A .partial.jsonl file remains inspectable if extraction fails.
    """
    config.validate()
    target = Path(output_dir)/source.camera_id
    target.mkdir(parents=True, exist_ok=True)
    final_frames, partial = target/'frames.jsonl', target/'frames.partial.jsonl'
    manifest_path = target/'manifest.json'
    if manifest_path.exists():
        raise FileExistsError(f'Refusing to reuse or overwrite a completed extraction: {manifest_path}')
    if max_frames is not None and max_frames < 1:
        raise ValueError('max_frames must be positive')
    frames = iter_video_frames(source, max_frames=max_frames)
    detector, count, first_ns, last_ns = None, 0, None, None
    resolution, rectification, calibration, timestamp_source = None, None, source.calibration, None
    point_rectifier = None
    detector_image_space, observation_image_space = 'raw', 'raw'
    trajectory_identity = (config.tracking.enabled and
        getattr(config.tracking, 'identity_mode', 'sdk') == 'trajectory')
    if trajectory_identity:
        from .hand_identity import HandIdentityTracker
        associator = HandIdentityTracker(config.tracking)
    else:
        associator = HandAssociator(config.tracking)
    hand_counts = {side: 0 for side in config.selected_hands}
    started = time.perf_counter()
    progress_bar = None
    import cv2
    probe = cv2.VideoCapture(source.video_path)
    try:
        raw_count = float(probe.get(cv2.CAP_PROP_FRAME_COUNT))
        total = int(raw_count) if math.isfinite(raw_count) and raw_count > 0 else 0
    finally:
        probe.release()
    total = min(total, max_frames) if total > 0 and max_frames is not None else total if total > 0 else max_frames
    progress_path = target/'progress.json'
    _write_progress(progress_path, frames_processed=0, total_frames=total, started=started)
    status_updated = started
    if progress:
        from tqdm import tqdm
        progress_bar = tqdm(total=total, desc=f'{source.camera_id} MediaPipe', unit='frame',
            position=position, dynamic_ncols=True)
    LOG.info('Extracting %s from %s into %s', source.camera_id, source.video_path, target)
    try:
        with partial.open('w', encoding='utf-8') as stream:
            for packet in frames:
                image = packet.image_bgr
                dimensions = list(image.shape[1::-1])
                if resolution is None:
                    resolution, first_ns, timestamp_source = dimensions, packet.timestamp_ns, packet.timestamp_source
                    if config.undistort and config.rectification.enabled:
                        if calibration is None:
                            raise ValueError('Undistortion needs camera calibration; supply calibration_path or disable undistort explicitly')
                        rectification = prepare_rectification(calibration, config.rectification, source.camera_id)
                        calibration = rectification.calibration
                        observation_image_space = 'rectified'
                        if config.mediapipe.input_image_space == 'raw':
                            from .point_rectification import PointRectifier
                            point_rectifier = PointRectifier(source.calibration, calibration,
                                valid_mask=rectification.valid_mask)
                        else:
                            detector_image_space = 'rectified'
                    elif calibration and (calibration.get('projection_kind') == 2 or
                            canonical_distortion_model(calibration.get('distortion_model', 'none')) == 'opencv'):
                        raise ValueError('Raw Brown/OpenCV observations require --undistort for the MANO projection contract; do not treat them as equidistant or zero-distortion pixels')
                    if config.mediapipe.enabled:
                        detector = MediaPipeVideoDetector(config)
                if dimensions != resolution:
                    raise ValueError('Input resolution changed during extraction')
                processed = (rectification.apply(image)
                    if rectification and detector_image_space == 'rectified' else image)
                processed = enhance_frame(processed, config.enhancement)
                if list(processed.shape[1::-1]) != resolution:
                    raise ValueError('Preprocessing changed image dimensions')
                ms = (int(packet.timestamp_ns)-int(first_ns))//1_000_000
                candidates = detector.process(processed, ms) if detector else []
                # Keep every SDK candidate before side association: duplicate
                # or unstable handedness labels must never erase evidence.
                candidates = [{**candidate,
                    'source_candidate_id': f'{source.camera_id}:{packet.frame_index}:{index}',
                    'sdk_detection_index': index} for index, candidate in enumerate(candidates)]
                # In raw-input mode identity and availability belong to the
                # untouched detector domain. The rectified map mask applies
                # only after converting accepted current-image observations.
                association_domain = (rectification.valid_mask
                    if rectification and detector_image_space == 'rectified' else None)
                if trajectory_identity:
                    hands = associator.assign(candidates, config.selected_hands, resolution,
                        int(packet.timestamp_ns), association_domain)
                else:
                    hands = associator.assign(candidates, config.selected_hands, resolution,
                        association_domain)
                _observation_coordinates(hands, point_rectifier,
                    detector_image_space=detector_image_space,
                    observation_image_space=observation_image_space)
                for side in config.selected_hands:
                    hand_counts[side] += int(hands[side]['observed'])
                row = {'frame_index': packet.frame_index, 'timestamp_ns': int(packet.timestamp_ns),
                    'timestamp_source': packet.timestamp_source, 'camera_id': source.camera_id,
                    'resolution': resolution, 'hands': hands,
                    'sdk_candidates': candidates, 'all_sdk_candidates_preserved': True,
                    'detector_image_space': detector_image_space,
                    'observation_image_space': observation_image_space,
                    'identity_mode': 'trajectory' if trajectory_identity else 'sdk'}
                stream.write(json.dumps(json_safe(row), allow_nan=False, separators=(',', ':'))+'\n')
                count += 1
                last_ns = int(packet.timestamp_ns)
                if progress_bar is not None:
                    progress_bar.update(1)
                now = time.perf_counter()
                if count == 1 or now-status_updated >= .5:
                    _write_progress(progress_path, frames_processed=count, total_frames=total, started=started)
                    status_updated = now
            stream.flush()
        if not count:
            raise ValueError('Input video has no decodable frames')
        partial.replace(final_frames)
        manifest = {'schema': 'ego-hand-streaming-landmarks/v1', 'complete': True,
            'camera_id': source.camera_id, 'session_id': source.session_id,
            'source_video': str(Path(source.video_path).resolve()), 'source_timestamps': source.timestamps_path,
            'frame_count': count, 'resolution': resolution, 'frames_path': str(final_frames.resolve()),
            'max_frames': max_frames, 'native_sequence_truncated_by_user_limit': max_frames is not None and count >= max_frames,
            'first_timestamp_ns': first_ns, 'last_timestamp_ns': last_ns, 'timestamp_source': timestamp_source,
            **({'source_capture_average_fps': (count-1)*1e9/(last_ns-first_ns)} if count > 1 else {}),
            'calibration': calibration, 'original_calibration': source.calibration,
            'rectification': rectification.proof if rectification else {'enabled': False},
            'crop_applied': False, 'resize_applied': False, 'input_mirrored': False,
            'selected_hands': list(config.selected_hands), 'hand_observed_frame_counts': hand_counts,
            'hand_identity_policy': ('Timestamp-aware trajectory association; SDK side is soft evidence, image left/right is a weak bootstrap cue. No pixel prediction or filling.'
                if trajectory_identity else 'Explicit SDK handedness classification; nearest wrist resolves duplicate same-side candidates. No side guessing or automatic mirroring.'),
            'all_sdk_candidates_preserved': True,
            'identity_mode': 'trajectory' if trajectory_identity else 'sdk',
            'detector_image_space': detector_image_space,
            'observation_image_space': observation_image_space,
            'image_domain': {'detector_input': detector_image_space,
                'sdk_candidates': detector_image_space, 'normalized_landmarks': detector_image_space,
                'raw_keypoints': detector_image_space, 'keypoints': observation_image_space,
                'point_valid_mask': observation_image_space,
                'calibration': observation_image_space},
            'point_transform': (point_rectifier.metadata if point_rectifier else
                {'enabled': False, 'reason': 'Detector and observation pixels share the same image domain.'}),
            'coordinate_semantics': ('SDK normalized xy is multiplied exactly once by native W/H into raw_keypoints in the original detector image. Only accepted current2Dpoints are undistorted into keypoints with the stored new_K; raw availability and point-transform validity are intersected. SDK candidates, normalized landmarks and diagnostic depth are unchanged; missing/invalid coordinates are null, never clipped or filled.'
                if point_rectifier else 'SDK normalized xy multiplied exactly once by the processed full image W/H; missing/invalid coordinates are null, never clipped or filled.'),
            'score_semantics': 'scores are null because MediaPipe has no per-point confidence; handedness_score is classification only.',
            'depth_semantics': 'relative_z_normalized and world_landmarks_m_diagnostic are model outputs, not calibrated camera translation or measured depth.',
            'provenance': detector.provenance if detector else {'mediapipe_enabled': False},
            'config': config.to_dict(), 'elapsed_s': time.perf_counter()-started,
            'streaming': {'all_frames_in_memory': False, 'format': 'JSONL', 'one_row_per_native_capture': True}}
        manifest_path.write_text(json.dumps(json_safe(manifest), indent=2, allow_nan=False), encoding='utf-8')
        _write_progress(progress_path, frames_processed=count, total_frames=total, started=started, complete=True)
        LOG.info('Completed %s: %s native frames, observed hands=%s', source.camera_id, count, hand_counts)
        return manifest_path
    finally:
        frames.close()
        if detector is not None:
            detector.close()
        if progress_bar is not None:
            progress_bar.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-json', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-frames', type=int)
    parser.add_argument('--no-progress', action='store_true')
    parser.add_argument('--progress-position', type=int, default=0)
    args = parser.parse_args(argv)
    source = VideoSource.from_dict(json.loads(args.source_json.read_text(encoding='utf-8')))
    config = load_config(args.config)
    log_dir = args.output/source.camera_id
    log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s: %(message)s',
        handlers=[logging.FileHandler(log_dir/'worker.log', encoding='utf-8'), logging.StreamHandler()], force=True)
    try:
        manifest = extract_camera(source, config, args.output, max_frames=args.max_frames,
            progress=not args.no_progress, position=args.progress_position)
    except Exception:
        LOG.exception('Camera worker failed: %s', source.camera_id)
        raise
    LOG.info('Manifest ready: %s', manifest.resolve())


if __name__ == '__main__':
    main()
