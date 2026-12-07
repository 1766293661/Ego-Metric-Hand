"""Native video/timestamp generators and calibrated source discovery."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from fractions import Fraction
import json
import math
from pathlib import Path
import re
from typing import Any, Iterator

from .config import normalize_camera_id


DEFAULT_MAPPING = {'m00': 'fisheye_right', 'm01': 'stereo_right',
    'm02': 'stereo_left', 'm03': 'fisheye_center', 'm04': 'fisheye_left'}


def canonical_distortion_model(value: str) -> str:
    name = str(value).lower().strip().replace('-', '_')
    if name in ('equidistant', 'fisheye'):
        return 'equidistant'
    if name in ('opencv', 'plumb_bob', 'radtan', 'brown_conrady', 'brown', 'radial_tangential'):
        return 'opencv'
    if name in ('none', 'undistorted'):
        return 'none'
    raise ValueError(f'Unsupported distortion model {value!r}')


@dataclass
class VideoSource:
    video_path: str
    camera_id: str
    timestamps_path: str | None = None
    calibration: dict[str, Any] | None = None
    session_id: str | None = None

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, value):
        return cls(**value)


@dataclass
class FramePacket:
    frame_index: int
    timestamp_ns: int
    image_bgr: Any
    timestamp_source: str


def load_camera_calibration(path: str | Path, camera_id: str,
                            mapping: dict[str, str] | None = None) -> dict[str, Any]:
    path = Path(path)
    source = json.loads(path.read_text(encoding='utf-8'))
    camera_id = normalize_camera_id(camera_id)
    label = (mapping or DEFAULT_MAPPING).get(camera_id, camera_id)
    structured = isinstance(source.get('cameras'), dict)
    camera = source.get('cameras', {}).get(label)
    if camera is None:
        camera = source.get('cameras', {}).get(camera_id)
    if camera is None and ('K' in source or 'intrinsics' in source):
        camera = source
    if camera is None:
        raise ValueError(f'Calibration {path} contains no camera {camera_id}/{label}')
    # A structured file keyed by the public camera ID takes precedence over
    # the historical device-name mapping in all metadata and reference checks.
    if camera is source.get('cameras', {}).get(camera_id):
        label = camera_id
    if 'K' in camera:
        K = camera['K']
    else:
        fx, fy, cx, cy = camera['intrinsics']
        K = [[fx, 0., cx], [0., fy, cy], [0., 0., 1.]]
    D = camera.get('D', camera.get('distortion', camera.get('distortion_coeffs', [])))
    T = camera.get('T_camera_reference', camera.get('T_camera_stereo_left'))
    frame_assumption = None
    if T is None:
        declared_reference = source.get('reference_camera')
        if declared_reference not in (label, camera_id):
            if structured or declared_reference is not None:
                raise ValueError(f'Camera {label} has no extrinsics and is not the explicitly declared reference_camera')
            frame_assumption = 'Single-camera K-only calibration defines its own camera coordinate frame; cannot supply multiview extrinsics.'
        T = [[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.], [0., 0., 0., 1.]]
    import numpy as np
    intrinsics, transform = np.asarray(K, float), np.asarray(T, float)
    if (intrinsics.shape != (3, 3) or not np.isfinite(intrinsics).all()
            or intrinsics[0, 0] <= 0 or intrinsics[1, 1] <= 0
            or not np.allclose(intrinsics[2], [0., 0., 1.], atol=1e-12, rtol=0)):
        raise ValueError('Camera K must be a finite3x3 intrinsic matrix with positive focal lengths')
    if (transform.shape != (4, 4) or not np.isfinite(transform).all()
            or not np.allclose(transform[3], [0., 0., 0., 1.], atol=1e-10, rtol=0)
            or not np.allclose(transform[:3, :3].T@transform[:3, :3], np.eye(3), atol=1e-6, rtol=0)
            or not np.isclose(np.linalg.det(transform[:3, :3]), 1., atol=1e-6)):
        raise ValueError('Camera T_camera_reference must be a finite rigid4x4 transform')
    if not np.isfinite(np.asarray(D, float)).all():
        raise ValueError('Camera distortion coefficients must be finite')
    resolution = camera.get('resolution', source.get('resolution'))
    if resolution is not None and (len(resolution) != 2 or any(
            isinstance(n, bool) or not isinstance(n, int) or n < 2 for n in resolution)):
        raise ValueError('Camera resolution must be [width,height] in positive integer pixels')
    unit = camera.get('translation_unit', source.get('translation_unit', 'm'))
    if unit != 'm':
        raise ValueError('Calibration translation_unit must be m; convert extrinsics explicitly before loading')
    declared_model = camera.get('distortion_model')
    if declared_model is None:
        if str(camera.get('camera_model', '')).lower() == 'fisheye':
            declared_model = 'fisheye'
        elif any(float(value) != 0 for value in D):
            raise ValueError('Nonzero distortion coefficients need an explicit distortion_model; four coefficients do not identify fisheye versus Brown')
        else:
            declared_model = 'none'
    model = canonical_distortion_model(declared_model)
    if model == 'equidistant' and len(D) != 4:
        raise ValueError('Equidistant/fisheye calibration requires exactly4distortion coefficients')
    if model == 'opencv' and len(D) not in (4, 5, 8, 12, 14):
        raise ValueError('OpenCV Brown calibration requires4,5,8,12or14distortion coefficients')
    if model == 'none':
        if any(float(value) != 0 for value in D):
            raise ValueError('distortion_model=none requires zero coefficients')
        D = [0.]*4
    declared_reference = camera.get('reference_camera', source.get('reference_camera'))
    if declared_reference is None:
        declared_reference = label if frame_assumption else ('stereo_left' if label in DEFAULT_MAPPING.values() else None)
    reverse_mapping = {name: cam for cam, name in (mapping or DEFAULT_MAPPING).items()}
    reference = reverse_mapping.get(declared_reference, declared_reference)
    return {'K': K, 'D': D, 'distortion': D, 'T_camera_reference': T,
        'T_camera_stereo_left': T, 'resolution': resolution,
        'distortion_model': model, 'source_distortion_model': declared_model,
        'camera_model': camera.get('camera_model', 'pinhole'),
        'projection_kind': 0 if model == 'equidistant' else 2 if model == 'opencv' else 1,
        'reference_camera': reference,
        'translation_unit': unit, 'extrinsics_assumption': frame_assumption,
        'calibration_camera_label': label, 'source': str(path.resolve()),
        'mapping': mapping or DEFAULT_MAPPING, 'mapping_empirically_inferred': mapping is None and label != camera_id}


def discover_sources(input_path: str | Path, camera_ids=('m01', 'm02', 'm03'),
        calibration_path: str | Path | None = None,
        camera_mapping_path: str | Path | None = None) -> list[VideoSource]:
    path = Path(input_path).resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    cameras = tuple(normalize_camera_id(c) for c in camera_ids)
    mapping = None
    if camera_mapping_path:
        data = json.loads(Path(camera_mapping_path).read_text(encoding='utf-8'))
        mapping = data.get('mapping', data)
    if path.is_file():
        match = re.search(r'(?<![a-z0-9])m0?[0-4](?![a-z0-9])', path.stem, re.I)
        inferred = normalize_camera_id(match.group()) if match else None
        if len(cameras) == 1:
            camera = cameras[0]
            if inferred is not None and inferred != camera:
                raise ValueError(f'Explicit camera {camera} conflicts with video filename camera {inferred}; choose the correct calibrated camera')
        else:
            camera = inferred or cameras[0]
            if camera not in cameras:
                raise ValueError(f'Filename camera {camera} is not in the selected camera list')
        files = [(camera, path)]
        session = path.parent.parent.parent if path.parent.parent.name == 'camera' else path.parent
    else:
        session = path
        files = []
        for camera in cameras:
            candidates = [path/'camera'/camera/(camera+'.mp4'), path/camera/(camera+'.mp4'), path/(camera+'.mp4')]
            video = next((p for p in candidates if p.is_file()), None)
            if video is not None:
                files.append((camera, video))
        if not files:
            raise FileNotFoundError(f'No requested camera videos under {path}')
    calibration_candidates = [session/'calibration.json', session/'cameras.json',
                              session/'Sensor parameters/calibration-parameters.json']
    if path.is_file():
        calibration_candidates.insert(0, path.with_suffix('.calibration.json'))
    calpath = (Path(calibration_path) if calibration_path else
               next((p for p in calibration_candidates if p.is_file()), calibration_candidates[0]))
    sources = []
    for camera, video in files:
        timestamp_candidates = [video.with_name(camera+'_color.txt'), video.with_suffix('.txt')]
        timestamps = next((p for p in timestamp_candidates if p.is_file()), None)
        calibration = load_camera_calibration(calpath, camera, mapping) if calpath.is_file() else None
        if len(files) > 1 and calibration and calibration.get('extrinsics_assumption'):
            raise ValueError('A single-camera K-only calibration cannot define extrinsics for multiple camera streams')
        if len(cameras) == 1 and calibration:
            # A mono result is expressed in the selected camera's own axes.
            # This changes the reference frame only, never image pixels/K/D.
            import numpy as np
            previous = calibration['T_camera_reference']
            calibration.update(T_camera_reference=np.eye(4).tolist(),
                T_camera_stereo_left=np.eye(4).tolist(), reference_camera=camera,
                source_T_camera_reference=previous, coordinate_frame_policy='selected_monocular_camera')
        sources.append(VideoSource(str(video), camera, str(timestamps) if timestamps else None,
            calibration, session.name))
    return sources


def _timestamp(line: str) -> int:
    values = line.strip().replace(',', ' ').split()
    if not values:
        raise ValueError('Empty capture timestamp line')
    # Ego files contain one exact integer nanosecond timestamp per line. An
    # optional leading frame index is accepted without floating-point parsing.
    value = int(values[-1])
    if value < 0:
        raise ValueError('Capture timestamp must be nonnegative')
    return value


def iter_video_frames(source: VideoSource, *, start_frame: int = 0,
                      max_frames: int | None = None) -> Iterator[FramePacket]:
    """Decode one frame at a time; close() always releases capture and TXT.

    No frame cache or image-list is constructed. Each capture consumes exactly
    one TXT timestamp; natural EOF detects too few/too many capture times.
    """
    import cv2
    if start_frame < 0 or (max_frames is not None and max_frames < 1):
        raise ValueError('start_frame must be nonnegative and max_frames positive')
    capture = cv2.VideoCapture(str(source.video_path))
    timestamps = None
    try:
        if not capture.isOpened():
            raise RuntimeError(f'Cannot open video {source.video_path}')
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if source.timestamps_path:
            timestamps = Path(source.timestamps_path).open('r', encoding='utf-8-sig')
            origin = 'capture_txt_nanoseconds'
        else:
            if not math.isfinite(fps) or fps <= 0:
                raise ValueError('Video has no capture timestamps and no valid FPS fallback')
            rate = Fraction(str(fps)).limit_denominator(1_000_000)
            origin = 'video_fps_fallback_not_hardware_capture'
        previous, emitted, index, dimensions = None, 0, 0, None
        while True:
            ok, image = capture.read()
            if not ok:
                if timestamps is not None and timestamps.readline():
                    raise ValueError(f'Capture timestamps outlast decoded video at frame{index}')
                break
            height, width = image.shape[:2]
            if dimensions is None:
                dimensions = [width, height]
            if dimensions != [width, height]:
                raise ValueError(f'Video dimensions changed at frame{index}')
            expected = (source.calibration or {}).get('resolution')
            if expected is not None and list(expected) != [width, height]:
                raise ValueError(f'Frame{index} dimensions disagree with calibrated image size')
            if timestamps is not None:
                line = timestamps.readline()
                if not line:
                    raise ValueError(f'Video outlasts capture timestamps at frame{index}')
                stamp = _timestamp(line)
            else:
                stamp = index*1_000_000_000*rate.denominator//rate.numerator
            if previous is not None and stamp <= previous:
                raise ValueError(f'Nonmonotonic native timestamp at frame{index}')
            previous = stamp
            if index >= start_frame:
                yield FramePacket(index, stamp, image, origin)
                emitted += 1
                if max_frames is not None and emitted >= max_frames:
                    break
            index += 1
    finally:
        capture.release()
        if timestamps is not None:
            timestamps.close()
