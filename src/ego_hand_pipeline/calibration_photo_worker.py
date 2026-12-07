"""Official IMAGE-mode SDK worker; isolated from the Python3.10 WiLoR runtime."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path


def detect_photos(request_path, output_path):
    import cv2
    import numpy as np
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    from .extraction import json_safe
    from .tracking import HandAssociator
    from .config import TrackingConfig
    request = json.loads(Path(request_path).read_text(encoding='utf-8'))
    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=request['model_path'], delegate=BaseOptions.Delegate.CPU),
        running_mode=vision.RunningMode.IMAGE, num_hands=2,
        min_hand_detection_confidence=float(request.get('detection_confidence', .3)),
        min_hand_presence_confidence=float(request.get('presence_confidence', .3)))
    detector = vision.HandLandmarker.create_from_options(options)
    associator = HandAssociator(TrackingConfig(enabled=False,
        min_handedness_confidence=float(request.get('handedness_confidence', .5))))
    rows = []
    try:
        for path in request['images']:
            image = cv2.imread(path, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
            if image is None:
                raise ValueError(f'Cannot decode calibration photograph: {path}')
            rgb = np.ascontiguousarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            candidates = []
            for i, landmarks in enumerate(result.hand_landmarks):
                category = max(result.handedness[i], key=lambda item: item.score)
                world = result.hand_world_landmarks[i] if i < len(result.hand_world_landmarks) else []
                candidates.append({'normalized_landmarks': [[p.x, p.y, p.z] for p in landmarks],
                    'handedness_label': category.category_name, 'handedness_score': float(category.score),
                    'world_landmarks_m_diagnostic': [[p.x, p.y, p.z] for p in world]})
            hands = associator.assign(candidates, ('right', 'left'), resolution=list(image.shape[1::-1]))
            rows.append({'file': Path(path).name, 'image_path': path,
                'resolution': list(image.shape[1::-1]),
                'source_sha256': hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                'hands': hands})
            Path(output_path).with_suffix('.progress.json').write_text(
                json.dumps({'processed_images': len(rows), 'total_images': len(request['images'])}), encoding='utf-8')
    finally:
        detector.close()
    manifest = {'images': rows, 'provenance': {'api': 'Official MediaPipe HandLandmarker IMAGE',
        'mediapipe_version': importlib.metadata.version('mediapipe'), 'device': 'CPU',
        'model_path': request['model_path'],
        'model_sha256': hashlib.sha256(Path(request['model_path']).read_bytes()).hexdigest(),
        'per_point_confidence_available': False, 'handedness_is_classification_only': True,
        'input_mirrored': False, 'images_resized': False, 'images_cropped': False,
        'temporal_pixel_filling': False}}
    Path(output_path).write_text(json.dumps(json_safe(manifest), indent=2, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    detect_photos(args.request, args.output)
