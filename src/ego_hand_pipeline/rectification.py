"""Same-size Brown/fisheye undistortion with unchanged physical camera axes."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import copy

from .config import RectificationConfig
from .data_loader import canonical_distortion_model


@dataclass
class RectificationMaps:
    map_x: Any
    map_y: Any
    valid_mask: Any
    calibration: dict[str, Any]
    original_calibration: dict[str, Any]
    proof: dict[str, Any]

    def apply(self, image):
        import cv2
        if list(image.shape[1::-1]) != self.calibration['resolution']:
            raise ValueError('Image dimensions disagree with the fixed remap')
        if self.map_x is None:
            return image
        return cv2.remap(image, self.map_x, self.map_y, cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def _maps(K, D, Q, new_K, size, model):
    import cv2
    import numpy as np
    if model == 'equidistant':
        x, y = cv2.fisheye.initUndistortRectifyMap(K, D, Q, new_K, tuple(size), cv2.CV_32FC1)
    elif model == 'opencv':
        x, y = cv2.initUndistortRectifyMap(K, D, Q, new_K, tuple(size), cv2.CV_32FC1)
    else:
        raise ValueError('Unsupported remap model')
    w, h = size
    valid = np.isfinite(x) & np.isfinite(y) & (x >= 0) & (x < w-1) & (y >= 0) & (y < h-1)
    return x, y, valid


def prepare_rectification(calibration: dict[str, Any], config: RectificationConfig,
                          camera_id: str) -> RectificationMaps:
    """Undistort once without rotating any camera or changing its extrinsics.

    Every candidate is checked with the real OpenCV map, including interior
    pixels. No image is cropped or resized and no optical detail is invented.
    """
    import cv2
    import numpy as np
    config.validate()
    original = copy.deepcopy(calibration)
    model = canonical_distortion_model(original.get('distortion_model', 'none'))
    size = original.get('resolution')
    if size is None or len(size) != 2 or min(size) < 2:
        raise ValueError('Calibrated image resolution is required for rectification')
    w, h = map(int, size)
    K = np.asarray(original['K'], np.float64)
    D = np.asarray(original.get('D', original.get('distortion', [0.]*4)), np.float64).reshape(-1)
    T = np.asarray(original.get('T_camera_reference', original.get('T_camera_stereo_left')), np.float64)
    lengths = (4,) if model == 'equidistant' else (4, 5, 8, 12, 14) if model == 'opencv' else (0, 4)
    if K.shape != (3, 3) or len(D) not in lengths or T.shape != (4, 4) or not all(np.isfinite(v).all() for v in (K, D, T)):
        raise ValueError('Finite K[3,3], model-appropriate D and T[4,4] are required')
    if K[0, 0] <= 0 or K[1, 1] <= 0 or not np.allclose(K[2], [0, 0, 1]):
        raise ValueError('Camera K must have positive focal lengths and homogeneous last row')
    if (not np.allclose(T[3], [0., 0., 0., 1.], atol=1e-10)
            or not np.allclose(T[:3, :3].T@T[:3, :3], np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(T[:3, :3]), 1., atol=1e-6)):
        raise ValueError('Camera extrinsics must contain a rigid homogeneous transform')
    if model == 'none':
        if np.any(D):
            raise ValueError('Undistorted pinhole camera must have zero D')
        processed = {**original, 'D': [0.]*4, 'distortion': [0.]*4,
            'T_camera_reference': T.tolist(), 'T_camera_stereo_left': T.tolist(),
            'projection_kind': 1, 'camera_model': 'pinhole', 'distortion_model': 'none'}
        proof = {'resolution': [w, h], 'crop_xyxy': [0, 0, w, h],
            'crop_applied': False, 'resize_applied': False, 'strict_valid_mask_all_true': True,
            'valid_sampling_fraction': 1., 'artificial_border_pixels': 0,
            'R_rectification': np.eye(3).tolist(), 'pitch_down_deg': 0.,
            'geometry_policy': 'undistort_only/v1; physical camera axes and extrinsics unchanged',
            'image_operation': 'identity: input camera already has zero distortion',
            'white_source_remap_min': 255, 'white_source_remap_max': 255}
        return RectificationMaps(None, None, np.ones((h, w), bool), processed, original, proof)
    settings = config.cameras.get(camera_id, {})
    if settings.get('distortion_model') and canonical_distortion_model(settings['distortion_model']) != model:
        settings = {}
    requested = settings.get('horizontal_fov_deg')
    fov = float(requested) if requested is not None else None
    cx, cy = float(settings.get('principal_x', w/2)), float(settings.get('principal_y', h/2))
    if not (0 < cx < w and 0 < cy < h):
        raise ValueError('Principal point must remain inside the output image')
    Q = np.eye(3, dtype=np.float64)
    optimal_roi = None
    if model == 'opencv':
        new_K, roi = cv2.getOptimalNewCameraMatrix(K, D, (w, h), alpha=0., newImgSize=(w, h))
        optimal_roi = list(map(int, roi))
        new_k_source = 'cv2.getOptimalNewCameraMatrix(alpha=0); ROI is recorded but never cropped'
        initial_K = new_K.copy()
    else:
        # A lens model, never an m0N identifier, determines the new intrinsics.
        # An unusable OpenCV estimate falls back to the measured physical K;
        # the complete map is still checked before accepting that candidate.
        initial_K = K.copy()
        new_k_source = 'physical K fallback; full-domain map validation'
        try:
            estimated = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
                K, D, (w, h), Q, balance=0., new_size=(w, h), fov_scale=1.)
            if (np.isfinite(estimated).all() and estimated[0, 0] > 0 and estimated[1, 1] > 0
                    and 0 < estimated[0, 2] < w and 0 < estimated[1, 2] < h):
                initial_K = estimated
                new_k_source = 'cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(R=identity,balance=0); full-domain map validation'
        except cv2.error:
            pass
    if fov is not None:
        focal = .5*w/np.tan(.5*np.deg2rad(fov))
        initial_K = np.asarray([[focal, 0., cx], [0., focal, cy], [0., 0., 1.]])
        new_k_source += '; explicit horizontal_fov_deg overrides focal length'
    if 'principal_x' in settings:
        initial_K[0, 2] = cx
    if 'principal_y' in settings:
        initial_K[1, 2] = cy
    if not np.isfinite(initial_K).all() or initial_K[0, 0] <= 0 or initial_K[1, 1] <= 0:
        raise ValueError('Invalid virtual camera matrix from calibration')
    for attempt in range(240):
        new_K = initial_K.copy()
        # balance=0 can leave a handful of bilinear donors outside the image.
        # Start with tiny adjustments, then grow only if the full map needs it.
        zoom = 1. if attempt == 0 else 1.001*1.01**(attempt-1)
        new_K[0, 0] *= zoom
        new_K[1, 1] *= zoom
        x, y, valid = _maps(K, D, Q, new_K, [w, h], model)
        if valid.all():
            break
    else:
        raise ValueError('Failed to construct a full-support undistortion map with physical axes unchanged')
    white = cv2.remap(np.full((h, w), 255, np.uint8), x, y, cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    if not np.all(white == 255):
        raise ValueError('Actual remap samples an artificial constant border')
    processed = {**original, 'K': new_K.tolist(), 'D': [0.]*4, 'distortion': [0.]*4,
        'T_camera_reference': copy.deepcopy(original.get('T_camera_reference', original.get('T_camera_stereo_left'))),
        'T_camera_stereo_left': copy.deepcopy(original.get('T_camera_stereo_left', original.get('T_camera_reference'))),
        'resolution': [w, h], 'distortion_model': 'none', 'camera_model': 'pinhole', 'projection_kind': 1}
    proof = {'resolution': [w, h], 'crop_xyxy': [0, 0, w, h], 'crop_applied': False,
        'resize_applied': False, 'strict_valid_mask_all_true': True, 'valid_sampling_fraction': 1.,
        'artificial_border_pixels': 0, 'white_source_remap_min': int(white.min()),
        'white_source_remap_max': int(white.max()), 'R_rectification': Q.tolist(),
        'pitch_down_deg': 0., 'requested_horizontal_fov_deg': requested,
        'geometry_policy': 'undistort_only/v1; physical camera axes and extrinsics unchanged',
        'new_focal_scale_for_full_support': zoom,
        'horizontal_fov_deg': float(np.rad2deg(np.arctan(new_K[0, 2]/new_K[0, 0])+np.arctan((w-new_K[0, 2])/new_K[0, 0]))),
        'geometry_only_fov_reduction_steps': attempt, 'new_K': new_K.tolist(),
        'new_K_source': new_k_source, 'optimal_roi_not_applied': optimal_roi,
        'source_distortion_model': model,
        'map_function': 'cv2.fisheye.initUndistortRectifyMap' if model == 'equidistant' else 'cv2.initUndistortRectifyMap',
        'image_operation': ('cv2.fisheye.initUndistortRectifyMap' if model == 'equidistant' else 'cv2.initUndistortRectifyMap')+' + cv2.remap; no slice or resize',
        'field_of_view_limit': 'Same image dimensions do not preserve every original fisheye ray.'}
    return RectificationMaps(x, y, valid, processed, original, proof)


def enhance_frame(image, config):
    """Optional photometric transform; dimensions and camera rays do not change."""
    if not config.enabled:
        return image
    import cv2
    import numpy as np
    config.validate()
    result = image.copy()
    if config.gamma != 1:
        lut = np.rint(255*(np.arange(256)/255.)**config.gamma).clip(0, 255).astype(np.uint8)
        result = cv2.LUT(result, lut)
    if config.contrast != 1 or config.brightness:
        # Saturation, not convertScaleAbs: negative brightness must not reflect.
        result = np.clip(result.astype(np.float32)*config.contrast+config.brightness, 0, 255).astype(np.uint8)
    if config.clahe_enabled:
        lab = cv2.cvtColor(result, cv2.COLOR_BGR2LAB)
        clahe = cv2.createCLAHE(config.clahe_clip_limit,
            (config.clahe_tile_grid_size, config.clahe_tile_grid_size))
        lab[..., 0] = clahe.apply(lab[..., 0])
        result = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return result
