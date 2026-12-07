"""Conditional metric uncertainty of a triangulated point.

The projection Jacobian propagates an explicit pixel-noise assumption through
the calibrated cameras. This is not a detector confidence or ground-truth
accuracy estimate: wrong correspondences, correlated errors and camera
calibration uncertainty can remain invisible to this calculation.
"""
from __future__ import annotations

from itertools import combinations

import cv2
import numpy as np


def _project(point, K, D, R, t, kind):
    camera = R@point+t
    if not np.isfinite(camera).all() or camera[2] <= .01:
        return None
    if kind == 1:
        value = K@camera
        return value[:2]/value[2]
    function = cv2.fisheye.projectPoints if kind == 0 else cv2.projectPoints
    try:
        value = function(camera.reshape(1, 1, 3), np.zeros(3), np.zeros(3), K, D)[0].reshape(2)
    except cv2.error:
        return None
    return value if np.isfinite(value).all() else None


def _jacobian(point, K, D, R, t, kind):
    """Derivatives in pixels/metre in the physical reference coordinates."""
    camera = R@point+t
    if kind == 1:
        homogeneous = K@camera
        return ((K[:2]*homogeneous[2]-homogeneous[:2, None]*K[2])
                / homogeneous[2]**2)@R
    step = max(1e-6, float(np.linalg.norm(camera))*1e-5)
    columns = []
    for axis in np.eye(3)*step:
        plus = _project(point+axis, K, D, R, t, kind)
        minus = _project(point-axis, K, D, R, t, kind)
        if plus is None or minus is None:
            return None
        columns.append((plus-minus)/(2*step))
    return np.stack(columns, axis=1)


def estimate_triangulation_uncertainty(point, data, views, *, pixel_sigma_px=1.,
                                       reference_view=None):
    """Return JSON-safe point uncertainty and a heuristic depth reliability.

    ``data`` contains ``K[V,3,3]``, ``D[V,...]``, ``R[V,3,3]``, ``t[V,3]``
    and ``projection_kind[V]`` (0 equidistant, 1 pinhole, 2 Brown/OpenCV).
    Optional ``observed_pixels[V,2]`` must hold the current point's actual
    pixel observations. Their robust RMS residual raises the assumed noise
    floor; missing observations are not filled. Callers choose inlier views.

    Pixel sigma is per image coordinate, independent between cameras, and is
    never below one pixel. It may be scalar or one value per camera. The
    returned covariance is in reference coordinates, in square metres.
    ``reference_view`` chooses the camera optical axis for depth uncertainty;
    None uses the reference coordinate Z axis. Reliability is 1 for relative
    depth sigma <= 5%, linearly decreases to 0 at 25%, and is not a probability.
    Degenerate or unsupported geometry returns ``supported=False`` rather
    than a finite pseudoinverse along an unobservable direction.
    """
    result = {
        'supported': False, 'covariance_m2': None, 'depth_m': None,
        'depth_sigma_m': None, 'relative_depth_sigma': None,
        'depth_reliability': 0., 'parallax_deg': None,
        'assumed_pixel_sigma_px': None, 'residual_noise_proxy_px': None,
        'conditional_uncertainty': True,
        'method': 'First-order inverse projection information with independent pixel noise.',
        'reliability_semantics': 'Heuristic blending strength, not a calibrated probability.',
        'noise_semantics': 'Per-coordinate pixel sigma; minimum 1px; SDK handedness is not localization confidence.',
        'parallax_convention': 'Largest acute angle between point sightlines, in degrees.',
        'limitations': [
            'Conditional on the supplied camera calibration and selected correspondences being correct.',
            'Correlated landmark bias and wrong epipolar-consistent matches may have low residual.',
            'Camera parameter uncertainty and anatomical landmark ambiguity are not propagated.'],
    }
    def unsupported(reason):
        result['reason'] = reason
        return result

    point = np.asarray(point, float)
    if point.shape != (3,) or not np.isfinite(point).all():
        return unsupported('Point is not a finite reference-coordinate XYZ vector.')
    K, R, t = (np.asarray(data[key], float) for key in ('K', 'R', 't'))
    kind = np.asarray(data['projection_kind'])
    if K.ndim != 3:
        raise ValueError('Camera K must have shape[V,3,3]')
    count = len(K)
    if K.shape != (count, 3, 3) or R.shape != (count, 3, 3) or t.shape != (count, 3) or kind.shape != (count,):
        raise ValueError('Camera K/R/t/projection_kind dimensions disagree')
    selected = list(views)
    if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer))
           or not 0 <= v < count for v in selected):
        raise ValueError('Views must contain camera indices')
    if len(set(selected)) != len(selected):
        raise ValueError('Views must not contain duplicate cameras')
    if len(selected) < 2:
        return unsupported('At least two distinct camera views are required.')
    if reference_view is not None and (isinstance(reference_view, (bool, np.bool_))
            or not isinstance(reference_view, (int, np.integer)) or not 0 <= reference_view < count):
        raise ValueError('reference_view must identify a camera')
    check = list(set(selected+([] if reference_view is None else [reference_view])))
    if (not all(np.isfinite(value[check]).all() for value in (K, R, t))
            or not np.allclose(R[check].transpose(0, 2, 1)@R[check], np.eye(3), atol=1e-6, rtol=0)
            or not np.allclose(np.linalg.det(R[check]), 1., atol=1e-6, rtol=0)):
        return unsupported('Selected camera geometry is nonfinite or not rigid.')
    if (not np.isin(kind[selected], [0, 1, 2]).all()
            or np.any(K[check, 0, 0] <= 0) or np.any(K[check, 1, 1] <= 0)
            or not np.allclose(K[check, 2], [0., 0., 1.], atol=1e-12, rtol=0)):
        return unsupported('Selected cameras need supported projection kinds and positive calibrated intrinsics.')
    sigma = np.asarray(pixel_sigma_px, float)
    if sigma.ndim == 0:
        sigma = np.full(count, sigma.item())
    if sigma.shape != (count,) or not np.isfinite(sigma).all() or np.any(sigma <= 0):
        raise ValueError('pixel_sigma_px must be positive and finite, scalar or per camera')
    sigma = np.maximum(sigma, 1.)
    projections, jacobians, bearings = [], [], []
    for view in selected:
        distortion = np.asarray(data['D'][view], float)
        if (not np.isfinite(distortion).all() or (kind[view] == 0 and distortion.size != 4)
                or (kind[view] == 2 and distortion.size not in (4, 5, 8, 12, 14))):
            return unsupported('Selected camera distortion coefficients are invalid.')
        pixel = _project(point, K[view], distortion, R[view], t[view], kind[view])
        if pixel is None:
            return unsupported('Point is behind a selected camera or cannot be projected.')
        J = _jacobian(point, K[view], distortion, R[view], t[view], kind[view])
        if J is None or not np.isfinite(J).all():
            return unsupported('Projection Jacobian is unavailable.')
        projections.append(pixel); jacobians.append(J)
        direction = point+R[view].T@t[view]
        bearings.append(direction/np.linalg.norm(direction))
    observed = data.get('observed_pixels')
    if observed is not None:
        observed = np.asarray(observed, float)
        if observed.shape != (count, 2):
            raise ValueError('observed_pixels must contain one point per camera[V,2]')
        if not np.isfinite(observed[selected]).all():
            return unsupported('A selected view has no finite current pixel observation.')
        squared = np.sum((np.asarray(projections)-observed[selected])**2, axis=-1)/2
        rms = np.sqrt(squared)
        median = np.median(rms)
        mad = np.median(np.abs(rms-median))
        clipped = np.minimum(rms, median+3*max(float(mad), 1.))
        proxy = float(np.sqrt(np.mean(clipped**2)))
        sigma[selected] = np.maximum(sigma[selected], proxy)
        result['residual_noise_proxy_px'] = proxy
    result['assumed_pixel_sigma_px'] = sigma[selected].tolist()
    angles = [np.degrees(np.arccos(np.clip(abs(a@b), 0., 1.))) for a, b in combinations(bearings, 2)]
    result['parallax_deg'] = float(max(angles))
    J = np.concatenate([matrix/sigma[view] for matrix, view in zip(jacobians, selected)], axis=0)
    _, singular, vt = np.linalg.svd(J, full_matrices=False)
    if not np.isfinite(singular).all() or singular[-1] <= max(singular[0]*1e-8, 1e-10):
        return unsupported('Triangulation information is rank deficient or ill conditioned.')
    covariance = (vt.T/singular**2)@vt
    axis = np.array([0., 0., 1.]) if reference_view is None else R[reference_view, 2]
    depth = float(point[2] if reference_view is None else R[reference_view, 2]@point+t[reference_view, 2])
    if not np.isfinite(covariance).all() or depth <= .01:
        return unsupported('Reference depth or metric covariance is unsupported.')
    depth_sigma = float(np.sqrt(max(0., axis@covariance@axis)))
    relative = depth_sigma/depth
    reliability = float(np.clip((.25-relative)/.2, 0., 1.))
    result.update(supported=True, covariance_m2=covariance.tolist(), depth_m=depth,
        depth_sigma_m=depth_sigma, relative_depth_sigma=relative,
        depth_reliability=reliability)
    return result
