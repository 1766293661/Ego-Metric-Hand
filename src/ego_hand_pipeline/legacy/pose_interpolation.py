"""Fill interior MANO pose gaps in 3D without inventing pixel observations.

Translations use a natural cubic spline in seconds. With exactly two anchors,
the natural spline is the unique straight line; extra curvature is unsupported.
Each of the 16 native MANO rotations uses shortest-arc SO(3) SLERP. Neither
method extrapolates before the first or after the last valid source pose.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, Slerp


def interpolate_pose_sequence(timestamps_s, theta, translation_m, valid):
    """Return dense interior poses plus explicit source/interpolation masks.

    ``theta`` is [T,48] absolute native MANO axis-angle radians (root plus
    15 local rotations), not PCA coefficients or a pose delta. A source pose
    requires ``valid`` and finite values in all 51 parameters. Missing edges
    remain NaN. Zero or one source pose cannot define an interpolated interval.
    Original anchors are copied back exactly, including their axis-angle branch.
    This function never accepts or fills 2D keypoints.
    """
    times = np.asarray(timestamps_s, dtype=np.float64)
    poses = np.asarray(theta, dtype=np.float64)
    translations = np.asarray(translation_m, dtype=np.float64)
    source_valid = np.asarray(valid, dtype=bool)
    if times.ndim != 1 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError('timestamps_s must be finite and strictly increasing')
    count = len(times)
    if poses.shape != (count, 48) or translations.shape != (count, 3) or source_valid.shape != (count,):
        raise ValueError('Expected theta[T,48], translation_m[T,3] and valid[T]')
    source_mask = source_valid & np.isfinite(poses).all(axis=1) & np.isfinite(translations).all(axis=1)
    indices = np.flatnonzero(source_mask)
    result_theta = np.full((count, 48), np.nan, dtype=np.float64)
    result_translation = np.full((count, 3), np.nan, dtype=np.float64)
    valid_mask = np.zeros(count, dtype=bool)
    if len(indices) >= 2:
        valid_mask[indices[0]:indices[-1]+1] = True
        anchor_times = times[indices]
        query_times = times[valid_mask]
        result_translation[valid_mask] = CubicSpline(
            anchor_times, translations[indices], axis=0,
            bc_type='natural', extrapolate=False)(query_times)
        anchor_rotations = poses[indices].reshape(-1, 16, 3)
        for joint in range(16):
            rotations = Rotation.from_rotvec(anchor_rotations[:, joint])
            result_theta[valid_mask, joint*3:(joint+1)*3] = Slerp(
                anchor_times, rotations)(query_times).as_rotvec()
    elif len(indices) == 1:
        valid_mask[indices[0]] = True
    # Slerp may choose an equivalent axis-angle branch; preserve source values.
    result_theta[source_mask] = poses[source_mask]
    result_translation[source_mask] = translations[source_mask]
    return {'theta': result_theta, 'translation_m': result_translation,
            'source_mask': source_mask, 'observed_mask': source_mask.copy(),
            'interpolated_mask': valid_mask & ~source_mask, 'valid_mask': valid_mask}
