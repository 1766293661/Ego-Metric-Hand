"""Metric tabletop estimates from explicitly reviewed ruler correspondences.

No ruler detection, anatomical bone measurement or camera calibration is
inferred here. A planar homography applies only to the reference plane;
hands above it and uncalibrated lens distortion remain measurement errors.
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import numpy as np


def _points(value, name):
    points = np.asarray(value, np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError(f'{name} must contain finite2D points')
    return points


def project_to_plane(homography, image_points):
    """Project a finite convex point set, rejecting a horizon through it."""
    H = np.asarray(homography, np.float64)
    points = _points(image_points, 'image_points')
    if H.shape != (3, 3) or not np.isfinite(H).all() or np.linalg.matrix_rank(H) != 3:
        raise ValueError('Expected a finite invertible3x3plane homography')
    H = H/np.max(np.abs(H))
    homogeneous = np.c_[points, np.ones(len(points))]@H.T
    denominators = homogeneous[:, 2]
    if len(points) and (np.any(np.abs(denominators) < 1e-10)
            or not ((denominators > 0).all() or (denominators < 0).all())):
        raise ValueError('Plane homography horizon crosses the requested point convex hull')
    result = homogeneous[:, :2]/denominators[:, None]
    if not np.isfinite(result).all():
        raise ValueError('Plane projection returned nonfinite coordinates')
    return result


def fit_plane_homography(image_points, plane_points_mm):
    """Fit reviewed noncollinear image/metric pairs; no RANSAC guide guessing."""
    import cv2
    image = _points(image_points, 'image_points')
    plane = _points(plane_points_mm, 'plane_points_mm')
    if image.shape != plane.shape or len(image) < 4:
        raise ValueError('At least4matching noncollinear image/metric correspondences are required')
    for points, name in ((image, 'Image'), (plane, 'Metric')):
        if np.linalg.matrix_rank(points-points.mean(0), tol=1e-9) < 2:
            raise ValueError(f'{name} ruler guides are collinear; one row of ticks cannot determine a metric plane')
        if len(np.unique(points, axis=0)) != len(points):
            raise ValueError(f'{name} ruler guides contain repeated points')
    normalized = []
    for points in (image, plane):
        centered = points-points.mean(0)
        normalized.append(centered/np.sqrt(np.mean(np.sum(centered**2, axis=1))))
    design = []
    for (x, y), (u, v) in zip(*normalized):
        design.extend(([x, y, 1., 0., 0., 0., -u*x, -u*y, -u],
                       [0., 0., 0., x, y, 1., -v*x, -v*y, -v]))
    if np.linalg.matrix_rank(np.asarray(design), tol=1e-10) < 8:
        raise ValueError('Ruler point arrangement is degenerate; it does not supply8independent homography constraints')
    H, _ = cv2.findHomography(image, plane, method=0)
    if H is None or not np.isfinite(H).all() or np.linalg.matrix_rank(H) != 3:
        raise ValueError('Reviewed ruler points do not determine an invertible plane homography')
    project_to_plane(H, image)
    project_to_plane(np.linalg.inv(H), plane)
    return H/H[2, 2] if abs(H[2, 2]) > 1e-12 else H/np.linalg.norm(H)


def derive_mcp_width(homography, keypoints, point_valid_mask):
    """Return the MCP5–MCP17 tabletop-plane distance, or None if unobserved."""
    points = np.asarray(keypoints, np.float64)
    valid = np.asarray(point_valid_mask, bool)
    if points.shape != (21, 2) or valid.shape != (21,):
        raise ValueError('Hand measurement requires21pixel points and21validity flags')
    if not valid[[5, 17]].all() or not np.isfinite(points[[5, 17]]).all():
        return None
    # Check the whole available hand hull, rather than accepting an anchor on
    # one side of a projective horizon while other observed fingers cross it.
    available = valid & np.isfinite(points).all(-1)
    project_to_plane(homography, points[available])
    metric = project_to_plane(homography, points[[5, 17]])
    width = float(np.linalg.norm(metric[1]-metric[0]))
    if not np.isfinite(width) or width <= 0:
        raise ValueError('Measured MCP width must be finite and positive')
    return width


def aggregate_widths(records):
    """Use a median; report spread without treating repeated views as truth."""
    kept = []
    for record in records:
        width = record.get('width_mm')
        if width is None:
            continue
        if not np.isfinite(width) or width <= 0:
            raise ValueError('Width aggregation requires finite positive measurements')
        kept.append(dict(record))
    if not kept:
        return {'median_mm': None, 'mad_mm': None, 'min_mm': None, 'max_mm': None,
            'count': 0, 'records': [], 'physical_bone_lengths_verified': False}
    widths = np.asarray([row['width_mm'] for row in kept], np.float64)
    median = float(np.median(widths))
    return {'median_mm': median, 'mad_mm': float(np.median(abs(widths-median))),
        'min_mm': float(widths.min()), 'max_mm': float(widths.max()), 'count': len(kept),
        'records': kept, 'measurement': 'MCP5-to-MCP17 tabletop-plane landmark distance',
        'physical_bone_lengths_verified': False,
        'limits': ['Median is robust to isolated observations, not systematic plane/lens/landmark bias.',
            'Repeated images are correlated and do not make this a confidence interval.']}


def measure_mcp_widths(frame_observations: Sequence[dict],
                       geometry_by_image: Mapping[str, dict], selected_hands):
    """Measure current SDK outputs using each image's reviewed geometry.

    Frame rows: ``{file, hands:{side:{keypoints,point_valid_mask,...}}}``.
    Geometry values are plane objects with ``manually_reviewed``,
    ``image_points`` and ``plane_points_mm``. A whole image record containing
    ``plane`` is accepted too. Images without guides are beta-only.
    """
    sides = tuple(selected_hands)
    if not sides or set(sides)-{'right', 'left'}:
        raise ValueError('Select explicit right/left hands for measurement')
    records = {side: [] for side in sides}
    for frame in frame_observations:
        name = frame.get('file') or Path(frame['image_path']).name
        geometry = geometry_by_image.get(name) or geometry_by_image.get(frame.get('image_path'))
        if not geometry:
            continue
        plane = geometry.get('plane', geometry)
        if not plane.get('manually_reviewed'):
            raise ValueError(f'{name}: ruler geometry requires an explicit manual review flag')
        if plane.get('coplanarity_assumed') is False:
            raise ValueError(f'{name}: a ruler outside the hand reference plane cannot supply this homography')
        if plane.get('source_sha256') and plane['source_sha256'] != frame.get('source_sha256'):
            raise ValueError(f'{name}: reviewed ruler guides belong to different source image bytes')
        if plane.get('resolution') and list(plane['resolution']) != list(frame.get('resolution', [])):
            raise ValueError(f'{name}: reviewed ruler guide resolution differs from the detected image')
        H = fit_plane_homography(plane['image_points'], plane['plane_points_mm'])
        for side in sides:
            hand = frame.get('hands', {}).get(side)
            if hand is None or not hand.get('hand_detected', hand.get('detected', True)):
                continue
            width = derive_mcp_width(H, hand['keypoints'], hand['point_valid_mask'])
            if width is not None:
                records[side].append({'image': name, 'width_mm': width,
                    'ruler_width_mm': plane.get('ruler_width_mm'),
                    'width_assumption_pending_confirmation': bool(plane.get('width_assumption_pending_confirmation', False)),
                    'metric_status': 'provisional' if plane.get('width_assumption_pending_confirmation', False) else 'reference_plane_estimate'})
    results = {side: aggregate_widths(rows) for side, rows in records.items()}
    for value in results.values():
        value['width_assumption_pending_confirmation'] = any(row.get('width_assumption_pending_confirmation') for row in value['records'])
    return results
