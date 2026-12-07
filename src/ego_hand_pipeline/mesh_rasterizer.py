"""Compiled triangle-ROI MANO rasterizer; no decoder, model or GPU state.

The sequential triangle loop gives deterministic self/inter-hand z-buffer
occlusion. Only covered pixels are blended. Import failures leave the caller
free to use the NumPy reference implementation on installations without JIT.
"""
from __future__ import annotations

import numpy as np

try:
    from numba import njit
except ImportError:
    njit = None


JIT_AVAILABLE = njit is not None


def _rasterize(image, triangles, depths, material, hand_ids, hand_count, alpha):
    height, width = image.shape[:2]
    zbuffer = np.full((height, width), np.inf, np.float32)
    owner = np.full((height, width), -1, np.int8)
    colors = np.empty_like(image)
    for i in range(len(triangles)):
        a, b, c = triangles[i, 0], triangles[i, 1], triangles[i, 2]
        if (not np.isfinite(triangles[i]).all() or not np.isfinite(depths[i]).all()
                or min(depths[i, 0], depths[i, 1], depths[i, 2]) <= 0):
            continue
        minimum_x, maximum_x = min(a[0], b[0], c[0]), max(a[0], b[0], c[0])
        minimum_y, maximum_y = min(a[1], b[1], c[1]), max(a[1], b[1], c[1])
        if minimum_x > width-1 or maximum_x < 0 or minimum_y > height-1 or maximum_y < 0:
            continue
        left = int(max(0., np.floor(minimum_x)))
        right = int(min(width-1., np.ceil(maximum_x)))
        top = int(max(0., np.floor(minimum_y)))
        bottom = int(min(height-1., np.ceil(maximum_y)))
        denominator = (b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1])
        if abs(denominator) < 1e-9:
            continue
        for y in range(top, bottom+1):
            center_y = y+.5
            for x in range(left, right+1):
                center_x = x+.5
                first = ((b[1]-c[1])*(center_x-c[0])+(c[0]-b[0])*(center_y-c[1]))/denominator
                second = ((c[1]-a[1])*(center_x-c[0])+(a[0]-c[0])*(center_y-c[1]))/denominator
                third = 1.-first-second
                if first < -1e-6 or second < -1e-6 or third < -1e-6:
                    continue
                inverse_z = first/depths[i, 0]+second/depths[i, 1]+third/depths[i, 2]
                if inverse_z <= 0:
                    continue
                depth = 1./inverse_z
                if depth < zbuffer[y, x]:
                    zbuffer[y, x] = depth
                    owner[y, x] = hand_ids[i]
                    colors[y, x, 0] = material[i, 0]
                    colors[y, x, 1] = material[i, 1]
                    colors[y, x, 2] = material[i, 2]
    result = image.copy()
    counts = np.zeros(hand_count, np.int64)
    for y in range(height):
        for x in range(width):
            hand = owner[y, x]
            if hand >= 0:
                counts[hand] += 1
                for channel in range(3):
                    value = np.rint((1.-alpha)*image[y, x, channel]+alpha*colors[y, x, channel])
                    result[y, x, channel] = min(255., max(0., value))
    return result, counts


_compiled = njit(cache=True, fastmath=False)(_rasterize) if JIT_AVAILABLE else None


def rasterize_triangles(image, triangles, depths, material, hand_ids, hand_count, alpha=.85):
    """Run compiled rasterization of already projected/shaded triangle data."""
    if not JIT_AVAILABLE:
        raise ImportError('numba is unavailable; use the NumPy mesh reference renderer')
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError('Expected uint8 BGR image')
    if not 0 < alpha <= 1 or not 0 <= hand_count <= 127:
        raise ValueError('Invalid alpha or hand count')
    triangles = np.ascontiguousarray(triangles, dtype=np.float64).reshape(-1, 3, 2)
    depths = np.ascontiguousarray(depths, dtype=np.float64).reshape(-1, 3)
    material = np.ascontiguousarray(material, dtype=np.uint8).reshape(-1, 3)
    hand_ids = np.ascontiguousarray(hand_ids, dtype=np.int8).reshape(-1)
    if not len(triangles) == len(depths) == len(material) == len(hand_ids):
        raise ValueError('Triangle geometry, colors and hand IDs must agree')
    if len(hand_ids) and (hand_ids.min() < 0 or hand_ids.max() >= hand_count):
        raise ValueError('Triangle owner is outside the selected hand list')
    return _compiled(np.ascontiguousarray(image), triangles, depths, material, hand_ids, hand_count, float(alpha))
