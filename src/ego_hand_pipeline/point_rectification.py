"""Transform measured raw pixels into an unchanged-axis, undistorted camera.

Image detection stays in native image space. This module transforms only its
measurements; it never fills missing landmarks or changes camera extrinsics.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntFlag
from typing import Any

import cv2
import numpy as np

from .data_loader import canonical_distortion_model


class PointFailure(IntFlag):
    NONFINITE_INPUT = 1
    RAW_OUT_OF_BOUNDS = 2
    INVERSE_DOMAIN = 4
    NOT_FRONT_FACING = 8
    ROUNDTRIP_FAILED = 16
    TARGET_OUT_OF_BOUNDS = 32
    INVALID_REMAP_SUPPORT = 64


@dataclass(frozen=True)
class PointRectificationResult:
    points_px: np.ndarray
    valid_mask: np.ndarray
    roundtrip_error_px: np.ndarray
    failure_flags: np.ndarray
    fallback_used_mask: np.ndarray

    def stats(self) -> dict[str, Any]:
        errors = self.roundtrip_error_px[self.valid_mask]
        return {
            'points': int(self.valid_mask.size),
            'valid_points': int(self.valid_mask.sum()),
            'invalid_points': int((~self.valid_mask).sum()),
            'equidistant_fallback_points': int(self.fallback_used_mask.sum()),
            'maximum_valid_roundtrip_error_px': float(errors.max()) if errors.size else None,
            'failures': {flag.name.lower(): int(np.count_nonzero(self.failure_flags & int(flag)))
                         for flag in PointFailure},
        }


def _first_positive_root(coefficients) -> float:
    coefficients = np.trim_zeros(np.asarray(coefficients, float), 'b')
    if len(coefficients) < 2:
        return float('inf')
    roots = np.polynomial.polynomial.polyroots(coefficients)
    real = roots.real[(np.abs(roots.imag) < 1e-8) & (roots.real > 1e-12)]
    return float(real.min()) if real.size else float('inf')


def _intrinsics(calibration, label):
    K = np.asarray(calibration['K'], np.float64).copy()
    if (K.shape != (3, 3) or not np.isfinite(K).all()
            or K[0, 0] <= 0 or K[1, 1] <= 0
            or not np.allclose(K[2], [0., 0., 1.], atol=1e-12, rtol=0)):
        raise ValueError(f'{label} K must be a finite pinhole intrinsic matrix')
    if abs(K[0, 1]) > 1e-12 or abs(K[1, 0]) > 1e-12:
        raise ValueError('Nonzero intrinsic skew is not supported by the OpenCV point models')
    size = calibration.get('resolution')
    if (size is None or len(size) != 2 or any(int(x) != x or int(x) < 2 for x in size)):
        raise ValueError(f'{label} calibrated resolution must contain two integers >= 2')
    return K, tuple(int(x) for x in size)


def _physical_transform(calibration):
    values = [np.asarray(calibration[k], float) for k in
              ('T_camera_reference', 'T_camera_stereo_left') if k in calibration]
    if not values:
        raise ValueError('Both calibrations must declare their physical camera transform')
    T = values[0]
    if (T.shape != (4, 4) or not np.isfinite(T).all()
            or not np.allclose(T[3], [0., 0., 0., 1.], atol=1e-10, rtol=0)
            or not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-6, rtol=0)
            or not np.isclose(np.linalg.det(T[:3, :3]), 1., atol=1e-6)):
        raise ValueError('Camera transform must be a finite rigid physical transform')
    if any(v.shape != (4, 4) or not np.allclose(v, T, atol=1e-10, rtol=0) for v in values[1:]):
        raise ValueError('Physical transform aliases disagree')
    for container in (calibration, calibration.get('rectification', {})):
        for key in ('Q', 'R_rectification'):
            if key in container:
                Q = np.asarray(container[key], float)
                if Q.shape != (3, 3) or not np.allclose(Q, np.eye(3), atol=1e-12, rtol=0):
                    raise ValueError('Point conversion permits only Q=identity, without virtual rotation')
    return T


class PointRectifier:
    """Validated raw-pixel -> pure-pinhole measurement transformation.

    ``valid_mask`` describes the target image remap domain, not landmark
    confidence. Every accepted point needs four valid target-image neighbors.
    Missing, ambiguous, outside-view, or failed-roundtrip pixels become NaN.
    """

    def __init__(self, original_calibration, target_calibration, valid_mask=None,
                 roundtrip_tolerance_px=.05):
        self.K, self.raw_size = _intrinsics(original_calibration, 'Original')
        self.new_K, self.target_size = _intrinsics(target_calibration, 'Target')
        self.model = canonical_distortion_model(original_calibration.get('distortion_model', 'none'))
        self.D = np.asarray(original_calibration.get('D', original_calibration.get('distortion', [])),
                            np.float64).reshape(-1).copy()
        lengths = (4,) if self.model == 'equidistant' else (4, 5, 8, 12, 14) if self.model == 'opencv' else (0, 4, 5, 8, 12, 14)
        if len(self.D) not in lengths or not np.isfinite(self.D).all():
            raise ValueError('Original distortion coefficients do not match the declared model')
        if self.model == 'none' and np.any(self.D):
            raise ValueError('distortion_model=none requires zero distortion')
        target_model = canonical_distortion_model(target_calibration.get('distortion_model', 'none'))
        target_D = np.asarray(target_calibration.get('D', target_calibration.get('distortion', [])), float)
        if (target_model != 'none' or not np.isfinite(target_D).all() or np.any(target_D)
                or target_calibration.get('projection_kind', 1) != 1):
            raise ValueError('Target must be an undistorted pinhole camera with zero D')
        a, b = _physical_transform(original_calibration), _physical_transform(target_calibration)
        if not np.allclose(a, b, atol=1e-10, rtol=0):
            raise ValueError('Pure point undistortion must preserve physical camera extrinsics')
        for key in ('reference_camera', 'translation_unit'):
            if key in original_calibration and key in target_calibration and original_calibration[key] != target_calibration[key]:
                raise ValueError(f'Original and target {key} disagree')
        self.tolerance = float(roundtrip_tolerance_px)
        if not np.isfinite(self.tolerance) or self.tolerance <= 0:
            raise ValueError('Roundtrip tolerance must be finite and positive')
        self.support_mask = None
        if valid_mask is not None:
            self.support_mask = np.asarray(valid_mask, bool).copy()
            if self.support_mask.shape != (self.target_size[1], self.target_size[0]):
                raise ValueError('Target valid_mask shape disagrees with calibrated resolution')
        self._theta_limit = np.pi / 2 - 1e-10
        self._brown_radius2_limit = float('inf')
        self._brown = np.zeros(14)
        if self.model == 'equidistant':
            k1, k2, k3, k4 = self.D
            critical = _first_positive_root([1., 3*k1, 5*k2, 7*k3, 9*k4])
            self._theta_limit = min(self._theta_limit, np.sqrt(critical) * (1-1e-10))
            self._distorted_radius_limit = float(self._theta_polynomial(self._theta_limit))
            if not np.isfinite(self._distorted_radius_limit) or self._distorted_radius_limit <= 0:
                raise ValueError('Fisheye model has no positive monotonic front-facing domain')
        elif self.model == 'opencv':
            self._brown[:len(self.D)] = self.D
            n = np.array([1., self._brown[0], self._brown[1], self._brown[4]])
            d = np.array([1., self._brown[5], self._brown[6], self._brown[7]])
            # dr_distorted/dr = (N*D + 2u*(N'*D-N*D')) / D².
            mul = np.polynomial.polynomial.polymul
            sub = np.polynomial.polynomial.polysub
            add = np.polynomial.polynomial.polyadd
            der = np.polynomial.polynomial.polyder
            derivative = add(mul(n, d), np.r_[0., 2*sub(mul(der(n), d), mul(n, der(d)))])
            self._brown_radius2_limit = min(_first_positive_root(d), _first_positive_root(derivative)) * (1-1e-10)
            tx, ty = self._brown[12:14]
            rx = np.array([[1., 0., 0.], [0., np.cos(tx), np.sin(tx)], [0., -np.sin(tx), np.cos(tx)]])
            ry = np.array([[np.cos(ty), 0., -np.sin(ty)], [0., 1., 0.], [np.sin(ty), 0., np.cos(ty)]])
            self._tilt = ry @ rx
            if self._tilt[2, 2] <= 1e-10:
                raise ValueError('Brown tilt must retain a front-facing optical axis')
        self.metadata = {
            'enabled': True,
            'method': 'raw_pixels_to_undistorted_pinhole/v1',
            'original_distortion_model': self.model,
            'target_distortion_model': 'none',
            'input_coordinate_space': 'native_raw_pixels',
            'output_coordinate_space': 'undistorted_pixels_with_new_K',
            'roundtrip_error_coordinate_space': 'native_raw_pixels',
            'roundtrip_tolerance_px': self.tolerance,
            'physical_extrinsics_unchanged': True,
            'Q': np.eye(3).tolist(),
            'missing_point_fill': False,
            'coordinate_clipping': False,
            'target_bilinear_support_required': True,
            'equidistant_inverse': 'OpenCV followed by checked monotonic-theta fallback',
            'brown_inverse': 'OpenCV undistortPointsIter; rational, fold, tilt, and roundtrip checks',
            'failure_flag_definitions': {flag.name.lower(): int(flag) for flag in PointFailure},
        }

    def _theta_polynomial(self, theta):
        t2 = np.asarray(theta)**2
        return theta * (1 + t2*(self.D[0] + t2*(self.D[1] + t2*(self.D[2] + t2*self.D[3]))))

    def _forward(self, normalized):
        normalized = np.asarray(normalized, np.float64).reshape(-1, 2)
        if not len(normalized):
            return normalized.copy()
        if self.model == 'equidistant':
            return cv2.fisheye.distortPoints(normalized[:, None], self.K, self.D).reshape(-1, 2)
        if self.model == 'opencv':
            points = np.c_[normalized, np.ones(len(normalized))]
            return cv2.projectPoints(points, np.zeros(3), np.zeros(3), self.K, self.D)[0].reshape(-1, 2)
        return normalized * np.diag(self.K)[:2] + self.K[:2, 2]

    def _domain(self, normalized):
        xy = np.asarray(normalized, float).reshape(-1, 2)
        good = np.isfinite(xy).all(-1)
        if self.model == 'equidistant':
            return good & (np.arctan(np.linalg.norm(xy, axis=-1)) <= self._theta_limit)
        if self.model == 'opencv':
            x, y = xy.T;u = x*x+y*y;k = self._brown
            with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
                den = 1+u*(k[5]+u*(k[6]+u*k[7]));radial = (1+u*(k[0]+u*(k[1]+u*k[4])))/den
                xd = x*radial+2*k[2]*x*y+k[3]*(u+2*x*x)+k[8]*u+k[9]*u*u
                yd = y*radial+k[2]*(u+2*y*y)+2*k[3]*x*y+k[10]*u+k[11]*u*u
                z = xd*self._tilt[2, 0]+yd*self._tilt[2, 1]+self._tilt[2, 2]
                good &= (u < self._brown_radius2_limit) & (den > 1e-10) & (z > 1e-10)
                # Tangential/prism terms can fold before the radial domain.
                eps = 1e-6
                dx = (self._forward(xy+[eps, 0])-self._forward(xy-[eps, 0]))/(2*eps)
                dy = (self._forward(xy+[0, eps])-self._forward(xy-[0, eps]))/(2*eps)
                det = (dx[:, 0]*dy[:, 1]-dx[:, 1]*dy[:, 0])/(self.K[0, 0]*self.K[1, 1])
                good &= np.isfinite(det) & (det > 1e-8)
        return good

    def _inverse(self, pixels):
        n = len(pixels);fallback = np.zeros(n, bool);flags = np.zeros(n, np.uint16)
        if self.model == 'none':
            return (pixels-self.K[:2, 2])/np.diag(self.K)[:2], flags, fallback
        criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-12)
        if self.model == 'opencv':
            try:
                normalized = cv2.undistortPointsIter(pixels[:, None], self.K, self.D, None, None, criteria).reshape(-1, 2)
            except cv2.error:
                normalized = np.full((n, 2), np.nan)
            flags[~self._domain(normalized)] |= int(PointFailure.INVERSE_DOMAIN)
            return normalized, flags, fallback
        raw = (pixels-self.K[:2, 2])/np.diag(self.K)[:2]
        radius = np.linalg.norm(raw, axis=-1)
        inside = radius <= self._distorted_radius_limit
        flags[~inside] |= int(PointFailure.INVERSE_DOMAIN)
        if self._theta_limit > np.pi/2-1e-8:
            flags[~inside] |= int(PointFailure.NOT_FRONT_FACING)
        try:
            normalized = cv2.fisheye.undistortPoints(pixels[:, None], self.K, self.D,
                                                    R=np.eye(3), criteria=criteria).reshape(-1, 2)
        except cv2.error:
            normalized = np.full((n, 2), np.nan)
        with np.errstate(over='ignore', invalid='ignore'):
            errors = np.linalg.norm(self._forward(normalized)-pixels, axis=-1)
        fix = inside & (~self._domain(normalized) | ~np.isfinite(errors) | (errors > self.tolerance))
        if fix.any():
            rd = radius[fix];lo = np.zeros(len(rd));hi = np.full(len(rd), self._theta_limit)
            for _ in range(48):
                middle = (lo+hi)*.5;less = self._theta_polynomial(middle) < rd
                lo = np.where(less, middle, lo);hi = np.where(less, hi, middle)
            theta = (lo+hi)*.5
            ratio = np.divide(np.tan(theta), rd, out=np.ones(len(rd)), where=rd > 1e-14)
            normalized[fix] = raw[fix] * ratio[:, None];fallback[fix] = True
        flags[inside & ~self._domain(normalized)] |= int(PointFailure.INVERSE_DOMAIN)
        return normalized, flags, fallback

    def _target_support(self, pixels):
        base = np.floor(pixels).astype(np.int64)
        neighbors = base[:, None] + np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
        support = np.ones(len(pixels), bool)
        if self.support_mask is not None:
            support &= self.support_mask[neighbors[..., 1], neighbors[..., 0]].all(-1)
        normalized = (neighbors.reshape(-1, 2)-self.new_K[:2, 2])/np.diag(self.new_K)[:2]
        raw = self._forward(normalized)
        in_raw = (self._domain(normalized) & np.isfinite(raw).all(-1)
                  & (raw[:, 0] >= 0) & (raw[:, 0] < self.raw_size[0]-1)
                  & (raw[:, 1] >= 0) & (raw[:, 1] < self.raw_size[1]-1))
        return support & in_raw.reshape(-1, 4).all(-1)

    def convert(self, points_px) -> PointRectificationResult:
        points = np.asarray(points_px, np.float64)
        if points.ndim < 1 or points.shape[-1] != 2:
            raise ValueError('Pixel points must have shape [..., 2]')
        shape = points.shape[:-1];flat = points.reshape(-1, 2)
        result = np.full_like(flat, np.nan);errors = np.full(len(flat), np.nan)
        flags = np.zeros(len(flat), np.uint16);fallback = np.zeros(len(flat), bool)
        finite = np.isfinite(flat).all(-1)
        flags[~finite] |= int(PointFailure.NONFINITE_INPUT)
        in_raw = finite & (flat[:, 0] >= 0) & (flat[:, 0] < self.raw_size[0]) & (flat[:, 1] >= 0) & (flat[:, 1] < self.raw_size[1])
        flags[finite & ~in_raw] |= int(PointFailure.RAW_OUT_OF_BOUNDS)
        ids = np.flatnonzero(in_raw)
        if len(ids):
            normalized, inverse_flags, used = self._inverse(flat[ids])
            flags[ids] |= inverse_flags;fallback[ids] = used
            with np.errstate(over='ignore', invalid='ignore'):
                errors[ids] = np.linalg.norm(self._forward(normalized)-flat[ids], axis=-1)
                target = normalized*np.diag(self.new_K)[:2]+self.new_K[:2, 2]
            bad_roundtrip = ~np.isfinite(errors[ids]) | (errors[ids] > self.tolerance)
            flags[ids[bad_roundtrip]] |= int(PointFailure.ROUNDTRIP_FAILED)
            in_target = (np.isfinite(target).all(-1) & (target[:, 0] >= 0)
                         & (target[:, 0] < self.target_size[0]-1) & (target[:, 1] >= 0)
                         & (target[:, 1] < self.target_size[1]-1))
            flags[ids[~in_target]] |= int(PointFailure.TARGET_OUT_OF_BOUNDS)
            candidates = np.flatnonzero(in_target & (flags[ids] == 0))
            if len(candidates):
                supported = self._target_support(target[candidates])
                flags[ids[candidates[~supported]]] |= int(PointFailure.INVALID_REMAP_SUPPORT)
                keep = candidates[supported];result[ids[keep]] = target[keep]
        valid = flags == 0
        return PointRectificationResult(result.reshape(points.shape), valid.reshape(shape), errors.reshape(shape),
                                        flags.reshape(shape), fallback.reshape(shape))
