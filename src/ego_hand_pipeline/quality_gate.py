"""Stream current 2D evidence before deciding whether 3D fitting is justified.

This is an observability gate, not an accuracy score. It does not infer a hand
from an absent detection, change identity, fill pixels, or use handedness scores
as landmark confidence. Initial and trailing absences are allowed.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, is_dataclass
from itertools import combinations
import math

import cv2
import numpy as np

from .synchronization import iter_synchronized


PALM = np.asarray([0, 5, 9, 13, 17])
MCPS = np.asarray([5, 9, 13, 17])
BONES = np.asarray([(0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20)])
DEFAULTS = {
    'enabled': True, 'min_observed_frames': 12, 'min_active_coverage': .5,
    'max_internal_gap_s': 1., 'min_multiview_support_ratio': .1,
    'max_inconsistent_pair_ratio': .5, 'min_valid_points': 6, 'min_valid_mcps': 3,
    'min_palm_span_px': 4., 'min_bbox_span_px': 8., 'min_bone_length_px': .5,
    'max_collapsed_bone_ratio': .75, 'epipolar_threshold_px': 8.,
    'reference_camera_id': None, 'tolerance_ns': 2_000_000,
}


def _settings(settings):
    supplied = asdict(settings) if is_dataclass(settings) else dict(settings or {})
    for old, current in (('min_valid_frames', 'min_observed_frames'),
                         ('min_coverage', 'min_active_coverage')):
        if old in supplied:
            if current in supplied:
                raise ValueError(f'Specify quality gate {current} only once')
            supplied[current] = supplied.pop(old)
    if set(supplied)-set(DEFAULTS):
        raise ValueError(f'Unknown 2D quality settings: {sorted(set(supplied)-set(DEFAULTS))}')
    value = {**DEFAULTS, **supplied}
    if not isinstance(value['enabled'], bool):
        raise ValueError('quality_gate.enabled must be boolean')
    for key, low, high in (('min_observed_frames', 1, None), ('min_valid_points', 6, 21),
                           ('min_valid_mcps', 3, 4), ('tolerance_ns', 0, None)):
        number = value[key]
        if (isinstance(number, bool) or not isinstance(number, int) or number < low
                or (high is not None and number > high)):
            raise ValueError(f'quality_gate.{key} must be an integer in [{low},{high}]')
    for key in ('min_active_coverage', 'min_multiview_support_ratio',
                'max_inconsistent_pair_ratio', 'max_collapsed_bone_ratio'):
        number = value[key]
        if (isinstance(number, bool) or not isinstance(number, (int, float))
                or not math.isfinite(number) or not 0 <= number <= 1):
            raise ValueError(f'quality_gate.{key} must be finite in [0,1]')
    for key in ('max_internal_gap_s', 'min_palm_span_px', 'min_bbox_span_px',
                'min_bone_length_px', 'epipolar_threshold_px'):
        number = value[key]
        if (isinstance(number, bool) or not isinstance(number, (int, float))
                or not math.isfinite(number) or number <= 0):
            raise ValueError(f'quality_gate.{key} must be finite and positive')
    if value['reference_camera_id'] is not None and not isinstance(value['reference_camera_id'], str):
        raise ValueError('quality_gate.reference_camera_id must be a camera ID or null')
    return value


def _observation(row, side, resolution, settings):
    if row is None:
        return None, 'no_synchronized_exposure'
    if row.get('multiview_identity', {}).get('applied') is False:
        return None, 'unsynchronized_observation'
    hand = row.get('hands', {}).get(side, {})
    if hand.get('predicted', False) or hand.get('is_prediction', False):
        return None, 'predicted_only'
    if (not hand.get('observed', False) or hand.get('detected') is False
            or hand.get('hand_detected') is False):
        return None, 'no_current_observation'
    points = np.asarray(hand.get('keypoints', []), float)
    mask = np.asarray(hand.get('point_valid_mask', []))
    if points.shape != (21, 2) or mask.shape != (21,) or mask.dtype.kind != 'b':
        return None, 'invalid_landmark_schema'
    valid = mask & np.isfinite(points).all(-1)
    if resolution is not None:
        width, height = resolution
        valid &= (points[:, 0] >= 0) & (points[:, 0] < width)
        valid &= (points[:, 1] >= 0) & (points[:, 1] < height)
    if valid.sum() < settings['min_valid_points'] or valid[MCPS].sum() < settings['min_valid_mcps']:
        return None, 'insufficient_current_points'
    palm = points[MCPS[valid[MCPS]]]
    span = float(np.max(np.linalg.norm(palm[:, None]-palm[None], axis=-1)))
    if span < settings['min_palm_span_px'] or float(np.ptp(points[valid], axis=0).max()) < settings['min_bbox_span_px']:
        return None, 'collapsed_or_tiny_extent'
    usable_bones = BONES[valid[BONES].all(-1)]
    collapsed_ratio = (float(np.mean(np.linalg.norm(
        points[usable_bones[:, 0]]-points[usable_bones[:, 1]], axis=-1)
        < settings['min_bone_length_px'])) if len(usable_bones) else 0.)
    if collapsed_ratio > settings['max_collapsed_bone_ratio']:
        return None, 'collapsed_bone_segments'
    return {'points': points, 'valid': valid, 'palm_span_px': span,
            'collapsed_bone_ratio': collapsed_ratio}, None


def _camera(metadata):
    cal = metadata.get('calibration', {})
    K, T = np.asarray(cal.get('K', []), float), np.asarray(cal.get('T_camera_reference', []), float)
    if (K.shape != (3, 3) or T.shape != (4, 4) or not np.isfinite(K).all()
            or not np.isfinite(T).all() or K[0, 0] <= 0 or K[1, 1] <= 0
            or not np.allclose(T[3], [0, 0, 0, 1])
            or not np.allclose(T[:3, :3].T@T[:3, :3], np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(T[:3, :3]), 1., atol=1e-6)):
        return None
    D = np.asarray(cal.get('D', cal.get('distortion', [])), float).reshape(-1)
    model = str(cal.get('distortion_model', 'none')).lower()
    if not np.isfinite(D).all():
        return None
    if model in ('none', 'undistorted', 'pinhole') and not np.any(D):
        model = 'none'
    elif model in ('equidistant', 'fisheye', 'equidistant4') and len(D) == 4:
        model = 'equidistant'
    elif model in ('opencv', 'radtan', 'brown', 'plumb_bob') and len(D) in (4, 5, 8, 12, 14):
        model = 'opencv'
    else:
        return None
    return {'K': K, 'T': T, 'D': D, 'model': model}


def _pinhole_pixels(item, camera):
    valid = item['valid'].copy()
    points = item['points'].copy()
    if camera['model'] == 'none':
        return points, valid
    try:
        function = cv2.fisheye.undistortPoints if camera['model'] == 'equidistant' else cv2.undistortPoints
        points[valid] = function(points[valid, None], camera['K'], camera['D'], P=camera['K']).reshape(-1, 2)
        valid &= np.isfinite(points).all(-1)
    except cv2.error:
        valid[:] = False
    return points, valid


def _pair_geometry(a, b):
    if a is None or b is None:
        return None
    relative = b['T']@np.linalg.inv(a['T'])
    x, y, z = relative[:3, 3]
    if np.linalg.norm([x, y, z]) < 1e-8:
        return None
    skew = np.asarray([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    F = np.linalg.inv(b['K']).T@skew@relative[:3, :3]@np.linalg.inv(a['K'])
    return F


def _pair_check(left, right, a, b, F, threshold):
    pa, va = _pinhole_pixels(left, a)
    pb, vb = _pinhole_pixels(right, b)
    common = va & vb
    if common[MCPS].sum() < 3:
        return None
    ids = PALM[common[PALM]]
    u, v = np.c_[pa[ids], np.ones(len(ids))], np.c_[pb[ids], np.ones(len(ids))]
    line_a, line_b = v@F, u@F.T
    da, db = np.sum(line_a[:, :2]**2, axis=-1), np.sum(line_b[:, :2]**2, axis=-1)
    if np.any(da <= 1e-15) or np.any(db <= 1e-15):
        return None
    errors = np.abs(np.sum(v*line_b, axis=-1))*np.sqrt(1/da+1/db)
    median = float(np.median(errors))
    if median > threshold:
        return False, median, 'epipolar_inconsistency'
    # Epipolar agreement alone also permits a behind-camera correspondence.
    front = 0
    for joint in MCPS[common[MCPS]]:
        qa = np.linalg.solve(a['K'], np.r_[pa[joint], 1.])
        qb = np.linalg.solve(b['K'], np.r_[pb[joint], 1.])
        A = np.asarray([qa[0]*a['T'][2]-qa[2]*a['T'][0], qa[1]*a['T'][2]-qa[2]*a['T'][1],
                        qb[0]*b['T'][2]-qb[2]*b['T'][0], qb[1]*b['T'][2]-qb[2]*b['T'][1]])
        _, _, vt = np.linalg.svd(A)
        if abs(vt[-1, 3]) < 1e-12:
            continue
        point = vt[-1]/vt[-1, 3]
        front += bool((a['T']@point)[2] > .01 and (b['T']@point)[2] > .01)
    return front >= 3, median, 'positive_depth' if front >= 3 else 'unsupported_depth'


def _new_hand():
    return {'observed_frames': 0, 'multiview_supported_frames': 0, 'pairs_checked': 0,
        'inconsistent_pairs': 0, 'epipolar_inconsistent_pairs': 0,
        'first_frame_index': None, 'last_frame_index': None, 'first_timestamp_ns': None,
        'last_timestamp_ns': None, 'first_ordinal': None, 'last_ordinal': None,
        'pending_gap': None, 'longest_internal_gap_s': 0., 'longest_internal_gap': None,
        'view_observed_frames': Counter(), 'rejected_view_observations': Counter()}


def evaluate_2d_quality(manifests, settings=None):
    """Return a JSON-safe decision without writing or collecting video frames.

    A hand counts once per reference exposure if any synchronized view has a
    genuine, finite noncollapsed observation. Multi-view support additionally
    requires a calibrated agreeing pair with positive-depth palm triangulation.
    No missing view is reused. Coverage is measured inside each hand's own
    first/last observed interval; clip coverage is reported separately.
    """
    thresholds = _settings(settings)
    report = {'schema': 'ego-2d-quality-gate/v1', 'enabled': thresholds['enabled'],
        'passed': True, 'skip_3d': False, 'reasons': [], 'hands': {}, 'frame_count': 0,
        'thresholds': thresholds, 'accuracy_verified': False,
        'semantics': 'Observability and geometric consistency only; not anatomical accuracy or ground truth.',
        'predicted_pixels_counted': False, 'handedness_scores_used_as_point_confidence': False,
        'initial_and_trailing_absences_allowed': True}
    if not thresholds['enabled']:
        report['decision'] = 'disabled'
        return report
    values = list(manifests.values()) if isinstance(manifests, dict) else list(manifests)
    if not values:
        raise ValueError('2D quality gate needs at least one camera manifest')
    if len({m['camera_id'] for m in values}) != len(values):
        raise ValueError('2D quality gate requires unique camera manifests')
    sets = [tuple(m['selected_hands']) for m in values if m.get('selected_hands')]
    if sets and (any(set(s) != set(sets[0]) for s in sets) or set(sets[0])-{'right', 'left'}):
        raise ValueError('Camera manifests must agree on requested hand sides')
    sides = sets[0] if sets else None
    cameras = {m['camera_id']: _camera(m) for m in values}
    resolutions = {m['camera_id']: m.get('resolution') for m in values}
    pairs = {(a, b): _pair_geometry(cameras[a], cameras[b]) for a, b in combinations(cameras, 2)}
    report.update(mode='mono' if len(values) == 1 else 'multiview',
        camera_ids=list(cameras), geometry_available_pair_count=sum(F is not None for F in pairs.values()))
    stats = {side: _new_hand() for side in sides or ()}
    for ordinal, packet in enumerate(iter_synchronized(values,
            reference_camera=thresholds['reference_camera_id'], tolerance_ns=thresholds['tolerance_ns'])):
        report['frame_count'] += 1
        report['reference_camera'] = packet['reference_camera']
        stamp, native = packet['timestamp_ns'], packet['reference_frame_index']
        if sides is None:
            sides = tuple(side for side in ('right', 'left')
                if any(side in row.get('hands', {}) for row in packet['frames'].values() if row))
            stats = {side: _new_hand() for side in sides}
        for side in sides:
            hand, observed = stats[side], {}
            for cam, row in packet['frames'].items():
                item, reason = _observation(row, side, resolutions[cam], thresholds)
                if item is None:
                    hand['rejected_view_observations'][reason] += 1
                else:
                    observed[cam] = item
                    hand['view_observed_frames'][cam] += 1
            supported = False
            for (a, b), F in pairs.items():
                if F is None or a not in observed or b not in observed:
                    continue
                checked = _pair_check(observed[a], observed[b], cameras[a], cameras[b], F,
                                      thresholds['epipolar_threshold_px'])
                if checked is None:
                    continue
                consistent, _, reason = checked
                hand['pairs_checked'] += 1
                hand['inconsistent_pairs'] += int(not consistent)
                hand['epipolar_inconsistent_pairs'] += int(reason == 'epipolar_inconsistency')
                supported |= consistent
            if observed:
                if hand['first_ordinal'] is None:
                    hand.update(first_ordinal=ordinal, first_frame_index=native, first_timestamp_ns=stamp)
                gap = hand['pending_gap']
                if gap is not None:
                    duration = (stamp-gap['first_timestamp_ns'])*1e-9
                    if duration > hand['longest_internal_gap_s']:
                        hand['longest_internal_gap_s'] = duration
                        hand['longest_internal_gap'] = {**gap, 'duration_s': duration,
                            'before_observed_frame_index': hand['last_frame_index'], 'after_observed_frame_index': native}
                    hand['pending_gap'] = None
                hand.update(last_ordinal=ordinal, last_frame_index=native, last_timestamp_ns=stamp)
                hand['observed_frames'] += 1
                hand['multiview_supported_frames'] += int(supported)
            elif hand['last_ordinal'] is not None:
                if hand['pending_gap'] is None:
                    hand['pending_gap'] = {'first_frame_index': native, 'last_frame_index': native,
                        'first_timestamp_ns': stamp, 'last_timestamp_ns': stamp, 'frames': 1}
                else:
                    hand['pending_gap'].update(last_frame_index=native, last_timestamp_ns=stamp)
                    hand['pending_gap']['frames'] += 1
    if sides is None or not sides:
        report['reasons'].append({'hand': None, 'code': 'no_requested_hand_evidence',
            'message': 'No requested hand sides or current hand records are available.'})
    for side, hand in stats.items():
        first, last = hand.pop('first_ordinal'), hand.pop('last_ordinal')
        hand.pop('pending_gap')  # Trailing absence does not become an internal gap.
        active = last-first+1 if first is not None else 0
        hand.update(active_frames=active,
            active_coverage=hand['observed_frames']/active if active else 0.,
            clip_coverage=hand['observed_frames']/report['frame_count'] if report['frame_count'] else 0.,
            multiview_support_ratio=(hand['multiview_supported_frames']/hand['observed_frames']
                if hand['observed_frames'] else 0.) if len(values) > 1 else None,
            inconsistent_pair_ratio=hand['inconsistent_pairs']/hand['pairs_checked'] if hand['pairs_checked'] else None)
        for key in ('view_observed_frames', 'rejected_view_observations'):
            hand[key] = dict(hand[key])
        reasons = []
        if hand['observed_frames'] < thresholds['min_observed_frames']:
            reasons.append(('insufficient_observed_frames', 'Too few current hand observations to justify 3D fitting.'))
        if hand['active_coverage'] < thresholds['min_active_coverage']:
            reasons.append(('low_active_coverage', 'Too much of the active hand interval lacks usable current 2D evidence.'))
        if hand['longest_internal_gap_s'] > thresholds['max_internal_gap_s']:
            reasons.append(('long_internal_gap', 'An internal observation gap exceeds the configured duration limit.'))
        if len(values) > 1:
            if hand['multiview_support_ratio'] < thresholds['min_multiview_support_ratio']:
                reasons.append(('insufficient_multiview_support', 'Too few observed frames have a geometrically consistent synchronized camera pair.'))
            if (hand['inconsistent_pair_ratio'] is not None
                    and hand['inconsistent_pair_ratio'] > thresholds['max_inconsistent_pair_ratio']):
                reasons.append(('inconsistent_multiview_observations', 'Current camera-pair observations disagree too often.'))
        hand['passed'] = not reasons
        report['hands'][side] = hand
        report['reasons'].extend({'hand': side, 'code': code, 'message': message} for code, message in reasons)
    report['passed'] = not report['reasons']
    report['skip_3d'] = not report['passed']
    report['decision'] = 'fit_3d' if report['passed'] else '2d_only'
    return report
