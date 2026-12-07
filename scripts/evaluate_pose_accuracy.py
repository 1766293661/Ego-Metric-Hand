"""Evaluate pose agreement with frozen SDK observations, never absolute accuracy.

No model inference or optimization is performed. Only compact numerical pose
chunks are loaded; review images are decoded one at a time on request.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT/'src') not in sys.path:
    sys.path.insert(0, str(ROOT/'src'))

LOG = logging.getLogger(__name__)
JOINTS = ['wrist', 'thumb_cmc', 'thumb_mcp', 'thumb_ip', 'thumb_tip',
    'index_mcp', 'index_pip', 'index_dip', 'index_tip', 'middle_mcp', 'middle_pip',
    'middle_dip', 'middle_tip', 'ring_mcp', 'ring_pip', 'ring_dip', 'ring_tip',
    'little_mcp', 'little_pip', 'little_dip', 'little_tip']
GROUPS = {'all': list(range(21)), 'wrist': [0], 'mcp': [2, 5, 9, 13, 17],
    'tips': [4, 8, 12, 16, 20]}
EDGES = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(0,9),(9,10),
    (10,11),(11,12),(0,13),(13,14),(14,15),(15,16),(0,17),(17,18),(18,19),(19,20)]
MANO_ROTATIONS = ['root', 'index_mcp', 'index_pip', 'index_dip',
    'middle_mcp', 'middle_pip', 'middle_dip', 'little_mcp', 'little_pip',
    'little_dip', 'ring_mcp', 'ring_pip', 'ring_dip', 'thumb_cmc', 'thumb_mcp', 'thumb_ip']


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            value.update(block)
    return value.hexdigest()


def stats(values):
    x = np.asarray(values, float).ravel()
    x = x[np.isfinite(x)]
    return {'count': int(x.size), 'mean': float(x.mean()) if len(x) else None,
        'median': float(np.median(x)) if len(x) else None,
        'p90': float(np.percentile(x, 90)) if len(x) else None,
        'max': float(x.max()) if len(x) else None}


def load_result(path, fallback=None):
    path = Path(path).resolve()
    meta = read(path)
    if fallback is not None:
        meta = {**fallback, **meta}
    # Lists contain compact numeric arrays only, never decoded images.
    chunks = []
    keys = None
    for entry in meta['chunks']:
        p = Path(entry['path'])
        if not p.is_absolute():
            p = path.parent/p
        with np.load(p, allow_pickle=False) as archive:
            arrays = {name: archive[name].copy() for name in archive.files}
        if len(arrays['timestamps_ns']) != entry['frames']:
            raise ValueError('Chunk count disagrees with its manifest')
        if keys is None:
            keys = set(arrays)
        if set(arrays) != keys:
            raise ValueError('Chunk schemas differ inside one result')
        chunks.append(arrays)
    if not chunks:
        raise ValueError('Result has no pose chunks')
    arrays = {name: np.concatenate([chunk[name] for chunk in chunks], axis=0) for name in keys}
    if len(arrays['timestamps_ns']) != meta['frames'] or np.any(np.diff(arrays['timestamps_ns']) <= 0):
        raise ValueError('Pose timeline is incomplete or nonmonotonic')
    return {'path': str(path), 'manifest_sha256': sha(path), 'meta': meta, 'arrays': arrays}


def original_targets(result):
    """Read ORIGINAL SDK rows, independently of optimizer inlier selection."""
    arrays, meta = result['arrays'], result['meta']
    n, views, hands = len(arrays['timestamps_ns']), len(meta['camera_ids']), len(meta['hand_sides'])
    target = np.full((n, views, hands, 21, 2), np.nan)
    mask = np.zeros((n, views, hands, 21), bool)
    fingerprints = {}
    for v, cam in enumerate(meta['camera_ids']):
        source = meta['camera_manifests'][cam]
        source_path = Path(source['frames_path'])
        actual_hash = sha(source_path)
        expected_hash = source.get('frames_sha256')
        if expected_hash is not None and actual_hash != expected_hash:
            raise ValueError(f'{cam}: frozen SDK observations changed')
        fingerprints[cam] = {'path': str(source_path), 'sha256': actual_hash,
            'model_sha256': source.get('provenance', {}).get('model_sha256')}
        associations = {int(native): i for i, native in enumerate(arrays['frame_indices'][:, v]) if native >= 0}
        if len(associations) != (arrays['frame_indices'][:, v] >= 0).sum():
            raise ValueError('A native observation is reused in the pose timeline')
        width, height = source['resolution']
        with source_path.open(encoding='utf-8') as stream:
            for line in stream:
                row = json.loads(line)
                index = associations.get(row['frame_index'])
                if index is None:
                    continue
                if 'camera_timestamps_ns' in arrays and arrays['camera_timestamps_ns'][index, v] != row['timestamp_ns']:
                    raise ValueError('Pose capture association disagrees with SDK timestamp')
                for h, side in enumerate(meta['hand_sides']):
                    hand = row.get('hands', {}).get(side)
                    if (not hand or not hand.get('hand_detected', hand.get('detected', False))
                            or hand.get('predicted', False) or hand.get('is_prediction', False)):
                        continue
                    points = np.asarray(hand['keypoints'], float)
                    valid = np.asarray(hand['point_valid_mask'], bool)
                    if points.shape != (21, 2) or valid.shape != (21,):
                        raise ValueError('SDK hand record has invalid landmark shapes')
                    valid &= (np.isfinite(points).all(-1) & (points[:, 0] >= 0) & (points[:, 0] < width)
                        & (points[:, 1] >= 0) & (points[:, 1] < height))
                    target[index, v, h, valid] = points[valid]
                    mask[index, v, h] = valid
    return target, mask, fingerprints


def project_result(result):
    arrays, meta = result['arrays'], result['meta']
    xyz = arrays['joints_reference_m'].astype(float)
    n, hands = xyz.shape[:2]
    uv = np.full((n, len(meta['camera_ids']), hands, 21, 2), np.nan)
    depths = np.full(uv.shape[:-1], np.nan)
    for v, cam in enumerate(meta['camera_ids']):
        cal = meta['camera_manifests'][cam]['calibration']
        t = np.asarray(cal.get('T_camera_reference', cal.get('T_camera_stereo_left')), float)
        k = np.asarray(cal['K'], float)
        d = np.asarray(cal.get('D', cal.get('distortion', [0]*4)), float)
        points = xyz@t[:3, :3].T+t[:3, 3]
        depths[:, v] = points[..., 2]
        good = (np.isfinite(points).all((2, 3)) & (points[..., 2] > 0).all(2)
            & (arrays['frame_status'] > 0))
        if not good.any():
            continue
        if int(cal.get('projection_kind', 0)) == 1:
            homogeneous = points[good]@k.T
            uv[:, v][good] = homogeneous[..., :2]/homogeneous[..., 2:]
        else:
            uv[:, v][good] = cv2.fisheye.projectPoints(points[good].reshape(-1, 1, 3),
                np.zeros(3), np.zeros(3), k, d)[0].reshape(-1, 21, 2)
    return uv, depths


def selection_mask(result, original_mask):
    arrays = result['arrays']
    for name in ('measurement_mask', 'optimizer_inlier_mask', 'measurement_inlier_mask'):
        if name in arrays:
            selected = np.asarray(arrays[name], bool)
            if selected.shape != original_mask.shape:
                raise ValueError(f'{name} shape must follow [time,camera,hand,joint]')
            return original_mask & selected, name
    for name in ('optimizer_excluded_mask', 'excluded_mask'):
        if name in arrays:
            excluded = np.asarray(arrays[name], bool)
            if excluded.shape != original_mask.shape:
                raise ValueError(f'{name} shape must follow[time,camera,hand,joint]')
            return original_mask & ~excluded, 'inverse '+name
    return original_mask.copy(), 'No explicit exclusion mask; all original available SDK points are inliers'


def rotation_motion_summary(theta, timestamps, valid, reference_frame_indices=None):
    """SO(3) geodesic steps expose mesh twist invisible to XYZ-only metrics.

    Local MANO rotations are compared as rotations, never axis-angle vector
    differences; equivalent +/-2pi representations cannot create a jump.
    Missing poses and long capture intervals are never bridged.
    """
    from scipy.spatial.transform import Rotation
    pose = np.asarray(theta, float)
    ns = np.asarray(timestamps, np.int64)
    valid = np.asarray(valid, bool)
    if pose.shape != (len(ns), 48) or valid.shape != (len(ns),):
        raise ValueError('Rotation metrics require theta[T,48], timestamps[T] and valid[T]')
    refs = np.arange(len(ns)) if reference_frame_indices is None else np.asarray(reference_frame_indices)
    if refs.shape != (len(ns),):
        raise ValueError('Reference frame indices must follow the pose timeline')
    dt = np.diff((ns-int(ns[0]))*1e-9) if len(ns) else np.empty(0)
    finite = valid & np.isfinite(pose).all(-1)
    edges = finite[:-1] & finite[1:] & np.isfinite(dt) & (dt > 0) & (dt <= .1)
    ids = np.flatnonzero(edges)
    angles = np.empty((len(ids), 16), float)
    if len(ids):
        previous = Rotation.from_rotvec(pose[ids].reshape(-1, 3))
        following = Rotation.from_rotvec(pose[ids+1].reshape(-1, 3))
        angles[:] = (following*previous.inv()).magnitude().reshape(-1, 16)
    degrees = np.rad2deg(angles)
    speed = angles/dt[ids, None] if len(ids) else angles.copy()

    def worst(selected_joints):
        if not len(ids):
            return []
        joint_ids = np.asarray(selected_joints, int)
        part = degrees[:, joint_ids]
        ordered = np.argsort(part.ravel(), kind='stable')[::-1][:20]
        rows = []
        for entry in ordered:
            edge_index, joint_slot = np.unravel_index(entry, part.shape)
            frame, joint = int(ids[edge_index]), int(joint_ids[joint_slot])
            rows.append({'from_reference_frame_index': int(refs[frame]),
                'to_reference_frame_index': int(refs[frame+1]),
                'from_timestamp_ns': int(ns[frame]), 'to_timestamp_ns': int(ns[frame+1]),
                'mano_rotation_index': joint, 'rotation_name': MANO_ROTATIONS[joint],
                'step_deg': float(degrees[edge_index, joint]),
                'angular_speed_rad_s': float(speed[edge_index, joint]),
                'dt_s': float(dt[frame])})
        return rows

    return {'consecutive_valid_rotation_edges': int(len(ids)),
        'root': {'step_deg': stats(degrees[:, 0]), 'angular_speed_rad_s': stats(speed[:, 0]),
            'edges_gt45deg': int((degrees[:, 0] > 45).sum()),
            'edges_gt90deg': int((degrees[:, 0] > 90).sum()), 'worst20_edges': worst([0])},
        'local15': {'step_deg': stats(degrees[:, 1:]), 'angular_speed_rad_s': stats(speed[:, 1:]),
            'joint_edges_gt45deg': int((degrees[:, 1:] > 45).sum()),
            'joint_edges_gt90deg': int((degrees[:, 1:] > 90).sum()),
            'frame_edges_any_local_gt45deg': int((degrees[:, 1:] > 45).any(-1).sum()),
            'frame_edges_any_local_gt90deg': int((degrees[:, 1:] > 90).any(-1).sum()),
            'per_joint': {MANO_ROTATIONS[j]: {'step_deg': stats(degrees[:, j]),
                'angular_speed_rad_s': stats(speed[:, j])} for j in range(1, 16)},
            'worst20_joint_edges': worst(range(1, 16))},
        'rotation_distance': 'SO(3) shortest relative-rotation angle, invariant to axis-angle2pi branches',
        'maximum_adjacent_dt_s': .1, 'missing_or_long_interval_edges_never_filled': True,
        'interpretation': 'Large angular steps may expose axial mesh twist despite stable joints; they are diagnostic, not anatomical-limit violations or ground-truth errors.'}


def motion_summary(xyz, timestamps, valid, theta=None, reference_frame_indices=None):
    seconds = (np.asarray(timestamps, np.int64)-int(timestamps[0]))*1e-9
    dt = np.diff(seconds)
    good_dt = (dt > 0) & (dt <= .1)
    edge = valid[1:] & valid[:-1] & good_dt
    with np.errstate(invalid='ignore', divide='ignore'):
        velocity = np.diff(xyz.astype(float), axis=0)/dt[:, None, None]
        accel = np.diff(velocity, axis=0)/((dt[1:]+dt[:-1])[:, None, None]*.5)
    triple = edge[1:] & edge[:-1]
    result = {'consecutive_valid_edges': int(edge.sum()), 'consecutive_valid_triples': int(triple.sum()),
        'wrist_speed_m_s': stats(np.linalg.norm(velocity[edge, 0], axis=-1)),
        'joint_speed_m_s': stats(np.linalg.norm(velocity[edge], axis=-1)),
        'wrist_acceleration_m_s2': stats(np.linalg.norm(accel[triple, 0], axis=-1)),
        'relative_joint_acceleration_m_s2': stats(np.linalg.norm(
            accel[triple, 1:]-accel[triple, :1], axis=-1)),
        'missing_edges_never_filled': True}
    if theta is not None:
        result['rotations_so3'] = rotation_motion_summary(theta, timestamps, valid, reference_frame_indices)
    return result


def evaluate(result, target, original_mask, common=None):
    arrays, meta = result['arrays'], result['meta']
    uv, depths = project_result(result)
    errors = np.linalg.norm(uv-target, axis=-1)
    selected, selected_source = selection_mask(result, original_mask)
    finite = np.isfinite(arrays['joints_reference_m']).all((2, 3)) & (arrays['frame_status'] > 0)
    report = {'frames': len(finite), 'selection_mask_source': selected_source, 'cameras': {}, 'hands': {}}
    for v, cam in enumerate(meta['camera_ids']):
        camera = {}
        for h, side in enumerate(meta['hand_sides']):
            sides = {}
            scopes = {'all_original_sdk': original_mask[:, v, h],
                'inlier_original_sdk': selected[:, v, h],
                'excluded_original_sdk': original_mask[:, v, h] & ~selected[:, v, h]}
            if 'observation_weight' in arrays:
                weights = np.asarray(arrays['observation_weight'], float)
                if weights.shape != original_mask.shape:
                    raise ValueError('Observation weights must follow[time,camera,hand,joint]')
                scopes['downweighted_original_sdk'] = (original_mask[:, v, h]
                    & (weights[:, v, h] > 0) & (weights[:, v, h] < 1))
                sides['observation_weight'] = stats(weights[:, v, h][original_mask[:, v, h]])
            if common is not None:
                scopes['common_finite_original_sdk'] = original_mask[:, v, h] & common[:, h, None]
            for scope, support in scopes.items():
                groups = {}
                for group, joints in GROUPS.items():
                    e = errors[:, v, h, joints]
                    m = support[:, joints]
                    groups[group] = {**stats(e[m]), 'original_observation_items': int(m.sum()),
                        'no_projected_pose_items': int((m & ~np.isfinite(e)).sum())}
                sides[scope] = groups
            sides['per_joint_original_sdk'] = {name: stats(errors[:, v, h, j][original_mask[:, v, h, j]])
                for j, name in enumerate(JOINTS)}
            width, height = meta['camera_manifests'][cam]['resolution']
            projected = uv[:, v, h]
            supported = np.isfinite(projected).all(-1)
            in_image = supported & (projected[..., 0] >= 0) & (projected[..., 0] < width)
            in_image &= (projected[..., 1] >= 0) & (projected[..., 1] < height)
            sides['image_and_depth_bounds'] = {'finite_projected_joint_items': int(supported.sum()),
                'projected_out_of_image_joint_items': int((supported & ~in_image).sum()),
                'nonpositive_depth_joint_items': int((np.isfinite(depths[:, v, h]) & (depths[:, v, h] <= 0)).sum())}
            camera[side] = sides
        report['cameras'][cam] = camera
    for h, side in enumerate(meta['hand_sides']):
        status = arrays['frame_status'][:, h]
        valid = finite[:, h]
        ids = np.flatnonzero(valid)
        xyz = arrays['joints_reference_m'][:, h].astype(float)
        bones = {}
        for a, b in EDGES:
            values = np.linalg.norm(xyz[:, b]-xyz[:, a], axis=-1)*1000
            values = values[valid]
            bones[JOINTS[a]+'__'+JOINTS[b]] = {**stats(values),
                'range_mm': float(np.ptp(values)) if len(values) else None,
                'std_mm': float(np.std(values)) if len(values) else None}
        report['hands'][side] = {'observed_pose_frames': int((status == 1).sum()),
            'interpolated_pose_frames': int((status == 2).sum()), 'finite_pose_frames': int(valid.sum()),
            'first_finite_reference_frame': int(arrays['reference_frame_indices'][ids[0]]) if len(ids) else None,
            'last_finite_reference_frame': int(arrays['reference_frame_indices'][ids[-1]]) if len(ids) else None,
            'unresolved_interior_frames': int((~valid[ids[0]:ids[-1]+1]).sum()) if len(ids) else None,
            'motion': motion_summary(xyz, arrays['timestamps_ns'], valid, arrays['theta'][:, h],
                arrays['reference_frame_indices']), 'bone_lengths_mm': bones,
            'mcp_width_mm': stats(np.linalg.norm(xyz[valid, 5]-xyz[valid, 17], axis=-1)*1000),
            'absolute_axis_angle_component_rad': stats(np.abs(arrays['theta'][valid, h])),
            'anatomical_joint_limits_verified': False}
        if common is not None:
            report['hands'][side]['motion_common_finite'] = motion_summary(xyz,
                arrays['timestamps_ns'], valid & common[:, h], arrays['theta'][:, h],
                arrays['reference_frame_indices'])
    return report, uv


def paired_comparison(before, after):
    for name in ('camera_ids', 'hand_sides'):
        if before['meta'][name] != after['meta'][name]:
            raise ValueError('Fair comparison requires identical camera and hand order')
    for name in ('timestamps_ns', 'frame_indices', 'reference_frame_indices'):
        np.testing.assert_array_equal(before['arrays'][name], after['arrays'][name])
    target, mask, fingerprint = original_targets(before)
    other_target, other_mask, other_fingerprint = original_targets(after)
    if {cam: row['sha256'] for cam, row in fingerprint.items()} != {
            cam: row['sha256'] for cam, row in other_fingerprint.items()}:
        raise ValueError('Comparisons must use identical frozen SDK observation bytes')
    np.testing.assert_array_equal(mask, other_mask)
    np.testing.assert_allclose(target, other_target, atol=0, rtol=0, equal_nan=True)
    common = np.isfinite(before['arrays']['joints_reference_m']).all((2, 3))
    common &= np.isfinite(after['arrays']['joints_reference_m']).all((2, 3))
    common &= (before['arrays']['frame_status'] > 0) & (after['arrays']['frame_status'] > 0)
    b, buv = evaluate(before, target, mask, common)
    a, auv = evaluate(after, target, mask, common)
    return {'before': b, 'after': a, 'observation_fingerprints': fingerprint,
        'common_finite_pose_frames_per_hand': dict(zip(before['meta']['hand_sides'], common.sum(0).astype(int).tolist()))}, buv, auv


def raw_variant(result):
    source = Path(result['path']).parent
    path = source/'raw/manifest.json'
    if not path.is_file():
        path = source/'raw_manifest.json'
    return load_result(path, result['meta']) if path.is_file() else None


def review_plan(before, after, bad_frames, before_uv=None, after_uv=None):
    target, mask, _ = original_targets(before)
    n = len(mask)
    uniform = np.rint(np.linspace(0, n-1, min(16, n))).astype(int).tolist()
    refs = before['arrays']['reference_frame_indices']
    indices = set(uniform)
    indices.update(int(i) for i in np.flatnonzero(np.isin(refs, bad_frames)))
    plan = []
    for i in sorted(indices):
        row = {'reference_frame_index': int(refs[i]),
            'timestamp_ns': int(before['arrays']['timestamps_ns'][i]),
            'reason': 'user_flagged' if refs[i] in bad_frames else 'uniform16',
            'camera_native_frames': dict(zip(before['meta']['camera_ids'], before['arrays']['frame_indices'][i].astype(int).tolist())),
            'sdk_available_tips': {cam: {side: int(mask[i, v, h, GROUPS['tips']].sum())
                for h, side in enumerate(before['meta']['hand_sides'])}
                for v, cam in enumerate(before['meta']['camera_ids'])},
            'manual_review_required': ['Confirm identity and genuinely visible fingertips on original image.',
                'Do not annotate hidden fingertips as manual ground truth.',
                'SDK point availability does not establish visibility.']}
        if before_uv is not None and after_uv is not None:
            row['sdk_agreement_px'] = {}
            for v, cam in enumerate(before['meta']['camera_ids']):
                per_hand = {}
                for h, side in enumerate(before['meta']['hand_sides']):
                    per_hand[side] = {}
                    for label, prediction in (('before', before_uv), ('after', after_uv)):
                        error = np.linalg.norm(prediction[i, v, h]-target[i, v, h], axis=-1)
                        per_hand[side][label] = {group: stats(error[joints][mask[i, v, h, joints]])
                            for group, joints in GROUPS.items()}
                row['sdk_agreement_px'][cam] = per_hand
        plan.append(row)
    return plan


def render_review(before, after, buv, auv, plan, output):
    arrays, meta = before['arrays'], before['meta']
    targets, target_mask, _ = original_targets(before)
    indices = {int(index): i for i, index in enumerate(arrays['reference_frame_indices'])}
    for cam_index, cam in enumerate(meta['camera_ids']):
        source = meta['camera_manifests'][cam]
        capture = cv2.VideoCapture(source['source_video'])
        if not capture.isOpened():
            raise RuntimeError('Cannot decode review source: '+source['source_video'])
        from ego_hand_pipeline.config import RectificationConfig
        from ego_hand_pipeline.rectification import prepare_rectification
        geometry = None
        proof = source.get('rectification', {})
        if proof.get('enabled', 'R_rectification' in proof):
            settings = RectificationConfig(**source['config']['rectification'])
            geometry = prepare_rectification(source['original_calibration'], settings, cam)
        try:
            for row in plan:
                frame_id = row['camera_native_frames'][cam]
                if frame_id < 0:
                    continue
                i = indices[row['reference_frame_index']]
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
                ok, image = capture.read()
                if not ok:
                    raise RuntimeError('Review frame decode failed')
                if geometry is not None:
                    image = geometry.apply(image)
                panels = []
                for label, points in (('BEFORE', buv[i, cam_index]), ('AFTER', auv[i, cam_index])):
                    panel = image.copy()
                    for h, side in enumerate(meta['hand_sides']):
                        for point in targets[i, cam_index, h][target_mask[i, cam_index, h]]:
                            cv2.circle(panel, tuple(np.rint(point).astype(int)), 4, (50, 220, 50), -1, cv2.LINE_AA)
                        p = points[h]
                        if not np.isfinite(p).all():
                            continue
                        pixel = np.rint(np.clip(p, -100000, 100000)).astype(int)
                        color = (0, 0, 255) if side == 'right' else (255, 170, 0)
                        for a, b in EDGES:
                            cv2.line(panel, tuple(pixel[a]), tuple(pixel[b]), color, 2, cv2.LINE_AA)
                    cv2.putText(panel, f'{label} {cam} ref{row["reference_frame_index"]} native{frame_id}',
                        (18, 34), cv2.FONT_HERSHEY_SIMPLEX, .8, (255,255,255), 2, cv2.LINE_AA)
                    cv2.putText(panel, 'Green: SDK predictions (NOT ground truth); red: right3D; blue: left3D',
                        (18, 68), cv2.FONT_HERSHEY_SIMPLEX, .58, (255,255,255), 2, cv2.LINE_AA)
                    panels.append(cv2.resize(panel, (800, 600), interpolation=cv2.INTER_AREA))
                cv2.imwrite(str(output/f'ref{row["reference_frame_index"]:04d}_{cam}.jpg'), np.concatenate(panels, axis=1))
        finally:
            capture.release()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--before', type=Path, required=True)
    parser.add_argument('--after', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--bad-frames', type=int, nargs='*', default=[253, 383, 769, 1933])
    parser.add_argument('--review-images', action='store_true')
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(message)s')
    args.output.mkdir(parents=True, exist_ok=True)
    before = load_result(args.before)
    after = load_result(args.after) if args.after else before
    report, buv, auv = paired_comparison(before, after)
    report.update(schema='ego-pose-accuracy-diagnostic/v1', ground_truth_available=False,
        before_manifest={'path': before['path'], 'sha256': before['manifest_sha256']},
        after_manifest={'path': after['path'], 'sha256': after['manifest_sha256']},
        limits=['All residuals measure consistency with frozen SDK predictions, not absolute2D or3D accuracy.',
            'All-original, inlier and excluded targets are reported separately; dropping a difficult target cannot create hidden improvement.',
            'Common-finite metrics must be read together with pose coverage; missing predictions are never assigned zero error.',
            'Reduced acceleration and constant bone lengths do not establish correct motion or anatomy.',
            'No manually verified visible-fingertip ground truth is available.'])
    for label, result in (('before', before), ('after', after)):
        raw = raw_variant(result)
        if raw is not None:
            target, mask, _ = original_targets(result)
            report[label+'_raw'], _ = evaluate(raw, target, mask)
    guide = review_plan(before, after, args.bad_frames, buv, auv)
    write(args.output/'metrics.json', report)
    write(args.output/'review_guide.json', {'frames': guide, 'manual_labels_exist': False,
        'instructions': 'Select20clear genuinely visible frames per side for manual marking if absolute accuracy evaluation is required; never invent hidden-finger truth.'})
    if args.review_images:
        images = args.output/'review'; images.mkdir(exist_ok=True)
        render_review(before, after, buv, auv, guide, images)
    LOG.info('Pose evaluation complete: %s', args.output/'metrics.json')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
