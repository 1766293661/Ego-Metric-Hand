"""Optional centered SO(3) filtering of MANO's 15 local rotations only."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def _cadence(times):
    differences = np.diff(times).astype(np.float64)
    positive = differences[differences > 0]
    return float(np.median(positive)) if positive.size else None


def _smooth(theta, timestamps_ns, valid, window_length, sigma_frames, cadence):
    theta = np.asarray(theta)
    times = np.asarray(timestamps_ns)
    valid = np.asarray(valid, bool)
    if theta.ndim != 2 or theta.shape[1] != 48 or times.shape != (len(theta),) or valid.shape != (len(theta),):
        raise ValueError('Expected theta[T,48], timestamps_ns[T], and valid[T]')
    if theta.dtype.kind != 'f' or times.dtype.kind not in 'iu' or not np.isfinite(times).all():
        raise ValueError('Pose must be floating point and timestamps must be integer nanoseconds')
    if (isinstance(window_length, bool) or int(window_length) != window_length
            or window_length < 3 or window_length % 2 != 1):
        raise ValueError('window_length must be an odd integer >= 3')
    if not np.isfinite(sigma_frames) or sigma_frames < 0:
        raise ValueError('sigma_frames must be finite and nonnegative')
    window_length = int(window_length)
    out = theta.copy()
    good = valid & np.isfinite(theta).all(-1)
    # Subtract integer timestamps before converting to float to retain ns
    # precision on epoch-scale timestamps.
    dt = np.diff(times)
    continuous = ((dt > 0) & (dt >= cadence*.5) & (dt <= cadence*1.5)
                  if cadence is not None else np.zeros(len(dt), bool))
    start = good & np.r_[True, ~good[:-1] | ~continuous]
    segments = np.cumsum(start)
    changed = 0
    if sigma_frames > 0 and cadence is not None:
        radius = window_length//2
        for i in np.flatnonzero(good):
            ids = np.arange(max(0, i-radius), min(len(theta), i+radius+1))
            ids = ids[good[ids] & (segments[ids] == segments[i])]
            if len(ids) < 3:
                continue
            base = Rotation.from_rotvec(theta[i, 3:].reshape(15, 3))
            others = Rotation.from_rotvec(theta[ids, 3:].reshape(-1, 3))
            references = Rotation.from_matrix(np.tile(base.as_matrix(), (len(ids), 1, 1)))
            tangent = (others*references.inv()).as_rotvec().reshape(len(ids), 15, 3)
            offsets = (times[ids]-times[i]).astype(np.float64)/cadence
            weights = np.exp(-.5*(offsets/sigma_frames)**2)
            weights /= weights.sum()
            filtered = (Rotation.from_rotvec(np.sum(tangent*weights[:, None, None], axis=0))*base)
            out[i, 3:] = filtered.as_rotvec().reshape(45)
            changed += 1
    assert np.array_equal(out[:, :3], theta[:, :3], equal_nan=True)
    assert np.array_equal(out[~good], theta[~good], equal_nan=True)
    report = {
        'enabled': sigma_frames > 0,
        'method': 'centered_local15_SO3_Gaussian/v1',
        'window_length': int(window_length), 'sigma_frames': float(sigma_frames),
        'timestamp_cadence_ns': cadence, 'timestamp_weights': 'actual offset divided by global median positive capture cadence',
        'timestamp_break_policy': 'nonpositive dt or dt outside [0.5,1.5] median cadence; never cross unavailable pose',
        'timestamp_breaks': int((~continuous).sum()), 'valid_frames': int(good.sum()),
        'processed_frames': changed, 'segments': int(start.sum()),
        'global_root_exactly_preserved': True, 'missing_values_preserved': True,
        'endpoint_extrapolation': False, 'coordinate_or_pose_filling': False,
    }
    return out, report


def smooth_local_rotations(theta, timestamps_ns, valid, window_length=7, sigma_frames=1.0):
    """Filter only local MANO rotations, preserving root and missing poses.

    This is an offline centered filter; it may attenuate real fast motion.
    Epoch timestamps are retained as integers until the offset subtraction.
    Segments shorter than three available poses are left unchanged.
    """
    times = np.asarray(timestamps_ns)
    return _smooth(theta, times, valid, window_length, sigma_frames, _cadence(times))


def filter_pose_chunks(manifest, output_dir, models, window_length=7, sigma_frames=1.0):
    """Write filtered chunks while preserving all genuine input arrays.

    Only compact timestamps are retained across the sequence. A pose chunk
    plus at most one radius of neighbors is loaded for each output chunk;
    only 21 joints are evaluated, never the complete video or mesh.
    """
    from .exporting import ChunkedResultWriter, _evaluate_model, load_chunk, _safe

    rows = manifest['chunks']
    n = int(manifest['frames'])
    times = np.empty(n, np.int64)
    position = 0
    for row in rows:
        if row['start'] != position:
            raise ValueError('Pose chunks must cover contiguous frames')
        with np.load(row['path'], allow_pickle=False) as archive:
            t = archive['timestamps_ns']
            if t.dtype.kind not in 'iu' or t.ndim != 1 or len(t) != row['frames']:
                raise ValueError('Pose chunk length disagrees with its manifest')
            times[position:position+len(t)] = t
        position += row['frames']
    if position != n:
        raise ValueError('Pose chunks do not cover the manifest frame count')
    cadence = _cadence(times)
    # Validate all parameters even for an empty recording before creating output.
    _smooth(np.empty((0, 48), np.float32), np.empty(0, np.int64), np.empty(0, bool),
            window_length, sigma_frames, cadence)
    radius = window_length//2
    writer = ChunkedResultWriter(Path(output_dir)/'final', manifest['camera_ids'], manifest['hand_sides'])
    reports = []
    maximum_buffer = 0
    for row in rows:
        begin, end = row['start'], row['start']+row['frames']
        a, b = max(0, begin-radius), min(n, end+radius)
        pieces = []
        for neighbor in rows:
            left, right = neighbor['start'], neighbor['start']+neighbor['frames']
            if left < b and right > a:
                arrays = load_chunk(neighbor['path'])
                pieces.append({key: value[max(a, left)-left:min(b, right)-left] for key, value in arrays.items()})
        context = {key: np.concatenate([piece[key] for piece in pieces]) for key in pieces[0]}
        keep = slice(begin-a, end-a)
        output = {key: value[keep].copy() for key, value in context.items()}
        maximum_buffer = max(maximum_buffer, b-a)
        for h, side in enumerate(manifest['hand_sides']):
            valid = ((context['frame_status'][:, h] > 0)
                     & np.isfinite(context['theta'][:, h]).all(-1)
                     & np.isfinite(context['translation_m'][:, h]).all(-1))
            theta, report = _smooth(context['theta'][:, h], times[a:b], valid,
                                    window_length, sigma_frames, cadence)
            output['theta'][:, h] = theta[keep]
            selected = valid[keep]
            xyz = _evaluate_model(models[side], output['theta'][:, h], output['translation_m'][:, h], selected)
            previous = output['joints_reference_m'][:, h]
            if not np.array_equal(xyz[selected, 0], previous[selected, 0]):
                raise RuntimeError('Local rotation filter changed the physical MANO wrist')
            # A pose marked unavailable remains unavailable exactly as supplied.
            # Re-evaluate only finite supported poses, never create endpoint data.
            output['joints_reference_m'][selected, h] = xyz[selected]
            reports.append({**report, 'side': side, 'start': begin, 'frames': end-begin,
                            'physical_wrist_max_difference_m': 0.0})
        writer.write(output)
    result = copy.deepcopy(manifest)
    result.update(writer.finish())
    result['local_rotation_filter_report'] = {
        'enabled': sigma_frames > 0, 'method': 'centered_local15_SO3_Gaussian/v1',
        'window_length': int(window_length), 'sigma_frames': float(sigma_frames),
        'timestamp_cadence_ns': cadence, 'maximum_buffered_pose_frames': maximum_buffer,
        'all_video_frames_in_memory': False, 'full_mesh_evaluated': False,
        'global_root_exactly_preserved': True, 'translation_exactly_preserved': True,
        'physical_wrist_max_difference_m': 0.0,
        'original_observations_masks_weights_status_preserved': True,
        'chunk_reports': reports,
    }
    (Path(output_dir)/'final/manifest.json').write_text(json.dumps(_safe(result), indent=2, allow_nan=False), encoding='utf8')
    return result
