"""Savitzky-Golay filtering of finite 3D pose segments, never 2D observations.

The default filters all camera-coordinate XYZ channels, including the wrist.
This function does not filter rotation parameters or impose hand bone lengths;
the caller must refit fixed-shape MANO and enforce 2D reprojection constraints.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import savgol_filter


@dataclass(frozen=True)
class SavgolResult:
    joints_m: np.ndarray
    covered: np.ndarray
    metadata: dict


def _integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f'{name} must be an integer')
    return int(value)


def _segments(valid, irregular_edges):
    start = None
    for index, available in enumerate(valid):
        if start is not None and (not available or (index and irregular_edges[index-1])):
            yield start, index
            start = None
        if available and start is None:
            start = index
    if start is not None:
        yield start, len(valid)


def smooth_positions(
    joints_m,
    valid=None,
    timestamps=None,
    *,
    window_length=7,
    polyorder=2,
    root_index=None,
    cadence_tolerance=.1,
):
    """Return filtered positions, a filter-coverage mask and audit metadata.

    Input is ``[T, J, 3]`` in metres. ``valid`` concerns available 3D poses,
    including already labelled interior 3D interpolation, not visibility or 2D
    observations. An unavailable or nonfinite pose remains entirely NaN.

    ``timestamps`` may be seconds or integer nanoseconds. Savitzky-Golay uses
    uniform frame steps: edges whose interval differs from the median cadence
    by more than ``cadence_tolerance`` split the sequence. No resampling occurs.
    Each remaining segment is filtered independently. For a short segment the
    largest available odd window is used only if it exceeds ``polyorder+1``;
    shorter segments remain unchanged and uncovered.

    SciPy's ``mode='interp'`` fits the endpoint polynomial to an existing
    in-segment window and evaluates existing samples. It does not repeat edge
    values or create any pose before/after the available segment. The centered
    offline filter uses surrounding samples without a causal smoothing delay.

    With ``root_index=None`` every XYZ channel is filtered. With a root index,
    only root-relative nonroot joints are filtered and the input root is kept
    exactly. Rotation interpolation remains the caller's SLERP operation.
    """
    window_length = _integer(window_length, 'window_length')
    polyorder = _integer(polyorder, 'polyorder')
    if window_length < 3 or window_length % 2 != 1:
        raise ValueError('window_length must be an odd integer of at least 3')
    if polyorder < 0 or window_length <= polyorder+1:
        raise ValueError('window_length must exceed polyorder+1 to provide smoothing')
    if not np.isfinite(cadence_tolerance) or not 0 < cadence_tolerance < 1:
        raise ValueError('cadence_tolerance must be finite and between zero and one')
    joints = np.asarray(joints_m, dtype=np.float64)
    if joints.ndim != 3 or joints.shape[2] != 3 or joints.shape[1] < 1:
        raise ValueError('joints_m must have shape [T, J, 3] in metres')
    count, joint_count, _ = joints.shape
    available = np.isfinite(joints).all(axis=(1, 2))
    if valid is not None:
        mask = np.asarray(valid)
        if mask.shape != (count,):
            raise ValueError('valid must have shape [T]')
        if np.issubdtype(mask.dtype, np.number) and not np.isfinite(mask).all():
            raise ValueError('valid cannot contain nonfinite values')
        available &= mask.astype(bool)
    if root_index is not None:
        root_index = _integer(root_index, 'root_index')
        if not 0 <= root_index < joint_count or joint_count < 2:
            raise ValueError('root_index requires at least two joints and must be in range')
    irregular_edges = np.zeros(max(0, count-1), dtype=bool)
    cadence = None
    max_relative_deviation = 0.
    if timestamps is not None:
        raw_times = np.asarray(timestamps)
        if raw_times.shape != (count,) or not np.issubdtype(raw_times.dtype, np.number):
            raise ValueError('timestamps must have shape [T] and contain numeric values')
        # Subtract integer epoch ns before converting to floating point.
        times = np.asarray(raw_times-raw_times[0], dtype=np.float64) if count else np.zeros(0)
        if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
            raise ValueError('timestamps must be finite and strictly increasing')
        if count > 1:
            intervals = np.diff(times)
            cadence = float(np.median(intervals))
            deviation = np.abs(intervals/cadence-1)
            max_relative_deviation = float(deviation.max())
            irregular_edges = deviation > cadence_tolerance
    output = joints.copy()
    output[~available] = np.nan
    covered = np.zeros(count, dtype=bool)
    runs = []
    indices = np.arange(joint_count)
    if root_index is not None:
        indices = indices[indices != root_index]
    for start, stop in _segments(available, irregular_edges):
        length = stop-start
        actual_window = min(window_length, length if length % 2 else length-1)
        entry = {'start':int(start), 'stop_exclusive':int(stop), 'frames':int(length)}
        if actual_window <= polyorder+1:
            entry.update(status='unchanged_too_short_for_polynomial_smoothing', window_length=None)
            runs.append(entry)
            continue
        values = joints[start:stop, indices, :].copy()
        if root_index is not None:
            values -= joints[start:stop, root_index:root_index+1, :]
        smoothed = savgol_filter(values, actual_window, polyorder, axis=0, mode='interp')
        if root_index is not None:
            smoothed += joints[start:stop, root_index:root_index+1, :]
        if not np.isfinite(smoothed).all():
            raise FloatingPointError('Savitzky-Golay produced nonfinite coordinates')
        output[start:stop, indices, :] = smoothed
        covered[start:stop] = True
        entry.update(status='filtered', window_length=int(actual_window))
        runs.append(entry)
    displacement = np.linalg.norm(output[covered]-joints[covered], axis=-1)
    metadata = {
        'method':'Savitzky-Golay', 'implementation':'scipy.signal.savgol_filter',
        'window_length':window_length, 'polyorder':polyorder, 'axis':'time',
        'boundary_mode':'interp', 'units':'metres', 'root_index':root_index,
        'root_policy':'smooth_all_coordinates_including_root' if root_index is None else 'preserve_input_root_exactly',
        'rotation_parameters_filtered':False,
        'geometry_policy':'independent XYZ channels; refit fixed-shape MANO with 2D reprojection constraints',
        'boundary_policy':'in-segment polynomial endpoint fit; no repeated-edge padding or extrapolated frames',
        'invalid_policy':'whole 3D pose is NaN; no forward/backfill',
        'time_policy':'split before nonuniform intervals; no resampling',
        'cadence_tolerance':float(cadence_tolerance),
        'median_interval_input_units':cadence,
        'max_relative_interval_deviation':max_relative_deviation,
        'timestamp_split_after_indices':np.flatnonzero(irregular_edges).tolist(),
        'filtered_frames':int(covered.sum()), 'segments':runs,
        'mean_joint_correction_mm':float(displacement.mean()*1000) if displacement.size else 0.,
        'max_joint_correction_mm':float(displacement.max()*1000) if displacement.size else 0.,
    }
    return SavgolResult(joints_m=output, covered=covered, metadata=metadata)
