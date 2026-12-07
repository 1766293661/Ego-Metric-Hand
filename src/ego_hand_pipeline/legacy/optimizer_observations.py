"""Keep measured RTMPose pixels separate from probabilistic tracker targets.

Tracker reliability is a weight, never a replacement detection confidence.
Predictions may constrain a fit below the detector threshold, but never become
ground truth in reprojection diagnostics or extend the measured sequence edges.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


TRACKER_ARRAY_KEYS = (
    'tracker_keypoints', 'tracker_scores', 'tracker_source',
    'tracker_valid_mask', 'tracker_observed_mask', 'tracker_tracked_mask',
    'tracker_frame_status', 'tracker_kf_covariance',
)


@dataclass
class ObservationInputs:
    targets: np.ndarray
    weights: np.ndarray
    measurement_mask: np.ndarray
    measurement_frames: np.ndarray
    input_mask: np.ndarray
    tracked_joint_mask: np.ndarray
    tracked_frames: np.ndarray
    usable: np.ndarray
    measured_span: np.ndarray
    has_tracker: bool


def observation_inputs(data, config):
    """Return loss targets/weights and independent, current-frame truth masks.

    Coordinates use [T,V,21,2]. Optional native frame IDs/resolutions gate both
    kinds of input. ``detection_valid`` gates measurements only: a detector miss
    is precisely when a valid KF/LK prediction needs to remain usable.
    """
    raw = np.asarray(data['keypoints'])
    scores = np.asarray(data['scores'])
    if raw.ndim != 4 or raw.shape[2:] != (21, 2) or scores.shape != raw.shape[:-1]:
        raise ValueError('Expected keypoints[T,V,21,2], scores[T,V,21]')
    n, v = raw.shape[:2]
    threshold = float(getattr(config, 'score_threshold', .3))
    minimum = int(getattr(config, 'minimum_unique_joints', 6))
    if not 0 <= threshold <= 1 or not 1 <= minimum <= 21:
        raise ValueError('Invalid detection threshold or unique joint minimum')
    present = np.ones((n, v), bool)
    if 'frame_indices' in data:
        indices = np.asarray(data['frame_indices'])
        if indices.shape != (n, v):
            raise ValueError('Expected native camera frame_indices[T,V]')
        present &= indices >= 0
    resolution = np.asarray(data.get('resolution', np.full((v, 2), np.inf)))
    if resolution.shape != (v, 2) or np.any(resolution <= 0):
        raise ValueError('Expected positive camera resolutions[V,2]')

    def pixel_mask(points):
        return (np.isfinite(points).all(-1) & present[..., None]
                & (points[..., 0] >= 0) & (points[..., 1] >= 0)
                & (points[..., 0] < resolution[None, :, None, 0])
                & (points[..., 1] < resolution[None, :, None, 1]))

    measured = pixel_mask(raw) & np.isfinite(scores) & (scores >= threshold)
    if 'detection_valid' in data:
        detection = np.asarray(data['detection_valid'], dtype=bool)
        if detection.shape != (n, v):
            raise ValueError('Expected detection_valid[T,V]')
        measured &= detection[..., None]
    quality = np.asarray(data.get('observation_weight', np.ones(scores.shape)), dtype=float)
    if (quality.shape != scores.shape or not np.isfinite(quality).all()
            or np.any((quality < 0) | (quality > 1))):
        raise ValueError('observation_weight must contain finite weights in[0,1] with shape[T,V,21]')
    measured &= quality > 0
    observed = measured.any(axis=1).sum(-1) >= minimum
    measured_span = np.zeros(n, bool)
    measured_ids = np.flatnonzero(measured.any(axis=(1, 2)))
    if len(measured_ids):
        measured_span[measured_ids[0]:measured_ids[-1] + 1] = True

    targets = np.asarray(data.get('optimizer_keypoints', raw)).copy()
    if targets.shape != raw.shape:
        raise ValueError('optimizer_keypoints must match raw keypoints')
    if np.any(np.isfinite(targets).all(-1) & ~np.isfinite(raw).all(-1)):
        raise ValueError('Filtered targets may not manufacture missing observations')
    if np.any(measured & ~np.isfinite(targets).all(-1)):
        raise ValueError('Every measured pixel needs a finite optimizer target')
    weights = np.where(measured, np.clip(np.nan_to_num(scores, nan=0.), 0, 1)**2, 0.)*quality
    tracked_joint = np.zeros(scores.shape, bool)
    tracked_frames = np.zeros(n, bool)
    has_tracker = 'tracker_keypoints' in data
    if has_tracker:
        required = ('tracker_scores', 'tracker_source', 'tracker_valid_mask')
        if any(key not in data for key in required):
            raise ValueError('Tracker targets require scores, source and valid_mask provenance')
        tracked = np.asarray(data['tracker_keypoints'])
        reliability = np.asarray(data['tracker_scores'])
        source = np.asarray(data['tracker_source'])
        valid = np.asarray(data['tracker_valid_mask'], dtype=bool)
        if (tracked.shape != raw.shape or reliability.shape != scores.shape
                or source.shape != scores.shape or valid.shape != (n, v)):
            raise ValueError('Tracker arrays must share the native multiview timeline')
        if np.any((source < 0) | (source > 6)):
            raise ValueError('Unknown tracker source code')
        # Cold-start template pixels (6) make the exported numerical sequence
        # complete, but provide no evidence for 3D reconstruction.
        accepted = (pixel_mask(tracked) & valid[..., None]
                    & np.isfinite(reliability) & (reliability > 0)
                    & (source >= 1) & (source <= 5)
                    & measured_span[:, None, None])
        targets[accepted] = tracked[accepted]
        weights[accepted] = np.clip(reliability[accepted], 0, 1)**2
        tracked_joint = accepted & ((source >= 3) | ~measured)
        # Strong current-frame pixels + independently tracked points may
        # jointly meet the unique-joint gate. A lone predicted wrist cannot.
        supported = (accepted | measured).any(axis=1).sum(-1) >= minimum
        tracked_frames = supported & tracked_joint.any(axis=(1, 2))
    usable = observed | tracked_frames
    times = np.asarray(data.get('timestamps_ns', np.arange(n)*16_666_667), dtype=np.int64)
    if times.shape != (n,) or np.any(np.diff(times) <= 0):
        raise ValueError('Reference timestamps must be strictly increasing')
    maximum_gap = float(getattr(config, 'max_inferred_gap_s', .25))
    ids = np.flatnonzero(usable)
    for a, b in zip(ids[:-1], ids[1:]):
        if b > a + 1 and (int(times[b]) - int(times[a]))/1e9 <= maximum_gap:
            usable[a:b + 1] = True
    usable &= measured_span
    # Preserve the legacy six-joint frame gate when no tracker is supplied.
    measurement_support = usable if has_tracker else observed
    measured &= measurement_support[:, None, None]
    weights *= measurement_support[:, None, None]
    input_mask = weights > 0
    tracked_joint &= input_mask
    tracked_frames &= usable
    return ObservationInputs(targets, weights, measured, observed, input_mask,
                             tracked_joint, tracked_frames, usable,
                             measured_span, has_tracker)
