"""Bounded two-hand identity association; predictions never become pixels.

Tracks use normalized image coordinates, actual capture time and a constant
velocity Kalman model. SDK handedness is soft evidence. Screen position is a
bootstrap hint, not an instruction to rename hands when they cross. Anatomical
side remains an estimate; this module does not establish cross-camera identity.
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, is_dataclass
import itertools
import math
from typing import Mapping

import numpy as np


@dataclass(frozen=True)
class HandIdentitySettings:
    max_missing_s: float = 1.
    # Soft association horizon: beyond this age SDK evidence gains weight.
    # The state still predicts until max_missing_s, never emitting its pixels.
    max_prediction_s: float = .5
    bootstrap_handedness: float = .8
    history_frames: int = 32
    measurement_sigma: float = .012
    acceleration_sigma: float = 2.
    gate_mahalanobis: float = 36.
    ambiguity_margin: float = 1.
    sdk_weight: float = 1.25
    position_weight: float = .6
    missing_cost: float = 8.
    min_valid_joints: int = 6
    max_label_disagreement_s: float = .06
    max_label_disagreement_frames: int = 3
    screen_left_side: str = 'left'

    @classmethod
    def from_config(cls, config=None):
        if config is None:
            return cls()
        values = dict(config) if isinstance(config, Mapping) else (
            asdict(config) if is_dataclass(config) else vars(config))
        # Accept either the tracking settings or the entire pipeline config.
        if 'tracking' in values:
            return cls.from_config(values['tracking'])
        aliases = {'identity_lost_timeout_s': 'max_missing_s',
            'identity_max_prediction_s': 'max_prediction_s',
            'identity_bootstrap_handedness': 'bootstrap_handedness'}
        fields = cls.__dataclass_fields__
        selected = {aliases.get(k, k): v for k, v in values.items()
            if aliases.get(k, k) in fields}
        return cls(**selected)

    def validate(self):
        for name in ('max_missing_s', 'max_prediction_s', 'measurement_sigma',
                     'acceleration_sigma', 'gate_mahalanobis', 'missing_cost', 'max_label_disagreement_s'):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be finite and positive')
        if self.max_prediction_s > self.max_missing_s:
            raise ValueError('max_prediction_s cannot exceed max_missing_s')
        for name in ('sdk_weight', 'position_weight', 'ambiguity_margin'):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f'{name} must be finite and nonnegative')
        if not 0 <= self.bootstrap_handedness <= 1:
            raise ValueError('bootstrap_handedness must be a probability')
        if (isinstance(self.history_frames, bool) or not isinstance(self.history_frames, int)
                or self.history_frames < 2):
            raise ValueError('history_frames must be an integer of at least2')
        if not 1 <= self.min_valid_joints <= 21:
            raise ValueError('min_valid_joints must be between1 and21')
        if (isinstance(self.max_label_disagreement_frames, bool)
                or not isinstance(self.max_label_disagreement_frames, int)
                or self.max_label_disagreement_frames < 1):
            raise ValueError('max_label_disagreement_frames must be a positive integer')
        if self.screen_left_side not in ('left', 'right'):
            raise ValueError('screen_left_side must be left or right')


def _missing(side, reasons=()):
    return {'hand_id': side, 'track_id': side, 'assigned_side': side,
        'detected': False, 'hand_detected': False, 'observed': False,
        'predicted': False, 'is_prediction': False,
        'keypoints': [[None, None] for _ in range(21)],
        'raw_keypoints': [[None, None] for _ in range(21)],
        'point_valid_mask': [False]*21, 'scores': [None]*21,
        'point_confidence_available': False,
        'normalized_landmarks': [[None, None, None] for _ in range(21)],
        'relative_z_normalized': [None]*21,
        'world_landmarks_m_diagnostic': [[None, None, None] for _ in range(21)],
        'handedness_label': None, 'handedness_score': None,
        'original_sdk_label': None, 'original_sdk_score': None,
        'source_candidate_id': None, 'identity_source': 'missing',
        'trajectory_id': None,
        'identity_margin': None, 'identity_confidence_available': False,
        'anatomical_side_verified': False, 'relabeled': False,
        'rejected_reasons': list(reasons), 'observation_source': 'missing'}


@dataclass
class _Track:
    mean: np.ndarray
    covariance: np.ndarray
    timestamp_ns: int
    observed_ns: int
    history: deque
    trajectory_id: str
    label_history: deque
    conflict_since_ns: int | None = None
    conflict_frames: int = 0
    identity_uncertain: bool = False
    recovery_same_frames: int = 0

    def predict(self, timestamp_ns, acceleration):
        dt = (timestamp_ns-self.timestamp_ns)*1e-9
        transition = np.eye(4)
        transition[:2, 2:] = np.eye(2)*dt
        drive = np.vstack((np.eye(2)*dt*dt/2, np.eye(2)*dt))
        self.mean = transition@self.mean
        self.covariance = transition@self.covariance@transition.T+acceleration**2*(drive@drive.T)
        self.timestamp_ns = timestamp_ns

    def update(self, point, sigma, timestamp_ns):
        measurement = np.eye(2)*sigma**2
        innovation = self.covariance[:2, :2]+measurement
        gain = np.linalg.solve(innovation, self.covariance[:2]).T
        self.mean += gain@(point-self.mean[:2])
        residual = np.eye(4)
        residual[:, :2] -= gain
        # Joseph form keeps the small covariance positive under long replay.
        self.covariance = residual@self.covariance@residual.T+gain@measurement@gain.T
        self.observed_ns = timestamp_ns
        self.history.append((timestamp_ns, float(point[0]), float(point[1])))


class HandIdentityTracker:
    """Associate current candidates with at most two persistent side tracks.

    ``assign`` returns only requested hands, but tracks both sides internally
    so an unwanted opposite hand cannot occupy the requested hand's slot.
    Every returned point comes directly from this invocation's candidate.
    """

    SIDES = ('left', 'right')

    def __init__(self, config=None):
        self.settings = HandIdentitySettings.from_config(config)
        self.settings.validate()
        self._tracks = {}
        self._initialized_sides = set()
        self._trajectory_counter = 0
        self._timestamp_ns = None
        self._resolution = None
        self.last_diagnostics = {}

    def _candidate(self, candidate, index, resolution, domain_mask):
        w, h = resolution
        normalized = np.asarray(candidate['normalized_landmarks'], np.float32)
        if normalized.shape != (21, 3):
            raise ValueError('Expected21 normalized xyz landmarks per candidate')
        raw = normalized[:, :2]*np.asarray([w, h], np.float32)
        valid = (np.isfinite(raw).all(-1) & (raw[:, 0] >= 0) & (raw[:, 0] < w)
            & (raw[:, 1] >= 0) & (raw[:, 1] < h))
        if domain_mask is not None:
            valid &= (raw[:, 0] < w-1) & (raw[:, 1] < h-1)
            ids = np.flatnonzero(valid)
            xy = np.floor(raw[ids]).astype(int)
            x, y = xy[:, 0], xy[:, 1]
            valid[ids] &= (domain_mask[y, x] & domain_mask[y+1, x]
                & domain_mask[y, x+1] & domain_mask[y+1, x+1])
        if valid.sum() < self.settings.min_valid_joints:
            return None
        # Always associate the same anatomical region. Switching between a
        # wrist and a palm centre injects an artificial translation when the
        # wrist leaves the image. MCPs are rigid relative to the hand palm.
        palm = np.asarray([5, 9, 13, 17])
        ids = palm[valid[palm]]
        if len(ids) < 3:
            return None
        point = np.median(normalized[ids, :2], axis=0).astype(float)
        sigma = self.settings.measurement_sigma*(1.5 if len(ids) == 3 else 1.)
        world = np.asarray(candidate.get('world_landmarks_m_diagnostic', np.full((21, 3), np.nan)), np.float32)
        if world.shape != (21, 3):
            raise ValueError('Expected21 diagnostic world landmarks')
        score = candidate.get('handedness_score')
        score = (float(score) if score is not None and np.isfinite(score) and 0 <= score <= 1 else None)
        label = str(candidate.get('handedness_label', '')).lower()
        label = label if label in self.SIDES else None
        identifier = candidate.get('source_candidate_id', index)
        if not isinstance(identifier, (str, int, float, type(None))):
            identifier = str(identifier)
        return {'candidate': candidate, 'index': index, 'id': identifier, 'point': point,
            'sigma': sigma, 'normalized': normalized, 'raw': raw, 'valid': valid,
            'world': world, 'label': label, 'score': score}

    def _cost(self, side, item, timestamp_ns):
        settings, track = self.settings, self._tracks.get(side)
        x = float(np.clip(item['point'][0], .05, .95))
        screen_probability = 1-x if side == settings.screen_left_side else x
        position = -settings.position_weight*math.log(screen_probability)
        label_cost = 0.
        if item['label'] is not None and item['score'] is not None and item['score'] > .5:
            log_odds = min(4., math.log(max(item['score'], .500001)/max(1-item['score'], 1e-6)))
            label_cost = settings.sdk_weight*log_odds*(item['label'] != side)
        if track is None:
            # One transient opposite label must not create a new identity at
            # the position already explained by an established moving track.
            return position+label_cost+(2. if self._tracks else 0.), None
        age = (timestamp_ns-track.observed_ns)*1e-9
        innovation = track.covariance[:2, :2]+np.eye(2)*item['sigma']**2
        delta = item['point']-track.mean[:2]
        distance = float(delta@np.linalg.solve(innovation, delta))
        if distance > settings.gate_mahalanobis:
            return float('inf'), distance
        # Active trajectory dominates transient label/position changes. A
        # stale trajectory loses authority; its pixels are never emitted.
        stale = age > settings.max_prediction_s
        return .5*distance+label_cost*(.5 if stale else .2)+position*.03, distance

    def _label_guard(self, side, item, track, timestamp_ns):
        """Motion alone cannot overrule persistent independent side evidence.

        Record current classifier evidence even when rejecting the association,
        but never update Kalman geometry from a rejected candidate. Missing
        frames do not reset a conflict or manufacture a supporting observation.
        """
        score, label = item['score'], item['label']
        reliable = label is not None and score is not None and score >= self.settings.bootstrap_handedness
        if not reliable:
            if track.identity_uncertain:
                track.recovery_same_frames = 0
                return 'uncertain_identity_requires_reliable_recovery'
            return None
        track.label_history.append((label, score))
        opposition = sum(observed != side for observed, _ in track.label_history)
        if len(track.label_history) >= 8 and opposition/len(track.label_history) > .6:
            track.identity_uncertain = True
        if track.identity_uncertain:
            track.recovery_same_frames = (track.recovery_same_frames+1 if label == side else 0)
            if track.recovery_same_frames < 4:
                return 'accumulated_reliable_sdk_side_conflict'
            # Four consecutive reliable agreements establish a new evidence
            # window. One occasional agreement never erases the old window.
            recovered = list(track.label_history)[-4:]
            track.label_history.clear()
            track.label_history.extend(recovered)
            track.identity_uncertain = False
            track.recovery_same_frames = 0
            track.conflict_since_ns, track.conflict_frames = None, 0
            return None
        if label == side:
            track.conflict_since_ns, track.conflict_frames = None, 0
            return None
        if track.conflict_since_ns is None:
            track.conflict_since_ns = timestamp_ns
        track.conflict_frames = min(track.conflict_frames+1, self.settings.max_label_disagreement_frames+1)
        duration = (timestamp_ns-track.conflict_since_ns)*1e-9
        if (track.conflict_frames > self.settings.max_label_disagreement_frames
                or duration > self.settings.max_label_disagreement_s):
            track.identity_uncertain = True
            track.recovery_same_frames = 0
            return 'persistent_reliable_sdk_side_conflict'
        # A few edge/partial detections do not establish an anatomical side
        # strongly enough to override the next reliable opposite label.
        if len(track.history) < 3:
            return 'unconfirmed_track_opposed_by_reliable_sdk_side'
        return None

    def assign(self, candidates, selected_hands=('right',), resolution=None,
               timestamp_ns=None, domain_mask=None):
        if not selected_hands or set(selected_hands)-set(self.SIDES):
            raise ValueError('Select explicit right and/or left hands')
        if isinstance(timestamp_ns, bool) or not isinstance(timestamp_ns, (int, np.integer)):
            raise ValueError('timestamp_ns must be an integer capture timestamp')
        timestamp_ns = int(timestamp_ns)
        if self._timestamp_ns is not None and timestamp_ns <= self._timestamp_ns:
            raise ValueError('Capture timestamps must strictly increase')
        if resolution is None or len(resolution) != 2 or any(int(x) != x or x <= 1 for x in resolution):
            raise ValueError('Positive integer image resolution is required')
        resolution = tuple(map(int, resolution))
        if self._resolution is not None and resolution != self._resolution:
            raise ValueError('Image resolution changed within one identity stream')
        if domain_mask is not None:
            domain_mask = np.asarray(domain_mask, bool)
            if domain_mask.shape != (resolution[1], resolution[0]):
                raise ValueError('Remap domain dimensions disagree with frame')
        self._timestamp_ns, self._resolution = timestamp_ns, resolution
        expired = []
        for side, track in list(self._tracks.items()):
            if (timestamp_ns-track.observed_ns)*1e-9 > self.settings.max_missing_s:
                expired.append(side)
                del self._tracks[side]
            else:
                track.predict(timestamp_ns, self.settings.acceleration_sigma)
        items, rejected_candidates = [], []
        for index, candidate in enumerate(candidates):
            item = self._candidate(candidate, index, resolution, domain_mask)
            if item is None:
                rejected_candidates.append({'candidate_index': index,
                    'reason': 'insufficient_current_image_or_palm_points'})
            else:
                items.append(item)
        costs = np.full((2, len(items)), np.inf)
        for s, side in enumerate(self.SIDES):
            for j, item in enumerate(items):
                costs[s, j] = self._cost(side, item, timestamp_ns)[0]
        # Enumerating two tracks is exact, includes missing assignments, and
        # enforces exclusivity even when both SDK candidates have one label.
        choices = range(-1, len(items))
        assignments = []
        for pair in itertools.product(choices, repeat=2):
            if pair[0] >= 0 and pair[0] == pair[1]:
                continue
            value = sum(self.settings.missing_cost if j < 0 else costs[s, j] for s, j in enumerate(pair))
            if np.isfinite(value):
                assignments.append((float(value), pair))
        assignments.sort(key=lambda row: (row[0], row[1]))
        best_cost, best = assignments[0]
        hands = {side: _missing(side) for side in self.SIDES}
        decisions = {}
        initialized, reinitialized = [], []
        overlap = (all(side in self._tracks for side in self.SIDES) and all(j >= 0 for j in best)
            and np.linalg.norm(items[best[0]]['point']-items[best[1]]['point']) < 2*self.settings.measurement_sigma)
        for s, side in enumerate(self.SIDES):
            j = best[s]
            alternatives = [value for value, pair in assignments if pair[s] != j]
            margin = min(alternatives)-best_cost if alternatives else float('inf')
            reasons = []
            if j < 0:
                reasons.append('no_current_candidate_within_identity_gate')
            elif overlap:
                reasons.append('ambiguous_overlapping_candidates')
            elif margin < self.settings.ambiguity_margin:
                reasons.append('ambiguous_assignment_margin')
            if reasons and side in self._tracks:
                self._tracks[side].recovery_same_frames = 0
            if not reasons and side in self._tracks:
                reason = self._label_guard(side, items[j], self._tracks[side], timestamp_ns)
                if reason is not None:
                    reasons.append(reason)
            if not reasons and side not in self._tracks and not items[j]['valid'][0]:
                reasons.append('bootstrap_requires_visible_current_wrist')
            decisions[side] = {'source_candidate_id': items[j]['id'] if j >= 0 else None,
                'accepted': not reasons, 'margin': float(margin) if np.isfinite(margin) else None,
                'rejected_reasons': reasons}
            if reasons:
                hands[side] = _missing(side, reasons)
                hands[side]['identity_margin'] = decisions[side]['margin']
                continue
            item, track = items[j], self._tracks.get(side)
            if track is None:
                reliable = (item['label'] == side and item['score'] is not None
                    and item['score'] >= self.settings.bootstrap_handedness)
                source = 'sdk_bootstrap' if reliable else 'spatial_bootstrap_unverified'
                (reinitialized if side in self._initialized_sides else initialized).append(side)
                self._initialized_sides.add(side)
                self._trajectory_counter += 1
                track = _Track(np.r_[item['point'], 0., 0.], np.diag([.04**2, .04**2, 1.5**2, 1.5**2]),
                    timestamp_ns, timestamp_ns, deque(maxlen=self.settings.history_frames),
                    f'trajectory-{self._trajectory_counter:06d}', deque(maxlen=self.settings.history_frames))
                self._tracks[side] = track
                self._label_guard(side, item, track, timestamp_ns)
            else:
                source = ('trajectory' if (timestamp_ns-track.observed_ns)*1e-9 <= self.settings.max_prediction_s
                    else 'trajectory_reacquisition')
            track.update(item['point'], item['sigma'], timestamp_ns)
            points = item['raw'].copy()
            points[~item['valid']] = np.nan
            original = item['candidate'].get('handedness_label')
            hands[side] = {'hand_id': side, 'track_id': side, 'assigned_side': side,
                'trajectory_id': track.trajectory_id,
                'detected': True, 'hand_detected': True, 'observed': True,
                'predicted': False, 'is_prediction': False,
                'keypoints': points, 'raw_keypoints': item['raw'], 'point_valid_mask': item['valid'],
                'scores': np.full(21, np.nan), 'point_confidence_available': False,
                'normalized_landmarks': item['normalized'], 'relative_z_normalized': item['normalized'][:, 2],
                'world_landmarks_m_diagnostic': item['world'],
                'handedness_label': original, 'handedness_score': item['score'],
                'original_sdk_label': original, 'original_sdk_score': item['score'],
                'source_candidate_id': item['id'], 'identity_source': source,
                'identity_margin': decisions[side]['margin'], 'identity_confidence_available': False,
                'anatomical_side_verified': False, 'relabeled': item['label'] is not None and item['label'] != side,
                'rejected_reasons': [], 'observation_source': 'mediapipe_video'}
        self.last_diagnostics = {'timestamp_ns': timestamp_ns, 'assignments': decisions,
            'candidate_count': len(candidates), 'valid_candidate_count': len(items),
            'rejected_candidates': rejected_candidates, 'expired_tracks': expired,
            'initialized_tracks': initialized, 'reinitialized_tracks': reinitialized,
            'active_tracks': len(self._tracks), 'history_entries': {side: len(t.history) for side, t in self._tracks.items()},
            'association_reference': 'Median of the same MCP5/9/13/17 region; at least3valid; bootstrap also requires a valid wrist.',
            'track_identity_evidence': {side: {'trajectory_id': t.trajectory_id,
                'reliable_side_votes': {label: sum(score for observed, score in t.label_history if observed == label)
                    for label in self.SIDES}, 'conflict_frames': t.conflict_frames,
                'identity_uncertain': t.identity_uncertain,
                'recovery_same_frames': t.recovery_same_frames,
                'conflict_duration_s': ((timestamp_ns-t.conflict_since_ns)*1e-9 if t.conflict_since_ns is not None else 0.)}
                for side, t in self._tracks.items()},
            'predictions_used_as_2d_observations': False, 'cross_camera_identity_verified': False}
        return {side: hands[side] for side in selected_hands}
