"""Hand identity association only: no coordinate smoothing, prediction or fill."""
from __future__ import annotations

from .config import TrackingConfig


def missing_hand(side: str) -> dict:
    return {'hand_id': side, 'track_id': side, 'detected': False, 'hand_detected': False,
        'observed': False, 'predicted': False, 'is_prediction': False,
        'keypoints': [[None, None] for _ in range(21)],
        'raw_keypoints': [[None, None] for _ in range(21)],
        'point_valid_mask': [False]*21, 'scores': [None]*21,
        'point_confidence_available': False,
        'normalized_landmarks': [[None, None, None] for _ in range(21)],
        'relative_z_normalized': [None]*21,
        'world_landmarks_m_diagnostic': [[None, None, None] for _ in range(21)],
        'handedness_label': None, 'handedness_score': None,
        'observation_source': 'missing'}


class HandAssociator:
    """Assign explicit left/right slots without assuming result array order.

    Handedness is a classifier, not a track identity or point confidence. This
    single-person association uses it to choose a side and a nearest wrist only
    to resolve duplicate side labels. Ambiguous/absent sides remain missing.
    """

    def __init__(self, config: TrackingConfig | None = None):
        self.config = config or TrackingConfig()
        self.config.validate()
        self._last_wrist = {}

    def assign(self, candidates: list[dict], selected_hands=('right',),
               resolution=None, domain_mask=None) -> dict[str, dict]:
        import numpy as np
        if not selected_hands or set(selected_hands)-{'right', 'left'}:
            raise ValueError('Select explicit right and/or left hands')
        if resolution is None:
            raise ValueError('Pixel resolution is required')
        w, h = resolution
        result = {side: missing_hand(side) for side in selected_hands}
        for side in selected_hands:
            options = []
            for candidate in candidates:
                label = str(candidate.get('handedness_label', '')).lower()
                score = candidate.get('handedness_score')
                if label != side or score is None or not np.isfinite(score) or score < self.config.min_handedness_confidence:
                    continue
                points = np.asarray(candidate['normalized_landmarks'], np.float32)
                if points.shape != (21, 3):
                    raise ValueError('Expected21 normalized xyz landmarks per candidate')
                wrist = points[0, :2]
                previous = self._last_wrist.get(side)
                distance = float(np.linalg.norm(wrist-previous)) if previous is not None and np.isfinite(wrist).all() else float('inf')
                options.append((distance if self.config.enabled else 0., -float(score), candidate))
            if not options:
                continue
            candidate = min(options, key=lambda item: item[:2])[2]
            normalized = np.asarray(candidate['normalized_landmarks'], np.float32)
            raw = normalized[:, :2]*np.asarray([w, h], np.float32)
            valid = np.isfinite(raw).all(-1) & (raw[:, 0] >= 0) & (raw[:, 0] < w) & (raw[:, 1] >= 0) & (raw[:, 1] < h)
            if domain_mask is not None:
                domain = np.asarray(domain_mask, bool)
                if domain.shape != (h, w):
                    raise ValueError('Remap domain dimensions disagree with frame')
                valid &= (raw[:, 0] < w-1) & (raw[:, 1] < h-1)
                ids = np.flatnonzero(valid)
                xy = np.floor(raw[ids]).astype(int)
                x, y = xy[:, 0], xy[:, 1]
                valid[ids] &= domain[y, x] & domain[y+1, x] & domain[y, x+1] & domain[y+1, x+1]
            points = raw.copy()
            points[~valid] = np.nan
            world = np.asarray(candidate.get('world_landmarks_m_diagnostic', np.full((21, 3), np.nan)), np.float32)
            if world.shape != (21, 3):
                raise ValueError('Expected21 diagnostic world landmarks')
            result[side] = {'hand_id': side, 'track_id': side, 'detected': True, 'hand_detected': True,
                'observed': bool(valid.any()), 'predicted': False, 'is_prediction': False,
                'keypoints': points, 'raw_keypoints': raw, 'point_valid_mask': valid,
                'scores': np.full(21, np.nan), 'point_confidence_available': False,
                'normalized_landmarks': normalized, 'relative_z_normalized': normalized[:, 2],
                'world_landmarks_m_diagnostic': world,
                'handedness_label': candidate['handedness_label'],
                'handedness_score': float(candidate['handedness_score']), 'observation_source': 'mediapipe_video'}
            if valid[0]:
                self._last_wrist[side] = normalized[0, :2].copy()
        return result
