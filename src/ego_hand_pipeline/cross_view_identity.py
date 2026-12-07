"""Opt-in, conservative two-hand association of current synchronized pixels.

SDK anatomical labels are evidence, not cross-camera track IDs. Geometry groups
current candidates first. An optional, bounded continuation retains current
single-view measurements only after a multiview identity has been established.
Predicted motion is used for association, never as an output observation. No
screen-position rule, mirroring or landmark reordering is performed.
"""
from __future__ import annotations

from collections import Counter
import copy
import itertools
import math
from typing import Mapping

import cv2
import numpy as np

from .point_rectification import PointRectifier
from .tracking import missing_hand


PALM = np.asarray([0, 5, 9, 13, 17])
MCPS = np.asarray([5, 9, 13, 17])
SIDES = ('right', 'left')


def _skew(t):
    return np.asarray([[0., -t[2], t[1]], [t[2], 0., -t[0]], [-t[1], t[0], 0.]])


class CrossViewHandAssociator:
    """Small exact candidate assignment for explicitly selected two hands.

    ``process`` returns a copy of a synchronization packet. Every emitted2D
    point belongs to a current SDK candidate, converted to that camera's stored
    observation geometry. One native candidate may occupy only one hand slot.
    Missing or ambiguous evidence produces missing slots, never predicted2D.
    """

    def __init__(self, manifests, tracking_config=None):
        self.manifests = (dict(manifests) if isinstance(manifests, Mapping)
                          else {m['camera_id']: m for m in manifests})
        if len(self.manifests) < 2:
            raise ValueError('Cross-view identity requires at least two calibrated cameras')
        for m in self.manifests.values():
            if set(m.get('selected_hands', SIDES)) != set(SIDES):
                raise ValueError('Cross-view identity is only for explicit both-hand extraction')
        self.reliable_score = float(getattr(tracking_config, 'identity_bootstrap_handedness', .8))
        self.epipolar_gate_px = 8.
        self.wrist_gate_px = 12.
        self.maximum_track_age_s = .3
        self.maximum_speed_m_s = 2.
        self.minimum_margin = .5
        self.single_view_continuation = getattr(tracking_config, 'multiview_single_view_continuation', False)
        self.reference_view_fallback = getattr(tracking_config, 'identity_reference_view_fallback', False)
        self.identity_reacquisition = getattr(tracking_config, 'identity_reacquisition', False)
        reacquisition_frames = getattr(tracking_config, 'identity_reacquisition_confirm_frames', 3)
        single_view_age = getattr(tracking_config, 'identity_single_view_max_age_s', .5)
        single_view_margin = getattr(tracking_config, 'identity_single_view_margin', .5)
        self.single_view_max_age_s = float(single_view_age)
        self.single_view_margin = float(single_view_margin)
        if not isinstance(self.single_view_continuation, bool):
            raise ValueError('multiview_single_view_continuation must be boolean')
        if not isinstance(self.reference_view_fallback, bool):
            raise ValueError('identity_reference_view_fallback must be boolean')
        if self.reference_view_fallback and not self.single_view_continuation:
            raise ValueError('Reference-view fallback requires single-view continuation')
        if not isinstance(self.identity_reacquisition, bool):
            raise ValueError('identity_reacquisition must be boolean')
        if self.identity_reacquisition and not self.single_view_continuation:
            raise ValueError('Identity reacquisition requires single-view continuation')
        if (isinstance(reacquisition_frames, bool) or not isinstance(reacquisition_frames, int)
                or reacquisition_frames < 3):
            raise ValueError('identity_reacquisition_confirm_frames must be an integer >=3')
        self.reacquisition_confirm_frames = reacquisition_frames
        if isinstance(single_view_age, bool) or not math.isfinite(self.single_view_max_age_s) or self.single_view_max_age_s <= 0:
            raise ValueError('identity_single_view_max_age_s must be finite and positive')
        if isinstance(single_view_margin, bool) or not math.isfinite(self.single_view_margin) or self.single_view_margin <= 0:
            raise ValueError('identity_single_view_margin must be finite and positive')
        self._tracks, self._last_ns, self._seen = {}, None, {}
        self._view_tracks, self._multiview_support_ns = {}, {}
        if self.identity_reacquisition:
            # This identity-only state never supplies metric geometry or
            # refreshes the original continuation/three-dimensional tracks.
            self._reacquisition_pending, self._ever_identity_anchored = {}, set()
        self._counts = Counter()
        self.last_report = {}
        self._K, self._T, self._rectifiers, self._F = {}, {}, {}, {}
        for cam, metadata in self.manifests.items():
            cal = metadata['calibration']
            if cal.get('distortion_model') not in ('none', 'undistorted') or np.any(cal.get('D', [])):
                raise ValueError('Cross-view matching requires stored zero-distortion observation geometry')
            self._K[cam] = np.asarray(cal['K'], float)
            self._T[cam] = np.asarray(cal['T_camera_reference'], float)
            raw = metadata.get('detector_image_space') == 'raw' and metadata.get('observation_image_space') == 'rectified'
            self._rectifiers[cam] = PointRectifier(metadata['original_calibration'], cal) if raw else None
        for a, b in itertools.combinations(self.manifests, 2):
            relative = self._T[b]@np.linalg.inv(self._T[a])
            self._F[a, b] = np.linalg.inv(self._K[b]).T@_skew(relative[:3, 3])@relative[:3, :3]@np.linalg.inv(self._K[a])

    def _candidate(self, cam, row, candidate, index):
        width, height = row['resolution']
        normalized = np.asarray(candidate['normalized_landmarks'], np.float32)
        if normalized.shape != (21, 3):
            raise ValueError('A candidate must retain21SDK normalized landmarks')
        raw = normalized[:, :2]*np.asarray([width, height], np.float32)
        detector_valid = np.isfinite(raw).all(-1) & (raw[:, 0] >= 0) & (raw[:, 0] < width)
        detector_valid &= (raw[:, 1] >= 0) & (raw[:, 1] < height)
        if candidate.get('observation_source') == 'mediapipe_image_augmentation_current_frame':
            measured_mask = np.asarray(candidate.get('point_valid_mask', []))
            if measured_mask.shape != (21,) or measured_mask.dtype.kind != 'b':
                raise ValueError('Current IMAGE recovery must preserve21boolean crop-domain availability flags')
            detector_valid &= measured_mask
        rectifier = self._rectifiers[cam]
        transformed = rectifier.convert(raw) if rectifier else None
        points = transformed.points_px.copy() if transformed else raw.copy()
        valid = detector_valid & transformed.valid_mask if transformed else detector_valid.copy()
        if valid.sum() < 6 or valid[MCPS].sum() < 3:
            return None
        points[~valid] = np.nan
        label = str(candidate.get('handedness_label', '')).lower()
        label = label if label in SIDES else None
        score = candidate.get('handedness_score')
        score = float(score) if score is not None and math.isfinite(score) and 0 <= score <= 1 else None
        native_id = f'{cam}:{row["frame_index"]}:{index}'
        return {'camera': cam, 'native_id': native_id,
            'source_candidate_id': candidate.get('source_candidate_id', native_id),
            'sdk': candidate, 'raw': raw, 'points': points, 'valid': valid,
            'detector_valid': detector_valid, 'transform': transformed,
            'label': label, 'score': score, 'frame_index': row['frame_index'],
            'timestamp_ns': int(row['timestamp_ns'])}

    def _compatible(self, a, b):
        if a['camera'] == b['camera']:
            return None
        if (a['camera'], b['camera']) not in self._F:
            a, b = b, a
        F = self._F[a['camera'], b['camera']]
        common = a['valid'] & b['valid']
        ids = PALM[common[PALM]]
        if common[MCPS].sum() < 3:
            return None
        pa = np.c_[a['points'][ids], np.ones(len(ids))]
        pb = np.c_[b['points'][ids], np.ones(len(ids))]
        la, lb = pb@F, pa@F.T
        denom_a, denom_b = (la[:, :2]**2).sum(-1), (lb[:, :2]**2).sum(-1)
        if np.any(denom_a < 1e-15) or np.any(denom_b < 1e-15):
            return None
        errors = np.abs((pb*(pa@F.T)).sum(-1))*np.sqrt(1/denom_a+1/denom_b)
        if np.median(errors) > self.epipolar_gate_px:
            return None
        wrist_index = np.flatnonzero(ids == 0)
        if len(wrist_index) and errors[wrist_index[0]] > self.wrist_gate_px:
            return None
        return float(np.median(errors))

    def _groups(self, items):
        edges = {}
        for a, b in itertools.combinations(range(len(items)), 2):
            error = self._compatible(items[a], items[b])
            if error is not None:
                edges[a, b] = error
        cliques = []
        for size in range(2, min(len(self.manifests), len(items))+1):
            for indices in itertools.combinations(range(len(items)), size):
                if len({items[i]['camera'] for i in indices}) != size:
                    continue
                pairs = list(itertools.combinations(indices, 2))
                if all(pair in edges for pair in pairs):
                    cliques.append((indices, float(np.mean([edges[pair] for pair in pairs]))))
        groups = []
        for ids, error in cliques:
            members = [items[i] for i in ids]
            anchors, errors, points3d = [], [], {}
            common = np.logical_and.reduce([m['valid'] for m in members])
            common_mcps = MCPS[common[MCPS]]
            if len(common_mcps) < 3:
                continue
            # Use the same rigid palm region even when the wrist leaves the
            # image. No missing wrist pixel is inferred or emitted. Requiring
            # it would discard otherwise observed palms at the image boundary.
            for joint in common_mcps:
                supporting = members
                equations = []
                for item in supporting:
                    P = self._K[item['camera']]@self._T[item['camera']][:3]
                    x, y = item['points'][joint]
                    equations.extend((x*P[2]-P[0], y*P[2]-P[1]))
                _, _, vt = np.linalg.svd(np.asarray(equations))
                if abs(vt[-1, 3]) < 1e-12:
                    continue
                point = vt[-1, :3]/vt[-1, 3]
                if not np.isfinite(point).all():
                    continue
                local_errors = []
                for item in supporting:
                    cam = item['camera']
                    camera = self._T[cam][:3, :3]@point+self._T[cam][:3, 3]
                    if camera[2] <= .05 or camera[2] > 4.:
                        break
                    projected = self._K[cam]@camera
                    local_errors.append(np.linalg.norm(projected[:2]/projected[2]-item['points'][joint]))
                if len(local_errors) == len(supporting) and max(local_errors) <= self.wrist_gate_px:
                    anchors.append(point)
                    points3d[int(joint)] = point
                    errors.extend(local_errors)
            if len(anchors) < 3:
                continue
            groups.append({'ids': set(ids), 'members': members,
                           'wrist': np.median(anchors, axis=0),
                           'points3d': points3d,
                           'epipolar_error': error, 'palm_reprojection_max': float(max(errors))})
        # A failed third-view triangulation must not suppress an otherwise
        # valid two-view group. Prune subsets only after validating geometry.
        return [group for group in groups
                if not any(group['ids'] < other['ids'] for other in groups)]

    @staticmethod
    def _same_physical_group(a, b):
        # Alternative view subsets of one supported palm are not competing
        # anatomical identities. Conflicting same-camera candidates cannot be
        # declared equivalent merely because their3Dpositions are nearby.
        if np.linalg.norm(a['wrist']-b['wrist']) >= .025:
            return False
        aa = {m['camera']: m['native_id'] for m in a['members']}
        bb = {m['camera']: m['native_id'] for m in b['members']}
        shared = set(aa)&set(bb)
        return bool(shared) and all(aa[cam] == bb[cam] for cam in shared)

    def _side_cost(self, side, group, stamp):
        reliable = [m['label'] for m in group['members']
                    if m['score'] is not None and m['score'] >= self.reliable_score and m['label']]
        track = self._tracks.get(side)
        if track is not None and (stamp-track['timestamp_ns'])*1e-9 > self.maximum_track_age_s:
            track = None
        anchor = reliable.count(side) >= 2 and all(label == side for label in reliable)
        if track is None and not anchor:
            return None
        motion = 0.
        if track is not None:
            dt = (stamp-track['timestamp_ns'])*1e-9
            shared = sorted(set(group['points3d'])&set(track['points3d']))
            if len(shared) < 3:
                if not anchor:
                    return None
                distance = 0.
            else:
                prediction = np.median([track['points3d'][j]+track['velocities'][j]*dt for j in shared], axis=0)
                current = np.median([group['points3d'][j] for j in shared], axis=0)
                distance = np.linalg.norm(current-prediction)
            if distance > .04+self.maximum_speed_m_s*dt and not anchor:
                return None
            # A track is not authority to rename persistent opposite evidence.
            if reliable and all(label != side for label in reliable):
                return None
            # Fresh independent same-side view evidence may reinitialize a
            # stale/incorrect metric track. Motion must not lock out an
            # unambiguous current-image anchor indefinitely.
            motion = min(distance/.04, .5) if anchor else distance/.04
        evidence = 0.
        for member in group['members']:
            if member['label'] and member['score'] is not None:
                p = member['score'] if member['label'] == side else 1-member['score']
                evidence += -.25*math.log(max(p, .01))
        return group['epipolar_error']/self.epipolar_gate_px+motion+evidence-len(group['members']), anchor

    def _emit_candidate(self, result, side, item, identity_source, **identity_details):
        """Emit this exposure's unchanged coordinates, not a track prediction."""
        candidate, row = item['sdk'], result['frames'][item['camera']]
        normalized = np.asarray(candidate['normalized_landmarks'], np.float32)
        hand = {'hand_id': side, 'track_id': side, 'assigned_side': side,
            'detected': True, 'hand_detected': True, 'observed': True,
            'predicted': False, 'is_prediction': False,
            'keypoints': item['points'].copy(), 'raw_keypoints': item['raw'].copy(),
            'point_valid_mask': item['valid'].copy(), 'detector_point_valid_mask': item['detector_valid'].copy(),
            'scores': np.full(21, np.nan), 'point_confidence_available': False,
            'normalized_landmarks': copy.deepcopy(candidate['normalized_landmarks']),
            'relative_z_normalized': normalized[:, 2].copy(),
            'world_landmarks_m_diagnostic': copy.deepcopy(candidate.get('world_landmarks_m_diagnostic', np.full((21, 3), np.nan))),
            'handedness_label': candidate.get('handedness_label'), 'handedness_score': candidate.get('handedness_score'),
            'original_sdk_label': candidate.get('handedness_label'), 'original_sdk_score': candidate.get('handedness_score'),
            'source_candidate_id': item['source_candidate_id'], 'native_candidate_id': item['native_id'],
            'identity_source': identity_source,
            'identity_uncertain': False, 'anatomical_side_verified': False,
            'landmark_semantics_verified': False, 'relabeled': item['label'] != side,
            'observation_source': candidate.get('observation_source', 'mediapipe_video'),
            'detector_image_space': row.get('detector_image_space', self.manifests[item['camera']].get('detector_image_space', 'rectified')),
            'observation_image_space': row.get('observation_image_space', 'rectified'), **identity_details}
        hand['raw_keypoints_image_space'] = hand['detector_image_space']
        if candidate.get('observation_source') == 'mediapipe_image_augmentation_current_frame':
            hand['recovery_candidate_provenance'] = copy.deepcopy({key: candidate[key]
                for key in ('augmented_sdk_candidate', 'augmentation_provenance', 'coordinate_domains',
                            'candidate_quality', 'provenance', 'augmentation', 'source_frame_index',
                            'source_timestamp_ns', 'timestamp_ns', 'frame_index', 'roi_xyxy',
                            'detector_provenance', 'detector_input_pixels_sha256', 'model_sha256',
                            'recovery_selection', 'variant', 'variant_index', 'search_index',
                            'augmentation_transform', 'input_resolution', 'original_resolution') if key in candidate})
        if item['transform'] is not None:
            transformed = item['transform']
            hand.update(point_transform_valid_mask=transformed.valid_mask,
                point_transform_roundtrip_error_px=transformed.roundtrip_error_px,
                point_transform_failure_flags=transformed.failure_flags)
        row['hands'][side] = hand
        self._counts['accepted_candidate_observations'] += 1
        self._counts['sdk_label_disagreements_retained'] += int(hand['relabeled'])

    @staticmethod
    def _palm_scale(points, indices):
        palm = points[indices]
        return float(np.max(np.linalg.norm(palm[:, None]-palm[None], axis=-1)))

    def _remember_view(self, side, item):
        """Only current accepted MCP measurements update the pixel track."""
        key = (side, item['camera'])
        previous = self._view_tracks.get(key)
        velocities = np.zeros((21, 2), float)
        if previous is not None:
            dt = (item['timestamp_ns']-previous['timestamp_ns'])*1e-9
            common = item['valid'] & previous['valid']
            indices = MCPS[common[MCPS]]
            if 0 < dt <= self.single_view_max_age_s and len(indices) >= 3:
                velocities[indices] = (item['points'][indices]-previous['points'][indices])/dt
                scale = self._palm_scale(previous['points'], indices)
                # Bound the matching extrapolator, not the observed motion.
                speed = np.linalg.norm(velocities[indices], axis=-1)
                velocities[indices] *= np.minimum(1., 6*max(scale, 4.)/np.maximum(speed, 1e-12))[:, None]
        self._view_tracks[key] = {'timestamp_ns': item['timestamp_ns'],
            'points': item['points'].copy(), 'valid': item['valid'].copy(),
            'velocities': velocities}

    def _single_view_cost(self, side, item, stamp):
        support = self._multiview_support_ns.get(side)
        age = (stamp-support)*1e-9 if support is not None else None
        detail = {'multiview_support_age_s': age, 'last_multiview_support_timestamp_ns': support}
        if age is None or age < 0 or age > self.single_view_max_age_s:
            return None, {**detail, 'reason': 'no_recent_multiview_support'}
        track = self._view_tracks.get((side, item['camera']))
        if track is None:
            return None, {**detail, 'reason': 'no_accepted_same_camera_history'}
        dt = (item['timestamp_ns']-track['timestamp_ns'])*1e-9
        if not 0 < dt <= self.single_view_max_age_s:
            return None, {**detail, 'reason': 'same_camera_history_expired'}
        common = item['valid'] & track['valid']
        indices = MCPS[common[MCPS]]
        if len(indices) < 3:
            return None, {**detail, 'reason': 'insufficient_same_mcp_history'}
        previous_scale = self._palm_scale(track['points'], indices)
        current_scale = self._palm_scale(item['points'], indices)
        if min(previous_scale, current_scale) < 4.:
            return None, {**detail, 'reason': 'insufficient_palm_pixel_extent'}
        scale_ratio = current_scale/previous_scale
        if not .6 <= scale_ratio <= 1.7:
            return None, {**detail, 'reason': 'palm_scale_change'}
        expected = track['points'][indices]+track['velocities'][indices]*dt
        actual = item['points'][indices]
        error = float(np.median(np.linalg.norm(actual-expected, axis=-1)))
        gate = 8.+.45*previous_scale+6*previous_scale*dt
        shape_error = float(np.median(np.linalg.norm(
            (actual-np.median(actual, axis=0))-(expected-np.median(expected, axis=0)), axis=-1)))
        detail.update(same_camera_dt_s=dt, same_mcp_indices=indices.tolist(),
            palm_prediction_error_px=error, palm_motion_gate_px=gate,
            palm_shape_error_px=shape_error, palm_scale_ratio=scale_ratio)
        if error > gate or shape_error > .35*previous_scale+2.:
            return None, {**detail, 'reason': 'palm_motion_or_shape_gate'}
        # Keep a brief SDK classification error from exchanging two tracks.
        # The bounded term can break a weak tie, never override a clear margin.
        probability = (item['score'] if item['label'] == side else 1-item['score']) if item['label'] and item['score'] is not None else None
        evidence = .15*(1-probability) if probability is not None else .075
        cost = 1.5*error/gate+.5*shape_error/previous_scale+.2*abs(math.log(scale_ratio))+evidence
        return float(cost), {**detail, 'reason': 'current_candidate_matches_established_track'}

    def _near_duplicate(self, a, b):
        common = a['valid'] & b['valid']
        indices = MCPS[common[MCPS]]
        if len(indices) < 3:
            return False
        span = min(self._palm_scale(a['points'], indices), self._palm_scale(b['points'], indices))
        error = np.median(np.linalg.norm(a['points'][indices]-b['points'][indices], axis=-1))
        return bool(error < max(3., .2*span))

    def _projected_group_palm(self, group, item):
        """Current other-view evidence expressed in this candidate's pixels."""
        cam = item['camera']
        indices, errors, projected_points = [], [], []
        for joint in sorted(set(group['points3d'])&set(MCPS[item['valid'][MCPS]])):
            camera = self._T[cam][:3, :3]@group['points3d'][joint]+self._T[cam][:3, 3]
            if not np.isfinite(camera).all() or camera[2] <= .05:
                continue
            projected = self._K[cam]@camera
            indices.append(int(joint))
            projected_points.append(projected[:2]/projected[2])
            errors.append(float(np.linalg.norm(projected_points[-1]-item['points'][joint])))
        shape_error = None
        if len(indices) >= 3:
            actual, projected = item['points'][indices], np.asarray(projected_points)
            shape_error = float(np.median(np.linalg.norm(
                (actual-np.median(actual, axis=0))-(projected-np.median(projected, axis=0)), axis=-1)))
        return indices, np.asarray(errors, float), shape_error

    def _continue_single_view(self, result, items, groups, accepted_groups, decisions, stamp):
        """Associate remaining real detections; never bootstrap from one view."""
        report = {'enabled': True, 'maximum_multiview_support_age_s': self.single_view_max_age_s,
            'minimum_assignment_margin': self.single_view_margin, 'decisions': {},
            'predicted_pixels_emitted': False, 'multiview_support_extended_by_single_view': False}
        # This is the synchronized capture reference, not the export/display
        # camera. An absent reference never silently selects another view.
        reference_camera = result.get('reference_camera')
        if self.reference_view_fallback:
            report['reference_view_fallback'] = {'enabled': True,
                'reference_camera': reference_camera,
                'policy': 'Retain only an already eligible reference candidate with reliable same-side SDK evidence when simultaneous continuation views conflict and this side has no accepted multiview group.',
                'minimum_same_side_sdk_score': self.reliable_score,
                'retained_hand_sides': [], 'sdk_evidence_rejected_hand_sides': []}
        used = {member['native_id'] for group in accepted_groups.values() for member in group['members']}
        # A failed/ambiguous multiview group must not be laundered through the
        # single-view path. Equivalent subsets of an accepted group are safe.
        contested = {member['native_id'] for group in groups
            if not any(group is accepted or self._same_physical_group(group, accepted)
                       for accepted in accepted_groups.values())
            for member in group['members']}
        proposed = {}
        for cam, row in result['frames'].items():
            if row is None or cam not in self.manifests:
                continue
            active = [side for side in SIDES if not row['hands'][side].get('observed', False)]
            cam_items = [item for item in items if item['camera'] == cam and item['native_id'] not in used]
            camera_report, costs, details = {}, {}, {}
            for side in SIDES:
                if side not in active:
                    camera_report[side] = {'accepted': False, 'reason': 'already_current_multiview_observation'}
                    continue
                for index, item in enumerate(cam_items):
                    if decisions[side]['reason'] == 'ambiguous_multiview_identity' or item['native_id'] in contested:
                        costs[side, index], details[side, index] = None, {'reason': 'current_multiview_conflict_or_ambiguity'}
                        continue
                    other = next(other for other in SIDES if other != side)
                    occupied = [member for member in accepted_groups.get(other, {}).get('members', []) if member['camera'] == cam]
                    if any(self._near_duplicate(item, member) for member in occupied):
                        costs[side, index], details[side, index] = None, {'reason': 'near_duplicate_of_other_hand'}
                        continue
                    other_group = accepted_groups.get(other)
                    if other_group is not None:
                        other_ids, other_errors, other_shape_error = self._projected_group_palm(other_group, item)
                        # The other physical hand may be absent in this view's
                        # accepted group. Its simultaneous triangulated palm
                        # still competes for this candidate. Reuse the existing
                        # 12px current-MCP reprojection gate; do not invent a
                        # fixed distance between hands or trust a stale track
                        # over current evidence for the other hand.
                        if (len(other_ids) >= 3 and np.median(other_errors) <= self.wrist_gate_px
                                and other_shape_error <= self.wrist_gate_px):
                            costs[side, index], details[side, index] = None, {
                                'reason': 'competes_with_other_current_multiview_projection',
                                'competing_side': other, 'projected_mcp_indices': other_ids,
                                'projected_mcp_errors_px': other_errors.tolist(),
                                'projected_mcp_shape_error_px': other_shape_error,
                                'current_projection_gate_px': self.wrist_gate_px,
                                'competing_current_candidate_ids': [m['native_id'] for m in other_group['members']]}
                            continue
                    group = accepted_groups.get(side)
                    if group is not None:
                        _, projected_errors, _ = self._projected_group_palm(group, item)
                        if (len(projected_errors) < 3 or max(projected_errors) > self.wrist_gate_px
                                or any(self._compatible(item, member) is None for member in group['members'])):
                            costs[side, index], details[side, index] = None, {'reason': 'inconsistent_with_current_multiview_identity'}
                            continue
                    costs[side, index], details[side, index] = self._single_view_cost(side, item, stamp)
            choices = [(-1, *range(len(cam_items))) if side in active else (-1,) for side in SIDES]
            assignments = []
            for pair in itertools.product(*choices):
                if pair[0] >= 0 and pair[1] >= 0 and (pair[0] == pair[1]
                        or self._near_duplicate(cam_items[pair[0]], cam_items[pair[1]])):
                    continue
                value = 0.
                for side, index in zip(SIDES, pair):
                    cost = costs.get((side, index)) if index >= 0 else None
                    if index >= 0 and cost is None:
                        break
                    value += cost if cost is not None else 2. if side in active else 0.
                else:
                    assignments.append((value, pair))
            assignments.sort(key=lambda value: (value[0], value[1]))
            best_cost, best = assignments[0]
            for offset, side in enumerate(SIDES):
                if side not in active:
                    continue
                index = best[offset]
                alternatives = [value for value, pair in assignments if pair[offset] != index]
                margin = min(alternatives)-best_cost if alternatives else float('inf')
                accepted = bool(index >= 0 and margin >= self.single_view_margin)
                detail = details[side, index] if index >= 0 else {}
                reason = ('accepted_current_single_view_continuation' if accepted else
                    'ambiguous_single_view_identity' if index >= 0 else 'no_eligible_single_view_candidate')
                camera_report[side] = {**detail, 'accepted': accepted, 'reason': reason,
                    'margin': float(margin) if math.isfinite(margin) else None,
                    'candidate_rejections': [{'native_candidate_id': item['native_id'], **details[side, i]}
                        for i, item in enumerate(cam_items) if costs.get((side, i)) is None]}
                if accepted:
                    proposed[cam, side] = (cam_items[index], camera_report[side])
            report['decisions'][cam] = camera_report
        # Per-view assignments alone cannot prove that simultaneous views see
        # the same physical hand. Never combine inconsistent additions in the
        # downstream multiview loss. An explicit option can keep one eligible
        # reference measurement, without treating it as multiview evidence.
        for side in SIDES:
            additions = [(key, value) for key, value in proposed.items() if key[1] == side]
            # Without an accepted multiview group, multiple current additions
            # must themselves have passed the existing positive-depth palm
            # triangulation. Pairwise epipolar proximity alone is insufficient.
            addition_ids = {value[0]['native_id'] for _, value in additions}
            supported_together = any(addition_ids <= {m['native_id'] for m in group['members']} for group in groups)
            if (any(self._compatible(a[1][0], b[1][0]) is None for a, b in itertools.combinations(additions, 2))
                    or (len(additions) > 1 and side not in accepted_groups and not supported_together)):
                retained_key = (reference_camera, side)
                eligible_reference = (self.reference_view_fallback and side not in accepted_groups
                    and retained_key in proposed)
                reference_item = proposed[retained_key][0] if eligible_reference else None
                reliable_reference_side = bool(reference_item is not None
                    and reference_item['label'] == side and reference_item['score'] is not None
                    and reference_item['score'] >= self.reliable_score)
                retain_reference = eligible_reference and reliable_reference_side
                for key, (_, detail) in additions:
                    if retain_reference and key == retained_key:
                        detail.update(reason='accepted_current_reference_view_continuation',
                            reference_camera=reference_camera, monocular_geometry_unverified=True,
                            reference_candidate_sdk_label=reference_item['sdk'].get('handedness_label'),
                            reference_candidate_sdk_score=reference_item['score'],
                            minimum_same_side_sdk_score=self.reliable_score,
                            inconsistent_auxiliary_camera_ids=sorted(k[0] for k, _ in additions if k != key))
                        report['reference_view_fallback']['retained_hand_sides'].append(side)
                    else:
                        if eligible_reference and not reliable_reference_side and key == retained_key:
                            detail.update(accepted=False,
                                reason='reference_candidate_lacks_reliable_same_side_sdk_evidence',
                                reference_candidate_sdk_label=reference_item['sdk'].get('handedness_label'),
                                reference_candidate_sdk_score=reference_item['score'],
                                minimum_same_side_sdk_score=self.reliable_score)
                            report['reference_view_fallback']['sdk_evidence_rejected_hand_sides'].append(side)
                        else:
                            detail.update(accepted=False, reason=('inconsistent_views_reference_retained'
                                if retain_reference else 'inconsistent_simultaneous_continuation_views'))
                        del proposed[key]
        continued_sides = set()
        for (cam, side), (item, detail) in proposed.items():
            reference_retained = detail['reason'] == 'accepted_current_reference_view_continuation'
            additional_details = ({'identity_reference_camera': reference_camera,
                'monocular_geometry_unverified': True,
                'identity_inconsistent_auxiliary_camera_ids': detail['inconsistent_auxiliary_camera_ids']}
                if reference_retained else {})
            self._emit_candidate(result, side, item, 'single_view_reference' if reference_retained else 'single_view_temporal',
                identity_multiview_support_age_s=detail['multiview_support_age_s'],
                identity_last_multiview_support_timestamp_ns=detail['last_multiview_support_timestamp_ns'],
                identity_assignment_margin=detail['margin'], identity_current_observation_only=True,
                **additional_details)
            self._remember_view(side, item)
            detail.update(native_candidate_id=item['native_id'], source_candidate_id=item['source_candidate_id'],
                original_sdk_label=item['sdk'].get('handedness_label'), assigned_side=side)
            continued_sides.add(side)
            self._counts['single_view_continued_candidate_observations'] += 1
            if reference_retained:
                self._counts['reference_view_retained_candidate_observations'] += 1
                self._counts['reference_view_retained_hand_packets'] += 1
        for cam, side_reports in report['decisions'].items():
            for side, detail in side_reports.items():
                if detail['reason'] != 'already_current_multiview_observation' and not detail['accepted']:
                    hand = result['frames'][cam]['hands'][side]
                    hand.update(identity_uncertain=True, identity_rejection_reason=detail['reason'])
                    self._counts[detail['reason']] += 1
        for side in continued_sides:
            self._counts['single_view_continued_hand_packets'] += 1
            if side not in accepted_groups:
                self._counts['accepted_hand_packets'] += 1
        return report

    @staticmethod
    def _convex_area_separation(current, other):
        """Require nondegenerate disjoint visible hand regions for a new ID."""
        hulls = []
        for points in (current, other):
            points = np.asarray(points, np.float32).reshape(-1, 2)
            points = points[np.isfinite(points).all(-1)]
            if len(points) < 3:
                return False, {'reason': 'insufficient_current_hand_region'}
            hull = cv2.convexHull(points)
            if len(hull) < 3 or cv2.contourArea(hull) <= 1e-6:
                return False, {'reason': 'degenerate_current_hand_region'}
            hulls.append(hull)
        intersection, _ = cv2.intersectConvexConvex(*hulls)
        return intersection <= 1e-6, {'current_hand_region_intersection_px2': float(intersection)}

    def _reacquisition_other_hand_gate(self, item, other_group, current_other_hand=None):
        """Current evidence for the other hand takes precedence over a new ID."""
        cam = item['camera']
        members = [member for member in other_group['members'] if member['camera'] == cam]
        if any(self._near_duplicate(item, member) for member in members):
            return False, {'reason': 'near_duplicate_of_other_hand'}
        ids, errors, shape_error = self._projected_group_palm(other_group, item)
        detail = {'other_projected_mcp_indices': ids, 'other_projected_mcp_errors_px': errors.tolist(),
            'other_projected_palm_shape_error_px': shape_error,
            'other_current_candidate_ids': [member['native_id'] for member in other_group['members']]}
        if (len(ids) >= 3 and np.median(errors) <= self.wrist_gate_px
                and shape_error <= self.wrist_gate_px):
            return False, {**detail, 'reason': 'competes_with_other_current_multiview_projection'}
        if current_other_hand and current_other_hand.get('observed', False):
            current_points = np.asarray(current_other_hand['keypoints'], float)
            current_valid = np.asarray(current_other_hand['point_valid_mask'], bool)
            other_points = current_points[current_valid]
            detail['other_hand_region_source'] = 'current_same_camera_output_observation'
        elif members:
            other_points = members[0]['points'][members[0]['valid']]
            detail['other_hand_region_source'] = 'current_same_camera_candidate'
        else:
            other_points = []
            for point in other_group['points3d'].values():
                camera = self._T[cam][:3, :3]@point+self._T[cam][:3, 3]
                if np.isfinite(camera).all() and camera[2] > .05:
                    projected = self._K[cam]@camera
                    other_points.append(projected[:2]/projected[2])
            detail['other_hand_region_source'] = 'current_other_view_triangulated_mcps'
        separated, area = self._convex_area_separation(item['points'][item['valid']], other_points)
        if not separated:
            return False, {**detail, **area, 'reason': area.get('reason', 'overlapping_other_current_hand_region')}
        return True, {**detail, **area}

    def _reacquisition_step(self, previous, item):
        """Validate fresh consecutive current MCP observations, not old depth."""
        stamp, native = item['timestamp_ns'], item['frame_index']
        initial = {'timestamp_ns': stamp, 'frame_index': native, 'first_timestamp_ns': stamp,
            'count': 1, 'native_frame_indices': [native], 'timestamps_ns': [stamp],
            'points': item['points'].copy(), 'valid': item['valid'].copy(),
            'velocities': np.zeros((21, 2))}
        if previous is None:
            return initial, {'reason': 'awaiting_current_tracklet_confirmation'}
        dt = (stamp-previous['timestamp_ns'])*1e-9
        if native != previous['frame_index']+1 or not 0 < dt <= .2:
            return initial, {'reason': 'current_tracklet_capture_gap', 'native_dt_s': dt}
        common = item['valid'] & previous['valid']
        indices = MCPS[common[MCPS]]
        if len(indices) < 3:
            return initial, {'reason': 'insufficient_same_current_mcps'}
        previous_scale = self._palm_scale(previous['points'], indices)
        current_scale = self._palm_scale(item['points'], indices)
        if min(previous_scale, current_scale) < 4.:
            return initial, {'reason': 'insufficient_palm_pixel_extent'}
        ratio = current_scale/previous_scale
        expected = previous['points'][indices]+previous['velocities'][indices]*dt
        actual = item['points'][indices]
        error = float(np.median(np.linalg.norm(actual-expected, axis=-1)))
        gate = 8.+.45*previous_scale+6*previous_scale*dt
        shape_error = float(np.median(np.linalg.norm((actual-np.median(actual, axis=0))
            -(expected-np.median(expected, axis=0)), axis=-1)))
        detail = {'same_mcp_indices': indices.tolist(), 'native_dt_s': dt,
            'palm_prediction_error_px': error, 'palm_motion_gate_px': gate,
            'palm_shape_error_px': shape_error, 'palm_scale_ratio': ratio}
        if not .6 <= ratio <= 1.7 or error > gate or shape_error > .35*previous_scale+2.:
            return initial, {**detail, 'reason': 'current_tracklet_motion_shape_or_scale_change'}
        velocities = np.zeros((21, 2))
        velocities[indices] = (actual-previous['points'][indices])/dt
        speed = np.linalg.norm(velocities[indices], axis=-1)
        velocities[indices] *= np.minimum(1., 6*previous_scale/np.maximum(speed, 1e-12))[:, None]
        return {**initial, 'first_timestamp_ns': previous['first_timestamp_ns'],
            'count': previous['count']+1, 'velocities': velocities,
            'native_frame_indices': (previous['native_frame_indices']+[native])[-self.reacquisition_confirm_frames:],
            'timestamps_ns': (previous['timestamps_ns']+[stamp])[-self.reacquisition_confirm_frames:]}, {
                **detail, 'reason': 'current_tracklet_continues'}

    def _reacquire_identity(self, result, items, groups, accepted_groups, decisions):
        """Add only a newly confirmed current 2D identity, preserving v4 state."""
        report = {'enabled': True, 'required_consecutive_native_frames': self.reacquisition_confirm_frames,
            'maximum_native_dt_s': .2, 'minimum_same_side_sdk_score': self.reliable_score,
            'three_dimensional_track_modified': False, 'multiview_support_extended': False,
            'original_view_tracks_modified': False, 'decisions': {}}
        used = {hand.get('native_candidate_id') for row in result['frames'].values() if row
            for hand in row['hands'].values() if hand.get('observed', False)}
        contested = {member['native_id'] for group in groups
            if not any(group is accepted or self._same_physical_group(group, accepted)
                for accepted in accepted_groups.values()) for member in group['members']}
        for side in SIDES:
            other = next(value for value in SIDES if value != side)
            side_report = {'accepted': False, 'camera_decisions': {}}
            report['decisions'][side] = side_report
            observed = any(row and row['hands'][side].get('observed', False) for row in result['frames'].values())
            skip = ('original_path_has_current_observation' if observed else
                'identity_never_reliably_anchored' if side not in self._ever_identity_anchored else
                'no_current_other_hand_multiview_support' if other not in accepted_groups else
                'current_multiview_identity_ambiguous' if decisions[side]['reason'] == 'ambiguous_multiview_identity' else None)
            if skip:
                side_report['reason'] = skip
                self._reacquisition_pending = {key: value for key, value in self._reacquisition_pending.items() if key[0] != side}
                continue
            ready = []
            for cam, row in result['frames'].items():
                if cam not in self.manifests:
                    continue
                key = (side, cam)
                if row is None:
                    # No synchronized exposure is not a failed detection.
                    # The next native exposure must still be consecutive and
                    # within the explicitly bounded actual capture interval.
                    continue
                camera_items = [item for item in items if item['camera'] == cam
                    and item['native_id'] not in used and item['label'] == side
                    and item['score'] is not None and item['score'] >= self.reliable_score]
                detail = {'accepted': False}
                side_report['camera_decisions'][cam] = detail
                if len(camera_items) != 1:
                    self._reacquisition_pending.pop(key, None)
                    detail['reason'] = 'no_unique_reliable_same_side_current_candidate'
                    continue
                item = camera_items[0]
                detail.update(native_candidate_id=item['native_id'], original_sdk_label=item['sdk'].get('handedness_label'),
                    original_sdk_score=item['score'])
                if item['native_id'] in contested:
                    self._reacquisition_pending.pop(key, None)
                    detail['reason'] = 'current_multiview_conflict_or_ambiguity'
                    continue
                safe, separation = self._reacquisition_other_hand_gate(item, accepted_groups[other], row['hands'][other])
                detail.update(separation)
                if not safe:
                    self._reacquisition_pending.pop(key, None)
                    continue
                state, continuity = self._reacquisition_step(self._reacquisition_pending.get(key), item)
                self._reacquisition_pending[key] = state
                detail.update(continuity, confirmation_count=state['count'],
                    confirmation_native_frame_indices=state['native_frame_indices'],
                    confirmation_timestamps_ns=state['timestamps_ns'])
                if state['count'] >= self.reacquisition_confirm_frames:
                    ready.append((cam, item, state, detail))
            if not ready:
                side_report['reason'] = 'no_confirmed_current_tracklet'
                continue
            reference = result.get('reference_camera')
            ready.sort(key=lambda value: (value[0] != reference, value[0]))
            cam, item, state, detail = ready[0]
            self._emit_candidate(result, side, item, 'single_view_reacquired',
                identity_current_observation_only=True, monocular_geometry_unverified=True,
                identity_reacquisition_confirmation_count=state['count'],
                identity_reacquisition_required_frames=self.reacquisition_confirm_frames,
                identity_reacquisition_native_frame_indices=state['native_frame_indices'],
                identity_reacquisition_timestamps_ns=state['timestamps_ns'],
                identity_reacquisition_first_timestamp_ns=state['first_timestamp_ns'],
                identity_reacquisition_other_multiview_candidate_ids=[m['native_id'] for m in accepted_groups[other]['members']],
                identity_reacquisition_support_kind='current_2d_identity_tracklet')
            detail.update(accepted=True, reason='accepted_current_single_view_identity_reacquisition')
            side_report.update(accepted=True, reason=detail['reason'], camera_id=cam,
                native_candidate_id=item['native_id'], confirmation_count=state['count'])
            used.add(item['native_id'])
            self._counts['reacquired_current_candidate_observations'] += 1
            self._counts['reacquired_hand_packets'] += 1
            self._counts['accepted_hand_packets'] += 1
        return report

    def process(self, packet):
        stamp = packet['timestamp_ns']
        if isinstance(stamp, bool) or not isinstance(stamp, (int, np.integer)):
            raise ValueError('Synchronized capture timestamp must be an integer')
        if self._last_ns is not None and stamp <= self._last_ns:
            raise ValueError('Cross-view capture timestamps must strictly increase')
        self._last_ns = int(stamp)
        result = {**packet, 'frames': {cam: copy.deepcopy(row) if row else None
                                      for cam, row in packet['frames'].items()}}
        items, ignored = [], []
        for cam, row in result['frames'].items():
            if row is None or cam not in self.manifests:
                continue
            native = row['frame_index']
            if native <= self._seen.get(cam, -1):
                raise ValueError('A native candidate frame cannot be consumed more than once')
            self._seen[cam] = native
            candidates = list(row.get('sdk_candidates', [])) + list(row.get('recovery_candidates', []))
            for index, candidate in enumerate(candidates):
                item = self._candidate(cam, row, candidate, index)
                if item is not None:
                    items.append(item)
                else:
                    ignored.append({'camera_id': cam, 'candidate_index': index,
                                    'reason': 'insufficient_valid_current_wrist_palm_observations'})
            row['hands'] = {side: missing_hand(side) for side in SIDES}
        groups = self._groups(items)
        costs = {(side, i): self._side_cost(side, group, stamp)
                 for side in SIDES for i, group in enumerate(groups)}
        assignments = []
        for pair in itertools.product(range(-1, len(groups)), repeat=2):
            if pair[0] >= 0 and pair[1] >= 0:
                if groups[pair[0]]['ids'] & groups[pair[1]]['ids']:
                    continue
                if np.linalg.norm(groups[pair[0]]['wrist']-groups[pair[1]]['wrist']) < .035:
                    continue
            value = 0.
            for side, group_id in zip(SIDES, pair):
                cost = costs.get((side, group_id)) if group_id >= 0 else None
                if group_id >= 0 and cost is None:
                    break
                value += cost[0] if cost is not None else 2.
            else:
                assignments.append((value, pair))
        assignments.sort(key=lambda row: (row[0], row[1]))
        best_cost, best = assignments[0]
        decisions, accepted_groups = {}, {}
        for side_index, side in enumerate(SIDES):
            group_id = best[side_index]
            alternatives = [cost for cost, pair in assignments if pair[side_index] != group_id
                and not (group_id >= 0 and pair[side_index] >= 0
                         and self._same_physical_group(groups[group_id], groups[pair[side_index]]))]
            margin = min(alternatives)-best_cost if alternatives else float('inf')
            accepted = bool(group_id >= 0 and margin >= self.minimum_margin)
            reason = ('accepted_current_multiview_group' if accepted else
                      'ambiguous_multiview_identity' if group_id >= 0 else 'no_confirmed_multiview_identity')
            decisions[side] = {'accepted': accepted, 'reason': reason,
                'margin': float(margin) if np.isfinite(margin) else None}
            if not accepted:
                for row in result['frames'].values():
                    if row is not None:
                        row['hands'][side]['identity_uncertain'] = True
                        row['hands'][side]['identity_rejection_reason'] = reason
                self._counts[reason] += 1
                continue
            group = groups[group_id]
            accepted_groups[side] = group
            anchor = costs[side, group_id][1]
            if self.identity_reacquisition and anchor:
                self._ever_identity_anchored.add(side)
            previous = self._tracks.get(side)
            velocities = {joint: np.zeros(3) for joint in group['points3d']}
            if previous is not None:
                dt = (stamp-previous['timestamp_ns'])*1e-9
                if 0 < dt <= self.maximum_track_age_s:
                    for joint in set(group['points3d'])&set(previous['points3d']):
                        velocity = (group['points3d'][joint]-previous['points3d'][joint])/dt
                        speed = np.linalg.norm(velocity)
                        if speed > self.maximum_speed_m_s:
                            velocity *= self.maximum_speed_m_s/speed
                        velocities[joint] = velocity
            self._tracks[side] = {'wrist': group['wrist'].copy(), 'points3d': copy.deepcopy(group['points3d']),
                                  'velocities': velocities,
                                  'timestamp_ns': int(stamp)}
            decisions[side].update(camera_ids=[m['camera'] for m in group['members']],
                source_candidate_ids=[m['source_candidate_id'] for m in group['members']],
                epipolar_error_px=group['epipolar_error'], palm_reference_m=group['wrist'].tolist(),
                independent_same_side_anchor=anchor)
            for item in group['members']:
                self._emit_candidate(result, side, item, 'multiview_sdk_anchor' if anchor else 'multiview_temporal')
                if self.single_view_continuation:
                    self._remember_view(side, item)
            if self.single_view_continuation:
                # Geometry-supported continuation is multiview support too;
                # it is never described as independent anatomical ground truth.
                self._multiview_support_ns[side] = int(stamp)
            self._counts['accepted_hand_packets'] += 1
        self._counts['packets'] += 1
        self.last_report = {'timestamp_ns': int(stamp), 'candidate_count': len(items),
            'geometric_group_count': len(groups), 'decisions': decisions, 'ignored_candidates': ignored,
            'native_candidate_one_use': True, 'predicted_pixels_used': False,
            'anatomical_side_ground_truth_verified': False, 'landmark_semantics_ground_truth_verified': False}
        if self.single_view_continuation:
            self.last_report['single_view_continuation'] = self._continue_single_view(
                result, items, groups, accepted_groups, decisions, int(stamp))
        if self.identity_reacquisition:
            self.last_report['identity_reacquisition'] = self._reacquire_identity(
                result, items, groups, accepted_groups, decisions)
        result['multiview_identity'] = copy.deepcopy(self.last_report)
        return result

    def summary(self):
        summary = {'schema': 'conservative-cross-view-hand-identity/v1', **dict(self._counts),
            'bootstrap_policy': 'At least2geometrically matched reliable same-side SDK votes without reliable opposition; no screen-side initialization.',
            'temporal_reference': 'Median of the same at least3MCP5/9/13/17 joints shared across all matched cameras and the preceding track; missing wrist pixels remain missing.',
            'ambiguity_policy': 'Missing slots with identity_uncertain; no predicted pixels, no landmark reordering.',
            'maximum_track_age_s': self.maximum_track_age_s,
            'epipolar_gate_px': self.epipolar_gate_px,
            'anatomical_side_ground_truth_verified': False,
            'landmark_semantics_ground_truth_verified': False}
        if self.single_view_continuation:
            summary['single_view_continuation'] = {'enabled': True,
                'maximum_multiview_support_age_s': self.single_view_max_age_s,
                'minimum_assignment_margin': self.single_view_margin,
                'policy': 'Current candidates may continue an established same-camera MCP track briefly after multiview support. No single-view bootstrap, predicted pixels, or support-lifetime extension.',
                'palm_motion_gate_px': '8 + 0.45*previous_MCP_extent_px + 6*previous_MCP_extent_px*elapsed_seconds',
                'palm_shape_gate_px': '0.35*previous_MCP_extent_px + 2',
                'palm_extent_ratio_range': [.6, 1.7], 'minimum_palm_extent_px': 4.,
                'sdk_label_cost_maximum': .15,
                'same_camera_prediction_maximum_MCP_extents_per_s': 6.,
                'other_current_multiview_projection_exclusion': {
                    'minimum_shared_mcps': 3, 'maximum_median_reprojection_px': self.wrist_gate_px,
                    'maximum_centered_palm_shape_error_px': self.wrist_gate_px},
                'current_multiview_conflict_bypass': False}
            if self.reference_view_fallback:
                summary['single_view_continuation']['reference_view_fallback'] = {
                    'enabled': True, 'reference_source': 'packet.reference_camera',
                    'policy': 'Only an already eligible reference-view proposal with reliable same-side SDK evidence survives inconsistent simultaneous continuation proposals; no accepted multiview group for this side, no camera substitution, no support-lifetime extension.',
                    'minimum_same_side_sdk_score': self.reliable_score,
                    'sdk_score_is_landmark_confidence': False,
                    'monocular_geometry_verified': False}
        if self.identity_reacquisition:
            summary['identity_reacquisition'] = {'enabled': True,
                'required_consecutive_native_frames': self.reacquisition_confirm_frames,
                'minimum_same_side_sdk_score': self.reliable_score, 'maximum_native_dt_s': .2,
                'policy': 'Previously anchored side only; unique reliable same-side current candidates, current other-hand multiview exclusion and disjoint visible regions, then consecutive fresh 2D confirmation. One current camera only; no backfill or original-state modification.',
                'metric_geometry_verified': False, 'anatomical_side_ground_truth_verified': False}
        return summary
