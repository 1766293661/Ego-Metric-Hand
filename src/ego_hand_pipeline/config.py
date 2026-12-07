"""Validated JSON configuration; importing this module loads no vision SDK."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
import json
import math
import re
from pathlib import Path
from typing import Any


CAMERA_IDS = ('m00', 'm01', 'm02', 'm03', 'm04')


def normalize_camera_id(value: str) -> str:
    text = str(value).lower().strip()
    if text.isdigit():
        text = 'm'+text.zfill(2)
    elif text.startswith('m') and text[1:].isdigit():
        text = 'm'+text[1:].zfill(2)
    if (not re.fullmatch(r'[a-z][a-z0-9_-]{0,63}', text)
            or text in {'con', 'prn', 'aux', 'nul'}
            or re.fullmatch(r'(com|lpt)[1-9]', text)):
        raise ValueError(f'Camera ID must be a safe name of letters, digits, _ or -: {value!r}')
    return text


def probability(value: float, name: str) -> None:
    if isinstance(value, bool) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f'{name} must be finite in [0,1]')


@dataclass
class EnhancementConfig:
    enabled: bool = False
    gamma: float = 1.0
    contrast: float = 1.0
    brightness: float = 0.0
    clahe_enabled: bool = False
    clahe_clip_limit: float = 2.0
    clahe_tile_grid_size: int = 8

    def validate(self):
        for name in ('gamma', 'contrast', 'clahe_clip_limit'):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f'enhancement.{name} must be finite and positive')
        if not math.isfinite(self.brightness):
            raise ValueError('enhancement.brightness must be finite')
        if not isinstance(self.clahe_tile_grid_size, int) or self.clahe_tile_grid_size < 1:
            raise ValueError('enhancement.clahe_tile_grid_size must be a positive integer')


@dataclass
class MediaPipeConfig:
    enabled: bool = True
    model_path: str = 'models/mediapipe/hand_landmarker.task'
    running_mode: str = 'VIDEO'
    num_hands: int | None = None
    min_hand_detection_confidence: float = 0.3
    min_hand_presence_confidence: float = 0.3
    min_tracking_confidence: float = 0.3
    device: str = 'cpu'
    batch_size: int = 1
    input_image_space: str = 'raw'

    def validate(self):
        if self.input_image_space not in ('raw', 'rectified'):
            raise ValueError('mediapipe.input_image_space must be raw or rectified')
        if self.running_mode != 'VIDEO':
            raise ValueError('Streaming extraction uses MediaPipe VIDEO mode')
        if self.device.lower() != 'cpu':
            raise ValueError('This MediaPipe Python worker supports CPU only; GPU execution is not implemented')
        if self.batch_size != 1:
            raise ValueError('MediaPipe VIDEO is sequential; batch_size must be1')
        if self.num_hands is not None and (isinstance(self.num_hands, bool) or self.num_hands not in (1, 2)):
            raise ValueError('mediapipe.num_hands must be1 or2')
        for name in ('min_hand_detection_confidence', 'min_hand_presence_confidence', 'min_tracking_confidence'):
            probability(getattr(self, name), 'mediapipe.'+name)


@dataclass
class TrackingConfig:
    enabled: bool = True
    identity_mode: str = 'sdk'
    identity_lost_timeout_s: float = 1.0
    identity_max_prediction_s: float = 0.5
    identity_bootstrap_handedness: float = 0.8
    # This is a handedness classification threshold, NOT point visibility.
    min_handedness_confidence: float = 0.5
    multiview_identity: bool = False
    multiview_single_view_continuation: bool = False
    identity_single_view_max_age_s: float = 0.5
    identity_single_view_margin: float = 0.5
    identity_reference_view_fallback: bool = False
    identity_reacquisition: bool = False
    identity_reacquisition_confirm_frames: int = 3

    def validate(self):
        if not isinstance(self.multiview_identity, bool):
            raise ValueError('tracking.multiview_identity must be boolean')
        if not isinstance(self.multiview_single_view_continuation, bool):
            raise ValueError('tracking.multiview_single_view_continuation must be boolean')
        if self.multiview_single_view_continuation and not self.multiview_identity:
            raise ValueError('Single-view continuation requires tracking.multiview_identity=true')
        if not isinstance(self.identity_reference_view_fallback, bool):
            raise ValueError('tracking.identity_reference_view_fallback must be boolean')
        if self.identity_reference_view_fallback and not self.multiview_single_view_continuation:
            raise ValueError('Reference-view fallback requires tracking.multiview_single_view_continuation=true')
        if not isinstance(self.identity_reacquisition, bool):
            raise ValueError('tracking.identity_reacquisition must be boolean')
        if self.identity_reacquisition and not self.multiview_single_view_continuation:
            raise ValueError('Identity reacquisition requires tracking.multiview_single_view_continuation=true')
        if (isinstance(self.identity_reacquisition_confirm_frames, bool)
                or not isinstance(self.identity_reacquisition_confirm_frames, int)
                or self.identity_reacquisition_confirm_frames < 3):
            raise ValueError('tracking.identity_reacquisition_confirm_frames must be an integer >=3')
        if self.identity_mode not in ('trajectory', 'sdk'):
            raise ValueError('tracking.identity_mode must be trajectory or sdk')
        for name in ('identity_lost_timeout_s', 'identity_max_prediction_s',
                     'identity_single_view_max_age_s', 'identity_single_view_margin'):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(f'tracking.{name} must be finite and positive')
        if self.identity_max_prediction_s > self.identity_lost_timeout_s:
            raise ValueError('tracking.identity_max_prediction_s cannot exceed identity_lost_timeout_s')
        if self.identity_single_view_max_age_s > self.identity_lost_timeout_s:
            raise ValueError('tracking.identity_single_view_max_age_s cannot exceed identity_lost_timeout_s')
        probability(self.identity_bootstrap_handedness, 'tracking.identity_bootstrap_handedness')
        probability(self.min_handedness_confidence, 'tracking.min_handedness_confidence')


@dataclass
class RectificationConfig:
    enabled: bool = True
    require_full_valid_domain: bool = True
    no_crop: bool = True
    no_resize: bool = True
    # Optional lens/FOV overrides. Image undistortion preserves physical axes.
    cameras: dict[str, dict[str, Any]] = field(default_factory=dict)

    def validate(self):
        if not self.require_full_valid_domain or not self.no_crop or not self.no_resize:
            raise ValueError('Rectification requires full source support, no crop and no resize')
        normalized = {}
        for camera, values in self.cameras.items():
            canonical_camera = normalize_camera_id(camera)
            if canonical_camera in normalized:
                raise ValueError('Duplicate rectification camera aliases')
            normalized[canonical_camera] = values
            for name in ('horizontal_fov_deg', 'pitch_down_deg', 'principal_x', 'principal_y'):
                if name in values and not math.isfinite(values[name]):
                    raise ValueError(f'rectification.cameras.{camera}.{name} must be finite')
            if values.get('pitch_down_deg', 0.) != 0.:
                raise ValueError('Pure undistortion requires pitch_down_deg=0; virtual camera rotation is disabled')
            if 'horizontal_fov_deg' in values and not 0 < values['horizontal_fov_deg'] < 180:
                raise ValueError('Pinhole FoV must be between0 and180 degrees')
        self.cameras = normalized


@dataclass
class RecoveryConfig:
    """Bounded current-image retries; predictions are search hints only."""
    enabled: bool = False
    workers: int = 1
    roi_enabled: bool = True
    roi_padding: float = 3.0
    search_max_age_s: float = 1.5
    maximum_candidates_per_missing_hand: int = 1
    minimum_palm_width_px: float = 12.0
    minimum_bbox_span_px: float = 20.0
    duplicate_distance_px: float = 6.0
    max_calls_per_frame: int = 8
    variants: list[dict[str, Any]] = field(default_factory=lambda: [
        {'name': 'mirror', 'rotation_degrees': 0, 'mirror': True, 'threshold': .3, 'scope': 'full'},
        {'name': 'mirror_low', 'rotation_degrees': 0, 'mirror': True, 'threshold': .1, 'scope': 'full'},
        {'name': 'upright_low', 'rotation_degrees': 0, 'mirror': False, 'threshold': .1, 'scope': 'full'},
        {'name': 'reverse_low', 'rotation_degrees': 180, 'mirror': False, 'threshold': .1, 'scope': 'full'},
        {'name': 'mirror_reverse_low', 'rotation_degrees': 180, 'mirror': True, 'threshold': .1, 'scope': 'full'},
        {'name': 'quarter_low', 'rotation_degrees': 90, 'mirror': False, 'threshold': .1, 'scope': 'full'},
        {'name': 'roi', 'rotation_degrees': 0, 'mirror': False, 'threshold': .3, 'scope': 'roi'},
    ])

    def validate(self):
        if not isinstance(self.enabled, bool) or not isinstance(self.roi_enabled, bool):
            raise ValueError('recovery enabled/roi_enabled must be boolean')
        if isinstance(self.workers, bool) or not isinstance(self.workers, int) or not 1 <= self.workers <= 3:
            raise ValueError('recovery.workers must be an integer in [1,3]')
        for name in ('roi_padding', 'search_max_age_s', 'minimum_palm_width_px',
                     'minimum_bbox_span_px', 'duplicate_distance_px'):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(f'recovery.{name} must be finite and positive')
        for name in ('max_calls_per_frame', 'maximum_candidates_per_missing_hand'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f'recovery.{name} must be a positive integer')
        if self.max_calls_per_frame > 12 or self.maximum_candidates_per_missing_hand > 2:
            raise ValueError('Recovery retry/candidate budgets are intentionally bounded')
        if not isinstance(self.variants, list) or not self.variants:
            raise ValueError('recovery.variants must be a nonempty list')
        names = set()
        for variant in self.variants:
            if set(variant) != {'name', 'rotation_degrees', 'mirror', 'threshold', 'scope'}:
                raise ValueError('Each recovery variant requires name, rotation_degrees, mirror, threshold, scope')
            if not isinstance(variant['name'], str) or not variant['name'] or variant['name'] in names:
                raise ValueError('Recovery variant names must be nonempty and unique')
            names.add(variant['name'])
            if variant['rotation_degrees'] not in (0, 90, 180, 270) or isinstance(variant['rotation_degrees'], bool):
                raise ValueError('Recovery rotations must be right angles')
            if not isinstance(variant['mirror'], bool) or variant['scope'] not in ('full', 'roi'):
                raise ValueError('Invalid recovery mirror/scope')
            probability(variant['threshold'], 'recovery.variant.threshold')


@dataclass
class OptimizationConfig:
    window_frames: int = 48
    context_frames: int = 8
    iterations: int = 200
    outer_steps: int = 5
    wrist_weight: float = 50.0
    temporal_weight: float = 0.2
    smoothing_window: int = 11
    smoothing: bool = True
    initial_depth_m: float = 0.6
    threads: int = 2
    hand_workers: int = 1
    geometric_quality: bool = False
    articulated_initialization: bool = False
    seed_iterations: int = 100
    seed_mode: str = 'triangulated'
    seed_pixel_loss: str = 'l2'
    translation_parameter_scale_m: float = 1.
    local_rotation_acceleration_weight: float = 0.
    pose_seed_candidates: bool = False
    pose_seed_trigger_rotation_deg: float = 60.
    pose_seed_minimum_views: int = 2
    pose_seed_identity_threshold: float = .8
    local_rotation_smoothing_sigma_frames: float = 0.
    local_rotation_smoothing_window: int = 7

    def validate(self):
        if not isinstance(self.pose_seed_candidates, bool):
            raise ValueError('optimization.pose_seed_candidates must be boolean')
        if (isinstance(self.pose_seed_trigger_rotation_deg, bool)
                or not math.isfinite(self.pose_seed_trigger_rotation_deg)
                or not 0 <= self.pose_seed_trigger_rotation_deg <= 180):
            raise ValueError('optimization.pose_seed_trigger_rotation_deg must lie in [0,180]')
        if (isinstance(self.pose_seed_minimum_views, bool)
                or not isinstance(self.pose_seed_minimum_views, int) or self.pose_seed_minimum_views < 1):
            raise ValueError('optimization.pose_seed_minimum_views must be a positive integer')
        probability(self.pose_seed_identity_threshold, 'optimization.pose_seed_identity_threshold')
        if (isinstance(self.local_rotation_smoothing_sigma_frames, bool)
                or not math.isfinite(self.local_rotation_smoothing_sigma_frames)
                or self.local_rotation_smoothing_sigma_frames < 0):
            raise ValueError('optimization.local_rotation_smoothing_sigma_frames must be finite and nonnegative')
        if (isinstance(self.local_rotation_smoothing_window, bool)
                or not isinstance(self.local_rotation_smoothing_window, int)
                or self.local_rotation_smoothing_window < 3
                or self.local_rotation_smoothing_window % 2 != 1):
            raise ValueError('optimization.local_rotation_smoothing_window must be an odd integer >=3')
        if not isinstance(self.geometric_quality, bool) or not isinstance(self.articulated_initialization, bool):
            raise ValueError('Optimization quality and initialization switches must be boolean')
        if self.seed_mode not in ('pixel', 'triangulated') or self.seed_pixel_loss not in ('l2', 'pseudo_huber'):
            raise ValueError('Unsupported articulated seed mode or pixel loss')
        if not math.isfinite(self.translation_parameter_scale_m) or self.translation_parameter_scale_m <= 0:
            raise ValueError('optimization.translation_parameter_scale_m must be finite and positive')
        if not math.isfinite(self.local_rotation_acceleration_weight) or self.local_rotation_acceleration_weight < 0:
            raise ValueError('optimization.local_rotation_acceleration_weight must be finite and nonnegative')
        if isinstance(self.hand_workers, bool) or self.hand_workers not in (1, 2):
            raise ValueError('optimization.hand_workers must be1 or2')
        for name in ('window_frames', 'iterations', 'outer_steps', 'threads', 'seed_iterations'):
            if not isinstance(getattr(self, name), int) or getattr(self, name) < 1:
                raise ValueError(f'optimization.{name} must be a positive integer')
        if self.window_frames < 3 or not 0 <= self.context_frames < self.window_frames//2:
            raise ValueError('optimization requires window_frames>=3 and context_frames less than half the window')
        if self.smoothing_window < 3 or self.smoothing_window % 2 != 1:
            raise ValueError('optimization.smoothing_window must be odd and at least3')
        for name in ('wrist_weight', 'temporal_weight', 'initial_depth_m'):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0 or (name == 'initial_depth_m' and value <= .08):
                raise ValueError(f'optimization.{name} has an invalid value')


OptimizerConfig = OptimizationConfig


@dataclass
class QualityGateConfig:
    """Observation support checks, not a claim of landmark ground truth."""
    enabled: bool = True
    min_observed_frames: int = 8
    min_active_coverage: float = .5
    max_internal_gap_s: float = 1.0
    min_multiview_support_ratio: float = .1
    max_inconsistent_pair_ratio: float = .5
    min_valid_points: int = 6
    min_valid_mcps: int = 3
    min_palm_span_px: float = 4.0
    min_bbox_span_px: float = 8.0
    min_bone_length_px: float = .5
    max_collapsed_bone_ratio: float = .75
    tolerance_ns: int = 2_000_000

    def validate(self):
        if not isinstance(self.enabled, bool):
            raise ValueError('quality_gate.enabled must be boolean')
        for name in ('min_active_coverage', 'min_multiview_support_ratio',
                     'max_inconsistent_pair_ratio', 'max_collapsed_bone_ratio'):
            probability(getattr(self, name), 'quality_gate.'+name)
        for name in ('min_observed_frames', 'min_valid_points', 'min_valid_mcps'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f'quality_gate.{name} must be a positive integer')
        if not 6 <= self.min_valid_points <= 21 or not 3 <= self.min_valid_mcps <= 4:
            raise ValueError('Quality point counts exceed the21-joint hand definition')
        for name in ('max_internal_gap_s', 'min_palm_span_px', 'min_bbox_span_px', 'min_bone_length_px'):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(f'quality_gate.{name} must be finite and positive')
        if isinstance(self.tolerance_ns, bool) or not isinstance(self.tolerance_ns, int) or self.tolerance_ns < 0:
            raise ValueError('quality_gate.tolerance_ns must be a nonnegative integer')


@dataclass
class PipelineConfig:
    input_path: str | None = None
    input_mode: str = 'auto'
    output_dir: str = 'output_run'
    subject_id: str = 'operator_001'
    run_tag: str | None = None
    camera_ids: tuple[str, ...] = ('m01', 'm02', 'm03')
    display_camera_id: str | None = None
    reference_camera_id: str | None = None
    hands: str = 'right'
    calibration_path: str | None = None
    camera_mapping_path: str | None = None
    workers: int = 3
    batch_workers: int = 1
    mediapipe_python: str | None = None
    hand_calibrations: dict[str, str] = field(default_factory=dict)
    mano_model_paths: dict[str, str] = field(default_factory=dict)
    undistort: bool = True
    smooth_3d: bool = True
    mediapipe: MediaPipeConfig = field(default_factory=MediaPipeConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    rectification: RectificationConfig = field(default_factory=RectificationConfig)
    enhancement: EnhancementConfig = field(default_factory=EnhancementConfig)
    optimizer: OptimizationConfig = field(default_factory=OptimizationConfig)
    recovery: RecoveryConfig = field(default_factory=RecoveryConfig)
    quality_gate: QualityGateConfig = field(default_factory=QualityGateConfig)

    @property
    def optimization(self):
        return self.optimizer

    @property
    def selected_hands(self) -> tuple[str, ...]:
        return ('right', 'left') if self.hands == 'both' else (self.hands,)

    @property
    def sdk_num_hands(self) -> int:
        return self.mediapipe.num_hands or (2 if self.hands == 'both' else 1)

    @property
    def display_camera(self) -> str:
        """One display view; selecting it never removes optimization cameras."""
        return self.display_camera_id or ('m02' if 'm02' in self.camera_ids else self.camera_ids[0])

    @property
    def resolved_mode(self) -> str:
        return ('mono' if len(self.camera_ids) == 1 else 'multiview') if self.input_mode == 'auto' else self.input_mode

    @property
    def reference_camera(self) -> str:
        """Capture synchronization reference, independent of display selection."""
        return self.reference_camera_id or ('m02' if 'm02' in self.camera_ids else self.camera_ids[0])

    def validate(self):
        from .calibration_registry import validate_subject_id
        validate_subject_id(self.subject_id)
        if self.run_tag is not None and (not self.run_tag or
                any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in self.run_tag)):
            raise ValueError('run_tag must be a nonempty ASCII name using letters, digits, _ or -')
        self.camera_ids = tuple(normalize_camera_id(c) for c in self.camera_ids)
        if not self.camera_ids or len(set(self.camera_ids)) != len(self.camera_ids):
            raise ValueError('camera_ids must be a nonempty unique camera list')
        if self.input_mode not in ('auto', 'mono', 'multiview'):
            raise ValueError('input_mode must be auto, mono or multiview')
        if self.resolved_mode == 'mono' and len(self.camera_ids) != 1:
            raise ValueError('mono input_mode requires exactly one camera ID')
        if self.resolved_mode == 'multiview' and len(self.camera_ids) < 2:
            raise ValueError('multiview input_mode requires at least two camera IDs')
        if self.reference_camera_id is not None:
            self.reference_camera_id = normalize_camera_id(self.reference_camera_id)
            if self.reference_camera_id not in self.camera_ids:
                raise ValueError('reference_camera_id must be one of camera_ids')
        if self.display_camera_id is not None:
            self.display_camera_id = normalize_camera_id(self.display_camera_id)
            if self.display_camera_id not in self.camera_ids:
                raise ValueError('display_camera_id must be one of camera_ids')
        if self.hands not in ('right', 'left', 'both'):
            raise ValueError('hands must be right, left or both; there is no automatic mirroring')
        if not isinstance(self.workers, int) or isinstance(self.workers, bool) or self.workers < 1:
            raise ValueError('workers must be a positive integer')
        if not isinstance(self.batch_workers, int) or isinstance(self.batch_workers, bool) or self.batch_workers < 1:
            raise ValueError('batch_workers must be a positive integer')
        self.mediapipe.validate()
        if self.hands == 'both' and self.sdk_num_hands < 2:
            raise ValueError('hands=both requires mediapipe.num_hands=2')
        self.tracking.validate()
        if self.resolved_mode == 'mono' and self.tracking.multiview_identity:
            raise ValueError('Monocular input uses per-camera identity; disable tracking.multiview_identity')
        self.rectification.validate()
        self.enhancement.validate()
        self.optimizer.validate()
        self.recovery.validate()
        self.quality_gate.validate()
        if self.recovery.enabled and (self.hands != 'both' or not self.tracking.multiview_identity
                or len(self.camera_ids) < 2 or self.mediapipe.input_image_space != 'raw'):
            raise ValueError('Recovery requires both hands, raw MediaPipe inputs and multiview identity')
        for mapping in (self.hand_calibrations, self.mano_model_paths):
            if set(mapping)-{'right', 'left'}:
                raise ValueError('Hand calibration/model keys must be right or left')

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _construct(cls, values: dict[str, Any]):
    known = {item.name for item in fields(cls)}
    unknown = set(values)-known
    if unknown:
        raise ValueError(f'Unknown {cls.__name__} settings: {sorted(unknown)}')
    return cls(**values)


def config_from_dict(values: dict[str, Any]) -> PipelineConfig:
    values = dict(values)
    if 'optimization' in values:
        if 'optimizer' in values:
            raise ValueError('Specify optimizer only once')
        values['optimizer'] = values.pop('optimization')
    for name, cls in (('mediapipe', MediaPipeConfig), ('tracking', TrackingConfig),
                      ('rectification', RectificationConfig), ('enhancement', EnhancementConfig),
                      ('optimizer', OptimizationConfig), ('recovery', RecoveryConfig),
                      ('quality_gate', QualityGateConfig)):
        if name in values:
            values[name] = _construct(cls, dict(values[name]))
    config = _construct(PipelineConfig, values)
    config.validate()
    return config


def load_config(path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> PipelineConfig:
    values = json.loads(Path(path).read_text(encoding='utf-8')) if path else {}
    if not isinstance(values, dict):
        raise ValueError('Pipeline configuration must be a JSON object')
    for key, value in (overrides or {}).items():
        if value is not None:
            if isinstance(value, dict) and isinstance(values.get(key), dict):
                values[key] = {**values[key], **value}
            else:
                values[key] = value
    return config_from_dict(values)
