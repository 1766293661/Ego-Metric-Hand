"""Bounded MANO fitting over synchronized landmark packets; no images retained.

The physical calibration reference stays unchanged when a view is rectified.
Current-image point availability gates the loss; no missing 2D point is filled.
Compact pose arrays on disk permit a second interpolation pass over long gaps.
"""
from __future__ import annotations

from dataclasses import asdict, is_dataclass
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import logging
import math
from pathlib import Path
import pickle
from typing import Mapping
import warnings
import time

import numpy as np
import torch
from torch import nn

LOGGER = logging.getLogger(__name__)
_PROCESS_MODELS = {}


def _initialize_fit_process(threads):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)


def _pose_candidate_metrics(data, result, model, config):
    """Recompute the unchanged physical objective and diagnostics for a fit."""
    legacy, pose, _, _ = _legacy()
    from .legacy.optimizer_observations import observation_inputs
    inputs = observation_inputs(data, config)
    tensor = lambda value: torch.as_tensor(value, dtype=model.betas.dtype, device=model.betas.device)
    theta, wrist = np.asarray(result['theta']), np.asarray(result['translation_m'])
    finite = np.isfinite(theta).all(-1) & np.isfinite(wrist).all(-1)
    with torch.inference_mode():
        total, terms = legacy.multiview_loss(tensor(theta), tensor(wrist),
            tensor(inputs.targets), tensor(inputs.weights),
            tensor((data['timestamps_ns']-data['timestamps_ns'][0])*1e-9),
            torch.as_tensor(inputs.usable, dtype=torch.bool, device=model.betas.device), model,
            *[tensor(data[key]) for key in ('K', 'D', 'R', 't')], config,
            projection_kind=data.get('projection_kind'),
            depth_reliability=tensor(data['depth_reliability']) if 'depth_reliability' in data else None,
            depth_axis=tensor(data['depth_axis']) if 'depth_axis' in data else None)
        clean = np.where(finite[:, None], theta, 0.)
        xyz = model(tensor(clean[:, :3]), tensor(clean[:, 3:]))['joints'] + tensor(np.where(finite[:, None], wrist, 0.))[:, None]
        uv = legacy.project_views(xyz, *[tensor(data[key]) for key in ('K', 'D', 'R', 't')],
            projection_kind=data.get('projection_kind')).cpu().numpy()
        ids = np.flatnonzero(finite[:-1] & finite[1:])
        root_max = None
        if len(ids):
            rotations = pose.axis_angle_to_matrix(tensor(clean[:, :3]))
            relative = rotations[ids+1] @ rotations[ids].transpose(-1, -2)
            cos = ((relative.diagonal(dim1=-2, dim2=-1).sum(-1)-1)*.5).clamp(-1, 1)
            root_max = float(torch.rad2deg(torch.acos(cos)).max())
    error = np.linalg.norm(uv-inputs.targets, axis=-1)
    valid = inputs.input_mask & finite[:, None, None]
    per_view = {}
    for v, name in enumerate(data.get('camera_ids', [str(i) for i in range(valid.shape[1])])):
        points = error[:, v][valid[:, v]]
        root = error[:, v, 0][valid[:, v, 0]]
        per_view[name] = {'point_count': int(len(points)),
            'mean_reprojection_px': float(points.mean()) if len(points) else None,
            **{f'p{p}_reprojection_px': float(np.percentile(points, p)) if len(points) else None
               for p in (50, 90, 95)},
            'wrist_rms_px': float(np.sqrt(np.mean(root**2))) if len(root) else None}
    return {'original_total': float(total), 'original_terms': {k: float(v) for k, v in terms.items()},
        'finite_pose_frames': int(finite.sum()), 'per_view': per_view, 'root_max_step_deg': root_max}


def _select_pose_seed_candidate(data, baseline, model, config, baseline_elapsed_s):
    """Try an anomaly-triggered seed, with paired quality checks before loss."""
    from .pose_candidate_quality import (should_try_context_seed, evaluate_candidate,
                                         compare_candidate_quality)
    legacy, _, _, _ = _legacy()
    fixed = np.asarray(data.get('fixed_seed_context_mask', np.zeros(len(data['timestamps_ns']), bool)), bool)
    initial = np.asarray(data['initial_theta'])
    wrist = np.asarray(data['initial_translation_m'])
    finite_fixed = fixed & np.isfinite(initial).all(-1) & np.isfinite(wrist).all(-1)
    report = {'enabled': True, 'selected': 'baseline', 'candidate_attempted': False,
        'policy': 'conditional_geometry_temporal_loss/v1',
        'comparison': 'Same observations, timestamps, weights and fixed context. Geometric safety, paired temporal non-regression, then strict original loss improvement; no output blending.',
        'diagnostic_limit': 'These checks reject measured regressions; they do not certify true motion, anatomical side or accuracy. Triangulation may be unknown.',
        'baseline_elapsed_s': baseline_elapsed_s, 'candidates': {}}
    if not finite_fixed.any() or not (~fixed).any() or np.any(fixed & ~finite_fixed):
        report['selection_reason'] = 'No complete finite committed context and new frames; retained baseline.'
        baseline['pose_seed_selection_report'] = report
        return baseline
    triggered, trigger_report = should_try_context_seed(data, model, config,
        trigger_rotation_deg=data.get('pose_seed_trigger_rotation_deg', 60.),
        min_views=data.get('pose_seed_minimum_views', 2),
        identity_threshold=data.get('pose_seed_identity_threshold', .8))
    report['trigger'] = trigger_report
    if not triggered:
        report['selection_reason'] = 'No configured anomaly trigger; retained baseline without another fit.'
        baseline['pose_seed_selection_report'] = report
        return baseline
    before_beta, before_scale = model.betas.detach().clone(), model.scale.detach().clone()
    candidate_theta = initial.copy()
    last = int(np.flatnonzero(finite_fixed)[-1])
    candidate_theta[~fixed] = initial[last]
    report['maximum_root_seed_gap_deg'] = trigger_report['maximum_root_seed_gap_deg']
    candidate_data = {**data, 'initial_theta': candidate_theta,
        'initial_translation_m': wrist.copy()}
    started = time.perf_counter()
    try:
        base_metrics = _pose_candidate_metrics(data, baseline, model, config)
        base_quality = evaluate_candidate(data, baseline, model, config)
        report['candidates']['baseline'] = {**base_metrics, 'quality': base_quality,
            'elapsed_s': baseline_elapsed_s}
        report['candidate_attempted'] = True
        candidate = legacy.fit_multiview_sequence(candidate_data, model, config=config,
            progress=lambda message: LOGGER.debug('%s', message))
        metrics = _pose_candidate_metrics(data, candidate, model, config)
        quality = evaluate_candidate(data, candidate, model, config)
        report['candidates']['context_theta'] = {**metrics, 'quality': quality,
            'elapsed_s': time.perf_counter()-started}
        base_finite = np.isfinite(baseline['theta']).all(-1) & np.isfinite(baseline['translation_m']).all(-1)
        candidate_finite = np.isfinite(candidate['theta']).all(-1) & np.isfinite(candidate['translation_m']).all(-1)
        context_exact = (np.array_equal(candidate['theta'][fixed], initial[fixed])
            and np.array_equal(candidate['translation_m'][fixed], wrist[fixed]))
        masks_exact = all(np.array_equal(candidate[key], baseline[key], equal_nan=True)
            for key in ('frame_status', 'observed_frame_mask', 'usable_frame_mask',
                        'input_joint_mask', 'optimizer_target_weights') if key in baseline)
        valid = (np.array_equal(candidate_finite, base_finite) and context_exact and masks_exact
            and math.isfinite(metrics['original_total']))
        tolerance = max(1e-7, abs(base_metrics['original_total'])*1e-7)
        quality_ok, quality_reason, quality_report = compare_candidate_quality(base_quality, quality)
        improved = (valid and quality_ok and math.isfinite(base_metrics['original_total'])
            and metrics['original_total'] < base_metrics['original_total']-tolerance)
        report.update(context_exact=context_exact, same_finite_pose_mask=bool(np.array_equal(candidate_finite, base_finite)),
            same_masks_and_weights=masks_exact, strict_improvement_tolerance=tolerance,
            quality_comparison={**quality_report, 'reason': quality_reason,
                'original_loss_checked': bool(valid and quality_ok)})
        if improved:
            result = candidate
            report.update(selected='context_theta', selection_reason='Candidate passed geometric safety and paired temporal non-regression, then strictly lowered the unchanged original objective.')
        else:
            result = baseline
            report['selection_reason'] = ('Rejected candidate: invalid/nonfinite pose, changed fixed context or masks.'
                if not valid else f'Rejected candidate by quality: {quality_reason}' if not quality_ok
                else 'Retained baseline: no strict original-objective improvement.')
    except Exception as error:
        LOGGER.warning('Optional context theta candidate failed; retaining baseline: %s', error)
        report['candidates'].setdefault('context_theta', {}).update(
            elapsed_s=time.perf_counter()-started, error=f'{type(error).__name__}: {error}')
        report['selection_reason'] = 'Optional candidate failed; retained baseline.'
        result = baseline
    if not torch.equal(model.betas, before_beta) or not torch.equal(model.scale, before_scale):
        raise RuntimeError('Pose seed candidate changed fixed beta or scale')
    result['pose_seed_selection_report'] = report
    return result


def _fit_prepared_window(data, model, config):
    legacy, _, _, _ = _legacy()
    n = len(data['timestamps_ns'])
    observed = legacy.multiview_masks(data, config)[1] if n >= 2 else np.zeros(n, bool)
    if observed.sum() >= 2:
        report = None
        if data.get('articulated_seed_options'):
            from .articulated_seed import initialize_articulated
            options = data['articulated_seed_options']
            theta, wrist, report = initialize_articulated(data, model,
                data['initial_theta'], data['initial_translation_m'], config=config,
                iterations=options['iterations'], mode=options['mode'],
                pixel_loss=options['pixel_loss'])
            context = data['fixed_seed_context_mask']
            theta[context] = data['initial_theta'][context]
            wrist[context] = data['initial_translation_m'][context]
            data = {**data, 'initial_theta': theta, 'initial_translation_m': wrist}
        started = time.perf_counter()
        result = legacy.fit_multiview_sequence(data, model, config=config,
            progress=lambda message: LOGGER.debug('%s', message))
        if data.get('pose_seed_candidates', False):
            result = _select_pose_seed_candidate(data, result, model, config, time.perf_counter()-started)
        if report is not None:
            result['articulated_initialization_report'] = report
        return result
    return {'theta': np.full((n, 48), np.nan, np.float32),
        'translation_m': np.full((n, 3), np.nan, np.float32),
        'joints_reference_m': np.full((n, 21, 3), np.nan, np.float32),
        'frame_status': np.zeros(n, np.uint8), 'observed_frame_mask': np.zeros(n, bool)}


def _fit_window_process(data, side, calibration_path, model_path, config_values):
    """One independent hand per task; each side retains its ordered context."""
    key = (side, str(calibration_path), str(model_path))
    if key not in _PROCESS_MODELS:
        _PROCESS_MODELS[key] = make_hand_model(side, calibration_path, model_path)
    legacy, _, _, _ = _legacy()
    return _fit_prepared_window(data, _PROCESS_MODELS[key], legacy.MultiviewConfig(**config_values))


def _legacy():
    from .legacy import optimize_multiview, pose_model, pose_interpolation, final_pose_filter
    return optimize_multiview, pose_model, pose_interpolation, final_pose_filter


def _options(config):
    if config is None:
        return {}
    return asdict(config) if is_dataclass(config) else dict(config)


def _json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _camera_arrays(manifests):
    if not manifests:
        raise ValueError('At least one calibrated camera is required for MANO fitting')
    result = {name: [] for name in ('K', 'D', 'R', 't', 'resolution', 'projection_kind')}
    for cam, meta in manifests.items():
        cal = meta.get('calibration')
        if not cal:
            raise ValueError(f'{cam}: calibrated K/D/extrinsics are required for3D fitting')
        if cal.get('translation_unit', 'm') != 'm':
            raise ValueError(f'{cam}: camera translations must be calibrated in metres')
        k = np.asarray(cal['K'], float)
        d = np.asarray(cal.get('distortion', cal.get('D', np.zeros(4))), float).reshape(-1)
        t = np.asarray(cal.get('T_camera_stereo_left', cal.get('T_camera_reference')), float)
        kind = int(cal.get('projection_kind', meta.get('projection_kind', 0)))
        distortion_model = str(cal.get('distortion_model', '')).lower()
        if kind == 0 and (distortion_model in ('brown', 'brown_conrady', 'plumb_bob', 'radtan', 'opencv')
                          or d.shape != (4,)):
            raise ValueError(f'{cam}: raw Brown-Conrady fitting is unsupported; enable calibrated image undistortion before MANO fitting')
        resolution = np.asarray(meta['resolution'], int)
        if (k.shape != (3, 3) or d.shape != (4,) or t.shape != (4, 4)
                or resolution.shape != (2,) or (resolution <= 0).any()
                or not all(np.isfinite(x).all() for x in (k, d, t))
                or kind not in (0, 1)):
            raise ValueError(f'{cam}: invalid calibrated camera geometry')
        if kind == 1 and np.any(d):
            raise ValueError(f'{cam}: rectified pinhole requires zero distortion')
        if not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-6):
            raise ValueError(f'{cam}: camera rotation must be orthonormal')
        if not np.allclose(t[3], [0., 0., 0., 1.], atol=1e-10, rtol=0):
            raise ValueError(f'{cam}: extrinsics must be a rigid homogeneous transform')
        for name, value in zip(result, (k, d, t[:3, :3], t[:3, 3], resolution, kind)):
            result[name].append(value)
    return {name: np.asarray(value) for name, value in result.items()}


def validate_hand_assets(side, calibration_path, mano_model_path):
    """Fail before reading video/packets; left assets are never fabricated."""
    if side not in ('right', 'left'):
        raise ValueError('Explicit side must be right or left')
    calibration_path, mano_model_path = Path(calibration_path), Path(mano_model_path)
    if not calibration_path.is_file():
        raise FileNotFoundError(f'{side} hand requires its own fixed beta/scale calibration: {calibration_path}')
    calibration = _json(calibration_path)
    if calibration.get('side') != side or calibration.get('mirror', False):
        raise ValueError(f'{side} hand requires an unmirrored side={side} calibration; do not reuse the other hand')
    beta = np.asarray(calibration.get('betas'), float)
    scale = float(calibration.get('scale', 0))
    if beta.shape != (10,) or not np.isfinite(beta).all() or not math.isfinite(scale) or scale <= 0:
        raise ValueError(f'{side}: expected10finite betas and positive scale')
    if not mano_model_path.is_file():
        raise FileNotFoundError(f'{side} hand requires licensed MANO_{side.upper()}.pkl: {mano_model_path}')
    if f'MANO_{side.upper()}' not in mano_model_path.stem.upper():
        raise ValueError(f'{side}: expected its own MANO_{side.upper()}.pkl model')
    return calibration


def repair_left_mano_shape_basis(left_layer, left_path, *, right_data=None):
    """Correct the known LEFT asset X-basis sign bug only when paired evidence agrees.

    The LEFT template, topology, pose blend shapes and prior are retained.
    No asset is written. Already corrected and unrelated bases are unchanged.
    """
    right_path = Path(left_path).with_name('MANO_RIGHT.pkl')
    metadata = {'issue': 'https://github.com/vchoutas/smplx/issues/48',
        'applied': False, 'operation': 'Only loaded LEFT shapedirs[:,0,:] sign when its matching paired basis is affected',
        'asset_file_modified': False, 'reference_model': str(right_path.resolve()),
        'matching_atol': 2e-6, 'matching_rtol': 1e-3}
    if right_data is None:
        if not right_path.is_file():
            return {**metadata, 'status': 'paired_right_asset_unavailable_no_change'}
        metadata['reference_sha256'] = hashlib.sha256(right_path.read_bytes()).hexdigest()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', DeprecationWarning)
            with right_path.open('rb') as stream:
                right_data = pickle.load(stream, encoding='latin1')
    left = left_layer.shapedirs.detach().cpu().numpy()
    left_template = left_layer.v_template.detach().cpu().numpy()
    right = np.asarray(right_data['shapedirs'], float)
    right_template = np.asarray(right_data['v_template'], float)
    if (left.shape != right.shape or left.ndim != 3 or left.shape[1:] != (3, 10)
            or left_template.shape != right_template.shape or left_template.shape != (left.shape[0], 3)
            or not all(np.isfinite(value).all() for value in (left, right, left_template, right_template))):
        return {**metadata, 'status': 'incompatible_basis_shape_or_values_no_change'}
    template_matches = np.allclose(left_template, right_template*np.array([-1., 1., 1.]),
        atol=2e-6, rtol=1e-3)
    yz_matches = np.allclose(left[:, 1:, :], right[:, 1:, :], atol=2e-6, rtol=1e-3)
    same_x = np.allclose(left[:, 0, :], right[:, 0, :], atol=2e-6, rtol=1e-3)
    opposite_x = np.allclose(left[:, 0, :], -right[:, 0, :], atol=2e-6, rtol=1e-3)
    metadata.update(mirrored_templates_match=bool(template_matches), other_basis_axes_match=bool(yz_matches),
        same_x_basis_match=bool(same_x), opposite_x_basis_match=bool(opposite_x),
        same_x_abs_difference_sum=float(np.sum(abs(left[:, 0, :]-right[:, 0, :]))),
        opposite_x_abs_difference_sum=float(np.sum(abs(left[:, 0, :]+right[:, 0, :]))))
    if not template_matches or not yz_matches:
        return {**metadata, 'status': 'paired_shape_basis_mismatch_no_change'}
    if opposite_x and not same_x:
        return {**metadata, 'status': 'already_corrected_no_change'}
    if same_x and not opposite_x:
        with torch.no_grad():
            left_layer.shapedirs[:, 0, :].mul_(-1)
        LOGGER.info('Applied detected MANO_LEFT shape-basis X-sign compatibility fix in memory')
        return {**metadata, 'status': 'affected_left_x_basis_corrected_in_memory', 'applied': True}
    return {**metadata, 'status': 'ambiguous_or_unrelated_x_basis_no_change'}


def make_hand_model(side, calibration_path, mano_model_path):
    """The existing right implementation and a real left MANO share conventions."""
    calibration = validate_hand_assets(side, calibration_path, mano_model_path)
    _, pose, _, _ = _legacy()
    if side == 'right':
        model = pose.FixedShapeMANO(calibration_path, mano_model_path)
        model.model_metadata = {'side': side, 'mano_model_path': str(Path(mano_model_path).resolve()),
            'mano_model_sha256': hashlib.sha256(Path(mano_model_path).read_bytes()).hexdigest(),
            'shape_basis_compatibility': {'status': 'right_asset_unchanged', 'applied': False,
                'asset_file_modified': False}}
        from .fast_mano import enable_fast_joint_forward
        return enable_fast_joint_forward(model)
    # Inherit geometry/order/prior methods, initializing buffers from LEFT data.
    class LeftFixedShapeMANO(pose.FixedShapeMANO):
        def __init__(self):
            nn.Module.__init__(self)
            from .legacy.runtime_compat import apply
            apply()
            import smplx
            from smplx.vertex_ids import vertex_ids
            dtype = torch.float32
            self.calibration_path = str(Path(calibration_path).resolve())
            self.mano_model_path = str(Path(mano_model_path).resolve())
            self.pose_convention = 'absolute_native_MANO_axis_angle_radians; zero_is_identity'
            self.joint_names = tuple(pose.JOINT_NAMES)
            self.register_buffer('betas', torch.tensor(calibration['betas'], dtype=dtype)[None])
            self.register_buffer('scale', torch.tensor(calibration['scale'], dtype=dtype))
            self.register_buffer('joint_map', torch.tensor(pose.MANO_TO_21, dtype=torch.long))
            self.register_buffer('tip_vertex_indices', torch.tensor(list(vertex_ids['mano'].values()), dtype=torch.long))
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', DeprecationWarning)
                with Path(mano_model_path).open('rb') as stream:
                    data = pickle.load(stream, encoding='latin1')
            mean, components, coefficients = [np.asarray(data[k], float)
                for k in ('hands_mean', 'hands_components', 'hands_coeffs')]
            if (mean.shape != (45,) or components.shape != (45, 45)
                    or coefficients.ndim != 2 or coefficients.shape[1] != 45
                    or not all(np.isfinite(x).all() for x in (mean, components, coefficients))
                    or np.any(coefficients.var(0) <= 0)):
                raise ValueError('Invalid LEFT MANO statistical pose prior')
            for name, value in (('prior_pose_mean', mean), ('prior_components', components),
                    ('prior_components_inverse', np.linalg.inv(components)),
                    ('prior_coefficient_mean', coefficients.mean(0)),
                    ('prior_coefficient_std', coefficients.std(0))):
                self.register_buffer(name, torch.tensor(value, dtype=dtype))
            self.prior_metadata = {'source': 'independent MANO_LEFT asset', 'physical_joint_limits_enforced': False}
            self.mano = smplx.MANO(model_path=str(mano_model_path), is_rhand=False,
                use_pca=False, num_pca_comps=45, flat_hand_mean=True, dtype=dtype,
                create_global_orient=False, create_hand_pose=False, create_betas=False,
                create_transl=False, create_body_pose=False).eval().requires_grad_(False)
            self.model_metadata = {'side': 'left', 'mano_model_path': self.mano_model_path,
                'mano_model_sha256': hashlib.sha256(Path(mano_model_path).read_bytes()).hexdigest(),
                'shape_basis_compatibility': repair_left_mano_shape_basis(self.mano, mano_model_path),
                'joint_order': 'MANO native16 plus asset-compatible tip vertices, reordered to wrist/thumb/index/middle/ring/little21',
                'pose_prior': 'Independent LEFT asset hands_mean/components/coefficients; absolute axis-angle with flat_hand_mean=True'}
            self.register_buffer('faces', torch.as_tensor(np.asarray(self.mano.faces), dtype=torch.long))
    from .fast_mano import enable_fast_joint_forward
    return enable_fast_joint_forward(LeftFixedShapeMANO())


class WindowOptimizer:
    """At most48active+8context packet records, compact disk-backed poses only.

    Manifests are keyed by camera id. Packets contain timestamp_ns, frames
    (camera id -> row or None) and reference_frame_index. Row hands are keyed
    by explicit SDK side, with keypoints and point_valid_mask; scores optional.
    """
    def __init__(self, camera_manifests, hand_calibration_paths, config, output_dir,
                 *, model_factory=None):
        self.manifests = (dict(camera_manifests) if isinstance(camera_manifests, Mapping)
                          else {m['camera_id']: m for m in camera_manifests})
        self.cameras = tuple(self.manifests)
        self.geometry = _camera_arrays(self.manifests)
        self.options = _options(config)
        self.output_dir = Path(output_dir)
        self.sides = tuple(hand_calibration_paths)
        if not self.sides or any(side not in ('right', 'left') for side in self.sides):
            raise ValueError('Provide explicit right, left or both hand calibration paths')
        factory = model_factory or make_hand_model
        self._custom_model_factory = model_factory is not None
        models = self.options.get('mano_model_paths', {})
        project = Path(__file__).resolve().parents[2]
        model_paths = {side: models.get(side, project / f'models/mano/MANO_{side.upper()}.pkl')
                       for side in self.sides}
        self.models = {side: factory(side, path, model_paths[side])
            for side, path in hand_calibration_paths.items()}
        self.hand_assets = {}
        for side, model in self.models.items():
            profile = Path(hand_calibration_paths[side])
            asset = Path(model_paths[side])
            if profile.is_file() and asset.is_file():
                self.hand_assets[side] = {'calibration_path': str(profile.resolve()),
                    'mano_model_path': str(asset.resolve()),
                    'calibration_sha256': hashlib.sha256(profile.read_bytes()).hexdigest(),
                    'mano_model_sha256': hashlib.sha256(asset.read_bytes()).hexdigest(),
                    'betas': model.betas.detach().cpu().numpy().reshape(-1).tolist(),
                    'scale': float(model.scale), 'model_metadata': getattr(model, 'model_metadata', {})}
        self.hand_workers = min(int(self.options.get('hand_workers', 1)), len(self.sides))
        if self.hand_workers < 1:
            raise ValueError('hand_workers must be positive')
        if self.hand_workers > 1 and self._custom_model_factory:
            raise ValueError('Parallel hands require serializable independent MANO assets')
        self.window = int(self.options.get('window_frames', 48))
        self.context = int(self.options.get('context_frames', 8))
        if self.window < 3 or not 0 <= self.context < self.window // 2:
            raise ValueError('Window requires at least3frames and context less than half a window')
        self.maximum_buffered_packets = 0
        self._context_seeds = {side: {} for side in self.sides}
        self.initialization_reports = []
        self.observation_quality_reports = []
        self.seed_selection_reports = []
        legacy, _, _, _ = _legacy()
        self.config = legacy.MultiviewConfig(
            window_frames=self.window+self.context, context_frames=self.context,
            lbfgs_iterations=int(self.options.get('iterations', self.options.get('lbfgs_iterations', 200))),
            outer_steps=int(self.options.get('outer_steps', 5)),
            wrist_weight=float(self.options.get('wrist_weight', 50.)),
            temporal_weight=float(self.options.get('temporal_weight', .2)),
            root_angular_speed_limit_rad_s=12. if len(self.cameras) == 1 else 0.,
            translation_parameter_scale_m=float(self.options.get('translation_parameter_scale_m', 1.)),
            local_rotation_acceleration_weight=float(self.options.get('local_rotation_acceleration_weight', 0.)),
            score_threshold=float(self.options.get('score_threshold', .3)),
            threads=int(self.options.get('threads', 2)))
        torch.set_num_threads(self.config.threads)
        self.initial_depth = float(self.options.get('initial_depth_m', .6))
        if not np.isfinite(self.initial_depth) or self.initial_depth <= self.config.min_wrist_depth_m:
            raise ValueError('Initial hand depth must be finite and above the depth bound')

    def _observations(self, packets, side):
        n, v = len(packets), len(self.cameras)
        points = np.full((n, v, 21, 2), np.nan, np.float32)
        scores = np.full((n, v, 21), np.nan, np.float32)
        sdk_scores = scores.copy()
        ids = np.full((n, v), -1, np.int64)
        camera_ns = np.full((n, v), -1, np.int64)
        available = np.zeros((n, v, 21), bool)
        detected = np.zeros((n, v), bool)
        for i, packet in enumerate(packets):
            for j, cam in enumerate(self.cameras):
                frame = packet['frames'].get(cam)
                if frame is None:
                    continue
                ids[i, j] = int(frame['frame_index'])
                camera_ns[i, j] = int(frame['timestamp_ns'])
                hand = frame.get('hands', {}).get(side)
                if hand is None:
                    continue
                xy = np.asarray(hand['keypoints'], np.float32)
                mask = np.asarray(hand['point_valid_mask'], bool)
                if xy.shape != (21, 2) or mask.shape != (21,):
                    raise ValueError('Hand observations require21pixel points and21availability flags')
                width, height = self.geometry['resolution'][j]
                mask &= (np.isfinite(xy).all(-1) & (xy[:, 0] >= 0) & (xy[:, 0] < width)
                         & (xy[:, 1] >= 0) & (xy[:, 1] < height))
                original_scores = np.asarray(hand.get('scores', np.full(21, np.nan)), np.float32)
                if original_scores.shape != (21,):
                    raise ValueError('Optional point scores must have21entries')
                sdk_scores[i, j] = original_scores
                # SDK has no localization confidence: explicit availability is
                # the adapter, kept separate from the untouched NaN score field.
                weights = original_scores if np.isfinite(original_scores).any() else np.ones(21, np.float32)
                points[i, j, mask] = xy[mask]
                scores[i, j, mask] = weights[mask]
                available[i, j] = mask
                detected[i, j] = bool(hand.get('hand_detected', hand.get('detected', True)))
                if not detected[i, j]:
                    points[i, j] = np.nan; scores[i, j] = np.nan; available[i, j] = False
        return {**self.geometry, 'keypoints': points, 'scores': scores,
            'native_sdk_scores': sdk_scores, 'point_valid_mask': available,
            'detection_valid': detected, 'frame_indices': ids,
            'camera_timestamps_ns': camera_ns,
            'timestamps_ns': np.asarray([p['timestamp_ns'] for p in packets], np.int64)}

    def _prepare_window(self, packets, side):
        legacy, _, _, _ = _legacy()
        data = self._observations(packets, side)
        n = len(packets)
        model = self.models[side]
        if self.options.get('geometric_quality', False):
            from .observation_quality import gate_multiview_observations
            data, quality_report = gate_multiview_observations(data, model)
            quality_report.update(side=side, first_timestamp_ns=int(data['timestamps_ns'][0]))
            self.observation_quality_reports.append(quality_report)
        seed_data = {**data, 'point_valid_mask': data.get('measurement_mask', data['point_valid_mask'])}
        theta = np.zeros((n, 48), np.float32)
        theta[:, 3:] = model.prior_pose_mean.detach().cpu().numpy()
        translation = np.tile([0., 0., self.initial_depth], (n, 1)).astype(np.float32)
        for i in range(n):
            choices = np.flatnonzero(seed_data['point_valid_mask'][i].any(-1))
            candidates = []
            for v in choices:
                valid = seed_data['point_valid_mask'][i, v]
                xy = data['keypoints'][i, v, 0] if valid[0] else np.median(data['keypoints'][i, v, valid], axis=0)
                ray = legacy.pixel_to_normalized_ray(xy, data['K'][v], data['D'][v], data['projection_kind'][v])
                camera_point = np.r_[ray*self.initial_depth, self.initial_depth]
                candidates.append(data['R'][v].T @ (camera_point-data['t'][v]))
            if candidates:
                translation[i] = np.median(candidates, axis=0)
        context_mask = np.zeros(n, bool)
        for i in range(n):
            context = self._context_seeds[side].get(int(data['timestamps_ns'][i]))
            if context is not None:
                theta[i], translation[i] = context
                context_mask[i] = True
        seed_data['fixed_seed_context_mask'] = context_mask
        if len(self.cameras) > 1:
            from .pose_initialization import initialize_from_multiview
            theta, translation, seed_report = initialize_from_multiview(seed_data, model, theta, translation)
        if len(self.cameras) == 1:
            from .monocular_ray_initialization import initialize_from_monocular_rays
            theta, translation, seed_report = initialize_from_monocular_rays(
                {**seed_data, 'fixed_seed_context_mask': context_mask}, model, theta, translation,
                min_depth_m=self.config.min_wrist_depth_m)
        seed_report.update(side=side, first_timestamp_ns=int(data['timestamps_ns'][0]), frames=n)
        self.initialization_reports.append(seed_report)
        if len(self.cameras) > 1 and 'depth_reliability' in seed_report:
            data['depth_reliability'] = np.asarray(seed_report['depth_reliability'], np.float32)
            reference_view = int(seed_report.get('depth_reference_view', 0))
            data['depth_axis'] = data['R'][reference_view, 2].copy()
        data['initial_theta'], data['initial_translation_m'] = theta, translation
        # Already committed poses supply fixed temporal context in every fit,
        # independently of whether an optional articulated seed is enabled.
        data['fixed_seed_context_mask'] = context_mask
        if self.options.get('pose_seed_candidates', False):
            data['pose_seed_candidates'] = True
            data['camera_ids'] = list(self.cameras)
            for name, default in (('pose_seed_trigger_rotation_deg', 60.),
                                  ('pose_seed_minimum_views', 2),
                                  ('pose_seed_identity_threshold', .8)):
                data[name] = self.options.get(name, default)
            identity_uncertain = np.zeros(n, bool)
            handedness_scores = np.full((n, len(self.cameras)), np.nan)
            for i, packet in enumerate(packets):
                for j, camera in enumerate(self.cameras):
                    frame = packet['frames'].get(camera)
                    hand = frame.get('hands', {}).get(side) if frame else None
                    if hand is not None:
                        identity_uncertain[i] |= bool(hand.get('identity_uncertain', False))
                        score = hand.get('handedness_score')
                        if score is not None:
                            handedness_scores[i, j] = float(score)
            data['hand_identity_uncertain'] = identity_uncertain
            # SDK side classification confidence is distinct from point scores.
            data['sdk_handedness_scores'] = handedness_scores
        if self.options.get('articulated_initialization', False):
            # Execute the costly finger IK inside each independent hand worker.
            # Accepted left context remains fixed when its candidate returns.
            data['articulated_seed_options'] = {
                'iterations': int(self.options.get('seed_iterations', 100)),
                'mode': self.options.get('seed_mode', 'triangulated'),
                'pixel_loss': self.options.get('seed_pixel_loss', 'l2')}
        return data

    def _fit_window(self, packets, side):
        data = self._prepare_window(packets, side)
        return data, _fit_prepared_window(data, self.models[side], self.config)

    def run(self, syncpacket_iter):
        from .exporting import ChunkedResultWriter, complete_pose_chunks, _safe, _write_pipeline_status
        writer = ChunkedResultWriter(self.output_dir/'raw', self.cameras, self.sides)
        from tqdm import tqdm
        references = {m.get('calibration', {}).get('reference_camera')
                      for m in self.manifests.values()}
        references.discard(None)
        if len(references) > 1:
            raise ValueError('Selected cameras declare different physical reference frames')
        reference = next(iter(references), self.cameras[0])
        if reference not in self.manifests:
            raise ValueError('The selected physical reference camera must be an input view')
        total_frames = self.manifests[reference].get('frame_count')
        status_started = time.monotonic()
        _write_pipeline_status(self.output_dir.parent, stage='optimize', completed=0,
            total=total_frames, label='MANO fitting', duration_s=0.)
        bar = tqdm(total=total_frames, desc='MANO fitting', unit='frame',
            disable=not bool(self.options.get('progress', True)))
        buffer, left = [], 0
        previous_ns = None
        seen_frame_ids = {cam: -1 for cam in self.cameras}
        pool = (ProcessPoolExecutor(max_workers=self.hand_workers,
            initializer=_initialize_fit_process, initargs=(self.config.threads,))
            if self.hand_workers > 1 else None)
        LOGGER.info('MANO fitting: %d independent hand process(es), %d tensor threads per process',
            self.hand_workers, self.config.threads)
        def emit(stop):
            nonlocal buffer, left
            started = time.perf_counter()
            if pool is None:
                per_hand = [self._fit_window(buffer, side) for side in self.sides]
            else:
                prepared = [self._prepare_window(buffer, side) for side in self.sides]
                futures = []
                legacy, _, _, _ = _legacy()
                for side, data in zip(self.sides, prepared):
                    observed = (legacy.multiview_masks(data, self.config)[1]
                        if len(buffer) >= 2 else np.zeros(len(buffer), bool))
                    if observed.sum() >= 2:
                        asset = self.hand_assets[side]
                        futures.append(pool.submit(_fit_window_process, data, side,
                            asset['calibration_path'], asset['mano_model_path'], asdict(self.config)))
                    else:
                        futures.append(None)
                per_hand = [(data, future.result() if future is not None else
                    _fit_prepared_window(data, self.models[side], self.config))
                    for side, data, future in zip(self.sides, prepared, futures)]
            first = per_hand[0][0]
            for side, (data, result) in zip(self.sides, per_hand):
                if 'pose_seed_selection_report' in result:
                    self.seed_selection_reports.append({**result['pose_seed_selection_report'],
                        'side': side, 'first_timestamp_ns': int(data['timestamps_ns'][0])})
                if 'articulated_initialization_report' in result:
                    report = result['articulated_initialization_report']
                    for seed in reversed(self.initialization_reports):
                        if seed['side'] == side and seed['first_timestamp_ns'] == int(data['timestamps_ns'][0]):
                            seed['articulated'] = report
                            break
            selected = slice(left, stop)
            arrays = {'timestamps_ns': first['timestamps_ns'][selected],
                'frame_indices': first['frame_indices'][selected],
                'camera_timestamps_ns': first['camera_timestamps_ns'][selected],
                'reference_frame_indices': np.asarray([p['reference_frame_index'] for p in buffer], np.int64)[selected],
                'theta': np.stack([r['theta'][selected] for _, r in per_hand], axis=1),
                'translation_m': np.stack([r['translation_m'][selected] for _, r in per_hand], axis=1),
                'joints_reference_m': np.stack([r['joints_reference_m'][selected] for _, r in per_hand], axis=1),
                'frame_status': np.stack([r['frame_status'][selected] for _, r in per_hand], axis=1),
                'observed_hand_mask': np.stack([r['observed_frame_mask'][selected] for _, r in per_hand], axis=1),
                'keypoints_2d': np.stack([d['keypoints'][selected] for d, _ in per_hand], axis=2),
                'point_valid_mask': np.stack([d['point_valid_mask'][selected] for d, _ in per_hand], axis=2),
                'sdk_scores': np.stack([d['native_sdk_scores'][selected] for d, _ in per_hand], axis=2)}
            arrays['optimizer_inlier_mask'] = np.stack([
                r.get('input_joint_mask', d['point_valid_mask'] & False)[selected]
                for d, r in per_hand], axis=2)
            arrays['optimizer_excluded_mask'] = arrays['point_valid_mask'] & ~arrays['optimizer_inlier_mask']
            arrays['observation_weight'] = np.stack([
                d.get('observation_weight', d['point_valid_mask'].astype(np.float32))[selected]
                for d, _ in per_hand], axis=2)
            arrays['camera_quality'] = np.stack([
                d.get('camera_quality', np.zeros(d['frame_indices'].shape, np.uint8))[selected]
                for d, _ in per_hand], axis=2)
            writer.write(arrays)
            bar.update(stop-left)
            _write_pipeline_status(self.output_dir.parent, stage='optimize', completed=writer.count,
                total=total_frames, label='MANO fitting', duration_s=time.monotonic()-status_started,
                details={'hand_sides': list(self.sides), 'committed_window_frames': stop-left})
            # Only retain already committed numerical parameters in the small
            # left context. They never become new pixel observations.
            for side, (observations, result) in zip(self.sides, per_hand):
                self._context_seeds[side] = {
                    int(observations['timestamps_ns'][i]):
                        (result['theta'][i].copy(), result['translation_m'][i].copy())
                    for i in range(max(left, stop-self.context), stop)
                    if np.isfinite(result['theta'][i]).all() and np.isfinite(result['translation_m'][i]).all()}
            LOGGER.info('Fitted %d hand(s), committed %d packets, total %d; window %.2fs',
                len(self.sides), stop-left, writer.count, time.perf_counter()-started)
        try:
            for packet in syncpacket_iter:
                stamp = int(packet['timestamp_ns'])
                if previous_ns is not None and stamp <= previous_ns:
                    raise ValueError('Synchronized packet timestamps must strictly increase')
                previous_ns = stamp
                for cam, frame in packet['frames'].items():
                    if cam in seen_frame_ids and frame is not None:
                        index = int(frame['frame_index'])
                        if index <= seen_frame_ids[cam]:
                            raise ValueError(f'{cam}: a recorded camera frame was reused or reversed')
                        seen_frame_ids[cam] = index
                buffer.append(packet)
                self.maximum_buffered_packets = max(self.maximum_buffered_packets, len(buffer))
                if len(buffer) == self.window+self.context:
                    emit(self.window)
                    buffer = buffer[self.window-self.context:]
                    left = self.context
            if len(buffer) > left:
                emit(len(buffer))
        finally:
            if pool is not None:
                pool.shutdown(wait=True, cancel_futures=True)
            bar.close()
            close = getattr(syncpacket_iter, 'close', None)
            if close is not None:
                close()
        raw = writer.finish()
        manifest = complete_pose_chunks(raw, self.output_dir, self.models, self.geometry,
            smoothing=bool(self.options.get('smoothing', True)),
            smoothing_window=int(self.options.get('smoothing_window', 11)),
            recovery_iterations=int(self.options.get('recovery_iterations', 60)),
            chunk_frames=self.window, context_frames=self.context)
        manifest.update(maximum_buffered_packets=self.maximum_buffered_packets,
            hand_assets=self.hand_assets, hand_workers=self.hand_workers,
            observation_images_held_in_memory=False, camera_ids=list(self.cameras),
            hand_sides=list(self.sides), camera_manifests=self.manifests,
            reference_camera=reference,
            optimization_config=asdict(self.config),
            initialization='Robust calibrated same-frame wrist triangulation and window palm-orientation consensus; native finger prior; accepted previous-window context restored; neutral-ray fallback when geometry is unsupported.',
            initialization_reports=self.initialization_reports,
            observation_quality_reports=self.observation_quality_reports,
            pose_seed_selection_reports=self.seed_selection_reports,
            coordinate_frame=reference,
            scores_semantics='SDK scores retained; binary finite point availability is only an optimizer adapter.',
            limitations=['Monocular metric depth and occluded pose are prior-dependent.',
                'SDK handedness association is model output, not verified person identity.',
                'Interior3D interpolation is a model estimate, never a new2D observation.'])
        self.output_dir.mkdir(parents=True, exist_ok=True)
        manifest = _safe(manifest)
        (self.output_dir/'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding='utf-8')
        return manifest
