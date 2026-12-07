"""Configuration-driven orchestration; image buffers stay inside camera workers."""
from __future__ import annotations

import argparse
import copy
from concurrent.futures import ThreadPoolExecutor, as_completed, wait, FIRST_COMPLETED
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
from threading import Lock
import time

from .config import load_config
from .data_loader import discover_sources
from .logging_utils import configure_logging
from .synchronization import iter_synchronized
from .run_layout import (resolve_work_cache, bind_recording, publish_pose_records,
    archive_legacy_annotation_videos)

ROOT = Path(__file__).resolve().parents[2]
LOG = logging.getLogger(__name__)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def input_signature(source):
    stat = Path(source.video_path).stat()
    return {'source_video': str(Path(source.video_path).resolve()),
        'video_bytes': stat.st_size, 'video_mtime_ns': stat.st_mtime_ns,
        'timestamps_sha256': file_sha(source.timestamps_path) if source.timestamps_path else None,
        'original_calibration': source.calibration}


def extraction_settings(config):
    settings = config.to_dict() if hasattr(config, 'to_dict') else dict(config)
    selected = {k: settings[k] for k in ('subject_id', 'hands', 'undistort', 'mediapipe', 'tracking', 'rectification', 'enhancement')}
    # Historical manifests describe detection on remapped images. They must
    # never silently become raw-image detections when the default changes.
    selected['mediapipe'] = dict(selected['mediapipe'])
    selected['mediapipe'].setdefault('input_image_space', 'rectified')
    from .config import TrackingConfig
    tracking = {**asdict(TrackingConfig()), **selected['tracking']}
    if tracking['identity_mode'] == 'sdk':
        # Motion-association knobs have no effect on SDK-only observation slots.
        tracking = {key: tracking[key] for key in ('enabled', 'identity_mode', 'min_handedness_confidence')}
    selected['tracking'] = tracking
    return selected


def frontend_source_hashes():
    return {name: file_sha(Path(__file__).with_name(name)) for name in
        ('config.py', 'data_loader.py', 'rectification.py', 'point_rectification.py',
         'extraction.py', 'tracking.py', 'hand_identity.py')}


def optimizer_source_hashes():
    """Numerical producer identity, including initialization and3D completion."""
    folder = Path(__file__).resolve().parent
    names = ('optimization.py', 'fast_mano.py', 'pose_initialization.py', 'monocular_ray_initialization.py', 'triangulation_uncertainty.py', 'pose_candidate_quality.py',
        'articulated_seed.py', 'observation_quality.py', 'exporting.py',
        'legacy/pose_model.py', 'legacy/optimize_multiview.py',
        'legacy/optimizer_observations.py', 'legacy/temporal_regularization.py',
        'legacy/final_pose_filter.py', 'legacy/pose_interpolation.py', 'legacy/savgol_filter.py')
    return {name: file_sha(folder/name) for name in names}


def optimizer_checkpoint(settings, calibrations, manifests):
    return {'schema': 'ego-hand-optimizer-checkpoint/v2',
        'settings': {key: value for key, value in settings.items() if key != 'progress'},
        'hand_calibrations': {side: file_sha(path) for side, path in calibrations.items()},
        'observations': {manifest['camera_id']: manifest['frames_sha256'] for manifest in manifests},
        'optimizer_source_hashes': optimizer_source_hashes()}


def validate_optimizer_checkpoint(path, expected):
    path = Path(path)
    if not path.exists() or json.loads(path.read_text(encoding='utf-8')) != expected:
        raise ValueError('Completed3D checkpoint implementation, settings, hand calibration or observations changed; add --restart-fit to preserve it and refit from validated2D')


def apply_local_rotation_postprocessing(result_cache, config):
    """Filter only an explicitly configured result, preserving its base poses."""
    sigma = config.optimizer.local_rotation_smoothing_sigma_frames
    if sigma <= 0:
        return json.loads((result_cache/'manifest.json').read_text(encoding='utf-8'))
    from .local_rotation_filter import filter_pose_chunks
    from .optimization import make_hand_model
    from .exporting import _safe
    base_path = result_cache/'before_local_rotation_filter.json'
    manifest_path = result_cache/'manifest.json'
    current = json.loads(manifest_path.read_text(encoding='utf-8'))
    if not base_path.exists():
        write_json(base_path, current)
    baseline = json.loads(base_path.read_text(encoding='utf-8'))
    folder = result_cache/f'local_rotations_w{config.optimizer.local_rotation_smoothing_window}_s{sigma:g}'
    completed = folder/'manifest.json'
    fingerprint = {'source_manifest_sha256': file_sha(base_path),
        'source_chunks_sha256': {row['path']: file_sha(row['path']) for row in baseline['chunks']},
        'window_length': config.optimizer.local_rotation_smoothing_window, 'sigma_frames': sigma,
        'implementation_sha256': file_sha(Path(__file__).with_name('local_rotation_filter.py'))}
    proof_path = folder/'filter_input.json'
    if completed.exists():
        if not proof_path.exists() or json.loads(proof_path.read_text(encoding='utf-8')) != fingerprint:
            raise ValueError('Completed local rotation filter changed; preserve it and select another run tag')
        result = json.loads(completed.read_text(encoding='utf-8'))
    else:
        models = {side: make_hand_model(side, asset['calibration_path'], asset['mano_model_path'])
            for side, asset in baseline['hand_assets'].items()}
        for side, asset in baseline['hand_assets'].items():
            if file_sha(asset['calibration_path']) != asset['calibration_sha256'] or file_sha(asset['mano_model_path']) != asset['mano_model_sha256']:
                raise ValueError(f'{side}: assets changed since base fitting')
        result = filter_pose_chunks(baseline, folder, models,
            window_length=config.optimizer.local_rotation_smoothing_window, sigma_frames=sigma)
        write_json(proof_path, fingerprint)
        write_json(completed, _safe(result))
    write_json(manifest_path, result)
    LOG.info('Completed local SO(3) filtering with unchanged root and wrist: %s', folder)
    return result


def validate_saved_observations(manifests, sources, config, *, explicit_frozen_reuse=False):
    by_camera = {m['camera_id']: m for m in manifests}
    if set(by_camera) != {s.camera_id for s in sources}:
        raise ValueError('Saved observation cameras differ from the selected input')
    model_sha = file_sha(config.mediapipe.model_path)
    for source in sources:
        manifest = by_camera[source.camera_id]
        if not manifest.get('complete') or manifest.get('input_signature') != input_signature(source):
            raise ValueError(f'{source.camera_id}: saved observations belong to changed/different video, timestamps or calibration')
        if extraction_settings(manifest['config']) != extraction_settings(config):
            raise ValueError(f'{source.camera_id}: extraction settings changed; extract into a new output directory')
        if config.undistort and config.rectification.enabled and source.calibration and source.calibration.get('resolution'):
            import numpy as np
            from .rectification import prepare_rectification
            expected = prepare_rectification(source.calibration, config.rectification, source.camera_id)
            saved = manifest.get('calibration', {})
            # Explicit frozen reuse may bypass producer-code hashes, but never
            # a different image coordinate system or obsolete implicit pitch.
            for key in ('K', 'D', 'T_camera_reference', 'T_camera_stereo_left'):
                actual = np.asarray(saved.get(key, []), float)
                wanted = np.asarray(expected.calibration[key], float)
                if actual.shape != wanted.shape or not np.isfinite(actual).all() or not np.allclose(actual, wanted, atol=1e-9, rtol=0):
                    raise ValueError(f'{source.camera_id}: saved pixel geometry ({key}) differs from pure undistortion; re-extract2D')
            saved_q = np.asarray(manifest.get('rectification', {}).get('R_rectification', []), float)
            if saved_q.shape != (3, 3) or not np.allclose(saved_q, np.eye(3), atol=1e-12, rtol=0):
                raise ValueError(f'{source.camera_id}: saved observations contain virtual camera rotation; re-extract2D')
        if manifest['provenance']['model_sha256'] != model_sha:
            raise ValueError(f'{source.camera_id}: MediaPipe model bytes changed')
        previous_hashes = manifest.get('frontend_source_hashes', {})
        current_hashes = frontend_source_hashes()
        if not explicit_frozen_reuse and any(previous_hashes.get(name) != value for name, value in current_hashes.items() if name != 'config.py'):
            raise ValueError(f'{source.camera_id}: extraction implementation changed; extract into a new output directory')
        if previous_hashes.get('config.py') != current_hashes['config.py']:
            # Config-schema additions (batch/optimizer workers, for example)
            # do not change image pixels. All extraction-relevant settings and
            # all four operational source modules were checked above. Preserve
            # the original manifest instead of rewriting its claimed producer.
            LOG.info('%s: reusing2D after configuration-schema change; extraction settings unchanged; config.py previous=%s current=%s',
                source.camera_id, previous_hashes.get('config.py'), current_hashes['config.py'])
        if file_sha(manifest['frames_path']) != manifest['frames_sha256']:
            raise ValueError(f'{source.camera_id}: saved landmark stream changed')


def validate_frame_limit(manifests, max_frames):
    if any(m.get('max_frames') != max_frames for m in manifests):
        raise ValueError('Saved observations use a different native frame limit; do not reuse preview data as a full recording')


def archive_rejected_3d_outputs(output, work):
    """Archive stale deliveries so a 2D-only run cannot expose old 3D artifacts."""
    output, work = Path(output).resolve(), Path(work).resolve()
    candidates = [*output.glob('*_joint.mp4'), *output.glob('*_mano.mp4')]
    candidates += [output/name for name in ('位姿记录', 'poses', 'video') if (output/name).exists()]
    if not candidates:
        return []
    target = work/('rejected_previous_delivery_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f'))
    target.mkdir(parents=True)
    records = []
    for source in dict.fromkeys(candidates):
        source = source.resolve()
        if source.parent != output or source == output:
            raise ValueError('Rejected-output archive must stay inside the selected recording output')
        destination = target/source.name
        source.rename(destination)
        records.append({'original_path': str(source), 'preserved_path': str(destination)})
    return records


def parser():
    p = argparse.ArgumentParser(description='Streaming monocular or calibrated multi-view MediaPipe to MANO annotation.')
    p.add_argument('--config', type=Path, help='Optional JSON configuration; command-line values override it')
    p.add_argument('--input', dest='input_path', type=Path, help='Input video, recording directory, or parent directory containing recordings')
    p.add_argument('--mode', choices=['auto', 'mono', 'multiview'], help='Input mode; mono requires one camera, multiview requires at least two')
    p.add_argument('--cameras', '--camera-id', nargs='+', help='Safe camera IDs such as cam0/cam1 or m01/m02; one for a single video')
    p.add_argument('--reference-camera', help='Capture synchronization reference; defaults to m02 if selected, otherwise the first camera')
    p.add_argument('--display-camera', help='Camera shown in the three annotation videos; defaults to m02 if selected, otherwise the first camera; all selected cameras still contribute to fitting')
    p.add_argument('--output', type=Path)
    p.add_argument('--run-tag', help='Separate cache namespace for an experiment, such as accuracy_v1; preserves existing 2D and 3D baselines')
    p.add_argument('--observations', type=Path, help='Reuse saved camera_manifests.json observations after validating input, model, settings, and file fingerprints; skips detection')
    p.add_argument('--reuse-processed-videos', type=Path,
        help='Reuse a validated undistorted-video directory containing calibration.json for rendering; does not repeat detection or undistortion')
    p.add_argument('--subject', '--subject-id', dest='subject_id', help='Subject ID used to load hand calibration from calibration/subjects/ID/')
    p.add_argument('--hands', choices=['right', 'left', 'both'], help='Hands to annotate; defaults to right; both requires independent calibration for each hand')
    p.add_argument('--camera-calibration', type=Path, help='JSON camera intrinsics, distortion coefficients, and extrinsics; discovered in the recording directory by default')
    p.add_argument('--camera-mapping', type=Path)
    p.add_argument('--hand-calibration', action='append', metavar='SIDE=PATH', help='Hand calibration override, such as right=... or left=...; may be repeated')
    p.add_argument('--mano-model', action='append', metavar='SIDE=PATH')
    p.add_argument('--calibration-config', type=Path, help='Subject calibration JSON with explicit hand parameters or reviewed photo/ruler correspondences and units')
    p.add_argument('--overwrite-calibration', action='store_true', help='Allow replacement of existing hand calibration for this subject')
    p.add_argument('--model-path', type=Path, help='Path to the official MediaPipe Hand Landmarker .task file')
    p.add_argument('--detector-image-space', choices=['raw', 'rectified'],
        help='MediaPipe input image space; raw detects in original frames and then transforms 2D coordinates; rectified supports comparison with the earlier approach')
    p.add_argument('--detection-threshold', type=float)
    p.add_argument('--presence-threshold', type=float)
    p.add_argument('--tracker-threshold', type=float, help='MediaPipe VIDEO tracking threshold; not a per-landmark confidence score')
    p.add_argument('--handedness-threshold', type=float, help='Acceptance threshold for SDK left/right classification')
    p.add_argument('--hand-identity', choices=['trajectory', 'sdk'], help='Associate hands using trajectory continuity or per-frame SDK handedness labels')
    p.add_argument('--workers', type=int, help='Number of independent camera extraction processes running concurrently')
    p.add_argument('--batch-workers', type=int, help='Number of recordings processed concurrently')
    p.add_argument('--optimizer-threads', type=int, help='CPU threads per hand optimization process')
    p.add_argument('--hand-workers', type=int, choices=[1, 2], help='Number of hands optimized concurrently')
    p.add_argument('--resume', action='store_true', help='Reuse validated 2D observations or completed 3D results; partial fitting requires an explicit supported checkpoint')
    p.add_argument('--restart-fit', action='store_true', help='Archive existing 3D caches and refit from validated 2D observations')
    p.add_argument('--recording-child', action='store_true', help=argparse.SUPPRESS)
    p.add_argument('--mediapipe-python', type=Path, help='Python executable in the isolated environment containing the official MediaPipe SDK')
    p.add_argument('--enhance', action=argparse.BooleanOptionalAction, default=None)
    p.add_argument('--undistort', action=argparse.BooleanOptionalAction, default=None)
    p.add_argument('--smooth', action=argparse.BooleanOptionalAction, default=None)
    p.add_argument('--stage', choices=['all', 'extract', 'optimize', 'smooth', 'export', 'calibrate'], default='all')
    p.add_argument('--max-frames', type=int, help='Maximum native frames processed per camera for a quick validation run')
    p.add_argument('--dry-run', action='store_true', help='Validate configuration, inputs, and calibration, then print the execution plan')
    p.add_argument('--status', action='store_true', help='Monitor an existing run without inference or output changes; --no-progress prints a single snapshot')
    p.add_argument('--log-level', choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'], default='INFO')
    p.add_argument('--no-progress', action='store_true')
    return p


def side_paths(values):
    parsed = {}
    for value in values or []:
        side, sep, path = value.partition('=')
        if sep != '=' or side not in ('right', 'left') or not path:
            raise ValueError('Hand assets use SIDE=PATH with side right or left')
        parsed[side] = path
    return parsed


def resolve_project_path(value):
    if value is None:
        return None
    path = Path(value).expanduser()
    return str((path if path.is_absolute() else ROOT/path).resolve())


def configuration(args):
    overrides = {name: value for name, value in {
        'input_path': str(args.input_path) if args.input_path else None,
        'input_mode': args.mode,
        'output_dir': str(args.output) if args.output else None,
        'subject_id': args.subject_id,
        'run_tag': args.run_tag,
        'camera_ids': args.cameras, 'hands': args.hands,
        'display_camera_id': args.display_camera,
        'reference_camera_id': args.reference_camera,
        'calibration_path': str(args.camera_calibration) if args.camera_calibration else None,
        'camera_mapping_path': str(args.camera_mapping) if args.camera_mapping else None,
        'workers': args.workers, 'mediapipe_python': str(args.mediapipe_python) if args.mediapipe_python else None,
        'batch_workers': args.batch_workers,
        'undistort': args.undistort, 'smooth_3d': args.smooth}.items() if value is not None}
    mp = {k: v for k, v in {'model_path': str(args.model_path) if args.model_path else None,
        'input_image_space': args.detector_image_space,
        'min_hand_detection_confidence': args.detection_threshold,
        'min_hand_presence_confidence': args.presence_threshold,
        'min_tracking_confidence': args.tracker_threshold}.items() if v is not None}
    if mp:
        overrides['mediapipe'] = mp
    tracking = {name: value for name, value in {
        'min_handedness_confidence': args.handedness_threshold,
        'identity_mode': args.hand_identity}.items() if value is not None}
    if tracking:
        overrides['tracking'] = tracking
    if args.enhance is not None:
        overrides['enhancement'] = {'enabled': args.enhance}
    if args.hand_calibration:
        overrides['hand_calibrations'] = side_paths(args.hand_calibration)
    if args.mano_model:
        overrides['mano_model_paths'] = side_paths(args.mano_model)
    optimizer = {name: value for name, value in {
        'threads': args.optimizer_threads, 'hand_workers': args.hand_workers}.items() if value is not None}
    if optimizer:
        overrides['optimizer'] = optimizer
    if args.mode == 'mono' and args.cameras is None:
        # A standalone --mode mono invocation is useful without editing the
        # default multi-camera example. Explicit --cameras always takes priority.
        existing = json.loads(args.config.read_text(encoding='utf-8')) if args.config and args.config.is_file() else {}
        if len(existing.get('camera_ids', [])) != 1:
            overrides['camera_ids'] = ['cam0']
    config = load_config(args.config, overrides)
    if config.resolved_mode == 'mono' and config.hands == 'both' and args.hand_identity is None:
        config.tracking.identity_mode = 'trajectory'
    if config.input_path is None:
        raise ValueError('Provide --input VIDEO_OR_SESSION, or input_path in the configuration')
    for name in ('input_path', 'output_dir', 'calibration_path', 'camera_mapping_path', 'mediapipe_python'):
        setattr(config, name, resolve_project_path(getattr(config, name)))
    config.mediapipe.model_path = resolve_project_path(config.mediapipe.model_path)
    config.hand_calibrations = {side: resolve_project_path(path) for side, path in config.hand_calibrations.items()}
    config.mano_model_paths = {side: resolve_project_path(path) for side, path in config.mano_model_paths.items()}
    config.optimization.smoothing = config.smooth_3d
    config.rectification.enabled = config.undistort
    if args.max_frames is not None and args.max_frames < 1:
        raise ValueError('--max-frames must be positive')
    return config


def preflight(config, sources, *, require_3d):
    if not Path(config.mediapipe.model_path).is_file():
        raise FileNotFoundError(f'MediaPipe model not found: {config.mediapipe.model_path}')
    for source in sources:
        if source.calibration is None:
            raise ValueError(f'{source.camera_id}: calibrated K/D required; provide --camera-calibration')
    if len(sources) != len(config.camera_ids):
        raise ValueError('Every selected camera requires one input video')
    if config.resolved_mode == 'mono' and len(sources) != 1:
        raise ValueError('Monocular input requires exactly one source')
    if len(sources) > 1 and any(not source.timestamps_path for source in sources):
        raise ValueError('Multi-camera fitting requires capture timestamps for every camera; FPS fallback cannot establish synchronization')
    if len(sources) > 1:
        import numpy as np
        references = {s.calibration.get('reference_camera') for s in sources}
        if len(references) != 1 or None in references:
            raise ValueError('Multi-camera calibration must declare one common reference_camera')
        transforms = [np.asarray(s.calibration['T_camera_reference'], float) for s in sources]
        centres = [-t[:3, :3].T@t[:3, 3] for t in transforms]
        if not any(np.linalg.norm(c-centres[0]) > 1e-6 for c in centres[1:]):
            raise ValueError('Multi-camera extrinsics need a nonzero physical baseline in metres')
        if any(s.calibration.get('extrinsics_assumption') for s in sources):
            raise ValueError('Multi-camera input cannot use inferred single-camera extrinsics')
    for source in sources:
        if not source.calibration.get('resolution'):
            raise ValueError(f'{source.camera_id}: provide calibrated resolution [width,height]')
    if require_3d:
        from .calibration_registry import resolve_hand_calibrations
        from .optimization import validate_hand_assets
        config.hand_calibrations = resolve_hand_calibrations(config.subject_id,
            config.selected_hands, config.hand_calibrations, ROOT)
        # The optimizer also validates these against the selected MANO model;
        # fail before expensive image processing for missing side assets.
        for side in config.selected_hands:
            path = config.hand_calibrations.get(side)
            if path is None or not Path(path).is_file():
                raise ValueError(f'{side}: provide an independent --hand-calibration {side}=PATH')
            value = json.loads(Path(path).read_text(encoding='utf-8'))
            if value.get('side', side) != side:
                raise ValueError(f'{side}: the hand calibration declares another side')
            model = config.mano_model_paths.get(side)
            if model is not None and not Path(model).is_file():
                raise FileNotFoundError(f'{side}: MANO model not found: {model}')
            model = model or ROOT/f'models/mano/MANO_{side.upper()}.pkl'
            if not Path(model).is_file():
                raise FileNotFoundError(f'{side}: provide its own MANO_{side.upper()}.pkl via --mano-model {side}=PATH')
            config.mano_model_paths[side] = str(Path(model).resolve())
            validate_hand_assets(side, path, model)


def worker_python(config):
    if config.mediapipe_python:
        candidate = Path(config.mediapipe_python)
    else:
        executable = 'Scripts/python.exe' if os.name == 'nt' else 'bin/python'
        candidates = [ROOT/'environments/mediapipe/.venv'/executable,
                      ROOT/'.venv-mediapipe'/executable]
        candidate = next((path for path in candidates if path.is_file()), Path(sys.executable))
    if not candidate.is_file():
        raise FileNotFoundError(f'MediaPipe Python environment missing: {candidate}')
    return candidate


def extract_parallel(sources, config, work, *, max_frames=None, progress=True):
    """Parallel camera processes, each with its own sequential VIDEO tracker.

    The pool threads supervise subprocesses only. No decoded image, SDK object
    or GPU tensor travels through the pool or accumulates in the parent.
    """
    from tqdm import tqdm
    config_path = work/'effective_config.json'
    write_json(config_path, config.to_dict())
    python = worker_python(config)
    environment = os.environ.copy()
    environment['PYTHONPATH'] = str(ROOT/'src')+os.pathsep+environment.get('PYTHONPATH', '')
    environment['PYTHONUNBUFFERED'] = '1'
    environment['MPLCONFIGDIR'] = str(work/'matplotlib')
    (work/'matplotlib').mkdir(parents=True, exist_ok=True)
    output = work/'observations'
    output.mkdir(parents=True, exist_ok=True)

    def launch(index, source):
        source_path = work/'sources'/f'{source.camera_id}.json'
        write_json(source_path, source.to_dict())
        command = [str(python), '-m', 'ego_hand_pipeline.extraction', '--source-json', str(source_path),
            '--config', str(config_path), '--output', str(output), '--progress-position', str(index+1)]
        if max_frames is not None:
            command += ['--max-frames', str(max_frames)]
        command += ['--no-progress']  # Parent owns terminal bars; native SDK logs stay in files.
        status_path = output/source.camera_id/'progress.json'
        with (work/f'{source.camera_id}_worker.stdout.log').open('w', encoding='utf-8') as stdout, \
                (work/f'{source.camera_id}_worker.stderr.log').open('w', encoding='utf-8') as stderr, \
                tqdm(total=max_frames, desc=source.camera_id, unit='frame', position=index+1,
                     disable=not progress, leave=False, ascii=True) as bar:
            process = subprocess.Popen(command, env=environment, cwd=ROOT, stdout=stdout, stderr=stderr)
            try:
                while process.poll() is None:
                    try:
                        status = json.loads(status_path.read_text(encoding='utf-8'))
                        if status.get('total_frames') is not None:
                            bar.total = status['total_frames']
                        count = status['frames_processed']
                        if count > bar.n:
                            bar.update(count-bar.n)
                    except (OSError, json.JSONDecodeError):
                        pass
                    time.sleep(.1)
                code = process.wait()
            finally:
                if process.poll() is None:
                    process.terminate()
                    process.wait()
        if code:
            raise RuntimeError(f'{source.camera_id} extraction failed; see {work} and camera worker logs')
        path = output/source.camera_id/'manifest.json'
        manifest = json.loads(path.read_text(encoding='utf-8'))
        if not manifest.get('complete'):
            raise ValueError(f'{source.camera_id} did not complete extraction')
        manifest['input_signature'] = input_signature(source)
        manifest['frames_sha256'] = file_sha(manifest['frames_path'])
        manifest['frontend_source_hashes'] = frontend_source_hashes()
        LOG.info('%s: 2D extraction complete (%s frames)', source.camera_id, manifest['frame_count'])
        return manifest

    results = {}
    with ThreadPoolExecutor(max_workers=min(config.workers, len(sources))) as pool:
        futures = {pool.submit(launch, i, source): source.camera_id for i, source in enumerate(sources)}
        for future in tqdm(as_completed(futures), total=len(futures), desc='Cameras', disable=not progress):
            results[futures[future]] = future.result()
    return [results[source.camera_id] for source in sources]


def run_recording(args, config=None):
    from .run_status import write_pipeline_status
    config = config or configuration(args)
    sources = discover_sources(config.input_path, config.camera_ids, config.calibration_path, config.camera_mapping_path)
    selected = {s.camera_id for s in sources}
    if Path(config.input_path).is_dir() and selected != set(config.camera_ids):
        raise ValueError(f'Requested camera videos missing: {sorted(set(config.camera_ids)-selected)}')
    if Path(config.input_path).is_file() and len(config.camera_ids) != 1:
        raise ValueError('For a single video specify one camera using --camera-id m0N')
    output = Path(config.output_dir)
    if output == Path(config.input_path) or output in [Path(s.video_path).parent for s in sources]:
        raise ValueError('Output must be separate from source video directories')
    if args.dry_run:
        preflight(config, sources, require_3d=args.stage != 'extract')
        logging.basicConfig(level=logging.INFO, format='%(message)s')
        LOG.info('%s', json.dumps({'config': config.to_dict(), 'sources': [s.to_dict() for s in sources],
            'stage': args.stage, 'max_frames': args.max_frames}, ensure_ascii=False, indent=2))
        return 0
    ego = output.name
    work = resolve_work_cache(ROOT, config, ego, args.max_frames)
    work.mkdir(parents=True, exist_ok=True)
    recording = bind_recording(work, config.input_path, ego, config.subject_id)
    logfile = configure_logging(output, args.log_level, filename=ego+'.log')
    # Missing/poor2D still gets a useful preview when no licensed MANO assets
    # are installed. Validate those assets only after current2D passes the gate.
    preflight(config, sources, require_3d=False)
    LOG.info('Pipeline start: subject=%s cameras=%s display=%s hands=%s workers=%s',
        config.subject_id, sorted(selected), config.display_camera, config.hands, config.workers)
    LOG.info('CPU MediaPipe VIDEO: one stateful tracker per camera; no external pixel filling')
    if not (work/'run_config.json').exists():
        write_json(work/'run_config.json', config.to_dict())
    write_json(work/'last_invocation.json', {'config': config.to_dict(), 'stage': args.stage,
        'max_frames': args.max_frames})
    started = time.monotonic()
    write_pipeline_status(work, stage='starting', label='Starting',
        details={'recording_id': ego, 'pid': os.getpid()})
    manifest_path = work/'camera_manifests.json'
    reuse_audit = work/'frozen_observations_reuse.json'
    # An explicit previous invocation authorizes reuse inside this isolated
    # experiment, including a later export invocation without repeating flags.
    frozen_index = args.observations
    if not frozen_index and reuse_audit.exists() and args.stage != 'extract':
        previous_reuse = json.loads(reuse_audit.read_text(encoding='utf-8'))
        frozen_index = Path(previous_reuse['source_index'])
        if file_sha(frozen_index) != previous_reuse['source_index_sha256']:
            raise ValueError('Frozen observation source index changed since the explicit reuse request')
    if frozen_index:
        if args.stage == 'extract':
            raise ValueError('--observations reuses frozen2D; use --stage optimize/all/export')
        index_path = Path(resolve_project_path(frozen_index))
        manifests = json.loads(index_path.read_text(encoding='utf-8'))
        validate_saved_observations(manifests, sources, config, explicit_frozen_reuse=True)
        validate_frame_limit(manifests, args.max_frames)
        write_json(reuse_audit, {'source_index': str(index_path),
            'source_index_sha256': file_sha(index_path), 'sdk_inference_run': False,
            'source_implementation_preserved': True, 'original_observations_modified': False,
            'reason': 'Explicit --observations request; use immutable previous SDK outputs as an experimental baseline.'})
        if index_path.resolve() != manifest_path.resolve():
            write_json(manifest_path, manifests)
        LOG.info('Using explicitly frozen2D observations: %s', index_path)
    elif args.stage in ('all', 'extract'):
        write_pipeline_status(work, stage='extract', label='2D extraction',
            details={'recording_id': ego, 'cameras': sorted(selected)})
        if manifest_path.exists():
            if not args.resume:
                raise ValueError('Validated observations already exist; add --resume or use --stage optimize/export')
            manifests = json.loads(manifest_path.read_text(encoding='utf-8'))
            validate_saved_observations(manifests, sources, config)
            validate_frame_limit(manifests, args.max_frames)
            LOG.info('Resuming from completed, validated2D extraction: %s', manifest_path)
        else:
            manifests = extract_parallel(sources, config, work, max_frames=args.max_frames, progress=not args.no_progress)
            write_json(manifest_path, manifests)
    else:
        manifests = json.loads(manifest_path.read_text(encoding='utf-8'))
        validate_saved_observations(manifests, sources, config)
        validate_frame_limit(manifests, args.max_frames)
    manifests = [{**metadata, 'synchronization_reference_camera': config.reference_camera,
                  'input_mode': config.resolved_mode} for metadata in manifests]
    raw_manifests = manifests
    if config.tracking.multiview_identity:
        if config.hands != 'both' or len(manifests) < 2:
            raise ValueError('tracking.multiview_identity requires hands=both and at least two cameras')
        from .multiview_association import associate_observations
        manifests = associate_observations(manifests, config.tracking, work/'associated_observations')
        LOG.info('Using cross-view hand association: %s', work/'associated_observations/camera_manifests.json')
    if config.recovery.enabled:
        from .recovery_pipeline import recover_missing_observations
        write_pipeline_status(work, stage='recover', label='Missing-hand IMAGE recovery',
            details={'recording_id': ego, 'cameras': sorted(selected)})
        manifests = recover_missing_observations(raw_manifests, manifests, config,
            work/'detection_recovery', progress=not args.no_progress)
        LOG.info('Using missing-only recovered observations: %s',
            work/'detection_recovery/camera_manifests.json')
    from .quality_gate import evaluate_2d_quality
    quality_settings = {**asdict(config.quality_gate), 'reference_camera_id': config.reference_camera}
    quality = evaluate_2d_quality(manifests, quality_settings)
    write_json(work/'2d_quality.json', quality)
    if not quality['passed']:
        from .exporting import render_2d_only
        LOG.warning('2D quality is insufficient for reliable 3D annotation; skipping MANO fitting and 3D reprojection: %s',
                    json.dumps(quality['reasons'], ensure_ascii=False))
        LOG.warning('2D quality report: %s', work/'2d_quality.json')
        preserved = archive_rejected_3d_outputs(output, work)
        reuse = resolve_project_path(args.reuse_processed_videos)
        if reuse:
            for artifact in preserved:
                if Path(reuse).resolve() == Path(artifact['original_path']):
                    reuse = artifact['preserved_path']
        preview = render_2d_only(manifests, output_dir=output,
            display_camera_id=config.display_camera, annotation_prefix=ego,
            progress=not args.no_progress, reuse_processed_video_dir=reuse, log_dir=work/'logs')
        write_json(work/'run_summary.json', {'complete': True, 'annotation_complete': False,
            'status': 'rejected_2d_quality', 'stage': '2d_only', 'subject_id': config.subject_id,
            'recording_id': ego, 'input_mode': config.resolved_mode,
            'cameras': sorted(selected), 'display_camera_id': config.display_camera,
            'hands': config.hands, 'elapsed_s': time.monotonic()-started,
            'config': str(work/'run_config.json'), 'log_file': str(logfile),
            'observations': str(manifest_path), 'quality_gate': quality,
            'quality_report': str(work/'2d_quality.json'), 'preserved_previous_outputs': preserved,
            'result': preview})
        write_pipeline_status(work, stage='2d_only', label='Rejected2D quality;2D preview only',
            status='complete', duration_s=time.monotonic()-started,
            details={'recording_id': ego, 'annotation_complete': False,
                     'quality_report': str(work/'2d_quality.json')})
        return 0
    if args.stage != 'extract':
        preflight(config, sources, require_3d=True)
    result = None
    result_cache = work/'result'
    if args.stage in ('all', 'optimize'):
        write_pipeline_status(work, stage='optimize', label='3D optimization',
            details={'recording_id': ego})
        from .optimization import WindowOptimizer
        settings = asdict(config.optimization)
        settings['reference_camera_id'] = config.reference_camera
        settings['input_mode'] = config.resolved_mode
        settings['mano_model_paths'] = config.mano_model_paths
        settings['progress'] = not args.no_progress
        selected_calibrations = {side: config.hand_calibrations[side] for side in config.selected_hands}
        checkpoint = optimizer_checkpoint(settings, selected_calibrations, manifests)
        completed = result_cache/'manifest.json'
        if result_cache.exists() and any(result_cache.iterdir()) and (
                args.restart_fit or (args.resume and not completed.exists())):
            resolved, safe_work = result_cache.resolve(), work.resolve()
            cache_root = (ROOT/'.cache/runs').resolve()
            if not safe_work.is_relative_to(cache_root) or resolved.parent != safe_work:
                raise ValueError('Refusing to move a3D result outside the project run cache')
            archived = work/('abandoned_result_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f'))
            result_cache.rename(archived)
            LOG.warning('Preserved previous3D cache at%s; restarting fitting from validated2D observations', archived)
        if completed.exists() and args.resume:
            result = json.loads(completed.read_text(encoding='utf-8'))
            checkpoint_path = work/'optimizer_checkpoint.json'
            validate_optimizer_checkpoint(checkpoint_path, checkpoint)
            LOG.info('Resuming completed3D results: %s', completed)
        else:
            if result_cache.exists() and any(result_cache.iterdir()):
                raise ValueError('An incomplete3D result exists without a supported checkpoint; preserve it for review or restart in a clean cache. No partial pose data will be guessed or silently reused.')
            optimizer = WindowOptimizer(manifests, selected_calibrations, settings, result_cache)
            result = optimizer.run(iter_synchronized(manifests, reference_camera=config.reference_camera))
            write_json(work/'optimizer_config.json', settings)
            write_json(work/'optimizer_checkpoint.json', checkpoint)
    if args.stage in ('all', 'optimize', 'smooth') and config.optimizer.local_rotation_smoothing_sigma_frames > 0:
        if args.stage == 'smooth':
            settings = asdict(config.optimization)
            settings.update(reference_camera_id=config.reference_camera, input_mode=config.resolved_mode)
            settings.update(mano_model_paths=config.mano_model_paths, progress=not args.no_progress)
            previous_settings = json.loads((work/'optimizer_config.json').read_text(encoding='utf-8'))
            filter_keys = {'local_rotation_smoothing_window', 'local_rotation_smoothing_sigma_frames', 'progress'}
            if ({k: v for k, v in settings.items() if k not in filter_keys}
                    != {k: v for k, v in previous_settings.items() if k not in filter_keys}):
                raise ValueError('--stage smooth can only change the local rotation filter settings')
            selected_calibrations = {side: config.hand_calibrations[side] for side in config.selected_hands}
            previous_checkpoint = optimizer_checkpoint(previous_settings, selected_calibrations, manifests)
            validate_optimizer_checkpoint(work/'optimizer_checkpoint.json', previous_checkpoint)
        result = apply_local_rotation_postprocessing(result_cache, config)
        if args.stage == 'smooth':
            write_json(work/'optimizer_config.json', settings)
            write_json(work/'optimizer_checkpoint.json', optimizer_checkpoint(settings, selected_calibrations, manifests))
    if args.stage in ('all', 'export'):
        write_pipeline_status(work, stage='export', label='Video export',
            details={'recording_id': ego})
        from .exporting import render_overlays
        result = render_overlays(result_cache, manifests, output_dir=output,
            log_dir=work/'logs', progress=not args.no_progress,
            reuse_processed_video_dir=resolve_project_path(args.reuse_processed_videos),
            display_camera_id=config.display_camera, annotation_prefix=ego)
        archived = archive_legacy_annotation_videos(output, work, result['videos'])
        if archived:
            result['archived_legacy_videos'] = archived
            LOG.info('Archived %d previous per-camera annotation videos in the run cache', len(archived))
        records = publish_pose_records(result_cache, output, recording=recording, sources=sources,
            video_export=result)
        result = {'videos': result, 'pose_records': records}
    write_json(work/'run_summary.json', {'complete': True, 'stage': args.stage,
        'annotation_complete': args.stage in ('all', 'export'),
        'quality_report': str(work/'2d_quality.json'),
        'subject_id': config.subject_id, 'recording_id': ego,
        'cameras': sorted(selected), 'display_camera_id': config.display_camera,
        'hands': config.hands, 'elapsed_s': time.monotonic()-started,
        'input_mode': config.resolved_mode, 'synchronization_reference_camera': config.reference_camera,
        'config': str(work/'run_config.json'), 'log_file': str(logfile),
        'observations': str(manifest_path), 'result': result})
    LOG.info('Pipeline complete in %.1fs: %s', time.monotonic()-started, output)
    write_pipeline_status(work, stage='done', label='Complete',
        status='complete', duration_s=time.monotonic()-started, details={'recording_id': ego})
    return 0


def recording_inputs(path, camera_ids):
    """Accept one recording/video or a parent folder of native recordings."""
    path = Path(path).resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    if path.is_file():
        return [path]
    def is_recording(folder):
        return any((folder/'camera'/cam/f'{cam}.mp4').is_file()
            or (folder/cam/f'{cam}.mp4').is_file()
            or (folder/f'{cam}.mp4').is_file() for cam in camera_ids)
    if is_recording(path):
        return [path]
    recordings = sorted((p for p in path.iterdir() if p.is_dir() and is_recording(p)), key=lambda p: p.name.casefold())
    if not recordings:
        raise ValueError(f'No selected camera recordings found under {path}')
    return recordings


def run_parallel_recordings(args, config, plans, batch_cache, summary):
    """Threads supervise independent recording processes; no shared MANO state."""
    from tqdm import tqdm
    from .run_status import collect_recording_status, write_pipeline_status
    states, state_lock = {}, Lock()
    for job in plans:
        states[Path(job.output_dir).name] = 'queued'

    def job_work(job):
        return resolve_work_cache(ROOT, job, Path(job.output_dir).name, args.max_frames)

    def launch(job):
        ego = Path(job.output_dir).name
        work = job_work(job)
        with state_lock:
            states[ego] = 'in_progress'
        work.mkdir(parents=True, exist_ok=True)
        logs = work/'logs'; logs.mkdir(exist_ok=True)
        child = copy.deepcopy(job)
        child.batch_workers = 1
        # A child discovers its egoNN from the same sorted sibling recordings.
        # Its public output is therefore the parent root, never egoNN/egoNN.
        child.output_dir = config.output_dir
        config_path = work/'recording_process_config.json'
        write_json(config_path, child.to_dict())
        command = [sys.executable, str(ROOT/'run_pipeline.py'), '--config', str(config_path),
            '--stage', args.stage, '--log-level', args.log_level, '--no-progress', '--recording-child']
        if args.resume:
            command.append('--resume')
        if args.restart_fit:
            command.append('--restart-fit')
        if args.max_frames is not None:
            command += ['--max-frames', str(args.max_frames)]
        if args.observations:
            command += ['--observations', str(Path(args.observations).resolve())]
        if args.reuse_processed_videos:
            command += ['--reuse-processed-videos', str(Path(resolve_project_path(args.reuse_processed_videos)))]
        started = time.monotonic()
        with (logs/'recording.stdout.log').open('w', encoding='utf-8') as stdout, \
                (logs/'recording.stderr.log').open('w', encoding='utf-8') as stderr:
            process = subprocess.Popen(command, cwd=ROOT, stdout=stdout, stderr=stderr)
            write_pipeline_status(work, stage='starting', label='Starting',
                details={'recording_id': ego, 'pid': getattr(process, 'pid', None)})
            try:
                code = process.wait()
            finally:
                if process.poll() is None:
                    process.terminate()
                    process.wait()
        write_pipeline_status(work, stage='done' if code == 0 else 'failed',
            label='Complete' if code == 0 else 'Failed', status='complete' if code == 0 else 'failed',
            duration_s=time.monotonic()-started, details={'recording_id': ego, 'returncode': code})
        return {'input': job.input_path, 'output': job.output_dir, 'recording_id': ego,
            'complete': code == 0, 'returncode': code, 'elapsed_s': time.monotonic()-started,
            'summary': str(work/'run_summary.json'), 'worker_logs': str(logs)}
    failures = []
    recording_bars = {}
    with ThreadPoolExecutor(max_workers=min(config.batch_workers, len(plans))) as pool, \
            tqdm(total=len(plans), desc='Recordings', unit='recording',
                 disable=args.no_progress, position=0) as batch_bar:
        futures = {pool.submit(launch, job): job for job in plans}
        pending = set(futures)
        try:
            while pending:
                done, pending = wait(pending, timeout=.5, return_when=FIRST_COMPLETED)
                for future in done:
                    job = futures[future]
                    try:
                        row = future.result()
                    except Exception as exc:
                        row = {'input': job.input_path, 'output': job.output_dir,
                            'recording_id': Path(job.output_dir).name, 'complete': False, 'error': str(exc)}
                    with state_lock:
                        states[row['recording_id']] = 'complete' if row['complete'] else 'failed'
                    summary['recordings'].append(row)
                    if not row['complete']:
                        failures.append(row)
                        LOG.error('Recording failed: %s (%s)', row['recording_id'], row.get('error', row.get('returncode')))
                    summary['recordings'].sort(key=lambda row: row['recording_id'])
                    write_json(batch_cache/'batch_summary.json', summary)
                    batch_bar.update(1)
                if args.no_progress:
                    continue
                with state_lock:
                    live = dict(states)
                postfix = []
                for index, job in enumerate(plans):
                    ego = Path(job.output_dir).name
                    state = live[ego]
                    if state == 'queued':
                        postfix.append(f'{ego} queued')
                        continue
                    if ego not in recording_bars:
                        recording_bars[ego] = tqdm(total=100, desc=ego, unit='%', position=index+1,
                            leave=False, ascii=True, bar_format='{desc}: {percentage:3.0f}%|{bar}| {postfix}')
                    bar = recording_bars[ego]
                    if state in ('complete', 'failed'):
                        bar.n = 100 if state == 'complete' else bar.n
                        bar.set_description_str(f'{ego} {state}', refresh=False)
                        bar.set_postfix_str(state, refresh=True)
                        postfix.append(f'{ego} {state}')
                        continue
                    status = collect_recording_status(job_work(job), Path(job.output_dir))
                    completed, total = status.get('completed', 0), status.get('total')
                    percentage = min(100., 100*completed/total) if total else 0.
                    stage = status.get('label') or status.get('stage') or 'starting'
                    bar.n = percentage
                    bar.set_description_str(f'{ego} {stage}', refresh=False)
                    detail = f'{completed}/{total}' if total else 'starting'
                    fps, eta = status.get('fps'), status.get('eta_seconds')
                    if fps is not None:
                        detail += f' {fps:.1f}fps'
                    if eta is not None:
                        detail += f' ETA {max(0., eta):.0f}s'
                    bar.set_postfix_str(detail, refresh=True)
                    postfix.append(f'{ego} {stage} {percentage:.0f}%')
                batch_bar.set_postfix_str(' | '.join(postfix), refresh=True)
        finally:
            for bar in recording_bars.values():
                bar.close()
    summary['complete'] = not failures
    write_json(batch_cache/'batch_summary.json', summary)
    if failures:
        raise RuntimeError(f'{len(failures)} recording(s) failed; completed recordings are preserved. See {batch_cache}/batch_summary.json')
    return 0


def run(args):
    config = configuration(args)
    if args.status:
        from .run_status import monitor_runs
        return monitor_runs(ROOT, config, once=args.no_progress, max_frames=args.max_frames)
    if args.stage == 'calibrate':
        from .calibration import calibrate_subject
        geometry = args.calibration_config
        if geometry is None:
            candidate = ROOT/'configs/calibration'/f'{config.subject_id}.json'
            geometry = candidate if candidate.is_file() else None
        if geometry is None:
            raise ValueError('Photo calibration needs --calibration-config with reviewed metric ruler correspondences')
        geometry = Path(resolve_project_path(geometry))
        if args.dry_run:
            logging.basicConfig(level=logging.INFO, format='%(message)s')
            if not Path(config.input_path).is_dir() or not geometry.is_file():
                raise FileNotFoundError('Calibration photo folder or metric configuration does not exist')
            LOG.info('Calibration plan: subject=%s hands=%s photos=%s geometry=%s',
                config.subject_id, config.hands, config.input_path, geometry)
            return 0
        work = Path(config.output_dir) if args.output else ROOT/'.cache/calibration'/config.subject_id
        configure_logging(work, args.log_level)
        result = calibrate_subject(config.input_path, config.subject_id, hands=config.hands,
            calibration_config=geometry, project_root=ROOT,
            mediapipe_python=worker_python(config), overwrite=args.overwrite_calibration,
            progress=not args.no_progress)
        write_json(work/'calibration_run.json', result)
        if not result.get('complete', False):
            LOG.warning('Calibration has not been published: %s', result.get('message', result.get('status')))
            return 3
        LOG.info('Subject calibration complete: %s', json.dumps(result, ensure_ascii=False))
        return 0
    recordings = recording_inputs(config.input_path, config.camera_ids)
    if args.observations and len(recordings) != 1:
        raise ValueError('--observations requires one recording input, not a recording parent batch')
    if args.reuse_processed_videos and len(recordings) != 1:
        raise ValueError('--reuse-processed-videos requires one recording input')
    # Validate the complete batch before starting expensive extraction.
    plans = []
    output = Path(config.output_dir)
    naming_inputs = recordings
    if len(recordings) == 1 and recordings[0].is_dir():
        # A direct invocation of one sibling recording retains its batch egoNN.
        try:
            siblings = recording_inputs(recordings[0].parent, config.camera_ids)
            if recordings[0] in siblings:
                naming_inputs = siblings
        except (OSError, ValueError):
            pass
    names = {str(path): f'ego{i+1:02d}' for i, path in enumerate(naming_inputs)}
    for recording in recordings:
        job = copy.deepcopy(config)
        job.input_path, job.output_dir = str(recording), str(output/names[str(recording)])
        sources = discover_sources(job.input_path, job.camera_ids, job.calibration_path, job.camera_mapping_path)
        if {s.camera_id for s in sources} != set(job.camera_ids):
            raise ValueError(f'{recording.name}: a requested camera video is missing')
        preflight(job, sources, require_3d=args.dry_run and args.stage != 'extract')
        plans.append(job)
    if args.dry_run:
        logging.basicConfig(level=logging.INFO, format='%(message)s')
        LOG.info('%s', json.dumps({'subject_id': config.subject_id, 'stage': args.stage,
            'recordings': [{'input': job.input_path, 'output': job.output_dir} for job in plans],
            'camera_ids': config.camera_ids, 'display_camera_id': config.display_camera,
            'hands': config.hands}, ensure_ascii=False, indent=2))
        return 0
    if args.recording_child:
        if len(plans) != 1:
            raise ValueError('An internal recording worker must receive exactly one recording')
        return run_recording(args, plans[0])
    batch_cache = ROOT/'.cache/runs'/config.subject_id
    configure_logging(batch_cache, args.log_level, filename='batch.log')
    summary = {'subject_id': config.subject_id, 'complete': False, 'input': config.input_path,
        'recording_count': len(plans), 'recordings': []}
    write_json(batch_cache/'batch_summary.json', summary)
    write_json(batch_cache/'recording_mapping.json', {'subject_id': config.subject_id,
        'ordering': 'case-insensitive source directory name',
        'recordings': [{'recording_id': names[str(path)], 'input_path': str(path)} for path in naming_inputs]})
    if len(plans) > 1 and config.batch_workers > 1:
        return run_parallel_recordings(args, config, plans, batch_cache, summary)
    for index, job in enumerate(plans):
        LOG.info('Recording %d/%d: %s', index+1, len(plans), job.input_path)
        try:
            run_recording(args, job)
        except Exception as exc:
            summary['failed_recording'] = job.input_path
            summary['error'] = str(exc)
            write_json(batch_cache/'batch_summary.json', summary)
            raise
        summary['recordings'].append({'input': job.input_path, 'output': job.output_dir,
            'recording_id': Path(job.output_dir).name, 'complete': True,
            'summary': str(resolve_work_cache(ROOT, job, Path(job.output_dir).name, args.max_frames)/'run_summary.json')})
        write_json(batch_cache/'batch_summary.json', summary)
        configure_logging(batch_cache, args.log_level, filename='batch.log')
    summary['complete'] = True
    write_json(batch_cache/'batch_summary.json', summary)
    LOG.info('Batch complete: %s recordings -> %s', len(plans), output)
    return 0


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        return run(args)
    except (ValueError, OSError, RuntimeError) as exc:
        LOG.error('%s', exc)
        if args.log_level == 'DEBUG':
            LOG.exception('Pipeline failed')
        return 2
