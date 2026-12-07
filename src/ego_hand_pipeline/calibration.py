"""Independent hand profiles from explicit parameters or an optional photo adapter."""
from __future__ import annotations

from datetime import datetime, timezone
import gc
import hashlib
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import time

import cv2
import numpy as np
import torch

from .exporting import _safe
from .optimization import make_hand_model

LOG = logging.getLogger(__name__)


def _sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            value.update(block)
    return value.hexdigest()


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(_safe(value), ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def load_wilor(repo, threads=2):
    """Load the existing licensed model/checkpoint; no network or renderer."""
    from .legacy.runtime_compat import apply
    apply()
    sys.path.insert(0, str(repo))
    from wilor.configs import get_config
    from wilor.models import WiLoR
    from wilor.datasets.vitdet_dataset import ViTDetDataset
    torch.set_num_threads(threads)
    cfg = get_config(str(repo/'pretrained_models/model_config.yaml'))
    cfg.defrost()
    cfg.MODEL.BACKBONE.pop('PRETRAINED_WEIGHTS', None)
    cfg.MODEL.BBOX_SHAPE = [192, 256]
    cfg.MANO.DATA_DIR = str(repo/'mano_data')
    cfg.MANO.MODEL_PATH = str(repo/'mano_data')
    cfg.MANO.MEAN_PARAMS = str(repo/'mano_data/mano_mean_params.npz')
    cfg.freeze()
    LOG.info('Loading WiLoR CPU checkpoint for subject beta estimation')
    model = WiLoR(cfg, init_renderer=False)
    checkpoint = torch.load(repo/'pretrained_models/wilor_final.ckpt', map_location='cpu', mmap=True, weights_only=False)
    incompatible = model.load_state_dict(checkpoint['state_dict'], strict=False, assign=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f'WiLoR checkpoint mismatch: {incompatible}')
    del checkpoint
    gc.collect()
    return model.eval().requires_grad_(False), cfg, ViTDetDataset


def estimate_betas(detections, image_settings, selected_hands, repo, *, threads=2, progress=True):
    model, cfg, dataset_class = load_wilor(repo, threads)
    predictions = {side: [] for side in selected_hands}
    from tqdm import tqdm
    with tqdm(total=len(detections['images']), desc='WiLoR beta', unit='image', disable=not progress) as bar:
        for row in detections['images']:
            settings = image_settings[row['file']]
            if not settings.get('use_for_beta', True):
                bar.update(1)
                continue
            image = None
            for side in selected_hands:
                hand = row['hands'].get(side, {})
                points = np.asarray(hand.get('keypoints', []), np.float32)
                valid = np.asarray(hand.get('point_valid_mask', []), bool)
                if (points.shape != (21, 2) or valid.shape != (21,) or not hand.get('detected')
                        or valid.sum() < 16 or not valid[[0, 5, 17]].all()):
                    LOG.warning('%s %s: insufficient current-image hand support for beta', row['file'], side)
                    continue
                if image is None:
                    image = cv2.imread(row['image_path'], cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
                    if image is None or list(image.shape[1::-1]) != row['resolution']:
                        raise ValueError('Calibration image changed after SDK detection')
                box = np.r_[points[valid].min(0), points[valid].max(0)].astype(np.float32)
                if np.any(box[2:] <= box[:2]):
                    continue
                dataset = dataset_class(cfg, image, box[None], np.asarray([1. if side == 'right' else 0.]), rescale_factor=2.)
                batch = torch.utils.data.default_collate([dataset[0]])
                started = time.monotonic()
                with torch.inference_mode():
                    output = model(batch)
                beta = output['pred_mano_params']['betas'][0].detach().cpu().numpy().reshape(-1)
                if beta.shape != (10,) or not np.isfinite(beta).all():
                    raise ValueError(f'{row["file"]} {side}: nonfinite WiLoR beta')
                predicted = output['pred_keypoints_2d'][0].cpu().numpy()*float(batch['box_size'][0])+batch['box_center'][0].numpy()
                if predicted.shape != (21, 2) or not np.isfinite(predicted).all():
                    raise ValueError(f'{row["file"]} {side}: WiLoR diagnostic projection is nonfinite')
                if side == 'left':
                    predicted[:, 0] = 2*float(batch['box_center'][0, 0])-predicted[:, 0]
                discrepancy = np.linalg.norm(predicted[valid]-points[valid], axis=-1)
                predictions[side].append({'file': row['file'], 'image_path': row['image_path'],
                    'source_sha256': row['source_sha256'], 'resolution': row['resolution'],
                    'beta': beta.tolist(), 'bbox_xyxy': box.tolist(),
                    'crop_rescale_factor': 2., 'crop_right_flag': 1 if side == 'right' else 0,
                    'sdk_handedness_score_classification_only': hand.get('handedness_score'),
                    'available_joint_count': int(valid.sum()),
                    'wilor_vs_sdk_mean_px_diagnostic': float(discrepancy.mean()),
                    'wilor_vs_sdk_normalized_mean_diagnostic': float(discrepancy.mean()/np.linalg.norm(box[2:]-box[:2])),
                    'predicted_keypoints_2d': predicted.tolist(), 'inference_s': time.monotonic()-started})
                LOG.info('%s %s: beta estimated in%.1fs', row['file'], side, time.monotonic()-started)
                del output, batch, dataset
            del image
            gc.collect()
            bar.update(1)
    del model
    gc.collect()
    return predictions


def robust_beta(records):
    if not records:
        raise ValueError('No accepted image-conditioned MANO beta predictions')
    values = np.asarray([row['beta'] for row in records], float)
    if values.shape[1:] != (10,) or not np.isfinite(values).all():
        raise ValueError('Beta records must contain10finite parameters')
    beta = np.median(values, axis=0)
    return beta, np.median(np.abs(values-beta), axis=0)


def calibration_previews(detections, predictions, image_settings, output):
    """Small review-only copies; inference/measurement always use raw pixels."""
    from .exporting import EDGES
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    previews = []
    for row in detections['images']:
        image = cv2.imread(row['image_path'], cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if image is None:
            raise ValueError(f'Cannot reopen original calibration photograph: {row["image_path"]}')
        scale = min(1., 1600/max(image.shape[:2]))
        preview = cv2.resize(image, (round(image.shape[1]*scale), round(image.shape[0]*scale)))
        for side, hand in row['hands'].items():
            if not hand.get('detected'):
                continue
            points = np.asarray(hand['keypoints'], float)
            valid = np.asarray(hand['point_valid_mask'], bool)
            for a, b in EDGES:
                if valid[a] and valid[b]:
                    cv2.line(preview, tuple(np.rint(points[a]*scale).astype(int)),
                        tuple(np.rint(points[b]*scale).astype(int)), (50,220,50), 2, cv2.LINE_AA)
            if valid[0]:
                cv2.putText(preview, side+' SDK', tuple(np.rint(points[0]*scale).astype(int)),
                    cv2.FONT_HERSHEY_SIMPLEX, .65, (50,220,50), 2, cv2.LINE_AA)
            for prediction in predictions.get(side, []):
                if prediction['file'] == row['file']:
                    predicted = np.asarray(prediction['predicted_keypoints_2d'], float)
                    for a, b in EDGES:
                        cv2.line(preview, tuple(np.rint(predicted[a]*scale).astype(int)),
                            tuple(np.rint(predicted[b]*scale).astype(int)), (40,50,240), 1, cv2.LINE_AA)
        plane = image_settings[row['file']].get('plane')
        if plane:
            for xy in np.asarray(plane['image_points']):
                cv2.circle(preview, tuple(np.rint(xy*scale).astype(int)), 4, (255,180,20), -1, cv2.LINE_AA)
        cv2.putText(preview, 'GREEN SDK | RED WiLoR | BLUE reviewed ruler guides | resized review only',
            (12,26), cv2.FONT_HERSHEY_SIMPLEX, .53, (255,255,255), 2, cv2.LINE_AA)
        destination = output/(Path(row['file']).stem+'.jpg')
        cv2.imwrite(str(destination), preview)
        previews.append(str(destination))
    return previews


def commit_subject(staging, destination, *, overwrite=False):
    """Commit the complete person directory; an explicit overwrite keeps backup."""
    staging, destination = Path(staging), Path(destination)
    if destination.exists() and not overwrite:
        raise FileExistsError(f'Subject calibration already exists: {destination}; use --overwrite-calibration explicitly')
    backup = None
    if destination.exists():
        backup = destination.with_name('.'+destination.name+'.backup.'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f'))
        destination.replace(backup)
    try:
        staging.replace(destination)
    except BaseException:
        if backup is not None:
            backup.replace(destination)
        raise
    return backup


def metric_reference_confirmed(config):
    reference = config.get('metric_reference', {})
    if 'width_confirmed' in reference:
        return reference['width_confirmed'] is True
    if 'ruler_width_confirmed' in config:
        return config['ruler_width_confirmed'] is True
    planes = [row['plane'] for row in config.get('images', []) if row.get('plane')]
    return bool(planes) and all(plane.get('ruler_width_confirmed') is True for plane in planes)


def calibrate_parameters(config, subject_id, selected, root, *, overwrite=False, config_path=None):
    """Register measured/externally estimated shape without a WiLoR dependency.

    ``hand_parameters`` maps each selected side to ten ``betas`` and either
    ``scale`` or ``mcp_width_mm``. A measured width evaluates that hand's own
    licensed MANO model in neutral pose; direct scale requires no model load.
    Values are supplied evidence, never recovered from a ruler alone.
    """
    supplied = config.get('hand_parameters')
    if not isinstance(supplied, dict) or set(supplied)-{'left', 'right'}:
        raise ValueError('hand_parameters must map right/left to independent beta and scale parameters')
    records = {}
    for side in selected:
        value = supplied.get(side)
        if not isinstance(value, dict):
            raise ValueError(f'{side}: provide independent hand_parameters')
        beta = np.asarray(value.get('betas'), float)
        if beta.shape != (10,) or not np.isfinite(beta).all():
            raise ValueError(f'{side}: ten finite MANO betas are required')
        if value.get('mirror', False) or value.get('side', side) != side:
            raise ValueError(f'{side}: mirrored/other-side parameters cannot replace this physical hand')
        if ('scale' in value) == ('mcp_width_mm' in value):
            raise ValueError(f'{side}: provide exactly one of scale or mcp_width_mm')
        if 'scale' in value:
            scale = value['scale']
            if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not np.isfinite(scale) or scale <= 0:
                raise ValueError(f'{side}: scale must be finite and positive')
            records[side] = {'betas': beta.tolist(), 'scale': float(scale),
                'method': 'Explicit independent shape and global-scale parameters supplied by the user',
                'provenance': value.get('provenance', {}), 'metric_measurement_verified': False}
        else:
            width = value['mcp_width_mm']
            if isinstance(width, bool) or not isinstance(width, (int, float)) or not np.isfinite(width) or not 20 <= width <= 150:
                raise ValueError(f'{side}: mcp_width_mm must be a measured neutral MCP5-to-MCP17 width in [20,150]mm')
            model_value = config.get('mano_model_paths', {}).get(side)
            if not model_value:
                raise ValueError(f'{side}: mano_model_paths is required for metric width alignment')
            model_path = Path(model_value).expanduser()
            if not model_path.is_absolute():
                model_path = (config_path.parent if config_path else root)/model_path
            model_path = model_path.resolve()
            if not model_path.is_file():
                raise FileNotFoundError(model_path)
            records[side] = {'betas': beta.tolist(), 'target_mcp_width_mm': float(width),
                'mano_model_path': str(model_path),
                'method': 'Explicit independent beta with neutral MCP5-to-MCP17 metric width alignment',
                'provenance': value.get('provenance', {}), 'metric_measurement_verified': False}
    destination = root/'calibration/subjects'/subject_id
    if destination.exists() and not overwrite:
        raise FileExistsError(f'Subject calibration already exists: {destination}; use --overwrite-calibration explicitly')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')
    work = root/'.cache/calibration'/subject_id/stamp
    work.mkdir(parents=True)
    _write(work/'parameter_request.json', config)
    for side, record in records.items():
        if 'target_mcp_width_mm' not in record:
            continue
        seed = {'subject_id': subject_id, 'side': side, 'mirror': False,
                'betas': record['betas'], 'scale': 1.0}
        path = work/f'{side}_unscaled.json'
        _write(path, seed)
        model = make_hand_model(side, path, record['mano_model_path'])
        with torch.inference_mode():
            joints = model(torch.zeros((1, 3)), torch.zeros((1, 45)))['joints'][0].cpu().numpy()
        model_width_mm = float(np.linalg.norm(joints[5]-joints[17])*1000)
        if not np.isfinite(model_width_mm) or model_width_mm <= 1:
            raise ValueError(f'{side}: invalid neutral MANO palm width')
        scale = record['target_mcp_width_mm']/model_width_mm
        if not .4 <= scale <= 2:
            raise ValueError(f'{side}: measured width implies an implausible MANO scale')
        record.update(scale=scale, unscaled_model_mcp_width_mm=model_width_mm,
            mano_model_sha256=_sha(record['mano_model_path']))
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = destination.with_name('.'+subject_id+'.pending.'+stamp)
    staging.mkdir()
    paths = {side: str(destination/f'{side}.json') for side in selected}
    for side, record in records.items():
        _write(staging/f'{side}.json', {**record, 'subject_id': subject_id, 'side': side,
            'mirror': False, 'created_utc': datetime.now(timezone.utc).isoformat(),
            'limitations': ['Beta is an externally supplied shape estimate, not individual bone-length ground truth.',
                'A measured planar palm width does not establish every bone length or monocular pose depth.']})
    _write(staging/'subject.json', {'subject_id': subject_id,
        'hands': {side: side+'.json' for side in selected}, 'method': 'explicit_parameters',
        'left_calibration_available': 'left' in selected})
    backup = commit_subject(staging, destination, overwrite=overwrite)
    result = {'complete': True, 'status': 'calibration_registered', 'subject_id': subject_id,
        'subject_dir': str(destination), 'subject_manifest': str(destination/'subject.json'),
        'hand_calibrations': paths, 'work_dir': str(work), 'hands': records,
        'previous_calibration_backup': str(backup) if backup else None}
    _write(work/'calibration_result.json', result)
    return result


def calibrate_subject(input_path, subject_id, hands='right', calibration_config=None, project_root=None,
                      *, mediapipe_python=None, overwrite=False, progress=True):
    root = Path(project_root or Path(__file__).resolve().parents[2]).resolve()
    folder = Path(input_path).resolve()
    if not subject_id or Path(subject_id).name != subject_id or subject_id in ('.', '..'):
        raise ValueError('Subject id must be a single safe directory name')
    selected = ('right', 'left') if hands == 'both' else (hands,) if isinstance(hands, str) else tuple(hands)
    if not selected or set(selected)-{'right', 'left'}:
        raise ValueError('Calibration hands must be right, left or both')
    config_path = Path(calibration_config).resolve() if isinstance(calibration_config, (str, Path)) else None
    config = json.loads(config_path.read_text(encoding='utf-8')) if config_path else dict(calibration_config or {})
    if config.get('subject_id', subject_id) != subject_id:
        raise ValueError('Calibration guide belongs to a different subject')
    if 'hand_parameters' in config:
        return calibrate_parameters(config, subject_id, selected, root,
            overwrite=overwrite, config_path=config_path)
    if not folder.is_dir():
        raise ValueError('Calibration input must be the folder containing the original photographs')
    destination = root/'calibration/subjects'/subject_id
    if destination.exists() and not overwrite:
        raise FileExistsError(f'Subject calibration already exists: {destination}; use --overwrite-calibration explicitly')
    images = config.get('images', [])
    if not images or len({row['file'] for row in images}) != len(images):
        raise ValueError('A reviewed calibration config with unique image filenames is required')
    paths = []
    for row in images:
        path = (folder/row['file']).resolve()
        if path.parent != folder or not path.is_file():
            raise FileNotFoundError(f'Original calibration photograph missing: {path}')
        paths.append(path)
    if not config.get('wilor_repo'):
        raise ValueError('Photo beta estimation is an optional WiLoR adapter: supply an explicit wilor_repo and its dependencies, or use hand_parameters to register beta/scale without WiLoR')
    repo = Path(config['wilor_repo']).expanduser().resolve()
    model_paths = {side: Path(config.get('mano_model_paths', {}).get(side,
        root/f'models/mano/MANO_{side.upper()}.pkl')).resolve() for side in selected}
    for side, model_path in model_paths.items():
        if not model_path.is_file():
            raise FileNotFoundError(f'{side} calibration requires its own licensed MANO_{side.upper()}.pkl asset: {model_path}; no other-hand beta or mirrored model will be substituted')
    for asset in (repo/'pretrained_models/wilor_final.ckpt', repo/'pretrained_models/model_config.yaml'):
        if not asset.is_file():
            raise FileNotFoundError(asset)
    reviewed = [row for row in images if row.get('plane') and
        row['plane'].get('manual_reviewed', row['plane'].get('manually_reviewed', False))]
    if not reviewed:
        raise ValueError('At least one manually reviewed ruler plane is required; no metric scale will be guessed')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')
    work = root/'.cache/calibration'/subject_id/stamp
    work.mkdir(parents=True)
    _write(work/'reviewed_guide.json', config)
    python = Path(mediapipe_python or root/'.venv-mediapipe/Scripts/python.exe').resolve()
    if not python.is_file():
        raise FileNotFoundError(f'MediaPipe worker Python not found: {python}')
    request = {'images': [str(path) for path in paths],
        'model_path': str(Path(config.get('mediapipe_model_path', root/'models/mediapipe/hand_landmarker.task')).resolve())}
    _write(work/'photo_request.json', request)
    checkpoint_sha = _sha(repo/'pretrained_models/wilor_final.ckpt')
    signature = {'schema': 'current-photo-wilor-beta/v1', 'selected_hands': list(selected),
        'images': [{'file': row['file'], 'sha256': _sha(path), 'use_for_beta': row.get('use_for_beta', True)}
                   for row, path in zip(images, paths)],
        'wilor_checkpoint_sha256': checkpoint_sha,
        'wilor_model_config_sha256': _sha(repo/'pretrained_models/model_config.yaml'),
        'mediapipe_model_sha256': _sha(request['model_path']),
        'handedness_confidence': .5, 'crop_rescale_factor': 2., 'image_orientation': 'raw_pixels_ignore_exif'}
    cache_path = work.parent/'beta_cache.json'
    cache = json.loads(cache_path.read_text(encoding='utf-8')) if cache_path.exists() else None
    if cache and cache.get('input_signature') == signature:
        detections = json.loads(Path(cache['detections_path']).read_text(encoding='utf-8'))
        predictions = json.loads(Path(cache['predictions_path']).read_text(encoding='utf-8'))
        if (_sha(cache['detections_path']) != cache['detections_sha256']
                or _sha(cache['predictions_path']) != cache['predictions_sha256']):
            raise ValueError('Cached photo beta evidence changed; refusing unverified reuse')
        LOG.info('Reusing verified same-photo SDK/beta evidence: %s', cache_path)
        _write(work/'photo_detections.json', detections)
    else:
        env = os.environ.copy()
        env['PYTHONPATH'] = str(root/'src')+os.pathsep+env.get('PYTHONPATH', '')
        env['MPLCONFIGDIR'] = str(work/'matplotlib')
        (work/'matplotlib').mkdir()
        try:
            with (work/'mediapipe.stdout.log').open('w', encoding='utf-8') as out, (work/'mediapipe.stderr.log').open('w', encoding='utf-8') as err:
                subprocess.run([str(python), '-m', 'ego_hand_pipeline.calibration_photo_worker',
                    '--request', str(work/'photo_request.json'), '--output', str(work/'photo_detections.json')],
                    cwd=root, env=env, stdout=out, stderr=err, check=True)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f'Calibration photo SDK failed; inspect {work/"mediapipe.stderr.log"}') from exc
        detections = json.loads((work/'photo_detections.json').read_text(encoding='utf-8'))
        predictions = estimate_betas(detections, {row['file']: row for row in images}, selected, repo,
            threads=int(config.get('threads', 2)), progress=progress)
    _write(work/'beta_predictions.json', predictions)
    _write(cache_path, {'input_signature': signature,
        'detections_path': str(work/'photo_detections.json'), 'detections_sha256': _sha(work/'photo_detections.json'),
        'predictions_path': str(work/'beta_predictions.json'), 'predictions_sha256': _sha(work/'beta_predictions.json')})
    beta_proposals = {}
    for side in selected:
        value, mad = robust_beta(predictions[side])
        beta_proposals[side] = {'beta': value.tolist(), 'beta_mad': mad.tolist(),
            'photo_count': len(predictions[side]), 'image_files': [row['file'] for row in predictions[side]]}
    from .calibration_measurement import measure_mcp_widths
    geometry = {row['file']: {**row['plane'], 'manually_reviewed':
        row['plane'].get('manually_reviewed', row['plane'].get('manual_reviewed', False))} for row in reviewed}
    measurements = measure_mcp_widths(detections['images'], geometry, selected)
    _write(work/'metric_measurements.json', measurements)
    previews = calibration_previews(detections, predictions, {row['file']: row for row in images}, work/'previews')
    if not metric_reference_confirmed(config):
        result = {'complete': False, 'status': 'beta_ready_metric_reference_unconfirmed',
            'subject_id': subject_id, 'hand_calibrations': {}, 'subject_manifest': None,
            'work_dir': str(work), 'beta_proposals': beta_proposals,
            'review_previews': previews,
            'provisional_metric_measurements': measurements,
            'message': 'Photo beta is cached. Confirm the current ruler width before publishing metric scale or using this subject for3D annotation.'}
        _write(work/'calibration_result.json', result)
        LOG.warning('%s: metric reference unconfirmed; no subject profile was published', subject_id)
        return result
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = destination.with_name('.'+subject_id+'.pending.'+stamp)
    staging.mkdir()
    reports, paths_out = {}, {}
    for side in selected:
        beta, mad = robust_beta(predictions[side])
        metric = measurements[side]
        if not metric.get('count'):
            raise ValueError(f'{side}: no valid MCP5/MCP17 observation on a reviewed ruler plane')
        target_mm = float(metric.get('median_width_mm', metric.get('median_mm', float('nan'))))
        if not np.isfinite(target_mm) or not 20 <= target_mm <= 150:
            raise ValueError(f'{side}: implausible reviewed MCP width {target_mm}mm')
        unscaled = {'subject_id': subject_id, 'side': side, 'mirror': False, 'betas': beta.tolist(), 'scale': 1.}
        _write(work/f'{side}_unscaled.json', unscaled)
        model = make_hand_model(side, work/f'{side}_unscaled.json', model_paths[side])
        with torch.inference_mode():
            neutral = model(torch.zeros((1, 3)), torch.zeros((1, 45)), return_vertices=True)
        joints, vertices = neutral['joints'][0].numpy(), neutral['vertices'][0].numpy()
        model_width_mm = float(np.linalg.norm(joints[5]-joints[17])*1000)
        if not np.isfinite(model_width_mm) or model_width_mm <= 1.:
            raise ValueError(f'{side}: the shape model produced an invalid neutral MCP width')
        scale = target_mm/model_width_mm
        if not np.isfinite(scale) or not .4 <= scale <= 2.:
            raise ValueError(f'{side}: scale {scale} is inconsistent with the image shape prior and reviewed ruler')
        record = {**unscaled, 'scale': scale, 'created_utc': datetime.now(timezone.utc).isoformat(),
            'method': 'Coordinate-wise median of independent current-photo WiLoR beta predictions; external scale aligns neutral index-MCP/little-MCP width to reviewed ruler plane.',
            'beta_mad': mad.tolist(), 'images_used_for_beta': len(predictions[side]),
            'target_mcp_width_mm': target_mm, 'unscaled_model_mcp_width_mm': model_width_mm,
            'physical_scale_alignment': metric,
            'ruler_width_mm': config.get('metric_reference', {}).get('ruler_width_mm',
                config.get('ruler_width_mm', metric['records'][0].get('ruler_width_mm'))),
            'beta_optimized_to_ruler': False, 'side_source': 'explicit selected side; SDK handedness classification, no mirror substitution',
            'calibration_quality': 'image_prior_plus_manually_reviewed_planar_ruler_approximation',
            'manual_ground_truth_3d_available': False,
            'provenance': {'input_folder': str(folder), 'guide': str(config_path) if config_path else None,
                'guide_sha256': _sha(config_path) if config_path else None,
                'wilor_checkpoint': str(repo/'pretrained_models/wilor_final.ckpt'),
                'wilor_checkpoint_sha256': checkpoint_sha,
                'mano_model_path': str(model_paths[side]), 'mano_model_sha256': _sha(model_paths[side]),
                'mano_runtime_metadata': getattr(model, 'model_metadata', {}),
                'sdk': detections['provenance'], 'photo_predictions': predictions[side]},
            'limitations': ['Ruler-plane conversion assumes the hand is approximately coplanar with the ruler; skin MCP landmarks approximate skeletal centers.',
                'Only a few photographs; WiLoR beta is a learned shape estimate, not measured individual bone lengths.',
                'SDK point availability/handedness are not localization accuracy or manual landmark truth.']}
        _write(staging/f'{side}.json', record)
        np.savez_compressed(staging/f'{side}_neutral.npz', joints_m=joints*scale, vertices_m=vertices*scale,
            faces=model.faces.numpy(), betas=beta, scale=np.asarray(scale))
        paths_out[side] = str(destination/f'{side}.json')
        reports[side] = {'beta': beta.tolist(), 'beta_mad': mad.tolist(), 'scale': scale,
            'target_mcp_width_mm': target_mm, 'unscaled_model_width_mm': model_width_mm,
            'beta_photo_count': len(predictions[side]), 'metric_measurement': metric}
    _write(staging/'quality_report.json', {'subject_id': subject_id, 'hands': reports,
        'image_detections': detections, 'measurement': measurements, 'working_directory': str(work),
        'review_previews': previews,
        'quality': 'requires_visual_review', 'manual_ground_truth_available': False})
    _write(staging/'subject.json', {'subject_id': subject_id, 'created_utc': datetime.now(timezone.utc).isoformat(),
        'hands': {side: side+'.json' for side in selected}, 'left_calibration_available': 'left' in selected,
        'input_photos': [str(path) for path in paths], 'quality_report': 'quality_report.json',
        'quality': 'image_prior_plus_reviewed_ruler_plane', 'image_count': len(images)})
    backup = commit_subject(staging, destination, overwrite=overwrite)
    result = {'complete': True, 'status': 'calibration_ready_for_visual_review', 'subject_id': subject_id, 'subject_dir': str(destination),
        'subject_manifest': str(destination/'subject.json'), 'hand_calibrations': paths_out,
        'quality_report': str(destination/'quality_report.json'), 'work_dir': str(work),
        'previous_calibration_backup': str(backup) if backup else None, 'hands': reports}
    _write(work/'calibration_result.json', result)
    LOG.info('Subject calibration complete: %s', destination)
    return result
