"""Minimal public deliveries; checkpoints and worker data remain in project cache."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import re
import shutil
import zipfile

import numpy as np

RUN_CACHE_ROOT = Path(__file__).resolve().parents[2]/'.cache/runs'


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix+'.pending')
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    pending.replace(path)


def cache_directory(project_root, subject, ego):
    if not ego.startswith('ego') or not ego[3:].isdigit():
        raise ValueError('Recording id must use egoNN')
    return Path(project_root)/'.cache/runs'/subject/ego


def resolve_work_cache(project_root, config, ego, max_frames=None):
    """Keep trajectory identity runs separate from preserved SDK observations."""
    work = cache_directory(project_root, config.subject_id, ego)
    if getattr(config, 'run_tag', None):
        work = work/'variants'/config.run_tag
    mode = getattr(config.tracking, 'identity_mode', 'sdk')
    if mode == 'trajectory':
        work = work/'identity_trajectory'
    elif mode != 'sdk':
        raise ValueError('Unknown hand identity mode in run cache routing')
    if max_frames is not None:
        if isinstance(max_frames, bool) or not isinstance(max_frames, int) or max_frames < 1:
            raise ValueError('Preview frame limit must be a positive integer')
        work = work/f'preview_{max_frames}'
    return work


def bind_recording(work, input_path, ego, subject):
    """Never let another recording silently reuse the same ego checkpoint."""
    path = Path(work)/'recording.json'
    identity = {'subject_id': subject, 'recording_id': ego,
        'input_path': str(Path(input_path).resolve())}
    if path.exists():
        previous = json.loads(path.read_text(encoding='utf-8'))
        if previous != identity:
            raise ValueError(f'{ego}: cached recording belongs to another input; choose a different subject/output run')
    else:
        write_json(path, identity)
    return identity


def _merge_chunks_npz(chunks, destination):
    """Write one NPZ using bounded per-chunk arrays, without concatenating T rows.

    Each .npy member gets one final header followed by the original C-order
    slices. Standard np.load reads the result; RAM is bounded by one chunk.
    """
    if not chunks:
        raise ValueError('Cannot publish an empty pose chunk index')
    paths = [Path(row['path']) for row in chunks]
    counts = [int(row['frames']) for row in chunks]
    with np.load(paths[0], allow_pickle=False) as first:
        schemas = {key: (first[key].dtype, first[key].shape[1:]) for key in first.files}
        if any(first[key].ndim == 0 for key in first.files):
            raise ValueError('Pose chunks require time-major arrays')
    with zipfile.ZipFile(destination, mode='w', compression=zipfile.ZIP_DEFLATED,
            compresslevel=3, allowZip64=True) as archive:
        for key, (dtype, tail) in schemas.items():
            with archive.open(key+'.npy', mode='w', force_zip64=True) as stream:
                np.lib.format.write_array_header_2_0(stream, {'descr': np.lib.format.dtype_to_descr(dtype),
                    'fortran_order': False, 'shape': (sum(counts), *tail)})
                for path, count in zip(paths, counts):
                    with np.load(path, allow_pickle=False) as chunk:
                        if set(chunk.files) != set(schemas):
                            raise ValueError('Pose chunk array keys differ')
                        array = chunk[key]
                        if array.dtype != dtype or array.shape != (count, *tail):
                            raise ValueError(f'Pose chunk schema changed: {key}')
                        stream.write(np.ascontiguousarray(array).tobytes())


def archive_legacy_annotation_videos(public_dir, work_cache, videos):
    """Retire old per-camera overlays only after every replacement verified.

    Original videos and preprocessing assets are never moved. Archival is
    reversible and confined to this project's private run cache.
    """
    public_dir, work_cache = Path(public_dir).resolve(), Path(work_cache).resolve()
    if not work_cache.is_relative_to(RUN_CACHE_ROOT.resolve()):
        raise ValueError('Annotation archive must stay inside the project run cache')
    expected = {Path(row['path']).resolve() for row in videos}
    if (len(expected) != 3 or {row['kind'] for row in videos} != {'2d', 'joint', 'mano'}
            or len({row['camera_id'] for row in videos}) != 1
            or any(not row.get('full_decode_verified') for row in videos)):
        raise ValueError('Replacement annotation videos must pass full decode verification')
    if any(path.parent != public_dir or not path.is_file() for path in expected):
        raise ValueError('Replacement annotation videos must exist in the public recording directory')
    candidates = [path for path in public_dir.iterdir() if path.is_file()
        and re.fullmatch(r'm0[0-4]_(?:2d|joint|mano)\.mp4', path.name)
        and path.resolve() not in expected]
    if not candidates:
        return []
    archive = work_cache/'previous_annotation_videos'/datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
    archive.mkdir(parents=True, exist_ok=False)
    moved = []
    for path in candidates:
        target = archive/path.name
        path.rename(target)
        moved.append({'previous_path': str(path), 'archived_path': str(target)})
    write_json(archive/'manifest.json', {'reason': 'Single display view annotation export',
        'replacement_videos': sorted(str(path) for path in expected), 'videos': moved})
    return moved


def publish_pose_records(result_cache, public_dir, *, recording, sources, video_export=None):
    result_cache, public_dir = Path(result_cache), Path(public_dir)
    manifest = json.loads((result_cache/'manifest.json').read_text(encoding='utf-8'))
    target = public_dir/'位姿记录'
    target.mkdir(parents=True, exist_ok=True)
    pending = target/'poses.npz.pending'
    _merge_chunks_npz(manifest['chunks'], pending)
    pending.replace(target/'poses.npz')
    shutil.copy2(manifest['jsonl_path'], target/'poses.jsonl')
    metadata = {key: value for key, value in manifest.items()
        if key not in {'chunks', 'jsonl_path', 'compact_pose_storage', 'camera_manifests', 'smoothing_reports'}}
    metadata.update(schema='ego-hand-public-pose-records/v1', recording=recording,
        arrays='poses.npz', frame_records='poses.jsonl',
        source_recordings=[source.to_dict() for source in sources],
        camera_calibrations={cam: meta['calibration'] for cam, meta in manifest['camera_manifests'].items()},
        observation_provenance={cam: {
            'detector_image_space': meta.get('detector_image_space', 'rectified'),
            'observation_image_space': meta.get('observation_image_space', 'rectified'),
            'image_domain': meta.get('image_domain'),
            'point_transform': meta.get('point_transform', {'enabled': False}),
            'original_calibration': meta.get('original_calibration'),
            'sdk_candidates_preserved': meta.get('all_sdk_candidates_preserved', False)}
            for cam, meta in manifest['camera_manifests'].items()},
        chunk_storage_is_internal=True,
        array_layout={'theta': '[time, hand, 48] absolute MANO axis-angle, radians',
            'keypoints_2d': '[time, camera, hand, 21, 2] genuine current SDK observations in camera_calibrations pixel space; may be transformed from native detector pixels',
            'translation_m': '[time, hand, 3] wrist XYZ in physical calibration reference, metres',
            'joints_reference_m': '[time, hand, 21, 3]',
            'frame_indices': '[time, camera] native capture IDs; -1 means missing capture',
            'optimizer_inlier_mask': '[time, camera, hand, 21] original SDK observations accepted by the optimization loss',
            'optimizer_excluded_mask': '[time, camera, hand, 21] original available points excluded by optimization gates',
            'observation_weight': '[time, camera, hand, 21] geometric reliability factor; not a MediaPipe landmark confidence',
            'camera_quality': '[time, camera, hand] geometry flags; see observation_quality below'},
        observation_quality={'original_sdk_pixels_preserved': True,
            'mask_semantics': 'Acceptance is geometric consistency, not a verified ground-truth label.',
            'camera_quality_flags': {'1': 'trusted_pair_member', '2': 'rejected_view_consensus_outlier',
                '4': 'ambiguous_pair', '8': 'single_view_unverified',
                '16': 'metric_pair_unsupported', '32': 'partial_joint_outlier'}},
        missing_values='NaN in NPZ, null in JSONL; no endpoint extrapolation')
    metadata['fixed_hand_calibrations'] = {}
    for side, assets in manifest.get('hand_assets', {}).items():
        path = assets.get('calibration_path')
        if path:
            metadata['fixed_hand_calibrations'][side] = json.loads(Path(path).read_text(encoding='utf-8'))
    if video_export is not None:
        metadata['video_export'] = {
            'display_camera_id': video_export['display_camera_id'],
            'optimization_camera_ids': manifest['camera_ids'],
            'videos': [{key: row[key] for key in ('kind', 'path', 'camera_id')}
                for row in video_export['videos']],
            'shared_final_pose': True,
            'shared_final_multiview_pose': len(manifest['camera_ids']) > 1,
            'two_d_semantics': 'Genuine current-frame SDK measurements mapped to the display calibration pixel space when required; never replaced with fitted 3D projections.'}
    write_json(target/'metadata.json', metadata)
    return {'directory': str(target), 'frames': manifest['frames'],
        'files': ['poses.npz', 'poses.jsonl', 'metadata.json']}


def adopt_completed_observations(old_work, new_work, sources, config):
    """Explicitly copy verified old2D into the new cache; never rerun detection.

    Only the configuration schema implementation may have changed; all four
    image/landmark implementation hashes must still match. Settings relevant
    to extraction must be identical. The original source remains untouched.
    """
    from .pipeline import (input_signature, extraction_settings, frontend_source_hashes,
        file_sha, validate_saved_observations)
    old_work, new_work = Path(old_work).resolve(), Path(new_work).resolve()
    old_index = old_work/'camera_manifests.json'
    manifests = json.loads(old_index.read_text(encoding='utf-8'))
    old_hashes = frontend_source_hashes()
    by_camera = {m['camera_id']: m for m in manifests}
    if set(by_camera) != {s.camera_id for s in sources}:
        raise ValueError('Legacy2D cameras differ from the selected source')
    for source in sources:
        row = by_camera[source.camera_id]
        if not row.get('complete') or row.get('input_signature') != input_signature(source):
            raise ValueError('Legacy2D input video/calibration/timestamps mismatch')
        if extraction_settings(row['config']) != extraction_settings(config):
            raise ValueError('Legacy2D extraction settings differ')
        if row['provenance']['model_sha256'] != file_sha(config.mediapipe.model_path):
            raise ValueError('Legacy2D model changed')
        if file_sha(row['frames_path']) != row['frames_sha256']:
            raise ValueError('Legacy2D landmark stream changed')
        hashes = row.get('frontend_source_hashes', {})
        if any(hashes.get(key) != value for key, value in old_hashes.items() if key != 'config.py'):
            raise ValueError('Legacy2D image/landmark implementation changed; explicit review required')
    if (new_work/'camera_manifests.json').exists() or (new_work/'observations').exists():
        raise FileExistsError('New cache already has observations; refusing to overwrite')
    new_work.mkdir(parents=True, exist_ok=True)
    shutil.copytree(old_work/'observations', new_work/'observations')
    audit = {'operation': 'verified2D copy with path-only relocation and configuration-schema compatibility',
        'source_index': str(old_index), 'source_index_sha256': file_sha(old_index),
        'source_unchanged': True, 'new_sdk_inference': False, 'cameras': []}
    for row in manifests:
        previous = dict(row)
        old_frames = Path(row['frames_path']).resolve()
        relative = old_frames.relative_to(old_work)
        row['frames_path'] = str(new_work/relative)
        row['frontend_source_hashes'] = old_hashes
        row['reuse_migration'] = {'previous_frames_path': str(old_frames),
            'previous_frontend_source_hashes': previous['frontend_source_hashes'],
            'configuration_schema_change_reviewed': True, 'landmark_bytes_unchanged': True}
        if file_sha(row['frames_path']) != previous['frames_sha256']:
            raise RuntimeError('Copied observation stream failed byte verification')
        write_json(new_work/'observations'/row['camera_id']/'manifest.json', row)
        audit['cameras'].append({'camera_id': row['camera_id'], 'frames_sha256': row['frames_sha256'],
            'frame_count': row['frame_count']})
    validate_saved_observations(manifests, sources, config)
    write_json(new_work/'camera_manifests.json', manifests)
    write_json(new_work/'observations_migration.json', audit)
    return audit
