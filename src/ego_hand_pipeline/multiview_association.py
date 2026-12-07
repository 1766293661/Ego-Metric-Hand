"""Publish bounded, auditable side association without altering SDK streams."""
from __future__ import annotations

from contextlib import ExitStack, closing
import copy
import hashlib
import json
from pathlib import Path

from .extraction import json_safe
from .run_layout import write_json
from .synchronization import iter_synchronized, observation_rows


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def associate_observations(manifests, tracking_config, output_dir):
    """Keep every native row; replace only synchronized current hand slots.

    The original SDK candidates and source files stay untouched. Non-reference
    frames outside synchronization tolerance keep their original annotations
    and are explicitly marked; they do not enter synchronized fitting.
    """
    from dataclasses import asdict, is_dataclass
    from .cross_view_identity import CrossViewHandAssociator
    manifests = list(manifests)
    if len(manifests) < 2 or any(set(m.get('selected_hands', ())) != {'left', 'right'} for m in manifests):
        raise ValueError('Cross-view identity requires both hands and at least two calibrated views')
    settings = asdict(tracking_config) if is_dataclass(tracking_config) else dict(tracking_config)
    output_dir = Path(output_dir)
    index = output_dir/'camera_manifests.json'
    proof = {'schema': 'ego-cross-view-association-input/v1',
        'source_frames': {m['camera_id']: {'path': str(Path(m['frames_path']).resolve()),
            'sha256': _sha(m['frames_path'])} for m in manifests},
        'tracking': settings,
        'implementation': {name: _sha(Path(__file__).with_name(name))
            for name in ('cross_view_identity.py', 'multiview_association.py')}}
    proof_path = output_dir/'association_input.json'
    if index.exists():
        if not proof_path.exists() or json.loads(proof_path.read_text(encoding='utf-8')) != proof:
            raise ValueError('Cross-view association input or implementation changed; choose a new run tag')
        completed = json.loads(index.read_text(encoding='utf-8'))
        if any(not m.get('complete') or _sha(m['frames_path']) != m['frames_sha256'] for m in completed):
            raise ValueError('Cross-view association records changed after completion')
        return completed
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError('Incomplete cross-view association exists; preserve it and use a new run tag')
    output_dir.mkdir(parents=True, exist_ok=True)
    associator = CrossViewHandAssociator(manifests, tracking_config)
    by_camera = {m['camera_id']: m for m in manifests}
    counts = {cam: 0 for cam in by_camera}
    hands = {cam: {'right': 0, 'left': 0} for cam in by_camera}
    paths = {cam: output_dir/cam/'frames.jsonl' for cam in by_camera}
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        source = {cam: stack.enter_context(closing(observation_rows(m['frames_path'])))
            for cam, m in by_camera.items()}
        output = {cam: stack.enter_context(path.with_suffix('.partial.jsonl').open('w', encoding='utf-8'))
            for cam, path in paths.items()}
        def emit(cam, row, replacement=None):
            expected = counts[cam]
            if row['frame_index'] != expected:
                raise ValueError('Association must preserve every increasing native frame ID')
            record = copy.deepcopy(row if replacement is None else replacement)
            if replacement is None:
                record['multiview_identity'] = {'applied': False, 'reason': 'No synchronized exposure; not used for multiview fitting.'}
            if record['timestamp_ns'] != row['timestamp_ns'] or record.get('sdk_candidates') != row.get('sdk_candidates'):
                raise ValueError('Association changed the original capture or SDK candidates')
            for side in ('left', 'right'):
                hands[cam][side] += int(record['hands'][side].get('observed', False))
            output[cam].write(json.dumps(json_safe(record), ensure_ascii=False, allow_nan=False, separators=(',', ':'))+'\n')
            counts[cam] += 1
        packets = stack.enter_context(closing(iter_synchronized(manifests)))
        for packet in packets:
            associated = associator.process(packet)
            if associated['timestamp_ns'] != packet['timestamp_ns'] or associated['reference_frame_index'] != packet['reference_frame_index']:
                raise ValueError('Association changed the reference capture timeline')
            for cam, row in associated['frames'].items():
                if row is None:
                    continue
                native = row['frame_index']
                if native < counts[cam]:
                    raise ValueError('Association reused a native exposure')
                while counts[cam] <= native:
                    original = next(source[cam], None)
                    if original is None:
                        raise ValueError('Association produced a frame absent from the original stream')
                    replacement = None
                    if original['frame_index'] == native:
                        replacement = {**row, 'multiview_identity': {
                            'applied': True, 'packet_report': associated.get('multiview_identity')}}
                    emit(cam, original, replacement)
        for cam, rows in source.items():
            for row in rows:
                emit(cam, row)
            if counts[cam] != int(by_camera[cam]['frame_count']):
                raise ValueError('Association changed the native camera frame count')
    completed = []
    for cam, original in by_camera.items():
        path = paths[cam]
        path.with_suffix('.partial.jsonl').replace(path)
        meta = copy.deepcopy(original)
        meta.update(frames_path=str(path.resolve()), frames_sha256=_sha(path),
            hand_observed_frame_counts=hands[cam],
            hand_identity_policy='Conservative synchronized cross-view geometric association; original SDK side is evidence, not track identity; no pixel prediction/filling.',
            cross_view_association={'enabled': True, 'source_frames_path': original['frames_path'],
                'source_frames_sha256': proof['source_frames'][cam]['sha256'],
                'association_input': str(proof_path.resolve()),
                'original_sdk_candidates_preserved': True, 'unmatched_exposures_never_used_for_fitting': True})
        write_json(path.parent/'manifest.json', meta)
        completed.append(meta)
    write_json(output_dir/'association_report.json', json_safe(associator.summary()))
    write_json(proof_path, proof)
    write_json(index, completed)
    return completed
