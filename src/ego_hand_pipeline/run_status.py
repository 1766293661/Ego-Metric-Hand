"""Read-only run monitoring and small, nonessential stage progress snapshots.

All snapshots live in the private recording cache. Reporting failures must
never invalidate observations, fitted poses or videos.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
import math
import os
from pathlib import Path
import re
import sys
import time

LOG = logging.getLogger(__name__)


def write_pipeline_status(work, *, stage, label=None, completed=0, total=None,
                          duration_s=None, details=None, status='running'):
    try:
        folder = Path(work)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder/'pipeline_status.json'
        pending = folder/f'.pipeline_status.{os.getpid()}.tmp'
        elapsed = max(0., float(duration_s)) if duration_s is not None else None
        done = max(0, int(completed))
        size = max(0, int(total)) if total is not None else None
        if status == 'complete' and size is None:
            done, size = 1, 1
        fps = done/elapsed if elapsed is not None and elapsed > 0 and done else None
        remaining = max(0, size-done)/fps if size is not None and fps else None
        value = {'schema': 'ego-pipeline-progress/v1', 'stage': stage,
            'label': label or stage, 'status': status, 'completed': done,
            'total': size, 'fps': fps, 'eta_seconds': remaining,
            'elapsed_s': elapsed, 'details': details or {}, 'pid': os.getpid(),
            'updated_at': datetime.now(timezone.utc).isoformat(), 'updated_at_unix': time.time()}
        pending.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding='utf-8')
        for attempt in range(4):
            try:
                pending.replace(path)
                return
            except PermissionError:
                if attempt == 3:
                    raise
                time.sleep(.005)
    except (OSError, ValueError, TypeError) as exc:
        LOG.warning('Progress snapshot unavailable; processing continues: %s', exc)


def _read(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def _tail(path, length=65536):
    try:
        with Path(path).open('rb') as stream:
            stream.seek(0, 2)
            stream.seek(max(0, stream.tell()-length))
            return stream.read().decode('utf-8', errors='replace')
    except OSError:
        return ''


def _snapshot(stage, label, completed=0, total=None, *, elapsed=None, details=None, status='running', updated=0.):
    fps = completed/elapsed if elapsed and elapsed > 0 and completed else None
    return {'stage': stage, 'label': label, 'status': status, 'completed': completed,
        'total': total, 'fps': fps,
        'eta_seconds': max(0, total-completed)/fps if total is not None and fps else None,
        'elapsed_s': elapsed, 'details': details or {}, 'updated_at_unix': updated,
        'updated_at': datetime.fromtimestamp(updated, timezone.utc).isoformat() if updated else None}


def collect_recording_status(work, public_dir):
    """Support already-running older workers as well as explicit stage status.

    Reads tiny progress JSON files and a bounded tail of the recording log;
    does not open videos, parse landmark streams or modify any run artifact.
    """
    work, public_dir = Path(work), Path(public_dir)
    current = _read(work/'pipeline_status.json')
    if current and current.get('stage') not in ('starting', 'extract'):
        return current
    manifests = _read(work/'camera_manifests.json')
    progress = {}
    for path in (work/'observations').glob('*/progress.json'):
        row = _read(path)
        if row and isinstance(row.get('frames_processed'), int):
            progress[path.parent.name] = row
    if progress and (not manifests or not all(row.get('complete', False) for row in progress.values())):
        # Different cameras can have different rates and frame counts. Sum
        # real native frames rather than comparing their frame indices.
        count = sum(row['frames_processed'] for row in progress.values())
        totals = [row.get('total_frames') for row in progress.values()]
        total = sum(totals) if all(isinstance(n, int) and n > 0 for n in totals) else None
        elapsed = max((row.get('elapsed_s', 0) for row in progress.values()), default=0)
        updated = max((path.stat().st_mtime for path in (work/'observations').glob('*/progress.json')), default=0)
        return _snapshot('extract', '2D extraction', count, total, elapsed=elapsed,
            details={'cameras': progress}, updated=updated)
    result = _read(work/'result/manifest.json')
    summary = _read(work/'run_summary.json')
    if summary and summary.get('complete') and summary.get('stage') in ('all', 'export'):
        return _snapshot('done', 'Complete', 1, 1, status='complete')
    if result:
        return _snapshot('export', 'Video export', details={'stage_detail': 'Mesh, encoding or verification'})
    if manifests:
        reference = next((row for row in manifests if row.get('camera_id') == 'm02'), manifests[0])
        total = reference.get('frame_count')
        text = _tail(public_dir/(public_dir.name+'.log'))
        counts = re.findall(r'Fitted[^\r\n]*?total\s*(\d+)', text)
        count = int(counts[-1]) if counts else 0
        stage = 'smooth' if total and count >= total else 'optimize'
        result = _snapshot(stage, '3D smoothing' if stage == 'smooth' else 'MANO fitting', count, total)
        # Already-running older workers do not publish stage JSON. Their
        # committed-window log is sufficient for a short moving-rate estimate.
        matches = re.findall(r'(?m)^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3})[^\r\n]*Fitted[^\r\n]*?total\s*(\d+)', text)
        samples = [(datetime.strptime(stamp, '%Y-%m-%d %H:%M:%S,%f'), int(n)) for stamp, n in matches[-6:]]
        if stage == 'optimize' and len(samples) >= 2:
            seconds = (samples[-1][0]-samples[0][0]).total_seconds()
            advanced = samples[-1][1]-samples[0][1]
            if seconds > 0 and advanced > 0:
                result['fps'] = advanced/seconds
                result['eta_seconds'] = max(0, total-count)/result['fps'] if total else None
        return result
    if current:
        return current
    return _snapshot('queued', 'Queued', status='queued')


def _clock(seconds):
    if seconds is None or not math.isfinite(seconds):
        return '--:--'
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f'{hours:02d}:{minutes:02d}:{seconds:02d}' if hours else f'{minutes:02d}:{seconds:02d}'


def status_text(row):
    done, total = row.get('completed', 0), row.get('total')
    counts = f'{done}/{total} ({100*done/total:.1f}%)' if total else str(done)
    fps = row.get('fps')
    unit = 'video/s' if row.get('stage') == 'verify' else 'frame/s'
    speed = f' {fps:.1f} {unit}' if fps and row.get('status') != 'complete' else ''
    eta = f' ETA {_clock(row.get("eta_seconds"))}' if fps and total else ''
    details = row.get('details') or {}
    cameras = []
    camera_details = details.get('cameras', {})
    for cam, item in sorted(camera_details.items() if isinstance(camera_details, dict) else []):
        n = item.get('total_frames')
        cameras.append(f'{cam} {item["frames_processed"]}/{n or "?"}')
    for cam, count in sorted(details.get('camera_frames', {}).items()):
        cameras.append(f'{cam} {count}')
    suffix = ' | '+', '.join(cameras) if cameras else ''
    return f'{row.get("label", row.get("stage", "?"))}: {counts}{speed}{eta}{suffix}'


def monitor_runs(project_root, config, *, once=False, interval=.5, max_frames=None):
    """Attach to an existing batch without launching or modifying its workers."""
    from tqdm import tqdm
    root = Path(project_root)/'.cache/runs'/config.subject_id
    mapping = _read(root/'recording_mapping.json')
    if not mapping or not mapping.get('recordings'):
        raise FileNotFoundError(f'No existing recording status found: {root}')
    ids = [row['recording_id'] for row in mapping['recordings']]
    from .run_layout import resolve_work_cache
    entries = [(ego, resolve_work_cache(project_root, config, ego, max_frames),
        Path(config.output_dir)/ego) for ego in ids]
    summary = _read(root/'batch_summary.json') or {}
    failures = {row.get('recording_id'): row for row in summary.get('recordings', []) if not row.get('complete')}
    if once:
        for ego, work, public in entries:
            row = collect_recording_status(work, public)
            if ego in failures:
                row = {**row, 'label': 'Failed', 'status': 'failed'}
            sys.stdout.write(f'{ego}  {status_text(row)}\n')
        sys.stdout.flush()
        return 0
    bars = {ego: tqdm(total=None, desc=ego, position=i+1, unit='frame',
        dynamic_ncols=True, ascii=True, leave=True,
        bar_format='{desc} |{bar}| {postfix}') for i, (ego, _, _) in enumerate(entries)}
    overall = tqdm(total=len(entries), desc='Recordings', position=0, unit='recording',
        dynamic_ncols=True, ascii=True, leave=True)
    try:
        while True:
            terminal = 0
            summary = _read(root/'batch_summary.json') or {}
            failures = {row.get('recording_id') for row in summary.get('recordings', []) if not row.get('complete')}
            for ego, work, public in entries:
                row = collect_recording_status(work, public)
                if ego in failures:
                    row = {**row, 'label': 'Failed', 'status': 'failed'}
                bar = bars[ego]
                bar.set_description_str(f'{ego} {row["label"]}', refresh=False)
                bar.total = row.get('total')
                bar.n = row.get('completed', 0)
                bar.set_postfix_str(status_text(row), refresh=False)
                bar.refresh()
                terminal += int(row.get('status') in ('complete', 'failed'))
            overall.n = terminal
            overall.refresh()
            if terminal == len(entries) or summary.get('complete'):
                return int(bool(failures))
            time.sleep(max(.1, min(interval, 5.)))
    except KeyboardInterrupt:
        tqdm.write('Status monitor stopped; annotation processes continue.')
        return 0
    finally:
        overall.close()
        for bar in bars.values():
            bar.close()
