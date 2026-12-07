"""One-pass timestamp alignment with at most two lightweight rows per camera."""
from __future__ import annotations

from contextlib import ExitStack, closing
import json
import logging
from pathlib import Path

LOG = logging.getLogger(__name__)


def observation_rows(path):
    with Path(path).open(encoding='utf-8') as stream:
        previous = None
        for line in stream:
            row = json.loads(line)
            stamp = row['timestamp_ns']
            if isinstance(stamp, bool) or not isinstance(stamp, int):
                raise ValueError('Capture timestamp must be an integer in nanoseconds')
            if previous is not None and stamp <= previous:
                raise ValueError(f'Nonmonotonic observation timestamps in {path}')
            previous = stamp
            yield row


def iter_synchronized(manifests, *, reference_camera=None, tolerance_ns=2_000_000):
    """Never duplicate a slow-camera observation or carry forward its pixels.

    A nearest native capture is consumed at most once. Nonreference captures
    outside tolerance are dropped. The reference retains every native row.
    """
    if isinstance(tolerance_ns, bool) or not isinstance(tolerance_ns, int) or tolerance_ns < 0:
        raise ValueError('Timestamp tolerance must be a nonnegative integer in nanoseconds')
    by_camera = {m['camera_id']: m for m in manifests}
    if len(by_camera) != len(manifests) or not by_camera:
        raise ValueError('Need unique nonempty camera manifests')
    configured = {m.get('synchronization_reference_camera') for m in manifests
                  if m.get('synchronization_reference_camera') is not None}
    if len(configured) > 1:
        raise ValueError('Camera manifests disagree about capture synchronization reference')
    reference = reference_camera or (next(iter(configured)) if configured else None)
    reference = reference or ('m02' if 'm02' in by_camera else next(iter(by_camera)))
    if reference not in by_camera:
        raise ValueError('Reference camera is not selected')
    # Register close() before the first next(): malformed initial input must
    # close every already-open stream, just as early consumer cancellation does.
    with ExitStack() as stack:
        iterators = {cam: stack.enter_context(closing(observation_rows(m['frames_path'])))
            for cam, m in by_camera.items()}
        pending = {cam: next(iterator, None) for cam, iterator in iterators.items() if cam != reference}
        for row in iterators[reference]:
            stamp = row['timestamp_ns']
            frames = {reference: row}
            for cam, candidate in pending.items():
                iterator = iterators[cam]
                before = None
                # Find the captures immediately bracketing this reference time.
                # Only the latest earlier row can be nearest. This matters when
                # more than one row falls inside the tolerance interval: taking
                # the first qualifying row silently selects an older capture.
                while candidate is not None and candidate['timestamp_ns'] < stamp:
                    before = candidate
                    candidate = next(iterator, None)
                earlier_distance = stamp-before['timestamp_ns'] if before is not None else None
                later_distance = candidate['timestamp_ns']-stamp if candidate is not None else None
                if (earlier_distance is not None and earlier_distance <= tolerance_ns
                        and (later_distance is None or earlier_distance <= later_distance)):
                    # Ties choose the earlier native exposure deterministically.
                    frames[cam] = before
                    pending[cam] = candidate
                elif later_distance is not None and later_distance <= tolerance_ns:
                    frames[cam] = candidate
                    pending[cam] = next(iterator, None)
                else:
                    frames[cam] = None
                    pending[cam] = candidate
            yield {'timestamp_ns': stamp, 'reference_frame_index': row['frame_index'],
                'reference_camera': reference, 'frames': frames}
