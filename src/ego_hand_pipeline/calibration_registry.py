"""Resolve person-specific hand calibration without duplicating MANO assets.

The registry stores ``calibration/subjects/<subject_id>/<side>.json``. An
explicit path can point elsewhere, but its declared subject and hand must
still match the request. This module reads JSON only; it creates no folders
or models and never changes a calibration file.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
from typing import Any, Mapping, Sequence


_SUBJECT_ID = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]*', flags=re.ASCII)
_WINDOWS_DEVICES = {'CON', 'PRN', 'AUX', 'NUL'} | {
    f'{kind}{number}' for kind in ('COM', 'LPT') for number in range(1, 10)}
_SIDES = {'right', 'left'}


def validate_subject_id(subject_id: str) -> str:
    """Return an unchanged safe ASCII identifier, suitable for one directory."""
    if (not isinstance(subject_id, str) or not _SUBJECT_ID.fullmatch(subject_id)
            or '..' in subject_id or subject_id.endswith('.')
            or subject_id.split('.', 1)[0].upper() in _WINDOWS_DEVICES):
        raise ValueError('subject_id must start with an ASCII letter/digit and contain only letters, digits, _, - or single dots; parent segments, path separators and reserved device names are forbidden')
    return subject_id


def _sides(selected_hands: Sequence[str] | str) -> tuple[str, ...]:
    if isinstance(selected_hands, str):
        sides = ('right', 'left') if selected_hands == 'both' else (selected_hands,)
    else:
        sides = tuple(selected_hands)
    if not sides or set(sides)-_SIDES or len(set(sides)) != len(sides):
        raise ValueError('Select unique right and/or left hand calibrations')
    return sides


def validate_subject_calibrations(paths: Mapping[str, str | Path],
                                  subject_id: str) -> dict[str, dict[str, Any]]:
    """Read and validate identity/side; shape/model checks remain downstream.

    Every file must explicitly declare the requested nonempty ``subject_id``
    and its physical side. A right-hand calibration cannot be reused as left
    or shared between two sides. No missing left asset is synthesized.
    """
    subject_id = validate_subject_id(subject_id)
    _sides(tuple(paths))
    resolved = {}
    for side, value in paths.items():
        if not isinstance(value, (str, Path)) or not str(value).strip():
            raise ValueError(f'{side}: calibration path must be nonempty')
        path = Path(value).resolve()
        if not path.is_file():
            raise FileNotFoundError(f'{subject_id}/{side}: hand calibration is missing: {path}')
        for previous_side, previous_path in resolved.items():
            if os.path.samefile(path, previous_path):
                raise ValueError(f'{subject_id}: {previous_side} and {side} require separate calibration files')
        resolved[side] = path
    result = {}
    for side, path in resolved.items():
        try:
            value = json.loads(path.read_text(encoding='utf-8'))
        except json.JSONDecodeError as exc:
            raise ValueError(f'{side}: invalid calibration JSON at {path}: {exc.msg}') from exc
        if not isinstance(value, dict):
            raise ValueError(f'{side}: hand calibration JSON must be an object: {path}')
        declared = value.get('subject_id')
        if not isinstance(declared, str) or not declared.strip():
            raise ValueError(f'{side}: calibration must declare a nonempty subject_id: {path}')
        if declared != subject_id:
            raise ValueError(f'{side}: calibration subject_id={declared!r} differs from requested {subject_id!r}: {path}')
        if value.get('side') != side:
            raise ValueError(f'{subject_id}/{side}: calibration declares side={value.get("side")!r}; use its own physical-hand calibration')
        if value.get('mirror', False):
            raise ValueError(f'{subject_id}/{side}: mirrored calibration cannot replace a physical-hand calibration')
        result[side] = value
    return result


def resolve_hand_calibrations(subject_id: str, selected_hands: Sequence[str] | str,
                              explicit_paths: Mapping[str, str | Path] | None,
                              project_root: str | Path) -> dict[str, str]:
    """Resolve explicit paths first, then this person's side-specific registry.

    Relative explicit paths are relative to ``project_root``. Returned paths
    are absolute and validated. Optional ``subject.json`` is descriptive
    metadata; it cannot substitute for either hand's beta/scale JSON.
    """
    subject_id = validate_subject_id(subject_id)
    sides = _sides(selected_hands)
    explicit_paths = dict(explicit_paths or {})
    if set(explicit_paths)-_SIDES:
        raise ValueError('Explicit hand calibration keys must be right or left')
    root = Path(project_root).resolve()
    paths = {}
    for side in sides:
        if side in explicit_paths:
            value = explicit_paths[side]
            if not isinstance(value, (str, Path)) or not str(value).strip():
                raise ValueError(f'{side}: explicit calibration path must be nonempty')
            path = Path(value)
            if not path.is_absolute():
                path = root/path
        else:
            path = root/'calibration/subjects'/subject_id/(side+'.json')
        paths[side] = str(path.resolve())
    validate_subject_calibrations(paths, subject_id)
    return paths
