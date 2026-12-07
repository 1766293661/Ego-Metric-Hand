"""A calibration belongs to exactly one person and one physical hand."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from ego_hand_pipeline.calibration_registry import (
    resolve_hand_calibrations, validate_subject_calibrations, validate_subject_id)


class CalibrationRegistryTests(unittest.TestCase):
    def make(self, root, subject, side, *, path=None, declared_subject=None):
        path = Path(path) if path is not None else Path(root)/'calibration/subjects'/subject/(side+'.json')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({'subject_id': declared_subject or subject,
            'side': side, 'mirror': False, 'betas': [0.]*10, 'scale': 1.}), encoding='utf-8')
        return path

    def test_two_people_resolve_their_own_right_hand_files(self):
        with tempfile.TemporaryDirectory() as root:
            a = self.make(root, 'operator-A', 'right')
            b = self.make(root, 'operator-B', 'right')
            self.assertEqual(resolve_hand_calibrations('operator-A', ('right',), {}, root), {'right': str(a.resolve())})
            self.assertEqual(resolve_hand_calibrations('operator-B', 'right', None, root), {'right': str(b.resolve())})

    def test_both_hands_require_two_same_subject_side_specific_files(self):
        with tempfile.TemporaryDirectory() as root:
            self.make(root, 'operator01', 'right')
            self.make(root, 'operator01', 'left')
            result = resolve_hand_calibrations('operator01', ('right', 'left'), {}, root)
            self.assertEqual(set(result), {'right', 'left'})
            payload = validate_subject_calibrations(result, 'operator01')
            self.assertEqual(payload['left']['side'], 'left')

    def test_subject_mismatch_is_rejected_even_for_explicit_custom_path(self):
        with tempfile.TemporaryDirectory() as root:
            other = self.make(root, 'operator-B', 'right')
            with self.assertRaisesRegex(ValueError, 'differs from requested'):
                resolve_hand_calibrations('operator-A', ('right',), {'right': other}, root)

    def test_missing_left_is_not_replaced_by_right_or_optional_subject_metadata(self):
        with tempfile.TemporaryDirectory() as root:
            right = self.make(root, 'operator01', 'right')
            (right.parent/'subject.json').write_text('{"name":"Operator01"}', encoding='utf-8')
            with self.assertRaisesRegex(FileNotFoundError, 'operator01/left'):
                resolve_hand_calibrations('operator01', 'both', {}, root)
            self.assertFalse((right.parent/'left.json').exists())

    def test_explicit_path_precedes_registry_and_relative_path_uses_project_root(self):
        with tempfile.TemporaryDirectory() as root:
            default = self.make(root, 'operator01', 'right')
            custom = self.make(root, 'operator01', 'right', path=Path(root)/'custom/checked.json')
            before = default.read_bytes()
            result = resolve_hand_calibrations('operator01', 'right', {'right': 'custom/checked.json'}, root)
            self.assertEqual(result, {'right': str(custom.resolve())})
            self.assertEqual(default.read_bytes(), before)

    def test_shared_calibration_file_is_not_a_two_hand_calibration(self):
        with tempfile.TemporaryDirectory() as root:
            path = self.make(root, 'operator01', 'right')
            with self.assertRaisesRegex(ValueError, 'separate calibration files'):
                validate_subject_calibrations({'right': path, 'left': path}, 'operator01')

    def test_wrong_side_and_missing_subject_are_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            path = self.make(root, 'operator01', 'right')
            with self.assertRaisesRegex(ValueError, 'declares side'):
                validate_subject_calibrations({'left': path}, 'operator01')
            value = json.loads(path.read_text(encoding='utf-8'))
            del value['subject_id']
            path.write_text(json.dumps(value), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'nonempty subject_id'):
                validate_subject_calibrations({'right': path}, 'operator01')

    def test_path_traversal_and_invalid_subject_ids_are_rejected_without_creating_folders(self):
        with tempfile.TemporaryDirectory() as root:
            for value in ('', '.', '..', '../other', r'a\b', '/absolute', 'a..b', 'with space', '中文', 'CON', 'LPT1.json', 'trailing.'):
                with self.subTest(value=value), self.assertRaises(ValueError):
                    resolve_hand_calibrations(value, 'right', {}, root)
            self.assertFalse((Path(root)/'calibration').exists())
            self.assertEqual(validate_subject_id('ego-test-operator-01'), 'ego-test-operator-01')


if __name__ == '__main__':
    unittest.main()
