"""Portable subject registration uses explicit independent hand evidence."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from ego_hand_pipeline.calibration import calibrate_subject


class PortableCalibrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_independent_parameter_profiles_register_without_photos_or_model(self):
        guide = {'hand_parameters': {'right': {'betas': [0.1]*10, 'scale': 1.05},
                                     'left': {'betas': [-0.1]*10, 'scale': .97}}}
        with patch('ego_hand_pipeline.calibration.make_hand_model', side_effect=AssertionError('no model needed')):
            result = calibrate_subject(self.root/'no-photos', 'person01', 'both', guide, self.root)
        self.assertTrue(result['complete'])
        records = {side: json.loads(Path(path).read_text()) for side, path in result['hand_calibrations'].items()}
        self.assertEqual(records['right']['betas'], [0.1]*10)
        self.assertEqual(records['left']['betas'], [-0.1]*10)
        self.assertEqual(records['left']['scale'], .97)
        with self.assertRaises(FileExistsError):
            calibrate_subject(self.root, 'person01', 'both', guide, self.root)
        updated = calibrate_subject(self.root, 'person01', 'both', guide, self.root, overwrite=True)
        self.assertTrue(Path(updated['previous_calibration_backup']).is_dir())

    def test_width_alignment_uses_matching_native_model_and_mm_conversion(self):
        model_path = self.root/'MANO_RIGHT.pkl'; model_path.write_bytes(b'test-asset-identity')
        guide_path = self.root/'parameters.json'
        guide = {'mano_model_paths': {'right': 'MANO_RIGHT.pkl'},
                 'hand_parameters': {'right': {'betas': [0.0]*10, 'mcp_width_mm': 65.0}}}
        guide_path.write_text(json.dumps(guide))
        class Model:
            def __call__(self, root, fingers):
                xyz = torch.zeros((1, 21, 3)); xyz[0, 17, 0] = .05
                return {'joints': xyz}
        with patch('ego_hand_pipeline.calibration.make_hand_model', return_value=Model()) as factory:
            result = calibrate_subject(self.root, 'person01', 'right', guide_path, self.root)
        self.assertEqual(factory.call_args.args[0], 'right')
        self.assertEqual(Path(factory.call_args.args[2]), model_path.resolve())
        record = json.loads(Path(result['hand_calibrations']['right']).read_text())
        self.assertAlmostEqual(record['scale'], 1.3, places=6)
        self.assertEqual(record['target_mcp_width_mm'], 65.)
        self.assertFalse(record['metric_measurement_verified'])

    def test_invalid_or_other_side_values_fail_before_publishing(self):
        cases = [
            {'right': {'betas': [0.]*9, 'scale': 1.}},
            {'right': {'betas': [0.]*10, 'scale': 1., 'mcp_width_mm': 65.}},
            {'right': {'betas': [0.]*10, 'scale': True}},
            {'right': {'betas': [0.]*10, 'scale': 1., 'mirror': True}},
            {'right': {'betas': [0.]*10, 'scale': 1., 'side': 'left'}},
        ]
        for parameters in cases:
            with self.subTest(parameters=parameters), self.assertRaises(ValueError):
                calibrate_subject(self.root, 'person01', 'right', {'hand_parameters': parameters}, self.root)
            self.assertFalse((self.root/'calibration/subjects/person01').exists())


if __name__ == '__main__':
    unittest.main()
