"""Independent hand processes retain the serial optimizer's numerical contract."""
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from ego_hand_pipeline.optimization import WindowOptimizer, make_hand_model
from ego_hand_pipeline.exporting import _project, load_chunk


class ParallelHandsTests(unittest.TestCase):
    def test_real_assets_parallel_matches_serial_with_missing_endpoints(self):
        directory = os.environ.get('EGO_HAND_TEST_ASSETS')
        if not directory:
            self.skipTest('Set EGO_HAND_TEST_ASSETS to optional licensed MANO/profile test assets')
        assets = profiles = Path(directory)
        if not all((profiles/f'{side}.json').is_file() and
                (assets/f'MANO_{side.upper()}.pkl').is_file() for side in ('right', 'left')):
            self.skipTest('Independent real hand assets not installed')
        torch.set_num_threads(1)
        cal = {'K': [[400., 0., 320.], [0., 400., 240.], [0., 0., 1.]],
            'D': [0.]*4, 'projection_kind': 1, 'T_camera_reference': np.eye(4).tolist()}
        observations = {}
        for side in ('right', 'left'):
            model = make_hand_model(side, profiles/f'{side}.json', assets/f'MANO_{side.upper()}.pkl')
            with torch.inference_mode():
                joints = model(torch.zeros((1, 3)), model.prior_pose_mean[None])['joints'][0].numpy()
            observations[side] = {'observed': True, 'hand_detected': True,
                'keypoints': _project(joints+[0., 0., .6], cal).tolist(),
                'point_valid_mask': [True]*21}
        rows = [{'timestamp_ns': i*16666667, 'reference_frame_index': i,
            'frames': {'m02': {'frame_index': i, 'timestamp_ns': i*16666667,
                'hands': observations if 1 <= i < 7 else {}}}} for i in range(8)]
        manifests = [{'camera_id': 'm02', 'resolution': [640, 480],
            'calibration': cal, 'frame_count': len(rows)}]
        options = {'window_frames': 6, 'context_frames': 1, 'iterations': 2,
            'outer_steps': 1, 'smoothing': False, 'threads': 1, 'progress': False,
            'mano_model_paths': {side: str(assets/f'MANO_{side.upper()}.pkl') for side in observations}}
        with tempfile.TemporaryDirectory() as temporary:
            results = []
            for workers in (1, 2):
                optimizer = WindowOptimizer(manifests,
                    {side: profiles/f'{side}.json' for side in observations},
                    {**options, 'hand_workers': workers}, Path(temporary)/str(workers))
                result = optimizer.run(iter(rows))
                self.assertEqual(result['hand_workers'], workers)
                results.append({key: np.concatenate([load_chunk(chunk['path'])[key]
                    for chunk in result['chunks']]) for key in
                    ('theta', 'translation_m', 'joints_reference_m', 'frame_status')})
            for key in results[0]:
                np.testing.assert_allclose(results[0][key], results[1][key],
                    atol=2e-6, rtol=1e-5, equal_nan=True, err_msg=key)
            self.assertTrue(np.isnan(results[1]['joints_reference_m'][[0, 7]]).all())


if __name__ == '__main__':
    unittest.main()
