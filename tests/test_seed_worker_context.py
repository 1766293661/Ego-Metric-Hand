"""A worker's independent pose initialization cannot change committed context."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ego_hand_pipeline.optimization import _fit_prepared_window


class SeedWorkerContextTests(unittest.TestCase):
    def test_seed_runs_in_fit_worker_and_restores_committed_context(self):
        theta = np.arange(4*48, dtype=np.float32).reshape(4, 48)/100
        wrist = np.array([[0., 0., .6]]*4, np.float32)
        points = np.ones((4, 3, 21, 2), np.float32)
        data = {'timestamps_ns': np.arange(4)*16666667,
            'keypoints': points, 'initial_theta': theta,
            'initial_translation_m': wrist,
            'fixed_seed_context_mask': np.array([True, False, False, False]),
            'articulated_seed_options': {'iterations': 10,
                'mode': 'triangulated', 'pixel_loss': 'l2'}}
        received = {}
        def fit(prepared, model, **kwargs):
            received.update(prepared)
            return {'theta': prepared['initial_theta']}
        legacy = SimpleNamespace(multiview_masks=lambda *args: (None, np.ones(4, bool), None),
            fit_multiview_sequence=fit)
        with patch('ego_hand_pipeline.optimization._legacy', return_value=(legacy, None, None, None)), \
                patch('ego_hand_pipeline.articulated_seed.initialize_articulated',
                    return_value=(theta+1, wrist+.01, {'accepted_frames': 4})) as seed:
            result = _fit_prepared_window(data, object(), SimpleNamespace())
        self.assertEqual(seed.call_args.kwargs['mode'], 'triangulated')
        np.testing.assert_array_equal(received['initial_theta'][0], theta[0])
        np.testing.assert_array_equal(received['initial_translation_m'][0], wrist[0])
        np.testing.assert_array_equal(received['initial_theta'][1:], theta[1:]+1)
        np.testing.assert_array_equal(data['initial_theta'], theta)
        np.testing.assert_array_equal(received['keypoints'], points)
        self.assertEqual(result['articulated_initialization_report']['accepted_frames'], 4)


if __name__ == '__main__':
    unittest.main()
