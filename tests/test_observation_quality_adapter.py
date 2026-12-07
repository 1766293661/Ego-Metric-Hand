"""Geometric reliability can reject real pixels but cannot manufacture them."""
import unittest
import numpy as np
from ego_hand_pipeline.legacy.optimizer_observations import observation_inputs
from ego_hand_pipeline.legacy.optimize_multiview import MultiviewConfig


class QualityAdapterTests(unittest.TestCase):
    def fixture(self):
        return {'keypoints': np.ones((3, 3, 21, 2))*40.,
            'scores': np.ones((3, 3, 21)), 'resolution': np.ones((3, 2))*100,
            'timestamps_ns': np.arange(3)*16666667}

    def test_quality_rejects_bad_view_without_rewriting_pixels_or_scores(self):
        data = self.fixture(); pixels = data['keypoints'].copy(); scores = data['scores'].copy()
        quality = np.ones((3, 3, 21)); quality[:, 2] = 0; quality[:, 1] = .5
        data['observation_weight'] = quality
        inputs = observation_inputs(data, MultiviewConfig())
        self.assertFalse(inputs.input_mask[:, 2].any())
        np.testing.assert_array_equal(inputs.weights[:, 1], .5)
        np.testing.assert_array_equal(data['keypoints'], pixels)
        np.testing.assert_array_equal(data['scores'], scores)
        self.assertTrue(inputs.usable.all())

    def test_quality_cannot_fill_missing_or_accept_invalid_weights(self):
        data = self.fixture(); data['keypoints'][1, :, 4] = np.nan
        data['observation_weight'] = np.ones((3, 3, 21))
        self.assertFalse(observation_inputs(data, MultiviewConfig()).input_mask[1, :, 4].any())
        for value in (-1., 2., float('nan')):
            data['observation_weight'][0, 0, 0] = value
            with self.assertRaisesRegex(ValueError, 'observation_weight'):
                observation_inputs(data, MultiviewConfig())


if __name__ == '__main__': unittest.main()
