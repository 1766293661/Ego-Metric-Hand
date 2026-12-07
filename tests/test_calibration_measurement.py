"""Planar metric geometry, including diagonal rulers and missing MCPs."""
import unittest

import numpy as np

from ego_hand_pipeline.calibration_measurement import (
    aggregate_widths, derive_mcp_width, fit_plane_homography,
    measure_mcp_widths, project_to_plane)


class MeasurementTests(unittest.TestCase):
    def ruler(self):
        plane = np.asarray([[x, y] for y in (25.4, 127., 254., 381.) for x in (0., 28.)])
        # A translated, rotated/slanted and perspective-distorted camera view.
        forward = np.asarray([[6., 1.5, 400.], [-1.2, 5., 200.], [.0002, .0003, 1.]])
        homogeneous = np.c_[plane, np.ones(len(plane))]@forward.T
        image = homogeneous[:, :2]/homogeneous[:, 2:]
        return plane, image, forward

    def test_slanted_ruler_recovers_independent_metric_points_and_width(self):
        plane, image, forward = self.ruler()
        H = fit_plane_homography(image, plane)
        metric_hand = np.c_[np.linspace(60., 140., 21), np.linspace(100., 180., 21)]
        metric_hand[5], metric_hand[17] = [80., 150.], [150., 150.]
        homogeneous = np.c_[metric_hand, np.ones(21)]@forward.T
        pixels = homogeneous[:, :2]/homogeneous[:, 2:]
        np.testing.assert_allclose(project_to_plane(H, pixels), metric_hand, atol=2e-4, rtol=0)
        np.testing.assert_allclose(project_to_plane(H*1e-20, pixels), metric_hand, atol=2e-4, rtol=0)
        self.assertAlmostEqual(derive_mcp_width(H, pixels, np.ones(21, bool)), 70., delta=2e-4)

    def test_collinear_duplicate_or_nonfinite_guides_rejected(self):
        for image, metric in (([[0, 0], [1, 0], [2, 0], [3, 0]], [[0, 0], [1, 0], [1, 1], [0, 1]]),
                ([[0, 0], [1, 0], [1, 1], [0, 1]], [[0, 0], [1, 0], [2, 0], [3, 0]]),
                ([[0, 0], [1, 0], [1, 1], [0, 0]], [[0, 0], [1, 0], [1, 1], [0, 1]]),
                ([[0, 0], [1, 0], [2, 0], [0, 1]], [[0, 0], [2, 0], [4, 0], [0, 2]]),
                ([[0, 0], [1, 0], [1, float('nan')], [0, 1]], [[0, 0], [1, 0], [1, 1], [0, 1]])):
            with self.subTest(image=image), self.assertRaises(ValueError):
                fit_plane_homography(image, metric)

    def test_horizon_crossing_and_missing_joint_cannot_become_metric_anchor(self):
        H = np.asarray([[1., 0., 0.], [0., 1., 0.], [1., 0., -1.]])
        with self.assertRaisesRegex(ValueError, 'horizon'):
            project_to_plane(H, [[0., 0.], [2., 0.]])
        points = np.zeros((21, 2))
        valid = np.ones(21, bool)
        valid[17] = False
        self.assertIsNone(derive_mcp_width(np.eye(3), points, valid))

    def test_median_and_provisional_flag_are_preserved(self):
        result = aggregate_widths([{'image': 'a', 'width_mm': 70.}, {'image': 'b', 'width_mm': 71.}, {'image': 'bad', 'width_mm': 200.}])
        self.assertEqual(result['median_mm'], 71.)
        plane, image, _ = self.ruler()
        points = np.zeros((21, 2))
        points[5], points[17] = image[0], image[1]
        frames = [{'file': 'sample.jpg', 'hands': {'right': {'detected': True,
            'keypoints': points, 'point_valid_mask': np.ones(21, bool)}}}]
        geometry = {'sample.jpg': {'manually_reviewed': True, 'image_points': image,
            'plane_points_mm': plane, 'ruler_width_mm': 28., 'width_assumption_pending_confirmation': True}}
        result = measure_mcp_widths(frames, geometry, ('right',))['right']
        self.assertTrue(result['width_assumption_pending_confirmation'])
        self.assertAlmostEqual(result['median_mm'], 28., delta=1e-4)


if __name__ == '__main__':
    unittest.main()
