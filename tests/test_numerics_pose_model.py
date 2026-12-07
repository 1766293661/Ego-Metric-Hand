"""Run with .venv/Scripts/python.exe -m unittest test_pose_model -v."""

import unittest
import os
from pathlib import Path

import cv2
import numpy as np
import torch

from ego_hand_pipeline.legacy.pose_model import (FixedShapeMANO, axis_angle_to_matrix,
                        project_equidistant, rotation_chordal_temporal_loss)


class CameraGeometryTests(unittest.TestCase):
    def setUp(self):
        self.K = np.array([[522.05, 0., 800.85], [0., 521.93, 598.46], [0., 0., 1.]])
        self.D = np.array([.2324, -.0156, -.0221, .00675])

    def test_projection_matches_opencv_with_extrinsics_and_axis(self):
        rng = np.random.default_rng(72)
        points = rng.normal(size=(100, 3)) * [.4, .3, .1] + [0, 0, 1.3]
        points = np.vstack([points, [0., 0., 1.], [1e-12, -1e-12, .7]])
        for rotation_vector, translation in [(np.zeros(3), np.zeros(3)),
                                             (np.array([.13, -.2, .04]), np.array([-.075, .003, .01]))]:
            rotation = cv2.Rodrigues(rotation_vector)[0]
            expected = cv2.fisheye.projectPoints(points.reshape(-1, 1, 3),
                                                 rotation_vector, translation, self.K, self.D)[0][:, 0]
            actual = project_equidistant(torch.tensor(points), torch.tensor(self.K),
                                        torch.tensor(self.D), torch.tensor(rotation),
                                        torch.tensor(translation)).numpy()
            np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=1e-11)

    def test_batched_intrinsics_and_skew(self):
        points = np.array([[[.1, .2, .8], [0., 0., 1.]],
                           [[-.2, .1, 1.2], [.3, -.1, .7]]])
        cameras = np.stack([self.K, self.K.copy()])
        cameras[0, 0, 1] = 1.7
        cameras[1, 0, 0] = 389.
        distortion = np.stack([self.D, self.D * .2])
        got = project_equidistant(torch.tensor(points), torch.tensor(cameras), torch.tensor(distortion))
        for i in range(2):
            alpha = cameras[i, 0, 1] / cameras[i, 0, 0]
            expected = cv2.fisheye.projectPoints(points[i].reshape(-1, 1, 3), np.zeros(3),
                                                 np.zeros(3), cameras[i], distortion[i], alpha=alpha)[0][:, 0]
            np.testing.assert_allclose(got[i].numpy(), expected, atol=1e-9)

    def test_projection_gradcheck_and_exact_axis_gradient(self):
        points = torch.tensor([[0., 0., 1.], [.02, -.03, .7], [.3, .2, 1.4]],
                              dtype=torch.double, requires_grad=True)
        K = torch.tensor(self.K, requires_grad=True)
        D = torch.tensor(self.D, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(project_equidistant, (points, K, D),
                                                eps=1e-6, atol=2e-5, rtol=1e-4))
        loss = project_equidistant(points, K, D).sum()
        grad = torch.autograd.grad(loss, points)[0]
        self.assertTrue(torch.isfinite(grad).all())
        np.testing.assert_allclose(grad[0].numpy(), [self.K[0, 0], self.K[1, 1], 0], atol=1e-9)

    def test_invalid_depth_is_exposed_and_finite(self):
        p = torch.tensor([[.1, .2, -1.], [0., 0., 0.]], dtype=torch.double, requires_grad=True)
        uv, depth = project_equidistant(p, self.K, self.D, return_depth=True)
        self.assertTrue(torch.isfinite(uv).all())
        self.assertTrue((depth <= 0).all())
        uv.sum().backward()
        self.assertTrue(torch.isfinite(p.grad).all())

    def test_zero_rotations_and_equivalent_angle_temporal_loss(self):
        axis = torch.zeros((2, 3), dtype=torch.double, requires_grad=True)
        rotation = axis_angle_to_matrix(axis)
        np.testing.assert_allclose(rotation.detach().numpy(), np.broadcast_to(np.eye(3), (2, 3, 3)))
        self.assertTrue(torch.autograd.gradcheck(axis_angle_to_matrix, (axis,), atol=1e-7))
        rotation.square().sum().backward()
        self.assertTrue(torch.isfinite(axis.grad).all())
        equivalent = torch.tensor([[0., 0., 0.], [0., 0., 2*np.pi]], dtype=torch.double)
        self.assertLess(rotation_chordal_temporal_loss(equivalent).item(), 1e-25)


class FixedManoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        directory = os.environ.get('EGO_HAND_TEST_ASSETS')
        if not directory:
            raise unittest.SkipTest('Set EGO_HAND_TEST_ASSETS to optional licensed MANO/profile test assets')
        directory = Path(directory)
        profile, model = directory/'right.json', directory/'MANO_RIGHT.pkl'
        if not profile.is_file() or not model.is_file():
            raise unittest.SkipTest('Optional right.json and MANO_RIGHT.pkl are not installed')
        cls.model = FixedShapeMANO(profile, model, dtype=torch.double)

    def test_fixed_beta_scale_and_neutral_anchor(self):
        model = self.model
        self.assertEqual(list(model.parameters()), [])
        self.assertFalse(model.betas.requires_grad)
        self.assertFalse(model.scale.requires_grad)
        result = model(torch.zeros((1, 3), dtype=torch.double),
                       torch.zeros((1, 45), dtype=torch.double), return_vertices=True)
        self.assertEqual(result['joints'].shape, (1, 21, 3))
        self.assertEqual(result['vertices'].shape, (1, 778, 3))
        np.testing.assert_array_equal(result['joints'][:, 0].detach().numpy(), 0)
        width_mm = torch.linalg.vector_norm(result['joints'][0, 5]-result['joints'][0, 17])*1000
        self.assertTrue(torch.isfinite(width_mm))
        self.assertGreater(width_mm.item(), 20.)
        self.assertLess(width_mm.item(), 150.)

    def test_gradient_finite_at_zero_and_real_shape_gradient(self):
        root = torch.zeros((2, 3), dtype=torch.double, requires_grad=True)
        fingers = torch.zeros((2, 45), dtype=torch.double, requires_grad=True)
        j = self.model(root, fingers)['joints']
        # Non-symmetric target avoids an accidental zero gradient test.
        weight = torch.linspace(.1, 1.7, j.numel(), dtype=torch.double).reshape_as(j)
        (j*weight).sum().backward()
        self.assertTrue(torch.isfinite(root.grad).all())
        self.assertTrue(torch.isfinite(fingers.grad).all())
        self.assertGreater(root.grad.abs().max().item(), .01)
        self.assertGreater(fingers.grad.abs().max().item(), .001)

    def test_mano_small_pose_parameter_gradcheck(self):
        probe = torch.linspace(-.08, .12, 6, dtype=torch.double, requires_grad=True)

        def selected_joints(values):
            fingers = torch.cat([values[3:], torch.zeros(42, dtype=torch.double)]).reshape(1, 45)
            return self.model(values[:3].reshape(1, 3), fingers)['joints'][:, [4, 8, 12]]

        self.assertTrue(torch.autograd.gradcheck(selected_joints, (probe,),
                                                eps=1e-6, atol=1e-6, rtol=1e-4))

    def test_native_statistical_prior_and_component_reconstruction(self):
        m = self.model
        coefficient = torch.linspace(-.4, .4, 45, dtype=torch.double)
        pose = m.prior_pose_mean + coefficient @ m.prior_components
        recovered = m.pca_pose_coefficients(pose)
        torch.testing.assert_close(recovered, coefficient, atol=1e-12, rtol=1e-10)
        self.assertLess(m.mano_pose_prior(m.prior_pose_mean).item(), 1e-25)
        self.assertGreater(m.mano_pose_prior(torch.zeros(45, dtype=torch.double)).item(), .01)

    def test_nonzero_pose_matches_existing_rotation_matrix_layer(self):
        # Independent path: smplx.MANOLayer + rotation matrices, the same
        # convention used by the pre-existing WiLoR wrapper and scale pipeline.
        import smplx
        m = self.model
        direct = smplx.MANOLayer(model_path=m.mano_model_path, is_rhand=True,
                                 use_pca=False, num_pca_comps=45,
                                 flat_hand_mean=True, dtype=torch.double)
        root = torch.tensor([[.05, -.12, .2]], dtype=torch.double)
        fingers = torch.linspace(-.25, .5, 45, dtype=torch.double).reshape(1, 45)
        expected = direct(betas=m.betas, global_orient=axis_angle_to_matrix(root).unsqueeze(1),
                          hand_pose=axis_angle_to_matrix(fingers.reshape(1, 15, 3)))
        landmarks = torch.cat([expected.joints, expected.vertices[:, m.tip_vertex_indices]], dim=1)
        landmarks = landmarks[:, m.joint_map]
        expected_joints = m.scale*(landmarks-landmarks[:, :1])
        actual = m(root, fingers)['joints']
        torch.testing.assert_close(actual, expected_joints, atol=1e-8, rtol=1e-6)


if __name__ == '__main__':
    unittest.main()
