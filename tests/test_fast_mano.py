"""Real LEFT/RIGHT joint and pose-gradient equivalence with the full mesh."""
from pathlib import Path
import os
import unittest

import numpy as np
import torch

from ego_hand_pipeline.fast_mano import enable_fast_joint_forward, disable_fast_joint_forward
from ego_hand_pipeline.optimization import make_hand_model


ROOT = Path(__file__).resolve().parents[1]


def real_model(side):
    directory = os.environ.get('EGO_HAND_TEST_ASSETS')
    if not directory:
        raise unittest.SkipTest('Set EGO_HAND_TEST_ASSETS to optional licensed MANO/profile test assets')
    calibration = Path(directory)/f'{side}.json'
    asset = Path(directory)/f'MANO_{side.upper()}.pkl'
    if not calibration.is_file() or not asset.is_file():
        raise unittest.SkipTest('Independent calibrated MANO side asset is not installed')
    return disable_fast_joint_forward(make_hand_model(side, calibration, asset))


class FastManoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def compare(self, side, dtype):
        model = real_model(side).to(dtype=dtype)
        generator = torch.Generator().manual_seed(7654)
        theta = torch.randn((7, 48), generator=generator, dtype=dtype)*.4
        theta[:, 3:] += model.prior_pose_mean
        theta[0] = 0.
        weights = torch.randn((7, 21, 3), generator=generator, dtype=dtype)
        baseline_pose = theta.clone().requires_grad_()
        baseline = model(baseline_pose[:, :3], baseline_pose[:, 3:])['joints']
        baseline_gradient = torch.autograd.grad((baseline*weights).sum()+baseline.square().sum(), baseline_pose)[0]
        prior_before = model.standardized_pose_coefficients(theta[:, 3:]).clone()
        beta_before, scale_before = model.betas.clone(), model.scale.clone()
        enable_fast_joint_forward(model)
        enable_fast_joint_forward(model)
        fast_pose = theta.clone().requires_grad_()
        fast = model(fast_pose[:, :3], fast_pose[:, 3:])['joints']
        fast_gradient = torch.autograd.grad((fast*weights).sum()+fast.square().sum(), fast_pose)[0]
        atol, rtol = (7e-8, 3e-5) if dtype == torch.float32 else (2e-15, 3e-12)
        torch.testing.assert_close(fast, baseline, atol=atol, rtol=rtol)
        torch.testing.assert_close(fast_gradient, baseline_gradient, atol=atol*3, rtol=rtol*3)
        torch.testing.assert_close(model.standardized_pose_coefficients(theta[:, 3:]), prior_before, atol=0, rtol=0)
        self.assertTrue(torch.equal(model.betas, beta_before))
        self.assertTrue(torch.equal(model.scale, scale_before))
        self.assertTrue(torch.equal(fast[:, 0], torch.zeros_like(fast[:, 0])))
        self.assertTrue(torch.isfinite(fast_gradient).all())
        self.assertFalse(any(parameter.requires_grad for parameter in model.parameters()))
        self.assertEqual(model._fixed_joint_layer.tip_pose_basis.shape, (135, 15))
        # Vertex requests use the unchanged original full-mesh implementation.
        full = model(theta[:, :3], theta[:, 3:], return_vertices=True)
        torch.testing.assert_close(full['joints'], baseline.detach(), atol=0, rtol=0)
        self.assertEqual(full['vertices'].shape, (7, 778, 3))
        disable_fast_joint_forward(model)
        restored = model(theta[:, :3], theta[:, 3:])['joints']
        torch.testing.assert_close(restored, baseline.detach(), atol=0, rtol=0)

    def test_real_right_float32_joints_and_gradients(self):
        self.compare('right', torch.float32)

    def test_real_left_float32_joints_and_gradients(self):
        self.compare('left', torch.float32)

    def test_real_right_float64_joints_and_gradients(self):
        self.compare('right', torch.float64)

    def test_real_left_float64_joints_and_gradients(self):
        self.compare('left', torch.float64)

    def test_cache_refreshes_after_dtype_change_and_fixed_shape_edit(self):
        model = enable_fast_joint_forward(real_model('left'))
        model.double()
        with torch.no_grad():
            model.betas.add_(.03)
        theta = torch.linspace(-.4, .5, 48, dtype=torch.float64)[None]
        fast = model(theta[:, :3], theta[:, 3:])['joints']
        original = model._full_mesh_forward(theta[:, :3], theta[:, 3:])['joints']
        torch.testing.assert_close(fast, original, atol=2e-15, rtol=3e-12)

    def test_fit_loss_and_pose_translation_gradients_match(self):
        from ego_hand_pipeline.legacy.optimize_multiview import MultiviewConfig, multiview_loss, project_views
        model = real_model('right').double()
        dtype = torch.float64
        generator = torch.Generator().manual_seed(847)
        theta = torch.randn((5, 48), generator=generator, dtype=dtype)*.1
        theta[:, 3:] += model.prior_pose_mean
        translation = torch.tensor([[.03, .1, .6]], dtype=dtype).repeat(5, 1)
        translation[:, 0] += torch.arange(5)*.002
        k = torch.tensor([[[600., 0., 800.], [0., 600., 600.], [0., 0., 1.]]], dtype=dtype).repeat(3, 1, 1)
        d = torch.zeros((3, 4), dtype=dtype)
        r = torch.eye(3, dtype=dtype).repeat(3, 1, 1)
        camera_t = torch.tensor([[-.075, 0., 0.], [0., 0., 0.], [-.035, .001, 0.]], dtype=dtype)
        with torch.no_grad():
            target = project_views(model(theta[:, :3], theta[:, 3:])['joints']+translation[:, None],
                k, d, r, camera_t, projection_kind=[1, 1, 1])+torch.randn((5, 3, 21, 2), generator=generator, dtype=dtype)*.4
        weights = torch.ones((5, 3, 21), dtype=dtype)
        times = torch.arange(5, dtype=dtype)/60
        eligible = torch.ones(5, dtype=torch.bool)
        config = MultiviewConfig()
        def evaluate():
            a, b = theta.clone().requires_grad_(), translation.clone().requires_grad_()
            loss, _ = multiview_loss(a, b, target, weights, times, eligible, model,
                k, d, r, camera_t, config, projection_kind=[1, 1, 1])
            gradients = torch.autograd.grad(loss, (a, b))
            return loss.detach(), gradients
        loss_a, gradients_a = evaluate()
        enable_fast_joint_forward(model)
        loss_b, gradients_b = evaluate()
        torch.testing.assert_close(loss_a, loss_b, atol=1e-11, rtol=1e-12)
        for a, b in zip(gradients_a, gradients_b):
            torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-11)


if __name__ == '__main__':
    unittest.main()
