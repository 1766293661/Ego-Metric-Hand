"""The real LEFT asset stays LEFT; its known paired X-basis bug is guarded."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from ego_hand_pipeline.optimization import repair_left_mano_shape_basis, make_hand_model


class ShapeBasisGuardTests(unittest.TestCase):
    def fixture(self):
        rng=np.random.default_rng(18)
        right=rng.normal(0,.005,(12,3,10)).astype(np.float32)
        template=rng.normal(0,.05,(12,3)).astype(np.float32)
        layer=SimpleNamespace(shapedirs=torch.from_numpy(right.copy()),
            v_template=torch.from_numpy((template*np.array([-1.,1.,1.])).astype(np.float32)))
        return layer,{'shapedirs':right,'v_template':template}

    def test_affected_basis_is_fixed_once_without_replacing_other_left_data(self):
        layer,reference=self.fixture()
        original=layer.shapedirs.clone();template=layer.v_template.clone()
        first=repair_left_mano_shape_basis(layer,'/fixture/MANO_LEFT.pkl',right_data=reference)
        self.assertTrue(first['applied'])
        torch.testing.assert_close(layer.shapedirs[:,0],-original[:,0])
        torch.testing.assert_close(layer.shapedirs[:,1:],original[:,1:])
        torch.testing.assert_close(layer.v_template,template)
        fixed=layer.shapedirs.clone()
        second=repair_left_mano_shape_basis(layer,'/fixture/MANO_LEFT.pkl',right_data=reference)
        self.assertFalse(second['applied'])
        self.assertEqual(second['status'],'already_corrected_no_change')
        torch.testing.assert_close(layer.shapedirs,fixed)

    def test_already_fixed_asset_is_not_flipped(self):
        layer,reference=self.fixture()
        layer.shapedirs[:,0].mul_(-1)
        before=layer.shapedirs.clone()
        report=repair_left_mano_shape_basis(layer,'/fixture/MANO_LEFT.pkl',right_data=reference)
        self.assertEqual(report['status'],'already_corrected_no_change')
        self.assertFalse(report['applied'])
        torch.testing.assert_close(layer.shapedirs,before)

    def test_different_paired_basis_or_template_is_never_forcibly_corrected(self):
        for mismatch in ('yz','template','x'):
            with self.subTest(mismatch=mismatch):
                layer,reference=self.fixture()
                if mismatch=='yz':layer.shapedirs[:,1].add_(.02)
                elif mismatch=='template':layer.v_template[:,1].add_(.02)
                else:layer.shapedirs[:,0].add_(.02)
                before=layer.shapedirs.clone()
                report=repair_left_mano_shape_basis(layer,'/fixture/MANO_LEFT.pkl',right_data=reference)
                self.assertFalse(report['applied'])
                torch.testing.assert_close(layer.shapedirs,before)


class RealLeftAssetTests(unittest.TestCase):
    def test_real_left_and_right_forward_finite_with_correct_joint_order_and_own_prior(self):
        directory = os.environ.get('EGO_HAND_TEST_ASSETS')
        if not directory:
            self.skipTest('Set EGO_HAND_TEST_ASSETS to optional licensed MANO test assets')
        folder=Path(directory)
        if not all((folder/f'MANO_{side}.pkl').is_file() for side in ('LEFT','RIGHT')):
            self.skipTest('Licensed MANO pair not installed')
        hashes={side:hashlib.sha256((folder/f'MANO_{side}.pkl').read_bytes()).hexdigest()
                for side in ('LEFT','RIGHT')}
        with tempfile.TemporaryDirectory() as temporary:
            models={}
            for side in ('right','left'):
                path=Path(temporary)/(side+'.json')
                path.write_text(json.dumps({'side':side,'mirror':False,'betas':[1.]*10,'scale':1.}))
                models[side]=make_hand_model(side,path,folder/f'MANO_{side.upper()}.pkl')
                model=models[side]
                with torch.inference_mode():
                    neutral=model(torch.zeros((2,3)),torch.zeros((2,45)),return_vertices=True)
                    posed=model(torch.tensor([[.1,.02,-.04]]),model.prior_pose_mean[None])
                self.assertEqual(tuple(neutral['joints'].shape),(2,21,3))
                self.assertEqual(tuple(neutral['vertices'].shape),(2,778,3))
                self.assertTrue(torch.isfinite(posed['joints']).all())
                self.assertTrue(torch.isfinite(neutral['vertices']).all())
                self.assertTrue(torch.equal(neutral['joints'][:,0],torch.zeros((2,3))))
                self.assertFalse(any(p.requires_grad for p in model.parameters()))
                self.assertEqual(list(model.joint_map.numpy()),[0,13,14,15,16,1,2,3,17,4,5,6,18,10,11,12,19,7,8,9,20])
            left=models['left'];right=models['right']
            metadata=left.model_metadata['shape_basis_compatibility']
            self.assertIn(metadata['status'],('affected_left_x_basis_corrected_in_memory','already_corrected_no_change'))
            np.testing.assert_allclose(left.prior_pose_mean.numpy().reshape(15,3),
                right.prior_pose_mean.numpy().reshape(15,3)*np.array([1.,-1.,-1.]),atol=1e-6)
            with torch.inference_mode():
                lv=left(torch.zeros((1,3)),torch.zeros((1,45)),return_vertices=True)['vertices'].numpy()
                rv=right(torch.zeros((1,3)),torch.zeros((1,45)),return_vertices=True)['vertices'].numpy()
            np.testing.assert_allclose(lv,rv*np.array([-1.,1.,1.]),atol=1e-5,rtol=0)
        for side in ('LEFT','RIGHT'):
            self.assertEqual(hashlib.sha256((folder/f'MANO_{side}.pkl').read_bytes()).hexdigest(),hashes[side])


if __name__=='__main__':unittest.main()
