"""SO(3), timestamp segmentation, and bounded chunk geometry contracts."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from ego_hand_pipeline.local_rotation_filter import smooth_local_rotations, filter_pose_chunks
from ego_hand_pipeline.exporting import ChunkedResultWriter, load_chunk


class Model:
    betas = torch.zeros(1)

    def __call__(self, root, local):
        xyz = torch.zeros((len(root), 21, 3), dtype=root.dtype)
        xyz[:, 1:16] = local.reshape(-1, 15, 3)*.01
        return {'joints': xyz}


class LocalRotationFilterTests(unittest.TestCase):
    def test_regular_cadence_matches_experiment_and_root_is_exact(self):
        rng = np.random.default_rng(7)
        theta = rng.normal(0, .1, (19, 48)).astype(np.float32)
        times = 1_796_000_000_000_000_000 + np.arange(19, dtype=np.int64)*16_673_000
        actual, report = smooth_local_rotations(theta, times, np.ones(19, bool))
        expected = theta.copy()
        for i in range(19):
            ids = np.arange(max(0, i-3), min(19, i+4))
            base = Rotation.from_rotvec(theta[i, 3:].reshape(15, 3))
            others = Rotation.from_rotvec(theta[ids, 3:].reshape(-1, 3))
            log = (others*Rotation.from_matrix(np.tile(base.as_matrix(), (len(ids), 1, 1))).inv()).as_rotvec().reshape(len(ids),15,3)
            weights = np.exp(-.5*(ids-i)**2);weights /= weights.sum()
            expected[i,3:] = (Rotation.from_rotvec((log*weights[:,None,None]).sum(0))*base).as_rotvec().reshape(45)
        np.testing.assert_array_equal(actual[:, :3], theta[:, :3])
        np.testing.assert_allclose(actual, expected, atol=1e-7)
        self.assertEqual(report['timestamp_cadence_ns'], 16_673_000.)
        json.dumps(report, allow_nan=False)

    def test_pi_branch_averages_rotations_without_zero_flip(self):
        theta = np.zeros((5, 48), np.float64)
        theta[:, 3] = np.radians([178.,179.,-179.,-178.,179.])
        actual, _ = smooth_local_rotations(theta, np.arange(5, dtype=np.int64)*10, np.ones(5,bool))
        angles = Rotation.from_rotvec(actual[:,3:6]).magnitude()
        self.assertTrue(np.all(angles > np.radians(175)))

    def test_nan_and_timestamp_breaks_do_not_mix_segments_or_extrapolate(self):
        theta = np.zeros((12,48), np.float32);theta[6:,3:] = 1.
        theta[5] = np.nan
        times = np.arange(12,dtype=np.int64)*10
        actual, _ = smooth_local_rotations(theta,times,np.isfinite(theta).all(-1))
        np.testing.assert_array_equal(actual[:5],theta[:5]);np.testing.assert_array_equal(actual[5],theta[5])
        np.testing.assert_allclose(actual[6:],theta[6:],atol=1e-7)
        for kind in ('long_gap','duplicate','short_gap','reverse'):
            a=np.zeros((8,48),np.float64);a[4:,3:]=1.
            t=np.arange(8,dtype=np.int64)*10
            if kind=='long_gap':t[4:]+=100
            elif kind=='duplicate':t[4:]-=10
            elif kind=='short_gap':t[4:]-=8
            else:t[4:]-=20
            out, report=smooth_local_rotations(a,t,np.ones(8,bool))
            np.testing.assert_allclose(out,a,atol=1e-7)
            self.assertGreater(report['timestamp_breaks'],0)

    def test_actual_timestamp_offsets_change_weights(self):
        theta=np.zeros((5,48),np.float64);theta[2,3]=.4
        regular=np.array([0,10,20,30,40],np.int64)
        irregular=np.array([0,10,24,34,44],np.int64)
        a,_=smooth_local_rotations(theta,regular,np.ones(5,bool))
        b,_=smooth_local_rotations(theta,irregular,np.ones(5,bool))
        self.assertGreater(abs(a[1,3]-b[1,3]),.005)

    def test_short_segment_and_disabled_are_unchanged(self):
        theta=np.arange(96,dtype=np.float32).reshape(2,48)*.01
        times=np.array([0,10],np.int64)
        out,_=smooth_local_rotations(theta,times,np.ones(2,bool))
        np.testing.assert_array_equal(out,theta)
        out, report=smooth_local_rotations(theta,times,np.ones(2,bool),sigma_frames=0)
        np.testing.assert_array_equal(out,theta);self.assertFalse(report['enabled'])
        for kwargs in ({'window_length':4},{'window_length':1},{'sigma_frames':-1}):
            with self.assertRaises(ValueError):smooth_local_rotations(theta,times,np.ones(2,bool),**kwargs)
        empty, _=smooth_local_rotations(np.empty((0,48),np.float32),np.empty(0,np.int64),np.empty(0,bool))
        self.assertEqual(empty.shape,(0,48))

    def test_chunked_result_preserves_all_measurements_and_geometry(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);n=23;model=Model();rng=np.random.default_rng(4)
            theta=rng.normal(0,.1,(n,1,48)).astype(np.float32);theta[8]=np.nan
            status=np.ones((n,1),np.uint8);status[8]=0
            wrist=np.tile(np.array([.1,.2,.5],np.float32),(n,1,1));wrist[8]=np.nan
            times=1_796_000_000_000_000_000+np.arange(n,dtype=np.int64)*16_673_000
            xyz=np.full((n,1,21,3),np.nan,np.float32);good=status[:,0]>0
            t=torch.as_tensor(theta[good,0]);xyz[good,0]=model(t[:,:3],t[:,3:])['joints'].numpy()+wrist[good,0,None]
            data={'timestamps_ns':times,'reference_frame_indices':np.arange(n),'frame_indices':np.arange(n)[:,None],
                  'theta':theta,'translation_m':wrist,'frame_status':status,'joints_reference_m':xyz,
                  'keypoints_2d':rng.normal(size=(n,1,1,21,2)).astype(np.float32),
                  'point_valid_mask':rng.random((n,1,1,21))>.2,'observation_weight':rng.random((n,1,1,21)).astype(np.float32)}
            writer=ChunkedResultWriter(root/'source',['m02'],['right'])
            for start in range(0,n,5):writer.write({k:v[start:start+5]for k,v in data.items()})
            manifest=writer.finish();manifest['hand_assets']={'proof':'unchanged'}
            result=filter_pose_chunks(manifest,root/'output',{'right':model})
            chunks=[load_chunk(row['path'])for row in result['chunks']]
            arrays={k:np.concatenate([c[k]for c in chunks])for k in chunks[0]}
            expected,_=smooth_local_rotations(theta[:,0],times,good)
            np.testing.assert_allclose(arrays['theta'][:,0],expected,equal_nan=True,atol=1e-7)
            for key in data:
                if key not in ('theta','joints_reference_m'):np.testing.assert_array_equal(arrays[key],data[key])
            np.testing.assert_array_equal(arrays['theta'][:,:,:3],theta[:,:,:3])
            t=torch.as_tensor(arrays['theta'][good,0]);wanted=model(t[:,:3],t[:,3:])['joints'].numpy()+wrist[good,0,None]
            np.testing.assert_array_equal(arrays['joints_reference_m'][good,0],wanted)
            np.testing.assert_array_equal(arrays['joints_reference_m'][good,0,0],xyz[good,0,0])
            self.assertEqual(result['hand_assets'],manifest['hand_assets'])
            self.assertLessEqual(result['local_rotation_filter_report']['maximum_buffered_pose_frames'],11)
            self.assertFalse(result['local_rotation_filter_report']['full_mesh_evaluated'])
            self.assertTrue((root/'output/final/manifest.json').exists())
            with self.assertRaises(FileExistsError):filter_pose_chunks(manifest,root/'output',{'right':model})


if __name__=='__main__':unittest.main()
