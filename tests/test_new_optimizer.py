"""Small geometric regressions for the streaming optimizer/export contract."""
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np
import torch
from torch import nn

from ego_hand_pipeline.optimization import WindowOptimizer, validate_hand_assets, _camera_arrays
from ego_hand_pipeline.exporting import (ChunkedResultWriter, complete_pose_chunks,
    load_chunk, render_overlays, view_hand_intervals, _project)


class ToyHand(nn.Module):
    """A fixed metric hand with differentiable wrist/root and finger motion."""
    def __init__(self):
        super().__init__()
        self.register_buffer('betas', torch.zeros((1, 10)))
        self.register_buffer('scale', torch.tensor(1.))
        self.register_buffer('prior_pose_mean', torch.zeros(45))
        base = torch.zeros((21, 3))
        for finger in range(5):
            for joint in range(4):
                index = finger*4+joint+1
                base[index] = torch.tensor([(.024*(finger-2)), .025+.018*joint, .002*joint])
        self.register_buffer('base', base)

    def forward(self, global_orient, hand_pose):
        from ego_hand_pipeline.legacy.pose_model import axis_angle_to_matrix
        xyz = self.base[None].expand(len(global_orient), -1, -1).clone()
        xyz[:, 1:, 2] += hand_pose[:, :1]*.01
        return {'joints': xyz@axis_angle_to_matrix(global_orient).transpose(-1, -2)}

    def standardized_pose_coefficients(self, hand_pose):
        return hand_pose


def cameras(kind=1, size=(160, 120)):
    return [{'camera_id': 'm02', 'resolution': list(size), 'reference_frame': 'physical m02',
        'calibration': {'K': [[140., 0, size[0]/2], [0, 140., size[1]/2], [0, 0, 1]],
            'D': [0.]*4, 'distortion': [0.]*4, 'projection_kind': kind,
            'T_camera_reference': np.eye(4).tolist()}, 'frame_count': 36}]


def packets(n=36):
    model = ToyHand()
    xyz = model(torch.zeros((1, 3)), torch.zeros((1, 45)))['joints'].numpy()[0]+[0., 0., .6]
    pixels = _project(xyz, cameras()[0]['calibration'])
    for i in range(n):
        hand = {'keypoints': pixels.tolist(), 'point_valid_mask': [True]*21}
        yield {'timestamp_ns': i*16_666_667, 'reference_frame_index': i,
            'frames': {'m02': {'timestamp_ns': i*16_666_667, 'frame_index': i,
                'hands': {'right': hand} if i in (2, 3, n-6, n-5) else {}}}}


class StreamingOptimizerTests(unittest.TestCase):
    def test_monocular_custom_camera_uses_scale_prior_without_claiming_triangulation(self):
        with tempfile.TemporaryDirectory() as temporary:
            metadata = cameras()[0]
            metadata['camera_id'] = 'wrist_camera'
            metadata['calibration']['reference_camera'] = 'wrist_camera'
            metadata['frame_count'] = 8
            rows = list(packets(8))
            for row in rows:
                row['frames']['wrist_camera'] = row['frames'].pop('m02')
            optimizer = WindowOptimizer([metadata], {'right': 'test-only'},
                {'iterations': 2, 'outer_steps': 1, 'smoothing': False, 'threads': 1,
                 'progress': False}, temporary, model_factory=lambda *args: ToyHand())
            result = optimizer.run(iter(rows))
            self.assertEqual(result['frames'], 8)
            self.assertEqual(result['reference_camera'], 'wrist_camera')
            self.assertEqual(result['coordinate_frame'], 'wrist_camera')
            self.assertTrue(any('Monocular metric depth' in note for note in result['limitations']))
            for report in result['initialization_reports']:
                self.assertEqual(report['triangulated_palm_points'], 0)
                self.assertEqual(report['input_mode'], 'mono')
                self.assertGreater(report['translation_frames'], 0)
                self.assertTrue(report['fixed_beta_scale_unchanged'])

    def test_bounded_windows_preserve_missing_pixels_and_complete_long_interior_pose(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            optimizer = WindowOptimizer(cameras(), {'right': 'test-only-calibration'},
                {'window_frames': 8, 'context_frames': 2, 'iterations': 2,
                 'outer_steps': 1, 'smoothing': False, 'threads': 1}, output,
                model_factory=lambda *args: ToyHand())
            result = optimizer.run(packets())
            self.assertLessEqual(result['maximum_buffered_packets'], 10)
            self.assertEqual(result['frames'], 36)
            self.assertFalse(result['endpoint_extrapolation'])
            chunks = [load_chunk(row['path']) for row in result['chunks']]
            states = np.concatenate([chunk['frame_status'] for chunk in chunks])[:, 0]
            np.testing.assert_array_equal(states[:2], [0, 0])
            self.assertTrue((states[2:32] > 0).all())
            self.assertFalse(states[32:].any())
            points = np.concatenate([chunk['keypoints_2d'] for chunk in chunks])
            self.assertTrue(np.isnan(points[4:30]).all())
            theta = np.concatenate([chunk['theta'] for chunk in chunks])
            joints = np.concatenate([chunk['joints_reference_m'] for chunk in chunks])
            wrist = np.concatenate([chunk['translation_m'] for chunk in chunks])
            self.assertTrue(np.isnan(joints[[0, 1, 32, 35]]).all())
            np.testing.assert_allclose(joints[2:32, 0, 0], wrist[2:32, 0], atol=1e-7)
            with torch.inference_mode():
                p = torch.as_tensor(theta[2:32, 0])
                expected = ToyHand()(p[:, :3], p[:, 3:])['joints'].numpy()+wrist[2:32, 0, None]
            np.testing.assert_allclose(joints[2:32, 0], expected, atol=1e-7)
            rows = [json.loads(line) for line in Path(result['jsonl_path']).read_text().splitlines()]
            self.assertIsNone(rows[0]['hands']['right']['theta'][0])
            self.assertTrue(rows[10]['hands']['right']['is_interpolated'])
            self.assertIsNone(rows[10]['hands']['right']['observed_2d']['m02'][0][0])

    def test_projection_kind_zero_D_fisheye_differs_from_pinhole(self):
        xyz = np.tile([.2, .15, .4], (21, 1))
        a, b = cameras(0)[0]['calibration'], cameras(1)[0]['calibration']
        fisheye = _project(xyz, a)
        pinhole = _project(xyz, b)
        expected = cv2.projectPoints(xyz, np.zeros(3), np.zeros(3), np.asarray(b['K']), np.zeros(4))[0].reshape(21, 2)
        np.testing.assert_allclose(pinhole, expected, atol=1e-10)
        self.assertGreater(float(np.max(np.abs(fisheye-pinhole))), 5.)

    def test_real_left_requires_independent_calibration_and_left_asset_before_packets(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            calibration = root/'right.json'
            calibration.write_text(json.dumps({'side': 'right', 'betas': [0.]*10, 'scale': 1.}))
            with self.assertRaisesRegex(ValueError, 'side=left'):
                validate_hand_assets('left', calibration, root/'MANO_LEFT.pkl')
            calibration.write_text(json.dumps({'side': 'left', 'betas': [0.]*10, 'scale': 1.}))
            with self.assertRaisesRegex(FileNotFoundError, 'MANO_LEFT'):
                WindowOptimizer(cameras(), {'left': calibration},
                    {'mano_model_paths': {'left': str(root/'MANO_LEFT.pkl')}}, root/'out')

    def test_duplicate_native_frame_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            optimizer = WindowOptimizer(cameras(), {'right': 'test'}, {'smoothing': False}, temporary,
                model_factory=lambda *args: ToyHand())
            rows = list(packets(8))
            rows[1]['frames']['m02']['frame_index'] = 0
            with self.assertRaisesRegex(ValueError, 'reused'):
                optimizer.run(rows)

    def test_no_hand_anchors_produces_only_nan_geometry(self):
        with tempfile.TemporaryDirectory() as temporary:
            rows=list(packets(8))
            for row in rows:
                row['frames']['m02']['hands']={}
            optimizer=WindowOptimizer(cameras(),{'right':'test'},
                {'smoothing':True,'progress':False},temporary,model_factory=lambda *args:ToyHand())
            result=optimizer.run(rows)
            for item in result['chunks']:
                data=load_chunk(item['path'])
                self.assertFalse(data['frame_status'].any())
                self.assertTrue(np.isnan(data['theta']).all())
                self.assertTrue(np.isnan(data['joints_reference_m']).all())

    def test_camera_model_validation_prevents_double_distortion(self):
        meta = cameras()[0]
        meta['calibration']['distortion'][0] = .1
        with self.assertRaisesRegex(ValueError, 'zero distortion'):
            _camera_arrays({'m02': meta})

    def test_raw_brown_is_rejected_instead_of_interpreted_as_equidistant(self):
        for coefficients in ([.1, .01, 0., 0.], [.1, .01, 0., 0., .001]):
            meta=cameras(0)[0]
            meta['calibration'].update(distortion_model='brown_conrady',distortion=coefficients)
            with self.assertRaisesRegex(ValueError,'enable calibrated image undistortion'):
                _camera_arrays({'m02':meta})
            with self.assertRaisesRegex(ValueError,'Brown-Conrady'):
                _project(np.tile([.1,.1,.6],(21,1)),meta['calibration'])


class CompactInterpolationAndOverlayTests(unittest.TestCase):
    def observations(self, root, cam, supports, *, weak_tail=False):
        path=root/f'{cam}_observations.jsonl'
        with path.open('w',encoding='utf-8') as stream:
            for i in range(7):
                hand={'detected':True,'observed':True,'predicted':False,
                    'keypoints':[[80.,60.]]*21,'point_valid_mask':[True]*21}
                if weak_tail and i==0:
                    hand['point_valid_mask']=[True]*5+[False]*16
                elif weak_tail and i==6:
                    hand['predicted']=True
                elif i not in supports:
                    hand=None
                stream.write(json.dumps({'frame_index':i,'timestamp_ns':149000000+i*33333333,
                    'hands':{'right':hand} if hand is not None else {}})+'\n')
        return str(path)

    def raw(self, root):
        n = 7
        writer = ChunkedResultWriter(root/'raw', ['m02'], ['right'])
        theta = np.full((n, 1, 48), np.nan, np.float32)
        wrist = np.full((n, 1, 3), np.nan, np.float32)
        theta[1, 0] = 0; theta[5, 0] = 0
        theta[1, 0, 2] = np.deg2rad(179); theta[5, 0, 2] = np.deg2rad(-179)
        wrist[[1, 5], 0] = [0., 0., .6]
        states = np.zeros((n, 1), np.uint8); states[[1, 5]] = 1
        arrays = {'timestamps_ns': np.arange(n, dtype=np.int64)*16_666_667,
            'frame_indices': np.arange(n)[:, None], 'reference_frame_indices': np.arange(n),
            'theta': theta, 'translation_m': wrist, 'frame_status': states,
            'observed_hand_mask': states > 0,
            'keypoints_2d': np.full((n, 1, 1, 21, 2), np.nan, np.float32),
            'point_valid_mask': np.zeros((n, 1, 1, 21), bool),
            'joints_reference_m': np.full((n, 1, 21, 3), np.nan, np.float32)}
        writer.write(arrays)
        return writer.finish()

    def test_slerp_chooses_short_arc_and_leaves_both_endpoints_nan(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            result = complete_pose_chunks(self.raw(root), root, {'right': ToyHand()},
                _camera_arrays({'m02': cameras()[0]}), smoothing=False, chunk_frames=3)
            theta = np.concatenate([load_chunk(x['path'])['theta'] for x in result['chunks']])
            self.assertGreater(abs(float(theta[3, 0, 2])), 3.1)
            self.assertTrue(np.isnan(theta[[0, 6]]).all())

    def test_already_dense_anchors_do_not_call_slerp_with_empty_queries(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            raw=self.raw(root)
            data=load_chunk(raw['chunks'][0]['path'])
            data['theta'][1:6,0]=0.
            data['translation_m'][1:6,0]=[0.,0.,.6]
            data['frame_status'][1:6,0]=1
            np.savez_compressed(raw['chunks'][0]['path'],**data)
            result=complete_pose_chunks(raw,root,{'right':ToyHand()},
                _camera_arrays({'m02':cameras()[0]}),smoothing=False,chunk_frames=3)
            self.assertEqual(result['interpolated_frames_per_hand']['right'],0)

    def test_sg_preserves_fixed_geometry_wrist_and_native_overlay_dimensions(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            result = complete_pose_chunks(self.raw(root), root, {'right': ToyHand()},
                _camera_arrays({'m02': cameras()[0]}), smoothing=True, chunk_frames=3,
                context_frames=2, recovery_iterations=1)
            model = ToyHand()
            for row in result['chunks']:
                data = load_chunk(row['path'])
                valid = data['frame_status'][:, 0] > 0
                if valid.any():
                    theta = torch.as_tensor(data['theta'][valid, 0])
                    expected = model(theta[:, :3], theta[:, 3:])['joints'].numpy()+data['translation_m'][valid, 0, None]
                    np.testing.assert_allclose(data['joints_reference_m'][valid, 0], expected, atol=1e-7)
            video = root/'source.mp4'
            out = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'mp4v'), 30., (160, 120))
            for _ in range(9):
                out.write(np.full((120, 160, 3), 150, np.uint8))
            out.release()
            meta = cameras()[0]; meta.update(source_video=str(video), frame_count=7, fps=30.)
            meta['frames_path']=self.observations(root,'m02',{1,5})
            result.update(camera_ids=['m02'], camera_manifests={'m02': meta})
            render = render_overlays(result, [meta], output_dir=root/'videos', progress=False)
            self.assertTrue(render['all_frames_decoded'])
            self.assertEqual({row['kind'] for row in render['videos']}, {'2d', 'joint'})
            by_kind={row['kind']:row for row in render['videos']}
            self.assertEqual(by_kind['joint']['resolution'], [160, 120])
            self.assertEqual(by_kind['joint']['frames'], 7)
            self.assertEqual(by_kind['joint']['pose_draws'], 5)
            self.assertEqual(by_kind['2d']['pose_draws'], 2)
            self.assertTrue((root/'videos/videos_2d.mp4').is_file())
            self.assertTrue((root/'videos/videos_joint.mp4').is_file())

    def test_other_camera_pose_cannot_create_ghost_in_an_empty_view(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            result=complete_pose_chunks(self.raw(root),root,{'right':ToyHand()},
                _camera_arrays({'m02':cameras()[0]}),smoothing=False,chunk_frames=3)
            for item in result['chunks']:
                data=load_chunk(item['path'])
                data['frame_indices']=np.tile(data['frame_indices'],(1,2))
                np.savez_compressed(item['path'],**data)
            video=root/'source.mp4'
            writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'mp4v'),30.,(160,120))
            for _ in range(7):
                writer.write(np.full((120,160,3),150,np.uint8))
            writer.release()
            manifests=[]
            for cam,support in (('m01',set()),('m02',{2,4})):
                meta=cameras()[0]
                meta.update(camera_id=cam,source_video=str(video),frame_count=7,fps=30.,
                    frames_path=self.observations(root,cam,support,weak_tail=cam=='m02'))
                manifests.append(meta)
            result['camera_ids']=['m01','m02']
            result['reference_camera']='m02'
            rendered=render_overlays(result,manifests,output_dir=root/'videos',progress=False)
            self.assertEqual({row['camera_id'] for row in rendered['videos']},{'m02'})
            by_kind={row['kind']:row for row in rendered['videos']}
            seen=by_kind['joint']
            # The weak leading frame still contains five genuine2D points;
            # it must be shown by2D even though it cannot open the3D interval.
            self.assertEqual(by_kind['2d']['pose_draws'],3)
            self.assertEqual(seen['pose_draws'],3)
            interval=seen['view_hand_intervals']['right']
            self.assertEqual((interval['first_frame_index'],interval['last_frame_index']),(2,4))
            self.assertEqual(interval['first_timestamp_ns'],149000000+2*33333333)
            self.assertEqual(interval['last_timestamp_ns'],149000000+4*33333333)
            self.assertEqual(interval['observed_frames'],2)
            self.assertEqual(seen['frames'],7)
            # Explicitly displaying the empty view cannot borrow an adjacent
            # camera's fitted skeleton or synthesize detector observations.
            empty_render=render_overlays(result,manifests,output_dir=root/'empty',
                progress=False,display_camera_id='m01',export_preprocessed=False)
            empty_by_kind={row['kind']:row for row in empty_render['videos']}
            empty=empty_by_kind['joint']
            self.assertEqual(empty['pose_draws'],0)
            self.assertIsNone(empty['view_hand_intervals']['right']['first_frame_index'])
            self.assertEqual(empty_by_kind['2d']['pose_draws'],0)

    def test_overlay_interval_rejects_reversed_timestamp_or_native_id(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            path=self.observations(root,'m02',{1,5})
            rows=[json.loads(line) for line in Path(path).read_text().splitlines()]
            rows[3]['timestamp_ns']=rows[2]['timestamp_ns']
            Path(path).write_text('\n'.join(json.dumps(row) for row in rows)+'\n')
            with self.assertRaisesRegex(ValueError,'increasing native frame IDs and timestamps'):
                view_hand_intervals({'frames_path':path,'resolution':[160,120],'frame_count':7},['right'])


if __name__ == '__main__':
    unittest.main()
