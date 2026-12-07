"""Chunked pose export and a second sequential image pass for overlays."""
from __future__ import annotations

import json
import hashlib
import logging
from contextlib import ExitStack
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from typing import Mapping

import cv2
import numpy as np
import torch

LOGGER = logging.getLogger(__name__)
EDGES = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(0,9),(9,10),
         (10,11),(11,12),(0,13),(13,14),(14,15),(15,16),(0,17),(17,18),(18,19),(19,20)]
MESH_OPACITY = .85


def _write_pipeline_status(work, **fields):
    """Progress telemetry must never interrupt fitting or video export."""
    try:
        from .run_status import write_pipeline_status
    except ImportError as error:
        LOGGER.warning('Could not update pipeline progress: %s', error)
        return
    write_pipeline_status(work, **fields)


def _safe(value):
    if isinstance(value, np.ndarray):
        return _safe(value.tolist())
    if isinstance(value, (list, tuple)):
        return [_safe(x) for x in value]
    if isinstance(value, dict):
        return {str(k): _safe(v) for k, v in value.items()}
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def load_chunk(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in archive.files}


class ChunkedResultWriter:
    def __init__(self, output_dir, cameras, sides):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.cameras, self.sides = tuple(cameras), tuple(sides)
        self.count, self.chunks = 0, []
        self.jsonl = self.output_dir/'poses.jsonl'
        if self.jsonl.exists() or (self.output_dir/'manifest.json').exists():
            raise FileExistsError(f'Result directory already contains a run: {self.output_dir}')
        self.jsonl.touch()

    def write(self, arrays):
        n = len(arrays['timestamps_ns'])
        if not n:
            return
        path = self.output_dir/f'poses_{len(self.chunks):06d}.npz'
        np.savez_compressed(path, **arrays)
        self.chunks.append({'path': str(path.resolve()), 'start': self.count, 'frames': n})
        with self.jsonl.open('a', encoding='utf-8') as stream:
            for i in range(n):
                row = {'timestamp_ns': int(arrays['timestamps_ns'][i]),
                    'reference_frame_index': int(arrays['reference_frame_indices'][i]),
                    'camera_frame_indices': {cam: int(arrays['frame_indices'][i, v]) for v, cam in enumerate(self.cameras)},
                    'hands': {}}
                if 'camera_timestamps_ns' in arrays:
                    row['camera_timestamps_ns'] = {cam: int(arrays['camera_timestamps_ns'][i, v])
                        for v, cam in enumerate(self.cameras)}
                for h, side in enumerate(self.sides):
                    status = int(arrays['frame_status'][i, h])
                    row['hands'][side] = {'frame_status': status, 'is_interpolated': status == 2,
                        'theta': arrays['theta'][i, h], 'translation_m': arrays['translation_m'][i, h],
                        'joints_reference_m': arrays['joints_reference_m'][i, h],
                        'observed_2d': {cam: arrays['keypoints_2d'][i, v, h] for v, cam in enumerate(self.cameras)},
                        'point_valid_mask': {cam: arrays['point_valid_mask'][i, v, h] for v, cam in enumerate(self.cameras)}}
                    for name in ('optimizer_inlier_mask', 'optimizer_excluded_mask', 'observation_weight', 'camera_quality'):
                        if name in arrays:
                            row['hands'][side][name] = {cam: arrays[name][i, v, h]
                                for v, cam in enumerate(self.cameras)}
                stream.write(json.dumps(_safe(row), separators=(',', ':'), allow_nan=False)+'\n')
        self.count += n

    def finish(self):
        manifest = {'schema': 'ego-hand-chunked-pose/v1', 'frames': self.count,
            'camera_ids': list(self.cameras), 'hand_sides': list(self.sides),
            'chunks': self.chunks, 'jsonl_path': str(self.jsonl.resolve()),
            'frame_status_semantics': {'0': 'unsupported endpoint;3D null/NaN',
                '1': 'current-image landmark-supported MANO fit',
                '2': 'interior3D interpolation; never measured2D'},
            'coordinate_unit': 'm'}
        (self.output_dir/'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
        return manifest


def _evaluate_model(model, theta, translation, valid):
    xyz = np.full((len(theta), 21, 3), np.nan, np.float32)
    good = np.flatnonzero(valid)
    if len(good):
        with torch.inference_mode():
            t = torch.as_tensor(theta[good], dtype=model.betas.dtype, device=model.betas.device)
            xyz[good] = model(t[:, :3], t[:, 3:])['joints'].cpu().numpy()+translation[good, None]
    return xyz


def complete_pose_chunks(raw, output_dir, models, geometry, *, smoothing=True,
                         smoothing_window=11, recovery_iterations=60,
                         chunk_frames=48, context_frames=8):
    """Interpolate long INTERNAL gaps from compact disk poses, never pixels.

    Translation splines see all valid3D anchors on disk. Each of16rotations
    uses SO(3) SLERP. Evaluation and SG/geometry recovery are chunked, with
    overlap, so no image or entire sequence of3D joints is needed in memory.
    """
    from scipy.interpolate import CubicSpline
    from scipy.spatial.transform import Rotation, Slerp
    from .legacy.final_pose_filter import filter_final_pose
    output_dir = Path(output_dir)
    status_work, status_started = output_dir.parent, time.monotonic()
    disk = output_dir/'compact_pose_arrays'
    disk.mkdir(parents=True, exist_ok=True)
    n, hands = int(raw['frames']), len(raw['hand_sides'])
    _write_pipeline_status(status_work, stage='smooth', completed=0, total=n,
        label='3D smoothing', duration_s=0.)
    writer = ChunkedResultWriter(output_dir/'final', raw['camera_ids'], raw['hand_sides'])
    if not n:
        result = writer.finish()
        result.update(interpolation='No observations', smoothing_applied=False)
        _write_pipeline_status(status_work, stage='smooth', completed=0, total=0,
            label='3D smoothing', duration_s=time.monotonic()-status_started)
        return result
    def mmap(name, dtype, shape):
        return np.lib.format.open_memmap(disk/f'{name}.npy', mode='w+', dtype=dtype, shape=shape)
    times = mmap('timestamps_ns', np.int64, (n,))
    theta = mmap('theta', np.float32, (n, hands, 48)); theta[:] = np.nan
    translation = mmap('translation_m', np.float32, (n, hands, 3)); translation[:] = np.nan
    status = mmap('frame_status', np.uint8, (n, hands)); status[:] = 0
    for row in raw['chunks']:
        data = load_chunk(row['path']); begin, end = row['start'], row['start']+row['frames']
        times[begin:end] = data['timestamps_ns']
        theta[begin:end], translation[begin:end] = data['theta'], data['translation_m']
        status[begin:end] = data['frame_status']
    seconds = (np.asarray(times, np.int64)-int(times[0]))*1e-9
    interpolation_counts = {}
    unresolved_counts = {}
    for h, side in enumerate(raw['hand_sides']):
        anchors = np.flatnonzero((status[:, h] == 1) & np.isfinite(theta[:, h]).all(-1)
            & np.isfinite(translation[:, h]).all(-1))
        interpolation_counts[side] = 0
        unresolved_counts[side] = 0
        if len(anchors) < 2:
            continue
        spline = CubicSpline(seconds[anchors], np.asarray(translation[anchors, h]), axis=0,
            bc_type='natural', extrapolate=False)
        for begin in range(int(anchors[0]), int(anchors[-1])+1, chunk_frames):
            ids = np.arange(begin, min(int(anchors[-1])+1, begin+chunk_frames))
            missing = ids[status[ids, h] != 1]
            if len(missing):
                translation[missing, h] = spline(seconds[missing])
        for joint in range(16):
            rotation = Slerp(seconds[anchors], Rotation.from_rotvec(np.asarray(theta[anchors, h, joint*3:(joint+1)*3])))
            for begin in range(int(anchors[0]), int(anchors[-1])+1, chunk_frames):
                ids = np.arange(begin, min(int(anchors[-1])+1, begin+chunk_frames))
                missing = ids[status[ids, h] != 1]
                if len(missing):
                    theta[missing, h, joint*3:(joint+1)*3] = rotation(seconds[missing]).as_rotvec()
        interior = np.arange(int(anchors[0]), int(anchors[-1])+1)
        missing = interior[status[interior, h] != 1]
        # Cubic overshoot is reported as unavailable rather than silently
        # clipped into a physically unsupported depth.
        finite = np.isfinite(theta[missing, h]).all(-1) & np.isfinite(translation[missing, h]).all(-1)
        finite &= translation[missing, h, 2] > .08
        status[missing[finite], h] = 2
        interpolation_counts[side] = int(finite.sum())
        unresolved_counts[side] = int((~finite).sum())
        if unresolved_counts[side]:
            LOGGER.warning('%s: %dinterior spline poses crossed the depth bound and remain unsupported',
                side, unresolved_counts[side])
        invalid = status[:, h] == 0
        theta[invalid, h] = np.nan; translation[invalid, h] = np.nan
    # Read any range of small observation chunks without a whole-sequence
    # index or video pixels; emitted raw chunks already bound these arrays.
    def read_range(begin, end):
        pieces = []
        for row in raw['chunks']:
            a, b = row['start'], row['start']+row['frames']
            if a < end and b > begin:
                data = load_chunk(row['path'])
                pieces.append({k: v[max(begin, a)-a:min(end, b)-a] for k, v in data.items()})
        return {k: np.concatenate([piece[k] for piece in pieces]) for k in pieces[0]}
    smoothing_reports = []
    smoothing_context = max(context_frames, smoothing_window//2)
    for begin in range(0, n, chunk_frames):
        end = min(n, begin+chunk_frames)
        a, b = max(0, begin-smoothing_context), min(n, end+smoothing_context)
        output = read_range(begin, end)
        output['theta'] = np.asarray(theta[begin:end]).copy()
        output['translation_m'] = np.asarray(translation[begin:end]).copy()
        output['frame_status'] = np.asarray(status[begin:end]).copy()
        all_xyz = []
        for h, side in enumerate(raw['hand_sides']):
            model = models[side]
            pose = np.asarray(theta[a:b, h]).copy()
            wrist = np.asarray(translation[a:b, h]).copy()
            valid = np.asarray(status[a:b, h]) > 0
            xyz = _evaluate_model(model, pose, wrist, valid)
            # Every side has at most one contiguous retained interval after
            # interpolation. Split rare rejected cubic-overshoot holes.
            edges = np.diff(np.r_[False, valid, False].astype(np.int8))
            for first, stop in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
                if smoothing and stop-first >= 3:
                    part = slice(first, stop)
                    p, w, j, _, _, report = filter_final_pose(model, pose[part], wrist[part], xyz[part],
                        np.ones(stop-first, bool), np.asarray(times[a+first:a+stop]),
                        window_length=smoothing_window, iterations=recovery_iterations)
                    pose[part], wrist[part], xyz[part] = p, w, j
                    smoothing_reports.append({'side': side, 'start': a+first, 'frames': stop-first,
                        'mean_geometry_projection_error_mm': report['mean_geometry_projection_error_mm']})
            keep = slice(begin-a, end-a)
            output['theta'][:, h] = pose[keep]
            output['translation_m'][:, h] = wrist[keep]
            all_xyz.append(xyz[keep])
        output['joints_reference_m'] = np.stack(all_xyz, axis=1)
        output['pose_interpolated_mask'] = output['frame_status'] == 2
        writer.write(output)
        _write_pipeline_status(status_work, stage='smooth', completed=end, total=n,
            label='3D smoothing', duration_s=time.monotonic()-status_started)
    result = writer.finish()
    result.update(interpolated_frames_per_hand=interpolation_counts,
        unresolved_interior_frames_per_hand=unresolved_counts,
        interpolation='Disk-backed compact poses; CubicSpline(extrapolate=False) translation and16SO(3)SLERPs; no2D filling.',
        smoothing_applied=smoothing, smoothing_window=smoothing_window if smoothing else None,
        smoothing_reports=smoothing_reports,
        smoothing='Final3D SG with bounded overlap and fixed-shape MANO pose recovery; wrist is the SG target exactly.',
        compact_pose_storage=str(disk.resolve()),
        endpoint_extrapolation=False)
    return result


def _project(joints, calibration):
    k = np.asarray(calibration['K'], float)
    d = np.asarray(calibration.get('distortion', calibration.get('D', np.zeros(4))), float)
    transform = np.asarray(calibration.get('T_camera_stereo_left', calibration.get('T_camera_reference')), float)
    xyz = joints@transform[:3, :3].T+transform[:3, 3]
    if not np.isfinite(xyz).all() or np.any(xyz[:, 2] <= 0):
        return None
    kind = int(calibration.get('projection_kind', 0))
    if kind == 1:
        if np.any(d):
            raise ValueError('Rectified pinhole overlay requires zero distortion')
        homogeneous = xyz@k.T
        return homogeneous[:, :2]/homogeneous[:, 2:]
    if (kind != 0 or d.shape != (4,) or str(calibration.get('distortion_model', '')).lower()
            in ('brown', 'brown_conrady', 'plumb_bob', 'radtan', 'opencv')):
        raise ValueError('Raw Brown-Conrady overlay requires calibrated image undistortion first')
    return cv2.fisheye.projectPoints(xyz.reshape(-1,1,3), np.zeros(3), np.zeros(3), k, d)[0].reshape(-1,2)


def _ffmpeg():
    candidate = shutil.which('ffmpeg')
    if candidate:
        return candidate
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        raise RuntimeError('Video export requires FFmpeg on PATH or the imageio-ffmpeg Python package') from None


def view_hand_intervals(metadata, sides, *, minimum_joints=6):
    """First/last genuine same-view SDK support; keep only constant-size state.

    Scores/handedness never substitute point confidence. Missing pixels are
    not filled and no predicted-only row may extend the visible interval.
    """
    if not 1 <= minimum_joints <= 21:
        raise ValueError('View boundary joint count must be in[1,21]')
    path = metadata.get('frames_path')
    if not path:
        raise ValueError('Per-view overlay bounds require the original observation frames_path JSONL')
    result = {side: {'first_frame_index': None, 'last_frame_index': None,
        'first_timestamp_ns': None, 'last_timestamp_ns': None,
        'observed_frames': 0, 'minimum_joints': minimum_joints} for side in sides}
    width, height = metadata['resolution']
    previous_id, previous_ns = -1, None
    with Path(path).open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            index, stamp = row['frame_index'], row['timestamp_ns']
            if (isinstance(index, bool) or not isinstance(index, int) or index != previous_id+1
                    or isinstance(stamp, bool) or not isinstance(stamp, int)
                    or (previous_ns is not None and stamp <= previous_ns)):
                raise ValueError('Overlay observations must preserve increasing native frame IDs and timestamps')
            previous_id, previous_ns = index, stamp
            for side in sides:
                hand = row.get('hands', {}).get(side)
                if (not hand or not hand.get('hand_detected', hand.get('detected', False))
                        or not hand.get('observed', True) or hand.get('is_prediction', False)
                        or hand.get('predicted', False)):
                    continue
                points = np.asarray(hand['keypoints'], float)
                mask = np.asarray(hand['point_valid_mask'], bool)
                if points.shape != (21, 2) or mask.shape != (21,):
                    raise ValueError('Overlay observation requires21SDK points and availability flags')
                valid = mask & np.isfinite(points).all(-1)
                valid &= ((points[:, 0] >= 0) & (points[:, 0] < width)
                          & (points[:, 1] >= 0) & (points[:, 1] < height))
                if valid.sum() < minimum_joints:
                    continue
                interval = result[side]
                if interval['first_frame_index'] is None:
                    interval['first_frame_index'], interval['first_timestamp_ns'] = index, stamp
                interval['last_frame_index'], interval['last_timestamp_ns'] = index, stamp
                interval['observed_frames'] += 1
    expected = metadata.get('frame_count', metadata.get('native_frame_count'))
    if expected is not None and previous_id+1 != int(expected):
        raise ValueError('Overlay observation row count disagrees with the processed native-frame limit')
    return result


def _file_sha256(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            value.update(block)
    return value.hexdigest()


def _prepare_mesh_chunks(manifest, directory, model_factory=None, *, status_work=None):
    """Evaluate each final pose chunk once, then reuse vertices for all views."""
    status_started = time.monotonic()
    if status_work is not None:
        _write_pipeline_status(status_work, stage='mesh', completed=0,
            total=int(manifest.get('frames', 0)), label='MANO mesh', duration_s=0.)
    assets = manifest.get('hand_assets')
    if not assets:
        LOGGER.warning('Legacy pose manifest has no hand_assets; exporting joints only, without a fabricated MANO mesh')
        return None, {}, {'available': False, 'reason': 'manifest_has_no_hand_assets'}
    if model_factory is None:
        from .optimization import make_hand_model
        model_factory = make_hand_model
    models, faces, audit = {}, {}, {}
    for side in manifest['hand_sides']:
        if side not in assets:
            raise ValueError(f'{side}: final pose manifest has no matching hand assets for MANO rendering')
        item = assets[side]
        calibration_path, model_path = item['calibration_path'], item['mano_model_path']
        for key, path in (('calibration_sha256', calibration_path), ('mano_model_sha256', model_path)):
            if item.get(key) and _file_sha256(path) != item[key]:
                raise ValueError(f'{side}: {key} changed after fitting; MANO rendering must use the fitted assets')
        model = model_factory(side, calibration_path, model_path)
        model.eval().requires_grad_(False)
        if item.get('betas') is not None:
            np.testing.assert_allclose(model.betas.detach().cpu().numpy().reshape(-1),
                np.asarray(item['betas']), atol=1e-7, rtol=0,
                err_msg='Rendered MANO beta differs from fitted hand assets')
        if item.get('scale') is not None and not np.isclose(float(model.scale.detach().cpu()), float(item['scale']), rtol=0, atol=1e-7):
            raise ValueError(f'{side}: rendered MANO scale differs from fitted hand assets')
        topology = model.faces.detach().cpu().numpy().astype(np.int32)
        if topology.ndim != 2 or topology.shape[1] != 3 or not len(topology) or topology.min() < 0 or topology.max() >= 778:
            raise ValueError(f'{side}: MANO mesh needs triangular faces indexing its778vertices')
        models[side], faces[side] = model, topology
        audit[side] = {'vertices': 778, 'triangles': len(topology),
            'calibration_path': str(calibration_path), 'mano_model_path': str(model_path),
            'betas': model.betas.detach().cpu().numpy().reshape(-1).tolist(),
            'scale': float(model.scale.detach().cpu()),
            'model_metadata': getattr(model, 'model_metadata', {})}
    paths, max_joint_difference, completed_frames = [], 0., 0
    for chunk_index, row in enumerate(manifest['chunks']):
        data = load_chunk(row['path'])
        n, hands = data['frame_status'].shape
        vertices = np.full((n, hands, 778, 3), np.nan, np.float32)
        for h, side in enumerate(manifest['hand_sides']):
            model = models[side]
            valid = (data['frame_status'][:, h] > 0)
            valid &= np.isfinite(data['theta'][:, h]).all(-1) & np.isfinite(data['translation_m'][:, h]).all(-1)
            good = np.flatnonzero(valid)
            if not len(good):
                continue
            theta = torch.as_tensor(data['theta'][good, h], dtype=model.betas.dtype, device=model.betas.device)
            with torch.inference_mode():
                output = model(theta[:, :3], theta[:, 3:], return_vertices=True)
            mesh = output['vertices'].detach().cpu().numpy()
            joints = output['joints'].detach().cpu().numpy()+data['translation_m'][good, h, None]
            if mesh.shape != (len(good), 778, 3) or not np.isfinite(mesh).all():
                raise ValueError(f'{side}: the actual MANO forward did not return finite778vertex geometry')
            expected = data['joints_reference_m'][good, h]
            if not np.isfinite(expected).all():
                raise ValueError('Final joints are nonfinite for a declared valid MANO pose')
            difference = float(np.max(abs(joints-expected)))
            max_joint_difference = max(max_joint_difference, difference)
            if difference > 1e-4:
                raise ValueError('Final theta/translation and fitted joints disagree; a mesh from these parameters would misrepresent the result')
            vertices[good, h] = mesh+data['translation_m'][good, h, None]
        path = Path(directory)/f'mesh_{chunk_index:06d}.npz'
        np.savez(path, vertices_reference_m=vertices)
        paths.append(path)
        completed_frames += n
        if status_work is not None:
            _write_pipeline_status(status_work, stage='mesh', completed=completed_frames,
                total=int(manifest.get('frames', completed_frames)), label='MANO mesh',
                duration_s=time.monotonic()-status_started)
    return paths, faces, {'available': True, 'hand_assets': audit,
        'mesh_source': 'Real side-specific fixed-beta/scale MANO778vertex forward from final theta and wrist translation',
        'model_evaluation': 'One batched forward per valid hand/chunk; cached temporarily once for all cameras',
        'max_reconstructed_joint_difference_m': max_joint_difference}


def _rasterize_meshes_numpy(image, meshes, calibration, *, alpha=MESH_OPACITY):
    """CPU triangle ROI rasterization with self/inter-hand camera-depth buffer.

    Each triangle allocates only its clipped pixel bounding box. The RGB
    scene has no depth map, so objects in the real scene do not occlude the
    rendered mesh. Distorted views use vertex-projected small triangles.
    """
    if not 0 < alpha <= 1:
        raise ValueError('Mesh opacity must be in(0,1]')
    height, width = image.shape[:2]
    zbuffer = np.full((height, width), np.inf, np.float32)
    owner = np.full((height, width), -1, np.int8)
    colors = np.empty_like(image)
    names = []
    transform = np.asarray(calibration.get('T_camera_stereo_left', calibration.get('T_camera_reference')), float)
    light = np.asarray([.2, -.4, -1.])
    light /= np.linalg.norm(light)
    for hand_index, (side, vertices, faces) in enumerate(meshes):
        names.append(side)
        vertices = np.asarray(vertices, float)
        if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
            continue
        pixels = _project(vertices, calibration)
        if pixels is None:
            continue
        camera = vertices@transform[:3, :3].T+transform[:3, 3]
        base = np.asarray((80., 175., 245.) if side == 'right' else (245., 180., 80.))
        for face in np.asarray(faces, np.int32):
            triangle, depth = pixels[face], camera[face, 2]
            if not np.isfinite(triangle).all():
                continue
            lo = np.maximum(np.floor(triangle.min(0)), [0, 0])
            hi = np.minimum(np.ceil(triangle.max(0)), [width-1, height-1])
            if np.any(hi < lo):
                continue
            lo, hi = lo.astype(int), hi.astype(int)
            a, b, c = triangle
            denominator = (b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1])
            if abs(denominator) < 1e-9:
                continue
            x = np.arange(lo[0], hi[0]+1, dtype=np.float64)[None, :]+.5
            y = np.arange(lo[1], hi[1]+1, dtype=np.float64)[:, None]+.5
            first = ((b[1]-c[1])*(x-c[0])+(c[0]-b[0])*(y-c[1]))/denominator
            second = ((c[1]-a[1])*(x-c[0])+(a[0]-c[0])*(y-c[1]))/denominator
            third = 1-first-second
            inside = (first >= -1e-6) & (second >= -1e-6) & (third >= -1e-6)
            inverse_z = first/depth[0]+second/depth[1]+third/depth[2]
            triangle_z = np.divide(1., inverse_z, out=np.full(inside.shape, np.inf), where=inverse_z > 0)
            target = np.s_[lo[1]:hi[1]+1, lo[0]:hi[0]+1]
            replace = inside & (triangle_z < zbuffer[target])
            if not replace.any():
                continue
            xyz = camera[face]
            normal = np.cross(xyz[1]-xyz[0], xyz[2]-xyz[0])
            norm = np.linalg.norm(normal)
            shade = .55+.45*abs(float(normal@light/norm)) if norm > 1e-12 else .8
            zbuffer[target][replace] = triangle_z[replace]
            owner[target][replace] = hand_index
            colors[target][replace] = np.clip(base*shade, 0, 255).astype(np.uint8)
    result = image.copy()
    mask = owner >= 0
    result[mask] = np.rint((1-alpha)*image[mask]+alpha*colors[mask]).clip(0, 255).astype(np.uint8)
    return result, {side: int((owner == i).sum()) for i, side in enumerate(names)}


def rasterize_meshes(image, meshes, calibration, *, alpha=MESH_OPACITY):
    """Use the compiled renderer when installed, preserving a NumPy fallback."""
    from .mesh_rasterizer import JIT_AVAILABLE, rasterize_triangles
    if not JIT_AVAILABLE:
        return _rasterize_meshes_numpy(image, meshes, calibration, alpha=alpha)
    if not 0 < alpha <= 1:
        raise ValueError('Mesh opacity must be in(0,1]')
    transform = np.asarray(calibration.get('T_camera_stereo_left', calibration.get('T_camera_reference')), float)
    light = np.asarray([.2, -.4, -1.])
    light /= np.linalg.norm(light)
    triangles, depths, materials, ids, names = [], [], [], [], []
    for hand_index, (side, vertices, faces) in enumerate(meshes):
        names.append(side)
        vertices, faces = np.asarray(vertices, float), np.asarray(faces, np.int32)
        if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
            continue
        pixels = _project(vertices, calibration)
        if pixels is None:
            continue
        camera = vertices@transform[:3, :3].T+transform[:3, 3]
        face_xyz = camera[faces]
        normals = np.cross(face_xyz[:, 1]-face_xyz[:, 0], face_xyz[:, 2]-face_xyz[:, 0])
        norm = np.linalg.norm(normals, axis=1)
        shade = np.full(len(faces), .8)
        good = norm > 1e-12
        shade[good] = .55+.45*abs(normals[good]@light/norm[good])
        base = np.asarray((80., 175., 245.) if side == 'right' else (245., 180., 80.))
        triangles.append(pixels[faces])
        depths.append(face_xyz[..., 2])
        materials.append(np.clip(base[None]*shade[:, None], 0, 255).astype(np.uint8))
        ids.append(np.full(len(faces), hand_index, np.int8))
    if not triangles:
        return image.copy(), {side: 0 for side in names}
    result, counts = rasterize_triangles(image, np.concatenate(triangles), np.concatenate(depths),
        np.concatenate(materials), np.concatenate(ids), len(names), alpha)
    return result, {side: int(counts[i]) for i, side in enumerate(names)}


def _stop_encoder(process):
    try:
        if process.stdin and not process.stdin.closed:
            process.stdin.close()
    except (OSError, BrokenPipeError):
        pass
    finally:
        if process.poll() is None:
            process.terminate()
        process.wait()


def _start_encoder(destination, size, fps, crf, log_path, resources):
    width, height = size
    if width % 2 or height % 2:
        raise ValueError('Native dimensions must be even for the configured yuv420p MP4 encoder; dimensions will not be resized')
    command = [_ffmpeg(), '-hide_banner', '-loglevel', 'warning', '-y', '-f', 'rawvideo',
        '-pixel_format', 'bgr24', '-video_size', f'{width}x{height}', '-framerate', str(fps),
        '-i', 'pipe:0', '-an', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', str(crf),
        '-pix_fmt', 'yuv420p', '-threads', '2', '-movflags', '+faststart', str(destination)]
    errors = resources.enter_context(Path(log_path).open('wb'))
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errors)
    resources.callback(_stop_encoder, process)
    return process


def _verify_video(path, expected, resolution):
    verifier = cv2.VideoCapture(str(path))
    try:
        if not verifier.isOpened() or [int(verifier.get(3)), int(verifier.get(4))] != resolution:
            raise RuntimeError(f'Encoded video changed native dimensions: {path}')
        decoded = 0
        while verifier.read()[0]:
            decoded += 1
    finally:
        verifier.release()
    if decoded != expected:
        raise RuntimeError(f'Encoded video changed native frame count: {path}')


def _processed_video_reuse(directory, camera_id, metadata):
    """Validate an explicitly supplied clean video before skipping image remap.

    v1 metadata has no encoded-file hash/FPS; validate its complete geometry,
    source signature and decoder header, then record fresh immutable evidence.
    Future metadata also pins encoded bytes. Failure is a logged raw fallback.
    """
    if directory is None:
        return None
    directory = Path(directory)
    video, manifest_path = directory/f'{camera_id}_undistorted.mp4', directory/'calibration.json'
    try:
        container = json.loads(manifest_path.read_text(encoding='utf-8'))
        old = container['cameras'][camera_id]
        if (container.get('same_pixel_geometry_as_2d_extraction') is not True
                or container.get('original_scene_photometry') is not True):
            raise ValueError('Clean-video geometry/photometry provenance is missing')
        current = metadata['calibration']
        def same_array(label, a, b, tolerance=1e-9):
            a, b = np.asarray(a, float), np.asarray(b, float)
            if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all() or not np.allclose(a, b, atol=tolerance, rtol=0):
                raise ValueError(label+' changed')
        same_array('K', old.get('K', old.get('new_K')), current['K'])
        same_array('D', old.get('D', old.get('distortion')), current.get('D', current.get('distortion')))
        same_array('T', old.get('T_camera_reference', old.get('T_camera_stereo_left')),
            current.get('T_camera_reference', current.get('T_camera_stereo_left')), 1e-10)
        if int(old.get('projection_kind', -1)) != int(current.get('projection_kind', 0)):
            raise ValueError('Projection model changed')
        if (old.get('resolution') != metadata['resolution'] or old.get('crop_applied') is not False
                or old.get('resize_applied') is not False):
            raise ValueError('Image size/crop/resize changed')
        frames = int(metadata.get('frame_count', metadata.get('native_frame_count', 0)))
        if frames < 1 or int(old.get('frames', -1)) != frames:
            raise ValueError('Native frame count/preview limit changed')
        source = Path(metadata.get('source_video') or metadata.get('video_path')).resolve()
        if Path(old['source_video']).resolve() != source:
            raise ValueError('Original source video changed')
        signature = metadata.get('input_signature')
        if signature:
            stat = source.stat()
            if stat.st_size != signature.get('video_bytes') or stat.st_mtime_ns != signature.get('video_mtime_ns'):
                raise ValueError('Original source video bytes/stat changed since extraction')
        if old.get('input_signature') is not None and old['input_signature'] != signature:
            raise ValueError('Clean-video source signature changed')
        original_a, original_b = old.get('original_calibration'), metadata.get('original_calibration')
        if original_a != original_b:
            raise ValueError('Original camera calibration changed')
        previous_rect, current_rect = old.get('rectification', {}), metadata.get('rectification', {})
        if bool(previous_rect.get('enabled', True)) != bool(current_rect.get('enabled', True)):
            raise ValueError('Rectification enablement changed')
        if 'R_rectification' in current_rect:
            same_array('Q', previous_rect.get('R_rectification'), current_rect['R_rectification'], 1e-10)
        for key in ('crop_xyxy', 'crop_applied', 'resize_applied'):
            if key in current_rect and previous_rect.get(key) != current_rect[key]:
                raise ValueError('Rectification '+key+' changed')
        current_enhancement = metadata.get('config', {}).get('enhancement', {'enabled': False})
        if old.get('extraction_enhancement') is not None:
            if old['extraction_enhancement'] != current_enhancement:
                raise ValueError('Extraction enhancement configuration changed')
        elif current_enhancement.get('enabled', False):
            raise ValueError('Legacy clean-video metadata cannot verify changed enhancement settings')
        probe = cv2.VideoCapture(str(video))
        try:
            if not probe.isOpened():
                raise ValueError('Processed video cannot be opened')
            dimensions = [int(probe.get(cv2.CAP_PROP_FRAME_WIDTH)), int(probe.get(cv2.CAP_PROP_FRAME_HEIGHT))]
            header_frames, fps = int(probe.get(cv2.CAP_PROP_FRAME_COUNT)), float(probe.get(cv2.CAP_PROP_FPS))
        finally:
            probe.release()
        expected_fps = metadata.get('fps', metadata.get('source_capture_average_fps', old.get('fps')))
        if expected_fps is None:
            raw = cv2.VideoCapture(str(source))
            try:
                expected_fps = float(raw.get(cv2.CAP_PROP_FPS))
            finally:
                raw.release()
        if (dimensions != metadata['resolution'] or header_frames != frames
                or not np.isfinite(fps) or fps <= 0
                or abs(fps-float(expected_fps)) > max(1e-4, .001*float(expected_fps))):
            raise ValueError('Processed decoder size/count/FPS disagrees with native metadata')
        digest = hashlib.sha256()
        with video.open('rb') as stream:
            for block in iter(lambda: stream.read(1024*1024), b''):
                digest.update(block)
        video_sha = digest.hexdigest()
        if old.get('processed_video_sha256') is not None and old['processed_video_sha256'] != video_sha:
            raise ValueError('Processed video bytes changed')
        return {'path': str(video.resolve()), 'fps': fps, 'frames': frames, 'resolution': dimensions,
            'sha256': video_sha, 'calibration_manifest': str(manifest_path.resolve()),
            'calibration_manifest_sha256': hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
            'legacy_metadata_without_encoded_hash': old.get('processed_video_sha256') is None}
    except (ValueError, KeyError, TypeError, OSError, json.JSONDecodeError) as exc:
        LOGGER.info('%s: processed video reuse rejected (%s); decoding original source and applying its calibrated remap', camera_id, exc)
        return None


def _native_overlay_observations(metadata):
    """Yield one genuine detector row per native frame without pixel filling."""
    previous_ns, count = None, 0
    with Path(metadata['frames_path']).open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            index, stamp = row['frame_index'], row['timestamp_ns']
            if (isinstance(index, bool) or not isinstance(index, int) or index != count
                    or isinstance(stamp, bool) or not isinstance(stamp, int)
                    or (previous_ns is not None and stamp <= previous_ns)):
                raise ValueError('Overlay observations must preserve increasing native frame IDs and timestamps')
            if row.get('camera_id', metadata['camera_id']) != metadata['camera_id']:
                raise ValueError('Display observations belong to another camera')
            previous_ns, count = stamp, count+1
            yield row
    expected = metadata.get('frame_count', metadata.get('native_frame_count'))
    if expected is not None and count != int(expected):
        raise ValueError('Display observation count disagrees with native video frames')


def _draw_native_observations(image, row, sides):
    """Draw current selected-camera pixels, independently of fitted3D masks."""
    width, height = image.shape[1::-1]
    output, drawn = image.copy(), {side: 0 for side in sides}
    for side in sides:
        hand = row.get('hands', {}).get(side)
        if (not hand or not hand.get('hand_detected', hand.get('detected', False))
                or not hand.get('observed', True) or hand.get('is_prediction', False)
                or hand.get('predicted', False)):
            continue
        points, valid = np.asarray(hand['keypoints'], float), np.asarray(hand['point_valid_mask'], bool)
        if points.shape != (21, 2) or valid.shape != (21,):
            raise ValueError('Display observations require21native pixels and availability flags')
        valid = valid & np.isfinite(points).all(-1)
        valid &= ((points[:, 0] >= 0) & (points[:, 0] < width)
                  & (points[:, 1] >= 0) & (points[:, 1] < height))
        if not valid.any():
            continue
        integer = np.zeros((21, 2), np.int32)
        integer[valid] = np.rint(points[valid]).astype(np.int32)
        color = (50, 220, 65) if side == 'right' else (235, 190, 45)
        for a, b in EDGES:
            if valid[a] and valid[b]:
                cv2.line(output, tuple(integer[a]), tuple(integer[b]), color, 2, cv2.LINE_AA)
        for xy in integer[valid]:
            cv2.circle(output, tuple(xy), 3, color, -1, cv2.LINE_AA)
        drawn[side] = 1
    return output, drawn


def render_2d_only(camera_manifests, *, output_dir, display_camera_id=None,
                   annotation_prefix=None, progress=True, reuse_processed_video_dir=None,
                   log_dir=None):
    """Stream a measured 2D preview without loading or creating any 3D pose.

    This is also the quality-gate failure output. Missing/predicted coordinates
    are never filled, and the selected camera retains its full native timeline.
    """
    metadata = (dict(camera_manifests) if isinstance(camera_manifests, Mapping)
                else {m['camera_id']: m for m in camera_manifests})
    if not metadata:
        raise ValueError('A 2D preview requires at least one observation camera')
    reference = next(iter(metadata.values())).get('calibration', {}).get('reference_camera')
    cam = display_camera_id or (reference if reference in metadata else next(iter(metadata)))
    if cam not in metadata:
        raise ValueError('Display camera must belong to the 2D observation streams')
    meta = metadata[cam]
    output_dir = Path(output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    prefix = output_dir.name if annotation_prefix is None else annotation_prefix
    if (not isinstance(prefix, str) or not prefix.strip() or prefix in ('.', '..')
            or prefix.endswith(('.', ' '))
            or any(c in '<>:"/\\|?*' or ord(c) < 32 for c in prefix)):
        raise ValueError('annotation_prefix must be a nonempty filename component')
    destination = output_dir/f'{prefix}_2d.mp4'
    source = meta.get('source_video', meta.get('video_path'))
    if not source or destination.resolve() == Path(source).resolve():
        raise ValueError('2D preview must not overwrite its source video')
    if log_dir is None:
        key = hashlib.sha256(str(output_dir.resolve()).encode()).hexdigest()[:16]
        log_dir = Path(__file__).resolve().parents[2]/'.cache/render_2d'/key
    log_dir = Path(log_dir); log_dir.mkdir(parents=True, exist_ok=True)
    expected = int(meta.get('frame_count', meta.get('native_frame_count', 0)))
    if expected < 1:
        raise ValueError('2D preview requires a positive native frame count')
    sides = tuple(meta.get('selected_hands', ('right', 'left')))
    reuse = _processed_video_reuse(reuse_processed_video_dir, cam, meta)
    capture = cv2.VideoCapture(reuse['path'] if reuse else str(source))
    from tqdm import tqdm
    with ExitStack() as resources:
        resources.callback(capture.release)
        if not capture.isOpened():
            raise RuntimeError(f'Cannot read preview source: {source}')
        width, height = meta['resolution']
        if [int(capture.get(3)), int(capture.get(4))] != [width, height]:
            raise ValueError('2D preview source dimensions differ from observations')
        fps = float(meta.get('fps', meta.get('source_capture_average_fps', capture.get(cv2.CAP_PROP_FPS))))
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError('2D preview requires a valid source cadence')
        remap = replay = None
        maps = meta.get('rectification', {})
        if reuse is None and meta.get('observation_image_space', 'rectified') == 'rectified':
            path = maps.get('map_path') or meta.get('rectification_maps_path')
            if path:
                remap = load_chunk(path)
            elif maps.get('enabled', False):
                from .rectification import prepare_rectification
                from .config import RectificationConfig
                settings = meta.get('config', {}).get('rectification', {})
                replay = prepare_rectification(meta['original_calibration'], RectificationConfig(**settings), cam)
                for field in ('K', 'T_camera_reference'):
                    np.testing.assert_allclose(replay.calibration[field], meta['calibration'][field],
                                               atol=1e-9, rtol=0)
        rows = _native_overlay_observations(meta)
        resources.callback(rows.close)
        process = _start_encoder(destination, (width, height), fps, 18,
            log_dir/f'{cam}_2d_encode.log', resources)
        bar = tqdm(total=expected, desc=f'2D {cam}', unit='frame', disable=not progress)
        resources.callback(bar.close)
        counts = {side: 0 for side in sides}
        for native in range(expected):
            ok, image = capture.read()
            if not ok:
                raise RuntimeError('2D preview source ended before the observation timeline')
            if remap is not None:
                image = cv2.remap(image, remap['map_x'], remap['map_y'], cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            elif replay is not None:
                image = replay.apply(image)
            row = next(rows, None)
            if row is None or row['frame_index'] != native:
                raise ValueError('Missing or misaligned 2D preview observations')
            frame, drawn = _draw_native_observations(image, row, sides)
            if frame.shape[1::-1] != (width, height):
                raise ValueError('2D preview processing changed native resolution')
            for side in sides:
                counts[side] += drawn[side]
            process.stdin.write(np.ascontiguousarray(frame).tobytes())
            bar.update(1)
        if next(rows, None) is not None:
            raise ValueError('2D observation stream exceeds the preview timeline')
        process.stdin.close()
        if process.wait():
            raise RuntimeError(f'2D preview encoding failed; inspect {log_dir}')
    _verify_video(destination, expected, [width, height])
    record = {'camera_id': cam, 'kind': '2d', 'path': str(destination.resolve()),
        'frames': expected, 'fps': fps, 'resolution': [width, height],
        'full_decode_verified': True, 'native_resolution_preserved': True,
        'pose_draws_per_hand': counts, 'pose_draws': sum(counts.values()),
        'representation': 'Current measured selected-camera keypoints only',
        'shared_final_3d': False, 'predicted_pixels_drawn': False}
    return {'videos': [record], 'all_frames_decoded': True, 'display_camera_id': cam,
            'three_dimensional_pose_created': False}


def _video_camera_calibration(metadata, manifest, *, frames=None, fps=None, reuse=None):
    """Keep every fitted camera's geometry even when only one is displayed."""
    cal = metadata['calibration']
    return {'new_K': cal['K'], 'K': cal['K'],
        'D': cal.get('D', cal.get('distortion')), 'distortion': cal.get('distortion', cal.get('D')),
        'T_camera_reference': cal.get('T_camera_reference', cal.get('T_camera_stereo_left')),
        'T_camera_stereo_left': cal.get('T_camera_stereo_left', cal.get('T_camera_reference')),
        'projection_kind': cal.get('projection_kind', 0), 'distortion_model': cal.get('distortion_model'),
        'resolution': metadata['resolution'], 'original_calibration': metadata.get('original_calibration'),
        'rectification': metadata.get('rectification', {}), 'reference_camera': cal.get('reference_camera', 'stereo_left'),
        'reference_frame': metadata.get('reference_frame', manifest.get('coordinate_frame', 'physical calibration reference')),
        'transform_convention': 'X_camera = T_camera_reference @ X_reference',
        'source_video': str(metadata.get('source_video') or metadata.get('video_path')),
        'frames': int(metadata.get('frame_count', metadata.get('native_frame_count', 0))) if frames is None else frames,
        'fps': metadata.get('fps', metadata.get('source_capture_average_fps')) if fps is None else fps,
        'input_signature': metadata.get('input_signature'),
        'detector_image_space': metadata.get('detector_image_space', 'rectified'),
        'observation_image_space': metadata.get('observation_image_space', 'rectified'),
        'extraction_enhancement': metadata.get('config', {}).get('enhancement', {'enabled': False}),
        'processed_video_sha256': reuse['sha256'] if reuse is not None else None,
        'reused_processed_video': reuse, 'crop_applied': False, 'resize_applied': False}


def _check_reused_calibration_cameras(path, cameras, metadata):
    """A protected existing calibration must retain all current fitted views."""
    container = json.loads(Path(path).read_text(encoding='utf-8'))
    saved = container.get('cameras', {})
    for cam in cameras:
        if cam not in saved:
            raise ValueError('Reused calibration lacks fitted-camera geometry; use a new output directory')
        old, current = saved[cam], metadata[cam]
        for keys in (('K', 'new_K'), ('D', 'distortion'), ('T_camera_reference', 'T_camera_stereo_left')):
            a = np.asarray(next((old[key] for key in keys if key in old), None), float)
            b = np.asarray(next((current[key] for key in keys if key in current), None), float)
            if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all() or not np.allclose(a, b, atol=1e-9, rtol=0):
                raise ValueError('Reused fitted-camera geometry changed; use a new output directory')
        if old.get('resolution') != current.get('resolution') or old.get('projection_kind', 0) != current.get('projection_kind', 0):
            raise ValueError('Reused fitted-camera image geometry changed; use a new output directory')


def render_overlays(result_dir, camera_manifests=None, *, output_dir=None, progress=True,
                    crf=18, log_dir=None, model_factory=None, export_preprocessed=True,
                    reuse_processed_video_dir=None, display_camera_id=None, annotation_prefix=None):
    with ExitStack() as resources:
        return _render_overlays(result_dir, camera_manifests, output_dir=output_dir,
            progress=progress, crf=crf, resources=resources, log_dir=log_dir,
            model_factory=model_factory, export_preprocessed=export_preprocessed,
            reuse_processed_video_dir=reuse_processed_video_dir,
            display_camera_id=display_camera_id, annotation_prefix=annotation_prefix)


def _render_overlays(result_dir, camera_manifests=None, *, output_dir=None, progress=True, crf=18,
                     resources, log_dir=None, model_factory=None, export_preprocessed=True,
                     reuse_processed_video_dir=None, display_camera_id=None, annotation_prefix=None):
    """Render detector, joint and mesh versions on one selected native view.

    All fitted camera data stay in the shared result. Each display version
    preserves its native dimensions, cadence and frames. Missing2D or NaN3D
    draw nothing; one source decode feeds the three independent renderings.
    """
    if isinstance(result_dir, Mapping):
        manifest = dict(result_dir)
        records_dir = Path(manifest['jsonl_path']).resolve().parent
    else:
        path = Path(result_dir)
        manifest_path = path/'manifest.json' if path.is_dir() else path
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        records_dir = manifest_path.resolve().parent
    if camera_manifests is not None:
        manifest['camera_manifests'] = (dict(camera_manifests) if isinstance(camera_manifests, Mapping)
            else {m['camera_id']: m for m in camera_manifests})
    status_work = records_dir.parent
    if isinstance(result_dir, Mapping) and records_dir.name in ('raw', 'final'):
        status_work = status_work.parent
    output_dir = output_dir or (Path(result_dir) if not isinstance(result_dir, Mapping) else Path('overlays'))
    output_dir = Path(output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    cameras = list(manifest['camera_ids'])
    if not cameras:
        raise ValueError('A display view requires at least one fitted camera')
    if display_camera_id is None:
        display_camera_id = manifest.get('reference_camera', cameras[0])
    else:
        from .config import normalize_camera_id
        display_camera_id = normalize_camera_id(display_camera_id)
    if display_camera_id not in cameras or display_camera_id not in manifest['camera_manifests']:
        raise ValueError('Display camera must be one of the fitted cameras')
    annotation_prefix = output_dir.name if annotation_prefix is None else annotation_prefix
    if (not isinstance(annotation_prefix, str) or not annotation_prefix.strip()
            or annotation_prefix in ('.', '..') or annotation_prefix.endswith(('.', ' '))
            or any(c in '<>:"/\\|?*' or ord(c) < 32 for c in annotation_prefix)):
        raise ValueError('annotation_prefix must be a nonempty filename component')
    # A same-directory clean input is immutable. Validate its complete camera
    # index before writing any new overlay, including non-displayed cameras.
    prospective_calibration = output_dir/'video/calibration.json'
    protected_manifest = (export_preprocessed and reuse_processed_video_dir is not None
        and (Path(reuse_processed_video_dir)/'calibration.json').resolve() == prospective_calibration.resolve())
    if protected_manifest:
        _check_reused_calibration_cameras(prospective_calibration, cameras,
            {cam: _video_camera_calibration(manifest['camera_manifests'][cam], manifest) for cam in cameras})
    if log_dir is None:
        run_key = hashlib.sha256(str(output_dir.resolve()).encode('utf-8')).hexdigest()[:16]
        log_dir = Path(__file__).resolve().parents[2]/'.cache/pipeline/render'/run_key
    log_dir = Path(log_dir); log_dir.mkdir(parents=True, exist_ok=True)
    temporary = resources.enter_context(tempfile.TemporaryDirectory(prefix='mesh_', dir=log_dir))
    mesh_paths, faces, mesh_audit = _prepare_mesh_chunks(manifest, temporary, model_factory,
        status_work=status_work)
    rendered, preprocessed = [], []
    new_calibrations = {cam: _video_camera_calibration(manifest['camera_manifests'][cam], manifest) for cam in cameras}
    camera_counts = {display_camera_id: 0}
    display_metadata = manifest['camera_manifests'][display_camera_id]
    export_total = int(display_metadata.get('frame_count', display_metadata.get('native_frame_count', 0)))
    export_started, last_status = time.monotonic(), 0.
    verification_started, verified_videos = None, 0
    verification_total = 2+int(mesh_paths is not None)+int(export_preprocessed)
    if export_preprocessed:
        (output_dir/'video').mkdir(parents=True, exist_ok=True)
    for cam in (display_camera_id,):
        v = cameras.index(cam)
        meta = manifest['camera_manifests'][cam]
        intervals = view_hand_intervals(meta, manifest['hand_sides'])
        source_video = meta.get('source_video') or meta.get('video_path')
        reuse = _processed_video_reuse(reuse_processed_video_dir, cam, meta)
        protected_clean = (reuse_processed_video_dir is not None
            and (Path(reuse_processed_video_dir)/f'{cam}_undistorted.mp4').resolve()
                == (output_dir/'video'/f'{cam}_undistorted.mp4').resolve())
        if reuse is None and protected_clean:
            raise ValueError(f'{cam}: existing processed-video directory failed validation; use a new output directory so its calibration and original videos remain untouched')
        capture = cv2.VideoCapture(reuse['path'] if reuse else str(source_video))
        resources.callback(capture.release)
        if not capture.isOpened():
            raise RuntimeError(f'Cannot reopen original source video for {cam}: {source_video}')
        width, height = meta['resolution']
        if [int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))] != [width, height]:
            raise ValueError(f'{cam}: overlay cannot resize/crop a mismatched source')
        fps = float(meta.get('fps', meta.get('source_capture_average_fps', capture.get(cv2.CAP_PROP_FPS))))
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError(f'{cam}: missing valid video cadence')
        destinations = {'2d': output_dir/f'{annotation_prefix}_2d.mp4',
            'joint': output_dir/f'{annotation_prefix}_joint.mp4'}
        if mesh_paths is not None:
            destinations['mano'] = output_dir/f'{annotation_prefix}_mano.mp4'
        if export_preprocessed and reuse is None and not protected_clean:
            destinations['undistorted'] = output_dir/'video'/f'{cam}_undistorted.mp4'
        maps = meta.get('rectification', {})
        map_path = maps.get('map_path') or meta.get('rectification_maps_path')
        remap = load_chunk(map_path) if map_path and reuse is None else None
        replay = None
        if reuse is None and remap is None and maps.get('enabled', True) and 'R_rectification' in maps:
            from .config import RectificationConfig
            from .rectification import prepare_rectification
            settings = meta['config']['rectification']
            replay = prepare_rectification(meta['original_calibration'], RectificationConfig(**settings), cam)
            np.testing.assert_allclose(replay.calibration['K'], meta['calibration']['K'], atol=1e-9, rtol=0)
            np.testing.assert_allclose(replay.calibration['T_camera_reference'],
                meta['calibration'].get('T_camera_reference', meta['calibration'].get('T_camera_stereo_left')),
                atol=1e-10, rtol=0)
        def pose_rows():
            previous = -1
            for chunk_index, row in enumerate(manifest['chunks']):
                data = load_chunk(row['path'])
                vertices = load_chunk(mesh_paths[chunk_index])['vertices_reference_m'] if mesh_paths is not None else None
                for i, native in enumerate(data['frame_indices'][:, v]):
                    if native >= 0:
                        if int(native) <= previous:
                            raise ValueError(f'{cam}: final pose camera frames are reused or reversed')
                        previous = int(native)
                        yield int(native), data['joints_reference_m'][i], data['frame_status'][i], vertices[i] if vertices is not None else None
        rows = iter(pose_rows()); next_pose = next(rows, None)
        resources.callback(rows.close)
        native_rows = _native_overlay_observations(meta)
        resources.callback(native_rows.close)
        count = 0
        draws = {kind: {side: 0 for side in manifest['hand_sides']} for kind in ('2d', 'joint', 'mano')}
        expected_frames = int(meta.get('frame_count', meta.get('native_frame_count', 0)))
        _write_pipeline_status(status_work, stage='export', completed=sum(camera_counts.values()),
            total=export_total, label='Video export', duration_s=time.monotonic()-export_started,
            details={'camera_id': cam, 'camera_frames': dict(camera_counts)})
        from tqdm import tqdm
        bar = tqdm(total=expected_frames or None, desc=f'Overlay {cam}', unit='frame', disable=not progress)
        with ExitStack() as encoders:
            processes = {kind: _start_encoder(destination, (width, height), fps, crf,
                log_dir/f'{cam}_{kind}_encode.log', encoders) for kind, destination in destinations.items()}
            try:
                while not expected_frames or count < expected_frames:
                    ok, image = capture.read()
                    if not ok:
                        if expected_frames and count < expected_frames:
                            raise RuntimeError(f'{cam}: source ended before the processed native-frame limit')
                        break
                    if remap is not None:
                        image = cv2.remap(image, remap['map_x'], remap['map_y'], cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                    elif replay is not None:
                        image = replay.apply(image)
                    if image.shape[1::-1] != (width, height):
                        raise ValueError('Frame processor changed overlay dimensions')
                    observation = next(native_rows, None)
                    if observation is None or observation['frame_index'] != count:
                        raise ValueError('Missing native2D row at the displayed video capture')
                    detector_image, detector_draws = _draw_native_observations(image, observation, manifest['hand_sides'])
                    for side, drawn in detector_draws.items():
                        draws['2d'][side] += drawn
                    joint_image, mesh_image = image.copy(), image
                    mesh_items = []
                    if next_pose and next_pose[0] < count:
                        raise ValueError('Final pose row was not consumed at its exact native capture')
                    if next_pose and next_pose[0] == count:
                        _, hands, states, mesh_vertices = next_pose
                        for h, (side, joints, state) in enumerate(zip(manifest['hand_sides'], hands, states)):
                            interval = intervals[side]
                            if (not state or interval['first_frame_index'] is None
                                    or count < interval['first_frame_index'] or count > interval['last_frame_index']):
                                continue
                            pixels = _project(joints, meta['calibration'])
                            if pixels is None:
                                continue
                            integer = np.rint(np.clip(pixels, -100000, 100000)).astype(int)
                            for a, b in EDGES:
                                cv2.line(joint_image, tuple(integer[a]), tuple(integer[b]), (50,55,245), 2, cv2.LINE_AA)
                            for xy in integer:
                                cv2.circle(joint_image, tuple(xy), 3, (50,55,245), -1, cv2.LINE_AA)
                            draws['joint'][side] += 1
                            if mesh_vertices is not None and np.isfinite(mesh_vertices[h]).all():
                                mesh_items.append((side, mesh_vertices[h], faces[side]))
                        next_pose = next(rows, None)
                    if mesh_items:
                        mesh_image, visible_pixels = rasterize_meshes(image, mesh_items, meta['calibration'])
                        for side, pixels in visible_pixels.items():
                            draws['mano'][side] += int(pixels > 0)
                    for kind, process in processes.items():
                        frame = (detector_image if kind == '2d' else joint_image if kind == 'joint'
                            else mesh_image if kind == 'mano' else image)
                        process.stdin.write(np.ascontiguousarray(frame).tobytes())
                    count += 1
                    bar.update(1)
                    camera_counts[cam] = count
                    now = time.monotonic()
                    if now-last_status >= .5 or count == expected_frames:
                        _write_pipeline_status(status_work, stage='export',
                            completed=sum(camera_counts.values()), total=export_total,
                            label='Video export', duration_s=now-export_started,
                            details={'camera_id': cam, 'camera_frames': dict(camera_counts)})
                        last_status = now
                    if progress and count % 300 == 0:
                        LOGGER.info('Overlay%s: %dframes', cam, count)
                for kind, process in processes.items():
                    process.stdin.close()
                    if process.wait():
                        raise RuntimeError(f'{cam}/{kind}: encoding failed; see {log_dir}')
                if next(native_rows, None) is not None:
                    raise ValueError('Displayed native2D stream contains rows beyond the video frame limit')
            except BaseException:
                raise
            finally:
                capture.release()
                bar.close()
        if count != int(meta.get('frame_count', meta.get('native_frame_count', count))):
            raise RuntimeError(f'{cam}: overlay changed native frame count')
        if verification_started is None:
            verification_started = time.monotonic()
        for kind, destination in destinations.items():
            _write_pipeline_status(status_work, stage='verify', completed=verified_videos,
                total=verification_total, label='Video verification',
                duration_s=time.monotonic()-verification_started,
                details={'camera_id': cam, 'kind': kind, 'camera_frames': dict(camera_counts)})
            _verify_video(destination, count, [width, height])
            verified_videos += 1
            _write_pipeline_status(status_work, stage='verify', completed=verified_videos,
                total=verification_total, label='Video verification',
                duration_s=time.monotonic()-verification_started,
                details={'camera_id': cam, 'kind': kind, 'camera_frames': dict(camera_counts)})
            record = {'camera_id': cam, 'kind': kind, 'path': str(destination.resolve()), 'frames': count,
                'fps': fps, 'resolution': [width, height], 'full_decode_verified': True,
                'native_resolution_preserved': True, 'letterbox': False,
                'source_decoded_once_for_all_versions': True}
            if kind == 'undistorted':
                record.update(overlays_drawn=False, image_enhancement_displayed=False,
                    pixel_geometry='Exact same full-image remap as2D extraction; no crop/resize')
                preprocessed.append(record)
            else:
                record.update(pose_draws=sum(draws[kind].values()), pose_draws_per_hand=draws[kind],
                    view_hand_intervals=intervals,
                    view_boundary_policy=('Current native detector row and original availability mask; no prediction or pixel filling.' if kind == '2d'
                        else 'Same-view genuine SDK returned hand with at least6finite valid points; no endpoint extrapolation.'),
                    representation=('Current selected-camera detector21keypoints' if kind == '2d' else 'Reprojected21MANO joints'
                        if kind == 'joint' else 'Projected778vertex side-specific MANO triangle mesh'),
                    shared_final_3d=kind != '2d',
                    observation_source='Original selected-camera frames_path JSONL' if kind == '2d' else None,
                    mesh_rasterization='Perspective depth buffer within clipped triangle ROIs; self/inter-hand occlusion only, no scene-depth occlusion' if kind == 'mano' else None,
                    mesh_opacity=MESH_OPACITY if kind == 'mano' else None)
                rendered.append(record)
        if reuse is not None and export_preprocessed:
            clean = output_dir/'video'/f'{cam}_undistorted.mp4'
            original_clean = Path(reuse['path'])
            if clean.resolve() != original_clean.resolve():
                if clean.exists():
                    raise FileExistsError(f'Refusing to overwrite another processed video during reuse: {clean}')
                shutil.copy2(original_clean, clean)
            # This source was fully decoded in the overlay loop. No encoder
            # ever targets the reused input path, and remap ran zero times.
            preprocessed.append({'camera_id': cam, 'kind': 'undistorted', 'path': str(clean.resolve()),
                'frames': count, 'fps': fps, 'resolution': [width, height],
                'full_decode_verified': True, 'native_resolution_preserved': True, 'letterbox': False,
                'overlays_drawn': False, 'image_enhancement_displayed': False,
                'reused_processed_video': reuse, 'encoded_again': False, 'remapped_again': False})
            verified_videos += 1
            LOGGER.info('%s: reused validated processed video; no remap or clean-video encoding: %s', cam, reuse['path'])
        new_calibrations[cam] = _video_camera_calibration(meta, manifest, frames=count, fps=fps, reuse=reuse)
    calibration_output = None
    if export_preprocessed:
        calibration_output = output_dir/'video/calibration.json'
        if not protected_manifest:
            calibration_output.write_text(json.dumps(_safe({'schema': 'ego-processed-video-calibration/v1',
                'cameras': new_calibrations, 'same_pixel_geometry_as_2d_extraction': True,
                'same_pixel_geometry_as_2d_observations': True,
                'original_scene_photometry': True, 'display_camera_id': display_camera_id,
                'clean_video_exported_camera_ids': [display_camera_id]}), ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    records_dir.mkdir(parents=True, exist_ok=True)
    (records_dir/'videos.json').write_text(json.dumps(_safe({'videos': rendered,
        'preprocessed_videos': preprocessed, 'mesh': mesh_audit,
        'display_camera_id': display_camera_id, 'annotation_prefix': annotation_prefix,
        'optimization_camera_ids': cameras}), ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    return {'videos': rendered, 'all_frames_decoded': True,
        'display_camera_id': display_camera_id, 'annotation_prefix': annotation_prefix,
        'optimization_camera_ids': cameras,
        'preprocessed_videos': preprocessed, 'video_calibration': str(calibration_output.resolve()) if calibration_output else None,
        'mesh': mesh_audit, 'video_manifest': str((records_dir/'videos.json').resolve()),
        'image_enhancement_displayed': False,
        'pixel_geometry': 'Same rectification as extraction; original scene photometry for visual review.'}
