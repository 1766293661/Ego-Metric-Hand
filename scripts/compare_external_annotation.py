"""Stream separately rendered annotations into a time-aligned review video.

The images remain independent views: this tool never overlays another method's
coordinates, changes camera calibration, interpolates images, or loops a clip.
Only the review panels are resized, with letterboxing and no image crop.

Alignment JSON uses joint-video frame indices as its reference. For each
``external0``, ``external1``, ... provide either ``anchors`` (a list of
``reference_frame_index`` / ``source_frame_index`` pairs), or ``offset_s`` and
``rate`` for ``source_time = offset_s + rate * reference_time``. Joint and MANO
default to the same native timeline. Anchor mappings select the nearest real
source frame; they do not synthesize intermediate images. Put the uncertainty
of an image-based match in the JSON's ``limitations`` / ``matching`` fields.
For a verified, complete discrete match, alternatively supply ``output_fps``
and ``frames``: each row has ``reference_frame_index`` and
``source_frame_indices`` mapping every source ID to a real native frame ID.
These IDs must increase strictly. This keeps the external presentation clock
without inventing images for any gaps in the reference recording.

Example::

    python scripts/compare_external_annotation.py \
        --external-video reference_joint.mp4 --external-label "REFERENCE JOINT" \
        --external-video reference_mano.mp4 --external-label "REFERENCE MANO" \
        --joint-video ego02_joint.mp4 --mano-video ego02_mano.mp4 \
        --alignment-json alignment.json --output ego02_comparison.mp4 \
        --metadata "poses/comparison.json" --layout grid
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
import logging
import math
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(ROOT / 'src'))
from ego_hand_pipeline.exporting import _ffmpeg, _verify_video

LOGGER = logging.getLogger(__name__)
SCHEMA = 'ego-external-annotation-comparison/v1'


@dataclass(frozen=True)
class VideoInfo:
    path: Path
    fps: float
    frame_count: int
    width: int
    height: int

    @classmethod
    def inspect(cls, path):
        path = Path(path).resolve()
        capture = cv2.VideoCapture(str(path))
        try:
            if not capture.isOpened():
                raise ValueError(f'Cannot open video: {path}')
            fps = float(capture.get(cv2.CAP_PROP_FPS))
            count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if not math.isfinite(fps) or fps <= 0 or min(count, width, height) <= 0:
                raise ValueError(f'Invalid video timing or dimensions: {path}')
            return cls(path, fps, count, width, height)
        finally:
            capture.release()

    def metadata(self):
        stat = self.path.stat()
        return {'path': str(self.path), 'fps': self.fps,
                'frame_count': self.frame_count, 'resolution': [self.width, self.height],
                'size_bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns}


class FrameMapping:
    """Bounded, monotone mapping from joint reference time to native frame ID."""
    def __init__(self, source_id, info, spec, reference_fps):
        self.source_id, self.info = source_id, info
        self.spec, self.reference_fps = dict(spec), reference_fps
        if 'anchors' in spec:
            anchors = spec['anchors']
            if len(anchors) < 2:
                raise ValueError(f'{source_id}: at least two alignment anchors required')
            self.reference = np.asarray([a['reference_frame_index'] for a in anchors], float)
            self.native = np.asarray([a['source_frame_index'] for a in anchors], float)
            if (not np.isfinite(self.reference).all() or not np.isfinite(self.native).all()
                    or np.any(np.diff(self.reference) <= 0) or np.any(np.diff(self.native) <= 0)
                    or np.any(self.native != np.floor(self.native))
                    or self.native[0] < 0 or self.native[-1] >= info.frame_count):
                raise ValueError(f'{source_id}: anchors must be finite, ordered, valid native frame IDs')
            self.start = float(self.reference[0] / reference_fps)
            self.end = float(self.reference[-1] / reference_fps)
            self.cadence = float(np.min(np.diff(self.native) / np.diff(self.reference)) * reference_fps)
        else:
            self.reference = self.native = None
            if 'offset_s' not in spec or 'rate' not in spec:
                raise ValueError(f'{source_id}: explicit anchors or offset_s and rate required')
            self.offset = float(spec['offset_s'])
            self.rate = float(spec['rate'])
            if not math.isfinite(self.offset) or not math.isfinite(self.rate) or self.rate <= 0:
                raise ValueError(f'{source_id}: offset must be finite and rate must be positive')
            self.start = -self.offset / self.rate
            self.end = ((info.frame_count - 1) / info.fps - self.offset) / self.rate
            self.cadence = self.rate * info.fps

    def select(self, reference_time):
        if reference_time < self.start - 1e-8 or reference_time > self.end + 1e-8:
            raise ValueError(f'{self.source_id}: alignment extrapolation is forbidden')
        if self.reference is not None:
            continuous = float(np.interp(reference_time * self.reference_fps,
                                         self.reference, self.native))
        else:
            continuous = (self.offset + self.rate * reference_time) * self.info.fps
        native = int(math.floor(continuous + .5 + 1e-9))
        if not 0 <= native < self.info.frame_count:
            raise ValueError(f'{self.source_id}: mapped frame {native} is outside video')
        return native, float((native - continuous) / self.info.fps)


def plan_comparison(infos, alignment, *, fps=None, start_seconds=None, end_seconds=None):
    reference_fps = infos['joint'].fps
    declared = alignment.get('reference_fps')
    # CFR encoders can rationalize the original rate by a few parts per million;
    # native IDs remain identical. Reject meaningful timeline differences.
    if declared is not None and abs(float(declared) - reference_fps) > max(1e-4, reference_fps * 1e-5):
        raise ValueError('Alignment reference_fps differs from joint video; native IDs would be wrong')
    specs = alignment.get('sources', {})
    for source_id, spec in specs.items():
        if source_id in infos and spec.get('path') and Path(spec['path']).resolve() != infos[source_id].path:
            raise ValueError(f'{source_id}: alignment path does not match supplied video')
    if 'frames' in alignment:
        return None, plan_explicit_frames(infos, alignment, fps=fps,
            start_seconds=start_seconds, end_seconds=end_seconds)
    mappings = {}
    for source_id, info in infos.items():
        spec = specs.get(source_id, {'offset_s': 0., 'rate': 1.}
                         if source_id in ('joint', 'mano') else {})
        if spec.get('path') and Path(spec['path']).resolve() != info.path:
            raise ValueError(f'{source_id}: alignment path does not match supplied video')
        mappings[source_id] = FrameMapping(source_id, info, spec, reference_fps)
    start = max(m.start for m in mappings.values())
    end = min(m.end for m in mappings.values())
    if alignment.get('common_start_ref') is not None:
        start = max(start, float(alignment['common_start_ref']) / reference_fps)
    if alignment.get('common_end_ref') is not None:
        end = min(end, float(alignment['common_end_ref']) / reference_fps)
    if start_seconds is not None and not math.isfinite(start_seconds):
        raise ValueError('Start time must be finite')
    if end_seconds is not None and not math.isfinite(end_seconds):
        raise ValueError('End time must be finite')
    if start_seconds is not None:
        start = max(start, start_seconds)
    if end_seconds is not None:
        end = min(end, end_seconds)
    if not math.isfinite(start) or not math.isfinite(end) or end < start:
        raise ValueError('Aligned sources have no common valid frame interval')
    maximum_fps = min(m.cadence for m in mappings.values())
    output_fps = float(maximum_fps if fps is None else fps)
    if not math.isfinite(output_fps) or output_fps <= 0 or output_fps > maximum_fps + 1e-6:
        raise ValueError(f'Output FPS must be positive and <= {maximum_fps:.9f} to avoid repeated source frames')
    count = int(math.floor((end - start) * output_fps + 1e-7)) + 1
    return mappings, {'reference_fps': reference_fps, 'start_seconds': start,
                      'end_seconds_inclusive': end, 'fps': output_fps,
                      'frame_count': count, 'maximum_without_repeated_frames_fps': maximum_fps}


def plan_explicit_frames(infos, alignment, *, fps=None, start_seconds=None, end_seconds=None):
    """Keep an externally verified discrete correspondence without global downsampling."""
    reference_fps = infos['joint'].fps
    output_fps = float(fps if fps is not None else alignment.get('output_fps', 0))
    if not math.isfinite(output_fps) or output_fps <= 0:
        raise ValueError('Explicit frame plan requires a positive output_fps or --fps')
    low, high = -math.inf, math.inf
    if alignment.get('common_start_ref') is not None:
        low = float(alignment['common_start_ref']) / reference_fps
    if alignment.get('common_end_ref') is not None:
        high = float(alignment['common_end_ref']) / reference_fps
    for boundary in (start_seconds, end_seconds):
        if boundary is not None and not math.isfinite(boundary):
            raise ValueError('Requested interval must be finite')
    if start_seconds is not None:
        low = max(low, start_seconds)
    if end_seconds is not None:
        high = min(high, end_seconds)
    previous = {key: -1 for key in infos}
    frames = []
    for row in alignment['frames']:
        native = row['source_frame_indices']
        if set(native) != set(infos):
            raise ValueError('Every explicit frame row must name exactly all supplied source IDs')
        for key, value in native.items():
            if (isinstance(value, bool) or not isinstance(value, int)
                    or not 0 <= value < infos[key].frame_count or value <= previous[key]):
                raise ValueError(f'{key}: explicit native IDs must be valid and strictly increasing; no repeated/fill frames')
            previous[key] = value
        if row['reference_frame_index'] != native['joint']:
            raise ValueError('Reference frame ID must equal the joint video native frame ID')
        reference_time = native['joint'] / reference_fps
        if low - 1e-8 <= reference_time <= high + 1e-8:
            frames.append({'reference_frame_index': native['joint'],
                           'source_frame_indices': dict(native)})
    if not frames:
        raise ValueError('Explicit plan has no frames in the common valid interval')
    return {'timing_mode': 'explicit_native_frame_plan', 'reference_fps': reference_fps,
            'start_seconds': frames[0]['reference_frame_index'] / reference_fps,
            'end_seconds_inclusive': frames[-1]['reference_frame_index'] / reference_fps,
            'fps': output_fps, 'frame_count': len(frames), 'frame_plan': frames}


class SequentialVideo:
    def __init__(self, info):
        self.info = info
        self.capture = cv2.VideoCapture(str(info.path))
        self.index = -1
        if not self.capture.isOpened():
            raise ValueError(f'Cannot decode {info.path}')

    def read(self, target):
        if target <= self.index:
            raise ValueError(f'Non-increasing frame selection for {self.info.path}: {target} after {self.index}')
        while self.index < target:
            if not self.capture.grab():
                raise RuntimeError(f'Decoder ended before requested native frame {target}: {self.info.path}')
            self.index += 1
        success, frame = self.capture.retrieve()
        if not success or frame is None:
            raise RuntimeError(f'Decoder failed at native frame {target}: {self.info.path}')
        if frame.shape[:2] != (self.info.height, self.info.width):
            raise RuntimeError(f'Source changed resolution: {self.info.path}')
        return frame

    def close(self):
        self.capture.release()


def make_panel(image, label, index, source_time, reference_time, width, height):
    ui_scale = max(1., width / 800.)
    header = min(round(54 * ui_scale), height // 2)
    scale = min(width / image.shape[1], (height - header) / image.shape[0])
    size = (max(1, round(image.shape[1] * scale)), max(1, round(image.shape[0] * scale)))
    resized = cv2.resize(image, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    panel = np.full((height, width, 3), (18, 20, 23), np.uint8)
    x, y = (width - size[0]) // 2, header + (height - header - size[1]) // 2
    panel[y:y + size[1], x:x + size[0]] = resized
    cv2.putText(panel, label, (round(12 * ui_scale), round(23 * ui_scale)),
                cv2.FONT_HERSHEY_SIMPLEX, .65 * ui_scale, (245, 245, 245),
                max(1, round(ui_scale)), cv2.LINE_AA)
    cv2.putText(panel, f'native {index} | source {source_time:.3f}s | ref {reference_time:.3f}s',
                (round(12 * ui_scale), round(44 * ui_scale)), cv2.FONT_HERSHEY_SIMPLEX,
                .43 * ui_scale, (190, 200, 210), max(1, round(ui_scale)), cv2.LINE_AA)
    return panel


def export_comparison(external_videos, joint_video, mano_video, output, alignment, *,
                      external_labels=None, metadata=None, layout='grid', panel_width=800,
                      panel_height=600, fps=None, start_seconds=None, end_seconds=None,
                      crf=18, progress=True, overwrite=False):
    external_videos = list(external_videos)
    if not external_videos:
        raise ValueError('At least one external video is required')
    if min(panel_width, panel_height) < 100 or panel_width % 2 or panel_height % 2:
        raise ValueError('Panel dimensions must be even and >=100 pixels')
    if layout not in ('grid', 'row'):
        raise ValueError('Layout must be grid or row')
    if external_labels is not None and len(external_labels) != len(external_videos):
        raise ValueError('Provide one --external-label for each --external-video')
    if not 0 <= crf <= 51:
        raise ValueError('CRF must be in [0, 51]')
    infos = {f'external{i}': VideoInfo.inspect(path) for i, path in enumerate(external_videos)}
    infos.update(joint=VideoInfo.inspect(joint_video), mano=VideoInfo.inspect(mano_video))
    mappings, plan = plan_comparison(infos, alignment, fps=fps,
                                    start_seconds=start_seconds, end_seconds=end_seconds)
    order = ['external0', 'joint'] + [f'external{i}' for i in range(1, len(external_videos))] + ['mano']
    labels = {f'external{i}': label for i, label in enumerate(external_labels or
              ['REFERENCE' if len(external_videos) == 1 else f'REFERENCE {i + 1}' for i in range(len(external_videos))])}
    labels.update(joint='Ego-Metric-Hand JOINT', mano='Ego-Metric-Hand MANO')
    output = Path(output).resolve()
    if output.suffix.lower() != '.mp4':
        raise ValueError('Output must be an MP4 file')
    if output in {v.path for v in infos.values()}:
        raise ValueError('Output must not replace a source video')
    if output.exists() and not overwrite:
        raise FileExistsError(f'Output already exists: {output}; use --overwrite explicitly')
    cache = ROOT / '.cache' / 'external_comparison' / hashlib.sha256(str(output).encode()).hexdigest()[:16]
    cache.mkdir(parents=True, exist_ok=True)
    metadata = Path(metadata).resolve() if metadata else cache / 'comparison.json'
    if metadata == output or metadata in {v.path for v in infos.values()}:
        raise ValueError('Metadata must not replace a video')
    metadata.parent.mkdir(parents=True, exist_ok=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(output.stem + '.partial.mp4')
    if partial.exists():
        raise FileExistsError(f'Unfinished output exists: {partial}; inspect/remove it before retrying')
    columns = len(order) if layout == 'row' else (2 if len(order) == 4 else math.ceil(math.sqrt(len(order))))
    rows = math.ceil(len(order) / columns)
    resolution = [columns * panel_width, rows * panel_height]
    frame_log = cache / 'frame_mapping.jsonl'
    encoder_log = cache / 'ffmpeg.log'
    fps_fraction = Fraction(plan['fps']).limit_denominator(1_000_000)
    report = {'schema': SCHEMA, 'status': 'running', 'output': str(output),
              'output_resolution': resolution, 'layout': layout, 'panel_order': order,
              'labels': labels, 'plan': {key: value for key, value in plan.items() if key != 'frame_plan'},
              'alignment': alignment,
              'sources': {key: info.metadata() for key, info in infos.items()},
              'frame_mapping_jsonl': str(frame_log), 'encoder_log': str(encoder_log),
              'display_resize_only': True, 'image_crop': False, 'audio_included': False,
              'limitations': ['Independent source images; no cross-method coordinate overlay or accuracy ground truth.',
                  'Frame-index time is frame_index / header FPS (constant-frame-rate inputs required).',
                  'Anchor interiors use a piecewise linear correspondence and nearest existing source image; match uncertainty is not removed.',
                  'Explicit frame plans use their declared output clock; native reference gaps are retained in frame IDs and may have unequal elapsed time.',
                  'Review images are letterboxed/resized; original intrinsics and videos are untouched.']}
    metadata.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    decoders = {}
    process = None
    try:
        for key, info in infos.items():
            decoders[key] = SequentialVideo(info)
        with encoder_log.open('wb') as errors, frame_log.open('w', encoding='utf-8') as mapping_log:
            command = [_ffmpeg(), '-hide_banner', '-loglevel', 'warning', '-y', '-f', 'rawvideo',
                       '-pixel_format', 'bgr24', '-video_size', f'{resolution[0]}x{resolution[1]}',
                       '-framerate', str(fps_fraction), '-i', 'pipe:0', '-an', '-c:v', 'libx264',
                       '-preset', 'veryfast', '-crf', str(crf), '-pix_fmt', 'yuv420p',
                       '-threads', '2', '-movflags', '+faststart', str(partial)]
            process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errors)
            maximum_error = {key: 0. for key in infos}
            first_frames = last_frames = None
            for index in tqdm(range(plan['frame_count']), disable=not progress,
                              desc='External comparison', unit='frame'):
                explicit = plan.get('frame_plan')
                reference_time = (explicit[index]['reference_frame_index'] / plan['reference_fps']
                                  if explicit else plan['start_seconds'] + index / plan['fps'])
                canvas = np.full((resolution[1], resolution[0], 3), (18, 20, 23), np.uint8)
                actual = {}
                for panel_index, key in enumerate(order):
                    native, time_error = ((explicit[index]['source_frame_indices'][key], 0.)
                                          if explicit else mappings[key].select(reference_time))
                    frame = decoders[key].read(native)
                    panel = make_panel(frame, labels[key], native, native / infos[key].fps,
                                       reference_time, panel_width, panel_height)
                    row, col = divmod(panel_index, columns)
                    canvas[row * panel_height:(row + 1) * panel_height,
                           col * panel_width:(col + 1) * panel_width] = panel
                    actual[key] = {'frame_index': native, 'source_time_s': native / infos[key].fps,
                                   'nearest_frame_rounding_error_s': time_error}
                    maximum_error[key] = max(maximum_error[key], abs(time_error))
                process.stdin.write(canvas.tobytes())
                mapping_log.write(json.dumps({'output_frame_index': index,
                    'output_time_s': index / plan['fps'],
                    'reference_time_s': reference_time, 'sources': actual}) + '\n')
                if first_frames is None:
                    first_frames = actual
                last_frames = actual
            process.stdin.close()
            if process.wait() != 0:
                raise RuntimeError(f'FFmpeg failed; inspect {encoder_log}')
        check = VideoInfo.inspect(partial)
        if check.frame_count != plan['frame_count'] or [check.width, check.height] != resolution:
            raise RuntimeError('Encoded video count or dimensions differ from planned frames')
        _verify_video(partial, plan['frame_count'], resolution)
        partial.replace(output)
        report.update(status='complete', first_frames=first_frames, last_frames=last_frames,
                      maximum_nearest_frame_rounding_error_s=maximum_error,
                      full_decode_verified=True)
        LOGGER.info('Wrote %s (%s frames); metadata: %s', output, plan['frame_count'], metadata)
    except BaseException as error:
        report.update(status='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        if process is not None and process.poll() is None:
            if process.stdin and not process.stdin.closed:
                try:
                    process.stdin.close()
                except OSError:
                    pass
            process.terminate()
            process.wait()
        for decoder in decoders.values():
            decoder.close()
        if partial.exists():
            partial.unlink()
        metadata.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--external-video', action='append', required=True, type=Path)
    parser.add_argument('--external-label', action='append')
    parser.add_argument('--joint-video', required=True, type=Path)
    parser.add_argument('--mano-video', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    alignment_group = parser.add_mutually_exclusive_group(required=True)
    alignment_group.add_argument('--alignment-json', type=Path)
    alignment_group.add_argument('--external-offset-s', type=float, action='append',
        help='One explicit offset per external video; source_t = offset + rate * joint_t')
    parser.add_argument('--external-rate', type=float, action='append')
    parser.add_argument('--metadata', type=Path, help='Defaults to the private project cache')
    parser.add_argument('--layout', choices=('grid', 'row'), default='grid')
    parser.add_argument('--panel-width', type=int, default=800)
    parser.add_argument('--panel-height', type=int, default=600)
    parser.add_argument('--fps', type=float,
        help='Default: slowest aligned cadence, or the explicit frame plan output_fps')
    parser.add_argument('--start-seconds', type=float)
    parser.add_argument('--end-seconds', type=float)
    parser.add_argument('--crf', type=int, default=18)
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--no-progress', action='store_true')
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    if args.alignment_json:
        if args.external_rate is not None:
            parser.error('--external-rate is only used with --external-offset-s')
        alignment = json.loads(args.alignment_json.read_text(encoding='utf-8-sig'))
        alignment['alignment_file'] = str(args.alignment_json.resolve())
    else:
        if len(args.external_offset_s) != len(args.external_video):
            parser.error('Provide one --external-offset-s for each --external-video')
        rates = args.external_rate or [1.] * len(args.external_video)
        if len(rates) != len(args.external_video):
            parser.error('Provide one --external-rate for each --external-video')
        alignment = {'sources': {f'external{i}': {'offset_s': offset, 'rate': rate}
                     for i, (offset, rate) in enumerate(zip(args.external_offset_s, rates))}}
    return export_comparison(args.external_video, args.joint_video, args.mano_video, args.output,
        alignment, external_labels=args.external_label, metadata=args.metadata, layout=args.layout,
        panel_width=args.panel_width, panel_height=args.panel_height, fps=args.fps,
        start_seconds=args.start_seconds, end_seconds=args.end_seconds, crf=args.crf,
        progress=not args.no_progress, overwrite=args.overwrite)


if __name__ == '__main__':
    main()
