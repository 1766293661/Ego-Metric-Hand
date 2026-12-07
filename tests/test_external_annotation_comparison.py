"""Small real-video checks for synchronized, independent annotation panels."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'compare_external_annotation.py'
SPEC = importlib.util.spec_from_file_location('external_annotation_comparison', SCRIPT)
comparison = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = comparison
SPEC.loader.exec_module(comparison)


class ExternalComparisonTests(unittest.TestCase):
    def test_bounded_native_anchor_mapping_does_not_extrapolate(self):
        info = comparison.VideoInfo(Path('external.mp4'), 30., 100, 100, 80)
        mapping = comparison.FrameMapping('external0', info, {'anchors': [
            {'reference_frame_index': 9, 'source_frame_index': 0},
            {'reference_frame_index': 39, 'source_frame_index': 29},
            {'reference_frame_index': 99, 'source_frame_index': 89},
        ]}, 30.)
        self.assertEqual(mapping.select(9 / 30)[0], 0)
        self.assertEqual(mapping.select(39 / 30)[0], 29)
        self.assertEqual(mapping.select(69 / 30)[0], 59)
        self.assertEqual(mapping.select(99 / 30)[0], 89)
        with self.assertRaisesRegex(ValueError, 'extrapolation'):
            mapping.select(8 / 30)
        with self.assertRaisesRegex(ValueError, 'extrapolation'):
            mapping.select(100 / 30)
        with self.assertRaisesRegex(ValueError, 'ordered'):
            comparison.FrameMapping('external0', info, {'anchors': [
                {'reference_frame_index': 9, 'source_frame_index': 3},
                {'reference_frame_index': 10, 'source_frame_index': 2},
            ]}, 30.)

    def test_explicit_alignment_and_cadence_are_required(self):
        infos = {'external0': comparison.VideoInfo(Path('external.mp4'), 30., 20, 100, 80),
                 'joint': comparison.VideoInfo(Path('joint.mp4'), 60., 40, 100, 80),
                 'mano': comparison.VideoInfo(Path('mano.mp4'), 60., 40, 100, 80)}
        with self.assertRaisesRegex(ValueError, 'explicit'):
            comparison.plan_comparison(infos, {})
        alignment = {'sources': {'external0': {'offset_s': 0., 'rate': 1.}}}
        with self.assertRaisesRegex(ValueError, 'repeated source frames'):
            comparison.plan_comparison(infos, alignment, fps=60.)
        with self.assertRaisesRegex(ValueError, 'reference_fps'):
            comparison.plan_comparison(infos, {**alignment, 'reference_fps': 30.})
        with self.assertRaisesRegex(ValueError, 'no common'):
            comparison.plan_comparison(infos, {'sources': {'external0': {'offset_s': 10., 'rate': 1.}}})

    @staticmethod
    def _video(path, fps, count, color):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), fps, (100, 80))
        if not writer.isOpened():
            raise RuntimeError('Cannot create tiny MP4 fixture')
        try:
            for index in range(count):
                image = np.full((80, 100, 3), color, np.uint8)
                cv2.putText(image, str(index), (3, 15), cv2.FONT_HERSHEY_SIMPLEX, .4, (255, 255, 255), 1)
                writer.write(image)
        finally:
            writer.release()

    def _fixture(self, directory):
        sources = {key: directory / f'{key}.mp4' for key in ('external0', 'external1', 'joint', 'mano')}
        colors = {'external0': (20, 25, 210), 'external1': (25, 190, 20),
                  'joint': (205, 20, 20), 'mano': (20, 190, 190)}
        for key, path in sources.items():
            self._video(path, 4. if key.startswith('external') else 8.,
                        6 if key.startswith('external') else 12, colors[key])
        return sources, colors

    def test_four_panel_export_uses_real_aligned_frames_and_full_separate_views(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            sources, colors = self._fixture(directory)
            alignment = {'sources': {key: {'offset_s': -.25, 'rate': 1.}
                                    for key in ('external0', 'external1')},
                         'matching': {'kind': 'known synthetic native frame correspondence'}}
            output, metadata = directory / 'review.mp4', directory / 'poses' / 'comparison.json'
            report = comparison.export_comparison([sources['external0'], sources['external1']],
                sources['joint'], sources['mano'], output, alignment,
                external_labels=['REFERENCE JOINT', 'REFERENCE MANO'], metadata=metadata,
                panel_width=200, panel_height=160, progress=False)
            self.assertEqual(report['status'], 'complete')
            self.assertTrue(report['full_decode_verified'])
            self.assertEqual(report['plan']['frame_count'], 5)
            self.assertEqual(report['output_resolution'], [400, 320])
            self.assertEqual(report['panel_order'], ['external0', 'joint', 'external1', 'mano'])
            rows = [json.loads(line) for line in Path(report['frame_mapping_jsonl']).read_text().splitlines()]
            self.assertEqual([r['sources']['external0']['frame_index'] for r in rows], list(range(5)))
            self.assertEqual([r['sources']['joint']['frame_index'] for r in rows], [2, 4, 6, 8, 10])
            self.assertEqual(rows[0]['reference_time_s'], .25)
            self.assertEqual(rows[-1]['reference_time_s'], 1.25)
            self.assertFalse(report['image_crop'])
            self.assertEqual(json.loads(metadata.read_text())['status'], 'complete')
            capture = cv2.VideoCapture(str(output))
            try:
                success, frame = capture.read()
                self.assertTrue(success)
                for key, (y, x) in zip(report['panel_order'], [(110, 100), (110, 300), (270, 100), (270, 300)]):
                    np.testing.assert_allclose(frame[y, x], colors[key], atol=12)
                # Side letterboxes remain present rather than cropping the full source image.
                np.testing.assert_allclose(frame[110, 5], (18, 20, 23), atol=8)
            finally:
                capture.release()
            with self.assertRaises(FileExistsError):
                comparison.export_comparison([sources['external0']], sources['joint'], sources['mano'],
                    output, {'sources': {'external0': {'offset_s': 0., 'rate': 1.}}}, progress=False)

    def test_decode_failure_never_publishes_an_incomplete_or_filled_video(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            sources, _ = self._fixture(directory)
            output, metadata = directory / 'review.mp4', directory / 'poses' / 'comparison.json'
            with mock.patch.object(comparison.SequentialVideo, 'read', side_effect=RuntimeError('missing native frame')):
                with self.assertRaisesRegex(RuntimeError, 'missing native frame'):
                    comparison.export_comparison([sources['external0']], sources['joint'], sources['mano'],
                        output, {'sources': {'external0': {'offset_s': 0., 'rate': 1.}}},
                        metadata=metadata, panel_width=200, panel_height=160, progress=False)
            self.assertFalse(output.exists())
            self.assertFalse(output.with_name('review.partial.mp4').exists())
            self.assertEqual(json.loads(metadata.read_text())['status'], 'failed')

    def test_verified_discrete_plan_keeps_native_gaps_and_external_clock(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            sources, _ = self._fixture(directory)
            frames = [{'reference_frame_index': ref, 'source_frame_indices': {
                'external0': external, 'joint': ref, 'mano': ref}}
                for external, ref in enumerate([1, 2, 4, 6])]
            alignment = {'output_fps': 4., 'frames': frames,
                         'matching': {'kind': 'verified discrete matches with a reference-native gap'}}
            report = comparison.export_comparison([sources['external0']], sources['joint'], sources['mano'],
                directory / 'discrete.mp4', alignment, metadata=directory / 'poses' / 'comparison.json',
                panel_width=200, panel_height=160, progress=False)
            self.assertEqual(report['plan']['fps'], 4.)
            self.assertEqual(report['plan']['frame_count'], 4)
            rows = [json.loads(line) for line in Path(report['frame_mapping_jsonl']).read_text().splitlines()]
            self.assertEqual([r['sources']['joint']['frame_index'] for r in rows], [1, 2, 4, 6])
            self.assertEqual([r['sources']['external0']['frame_index'] for r in rows], [0, 1, 2, 3])
            self.assertEqual([r['output_time_s'] for r in rows], [0., .25, .5, .75])
            self.assertEqual([r['reference_time_s'] for r in rows], [.125, .25, .5, .75])
            infos = {key: comparison.VideoInfo.inspect(sources[key]) for key in ('external0', 'joint', 'mano')}
            frames[2]['source_frame_indices']['external0'] = 1
            with self.assertRaisesRegex(ValueError, 'strictly increasing'):
                comparison.plan_comparison(infos, alignment)


if __name__ == '__main__':
    unittest.main()
