"""Quality-gate output renders current 2D without any MANO or pose records."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from ego_hand_pipeline.exporting import render_2d_only


class CvEncoder:
    """Uncompressed-input encoder test adapter; verifies the actual video stream."""
    def __init__(self, path, size, fps):
        self.writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), fps, size)
        self.size = size
        self.stdin = self
        self.closed = False
    def write(self, data):
        w, h = self.size
        self.writer.write(np.frombuffer(data, np.uint8).reshape(h, w, 3))
    def close(self):
        self.writer.release(); self.closed = True
    def wait(self): return 0


class TwoDimensionalOnlyExportTests(unittest.TestCase):
    def scene(self, root, cam='cam0'):
        path = root/'input.mp4'
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 30., (160, 120))
        for _ in range(5): writer.write(np.full((120, 160, 3), 70, np.uint8))
        writer.release()
        frames = root/f'{cam}.jsonl'
        rows = []
        for index in range(5):
            xy = np.tile([70., 60.], (21, 1)); xy[:, 0] += np.arange(21)
            hand = {'detected': index in (1, 2, 3), 'hand_detected': index in (1, 2, 3),
                'observed': index in (1, 2, 3), 'is_prediction': index == 2,
                'point_valid_mask': [True]*21, 'keypoints': xy.tolist()}
            rows.append({'camera_id': cam, 'frame_index': index, 'timestamp_ns': index*33_333_333,
                         'hands': {'right': hand}})
        frames.write_text(''.join(json.dumps(r)+'\n' for r in rows))
        return {'camera_id': cam, 'resolution': [160, 120], 'frame_count': 5,
                'frames_path': str(frames), 'source_video': str(path), 'fps': 30.,
                'selected_hands': ['right'], 'observation_image_space': 'raw',
                'rectification': {'enabled': False}}

    def test_full_timeline_only_genuine_pixels_and_no_model_or_pose_artifacts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); metadata = self.scene(root)
            def encoder(path, size, fps, crf, log, resources):
                instance = CvEncoder(path, size, fps)
                resources.callback(instance.close)
                return instance
            with patch('ego_hand_pipeline.exporting._start_encoder', side_effect=encoder), \
                    patch('ego_hand_pipeline.exporting._prepare_mesh_chunks', side_effect=AssertionError('no mesh')):
                result = render_2d_only([metadata], output_dir=root/'delivery', progress=False, log_dir=root/'logs')
            self.assertFalse(result['three_dimensional_pose_created'])
            self.assertEqual([p.name for p in (root/'delivery').iterdir()], ['delivery_2d.mp4'])
            self.assertEqual(result['videos'][0]['frames'], 5)
            self.assertEqual(result['videos'][0]['resolution'], [160, 120])
            self.assertEqual(result['videos'][0]['pose_draws_per_hand']['right'], 2)
            cap = cv2.VideoCapture(str(root/'delivery/delivery_2d.mp4'))
            images = []
            while True:
                ok, image = cap.read()
                if not ok: break
                images.append(image)
            cap.release()
            self.assertEqual(len(images), 5)
            self.assertGreater(np.abs(images[1].astype(int)-images[0].astype(int)).sum(), 500)
            self.assertLess(np.abs(images[2].astype(int)-images[0].astype(int)).mean(), 2.)

    def test_unrequested_or_missing_display_camera_fails_early(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); metadata = self.scene(root)
            with self.assertRaisesRegex(ValueError, 'Display camera'):
                render_2d_only([metadata], output_dir=root/'delivery', display_camera_id='other')
            with self.assertRaises(ValueError):
                render_2d_only([], output_dir=root/'delivery')


if __name__ == '__main__':
    unittest.main()
