"""The extractor retains detections while identity prediction never fills pixels."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from ego_hand_pipeline.config import config_from_dict
from ego_hand_pipeline.data_loader import FramePacket, VideoSource
from ego_hand_pipeline.extraction import extract_camera


def candidate(label, x):
    points = np.zeros((21, 3), np.float32)
    points[:, 0] = x+np.linspace(-.02, .02, 21)
    points[:, 1] = .5+np.linspace(0., .1, 21)
    return {'normalized_landmarks': points, 'handedness_label': label,
        'handedness_score': .99, 'world_landmarks_m_diagnostic': np.zeros((21, 3))}


class IdentityExtractionTests(unittest.TestCase):
    def test_all_sdk_candidates_saved_and_motion_labels_do_not_rewrite_pixels(self):
        class Detector:
            provenance = {'test_double': True}
            def __init__(self, config): self.index = 0
            def process(self, image, timestamp_ms):
                i = self.index; self.index += 1
                if i == 7: return []
                return [candidate('Left' if i < 5 else 'Right', .25+i*.003),
                    candidate('Right', .75-i*.003)]
            def close(self): pass
        def frames(*args, **kwargs):
            for index in range(8):
                yield FramePacket(index, 1000000000+index*33333333,
                    np.zeros((80, 100, 3), np.uint8), 'capture_txt_nanoseconds')
        with tempfile.TemporaryDirectory() as directory:
            config = config_from_dict({'undistort': False, 'hands': 'both',
                'tracking': {'identity_mode': 'trajectory'}})
            with patch('ego_hand_pipeline.extraction.iter_video_frames', frames), \
                    patch('ego_hand_pipeline.extraction.MediaPipeVideoDetector', Detector):
                manifest = extract_camera(VideoSource('mock.mp4', 'm02'), config,
                    directory, progress=False)
            meta = json.loads(manifest.read_text(encoding='utf-8'))
            rows = [json.loads(line) for line in Path(meta['frames_path']).read_text(encoding='utf-8').splitlines()]
            # Establish a supported trajectory before a transient label flip.
            self.assertEqual(len(rows[5]['sdk_candidates']), 2)
            self.assertEqual([c['handedness_label'] for c in rows[5]['sdk_candidates']], ['Right', 'Right'])
            self.assertEqual(rows[5]['hands']['left']['assigned_side'], 'left')
            self.assertEqual(rows[5]['hands']['left']['handedness_label'], 'Right')
            self.assertNotEqual(rows[5]['hands']['left']['source_candidate_id'],
                rows[5]['hands']['right']['source_candidate_id'])
            normalized = rows[5]['sdk_candidates'][0]['normalized_landmarks']
            expected = np.asarray(normalized, np.float32)[:, :2]*[100, 80]
            np.testing.assert_allclose(rows[5]['hands']['left']['keypoints'], expected, atol=2e-5)
            for side in ('left', 'right'):
                self.assertFalse(rows[7]['hands'][side]['observed'])
                self.assertFalse(rows[7]['hands'][side]['predicted'])
                self.assertEqual(rows[7]['hands'][side]['keypoints'][0], [None, None])
            self.assertTrue(meta['all_sdk_candidates_preserved'])


if __name__ == '__main__':
    unittest.main()
