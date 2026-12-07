"""Native capture alignment must be nearest, one-use and bounded in memory."""
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ego_hand_pipeline.synchronization import iter_synchronized, observation_rows


def serialized(stamps):
    return ''.join(json.dumps({'timestamp_ns': stamp, 'frame_index': i})+'\n'
        for i, stamp in enumerate(stamps))


class SynchronizationTests(unittest.TestCase):
    def inputs(self, directory, reference, second):
        root = Path(directory)
        manifests = []
        for camera, stamps in (('m02', reference), ('m03', second)):
            path = root/(camera+'.jsonl')
            path.write_text(serialized(stamps), encoding='utf-8')
            manifests.append({'camera_id': camera, 'frames_path': str(path)})
        return manifests

    def test_nearest_capture_wins_over_first_inside_tolerance(self):
        with tempfile.TemporaryDirectory() as directory:
            manifests = self.inputs(directory, [100, 200], [91, 99, 103, 199, 204])
            rows = list(iter_synchronized(manifests, tolerance_ns=10))
        self.assertEqual([r['frames']['m03']['timestamp_ns'] for r in rows], [99, 199])

    def test_later_capture_can_be_nearer_and_ties_choose_earlier(self):
        with tempfile.TemporaryDirectory() as directory:
            manifests = self.inputs(directory, [100, 200], [96, 101, 198, 202])
            rows = list(iter_synchronized(manifests, tolerance_ns=10))
        self.assertEqual([r['frames']['m03']['timestamp_ns'] for r in rows], [101, 198])

    def test_slow_camera_is_never_reused_or_forward_filled(self):
        with tempfile.TemporaryDirectory() as directory:
            manifests = self.inputs(directory, [100, 103, 106, 200], [101, 205])
            rows = list(iter_synchronized(manifests, tolerance_ns=5))
        self.assertEqual([r['frames']['m03']['timestamp_ns'] if r['frames']['m03'] else None
            for r in rows], [101, None, None, 205])
        self.assertEqual([r['reference_frame_index'] for r in rows], [0, 1, 2, 3])

    def test_missing_view_does_not_discard_reference_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            manifests = self.inputs(directory, [100, 200, 300], [])
            rows = list(iter_synchronized(manifests, tolerance_ns=0))
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(r['frames']['m03'] is None for r in rows))

    def test_nonmonotonic_native_timestamps_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            manifests = self.inputs(directory, [100, 200], [101, 100])
            with self.assertRaisesRegex(ValueError, 'Nonmonotonic'):
                list(iter_synchronized(manifests, tolerance_ns=5))

    def test_close_releases_every_open_file_without_reading_full_sequence(self):
        streams = {'ref': io.StringIO(serialized(range(100, 10000, 100))),
            'other': io.StringIO(serialized(range(101, 10000, 100)))}
        positions = {}

        def opened(path, *args, **kwargs):
            return streams[str(path)]

        manifests = [{'camera_id': 'm02', 'frames_path': 'ref'},
            {'camera_id': 'm03', 'frames_path': 'other'}]
        with patch.object(Path, 'open', opened):
            rows = iter_synchronized(manifests, tolerance_ns=3)
            next(rows)
            positions = {name: stream.tell() for name, stream in streams.items()}
            self.assertTrue(all(pos < 200 for pos in positions.values()))
            rows.close()
        self.assertTrue(all(stream.closed for stream in streams.values()))

    def test_error_in_first_nonreference_read_closes_previously_opened_streams(self):
        streams = {'first': io.StringIO(serialized([101])),
            'bad': io.StringIO('{invalid json\n')}
        manifests = [{'camera_id': 'm02', 'frames_path': 'ref'},
            {'camera_id': 'm01', 'frames_path': 'first'},
            {'camera_id': 'm03', 'frames_path': 'bad'}]
        with patch.object(Path, 'open', lambda path, *a, **k: streams[str(path)]):
            with self.assertRaises(json.JSONDecodeError):
                next(iter_synchronized(manifests))
        self.assertTrue(all(stream.closed for stream in streams.values()))


if __name__ == '__main__':
    unittest.main()
