"""Association sidecars preserve native capture streams and original evidence."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ego_hand_pipeline.config import TrackingConfig
from ego_hand_pipeline.multiview_association import associate_observations
from ego_hand_pipeline.tracking import missing_hand


class FakeAssociation:
    calls = 0

    def __init__(self, manifests, tracking_config=None):
        pass

    def process(self, packet):
        type(self).calls += 1
        result = copy.deepcopy(packet)
        for row in result['frames'].values():
            if row is not None:
                row['multiview_identity'] = {'applied': True, 'current_capture_only': True}
        return result

    def summary(self):
        return {'packets': self.calls}


class MultiviewAssociationStreamTests(unittest.TestCase):
    def make_manifests(self, root):
        manifests = []
        for cam, stamps in (('m01', [5, 10, 20, 30, 35]), ('m02', [10, 20, 30])):
            path = root/f'{cam}.jsonl'
            rows = [{'camera_id': cam, 'frame_index': index, 'timestamp_ns': stamp*10_000_000,
                'resolution': [100, 80], 'sdk_candidates': [],
                'hands': {side: missing_hand(side) for side in ('right', 'left')}}
                for index, stamp in enumerate(stamps)]
            path.write_text(''.join(json.dumps(row)+'\n' for row in rows), encoding='utf-8')
            manifests.append({'complete': True, 'camera_id': cam, 'selected_hands': ['right', 'left'],
                'frame_count': len(rows), 'frames_path': str(path)})
        return manifests

    def test_native_rows_preserved_and_completed_sidecars_are_reused_without_reassociation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); manifests = self.make_manifests(root)
            originals = {m['camera_id']: Path(m['frames_path']).read_bytes() for m in manifests}
            FakeAssociation.calls = 0
            with patch('ego_hand_pipeline.cross_view_identity.CrossViewHandAssociator', FakeAssociation):
                output = associate_observations(manifests, TrackingConfig(), root/'associated')
                self.assertEqual(FakeAssociation.calls, 3)
                repeated = associate_observations(manifests, TrackingConfig(), root/'associated')
                self.assertEqual(output, repeated)
                self.assertEqual(FakeAssociation.calls, 3)
            for old, new in zip(manifests, output):
                self.assertEqual(Path(old['frames_path']).read_bytes(), originals[old['camera_id']])
                rows = [json.loads(line) for line in Path(new['frames_path']).read_text(encoding='utf-8').splitlines()]
                before = [json.loads(line) for line in originals[old['camera_id']].decode().splitlines()]
                self.assertEqual(len(rows), len(before))
                self.assertEqual([row['frame_index'] for row in rows], list(range(len(before))))
                self.assertEqual([row['timestamp_ns'] for row in rows], [row['timestamp_ns'] for row in before])
                self.assertEqual([row['sdk_candidates'] for row in rows], [row['sdk_candidates'] for row in before])
                if old['camera_id'] == 'm01':
                    self.assertFalse(rows[0]['multiview_identity']['applied'])
                    self.assertTrue(rows[1]['multiview_identity']['applied'])
                    self.assertFalse(rows[-1]['multiview_identity']['applied'])
            Path(output[0]['frames_path']).write_text('{}\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'changed after completion'):
                associate_observations(manifests, TrackingConfig(), root/'associated')

    def test_changed_source_and_single_hand_cannot_reuse_the_sidecar(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); manifests = self.make_manifests(root)
            with patch('ego_hand_pipeline.cross_view_identity.CrossViewHandAssociator', FakeAssociation):
                associate_observations(manifests, TrackingConfig(), root/'associated')
            with Path(manifests[0]['frames_path']).open('a', encoding='utf-8') as stream:
                stream.write('{}\n')
            with self.assertRaisesRegex(ValueError, 'input or implementation changed'):
                associate_observations(manifests, TrackingConfig(), root/'associated')
            manifests[0]['selected_hands'] = ['right']
            with self.assertRaisesRegex(ValueError, 'both hands'):
                associate_observations(manifests, TrackingConfig(), root/'other')


if __name__ == '__main__':
    unittest.main()
