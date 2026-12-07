"""Progress reports stay independent of run results and support older workers."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ego_hand_pipeline.run_status import (collect_recording_status,
    write_pipeline_status, monitor_runs, status_text)
from ego_hand_pipeline.config import PipelineConfig


class RunStatusTests(unittest.TestCase):
    def test_partial_camera_frames_are_visible_before_any_recording_completes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for cam, processed, total, complete in [('m01', 50, 100, False), ('m03', 50, 50, True)]:
                path = root/'work/observations'/cam/'progress.json'
                path.parent.mkdir(parents=True)
                path.write_text(json.dumps({'frames_processed': processed, 'total_frames': total,
                    'complete': complete, 'elapsed_s': 10}), encoding='utf-8')
            row = collect_recording_status(root/'work', root/'public/ego01')
            self.assertEqual(row['stage'], 'extract')
            self.assertEqual((row['completed'], row['total']), (100, 150))
            self.assertEqual(row['fps'], 10)
            self.assertEqual(row['eta_seconds'], 5)
            self.assertIn('m01 50/100', status_text(row))

    def test_old_fitting_log_reports_window_counts_and_moving_rate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            work, public = root/'work', root/'public/ego01'
            work.mkdir(); public.mkdir(parents=True)
            (work/'camera_manifests.json').write_text(json.dumps([{'camera_id': 'm02', 'frame_count': 1000}]))
            (public/'ego01.log').write_text(
                '2026-12-02 13:20:00,000 INFO Fitted 2 hand(s), committed 40 packets, total 80; window 10s\n'
                '2026-12-02 13:20:10,000 INFO Fitted 2 hand(s), committed 40 packets, total 120; window 10s\n')
            row = collect_recording_status(work, public)
            self.assertEqual(row['stage'], 'optimize')
            self.assertEqual(row['completed'], 120)
            self.assertEqual(row['fps'], 4)
            self.assertEqual(row['eta_seconds'], 220)

    def test_current_stage_snapshot_and_failed_write_are_nonessential(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_pipeline_status(root, stage='export', label='Video export',
                completed=120, total=180, duration_s=12, details={'camera_id': 'm01'})
            row = collect_recording_status(root, root/'public')
            self.assertEqual(row['stage'], 'export')
            self.assertEqual(row['fps'], 10)
            with patch('pathlib.Path.write_text', side_effect=PermissionError('locked')):
                write_pipeline_status(root, stage='optimize')
            self.assertEqual(collect_recording_status(root, root/'public')['stage'], 'export')

    def test_status_monitor_snapshot_is_read_only_and_preview_is_separate(self):
        import io
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root/'.cache/runs/person'
            cache.mkdir(parents=True)
            (cache/'recording_mapping.json').write_text(json.dumps({'recordings': [{'recording_id': 'ego01'}]}))
            write_pipeline_status(cache/'ego01', stage='optimize', completed=100, total=1000)
            write_pipeline_status(cache/'ego01/preview_8', stage='done', completed=8, total=8, status='complete')
            before = {str(p): p.read_bytes() for p in root.rglob('*') if p.is_file()}
            config = PipelineConfig(subject_id='person', output_dir=str(root/'public'))
            output = io.StringIO()
            with patch('sys.stdout', output):
                self.assertEqual(monitor_runs(root, config, once=True, max_frames=8), 0)
            self.assertIn('8/8', output.getvalue())
            after = {str(p): p.read_bytes() for p in root.rglob('*') if p.is_file()}
            self.assertEqual(before, after)


if __name__ == '__main__':
    unittest.main()
