"""Recording-parent discovery and one-command batch/calibration routing."""
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from ego_hand_pipeline import pipeline


class BatchEntryTests(unittest.TestCase):
    def test_parent_folder_discovers_native_recordings_only(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ('1', '2', 'R15_session'):
                folder = root/name/'camera/m02'
                folder.mkdir(parents=True)
                (folder/'m02.mp4').write_bytes(b'video')
            (root/'notes').mkdir()
            found = pipeline.recording_inputs(root, ['m02'])
            self.assertEqual([p.name for p in found], ['1', '2', 'R15_session'])
            self.assertEqual(pipeline.recording_inputs(root/'1', ['m02']), [root/'1'])

    def test_existing_single_video_remains_single_input(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory)/'m02.mp4'
            video.write_bytes(b'video')
            self.assertEqual(pipeline.recording_inputs(video, ['m02']), [video])

    def test_batch_runs_each_recording_into_its_own_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ('1', '2'):
                folder = root/'inputs'/name/'camera/m02'
                folder.mkdir(parents=True)
                (folder/'m02.mp4').write_bytes(b'video')
            args = pipeline.parser().parse_args(['--input', str(root/'inputs'), '--camera-id', 'm02',
                '--subject', 'test_subject', '--output', str(root/'outputs')])
            with patch.object(pipeline, 'preflight'), patch.object(pipeline, 'configure_logging'), \
                    patch.object(pipeline, 'ROOT', root), \
                    patch.object(pipeline, 'run_recording', return_value=0) as run:
                self.assertEqual(pipeline.run(args), 0)
            self.assertEqual(run.call_count, 2)
            jobs = [call.args[1] for call in run.call_args_list]
            self.assertEqual([Path(j.output_dir).name for j in jobs], ['ego01', 'ego02'])
            self.assertTrue(all(j.subject_id == 'test_subject' for j in jobs))
            report = json.loads((root/'.cache/runs/test_subject/batch_summary.json').read_text())
            self.assertTrue(report['complete'])
            self.assertEqual(report['recording_count'], 2)
            self.assertFalse((root/'outputs/batch_summary.json').exists())

    def test_single_sibling_recording_keeps_its_batch_name(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ('1', '2'):
                folder = root/'inputs'/name/'camera/m02'
                folder.mkdir(parents=True)
                (folder/'m02.mp4').write_bytes(b'video')
            args = pipeline.parser().parse_args(['--input', str(root/'inputs/2'), '--camera-id', 'm02',
                '--subject', 'test_subject', '--output', str(root/'outputs')])
            with patch.object(pipeline, 'preflight'), patch.object(pipeline, 'configure_logging'), \
                    patch.object(pipeline, 'ROOT', root), \
                    patch.object(pipeline, 'run_recording', return_value=0) as run:
                self.assertEqual(pipeline.run(args), 0)
            self.assertEqual(Path(run.call_args.args[1].output_dir).name, 'ego02')

    def test_parallel_recording_children_keep_output_root_and_inherit_resume_limit(self):
        from ego_hand_pipeline.config import PipelineConfig
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root/'outputs'
            plans = [PipelineConfig(input_path=str(root/f'input/{i}'),
                output_dir=str(output/f'ego{i:02d}'), subject_id='test_subject') for i in (1, 2)]
            config = PipelineConfig(output_dir=str(output), subject_id='test_subject', batch_workers=2)
            args = pipeline.parser().parse_args(['--stage', 'all', '--resume', '--max-frames', '180', '--no-progress'])
            calls = []
            class Process:
                def __init__(self, command, **kwargs):
                    child = json.loads(Path(command[command.index('--config')+1]).read_text(encoding='utf-8'))
                    calls.append((command, child))
                def wait(self): return 0
                def poll(self): return 0
            cache = root/'.cache/runs/test_subject'
            summary = {'complete': False, 'recordings': []}
            with patch.object(pipeline, 'ROOT', root), patch.object(pipeline.subprocess, 'Popen', Process):
                self.assertEqual(pipeline.run_parallel_recordings(args, config, plans, cache, summary), 0)
            self.assertEqual(len(calls), 2)
            for command, child in calls:
                self.assertEqual(child['output_dir'], str(output))
                self.assertEqual(child['batch_workers'], 1)
                self.assertIn('--resume', command)
                self.assertEqual(command[command.index('--max-frames')+1], '180')
            self.assertTrue(summary['complete'])
            self.assertEqual([r['recording_id'] for r in summary['recordings']], ['ego01', 'ego02'])

    def test_parallel_failure_keeps_other_completed_recordings_in_summary(self):
        from ego_hand_pipeline.config import PipelineConfig
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plans = [PipelineConfig(input_path=str(root/f'input/{i}'), output_dir=str(root/f'out/ego{i:02d}'),
                subject_id='test_subject') for i in (1, 2)]
            config = PipelineConfig(output_dir=str(root/'out'), subject_id='test_subject', batch_workers=2)
            args = pipeline.parser().parse_args(['--no-progress'])
            class Process:
                def __init__(self, command, **kwargs):
                    self.code = 1 if 'ego01' in command[command.index('--config')+1] else 0
                def wait(self): return self.code
                def poll(self): return self.code
            summary = {'complete': False, 'recordings': []}
            with patch.object(pipeline, 'ROOT', root), patch.object(pipeline.subprocess, 'Popen', Process):
                with self.assertRaisesRegex(RuntimeError, 'completed recordings are preserved'):
                    pipeline.run_parallel_recordings(args, config, plans, root/'cache', summary)
            self.assertEqual(len(summary['recordings']), 2)
            self.assertTrue(summary['recordings'][1]['complete'])
            self.assertFalse(summary['complete'])

    def test_parent_polls_active_recording_progress_before_it_finishes(self):
        from ego_hand_pipeline.config import PipelineConfig
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = PipelineConfig(output_dir=str(root/'out'), subject_id='test_subject', batch_workers=2)
            plans = [PipelineConfig(input_path=str(root/f'input/{i}'), output_dir=str(root/f'out/ego{i:02d}'),
                subject_id='test_subject') for i in (1, 2)]
            args = pipeline.parser().parse_args([])
            release = threading.Event()
            snapshots = []
            class Process:
                pid = 123
                def __init__(self, command, **kwargs): pass
                def wait(self):
                    if not release.wait(timeout=5):
                        raise RuntimeError('Parent did not poll progress while recording was active')
                    return 0
                def poll(self): return 0 if release.is_set() else None
                def terminate(self): release.set()
            def collect(work, public):
                snapshots.append((work, public))
                release.set()
                return {'stage': 'extract', 'label': '2D', 'completed': 61, 'total': 100,
                    'fps': 30., 'eta_seconds': 1.3, 'status': 'running', 'details': {}}
            summary = {'complete': False, 'recordings': []}
            with patch.object(pipeline, 'ROOT', root), patch.object(pipeline.subprocess, 'Popen', Process), \
                    patch('ego_hand_pipeline.run_status.collect_recording_status', side_effect=collect):
                self.assertEqual(pipeline.run_parallel_recordings(args, config, plans, root/'cache', summary), 0)
            self.assertTrue(snapshots)
            self.assertTrue(summary['complete'])

    def test_no_progress_does_not_poll_or_refresh_camera_progress(self):
        from ego_hand_pipeline.config import PipelineConfig
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = PipelineConfig(output_dir=str(root/'out'), subject_id='test_subject', batch_workers=2)
            plans = [PipelineConfig(input_path=str(root/'input'), output_dir=str(root/'out/ego01'),
                subject_id='test_subject')]
            args = pipeline.parser().parse_args(['--no-progress'])
            class Process:
                pid = 123
                def __init__(self, command, **kwargs): pass
                def wait(self): return 0
                def poll(self): return 0
            with patch.object(pipeline, 'ROOT', root), patch.object(pipeline.subprocess, 'Popen', Process), \
                    patch('ego_hand_pipeline.run_status.collect_recording_status') as collect:
                pipeline.run_parallel_recordings(args, config, plans, root/'cache', {'recordings': [], 'complete': False})
            collect.assert_not_called()


if __name__ == '__main__':
    unittest.main()
