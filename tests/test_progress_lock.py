"""Windows status-file readers must not make extraction fail."""
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from ego_hand_pipeline.extraction import _write_progress


class ProgressLockTests(unittest.TestCase):
    def test_transient_reader_lock_retries_atomic_replace(self):
        original = Path.replace
        attempts = []
        def transient(path, target):
            attempts.append(1)
            if len(attempts) < 3:
                raise PermissionError('simulated reader lock')
            return original(path, target)
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory)/'progress.json'
            with patch.object(Path, 'replace', transient), patch('ego_hand_pipeline.extraction.time.sleep'):
                _write_progress(target, frames_processed=2, total_frames=2, started=time.perf_counter(), complete=True)
            self.assertEqual(len(attempts), 3)
            self.assertTrue(json.loads(target.read_text())['complete'])

    def test_status_failure_is_nonfatal(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(Path, 'replace', side_effect=PermissionError('locked')), \
                    patch('ego_hand_pipeline.extraction.time.sleep'), self.assertLogs(level='WARNING'):
                _write_progress(Path(directory)/'progress.json', frames_processed=2,
                    total_frames=2, started=time.perf_counter(), complete=True)
