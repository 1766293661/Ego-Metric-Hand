"""Console/file logging that cooperates with tqdm progress bars."""
from __future__ import annotations

import logging
from pathlib import Path


class ProgressHandler(logging.Handler):
    def emit(self, record):
        try:
            from tqdm import tqdm
            tqdm.write(self.format(record))
        except Exception:
            self.handleError(record)


def configure_logging(output: Path, level='INFO', *, filename=None):
    folder = output if filename is not None else output/'logs'
    folder.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    root.setLevel(level)
    for handler in root.handlers[:]:
        root.removeHandler(handler)
        handler.close()
    formatter = logging.Formatter('%(asctime)s %(levelname)s [%(name)s] %(message)s')
    console = ProgressHandler()
    console.setFormatter(formatter)
    log_path = folder/(filename or 'pipeline.log')
    file_handler = logging.FileHandler(log_path, encoding='utf-8')
    file_handler.setFormatter(formatter)
    root.addHandler(console)
    root.addHandler(file_handler)
    return log_path
