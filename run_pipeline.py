"""Unified entry point for calibrated, streaming MediaPipe/MANO processing."""
from pathlib import Path
import sys

_source = Path(__file__).resolve().parent/'src'
if str(_source) not in sys.path:
    sys.path.insert(0, str(_source))

from ego_hand_pipeline.pipeline import main


if __name__ == '__main__':
    raise SystemExit(main())
