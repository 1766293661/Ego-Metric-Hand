"""Test bootstrap for the public source package."""
import sys
from pathlib import Path
_ROOT=Path(__file__).resolve().parents[1]
for _path in (_ROOT/'src',):
    if str(_path) not in sys.path:
        sys.path.insert(0,str(_path))
