"""Process-local compatibility for upstream MANO/chumpy on modern NumPy.

Call before importing MANO/chumpy; no third-party source is changed.
"""

import inspect
import os
from pathlib import Path
import sys


def apply():
    cache_root = Path(os.environ.get("EGO_HAND_CACHE", Path.cwd()/".cache"))
    for variable, subfolder in {
        "MPLCONFIGDIR": "matplotlib", "TORCH_HOME": "torch",
    }.items():
        local_cache = cache_root / subfolder
        local_cache.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault(variable, str(local_cache))
    if sys.platform == "win32":
        os.environ.setdefault("PYOPENGL_PLATFORM", "win32")
    if not hasattr(inspect, "getargspec"):
        inspect.getargspec = inspect.getfullargspec
    import numpy as np
    for name, value in {
        "bool": bool, "int": int, "float": float, "complex": complex,
        "object": object, "str": str, "unicode": str,
    }.items():
        if name not in np.__dict__:
            setattr(np, name, value)
