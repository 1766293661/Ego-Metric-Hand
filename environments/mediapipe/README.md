# MediaPipe worker environment

This isolated Python 3.12 uv project installs official MediaPipe wheels. The
main Python 3.10 environment runs geometry and MANO fitting. No MediaPipe Git
checkout, local C++ build or RTMPose environment is required.

From the repository root:

```bash
uv sync --project environments/mediapipe --locked --python 3.12
```

The pipeline discovers `environments/mediapipe/.venv/Scripts/python.exe` on
Windows or `environments/mediapipe/.venv/bin/python` on Linux/macOS. An explicit
`--mediapipe-python` overrides discovery. Download the task from the root:

```bash
python scripts/download_models.py
```

Each camera owns an independent synchronous VIDEO detector with monotonic
capture timestamps. Optional recovery runs stateless IMAGE inference on
requested current frames, with all crop/rotation/reflection pixels restored
to the original image before calibrated geometry is applied.

`x_norm * width`, `y_norm * height` are native pixels. SDK z/world landmarks
remain hand-relative diagnostics, not calibrated camera translation. The SDK
does not provide per-point localization confidence. A finite in-image point
or a high handedness score does not establish anatomical landmark accuracy.

Task URL and SHA256 are pinned in `scripts/download_models.py`. This environment,
downloaded models and generated observations are ignored by Git.
