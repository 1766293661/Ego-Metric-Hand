# Third-party dependencies and assets

The repository MIT license covers original pipeline code, not dependencies,
pretrained weights, hand model data or input recordings. No third-party source
package or model weights are vendored.

| Component | Use | Terms |
|---|---|---|
| MediaPipe | Official Python Tasks SDK and downloaded Hand Landmarker | [License](https://github.com/google-ai-edge/mediapipe/blob/master/LICENSE), [task documentation](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker) |
| MANO | User-supplied, independent left/right model files | [MANO terms](https://mano.is.tue.mpg.de/license.html) |
| SMPL-X / smplx | Installed runtime dependency; imported API, not copied code | [SMPL-X terms](https://github.com/vchoutas/smplx/blob/main/LICENSE) |
| PyTorch, NumPy, SciPy, OpenCV, Numba, tqdm, Chumpy | Installed numerical/runtime dependencies | Respective upstream and distribution license files |
| imageio-ffmpeg / FFmpeg | Encoder discovery and executable | [imageio-ffmpeg](https://github.com/imageio/imageio-ffmpeg), [FFmpeg legal information](https://ffmpeg.org/legal.html) |
| WiLoR | Optional external photo-shape adapter | [WiLoR](https://github.com/rolpotamias/WiLoR); obtain its environment and weights separately |

MANO and SMPL-X publish non-commercial research and redistribution restrictions.
Obtain and review the applicable permissions independently; the project MIT
license does not override them. Do not commit MANO PKLs, blend shapes, neutral
model meshes or copied SMPL-X implementation.

`scripts/download_models.py` downloads only a pinned public MediaPipe task from
its official host and verifies SHA256. It does not distribute MANO assets or
bypass model authentication. Downloaded assets go into ignored `models/`.

The selected visual examples in `docs/assets/` were provided for the showcase.
They contain no audio, subject profile or model parameters and are not an
accuracy benchmark. Permissions for visual content are separate from MIT.
