# Ego-Metric-Hand

[中文文档](README_zh.md) · [![Tests](https://github.com/1766293661/Ego-Metric-Hand/actions/workflows/tests.yml/badge.svg)](https://github.com/1766293661/Ego-Metric-Hand/actions/workflows/tests.yml)

**High-precision 3D hand annotation powered by subject-specific metric calibration and MANO priors. Lightweight, CPU-ready, and built for monocular and multi-view egocentric video.**

MediaPipe extracts 2D landmarks, trajectory association maintains hand identity, and PyTorch LBFGS fits MANO pose and translation while keeping personal hand shape and physical scale fixed. Both input modes support one or both hands. Reliable 2D observations and accurate camera calibration are essential for precise alignment.

![2D landmarks, joint projections, and MANO projections](docs/assets/annotation_preview.gif)

[Full-width comparison](docs/assets/annotation_overview.jpg) · [Video preview](docs/assets/annotation_preview.mp4)

![Hand annotation detail](docs/assets/hand_detail.jpg)

Selected annotation examples; preview images are cropped or downscaled. Exported videos retain source dimensions and frame count. [Asset notes](docs/assets/README.md).

## Visual comparison

[![ViDiHand2 and Ego-Metric-Hand: matched joint and MANO hand crops](docs/assets/vidihand2_comparison_detail.jpg)](docs/assets/vidihand2_comparison.mp4)

**Left: ViDiHand2 · Right: Ego-Metric-Hand.** Top: joint projections; bottom: MANO meshes. The same action is aligned by image content.

[Play the full 7.5-second comparison](docs/assets/vidihand2_comparison.mp4) · [Full-frame screenshot](docs/assets/vidihand2_comparison_overview.jpg)

## Experimental results

Reported research runs (December 9–10, 2026) highlight the benefit of personal priors and accurate 2D observations:

| Experiment | Absolute MPJPE ↓ |
|---|---|
| HOT3D, 211 Normal hand-frames, all Normal views: generic → annotated personal β | 44.85 → **28.33 mm** (36.8% lower) |
| HOT3D, the same 211 hand-frames and one shared Normal camera: calibrated geometry / WiLoR network-camera output | **30.93 / 58.82 mm** (47.4% lower) |
| ARCTIC / H2O, GT 2D input with fixed personal β, 108 / 305 hand-frames | **4.54 / 1.02 mm** |

These are **conditional results**: real-detection 3D scores use only a frozen, GT-assisted MediaPipe Normal subset; abnormal observations remain in quality/coverage counts. HOT3D uses annotated personal β as extra information and public training clips. GT2D isolates fitting accuracy with a small existing left-hand β approximation; it is not MediaPipe end-to-end accuracy or a ranking against RGB models. The current front end remains limited by occlusion and palm localization.

[Protocol, coverage, β/scale audit, limitations and result data](docs/experiments.md) · [中文实验说明](docs/experiments_zh.md)

## Technical highlights

- **Personal metric priors.** Independent left/right β and measured global scale keep hand shape and bone dimensions consistent throughout a recording. MANO/LBFGS combines robust reprojection, a wrist anchor, statistical pose priors, and temporal constraints.
- **Lightweight CPU processing.** MediaPipe inference, incremental decoding, sliding-window fitting, and chunked storage keep memory use bounded. Configurable camera and hand workers control resource usage.
- **Monocular joint-ray initialization.** Calibrated image rays and fixed MANO palm geometry initialize depth and orientation through PnP and metric pair-distance fitting.
- **Multi-view geometric constraints.** Joint reprojection across synchronized cameras, epipolar consistency checks, and depth-uncertainty-aware triangulation constrain one shared 3D pose per hand.
- **Camera-aware observations and identity.** Detect on original images, then map points into the rectified `new_K` space using the correct Brown or fisheye model. Trajectories maintain hand identity; multi-view mode adds cross-camera association and optional missing-hand recovery.
- **Temporal continuity with explicit provenance.** Rotation and joint acceleration constraints, final 3D smoothing, CubicSpline translation, and SLERP rotation interpolation handle internal gaps without endpoint extrapolation. Measured and interpolated results remain distinguishable.
- **Automatic quality control.** Check observation coverage, gaps, and geometry before fitting. Unsuitable recordings produce only a 2D preview and an explanatory log.

| Mode | Required input | Configuration |
|---|---|---|
| Monocular | One video, camera intrinsics/distortion, personal hand calibration | [monocular.json](configs/monocular.json) |
| Multi-view | At least two synchronized videos, per-camera intrinsics/distortion, shared extrinsics, personal hand calibration | [multiview.json](configs/multiview.json) |

![Pipeline overview](docs/assets/pipeline_overview.svg)

## Tested hardware

Tested and confirmed to run successfully on **Windows 11, Intel Core i5-10400 (2.90 GHz), 16 GB DDR4-2666 RAM, and Intel UHD Graphics 630**, without an NVIDIA GPU. This configuration or comparable, faster hardware is recommended. Processing time depends on video size, recovery workload, and fitting settings; this is not a real-time throughput claim.

## Installation

### First-time setup

In Windows PowerShell:

```powershell
git clone https://github.com/1766293661/Ego-Metric-Hand.git ego_hand_calibration
cd ego_hand_calibration
uv sync --locked --python 3.10
uv sync --project environments/mediapipe --locked --python 3.12
```

The main pipeline and MediaPipe use separate environments. The worker environment is discovered automatically.

### Activate an existing installation

```powershell
cd path\to\ego_hand_calibration
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
& .\.venv\Scripts\Activate.ps1
```

On Linux/macOS, activate with `source .venv/bin/activate`. Alternatively, replace `python` below with `uv run --locked python`.

Download the official MediaPipe task; the script verifies its SHA256:

```bash
python scripts/download_models.py
```

Obtain the corresponding models from the [official MANO website](https://mano.is.tue.mpg.de/) and place them in `models/mano/MANO_RIGHT.pkl` and `models/mano/MANO_LEFT.pkl`. A single-hand run only needs that side's model. Override paths with `--mano-model right=... --mano-model left=...`.

WiLoR is needed only for optional photo-based β estimation. Existing β and scale can be imported directly. Photo calibration requires its [upstream code and assets](https://github.com/rolpotamias/WiLoR); setup details are in the [calibration guide](docs/calibration.md).

## Personal calibration

Calibrate each physical hand independently, once per person. The resulting profile is shared by monocular and multi-view runs.

![Hand and ruler calibration setup](docs/assets/calibration_setup.svg)

| Available material | Template |
|---|---|
| Existing β and global scale | [Parameter import](configs/calibration/subject.example.json) |
| Existing β and measured MCP5–MCP17 width | [Metric scale calibration](configs/calibration/subject.metric.example.json) |
| Clear photographs and a verified ruler reference | [Photo calibration with optional WiLoR](configs/calibration/subject.photos.example.json) |

Copy the appropriate template into `configs/local/`, replace the example values, and set the subject ID. For an existing-parameter profile:

```bash
python run_pipeline.py --config configs/monocular.json --stage calibrate --input . --subject example_person --hands both --calibration-config configs/local/example_person.parameters.json
```

Profiles are saved to `calibration/subjects/example_person/` as `right.json`, `left.json`, and `subject.json`. Use `--hands right`, `left`, or `both`; replacing a profile requires `--overwrite-calibration`. Template zeros and `scale=1` are placeholders, not personal calibration.

For photo calibration, keep the hand and ruler approximately coplanar and fingers naturally separated. The ruler can be diagonal. A planar homography requires at least four noncollinear pixel/mm correspondences and the actual ruler dimensions. Photo calibration needs reviewed correspondences and an explicitly configured WiLoR environment. See the [complete calibration workflow](docs/calibration.md) for commands, path conventions, and checks.

## Annotation

Run commands from the project root. Set input paths, subject ID, camera calibration, and model paths in the chosen JSON configuration; command-line arguments override it.

### Single-camera input

Edit [configs/monocular.json](configs/monocular.json), then run:

```bash
python run_pipeline.py --config configs/monocular.json --subject example_person --hands both
```

Select exactly one camera. Supply its real `K`, `D`, distortion model, and resolution using the [camera format example](configs/cameras/monocular.example.json). Its own coordinate system has identity extrinsics; without capture timestamps, the pipeline records an FPS-derived time axis. Monocular depth and occluded poses remain dependent on physical and pose priors.

### Multi-camera input

Prepare at least two synchronized videos with one integer capture timestamp in nanoseconds per frame:

```text
data/multiview/recording01/
├── cam0.mp4
├── cam0.txt
├── cam1.mp4
└── cam1.txt
```

Edit [configs/multiview.json](configs/multiview.json) and provide real [camera calibration](configs/cameras/multiview.example.json), then run:

```bash
python run_pipeline.py --config configs/multiview.json --subject example_person --hands both
```

Extrinsics follow `X_camera = R_camera_reference * X_reference + t_camera_reference`, with translation in meters and identity for the reference camera. Multi-view mode requires capture timestamps and real camera baselines. `camera/cam0/cam0.mp4` layouts and IDs such as `cam0` or `m00`–`m04` are supported.

### Configuration and performance

Both modes support `--hands right`, `--hands left`, and `--hands both`. Two-hand annotation requires independent left/right calibration and MANO models.

| Configuration / CLI | Purpose |
|---|---|
| `input_mode` / `--mode` | `mono`, `multiview`, or `auto` |
| `input_path` / `--input` | Video, recording folder, or parent folder of recordings |
| `camera_ids` / `--cameras` | Cameras used for fitting |
| `calibration_path` / `--camera-calibration` | Camera intrinsics, distortion, and extrinsics |
| `reference_camera_id` / `--reference-camera` | Synchronization timeline |
| `display_camera_id` / `--display-camera` | View used for the three output videos |
| `subject_id` / `--subject` | Personal calibration profile |
| `hands` / `--hands` | `right`, `left`, or `both` |
| `output_dir` / `--output` | Output root |
| `workers` / `--workers` | Concurrent camera extraction processes |
| `recovery.workers` | Concurrent detection-recovery workers |
| `optimizer.hand_workers` / `--hand-workers` | Concurrent hand fitting processes, 1 or 2 |
| `optimizer.threads` / `--optimizer-threads` | Numerical threads per fitting process |
| `mediapipe.min_*_confidence` | Detection, presence, and tracking thresholds |
| `quality_gate` | Minimum observation coverage and maximum gaps |
| `run_tag` / `--run-tag` | Separate cache for a parameter variant |

Undistortion, 2D extraction, and final 3D smoothing are enabled by default. To leave room for desktop applications, use:

```json
{
  "workers": 1,
  "batch_workers": 1,
  "recovery": {"workers": 1},
  "optimizer": {"hand_workers": 1, "threads": 2}
}
```

Check a short clip before a full run:

```bash
python run_pipeline.py --config configs/monocular.json --stage extract --max-frames 120
python run_pipeline.py --help
```

## Outputs

Both modes export one video per annotation type. Multi-view fitting uses all selected cameras, while `display_camera_id` selects the displayed view.

```text
outputs/example_person/ego01/
├── ego01_2d.mp4
├── ego01_joint.mp4
├── ego01_mano.mp4
├── ego01.log
├── 位姿记录/          poses.npz / poses.jsonl / metadata.json
└── video/             rectified video / updated camera parameters
```

The 2D video shows detector observations; joint and MANO videos show fitted 3D projections. Pose coordinates are in meters and MANO axis-angle rotations in radians. Internal interpolation is recorded separately; there is no endpoint extrapolation.

If 2D quality is insufficient, only `ego01_2d.mp4` and `ego01.log` are exported. Reasons are recorded in the log and `.cache/runs/.../2d_quality.json`. When processing a parent directory, recordings are sorted by folder name and assigned `ego01`, `ego02`, and so on.

## Development and license

Core modules live in `src/ego_hand_pipeline/`; configuration templates in `configs/`; utilities in `scripts/`; tests in `tests/`.

```bash
python -m unittest discover -s tests -v
```

Default tests use synthetic data; real-model tests require `EGO_HAND_TEST_ASSETS`. See the [path portability guide](docs/path_portability.md) for configuration and path conventions.

Original code is licensed under [MIT](LICENSE). MANO, WiLoR, and other dependencies retain their own terms. Restricted weights, private recordings, and personal calibration profiles are not distributed. See [THIRD_PARTY.md](THIRD_PARTY.md).
