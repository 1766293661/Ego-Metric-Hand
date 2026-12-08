# Ego-Metric-Hand

[中文文档](README_zh.md)

[![Tests](https://github.com/1766293661/Ego-Metric-Hand/actions/workflows/tests.yml/badge.svg)](https://github.com/1766293661/Ego-Metric-Hand/actions/workflows/tests.yml)

**High-precision 3D hand annotation powered by subject-specific metric calibration and MANO priors. Lightweight, CPU-ready, and built for monocular and multi-view egocentric video.**

Ego-Metric-Hand combines MediaPipe landmarks, trajectory-based hand identity association, and fixed-shape MANO fitting with PyTorch LBFGS. Both input modes support single-hand and two-hand annotation, with independent calibration for each person's left and right hands. Multi-view mode also uses calibrated cross-view association and joint reprojection constraints.

When **2D observations are reliable and camera calibration is accurate**, personal hand shape and physical scale provide strong constraints for precise, image-aligned annotations with consistent bone proportions. Monocular mode uses calibrated joint rays and fixed MANO palm geometry to initialize depth and orientation; multi-view mode adds triangulation and observations from other viewpoints. Accuracy still depends on the input: the project does not currently have a ground-truth benchmark establishing millimeter accuracy or superiority over a commercial system.

| Input mode | Setup | How 3D fitting is constrained | Start here |
|---|---|---|---|
| Monocular | One video, its intrinsics/distortion, and personal hand calibration; no camera rig or cross-camera synchronization | Joint rays, fixed physical scale, MANO shape/pose priors, and temporal continuity; depth and occluded pose remain ambiguous | [Single-camera usage](#single-camera-input) · [Configuration](configs/monocular.json) |
| Multi-view | At least two synchronized videos, intrinsics/distortion for each camera, shared extrinsics, and personal hand calibration | Joint reprojection across views and geometry-aware initialization; depends on synchronization, baseline, and detection quality | [Multi-camera usage](#multi-camera-input) · [Configuration](configs/multiview.json) |

![Three-second comparison of 2D landmarks, joint projections, and MANO projections](docs/assets/annotation_preview.gif)

[View the full-width still](docs/assets/annotation_overview.jpg) · [Play the MP4 preview](docs/assets/annotation_preview.mp4)

![Close-up comparison of hand annotations](docs/assets/hand_detail.jpg)

These are selected predictions from the multi-camera pipeline, not ground-truth annotations. The close-up is cropped, and the preview is downscaled and sampled for documentation. Exported annotation videos retain the source dimensions and frame count. See the [asset notes](docs/assets/README.md).

## Highlights

- **Lightweight and CPU-ready.** Official MediaPipe CPU inference and fixed-shape MANO fitting run without a high-memory GPU or a large vision Transformer. Camera extraction, detection recovery, and per-hand fitting can run in parallel.
- **Streaming processing.** Frames are decoded incrementally, optimization uses sliding windows, and intermediate results are written in chunks. The pipeline does not load an entire video into memory.
- **Physical priors for precise fitting.** Each hand keeps its own fixed 10-dimensional shape vector β and global scale. LBFGS fits pose and translation using pixel reprojection, pose priors, and temporal constraints, keeping hand shape and bone scale consistent across frames.
- **Monocular annotation from one calibrated video.** Supports one or both hands without a multi-camera rig. Observed joint rays and fixed physical hand dimensions initialize depth and palm orientation before reprojection, pose-prior, and temporal fitting. Monocular depth remains an estimate.
- **Multi-view annotation with shared geometry.** Synchronized observations and physical camera extrinsics jointly constrain one 3D pose per hand. Independent geometry checks and depth uncertainty guide initialization when camera baselines are short or views disagree.
- **Mixed camera models.** Brown/OpenCV and equidistant fisheye distortion are handled separately. Detection runs on the original images, and observed points are transformed into the rectified image space using `new_K`. No virtual camera rotation is added.
- **Hand identity continuity.** Monocular mode associates left and right hands using motion trajectories; multi-view mode also uses synchronized geometry to associate identities across cameras, rather than relying solely on framewise SDK handedness labels.
- **Explicit observation provenance.** VIDEO detections and IMAGE recovery detections are recorded separately. Recovery fills missing hand slots while preserving accepted observations; interpolated poses are not presented as detector measurements.
- **Early rejection of unsuitable input.** A 2D quality gate checks coverage, long gaps, collapsed skeletons, and geometric consistency. Rejected recordings produce a 2D video and an explanatory log, without MANO fitting or 3D projection exports.

## Pipeline overview

![Pipeline from camera observations and personal calibration to joint and MANO annotations](docs/assets/pipeline_overview.svg)

Personal β and physical scale stay fixed while pose and translation are optimized. Missing or inconsistent 2D evidence is tracked explicitly; recordings that fail the quality gate stop before 3D fitting. The single-camera path uses scale and pose priors instead of multi-view triangulation.

## Comparison with ViDiHand2

**Our main differentiator is subject-specific metric calibration:** the person's measured dimensions explicitly constrain model scale, instead of relying on image-based shape estimation alone. With accurate calibration and reliable 2D observations, this gives a direct physical reference for annotation in controlled capture setups.

| Dimension | Ego-Metric-Hand | ViDiHand2 |
|---|---|---|
| Physical scale and precision | Independently calibrated β and measured scale for each hand remain fixed; multi-view geometry adds spatial constraints. Measurement and 2D errors still affect pose accuracy. | Estimates clip-level MANO shape and solves metric placement geometrically; does not require a person-specific ruler calibration. |
| Generalization and setup | Mono and multi-view modes; strongest metric constraints come from calibrated, synchronized views and a calibrated subject. A new subject needs a separate profile. | Uses monocular video and camera intrinsics, without synchronized multi-view input. |
| Occlusion and temporal modeling | Trajectory association, current-frame recovery, temporal regularization, and bounded interpolation depend on usable observations. Long unsupported gaps can trigger rejection. | Uses learned video priors, temporal context, and confidence-gated fusion for occluded or truncated hands. |
| Compute and deployment | The annotation path runs on CPU with streaming I/O and configurable workers. Optional WiLoR calibration is heavier. End-to-end speed depends on fitting and recovery workload. | The current official implementation requires CUDA; the paper's A100 is benchmark hardware, not a declared minimum. |

ViDiHand2 also uses geometric constraints; describing it as pure depth regression would be inaccurate. Its authors report **57.23 FPS** and **14.79 GiB peak memory** on an A100-SXM4-80GB, excluding decoding, I/O, model loading, warm-up, and SLAM. See the [paper, Sections 3.1 and F](https://arxiv.org/html/2611.30597v2) and [official CUDA inference implementation](https://github.com/NTUYWANG103/ViDiHand/blob/main/vidihand_v2/inference.py).

This is a design and deployment comparison, not a shared benchmark. Ego-Metric-Hand has not been evaluated against ViDiHand2 on the same labeled data and hardware, so no numerical accuracy or speed advantage is claimed. Choose this pipeline when explicit personal scale, inspectable constraints, and CPU deployment matter; learned video reconstruction addresses a different need when observations are heavily occluded.

## Tested hardware and recommendations

Ego-Metric-Hand has been tested and confirmed to run successfully on a **Windows 11 desktop with an Intel Core i5-10400 at 2.90 GHz, 16 GB DDR4-2666 RAM, and Intel UHD Graphics 630**, without an NVIDIA GPU. This is a tested configuration, not a measured minimum requirement. This configuration or comparable, faster hardware is recommended for both monocular and multi-view annotation.

| Component | Recommended baseline |
|---|---|
| CPU | Intel Core i5-10400 or comparable performance and above |
| RAM | 16 GB or more; allow additional headroom for other applications or higher concurrency |
| GPU | Integrated graphics are sufficient; no discrete GPU, CUDA, or dedicated VRAM requirement for annotation |
| Operating system | 64-bit; Windows 11 is the reference annotation platform |
| Storage | Enough free space for source recordings, working caches, and exported videos; an SSD is recommended |

The integrated GPU's displayed dedicated-memory figure is not a VRAM requirement, and the reference computer's total disk capacity is not a project requirement. Runtime depends on resolution, clip length, recovery workload, and MANO fitting; this hardware recommendation does not imply real-time processing. Optional WiLoR photo calibration has separate dependencies and can take substantially longer on CPU.

To leave room for desktop applications, set the following fields in your existing configuration while keeping its other settings:

```json
{
  "workers": 1,
  "batch_workers": 1,
  "recovery": {"workers": 1},
  "optimizer": {"hand_workers": 1, "threads": 2}
}
```

The corresponding CLI overrides are shown below; `recovery.workers` is configured in JSON:

```bash
python run_pipeline.py --config configs/monocular.json --workers 1 --batch-workers 1 --hand-workers 1 --optimizer-threads 2
```

## Installation

Use `uv` to create two isolated environments: **Python 3.10** for geometry and MANO fitting, and **Python 3.12** for MediaPipe. FFmpeg is available through `imageio-ffmpeg`; a system installation is also supported.

### First-time setup

Run from the project directory in Windows PowerShell:

```powershell
git clone https://github.com/1766293661/Ego-Metric-Hand.git ego_hand_calibration
cd ego_hand_calibration
uv sync --locked --python 3.10
uv sync --project environments/mediapipe --locked --python 3.12
```

### Subsequent sessions

After dependencies are installed, activate the main environment:

```powershell
cd path\to\ego_hand_calibration
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
& .\.venv\Scripts\Activate.ps1
```

On Linux/macOS, use the same `uv sync` commands and activate with `source .venv/bin/activate`. You can also replace `python` in the commands below with `uv run --locked python` without activating the environment.

The pipeline discovers `environments/mediapipe/.venv` automatically. To use another worker environment, set `--mediapipe-python /path/to/python`.

The exported [main requirements](requirements.txt) and [MediaPipe requirements](environments/mediapipe/requirements.txt) are provided for review and migration. They target separate Python environments and should not be combined. Prefer `uv sync --locked`: it preserves the CPU PyTorch index and Chumpy build dependencies, which a requirements file cannot fully represent. Regenerate each requirements file using the `uv export` command in its header after changing dependencies.

Download the pinned official MediaPipe task:

```bash
python scripts/download_models.py
```

The downloader verifies SHA256 and downloads only the MediaPipe task.

### Model assets and third-party terms

This repository does not distribute MANO model files, WiLoR weights, personal calibration profiles, or source recordings. Obtain the appropriate permissions and model assets from the [official MANO website](https://mano.is.tue.mpg.de/), then place `MANO_RIGHT.pkl` and `MANO_LEFT.pkl` in `models/mano/`. Alternatively, specify `--mano-model right=... --mano-model left=...`. A single-hand run needs only the corresponding model.

**WiLoR is optional and used only for photo-based β estimation.** It is unnecessary when importing an existing β and scale. To use the adapter, follow the [official WiLoR repository](https://github.com/rolpotamias/WiLoR) to obtain its code, weights, and environment, and set `wilor_repo` explicitly in the subject calibration guide. The adapter expects `pretrained_models/wilor_final.ckpt`, `pretrained_models/model_config.yaml`, and the upstream assets in `mano_data/` under that directory. Do not commit these assets to this repository.

The MIT license covers this project's original code only. It does not replace the terms of MANO, SMPL-X, WiLoR, or other dependencies. Users must verify the permissions applicable to their use. Annotations are automatic estimates: occlusion, detector errors, and calibration errors affect the result, and no accuracy level is guaranteed for every input. See [THIRD_PARTY.md](THIRD_PARTY.md).

## Data preparation

Run the following commands from the project root. Ordinary input and output paths are resolved relative to that directory. In the explicit-parameter workflow, relative MANO paths are resolved from the calibration guide's directory; the optional photo adapter currently resolves its asset paths from the working directory.

### Calibrate each person's hands once

See the [calibration guide](docs/calibration.md) for capture requirements, a ruler correspondence example, complete configuration templates, and result checks.

![Illustrative hand and ruler setup for calibration](docs/assets/calibration_setup.svg)

Choose the workflow that matches your available evidence:

| Available evidence | Configuration | What the command does |
|---|---|---|
| Independently estimated β and global scale for each hand | [Parameter example](configs/calibration/subject.example.json) | Registers the supplied parameters; no photo inference |
| Independent β and measured MCP5-to-MCP17 width | [Metric example](configs/calibration/subject.metric.example.json) | Computes global scale using the corresponding MANO model |
| Clear hand photographs and a verified metric reference | [Photo example](configs/calibration/subject.photos.example.json) | Runs the optional WiLoR adapter and aligns scale using reviewed planar ruler correspondences |

For a new subject, capture both hands flat on a table, fingers relaxed and separated, with an accurately measured ruler in approximately the same plane. One clear photo can be processed, but several distinct, sharp views make it easier to check consistency. The ruler can be diagonal. A full planar homography needs at least four matching **noncollinear** pixel/mm points; ticks along only one edge are insufficient. Ruler dimensions are specific to the ruler, not fixed at 28 mm. Photo calibration requires reviewed correspondences; placing a ruler in the frame does not make this step automatic.

Edit [configs/calibration/subject.example.json](configs/calibration/subject.example.json). For each hand, provide an independent 10-dimensional `betas` vector and **either** `scale` **or** a measured `mcp_width_mm`. The example's zero β and scale of 1 are placeholders, **not a completed personal calibration**.

```bash
python run_pipeline.py --config configs/monocular.json --stage calibrate --input . --subject example_person --hands both --calibration-config configs/calibration/subject.example.json
```

The command creates `right.json`, `left.json`, and `subject.json` under `calibration/subjects/example_person/`. Personal calibration is shared by monocular and multi-view modes; using the monocular configuration here does not restrict the profile to one camera. Reuse that profile for the same person's recordings. Replacing an existing profile requires `--overwrite-calibration`.

Use `--hands right`, `--hands left`, or `--hands both` explicitly. Calibrate the two hands independently; do not substitute a mirrored model or the other hand's shape parameters.

`mcp_width_mm` denotes the neutral-hand distance between the index MCP (5) and little-finger MCP (17). It aligns global scale after β is fixed and requires the corresponding `mano_model_paths` in the calibration guide. These paths are relative to that guide. A ruler may be placed at an angle, but planar correspondences and units must be checked, with the hand and ruler approximately coplanar. A ruler alone cannot recover personal β or individual bone lengths.

Photo-based β estimation is an optional WiLoR adapter requiring an explicitly configured repository, weights, and dependencies. The base installation does not provide that capability automatically; importing calibrated β and scale does not require WiLoR.

## Usage

### Single-camera input

Set the input, subject, and camera calibration paths in [configs/monocular.json](configs/monocular.json), then run:

```bash
python run_pipeline.py --config configs/monocular.json
```

Command-line options can override the configuration:

```bash
python run_pipeline.py --config configs/monocular.json --mode mono --input data/monocular/clip.mp4 --cameras cam0 --camera-calibration configs/cameras/monocular.example.json --subject example_person --hands right
```

For two hands, prepare independent left and right profiles, then select `both`:

```bash
python run_pipeline.py --config configs/monocular.json --subject example_person --hands both
```

Use `--hands left` or `--hands right` for a single hand. Both input modes export the same three video types and pose-record format.

Select exactly one camera. Supply its real `K`, `D`, distortion model, and image resolution; the [example calibration](configs/cameras/monocular.example.json) only documents the format. Without a timestamp file, the pipeline uses and records an FPS-derived time axis. Extrinsics are identity in the camera's own coordinate system. Two-hand runs use separate trajectory association. Cross-view IMAGE recovery is a multi-view feature and is disabled in the mono configuration.

Single-camera fitting initializes wrist depth and palm orientation from calibrated MANO palm geometry and the observed joint rays. A PnP orientation estimate and a robust metric pair-distance fit replace the fixed-depth starting point where enough reliable palm anchors are available. Accepted previous-window context stays fixed, and unsupported frames retain a numerical fallback. Pose and translation then enter the existing reprojection, prior, and temporal fit. This initialization does not add a second viewpoint or resolve every monocular depth and palm-orientation ambiguity.

Palm orientation initialization stays coherent even when an individual depth estimate is rejected. Committed context helps choose the orientation branch, and a soft penalty above a root angular speed of 12 rad/s discourages implausible framewise spins. It leaves slower wrist motion unpenalized by this additional term; it is a numerical safeguard, not a certified anatomical limit.

### Multi-camera input

Prepare at least two synchronized videos, each with one integer capture timestamp in nanoseconds per frame:

```text
data/multiview/recording01/
├── cam0.mp4
├── cam0.txt
├── cam1.mp4
├── cam1.txt
├── cam2.mp4
└── cam2.txt
```

Layouts such as `camera/cam0/cam0.mp4` are also supported. Camera IDs may be `cam0`, `cam1`, or `m00` through `m04`. Multi-view input requires capture timestamps; an FPS-derived timeline cannot substitute for synchronization.

Edit [configs/multiview.json](configs/multiview.json) and supply real [camera calibration](configs/cameras/multiview.example.json):

```bash
python run_pipeline.py --config configs/multiview.json
```

All extrinsics share one reference frame:

```text
X_camera = R_camera_reference * X_reference + t_camera_reference
```

Translation is in meters. The reference camera has identity extrinsics; other cameras need real physical baselines. Standard and fisheye cameras can be mixed. Four distortion coefficients alone do not identify the lens model, so set `distortion_model` explicitly.

`reference_camera_id` selects the synchronization timeline. `display_camera_id` selects the view used for exported overlays, while every camera in `camera_ids` contributes to fitting. When the input is a parent directory containing multiple recordings, recordings are sorted by directory name and exported as `ego01`, `ego02`, and so on.

Triangulation initializes the fit; it is not an unconditional 3D target. The pipeline estimates conditional depth uncertainty from projection Jacobians, camera geometry, and an explicit pixel-noise assumption. Well-conditioned observations retain their triangulated seed. Weak depth geometry is blended with an available fixed-shape palm-ray seed; without a usable alternative, the numerical fallback is retained. Existing independent epipolar consensus masks inconsistent views or joints without overwriting raw observations.

Depth reliability also controls a bounded extra acceleration penalty along the reference camera's optical axis, up to four times the base depth acceleration penalty. This does not force depth to be constant or monotonic, penalize ordinary constant-speed motion, or remove depth gradients from the 2D reprojection loss. The reliability uses a 1 px per-coordinate noise floor and a heuristic relative-depth-sigma transition from 5% to 25%; it is not a calibrated detector confidence or a ground-truth error bound. Camera calibration bias and correlated wrong correspondences can escape this estimate. Diagnostics are recorded in each initialization report.

## Configuration and performance

| Configuration / CLI option | Purpose |
|---|---|
| `input_mode` / `--mode` | `mono`, `multiview`, or `auto` based on camera count |
| `input_path` / `--input` | Video, recording directory, or parent directory of recordings |
| `camera_ids` / `--cameras` | Cameras contributing to optimization |
| `reference_camera_id` / `--reference-camera` | Synchronization reference camera |
| `display_camera_id` / `--display-camera` | View used for exported videos |
| `subject_id` / `--subject` | Personal calibration profile |
| `hands` / `--hands` | `right`, `left`, or `both` |
| `workers` / `--workers` | Concurrent camera extraction processes |
| `recovery.workers` | Concurrent camera recovery workers, 1–3 |
| `optimizer.hand_workers` / `--hand-workers` | Concurrent hand fitting processes, 1 or 2 |
| `optimizer.threads` / `--optimizer-threads` | Numerical CPU threads per fitting process |
| `mediapipe.min_*_confidence` | Detection, presence, and tracking thresholds, not landmark accuracy scores |
| `quality_gate` | Minimum observations, coverage, and maximum internal gap |
| `run_tag` / `--run-tag` | Separate cache namespace for a parameter variant |

Undistortion, 2D extraction, and final 3D smoothing are enabled by default. Start with a short extraction run to check your input:

```bash
python run_pipeline.py --config configs/monocular.json --stage extract --max-frames 120
python run_pipeline.py --help
```

On a resource-constrained machine, start with one camera worker, one recovery worker, one hand worker, and 1–2 numerical threads. Increase concurrency if resources permit; more threads do not always improve throughput. The current MediaPipe worker uses CPU inference; GPU batching is not implemented.

## Quality checks and outputs

The quality gate evaluates each requested hand between its first and last usable observations, allowing the hand to be out of frame at the beginning or end. Defaults require at least 8 observed frames, 50% coverage within that interval, and no internal gap longer than 1 second. Multi-view runs also check geometric support. Passing the gate establishes observability, not the correctness of every joint.

An accepted recording produces one video per annotation type, using the selected display camera:

```text
outputs/example_person/ego01/
├── ego01_2d.mp4
├── ego01_joint.mp4
├── ego01_mano.mp4
├── ego01.log
├── 位姿记录/          poses.npz / poses.jsonl / metadata.json
└── video/             rectified display video / updated camera parameters
```

The `位姿记录` directory name is retained for compatibility and contains pose records. The 2D video shows detector observations; the joint and MANO videos project the fitted 3D result, using all selected cameras as constraints in a multi-view run.

If 2D quality is insufficient, only these public outputs are produced:

```text
outputs/example_person/ego01/
├── ego01_2d.mp4
└── ego01.log           rejection reasons and processing status
```

MANO fitting, 3D smoothing, and projection exports are skipped. Previous 3D outputs are moved to the cache to avoid confusion. A structured report is written to `.cache/runs/.../2d_quality.json`, with summary status `rejected_2d_quality` and `annotation_complete=false`.

3D coordinates are in meters; MANO rotations are axis-angle vectors in radians. Internal gaps use CubicSpline translation and SO(3) SLERP rotation interpolation, with no extrapolation at either end. Priors, interpolation, and smoothing cannot create ground-truth observations of occluded joints.

## Development

```text
run_pipeline.py           unified entry point
src/ego_hand_pipeline/    loading, extraction, identity, quality checks, fitting, export
configs/                 run, camera, and subject calibration examples
environments/mediapipe/   isolated SDK environment
scripts/                 model download and general evaluation tools
tests/                   synthetic geometry and pipeline tests
docs/assets/             small showcase assets
```

```bash
python -m unittest discover -s tests -v
```

Default tests use synthetic data and do not require private recordings. Tests requiring real MANO assets are skipped unless `EGO_HAND_TEST_ASSETS` is set explicitly. Source videos, personal calibration, model weights, environments, and historical reports are excluded from the repository.

See the [path portability guide](docs/path_portability.md) for path-search expressions, `argparse`/`pathlib` examples, and handling files already tracked by Git. Push the project directory directly as a Git repository; no source ZIP is needed. Local MP4 files are ignored except for the explicitly allowed documentation preview.

## License

Original project code is licensed under [MIT](LICENSE). MANO, SMPL-X, MediaPipe, and model weights retain their respective terms; publishing this pipeline does not extend those permissions. See [THIRD_PARTY.md](THIRD_PARTY.md).
