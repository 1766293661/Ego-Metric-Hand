# Personal hand calibration

[中文文档](calibration_zh.md) · [Project README](../README.md)

Personal calibration fixes **hand shape β and global physical scale** for each hand. It is separate from camera calibration, which supplies intrinsics, distortion, and multi-view extrinsics. A ruler does not calibrate the cameras, identify every bone length, or supply ground-truth 3D pose.

## Choose a calibration route

| Route | What you provide | What the command does | Template |
|---|---|---|---|
| A. Import shape and scale | Independent 10-value β and positive `scale` for each hand | Registers supplied parameters; no photos, WiLoR, or MANO model load is needed at registration | [subject.example.json](../configs/calibration/subject.example.json) |
| B. Import shape and a metric reference | Independent β and measured `mcp_width_mm`, plus the matching MANO model | Computes global scale from the neutral model width | [subject.metric.example.json](../configs/calibration/subject.metric.example.json) |
| C. Estimate shape from photos | Original photos, reviewed ruler-plane correspondences, WiLoR, and matching MANO assets | Estimates β from images and aligns scale to the planar MCP measurement | [subject.photos.example.json](../configs/calibration/subject.photos.example.json) |

All template values are illustrative. **Zero β, scale 1, sample palm widths, and sample pixel coordinates are not a person's calibration.** The command validates structure and numerical consistency; it cannot certify that supplied measurements are correct.

For each selected hand, route A or B requires exactly one of `scale` and `mcp_width_mm`. Keep left and right parameters independent. A right-hand profile cannot substitute for a mirrored left-hand profile.

## Capture requirements for route C

One clear photo can provide both hands' observations, but it offers no repeatability check. As a practical starting point, capture **3–5 independently framed, sharp photos**, including at least one suitable scale-reference photo for each hand. Additional near-identical video frames add little independent evidence; more photos do not guarantee accurate β.

| Item | Recommended setup |
|---|---|
| Pose | Relax both hands on a flat table, with fingers gently separated and the wrist and all fingertips visible. Do not force an extreme stretch. |
| Plane | Keep the palms and fingers as close to the ruler's reference plane as practical. Avoid curled fingers, raised palms, or a ruler on a different surface. |
| View | Shoot close to perpendicular to the table. Keep hands and ruler away from strongly distorted image edges. |
| Image quality | Use even light, a contrasting background, and sharp focus. Avoid motion blur, glare, objects covering joints, and heavy compression. |
| Identity | Use the same person's actual left and right hands. Supply unmirrored images and verify the detected side labels in the previews. |
| Files | Save the full-resolution image bytes used to select the ruler points. Do not crop, resize, rotate, or mirror the image after recording correspondences. |

Keep the hands and ruler in the same tabletop region, with a near-overhead camera:

![Calibration setup and ruler correspondences](assets/calibration_setup.svg)

The photo worker uses decoded pixel orientation with **EXIF auto-rotation disabled**. Select points in that same pixel orientation, not a viewer's automatically rotated display. If necessary, normalize the image orientation first, save a new file, and then measure that file.

The photo adapter does **not automatically undistort calibration photos**. A homography corrects planar perspective, not nonlinear lens distortion. Prefer a low-distortion central view; if using externally rectified photos, select every ruler point on those exact rectified files. Do not mix raw-image points with rectified-image points.

## The ruler may be diagonal

The ruler does not need to be horizontal or vertical. The metric mapping uses **at least four distinct, non-collinear image-to-plane correspondences**, in matching order. One row of tick marks is collinear and cannot determine the full plane mapping.

Use two known positions along the ruler and both long edges to form a rectangle. Use the actual distance between those positions, not the ruler's overall length or an unmarked end margin. A known two-dimensional target can also supply the correspondences.

For example, a **synthetic** 100 mm by 28 mm rectangle is described by:

| Correspondence | Image pixel `(x, y)` | Plane point in mm `(u, v)` |
|---|---|---|
| A | `(300, 300)` | `(0, 0)` |
| B | `(1100, 300)` | `(100, 0)` |
| C | `(1100, 524)` | `(100, 28)` |
| D | `(300, 524)` | `(0, 28)` |

These values only explain the template; replace all four pixel points with measurements from your image. Plane axes may have any consistent orientation. If using inch markings, convert them to millimeters (`1 inch = 25.4 mm`).

**28 mm is not a universal ruler width.** Measure or verify your ruler, update `ruler_width_mm` and the corresponding `plane_points_mm` coordinates consistently, and only then set `metric_reference.width_confirmed` to `true`. The metadata field alone does not rescale the homography; the metric coordinates determine it.

After checking the point pairs, image resolution, and plane assumption, set each usable `plane.manually_reviewed` to `true`. The photo template deliberately leaves both review flags `false`. Do not change them merely to bypass validation.

The current photo workflow requires this review; it does not automatically detect the ruler or annotate its reference points. Images without a `plane` may contribute to β only. Set `use_for_beta: false` on a scale-only image. Each requested hand still needs accepted β evidence and a usable MCP5/MCP17 observation on a reviewed plane.

## What the physical measurement means

`mcp_width_mm` is the distance between the **index MCP (joint 5)** and **little-finger MCP (joint 17)** in the neutral hand. It is not the outside skin width of the palm. In the photo route, its estimate comes from projecting the detected MCP landmarks onto the reviewed tabletop plane.

For route B and the photo route:

```text
scale = target_MCP5_to_MCP17_width_mm / unscaled_neutral_MANO_width_mm
```

This global factor preserves the model's proportions. It does not independently calibrate every finger bone. Hand thickness, skin landmarks, non-coplanarity, lens distortion, and landmark errors can bias the planar estimate. The photo route takes coordinate-wise median β and median accepted width across images; medians reduce isolated outliers, not systematic bias.

## Run calibration, then annotation

Run from the project root after the installation steps in the README. Create a person-specific copy of the selected template, set `subject_id` to `person01`, and replace its example values. Keep personal guides in ignored `configs/local/`. The examples below use the monocular configuration; personal hand calibration is shared by both input modes and does not require a multi-camera recording.

### A. Existing β and scale

Copy `subject.example.json` to `configs/local/person01.parameters.json`, edit it, then run:

```bash
python run_pipeline.py --config configs/monocular.json --stage calibrate --input . --subject person01 --hands both --calibration-config configs/local/person01.parameters.json
```

This registers parameters; it does not estimate them from a photo. No photo input is required for this route.

### B. Existing β and measured MCP width

Copy `subject.metric.example.json` to `configs/local/person01.metric.json`. Replace β, widths, and model paths, then run:

```bash
python run_pipeline.py --config configs/monocular.json --stage calibrate --input . --subject person01 --hands both --calibration-config configs/local/person01.metric.json
```

For this parameter route, relative `mano_model_paths` are resolved against the **guide JSON's directory**. The template's `../../models/mano/` paths work from either `configs/calibration/` or `configs/local/`. A guide placed elsewhere needs corresponding path changes.

### C. Photo-based β and ruler-plane scale

Put original photos in `data/calibration/person01/`. Copy `subject.photos.example.json` to `configs/local/person01.photos.json`, replace the filenames, points, dimensions, and paths, and complete the checks described above.

Each `images[].file` must name a file directly inside that input folder; nested paths are not supported. Add one image record per photo. For ruler-plane photos, replace `plane.resolution` with the actual `[width, height]` used for the point coordinates.

The optional adapter loads WiLoR into the **main Python process**. Install its required dependencies in that runtime and provide its upstream assets; the base environment alone is insufficient. WiLoR is substantially heavier than the normal MediaPipe annotation frontend and may be slow on CPU.

In the photo route, `wilor_repo`, explicit `mano_model_paths`, and `mediapipe_model_path` resolve relative to the **current working directory**, not the guide directory. Run from the project root as shown; the template expects `external/WiLoR`, `models/mano/`, and `models/mediapipe/` there.

```bash
python run_pipeline.py --config configs/monocular.json --stage calibrate --input data/calibration/person01 --subject person01 --hands both --calibration-config configs/local/person01.photos.json
```

Use `--hands right` or `--hands left` for one hand, with that hand's evidence and model. Add `--overwrite-calibration` only when intentionally replacing an existing person's profile; the previous directory is backed up.

`--dry-run` only checks that the input directory and guide file exist and prints the calibration plan. It does not run detection or WiLoR, validate the full guide and model assets, or approve the physical measurement.

### Continue with annotation

After successful calibration, update the appropriate annotation configuration with the real video input and camera calibration. Reuse the same subject ID in either mode.

For one camera:

```bash
python run_pipeline.py --config configs/monocular.json --input data/monocular/clip.mp4 --subject person01 --hands both
```

For synchronized cameras, also provide their shared extrinsics and select the desired display camera:

```bash
python run_pipeline.py --config configs/multiview.json --input data/multiview/recording01 --subject person01 --hands both
```

Use `--hands right`, `left`, or `both` as appropriate in either mode. Personal hand calibration is reused across cameras; intrinsics and distortion must match the recording camera, and multi-view extrinsics must match the rig.

## Review before reusing a profile

Registered profiles are stored in `calibration/subjects/person01/`, with separate `right.json`, `left.json`, and a `subject.json` index. Route A and B retain supplied provenance and mark the metric measurement as unverified; successful registration does not certify a measurement.

The photo route additionally writes `quality_report.json` and neutral-model arrays. Its work directory under `.cache/calibration/person01/` contains `metric_measurements.json`, image detections, β predictions, and preview images. The report links those previews and is explicitly marked `requires_visual_review`.

Check the following before accepting a profile:

1. **Identity and landmarks:** left/right labels are correct; wrists, index MCP, and little-finger MCP are on the intended hand. Green SDK and red WiLoR overlays should describe the same physical hand; agreement alone is not ground truth.
2. **Ruler geometry:** blue guide points match the exact original pixels and known physical locations. No point was selected on a resized preview. Hands are reasonably close to the reference plane.
3. **Independent evidence:** each requested hand has accepted β predictions and width measurements. Inspect the accepted count, image filenames, β spread (`beta_mad`), and width median, MAD, minimum, and maximum.
4. **Consistency:** compare independent photos and a separate physical measurement when available. Large changes merit recapture or correction; the project does not define a universally validated acceptance threshold for these statistics.
5. **Downstream behavior:** inspect a short annotation sequence before processing a full collection. Wrong scale cannot be repaired reliably by adding temporal smoothing.

With reviewed geometry but an unconfirmed ruler width, the photo workflow caches β evidence, returns `beta_ready_metric_reference_unconfirmed`, and publishes no subject profile. Review and confirm the metric reference before rerunning. Missing or unreviewed plane geometry is rejected earlier; flags are not a replacement for actual review.

Keep photos, personal guides, calibration outputs, and model assets out of the public repository. See the [project README](../README.md) and [third-party terms](../THIRD_PARTY.md).
