# Experimental findings and conditions

[中文](experiments_zh.md) · [Back to README](../README.md) · [Machine-readable results](experiments/results_20261210.json)

Experiments: December 9–10, 2026. Documentation: December 11, 2026.

The experiments support two findings: **known personal hand shape can improve absolute spatial localization, and fixed-shape geometric fitting can reach millimetre-level 3D error when 2D observations are accurate.** Real-video performance remains limited by the 2D front end. Actual-detection experiments and GT2D controls are reported separately below.

## Metric and selection

Absolute MPJPE is the mean Euclidean distance between 21 corresponding predicted and reference joints in the same camera coordinate system, averaged equally over hand-frames. All 3D errors below are in millimetres; lower is better. There is no root, rotation or scale alignment. A hand-frame is one hand at one image instant, regardless of the number of cameras observing it.

Actual-detection 3D scores include **only hand-frames meeting the predefined MediaPipe Normal criterion**. The 2D groups were frozen before 3D fitting; no samples were selected or removed using their 3D errors. GT2D controls retain the same lists. Abnormal observations are excluded from 3D means but retained in 2D quality/coverage counts.

| Dataset | Fixed sampling scope | Candidate hand-frames | Normal hand-frames | Share of candidates |
|---|---|---:|---:|---:|
| HOT3D | 3 people, 3 public Aria training clips, 150 image instants each | 900 | 211, at least one Normal view | 23.4% |
| ARCTIC | 1 person, 6 clips, 75 uniformly sampled images each | 900 | 108 | 12.0% |
| H2O | 1 person, one clip from each of 6 capture contexts, 75 uniformly sampled images each | 900 | 305 | 33.9% |

These shares use all candidates, not a detection success rate after excluding unevaluable observations. HOT3D has 2,700 camera/hand observations, including 248 Normal observations corresponding to 211 qualifying hand-frames. Camera observations and hand-frames are different counting units. Video frames are correlated; these fixed exploratory subsets do not establish full-dataset or population performance.

The experimental Normal rule requires all 21 points to be valid and in-frame; mean error ≤5% of the GT hand-box diagonal, PCK10 ≥90%, maximum point error ≤15%, and index/little MCP errors each ≤10%. PCK10 is the fraction of joints within 10% of the diagonal. This is a GT-assisted offline grouping rule, not a quality label available at deployment.

## HOT3D: personal priors improve absolute localization

### Shape ablation with unchanged observations

The same 211 hand-frames use unchanged 2D observations, cameras and fitting budgets, with all Normal physical cameras per hand-frame. Only the shape condition changes:

| Shape and scale condition | Hand-frames | Mean absolute MPJPE |
|---|---:|---:|
| Generic β / default scale | 211 | 44.85 |
| Annotated personal β / corresponding metric dimensions, additional scale=1 | 211 | **28.33** |

The mean falls by **36.8%**, with **183/211** hand-frames improving. Personal β comes from dataset annotations; together with metric MANO it already determines hand size. Supplying palm width from the same model adds no independent scale information and should not cause a second scaling. This validates a personal shape prior, not the accuracy of the ruler-measurement workflow.

### WiLoR comparison using the same physical single camera

For each of those hand-frames, a separate comparison selects the first Normal camera in RGB, left-grayscale, right-grayscale order. Both methods use the same physical view and 21-joint scoring:

| Same 211 hand-frames / same single view | Mean absolute MPJPE |
|---|---:|
| Ego-Metric-Hand / known annotated personal β | **30.93** |
| WiLoR / network-camera output converted to absolute position with known intrinsics | 58.82 |

Absolute localization error is approximately **47.4% lower**. Geometry receives known personal β; WiLoR predicts its own shape and pose. WiLoR uses boxes derived from the same MediaPipe points and perspective crops from the calibrated camera. This table does not use an additional 2D translation refit. The information available to the methods differs: personal calibration is the extra input used by geometry.

![HOT3D shape-prior ablation and same-view localization comparison](assets/experiments/hot3d_advantage.png)

The left chart uses all Normal cameras; the right chart uses a shared single view. The left-hand 28.33 mm result cannot be directly mixed with the right-hand network result. Figure labels are in Chinese; values and conditions match the tables above.

These are public HOT3D training clips, the first of which was used during development. The local WiLoR configuration also includes HOT3D-TRAIN. The finding concerns absolute localization under these conditions, not unseen-test performance, a full leaderboard, or a ranking across all pose metrics.

## ARCTIC / H2O: fitting with GT2D and fixed approximate β

The original frozen lists of 108 + 305 MediaPipe Normal hand-frames are retained. Only the 2D observations are replaced with the scoring reference joints projected using the same camera intrinsics. Personal annotation-median β remains fixed per person and hand, with scale=1. Cameras, model conventions and fitting budgets are unchanged.

The solver receives 2D points, cameras and fixed shape/scale, **without GT pose, translation, depth or GT 3D initialization**. Each hand-frame is fitted independently, with at most 5×200 LBFGS iterations, no temporal term and no final smoothing.

| GT2D + fixed personal median β | Hand-frames | Mean absolute MPJPE | Median | P95 | Fitting failures |
|---|---:|---:|---:|---:|---:|
| ARCTIC | 108 | **4.54** | 3.42 | 10.99 | 0 |
| H2O | 305 | **1.02** | 0.70 | 2.61 | 0 |

### β and scale checks

β comes from EgoHandBench's unified GT annotations, not the WiLoR RGB predictions evaluated here. Right-hand parameters are compatible with the source representation; left hands underwent conversion to mirrored MANO_RIGHT. They are not unmodified native MANO_LEFT parameters. Scoring uses the same EHB-converted 21 joints: this is a control with matched model conventions, not independent physical skeletal accuracy.

Fixed median β differs slightly from some per-frame converted parameters, only for left hands; right-hand parameters are already identical. Wrist-centered, neutral-pose 21-joint positions were compared between fixed and per-frame β using the same model and scale=1:

| Left-hand subgroup with non-identical β | Hand-frames | Maximum per-frame mean neutral-joint deviation | Mean GT2D absolute MPJPE |
|---|---:|---:|---:|
| ARCTIC | 56 | 0.166 | **6.31** |
| H2O | 99 | 0.055 | **1.41** |

Precise fitting remains possible **with these small existing shape approximations and ideal 2D inputs**. This does not establish robustness to arbitrary β errors. The model has metric dimensions; scale=1 is the checked additional multiplier, not a palm width in metres incorrectly used as a dimensionless scale.

![GT2D fitting errors with fixed personal beta](assets/experiments/gt2d_fixed_beta_precision.png)

All 413 original Normal hand-frames completed fitting with zero failures. **GT2D measures ideal-observation fitting ability, not actual MediaPipe accuracy, and cannot be ranked directly against RGB-only networks.** The 4.54 mm ARCTIC result belongs to this fixed approximate-β control, rather than a separate experiment with exact per-frame β. Figure labels are in Chinese.

## MediaPipe front-end limitations

Occlusion, two-hand interaction, missed detections and palm-point displacement still limit real-video results. For the **four MCP joints in the same 305 H2O Normal hand-frames**, mean 2D error is **11.12 px** for MediaPipe and **8.85 px** for the projection of WiLoR's original 3D prediction. This identifies a palm-localization gap in that subgroup. Errors use original-image pixel coordinates; WiLoR is a 3D reprojection, not an independent 2D detector. The comparison does not establish a universal ranking over all 21 joints, scenes or complete datasets.

Normal does not mean exact 2D points. GT2D controls isolate observation error and motivate better 2D localization, while real coverage must still accompany accuracy. The practical direction is to retain reusable personal metric priors and improve the 2D front end.

## Result provenance and verification scope

The [summary JSON](experiments/results_20261210.json) records precise values, conditions, sample counts and SHA256 receipts for local verification reports. Metrics were independently recomputed from saved per-sample 3D predictions. The GT2D control also checked input differences, fixed calibration and model conventions.

The runs used local research code snapshots; they do not establish one-command reproduction from the public release's default configuration. This documentation update does not distribute the full evaluation toolchain, per-frame outputs, model weights, personal β or raw data. Aggregates and report hashes record provenance; they do not replace the full experimental materials that are not bundled here.

Upstream data and projects: [HOT3D](https://github.com/facebookresearch/hot3d), [ARCTIC](https://github.com/zc-alexfan/arctic), [H2O](https://github.com/taeinkwon/h2odataset), [EgoHandBench](https://github.com/NTUYWANG103/EgoHandBench) / [unified annotations](https://huggingface.co/datasets/WANG-XIXI/EgoHandBench), and [WiLoR](https://github.com/rolpotamias/WiLoR).
