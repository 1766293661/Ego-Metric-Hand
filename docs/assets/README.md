# Annotation examples

These images, the looping GIF, and the silent 3-second video show selected predictions from
real egocentric recordings supplied by the project owner for this showcase.
They are illustrative examples, not manually verified ground truth or a
quantitative accuracy benchmark. They were generated with the multi-view
pipeline; monocular accuracy is not demonstrated here.

- `annotation_overview.jpg`: the same exposure, 2D / joint / MANO overlays.
- `hand_detail.jpg`: matching crops for inspecting the hands.
- `annotation_preview.mp4`: matching three-panel sequence, downscaled to
  1440x396 and sampled at 15 fps for README delivery; native annotation videos
  retain their original resolution and frame rate. No audio is included.
- `annotation_preview.gif`: the same MP4 excerpt converted to a looping
  900x248 preview at 10 fps (30 frames, 3 seconds), with a reduced color palette
  for GitHub delivery. It does not introduce new predictions or annotations.
- `calibration_setup.svg`: a schematic capture and ruler-correspondence guide,
  drawn for the documentation. Its hand outlines and 100 mm by 28 mm example
  are illustrative, not a subject's measurements or calibration evidence.
- `pipeline_overview.svg`: a schematic of observation processing, the 2D quality
  gate, fixed-shape MANO fitting, and export paths; it is not an accuracy chart.

No model weights, MANO parameters, subject identifiers, calibration profiles or
raw recording files are distributed with this visual showcase.
