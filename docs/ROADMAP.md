# Roadmap

Nine stages from a plain video reader to a semantic 3D map. Each stage is meant
to be usable on its own and to leave the previous stages working.

## Stage 1 — Video pipeline (implemented)

Read a video reliably and know what the input actually is.

- `VideoSource` opens a file and reports resolution, frame rate, frame count and
  codec, failing with a clear message when the input is missing or undecodable.
- `VideoPipeline` decodes every frame, pushes it through an ordered list of
  stages and measures decode time, stage time and achieved throughput.
- `DisplayStage` renders frames on request and lets the user abort a run.

Deliverable: `video_pipeline` application. Baseline timings for later
comparison.

## Stage 2 — Camera calibration (implemented)

Recover the intrinsics needed by every geometric step that follows.

- Chessboard capture from a video file or webcam, with diverse-view gating.
- Intrinsic and distortion estimation via OpenCV `calibrateCamera`, plus RMS
  and per-view reprojection errors.
- Results stored in the `camera` section of a config YAML.
- `UndistortStage` with precomputed remap tables, opt-in via `--undistort`.

Deliverables: `camera_calibration` application, `UndistortStage`, Stage 2 tests.
Verified with synthetic tests and with one real phone-camera setup. Recalibrate
for other devices or capture settings; keep device YAML files gitignored.

## Stage 3 — Feature extraction and matching (implemented)

- ORB detector and binary descriptors on each processed frame.
- Consecutive-frame Hamming KNN matching with Lowe ratio, mutual consistency,
  and duplicate-assignment prevention.
- Optional fundamental-matrix RANSAC outlier filter (not pose / not VO).
- Optional keypoint and match visualisation plus per-frame / summary statistics.
- Disabled by default so Stage 1 behaviour is unchanged.

Deliverables: `OrbExtractor`, `FeatureMatcher`, `FeatureMatchStage`, Stage 3
tests. Calibration is optional here; Stage 4 calibrated VO requires it.

## Stage 4 — Calibrated monocular visual odometry (implemented)

- Reuses Stage 3 `FrameCorrespondences` (no second detect/match).
- Essential-matrix RANSAC + `recoverPose` with calibrated intrinsics.
- Motion validation: min matches/inliers/ratio, cheirality, median parallax,
  rotation limits, stationary rejection, optional H-vs-E planar check.
- Tracking states: Initializing → Tracking → Lost (+ soft reinitialization).
- Lightweight keyframes (rotation / unit-step translation / frame gap / inlier
  drop) — no map, no bundle adjustment.
- Trajectory CSV under `outputs/trajectories/` with unit-step / direction-only
  diagnostic positions (NOT metres, NOT scale-consistent).
- Optional top-down X–Z overlay. Disabled by default; requires `--config` and
  `--undistort`.

Deliverables: `RelativePoseEstimator`, `VisualOdometryStage`, Stage 4 tests.
This is visual odometry, not full SLAM (no landmarks, loops, or global BA).

## Stage 5 — Sparse 3D mapping (implemented)

- Reuses Stage 3 correspondences and Stage 4 camera-to-world poses / keyframes.
- Persistent `MapPoint` list (id, position, observation count, validity).
- Triangulation with finite / cheirality / parallax / reprojection checks.
- ASCII PLY (+ optional CSV) export under `outputs/maps/` (gitignored).
- Disabled by default; `--map` implies `--vo`.
- No bundle adjustment, no loop closure.

Deliverables: `SparseMap`, `MappingStage`, Stage 5 tests.

## Stage 6 — Landmark tracking and map-point management (implemented)

- Propagates feature→landmark associations across consecutive Stage 3 matches.
- Reuses an existing `MapPoint` when the previous feature is already mapped;
  records a new observation instead of triangulating a duplicate.
- Creates a new landmark only when no valid association can be propagated.
- Observation list on each `MapPoint`; duplicate (frame, feature) rejected.
- Stats: landmarks created / reused, observations added, associations rejected.
- Still no loop closure, bag-of-words, pose-graph, or bundle adjustment.

Deliverables: extended `SparseMap` / `MappingStage`, Stage 6 tests.

## Stage 7 — Python object detection and tracking

- Detection of indoor objects (doors, chairs, tables, monitors, appliances) on
  sampled frames.
- Multi-object tracking to keep identities stable across frames.
- Detections exchanged with the C++ side through a documented file or IPC
  format, keeping the deep learning environment separate from the SLAM core.

## Stage 8 — Semantic 3D mapping

- Association of 2D detections with map points across multiple views.
- Object-level fusion into 3D positions and extents, with class voting over
  observations.
- A semantic map combining geometry and object labels, exported for viewing.

## Stage 9 — Performance optimization / SLAM refinement

- Place recognition, loop closure, and pose-graph optimisation (formerly
  sketched as an earlier stage; deferred until the end-to-end pipeline exists).
- Local bundle adjustment and multi-view landmark refinement.
- Profiling, parallelism, optional GPU paths.
