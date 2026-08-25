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
- No bundle adjustment; loop detection is Stage 7 (no pose-graph yet).

Deliverables: `SparseMap`, `MappingStage`, Stage 5 tests.

## Stage 6 — Landmark tracking and map-point management (implemented)

- Propagates feature→landmark associations across consecutive Stage 3 matches.
- Reuses an existing `MapPoint` when the previous feature is already mapped;
  records a new observation instead of triangulating a duplicate.
- Creates a new landmark only when no valid association can be propagated.
- Observation list on each `MapPoint`; duplicate (frame, feature) rejected.
- Stats: landmarks created / reused, observations added, associations rejected.
- Loop constraints are detected in Stage 7; pose-graph correction is later.

Deliverables: extended `SparseMap` / `MappingStage`, Stage 6 tests.

## Stage 7 — Loop closure detection (implemented)

- Lightweight `LoopKeyframe` database (id, pose, reused ORB features).
- Candidate retrieval by descriptor matching against older keyframes with a
  configurable minimum keyframe separation (no Bag-of-Words yet).
- Geometric verification via essential-matrix (calibrated) or fundamental-
  matrix RANSAC; descriptor similarity alone is never enough.
- Persistent `LoopConstraint` store with duplicate-pair suppression.
- Pose-graph optimisation is Stage 8 (separate opt-in).

Deliverables: `LoopClosureDetector`, `LoopClosureStage`, Stage 7 tests with a
deterministic synthetic revisit smoke.

## Stage 8 — Pose-graph optimisation (implemented)

- Builds a keyframe pose graph from Stage 7 loop-detection keyframes.
- Sequential odometry edges from consecutive VO keyframe poses.
- Loop edges from accepted Stage 7 `LoopConstraint`s (essential R,t; translation
  re-scaled to match VO relative magnitude).
- Lightweight internal Gauss-Newton SE(3) optimiser (no new dependency).
- Anchors the first keyframe; writes raw/corrected trajectory CSVs.
- Optionally transforms sparse map points after pose correction.
- Does **not** run full bundle adjustment.

Deliverables: `PoseGraph`, `PoseGraphOptimizer`, `PoseGraphStage`, Stage 8 tests
with a deterministic synthetic drift/closure smoke.

## Stage 9 — Semantic segmentation (2D, implemented)

- Optional OpenCV DNN stage running an ONNX segmentation network.
- Publishes `SemanticMask` on each `Frame` (class ids, optional confidence,
  label names) for Stage 10 fusion later.
- Letterbox preprocess with aspect-ratio preservation; argmax + unletterbox.
- Optional colour overlay / legend (`--draw-semantic`).
- Configurable inference interval for real-time budgets.
- Independent of VO/mapping/loop — `video → semantic → display` is supported.
- Model weights are **not** in Git; load from `models/semantic/*.onnx`.

Deliverables: `SemanticMask` helpers, `SemanticDnnBackend`, `SemanticStage`,
ADE20K label list, Stage 9 tests (no weight download required).

## Stage 10 — Semantic 3D MapPoint fusion (implemented)

- Optional stage after 2D semantic: project valid MapPoints into the current
  camera, sample `SemanticMask`, accumulate per-point class votes.
- `MapPoint` stores vote counts, total semantic observations, winning class id,
  and confidence = winning / total.
- Enabled with `--semantic-fusion` (implies `--semantic` and `--map`).
- Mapping / tracking do not depend on fusion success; missing masks are skipped.
- No dense reconstruction, object detection, or Stage 11 visualisation.

Deliverables: `project_world_to_image`, `fuse_semantic_into_map`,
`SemanticFusionStage`, Stage 10 unit tests (no weight download required).

## Stage 11 — Final semantic visualisation + 3D semantic export (implemented)

Primary user-facing output is an **annotated video** (original frames +
deterministic class-colour overlay + region class names). Secondary output is a
**semantic-coloured PLY** of fused MapPoints.

- Region labels: connected components per ADE20K class; tiny regions filtered;
  one label per large region; capped by `label_max_regions`.
- Annotated video via OpenCV `VideoWriter` (`--semantic-video-output`).
- Coloured PLY via `--semantic-map-colors` (RGB + optional semantic properties).
- Same deterministic palette for overlay and PLY; unlabelled 3D points → gray.
- Skipped inference frames (`--semantic-interval`) reuse the last mask so the
  overlay does not flicker off.
- Enable labels with `--draw-semantic-labels` (implies colour overlay).
