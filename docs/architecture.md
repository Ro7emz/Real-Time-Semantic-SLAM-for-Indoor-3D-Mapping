# Architecture

The C++ side is a small static library, `rtslam_core`, plus thin applications
under `cpp/apps/`. Applications parse arguments and print reports; all reusable
logic lives in the library.

## Current types

| Type | Header | Responsibility |
| --- | --- | --- |
| `Frame` | `rtslam/frame.hpp` | Image, index, timestamp, undistort/calib flags, Stage 3 correspondences. |
| `FrameCorrespondences` | `rtslam/frame_correspondences.hpp` | Tagged prev/curr 2D matches published each frame for VO. |
| `VideoMetadata` | `rtslam/video_source.hpp` | Static stream properties: size, fps, frame count, codec. |
| `VideoSource` | `rtslam/video_source.hpp` | File or webcam capture; validates input; hands out frames. |
| `FrameProcessor` | `rtslam/frame_processor.hpp` | Interface for one per-frame stage (`process(Frame&)`). |
| `DisplayStage` | `rtslam/display_stage.hpp` | Shows frames, aborts the run on Esc or `q`. |
| `UndistortStage` | `rtslam/undistort_stage.hpp` | Remaps frames; stamps undistort / calibration metadata. |
| `OrbExtractor` / `FeatureMatcher` | `rtslam/orb_features.hpp` | ORB detect/describe; Hamming KNN + ratio + mutual + F-RANSAC. |
| `FeatureMatchStage` | `rtslam/feature_match_stage.hpp` | Consecutive-frame matching; publishes `FrameCorrespondences`. |
| `CameraPose` / `RelativePose` | `rtslam/pose.hpp` | Camera-to-world pose; OpenCV `T_curr_prev` relative motion. |
| `RelativePoseEstimator` | `rtslam/visual_odometry.hpp` | `findEssentialMat` + `recoverPose` with motion checks. |
| `VisualOdometryStage` | `rtslam/visual_odometry_stage.hpp` | Tracking state, unit-step accumulation, CSV export, overlay; publishes `FramePoseInfo`. |
| `MapPoint` / `SparseMap` | `rtslam/sparse_map.hpp` | Persistent landmarks with multi-frame observations; PLY/CSV export. |
| `MappingStage` | `rtslam/mapping_stage.hpp` | Triangulates new landmarks; tracks/reuses existing ones via Stage 3 indices. |
| `LoopKeyframe` / `LoopConstraint` | `rtslam/loop_closure.hpp` | Keyframe DB + verified loop edges. |
| `LoopClosureDetector` / `LoopClosureStage` | `rtslam/loop_closure*.hpp` | Descriptor candidates + E/F geometric verify on VO keyframes. |
| `PoseGraph` / `PoseGraphOptimizer` | `rtslam/pose_graph.hpp` | SE(3) pose graph + Gauss-Newton correction (no BA). |
| `PoseGraphStage` | `rtslam/pose_graph_stage.hpp` | Builds/optimises graph on finish; exports raw/corrected trajectories. |
| `SemanticMask` / helpers | `rtslam/semantic.hpp` | Class mask, letterbox, argmax, overlay (model-independent). |
| `SemanticDnnBackend` / `SemanticStage` | `rtslam/semantic_*.hpp` | OpenCV DNN ONNX inference; publishes `Frame::semantic`. |
| `SemanticFusionStage` / fusion helpers | `rtslam/semantic_fusion.hpp` | Project MapPoints → sample mask → class votes. |
| `VideoPipeline` | `rtslam/video_pipeline.hpp` | Drives source and stages, collects `PipelineStats`. |
| `PipelineConfig` | `rtslam/pipeline_config.hpp` | Camera through semantic settings. |
| `ChessboardSpec` / `CalibrationCollector` / `CameraCalibrator` | `rtslam/camera_calibration.hpp` | Board geometry, diverse view collection, `calibrateCamera`. |

## Data flow

```
VideoSource ──Frame──> [Undistort?] ──> [Features?] ──> [VO?] ──> [Mapping?] ──> [Loop?] ──> [PoseGraph?] ──> [Semantic?] ──> [Display?]
```

Semantic segmentation is optional and independent: `VideoSource → Semantic → Display`
is a valid configuration.

`VideoPipeline::run` calls `on_start` once per stage, then for every frame
invokes each stage in insertion order. A stage returning `false` from `process`
stops the run. `on_finish` always runs. Stages may rewrite `frame.image` in
place (undistort remap, feature / VO / map overlays).

## Camera calibration flow

```
VideoSource / webcam
        │
        ▼
ChessboardDetector (findChessboardCornersSB, fallback + cornerSubPix)
        │
        ▼
CalibrationCollector (SPACE accept, diversity gate)
        │
        ▼
CameraCalibrator (calibrateCamera + per-view reprojection errors)
        │
        ▼
PipelineConfig::save → local gitignored camera YAML
```

`UndistortStage` loads that YAML through `PipelineConfig::load`, validates
intrinsics, checks stream resolution, builds remap tables once in `on_start`,
and remaps every frame. It is inserted only when `--undistort` /
`video.undistort` is on. Runtime logs never print numerical intrinsics or
distortion coefficients from a loaded calibration file.

## Feature matching flow (Stage 3)

```
Frame (optionally undistorted)
        │
        ▼
OrbExtractor  → keypoints + binary descriptors
        │
        ▼
FeatureMatcher (prev ↔ curr)
   Hamming KNN (k=2) → Lowe ratio → mutual / unique → optional F-RANSAC
        │
        ▼
FrameCorrespondences (cleared/replaced every frame) → optional overlay
```

Fundamental-matrix RANSAC removes geometric outliers. It is **not** essential-
matrix pose recovery. Correspondences are tagged with exact prev/curr indices
and timestamps so Stage 4 can reject missing, stale, or mismatched data.

## Visual odometry flow (Stage 4)

```
FrameCorrespondences + calibrated K + was_undistorted
        │
        ▼
RelativePoseEstimator
   findEssentialMat (RANSAC) → recoverPose → motion checks
   (min inliers, ratio, cheirality, parallax, rotation, planar H vs E, …)
        │
        ▼
VisualOdometryStage
   Initializing → Tracking → Lost (+ soft reinit)
   T_world_curr = T_world_prev * inverse(T_curr_prev)
   translation normalised to unit length each accepted step
        │
        ▼
CSV under outputs/trajectories/ + optional X–Z overlay
```

### Pose convention

OpenCV `recoverPose(points_prev, points_curr)` returns `R`, `t` such that
`X_curr = R * X_prev + t`, i.e. `T_curr_prev = [R|t]`. Stored poses are
**camera-to-world** (`X_world = R_world_camera * X_camera + t_world_camera`).
Accumulation therefore uses:

`T_world_curr = T_world_prev * inverse(T_curr_prev)`

### Monocular scale

`recoverPose` recovers **translation direction**, not a reliable frame-to-frame
magnitude. Without triangulation or another scale source, Stage 4 accumulates a
**unit-step / direction-only diagnostic trajectory**. Positions are not metres
and are not a geometrically scale-consistent path. Consistent monocular scale
belongs to a later stage with multi-frame geometry.

### Degeneracies

Pure rotation, near-zero parallax, stationary/duplicated frames, failed
essential-matrix or cheirality checks, and homography-dominated planar scenes
are rejected. Translation is never fabricated when geometry is unreliable.

VO requires `--config` (calibrated) and `--undistort`, and implies feature
matching. It is disabled by default.

## Sparse mapping flow (Stages 5–6)

```
FrameCorrespondences (+ keypoint indices) + FramePoseInfo + K
        │
        ▼
For each inlier match:
   prev_feature already → MapPoint ?
        │ yes                         │ no
        ▼                             ▼
   add observation              triangulatePoints + validate
   (reuse landmark)             create MapPoint + 2 observations
        │
        ▼
SparseMap (persistent, multi-observation landmarks) → PLY / CSV
```

Mapping does not re-run ORB or matching. Coordinates share Stage 4's unit-step
diagnostic scale. There is no bundle adjustment yet.

## Loop closure flow (Stage 7)

```
VO keyframe + FrameFeatures (reused ORB; no second extract)
        │
        ▼
LoopKeyframeDatabase (exclude recent neighbours by min separation)
        │
        ▼
Descriptor match (Hamming KNN + ratio + mutual/unique)
        │
        ▼
Geometric verify: findEssentialMat + recoverPose  (or F-RANSAC fallback)
        │
        ▼
LoopConstraintStore (duplicate pair suppressed)
        │
        ▼
PoseGraphStage (on_finish): odometry edges + loop edges → Gauss-Newton SE(3)
        │
        ▼
Corrected keyframe poses + raw/corrected trajectory CSV (+ optional map warp)
```

Loop closure requires `--vo`. Pose-graph requires `--loop`. Both are disabled by
default. Accepted constraints are stored during the run; optimisation happens
once at the end.

## Pose-graph flow (Stage 8)

```
LoopKeyframeDatabase + LoopConstraintStore
        │
        ▼
Nodes = keyframes (first fixed); odometry edges = consecutive relatives
Loop edges = Stage 7 essential R,t (translation scaled to VO magnitude)
        │
        ▼
Internal Gauss-Newton on SE(3) residuals (OpenCV Mats only; no new deps)
        │
        ▼
Update keyframe poses; export trajectories; optional map point transform
```

Scale remains unit-step / diagnostic — not metres. This is global pose
correction, not full bundle adjustment.

## Semantic segmentation flow (Stage 9)

```
Frame BGR
   │
   ▼
letterbox (preserve aspect) → blobFromImage → OpenCV DNN ONNX forward
   │
   ▼
argmax over classes → unletterbox to original resolution → SemanticMask
   │
   ▼
optional colour overlay on frame.image  (DisplayStage only shows the image)
```

Requires OpenCV built with the `dnn` module and a local ONNX file (weights are
gitignored). Default label list is ADE20K (`models/semantic/ade20k_labels.txt`).

## Semantic MapPoint fusion flow (Stage 10)

```
valid MapPoints + Frame::pose_info + Frame::semantic
   │
   ▼
project_world_to_image (reject behind camera / out of bounds)
   │
   ▼
sample SemanticMask class id (reject invalid)
   │
   ▼
MapPoint::add_semantic_observation → votes / winner / confidence
```

Optional (`--semantic-fusion`). Runs after `SemanticStage`. Does not change
geometry or tracking.

## Annotated semantic video + map PLY (Stage 11)

`SemanticStage` can blend a deterministic class-colour overlay onto `frame.image`,
draw uppercase ADE20K names on large connected regions
(`--draw-semantic-labels`), and write an annotated MP4 with OpenCV
`VideoWriter` (`--semantic-video-output`). Skipped-interval frames reuse the last
mask so the overlay stays continuous.

When `mapping.semantic_map_colors` / `--semantic-map-colors` is set, the map PLY
includes `uchar` RGB (same palette as the overlay) plus semantic properties.
Unlabelled points use neutral gray. Legacy xyz-only export remains the default.

## Error handling

Construction validates and throws: `VideoSourceError`, `ConfigError`,
`CalibrationError`, `FeatureConfigError`, `VisualOdometryConfigError`,
`VisualOdometryError`, `MappingConfigError`, `MappingError`,
`LoopClosureConfigError`, `LoopClosureError`, `PoseGraphConfigError`,
`PoseGraphError`, `SemanticConfigError`, `SemanticError`. Steady-state
`VideoSource::read` returns `false` at end of stream. Applications catch by
type and map failures to a message and a non-zero exit code.

## Adding a stage

1. Subclass `FrameProcessor` in `cpp/include/rtslam/` and `cpp/src/`.
2. Add the source file to `rtslam_core` in `cpp/CMakeLists.txt`.
3. Construct it in an application and call `pipeline.add_stage(...)`.

Next planned stage: project polish / documentation wrap-up.

## Configuration

Settings resolve in one direction: built-in defaults, then the file given with
`--config`, then command line flags. `config/default.yaml` stays uncalibrated
and keeps stage enable flags at `0` on purpose. Real intrinsics come from
`camera_calibration` output (gitignored). All geometric and semantic stages are
opt-in.
