# Architecture

The C++ side is a small static library, `rtslam_core`, plus thin applications
under `cpp/apps/`. Applications parse arguments and print reports; all reusable
logic lives in the library.

## Current types

| Type | Header | Responsibility |
| --- | --- | --- |
| `Frame` | `rtslam/frame.hpp` | Image, index, timestamp, `was_undistorted`, `has_valid_calibration`. |
| `VideoMetadata` | `rtslam/video_source.hpp` | Static stream properties: size, fps, frame count, codec. |
| `VideoSource` | `rtslam/video_source.hpp` | File or webcam capture; validates input; hands out frames. |
| `FrameProcessor` | `rtslam/frame_processor.hpp` | Interface for one per-frame stage (`process(Frame&)`). |
| `DisplayStage` | `rtslam/display_stage.hpp` | Shows frames, aborts the run on Esc or `q`. |
| `UndistortStage` | `rtslam/undistort_stage.hpp` | Remaps frames; stamps undistort / calibration metadata. |
| `OrbExtractor` / `FeatureMatcher` | `rtslam/orb_features.hpp` | ORB detect/describe; Hamming KNN + ratio + mutual + F-RANSAC. |
| `FeatureMatchStage` | `rtslam/feature_match_stage.hpp` | Consecutive-frame matching stage with stats and overlays. |
| `VideoPipeline` | `rtslam/video_pipeline.hpp` | Drives source and stages, collects `PipelineStats`. |
| `PipelineConfig` | `rtslam/pipeline_config.hpp` | Camera, video, and features settings; load/save YAML. |
| `ChessboardSpec` / `CalibrationCollector` / `CameraCalibrator` | `rtslam/camera_calibration.hpp` | Board geometry, diverse view collection, `calibrateCamera`. |

## Data flow

```
VideoSource ──Frame──> [UndistortStage?] ──> [FeatureMatchStage?] ──> [DisplayStage?]
                              │                        │
                              │                        └── prev keypoints/descriptors
                              └── was_undistorted / has_valid_calibration
```

`VideoPipeline::run` calls `on_start` once per stage, then for every frame
invokes each stage in insertion order. A stage returning `false` from `process`
stops the run. `on_finish` always runs. Stages may rewrite `frame.image` in
place (undistort remap, feature overlays).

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
`video.undistort` is on.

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
stats + optional overlay → DisplayStage
```

Fundamental-matrix RANSAC removes geometric outliers. It is **not** essential-
matrix pose recovery and does not produce a trajectory. Stage 3 runs without
calibration; metric visual odometry in Stage 4 will require a valid camera
model for the same capture settings.

## Error handling

Construction validates and throws: `VideoSourceError`, `ConfigError`,
`CalibrationError`, `FeatureConfigError`. Steady-state `VideoSource::read`
returns `false` at end of stream. Applications catch by type and map failures
to a message and a non-zero exit code.

## Adding a stage

1. Subclass `FrameProcessor` in `cpp/include/rtslam/` and `cpp/src/`.
2. Add the source file to `rtslam_core` in `cpp/CMakeLists.txt`.
3. Construct it in an application and call `pipeline.add_stage(...)`.

Next planned stage: visual odometry (Stage 4), which will consume Stage 3
correspondences and calibrated intrinsics.

## Configuration

Settings resolve in one direction: built-in defaults, then the file given with
`--config`, then command line flags. `config/default.yaml` stays uncalibrated
and keeps `features.enabled: 0` on purpose. Real intrinsics come from
`camera_calibration` output (gitignored). Feature matching is opt-in via
`--features` or `features.enabled`.
