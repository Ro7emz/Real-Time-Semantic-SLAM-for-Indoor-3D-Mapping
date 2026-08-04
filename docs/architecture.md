# Architecture

The C++ side is a small static library, `rtslam_core`, plus thin applications
under `cpp/apps/`. Applications parse arguments and print reports; all reusable
logic lives in the library.

## Current types

| Type | Header | Responsibility |
| --- | --- | --- |
| `Frame` | `rtslam/frame.hpp` | One decoded image plus its index and timestamp. |
| `VideoMetadata` | `rtslam/video_source.hpp` | Static stream properties: size, fps, frame count, codec. |
| `VideoSource` | `rtslam/video_source.hpp` | File or webcam capture; validates input; hands out frames. |
| `FrameProcessor` | `rtslam/frame_processor.hpp` | Interface for one per-frame stage (`process(Frame&)`). |
| `DisplayStage` | `rtslam/display_stage.hpp` | Shows frames, aborts the run on Esc or `q`. |
| `UndistortStage` | `rtslam/undistort_stage.hpp` | Remaps frames with precomputed calibration maps. |
| `VideoPipeline` | `rtslam/video_pipeline.hpp` | Drives source and stages, collects `PipelineStats`. |
| `PipelineConfig` | `rtslam/pipeline_config.hpp` | Camera and video settings; load/save FileStorage YAML. |
| `ChessboardSpec` / `CalibrationCollector` / `CameraCalibrator` | `rtslam/camera_calibration.hpp` | Board geometry, diverse view collection, `calibrateCamera`. |

## Data flow

```
VideoSource ──Frame──> VideoPipeline ──Frame──> UndistortStage? ──> DisplayStage? ──> ...
                            │
                            └──> PipelineStats (decode ms, stage ms, fps)
```

`VideoPipeline::run` calls `on_start` once per stage, then for every frame
invokes each stage in insertion order. A stage returning `false` from `process`
stops the run. `on_finish` always runs. Stages may rewrite `frame.image` in
place; that is how `UndistortStage` feeds corrected pixels to later stages.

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
PipelineConfig::save → config/camera_calib.yaml
```

`UndistortStage` then reads that YAML through `PipelineConfig::load`, validates
the intrinsics, checks that the stream resolution matches the calibrated
width/height, builds `initUndistortRectifyMap` once in `on_start`, and remaps
every frame. It is never inserted unless `--undistort` / `video.undistort` is
on, so Stage 1 behaviour stays intact by default.

## Error handling

Construction validates and throws: `VideoSource` reports a missing path, a
directory, an unreadable file or an unsupported codec through
`VideoSourceError`; `PipelineConfig::load` reports parse problems through
`ConfigError`; calibration and undistortion failures use `CalibrationError`.
A constructed object is therefore always usable for steady-state work.
`VideoSource::read` returns `false` at end of stream. Applications catch by
type and map each failure to a message and a non-zero exit code.

## Adding a stage

1. Subclass `FrameProcessor` in `cpp/include/rtslam/` and `cpp/src/`.
2. Add the source file to `rtslam_core` in `cpp/CMakeLists.txt`.
3. Construct it in an application and call `pipeline.add_stage(...)`.

Stages planned next: feature extraction (stage 3), then visual odometry
(stage 4). Because timing is collected per run, each new stage's cost is visible
immediately in the `avg stages` figure.

## Configuration

Settings resolve in one direction: built-in defaults, then the file given with
`--config`, then command line flags. `config/default.yaml` stays uncalibrated on
purpose; real intrinsics come from `camera_calibration` output.
