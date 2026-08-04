# Architecture

The C++ side is a small static library, `rtslam_core`, plus thin applications
under `cpp/apps/`. Applications parse arguments and print reports; all reusable
logic lives in the library.

## Current types

| Type | Header | Responsibility |
| --- | --- | --- |
| `Frame` | `rtslam/frame.hpp` | One decoded image plus its index and timestamp. |
| `VideoMetadata` | `rtslam/video_source.hpp` | Static stream properties: size, fps, frame count, codec. |
| `VideoSource` | `rtslam/video_source.hpp` | Owns a `cv::VideoCapture`, validates the path, hands out frames. |
| `FrameProcessor` | `rtslam/frame_processor.hpp` | Interface for one per-frame stage. |
| `DisplayStage` | `rtslam/display_stage.hpp` | Shows frames, aborts the run on Esc or `q`. |
| `VideoPipeline` | `rtslam/video_pipeline.hpp` | Drives source and stages, collects `PipelineStats`. |
| `PipelineConfig` | `rtslam/pipeline_config.hpp` | Camera and video settings read from a FileStorage file. |

## Data flow

```
VideoSource ──Frame──> VideoPipeline ──Frame──> stage 1 ──> stage 2 ──> ...
                            │
                            └──> PipelineStats (decode ms, stage ms, fps)
```

`VideoPipeline::run` calls `on_start` once per stage, then for every frame
invokes each stage in insertion order. A stage returning `false` from `process`
stops the run, which is how `--display` supports quitting mid-video. `on_finish`
always runs, so stages can release windows and flush files.

## Error handling

Construction validates and throws: `VideoSource` reports a missing path, a
directory, an unreadable file or an unsupported codec through
`VideoSourceError`, and `PipelineConfig::load` reports parse problems through
`ConfigError`. A constructed object is therefore always usable. Steady-state
calls do not throw: `VideoSource::read` returns `false` at end of stream.
`main` catches by type and maps each failure to a message and a non-zero exit
code.

## Adding a stage

1. Subclass `FrameProcessor` in `cpp/include/rtslam/` and `cpp/src/`.
2. Add the source file to `rtslam_core` in `cpp/CMakeLists.txt`.
3. Construct it in an application and call `pipeline.add_stage(...)`.

Stages planned next: feature extraction (stage 3), then visual odometry
(stage 4), which will consume the keypoints produced by the former. Because
timing is collected per run, each new stage's cost is visible immediately in the
`avg stages` figure.

## Configuration

Settings resolve in one direction: built-in defaults, then the file given with
`--config`, then command line flags. This keeps a config file optional while
letting a single run be tweaked without editing it.
