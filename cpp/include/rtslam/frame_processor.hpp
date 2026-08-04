#pragma once

#include <string>

#include "rtslam/frame.hpp"
#include "rtslam/video_source.hpp"

namespace rtslam {

/// Interface for one stage of the per-frame pipeline.
///
/// Stages are the extension point of the system: feature extraction, visual
/// odometry, mapping and object detection bridges are all expected to be
/// implemented as FrameProcessor subclasses and appended to a VideoPipeline.
class FrameProcessor {
 public:
  virtual ~FrameProcessor() = default;

  FrameProcessor() = default;
  FrameProcessor(const FrameProcessor&) = delete;
  FrameProcessor& operator=(const FrameProcessor&) = delete;

  /// Name used in log output.
  [[nodiscard]] virtual std::string name() const = 0;

  /// Called once before the first frame, with the properties of the stream.
  virtual void on_start(const VideoMetadata& /*metadata*/) {}

  /// Handles a single frame.
  /// @return false to request that the pipeline stops early.
  virtual bool process(const Frame& frame) = 0;

  /// Called once after the last frame, including when a stage stopped the run.
  virtual void on_finish() {}
};

}  // namespace rtslam
