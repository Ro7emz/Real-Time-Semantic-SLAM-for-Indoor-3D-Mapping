#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "rtslam/frame_processor.hpp"
#include "rtslam/video_source.hpp"

namespace rtslam {

/// Timing summary of a pipeline run. All durations are in milliseconds.
struct PipelineStats {
  std::int64_t frames_processed = 0;

  /// Wall clock time of the whole loop, decoding and stages included.
  double total_wall_ms = 0.0;

  /// Time spent inside VideoSource::read().
  double decode_ms = 0.0;

  /// Time spent inside the frame processing stages.
  double stages_ms = 0.0;

  /// True when a stage or the frame limit ended the run before end of stream.
  bool stopped_early = false;

  [[nodiscard]] double avg_decode_ms() const noexcept {
    return average(decode_ms);
  }

  [[nodiscard]] double avg_stages_ms() const noexcept {
    return average(stages_ms);
  }

  /// Average end-to-end cost of one frame (decode plus stages).
  [[nodiscard]] double avg_frame_ms() const noexcept {
    return average(total_wall_ms);
  }

  /// Throughput actually achieved by the run.
  [[nodiscard]] double achieved_fps() const noexcept {
    return total_wall_ms > 0.0
               ? static_cast<double>(frames_processed) * 1000.0 / total_wall_ms
               : 0.0;
  }

 private:
  [[nodiscard]] double average(double total) const noexcept {
    return frames_processed > 0
               ? total / static_cast<double>(frames_processed)
               : 0.0;
  }
};

/// Pulls frames from a VideoSource and pushes them through an ordered list of
/// stages while measuring where the time goes.
class VideoPipeline {
 public:
  explicit VideoPipeline(VideoSource source);

  /// Appends a stage. Stages run in insertion order for every frame.
  void add_stage(std::shared_ptr<FrameProcessor> stage);

  /// Runs until the stream ends, a stage requests a stop, or `max_frames`
  /// frames have been processed. `max_frames` <= 0 means no limit.
  PipelineStats run(std::int64_t max_frames = 0);

  [[nodiscard]] const VideoMetadata& metadata() const noexcept {
    return source_.metadata();
  }

  [[nodiscard]] std::size_t stage_count() const noexcept {
    return stages_.size();
  }

 private:
  VideoSource source_;
  std::vector<std::shared_ptr<FrameProcessor>> stages_;
};

}  // namespace rtslam
