#include "rtslam/video_pipeline.hpp"

#include <chrono>
#include <stdexcept>
#include <utility>

namespace rtslam {
namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point start, Clock::time_point end) {
  return std::chrono::duration<double, std::milli>(end - start).count();
}

}  // namespace

VideoPipeline::VideoPipeline(VideoSource source) : source_(std::move(source)) {}

void VideoPipeline::add_stage(std::shared_ptr<FrameProcessor> stage) {
  if (!stage) {
    throw std::invalid_argument("VideoPipeline: stage must not be null.");
  }
  stages_.push_back(std::move(stage));
}

PipelineStats VideoPipeline::run(std::int64_t max_frames) {
  const VideoMetadata& metadata = source_.metadata();
  for (const auto& stage : stages_) {
    stage->on_start(metadata);
  }

  PipelineStats stats;
  Frame frame;
  const Clock::time_point run_start = Clock::now();

  while (max_frames <= 0 || stats.frames_processed < max_frames) {
    const Clock::time_point decode_start = Clock::now();
    const bool has_frame = source_.read(frame);
    const Clock::time_point decode_end = Clock::now();
    stats.decode_ms += elapsed_ms(decode_start, decode_end);

    if (!has_frame) {
      break;
    }

    bool keep_going = true;
    for (const auto& stage : stages_) {
      if (!stage->process(frame)) {
        keep_going = false;
        break;
      }
    }
    stats.stages_ms += elapsed_ms(decode_end, Clock::now());
    ++stats.frames_processed;

    if (!keep_going) {
      stats.stopped_early = true;
      break;
    }
  }

  stats.total_wall_ms = elapsed_ms(run_start, Clock::now());
  if (max_frames > 0 && stats.frames_processed >= max_frames) {
    stats.stopped_early = true;
  }

  for (const auto& stage : stages_) {
    stage->on_finish();
  }
  return stats;
}

}  // namespace rtslam
