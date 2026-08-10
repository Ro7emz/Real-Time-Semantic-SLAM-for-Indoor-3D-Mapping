#pragma once

#include <cstdint>
#include <optional>
#include <string>

#include "rtslam/frame_processor.hpp"
#include "rtslam/loop_closure.hpp"
#include "rtslam/pipeline_config.hpp"

namespace rtslam {

struct LoopClosureRunStats {
  std::int64_t frames = 0;
  std::int64_t keyframes_stored = 0;
  std::int64_t detection_attempts = 0;
  std::int64_t candidates_considered = 0;
  std::int64_t candidates_matched = 0;
  std::int64_t geometrically_verified = 0;
  std::int64_t loops_accepted = 0;
  std::int64_t loops_rejected = 0;
  std::int64_t duplicate_suppressed = 0;
};

/// Detects and verifies loop closures against a keyframe database.
/// Does not optimise poses. Requires VO keyframes and published FrameFeatures.
class LoopClosureStage final : public FrameProcessor {
 public:
  LoopClosureStage(LoopClosureConfig config, FeatureConfig feature_config,
                   std::optional<CameraConfig> camera = std::nullopt);

  [[nodiscard]] std::string name() const override { return "loop"; }

  void on_start(const VideoMetadata& metadata) override;
  bool process(Frame& frame) override;
  void on_finish() override;

  [[nodiscard]] const LoopKeyframeDatabase& database() const noexcept {
    return database_;
  }
  [[nodiscard]] LoopKeyframeDatabase& database() noexcept { return database_; }
  [[nodiscard]] const LoopConstraintStore& constraints() const noexcept {
    return constraints_;
  }
  [[nodiscard]] const LoopClosureRunStats& totals() const noexcept {
    return totals_;
  }

 private:
  void print_stats(std::int64_t frame_index, bool force) const;

  LoopClosureConfig config_;
  FeatureConfig feature_config_;
  std::optional<CameraConfig> camera_;
  LoopClosureDetector detector_;
  LoopKeyframeDatabase database_;
  LoopConstraintStore constraints_;
  LoopClosureRunStats totals_;
};

}  // namespace rtslam
