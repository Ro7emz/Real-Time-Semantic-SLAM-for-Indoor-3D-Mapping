#pragma once

#include <cstdint>
#include <optional>
#include <string>

#include "rtslam/frame_processor.hpp"
#include "rtslam/orb_features.hpp"
#include "rtslam/pipeline_config.hpp"

namespace rtslam {

/// Detects ORB features on each frame, matches them to the previous frame, and
/// optionally overlays results. Disabled unless FeatureConfig::enabled is true
/// (the stage is simply not inserted when features are off).
class FeatureMatchStage final : public FrameProcessor {
 public:
  /// @param config Feature settings (must already be validated).
  /// @param camera Optional calibrated camera used only to stamp
  ///        Frame::has_valid_calibration. Never invents intrinsics.
  FeatureMatchStage(FeatureConfig config,
                    std::optional<CameraConfig> camera = std::nullopt);

  [[nodiscard]] std::string name() const override { return "features"; }

  void on_start(const VideoMetadata& metadata) override;
  bool process(Frame& frame) override;
  void on_finish() override;

  [[nodiscard]] const FeatureMatchStats& last_stats() const noexcept {
    return last_stats_;
  }

  /// Aggregate counters across the whole run.
  struct RunTotals {
    std::int64_t frames = 0;
    std::int64_t frames_with_matches = 0;
    double sum_prev_keypoints = 0.0;
    double sum_curr_keypoints = 0.0;
    double sum_ratio_matches = 0.0;
    double sum_mutual_matches = 0.0;
    double sum_ransac_inliers = 0.0;
    double sum_detect_ms = 0.0;
    double sum_match_ms = 0.0;
  };

  [[nodiscard]] const RunTotals& totals() const noexcept { return totals_; }

 private:
  void print_stats(const FeatureMatchStats& stats, std::int64_t frame_index,
                   bool force) const;

  FeatureConfig config_;
  std::optional<CameraConfig> camera_;
  OrbExtractor extractor_;
  FeatureMatcher matcher_;
  FrameFeatures prev_;
  std::int64_t prev_index_ = -1;
  double prev_timestamp_ms_ = 0.0;
  bool has_prev_ = false;
  FeatureMatchStats last_stats_;
  RunTotals totals_;
};

}  // namespace rtslam
