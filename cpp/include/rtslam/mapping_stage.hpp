#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <unordered_map>

#include <opencv2/core.hpp>

#include "rtslam/frame_processor.hpp"
#include "rtslam/pipeline_config.hpp"
#include "rtslam/pose.hpp"
#include "rtslam/sparse_map.hpp"

namespace rtslam {

struct MappingRunStats {
  std::int64_t frames = 0;
  std::int64_t triangulation_attempts = 0;
  std::int64_t points_added = 0;
  std::int64_t points_rejected = 0;
  std::int64_t keyframes_used = 0;
  /// Stage 6 landmark tracking.
  std::int64_t landmarks_reused = 0;
  std::int64_t landmarks_created = 0;
  std::int64_t observations_added = 0;
  std::int64_t associations_rejected = 0;
};

/// Triangulates new landmarks and tracks existing ones across Stage 3
/// correspondences using Stage 4 poses. Requires VO upstream. Does not
/// re-detect or re-match features.
class MappingStage final : public FrameProcessor {
 public:
  MappingStage(MappingConfig config, CameraConfig camera);

  [[nodiscard]] std::string name() const override { return "mapping"; }

  void on_start(const VideoMetadata& metadata) override;
  bool process(Frame& frame) override;
  void on_finish() override;

  [[nodiscard]] const SparseMap& map() const noexcept { return map_; }
  [[nodiscard]] SparseMap& map() noexcept { return map_; }
  [[nodiscard]] const MappingRunStats& totals() const noexcept {
    return totals_;
  }

  /// Re-exports the current map to the configured output path.
  void export_map() const;

 private:
  void draw_overlay(Frame& frame) const;
  void print_stats(std::int64_t frame_index, bool force) const;

  MappingConfig config_;
  CameraConfig camera_;
  cv::Mat K_;
  SparseMap map_;
  MappingRunStats totals_;

  bool have_prev_pose_ = false;
  std::int64_t prev_pose_index_ = -1;
  CameraPose prev_pose_;
  /// Keypoint index in the previous accepted frame → MapPoint id.
  std::unordered_map<int, std::int64_t> prev_kp_to_mp_;
  std::filesystem::path map_path_;
};

}  // namespace rtslam
