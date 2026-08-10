#pragma once

#include <cstdint>
#include <filesystem>
#include <string>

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
};

/// Triangulates Stage 3 correspondences using Stage 4 poses into a persistent
/// SparseMap. Requires VO upstream. Does not re-detect or re-match features.
class MappingStage final : public FrameProcessor {
 public:
  MappingStage(MappingConfig config, CameraConfig camera);

  [[nodiscard]] std::string name() const override { return "mapping"; }

  void on_start(const VideoMetadata& metadata) override;
  bool process(Frame& frame) override;
  void on_finish() override;

  [[nodiscard]] const SparseMap& map() const noexcept { return map_; }
  [[nodiscard]] const MappingRunStats& totals() const noexcept {
    return totals_;
  }

 private:
  void draw_overlay(Frame& frame) const;
  void print_stats(std::int64_t frame_index, bool force) const;
  void export_map() const;

  MappingConfig config_;
  CameraConfig camera_;
  cv::Mat K_;
  SparseMap map_;
  MappingRunStats totals_;

  bool have_prev_pose_ = false;
  std::int64_t prev_pose_index_ = -1;
  CameraPose prev_pose_;
  std::filesystem::path map_path_;
};

}  // namespace rtslam
