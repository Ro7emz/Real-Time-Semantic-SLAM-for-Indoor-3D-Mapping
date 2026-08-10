#pragma once

#include <cstdint>
#include <cstddef>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <opencv2/core.hpp>

#include "rtslam/frame_processor.hpp"
#include "rtslam/mapping_stage.hpp"
#include "rtslam/pipeline_config.hpp"
#include "rtslam/semantic.hpp"
#include "rtslam/sparse_map.hpp"

namespace rtslam {

/// Per-frame counters for Stage 10 semantic MapPoint fusion.
struct SemanticFusionFrameStats {
  std::size_t points_considered = 0;
  std::size_t points_updated = 0;
  std::size_t rejected_behind = 0;
  std::size_t rejected_out_of_bounds = 0;
  std::size_t rejected_invalid_class = 0;
  std::size_t skipped_no_mask = 0;
  std::size_t skipped_no_pose = 0;
};

struct SemanticFusionRunStats {
  std::int64_t frames = 0;
  std::int64_t frames_fused = 0;
  std::int64_t points_updated = 0;
  std::int64_t rejected_behind = 0;
  std::int64_t rejected_out_of_bounds = 0;
  std::int64_t rejected_invalid_class = 0;
};

/// Samples a CV_32SC1 semantic mask at integer pixel (u, v).
/// Returns false when the class id is invalid (<0 or >= max_class_count when
/// max_class_count > 0).
[[nodiscard]] bool sample_semantic_class(const SemanticMask& mask, int u,
                                         int v, int max_class_count,
                                         int* out_class_id);

/// Projects every valid MapPoint, samples the mask, and accumulates votes.
/// Does not modify geometry. Safe no-op when mask/pose/K are unusable.
[[nodiscard]] SemanticFusionFrameStats fuse_semantic_into_map(
    SparseMap& map, const SemanticMask& mask, const CameraPose& pose,
    const cv::Mat& K, int max_class_count = 0);

/// Optional stage: 2D SemanticMask + SparseMap → persistent semantic labels.
/// Requires MappingStage upstream. Does not depend on DNN success beyond a
/// valid mask on the frame; never throws when the mask is missing.
class SemanticFusionStage final : public FrameProcessor {
 public:
  SemanticFusionStage(SemanticConfig config, CameraConfig camera,
                      std::shared_ptr<MappingStage> mapping);

  [[nodiscard]] std::string name() const override { return "semantic_fusion"; }

  void on_start(const VideoMetadata& metadata) override;
  bool process(Frame& frame) override;
  void on_finish() override;

  [[nodiscard]] const SemanticFusionRunStats& totals() const noexcept {
    return totals_;
  }

 private:
  void print_stats(std::int64_t frame_index, bool force) const;
  void print_map_class_summary() const;

  SemanticConfig config_;
  CameraConfig camera_;
  cv::Mat K_;
  std::shared_ptr<MappingStage> mapping_;
  SemanticFusionRunStats totals_;
  std::vector<std::string> class_names_;
};

}  // namespace rtslam
