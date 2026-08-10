#pragma once

#include <memory>
#include <string>

#include "rtslam/frame_processor.hpp"
#include "rtslam/loop_closure_stage.hpp"
#include "rtslam/mapping_stage.hpp"
#include "rtslam/pipeline_config.hpp"
#include "rtslam/pose_graph.hpp"

namespace rtslam {

/// Builds and optimises a pose graph after loop closure.
/// Runs work in on_finish (no per-frame cost). Requires LoopClosureStage.
class PoseGraphStage final : public FrameProcessor {
 public:
  PoseGraphStage(PoseGraphConfig config,
                 std::shared_ptr<LoopClosureStage> loop_stage,
                 std::shared_ptr<MappingStage> mapping_stage = nullptr);

  [[nodiscard]] std::string name() const override { return "pose_graph"; }

  void on_start(const VideoMetadata& metadata) override;
  bool process(Frame& frame) override;
  void on_finish() override;

  [[nodiscard]] const PoseGraph& graph() const noexcept { return graph_; }
  [[nodiscard]] const PoseGraphOptimizeStats& stats() const noexcept {
    return stats_;
  }

 private:
  PoseGraphConfig config_;
  std::shared_ptr<LoopClosureStage> loop_stage_;
  std::shared_ptr<MappingStage> mapping_stage_;
  PoseGraph graph_;
  PoseGraphOptimizeStats stats_;
};

}  // namespace rtslam
