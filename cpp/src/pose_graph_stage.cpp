#include "rtslam/pose_graph_stage.hpp"

#include <filesystem>
#include <iostream>

namespace rtslam {

PoseGraphStage::PoseGraphStage(PoseGraphConfig config,
                               std::shared_ptr<LoopClosureStage> loop_stage,
                               std::shared_ptr<MappingStage> mapping_stage)
    : config_(std::move(config)),
      loop_stage_(std::move(loop_stage)),
      mapping_stage_(std::move(mapping_stage)) {
  config_.validate();
  if (!loop_stage_) {
    throw PoseGraphError(
        "PoseGraphStage requires LoopClosureStage. Enable --loop with "
        "--pose-graph.");
  }
}

void PoseGraphStage::on_start(const VideoMetadata& /*metadata*/) {
  graph_.clear();
  stats_ = {};
}

bool PoseGraphStage::process(Frame& /*frame*/) {
  // Optimisation runs once at the end of the stream.
  return true;
}

void PoseGraphStage::on_finish() {
  graph_ = build_pose_graph_from_loop_data(loop_stage_->database(),
                                           loop_stage_->constraints(),
                                           config_.loop_edge_weight);

  PoseGraphOptimizer optimizer(config_);
  stats_ = optimizer.optimize(graph_);

  std::filesystem::path base = config_.trajectory_output;
  if (base.empty()) {
    base = "outputs/trajectories/pose_graph";
  }

  std::filesystem::path raw_path;
  std::filesystem::path corr_path;
  if (base.extension() == ".csv") {
    const auto stem = base.parent_path() / base.stem();
    raw_path = std::filesystem::path(stem.string() + "_raw.csv");
    corr_path = std::filesystem::path(stem.string() + "_corrected.csv");
  } else {
    raw_path = std::filesystem::path(base.string() + "_raw.csv");
    corr_path = std::filesystem::path(base.string() + "_corrected.csv");
  }

  write_pose_graph_trajectory_csv(raw_path, graph_, true);
  write_pose_graph_trajectory_csv(corr_path, graph_, false);

  const std::size_t updated =
      apply_corrected_poses_to_loop_database(graph_, loop_stage_->database());

  std::size_t map_updated = 0;
  if (config_.update_map && mapping_stage_ &&
      mapping_stage_->map().valid_count() > 0) {
    map_updated = apply_pose_corrections_to_map(
        graph_, loop_stage_->database(), mapping_stage_->map());
    mapping_stage_->export_map();
  }

  std::cout << "\nPose-graph summary\n"
            << "  nodes                    : " << stats_.nodes << '\n'
            << "  odometry edges           : " << stats_.odometry_edges << '\n'
            << "  loop edges               : " << stats_.loop_edges << '\n'
            << "  fixed nodes              : " << stats_.fixed_nodes << '\n'
            << "  iterations               : " << stats_.iterations << '\n'
            << "  initial error            : " << stats_.initial_error << '\n'
            << "  final error              : " << stats_.final_error << '\n'
            << "  initial loop error       : "
            << stats_.initial_loop_closure_error << '\n'
            << "  final loop error         : "
            << stats_.final_loop_closure_error << '\n'
            << "  corrected poses          : " << stats_.corrected_poses
            << '\n'
            << "  keyframes updated        : " << updated << '\n'
            << "  map points transformed   : " << map_updated << '\n'
            << "  optimize ms              : " << stats_.optimize_ms << '\n'
            << "  status                   : " << stats_.note << '\n'
            << "  raw trajectory           : " << raw_path.string() << '\n'
            << "  corrected trajectory     : " << corr_path.string() << '\n';
}

}  // namespace rtslam
