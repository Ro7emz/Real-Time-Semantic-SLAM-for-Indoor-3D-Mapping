#pragma once

#include <cstdint>
#include <cstddef>
#include <filesystem>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <opencv2/core.hpp>

#include "rtslam/loop_closure.hpp"
#include "rtslam/pipeline_config.hpp"
#include "rtslam/pose.hpp"
#include "rtslam/sparse_map.hpp"

namespace rtslam {

enum class PoseGraphEdgeType {
  Odometry = 0,
  Loop = 1,
};

inline const char* pose_graph_edge_type_name(PoseGraphEdgeType type) noexcept {
  switch (type) {
    case PoseGraphEdgeType::Odometry:
      return "odometry";
    case PoseGraphEdgeType::Loop:
      return "loop";
  }
  return "unknown";
}

/// One keyframe node in the pose graph (camera-to-world).
struct PoseGraphNode {
  std::int64_t id = -1;
  std::int64_t frame_index = -1;
  CameraPose pose_raw = CameraPose::identity();
  CameraPose pose = CameraPose::identity();  // current estimate
  bool fixed = false;
};

/// Relative constraint: T_w_to ≈ T_w_from * T_from_to (4x4 CV_64F).
struct PoseGraphEdge {
  std::int64_t id = -1;
  std::int64_t from_id = -1;
  std::int64_t to_id = -1;
  PoseGraphEdgeType type = PoseGraphEdgeType::Odometry;
  cv::Mat T_from_to;  // 4x4 CV_64F
  double weight = 1.0;
};

struct PoseGraphOptimizeStats {
  std::size_t nodes = 0;
  std::size_t odometry_edges = 0;
  std::size_t loop_edges = 0;
  std::size_t fixed_nodes = 0;
  int iterations = 0;
  double initial_error = 0.0;
  double final_error = 0.0;
  double initial_loop_closure_error = 0.0;
  double final_loop_closure_error = 0.0;
  std::size_t corrected_poses = 0;
  double optimize_ms = 0.0;
  bool converged = false;
  std::string note;
};

/// Lightweight pose graph for Stage 8 (no bundle adjustment).
class PoseGraph {
 public:
  [[nodiscard]] const std::vector<PoseGraphNode>& nodes() const noexcept {
    return nodes_;
  }
  [[nodiscard]] std::vector<PoseGraphNode>& nodes() noexcept { return nodes_; }

  [[nodiscard]] const std::vector<PoseGraphEdge>& edges() const noexcept {
    return edges_;
  }
  [[nodiscard]] std::vector<PoseGraphEdge>& edges() noexcept { return edges_; }

  [[nodiscard]] std::size_t node_count() const noexcept { return nodes_.size(); }
  [[nodiscard]] std::size_t edge_count() const noexcept { return edges_.size(); }

  [[nodiscard]] std::size_t odometry_edge_count() const noexcept;
  [[nodiscard]] std::size_t loop_edge_count() const noexcept;

  [[nodiscard]] PoseGraphNode* find_node(std::int64_t id);
  [[nodiscard]] const PoseGraphNode* find_node(std::int64_t id) const;

  /// Appends a node. First successfully added node is fixed by default.
  /// Returns false if id already exists.
  bool add_node(PoseGraphNode node);

  /// Adds an edge. Rejects invalid / duplicate (from,to,type) pairs.
  bool add_edge(PoseGraphEdge edge);

  void clear();

  /// Sum of weighted squared SE(3) residuals over all edges (or only loops).
  [[nodiscard]] double total_error(bool loops_only = false) const;

  /// SE(3) residual magnitude for one edge (unweighted).
  [[nodiscard]] double edge_error(const PoseGraphEdge& edge) const;

 private:
  std::vector<PoseGraphNode> nodes_;
  std::vector<PoseGraphEdge> edges_;
  std::unordered_map<std::int64_t, std::size_t> id_to_index_;
  std::int64_t next_edge_id_ = 0;
};

/// Gauss-Newton SE(3) pose-graph optimiser (first node typically fixed).
class PoseGraphOptimizer {
 public:
  explicit PoseGraphOptimizer(PoseGraphConfig config = {});

  [[nodiscard]] PoseGraphOptimizeStats optimize(PoseGraph& graph) const;

 private:
  PoseGraphConfig config_;
};

/// Builds a graph from Stage 7 keyframes + loop constraints.
/// Sequential odometry edges use relative transforms implied by raw VO poses.
/// Loop edges use essential R,t (translation re-scaled to match VO magnitude).
[[nodiscard]] PoseGraph build_pose_graph_from_loop_data(
    const LoopKeyframeDatabase& database,
    const LoopConstraintStore& constraints, double loop_edge_weight = 1.0);

/// Writes keyframe trajectory CSV (raw or corrected). Units are diagnostic.
void write_pose_graph_trajectory_csv(const std::filesystem::path& path,
                                     const PoseGraph& graph, bool use_raw);

/// Applies corrected camera-to-world poses back onto loop keyframes.
std::size_t apply_corrected_poses_to_loop_database(PoseGraph& graph,
                                                   LoopKeyframeDatabase& db);

/// Transforms map points using first-observation frame → keyframe pose deltas.
std::size_t apply_pose_corrections_to_map(
    const PoseGraph& graph, const LoopKeyframeDatabase& db, SparseMap& map);

/// SE(3) helpers shared with tests.
[[nodiscard]] cv::Mat pose_to_se3(const CameraPose& pose);
[[nodiscard]] CameraPose se3_to_pose(const cv::Mat& T);
[[nodiscard]] cv::Mat se3_log(const cv::Mat& T);
[[nodiscard]] cv::Mat se3_exp(const cv::Mat& xi);
[[nodiscard]] cv::Mat se3_adjoint(const cv::Mat& T);

}  // namespace rtslam
