#include "rtslam/pose_graph.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>

namespace rtslam {
namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

bool mat4_ok(const cv::Mat& T) {
  return !T.empty() && T.rows == 4 && T.cols == 4 && T.type() == CV_64F;
}

cv::Mat skew(const cv::Vec3d& w) {
  return (cv::Mat_<double>(3, 3) << 0.0, -w[2], w[1], w[2], 0.0, -w[0], -w[1],
          w[0], 0.0);
}

}  // namespace

cv::Mat pose_to_se3(const CameraPose& pose) {
  return make_se3(pose.R_world_camera, pose.t_world_camera);
}

CameraPose se3_to_pose(const cv::Mat& T) {
  CameraPose pose;
  pose.R_world_camera = T(cv::Rect(0, 0, 3, 3)).clone();
  pose.t_world_camera = T(cv::Rect(3, 0, 1, 3)).clone();
  return pose;
}

cv::Mat se3_log(const cv::Mat& T) {
  cv::Mat xi = cv::Mat::zeros(6, 1, CV_64F);
  if (!mat4_ok(T)) {
    return xi;
  }
  const cv::Mat R = T(cv::Rect(0, 0, 3, 3));
  const cv::Mat t = T(cv::Rect(3, 0, 1, 3));

  const double cos_theta =
      std::max(-1.0, std::min(1.0, (cv::trace(R)[0] - 1.0) * 0.5));
  const double theta = std::acos(cos_theta);

  cv::Vec3d w(0, 0, 0);
  if (theta < 1e-8) {
    w = cv::Vec3d(0.5 * (R.at<double>(2, 1) - R.at<double>(1, 2)),
                  0.5 * (R.at<double>(0, 2) - R.at<double>(2, 0)),
                  0.5 * (R.at<double>(1, 0) - R.at<double>(0, 1)));
  } else {
    const double s = 0.5 / std::sin(theta);
    w = cv::Vec3d(s * (R.at<double>(2, 1) - R.at<double>(1, 2)),
                  s * (R.at<double>(0, 2) - R.at<double>(2, 0)),
                  s * (R.at<double>(1, 0) - R.at<double>(0, 1)));
    w *= theta;
  }

  cv::Mat V_inv = cv::Mat::eye(3, 3, CV_64F);
  const double th = cv::norm(w);
  if (th > 1e-8) {
    const cv::Mat wx = skew(w);
    const double a = (1.0 - std::cos(th)) / (th * th);
    const double b = (th - std::sin(th)) / (th * th * th);
    // V = I + a[w] + b[w]^2 ; V_inv for left Jacobian inverse on SE3
    const cv::Mat A = wx / th;
    const double half = 0.5;
    double beta = 0.0;
    if (th < 1e-4) {
      beta = 1.0 / 12.0;
    } else {
      beta = (1.0 - (th * std::sin(th)) / (2.0 * (1.0 - std::cos(th)))) /
             (th * th);
    }
    V_inv = cv::Mat::eye(3, 3, CV_64F) - half * wx + beta * (wx * wx);
    (void)a;
    (void)b;
    (void)A;
  }

  const cv::Mat upsilon = V_inv * t;
  xi.at<double>(0) = w[0];
  xi.at<double>(1) = w[1];
  xi.at<double>(2) = w[2];
  xi.at<double>(3) = upsilon.at<double>(0);
  xi.at<double>(4) = upsilon.at<double>(1);
  xi.at<double>(5) = upsilon.at<double>(2);
  return xi;
}

cv::Mat se3_exp(const cv::Mat& xi) {
  cv::Vec3d w(xi.at<double>(0), xi.at<double>(1), xi.at<double>(2));
  cv::Vec3d u(xi.at<double>(3), xi.at<double>(4), xi.at<double>(5));
  const double th = cv::norm(w);

  cv::Mat R = cv::Mat::eye(3, 3, CV_64F);
  cv::Mat V = cv::Mat::eye(3, 3, CV_64F);
  if (th < 1e-8) {
    R = cv::Mat::eye(3, 3, CV_64F) + skew(w);
    V = cv::Mat::eye(3, 3, CV_64F) + 0.5 * skew(w);
  } else {
    const cv::Mat wx = skew(w);
    const double s = std::sin(th) / th;
    const double c = (1.0 - std::cos(th)) / (th * th);
    const double d = (th - std::sin(th)) / (th * th * th);
    R = cv::Mat::eye(3, 3, CV_64F) + s * wx + c * (wx * wx);
    V = cv::Mat::eye(3, 3, CV_64F) + c * wx + d * (wx * wx);
  }
  const cv::Mat t = V * (cv::Mat_<double>(3, 1) << u[0], u[1], u[2]);
  return make_se3(R, t);
}

cv::Mat se3_adjoint(const cv::Mat& T) {
  cv::Mat Ad = cv::Mat::zeros(6, 6, CV_64F);
  if (!mat4_ok(T)) {
    return Ad;
  }
  const cv::Mat R = T(cv::Rect(0, 0, 3, 3));
  const cv::Mat t = T(cv::Rect(3, 0, 1, 3));
  R.copyTo(Ad(cv::Rect(0, 0, 3, 3)));
  R.copyTo(Ad(cv::Rect(3, 3, 3, 3)));
  const cv::Mat txR = skew(cv::Vec3d(t.at<double>(0), t.at<double>(1),
                                     t.at<double>(2))) *
                      R;
  txR.copyTo(Ad(cv::Rect(0, 3, 3, 3)));
  return Ad;
}

std::size_t PoseGraph::odometry_edge_count() const noexcept {
  std::size_t n = 0;
  for (const auto& e : edges_) {
    if (e.type == PoseGraphEdgeType::Odometry) {
      ++n;
    }
  }
  return n;
}

std::size_t PoseGraph::loop_edge_count() const noexcept {
  std::size_t n = 0;
  for (const auto& e : edges_) {
    if (e.type == PoseGraphEdgeType::Loop) {
      ++n;
    }
  }
  return n;
}

PoseGraphNode* PoseGraph::find_node(std::int64_t id) {
  const auto it = id_to_index_.find(id);
  if (it == id_to_index_.end()) {
    return nullptr;
  }
  return &nodes_[it->second];
}

const PoseGraphNode* PoseGraph::find_node(std::int64_t id) const {
  const auto it = id_to_index_.find(id);
  if (it == id_to_index_.end()) {
    return nullptr;
  }
  return &nodes_[it->second];
}

bool PoseGraph::add_node(PoseGraphNode node) {
  if (node.id < 0 || id_to_index_.count(node.id) != 0) {
    return false;
  }
  if (!node.pose.valid()) {
    node.pose = CameraPose::identity();
  }
  if (!node.pose_raw.valid()) {
    node.pose_raw = node.pose;
  }
  if (nodes_.empty()) {
    node.fixed = true;
  }
  id_to_index_[node.id] = nodes_.size();
  nodes_.push_back(std::move(node));
  return true;
}

bool PoseGraph::add_edge(PoseGraphEdge edge) {
  if (edge.from_id < 0 || edge.to_id < 0 || edge.from_id == edge.to_id) {
    return false;
  }
  if (!find_node(edge.from_id) || !find_node(edge.to_id)) {
    return false;
  }
  if (!mat4_ok(edge.T_from_to)) {
    return false;
  }
  for (const auto& existing : edges_) {
    if (existing.from_id == edge.from_id && existing.to_id == edge.to_id &&
        existing.type == edge.type) {
      return false;
    }
  }
  if (!(edge.weight > 0.0) || !std::isfinite(edge.weight)) {
    edge.weight = 1.0;
  }
  edge.id = next_edge_id_++;
  edges_.push_back(std::move(edge));
  return true;
}

void PoseGraph::clear() {
  nodes_.clear();
  edges_.clear();
  id_to_index_.clear();
  next_edge_id_ = 0;
}

double PoseGraph::edge_error(const PoseGraphEdge& edge) const {
  const PoseGraphNode* from = find_node(edge.from_id);
  const PoseGraphNode* to = find_node(edge.to_id);
  if (!from || !to || !mat4_ok(edge.T_from_to)) {
    return 0.0;
  }
  const cv::Mat T_from = pose_to_se3(from->pose);
  const cv::Mat T_to = pose_to_se3(to->pose);
  const cv::Mat T_pred = invert_se3(T_from) * T_to;
  const cv::Mat Terr = invert_se3(edge.T_from_to) * T_pred;
  return cv::norm(se3_log(Terr));
}

double PoseGraph::total_error(bool loops_only) const {
  double sum = 0.0;
  for (const auto& e : edges_) {
    if (loops_only && e.type != PoseGraphEdgeType::Loop) {
      continue;
    }
    const double r = edge_error(e);
    sum += e.weight * e.weight * r * r;
  }
  return sum;
}

PoseGraphOptimizer::PoseGraphOptimizer(PoseGraphConfig config)
    : config_(std::move(config)) {
  config_.validate();
}

PoseGraphOptimizeStats PoseGraphOptimizer::optimize(PoseGraph& graph) const {
  PoseGraphOptimizeStats stats;
  stats.nodes = graph.node_count();
  stats.odometry_edges = graph.odometry_edge_count();
  stats.loop_edges = graph.loop_edge_count();
  for (const auto& n : graph.nodes()) {
    if (n.fixed) {
      ++stats.fixed_nodes;
    }
  }

  if (graph.node_count() < 2 || graph.edge_count() == 0) {
    stats.note = "graph too small to optimise";
    return stats;
  }

  const auto t0 = Clock::now();
  stats.initial_error = graph.total_error(false);
  stats.initial_loop_closure_error = graph.total_error(true);

  // Free-node variable layout: 6-DoF per non-fixed node.
  std::vector<std::size_t> free_indices;
  free_indices.reserve(graph.nodes().size());
  for (std::size_t i = 0; i < graph.nodes().size(); ++i) {
    if (!graph.nodes()[i].fixed) {
      free_indices.push_back(i);
    }
  }
  const int n_vars = static_cast<int>(free_indices.size()) * 6;
  if (n_vars == 0) {
    stats.note = "no free nodes";
    stats.final_error = stats.initial_error;
    stats.final_loop_closure_error = stats.initial_loop_closure_error;
    stats.optimize_ms = elapsed_ms(t0, Clock::now());
    return stats;
  }

  std::unordered_map<std::int64_t, int> node_to_block;
  for (std::size_t b = 0; b < free_indices.size(); ++b) {
    node_to_block[graph.nodes()[free_indices[b]].id] = static_cast<int>(b);
  }

  const double eps = 1e-6;
  double prev_error = stats.initial_error;

  for (int iter = 0; iter < config_.max_iterations; ++iter) {
    const int n_res = static_cast<int>(graph.edges().size()) * 6;
    cv::Mat J = cv::Mat::zeros(n_res, n_vars, CV_64F);
    cv::Mat r = cv::Mat::zeros(n_res, 1, CV_64F);

    for (std::size_t ei = 0; ei < graph.edges().size(); ++ei) {
      const PoseGraphEdge& edge = graph.edges()[ei];
      PoseGraphNode* from = graph.find_node(edge.from_id);
      PoseGraphNode* to = graph.find_node(edge.to_id);
      if (!from || !to) {
        continue;
      }

      const cv::Mat T_from = pose_to_se3(from->pose);
      const cv::Mat T_to = pose_to_se3(to->pose);
      const cv::Mat T_pred = invert_se3(T_from) * T_to;
      const cv::Mat Terr = invert_se3(edge.T_from_to) * T_pred;
      cv::Mat residual = se3_log(Terr) * edge.weight;
      residual.copyTo(r(cv::Rect(0, static_cast<int>(ei) * 6, 1, 6)));

      auto accumulate_jac = [&](PoseGraphNode* node, bool is_from) {
        const auto it = node_to_block.find(node->id);
        if (it == node_to_block.end()) {
          return;
        }
        const int block = it->second;
        const CameraPose saved = node->pose;
        for (int k = 0; k < 6; ++k) {
          cv::Mat xi = cv::Mat::zeros(6, 1, CV_64F);
          xi.at<double>(k) = eps;
          const cv::Mat Tpert = se3_exp(xi) * pose_to_se3(saved);
          node->pose = se3_to_pose(Tpert);

          const PoseGraphNode* f = graph.find_node(edge.from_id);
          const PoseGraphNode* t = graph.find_node(edge.to_id);
          const cv::Mat Tf = pose_to_se3(f->pose);
          const cv::Mat Tt = pose_to_se3(t->pose);
          const cv::Mat Tp = invert_se3(Tf) * Tt;
          const cv::Mat Te = invert_se3(edge.T_from_to) * Tp;
          cv::Mat rp = se3_log(Te) * edge.weight;
          cv::Mat col = (rp - residual) / eps;
          col.copyTo(J(cv::Rect(block * 6 + k, static_cast<int>(ei) * 6, 1, 6)));
          (void)is_from;
        }
        node->pose = saved;
      };

      accumulate_jac(from, true);
      accumulate_jac(to, false);
    }

    cv::Mat H = J.t() * J;
    cv::Mat b = -J.t() * r;
    // Damping for stability.
    for (int i = 0; i < H.rows; ++i) {
      H.at<double>(i, i) += 1e-6;
    }

    cv::Mat dx;
    if (!cv::solve(H, b, dx, cv::DECOMP_SVD) || dx.empty()) {
      stats.note = "linear solve failed";
      break;
    }

    for (std::size_t b_idx = 0; b_idx < free_indices.size(); ++b_idx) {
      PoseGraphNode& node = graph.nodes()[free_indices[b_idx]];
      cv::Mat xi = dx(cv::Rect(0, static_cast<int>(b_idx) * 6, 1, 6)).clone();
      node.pose = se3_to_pose(se3_exp(xi) * pose_to_se3(node.pose));
    }

    ++stats.iterations;
    const double err = graph.total_error(false);
    const double rel =
        (prev_error > 1e-18)
            ? std::abs(prev_error - err) / prev_error
            : std::abs(prev_error - err);
    prev_error = err;
    if (rel < config_.convergence_threshold) {
      stats.converged = true;
      break;
    }
  }

  stats.final_error = graph.total_error(false);
  stats.final_loop_closure_error = graph.total_error(true);
  for (const auto& n : graph.nodes()) {
    const cv::Mat d =
        invert_se3(pose_to_se3(n.pose_raw)) * pose_to_se3(n.pose);
    if (cv::norm(se3_log(d)) > 1e-6) {
      ++stats.corrected_poses;
    }
  }
  stats.optimize_ms = elapsed_ms(t0, Clock::now());
  if (stats.note.empty()) {
    stats.note = stats.converged ? "converged" : "iteration limit";
  }
  return stats;
}

PoseGraph build_pose_graph_from_loop_data(
    const LoopKeyframeDatabase& database,
    const LoopConstraintStore& constraints, double loop_edge_weight) {
  PoseGraph graph;
  for (const LoopKeyframe& kf : database.keyframes()) {
    PoseGraphNode node;
    node.id = kf.id;
    node.frame_index = kf.frame_index;
    node.pose_raw = kf.pose;
    node.pose = kf.pose;
    graph.add_node(std::move(node));
  }

  const auto& kfs = database.keyframes();
  for (std::size_t i = 1; i < kfs.size(); ++i) {
    const LoopKeyframe& prev = kfs[i - 1];
    const LoopKeyframe& curr = kfs[i];
    if (!prev.pose.valid() || !curr.pose.valid()) {
      continue;
    }
    PoseGraphEdge edge;
    edge.from_id = prev.id;
    edge.to_id = curr.id;
    edge.type = PoseGraphEdgeType::Odometry;
    edge.T_from_to =
        invert_se3(pose_to_se3(prev.pose)) * pose_to_se3(curr.pose);
    edge.weight = 1.0;
    graph.add_edge(std::move(edge));
  }

  const double loop_w =
      (loop_edge_weight > 0.0 && std::isfinite(loop_edge_weight))
          ? loop_edge_weight
          : 1.0;

  for (const LoopConstraint& lc : constraints.constraints()) {
    if (lc.R_query_match.empty() || lc.t_query_match.empty()) {
      continue;  // fundamental-only: no SE(3) measurement
    }
    const PoseGraphNode* match = graph.find_node(lc.match_keyframe_id);
    const PoseGraphNode* query = graph.find_node(lc.query_keyframe_id);
    if (!match || !query) {
      continue;
    }

    // Stage 7: X_query = R * X_match + t  ⇒  T_query_match
    // Edge convention: T_w_query ≈ T_w_match * T_match_query
    // ⇒ T_match_query = T_query_match^{-1}
    cv::Mat t = lc.t_query_match.clone();
    const double n = cv::norm(t);
    if (n > 1e-12) {
      t /= n;
    }
    cv::Mat T_query_match = make_se3(lc.R_query_match, t);
    cv::Mat T_match_query = invert_se3(T_query_match);

    // Scale loop translation to current VO relative magnitude.
    const cv::Mat T_vo =
        invert_se3(pose_to_se3(match->pose_raw)) * pose_to_se3(query->pose_raw);
    const double vo_scale = cv::norm(T_vo(cv::Rect(3, 0, 1, 3)));
    cv::Mat t_mq = T_match_query(cv::Rect(3, 0, 1, 3)).clone();
    const double tn = cv::norm(t_mq);
    if (tn > 1e-12 && vo_scale > 1e-12) {
      t_mq *= (vo_scale / tn);
      t_mq.copyTo(T_match_query(cv::Rect(3, 0, 1, 3)));
    }

    PoseGraphEdge edge;
    edge.from_id = lc.match_keyframe_id;
    edge.to_id = lc.query_keyframe_id;
    edge.type = PoseGraphEdgeType::Loop;
    edge.T_from_to = T_match_query;
    edge.weight = loop_w;
    graph.add_edge(std::move(edge));
  }

  return graph;
}

void write_pose_graph_trajectory_csv(const std::filesystem::path& path,
                                     const PoseGraph& graph, bool use_raw) {
  std::filesystem::create_directories(path.parent_path());
  std::ofstream out(path);
  if (!out) {
    throw PoseGraphError("Failed to write pose-graph trajectory: " +
                         path.string());
  }
  out << "# unit-step / direction-only diagnostic coordinates (NOT metres)\n";
  out << "frame_index,keyframe_id,x,y,z,qw,qx,qy,qz,fixed,raw\n";
  for (const auto& n : graph.nodes()) {
    const CameraPose& p = use_raw ? n.pose_raw : n.pose;
    double qw = 1, qx = 0, qy = 0, qz = 0;
    if (p.valid()) {
      rotation_to_quaternion(p.R_world_camera, qw, qx, qy, qz);
    }
    out << n.frame_index << ',' << n.id << ','
        << (p.valid() ? p.t_world_camera.at<double>(0) : 0.0) << ','
        << (p.valid() ? p.t_world_camera.at<double>(1) : 0.0) << ','
        << (p.valid() ? p.t_world_camera.at<double>(2) : 0.0) << ',' << qw
        << ',' << qx << ',' << qy << ',' << qz << ',' << (n.fixed ? 1 : 0)
        << ',' << (use_raw ? 1 : 0) << '\n';
  }
}

std::size_t apply_corrected_poses_to_loop_database(PoseGraph& graph,
                                                   LoopKeyframeDatabase& db) {
  std::size_t updated = 0;
  for (LoopKeyframe& kf : db.keyframes()) {
    PoseGraphNode* node = graph.find_node(kf.id);
    if (!node) {
      continue;
    }
    kf.pose = node->pose;
    ++updated;
  }
  return updated;
}

std::size_t apply_pose_corrections_to_map(const PoseGraph& graph,
                                          const LoopKeyframeDatabase& db,
                                          SparseMap& map) {
  // frame_index → (T_corrected * T_raw^{-1}) that maps old world → new world.
  std::unordered_map<std::int64_t, cv::Mat> frame_delta;
  for (const LoopKeyframe& kf : db.keyframes()) {
    const PoseGraphNode* node = graph.find_node(kf.id);
    if (!node || !node->pose.valid() || !node->pose_raw.valid()) {
      continue;
    }
    const cv::Mat T_new = pose_to_se3(node->pose);
    const cv::Mat T_old = pose_to_se3(node->pose_raw);
    frame_delta[kf.frame_index] = T_new * invert_se3(T_old);
  }

  std::size_t changed = 0;
  for (MapPoint& pt : map.points()) {
    if (!pt.valid || pt.first_frame < 0) {
      continue;
    }
    auto it = frame_delta.find(pt.first_frame);
    if (it == frame_delta.end()) {
      // Nearest keyframe by frame index.
      std::int64_t best_frame = -1;
      std::int64_t best_dist = std::numeric_limits<std::int64_t>::max();
      for (const auto& kv : frame_delta) {
        const std::int64_t d = std::abs(kv.first - pt.first_frame);
        if (d < best_dist) {
          best_dist = d;
          best_frame = kv.first;
        }
      }
      if (best_frame < 0) {
        continue;
      }
      it = frame_delta.find(best_frame);
    }
    if (it == frame_delta.end()) {
      continue;
    }
    cv::Mat X =
        (cv::Mat_<double>(4, 1) << pt.position.x, pt.position.y, pt.position.z,
         1.0);
    cv::Mat Y = it->second * X;
    pt.position.x = Y.at<double>(0);
    pt.position.y = Y.at<double>(1);
    pt.position.z = Y.at<double>(2);
    ++changed;
  }
  return changed;
}

}  // namespace rtslam
