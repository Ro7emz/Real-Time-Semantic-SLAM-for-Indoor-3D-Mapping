// Stage 8 unit / smoke tests. Synthetic poses only — never reads personal
// calibration or video files.

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>

#include <opencv2/core.hpp>

#include "rtslam/pipeline_config.hpp"
#include "rtslam/pose.hpp"
#include "rtslam/pose_graph.hpp"

namespace {

int g_failures = 0;

void expect(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    ++g_failures;
  } else {
    std::cout << "  ok  " << message << '\n';
  }
}

rtslam::CameraPose make_pose(double x, double z, double yaw_rad = 0.0) {
  rtslam::CameraPose pose = rtslam::CameraPose::identity();
  const double c = std::cos(yaw_rad);
  const double s = std::sin(yaw_rad);
  pose.R_world_camera = (cv::Mat_<double>(3, 3) << c, 0.0, s, 0.0, 1.0, 0.0, -s,
                         0.0, c);
  pose.t_world_camera = (cv::Mat_<double>(3, 1) << x, 0.0, z);
  return pose;
}

void test_bookkeeping_and_fixed_first() {
  std::cout << "\n[node/edge bookkeeping + fixed first]\n";
  rtslam::PoseGraph g;
  rtslam::PoseGraphNode n0;
  n0.id = 0;
  n0.frame_index = 0;
  n0.pose = make_pose(0, 0);
  n0.pose_raw = n0.pose;
  expect(g.add_node(n0), "add node 0");
  expect(g.nodes().front().fixed, "first node is fixed");

  rtslam::PoseGraphNode n1 = n0;
  n1.id = 1;
  n1.frame_index = 1;
  n1.pose = make_pose(1, 0);
  n1.pose_raw = n1.pose;
  expect(g.add_node(n1), "add node 1");
  expect(!g.nodes()[1].fixed, "second node not fixed by default");
  expect(!g.add_node(n0), "duplicate node id rejected");

  rtslam::PoseGraphEdge e;
  e.from_id = 0;
  e.to_id = 1;
  e.type = rtslam::PoseGraphEdgeType::Odometry;
  e.T_from_to = rtslam::invert_se3(rtslam::pose_to_se3(n0.pose)) *
                rtslam::pose_to_se3(n1.pose);
  expect(g.add_edge(e), "odometry edge accepted");
  expect(g.odometry_edge_count() == 1, "one odometry edge");
  expect(!g.add_edge(e), "duplicate odometry edge rejected");

  rtslam::PoseGraphEdge bad = e;
  bad.to_id = 99;
  expect(!g.add_edge(bad), "edge to missing node rejected");
  bad = e;
  bad.from_id = 1;
  bad.to_id = 1;
  expect(!g.add_edge(bad), "self-edge rejected");
}

void test_pose_convention() {
  std::cout << "\n[pose convention]\n";
  const rtslam::CameraPose a = make_pose(0, 0);
  const rtslam::CameraPose b = make_pose(2, 0);
  const cv::Mat T_a = rtslam::pose_to_se3(a);
  const cv::Mat T_b = rtslam::pose_to_se3(b);
  const cv::Mat T_ab = rtslam::invert_se3(T_a) * T_b;
  const cv::Mat T_b2 = T_a * T_ab;
  const rtslam::CameraPose b2 = rtslam::se3_to_pose(T_b2);
  expect(std::abs(b2.t_world_camera.at<double>(0) - 2.0) < 1e-9,
         "T_w_to = T_w_from * T_from_to recovers translation");
  const cv::Mat roundtrip =
      rtslam::se3_exp(rtslam::se3_log(T_ab));
  expect(cv::norm(rtslam::se3_log(rtslam::invert_se3(T_ab) * roundtrip)) < 1e-6,
         "se3 exp/log roundtrip");
}

void test_consistent_graph_unchanged() {
  std::cout << "\n[already-consistent graph]\n";
  rtslam::PoseGraph g;
  for (int i = 0; i < 4; ++i) {
    rtslam::PoseGraphNode n;
    n.id = i;
    n.frame_index = i;
    n.pose = make_pose(static_cast<double>(i), 0.0);
    n.pose_raw = n.pose;
    g.add_node(n);
  }
  for (int i = 0; i < 3; ++i) {
    rtslam::PoseGraphEdge e;
    e.from_id = i;
    e.to_id = i + 1;
    e.type = rtslam::PoseGraphEdgeType::Odometry;
    e.T_from_to = rtslam::invert_se3(rtslam::pose_to_se3(g.nodes()[static_cast<std::size_t>(i)].pose)) *
                  rtslam::pose_to_se3(g.nodes()[static_cast<std::size_t>(i + 1)].pose);
    g.add_edge(e);
  }
  const double before = g.total_error();
  rtslam::PoseGraphConfig cfg;
  cfg.max_iterations = 20;
  cfg.convergence_threshold = 1e-8;
  const auto stats = rtslam::PoseGraphOptimizer(cfg).optimize(g);
  expect(stats.final_error <= before + 1e-6, "error does not increase");
  expect(stats.final_error < 1e-4, "consistent graph stays near zero error");
  expect(std::abs(g.nodes()[0].pose.t_world_camera.at<double>(0)) < 1e-9,
         "fixed node remains at origin");
}

void test_synthetic_drift_loop_smoke() {
  std::cout << "\n[synthetic drift loop smoke]\n";
  // Square path that should close; last pose has accumulated drift.
  rtslam::PoseGraph g;
  const std::vector<rtslam::CameraPose> truth = {
      make_pose(0, 0, 0),
      make_pose(10, 0, 0),
      make_pose(10, 10, 1.57079632679),
      make_pose(0, 10, 3.14159265359),
      make_pose(0, 0, -1.57079632679),  // true closure near start
  };

  for (std::size_t i = 0; i < truth.size(); ++i) {
    rtslam::PoseGraphNode n;
    n.id = static_cast<std::int64_t>(i);
    n.frame_index = static_cast<std::int64_t>(i);
    n.pose_raw = truth[i];
    n.pose = truth[i];
    g.add_node(std::move(n));
  }
  // Inject drift on the last node (should be near origin).
  g.nodes().back().pose = make_pose(1.5, -1.2, -1.4);
  g.nodes().back().pose_raw = g.nodes().back().pose;

  for (std::size_t i = 1; i < g.nodes().size(); ++i) {
    rtslam::PoseGraphEdge e;
    e.from_id = static_cast<std::int64_t>(i - 1);
    e.to_id = static_cast<std::int64_t>(i);
    e.type = rtslam::PoseGraphEdgeType::Odometry;
    // Odometry measurements from drifted chain (relative of consecutive drifted).
    e.T_from_to =
        rtslam::invert_se3(rtslam::pose_to_se3(g.nodes()[i - 1].pose)) *
        rtslam::pose_to_se3(g.nodes()[i].pose);
    // For a fair drift test: keep odometry from the drifted trajectory as-is,
    // but add a strong loop measurement that the last pose should return to first.
    g.add_edge(std::move(e));
  }

  // Rebuild odometry from truth relatives, keep drifted absolute poses.
  g.edges().clear();
  // Manually clear edge ids by reconstructing graph edges only.
  rtslam::PoseGraph g2;
  for (const auto& n : g.nodes()) {
    rtslam::PoseGraphNode copy = n;
    g2.add_node(std::move(copy));
  }
  for (std::size_t i = 0; i < g2.nodes().size(); ++i) {
    g2.nodes()[i].fixed = (i == 0);
    g2.nodes()[i].pose = g.nodes()[i].pose;
    g2.nodes()[i].pose_raw = g.nodes()[i].pose_raw;
  }
  for (std::size_t i = 1; i < truth.size(); ++i) {
    rtslam::PoseGraphEdge e;
    e.from_id = static_cast<std::int64_t>(i - 1);
    e.to_id = static_cast<std::int64_t>(i);
    e.type = rtslam::PoseGraphEdgeType::Odometry;
    e.T_from_to = rtslam::invert_se3(rtslam::pose_to_se3(truth[i - 1])) *
                  rtslam::pose_to_se3(truth[i]);
    e.weight = 1.0;
    g2.add_edge(std::move(e));
  }
  // Loop: last → first should be identity-ish (true relative of truth[4]→truth[0]).
  {
    rtslam::PoseGraphEdge loop;
    loop.from_id = 4;
    loop.to_id = 0;
    loop.type = rtslam::PoseGraphEdgeType::Loop;
    loop.T_from_to = rtslam::invert_se3(rtslam::pose_to_se3(truth[4])) *
                     rtslam::pose_to_se3(truth[0]);
    loop.weight = 5.0;
    expect(g2.add_edge(loop), "loop edge accepted");
  }

  const double closure_before = g2.edge_error(g2.edges().back());
  const double err_before = g2.total_error();
  const double loop_before = g2.total_error(true);
  expect(closure_before > 0.5, "closure error exists before optimisation");

  rtslam::PoseGraphConfig cfg;
  cfg.max_iterations = 40;
  cfg.convergence_threshold = 1e-8;
  cfg.loop_edge_weight = 5.0;
  const auto stats = rtslam::PoseGraphOptimizer(cfg).optimize(g2);

  const double closure_after = g2.edge_error(g2.edges().back());
  std::cout << "  smoke: total_error " << err_before << " -> "
            << stats.final_error << "  loop_error " << loop_before << " -> "
            << stats.final_loop_closure_error << "  closure_residual "
            << closure_before << " -> " << closure_after << '\n';

  expect(stats.final_error < err_before, "total graph error decreases");
  expect(stats.final_loop_closure_error < loop_before,
         "loop error decreases");
  expect(closure_after < 0.5 * closure_before,
         "closure residual drops substantially");
  expect(g2.nodes().front().fixed, "anchor remains fixed");
  expect(std::abs(g2.nodes().front().pose.t_world_camera.at<double>(0)) < 1e-6 &&
             std::abs(g2.nodes().front().pose.t_world_camera.at<double>(2)) <
                 1e-6,
         "fixed node stays at origin");
}

void test_config_validation() {
  std::cout << "\n[pose_graph config validation]\n";
  rtslam::PoseGraphConfig cfg;
  cfg.validate();
  expect(true, "default pose_graph config validates");
  try {
    auto bad = cfg;
    bad.max_iterations = 0;
    bad.validate();
    std::cerr << "FAIL: expected throw on max_iterations\n";
    ++g_failures;
  } catch (const std::exception&) {
    std::cout << "  ok  throws on bad max_iterations\n";
  }
}

}  // namespace

int main() {
  std::cout << "Stage 8 tests (synthetic data only)\n";
  test_bookkeeping_and_fixed_first();
  test_pose_convention();
  test_consistent_graph_unchanged();
  test_synthetic_drift_loop_smoke();
  test_config_validation();

  if (g_failures == 0) {
    std::cout << "\nAll stage8 tests passed.\n";
    return EXIT_SUCCESS;
  }
  std::cerr << "\n" << g_failures << " stage8 test(s) failed.\n";
  return EXIT_FAILURE;
}
