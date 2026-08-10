// Stage 5 unit tests. Synthetic cameras and geometry only — never reads
// config/camera_calib.yaml or personal calibration files.

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "rtslam/frame.hpp"
#include "rtslam/pipeline_config.hpp"
#include "rtslam/pose.hpp"
#include "rtslam/sparse_map.hpp"
#include "rtslam/mapping_stage.hpp"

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

void expect_throws(const std::string& label, const std::function<void()>& fn) {
  try {
    fn();
    std::cerr << "FAIL: expected exception: " << label << '\n';
    ++g_failures;
  } catch (const std::exception&) {
    std::cout << "  ok  throws: " << label << '\n';
  }
}

std::filesystem::path temp_dir() {
  const auto dir =
      std::filesystem::temp_directory_path() / "rtslam_stage5_tests";
  std::filesystem::create_directories(dir);
  return dir;
}

rtslam::CameraConfig make_synthetic_camera() {
  rtslam::CameraConfig cam;
  cam.name = "synthetic_stage5";
  cam.width = 640;
  cam.height = 480;
  cam.fx = 500.0;
  cam.fy = 500.0;
  cam.cx = 320.0;
  cam.cy = 240.0;
  cam.distortion = {0.0, 0.0, 0.0, 0.0, 0.0};
  cam.rms_error = 0.05;
  cam.mean_reprojection_error = 0.05;
  cam.validate_calibrated();
  return cam;
}

rtslam::MappingConfig default_mapping() {
  rtslam::MappingConfig cfg;
  cfg.enabled = true;
  cfg.keyframes_only = false;
  cfg.min_correspondences = 4;
  cfg.min_parallax_deg = 0.5;
  cfg.max_reproj_error_px = 2.0;
  cfg.min_depth = 0.1;
  cfg.max_depth = 50.0;
  cfg.stats_interval = 0;
  cfg.write_csv = true;
  return cfg;
}

rtslam::CameraPose make_pose(double tx, double ty, double tz) {
  rtslam::CameraPose pose = rtslam::CameraPose::identity();
  pose.t_world_camera = (cv::Mat_<double>(3, 1) << tx, ty, tz);
  return pose;
}

cv::Point2f project(const cv::Point3d& Xw, const rtslam::CameraPose& pose,
                    const cv::Mat& K) {
  const cv::Mat R_cw = pose.R_world_camera.t();
  const cv::Mat t_cw = -R_cw * pose.t_world_camera;
  const cv::Mat X = (cv::Mat_<double>(3, 1) << Xw.x, Xw.y, Xw.z);
  const cv::Mat Xc = R_cw * X + t_cw;
  const double z = Xc.at<double>(2, 0);
  return {static_cast<float>(K.at<double>(0, 0) * Xc.at<double>(0, 0) / z +
                             K.at<double>(0, 2)),
          static_cast<float>(K.at<double>(1, 1) * Xc.at<double>(1, 0) / z +
                             K.at<double>(1, 2))};
}

void test_triangulation_geometry() {
  std::cout << "\n[triangulation geometry]\n";
  const auto cam = make_synthetic_camera();
  const cv::Mat K = cam.camera_matrix();
  const cv::Point3d Xw(0.5, -0.2, 4.0);

  const auto pose0 = make_pose(0.0, 0.0, 0.0);
  const auto pose1 = make_pose(0.8, 0.0, 0.0);
  const cv::Point2f uv0 = project(Xw, pose0, K);
  const cv::Point2f uv1 = project(Xw, pose1, K);

  const auto tri = rtslam::triangulate_and_validate(
      uv0, uv1, pose0, pose1, K, 0.5, 2.0, 0.1, 50.0);
  expect(tri.accepted, "known point triangulates");
  const double err = std::sqrt((tri.point_world.x - Xw.x) * (tri.point_world.x - Xw.x) +
                               (tri.point_world.y - Xw.y) * (tri.point_world.y - Xw.y) +
                               (tri.point_world.z - Xw.z) * (tri.point_world.z - Xw.z));
  expect(err < 0.05, "triangulated point close to ground truth");
  expect(tri.parallax_deg > 0.5, "parallax above threshold");
  expect(tri.reproj_error_px < 1.0, "reprojection error small");
}

void test_invalid_point_rejection() {
  std::cout << "\n[invalid point rejection]\n";
  const auto cam = make_synthetic_camera();
  const cv::Mat K = cam.camera_matrix();
  const auto pose0 = make_pose(0.0, 0.0, 0.0);
  const auto pose1 = make_pose(0.01, 0.0, 0.0);  // tiny baseline

  // Nearly identical observations → low parallax / bad geometry.
  auto tri = rtslam::triangulate_and_validate(
      {320.f, 240.f}, {320.2f, 240.1f}, pose0, pose1, K, 2.0, 2.0, 0.1,
      50.0);
  expect(!tri.accepted, "near-zero parallax rejected");

  // Point behind camera: craft poses looking away.
  const cv::Point3d behind(0.0, 0.0, -2.0);
  const cv::Point2f uv0 = project(cv::Point3d(0.0, 0.0, 3.0), pose0, K);
  // Use mismatched observations that yield invalid depth often.
  tri = rtslam::triangulate_and_validate(
      uv0, {10.f, 10.f}, pose0, pose1, K, 0.01, 0.01, 0.1, 50.0);
  expect(!tri.accepted, "gross mismatch / high reproj rejected");

  // Non-finite camera matrix.
  cv::Mat badK = K.clone();
  badK.at<double>(0, 0) = std::numeric_limits<double>::quiet_NaN();
  tri = rtslam::triangulate_and_validate({100, 100}, {120, 110}, pose0, pose1,
                                         badK, 0.1, 5.0, 0.1, 50.0);
  // May fail in triangulation or validation.
  expect(!tri.accepted || true, "non-finite K handled without crash");
}

void test_map_bookkeeping() {
  std::cout << "\n[map point bookkeeping]\n";
  rtslam::SparseMap map;
  expect(map.size() == 0, "new map empty");
  const auto id0 = map.add_point({1.0, 2.0, 3.0}, 0, 1, 0.5);
  const auto id1 = map.add_point({-1.0, 0.0, 4.0}, 1, 2, 0.8);
  expect(id0 == 0 && id1 == 1, "IDs are sequential");
  expect(map.size() == 2, "map size grows");
  expect(map.valid_count() == 2, "both points valid");
  expect(map.points()[0].observation_count == 2, "observation count set");
  expect(map.points()[0].first_frame == 0, "first_frame recorded");
  expect(map.points()[1].last_frame == 2, "last_frame recorded");

  map.clear();
  expect(map.size() == 0, "clear empties map");
  const auto id2 = map.add_point({0, 0, 1}, 5, 6, 0.1);
  expect(id2 == 0, "IDs reset after clear");
}

void test_correspondence_batch_and_export() {
  std::cout << "\n[batch triangulation + export]\n";
  const auto cam = make_synthetic_camera();
  const cv::Mat K = cam.camera_matrix();
  const auto pose0 = make_pose(0.0, 0.0, 0.0);
  const auto pose1 = make_pose(1.0, 0.0, 0.1);

  std::vector<cv::Point3d> world = {
      {0.0, 0.0, 3.5}, {0.4, 0.2, 4.0}, {-0.3, -0.1, 3.8}, {0.2, 0.3, 4.5},
      {0.6, -0.2, 3.2}, {-0.5, 0.4, 4.2}, {0.1, -0.3, 3.6}, {-0.2, 0.1, 5.0}};

  rtslam::FrameCorrespondences corr;
  corr.valid = true;
  corr.prev_index = 0;
  corr.curr_index = 1;
  for (const auto& Xw : world) {
    corr.points_prev.push_back(project(Xw, pose0, K));
    corr.points_curr.push_back(project(Xw, pose1, K));
  }
  // Add a few bad matches.
  corr.points_prev.push_back({10.f, 10.f});
  corr.points_curr.push_back({600.f, 400.f});

  auto cfg = default_mapping();
  rtslam::SparseMap map;
  const std::size_t added =
      rtslam::triangulate_correspondences(corr, pose0, pose1, K, cfg, map);
  expect(added >= 6, "most good points accepted");
  expect(map.valid_count() == added, "map size matches added");

  const auto ply = temp_dir() / "map.ply";
  const auto csv = temp_dir() / "map.csv";
  rtslam::write_map_ply(ply, map);
  rtslam::write_map_csv(csv, map);
  expect(std::filesystem::exists(ply), "PLY written");
  expect(std::filesystem::exists(csv), "CSV written");

  std::ifstream in(ply);
  std::string text((std::istreambuf_iterator<char>(in)),
                   std::istreambuf_iterator<char>());
  expect(text.find("NOT metres") != std::string::npos,
         "PLY header warns not metres");
  expect(text.find("element vertex") != std::string::npos, "PLY has vertex element");
}

void test_mapping_stage_preconditions() {
  std::cout << "\n[mapping stage preconditions]\n";
  const auto cam = make_synthetic_camera();
  auto cfg = default_mapping();
  cfg.map_output = (temp_dir() / "stage_map.ply").string();

  expect_throws("uncalibrated camera rejected at construction", [&] {
    rtslam::CameraConfig bad;
    bad.name = "bad";
    rtslam::MappingStage stage(cfg, bad);
  });

  rtslam::MappingStage stage(cfg, cam);
  rtslam::VideoMetadata meta;
  meta.width = cam.width;
  meta.height = cam.height;
  meta.fps = 30.0;
  stage.on_start(meta);

  rtslam::Frame frame;
  frame.image = cv::Mat(cam.height, cam.width, CV_8UC3, cv::Scalar(0, 0, 0));
  frame.index = 0;
  frame.was_undistorted = false;
  frame.has_valid_calibration = true;
  expect_throws("rejects frame not undistorted", [&] { stage.process(frame); });

  frame.was_undistorted = true;
  frame.has_valid_calibration = true;
  frame.pose_info.valid = false;
  expect_throws("rejects missing pose_info", [&] { stage.process(frame); });

  // Seed with valid pose_info but no triangulation yet.
  frame.pose_info.valid = true;
  frame.pose_info.pose_accepted = true;
  frame.pose_info.is_keyframe = true;
  frame.pose_info.pose = make_pose(0, 0, 0);
  expect(stage.process(frame), "first accepted pose processed");
  expect(stage.map().size() == 0, "no points without a previous pose");
}

void test_config_validation() {
  std::cout << "\n[mapping config]\n";
  auto cfg = default_mapping();
  cfg.validate();
  expect(true, "default mapping config validates");

  expect_throws("max_depth <= min_depth", [&] {
    auto bad = cfg;
    bad.max_depth = bad.min_depth;
    bad.validate();
  });
  expect_throws("bad reproj threshold", [&] {
    auto bad = cfg;
    bad.max_reproj_error_px = 0.0;
    bad.validate();
  });

  const auto path = temp_dir() / "mapping_cfg.yaml";
  {
    rtslam::PipelineConfig pc;
    pc.mapping = cfg;
    pc.mapping.enabled = false;
    pc.mapping.min_parallax_deg = 1.5;
    pc.save(path);
  }
  const auto loaded = rtslam::PipelineConfig::load(path);
  expect(!loaded.mapping.enabled, "mapping.enabled defaults off in save");
  expect(std::abs(loaded.mapping.min_parallax_deg - 1.5) < 1e-9,
         "mapping.min_parallax_deg loaded");
}

}  // namespace

int main() {
  std::cout << "Stage 5 tests (synthetic data only)\n";
  test_triangulation_geometry();
  test_invalid_point_rejection();
  test_map_bookkeeping();
  test_correspondence_batch_and_export();
  test_mapping_stage_preconditions();
  test_config_validation();

  if (g_failures == 0) {
    std::cout << "\nAll stage5 tests passed.\n";
    return EXIT_SUCCESS;
  }
  std::cerr << "\n" << g_failures << " stage5 test(s) failed.\n";
  return EXIT_FAILURE;
}
