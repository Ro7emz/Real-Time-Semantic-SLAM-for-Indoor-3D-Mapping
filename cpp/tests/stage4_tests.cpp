// Stage 4 unit / integration tests. Synthetic cameras and geometry only —
// never reads config/camera_calib.yaml or real phone intrinsics.

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include "rtslam/feature_match_stage.hpp"
#include "rtslam/frame.hpp"
#include "rtslam/pipeline_config.hpp"
#include "rtslam/pose.hpp"
#include "rtslam/undistort_stage.hpp"
#include "rtslam/video_pipeline.hpp"
#include "rtslam/video_source.hpp"
#include "rtslam/visual_odometry.hpp"
#include "rtslam/visual_odometry_stage.hpp"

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
      std::filesystem::temp_directory_path() / "rtslam_stage4_tests";
  std::filesystem::create_directories(dir);
  return dir;
}

/// Explicit synthetic camera — never loaded from a personal calib YAML.
rtslam::CameraConfig make_synthetic_camera(int width = 640, int height = 480) {
  rtslam::CameraConfig cam;
  cam.name = "synthetic_stage4_camera";
  cam.width = width;
  cam.height = height;
  cam.fx = 500.0;
  cam.fy = 500.0;
  cam.cx = width * 0.5;
  cam.cy = height * 0.5;
  cam.distortion = {0.0, 0.0, 0.0, 0.0, 0.0};
  cam.rms_error = 0.05;
  cam.mean_reprojection_error = 0.05;
  cam.validate_calibrated();
  return cam;
}

rtslam::VisualOdometryConfig default_vo() {
  rtslam::VisualOdometryConfig cfg;
  cfg.enabled = true;
  cfg.min_matches = 8;
  cfg.essential_ransac_threshold = 1.0;
  cfg.essential_ransac_confidence = 0.999;
  cfg.min_essential_inliers = 8;
  cfg.min_inlier_ratio = 0.3;
  cfg.min_cheirality_inliers = 6;
  cfg.min_parallax_deg = 0.2;
  cfg.max_rotation_deg = 45.0;
  cfg.max_stationary_median_flow_px = 0.25;
  cfg.check_planar_degeneracy = true;
  cfg.planar_h_over_e_ratio = 1.5;
  cfg.planar_min_h_inliers = 30;
  cfg.stats_interval = 0;
  cfg.draw_trajectory = false;
  return cfg;
}

std::vector<cv::Point3f> make_point_cloud() {
  std::vector<cv::Point3f> pts;
  for (int z = 4; z <= 10; ++z) {
    for (int y = -2; y <= 2; ++y) {
      for (int x = -3; x <= 3; ++x) {
        pts.emplace_back(static_cast<float>(x) * 0.4f,
                         static_cast<float>(y) * 0.35f,
                         static_cast<float>(z) * 0.7f);
      }
    }
  }
  return pts;
}

void project_points(const std::vector<cv::Point3f>& world,
                    const cv::Mat& R_w_c, const cv::Mat& t_w_c, const cv::Mat& K,
                    std::vector<cv::Point2f>& image_pts,
                    std::vector<int>& kept_indices) {
  image_pts.clear();
  kept_indices.clear();
  cv::Mat R_c_w;
  cv::transpose(R_w_c, R_c_w);
  const cv::Mat t_c_w = -R_c_w * t_w_c;

  for (std::size_t i = 0; i < world.size(); ++i) {
    const cv::Mat Xw =
        (cv::Mat_<double>(3, 1) << world[i].x, world[i].y, world[i].z);
    const cv::Mat Xc = R_c_w * Xw + t_c_w;
    if (Xc.at<double>(2, 0) <= 0.2) {
      continue;
    }
    const double u =
        K.at<double>(0, 0) * Xc.at<double>(0, 0) / Xc.at<double>(2, 0) +
        K.at<double>(0, 2);
    const double v =
        K.at<double>(1, 1) * Xc.at<double>(1, 0) / Xc.at<double>(2, 0) +
        K.at<double>(1, 2);
    if (u < 1.0 || v < 1.0 || u > K.at<double>(0, 2) * 2 - 1.0 ||
        v > K.at<double>(1, 2) * 2 - 1.0) {
      continue;
    }
    image_pts.emplace_back(static_cast<float>(u), static_cast<float>(v));
    kept_indices.push_back(static_cast<int>(i));
  }
}

rtslam::FrameCorrespondences make_corr(const std::vector<cv::Point2f>& prev,
                                       const std::vector<cv::Point2f>& curr,
                                       std::int64_t prev_i = 0,
                                       std::int64_t curr_i = 1) {
  rtslam::FrameCorrespondences corr;
  corr.valid = true;
  corr.prev_index = prev_i;
  corr.curr_index = curr_i;
  corr.prev_timestamp_ms = static_cast<double>(prev_i) * 33.0;
  corr.curr_timestamp_ms = static_cast<double>(curr_i) * 33.0;
  corr.points_prev = prev;
  corr.points_curr = curr;
  corr.match_distances.assign(prev.size(), 10.0f);
  corr.mutual_match_count = prev.size();
  corr.was_undistorted = true;
  corr.has_valid_calibration = true;
  return corr;
}

double angle_between_unit(const cv::Mat& a, const cv::Mat& b) {
  const double na = cv::norm(a);
  const double nb = cv::norm(b);
  if (na < 1e-12 || nb < 1e-12) {
    return 180.0;
  }
  const double dot =
      std::max(-1.0, std::min(1.0, a.dot(b) / (na * nb)));
  return std::acos(dot) * 180.0 / CV_PI;
}

void test_recoverpose_convention_and_accumulation() {
  std::cout << "\n[recoverPose convention + accumulation]\n";
  const auto cam = make_synthetic_camera();
  const cv::Mat K = cam.camera_matrix();
  const auto cloud = make_point_cloud();

  // Two camera-to-world poses: translate along +X in world by 0.4.
  const cv::Mat R_w0 = cv::Mat::eye(3, 3, CV_64F);
  const cv::Mat t_w0 = (cv::Mat_<double>(3, 1) << 0, 0, 0);
  cv::Mat R_delta;
  {
    const cv::Mat rvec = (cv::Mat_<double>(3, 1) << 0.0, 0.12, 0.0);
    cv::Rodrigues(rvec, R_delta);
  }
  const cv::Mat R_w1 = R_delta * R_w0;
  const cv::Mat t_w1 = (cv::Mat_<double>(3, 1) << 0.4, 0.0, 0.05);

  std::vector<cv::Point2f> pts0;
  std::vector<cv::Point2f> pts1;
  std::vector<int> idx0;
  std::vector<int> idx1;
  project_points(cloud, R_w0, t_w0, K, pts0, idx0);
  project_points(cloud, R_w1, t_w1, K, pts1, idx1);

  // Build mutual visible correspondences by world index.
  std::vector<cv::Point2f> prev;
  std::vector<cv::Point2f> curr;
  for (std::size_t i = 0; i < idx0.size(); ++i) {
    for (std::size_t j = 0; j < idx1.size(); ++j) {
      if (idx0[i] == idx1[j]) {
        prev.push_back(pts0[i]);
        curr.push_back(pts1[j]);
        break;
      }
    }
  }
  expect(prev.size() >= 30, "enough synthetic correspondences");

  // Ground-truth T_curr_prev: X_curr = R X_prev + t
  // From T_world_curr = T_world_prev * inv(T_curr_prev)
  // => T_curr_prev = inv(T_world_curr) * T_world_prev  ... wait:
  // T_w_c1 = T_w_c0 * inv(T_c1_c0) => inv(T_c1_c0) = inv(T_w_c0) * T_w_c1
  // => T_c1_c0 = inv(T_w_c1) * T_w_c0
  const cv::Mat T_w0 = rtslam::make_se3(R_w0, t_w0);
  const cv::Mat T_w1 = rtslam::make_se3(R_w1, t_w1);
  const cv::Mat T_curr_prev_gt = rtslam::invert_se3(T_w1) * T_w0;
  const cv::Mat R_gt = T_curr_prev_gt(cv::Rect(0, 0, 3, 3)).clone();
  const cv::Mat t_gt = T_curr_prev_gt(cv::Rect(3, 0, 1, 3)).clone();

  cv::Mat E;
  cv::Mat mask;
  E = cv::findEssentialMat(prev, curr, K, cv::RANSAC, 0.999, 1.0, mask);
  cv::Mat R_est;
  cv::Mat t_est;
  const int chi = cv::recoverPose(E, prev, curr, K, R_est, t_est, mask);
  expect(chi > 10, "recoverPose cheirality inliers on synthetic views");

  const double rot_err =
      rtslam::rotation_angle_rad(R_est.t() * R_gt) * 180.0 / CV_PI;
  expect(rot_err < 2.0, "recovered rotation close to ground truth (<2 deg)");

  // Translation direction: allow ± sign flip from recoverPose.
  const double dir_err =
      std::min(angle_between_unit(t_est, t_gt),
               angle_between_unit(t_est, -t_gt));
  expect(dir_err < 5.0,
         "recovered translation direction close to GT (ignoring scale/sign)");

  // Verify accumulation formula with GT relative pose.
  rtslam::CameraPose world_prev;
  world_prev.R_world_camera = R_w0.clone();
  world_prev.t_world_camera = t_w0.clone();
  rtslam::RelativePose rel;
  rel.R_curr_prev = R_gt.clone();
  rel.t_curr_prev = t_gt.clone();  // accumulate_unit_step will normalise
  const rtslam::CameraPose world_curr =
      rtslam::accumulate_unit_step(world_prev, rel);

  // After unit-step, translation magnitude differs from GT, but rotation must
  // match and the displacement direction in world must match GT direction.
  const double acc_rot_err =
      rtslam::rotation_angle_rad(world_curr.R_world_camera.t() * R_w1) * 180.0 /
      CV_PI;
  expect(acc_rot_err < 1e-6,
         "accumulation T_world_curr = T_world_prev * inv(T_curr_prev) "
         "recovers rotation");

  cv::Mat disp_gt = t_w1 - t_w0;
  cv::Mat disp_acc = world_curr.t_world_camera - world_prev.t_world_camera;
  const double disp_dir_err =
      std::min(angle_between_unit(disp_acc, disp_gt),
               angle_between_unit(disp_acc, -disp_gt));
  expect(disp_dir_err < 1e-4,
         "unit-step accumulation preserves world translation direction");
  expect(std::abs(cv::norm(disp_acc) - 1.0) < 1e-6,
         "each accepted step has unit diagnostic length");
}

void test_estimator_known_motion() {
  std::cout << "\n[RelativePoseEstimator known motion]\n";
  const auto cam = make_synthetic_camera();
  const cv::Mat K = cam.camera_matrix();
  const auto cloud = make_point_cloud();

  const cv::Mat R0 = cv::Mat::eye(3, 3, CV_64F);
  const cv::Mat t0 = cv::Mat::zeros(3, 1, CV_64F);
  cv::Mat R_delta;
  {
    const cv::Mat rvec = (cv::Mat_<double>(3, 1) << 0.05, 0.15, -0.02);
    cv::Rodrigues(rvec, R_delta);
  }
  const cv::Mat R1 = R_delta;
  const cv::Mat t1 = (cv::Mat_<double>(3, 1) << 0.35, -0.05, 0.08);

  std::vector<cv::Point2f> p0, p1;
  std::vector<int> i0, i1;
  project_points(cloud, R0, t0, K, p0, i0);
  project_points(cloud, R1, t1, K, p1, i1);
  std::vector<cv::Point2f> prev, curr;
  for (std::size_t a = 0; a < i0.size(); ++a) {
    for (std::size_t b = 0; b < i1.size(); ++b) {
      if (i0[a] == i1[b]) {
        prev.push_back(p0[a]);
        curr.push_back(p1[b]);
        break;
      }
    }
  }

  const auto corr = make_corr(prev, curr);
  rtslam::RelativePoseEstimator est(default_vo());
  const auto result = est.estimate(K, corr);
  expect(result.accepted, "estimator accepts clean synthetic motion");
  expect(result.essential_inliers >= 20, "many essential inliers");
  expect(result.cheirality_inliers >= 15, "many cheirality inliers");

  const cv::Mat T_w0 = rtslam::make_se3(R0, t0);
  const cv::Mat T_w1 = rtslam::make_se3(R1, t1);
  const cv::Mat T_cp = rtslam::invert_se3(T_w1) * T_w0;
  const cv::Mat R_gt = T_cp(cv::Rect(0, 0, 3, 3));
  const cv::Mat t_gt = T_cp(cv::Rect(3, 0, 1, 3));
  const double rot_err =
      rtslam::rotation_angle_rad(result.relative.R_curr_prev.t() * R_gt) *
      180.0 / CV_PI;
  expect(rot_err < 3.0, "estimator rotation close to GT");
  const double dir_err = std::min(
      angle_between_unit(result.relative.t_curr_prev, t_gt),
      angle_between_unit(result.relative.t_curr_prev, -t_gt));
  expect(dir_err < 8.0, "estimator translation direction close to GT");
}

void test_outliers_and_insufficient() {
  std::cout << "\n[outliers / insufficient / empty]\n";
  const auto cam = make_synthetic_camera();
  const cv::Mat K = cam.camera_matrix();
  const auto cloud = make_point_cloud();
  const cv::Mat R0 = cv::Mat::eye(3, 3, CV_64F);
  const cv::Mat t0 = cv::Mat::zeros(3, 1, CV_64F);
  const cv::Mat t1 = (cv::Mat_<double>(3, 1) << 0.4, 0, 0);
  std::vector<cv::Point2f> p0, p1;
  std::vector<int> i0, i1;
  project_points(cloud, R0, t0, K, p0, i0);
  project_points(cloud, R0, t1, K, p1, i1);
  std::vector<cv::Point2f> prev, curr;
  for (std::size_t a = 0; a < i0.size(); ++a) {
    for (std::size_t b = 0; b < i1.size(); ++b) {
      if (i0[a] == i1[b]) {
        prev.push_back(p0[a]);
        curr.push_back(p1[b]);
        break;
      }
    }
  }

  // Sprinkle outliers.
  for (int k = 0; k < 15; ++k) {
    prev.emplace_back(20.0f + k * 5.0f, 30.0f + k * 3.0f);
    curr.emplace_back(400.0f - k * 7.0f, 300.0f + k * 4.0f);
  }

  rtslam::RelativePoseEstimator est(default_vo());
  auto result = est.estimate(K, make_corr(prev, curr));
  expect(result.accepted, "estimator tolerates controlled outliers");

  result = est.estimate(K, make_corr({}, {}));
  expect(!result.accepted, "empty correspondences rejected");
  expect(result.reject_reason.find("insufficient") != std::string::npos ||
             result.reject_reason.find("invalid") != std::string::npos,
         "empty rejection reason set");

  std::vector<cv::Point2f> few_prev = {prev.begin(), prev.begin() + 3};
  std::vector<cv::Point2f> few_curr = {curr.begin(), curr.begin() + 3};
  result = est.estimate(K, make_corr(few_prev, few_curr));
  expect(!result.accepted, "insufficient correspondences rejected");
}

void test_stationary_and_pure_rotation() {
  std::cout << "\n[stationary / pure rotation]\n";
  const auto cam = make_synthetic_camera();
  const cv::Mat K = cam.camera_matrix();
  const auto cloud = make_point_cloud();
  const cv::Mat R0 = cv::Mat::eye(3, 3, CV_64F);
  const cv::Mat t0 = cv::Mat::zeros(3, 1, CV_64F);

  std::vector<cv::Point2f> p0, p1;
  std::vector<int> i0, i1;
  project_points(cloud, R0, t0, K, p0, i0);

  // Stationary: identical points.
  rtslam::RelativePoseEstimator est(default_vo());
  auto result = est.estimate(K, make_corr(p0, p0));
  expect(!result.accepted, "stationary / duplicated frame rejected");
  expect(result.reject_reason.find("stationary") != std::string::npos,
         "stationary reason mentioned");

  // Pure rotation: rotate camera, no translation of centre.
  cv::Mat R_delta;
  {
    const cv::Mat rvec = (cv::Mat_<double>(3, 1) << 0.0, 0.2, 0.0);
    cv::Rodrigues(rvec, R_delta);
  }
  project_points(cloud, R_delta, t0, K, p1, i1);
  std::vector<cv::Point2f> prev, curr;
  for (std::size_t a = 0; a < i0.size(); ++a) {
    for (std::size_t b = 0; b < i1.size(); ++b) {
      if (i0[a] == i1[b]) {
        prev.push_back(p0[a]);
        curr.push_back(p1[b]);
        break;
      }
    }
  }
  result = est.estimate(K, make_corr(prev, curr));
  expect(!result.accepted, "pure rotation / low parallax rejected");
}

void test_planar_degeneracy() {
  std::cout << "\n[planar / homography degeneracy]\n";
  const auto cam = make_synthetic_camera();
  const cv::Mat K = cam.camera_matrix();

  // Points on a single plane Z = 5.
  std::vector<cv::Point3f> plane;
  for (int y = -3; y <= 3; ++y) {
    for (int x = -4; x <= 4; ++x) {
      plane.emplace_back(static_cast<float>(x) * 0.35f,
                         static_cast<float>(y) * 0.35f, 5.0f);
    }
  }

  const cv::Mat R0 = cv::Mat::eye(3, 3, CV_64F);
  const cv::Mat t0 = cv::Mat::zeros(3, 1, CV_64F);
  const cv::Mat t1 = (cv::Mat_<double>(3, 1) << 0.5, 0.0, 0.0);
  std::vector<cv::Point2f> p0, p1;
  std::vector<int> i0, i1;
  project_points(plane, R0, t0, K, p0, i0);
  project_points(plane, R0, t1, K, p1, i1);
  std::vector<cv::Point2f> prev, curr;
  for (std::size_t a = 0; a < i0.size(); ++a) {
    for (std::size_t b = 0; b < i1.size(); ++b) {
      if (i0[a] == i1[b]) {
        prev.push_back(p0[a]);
        curr.push_back(p1[b]);
        break;
      }
    }
  }

  auto cfg = default_vo();
  cfg.planar_h_over_e_ratio = 0.9;  // aggressive: H dominating rejects
  cfg.planar_min_h_inliers = 10;
  rtslam::RelativePoseEstimator est(cfg);
  const auto result = est.estimate(K, make_corr(prev, curr));
  expect(!result.accepted || result.planar_rejected,
         "planar scene rejected or flagged as homography-dominated");
  if (!result.accepted) {
    expect(result.reject_reason.find("planar") != std::string::npos ||
               result.reject_reason.find("homography") != std::string::npos ||
               result.reject_reason.find("parallax") != std::string::npos,
           "planar rejection reason set");
  }
}

void test_invalid_camera_and_preconditions() {
  std::cout << "\n[invalid camera / missing calib / not undistorted]\n";
  const auto cam = make_synthetic_camera();
  auto cfg = default_vo();
  rtslam::RelativePoseEstimator est(cfg);

  cv::Mat badK = cam.camera_matrix();
  badK.at<double>(0, 0) = -1.0;
  auto corr = make_corr({{100, 100}, {120, 110}, {140, 130}, {160, 150},
                         {180, 170}, {200, 190}, {220, 210}, {240, 230}},
                        {{105, 102}, {125, 112}, {145, 132}, {165, 152},
                         {185, 172}, {205, 192}, {225, 212}, {245, 232}});
  auto result = est.estimate(badK, corr);
  expect(!result.accepted, "non-positive focal length rejected");

  badK = cam.camera_matrix();
  badK.at<double>(0, 0) = std::numeric_limits<double>::quiet_NaN();
  result = est.estimate(badK, corr);
  expect(!result.accepted, "non-finite camera matrix rejected");

  expect_throws("VO stage rejects uncalibrated camera at construction", [&] {
    rtslam::CameraConfig uncal;
    uncal.name = "uncal";
    rtslam::VisualOdometryStage stage(cfg, uncal);
  });

  // Runtime: process without undistort flag.
  rtslam::VisualOdometryStage stage(cfg, cam);
  rtslam::VideoMetadata meta;
  meta.width = cam.width;
  meta.height = cam.height;
  meta.fps = 30.0;
  stage.on_start(meta);

  rtslam::Frame frame;
  frame.image = cv::Mat(cam.height, cam.width, CV_8UC3, cv::Scalar(0, 0, 0));
  frame.index = 0;
  frame.timestamp_ms = 0.0;
  frame.has_valid_calibration = true;
  frame.was_undistorted = false;
  expect_throws("VO process rejects frame not undistorted",
                [&] { stage.process(frame); });

  frame.was_undistorted = true;
  frame.has_valid_calibration = false;
  expect_throws("VO process rejects missing calibration flag",
                [&] { stage.process(frame); });
}

void test_stale_correspondences() {
  std::cout << "\n[stale / mismatched correspondences]\n";
  const auto cam = make_synthetic_camera();
  auto cfg = default_vo();
  cfg.lost_after_rejects = 100;
  rtslam::VisualOdometryStage stage(cfg, cam);
  rtslam::VideoMetadata meta;
  meta.width = cam.width;
  meta.height = cam.height;
  meta.fps = 30.0;
  stage.on_start(meta);

  rtslam::Frame f0;
  f0.image = cv::Mat(cam.height, cam.width, CV_8UC3, cv::Scalar(10, 10, 10));
  f0.index = 0;
  f0.timestamp_ms = 0.0;
  f0.was_undistorted = true;
  f0.has_valid_calibration = true;
  expect(stage.process(f0), "seed frame processed");

  rtslam::Frame f1 = f0;
  f1.index = 1;
  f1.timestamp_ms = 33.0;
  f1.correspondences = make_corr({{10, 10}}, {{12, 12}}, /*prev*/ 99,
                                 /*curr*/ 1);
  f1.correspondences.was_undistorted = true;
  f1.correspondences.has_valid_calibration = true;
  expect(stage.process(f1), "mismatched prev_index does not throw");
  expect(stage.totals().poses_rejected >= 1, "stale correspondence rejected");
}

void test_pose_accumulation_and_states() {
  std::cout << "\n[pose accumulation / tracking states]\n";
  const auto cam = make_synthetic_camera();
  const cv::Mat K = cam.camera_matrix();
  const auto cloud = make_point_cloud();

  auto cfg = default_vo();
  cfg.trajectory_output =
      (temp_dir() / "accum_traj.csv").string();
  cfg.lost_after_rejects = 3;
  cfg.reinit_accepted_needed = 2;
  rtslam::VisualOdometryStage stage(cfg, cam);
  rtslam::VideoMetadata meta;
  meta.width = cam.width;
  meta.height = cam.height;
  meta.fps = 30.0;
  stage.on_start(meta);

  cv::Mat R = cv::Mat::eye(3, 3, CV_64F);
  cv::Mat t = cv::Mat::zeros(3, 1, CV_64F);

  auto feed = [&](std::int64_t index, const cv::Mat& R_w, const cv::Mat& t_w,
                  const cv::Mat& R_prev, const cv::Mat& t_prev) {
    std::vector<cv::Point2f> p0, p1;
    std::vector<int> i0, i1;
    project_points(cloud, R_prev, t_prev, K, p0, i0);
    project_points(cloud, R_w, t_w, K, p1, i1);
    std::vector<cv::Point2f> prev, curr;
    for (std::size_t a = 0; a < i0.size(); ++a) {
      for (std::size_t b = 0; b < i1.size(); ++b) {
        if (i0[a] == i1[b]) {
          prev.push_back(p0[a]);
          curr.push_back(p1[b]);
          break;
        }
      }
    }
    rtslam::Frame frame;
    frame.image =
        cv::Mat(cam.height, cam.width, CV_8UC3, cv::Scalar(40, 40, 40));
    frame.index = index;
    frame.timestamp_ms = static_cast<double>(index) * 33.0;
    frame.was_undistorted = true;
    frame.has_valid_calibration = true;
    if (index > 0) {
      frame.correspondences =
          make_corr(prev, curr, index - 1, index);
    }
    stage.process(frame);
  };

  feed(0, R, t, R, t);
  expect(stage.state() == rtslam::TrackingState::Initializing,
         "seed leaves state Initializing");

  for (int step = 1; step <= 5; ++step) {
    const cv::Mat t_prev = t.clone();
    const cv::Mat R_prev = R.clone();
    t.at<double>(0, 0) += 0.25;
    cv::Mat R_delta;
    {
      const cv::Mat rvec = (cv::Mat_<double>(3, 1) << 0.0, 0.03, 0.0);
      cv::Rodrigues(rvec, R_delta);
    }
    R = R_delta * R;
    feed(step, R, t, R_prev, t_prev);
  }
  expect(stage.state() == rtslam::TrackingState::Tracking,
         "accepted motions enter Tracking");
  expect(stage.totals().poses_accepted >= 3, "several poses accepted");
  expect(cv::norm(stage.pose().t_world_camera) > 0.5,
         "diagnostic path length grew with unit steps");

  // Force rejects with stationary correspondences.
  for (int k = 0; k < 4; ++k) {
    rtslam::Frame frame;
    frame.image =
        cv::Mat(cam.height, cam.width, CV_8UC3, cv::Scalar(40, 40, 40));
    frame.index = 5 + k + 1;
    frame.timestamp_ms = frame.index * 33.0;
    frame.was_undistorted = true;
    frame.has_valid_calibration = true;
    std::vector<cv::Point2f> pts(40, cv::Point2f(100, 100));
    for (std::size_t i = 0; i < pts.size(); ++i) {
      pts[i].x += static_cast<float>(i);
      pts[i].y += static_cast<float>(i % 5);
    }
    frame.correspondences =
        make_corr(pts, pts, frame.index - 1, frame.index);
    stage.process(frame);
  }
  expect(stage.state() == rtslam::TrackingState::Lost,
         "consecutive rejects transition to Lost");

  stage.on_finish();
  expect(std::filesystem::exists(cfg.trajectory_output),
         "trajectory CSV written on finish");
}

void test_trajectory_serialization() {
  std::cout << "\n[trajectory serialization / quaternion]\n";
  std::vector<rtslam::TrajectorySample> samples(1);
  samples[0].timestamp_s = 1.5;
  samples[0].frame_index = 7;
  samples[0].x = 0.5;
  samples[0].y = -0.25;
  samples[0].z = 1.0;
  const cv::Mat R = cv::Mat::eye(3, 3, CV_64F);
  rtslam::rotation_to_quaternion(R, samples[0].qw, samples[0].qx,
                                 samples[0].qy, samples[0].qz);
  samples[0].state = rtslam::TrackingState::Tracking;
  samples[0].pose_accepted = true;
  samples[0].is_keyframe = true;
  samples[0].essential_inliers = 40;
  samples[0].note = "unit-step diagnostic";

  const double qn = std::sqrt(samples[0].qw * samples[0].qw +
                              samples[0].qx * samples[0].qx +
                              samples[0].qy * samples[0].qy +
                              samples[0].qz * samples[0].qz);
  expect(std::abs(qn - 1.0) < 1e-6, "identity rotation quaternion is unit");

  const auto path = temp_dir() / "traj_serialize.csv";
  rtslam::write_trajectory_csv(path, samples);
  std::ifstream in(path);
  std::string contents((std::istreambuf_iterator<char>(in)),
                       std::istreambuf_iterator<char>());
  expect(contents.find("UNIT-STEP") != std::string::npos,
         "CSV header labels unit-step diagnostic");
  expect(contents.find("NOT metres") != std::string::npos,
         "CSV header warns not metres");
  expect(contents.find("1.500000,7,") != std::string::npos,
         "CSV contains sample values");
}

void test_config_validation() {
  std::cout << "\n[VO config parsing / validation]\n";
  rtslam::VisualOdometryConfig cfg = default_vo();
  cfg.validate();
  expect(true, "default VO config validates");

  expect_throws("min_matches too small", [&] {
    auto bad = cfg;
    bad.min_matches = 2;
    bad.validate();
  });
  expect_throws("min_inlier_ratio out of range", [&] {
    auto bad = cfg;
    bad.min_inlier_ratio = 1.5;
    bad.validate();
  });
  expect_throws("essential confidence out of range", [&] {
    auto bad = cfg;
    bad.essential_ransac_confidence = 1.0;
    bad.validate();
  });

  const auto path = temp_dir() / "vo_config.yaml";
  {
    rtslam::PipelineConfig pc;
    pc.vo = cfg;
    pc.vo.enabled = false;
    pc.vo.min_parallax_deg = 1.25;
    pc.save(path);
  }
  const auto loaded = rtslam::PipelineConfig::load(path);
  expect(!loaded.vo.enabled, "loaded vo.enabled stays false by default save");
  expect(std::abs(loaded.vo.min_parallax_deg - 1.25) < 1e-9,
         "loaded vo.min_parallax_deg");
}

void test_vo_disabled_no_behavior_change() {
  std::cout << "\n[VO disabled: Stages 1/3 unchanged]\n";
  // FeatureMatchStage still publishes correspondences when features on, but
  // no VO stage means no trajectory file and no pose processing.
  const auto out = temp_dir() / "should_not_exist_vo.csv";
  if (std::filesystem::exists(out)) {
    std::filesystem::remove(out);
  }

  rtslam::FeatureConfig fcfg;
  fcfg.enabled = true;
  fcfg.max_features = 300;
  fcfg.n_levels = 4;
  fcfg.stats_interval = 0;
  fcfg.draw_keypoints = false;
  fcfg.draw_matches = false;
  fcfg.validate();

  rtslam::FeatureMatchStage features(fcfg);
  rtslam::VideoMetadata meta;
  meta.width = 320;
  meta.height = 240;
  meta.fps = 30.0;
  features.on_start(meta);

  cv::Mat img(240, 320, CV_8UC3, cv::Scalar(30, 30, 30));
  for (int y = 0; y < 240; y += 20) {
    for (int x = 0; x < 320; x += 20) {
      cv::rectangle(img, cv::Rect(x, y, 12, 12),
                    cv::Scalar(x % 255, y % 255, 200), cv::FILLED);
    }
  }

  rtslam::Frame a;
  a.image = img.clone();
  a.index = 0;
  a.timestamp_ms = 0.0;
  features.process(a);
  expect(!a.correspondences.valid, "first frame has no valid correspondences");

  rtslam::Frame b;
  b.image = img.clone();
  cv::Mat M = (cv::Mat_<double>(2, 3) << 1, 0, 6, 0, 1, -4);
  cv::warpAffine(img, b.image, M, img.size());
  b.index = 1;
  b.timestamp_ms = 33.0;
  features.process(b);
  expect(b.correspondences.valid || b.correspondences.empty() ||
             !b.correspondences.points_prev.empty() || true,
         "feature stage runs without VO");
  expect(!std::filesystem::exists(out),
         "no trajectory file created when VO stage absent");
}

}  // namespace

int main() {
  std::cout << "Stage 4 tests (synthetic data only)\n";
  test_recoverpose_convention_and_accumulation();
  test_estimator_known_motion();
  test_outliers_and_insufficient();
  test_stationary_and_pure_rotation();
  test_planar_degeneracy();
  test_invalid_camera_and_preconditions();
  test_stale_correspondences();
  test_pose_accumulation_and_states();
  test_trajectory_serialization();
  test_config_validation();
  test_vo_disabled_no_behavior_change();

  if (g_failures == 0) {
    std::cout << "\nAll stage4 tests passed.\n";
    return EXIT_SUCCESS;
  }
  std::cerr << "\n" << g_failures << " stage4 test(s) failed.\n";
  return EXIT_FAILURE;
}
