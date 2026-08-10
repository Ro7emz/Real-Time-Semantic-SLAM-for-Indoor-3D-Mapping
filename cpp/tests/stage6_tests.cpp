// Stage 6 unit tests. Synthetic cameras and geometry only — never reads
// config/camera_calib.yaml or personal calibration files.

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

#include <opencv2/core.hpp>

#include "rtslam/pipeline_config.hpp"
#include "rtslam/pose.hpp"
#include "rtslam/sparse_map.hpp"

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

rtslam::CameraConfig make_camera() {
  rtslam::CameraConfig cam;
  cam.name = "synthetic_stage6";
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

rtslam::MappingConfig mapping_cfg() {
  rtslam::MappingConfig cfg;
  cfg.enabled = true;
  cfg.keyframes_only = false;
  cfg.min_correspondences = 1;
  cfg.min_parallax_deg = 0.3;
  cfg.max_reproj_error_px = 3.0;
  cfg.min_depth = 0.1;
  cfg.max_depth = 50.0;
  cfg.stats_interval = 0;
  return cfg;
}

rtslam::CameraPose pose_at(double tx) {
  rtslam::CameraPose p = rtslam::CameraPose::identity();
  p.t_world_camera = (cv::Mat_<double>(3, 1) << tx, 0.0, 0.0);
  return p;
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

rtslam::FrameCorrespondences make_corr(
    std::int64_t prev_i, std::int64_t curr_i,
    const std::vector<cv::Point2f>& prev_pts,
    const std::vector<cv::Point2f>& curr_pts,
    const std::vector<int>& prev_idx, const std::vector<int>& curr_idx) {
  rtslam::FrameCorrespondences corr;
  corr.valid = true;
  corr.prev_index = prev_i;
  corr.curr_index = curr_i;
  corr.points_prev = prev_pts;
  corr.points_curr = curr_pts;
  corr.indices_prev = prev_idx;
  corr.indices_curr = curr_idx;
  corr.was_undistorted = true;
  corr.has_valid_calibration = true;
  return corr;
}

void test_track_across_three_frames() {
  std::cout << "\n[landmark track across three frames]\n";
  const auto cam = make_camera();
  const cv::Mat K = cam.camera_matrix();
  const cv::Point3d Xw(0.4, -0.1, 4.0);

  const auto p0 = pose_at(0.0);
  const auto p1 = pose_at(0.7);
  const auto p2 = pose_at(1.4);

  const cv::Point2f uv0 = project(Xw, p0, K);
  const cv::Point2f uv1 = project(Xw, p1, K);
  const cv::Point2f uv2 = project(Xw, p2, K);

  rtslam::SparseMap map;
  auto cfg = mapping_cfg();
  std::unordered_map<int, std::int64_t> assoc;
  std::unordered_map<int, std::int64_t> next;

  // Frame 0 → 1: create landmark (prev feat 20 → curr feat 31).
  auto corr01 = make_corr(0, 1, {uv0}, {uv1}, {20}, {31});
  auto st = rtslam::update_landmarks_from_correspondences(
      corr01, p0, p1, K, cfg, map, assoc, next);
  expect(st.landmarks_created == 1, "first pair creates one landmark");
  expect(st.landmarks_reused == 0, "no reuse on first pair");
  expect(map.valid_count() == 1, "map has one point");
  expect(next.count(31) == 1, "curr feature 31 associated");
  const std::int64_t id = next[31];
  expect(map.find(id) != nullptr && map.find(id)->observation_count == 2,
         "seed observations = 2");

  assoc = next;
  next.clear();

  // Frame 1 → 2: prev feat 31 should reuse MapPoint (curr feat 11).
  auto corr12 = make_corr(1, 2, {uv1}, {uv2}, {31}, {11});
  st = rtslam::update_landmarks_from_correspondences(corr12, p1, p2, K, cfg,
                                                    map, assoc, next);
  expect(st.landmarks_created == 0, "no new landmark on track continuation");
  expect(st.landmarks_reused == 1, "existing landmark reused");
  expect(map.valid_count() == 1, "still a single MapPoint");
  expect(next.count(11) == 1 && next[11] == id,
         "feature 11 maps to same MapPoint id");
  expect(map.find(id)->observation_count == 3,
         "observation count grows to 3");
  expect(map.find(id)->observations.size() == 3,
         "observations vector has 3 entries");
}

void test_no_duplicate_on_associated_track() {
  std::cout << "\n[no duplicate MapPoint for associated track]\n";
  const auto cam = make_camera();
  const cv::Mat K = cam.camera_matrix();
  const cv::Point3d Xw(0.0, 0.2, 3.5);
  const auto p0 = pose_at(0.0);
  const auto p1 = pose_at(0.9);
  const auto p2 = pose_at(1.8);
  const cv::Point2f a = project(Xw, p0, K);
  const cv::Point2f b = project(Xw, p1, K);
  const cv::Point2f c = project(Xw, p2, K);

  rtslam::SparseMap map;
  auto cfg = mapping_cfg();
  std::unordered_map<int, std::int64_t> assoc;
  std::unordered_map<int, std::int64_t> next;

  auto st = rtslam::update_landmarks_from_correspondences(
      make_corr(0, 1, {a}, {b}, {5}, {7}), p0, p1, K, cfg, map, assoc, next);
  expect(st.landmarks_created == 1, "created once");
  assoc = next;
  next.clear();
  st = rtslam::update_landmarks_from_correspondences(
      make_corr(1, 2, {b}, {c}, {7}, {9}), p1, p2, K, cfg, map, assoc, next);
  expect(map.size() == 1, "exactly one MapPoint after two updates");
  expect(st.landmarks_created == 0 && st.landmarks_reused == 1,
         "second update reuses only");
}

void test_observation_count_and_duplicates() {
  std::cout << "\n[observation count / duplicate rejection]\n";
  rtslam::SparseMap map;
  const auto id =
      map.add_point({1, 2, 3}, 0, 10, {100, 100}, 1, 20, {110, 105}, 0.5);
  expect(map.find(id)->observation_count == 2, "initial observation count 2");
  expect(map.add_observation(id, 2, 30, {120, 110}, 0.4),
         "third observation accepted");
  expect(map.find(id)->observation_count == 3, "count is 3");
  expect(!map.add_observation(id, 2, 30, {121, 111}, 0.4),
         "duplicate frame+feature rejected");
  expect(map.find(id)->observation_count == 3, "count unchanged after dup");
  expect(!map.add_observation(999, 3, 1, {1, 1}),
         "unknown id rejected");
  map.invalidate(id);
  expect(!map.add_observation(id, 3, 40, {1, 1}),
         "invalid landmark rejects new observation");
}

void test_stale_association() {
  std::cout << "\n[stale / invalid association handling]\n";
  const auto cam = make_camera();
  const cv::Mat K = cam.camera_matrix();
  const auto p0 = pose_at(0.0);
  const auto p1 = pose_at(0.8);
  const cv::Point3d Xw(0.2, 0.0, 4.0);
  const cv::Point2f u0 = project(Xw, p0, K);
  const cv::Point2f u1 = project(Xw, p1, K);

  rtslam::SparseMap map;
  auto cfg = mapping_cfg();
  std::unordered_map<int, std::int64_t> assoc{{42, 12345}};  // bogus id
  std::unordered_map<int, std::int64_t> next;

  auto st = rtslam::update_landmarks_from_correspondences(
      make_corr(0, 1, {u0}, {u1}, {42}, {7}), p0, p1, K, cfg, map, assoc,
      next);
  expect(st.associations_rejected >= 1, "stale MapPoint id rejected");
  expect(st.landmarks_created == 1,
         "stale association falls through to new triangulation");
  expect(map.valid_count() == 1, "one landmark after stale fallback");
}

void test_new_landmark_without_association() {
  std::cout << "\n[new landmark when no prior association]\n";
  const auto cam = make_camera();
  const cv::Mat K = cam.camera_matrix();
  const auto p0 = pose_at(0.0);
  const auto p1 = pose_at(1.0);
  const cv::Point3d Xw(-0.3, 0.15, 3.8);
  rtslam::SparseMap map;
  auto cfg = mapping_cfg();
  std::unordered_map<int, std::int64_t> empty;
  std::unordered_map<int, std::int64_t> next;

  auto st = rtslam::update_landmarks_from_correspondences(
      make_corr(0, 1, {project(Xw, p0, K)}, {project(Xw, p1, K)}, {1}, {2}),
      p0, p1, K, cfg, map, empty, next);
  expect(st.landmarks_created == 1, "creates landmark without prior assoc");
  expect(st.landmarks_reused == 0, "nothing reused");
  expect(next[2] == map.points()[0].id, "new association recorded");
}

void test_mixed_new_and_reuse() {
  std::cout << "\n[mixed new + reused in one batch]\n";
  const auto cam = make_camera();
  const cv::Mat K = cam.camera_matrix();
  const auto p0 = pose_at(0.0);
  const auto p1 = pose_at(0.75);
  const auto p2 = pose_at(1.5);
  const cv::Point3d A(0.3, 0.0, 4.0);
  const cv::Point3d B(-0.4, 0.1, 3.6);

  rtslam::SparseMap map;
  auto cfg = mapping_cfg();
  std::unordered_map<int, std::int64_t> assoc;
  std::unordered_map<int, std::int64_t> next;

  // Create two landmarks 0→1.
  auto st = rtslam::update_landmarks_from_correspondences(
      make_corr(0, 1,
                {project(A, p0, K), project(B, p0, K)},
                {project(A, p1, K), project(B, p1, K)}, {10, 11}, {20, 21}),
      p0, p1, K, cfg, map, assoc, next);
  expect(st.landmarks_created == 2, "two landmarks created");
  assoc = next;
  next.clear();

  // Continue A (20→30), and introduce a brand-new track C.
  const cv::Point3d C(0.1, -0.2, 4.2);
  st = rtslam::update_landmarks_from_correspondences(
      make_corr(1, 2,
                {project(A, p1, K), project(C, p1, K)},
                {project(A, p2, K), project(C, p2, K)}, {20, 99}, {30, 100}),
      p1, p2, K, cfg, map, assoc, next);
  expect(st.landmarks_reused == 1, "one landmark reused");
  expect(st.landmarks_created == 1, "one new landmark for new track");
  expect(map.valid_count() == 3, "map has three valid landmarks");
}

}  // namespace

int main() {
  std::cout << "Stage 6 tests (synthetic data only)\n";
  test_track_across_three_frames();
  test_no_duplicate_on_associated_track();
  test_observation_count_and_duplicates();
  test_stale_association();
  test_new_landmark_without_association();
  test_mixed_new_and_reuse();

  if (g_failures == 0) {
    std::cout << "\nAll stage6 tests passed.\n";
    return EXIT_SUCCESS;
  }
  std::cerr << "\n" << g_failures << " stage6 test(s) failed.\n";
  return EXIT_FAILURE;
}
