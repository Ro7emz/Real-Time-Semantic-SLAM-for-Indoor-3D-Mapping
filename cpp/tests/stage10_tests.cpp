// Stage 10 tests: semantic MapPoint fusion (no neural network weights).

#include <cmath>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>
#include <string>

#include <opencv2/core.hpp>
#include <opencv2/videoio.hpp>

#include "rtslam/pipeline_config.hpp"
#include "rtslam/pose.hpp"
#include "rtslam/semantic.hpp"
#include "rtslam/semantic_dnn.hpp"
#include "rtslam/semantic_fusion.hpp"
#include "rtslam/sparse_map.hpp"

namespace {

int g_failures = 0;

void expect(bool cond, const std::string& msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << '\n';
    ++g_failures;
  } else {
    std::cout << "  ok  " << msg << '\n';
  }
}

void expect_near(double a, double b, double eps, const std::string& msg) {
  expect(std::fabs(a - b) <= eps, msg + " (" + std::to_string(a) + " vs " +
                                      std::to_string(b) + ")");
}

rtslam::CameraPose make_pose(double tx, double ty, double tz) {
  rtslam::CameraPose pose = rtslam::CameraPose::identity();
  pose.t_world_camera = (cv::Mat_<double>(3, 1) << tx, ty, tz);
  return pose;
}

cv::Mat make_K() {
  return (cv::Mat_<double>(3, 3) << 500.0, 0.0, 320.0, 0.0, 500.0, 240.0, 0.0,
          0.0, 1.0);
}

rtslam::SemanticMask make_mask(int w, int h, int fill_class) {
  rtslam::SemanticMask mask;
  mask.width = w;
  mask.height = h;
  mask.class_ids = cv::Mat(h, w, CV_32SC1, cv::Scalar(fill_class));
  mask.class_names = {"wall", "floor", "chair", "table", "sofa"};
  mask.from_inference = true;
  return mask;
}

void test_projection_and_lookup() {
  std::cout << "\n[projection / semantic lookup]\n";
  const cv::Mat K = make_K();
  const auto pose = make_pose(0.0, 0.0, 0.0);
  // Point 5m in front of camera at optical centre.
  const cv::Point3d Xw(0.0, 0.0, 5.0);
  const rtslam::ProjectResult pr =
      rtslam::project_world_to_image(Xw, pose, K, 640, 480);
  expect(pr.ok, "centre point projects ok");
  expect(!pr.behind_camera, "not behind camera");
  expect(!pr.out_of_bounds, "in bounds");
  expect_near(pr.uv.x, 320.0, 1e-6, "u ≈ cx");
  expect_near(pr.uv.y, 240.0, 1e-6, "v ≈ cy");

  auto mask = make_mask(640, 480, 2);
  mask.class_ids.at<int>(240, 320) = 3;  // table
  int class_id = -1;
  expect(rtslam::sample_semantic_class(mask, 320, 240, 5, &class_id),
         "sample at projected pixel");
  expect(class_id == 3, "looked up table class");
}

void test_behind_camera_rejected() {
  std::cout << "\n[behind camera rejected]\n";
  const cv::Mat K = make_K();
  const auto pose = make_pose(0.0, 0.0, 0.0);
  const cv::Point3d behind(0.0, 0.0, -2.0);
  const rtslam::ProjectResult pr =
      rtslam::project_world_to_image(behind, pose, K, 640, 480);
  expect(!pr.ok, "behind projection not ok");
  expect(pr.behind_camera, "flagged behind camera");

  rtslam::SparseMap map;
  const std::int64_t id =
      map.add_point(behind, 0, 1, 0.0);
  auto* mp = map.find(id);
  expect(mp != nullptr, "map point created");

  auto mask = make_mask(640, 480, 1);
  const auto stats =
      rtslam::fuse_semantic_into_map(map, mask, pose, K, 5);
  expect(stats.rejected_behind == 1, "behind rejected in fusion");
  expect(stats.points_updated == 0, "no update for behind point");
  expect(!mp->has_semantic_label(), "no semantic label set");
}

void test_out_of_frame_rejected() {
  std::cout << "\n[out-of-frame rejected]\n";
  const cv::Mat K = make_K();
  const auto pose = make_pose(0.0, 0.0, 0.0);
  // Far to the side → large |u|.
  const cv::Point3d side(20.0, 0.0, 2.0);
  const rtslam::ProjectResult pr =
      rtslam::project_world_to_image(side, pose, K, 640, 480);
  expect(pr.out_of_bounds, "flagged out of bounds");
  expect(!pr.ok, "not ok when OOB");

  rtslam::SparseMap map;
  map.add_point(side, 0, 1, 0.0);
  auto mask = make_mask(640, 480, 0);
  const auto stats =
      rtslam::fuse_semantic_into_map(map, mask, pose, K, 5);
  expect(stats.rejected_out_of_bounds == 1, "OOB rejected in fusion");
  expect(stats.points_updated == 0, "no update for OOB point");
}

void test_invalid_class_ignored() {
  std::cout << "\n[invalid class ignored]\n";
  const cv::Mat K = make_K();
  const auto pose = make_pose(0.0, 0.0, 0.0);
  const cv::Point3d Xw(0.0, 0.0, 4.0);
  rtslam::SparseMap map;
  const std::int64_t id = map.add_point(Xw, 0, 1, 0.0);

  auto mask = make_mask(640, 480, -1);  // invalid everywhere
  const auto stats =
      rtslam::fuse_semantic_into_map(map, mask, pose, K, 5);
  expect(stats.rejected_invalid_class == 1, "invalid class rejected");
  expect(!map.find(id)->has_semantic_label(), "no label after invalid");

  // Class id beyond name list.
  mask.class_ids.setTo(99);
  const auto stats2 =
      rtslam::fuse_semantic_into_map(map, mask, pose, K, 5);
  expect(stats2.rejected_invalid_class == 1, "out-of-range class rejected");
}

void test_voting_accumulate_and_confidence() {
  std::cout << "\n[voting / confidence]\n";
  rtslam::MapPoint mp;
  mp.add_semantic_observation(1);
  mp.add_semantic_observation(1);
  mp.add_semantic_observation(2);
  expect(mp.semantic_observation_count == 3, "three observations");
  expect(mp.semantic_class_id == 1, "majority class is 1");
  expect_near(mp.semantic_confidence, 2.0 / 3.0, 1e-9, "confidence 2/3");

  mp.add_semantic_observation(2);
  mp.add_semantic_observation(2);
  expect(mp.semantic_class_id == 2, "majority flips to 2");
  expect(mp.semantic_observation_count == 5, "five observations total");
  expect_near(mp.semantic_confidence, 3.0 / 5.0, 1e-9, "confidence 3/5");
}

void test_fusion_accumulates_across_frames() {
  std::cout << "\n[fusion accumulates across frames]\n";
  const cv::Mat K = make_K();
  const auto pose = make_pose(0.0, 0.0, 0.0);
  const cv::Point3d Xw(0.0, 0.0, 5.0);
  rtslam::SparseMap map;
  const std::int64_t id = map.add_point(Xw, 0, 1, 0.0);

  auto mask_a = make_mask(640, 480, 0);
  auto mask_b = make_mask(640, 480, 1);
  auto s1 = rtslam::fuse_semantic_into_map(map, mask_a, pose, K, 5);
  auto s2 = rtslam::fuse_semantic_into_map(map, mask_a, pose, K, 5);
  auto s3 = rtslam::fuse_semantic_into_map(map, mask_b, pose, K, 5);
  expect(s1.points_updated == 1 && s2.points_updated == 1 &&
             s3.points_updated == 1,
         "updated each frame");
  const auto* mp = map.find(id);
  expect(mp->semantic_observation_count == 3, "votes accumulate");
  expect(mp->semantic_class_id == 0, "majority still wall(0)");
  expect_near(mp->semantic_confidence, 2.0 / 3.0, 1e-9, "confidence after mix");
}

void test_fusion_disabled_leaves_map_unchanged() {
  std::cout << "\n[fusion disabled / normal mapping]\n";
  rtslam::SemanticConfig cfg;
  expect(!cfg.fuse_map_points, "fuse_map_points off by default");
  expect(!cfg.enabled, "semantic off by default");

  rtslam::SparseMap map;
  const cv::Point3d Xw(0.1, -0.2, 3.0);
  const std::int64_t id = map.add_point(Xw, 0, 0, {100.f, 100.f}, 1, 1,
                                        {110.f, 105.f}, 0.5);
  const auto* before = map.find(id);
  expect(before->observation_count == 2, "seed observations intact");
  expect(before->semantic_observation_count == 0, "no semantic yet");
  expect(before->valid, "point valid");

  // Calling fusion with empty mask is a no-op for labels.
  rtslam::SemanticMask empty;
  const auto pose = make_pose(0, 0, 0);
  const auto stats =
      rtslam::fuse_semantic_into_map(map, empty, pose, make_K(), 5);
  expect(stats.skipped_no_mask == 1, "empty mask skipped");
  expect(map.find(id)->semantic_observation_count == 0,
         "still no semantic votes");
  expect(map.find(id)->observation_count == 2, "geometry observations unchanged");
}

void test_optional_onnx_fusion_smoke() {
  std::cout << "\n[optional ONNX fusion smoke]\n";
  const std::filesystem::path model = "models/semantic/segformer_b0_ade20k.onnx";
  const std::filesystem::path labels = "models/semantic/ade20k_labels.txt";
  const std::filesystem::path video = "data/raw/synthetic_walk.mp4";
  if (!std::filesystem::exists(model) || !std::filesystem::exists(video)) {
    std::cout << "  skip (local ONNX model or video not present)\n";
    return;
  }

  rtslam::SemanticConfig cfg;
  cfg.enabled = true;
  cfg.fuse_map_points = true;
  cfg.model_path = model.string();
  cfg.labels_path = labels.string();
  cfg.input_width = 512;
  cfg.input_height = 512;
  cfg.stats_interval = 0;

  rtslam::SemanticDnnBackend backend(
      cfg, rtslam::load_label_names(labels.string()));
  cv::VideoCapture cap(video.string());
  cv::Mat bgr;
  if (!cap.read(bgr) || bgr.empty()) {
    std::cout << "  skip (could not read video frame)\n";
    return;
  }

  rtslam::SemanticInferenceTiming timing;
  const rtslam::SemanticMask mask = backend.infer(bgr, 0, &timing);
  expect(mask.valid(), "ONNX mask valid");
  expect(mask.width == bgr.cols && mask.height == bgr.rows,
         "mask matches frame");

  const cv::Mat K =
      (cv::Mat_<double>(3, 3) << 900.0, 0.0, bgr.cols * 0.5, 0.0, 900.0,
       bgr.rows * 0.5, 0.0, 0.0, 1.0);
  const auto pose = make_pose(0.0, 0.0, 0.0);

  rtslam::SparseMap map;
  for (double x = -1.0; x <= 1.0; x += 0.5) {
    for (double y = -0.5; y <= 0.5; y += 0.5) {
      map.add_point(cv::Point3d(x, y, 3.0), 0, 1, 0.0);
    }
  }
  const auto stats = rtslam::fuse_semantic_into_map(
      map, mask, pose, K, static_cast<int>(mask.class_names.size()));
  expect(stats.points_updated > 0, "at least one MapPoint received a label");
  std::size_t labeled = 0;
  for (const auto& p : map.points()) {
    if (p.has_semantic_label()) {
      ++labeled;
    }
  }
  expect(labeled > 0, "persistent semantic MapPoints present");
  std::cout << "  onnx smoke: updated=" << stats.points_updated
            << " labeled=" << labeled << " infer_ms=" << timing.inference_ms
            << '\n';
}

}  // namespace

int main() {
  std::cout << "Stage 10 tests (no neural weights required)\n";
  try {
    test_projection_and_lookup();
    test_behind_camera_rejected();
    test_out_of_frame_rejected();
    test_invalid_class_ignored();
    test_voting_accumulate_and_confidence();
    test_fusion_accumulates_across_frames();
    test_fusion_disabled_leaves_map_unchanged();
    test_optional_onnx_fusion_smoke();
  } catch (const std::exception& e) {
    std::cerr << "EXCEPTION: " << e.what() << '\n';
    return EXIT_FAILURE;
  }

  if (g_failures > 0) {
    std::cerr << "\n" << g_failures << " failure(s)\n";
    return EXIT_FAILURE;
  }
  std::cout << "\nAll Stage 10 tests passed.\n";
  return EXIT_SUCCESS;
}
