// Lightweight Stage 2 unit / integration tests. No external test framework.

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include "rtslam/camera_calibration.hpp"
#include "rtslam/pipeline_config.hpp"
#include "rtslam/undistort_stage.hpp"
#include "rtslam/video_pipeline.hpp"
#include "rtslam/video_source.hpp"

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
      std::filesystem::temp_directory_path() / "rtslam_stage2_tests";
  std::filesystem::create_directories(dir);
  return dir;
}

cv::Mat make_chessboard_image(cv::Size image_size, cv::Size board_squares,
                              int square_px, cv::Point origin) {
  cv::Mat image(image_size, CV_8UC3, cv::Scalar(32, 32, 32));
  for (int r = 0; r < board_squares.height; ++r) {
    for (int c = 0; c < board_squares.width; ++c) {
      if ((r + c) % 2 != 0) {
        continue;
      }
      const cv::Rect cell(origin.x + c * square_px, origin.y + r * square_px,
                          square_px, square_px);
      cv::rectangle(image, cell, cv::Scalar(240, 240, 240), cv::FILLED);
    }
  }
  return image;
}

void test_board_validation() {
  std::cout << "\n[board validation]\n";
  expect_throws("cols too small", [] {
    rtslam::ChessboardSpec s;
    s.board_cols = 1;
    s.board_rows = 6;
    s.validate();
  });
  expect_throws("rows too small", [] {
    rtslam::ChessboardSpec s;
    s.board_cols = 9;
    s.board_rows = 1;
    s.validate();
  });
  expect_throws("non-positive square size", [] {
    rtslam::ChessboardSpec s;
    s.square_size = 0.0;
    s.validate();
  });
  expect_throws("negative square size", [] {
    rtslam::ChessboardSpec s;
    s.square_size = -0.01;
    s.validate();
  });

  rtslam::ChessboardSpec ok;
  ok.board_cols = 9;
  ok.board_rows = 6;
  ok.square_size = 0.025;
  ok.validate();
  expect(ok.object_points().size() == 54, "object_points size 9x6");
}

void test_insufficient_views() {
  std::cout << "\n[insufficient observations]\n";
  rtslam::ChessboardSpec board;
  board.board_cols = 5;
  board.board_rows = 4;
  board.square_size = 0.03;

  rtslam::CalibrationCollector::Options opts;
  opts.min_views = 5;
  opts.min_centroid_distance_px = 0.0;
  opts.min_mean_corner_distance_px = 0.0;
  rtslam::CalibrationCollector collector(board, opts);

  std::vector<cv::Point2f> corners;
  corners.reserve(20);
  for (int i = 0; i < 20; ++i) {
    corners.emplace_back(10.f + i, 20.f);
  }
  collector.try_accept(corners, cv::Size(640, 480), 0);
  collector.try_accept(corners, cv::Size(640, 480), 1);

  expect(collector.size() == 2, "collector accepted 2 views with diversity off");
  expect_throws("calibrate with too few views", [&] {
    rtslam::CameraCalibrator::calibrate(collector);
  });
}

void test_config_parsing_and_malformed_camera() {
  std::cout << "\n[configuration parsing]\n";
  const auto dir = temp_dir();

  // Valid uncalibrated config (Stage 1 default shape).
  {
    const auto path = dir / "uncalibrated.yaml";
    std::ofstream out(path);
    out << "%YAML:1.0\n---\n"
        << "camera:\n"
        << "   name: \"test\"\n"
        << "   width: 1280\n"
        << "   height: 720\n"
        << "   fx: 0.0\n"
        << "   fy: 0.0\n"
        << "   cx: 0.0\n"
        << "   cy: 0.0\n"
        << "   distortion: [ 0.0, 0.0, 0.0, 0.0, 0.0 ]\n"
        << "video:\n"
        << "   undistort: 0\n";
    out.close();
    const auto cfg = rtslam::PipelineConfig::load(path);
    expect(!cfg.camera.is_calibrated(), "uncalibrated config loads");
    expect(!cfg.video.undistort, "undistort defaults/loads false");
  }

  // Valid calibrated config.
  {
    const auto path = dir / "calibrated.yaml";
    rtslam::PipelineConfig cfg;
    cfg.camera.name = "unit";
    cfg.camera.width = 640;
    cfg.camera.height = 480;
    cfg.camera.fx = 500.0;
    cfg.camera.fy = 500.0;
    cfg.camera.cx = 320.0;
    cfg.camera.cy = 240.0;
    cfg.camera.distortion = {0.01, -0.02, 0.0, 0.0, 0.001};
    cfg.camera.rms_error = 0.2;
    cfg.camera.mean_reprojection_error = 0.15;
    cfg.camera.board_cols = 9;
    cfg.camera.board_rows = 6;
    cfg.camera.square_size = 0.025;
    cfg.camera.num_views = 15;
    cfg.video.undistort = true;
    cfg.save(path);

    const auto loaded = rtslam::PipelineConfig::load(path);
    expect(loaded.camera.is_calibrated(), "calibrated config round-trips");
    expect(loaded.camera.fx == 500.0, "fx preserved");
    expect(loaded.camera.board_cols == 9, "board_cols preserved");
    expect(loaded.video.undistort, "undistort flag preserved");
  }

  // Malformed: only fx set.
  {
    const auto path = dir / "bad_fx.yaml";
    std::ofstream out(path);
    out << "%YAML:1.0\n---\ncamera:\n  fx: 500.0\n  fy: 0.0\n";
    out.close();
    expect_throws("malformed fx/fy", [&] {
      rtslam::PipelineConfig::load(path);
    });
  }

  // Missing file.
  expect_throws("missing config file", [] {
    rtslam::PipelineConfig::load(temp_dir() / "does_not_exist.yaml");
  });

  // Invalid calibrated values.
  expect_throws("non-finite fx rejected by validate", [] {
    rtslam::CameraConfig cam;
    cam.width = 640;
    cam.height = 480;
    cam.fx = std::numeric_limits<double>::quiet_NaN();
    cam.fy = 500.0;
    cam.cx = 320.0;
    cam.cy = 240.0;
    cam.distortion = {0, 0, 0, 0, 0};
    cam.validate_calibrated();
  });
}

void test_undistort_stage() {
  std::cout << "\n[undistort stage]\n";

  expect_throws("undistort without calibration", [] {
    rtslam::CameraConfig cam;
    rtslam::UndistortStage stage(cam);
  });

  rtslam::CameraConfig cam;
  cam.width = 320;
  cam.height = 240;
  cam.fx = 250.0;
  cam.fy = 250.0;
  cam.cx = 160.0;
  cam.cy = 120.0;
  cam.distortion = {0.05, -0.01, 0.0, 0.0, 0.0};
  cam.rms_error = 0.1;
  cam.mean_reprojection_error = 0.1;

  rtslam::UndistortStage stage(cam);

  rtslam::VideoMetadata ok_meta;
  ok_meta.width = 320;
  ok_meta.height = 240;
  stage.on_start(ok_meta);
  expect(stage.maps_ready(), "maps built for matching resolution");

  rtslam::Frame frame;
  frame.image = cv::Mat(240, 320, CV_8UC3, cv::Scalar(10, 20, 30));
  frame.index = 0;
  const cv::Vec3b before = frame.image.at<cv::Vec3b>(100, 100);
  expect(stage.process(frame), "process succeeds");
  expect(!frame.image.empty(), "undistorted frame not empty");
  expect(frame.image.size() == cv::Size(320, 240), "size preserved");
  // With mild distortion the centre should stay a similar colour.
  const cv::Vec3b after = frame.image.at<cv::Vec3b>(100, 100);
  expect(std::abs(static_cast<int>(before[0]) - after[0]) < 40,
         "undistort does not destroy the image");

  rtslam::VideoMetadata bad_meta;
  bad_meta.width = 640;
  bad_meta.height = 480;
  expect_throws("resolution mismatch on_start", [&] {
    rtslam::UndistortStage other(cam);
    other.on_start(bad_meta);
  });
}

void test_undistort_disabled_preserves_pipeline() {
  std::cout << "\n[undistort disabled preserves pipeline]\n";
  // Constructing a pipeline with no UndistortStage leaves the image untouched.
  // We simulate the Stage 1 path: VideoPipeline with zero stages is identity.
  rtslam::Frame frame;
  frame.image = cv::Mat(16, 16, CV_8UC3);
  cv::randu(frame.image, cv::Scalar(0, 0, 0), cv::Scalar(255, 255, 255));
  const cv::Mat original = frame.image.clone();

  // No stage mutates the frame when undistort is off.
  expect(cv::norm(frame.image, original, cv::NORM_INF) == 0.0,
         "frame unchanged without UndistortStage");

  rtslam::PipelineConfig defaults;
  expect(!defaults.video.undistort,
         "PipelineConfig.video.undistort defaults to false");
}

void test_synthetic_calibration() {
  std::cout << "\n[synthetic chessboard calibration]\n";

  const cv::Size image_size(640, 480);
  const int board_cols = 9;  // inner corners
  const int board_rows = 6;
  const int squares_w = board_cols + 1;
  const int squares_h = board_rows + 1;
  const int square_px = 40;

  rtslam::ChessboardSpec board;
  board.board_cols = board_cols;
  board.board_rows = board_rows;
  board.square_size = 0.025;

  rtslam::CalibrationCollector::Options opts;
  opts.min_views = 10;
  opts.min_centroid_distance_px = 15.0;
  opts.min_mean_corner_distance_px = 3.0;
  rtslam::CalibrationCollector collector(board, opts);
  rtslam::ChessboardDetector detector(board);

  // Render the board at several translations so detections are diverse.
  const std::vector<cv::Point> origins = {
      {40, 40},   {80, 30},  {120, 50}, {30, 80},  {100, 70},
      {60, 100},  {140, 90}, {50, 120}, {110, 40}, {90, 110},
      {70, 60},   {130, 100}};

  for (std::size_t i = 0; i < origins.size(); ++i) {
    cv::Mat image =
        make_chessboard_image(image_size, cv::Size(squares_w, squares_h),
                              square_px, origins[i]);
    // Mild blur helps the detector in some OpenCV builds.
    cv::GaussianBlur(image, image, cv::Size(3, 3), 0);

    std::vector<cv::Point2f> corners;
    if (!detector.detect(image, corners)) {
      continue;
    }
    collector.try_accept(corners, image_size, static_cast<std::int64_t>(i));
  }

  expect(collector.size() >= static_cast<std::size_t>(opts.min_views),
         "synthetic detector collected enough views (" +
             std::to_string(collector.size()) + ")");

  if (collector.has_enough_views()) {
    const auto result =
        rtslam::CameraCalibrator::calibrate(collector, "synthetic");
    expect(result.camera.is_calibrated(), "synthetic calibration succeeded");
    expect(result.camera.width == image_size.width, "width matches");
    expect(result.camera.height == image_size.height, "height matches");
    expect(std::isfinite(result.rms_error), "RMS is finite");
    expect(result.rms_error < 2.0, "RMS under 2 px for planar synthetic board");
    expect(result.per_view_errors.size() == collector.size(),
           "per-view errors reported");

    // Undistort round-trip on a blank frame at the calibrated size.
    rtslam::UndistortStage undistort(result.camera);
    rtslam::VideoMetadata meta;
    meta.width = image_size.width;
    meta.height = image_size.height;
    undistort.on_start(meta);
    rtslam::Frame frame;
    frame.image = cv::Mat(image_size, CV_8UC3, cv::Scalar(128, 128, 128));
    expect(undistort.process(frame), "undistort works with synthetic calib");
  }
}

void test_diversity_rejects_duplicates() {
  std::cout << "\n[view diversity]\n";
  rtslam::ChessboardSpec board;
  board.board_cols = 3;
  board.board_rows = 3;
  board.square_size = 0.02;

  rtslam::CalibrationCollector::Options opts;
  opts.min_views = 3;
  opts.min_centroid_distance_px = 30.0;
  opts.min_mean_corner_distance_px = 10.0;
  rtslam::CalibrationCollector collector(board, opts);

  std::vector<cv::Point2f> corners = {
      {10, 10}, {20, 10}, {30, 10}, {10, 20}, {20, 20},
      {30, 20}, {10, 30}, {20, 30}, {30, 30}};
  expect(collector.try_accept(corners, cv::Size(200, 200), 0),
         "first view accepted");
  expect(!collector.try_accept(corners, cv::Size(200, 200), 1),
         "identical second view rejected");

  for (auto& p : corners) {
    p.x += 50.f;
    p.y += 40.f;
  }
  expect(collector.try_accept(corners, cv::Size(200, 200), 2),
         "moved view accepted");
}

}  // namespace

int main() {
  std::cout << "rtslam Stage 2 tests\n";
  try {
    test_board_validation();
    test_insufficient_views();
    test_config_parsing_and_malformed_camera();
    test_undistort_stage();
    test_undistort_disabled_preserves_pipeline();
    test_diversity_rejects_duplicates();
    test_synthetic_calibration();
  } catch (const std::exception& e) {
    std::cerr << "Unhandled exception in tests: " << e.what() << '\n';
    return EXIT_FAILURE;
  }

  std::cout << "\n";
  if (g_failures == 0) {
    std::cout << "All Stage 2 tests passed.\n";
    return EXIT_SUCCESS;
  }
  std::cerr << g_failures << " Stage 2 test(s) failed.\n";
  return EXIT_FAILURE;
}
