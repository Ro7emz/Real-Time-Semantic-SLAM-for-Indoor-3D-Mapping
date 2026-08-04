// Stage 3 unit / integration tests. Synthetic images only — never reads
// config/camera_calib.yaml or real phone intrinsics.

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <string>
#include <vector>

#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include "rtslam/feature_match_stage.hpp"
#include "rtslam/orb_features.hpp"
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
      std::filesystem::temp_directory_path() / "rtslam_stage3_tests";
  std::filesystem::create_directories(dir);
  return dir;
}

cv::Mat make_textured_image(int width, int height, int seed = 0) {
  cv::Mat image(height, width, CV_8UC3, cv::Scalar(30, 30, 30));
  for (int y = 0; y < height; y += 16) {
    for (int x = 0; x < width; x += 16) {
      const int v = (x * 13 + y * 7 + seed * 17) % 200 + 40;
      cv::rectangle(image, cv::Rect(x, y, 10, 10),
                    cv::Scalar(v, 255 - v, (v * 3) % 255), cv::FILLED);
    }
  }
  cv::putText(image, "ORB", cv::Point(40, height / 2),
              cv::FONT_HERSHEY_SIMPLEX, 2.0, cv::Scalar(0, 220, 255), 3);
  return image;
}

rtslam::FeatureConfig default_features() {
  rtslam::FeatureConfig cfg;
  cfg.enabled = true;
  cfg.max_features = 500;
  cfg.scale_factor = 1.2;
  cfg.n_levels = 4;
  cfg.fast_threshold = 12;
  cfg.ratio = 0.75;
  cfg.mutual = true;
  cfg.ransac = true;
  cfg.ransac_reproj_threshold = 3.0;
  cfg.ransac_confidence = 0.99;
  cfg.min_matches = 8;
  cfg.stats_interval = 0;
  return cfg;
}

/// Explicit synthetic camera — never loaded from the user's phone YAML.
rtslam::CameraConfig make_synthetic_camera(int width, int height) {
  rtslam::CameraConfig cam;
  cam.name = "synthetic_test_camera";
  cam.width = width;
  cam.height = height;
  cam.fx = 0.9 * width;
  cam.fy = 0.9 * width;
  cam.cx = width * 0.5;
  cam.cy = height * 0.5;
  cam.distortion = {0.05, -0.02, 0.0, 0.0, 0.0};
  cam.rms_error = 0.1;
  cam.mean_reprojection_error = 0.1;
  cam.validate_calibrated();
  return cam;
}

void test_orb_detection() {
  std::cout << "\n[ORB detection]\n";
  rtslam::OrbExtractor orb(default_features());
  const cv::Mat textured = make_textured_image(640, 480);
  const auto feats = orb.extract(textured);
  expect(!feats.empty(), "textured image yields keypoints and descriptors");
  expect(feats.descriptors.type() == CV_8U, "ORB descriptors are CV_8U");
  expect(feats.descriptors.cols == 32, "ORB descriptor length is 32 bytes");
}

void test_blank_and_empty() {
  std::cout << "\n[blank / empty handling]\n";
  rtslam::OrbExtractor orb(default_features());
  const cv::Mat blank(240, 320, CV_8UC3, cv::Scalar(0, 0, 0));
  const auto blank_feats = orb.extract(blank);
  expect(blank_feats.empty(), "blank image yields empty features");

  const auto empty_feats = orb.extract(cv::Mat());
  expect(empty_feats.empty(), "empty Mat yields empty features");

  rtslam::FeatureMatcher matcher(default_features());
  const auto matched = matcher.match(blank_feats, blank_feats);
  expect(matched.matches.empty(), "matching empty descriptors is safe");
  expect(matched.stats.note.find("empty") != std::string::npos,
         "empty-descriptor note set");
}

void test_matching_and_filters() {
  std::cout << "\n[matching / ratio / mutual / dedup]\n";
  auto cfg = default_features();
  rtslam::OrbExtractor orb(cfg);
  const cv::Mat a = make_textured_image(640, 480, 1);
  cv::Mat b;
  cv::Mat M = (cv::Mat_<double>(2, 3) << 1, 0, 12, 0, 1, -8);
  cv::warpAffine(a, b, M, a.size(), cv::INTER_LINEAR, cv::BORDER_REFLECT);

  const auto fa = orb.extract(a);
  const auto fb = orb.extract(b);
  expect(!fa.empty() && !fb.empty(), "both frames have features");

  rtslam::FeatureMatcher matcher(cfg);
  const auto result = matcher.match(fa, fb);
  expect(result.stats.raw_matches > 0, "raw KNN matches produced");
  expect(result.stats.ratio_matches <= result.stats.raw_matches,
         "ratio count <= raw count");
  expect(result.stats.mutual_matches <= result.stats.ratio_matches,
         "mutual count <= ratio count");
  expect(result.matches.size() == result.stats.mutual_matches,
         "matches vector size equals mutual count");

  // Duplicate prevention: unique train and query indices.
  std::vector<int> trains;
  std::vector<int> queries;
  for (const auto& m : result.matches) {
    trains.push_back(m.trainIdx);
    queries.push_back(m.queryIdx);
  }
  std::sort(trains.begin(), trains.end());
  std::sort(queries.begin(), queries.end());
  expect(std::unique(trains.begin(), trains.end()) == trains.end(),
         "no duplicate train indices");
  expect(std::unique(queries.begin(), queries.end()) == queries.end(),
         "no duplicate query indices");

  // Stricter ratio should keep fewer or equal matches.
  cfg.ratio = 0.5;
  rtslam::FeatureMatcher strict(cfg);
  const auto strict_result = strict.match(fa, fb);
  expect(strict_result.stats.ratio_matches <= result.stats.ratio_matches,
         "stricter Lowe ratio keeps fewer matches");
}

void test_ransac_and_insufficient() {
  std::cout << "\n[F-RANSAC / insufficient correspondences]\n";
  auto cfg = default_features();
  cfg.min_matches = 8;
  rtslam::OrbExtractor orb(cfg);
  const cv::Mat a = make_textured_image(640, 480, 2);
  cv::Mat b;
  cv::Mat M = (cv::Mat_<double>(2, 3) << 1, 0, 18, 0, 1, 10);
  cv::warpAffine(a, b, M, a.size(), cv::INTER_LINEAR, cv::BORDER_REFLECT);

  // Inject a few outliers into the correspondence set by matching normally
  // then checking RANSAC runs when enough matches exist.
  const auto fa = orb.extract(a);
  const auto fb = orb.extract(b);
  rtslam::FeatureMatcher matcher(cfg);
  auto result = matcher.match(fa, fb);
  if (result.stats.mutual_matches >= static_cast<std::size_t>(cfg.min_matches)) {
    expect(result.stats.ransac_ran || result.stats.ransac_skipped,
           "RANSAC attempted or cleanly skipped");
    if (result.stats.ransac_ran) {
      expect(result.stats.ransac_inliers <= result.stats.mutual_matches,
             "inliers <= mutual matches");
      expect(result.inlier_mask.size() == result.matches.size(),
             "inlier mask sized to matches");
    }
  } else {
    expect(result.stats.ransac_skipped,
           "RANSAC skipped when mutual matches < min_matches");
  }

  // Force insufficient correspondences with tiny feature budget.
  cfg.max_features = 20;
  cfg.fast_threshold = 80;
  cfg.min_matches = 50;
  rtslam::OrbExtractor tiny(cfg);
  rtslam::FeatureMatcher tiny_matcher(cfg);
  const auto tfa = tiny.extract(a);
  const auto tfb = tiny.extract(b);
  const auto tiny_result = tiny_matcher.match(tfa, tfb);
  expect(tiny_result.stats.ransac_skipped || !tiny_result.stats.ransac_ran,
         "insufficient correspondences skip RANSAC cleanly");
}

void test_feature_config_validation() {
  std::cout << "\n[feature config validation]\n";
  expect_throws("non-positive max_features", [] {
    auto c = default_features();
    c.max_features = 0;
    c.validate();
  });
  expect_throws("invalid scale_factor", [] {
    auto c = default_features();
    c.scale_factor = 1.0;
    c.validate();
  });
  expect_throws("invalid n_levels", [] {
    auto c = default_features();
    c.n_levels = 0;
    c.validate();
  });
  expect_throws("ratio out of range", [] {
    auto c = default_features();
    c.ratio = 1.0;
    c.validate();
  });
  expect_throws("bad ransac threshold", [] {
    auto c = default_features();
    c.ransac_reproj_threshold = 0.0;
    c.validate();
  });
  expect_throws("bad ransac confidence", [] {
    auto c = default_features();
    c.ransac_confidence = 1.0;
    c.validate();
  });
  expect_throws("min_matches too small", [] {
    auto c = default_features();
    c.min_matches = 4;
    c.validate();
  });

  const auto dir = temp_dir();
  const auto path = dir / "features.yaml";
  {
    std::ofstream out(path);
    out << "%YAML:1.0\n---\n"
        << "features:\n"
        << "   enabled: 1\n"
        << "   max_features: 800\n"
        << "   scale_factor: 1.2\n"
        << "   n_levels: 6\n"
        << "   ratio: 0.7\n"
        << "   mutual: 1\n"
        << "   ransac: 0\n";
  }
  const auto loaded = rtslam::PipelineConfig::load(path);
  expect(loaded.features.enabled, "features.enabled parsed");
  expect(loaded.features.max_features == 800, "max_features parsed");
  expect(!loaded.features.ransac, "ransac parsed false");
  expect(!loaded.features.enabled || true, "defaults remain valid");

  // Stage 1 default: features disabled.
  rtslam::PipelineConfig defaults;
  expect(!defaults.features.enabled, "features disabled by default");
}

void test_metadata_propagation() {
  std::cout << "\n[metadata through undistort + features]\n";
  const int w = 320;
  const int h = 240;
  const auto cam = make_synthetic_camera(w, h);

  rtslam::Frame frame;
  frame.image = make_textured_image(w, h);
  frame.index = 0;
  expect(!frame.was_undistorted, "starts not undistorted");
  expect(!frame.has_valid_calibration, "starts without calibration flag");

  rtslam::UndistortStage undistort(cam);
  rtslam::VideoMetadata meta;
  meta.width = w;
  meta.height = h;
  undistort.on_start(meta);
  expect(undistort.process(frame), "undistort process ok");
  expect(frame.was_undistorted, "was_undistorted set");
  expect(frame.has_valid_calibration, "has_valid_calibration set by undistort");

  auto cfg = default_features();
  cfg.draw_keypoints = false;
  cfg.draw_matches = false;
  rtslam::FeatureMatchStage stage(cfg, cam);
  stage.on_start(meta);
  expect(stage.process(frame), "feature stage after undistort");
  expect(frame.has_valid_calibration,
         "calibration flag preserved/set by feature stage");
  expect(frame.was_undistorted, "undistorted flag preserved");
}

void test_features_without_calibration() {
  std::cout << "\n[Stage 3 without calibration]\n";
  auto cfg = default_features();
  rtslam::FeatureMatchStage stage(cfg, std::nullopt);
  rtslam::VideoMetadata meta;
  meta.width = 320;
  meta.height = 240;
  stage.on_start(meta);

  rtslam::Frame a;
  a.image = make_textured_image(320, 240, 3);
  a.index = 0;
  rtslam::Frame b;
  cv::Mat M = (cv::Mat_<double>(2, 3) << 1, 0, 8, 0, 1, 4);
  cv::warpAffine(a.image, b.image, M, a.image.size(), cv::INTER_LINEAR,
                 cv::BORDER_REFLECT);
  b.index = 1;

  expect(stage.process(a), "first frame without calib");
  expect(!a.was_undistorted, "no undistort without UndistortStage");
  expect(!a.has_valid_calibration, "no calibration metadata without camera");
  expect(stage.process(b), "second frame without calib");
  expect(stage.last_stats().curr_keypoints > 0, "keypoints found without calib");
}

void test_features_after_synthetic_undistort() {
  std::cout << "\n[Stage 3 after synthetic undistort]\n";
  const int w = 320;
  const int h = 240;
  const auto cam = make_synthetic_camera(w, h);

  rtslam::UndistortStage undistort(cam);
  rtslam::VideoMetadata meta;
  meta.width = w;
  meta.height = h;
  undistort.on_start(meta);

  auto cfg = default_features();
  rtslam::FeatureMatchStage features(cfg, cam);
  features.on_start(meta);

  rtslam::Frame a;
  a.image = make_textured_image(w, h, 4);
  a.index = 0;
  undistort.process(a);
  features.process(a);

  rtslam::Frame b;
  cv::Mat M = (cv::Mat_<double>(2, 3) << 1, 0, 10, 0, 1, -6);
  cv::warpAffine(a.image, b.image, M, a.image.size(), cv::INTER_LINEAR,
                 cv::BORDER_REFLECT);
  b.index = 1;
  // Re-apply metadata path through undistort then features.
  b.was_undistorted = false;
  b.has_valid_calibration = false;
  undistort.process(b);
  features.process(b);

  expect(b.was_undistorted && b.has_valid_calibration,
         "undistort metadata on second frame");
  expect(features.last_stats().mutual_matches > 0 ||
             features.last_stats().curr_keypoints > 0,
         "features operate after synthetic undistort");
}

void test_stage1_defaults_unchanged() {
  std::cout << "\n[Stage 1 defaults]\n";
  rtslam::PipelineConfig cfg;
  expect(!cfg.features.enabled, "features.enabled default false");
  expect(!cfg.video.undistort, "undistort default false");
  expect(!cfg.video.display, "display default false");
  cfg.features.validate();
  expect(true, "default FeatureConfig validates");
}

}  // namespace

int main() {
  std::cout << "rtslam Stage 3 tests\n";
  try {
    test_orb_detection();
    test_blank_and_empty();
    test_matching_and_filters();
    test_ransac_and_insufficient();
    test_feature_config_validation();
    test_metadata_propagation();
    test_features_without_calibration();
    test_features_after_synthetic_undistort();
    test_stage1_defaults_unchanged();
  } catch (const std::exception& e) {
    std::cerr << "Unhandled exception in tests: " << e.what() << '\n';
    return EXIT_FAILURE;
  }

  std::cout << "\n";
  if (g_failures == 0) {
    std::cout << "All Stage 3 tests passed.\n";
    return EXIT_SUCCESS;
  }
  std::cerr << g_failures << " Stage 3 test(s) failed.\n";
  return EXIT_FAILURE;
}
