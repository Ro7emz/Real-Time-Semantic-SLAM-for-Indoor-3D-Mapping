// Stage 7 unit / smoke tests. Synthetic images and cameras only — never reads
// config/camera_calib.yaml or personal data.

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include "rtslam/loop_closure.hpp"
#include "rtslam/orb_features.hpp"
#include "rtslam/pipeline_config.hpp"
#include "rtslam/pose.hpp"

namespace {

int g_failures = 0;

void expect(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n' << std::flush;
    ++g_failures;
  } else {
    std::cout << "  ok  " << message << '\n' << std::flush;
  }
}

rtslam::CameraConfig make_camera() {
  rtslam::CameraConfig cam;
  cam.name = "synthetic_stage7";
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

rtslam::FeatureConfig make_features() {
  rtslam::FeatureConfig cfg;
  cfg.enabled = true;
  cfg.max_features = 800;
  cfg.n_levels = 4;
  cfg.scale_factor = 1.2;
  cfg.fast_threshold = 12;
  cfg.ratio = 0.75;
  cfg.mutual = true;
  cfg.ransac = false;
  cfg.min_matches = 8;
  cfg.stats_interval = 0;
  cfg.validate();
  return cfg;
}

rtslam::LoopClosureConfig make_loop_cfg() {
  rtslam::LoopClosureConfig cfg;
  cfg.enabled = true;
  cfg.min_keyframe_separation = 3;
  cfg.min_descriptor_matches = 15;
  cfg.min_geometric_inliers = 12;
  cfg.min_inlier_ratio = 0.25;
  cfg.max_candidates_to_verify = 5;
  cfg.prefer_essential = true;
  cfg.stats_interval = 0;
  cfg.validate();
  return cfg;
}

cv::Mat make_textured(int seed) {
  cv::Mat image(480, 640, CV_8UC3, cv::Scalar(25, 25, 25));
  for (int y = 0; y < 480; y += 16) {
    for (int x = 0; x < 640; x += 16) {
      const int v = (x * 11 + y * 17 + seed * 23) % 200 + 40;
      cv::rectangle(image, cv::Rect(x, y, 12, 12),
                    cv::Scalar(v, 255 - v, (v * 5) % 255), cv::FILLED);
    }
  }
  cv::putText(image, "LOOP" + std::to_string(seed), cv::Point(40, 240),
              cv::FONT_HERSHEY_SIMPLEX, 2.0, cv::Scalar(0, 220, 255), 3);
  return image;
}

/// Same place, small translation so E/F are not pure-identity degenerate.
cv::Mat make_revisit(const cv::Mat& base, double dx = 6.0, double dy = 3.0) {
  cv::Mat out;
  cv::Mat M = (cv::Mat_<double>(2, 3) << 1.0, 0.0, dx, 0.0, 1.0, dy);
  cv::warpAffine(base, out, M, base.size(), cv::INTER_LINEAR,
                 cv::BORDER_REFLECT101);
  return out;
}

/// Structurally different from make_textured (circles + noise, no grid).
cv::Mat make_unrelated(int seed) {
  cv::Mat image(480, 640, CV_8UC3, cv::Scalar(180, 40, 40));
  cv::RNG rng(static_cast<uint64_t>(seed) * 9973ull + 17ull);
  for (int i = 0; i < 40; ++i) {
    const int x = rng.uniform(20, 620);
    const int y = rng.uniform(20, 460);
    const int r = rng.uniform(8, 40);
    cv::circle(image, cv::Point(x, y), r,
               cv::Scalar(rng.uniform(0, 255), rng.uniform(0, 255),
                          rng.uniform(0, 255)),
               cv::FILLED);
  }
  cv::Mat noise(480, 640, CV_8UC3);
  rng.fill(noise, cv::RNG::UNIFORM, 0, 60);
  cv::add(image, noise, image);
  return image;
}

rtslam::LoopKeyframe make_kf(std::int64_t frame_index, const cv::Mat& image,
                             const rtslam::OrbExtractor& orb,
                             double tx = 0.0) {
  rtslam::LoopKeyframe kf;
  kf.frame_index = frame_index;
  kf.timestamp_ms = static_cast<double>(frame_index) * 33.0;
  kf.pose = rtslam::CameraPose::identity();
  kf.pose.t_world_camera = (cv::Mat_<double>(3, 1) << tx, 0.0, 0.0);
  kf.features = orb.extract(image);
  return kf;
}

void test_neighbor_exclusion() {
  std::cout << "\n[neighbor keyframe exclusion]\n" << std::flush;
  const auto cam = make_camera();
  const auto feats = make_features();
  auto loop_cfg = make_loop_cfg();
  loop_cfg.min_keyframe_separation = 5;
  rtslam::OrbExtractor orb(feats);
  rtslam::LoopKeyframeDatabase db;
  const cv::Mat img = make_textured(1);
  for (int i = 0; i < 6; ++i) {
    db.add(make_kf(i, img, orb, i * 0.1));
  }
  expect(db.size() == 6, "database has 6 keyframes");

  rtslam::LoopClosureDetector det(loop_cfg, feats, cam);
  rtslam::LoopDetectionStats st;
  auto query = make_kf(6, img, orb, 0.6);
  auto result = det.detect(query, db, &st);
  expect(st.candidates_considered <= 2,
         "recent neighbors excluded by min separation");
  expect(result.has_value() || st.candidates_considered > 0,
         "older candidates considered or loop found");
}

void test_repeated_view_detection() {
  std::cout << "\n[repeated synthetic view detection]\n" << std::flush;
  const auto cam = make_camera();
  const auto feats = make_features();
  auto loop_cfg = make_loop_cfg();
  loop_cfg.min_keyframe_separation = 3;
  loop_cfg.min_descriptor_matches = 12;
  loop_cfg.min_geometric_inliers = 10;
  rtslam::OrbExtractor orb(feats);

  const cv::Mat place_a = make_textured(7);
  const cv::Mat place_b = make_textured(99);
  const cv::Mat place_a_revisit = make_revisit(place_a);

  rtslam::LoopKeyframeDatabase db;
  db.add(make_kf(0, place_a, orb, 0.0));
  db.add(make_kf(1, place_b, orb, 1.0));
  db.add(make_kf(2, place_b, orb, 1.2));
  db.add(make_kf(3, place_b, orb, 1.4));

  rtslam::LoopClosureDetector det(loop_cfg, feats, cam);
  rtslam::LoopDetectionStats st;
  auto query = make_kf(4, place_a_revisit, orb, 0.05);
  auto result = det.detect(query, db, &st);
  expect(result.has_value(), "revisited place A detected as loop");
  if (result) {
    expect(result->match_frame_index == 0, "matched historical frame 0");
    expect(result->geometric_inliers >= 10, "enough geometric inliers");
    expect(result->method == "essential" || result->method == "fundamental",
           "verification method set");
  }
}

void test_unrelated_rejection() {
  std::cout << "\n[unrelated keyframe rejection]\n" << std::flush;
  const auto cam = make_camera();
  const auto feats = make_features();
  auto loop_cfg = make_loop_cfg();
  loop_cfg.min_keyframe_separation = 2;
  loop_cfg.min_descriptor_matches = 25;
  loop_cfg.min_geometric_inliers = 20;
  loop_cfg.min_inlier_ratio = 0.4;
  rtslam::OrbExtractor orb(feats);

  rtslam::LoopKeyframeDatabase db;
  db.add(make_kf(0, make_textured(1), orb));
  db.add(make_kf(1, make_textured(2), orb));
  db.add(make_kf(2, make_textured(3), orb));

  rtslam::LoopClosureDetector det(loop_cfg, feats, cam);
  rtslam::LoopDetectionStats st;
  auto query = make_kf(3, make_unrelated(200), orb);
  auto result = det.detect(query, db, &st);
  if (result) {
    std::cerr << "  unexpected loop: matches=" << result->descriptor_matches
              << " inliers=" << result->geometric_inliers
              << " method=" << result->method << '\n';
  }
  expect(!result.has_value(), "unrelated view does not accept a loop");
}

void test_duplicate_prevention() {
  std::cout << "\n[duplicate loop constraint prevention]\n" << std::flush;
  rtslam::LoopConstraintStore store;
  rtslam::LoopConstraint a;
  a.query_keyframe_id = 10;
  a.match_keyframe_id = 2;
  a.query_frame_index = 100;
  a.match_frame_index = 20;
  a.descriptor_matches = 40;
  a.geometric_inliers = 25;
  a.method = "essential";
  expect(store.try_add(a), "first constraint accepted");
  expect(store.size() == 1, "store size 1");

  rtslam::LoopConstraint b = a;
  b.query_keyframe_id = 2;
  b.match_keyframe_id = 10;
  expect(!store.try_add(b), "duplicate pair (order-independent) rejected");
  expect(store.size() == 1, "store still size 1");

  rtslam::LoopConstraint c = a;
  c.query_keyframe_id = 11;
  c.match_keyframe_id = 2;
  expect(store.try_add(c), "different pair accepted");
  expect(store.size() == 2, "store size 2");
}

void test_geometry_failure_path() {
  std::cout << "\n[geometric verification failure]\n" << std::flush;
  const auto cam = make_camera();
  const auto feats = make_features();
  auto loop_cfg = make_loop_cfg();
  loop_cfg.min_descriptor_matches = 8;
  loop_cfg.min_geometric_inliers = 200;
  loop_cfg.min_keyframe_separation = 1;
  rtslam::OrbExtractor orb(feats);
  rtslam::LoopKeyframeDatabase db;
  db.add(make_kf(0, make_textured(5), orb));
  db.add(make_kf(1, make_revisit(make_textured(5)), orb));

  rtslam::LoopClosureDetector det(loop_cfg, feats, cam);
  rtslam::LoopDetectionStats st;
  auto result =
      det.detect(make_kf(2, make_revisit(make_textured(5), 4.0, 2.0), orb), db,
                 &st);
  expect(!result.has_value(), "fails when geometric inlier bar is unreachable");
  expect(st.candidates_matched > 0 || st.candidates_considered > 0,
         "candidates were evaluated");
}

void test_config_validation() {
  std::cout << "\n[loop config validation]\n" << std::flush;
  auto cfg = make_loop_cfg();
  cfg.validate();
  expect(true, "default loop config validates");
  try {
    auto bad = cfg;
    bad.min_keyframe_separation = 0;
    bad.validate();
    std::cerr << "FAIL: expected throw on min_keyframe_separation\n";
    ++g_failures;
  } catch (const std::exception&) {
    std::cout << "  ok  throws on bad min_keyframe_separation\n" << std::flush;
  }
}

void test_synthetic_loop_smoke_sequence() {
  std::cout << "\n[synthetic loop smoke sequence]\n" << std::flush;
  const auto cam = make_camera();
  const auto feats = make_features();
  auto loop_cfg = make_loop_cfg();
  loop_cfg.min_keyframe_separation = 4;
  loop_cfg.min_descriptor_matches = 12;
  loop_cfg.min_geometric_inliers = 10;
  rtslam::OrbExtractor orb(feats);
  rtslam::LoopClosureDetector det(loop_cfg, feats, cam);
  rtslam::LoopKeyframeDatabase db;
  rtslam::LoopConstraintStore store;

  const cv::Mat A = make_textured(42);
  const cv::Mat B = make_textured(77);
  const cv::Mat C = make_textured(88);
  const cv::Mat A_again = make_revisit(A, 5.0, -4.0);

  std::vector<cv::Mat> sequence = {A, B, C, B, C, B, C, A_again};
  int accepted = 0;
  for (std::size_t i = 0; i < sequence.size(); ++i) {
    auto kf = make_kf(static_cast<std::int64_t>(i), sequence[i], orb,
                      static_cast<double>(i) * 0.2);
    rtslam::LoopDetectionStats st;
    auto found = det.detect(kf, db, &st);
    const std::int64_t id = db.add(std::move(kf));
    if (found) {
      found->query_keyframe_id = id;
      if (store.try_add(*found)) {
        ++accepted;
      }
    }
  }

  expect(db.size() == sequence.size(), "all sequence keyframes stored");
  expect(accepted >= 1, "at least one loop accepted on revisit of A");
  if (!store.constraints().empty()) {
    const auto& lc = store.constraints().front();
    expect(lc.match_frame_index == 0, "loop links back to first A view");
    std::cout << "  smoke stats: matches=" << lc.descriptor_matches
              << " inliers=" << lc.geometric_inliers
              << " method=" << lc.method << '\n'
              << std::flush;
  }
}

}  // namespace

int main() {
  std::cout << "Stage 7 tests (synthetic data only)\n" << std::flush;
  try {
    test_neighbor_exclusion();
    test_repeated_view_detection();
    test_unrelated_rejection();
    test_duplicate_prevention();
    test_geometry_failure_path();
    test_config_validation();
    test_synthetic_loop_smoke_sequence();
  } catch (const cv::Exception& e) {
    std::cerr << "OpenCV exception: " << e.what() << '\n';
    return EXIT_FAILURE;
  } catch (const std::exception& e) {
    std::cerr << "exception: " << e.what() << '\n';
    return EXIT_FAILURE;
  }

  if (g_failures == 0) {
    std::cout << "\nAll stage7 tests passed.\n" << std::flush;
    return EXIT_SUCCESS;
  }
  std::cerr << "\n" << g_failures << " stage7 test(s) failed.\n";
  return EXIT_FAILURE;
}
