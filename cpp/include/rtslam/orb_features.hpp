#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>

#include "rtslam/pipeline_config.hpp"

namespace rtslam {

/// Keypoints and ORB descriptors for one frame.
struct FrameFeatures {
  std::vector<cv::KeyPoint> keypoints;
  cv::Mat descriptors;  // CV_8U, rows = keypoints, cols = 32 for ORB

  [[nodiscard]] bool empty() const noexcept {
    return keypoints.empty() || descriptors.empty();
  }

  [[nodiscard]] std::size_t size() const noexcept { return keypoints.size(); }
};

/// Statistics for one consecutive-frame matching step.
struct FeatureMatchStats {
  std::size_t prev_keypoints = 0;
  std::size_t curr_keypoints = 0;
  std::size_t raw_matches = 0;
  std::size_t ratio_matches = 0;
  std::size_t mutual_matches = 0;
  std::size_t ransac_inliers = 0;
  double inlier_ratio = 0.0;
  double detect_ms = 0.0;
  double match_ms = 0.0;
  bool ransac_ran = false;
  bool ransac_skipped = false;
  std::string note;
};

/// Correspondences between the previous (train) and current (query) frame.
struct FeatureMatches {
  std::vector<cv::DMatch> matches;
  std::vector<char> inlier_mask;  // 1 = inlier / kept, 0 = rejected by RANSAC
  FeatureMatchStats stats;
};

/// Detects ORB keypoints and computes binary descriptors.
class OrbExtractor {
 public:
  explicit OrbExtractor(const FeatureConfig& config);

  /// Detects on a BGR or gray image. Blank images yield empty features.
  FrameFeatures extract(const cv::Mat& image) const;

 private:
  cv::Ptr<cv::ORB> orb_;
};

/// Matches consecutive ORB descriptors with Hamming distance.
class FeatureMatcher {
 public:
  explicit FeatureMatcher(const FeatureConfig& config);

  /// Matches query (current) against train (previous).
  /// Empty descriptors produce an empty result with zero counts.
  FeatureMatches match(const FrameFeatures& prev,
                       const FrameFeatures& curr) const;

  /// Applies fundamental-matrix RANSAC to filter geometric outliers.
  /// Skips cleanly when there are fewer than min_matches correspondences.
  /// Does not estimate pose and does not use camera intrinsics.
  void apply_fundamental_ransac(const FrameFeatures& prev,
                                const FrameFeatures& curr,
                                FeatureMatches& result) const;

 private:
  FeatureConfig config_;
  cv::BFMatcher matcher_;
};

/// Draws keypoints and/or match lines onto a BGR image (in place).
void draw_feature_overlay(cv::Mat& bgr, const FrameFeatures& prev,
                          const FrameFeatures& curr,
                          const FeatureMatches& matches, bool draw_keypoints,
                          bool draw_matches, const FeatureMatchStats& stats);

}  // namespace rtslam
