#pragma once

#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace rtslam {

/// Consecutive-frame 2D correspondences published by FeatureMatchStage for
/// downstream consumers (Stage 4 visual odometry). Cleared or fully replaced
/// on every processed frame. Tagged with exact frame indices and timestamps
/// so VO can reject missing, stale, or mismatched data.
///
/// Point order: points_prev[i] <-> points_curr[i]. When F-RANSAC ran,
/// f_inlier_mask[i] is 1 for geometric inliers and 0 otherwise.
struct FrameCorrespondences {
  bool valid = false;

  std::int64_t prev_index = -1;
  std::int64_t curr_index = -1;
  double prev_timestamp_ms = 0.0;
  double curr_timestamp_ms = 0.0;

  std::vector<cv::Point2f> points_prev;
  std::vector<cv::Point2f> points_curr;
  std::vector<float> match_distances;

  /// Keypoint indices in the previous / current frame feature sets (same length
  /// as points_*). Required for Stage 6 landmark association across frames.
  std::vector<int> indices_prev;
  std::vector<int> indices_curr;

  /// Same length as points_* when F-RANSAC was applied; empty otherwise.
  std::vector<char> f_inlier_mask;
  bool f_ransac_applied = false;

  std::size_t mutual_match_count = 0;
  std::size_t f_inlier_count = 0;

  bool was_undistorted = false;
  bool has_valid_calibration = false;

  std::string note;

  void clear() noexcept {
    *this = FrameCorrespondences{};
  }

  [[nodiscard]] std::size_t size() const noexcept {
    return points_prev.size();
  }

  [[nodiscard]] bool empty() const noexcept { return points_prev.empty(); }
};

}  // namespace rtslam
