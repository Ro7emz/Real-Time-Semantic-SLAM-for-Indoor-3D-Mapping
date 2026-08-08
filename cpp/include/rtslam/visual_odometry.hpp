#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "rtslam/frame_correspondences.hpp"
#include "rtslam/pipeline_config.hpp"
#include "rtslam/pose.hpp"

namespace rtslam {

/// Outcome of one relative-pose attempt.
struct RelativePoseResult {
  bool accepted = false;
  std::string reject_reason;

  RelativePose relative;  // only meaningful when accepted (or partially filled)

  std::size_t input_correspondences = 0;
  std::size_t essential_inliers = 0;
  std::size_t cheirality_inliers = 0;
  double inlier_ratio = 0.0;
  double median_parallax_deg = 0.0;
  double median_flow_px = 0.0;
  double rotation_deg = 0.0;
  double estimate_ms = 0.0;

  /// Unit translation direction in the previous camera frame after recoverPose
  /// (t from T_curr_prev, normalised). Diagnostic only.
  cv::Vec3d translation_direction{0.0, 0.0, 0.0};

  std::size_t homography_inliers = 0;
  bool planar_rejected = false;
};

/// Estimates T_curr_prev from calibrated Stage 3 correspondences using
/// findEssentialMat + recoverPose. Does not accumulate a trajectory.
class RelativePoseEstimator {
 public:
  explicit RelativePoseEstimator(VisualOdometryConfig config);

  /// @param K 3x3 camera matrix (CV_64F). Must be finite and calibrated.
  /// @param corr Stage 3 correspondences (prev ↔ curr). Prefer F-inliers when
  ///        the mask is present.
  [[nodiscard]] RelativePoseResult estimate(
      const cv::Mat& K, const FrameCorrespondences& corr) const;

 private:
  VisualOdometryConfig config_;
};

/// One row written to the trajectory export.
struct TrajectorySample {
  double timestamp_s = 0.0;
  std::int64_t frame_index = -1;
  double x = 0.0;
  double y = 0.0;
  double z = 0.0;
  double qw = 1.0;
  double qx = 0.0;
  double qy = 0.0;
  double qz = 0.0;
  TrackingState state = TrackingState::Initializing;
  bool pose_accepted = false;
  bool is_keyframe = false;
  std::size_t essential_inliers = 0;
  std::size_t cheirality_inliers = 0;
  double inlier_ratio = 0.0;
  double median_parallax_deg = 0.0;
  double rotation_deg = 0.0;
  std::string note;
};

/// Aggregate VO counters for a run.
struct VisualOdometryRunStats {
  std::int64_t frames = 0;
  std::int64_t pose_attempts = 0;
  std::int64_t poses_accepted = 0;
  std::int64_t poses_rejected = 0;
  std::int64_t lost_events = 0;
  std::int64_t reinitializations = 0;
  std::int64_t keyframes = 0;
  double sum_estimate_ms = 0.0;
  double sum_essential_inliers = 0.0;
  double sum_cheirality_inliers = 0.0;
  double sum_inlier_ratio = 0.0;
  double sum_parallax_deg = 0.0;
  double sum_rotation_deg = 0.0;
};

/// Selects usable 2D pairs from Stage 3 correspondences (F-inliers when
/// available, otherwise all mutual matches).
void select_correspondence_points(const FrameCorrespondences& corr,
                                  std::vector<cv::Point2f>& prev_pts,
                                  std::vector<cv::Point2f>& curr_pts);

/// Median absolute optical-flow magnitude in pixels.
[[nodiscard]] double median_flow_pixels(
    const std::vector<cv::Point2f>& prev_pts,
    const std::vector<cv::Point2f>& curr_pts);

/// Median triangulation angle (degrees) for recoverPose inliers.
[[nodiscard]] double median_parallax_degrees(
    const std::vector<cv::Point2f>& prev_pts,
    const std::vector<cv::Point2f>& curr_pts, const cv::Mat& K,
    const cv::Mat& R_curr_prev, const cv::Mat& t_curr_prev,
    const std::vector<uchar>& inlier_mask);

}  // namespace rtslam
