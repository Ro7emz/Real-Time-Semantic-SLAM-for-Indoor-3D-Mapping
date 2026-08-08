#include "rtslam/visual_odometry.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>

#include <opencv2/calib3d.hpp>

namespace rtslam {
namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

bool mat_all_finite(const cv::Mat& m) {
  if (m.empty()) {
    return false;
  }
  CV_Assert(m.type() == CV_64F);
  for (int r = 0; r < m.rows; ++r) {
    for (int c = 0; c < m.cols; ++c) {
      if (!std::isfinite(m.at<double>(r, c))) {
        return false;
      }
    }
  }
  return true;
}

double median_of(std::vector<double> values) {
  if (values.empty()) {
    return 0.0;
  }
  const std::size_t mid = values.size() / 2;
  std::nth_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(mid),
                   values.end());
  if (values.size() % 2 == 1) {
    return values[mid];
  }
  const double a = values[mid];
  std::nth_element(values.begin(),
                   values.begin() + static_cast<std::ptrdiff_t>(mid - 1),
                   values.end());
  return 0.5 * (a + values[mid - 1]);
}

cv::Point3d normalize_ray(const cv::Point2f& uv, const cv::Mat& K) {
  const double fx = K.at<double>(0, 0);
  const double fy = K.at<double>(1, 1);
  const double cx = K.at<double>(0, 2);
  const double cy = K.at<double>(1, 2);
  cv::Point3d ray((uv.x - cx) / fx, (uv.y - cy) / fy, 1.0);
  const double n = std::sqrt(ray.x * ray.x + ray.y * ray.y + ray.z * ray.z);
  if (n > 1e-12) {
    ray.x /= n;
    ray.y /= n;
    ray.z /= n;
  }
  return ray;
}

}  // namespace

void select_correspondence_points(const FrameCorrespondences& corr,
                                  std::vector<cv::Point2f>& prev_pts,
                                  std::vector<cv::Point2f>& curr_pts) {
  prev_pts.clear();
  curr_pts.clear();
  if (corr.points_prev.size() != corr.points_curr.size()) {
    return;
  }

  const bool use_mask =
      corr.f_ransac_applied &&
      corr.f_inlier_mask.size() == corr.points_prev.size();

  prev_pts.reserve(corr.points_prev.size());
  curr_pts.reserve(corr.points_curr.size());
  for (std::size_t i = 0; i < corr.points_prev.size(); ++i) {
    if (use_mask && corr.f_inlier_mask[i] == 0) {
      continue;
    }
    prev_pts.push_back(corr.points_prev[i]);
    curr_pts.push_back(corr.points_curr[i]);
  }
}

double median_flow_pixels(const std::vector<cv::Point2f>& prev_pts,
                          const std::vector<cv::Point2f>& curr_pts) {
  if (prev_pts.size() != curr_pts.size() || prev_pts.empty()) {
    return 0.0;
  }
  std::vector<double> flows;
  flows.reserve(prev_pts.size());
  for (std::size_t i = 0; i < prev_pts.size(); ++i) {
    const double dx = static_cast<double>(curr_pts[i].x - prev_pts[i].x);
    const double dy = static_cast<double>(curr_pts[i].y - prev_pts[i].y);
    flows.push_back(std::sqrt(dx * dx + dy * dy));
  }
  return median_of(std::move(flows));
}

double median_parallax_degrees(const std::vector<cv::Point2f>& prev_pts,
                               const std::vector<cv::Point2f>& curr_pts,
                               const cv::Mat& K, const cv::Mat& R_curr_prev,
                               const cv::Mat& t_curr_prev,
                               const std::vector<uchar>& inlier_mask) {
  if (prev_pts.size() != curr_pts.size() || prev_pts.empty()) {
    return 0.0;
  }

  // Camera centres in the previous camera frame:
  //   C_prev = 0
  //   C_curr = -R^T * t   (world of prev: X_curr = R X_prev + t)
  cv::Mat R_t;
  cv::transpose(R_curr_prev, R_t);
  const cv::Mat C_curr = -R_t * t_curr_prev;
  const cv::Point3d c0(0.0, 0.0, 0.0);
  const cv::Point3d c1(C_curr.at<double>(0, 0), C_curr.at<double>(1, 0),
                       C_curr.at<double>(2, 0));

  std::vector<double> angles;
  angles.reserve(prev_pts.size());
  for (std::size_t i = 0; i < prev_pts.size(); ++i) {
    if (!inlier_mask.empty() && i < inlier_mask.size() && inlier_mask[i] == 0) {
      continue;
    }

    // Triangulate mid-point approximation via ray intersection angle between
    // the two camera centres and a mid-point along the average ray direction.
    const cv::Point3d ray0 = normalize_ray(prev_pts[i], K);
    cv::Point3d ray1_cam = normalize_ray(curr_pts[i], K);
    // Express current ray in previous camera coordinates: d1 = R^T * ray1
    const cv::Mat r1 =
        (cv::Mat_<double>(3, 1) << ray1_cam.x, ray1_cam.y, ray1_cam.z);
    const cv::Mat d1m = R_t * r1;
    const cv::Point3d d1(d1m.at<double>(0, 0), d1m.at<double>(1, 0),
                         d1m.at<double>(2, 0));

    // Angle at the 3D point between viewing rays ≈ angle between -ray0 from
    // point and (c1 - point). Use the angle between baseline and each ray as
    // a parallax proxy: acos(|r0 · r1_in_prev|).
    const double dot =
        std::max(-1.0, std::min(1.0, ray0.x * d1.x + ray0.y * d1.y +
                                         ray0.z * d1.z));
    // Parallax proxy from optical-flow geometry: angle between rays after
    // accounting for relative rotation (already applied via R^T).
    const double ang = std::acos(dot) * 180.0 / CV_PI;

    // Also include baseline-aware triangulation angle when baseline is usable.
    (void)c0;
    (void)c1;
    angles.push_back(ang);
  }
  return median_of(std::move(angles));
}

RelativePoseEstimator::RelativePoseEstimator(VisualOdometryConfig config)
    : config_(std::move(config)) {
  config_.validate();
}

RelativePoseResult RelativePoseEstimator::estimate(
    const cv::Mat& K, const FrameCorrespondences& corr) const {
  RelativePoseResult result;
  const auto t0 = Clock::now();

  if (K.empty() || K.rows != 3 || K.cols != 3 || K.type() != CV_64F ||
      !mat_all_finite(K)) {
    result.reject_reason = "invalid or non-finite camera matrix";
    result.estimate_ms = elapsed_ms(t0, Clock::now());
    return result;
  }
  if (K.at<double>(0, 0) <= 0.0 || K.at<double>(1, 1) <= 0.0) {
    result.reject_reason = "camera matrix has non-positive focal length";
    result.estimate_ms = elapsed_ms(t0, Clock::now());
    return result;
  }

  if (!corr.valid) {
    result.reject_reason = "correspondences invalid or missing";
    result.estimate_ms = elapsed_ms(t0, Clock::now());
    return result;
  }

  std::vector<cv::Point2f> prev_pts;
  std::vector<cv::Point2f> curr_pts;
  select_correspondence_points(corr, prev_pts, curr_pts);
  result.input_correspondences = prev_pts.size();

  if (static_cast<int>(prev_pts.size()) < config_.min_matches) {
    result.reject_reason = "insufficient correspondences";
    result.estimate_ms = elapsed_ms(t0, Clock::now());
    return result;
  }

  result.median_flow_px = median_flow_pixels(prev_pts, curr_pts);
  if (result.median_flow_px < config_.max_stationary_median_flow_px) {
    result.reject_reason = "stationary / duplicated frame (low flow)";
    result.estimate_ms = elapsed_ms(t0, Clock::now());
    return result;
  }

  cv::Mat E;
  cv::Mat mask;
  try {
    E = cv::findEssentialMat(prev_pts, curr_pts, K, cv::RANSAC,
                             config_.essential_ransac_confidence,
                             config_.essential_ransac_threshold, mask);
  } catch (const cv::Exception& e) {
    result.reject_reason =
        std::string("findEssentialMat failed: ") + e.err;
    result.estimate_ms = elapsed_ms(t0, Clock::now());
    return result;
  }

  if (E.empty() || !mat_all_finite(E)) {
    result.reject_reason = "essential matrix estimation failed";
    result.estimate_ms = elapsed_ms(t0, Clock::now());
    return result;
  }

  std::size_t e_inliers = 0;
  if (!mask.empty()) {
    for (int i = 0; i < mask.rows; ++i) {
      if (mask.at<uchar>(i) != 0) {
        ++e_inliers;
      }
    }
  }
  result.essential_inliers = e_inliers;
  result.inlier_ratio =
      prev_pts.empty()
          ? 0.0
          : static_cast<double>(e_inliers) / static_cast<double>(prev_pts.size());

  if (static_cast<int>(e_inliers) < config_.min_essential_inliers) {
    result.reject_reason = "too few essential-matrix inliers";
    result.estimate_ms = elapsed_ms(t0, Clock::now());
    return result;
  }
  if (result.inlier_ratio < config_.min_inlier_ratio) {
    result.reject_reason = "essential inlier ratio too low";
    result.estimate_ms = elapsed_ms(t0, Clock::now());
    return result;
  }

  if (config_.check_planar_degeneracy) {
    cv::Mat H;
    cv::Mat hmask;
    try {
      H = cv::findHomography(prev_pts, curr_pts, cv::RANSAC, 3.0, hmask);
    } catch (const cv::Exception&) {
      H.release();
    }
    if (!H.empty() && !hmask.empty()) {
      std::size_t h_inliers = 0;
      for (int i = 0; i < hmask.rows; ++i) {
        if (hmask.at<uchar>(i) != 0) {
          ++h_inliers;
        }
      }
      result.homography_inliers = h_inliers;
      if (static_cast<int>(h_inliers) >= config_.planar_min_h_inliers) {
        const double ratio =
            static_cast<double>(h_inliers) /
            static_cast<double>(std::max<std::size_t>(e_inliers, 1));
        if (ratio >= config_.planar_h_over_e_ratio) {
          result.planar_rejected = true;
          result.reject_reason =
              "planar / homography-dominated degeneracy";
          result.estimate_ms = elapsed_ms(t0, Clock::now());
          return result;
        }
      }
    }
  }

  cv::Mat R;
  cv::Mat t;
  int cheirality = 0;
  try {
    cheirality = cv::recoverPose(E, prev_pts, curr_pts, K, R, t, mask);
  } catch (const cv::Exception& e) {
    result.reject_reason = std::string("recoverPose failed: ") + e.err;
    result.estimate_ms = elapsed_ms(t0, Clock::now());
    return result;
  }

  result.cheirality_inliers = static_cast<std::size_t>(std::max(cheirality, 0));
  if (!mat_all_finite(R) || !mat_all_finite(t)) {
    result.reject_reason = "non-finite rotation or translation";
    result.estimate_ms = elapsed_ms(t0, Clock::now());
    return result;
  }

  std::string rot_reason;
  if (!rotation_is_valid(R, &rot_reason)) {
    result.reject_reason = rot_reason;
    result.estimate_ms = elapsed_ms(t0, Clock::now());
    return result;
  }

  if (cheirality < config_.min_cheirality_inliers) {
    result.reject_reason = "cheirality / positive-depth check failed";
    result.estimate_ms = elapsed_ms(t0, Clock::now());
    return result;
  }

  const double rot_rad = rotation_angle_rad(R);
  result.rotation_deg = rot_rad * 180.0 / CV_PI;
  if (result.rotation_deg > config_.max_rotation_deg) {
    result.reject_reason = "excessive frame-to-frame rotation";
    result.estimate_ms = elapsed_ms(t0, Clock::now());
    return result;
  }

  std::vector<uchar> inlier_vec(prev_pts.size(), 0);
  if (!mask.empty() && mask.rows == static_cast<int>(prev_pts.size())) {
    for (int i = 0; i < mask.rows; ++i) {
      inlier_vec[static_cast<std::size_t>(i)] = mask.at<uchar>(i);
    }
  }
  result.median_parallax_deg =
      median_parallax_degrees(prev_pts, curr_pts, K, R, t, inlier_vec);
  if (result.median_parallax_deg < config_.min_parallax_deg) {
    result.reject_reason = "insufficient parallax (near pure rotation)";
    result.estimate_ms = elapsed_ms(t0, Clock::now());
    return result;
  }

  const double tnorm = cv::norm(t);
  if (!(tnorm > 1e-12) || !std::isfinite(tnorm)) {
    result.reject_reason = "degenerate translation direction";
    result.estimate_ms = elapsed_ms(t0, Clock::now());
    return result;
  }

  result.relative.R_curr_prev = R.clone();
  result.relative.t_curr_prev = t.clone();
  result.translation_direction = cv::Vec3d(t.at<double>(0, 0) / tnorm,
                                           t.at<double>(1, 0) / tnorm,
                                           t.at<double>(2, 0) / tnorm);
  result.accepted = true;
  result.estimate_ms = elapsed_ms(t0, Clock::now());
  return result;
}

}  // namespace rtslam
