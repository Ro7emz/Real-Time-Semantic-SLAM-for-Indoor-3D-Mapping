#pragma once

#include <cmath>
#include <string>

#include <opencv2/core.hpp>

namespace rtslam {

/// Camera-to-world rigid pose.
///
/// Convention:
///   X_world = R_world_camera * X_camera + t_world_camera
/// so the camera centre in world coordinates is t_world_camera (when expressed
/// this way). Rotation is stored as a 3x3 CV_64F matrix; translation as a
/// 3x1 CV_64F vector.
///
/// OpenCV recoverPose (with points_prev, points_curr) returns R,t such that
///   X_curr = R * X_prev + t
/// i.e. T_curr_prev = [R|t] maps previous-camera coordinates into the current
/// camera frame. Accumulating into camera-to-world therefore uses:
///   T_world_curr = T_world_prev * inverse(T_curr_prev)
///
/// Stage 4 translation is a unit-step / direction-only diagnostic: each
/// accepted relative translation is normalised to unit length before
/// accumulation. Positions are NOT physical metres and are NOT a geometrically
/// scale-consistent monocular trajectory.
struct CameraPose {
  cv::Mat R_world_camera;  // 3x3 CV_64F
  cv::Mat t_world_camera;  // 3x1 CV_64F

  static CameraPose identity() {
    CameraPose pose;
    pose.R_world_camera = cv::Mat::eye(3, 3, CV_64F);
    pose.t_world_camera = cv::Mat::zeros(3, 1, CV_64F);
    return pose;
  }

  [[nodiscard]] bool valid() const {
    return !R_world_camera.empty() && !t_world_camera.empty() &&
           R_world_camera.rows == 3 && R_world_camera.cols == 3 &&
           t_world_camera.rows == 3 && t_world_camera.cols == 1;
  }
};

/// Relative motion from recoverPose: X_curr = R_curr_prev * X_prev + t_curr_prev.
struct RelativePose {
  cv::Mat R_curr_prev;  // 3x3 CV_64F
  cv::Mat t_curr_prev;  // 3x1 CV_64F (OpenCV unit direction; may be ±)
};

enum class TrackingState {
  Initializing = 0,
  Tracking = 1,
  Lost = 2,
};

inline const char* tracking_state_name(TrackingState state) noexcept {
  switch (state) {
    case TrackingState::Initializing:
      return "Initializing";
    case TrackingState::Tracking:
      return "Tracking";
    case TrackingState::Lost:
      return "Lost";
  }
  return "Unknown";
}

/// Builds a 4x4 CV_64F SE(3) matrix from R (3x3) and t (3x1).
inline cv::Mat make_se3(const cv::Mat& R, const cv::Mat& t) {
  cv::Mat T = cv::Mat::eye(4, 4, CV_64F);
  R.copyTo(T(cv::Rect(0, 0, 3, 3)));
  t.copyTo(T(cv::Rect(3, 0, 1, 3)));
  return T;
}

/// Inverts T = [R|t; 0 1] as [R^T | -R^T t; 0 1].
inline cv::Mat invert_se3(const cv::Mat& T) {
  const cv::Mat R = T(cv::Rect(0, 0, 3, 3));
  const cv::Mat t = T(cv::Rect(3, 0, 1, 3));
  cv::Mat R_t;
  cv::transpose(R, R_t);
  const cv::Mat t_inv = -R_t * t;
  return make_se3(R_t, t_inv);
}

/// Accumulates: T_world_curr = T_world_prev * inverse(T_curr_prev).
/// Before multiplying, t_curr_prev is normalised to unit length so each step
/// advances by one arbitrary diagnostic unit along the recovered direction.
inline CameraPose accumulate_unit_step(const CameraPose& world_prev,
                                       const RelativePose& curr_prev) {
  cv::Mat t = curr_prev.t_curr_prev.clone();
  const double norm = cv::norm(t);
  if (norm > 1e-12) {
    t /= norm;
  }

  const cv::Mat T_curr_prev = make_se3(curr_prev.R_curr_prev, t);
  const cv::Mat T_prev_curr = invert_se3(T_curr_prev);
  const cv::Mat T_world_prev =
      make_se3(world_prev.R_world_camera, world_prev.t_world_camera);
  const cv::Mat T_world_curr = T_world_prev * T_prev_curr;

  CameraPose out;
  out.R_world_camera = T_world_curr(cv::Rect(0, 0, 3, 3)).clone();
  out.t_world_camera = T_world_curr(cv::Rect(3, 0, 1, 3)).clone();
  return out;
}

/// Rotation angle in radians from a rotation matrix (angle-axis magnitude).
inline double rotation_angle_rad(const cv::Mat& R) {
  // Avoid depending on calib3d in this header: angle from trace.
  const double trace =
      R.at<double>(0, 0) + R.at<double>(1, 1) + R.at<double>(2, 2);
  const double cos_a = std::max(-1.0, std::min(1.0, (trace - 1.0) * 0.5));
  return std::acos(cos_a);
}

/// Converts R_world_camera to a unit quaternion (w, x, y, z).
inline void rotation_to_quaternion(const cv::Mat& R, double& qw, double& qx,
                                   double& qy, double& qz) {
  const double r00 = R.at<double>(0, 0);
  const double r11 = R.at<double>(1, 1);
  const double r22 = R.at<double>(2, 2);
  const double trace = r00 + r11 + r22;
  if (trace > 0.0) {
    const double s = 0.5 / std::sqrt(trace + 1.0);
    qw = 0.25 / s;
    qx = (R.at<double>(2, 1) - R.at<double>(1, 2)) * s;
    qy = (R.at<double>(0, 2) - R.at<double>(2, 0)) * s;
    qz = (R.at<double>(1, 0) - R.at<double>(0, 1)) * s;
  } else if (r00 > r11 && r00 > r22) {
    const double s =
        2.0 * std::sqrt(1.0 + r00 - r11 - r22);
    qw = (R.at<double>(2, 1) - R.at<double>(1, 2)) / s;
    qx = 0.25 * s;
    qy = (R.at<double>(0, 1) + R.at<double>(1, 0)) / s;
    qz = (R.at<double>(0, 2) + R.at<double>(2, 0)) / s;
  } else if (r11 > r22) {
    const double s =
        2.0 * std::sqrt(1.0 + r11 - r00 - r22);
    qw = (R.at<double>(0, 2) - R.at<double>(2, 0)) / s;
    qx = (R.at<double>(0, 1) + R.at<double>(1, 0)) / s;
    qy = 0.25 * s;
    qz = (R.at<double>(1, 2) + R.at<double>(2, 1)) / s;
  } else {
    const double s =
        2.0 * std::sqrt(1.0 + r22 - r00 - r11);
    qw = (R.at<double>(1, 0) - R.at<double>(0, 1)) / s;
    qx = (R.at<double>(0, 2) + R.at<double>(2, 0)) / s;
    qy = (R.at<double>(1, 2) + R.at<double>(2, 1)) / s;
    qz = 0.25 * s;
  }
  const double n = std::sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
  if (n > 1e-12) {
    qw /= n;
    qx /= n;
    qy /= n;
    qz /= n;
  }
}

/// Checks that R is finite, det≈1, and approximately orthonormal.
inline bool rotation_is_valid(const cv::Mat& R, std::string* reason = nullptr) {
  if (R.empty() || R.rows != 3 || R.cols != 3 || R.type() != CV_64F) {
    if (reason) {
      *reason = "rotation matrix has wrong shape/type";
    }
    return false;
  }
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      if (!std::isfinite(R.at<double>(r, c))) {
        if (reason) {
          *reason = "rotation contains non-finite values";
        }
        return false;
      }
    }
  }
  const double det = cv::determinant(R);
  if (!std::isfinite(det) || std::abs(det - 1.0) > 1e-2) {
    if (reason) {
      *reason = "rotation determinant is not near +1";
    }
    return false;
  }
  cv::Mat should_be_I = R.t() * R;
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      const double expected = (r == c) ? 1.0 : 0.0;
      if (std::abs(should_be_I.at<double>(r, c) - expected) > 1e-2) {
        if (reason) {
          *reason = "rotation is not orthonormal";
        }
        return false;
      }
    }
  }
  return true;
}

}  // namespace rtslam
