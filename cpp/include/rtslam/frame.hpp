#pragma once

#include <cstdint>

#include <opencv2/core.hpp>

#include "rtslam/frame_correspondences.hpp"

namespace rtslam {

/// A single decoded video frame together with the metadata that later stages
/// (feature matching, visual odometry, mapping) need in order to relate frames.
struct Frame {
  cv::Mat image;

  /// Zero-based index of the frame in decode order.
  std::int64_t index = -1;

  /// Presentation timestamp in milliseconds, as reported by the container.
  /// Falls back to index / fps when the container does not provide one.
  double timestamp_ms = 0.0;

  /// Set by UndistortStage after a successful remap. False when undistortion
  /// was not applied to this frame.
  bool was_undistorted = false;

  /// True when a validated CameraConfig was available to the pipeline for this
  /// frame (for example after UndistortStage, or when FeatureMatchStage was
  /// constructed with a calibrated camera). Never invents intrinsics.
  bool has_valid_calibration = false;

  /// Consecutive-frame matches written by FeatureMatchStage (cleared or
  /// replaced every frame). Empty / invalid when features are off or no
  /// previous frame exists yet.
  FrameCorrespondences correspondences;

  [[nodiscard]] bool empty() const noexcept { return image.empty(); }
};

}  // namespace rtslam
