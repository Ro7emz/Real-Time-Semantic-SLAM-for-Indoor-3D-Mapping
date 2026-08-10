#pragma once

#include <cstdint>

#include <opencv2/core.hpp>

#include "rtslam/frame_correspondences.hpp"
#include "rtslam/frame_pose_info.hpp"
#include "rtslam/orb_features.hpp"
#include "rtslam/semantic.hpp"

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

  /// ORB features for this frame, published by FeatureMatchStage for reuse by
  /// loop closure (and later stages). Empty when features are off.
  FrameFeatures features;

  /// Camera-to-world pose written by VisualOdometryStage (cleared or replaced
  /// every frame). Invalid when VO is off.
  FramePoseInfo pose_info;

  /// Semantic segmentation result written by SemanticStage (cleared or
  /// replaced when a fresh inference runs; may be reused across interval
  /// skips). Empty when semantic is off.
  SemanticMask semantic;

  [[nodiscard]] bool empty() const noexcept { return image.empty(); }
};

}  // namespace rtslam
