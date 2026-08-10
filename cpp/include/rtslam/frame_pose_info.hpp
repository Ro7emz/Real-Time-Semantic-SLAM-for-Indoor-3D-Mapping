#pragma once

#include <cstdint>

#include "rtslam/pose.hpp"

namespace rtslam {

/// Camera pose published by VisualOdometryStage for downstream mapping.
/// Cleared/replaced every frame. Mapping must reject missing or invalid data.
struct FramePoseInfo {
  bool valid = false;
  bool pose_accepted = false;
  bool is_keyframe = false;
  TrackingState state = TrackingState::Initializing;
  CameraPose pose;

  void clear() noexcept { *this = FramePoseInfo{}; }
};

}  // namespace rtslam
