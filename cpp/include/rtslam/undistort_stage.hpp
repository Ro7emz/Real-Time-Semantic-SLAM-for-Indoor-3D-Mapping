#pragma once

#include <string>

#include <opencv2/core.hpp>

#include "rtslam/frame_processor.hpp"
#include "rtslam/pipeline_config.hpp"

namespace rtslam {

/// Remaps every frame with precomputed undistortion maps derived from a
/// CameraConfig. Must be enabled explicitly; construction with an uncalibrated
/// camera throws CalibrationError.
class UndistortStage final : public FrameProcessor {
 public:
  /// @throws CalibrationError if `camera` fails validate_calibrated().
  explicit UndistortStage(CameraConfig camera);

  [[nodiscard]] std::string name() const override { return "undistort"; }

  /// Builds remap tables and checks that the stream resolution matches the
  /// calibration. @throws CalibrationError on a size mismatch.
  void on_start(const VideoMetadata& metadata) override;

  bool process(Frame& frame) override;

  [[nodiscard]] const CameraConfig& camera() const noexcept { return camera_; }
  [[nodiscard]] bool maps_ready() const noexcept { return maps_ready_; }

 private:
  CameraConfig camera_;
  cv::Mat map1_;
  cv::Mat map2_;
  cv::Mat undistorted_;
  bool maps_ready_ = false;
};

}  // namespace rtslam
