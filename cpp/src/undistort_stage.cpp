#include "rtslam/undistort_stage.hpp"

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

namespace rtslam {

UndistortStage::UndistortStage(CameraConfig camera)
    : camera_(std::move(camera)) {
  camera_.validate_calibrated();
}

void UndistortStage::on_start(const VideoMetadata& metadata) {
  if (metadata.width != camera_.width || metadata.height != camera_.height) {
    throw CalibrationError(
        "UndistortStage: calibration resolution (" +
        std::to_string(camera_.width) + "x" + std::to_string(camera_.height) +
        ") does not match the input stream (" + std::to_string(metadata.width) +
        "x" + std::to_string(metadata.height) +
        "). Recalibrate at the recording resolution, or disable --undistort.");
  }

  const cv::Mat K = camera_.camera_matrix();
  const cv::Mat D = camera_.distortion_coeffs();
  const cv::Size size(camera_.width, camera_.height);
  cv::initUndistortRectifyMap(K, D, cv::Mat(), K, size, CV_16SC2, map1_, map2_);
  maps_ready_ = true;
}

bool UndistortStage::process(Frame& frame) {
  if (!maps_ready_) {
    throw CalibrationError(
        "UndistortStage::process called before on_start built the remap "
        "tables.");
  }
  if (frame.empty()) {
    return true;
  }
  if (frame.image.cols != camera_.width || frame.image.rows != camera_.height) {
    throw CalibrationError(
        "UndistortStage: frame resolution (" +
        std::to_string(frame.image.cols) + "x" +
        std::to_string(frame.image.rows) +
        ") does not match the calibration (" + std::to_string(camera_.width) +
        "x" + std::to_string(camera_.height) + ").");
  }

  cv::remap(frame.image, undistorted_, map1_, map2_, cv::INTER_LINEAR);
  frame.image = undistorted_;
  frame.was_undistorted = true;
  frame.has_valid_calibration = true;
  return true;
}

}  // namespace rtslam
