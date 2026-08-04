#pragma once

#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace rtslam {

/// Thrown when a configuration file exists but cannot be parsed.
class ConfigError : public std::runtime_error {
 public:
  explicit ConfigError(const std::string& message)
      : std::runtime_error(message) {}
};

/// Pinhole intrinsics of the recording device. Filled in by the camera
/// calibration stage of the project; zeros mean "not calibrated yet".
struct CameraConfig {
  std::string name;
  int width = 0;
  int height = 0;
  double fx = 0.0;
  double fy = 0.0;
  double cx = 0.0;
  double cy = 0.0;

  /// Distortion coefficients in OpenCV order (k1, k2, p1, p2, k3, ...).
  std::vector<double> distortion;

  [[nodiscard]] bool is_calibrated() const noexcept {
    return fx > 0.0 && fy > 0.0;
  }
};

/// Settings of the video reading stage.
struct VideoConfig {
  bool display = false;
  double display_scale = 1.0;

  /// Frames to process, 0 for the whole video.
  int max_frames = 0;

  int wait_key_ms = 1;
};

/// Root configuration object. Defaults are usable without any file on disk.
struct PipelineConfig {
  CameraConfig camera;
  VideoConfig video;

  /// Reads a configuration file in OpenCV FileStorage format (YAML or XML).
  /// Missing keys keep their default value.
  /// @throws ConfigError if the file is absent or cannot be parsed.
  static PipelineConfig load(const std::filesystem::path& path);
};

}  // namespace rtslam
