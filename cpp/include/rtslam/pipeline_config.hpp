#pragma once

#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace rtslam {

/// Thrown when a configuration file exists but cannot be parsed, or when a
/// camera section fails calibration validation.
class ConfigError : public std::runtime_error {
 public:
  explicit ConfigError(const std::string& message)
      : std::runtime_error(message) {}
};

/// Thrown by calibration and undistortion helpers when inputs or results are
/// invalid.
class CalibrationError : public std::runtime_error {
 public:
  explicit CalibrationError(const std::string& message)
      : std::runtime_error(message) {}
};

/// Thrown when feature / matching settings are invalid.
class FeatureConfigError : public std::runtime_error {
 public:
  explicit FeatureConfigError(const std::string& message)
      : std::runtime_error(message) {}
};

/// Pinhole intrinsics of the recording device. Zeros for fx/fy mean the camera
/// has not been calibrated yet. Stage 2 fills these from a chessboard capture.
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

  /// OpenCV calibrateCamera RMS, when available.
  double rms_error = 0.0;

  /// Mean per-view reprojection error in pixels, when available.
  double mean_reprojection_error = 0.0;

  /// Chessboard inner-corner counts used for the calibration that produced
  /// these intrinsics. Zero means unknown / not recorded.
  int board_cols = 0;
  int board_rows = 0;

  /// Physical side length of one chessboard square, same units as used during
  /// calibration (typically metres).
  double square_size = 0.0;

  /// Number of accepted board views that contributed to the calibration.
  int num_views = 0;

  [[nodiscard]] bool is_calibrated() const noexcept {
    return fx > 0.0 && fy > 0.0;
  }

  /// Builds a 3x3 camera matrix from fx, fy, cx, cy.
  [[nodiscard]] cv::Mat camera_matrix() const;

  /// Builds an Nx1 CV_64F matrix of distortion coefficients.
  [[nodiscard]] cv::Mat distortion_coeffs() const;

  /// Checks that calibrated fields are finite and geometrically plausible.
  /// @throws CalibrationError on failure.
  void validate_calibrated() const;
};

/// Settings of the video reading / processing stages.
struct VideoConfig {
  bool display = false;
  double display_scale = 1.0;

  /// Frames to process, 0 for the whole video.
  int max_frames = 0;

  int wait_key_ms = 1;

  /// Apply UndistortStage when true. Disabled by default so Stage 1 behaviour
  /// is unchanged until the user opts in with a valid calibration.
  bool undistort = false;
};

/// ORB detection, matching and optional fundamental-matrix RANSAC settings.
/// Feature processing is disabled by default so Stage 1 commands stay unchanged.
struct FeatureConfig {
  bool enabled = false;

  int max_features = 1000;
  double scale_factor = 1.2;
  int n_levels = 8;
  int fast_threshold = 20;

  /// Lowe ratio test threshold for KNN (k=2) matching. Typical range (0, 1).
  double ratio = 0.75;

  bool mutual = true;

  /// Optional fundamental-matrix RANSAC to reject geometric outliers. This is
  /// not pose estimation and does not require camera intrinsics.
  bool ransac = true;
  double ransac_reproj_threshold = 1.0;
  double ransac_confidence = 0.99;

  /// Minimum correspondences required before RANSAC is attempted.
  int min_matches = 8;

  bool draw_keypoints = false;
  bool draw_matches = false;

  /// Print per-frame feature stats every N frames (1 = every frame).
  int stats_interval = 30;

  /// @throws FeatureConfigError when any value is outside its valid range.
  void validate() const;
};

/// Root configuration object. Defaults are usable without any file on disk.
struct PipelineConfig {
  CameraConfig camera;
  VideoConfig video;
  FeatureConfig features;

  /// Reads a configuration file in OpenCV FileStorage format (YAML or XML).
  /// Missing keys keep their default value.
  /// @throws ConfigError if the file is absent or cannot be parsed.
  static PipelineConfig load(const std::filesystem::path& path);

  /// Writes this configuration as OpenCV FileStorage YAML.
  /// @throws ConfigError if the parent directory cannot be created or the file
  ///         cannot be written.
  void save(const std::filesystem::path& path) const;
};

}  // namespace rtslam
