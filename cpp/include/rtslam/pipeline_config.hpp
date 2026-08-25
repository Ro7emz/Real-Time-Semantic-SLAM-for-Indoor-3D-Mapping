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

/// Thrown when visual-odometry settings are invalid.
class VisualOdometryConfigError : public std::runtime_error {
 public:
  explicit VisualOdometryConfigError(const std::string& message)
      : std::runtime_error(message) {}
};

/// Thrown by visual-odometry stages when runtime preconditions fail
/// (missing calibration, frame not undistorted, etc.).
class VisualOdometryError : public std::runtime_error {
 public:
  explicit VisualOdometryError(const std::string& message)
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

/// Calibrated monocular visual odometry settings. Disabled by default so
/// Stages 1–3 remain unchanged. When enabled, requires UndistortStage and
/// FeatureMatchStage. Accumulated translation is a unit-step / direction-only
/// diagnostic — not metres and not a scale-consistent path.
struct VisualOdometryConfig {
  bool enabled = false;

  /// Minimum Stage 3 correspondences before essential-matrix estimation.
  int min_matches = 12;

  double essential_ransac_threshold = 1.0;  // pixels (normalized internally by OpenCV)
  double essential_ransac_confidence = 0.999;

  int min_essential_inliers = 10;
  double min_inlier_ratio = 0.4;

  /// Minimum recoverPose cheirality / positive-depth inliers.
  int min_cheirality_inliers = 8;

  /// Minimum median triangulation angle (degrees) between viewing rays.
  double min_parallax_deg = 0.5;

  /// Reject frame-to-frame rotations larger than this (degrees).
  double max_rotation_deg = 30.0;

  /// Median pixel displacement below this → treat as stationary / duplicate.
  double max_stationary_median_flow_px = 0.5;

  /// If true, compare homography vs essential inliers and reject planar scenes.
  bool check_planar_degeneracy = true;

  /// Reject when H-inliers / max(E-inliers,1) exceeds this ratio.
  double planar_h_over_e_ratio = 1.25;

  /// Minimum H inliers before the planar ratio test is considered.
  int planar_min_h_inliers = 20;

  /// Keyframe: create when rotation since last keyframe exceeds this (deg).
  double keyframe_min_rotation_deg = 5.0;

  /// Keyframe: create when unit-step path length since last KF exceeds this.
  double keyframe_min_translation = 0.3;

  /// Keyframe: create after this many tracked frames since last KF.
  int keyframe_max_frames = 15;

  /// Keyframe: create when essential inliers drop below this fraction of the
  /// previous keyframe's inlier count.
  double keyframe_inlier_drop_ratio = 0.5;

  /// Consecutive rejected motions before declaring Lost.
  int lost_after_rejects = 8;

  /// After Lost, require this many accepted poses to return to Tracking.
  int reinit_accepted_needed = 2;

  bool draw_trajectory = false;

  /// Empty → default path under outputs/trajectories/ when VO is enabled.
  std::string trajectory_output;

  int stats_interval = 30;

  /// @throws VisualOdometryConfigError when any value is outside its range.
  void validate() const;
};

/// Thrown when sparse-mapping settings are invalid.
class MappingConfigError : public std::runtime_error {
 public:
  explicit MappingConfigError(const std::string& message)
      : std::runtime_error(message) {}
};

/// Thrown by mapping stages when runtime preconditions fail.
class MappingError : public std::runtime_error {
 public:
  explicit MappingError(const std::string& message)
      : std::runtime_error(message) {}
};

/// Sparse 3D mapping settings. Disabled by default. Requires VO (and therefore
/// features, calibration, and undistort). Map coordinates inherit Stage 4's
/// unit-step diagnostic scale — not metres.
struct MappingConfig {
  bool enabled = false;

  /// Triangulate only when the current frame is marked a VO keyframe.
  bool keyframes_only = true;

  /// Minimum Stage 3 correspondences before attempting triangulation.
  int min_correspondences = 8;

  double min_parallax_deg = 0.5;
  double max_reproj_error_px = 3.0;
  double min_depth = 0.05;
  double max_depth = 100.0;

  /// Empty → outputs/maps/sparse_map.ply when mapping is enabled.
  std::string map_output;

  /// Also write a CSV alongside the PLY (same stem, .csv).
  bool write_csv = true;

  /// Stage 11: colour PLY vertices by MapPoint semantic class (uchar RGB) and
  /// attach class/confidence/observation properties. Off → legacy xyz-only PLY.
  bool semantic_map_colors = false;

  bool draw_map = false;
  int stats_interval = 30;

  void validate() const;
};

/// Thrown when loop-closure settings are invalid.
class LoopClosureConfigError : public std::runtime_error {
 public:
  explicit LoopClosureConfigError(const std::string& message)
      : std::runtime_error(message) {}
};

/// Thrown by loop-closure stages when runtime preconditions fail.
class LoopClosureError : public std::runtime_error {
 public:
  explicit LoopClosureError(const std::string& message)
      : std::runtime_error(message) {}
};

/// Loop-closure detection settings. Disabled by default. Requires VO (and
/// therefore features). Detects and verifies loops; does not optimise a
/// pose graph yet.
struct LoopClosureConfig {
  bool enabled = false;

  /// Ignore database keyframes closer than this many keyframe slots.
  int min_keyframe_separation = 10;

  /// Minimum descriptor matches (after ratio/mutual) before geometry.
  int min_descriptor_matches = 25;

  /// Minimum geometric RANSAC inliers to accept a loop.
  int min_geometric_inliers = 20;

  double min_inlier_ratio = 0.3;

  /// Cap how many high-scoring descriptor candidates are verified.
  int max_candidates_to_verify = 5;

  double essential_ransac_threshold = 1.0;
  double essential_ransac_confidence = 0.999;

  /// Prefer essential-matrix verification when a calibrated camera is available.
  bool prefer_essential = true;

  int stats_interval = 30;

  void validate() const;
};

/// Thrown when pose-graph settings are invalid.
class PoseGraphConfigError : public std::runtime_error {
 public:
  explicit PoseGraphConfigError(const std::string& message)
      : std::runtime_error(message) {}
};

/// Thrown by pose-graph stages when runtime preconditions fail.
class PoseGraphError : public std::runtime_error {
 public:
  explicit PoseGraphError(const std::string& message)
      : std::runtime_error(message) {}
};

/// Pose-graph optimisation settings. Disabled by default. Requires loop
/// closure (and therefore VO). Corrects keyframe poses; not full BA.
struct PoseGraphConfig {
  bool enabled = false;

  /// Maximum Gauss-Newton iterations.
  int max_iterations = 30;

  /// Stop when relative error decrease falls below this.
  double convergence_threshold = 1e-6;

  /// Relative weight of loop edges vs odometry (after scale alignment).
  double loop_edge_weight = 1.0;

  /// Empty uses outputs/trajectories/pose_graph_raw.csv and
  /// pose_graph_corrected.csv when optimisation runs.
  std::string trajectory_output;

  /// If true and mapping is available, rewrite the map after pose correction.
  bool update_map = true;

  void validate() const;
};

/// Thrown when semantic-segmentation settings are invalid.
class SemanticConfigError : public std::runtime_error {
 public:
  explicit SemanticConfigError(const std::string& message)
      : std::runtime_error(message) {}
};

/// Thrown by semantic stages when the model cannot be loaded or inference fails.
class SemanticError : public std::runtime_error {
 public:
  explicit SemanticError(const std::string& message)
      : std::runtime_error(message) {}
};

/// Semantic segmentation settings. Disabled by default. Independent of VO.
struct SemanticConfig {
  bool enabled = false;

  /// Path to an ONNX segmentation model (required when enabled).
  std::string model_path = "models/semantic/segformer_b0_ade20k.onnx";

  /// One class name per line (ADE20K-style). Empty tries a sibling default.
  std::string labels_path = "models/semantic/ade20k_labels.txt";

  /// Network input size (letterboxed).
  int input_width = 512;
  int input_height = 512;

  /// Pixel scale before mean/std (typical ImageNet: 1/255).
  double blob_scale = 0.00392156862745098;  // 1/255
  /// Per-channel mean in scaled space (ImageNet RGB with swap_rb=true).
  double mean0 = 0.485;
  double mean1 = 0.456;
  double mean2 = 0.406;
  /// Per-channel std in scaled space (ImageNet RGB). Use 1,1,1 to disable.
  double std0 = 0.229;
  double std1 = 0.224;
  double std2 = 0.225;
  /// If true, convert BGR→RGB for the network.
  bool swap_rb = true;

  /// Run inference every N frames (N>=1). Skipped frames reuse last mask.
  int inference_interval = 1;

  bool draw_semantic = false;
  double overlay_alpha = 0.45;
  bool draw_legend = true;

  /// Stage 11: draw one uppercase class name per large connected region.
  bool draw_semantic_labels = false;
  /// Minimum connected-component area (pixels) to receive an on-image label.
  int label_min_region_pixels = 2500;
  /// Cap on region labels drawn per frame (largest regions win).
  int label_max_regions = 12;

  /// Optional annotated video path (OpenCV VideoWriter). Empty = do not write.
  std::string semantic_video_output;

  /// Stage 10: project MapPoints into the semantic mask and accumulate votes.
  /// Requires --map as well. Off by default so Stages 1–9 stay unchanged.
  bool fuse_map_points = false;

  int stats_interval = 30;

  void validate() const;
};

/// Root configuration object. Defaults are usable without any file on disk.
struct PipelineConfig {
  CameraConfig camera;
  VideoConfig video;
  FeatureConfig features;
  VisualOdometryConfig vo;
  MappingConfig mapping;
  LoopClosureConfig loop;
  PoseGraphConfig pose_graph;
  SemanticConfig semantic;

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
