#pragma once

#include <cstdint>
#include <cstddef>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

#include <opencv2/core.hpp>

#include "rtslam/frame_correspondences.hpp"
#include "rtslam/pipeline_config.hpp"
#include "rtslam/pose.hpp"

namespace rtslam {

/// One 2D observation of a MapPoint in a specific frame.
struct MapObservation {
  std::int64_t frame_index = -1;
  int feature_index = -1;
  cv::Point2f uv{0.f, 0.f};
};

/// One landmark in the sparse map.
///
/// Positions live in the same camera-to-world frame as Stage 4 poses. With
/// unit-step VO they are diagnostic / relative units — not metres.
struct MapPoint {
  std::int64_t id = -1;
  cv::Point3d position{0.0, 0.0, 0.0};
  int observation_count = 0;
  bool valid = true;
  std::int64_t first_frame = -1;
  std::int64_t last_frame = -1;
  double mean_reproj_error_px = 0.0;
  std::vector<MapObservation> observations;

  /// Stage 10: multi-view semantic class votes (class_id → count).
  std::unordered_map<int, int> semantic_votes;
  /// Total accepted semantic observations (sum of votes).
  int semantic_observation_count = 0;
  /// Winning class id (-1 if none).
  int semantic_class_id = -1;
  /// winning_votes / semantic_observation_count (0 when no observations).
  double semantic_confidence = 0.0;

  [[nodiscard]] bool has_semantic_label() const noexcept {
    return semantic_observation_count > 0 && semantic_class_id >= 0;
  }

  /// Accumulates one class vote and refreshes winner / confidence.
  void add_semantic_observation(int class_id);
};

/// Result of projecting a world MapPoint into an image.
struct ProjectResult {
  bool ok = false;
  bool behind_camera = false;
  bool out_of_bounds = false;
  cv::Point2d uv{0.0, 0.0};
  double depth = 0.0;
};

struct TriangulationResult {
  bool accepted = false;
  std::string reject_reason;
  cv::Point3d point_world{0.0, 0.0, 0.0};
  double parallax_deg = 0.0;
  double reproj_error_px = 0.0;
  double depth_prev = 0.0;
  double depth_curr = 0.0;
};

/// Counters for one landmark-update pass (Stage 6).
struct LandmarkUpdateStats {
  std::size_t landmarks_reused = 0;
  std::size_t landmarks_created = 0;
  std::size_t observations_added = 0;
  std::size_t associations_rejected = 0;
  std::size_t triangulations_rejected = 0;
};

/// Persistent sparse map of triangulated / tracked landmarks.
class SparseMap {
 public:
  [[nodiscard]] const std::vector<MapPoint>& points() const noexcept {
    return points_;
  }

  [[nodiscard]] std::vector<MapPoint>& points() noexcept { return points_; }

  [[nodiscard]] std::size_t size() const noexcept { return points_.size(); }

  [[nodiscard]] std::size_t valid_count() const noexcept;

  [[nodiscard]] MapPoint* find(std::int64_t id);
  [[nodiscard]] const MapPoint* find(std::int64_t id) const;

  /// Appends a validated point with two seed observations; returns its id.
  std::int64_t add_point(const cv::Point3d& position, std::int64_t frame_a,
                         int feature_a, const cv::Point2f& uv_a,
                         std::int64_t frame_b, int feature_b,
                         const cv::Point2f& uv_b, double reproj_error_px);

  /// Stage 5-compatible helper (feature indices unknown → -1).
  std::int64_t add_point(const cv::Point3d& position, std::int64_t frame_a,
                         std::int64_t frame_b, double reproj_error_px);

  /// Adds an observation to an existing landmark. Rejects invalid / duplicate
  /// (same frame_index + feature_index). Returns false on rejection.
  bool add_observation(std::int64_t id, std::int64_t frame_index,
                       int feature_index, const cv::Point2f& uv,
                       double reproj_error_px = 0.0);

  void invalidate(std::int64_t id);

  void clear();

 private:
  std::vector<MapPoint> points_;
  std::int64_t next_id_ = 0;
};

/// Builds world-to-camera projection matrix P = K [R_cw | t_cw] from a
/// camera-to-world pose (same convention as Stage 4).
[[nodiscard]] cv::Mat projection_matrix(const CameraPose& world_from_camera,
                                        const cv::Mat& K);

/// Projects a world point into the image using the Stage 4 pose convention.
/// Rejects points behind the camera (depth <= 0) and, when image_width/height
/// are > 0, projections outside [0, width) × [0, height).
[[nodiscard]] ProjectResult project_world_to_image(
    const cv::Point3d& Xw, const CameraPose& world_from_camera,
    const cv::Mat& K, int image_width = 0, int image_height = 0);

/// Triangulates one correspondence with basic validation.
[[nodiscard]] TriangulationResult triangulate_and_validate(
    const cv::Point2f& uv_prev, const cv::Point2f& uv_curr,
    const CameraPose& pose_prev, const CameraPose& pose_curr, const cv::Mat& K,
    double min_parallax_deg, double max_reproj_error_px, double min_depth,
    double max_depth);

/// Stage 5 helper: triangulate every inlier into a new MapPoint (no tracking).
[[nodiscard]] std::size_t triangulate_correspondences(
    const FrameCorrespondences& corr, const CameraPose& pose_prev,
    const CameraPose& pose_curr, const cv::Mat& K,
    const MappingConfig& config, SparseMap& map);

/// Stage 6: propagate existing landmarks via Stage 3 matches; triangulate only
/// when the previous feature has no valid MapPoint association.
///
/// @param prev_kp_to_mp keypoint index in the previous frame → MapPoint id
/// @param out_curr_kp_to_mp filled with associations for the current frame
[[nodiscard]] LandmarkUpdateStats update_landmarks_from_correspondences(
    const FrameCorrespondences& corr, const CameraPose& pose_prev,
    const CameraPose& pose_curr, const cv::Mat& K,
    const MappingConfig& config, SparseMap& map,
    const std::unordered_map<int, std::int64_t>& prev_kp_to_mp,
    std::unordered_map<int, std::int64_t>& out_curr_kp_to_mp);

/// Options for ASCII PLY map export.
struct MapPlyExportOptions {
  /// When true, write uchar RGB + semantic properties (Stage 11).
  bool semantic_colors = false;
};

/// Summary of one map PLY export (Stage 11 reporting).
struct MapPlyExportStats {
  std::size_t total_points = 0;
  std::size_t labeled_points = 0;
  std::size_t unlabeled_points = 0;
  double mean_labeled_confidence = 0.0;
  /// class_id → count among labelled valid points (unsorted).
  std::unordered_map<int, int> class_counts;
};

/// Writes an ASCII PLY point cloud. Legacy mode (semantic_colors=false):
/// x y z only. Semantic mode: x y z + uchar RGB + semantic properties.
/// Units match VO diagnostic scale — header comment states they are not metres.
[[nodiscard]] MapPlyExportStats write_map_ply(
    const std::filesystem::path& path, const SparseMap& map,
    const MapPlyExportOptions& options = {});

/// Writes a simple CSV of valid map points (includes Stage 10 semantic columns).
void write_map_csv(const std::filesystem::path& path, const SparseMap& map);

/// Deterministic export RGB for a MapPoint (RGB order). Unlabelled / invalid
/// class → neutral gray.
void map_point_export_rgb(const MapPoint& point, unsigned char& r,
                          unsigned char& g, unsigned char& b);

}  // namespace rtslam
