#pragma once

#include <cstdint>
#include <cstddef>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <opencv2/core.hpp>

#include "rtslam/orb_features.hpp"
#include "rtslam/pipeline_config.hpp"
#include "rtslam/pose.hpp"

namespace rtslam {

/// Keyframe snapshot for place recognition / loop detection.
struct LoopKeyframe {
  std::int64_t id = -1;
  std::int64_t frame_index = -1;
  double timestamp_ms = 0.0;
  CameraPose pose;
  FrameFeatures features;
  /// Optional feature-index → MapPoint id (empty when mapping did not publish).
  std::vector<std::int64_t> map_point_ids;
};

/// Geometrically verified loop-closure constraint (no pose-graph yet).
struct LoopConstraint {
  std::int64_t id = -1;
  std::int64_t query_keyframe_id = -1;
  std::int64_t match_keyframe_id = -1;
  std::int64_t query_frame_index = -1;
  std::int64_t match_frame_index = -1;

  /// Relative motion X_query = R * X_match + t (OpenCV recoverPose convention
  /// when method is "essential"). Empty when only F-verification succeeded.
  cv::Mat R_query_match;
  cv::Mat t_query_match;

  std::size_t descriptor_matches = 0;
  std::size_t geometric_inliers = 0;
  double inlier_ratio = 0.0;
  std::string method;  // "essential" or "fundamental"
};

struct LoopDetectionStats {
  std::size_t candidates_considered = 0;
  std::size_t candidates_matched = 0;
  std::size_t geometrically_verified = 0;
  std::size_t accepted = 0;
  std::size_t rejected = 0;
};

/// Searchable store of loop-detection keyframes.
class LoopKeyframeDatabase {
 public:
  [[nodiscard]] std::size_t size() const noexcept { return keyframes_.size(); }

  [[nodiscard]] const std::vector<LoopKeyframe>& keyframes() const noexcept {
    return keyframes_;
  }

  [[nodiscard]] std::vector<LoopKeyframe>& keyframes() noexcept {
    return keyframes_;
  }

  [[nodiscard]] const LoopKeyframe* find(std::int64_t id) const;

  /// Appends a keyframe and assigns a monotonic id. Returns the id.
  std::int64_t add(LoopKeyframe kf);

  void clear();

 private:
  std::vector<LoopKeyframe> keyframes_;
  std::int64_t next_id_ = 0;
};

/// Persistent list of accepted loop constraints with duplicate suppression.
class LoopConstraintStore {
 public:
  [[nodiscard]] const std::vector<LoopConstraint>& constraints() const noexcept {
    return constraints_;
  }

  [[nodiscard]] std::size_t size() const noexcept {
    return constraints_.size();
  }

  /// Returns false if a constraint between the same keyframe pair already
  /// exists (order-independent).
  bool try_add(LoopConstraint constraint);

  void clear();

 private:
  std::vector<LoopConstraint> constraints_;
  std::int64_t next_id_ = 0;
};

/// Descriptor matching + geometric verification against older keyframes.
class LoopClosureDetector {
 public:
  LoopClosureDetector(LoopClosureConfig config, FeatureConfig feature_config,
                      std::optional<CameraConfig> camera = std::nullopt);

  /// Attempts to find a loop for `query` against `db`, excluding recent
  /// keyframes per `min_keyframe_separation`. Does not insert into the DB.
  [[nodiscard]] std::optional<LoopConstraint> detect(
      const LoopKeyframe& query, const LoopKeyframeDatabase& db,
      LoopDetectionStats* stats = nullptr) const;

 private:
  struct CandidateScore {
    std::size_t db_index = 0;
    std::size_t match_count = 0;
    FeatureMatches matches;
  };

  [[nodiscard]] FeatureMatches match_descriptors(
      const FrameFeatures& train, const FrameFeatures& query) const;

  [[nodiscard]] std::optional<LoopConstraint> verify_geometry(
      const LoopKeyframe& query, const LoopKeyframe& match,
      const FeatureMatches& matches) const;

  LoopClosureConfig config_;
  FeatureConfig feature_config_;
  std::optional<CameraConfig> camera_;
  cv::BFMatcher matcher_;
  cv::Mat K_;
};

}  // namespace rtslam
