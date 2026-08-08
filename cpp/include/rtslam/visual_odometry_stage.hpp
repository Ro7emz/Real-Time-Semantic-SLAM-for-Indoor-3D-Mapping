#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "rtslam/frame_processor.hpp"
#include "rtslam/pipeline_config.hpp"
#include "rtslam/pose.hpp"
#include "rtslam/visual_odometry.hpp"

namespace rtslam {

/// Calibrated monocular visual odometry stage.
///
/// Requires UndistortStage upstream (was_undistorted) and FeatureMatchStage
/// correspondences on each frame. Accumulates a unit-step / direction-only
/// diagnostic trajectory — not metres, not scale-consistent geometry.
class VisualOdometryStage final : public FrameProcessor {
 public:
  /// @throws VisualOdometryConfigError / CalibrationError on invalid inputs.
  VisualOdometryStage(VisualOdometryConfig config, CameraConfig camera);

  [[nodiscard]] std::string name() const override { return "vo"; }

  void on_start(const VideoMetadata& metadata) override;
  bool process(Frame& frame) override;
  void on_finish() override;

  [[nodiscard]] TrackingState state() const noexcept { return state_; }
  [[nodiscard]] const CameraPose& pose() const noexcept { return pose_; }
  [[nodiscard]] const VisualOdometryRunStats& totals() const noexcept {
    return totals_;
  }
  [[nodiscard]] const std::vector<TrajectorySample>& trajectory()
      const noexcept {
    return trajectory_;
  }
  [[nodiscard]] const RelativePoseResult& last_result() const noexcept {
    return last_result_;
  }

 private:
  void reject_frame(Frame& frame, const std::string& reason,
                    const RelativePoseResult* estimate = nullptr);
  void accept_pose(Frame& frame, const RelativePoseResult& estimate);
  void maybe_make_keyframe(const RelativePoseResult& estimate,
                           std::int64_t frame_index);
  void append_sample(const Frame& frame, bool accepted, bool is_keyframe,
                     const RelativePoseResult& estimate,
                     const std::string& note);
  void draw_overlay(Frame& frame, bool accepted) const;
  void print_stats(std::int64_t frame_index, bool force) const;
  void write_trajectory_file() const;

  VisualOdometryConfig config_;
  CameraConfig camera_;
  cv::Mat K_;
  RelativePoseEstimator estimator_;

  TrackingState state_ = TrackingState::Initializing;
  CameraPose pose_ = CameraPose::identity();
  CameraPose keyframe_pose_ = CameraPose::identity();
  std::int64_t keyframe_index_ = -1;
  std::size_t keyframe_inliers_ = 0;
  std::int64_t frames_since_keyframe_ = 0;
  int consecutive_rejects_ = 0;
  int reinit_accepted_streak_ = 0;
  std::int64_t expected_prev_index_ = -1;

  RelativePoseResult last_result_;
  VisualOdometryRunStats totals_;
  std::vector<TrajectorySample> trajectory_;
  std::filesystem::path trajectory_path_;
};

/// Writes trajectory samples as CSV. Positions are labelled as unit-step
/// diagnostic coordinates in the header — not metres.
void write_trajectory_csv(const std::filesystem::path& path,
                          const std::vector<TrajectorySample>& samples);

}  // namespace rtslam
