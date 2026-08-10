#include "rtslam/visual_odometry_stage.hpp"

#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <system_error>

#include <opencv2/imgproc.hpp>

namespace rtslam {
namespace {

cv::Point2i world_to_canvas(double x, double z, int width, int height,
                            double span) {
  const double scale = 0.45 * std::min(width, height) / std::max(span, 1e-3);
  const int u = static_cast<int>(width * 0.5 + x * scale);
  const int v = static_cast<int>(height * 0.75 - z * scale);
  return {u, v};
}

}  // namespace

void write_trajectory_csv(const std::filesystem::path& path,
                          const std::vector<TrajectorySample>& samples) {
  if (path.empty()) {
    throw VisualOdometryError("Trajectory output path is empty.");
  }
  std::error_code ec;
  const auto parent = path.parent_path();
  if (!parent.empty()) {
    std::filesystem::create_directories(parent, ec);
    if (ec) {
      throw VisualOdometryError("Cannot create trajectory directory '" +
                                parent.string() + "': " + ec.message());
    }
  }

  std::ofstream out(path);
  if (!out) {
    throw VisualOdometryError("Failed to open trajectory file '" +
                              path.string() + "' for writing.");
  }

  out << "# Stage 4 monocular VO trajectory (CSV)\n"
      << "# IMPORTANT: x,y,z are UNIT-STEP / DIRECTION-ONLY diagnostic "
         "coordinates.\n"
      << "# They are NOT metres and NOT a geometrically scale-consistent "
         "path.\n"
      << "# Each accepted relative translation is normalised to length 1 "
         "before accumulation.\n"
      << "# Convention: camera-to-world; quaternion is (qw,qx,qy,qz).\n"
      << "timestamp_s,frame_index,x,y,z,qw,qx,qy,qz,tracking_state,"
         "pose_accepted,is_keyframe,essential_inliers,cheirality_inliers,"
         "inlier_ratio,median_parallax_deg,rotation_deg,note\n";

  out << std::fixed << std::setprecision(6);
  for (const TrajectorySample& s : samples) {
    out << s.timestamp_s << ',' << s.frame_index << ',' << s.x << ',' << s.y
        << ',' << s.z << ',' << s.qw << ',' << s.qx << ',' << s.qy << ','
        << s.qz << ',' << tracking_state_name(s.state) << ','
        << (s.pose_accepted ? 1 : 0) << ',' << (s.is_keyframe ? 1 : 0) << ','
        << s.essential_inliers << ',' << s.cheirality_inliers << ','
        << s.inlier_ratio << ',' << s.median_parallax_deg << ','
        << s.rotation_deg << ',';
    // Escape commas in notes lightly.
    for (char c : s.note) {
      out << (c == ',' ? ';' : c);
    }
    out << '\n';
  }
}

VisualOdometryStage::VisualOdometryStage(VisualOdometryConfig config,
                                         CameraConfig camera)
    : config_(std::move(config)),
      camera_(std::move(camera)),
      estimator_(config_) {
  config_.validate();
  camera_.validate_calibrated();
  K_ = camera_.camera_matrix();
}

void VisualOdometryStage::on_start(const VideoMetadata& /*metadata*/) {
  state_ = TrackingState::Initializing;
  pose_ = CameraPose::identity();
  keyframe_pose_ = pose_;
  keyframe_index_ = -1;
  keyframe_inliers_ = 0;
  frames_since_keyframe_ = 0;
  consecutive_rejects_ = 0;
  reinit_accepted_streak_ = 0;
  expected_prev_index_ = -1;
  last_result_ = {};
  totals_ = {};
  trajectory_.clear();

  if (!config_.trajectory_output.empty()) {
    trajectory_path_ = config_.trajectory_output;
  } else {
    trajectory_path_ = std::filesystem::path("outputs") / "trajectories" /
                       "vo_trajectory.csv";
  }
}

bool VisualOdometryStage::process(Frame& frame) {
  ++totals_.frames;
  frame.pose_info.clear();

  if (!frame.has_valid_calibration) {
    throw VisualOdometryError(
        "Visual odometry requires valid camera calibration on each frame. "
        "Pass --config with a calibrated camera YAML and enable "
        "--undistort.");
  }
  if (!frame.was_undistorted) {
    throw VisualOdometryError(
        "Visual odometry requires UndistortStage (--undistort). Frames must "
        "have was_undistorted=true before VO runs.");
  }

  const FrameCorrespondences& corr = frame.correspondences;

  // First frame: seed identity pose, wait for correspondences.
  if (expected_prev_index_ < 0) {
    pose_ = CameraPose::identity();
    keyframe_pose_ = pose_;
    keyframe_index_ = frame.index;
    frames_since_keyframe_ = 0;
    expected_prev_index_ = frame.index;
    state_ = TrackingState::Initializing;
    RelativePoseResult seed;
    seed.reject_reason = "seed frame";
    append_sample(frame, false, true, seed, "seed / initializing");
    ++totals_.keyframes;
    if (config_.draw_trajectory) {
      draw_overlay(frame, false);
    }
    print_stats(frame.index, false);
    return true;
  }

  if (!corr.valid) {
    reject_frame(frame, "missing or invalid Stage 3 correspondences");
    return true;
  }
  if (corr.curr_index != frame.index) {
    reject_frame(frame, "correspondence curr_index does not match frame");
    return true;
  }
  if (corr.prev_index != expected_prev_index_) {
    reject_frame(frame, "stale or mismatched correspondence prev_index");
    return true;
  }
  if (!corr.was_undistorted || !corr.has_valid_calibration) {
    reject_frame(frame,
                 "correspondences lack undistort/calibration metadata");
    return true;
  }

  ++totals_.pose_attempts;
  last_result_ = estimator_.estimate(K_, corr);
  totals_.sum_estimate_ms += last_result_.estimate_ms;

  if (!last_result_.accepted) {
    reject_frame(frame, last_result_.reject_reason, &last_result_);
    return true;
  }

  accept_pose(frame, last_result_);
  return true;
}

void VisualOdometryStage::reject_frame(Frame& frame, const std::string& reason,
                                       const RelativePoseResult* estimate) {
  ++totals_.poses_rejected;
  ++consecutive_rejects_;
  reinit_accepted_streak_ = 0;

  RelativePoseResult local;
  if (estimate) {
    local = *estimate;
    totals_.sum_essential_inliers +=
        static_cast<double>(estimate->essential_inliers);
    totals_.sum_cheirality_inliers +=
        static_cast<double>(estimate->cheirality_inliers);
    totals_.sum_inlier_ratio += estimate->inlier_ratio;
    totals_.sum_parallax_deg += estimate->median_parallax_deg;
    totals_.sum_rotation_deg += estimate->rotation_deg;
  } else {
    local.reject_reason = reason;
  }

  if (state_ == TrackingState::Tracking &&
      consecutive_rejects_ >= config_.lost_after_rejects) {
    state_ = TrackingState::Lost;
    ++totals_.lost_events;
  } else if (state_ == TrackingState::Initializing) {
    // stay initializing
  }

  append_sample(frame, false, false, local, reason);
  expected_prev_index_ = frame.index;

  if (config_.draw_trajectory) {
    draw_overlay(frame, false);
  }
  print_stats(frame.index, false);
}

void VisualOdometryStage::accept_pose(Frame& frame,
                                      const RelativePoseResult& estimate) {
  ++totals_.poses_accepted;
  consecutive_rejects_ = 0;

  totals_.sum_essential_inliers +=
      static_cast<double>(estimate.essential_inliers);
  totals_.sum_cheirality_inliers +=
      static_cast<double>(estimate.cheirality_inliers);
  totals_.sum_inlier_ratio += estimate.inlier_ratio;
  totals_.sum_parallax_deg += estimate.median_parallax_deg;
  totals_.sum_rotation_deg += estimate.rotation_deg;

  pose_ = accumulate_unit_step(pose_, estimate.relative);
  ++frames_since_keyframe_;

  bool became_keyframe = false;
  if (state_ == TrackingState::Lost) {
    ++reinit_accepted_streak_;
    if (reinit_accepted_streak_ >= config_.reinit_accepted_needed) {
      state_ = TrackingState::Tracking;
      ++totals_.reinitializations;
      // Soft reinit: keep current pose continuity but mark a keyframe.
      became_keyframe = true;
      keyframe_pose_ = pose_;
      keyframe_index_ = frame.index;
      keyframe_inliers_ = estimate.essential_inliers;
      frames_since_keyframe_ = 0;
      ++totals_.keyframes;
    }
  } else if (state_ == TrackingState::Initializing) {
    state_ = TrackingState::Tracking;
    became_keyframe = true;
    keyframe_pose_ = pose_;
    keyframe_index_ = frame.index;
    keyframe_inliers_ = estimate.essential_inliers;
    frames_since_keyframe_ = 0;
    ++totals_.keyframes;
  } else {
    maybe_make_keyframe(estimate, frame.index);
    became_keyframe = (keyframe_index_ == frame.index);
  }

  last_result_ = estimate;
  append_sample(frame, true, became_keyframe, estimate, "accepted");
  expected_prev_index_ = frame.index;

  if (config_.draw_trajectory) {
    draw_overlay(frame, true);
  }
  print_stats(frame.index, false);
}

void VisualOdometryStage::maybe_make_keyframe(
    const RelativePoseResult& estimate, std::int64_t frame_index) {
  const double rot_since_kf =
      rotation_angle_rad(keyframe_pose_.R_world_camera.t() *
                         pose_.R_world_camera) *
      180.0 / CV_PI;
  const double dx =
      pose_.t_world_camera.at<double>(0, 0) -
      keyframe_pose_.t_world_camera.at<double>(0, 0);
  const double dy =
      pose_.t_world_camera.at<double>(1, 0) -
      keyframe_pose_.t_world_camera.at<double>(1, 0);
  const double dz =
      pose_.t_world_camera.at<double>(2, 0) -
      keyframe_pose_.t_world_camera.at<double>(2, 0);
  const double trans_since_kf = std::sqrt(dx * dx + dy * dy + dz * dz);

  bool make = false;
  if (rot_since_kf >= config_.keyframe_min_rotation_deg) {
    make = true;
  }
  if (trans_since_kf >= config_.keyframe_min_translation) {
    make = true;
  }
  if (frames_since_keyframe_ >= config_.keyframe_max_frames) {
    make = true;
  }
  if (keyframe_inliers_ > 0 &&
      static_cast<double>(estimate.essential_inliers) <
          config_.keyframe_inlier_drop_ratio *
              static_cast<double>(keyframe_inliers_)) {
    make = true;
  }

  if (make) {
    keyframe_pose_ = pose_;
    keyframe_index_ = frame_index;
    keyframe_inliers_ = estimate.essential_inliers;
    frames_since_keyframe_ = 0;
    ++totals_.keyframes;
  }
}

void VisualOdometryStage::append_sample(Frame& frame, bool accepted,
                                        bool is_keyframe,
                                        const RelativePoseResult& estimate,
                                        const std::string& note) {
  frame.pose_info.valid = true;
  frame.pose_info.pose_accepted = accepted;
  frame.pose_info.is_keyframe = is_keyframe;
  frame.pose_info.state = state_;
  frame.pose_info.pose = pose_;

  TrajectorySample s;
  s.timestamp_s = frame.timestamp_ms / 1000.0;
  s.frame_index = frame.index;
  if (pose_.valid()) {
    s.x = pose_.t_world_camera.at<double>(0, 0);
    s.y = pose_.t_world_camera.at<double>(1, 0);
    s.z = pose_.t_world_camera.at<double>(2, 0);
    rotation_to_quaternion(pose_.R_world_camera, s.qw, s.qx, s.qy, s.qz);
  }
  s.state = state_;
  s.pose_accepted = accepted;
  s.is_keyframe = is_keyframe;
  s.essential_inliers = estimate.essential_inliers;
  s.cheirality_inliers = estimate.cheirality_inliers;
  s.inlier_ratio = estimate.inlier_ratio;
  s.median_parallax_deg = estimate.median_parallax_deg;
  s.rotation_deg = estimate.rotation_deg;
  s.note = note.empty() ? estimate.reject_reason : note;
  trajectory_.push_back(std::move(s));
}

void VisualOdometryStage::draw_overlay(Frame& frame, bool accepted) const {
  if (frame.image.empty()) {
    return;
  }
  cv::Mat& img = frame.image;
  const int w = img.cols;
  const int h = img.rows;

  // Mini top-down X-Z map in the corner.
  const int map_w = std::min(220, w / 3);
  const int map_h = std::min(180, h / 3);
  cv::Rect roi(8, 8, map_w, map_h);
  if (roi.x + roi.width > w || roi.y + roi.height > h) {
    return;
  }
  cv::Mat panel = img(roi);
  cv::Mat overlay = panel.clone();
  overlay.setTo(cv::Scalar(20, 20, 20));
  cv::addWeighted(panel, 0.35, overlay, 0.65, 0.0, panel);

  double max_span = 1.0;
  for (const TrajectorySample& s : trajectory_) {
    max_span = std::max(max_span, std::abs(s.x));
    max_span = std::max(max_span, std::abs(s.z));
  }
  max_span = std::max(max_span, 1.0);

  cv::Point2i prev_pt(-1, -1);
  for (const TrajectorySample& s : trajectory_) {
    const cv::Point2i pt =
        world_to_canvas(s.x, s.z, map_w, map_h, max_span * 1.2);
    const cv::Scalar color =
        s.pose_accepted ? cv::Scalar(80, 220, 80) : cv::Scalar(60, 60, 200);
    if (prev_pt.x >= 0) {
      cv::line(panel, prev_pt, pt, color, 1, cv::LINE_AA);
    }
    if (s.is_keyframe) {
      cv::circle(panel, pt, 3, cv::Scalar(0, 200, 255), cv::FILLED, cv::LINE_AA);
    }
    prev_pt = pt;
  }

  if (pose_.valid()) {
    const double x = pose_.t_world_camera.at<double>(0, 0);
    const double z = pose_.t_world_camera.at<double>(2, 0);
    const cv::Point2i cur =
        world_to_canvas(x, z, map_w, map_h, max_span * 1.2);
    cv::circle(panel, cur, 4, cv::Scalar(0, 255, 255), cv::FILLED, cv::LINE_AA);
    // Orientation from camera forward (-Z in OpenCV cam) mapped to world.
    const cv::Mat forward_cam = (cv::Mat_<double>(3, 1) << 0, 0, 1);
    const cv::Mat forward_w = pose_.R_world_camera * forward_cam;
    const cv::Point2i tip = world_to_canvas(
        x + 0.4 * forward_w.at<double>(0, 0),
        z + 0.4 * forward_w.at<double>(2, 0), map_w, map_h, max_span * 1.2);
    cv::arrowedLine(panel, cur, tip, cv::Scalar(0, 255, 255), 1, cv::LINE_AA);
  }

  cv::rectangle(panel, cv::Rect(0, 0, map_w - 1, map_h - 1),
                cv::Scalar(180, 180, 180), 1);
  cv::putText(panel, "X-Z unit-step (NOT m)", cv::Point(6, 14),
              cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(220, 220, 220), 1,
              cv::LINE_AA);

  std::ostringstream banner;
  banner << "VO " << tracking_state_name(state_)
         << (accepted ? " OK" : " REJ") << " E=" << last_result_.essential_inliers
         << " chi=" << last_result_.cheirality_inliers
         << " par=" << std::fixed << std::setprecision(2)
         << last_result_.median_parallax_deg << "deg";
  cv::putText(img, banner.str(), cv::Point(10, h - 16),
              cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 255), 1,
              cv::LINE_AA);
}

void VisualOdometryStage::print_stats(std::int64_t frame_index,
                                      bool force) const {
  if (!force) {
    if (config_.stats_interval <= 0) {
      return;
    }
    if (frame_index >= 0 && (frame_index % config_.stats_interval) != 0) {
      return;
    }
  }

  std::cout << "vo[" << frame_index << "]"
            << " state=" << tracking_state_name(state_)
            << " accepted=" << (last_result_.accepted ? 1 : 0)
            << " E_inliers=" << last_result_.essential_inliers
            << " chi=" << last_result_.cheirality_inliers
            << " ratio=" << last_result_.inlier_ratio
            << " parallax_deg=" << last_result_.median_parallax_deg
            << " rot_deg=" << last_result_.rotation_deg
            << " est_ms=" << last_result_.estimate_ms;
  if (!last_result_.accepted && !last_result_.reject_reason.empty()) {
    std::cout << " (" << last_result_.reject_reason << ")";
  }
  std::cout << '\n';
}

void VisualOdometryStage::write_trajectory_file() const {
  write_trajectory_csv(trajectory_path_, trajectory_);
}

void VisualOdometryStage::on_finish() {
  if (!trajectory_.empty()) {
    write_trajectory_file();
    std::cout << "\nTrajectory written to " << trajectory_path_.string()
              << "\n"
              << "  NOTE: positions are unit-step / direction-only diagnostic "
                 "coordinates (NOT metres).\n";
  }

  if (totals_.frames <= 0) {
    return;
  }
  const double n_att =
      totals_.pose_attempts > 0
          ? static_cast<double>(totals_.pose_attempts)
          : 1.0;
  std::cout << "\nVisual odometry summary\n"
            << "  frames              : " << totals_.frames << '\n'
            << "  pose attempts       : " << totals_.pose_attempts << '\n'
            << "  poses accepted      : " << totals_.poses_accepted << '\n'
            << "  poses rejected      : " << totals_.poses_rejected << '\n'
            << "  lost events         : " << totals_.lost_events << '\n'
            << "  reinitializations   : " << totals_.reinitializations << '\n'
            << "  keyframes           : " << totals_.keyframes << '\n'
            << "  avg estimate ms     : " << totals_.sum_estimate_ms / n_att
            << '\n'
            << "  avg E inliers       : "
            << totals_.sum_essential_inliers / n_att << '\n'
            << "  avg cheirality      : "
            << totals_.sum_cheirality_inliers / n_att << '\n'
            << "  avg inlier ratio    : " << totals_.sum_inlier_ratio / n_att
            << '\n'
            << "  avg parallax deg    : " << totals_.sum_parallax_deg / n_att
            << '\n'
            << "  avg rotation deg    : " << totals_.sum_rotation_deg / n_att
            << '\n'
            << "  final state         : " << tracking_state_name(state_)
            << '\n';
}

}  // namespace rtslam
