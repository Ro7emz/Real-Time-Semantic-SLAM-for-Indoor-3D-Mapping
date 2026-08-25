#include "rtslam/mapping_stage.hpp"

#include <algorithm>
#include <iostream>
#include <sstream>
#include <utility>
#include <vector>

#include <opencv2/imgproc.hpp>

namespace rtslam {

MappingStage::MappingStage(MappingConfig config, CameraConfig camera)
    : config_(std::move(config)), camera_(std::move(camera)) {
  config_.validate();
  camera_.validate_calibrated();
  K_ = camera_.camera_matrix();
}

void MappingStage::on_start(const VideoMetadata& /*metadata*/) {
  map_.clear();
  totals_ = {};
  have_prev_pose_ = false;
  prev_pose_index_ = -1;
  prev_pose_ = CameraPose::identity();
  prev_kp_to_mp_.clear();

  if (!config_.map_output.empty()) {
    map_path_ = config_.map_output;
  } else {
    map_path_ =
        std::filesystem::path("outputs") / "maps" / "sparse_map.ply";
  }
}

bool MappingStage::process(Frame& frame) {
  ++totals_.frames;

  if (!frame.has_valid_calibration || !frame.was_undistorted) {
    throw MappingError(
        "Sparse mapping requires calibrated undistorted frames (--config and "
        "--undistort).");
  }

  const FramePoseInfo& pose_info = frame.pose_info;
  if (!pose_info.valid) {
    throw MappingError(
        "Sparse mapping requires VisualOdometryStage to publish pose_info. "
        "Enable --vo with --map.");
  }

  const bool want_update =
      pose_info.pose_accepted && have_prev_pose_ &&
      (!config_.keyframes_only || pose_info.is_keyframe);

  if (want_update) {
    const FrameCorrespondences& corr = frame.correspondences;
    if (!corr.valid || corr.curr_index != frame.index ||
        corr.prev_index != prev_pose_index_) {
      // Stale correspondences — drop associations; cannot safely propagate.
      prev_kp_to_mp_.clear();
    } else if (static_cast<int>(corr.size()) < config_.min_correspondences) {
      // Too few matches.
    } else {
      ++totals_.triangulation_attempts;
      if (pose_info.is_keyframe) {
        ++totals_.keyframes_used;
      }

      std::unordered_map<int, std::int64_t> curr_kp_to_mp;
      const LandmarkUpdateStats upd = update_landmarks_from_correspondences(
          corr, prev_pose_, pose_info.pose, K_, config_, map_, prev_kp_to_mp_,
          curr_kp_to_mp);

      totals_.landmarks_reused +=
          static_cast<std::int64_t>(upd.landmarks_reused);
      totals_.landmarks_created +=
          static_cast<std::int64_t>(upd.landmarks_created);
      totals_.observations_added +=
          static_cast<std::int64_t>(upd.observations_added);
      totals_.associations_rejected +=
          static_cast<std::int64_t>(upd.associations_rejected);
      totals_.points_added +=
          static_cast<std::int64_t>(upd.landmarks_created);
      totals_.points_rejected +=
          static_cast<std::int64_t>(upd.triangulations_rejected);

      prev_kp_to_mp_ = std::move(curr_kp_to_mp);
    }
  }

  // Remember last accepted pose for the next consecutive update.
  if (pose_info.pose_accepted && pose_info.pose.valid()) {
    // If we skipped the landmark update (e.g. keyframes_only and not a KF),
    // still advance pose memory but clear associations when the accepted
    // frame is not consecutive to the previous association frame.
    if (!want_update && have_prev_pose_ &&
        frame.index != prev_pose_index_ + 1) {
      prev_kp_to_mp_.clear();
    }
    prev_pose_ = pose_info.pose;
    prev_pose_index_ = frame.index;
    have_prev_pose_ = true;
  }

  if (config_.draw_map) {
    draw_overlay(frame);
  }
  print_stats(frame.index, false);
  return true;
}

void MappingStage::draw_overlay(Frame& frame) const {
  if (frame.image.empty()) {
    return;
  }
  std::ostringstream banner;
  banner << "MAP pts=" << map_.valid_count()
         << " new=" << totals_.landmarks_created
         << " reuse=" << totals_.landmarks_reused
         << " (unit-step, NOT m)";
  cv::putText(frame.image, banner.str(),
              cv::Point(10, std::max(24, frame.image.rows - 40)),
              cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 200, 255), 1,
              cv::LINE_AA);
}

void MappingStage::print_stats(std::int64_t frame_index, bool force) const {
  if (!force) {
    if (config_.stats_interval <= 0) {
      return;
    }
    if (frame_index >= 0 && (frame_index % config_.stats_interval) != 0) {
      return;
    }
  }
  std::cout << "map[" << frame_index << "]"
            << " points=" << map_.valid_count()
            << " new=" << totals_.landmarks_created
            << " reuse=" << totals_.landmarks_reused
            << " obs=" << totals_.observations_added
            << " attempts=" << totals_.triangulation_attempts << '\n';
}

void MappingStage::export_map() const {
  MapPlyExportOptions ply_opts;
  ply_opts.semantic_colors = config_.semantic_map_colors;
  const MapPlyExportStats ply_stats =
      write_map_ply(map_path_, map_, ply_opts);
  if (config_.write_csv) {
    std::filesystem::path csv = map_path_;
    csv.replace_extension(".csv");
    write_map_csv(csv, map_);
  }

  if (config_.semantic_map_colors) {
    std::cout << "\nSemantic map export\n"
              << "  total MapPoints          : " << ply_stats.total_points
              << '\n'
              << "  semantically labelled    : " << ply_stats.labeled_points
              << '\n'
              << "  unlabelled               : " << ply_stats.unlabeled_points
              << '\n'
              << "  avg semantic confidence  : "
              << ply_stats.mean_labeled_confidence << '\n';
    if (!ply_stats.class_counts.empty()) {
      std::vector<std::pair<int, int>> ranked(ply_stats.class_counts.begin(),
                                              ply_stats.class_counts.end());
      std::sort(ranked.begin(), ranked.end(),
                [](const auto& a, const auto& b) { return a.second > b.second; });
      const int show =
          static_cast<int>(std::min<std::size_t>(ranked.size(), 5));
      std::cout << "  top semantic classes     :";
      for (int i = 0; i < show; ++i) {
        std::cout << (i == 0 ? " " : ", ") << "id"
                  << ranked[static_cast<std::size_t>(i)].first << "("
                  << ranked[static_cast<std::size_t>(i)].second << ")";
      }
      std::cout << '\n';
    }
  }
}

void MappingStage::on_finish() {
  if (map_.valid_count() > 0 || totals_.triangulation_attempts > 0) {
    export_map();
    std::cout << "\nSparse map written to " << map_path_.string() << "\n"
              << "  NOTE: coordinates are unit-step / direction-only "
                 "diagnostic units (NOT metres).\n";
    if (config_.write_csv) {
      std::filesystem::path csv = map_path_;
      csv.replace_extension(".csv");
      std::cout << "  CSV also written to " << csv.string() << "\n";
    }
  }

  std::cout << "\nSparse mapping summary\n"
            << "  frames                 : " << totals_.frames << '\n'
            << "  update attempts        : " << totals_.triangulation_attempts
            << '\n'
            << "  keyframes used         : " << totals_.keyframes_used << '\n'
            << "  landmarks created      : " << totals_.landmarks_created
            << '\n'
            << "  landmarks reused       : " << totals_.landmarks_reused
            << '\n'
            << "  observations added     : " << totals_.observations_added
            << '\n'
            << "  associations rejected  : " << totals_.associations_rejected
            << '\n'
            << "  triangulations rejected: " << totals_.points_rejected
            << '\n'
            << "  map size (valid)       : " << map_.valid_count() << '\n';
}

}  // namespace rtslam
