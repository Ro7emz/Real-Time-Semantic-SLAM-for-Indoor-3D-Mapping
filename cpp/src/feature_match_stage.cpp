#include "rtslam/feature_match_stage.hpp"

#include <chrono>
#include <iostream>
#include <utility>

namespace rtslam {
namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

void publish_correspondences(Frame& frame, const FrameFeatures& prev,
                             const FrameFeatures& curr,
                             const FeatureMatches& matched,
                             std::int64_t prev_index, double prev_timestamp_ms) {
  FrameCorrespondences& corr = frame.correspondences;
  corr.clear();
  corr.curr_index = frame.index;
  corr.curr_timestamp_ms = frame.timestamp_ms;
  corr.prev_index = prev_index;
  corr.prev_timestamp_ms = prev_timestamp_ms;
  corr.was_undistorted = frame.was_undistorted;
  corr.has_valid_calibration = frame.has_valid_calibration;
  corr.mutual_match_count = matched.stats.mutual_matches;
  corr.f_inlier_count = matched.stats.ransac_inliers;
  corr.f_ransac_applied = matched.stats.ransac_ran;
  corr.note = matched.stats.note;

  if (matched.matches.empty()) {
    return;
  }

  corr.points_prev.reserve(matched.matches.size());
  corr.points_curr.reserve(matched.matches.size());
  corr.match_distances.reserve(matched.matches.size());
  corr.indices_prev.reserve(matched.matches.size());
  corr.indices_curr.reserve(matched.matches.size());
  if (matched.stats.ransac_ran &&
      matched.inlier_mask.size() == matched.matches.size()) {
    corr.f_inlier_mask.reserve(matched.matches.size());
  }

  for (std::size_t i = 0; i < matched.matches.size(); ++i) {
    const cv::DMatch& m = matched.matches[i];
    if (m.trainIdx < 0 ||
        m.trainIdx >= static_cast<int>(prev.keypoints.size()) ||
        m.queryIdx < 0 ||
        m.queryIdx >= static_cast<int>(curr.keypoints.size())) {
      continue;
    }
    corr.points_prev.push_back(prev.keypoints[static_cast<std::size_t>(m.trainIdx)].pt);
    corr.points_curr.push_back(curr.keypoints[static_cast<std::size_t>(m.queryIdx)].pt);
    corr.match_distances.push_back(m.distance);
    corr.indices_prev.push_back(m.trainIdx);
    corr.indices_curr.push_back(m.queryIdx);
    if (matched.stats.ransac_ran &&
        matched.inlier_mask.size() == matched.matches.size()) {
      corr.f_inlier_mask.push_back(matched.inlier_mask[i]);
    }
  }

  corr.valid = !corr.points_prev.empty() &&
               corr.points_prev.size() == corr.points_curr.size() &&
               corr.indices_prev.size() == corr.points_prev.size() &&
               corr.indices_curr.size() == corr.points_curr.size() &&
               corr.prev_index >= 0 && corr.curr_index >= 0;
}

}  // namespace

FeatureMatchStage::FeatureMatchStage(FeatureConfig config,
                                     std::optional<CameraConfig> camera)
    : config_(std::move(config)),
      camera_(std::move(camera)),
      extractor_(config_),
      matcher_(config_) {
  config_.validate();
  if (camera_ && !camera_->is_calibrated()) {
    camera_.reset();
  }
}

void FeatureMatchStage::on_start(const VideoMetadata& /*metadata*/) {
  prev_ = {};
  prev_index_ = -1;
  prev_timestamp_ms_ = 0.0;
  has_prev_ = false;
  last_stats_ = {};
  totals_ = {};
}

bool FeatureMatchStage::process(Frame& frame) {
  // Always replace previous correspondence payload for this frame.
  frame.correspondences.clear();

  if (camera_ && camera_->is_calibrated()) {
    frame.has_valid_calibration = true;
  }

  if (frame.empty()) {
    last_stats_ = {};
    last_stats_.note = "blank frame";
    frame.features = {};
    has_prev_ = false;
    prev_ = {};
    prev_index_ = -1;
    ++totals_.frames;
    print_stats(last_stats_, frame.index, false);
    return true;
  }

  const auto t0 = Clock::now();
  FrameFeatures curr = extractor_.extract(frame.image);
  const double detect_ms = elapsed_ms(t0, Clock::now());

  FeatureMatches matched;
  if (has_prev_) {
    matched = matcher_.match(prev_, curr);
    publish_correspondences(frame, prev_, curr, matched, prev_index_,
                            prev_timestamp_ms_);
  } else {
    matched.stats.curr_keypoints = curr.size();
    matched.stats.note = "first frame / no previous features";
    frame.correspondences.curr_index = frame.index;
    frame.correspondences.curr_timestamp_ms = frame.timestamp_ms;
    frame.correspondences.was_undistorted = frame.was_undistorted;
    frame.correspondences.has_valid_calibration = frame.has_valid_calibration;
    frame.correspondences.note = matched.stats.note;
  }
  matched.stats.detect_ms = detect_ms;

  last_stats_ = matched.stats;
  ++totals_.frames;
  totals_.sum_prev_keypoints += static_cast<double>(last_stats_.prev_keypoints);
  totals_.sum_curr_keypoints += static_cast<double>(last_stats_.curr_keypoints);
  totals_.sum_ratio_matches += static_cast<double>(last_stats_.ratio_matches);
  totals_.sum_mutual_matches += static_cast<double>(last_stats_.mutual_matches);
  totals_.sum_ransac_inliers += static_cast<double>(last_stats_.ransac_inliers);
  totals_.sum_detect_ms += last_stats_.detect_ms;
  totals_.sum_match_ms += last_stats_.match_ms;
  if (last_stats_.mutual_matches > 0) {
    ++totals_.frames_with_matches;
  }

  if (config_.draw_keypoints || config_.draw_matches) {
    draw_feature_overlay(frame.image, prev_, curr, matched,
                         config_.draw_keypoints, config_.draw_matches,
                         last_stats_);
  }

  print_stats(last_stats_, frame.index, false);

  frame.features = curr;
  prev_ = std::move(curr);
  prev_index_ = frame.index;
  prev_timestamp_ms_ = frame.timestamp_ms;
  has_prev_ = !prev_.empty();
  return true;
}

void FeatureMatchStage::on_finish() {
  if (totals_.frames <= 0) {
    return;
  }
  const double n = static_cast<double>(totals_.frames);
  std::cout << "\nFeature matching summary\n"
            << "  frames              : " << totals_.frames << '\n'
            << "  frames with matches : " << totals_.frames_with_matches << '\n'
            << "  avg prev keypoints  : " << totals_.sum_prev_keypoints / n
            << '\n'
            << "  avg curr keypoints  : " << totals_.sum_curr_keypoints / n
            << '\n'
            << "  avg ratio matches   : " << totals_.sum_ratio_matches / n
            << '\n'
            << "  avg mutual matches  : " << totals_.sum_mutual_matches / n
            << '\n'
            << "  avg F-RANSAC inliers: " << totals_.sum_ransac_inliers / n
            << '\n'
            << "  avg detect ms       : " << totals_.sum_detect_ms / n << '\n'
            << "  avg match ms        : " << totals_.sum_match_ms / n << '\n';
}

void FeatureMatchStage::print_stats(const FeatureMatchStats& stats,
                                    std::int64_t frame_index,
                                    bool force) const {
  if (!force) {
    if (config_.stats_interval <= 0) {
      return;
    }
    if (frame_index >= 0 &&
        (frame_index % config_.stats_interval) != 0) {
      return;
    }
  }

  std::cout << "features[" << frame_index << "]"
            << " prev_kp=" << stats.prev_keypoints
            << " curr_kp=" << stats.curr_keypoints
            << " raw=" << stats.raw_matches
            << " ratio=" << stats.ratio_matches
            << " mutual=" << stats.mutual_matches
            << " F_inliers=" << stats.ransac_inliers
            << " inlier_ratio=" << stats.inlier_ratio
            << " detect_ms=" << stats.detect_ms
            << " match_ms=" << stats.match_ms;
  if (!stats.note.empty()) {
    std::cout << " (" << stats.note << ")";
  }
  std::cout << '\n';
}

}  // namespace rtslam
