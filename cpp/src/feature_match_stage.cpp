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
  has_prev_ = false;
  last_stats_ = {};
  totals_ = {};
}

bool FeatureMatchStage::process(Frame& frame) {
  if (camera_ && camera_->is_calibrated()) {
    frame.has_valid_calibration = true;
  }

  if (frame.empty()) {
    last_stats_ = {};
    last_stats_.note = "blank frame";
    has_prev_ = false;
    prev_ = {};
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
  } else {
    matched.stats.curr_keypoints = curr.size();
    matched.stats.note = "first frame / no previous features";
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

  prev_ = std::move(curr);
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
