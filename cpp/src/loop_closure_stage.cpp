#include "rtslam/loop_closure_stage.hpp"

#include <iostream>

namespace rtslam {

LoopClosureStage::LoopClosureStage(LoopClosureConfig config,
                                   FeatureConfig feature_config,
                                   std::optional<CameraConfig> camera)
    : config_(std::move(config)),
      feature_config_(std::move(feature_config)),
      camera_(std::move(camera)),
      detector_(config_, feature_config_, camera_) {
  config_.validate();
}

void LoopClosureStage::on_start(const VideoMetadata& /*metadata*/) {
  database_.clear();
  constraints_.clear();
  totals_ = {};
}

bool LoopClosureStage::process(Frame& frame) {
  ++totals_.frames;

  if (!frame.pose_info.valid) {
    throw LoopClosureError(
        "Loop closure requires VisualOdometryStage pose_info. Enable --vo "
        "with --loop.");
  }

  // Only insert / query on VO keyframes with usable features.
  if (!frame.pose_info.is_keyframe || !frame.pose_info.pose_accepted) {
    return true;
  }
  if (frame.features.empty()) {
    return true;
  }

  LoopKeyframe query;
  query.frame_index = frame.index;
  query.timestamp_ms = frame.timestamp_ms;
  query.pose = frame.pose_info.pose;
  query.features = frame.features;

  LoopDetectionStats det_stats;
  ++totals_.detection_attempts;
  auto found = detector_.detect(query, database_, &det_stats);
  totals_.candidates_considered +=
      static_cast<std::int64_t>(det_stats.candidates_considered);
  totals_.candidates_matched +=
      static_cast<std::int64_t>(det_stats.candidates_matched);
  totals_.geometrically_verified +=
      static_cast<std::int64_t>(det_stats.geometrically_verified);
  totals_.loops_rejected += static_cast<std::int64_t>(det_stats.rejected);

  // Detect used future id = database_.size(); assign real id after insert.
  const std::int64_t new_id = database_.add(std::move(query));
  ++totals_.keyframes_stored;

  if (found) {
    found->query_keyframe_id = new_id;
    if (constraints_.try_add(*found)) {
      ++totals_.loops_accepted;
      const LoopConstraint& stored = constraints_.constraints().back();
      std::cout << "loop: accepted #" << stored.id
                << " frames " << stored.match_frame_index << " <-> "
                << stored.query_frame_index
                << " method=" << stored.method
                << " matches=" << stored.descriptor_matches
                << " inliers=" << stored.geometric_inliers << '\n';
    } else {
      ++totals_.duplicate_suppressed;
    }
  }

  print_stats(frame.index, false);
  return true;
}

void LoopClosureStage::print_stats(std::int64_t frame_index, bool force) const {
  if (!force) {
    if (config_.stats_interval <= 0) {
      return;
    }
    if (frame_index >= 0 && (frame_index % config_.stats_interval) != 0) {
      return;
    }
  }
  std::cout << "loop[" << frame_index << "]"
            << " keyframes=" << totals_.keyframes_stored
            << " candidates=" << totals_.candidates_considered
            << " accepted=" << totals_.loops_accepted
            << " rejected=" << totals_.loops_rejected << '\n';
}

void LoopClosureStage::on_finish() {
  std::cout << "\nLoop closure summary\n"
            << "  frames                   : " << totals_.frames << '\n'
            << "  keyframes stored         : " << totals_.keyframes_stored
            << '\n'
            << "  detection attempts       : " << totals_.detection_attempts
            << '\n'
            << "  candidates considered    : " << totals_.candidates_considered
            << '\n'
            << "  candidates matched       : " << totals_.candidates_matched
            << '\n'
            << "  geometrically verified   : "
            << totals_.geometrically_verified << '\n'
            << "  loops accepted           : " << totals_.loops_accepted
            << '\n'
            << "  loops rejected           : " << totals_.loops_rejected
            << '\n'
            << "  duplicate suppressed     : " << totals_.duplicate_suppressed
            << '\n'
            << "  constraints stored       : " << constraints_.size() << '\n';
}

}  // namespace rtslam
