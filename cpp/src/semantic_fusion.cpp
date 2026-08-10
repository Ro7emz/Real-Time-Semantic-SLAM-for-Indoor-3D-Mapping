#include "rtslam/semantic_fusion.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <map>
#include <vector>

#include "rtslam/frame.hpp"

namespace rtslam {

bool sample_semantic_class(const SemanticMask& mask, int u, int v,
                           int max_class_count, int* out_class_id) {
  if (out_class_id) {
    *out_class_id = -1;
  }
  if (!mask.valid() || u < 0 || v < 0 || u >= mask.width || v >= mask.height) {
    return false;
  }
  const int class_id = mask.class_ids.at<int>(v, u);
  if (class_id < 0) {
    return false;
  }
  if (max_class_count > 0 && class_id >= max_class_count) {
    return false;
  }
  if (!mask.class_names.empty() &&
      static_cast<std::size_t>(class_id) >= mask.class_names.size()) {
    return false;
  }
  if (out_class_id) {
    *out_class_id = class_id;
  }
  return true;
}

SemanticFusionFrameStats fuse_semantic_into_map(SparseMap& map,
                                                const SemanticMask& mask,
                                                const CameraPose& pose,
                                                const cv::Mat& K,
                                                int max_class_count) {
  SemanticFusionFrameStats stats;
  if (!mask.valid()) {
    ++stats.skipped_no_mask;
    return stats;
  }
  if (!pose.valid() || K.empty()) {
    ++stats.skipped_no_pose;
    return stats;
  }

  for (MapPoint& mp : map.points()) {
    if (!mp.valid) {
      continue;
    }
    ++stats.points_considered;

    const ProjectResult pr = project_world_to_image(
        mp.position, pose, K, mask.width, mask.height);
    if (pr.behind_camera) {
      ++stats.rejected_behind;
      continue;
    }
    if (pr.out_of_bounds || !pr.ok) {
      ++stats.rejected_out_of_bounds;
      continue;
    }

    const int u = static_cast<int>(std::floor(pr.uv.x));
    const int v = static_cast<int>(std::floor(pr.uv.y));
    int class_id = -1;
    if (!sample_semantic_class(mask, u, v, max_class_count, &class_id)) {
      ++stats.rejected_invalid_class;
      continue;
    }

    mp.add_semantic_observation(class_id);
    ++stats.points_updated;
  }
  return stats;
}

SemanticFusionStage::SemanticFusionStage(SemanticConfig config,
                                         CameraConfig camera,
                                         std::shared_ptr<MappingStage> mapping)
    : config_(std::move(config)),
      camera_(std::move(camera)),
      mapping_(std::move(mapping)) {
  config_.validate();
  camera_.validate_calibrated();
  if (!mapping_) {
    throw SemanticError(
        "Semantic MapPoint fusion requires an active MappingStage (--map).");
  }
  if (!config_.fuse_map_points) {
    throw SemanticConfigError(
        "SemanticFusionStage constructed but fuse_map_points is disabled.");
  }
  K_ = camera_.camera_matrix();
  if (!config_.labels_path.empty()) {
    try {
      class_names_ = load_label_names(config_.labels_path);
    } catch (...) {
      class_names_.clear();
    }
  }
}

void SemanticFusionStage::on_start(const VideoMetadata& /*metadata*/) {
  totals_ = {};
}

bool SemanticFusionStage::process(Frame& frame) {
  ++totals_.frames;
  if (!mapping_) {
    return true;
  }

  SemanticFusionFrameStats frame_stats;
  if (!frame.semantic.valid()) {
    frame_stats.skipped_no_mask = 1;
  } else if (!frame.pose_info.valid || !frame.pose_info.pose.valid()) {
    frame_stats.skipped_no_pose = 1;
  } else {
    const int max_classes = class_names_.empty()
                                ? 0
                                : static_cast<int>(class_names_.size());
    frame_stats = fuse_semantic_into_map(mapping_->map(), frame.semantic,
                                         frame.pose_info.pose, K_, max_classes);
    if (frame_stats.points_updated > 0 ||
        frame_stats.points_considered > 0) {
      ++totals_.frames_fused;
    }
  }

  totals_.points_updated +=
      static_cast<std::int64_t>(frame_stats.points_updated);
  totals_.rejected_behind +=
      static_cast<std::int64_t>(frame_stats.rejected_behind);
  totals_.rejected_out_of_bounds +=
      static_cast<std::int64_t>(frame_stats.rejected_out_of_bounds);
  totals_.rejected_invalid_class +=
      static_cast<std::int64_t>(frame_stats.rejected_invalid_class);

  if (config_.stats_interval > 0 &&
      (frame.index % config_.stats_interval) == 0) {
    std::size_t labeled = 0;
    for (const MapPoint& p : mapping_->map().points()) {
      if (p.valid && p.has_semantic_label()) {
        ++labeled;
      }
    }
    std::cout << "sem_fusion[" << frame.index << "]"
              << " updated=" << frame_stats.points_updated
              << " considered=" << frame_stats.points_considered
              << " labeled_map=" << labeled
              << " behind=" << frame_stats.rejected_behind
              << " oob=" << frame_stats.rejected_out_of_bounds
              << " bad_cls=" << frame_stats.rejected_invalid_class << '\n';
  }

  print_stats(frame.index, false);
  return true;
}

void SemanticFusionStage::print_stats(std::int64_t /*frame_index*/,
                                      bool /*force*/) const {
  // Per-frame logging is handled inline; summary on finish.
}

void SemanticFusionStage::print_map_class_summary() const {
  if (!mapping_) {
    return;
  }
  std::map<int, int> hist;
  std::size_t labeled = 0;
  for (const MapPoint& p : mapping_->map().points()) {
    if (!p.valid || !p.has_semantic_label()) {
      continue;
    }
    ++labeled;
    ++hist[p.semantic_class_id];
  }
  std::cout << "  semantic MapPoints       : " << labeled << '\n';
  if (hist.empty()) {
    return;
  }
  std::vector<std::pair<int, int>> ranked(hist.begin(), hist.end());
  std::sort(ranked.begin(), ranked.end(),
            [](const auto& a, const auto& b) { return a.second > b.second; });
  const int show = static_cast<int>(std::min<std::size_t>(ranked.size(), 5));
  std::cout << "  top map classes          :";
  for (int i = 0; i < show; ++i) {
    const int id = ranked[static_cast<std::size_t>(i)].first;
    const int count = ranked[static_cast<std::size_t>(i)].second;
    std::string name =
        (!class_names_.empty() && id >= 0 &&
         static_cast<std::size_t>(id) < class_names_.size())
            ? class_names_[static_cast<std::size_t>(id)]
            : ("id" + std::to_string(id));
    std::cout << (i == 0 ? " " : ", ") << name << "(" << count << ")";
  }
  std::cout << '\n';
}

void SemanticFusionStage::on_finish() {
  std::cout << "\nSemantic MapPoint fusion summary\n"
            << "  frames                 : " << totals_.frames << '\n'
            << "  frames with fusion     : " << totals_.frames_fused << '\n'
            << "  MapPoint updates       : " << totals_.points_updated << '\n'
            << "  rejected behind cam    : " << totals_.rejected_behind << '\n'
            << "  rejected out-of-bounds : " << totals_.rejected_out_of_bounds
            << '\n'
            << "  rejected invalid class : " << totals_.rejected_invalid_class
            << '\n';
  print_map_class_summary();
}

}  // namespace rtslam
