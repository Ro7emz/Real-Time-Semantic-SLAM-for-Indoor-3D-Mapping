#include "rtslam/semantic_stage.hpp"

#include <algorithm>
#include <filesystem>
#include <iostream>
#include <map>
#include <system_error>
#include <utility>
#include <vector>

namespace rtslam {

SemanticStage::SemanticStage(SemanticConfig config)
    : config_(std::move(config)) {
  config_.validate();
  if (config_.model_path.empty()) {
    throw SemanticError(
        "--semantic requires --semantic-model pointing at a local ONNX file.");
  }

  std::vector<std::string> names;
  if (!config_.labels_path.empty()) {
    try {
      names = load_label_names(config_.labels_path);
    } catch (const std::exception& e) {
      throw SemanticError(std::string("Failed to load semantic labels: ") +
                          e.what());
    }
  }
  backend_ = std::make_unique<SemanticDnnBackend>(config_, std::move(names));
  video_path_ = config_.semantic_video_output;
}

void SemanticStage::on_start(const VideoMetadata& metadata) {
  metadata_ = metadata;
  last_mask_.clear();
  totals_ = {};
  close_video_writer();
}

void SemanticStage::ensure_video_writer(const Frame& frame) {
  if (video_writer_open_ || video_path_.empty() || frame.image.empty()) {
    return;
  }
  std::error_code ec;
  const auto parent = std::filesystem::path(video_path_).parent_path();
  if (!parent.empty()) {
    std::filesystem::create_directories(parent, ec);
    if (ec) {
      throw SemanticError("Cannot create semantic video directory '" +
                          parent.string() + "': " + ec.message());
    }
  }
  const double fps = metadata_.fps > 1.0 ? metadata_.fps : 30.0;
  const int fourcc = cv::VideoWriter::fourcc('m', 'p', '4', 'v');
  if (!video_writer_.open(video_path_, fourcc, fps, frame.image.size(), true)) {
    throw SemanticError("Failed to open semantic video writer at '" +
                        video_path_ + "'.");
  }
  video_writer_open_ = true;
  std::cout << "Semantic annotated video writing to " << video_path_ << '\n';
}

void SemanticStage::close_video_writer() {
  if (video_writer_open_) {
    video_writer_.release();
    video_writer_open_ = false;
  }
}

bool SemanticStage::process(Frame& frame) {
  ++totals_.frames;
  if (frame.image.empty()) {
    return true;
  }

  const bool run_infer =
      (config_.inference_interval <= 1) ||
      (frame.index < 0) ||
      ((frame.index % config_.inference_interval) == 0) ||
      !last_mask_.valid();

  if (run_infer) {
    SemanticInferenceTiming timing;
    last_mask_ = backend_->infer(frame.image, frame.index, &timing);
    ++totals_.inferences;
    totals_.sum_preprocess_ms += timing.preprocess_ms;
    totals_.sum_inference_ms += timing.inference_ms;
    totals_.sum_postprocess_ms += timing.postprocess_ms;
    if (totals_.inferences == 1 && last_mask_.valid()) {
      std::map<int, int> hist;
      for (int y = 0; y < last_mask_.class_ids.rows; ++y) {
        const int* row = last_mask_.class_ids.ptr<int>(y);
        for (int x = 0; x < last_mask_.class_ids.cols; ++x) {
          if (row[x] >= 0) {
            ++hist[row[x]];
          }
        }
      }
      std::vector<std::pair<int, int>> ranked(hist.begin(), hist.end());
      std::sort(ranked.begin(), ranked.end(),
                [](const auto& a, const auto& b) { return a.second > b.second; });
      std::cout << "semantic mask " << last_mask_.width << "x"
                << last_mask_.height << " (frame " << frame.image.cols << "x"
                << frame.image.rows << "), unique_classes=" << ranked.size();
      const int show = static_cast<int>(std::min<std::size_t>(ranked.size(), 8));
      if (show > 0) {
        std::cout << " top_area=[";
        for (int i = 0; i < show; ++i) {
          if (i) {
            std::cout << ", ";
          }
          const int id = ranked[static_cast<std::size_t>(i)].first;
          std::string name =
              (id >= 0 &&
               static_cast<std::size_t>(id) < last_mask_.class_names.size())
                  ? last_mask_.class_names[static_cast<std::size_t>(id)]
                  : ("id" + std::to_string(id));
          std::cout << name;
        }
        std::cout << "]";
      }
      std::cout << '\n';
    }
  } else {
    ++totals_.skipped;
    if (last_mask_.valid()) {
      last_mask_.frame_index = frame.index;
      last_mask_.from_inference = false;
    }
  }

  frame.semantic = last_mask_;

  const bool want_draw =
      config_.draw_semantic || config_.draw_semantic_labels ||
      !video_path_.empty();
  if (want_draw && frame.semantic.valid()) {
    // Colour overlay for display and/or annotated video. Region labels
    // replace the compact legend to keep the frame readable.
    draw_semantic_overlay(frame.image, frame.semantic, config_.overlay_alpha,
                          config_.draw_legend && !config_.draw_semantic_labels);
    if (config_.draw_semantic_labels) {
      draw_semantic_region_labels(frame.image, frame.semantic,
                                  config_.label_min_region_pixels,
                                  config_.label_max_regions);
    }
  }

  if (!video_path_.empty() && frame.semantic.valid()) {
    ensure_video_writer(frame);
    if (video_writer_open_) {
      video_writer_.write(frame.image);
      ++totals_.video_frames_written;
    }
  }

  print_stats(frame.index, false);
  return true;
}

void SemanticStage::print_stats(std::int64_t frame_index, bool force) const {
  if (!force) {
    if (config_.stats_interval <= 0) {
      return;
    }
    if (frame_index >= 0 && (frame_index % config_.stats_interval) != 0) {
      return;
    }
  }
  const double inf =
      static_cast<double>(std::max<std::int64_t>(totals_.inferences, 1));
  std::cout << "semantic[" << frame_index << "]"
            << " inferences=" << totals_.inferences
            << " skipped=" << totals_.skipped
            << " pre_ms=" << (totals_.sum_preprocess_ms / inf)
            << " infer_ms=" << (totals_.sum_inference_ms / inf)
            << " post_ms=" << (totals_.sum_postprocess_ms / inf) << '\n';
}

void SemanticStage::on_finish() {
  close_video_writer();
  const double inf =
      static_cast<double>(std::max<std::int64_t>(totals_.inferences, 1));
  const double avg_total =
      (totals_.sum_preprocess_ms + totals_.sum_inference_ms +
       totals_.sum_postprocess_ms) /
      inf;
  const double fps = avg_total > 1e-6 ? 1000.0 / avg_total : 0.0;
  std::cout << "\nSemantic segmentation summary\n"
            << "  frames                 : " << totals_.frames << '\n'
            << "  inferences             : " << totals_.inferences << '\n'
            << "  skipped (interval)     : " << totals_.skipped << '\n'
            << "  avg preprocess ms      : " << (totals_.sum_preprocess_ms / inf)
            << '\n'
            << "  avg inference ms       : " << (totals_.sum_inference_ms / inf)
            << '\n'
            << "  avg postprocess ms     : "
            << (totals_.sum_postprocess_ms / inf) << '\n'
            << "  avg total ms / infer   : " << avg_total << '\n'
            << "  effective infer FPS    : " << fps << '\n'
            << "  model                  : " << config_.model_path << '\n'
            << "  input size             : " << config_.input_width << " x "
            << config_.input_height << '\n';
  if (!video_path_.empty()) {
    std::cout << "  annotated video frames : " << totals_.video_frames_written
              << '\n'
              << "  annotated video path   : " << video_path_ << '\n';
  }
}

}  // namespace rtslam
