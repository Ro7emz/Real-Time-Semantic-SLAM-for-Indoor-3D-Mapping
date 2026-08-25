#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include <opencv2/videoio.hpp>

#include "rtslam/frame_processor.hpp"
#include "rtslam/pipeline_config.hpp"
#include "rtslam/semantic.hpp"
#include "rtslam/semantic_dnn.hpp"

namespace rtslam {

struct SemanticRunStats {
  std::int64_t frames = 0;
  std::int64_t inferences = 0;
  std::int64_t skipped = 0;
  std::int64_t video_frames_written = 0;
  double sum_preprocess_ms = 0.0;
  double sum_inference_ms = 0.0;
  double sum_postprocess_ms = 0.0;
};

/// Optional semantic segmentation stage (OpenCV DNN / ONNX).
/// Independent of VO/mapping/loop — can run as video → semantic → display.
/// Stage 11: optional region labels + annotated VideoWriter output.
class SemanticStage final : public FrameProcessor {
 public:
  explicit SemanticStage(SemanticConfig config);

  [[nodiscard]] std::string name() const override { return "semantic"; }

  void on_start(const VideoMetadata& metadata) override;
  bool process(Frame& frame) override;
  void on_finish() override;

  [[nodiscard]] const SemanticRunStats& totals() const noexcept {
    return totals_;
  }
  [[nodiscard]] const SemanticMask& last_mask() const noexcept {
    return last_mask_;
  }

 private:
  void print_stats(std::int64_t frame_index, bool force) const;
  void ensure_video_writer(const Frame& frame);
  void close_video_writer();

  SemanticConfig config_;
  std::unique_ptr<SemanticDnnBackend> backend_;
  SemanticMask last_mask_;
  SemanticRunStats totals_;
  VideoMetadata metadata_;
  cv::VideoWriter video_writer_;
  std::string video_path_;
  bool video_writer_open_ = false;
};

}  // namespace rtslam
