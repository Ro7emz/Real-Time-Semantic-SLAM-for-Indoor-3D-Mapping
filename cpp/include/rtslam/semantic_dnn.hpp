#pragma once

#include <filesystem>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/dnn.hpp>

#include "rtslam/pipeline_config.hpp"
#include "rtslam/semantic.hpp"

namespace rtslam {

struct SemanticInferenceTiming {
  double preprocess_ms = 0.0;
  double inference_ms = 0.0;
  double postprocess_ms = 0.0;

  [[nodiscard]] double total_ms() const noexcept {
    return preprocess_ms + inference_ms + postprocess_ms;
  }
};

/// OpenCV DNN ONNX semantic segmentation backend (ADE20K-style multi-class).
class SemanticDnnBackend {
 public:
  /// Loads an ONNX model. Throws SemanticError / SemanticConfigError on failure.
  SemanticDnnBackend(const SemanticConfig& config,
                     std::vector<std::string> class_names);

  [[nodiscard]] const std::vector<std::string>& class_names() const noexcept {
    return class_names_;
  }

  [[nodiscard]] cv::Size input_size() const noexcept {
    return {config_.input_width, config_.input_height};
  }

  /// Runs letterbox → blob → forward → argmax → unletterbox.
  SemanticMask infer(const cv::Mat& bgr, std::int64_t frame_index,
                     SemanticInferenceTiming* timing = nullptr);

 private:
  SemanticConfig config_;
  std::vector<std::string> class_names_;
  cv::dnn::Net net_;
};

}  // namespace rtslam
