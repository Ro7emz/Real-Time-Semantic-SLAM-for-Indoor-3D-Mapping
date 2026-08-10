#include "rtslam/semantic_dnn.hpp"

#include <chrono>
#include <cstring>
#include <iostream>
#include <vector>

#include <opencv2/imgproc.hpp>

namespace rtslam {
namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

cv::Mat output_to_chw_float(const cv::Mat& out) {
  cv::Mat m = out;
  if (m.type() != CV_32F) {
    m.convertTo(m, CV_32F);
  }
  // Possible layouts: [1,C,H,W], [C,H,W], [1,H,W], [H,W]
  if (m.dims == 4) {
    const int n = m.size[0];
    const int a = m.size[1];
    const int b = m.size[2];
    const int c = m.size[3];
    if (n != 1) {
      throw SemanticError("Semantic DNN output batch size must be 1.");
    }
    // [1,C,H,W] or [1,H,W,C] — prefer CHW when a is smallish (#classes).
    if (a <= 512 && b >= 8 && c >= 8) {
      // NCHW
      int sizes[3] = {a, b, c};
      return m.reshape(1, 3, sizes).clone();
    }
    if (c <= 512 && a >= 8 && b >= 8) {
      // NHWC → CHW
      cv::Mat nhwc = m.reshape(1, {a, b, c});
      std::vector<cv::Mat> chans(c);
      for (int i = 0; i < c; ++i) {
        chans[static_cast<std::size_t>(i)].create(a, b, CV_32F);
      }
      for (int y = 0; y < a; ++y) {
        for (int x = 0; x < b; ++x) {
          for (int i = 0; i < c; ++i) {
            chans[static_cast<std::size_t>(i)].at<float>(y, x) =
                nhwc.at<float>(y, x, i);
          }
        }
      }
      // Stack manually into CHW Mat
      int sizes_chw[3] = {c, a, b};
      cv::Mat chw(3, sizes_chw, CV_32F);
      for (int i = 0; i < c; ++i) {
        for (int y = 0; y < a; ++y) {
          const float* src = chans[static_cast<std::size_t>(i)].ptr<float>(y);
          float* dst = &chw.at<float>(i, y, 0);
          std::memcpy(dst, src, sizeof(float) * static_cast<std::size_t>(b));
        }
      }
      return chw;
    }
    throw SemanticError("Unsupported 4D semantic output layout.");
  }
  if (m.dims == 3) {
    return m.clone();
  }
  if (m.dims == 2 || (m.dims == 1)) {
    // Already class indices HxW
    return m;
  }
  throw SemanticError("Unsupported semantic DNN output rank.");
}

}  // namespace

SemanticDnnBackend::SemanticDnnBackend(const SemanticConfig& config,
                                       std::vector<std::string> class_names)
    : config_(config), class_names_(std::move(class_names)) {
  config_.validate();
  if (config_.model_path.empty()) {
    throw SemanticError(
        "Semantic segmentation enabled but model_path is empty. Set "
        "--semantic-model to a local ONNX file under models/semantic/.");
  }
  if (!std::filesystem::exists(config_.model_path)) {
    throw SemanticError(
        "Semantic model not found: '" + config_.model_path +
        "'. Place an ONNX segmentation model at that path (see "
        "models/semantic/README.md). Weights are not shipped in Git.");
  }
  try {
    net_ = cv::dnn::readNetFromONNX(config_.model_path);
  } catch (const cv::Exception& e) {
    throw SemanticError(std::string("Failed to load ONNX semantic model '") +
                        config_.model_path + "': " + e.what());
  }
  if (net_.empty()) {
    throw SemanticError("OpenCV DNN returned an empty network for '" +
                        config_.model_path + "'.");
  }
  net_.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
  net_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
}

SemanticMask SemanticDnnBackend::infer(const cv::Mat& bgr,
                                       std::int64_t frame_index,
                                       SemanticInferenceTiming* timing) {
  if (bgr.empty()) {
    throw SemanticError("Semantic inference received an empty frame.");
  }
  SemanticInferenceTiming local{};
  SemanticInferenceTiming& t = timing ? *timing : local;

  const auto t0 = Clock::now();
  LetterboxInfo letter;
  cv::Mat boxed =
      letterbox_bgr(bgr, config_.input_width, config_.input_height, &letter);

  // ImageNet-style: (pixel * scale - mean) / std in RGB when swap_rb is set.
  // Applied manually so per-channel std is supported (blobFromImage cannot).
  cv::Mat scaled;
  boxed.convertTo(scaled, CV_32FC3, config_.blob_scale);
  if (config_.swap_rb) {
    cv::cvtColor(scaled, scaled, cv::COLOR_BGR2RGB);
  }
  std::vector<cv::Mat> ch(3);
  cv::split(scaled, ch);
  ch[0] = (ch[0] - static_cast<float>(config_.mean0)) /
          static_cast<float>(config_.std0);
  ch[1] = (ch[1] - static_cast<float>(config_.mean1)) /
          static_cast<float>(config_.std1);
  ch[2] = (ch[2] - static_cast<float>(config_.mean2)) /
          static_cast<float>(config_.std2);
  cv::Mat normalized;
  cv::merge(ch, normalized);
  cv::Mat blob = cv::dnn::blobFromImage(
      normalized, 1.0, cv::Size(config_.input_width, config_.input_height),
      cv::Scalar(), false, false, CV_32F);
  const auto t1 = Clock::now();
  t.preprocess_ms = elapsed_ms(t0, t1);

  net_.setInput(blob);
  cv::Mat out;
  try {
    out = net_.forward();
  } catch (const cv::Exception& e) {
    throw SemanticError(std::string("Semantic DNN forward failed: ") + e.what());
  }
  const auto t2 = Clock::now();
  t.inference_ms = elapsed_ms(t1, t2);

  SemanticMask mask;
  mask.frame_index = frame_index;
  mask.width = bgr.cols;
  mask.height = bgr.rows;
  mask.class_names = class_names_;
  mask.from_inference = true;

  cv::Mat net_ids;
  cv::Mat net_conf;
  if (out.dims >= 3 && (out.dims == 4 || out.size[0] > 1 || out.channels() > 1 ||
                        (out.dims == 3 && out.size[0] > 1))) {
    cv::Mat chw = output_to_chw_float(out);
    if (chw.dims == 3 && chw.size[0] > 1) {
      decode_class_argmax(chw, net_ids, &net_conf);
    } else if (chw.dims == 2 || (chw.dims == 3 && chw.size[0] == 1)) {
      cv::Mat flat = chw.dims == 3 ? chw.reshape(1, chw.size[1]) : chw;
      flat.convertTo(net_ids, CV_32SC1);
    } else {
      throw SemanticError("Could not decode semantic network output.");
    }
  } else {
    // HxW class map
    out.convertTo(net_ids, CV_32SC1);
  }

  // Many ADE20K ONNX exports emit stride-4 / stride-8 logits; align to the
  // letterbox grid before cropping pads.
  if (!net_ids.empty() && (net_ids.cols != config_.input_width ||
                           net_ids.rows != config_.input_height)) {
    cv::Mat up;
    cv::resize(net_ids, up,
               cv::Size(config_.input_width, config_.input_height), 0, 0,
               cv::INTER_NEAREST);
    net_ids = up;
  }
  if (!net_conf.empty() && (net_conf.cols != config_.input_width ||
                            net_conf.rows != config_.input_height)) {
    cv::Mat up;
    cv::resize(net_conf, up,
               cv::Size(config_.input_width, config_.input_height), 0, 0,
               cv::INTER_LINEAR);
    net_conf = up;
  }

  mask.class_ids = unletterbox_mask(net_ids, letter);
  if (!net_conf.empty()) {
    mask.confidence = unletterbox_mask(net_conf, letter);
    if (mask.confidence.type() != CV_32FC1) {
      mask.confidence.convertTo(mask.confidence, CV_32FC1);
    }
  }
  if (mask.class_ids.type() != CV_32SC1) {
    mask.class_ids.convertTo(mask.class_ids, CV_32SC1);
  }
  mask.width = mask.class_ids.cols;
  mask.height = mask.class_ids.rows;

  const auto t3 = Clock::now();
  t.postprocess_ms = elapsed_ms(t2, t3);
  return mask;
}

}  // namespace rtslam
