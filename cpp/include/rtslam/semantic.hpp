#pragma once

#include <cstdint>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include <opencv2/core.hpp>

namespace rtslam {

/// Metadata describing letterbox resize used for network input.
struct LetterboxInfo {
  int orig_width = 0;
  int orig_height = 0;
  int input_width = 0;
  int input_height = 0;
  double scale = 1.0;
  int pad_left = 0;
  int pad_top = 0;
  int pad_right = 0;
  int pad_bottom = 0;
};

/// Per-frame semantic segmentation result for Stage 9 / Stage 10 consumers.
struct SemanticMask {
  std::int64_t frame_index = -1;
  int width = 0;
  int height = 0;

  /// CV_32SC1 class-id image at original frame resolution (or empty).
  cv::Mat class_ids;

  /// Optional CV_32FC1 confidence / max-score map (may be empty).
  cv::Mat confidence;

  /// Class names aligned with id indices when available.
  std::vector<std::string> class_names;

  /// True when this mask was produced by a fresh network inference.
  bool from_inference = false;

  [[nodiscard]] bool valid() const noexcept {
    return !class_ids.empty() && class_ids.type() == CV_32SC1 && width > 0 &&
           height > 0 && class_ids.cols == width && class_ids.rows == height;
  }

  void clear() {
    frame_index = -1;
    width = 0;
    height = 0;
    class_ids.release();
    confidence.release();
    class_names.clear();
    from_inference = false;
  }
};

/// Loads one class name per line. Empty lines and `#` comments are skipped.
[[nodiscard]] std::vector<std::string> load_label_names(
    const std::string& path);

[[nodiscard]] std::string class_name_for_id(
    const std::vector<std::string>& names, int class_id);

/// Argmax over channel dimension of logits [C,H,W] or [1,C,H,W] (CV_32F).
/// Writes CV_32SC1 class map and optional CV_32FC1 max-score map.
void decode_class_argmax(const cv::Mat& logits, cv::Mat& class_ids,
                         cv::Mat* confidence = nullptr);

/// Letterbox BGR image into (input_w x input_h) with gray pad (114,114,114).
/// Preserves aspect ratio. Returns the letterboxed BGR image.
cv::Mat letterbox_bgr(const cv::Mat& bgr, int input_w, int input_h,
                      LetterboxInfo* info);

/// Maps a network-resolution class mask back to the original frame size,
/// discarding letterbox padding.
cv::Mat unletterbox_mask(const cv::Mat& net_mask, const LetterboxInfo& info);

/// Distinct BGR colour for a class id (deterministic palette).
cv::Scalar semantic_class_color(int class_id);

/// Deterministic RGB (0–254) for a semantic class id. Same id → same RGB.
/// For class_id < 0 returns the neutral unlabeled colour (180,180,180).
void semantic_class_rgb(int class_id, unsigned char& r, unsigned char& g,
                        unsigned char& b);

/// Neutral RGB used for MapPoints without a semantic label.
inline void unlabeled_map_point_rgb(unsigned char& r, unsigned char& g,
                                    unsigned char& b) {
  r = 180;
  g = 180;
  b = 180;
}

/// One on-image label candidate from a connected semantic region.
struct SemanticRegionLabel {
  int class_id = -1;
  int area = 0;
  cv::Point centroid{0, 0};
};

/// Finds large connected regions suitable for on-image class labels.
/// Results are sorted by area (descending) and truncated to max_labels.
[[nodiscard]] std::vector<SemanticRegionLabel> find_semantic_region_labels(
    const SemanticMask& mask, int min_region_pixels, int max_labels);

/// Draws uppercase class names at region centroids (with a dark outline).
void draw_semantic_region_labels(cv::Mat& bgr_inout, const SemanticMask& mask,
                                 int min_region_pixels = 2500,
                                 int max_labels = 12);

/// Blends a semi-transparent class-colour overlay onto bgr_inout.
/// If draw_legend is true, draws a compact legend of classes present in-frame.
void draw_semantic_overlay(cv::Mat& bgr_inout, const SemanticMask& mask,
                           double alpha = 0.45, bool draw_legend = true);

/// Returns sorted unique class ids present in a CV_32SC1 mask (excluding <0).
[[nodiscard]] std::vector<int> unique_class_ids(const cv::Mat& class_ids);

}  // namespace rtslam
