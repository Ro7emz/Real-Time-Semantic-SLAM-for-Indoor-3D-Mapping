#include "rtslam/semantic.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <set>
#include <stdexcept>
#include <utility>

#include <opencv2/imgproc.hpp>

namespace rtslam {
namespace {

std::string trim_copy(std::string s) {
  const auto not_space = [](unsigned char c) { return !std::isspace(c); };
  s.erase(s.begin(), std::find_if(s.begin(), s.end(), not_space));
  s.erase(std::find_if(s.rbegin(), s.rend(), not_space).base(), s.end());
  return s;
}

}  // namespace

std::vector<std::string> load_label_names(const std::string& path) {
  std::ifstream in(path);
  if (!in) {
    throw std::runtime_error("Failed to open semantic labels file: " + path);
  }
  std::vector<std::string> names;
  std::string line;
  while (std::getline(in, line)) {
    line = trim_copy(line);
    if (line.empty() || line[0] == '#') {
      continue;
    }
    names.push_back(line);
  }
  return names;
}

std::string class_name_for_id(const std::vector<std::string>& names,
                              int class_id) {
  if (class_id < 0) {
    return "invalid";
  }
  if (static_cast<std::size_t>(class_id) >= names.size()) {
    return "class_" + std::to_string(class_id);
  }
  return names[static_cast<std::size_t>(class_id)];
}

void decode_class_argmax(const cv::Mat& logits, cv::Mat& class_ids,
                         cv::Mat* confidence) {
  cv::Mat scores = logits;
  if (scores.type() != CV_32F) {
    scores.convertTo(scores, CV_32F);
  }

  int C = 0;
  int H = 0;
  int W = 0;
  cv::Mat chw;

  if (scores.dims == 4) {
    if (scores.size[0] != 1) {
      throw std::runtime_error("decode_class_argmax: batch size must be 1.");
    }
    C = scores.size[1];
    H = scores.size[2];
    W = scores.size[3];
    int sizes[3] = {C, H, W};
    chw = scores.reshape(1, 3, sizes);
  } else if (scores.dims == 3) {
    C = scores.size[0];
    H = scores.size[1];
    W = scores.size[2];
    chw = scores;
  } else {
    throw std::runtime_error(
        "decode_class_argmax expects logits with shape [C,H,W] or [1,C,H,W].");
  }

  class_ids.create(H, W, CV_32SC1);
  cv::Mat conf;
  if (confidence) {
    conf.create(H, W, CV_32FC1);
  }

  cv::Mat contiguous = chw.isContinuous() ? chw : chw.clone();
  const float* base = contiguous.ptr<float>();
  const std::size_t plane =
      static_cast<std::size_t>(H) * static_cast<std::size_t>(W);

  for (int y = 0; y < H; ++y) {
    int* id_row = class_ids.ptr<int>(y);
    float* conf_row = confidence ? conf.ptr<float>(y) : nullptr;
    for (int x = 0; x < W; ++x) {
      const std::size_t pix =
          static_cast<std::size_t>(y) * static_cast<std::size_t>(W) +
          static_cast<std::size_t>(x);
      int best = 0;
      float best_v = base[pix];
      for (int c = 1; c < C; ++c) {
        const float v = base[static_cast<std::size_t>(c) * plane + pix];
        if (v > best_v) {
          best_v = v;
          best = c;
        }
      }
      id_row[x] = best;
      if (conf_row) {
        conf_row[x] = best_v;
      }
    }
  }
  if (confidence) {
    *confidence = conf;
  }
}

cv::Mat letterbox_bgr(const cv::Mat& bgr, int input_w, int input_h,
                      LetterboxInfo* info) {
  if (bgr.empty() || input_w < 1 || input_h < 1) {
    throw std::runtime_error("letterbox_bgr: invalid image or input size.");
  }
  LetterboxInfo meta;
  meta.orig_width = bgr.cols;
  meta.orig_height = bgr.rows;
  meta.input_width = input_w;
  meta.input_height = input_h;
  meta.scale = std::min(static_cast<double>(input_w) / bgr.cols,
                        static_cast<double>(input_h) / bgr.rows);
  const int new_w =
      std::max(1, static_cast<int>(std::round(bgr.cols * meta.scale)));
  const int new_h =
      std::max(1, static_cast<int>(std::round(bgr.rows * meta.scale)));
  meta.pad_left = (input_w - new_w) / 2;
  meta.pad_top = (input_h - new_h) / 2;
  meta.pad_right = input_w - new_w - meta.pad_left;
  meta.pad_bottom = input_h - new_h - meta.pad_top;

  cv::Mat resized;
  cv::resize(bgr, resized, cv::Size(new_w, new_h), 0, 0, cv::INTER_LINEAR);
  cv::Mat out(input_h, input_w, bgr.type(), cv::Scalar(114, 114, 114));
  resized.copyTo(out(cv::Rect(meta.pad_left, meta.pad_top, new_w, new_h)));
  if (info) {
    *info = meta;
  }
  return out;
}

cv::Mat unletterbox_mask(const cv::Mat& net_mask, const LetterboxInfo& info) {
  if (net_mask.empty()) {
    return {};
  }
  const int x0 = std::max(0, info.pad_left);
  const int y0 = std::max(0, info.pad_top);
  const int x1 = std::min(net_mask.cols, info.input_width - info.pad_right);
  const int y1 = std::min(net_mask.rows, info.input_height - info.pad_bottom);
  if (x1 <= x0 || y1 <= y0) {
    cv::Mat out;
    cv::resize(net_mask, out, cv::Size(info.orig_width, info.orig_height), 0, 0,
               cv::INTER_NEAREST);
    return out;
  }
  cv::Mat cropped = net_mask(cv::Rect(x0, y0, x1 - x0, y1 - y0)).clone();
  cv::Mat out;
  cv::resize(cropped, out, cv::Size(info.orig_width, info.orig_height), 0, 0,
             cv::INTER_NEAREST);
  return out;
}

cv::Scalar semantic_class_color(int class_id) {
  if (class_id < 0) {
    return cv::Scalar(0, 0, 0);
  }
  const int id = class_id % 256;
  const int r = (37 * id + 17) % 255;
  const int g = (59 * id + 83) % 255;
  const int b = (97 * id + 41) % 255;
  return cv::Scalar(b, g, r);
}

void semantic_class_rgb(int class_id, unsigned char& r, unsigned char& g,
                        unsigned char& b) {
  if (class_id < 0) {
    unlabeled_map_point_rgb(r, g, b);
    return;
  }
  const cv::Scalar bgr = semantic_class_color(class_id);
  r = static_cast<unsigned char>(bgr[2]);
  g = static_cast<unsigned char>(bgr[1]);
  b = static_cast<unsigned char>(bgr[0]);
}

std::vector<int> unique_class_ids(const cv::Mat& class_ids) {
  std::set<int> ids;
  if (class_ids.empty() || class_ids.type() != CV_32SC1) {
    return {};
  }
  for (int y = 0; y < class_ids.rows; ++y) {
    const int* row = class_ids.ptr<int>(y);
    for (int x = 0; x < class_ids.cols; ++x) {
      if (row[x] >= 0) {
        ids.insert(row[x]);
      }
    }
  }
  return std::vector<int>(ids.begin(), ids.end());
}

namespace {

std::string uppercase_ascii(std::string s) {
  for (char& c : s) {
    c = static_cast<char>(
        std::toupper(static_cast<unsigned char>(c)));
  }
  return s;
}

}  // namespace

std::vector<SemanticRegionLabel> find_semantic_region_labels(
    const SemanticMask& mask, int min_region_pixels, int max_labels) {
  std::vector<SemanticRegionLabel> out;
  if (!mask.valid() || min_region_pixels < 1 || max_labels == 0) {
    return out;
  }
  const std::vector<int> classes = unique_class_ids(mask.class_ids);
  cv::Mat binary(mask.height, mask.width, CV_8UC1);
  cv::Mat labels, stats, centroids;
  for (int class_id : classes) {
    binary.setTo(0);
    for (int y = 0; y < mask.height; ++y) {
      const int* id_row = mask.class_ids.ptr<int>(y);
      uchar* bin_row = binary.ptr<uchar>(y);
      for (int x = 0; x < mask.width; ++x) {
        if (id_row[x] == class_id) {
          bin_row[x] = 255;
        }
      }
    }
    const int n = cv::connectedComponentsWithStats(binary, labels, stats,
                                                   centroids, 8, CV_32S);
    for (int i = 1; i < n; ++i) {
      const int area = stats.at<int>(i, cv::CC_STAT_AREA);
      if (area < min_region_pixels) {
        continue;
      }
      SemanticRegionLabel region;
      region.class_id = class_id;
      region.area = area;
      region.centroid = cv::Point(
          static_cast<int>(std::lround(centroids.at<double>(i, 0))),
          static_cast<int>(std::lround(centroids.at<double>(i, 1))));
      out.push_back(region);
    }
  }
  std::sort(out.begin(), out.end(),
            [](const SemanticRegionLabel& a, const SemanticRegionLabel& b) {
              return a.area > b.area;
            });
  if (max_labels > 0 &&
      static_cast<int>(out.size()) > max_labels) {
    out.resize(static_cast<std::size_t>(max_labels));
  }
  return out;
}

void draw_semantic_region_labels(cv::Mat& bgr_inout, const SemanticMask& mask,
                                 int min_region_pixels, int max_labels) {
  if (bgr_inout.empty() || !mask.valid()) {
    return;
  }
  if (bgr_inout.cols != mask.width || bgr_inout.rows != mask.height) {
    return;
  }
  const auto regions =
      find_semantic_region_labels(mask, min_region_pixels, max_labels);
  for (const SemanticRegionLabel& region : regions) {
    std::string name = class_name_for_id(mask.class_names, region.class_id);
    if (name.empty()) {
      name = "ID" + std::to_string(region.class_id);
    }
    name = uppercase_ascii(std::move(name));
    const cv::Point origin(std::max(4, region.centroid.x - 20),
                           std::max(16, region.centroid.y));
    cv::putText(bgr_inout, name, origin, cv::FONT_HERSHEY_SIMPLEX, 0.55,
                cv::Scalar(0, 0, 0), 3, cv::LINE_AA);
    cv::putText(bgr_inout, name, origin, cv::FONT_HERSHEY_SIMPLEX, 0.55,
                cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
  }
}

void draw_semantic_overlay(cv::Mat& bgr_inout, const SemanticMask& mask,
                           double alpha, bool draw_legend) {
  if (bgr_inout.empty() || !mask.valid()) {
    return;
  }
  if (bgr_inout.cols != mask.width || bgr_inout.rows != mask.height) {
    return;
  }
  alpha = std::max(0.0, std::min(1.0, alpha));
  cv::Mat color(bgr_inout.size(), CV_8UC3);
  for (int y = 0; y < mask.height; ++y) {
    const int* id_row = mask.class_ids.ptr<int>(y);
    cv::Vec3b* out_row = color.ptr<cv::Vec3b>(y);
    for (int x = 0; x < mask.width; ++x) {
      const cv::Scalar c = semantic_class_color(id_row[x]);
      out_row[x] = cv::Vec3b(static_cast<uchar>(c[0]),
                             static_cast<uchar>(c[1]),
                             static_cast<uchar>(c[2]));
    }
  }
  cv::addWeighted(color, alpha, bgr_inout, 1.0 - alpha, 0.0, bgr_inout);

  if (!draw_legend) {
    return;
  }
  const std::vector<int> present = unique_class_ids(mask.class_ids);
  int y = 18;
  const int max_items = 12;
  int shown = 0;
  for (int id : present) {
    if (shown >= max_items) {
      break;
    }
    const cv::Scalar c = semantic_class_color(id);
    cv::rectangle(bgr_inout, cv::Rect(8, y - 12, 14, 14), c, cv::FILLED);
    const std::string label = class_name_for_id(mask.class_names, id);
    cv::putText(bgr_inout, label, cv::Point(28, y), cv::FONT_HERSHEY_SIMPLEX,
                0.45, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
    y += 16;
    ++shown;
  }
  if (static_cast<int>(present.size()) > max_items) {
    cv::putText(bgr_inout, "...", cv::Point(28, y), cv::FONT_HERSHEY_SIMPLEX,
                0.45, cv::Scalar(220, 220, 220), 1, cv::LINE_AA);
  }
}

}  // namespace rtslam
