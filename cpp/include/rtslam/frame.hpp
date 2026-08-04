#pragma once

#include <cstdint>

#include <opencv2/core.hpp>

namespace rtslam {

/// A single decoded video frame together with the metadata that later stages
/// (visual odometry, mapping) need in order to relate frames in time.
struct Frame {
  cv::Mat image;

  /// Zero-based index of the frame in decode order.
  std::int64_t index = -1;

  /// Presentation timestamp in milliseconds, as reported by the container.
  /// Falls back to index / fps when the container does not provide one.
  double timestamp_ms = 0.0;

  [[nodiscard]] bool empty() const noexcept { return image.empty(); }
};

}  // namespace rtslam
