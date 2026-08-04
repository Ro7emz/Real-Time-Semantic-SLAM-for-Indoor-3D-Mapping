#pragma once

#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>

#include <opencv2/videoio.hpp>

#include "rtslam/frame.hpp"

namespace rtslam {

/// Thrown when a video file cannot be located, opened or decoded.
class VideoSourceError : public std::runtime_error {
 public:
  explicit VideoSourceError(const std::string& message)
      : std::runtime_error(message) {}
};

/// Static properties of a video stream, read once when the source is opened.
struct VideoMetadata {
  int width = 0;
  int height = 0;

  /// Frame rate reported by the container. May be 0 for some streams.
  double fps = 0.0;

  /// Frame count reported by the container. This is an estimate for many
  /// codecs, so it may differ from the number of frames actually decoded.
  std::int64_t reported_frame_count = 0;

  /// Four character codec identifier, empty when unavailable.
  std::string fourcc;

  /// Duration derived from the reported frame count and frame rate.
  [[nodiscard]] double duration_seconds() const noexcept {
    return fps > 0.0 ? static_cast<double>(reported_frame_count) / fps : 0.0;
  }
};

/// RAII wrapper around cv::VideoCapture for file or webcam input.
///
/// File construction validates the path and fails loudly. Camera construction
/// opens the given device index. A successfully constructed VideoSource is
/// always ready to decode.
class VideoSource {
 public:
  /// Opens `path` for decoding.
  /// @throws VideoSourceError if the path does not exist, is not a regular
  ///         file, cannot be opened by OpenCV, or yields no decodable frame.
  explicit VideoSource(const std::filesystem::path& path);

  /// Opens webcam `camera_index` (0 is usually the default device).
  /// @throws VideoSourceError if the device cannot be opened.
  explicit VideoSource(int camera_index);

  VideoSource(const VideoSource&) = delete;
  VideoSource& operator=(const VideoSource&) = delete;

  // Implemented by hand because cv::VideoCapture declares a destructor and so
  // has no move constructor of its own.
  VideoSource(VideoSource&& other) noexcept;
  VideoSource& operator=(VideoSource&& other) noexcept;

  ~VideoSource() = default;

  /// Decodes the next frame into `frame`.
  /// @return false once the stream is exhausted (files) or the device fails.
  bool read(Frame& frame);

  [[nodiscard]] const VideoMetadata& metadata() const noexcept {
    return metadata_;
  }

  [[nodiscard]] const std::filesystem::path& path() const noexcept {
    return path_;
  }

  [[nodiscard]] bool is_camera() const noexcept { return is_camera_; }

  /// Number of frames handed out by read() so far.
  [[nodiscard]] std::int64_t frames_read() const noexcept {
    return frames_read_;
  }

  [[nodiscard]] bool is_open() const { return capture_.isOpened(); }

  void release();

 private:
  void finish_open();

  std::filesystem::path path_;
  cv::VideoCapture capture_;
  VideoMetadata metadata_;
  std::int64_t frames_read_ = 0;
  bool is_camera_ = false;
};

}  // namespace rtslam
