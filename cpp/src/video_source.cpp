#include "rtslam/video_source.hpp"

#include <array>
#include <cmath>
#include <system_error>
#include <utility>

namespace rtslam {
namespace {

std::string decode_fourcc(double raw) {
  const auto code = static_cast<unsigned int>(std::lround(raw));
  if (code == 0) {
    return {};
  }

  std::array<char, 4> chars{};
  for (std::size_t i = 0; i < chars.size(); ++i) {
    chars[i] = static_cast<char>((code >> (8 * i)) & 0xFF);
    if (chars[i] < ' ' || chars[i] > '~') {
      return {};
    }
  }
  return std::string(chars.data(), chars.size());
}

VideoMetadata read_metadata(cv::VideoCapture& capture, bool is_camera) {
  VideoMetadata metadata;
  metadata.width = static_cast<int>(capture.get(cv::CAP_PROP_FRAME_WIDTH));
  metadata.height = static_cast<int>(capture.get(cv::CAP_PROP_FRAME_HEIGHT));

  const double fps = capture.get(cv::CAP_PROP_FPS);
  metadata.fps = std::isfinite(fps) && fps > 0.0 ? fps : 0.0;

  if (!is_camera) {
    const double count = capture.get(cv::CAP_PROP_FRAME_COUNT);
    metadata.reported_frame_count =
        std::isfinite(count) && count > 0.0
            ? static_cast<std::int64_t>(std::llround(count))
            : 0;
    metadata.fourcc = decode_fourcc(capture.get(cv::CAP_PROP_FOURCC));
  } else {
    metadata.reported_frame_count = 0;
    metadata.fourcc = "live";
  }
  return metadata;
}

}  // namespace

void VideoSource::finish_open() {
  metadata_ = read_metadata(capture_, is_camera_);
  if (metadata_.width <= 0 || metadata_.height <= 0) {
    // Some webcams report 0 until the first frame is grabbed.
    Frame probe;
    if (!read(probe) || probe.empty()) {
      throw VideoSourceError("Opened '" + path_.string() +
                             "' but could not read a valid frame.");
    }
    metadata_.width = probe.image.cols;
    metadata_.height = probe.image.rows;
    // Rewind files so the probe frame is not skipped; cameras cannot rewind.
    if (!is_camera_) {
      capture_.set(cv::CAP_PROP_POS_FRAMES, 0);
      frames_read_ = 0;
    }
  }
  if (metadata_.width <= 0 || metadata_.height <= 0) {
    throw VideoSourceError("Source '" + path_.string() +
                           "' reports an invalid resolution (" +
                           std::to_string(metadata_.width) + "x" +
                           std::to_string(metadata_.height) + ").");
  }
}

VideoSource::VideoSource(const std::filesystem::path& path) : path_(path) {
  if (path_.empty()) {
    throw VideoSourceError("No video path was provided.");
  }

  std::error_code ec;
  const std::filesystem::file_status status = std::filesystem::status(path_, ec);

  // A missing file is reported through the status on some implementations and
  // through the error code on others, so check the specific case first.
  if (status.type() == std::filesystem::file_type::not_found) {
    throw VideoSourceError("Video file does not exist: '" + path_.string() +
                           "'.");
  }
  if (ec) {
    throw VideoSourceError("Cannot access '" + path_.string() +
                           "': " + ec.message());
  }
  if (std::filesystem::is_directory(status)) {
    throw VideoSourceError("Expected a video file but '" + path_.string() +
                           "' is a directory.");
  }
  if (!std::filesystem::is_regular_file(status)) {
    throw VideoSourceError("'" + path_.string() +
                           "' is not a regular file and cannot be decoded.");
  }

  if (!capture_.open(path_.string(), cv::CAP_ANY)) {
    throw VideoSourceError(
        "OpenCV failed to open '" + path_.string() +
        "'. The file may be corrupt or its codec may not be supported by this "
        "OpenCV build.");
  }

  finish_open();
}

VideoSource::VideoSource(int camera_index)
    : path_("camera:" + std::to_string(camera_index)), is_camera_(true) {
  if (camera_index < 0) {
    throw VideoSourceError("Camera index must not be negative.");
  }
  if (!capture_.open(camera_index, cv::CAP_ANY)) {
    throw VideoSourceError("Failed to open camera index " +
                           std::to_string(camera_index) +
                           ". Check that the device is connected and free.");
  }
  finish_open();
}

VideoSource::VideoSource(VideoSource&& other) noexcept
    : path_(std::move(other.path_)),
      capture_(other.capture_),
      metadata_(std::move(other.metadata_)),
      frames_read_(other.frames_read_),
      is_camera_(other.is_camera_) {
  // cv::VideoCapture shares its decoder through a reference counted pointer,
  // so dropping the moved-from handle leaves this instance fully functional.
  other.capture_.release();
  other.frames_read_ = 0;
  other.is_camera_ = false;
}

VideoSource& VideoSource::operator=(VideoSource&& other) noexcept {
  if (this != &other) {
    capture_.release();
    path_ = std::move(other.path_);
    capture_ = other.capture_;
    metadata_ = std::move(other.metadata_);
    frames_read_ = other.frames_read_;
    is_camera_ = other.is_camera_;
    other.capture_.release();
    other.frames_read_ = 0;
    other.is_camera_ = false;
  }
  return *this;
}

bool VideoSource::read(Frame& frame) {
  if (!capture_.isOpened()) {
    return false;
  }

  // Query the timestamp before grabbing, so it refers to the frame returned.
  const double position_ms = capture_.get(cv::CAP_PROP_POS_MSEC);

  if (!capture_.read(frame.image) || frame.image.empty()) {
    return false;
  }

  frame.index = frames_read_;
  if (std::isfinite(position_ms) && position_ms > 0.0) {
    frame.timestamp_ms = position_ms;
  } else if (metadata_.fps > 0.0) {
    frame.timestamp_ms =
        1000.0 * static_cast<double>(frames_read_) / metadata_.fps;
  } else {
    frame.timestamp_ms = 0.0;
  }

  ++frames_read_;
  return true;
}

void VideoSource::release() {
  if (capture_.isOpened()) {
    capture_.release();
  }
}

}  // namespace rtslam
