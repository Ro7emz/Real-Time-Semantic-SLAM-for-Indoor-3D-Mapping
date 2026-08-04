#include "rtslam/display_stage.hpp"

#include <utility>

#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

namespace rtslam {
namespace {

constexpr int kEscapeKey = 27;

}  // namespace

DisplayStage::DisplayStage(Options options) : options_(std::move(options)) {
  if (!(options_.scale > 0.0)) {
    options_.scale = 1.0;
  }
  if (options_.wait_key_ms < 1) {
    options_.wait_key_ms = 1;
  }
}

DisplayStage::~DisplayStage() { close_window(); }

void DisplayStage::on_start(const VideoMetadata& metadata) {
  cv::namedWindow(options_.window_name, cv::WINDOW_NORMAL);
  window_open_ = true;

  const int width = static_cast<int>(metadata.width * options_.scale);
  const int height = static_cast<int>(metadata.height * options_.scale);
  if (width > 0 && height > 0) {
    cv::resizeWindow(options_.window_name, width, height);
  }
}

bool DisplayStage::process(const Frame& frame) {
  if (frame.empty()) {
    return true;
  }
  if (!window_open_) {
    on_start(VideoMetadata{});
  }

  if (options_.scale == 1.0) {
    cv::imshow(options_.window_name, frame.image);
  } else {
    cv::resize(frame.image, scaled_, cv::Size(), options_.scale, options_.scale,
               cv::INTER_AREA);
    cv::imshow(options_.window_name, scaled_);
  }

  const int key = cv::waitKey(options_.wait_key_ms) & 0xFF;
  if (key == kEscapeKey || key == 'q' || key == 'Q') {
    aborted_ = true;
    return false;
  }
  return true;
}

void DisplayStage::on_finish() { close_window(); }

void DisplayStage::close_window() {
  if (!window_open_) {
    return;
  }
  window_open_ = false;
  try {
    cv::destroyWindow(options_.window_name);
    // Give the GUI backend a chance to process the destroy event.
    cv::waitKey(1);
  } catch (const cv::Exception&) {
    // A window can already be gone if the user closed it; nothing to do.
  }
}

}  // namespace rtslam
