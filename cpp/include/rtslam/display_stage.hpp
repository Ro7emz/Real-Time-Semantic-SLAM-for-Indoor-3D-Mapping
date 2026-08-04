#pragma once

#include <string>

#include "rtslam/frame_processor.hpp"

namespace rtslam {

/// Shows every frame in a resizable window and lets the user abort the run by
/// pressing Esc or 'q'.
class DisplayStage final : public FrameProcessor {
 public:
  struct Options {
    std::string window_name = "rtslam :: video";

    /// Uniform scale applied before display. Values <= 0 are treated as 1.0.
    double scale = 1.0;

    /// Milliseconds handed to cv::waitKey. Must be >= 1 for the window to
    /// refresh and to report key presses.
    int wait_key_ms = 1;
  };

  explicit DisplayStage(Options options = {});
  ~DisplayStage() override;

  [[nodiscard]] std::string name() const override { return "display"; }

  void on_start(const VideoMetadata& metadata) override;
  bool process(const Frame& frame) override;
  void on_finish() override;

  /// True when the user asked to stop via the keyboard.
  [[nodiscard]] bool aborted_by_user() const noexcept { return aborted_; }

 private:
  void close_window();

  Options options_;
  cv::Mat scaled_;
  bool window_open_ = false;
  bool aborted_ = false;
};

}  // namespace rtslam
