#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "rtslam/pipeline_config.hpp"

namespace rtslam {

/// Chessboard geometry used for calibration.
///
/// board_cols and board_rows are the number of *inner* corners (the points
/// OpenCV detects), not the number of black/white squares. A printed board
/// with 9 x 6 squares has 8 x 5 inner corners.
struct ChessboardSpec {
  int board_cols = 9;
  int board_rows = 6;
  double square_size = 0.025;  // metres by default

  /// @throws CalibrationError if dimensions or square size are invalid.
  void validate() const;

  [[nodiscard]] cv::Size pattern_size() const {
    return {board_cols, board_rows};
  }

  /// Object points in the board plane, Z = 0, spaced by square_size.
  [[nodiscard]] std::vector<cv::Point3f> object_points() const;
};

/// One accepted calibration observation.
struct CalibrationView {
  std::vector<cv::Point2f> image_points;
  cv::Size image_size;
  std::int64_t frame_index = -1;
};

/// Full result of a successful calibrateCamera run.
struct CalibrationResult {
  CameraConfig camera;
  double rms_error = 0.0;
  double mean_reprojection_error = 0.0;
  std::vector<double> per_view_errors;
  std::vector<cv::Mat> rotations;
  std::vector<cv::Mat> translations;
};

/// Detects chessboard corners with findChessboardCornersSB when available,
/// falling back to findChessboardCorners + cornerSubPix.
class ChessboardDetector {
 public:
  explicit ChessboardDetector(ChessboardSpec board);

  /// Attempts detection on a BGR or gray frame.
  /// @return true and fills `corners` (ordered) when the full board is found.
  bool detect(const cv::Mat& image, std::vector<cv::Point2f>& corners) const;

  [[nodiscard]] const ChessboardSpec& board() const noexcept { return board_; }

 private:
  ChessboardSpec board_;
};

/// Collects diverse board observations and rejects near-duplicates.
class CalibrationCollector {
 public:
  struct Options {
    /// Minimum Euclidean distance between successive accepted corner
    /// centroids, in pixels. Prevents filling the set with nearly identical
    /// frames.
    double min_centroid_distance_px = 40.0;

    /// Minimum mean per-corner displacement versus the last accepted view.
    double min_mean_corner_distance_px = 8.0;

    int min_views = 10;
  };

  explicit CalibrationCollector(ChessboardSpec board, Options options = {});

  /// Tries to accept a detection. Returns false when the view is too similar
  /// to an already accepted one, or when sizes are inconsistent.
  /// @throws CalibrationError on empty corners, size mismatch, or invalid
  ///         board.
  bool try_accept(const std::vector<cv::Point2f>& corners, cv::Size image_size,
                  std::int64_t frame_index = -1);

  [[nodiscard]] std::size_t size() const noexcept { return views_.size(); }
  [[nodiscard]] int min_views() const noexcept { return options_.min_views; }
  [[nodiscard]] bool has_enough_views() const noexcept {
    return static_cast<int>(views_.size()) >= options_.min_views;
  }
  [[nodiscard]] const std::vector<CalibrationView>& views() const noexcept {
    return views_;
  }
  [[nodiscard]] const ChessboardSpec& board() const noexcept { return board_; }
  [[nodiscard]] cv::Size image_size() const noexcept { return image_size_; }

  void clear();

 private:
  ChessboardSpec board_;
  Options options_;
  std::vector<CalibrationView> views_;
  cv::Size image_size_;
  cv::Point2f last_centroid_{0.f, 0.f};
  bool has_last_ = false;
};

/// Runs OpenCV camera calibration on a set of collected views.
class CameraCalibrator {
 public:
  /// @throws CalibrationError when there are too few views, inconsistent
  ///         sizes, non-finite results, or OpenCV fails.
  static CalibrationResult calibrate(const CalibrationCollector& collector,
                                     const std::string& camera_name = {});
};

/// Draws detected corners and an accept/reject banner onto a BGR image.
void draw_calibration_overlay(cv::Mat& bgr,
                              const std::vector<cv::Point2f>& corners,
                              cv::Size pattern_size, bool found, bool accepted,
                              int accepted_count, int min_views,
                              const std::string& status_line = {});

}  // namespace rtslam
