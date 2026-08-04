#include "rtslam/camera_calibration.hpp"

#include <cmath>
#include <sstream>

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

namespace rtslam {
namespace {

bool all_finite(const std::vector<cv::Point2f>& points) {
  for (const auto& p : points) {
    if (!std::isfinite(p.x) || !std::isfinite(p.y)) {
      return false;
    }
  }
  return true;
}

cv::Point2f centroid_of(const std::vector<cv::Point2f>& points) {
  cv::Point2f sum(0.f, 0.f);
  for (const auto& p : points) {
    sum += p;
  }
  const float n = static_cast<float>(points.size());
  return {sum.x / n, sum.y / n};
}

double mean_corner_distance(const std::vector<cv::Point2f>& a,
                            const std::vector<cv::Point2f>& b) {
  if (a.size() != b.size() || a.empty()) {
    return 0.0;
  }
  double total = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double dx = static_cast<double>(a[i].x - b[i].x);
    const double dy = static_cast<double>(a[i].y - b[i].y);
    total += std::sqrt(dx * dx + dy * dy);
  }
  return total / static_cast<double>(a.size());
}

double point_distance(cv::Point2f a, cv::Point2f b) {
  const double dx = static_cast<double>(a.x - b.x);
  const double dy = static_cast<double>(a.y - b.y);
  return std::sqrt(dx * dx + dy * dy);
}

}  // namespace

void ChessboardSpec::validate() const {
  if (board_cols < 2 || board_rows < 2) {
    throw CalibrationError(
        "Chessboard inner-corner dimensions must be at least 2x2. "
        "Remember: board_cols/board_rows count inner corners, not squares.");
  }
  if (!(square_size > 0.0) || !std::isfinite(square_size)) {
    throw CalibrationError(
        "Chessboard square_size must be a finite value greater than 0.");
  }
}

std::vector<cv::Point3f> ChessboardSpec::object_points() const {
  validate();
  std::vector<cv::Point3f> points;
  points.reserve(static_cast<std::size_t>(board_cols * board_rows));
  for (int r = 0; r < board_rows; ++r) {
    for (int c = 0; c < board_cols; ++c) {
      points.emplace_back(static_cast<float>(c * square_size),
                          static_cast<float>(r * square_size), 0.f);
    }
  }
  return points;
}

ChessboardDetector::ChessboardDetector(ChessboardSpec board)
    : board_(std::move(board)) {
  board_.validate();
}

bool ChessboardDetector::detect(const cv::Mat& image,
                                std::vector<cv::Point2f>& corners) const {
  corners.clear();
  if (image.empty()) {
    return false;
  }

  cv::Mat gray;
  if (image.channels() == 1) {
    gray = image;
  } else {
    cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
  }

  const cv::Size pattern = board_.pattern_size();
  bool found = cv::findChessboardCornersSB(
      gray, pattern, corners,
      cv::CALIB_CB_EXHAUSTIVE | cv::CALIB_CB_ACCURACY);

  if (!found) {
    found = cv::findChessboardCorners(
        gray, pattern, corners,
        cv::CALIB_CB_ADAPTIVE_THRESH | cv::CALIB_CB_NORMALIZE_IMAGE |
            cv::CALIB_CB_FAST_CHECK);
    if (found) {
      cv::cornerSubPix(
          gray, corners, cv::Size(11, 11), cv::Size(-1, -1),
          cv::TermCriteria(cv::TermCriteria::EPS + cv::TermCriteria::COUNT, 40,
                           0.001));
    }
  }

  if (!found ||
      corners.size() !=
          static_cast<std::size_t>(board_.board_cols * board_.board_rows) ||
      !all_finite(corners)) {
    corners.clear();
    return false;
  }
  return true;
}

CalibrationCollector::CalibrationCollector(ChessboardSpec board,
                                           Options options)
    : board_(std::move(board)), options_(std::move(options)) {
  board_.validate();
  if (options_.min_views < 3) {
    throw CalibrationError(
        "Calibration requires at least 3 accepted views (min_views >= 3).");
  }
  if (!(options_.min_centroid_distance_px >= 0.0) ||
      !(options_.min_mean_corner_distance_px >= 0.0)) {
    throw CalibrationError(
        "Diversity thresholds must be non-negative finite numbers.");
  }
}

bool CalibrationCollector::try_accept(const std::vector<cv::Point2f>& corners,
                                      cv::Size image_size,
                                      std::int64_t frame_index) {
  board_.validate();
  const std::size_t expected =
      static_cast<std::size_t>(board_.board_cols * board_.board_rows);
  if (corners.size() != expected) {
    throw CalibrationError("Corner count does not match the chessboard "
                           "specification.");
  }
  if (!all_finite(corners)) {
    throw CalibrationError("Detected corners contain non-finite coordinates.");
  }
  if (image_size.width <= 0 || image_size.height <= 0) {
    throw CalibrationError("Calibration views require a positive image size.");
  }
  if (!image_size_.empty() && image_size_ != image_size) {
    throw CalibrationError(
        "Inconsistent image resolution across calibration views (" +
        std::to_string(image_size_.width) + "x" +
        std::to_string(image_size_.height) + " vs " +
        std::to_string(image_size.width) + "x" +
        std::to_string(image_size.height) + ").");
  }

  const cv::Point2f centroid = centroid_of(corners);
  if (has_last_) {
    const double centroid_dist = point_distance(centroid, last_centroid_);
    const double mean_dist =
        mean_corner_distance(corners, views_.back().image_points);
    if (centroid_dist < options_.min_centroid_distance_px &&
        mean_dist < options_.min_mean_corner_distance_px) {
      return false;
    }
  }

  CalibrationView view;
  view.image_points = corners;
  view.image_size = image_size;
  view.frame_index = frame_index;
  views_.push_back(std::move(view));
  image_size_ = image_size;
  last_centroid_ = centroid;
  has_last_ = true;
  return true;
}

void CalibrationCollector::clear() {
  views_.clear();
  image_size_ = {};
  last_centroid_ = {};
  has_last_ = false;
}

CalibrationResult CameraCalibrator::calibrate(
    const CalibrationCollector& collector, const std::string& camera_name) {
  const ChessboardSpec& board = collector.board();
  board.validate();

  if (!collector.has_enough_views()) {
    throw CalibrationError(
        "Insufficient calibration observations: have " +
        std::to_string(collector.size()) + ", need at least " +
        std::to_string(collector.min_views()) + ".");
  }

  const cv::Size image_size = collector.image_size();
  if (image_size.width <= 0 || image_size.height <= 0) {
    throw CalibrationError("Calibration image size is invalid.");
  }

  const std::vector<cv::Point3f> object = board.object_points();
  std::vector<std::vector<cv::Point3f>> object_points(
      collector.size(), object);
  std::vector<std::vector<cv::Point2f>> image_points;
  image_points.reserve(collector.size());
  for (const auto& view : collector.views()) {
    if (view.image_size != image_size) {
      throw CalibrationError(
          "Inconsistent resolutions inside the calibration collector.");
    }
    image_points.push_back(view.image_points);
  }

  cv::Mat camera_matrix = cv::Mat::eye(3, 3, CV_64F);
  cv::Mat dist_coeffs = cv::Mat::zeros(8, 1, CV_64F);
  std::vector<cv::Mat> rvecs;
  std::vector<cv::Mat> tvecs;

  double rms = 0.0;
  try {
    rms = cv::calibrateCamera(object_points, image_points, image_size,
                              camera_matrix, dist_coeffs, rvecs, tvecs,
                              cv::CALIB_FIX_K4 | cv::CALIB_FIX_K5 |
                                  cv::CALIB_FIX_K6);
  } catch (const cv::Exception& e) {
    throw CalibrationError(std::string("OpenCV calibrateCamera failed: ") +
                           e.what());
  }

  if (!std::isfinite(rms) || rms < 0.0) {
    throw CalibrationError("calibrateCamera returned a non-finite RMS.");
  }

  std::vector<double> per_view;
  per_view.reserve(image_points.size());
  double sum_error = 0.0;
  std::size_t total_points = 0;

  for (std::size_t i = 0; i < image_points.size(); ++i) {
    std::vector<cv::Point2f> projected;
    cv::projectPoints(object_points[i], rvecs[i], tvecs[i], camera_matrix,
                      dist_coeffs, projected);
    double view_sum = 0.0;
    for (std::size_t j = 0; j < projected.size(); ++j) {
      const double dx =
          static_cast<double>(projected[j].x - image_points[i][j].x);
      const double dy =
          static_cast<double>(projected[j].y - image_points[i][j].y);
      const double err = std::sqrt(dx * dx + dy * dy);
      if (!std::isfinite(err)) {
        throw CalibrationError(
            "Non-finite reprojection error while validating the calibration.");
      }
      view_sum += err;
    }
    const double view_mean = view_sum / static_cast<double>(projected.size());
    per_view.push_back(view_mean);
    sum_error += view_sum;
    total_points += projected.size();
  }

  const double mean_error =
      total_points > 0 ? sum_error / static_cast<double>(total_points) : 0.0;

  CalibrationResult result;
  result.rms_error = rms;
  result.mean_reprojection_error = mean_error;
  result.per_view_errors = std::move(per_view);
  result.rotations = std::move(rvecs);
  result.translations = std::move(tvecs);

  result.camera.name = camera_name.empty() ? "calibrated_camera" : camera_name;
  result.camera.width = image_size.width;
  result.camera.height = image_size.height;
  result.camera.fx = camera_matrix.at<double>(0, 0);
  result.camera.fy = camera_matrix.at<double>(1, 1);
  result.camera.cx = camera_matrix.at<double>(0, 2);
  result.camera.cy = camera_matrix.at<double>(1, 2);
  result.camera.distortion.clear();
  // Persist the common 5-coefficient model (k1,k2,p1,p2,k3).
  const int n_coeffs = std::min(5, dist_coeffs.rows);
  for (int i = 0; i < n_coeffs; ++i) {
    result.camera.distortion.push_back(dist_coeffs.at<double>(i, 0));
  }
  result.camera.rms_error = rms;
  result.camera.mean_reprojection_error = mean_error;
  result.camera.board_cols = board.board_cols;
  result.camera.board_rows = board.board_rows;
  result.camera.square_size = board.square_size;
  result.camera.num_views = static_cast<int>(collector.size());

  result.camera.validate_calibrated();
  return result;
}

void draw_calibration_overlay(cv::Mat& bgr,
                              const std::vector<cv::Point2f>& corners,
                              cv::Size pattern_size, bool found, bool accepted,
                              int accepted_count, int min_views,
                              const std::string& status_line) {
  if (bgr.empty()) {
    return;
  }
  if (found && !corners.empty()) {
    cv::drawChessboardCorners(bgr, pattern_size, corners, found);
  }

  const cv::Scalar banner =
      accepted ? cv::Scalar(40, 180, 40)
               : (found ? cv::Scalar(40, 180, 220) : cv::Scalar(40, 40, 200));
  cv::rectangle(bgr, cv::Rect(0, 0, bgr.cols, 56), banner, cv::FILLED);

  std::ostringstream line1;
  if (accepted) {
    line1 << "ACCEPTED";
  } else if (found) {
    line1 << "BOARD FOUND - press SPACE to accept";
  } else {
    line1 << "NO BOARD";
  }
  line1 << "  |  views " << accepted_count << "/" << min_views;
  cv::putText(bgr, line1.str(), cv::Point(12, 24), cv::FONT_HERSHEY_SIMPLEX,
              0.65, cv::Scalar(255, 255, 255), 2);

  const std::string line2 =
      status_line.empty()
          ? "Keys: SPACE accept | S skip | C calibrate | Q/Esc quit"
          : status_line;
  cv::putText(bgr, line2, cv::Point(12, 48), cv::FONT_HERSHEY_SIMPLEX, 0.55,
              cv::Scalar(255, 255, 255), 1);
}

}  // namespace rtslam
