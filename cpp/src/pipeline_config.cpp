#include "rtslam/pipeline_config.hpp"

#include <cmath>
#include <system_error>

#include <opencv2/core/persistence.hpp>

namespace rtslam {
namespace {

bool is_number(const cv::FileNode& node) {
  return !node.empty() && (node.isReal() || node.isInt());
}

double read_double(const cv::FileNode& parent, const char* key,
                   double fallback) {
  const cv::FileNode node = parent[key];
  return is_number(node) ? static_cast<double>(node.real()) : fallback;
}

int read_int(const cv::FileNode& parent, const char* key, int fallback) {
  const cv::FileNode node = parent[key];
  return is_number(node) ? static_cast<int>(std::lround(node.real()))
                         : fallback;
}

bool read_bool(const cv::FileNode& parent, const char* key, bool fallback) {
  const cv::FileNode node = parent[key];
  if (is_number(node)) {
    return node.real() != 0.0;
  }
  if (!node.empty() && node.isString()) {
    const std::string value = static_cast<std::string>(node);
    return value == "true" || value == "1" || value == "yes";
  }
  return fallback;
}

std::string read_string(const cv::FileNode& parent, const char* key,
                        const std::string& fallback) {
  const cv::FileNode node = parent[key];
  return !node.empty() && node.isString() ? static_cast<std::string>(node)
                                          : fallback;
}

std::vector<double> read_doubles(const cv::FileNode& parent, const char* key) {
  std::vector<double> values;
  const cv::FileNode node = parent[key];
  if (node.empty()) {
    return values;
  }
  if (node.isSeq()) {
    values.reserve(node.size());
    for (const cv::FileNode& item : node) {
      if (is_number(item)) {
        values.push_back(static_cast<double>(item.real()));
      }
    }
  } else if (is_number(node)) {
    values.push_back(static_cast<double>(node.real()));
  }
  return values;
}

bool is_finite_number(double value) {
  return std::isfinite(value);
}

}  // namespace

cv::Mat CameraConfig::camera_matrix() const {
  cv::Mat K = cv::Mat::eye(3, 3, CV_64F);
  K.at<double>(0, 0) = fx;
  K.at<double>(1, 1) = fy;
  K.at<double>(0, 2) = cx;
  K.at<double>(1, 2) = cy;
  return K;
}

cv::Mat CameraConfig::distortion_coeffs() const {
  cv::Mat D(static_cast<int>(distortion.size()), 1, CV_64F);
  for (int i = 0; i < D.rows; ++i) {
    D.at<double>(i, 0) = distortion[static_cast<std::size_t>(i)];
  }
  return D;
}

void FeatureConfig::validate() const {
  if (max_features <= 0) {
    throw FeatureConfigError(
        "features.max_features must be a positive integer.");
  }
  if (!(scale_factor > 1.0) || !std::isfinite(scale_factor)) {
    throw FeatureConfigError(
        "features.scale_factor must be a finite number greater than 1.0.");
  }
  if (n_levels < 1) {
    throw FeatureConfigError("features.n_levels must be at least 1.");
  }
  if (fast_threshold < 0) {
    throw FeatureConfigError(
        "features.fast_threshold must not be negative.");
  }
  if (!(ratio > 0.0) || !(ratio < 1.0) || !std::isfinite(ratio)) {
    throw FeatureConfigError(
        "features.ratio must be in the open interval (0, 1).");
  }
  if (!(ransac_reproj_threshold > 0.0) ||
      !std::isfinite(ransac_reproj_threshold)) {
    throw FeatureConfigError(
        "features.ransac_reproj_threshold must be a finite value greater than "
        "0.");
  }
  if (!(ransac_confidence > 0.0) || !(ransac_confidence < 1.0) ||
      !std::isfinite(ransac_confidence)) {
    throw FeatureConfigError(
        "features.ransac_confidence must be in the open interval (0, 1).");
  }
  if (min_matches < 8) {
    throw FeatureConfigError(
        "features.min_matches must be at least 8 (fundamental matrix needs a "
        "minimum set of correspondences).");
  }
  if (stats_interval < 0) {
    throw FeatureConfigError(
        "features.stats_interval must not be negative (use 0 to silence "
        "per-frame logs).");
  }
}

void CameraConfig::validate_calibrated() const {
  if (!is_calibrated()) {
    throw CalibrationError(
        "Camera is not calibrated: fx and fy must both be greater than 0.");
  }
  if (width <= 0 || height <= 0) {
    throw CalibrationError(
        "Calibrated camera must report a positive image width and height.");
  }
  if (!is_finite_number(fx) || !is_finite_number(fy) || !is_finite_number(cx) ||
      !is_finite_number(cy)) {
    throw CalibrationError(
        "Calibrated camera intrinsics contain non-finite values.");
  }
  if (fx <= 0.0 || fy <= 0.0) {
    throw CalibrationError("Focal lengths fx and fy must be positive.");
  }
  if (cx < 0.0 || cy < 0.0 || cx > static_cast<double>(width) ||
      cy > static_cast<double>(height)) {
    throw CalibrationError(
        "Principal point (cx, cy) lies outside the calibrated image.");
  }
  if (distortion.empty()) {
    throw CalibrationError(
        "Calibrated camera must include at least one distortion coefficient.");
  }
  for (double d : distortion) {
    if (!is_finite_number(d)) {
      throw CalibrationError(
          "Distortion coefficients contain a non-finite value.");
    }
  }
  if (rms_error < 0.0 || !is_finite_number(rms_error)) {
    throw CalibrationError("Calibration RMS must be a finite non-negative "
                           "number.");
  }
  if (mean_reprojection_error < 0.0 ||
      !is_finite_number(mean_reprojection_error)) {
    throw CalibrationError(
        "Mean reprojection error must be a finite non-negative number.");
  }
}

PipelineConfig PipelineConfig::load(const std::filesystem::path& path) {
  std::error_code ec;
  if (!std::filesystem::exists(path, ec) || ec) {
    throw ConfigError("Configuration file not found: '" + path.string() + "'.");
  }

  cv::FileStorage fs;
  bool opened = false;
  try {
    opened = fs.open(path.string(), cv::FileStorage::READ);
  } catch (const cv::Exception& e) {
    throw ConfigError("Failed to parse configuration '" + path.string() +
                      "': " + e.msg);
  }
  if (!opened || !fs.isOpened()) {
    throw ConfigError("Failed to open configuration '" + path.string() +
                      "'. Expected OpenCV FileStorage YAML or XML.");
  }

  PipelineConfig config;

  if (const cv::FileNode camera = fs["camera"]; !camera.empty()) {
    config.camera.name = read_string(camera, "name", config.camera.name);
    config.camera.width = read_int(camera, "width", config.camera.width);
    config.camera.height = read_int(camera, "height", config.camera.height);
    config.camera.fx = read_double(camera, "fx", config.camera.fx);
    config.camera.fy = read_double(camera, "fy", config.camera.fy);
    config.camera.cx = read_double(camera, "cx", config.camera.cx);
    config.camera.cy = read_double(camera, "cy", config.camera.cy);
    config.camera.distortion = read_doubles(camera, "distortion");
    config.camera.rms_error =
        read_double(camera, "rms_error", config.camera.rms_error);
    config.camera.mean_reprojection_error = read_double(
        camera, "mean_reprojection_error", config.camera.mean_reprojection_error);
    config.camera.board_cols =
        read_int(camera, "board_cols", config.camera.board_cols);
    config.camera.board_rows =
        read_int(camera, "board_rows", config.camera.board_rows);
    config.camera.square_size =
        read_double(camera, "square_size", config.camera.square_size);
    config.camera.num_views =
        read_int(camera, "num_views", config.camera.num_views);
  }

  if (const cv::FileNode video = fs["video"]; !video.empty()) {
    config.video.display = read_bool(video, "display", config.video.display);
    config.video.display_scale =
        read_double(video, "display_scale", config.video.display_scale);
    config.video.max_frames =
        read_int(video, "max_frames", config.video.max_frames);
    config.video.wait_key_ms =
        read_int(video, "wait_key_ms", config.video.wait_key_ms);
    config.video.undistort =
        read_bool(video, "undistort", config.video.undistort);
  }

  if (const cv::FileNode features = fs["features"]; !features.empty()) {
    config.features.enabled =
        read_bool(features, "enabled", config.features.enabled);
    config.features.max_features =
        read_int(features, "max_features", config.features.max_features);
    config.features.scale_factor =
        read_double(features, "scale_factor", config.features.scale_factor);
    config.features.n_levels =
        read_int(features, "n_levels", config.features.n_levels);
    config.features.fast_threshold =
        read_int(features, "fast_threshold", config.features.fast_threshold);
    config.features.ratio =
        read_double(features, "ratio", config.features.ratio);
    config.features.mutual =
        read_bool(features, "mutual", config.features.mutual);
    config.features.ransac =
        read_bool(features, "ransac", config.features.ransac);
    config.features.ransac_reproj_threshold = read_double(
        features, "ransac_reproj_threshold",
        config.features.ransac_reproj_threshold);
    config.features.ransac_confidence = read_double(
        features, "ransac_confidence", config.features.ransac_confidence);
    config.features.min_matches =
        read_int(features, "min_matches", config.features.min_matches);
    config.features.draw_keypoints =
        read_bool(features, "draw_keypoints", config.features.draw_keypoints);
    config.features.draw_matches =
        read_bool(features, "draw_matches", config.features.draw_matches);
    config.features.stats_interval =
        read_int(features, "stats_interval", config.features.stats_interval);
  }

  if (!(config.video.display_scale > 0.0)) {
    throw ConfigError("video.display_scale must be greater than 0 in '" +
                      path.string() + "'.");
  }
  if (config.video.max_frames < 0) {
    throw ConfigError("video.max_frames must not be negative in '" +
                      path.string() + "'.");
  }

  try {
    config.features.validate();
  } catch (const FeatureConfigError& e) {
    throw ConfigError(std::string("Invalid features section in '") +
                      path.string() + "': " + e.what());
  }

  // Partially filled intrinsics are a configuration error; fully empty
  // (uncalibrated) and fully valid calibrations are both allowed.
  if (config.camera.fx != 0.0 || config.camera.fy != 0.0 ||
      config.camera.cx != 0.0 || config.camera.cy != 0.0 ||
      !config.camera.distortion.empty()) {
    const bool looks_calibrated = config.camera.is_calibrated() &&
                                  config.camera.width > 0 &&
                                  config.camera.height > 0;
    if (looks_calibrated) {
      try {
        config.camera.validate_calibrated();
      } catch (const CalibrationError& e) {
        throw ConfigError(std::string("Invalid camera section in '") +
                          path.string() + "': " + e.what());
      }
    } else if (config.camera.is_calibrated()) {
      throw ConfigError(
          "camera.fx/fy are set but width/height are missing or invalid in '" +
          path.string() + "'.");
    } else if (config.camera.fx != 0.0 || config.camera.fy != 0.0) {
      throw ConfigError(
          "Malformed camera intrinsics in '" + path.string() +
          "': fx and fy must both be positive, or both left at 0.");
    }
  }

  return config;
}

void PipelineConfig::save(const std::filesystem::path& path) const {
  if (path.empty()) {
    throw ConfigError("Cannot save configuration: output path is empty.");
  }

  std::error_code ec;
  const auto parent = path.parent_path();
  if (!parent.empty()) {
    std::filesystem::create_directories(parent, ec);
    if (ec) {
      throw ConfigError("Cannot create directory '" + parent.string() +
                        "': " + ec.message());
    }
  }

  cv::FileStorage fs;
  try {
    if (!fs.open(path.string(), cv::FileStorage::WRITE)) {
      throw ConfigError("Failed to open '" + path.string() + "' for writing.");
    }
  } catch (const cv::Exception& e) {
    throw ConfigError("Failed to write configuration '" + path.string() +
                      "': " + e.msg);
  }

  fs << "camera"
     << "{"
     << "name" << camera.name << "width" << camera.width << "height"
     << camera.height << "fx" << camera.fx << "fy" << camera.fy << "cx"
     << camera.cx << "cy" << camera.cy << "distortion" << "[";
  for (double d : camera.distortion) {
    fs << d;
  }
  fs << "]"
     << "rms_error" << camera.rms_error << "mean_reprojection_error"
     << camera.mean_reprojection_error << "board_cols" << camera.board_cols
     << "board_rows" << camera.board_rows << "square_size" << camera.square_size
     << "num_views" << camera.num_views << "}";

  fs << "video"
     << "{"
     << "display" << (video.display ? 1 : 0) << "display_scale"
     << video.display_scale << "max_frames" << video.max_frames
     << "wait_key_ms" << video.wait_key_ms << "undistort"
     << (video.undistort ? 1 : 0) << "}";

  fs << "features"
     << "{"
     << "enabled" << (features.enabled ? 1 : 0) << "max_features"
     << features.max_features << "scale_factor" << features.scale_factor
     << "n_levels" << features.n_levels << "fast_threshold"
     << features.fast_threshold << "ratio" << features.ratio << "mutual"
     << (features.mutual ? 1 : 0) << "ransac" << (features.ransac ? 1 : 0)
     << "ransac_reproj_threshold" << features.ransac_reproj_threshold
     << "ransac_confidence" << features.ransac_confidence << "min_matches"
     << features.min_matches << "draw_keypoints"
     << (features.draw_keypoints ? 1 : 0) << "draw_matches"
     << (features.draw_matches ? 1 : 0) << "stats_interval"
     << features.stats_interval << "}";
}

}  // namespace rtslam
