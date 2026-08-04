#include "rtslam/pipeline_config.hpp"

#include <cmath>
#include <system_error>

#include <opencv2/core.hpp>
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

}  // namespace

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
  }

  if (const cv::FileNode video = fs["video"]; !video.empty()) {
    config.video.display = read_bool(video, "display", config.video.display);
    config.video.display_scale =
        read_double(video, "display_scale", config.video.display_scale);
    config.video.max_frames =
        read_int(video, "max_frames", config.video.max_frames);
    config.video.wait_key_ms =
        read_int(video, "wait_key_ms", config.video.wait_key_ms);
  }

  if (!(config.video.display_scale > 0.0)) {
    throw ConfigError("video.display_scale must be greater than 0 in '" +
                      path.string() + "'.");
  }
  if (config.video.max_frames < 0) {
    throw ConfigError("video.max_frames must not be negative in '" +
                      path.string() + "'.");
  }

  return config;
}

}  // namespace rtslam
