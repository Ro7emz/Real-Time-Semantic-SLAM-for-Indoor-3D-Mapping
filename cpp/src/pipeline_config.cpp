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

void VisualOdometryConfig::validate() const {
  if (min_matches < 5) {
    throw VisualOdometryConfigError(
        "vo.min_matches must be at least 5 (essential matrix needs a "
        "minimum set).");
  }
  if (!(essential_ransac_threshold > 0.0) ||
      !std::isfinite(essential_ransac_threshold)) {
    throw VisualOdometryConfigError(
        "vo.essential_ransac_threshold must be a finite value greater than 0.");
  }
  if (!(essential_ransac_confidence > 0.0) ||
      !(essential_ransac_confidence < 1.0) ||
      !std::isfinite(essential_ransac_confidence)) {
    throw VisualOdometryConfigError(
        "vo.essential_ransac_confidence must be in the open interval (0, 1).");
  }
  if (min_essential_inliers < 5) {
    throw VisualOdometryConfigError(
        "vo.min_essential_inliers must be at least 5.");
  }
  if (!(min_inlier_ratio > 0.0) || !(min_inlier_ratio <= 1.0) ||
      !std::isfinite(min_inlier_ratio)) {
    throw VisualOdometryConfigError(
        "vo.min_inlier_ratio must be in (0, 1].");
  }
  if (min_cheirality_inliers < 1) {
    throw VisualOdometryConfigError(
        "vo.min_cheirality_inliers must be at least 1.");
  }
  if (!(min_parallax_deg >= 0.0) || !std::isfinite(min_parallax_deg)) {
    throw VisualOdometryConfigError(
        "vo.min_parallax_deg must be a finite non-negative number.");
  }
  if (!(max_rotation_deg > 0.0) || !std::isfinite(max_rotation_deg)) {
    throw VisualOdometryConfigError(
        "vo.max_rotation_deg must be a finite value greater than 0.");
  }
  if (!(max_stationary_median_flow_px >= 0.0) ||
      !std::isfinite(max_stationary_median_flow_px)) {
    throw VisualOdometryConfigError(
        "vo.max_stationary_median_flow_px must be a finite non-negative "
        "number.");
  }
  if (!(planar_h_over_e_ratio > 0.0) || !std::isfinite(planar_h_over_e_ratio)) {
    throw VisualOdometryConfigError(
        "vo.planar_h_over_e_ratio must be a finite value greater than 0.");
  }
  if (planar_min_h_inliers < 4) {
    throw VisualOdometryConfigError(
        "vo.planar_min_h_inliers must be at least 4.");
  }
  if (!(keyframe_min_rotation_deg >= 0.0) ||
      !std::isfinite(keyframe_min_rotation_deg)) {
    throw VisualOdometryConfigError(
        "vo.keyframe_min_rotation_deg must be a finite non-negative number.");
  }
  if (!(keyframe_min_translation >= 0.0) ||
      !std::isfinite(keyframe_min_translation)) {
    throw VisualOdometryConfigError(
        "vo.keyframe_min_translation must be a finite non-negative number.");
  }
  if (keyframe_max_frames < 1) {
    throw VisualOdometryConfigError(
        "vo.keyframe_max_frames must be at least 1.");
  }
  if (!(keyframe_inlier_drop_ratio > 0.0) ||
      !(keyframe_inlier_drop_ratio <= 1.0) ||
      !std::isfinite(keyframe_inlier_drop_ratio)) {
    throw VisualOdometryConfigError(
        "vo.keyframe_inlier_drop_ratio must be in (0, 1].");
  }
  if (lost_after_rejects < 1) {
    throw VisualOdometryConfigError(
        "vo.lost_after_rejects must be at least 1.");
  }
  if (reinit_accepted_needed < 1) {
    throw VisualOdometryConfigError(
        "vo.reinit_accepted_needed must be at least 1.");
  }
  if (stats_interval < 0) {
    throw VisualOdometryConfigError(
        "vo.stats_interval must not be negative (use 0 to silence per-frame "
        "logs).");
  }
}

void MappingConfig::validate() const {
  if (min_correspondences < 1) {
    throw MappingConfigError(
        "mapping.min_correspondences must be at least 1.");
  }
  if (!(min_parallax_deg >= 0.0) || !std::isfinite(min_parallax_deg)) {
    throw MappingConfigError(
        "mapping.min_parallax_deg must be a finite non-negative number.");
  }
  if (!(max_reproj_error_px > 0.0) || !std::isfinite(max_reproj_error_px)) {
    throw MappingConfigError(
        "mapping.max_reproj_error_px must be a finite value greater than 0.");
  }
  if (!(min_depth > 0.0) || !std::isfinite(min_depth)) {
    throw MappingConfigError(
        "mapping.min_depth must be a finite value greater than 0.");
  }
  if (!(max_depth > min_depth) || !std::isfinite(max_depth)) {
    throw MappingConfigError(
        "mapping.max_depth must be finite and greater than min_depth.");
  }
  if (stats_interval < 0) {
    throw MappingConfigError(
        "mapping.stats_interval must not be negative (use 0 to silence "
        "per-frame logs).");
  }
}

void LoopClosureConfig::validate() const {
  if (min_keyframe_separation < 1) {
    throw LoopClosureConfigError(
        "loop.min_keyframe_separation must be at least 1.");
  }
  if (min_descriptor_matches < 8) {
    throw LoopClosureConfigError(
        "loop.min_descriptor_matches must be at least 8.");
  }
  if (min_geometric_inliers < 5) {
    throw LoopClosureConfigError(
        "loop.min_geometric_inliers must be at least 5.");
  }
  if (!(min_inlier_ratio > 0.0) || !(min_inlier_ratio <= 1.0) ||
      !std::isfinite(min_inlier_ratio)) {
    throw LoopClosureConfigError(
        "loop.min_inlier_ratio must be in (0, 1].");
  }
  if (max_candidates_to_verify < 1) {
    throw LoopClosureConfigError(
        "loop.max_candidates_to_verify must be at least 1.");
  }
  if (!(essential_ransac_threshold > 0.0) ||
      !std::isfinite(essential_ransac_threshold)) {
    throw LoopClosureConfigError(
        "loop.essential_ransac_threshold must be a finite value greater than "
        "0.");
  }
  if (!(essential_ransac_confidence > 0.0) ||
      !(essential_ransac_confidence < 1.0) ||
      !std::isfinite(essential_ransac_confidence)) {
    throw LoopClosureConfigError(
        "loop.essential_ransac_confidence must be in the open interval (0, "
        "1).");
  }
  if (stats_interval < 0) {
    throw LoopClosureConfigError(
        "loop.stats_interval must not be negative (use 0 to silence per-frame "
        "logs).");
  }
}

void PoseGraphConfig::validate() const {
  if (max_iterations < 1) {
    throw PoseGraphConfigError(
        "pose_graph.max_iterations must be at least 1.");
  }
  if (!(convergence_threshold > 0.0) || !std::isfinite(convergence_threshold)) {
    throw PoseGraphConfigError(
        "pose_graph.convergence_threshold must be a finite value greater than "
        "0.");
  }
  if (!(loop_edge_weight > 0.0) || !std::isfinite(loop_edge_weight)) {
    throw PoseGraphConfigError(
        "pose_graph.loop_edge_weight must be a finite value greater than 0.");
  }
}

void SemanticConfig::validate() const {
  if (input_width < 32 || input_height < 32) {
    throw SemanticConfigError(
        "semantic.input_width/height must be at least 32.");
  }
  if (!(blob_scale > 0.0) || !std::isfinite(blob_scale)) {
    throw SemanticConfigError(
        "semantic.blob_scale must be a finite value greater than 0.");
  }
  if (!std::isfinite(mean0) || !std::isfinite(mean1) || !std::isfinite(mean2)) {
    throw SemanticConfigError("semantic mean0/1/2 must be finite.");
  }
  if (!(std0 > 0.0) || !(std1 > 0.0) || !(std2 > 0.0) || !std::isfinite(std0) ||
      !std::isfinite(std1) || !std::isfinite(std2)) {
    throw SemanticConfigError(
        "semantic std0/1/2 must be finite values greater than 0.");
  }
  if (inference_interval < 1) {
    throw SemanticConfigError(
        "semantic.inference_interval must be at least 1.");
  }
  if (!(overlay_alpha >= 0.0) || !(overlay_alpha <= 1.0) ||
      !std::isfinite(overlay_alpha)) {
    throw SemanticConfigError("semantic.overlay_alpha must be in [0, 1].");
  }
  if (label_min_region_pixels < 1) {
    throw SemanticConfigError(
        "semantic.label_min_region_pixels must be at least 1.");
  }
  if (label_max_regions < 0) {
    throw SemanticConfigError(
        "semantic.label_max_regions must not be negative.");
  }
  if (stats_interval < 0) {
    throw SemanticConfigError(
        "semantic.stats_interval must not be negative (use 0 to silence).");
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

  if (const cv::FileNode vo = fs["vo"]; !vo.empty()) {
    config.vo.enabled = read_bool(vo, "enabled", config.vo.enabled);
    config.vo.min_matches =
        read_int(vo, "min_matches", config.vo.min_matches);
    config.vo.essential_ransac_threshold = read_double(
        vo, "essential_ransac_threshold", config.vo.essential_ransac_threshold);
    config.vo.essential_ransac_confidence =
        read_double(vo, "essential_ransac_confidence",
                    config.vo.essential_ransac_confidence);
    config.vo.min_essential_inliers =
        read_int(vo, "min_essential_inliers", config.vo.min_essential_inliers);
    config.vo.min_inlier_ratio =
        read_double(vo, "min_inlier_ratio", config.vo.min_inlier_ratio);
    config.vo.min_cheirality_inliers = read_int(
        vo, "min_cheirality_inliers", config.vo.min_cheirality_inliers);
    config.vo.min_parallax_deg =
        read_double(vo, "min_parallax_deg", config.vo.min_parallax_deg);
    config.vo.max_rotation_deg =
        read_double(vo, "max_rotation_deg", config.vo.max_rotation_deg);
    config.vo.max_stationary_median_flow_px =
        read_double(vo, "max_stationary_median_flow_px",
                    config.vo.max_stationary_median_flow_px);
    config.vo.check_planar_degeneracy = read_bool(
        vo, "check_planar_degeneracy", config.vo.check_planar_degeneracy);
    config.vo.planar_h_over_e_ratio = read_double(
        vo, "planar_h_over_e_ratio", config.vo.planar_h_over_e_ratio);
    config.vo.planar_min_h_inliers =
        read_int(vo, "planar_min_h_inliers", config.vo.planar_min_h_inliers);
    config.vo.keyframe_min_rotation_deg = read_double(
        vo, "keyframe_min_rotation_deg", config.vo.keyframe_min_rotation_deg);
    config.vo.keyframe_min_translation = read_double(
        vo, "keyframe_min_translation", config.vo.keyframe_min_translation);
    config.vo.keyframe_max_frames =
        read_int(vo, "keyframe_max_frames", config.vo.keyframe_max_frames);
    config.vo.keyframe_inlier_drop_ratio =
        read_double(vo, "keyframe_inlier_drop_ratio",
                    config.vo.keyframe_inlier_drop_ratio);
    config.vo.lost_after_rejects =
        read_int(vo, "lost_after_rejects", config.vo.lost_after_rejects);
    config.vo.reinit_accepted_needed = read_int(
        vo, "reinit_accepted_needed", config.vo.reinit_accepted_needed);
    config.vo.draw_trajectory =
        read_bool(vo, "draw_trajectory", config.vo.draw_trajectory);
    config.vo.trajectory_output =
        read_string(vo, "trajectory_output", config.vo.trajectory_output);
    config.vo.stats_interval =
        read_int(vo, "stats_interval", config.vo.stats_interval);
  }

  if (const cv::FileNode mapping = fs["mapping"]; !mapping.empty()) {
    config.mapping.enabled =
        read_bool(mapping, "enabled", config.mapping.enabled);
    config.mapping.keyframes_only =
        read_bool(mapping, "keyframes_only", config.mapping.keyframes_only);
    config.mapping.min_correspondences = read_int(
        mapping, "min_correspondences", config.mapping.min_correspondences);
    config.mapping.min_parallax_deg = read_double(
        mapping, "min_parallax_deg", config.mapping.min_parallax_deg);
    config.mapping.max_reproj_error_px = read_double(
        mapping, "max_reproj_error_px", config.mapping.max_reproj_error_px);
    config.mapping.min_depth =
        read_double(mapping, "min_depth", config.mapping.min_depth);
    config.mapping.max_depth =
        read_double(mapping, "max_depth", config.mapping.max_depth);
    config.mapping.map_output =
        read_string(mapping, "map_output", config.mapping.map_output);
    config.mapping.write_csv =
        read_bool(mapping, "write_csv", config.mapping.write_csv);
    config.mapping.semantic_map_colors = read_bool(
        mapping, "semantic_map_colors", config.mapping.semantic_map_colors);
    config.mapping.draw_map =
        read_bool(mapping, "draw_map", config.mapping.draw_map);
    config.mapping.stats_interval =
        read_int(mapping, "stats_interval", config.mapping.stats_interval);
  }

  if (const cv::FileNode loop = fs["loop"]; !loop.empty()) {
    config.loop.enabled = read_bool(loop, "enabled", config.loop.enabled);
    config.loop.min_keyframe_separation = read_int(
        loop, "min_keyframe_separation", config.loop.min_keyframe_separation);
    config.loop.min_descriptor_matches = read_int(
        loop, "min_descriptor_matches", config.loop.min_descriptor_matches);
    config.loop.min_geometric_inliers = read_int(
        loop, "min_geometric_inliers", config.loop.min_geometric_inliers);
    config.loop.min_inlier_ratio =
        read_double(loop, "min_inlier_ratio", config.loop.min_inlier_ratio);
    config.loop.max_candidates_to_verify =
        read_int(loop, "max_candidates_to_verify",
                 config.loop.max_candidates_to_verify);
    config.loop.essential_ransac_threshold =
        read_double(loop, "essential_ransac_threshold",
                    config.loop.essential_ransac_threshold);
    config.loop.essential_ransac_confidence =
        read_double(loop, "essential_ransac_confidence",
                    config.loop.essential_ransac_confidence);
    config.loop.prefer_essential =
        read_bool(loop, "prefer_essential", config.loop.prefer_essential);
    config.loop.stats_interval =
        read_int(loop, "stats_interval", config.loop.stats_interval);
  }

  if (const cv::FileNode pg = fs["pose_graph"]; !pg.empty()) {
    config.pose_graph.enabled =
        read_bool(pg, "enabled", config.pose_graph.enabled);
    config.pose_graph.max_iterations =
        read_int(pg, "max_iterations", config.pose_graph.max_iterations);
    config.pose_graph.convergence_threshold = read_double(
        pg, "convergence_threshold", config.pose_graph.convergence_threshold);
    config.pose_graph.loop_edge_weight = read_double(
        pg, "loop_edge_weight", config.pose_graph.loop_edge_weight);
    config.pose_graph.trajectory_output = read_string(
        pg, "trajectory_output", config.pose_graph.trajectory_output);
    config.pose_graph.update_map =
        read_bool(pg, "update_map", config.pose_graph.update_map);
  }

  if (const cv::FileNode sem = fs["semantic"]; !sem.empty()) {
    config.semantic.enabled =
        read_bool(sem, "enabled", config.semantic.enabled);
    config.semantic.model_path =
        read_string(sem, "model_path", config.semantic.model_path);
    config.semantic.labels_path =
        read_string(sem, "labels_path", config.semantic.labels_path);
    config.semantic.input_width =
        read_int(sem, "input_width", config.semantic.input_width);
    config.semantic.input_height =
        read_int(sem, "input_height", config.semantic.input_height);
    config.semantic.blob_scale =
        read_double(sem, "blob_scale", config.semantic.blob_scale);
    config.semantic.mean0 = read_double(sem, "mean0", config.semantic.mean0);
    config.semantic.mean1 = read_double(sem, "mean1", config.semantic.mean1);
    config.semantic.mean2 = read_double(sem, "mean2", config.semantic.mean2);
    config.semantic.std0 = read_double(sem, "std0", config.semantic.std0);
    config.semantic.std1 = read_double(sem, "std1", config.semantic.std1);
    config.semantic.std2 = read_double(sem, "std2", config.semantic.std2);
    config.semantic.swap_rb =
        read_bool(sem, "swap_rb", config.semantic.swap_rb);
    config.semantic.inference_interval =
        read_int(sem, "inference_interval", config.semantic.inference_interval);
    config.semantic.draw_semantic =
        read_bool(sem, "draw_semantic", config.semantic.draw_semantic);
    config.semantic.overlay_alpha =
        read_double(sem, "overlay_alpha", config.semantic.overlay_alpha);
    config.semantic.draw_legend =
        read_bool(sem, "draw_legend", config.semantic.draw_legend);
    config.semantic.draw_semantic_labels = read_bool(
        sem, "draw_semantic_labels", config.semantic.draw_semantic_labels);
    config.semantic.label_min_region_pixels =
        read_int(sem, "label_min_region_pixels",
                 config.semantic.label_min_region_pixels);
    config.semantic.label_max_regions =
        read_int(sem, "label_max_regions", config.semantic.label_max_regions);
    config.semantic.semantic_video_output = read_string(
        sem, "semantic_video_output", config.semantic.semantic_video_output);
    config.semantic.fuse_map_points =
        read_bool(sem, "fuse_map_points", config.semantic.fuse_map_points);
    config.semantic.stats_interval =
        read_int(sem, "stats_interval", config.semantic.stats_interval);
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

  try {
    config.vo.validate();
  } catch (const VisualOdometryConfigError& e) {
    throw ConfigError(std::string("Invalid vo section in '") + path.string() +
                      "': " + e.what());
  }

  try {
    config.mapping.validate();
  } catch (const MappingConfigError& e) {
    throw ConfigError(std::string("Invalid mapping section in '") +
                      path.string() + "': " + e.what());
  }

  try {
    config.loop.validate();
  } catch (const LoopClosureConfigError& e) {
    throw ConfigError(std::string("Invalid loop section in '") + path.string() +
                      "': " + e.what());
  }

  try {
    config.pose_graph.validate();
  } catch (const PoseGraphConfigError& e) {
    throw ConfigError(std::string("Invalid pose_graph section in '") +
                      path.string() + "': " + e.what());
  }

  try {
    config.semantic.validate();
  } catch (const SemanticConfigError& e) {
    throw ConfigError(std::string("Invalid semantic section in '") +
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

  fs << "vo"
     << "{"
     << "enabled" << (vo.enabled ? 1 : 0) << "min_matches" << vo.min_matches
     << "essential_ransac_threshold" << vo.essential_ransac_threshold
     << "essential_ransac_confidence" << vo.essential_ransac_confidence
     << "min_essential_inliers" << vo.min_essential_inliers
     << "min_inlier_ratio" << vo.min_inlier_ratio << "min_cheirality_inliers"
     << vo.min_cheirality_inliers << "min_parallax_deg" << vo.min_parallax_deg
     << "max_rotation_deg" << vo.max_rotation_deg
     << "max_stationary_median_flow_px" << vo.max_stationary_median_flow_px
     << "check_planar_degeneracy" << (vo.check_planar_degeneracy ? 1 : 0)
     << "planar_h_over_e_ratio" << vo.planar_h_over_e_ratio
     << "planar_min_h_inliers" << vo.planar_min_h_inliers
     << "keyframe_min_rotation_deg" << vo.keyframe_min_rotation_deg
     << "keyframe_min_translation" << vo.keyframe_min_translation
     << "keyframe_max_frames" << vo.keyframe_max_frames
     << "keyframe_inlier_drop_ratio" << vo.keyframe_inlier_drop_ratio
     << "lost_after_rejects" << vo.lost_after_rejects
     << "reinit_accepted_needed" << vo.reinit_accepted_needed
     << "draw_trajectory" << (vo.draw_trajectory ? 1 : 0)
     << "trajectory_output" << vo.trajectory_output << "stats_interval"
     << vo.stats_interval << "}";

  fs << "mapping"
     << "{"
     << "enabled" << (mapping.enabled ? 1 : 0) << "keyframes_only"
     << (mapping.keyframes_only ? 1 : 0) << "min_correspondences"
     << mapping.min_correspondences << "min_parallax_deg"
     << mapping.min_parallax_deg << "max_reproj_error_px"
     << mapping.max_reproj_error_px << "min_depth" << mapping.min_depth
     << "max_depth" << mapping.max_depth << "map_output" << mapping.map_output
     << "write_csv" << (mapping.write_csv ? 1 : 0) << "semantic_map_colors"
     << (mapping.semantic_map_colors ? 1 : 0) << "draw_map"
     << (mapping.draw_map ? 1 : 0) << "stats_interval"
     << mapping.stats_interval << "}";

  fs << "loop"
     << "{"
     << "enabled" << (loop.enabled ? 1 : 0) << "min_keyframe_separation"
     << loop.min_keyframe_separation << "min_descriptor_matches"
     << loop.min_descriptor_matches << "min_geometric_inliers"
     << loop.min_geometric_inliers << "min_inlier_ratio" << loop.min_inlier_ratio
     << "max_candidates_to_verify" << loop.max_candidates_to_verify
     << "essential_ransac_threshold" << loop.essential_ransac_threshold
     << "essential_ransac_confidence" << loop.essential_ransac_confidence
     << "prefer_essential" << (loop.prefer_essential ? 1 : 0)
     << "stats_interval" << loop.stats_interval << "}";

  fs << "pose_graph"
     << "{"
     << "enabled" << (pose_graph.enabled ? 1 : 0) << "max_iterations"
     << pose_graph.max_iterations << "convergence_threshold"
     << pose_graph.convergence_threshold << "loop_edge_weight"
     << pose_graph.loop_edge_weight << "trajectory_output"
     << pose_graph.trajectory_output << "update_map"
     << (pose_graph.update_map ? 1 : 0) << "}";

  fs << "semantic"
     << "{"
     << "enabled" << (semantic.enabled ? 1 : 0) << "model_path"
     << semantic.model_path << "labels_path" << semantic.labels_path
     << "input_width" << semantic.input_width << "input_height"
     << semantic.input_height << "blob_scale" << semantic.blob_scale << "mean0"
     << semantic.mean0 << "mean1" << semantic.mean1 << "mean2" << semantic.mean2
     << "std0" << semantic.std0 << "std1" << semantic.std1 << "std2"
     << semantic.std2 << "swap_rb" << (semantic.swap_rb ? 1 : 0)
     << "inference_interval"
     << semantic.inference_interval << "draw_semantic"
     << (semantic.draw_semantic ? 1 : 0) << "overlay_alpha"
     << semantic.overlay_alpha << "draw_legend"
     << (semantic.draw_legend ? 1 : 0) << "draw_semantic_labels"
     << (semantic.draw_semantic_labels ? 1 : 0) << "label_min_region_pixels"
     << semantic.label_min_region_pixels << "label_max_regions"
     << semantic.label_max_regions << "semantic_video_output"
     << semantic.semantic_video_output << "fuse_map_points"
     << (semantic.fuse_map_points ? 1 : 0) << "stats_interval"
     << semantic.stats_interval << "}";
}

}  // namespace rtslam
