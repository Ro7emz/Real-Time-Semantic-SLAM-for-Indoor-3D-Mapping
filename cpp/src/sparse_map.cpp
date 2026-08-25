#include "rtslam/sparse_map.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <system_error>
#include <utility>
#include <vector>

#include <opencv2/calib3d.hpp>

#include "rtslam/semantic.hpp"

namespace rtslam {
namespace {

bool is_finite_point(const cv::Point3d& p) {
  return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z);
}

}  // namespace

void MapPoint::add_semantic_observation(int class_id) {
  if (class_id < 0) {
    return;
  }
  ++semantic_votes[class_id];
  ++semantic_observation_count;

  int best_id = -1;
  int best_votes = -1;
  for (const auto& [cid, votes] : semantic_votes) {
    if (votes > best_votes || (votes == best_votes && cid < best_id)) {
      best_votes = votes;
      best_id = cid;
    }
  }
  semantic_class_id = best_id;
  semantic_confidence =
      semantic_observation_count > 0
          ? static_cast<double>(best_votes) /
                static_cast<double>(semantic_observation_count)
          : 0.0;
}

ProjectResult project_world_to_image(const cv::Point3d& Xw,
                                     const CameraPose& world_from_camera,
                                     const cv::Mat& K, int image_width,
                                     int image_height) {
  ProjectResult result;
  if (!world_from_camera.valid() || K.empty() || K.rows != 3 || K.cols != 3 ||
      !is_finite_point(Xw)) {
    return result;
  }

  const cv::Mat R_cw = world_from_camera.R_world_camera.t();
  const cv::Mat t_cw = -R_cw * world_from_camera.t_world_camera;
  const cv::Mat X = (cv::Mat_<double>(3, 1) << Xw.x, Xw.y, Xw.z);
  const cv::Mat Xc = R_cw * X + t_cw;
  const double z = Xc.at<double>(2, 0);
  result.depth = z;
  if (!(z > 1e-9)) {
    result.behind_camera = true;
    return result;
  }

  const double u =
      K.at<double>(0, 0) * Xc.at<double>(0, 0) / z + K.at<double>(0, 2);
  const double v =
      K.at<double>(1, 1) * Xc.at<double>(1, 0) / z + K.at<double>(1, 2);
  result.uv = {u, v};

  if (image_width > 0 && image_height > 0) {
    if (!(u >= 0.0 && u < static_cast<double>(image_width) && v >= 0.0 &&
          v < static_cast<double>(image_height))) {
      result.out_of_bounds = true;
      return result;
    }
  }

  result.ok = std::isfinite(u) && std::isfinite(v);
  return result;
}

namespace {

cv::Point2d project_point(const cv::Point3d& Xw, const CameraPose& pose,
                          const cv::Mat& K) {
  const ProjectResult pr = project_world_to_image(Xw, pose, K, 0, 0);
  if (!pr.ok) {
    return {1e9, 1e9};
  }
  return pr.uv;
}

double ray_parallax_deg(const cv::Point3d& Xw, const CameraPose& pose_a,
                        const CameraPose& pose_b) {
  const cv::Point3d ca(pose_a.t_world_camera.at<double>(0, 0),
                       pose_a.t_world_camera.at<double>(1, 0),
                       pose_a.t_world_camera.at<double>(2, 0));
  const cv::Point3d cb(pose_b.t_world_camera.at<double>(0, 0),
                       pose_b.t_world_camera.at<double>(1, 0),
                       pose_b.t_world_camera.at<double>(2, 0));
  cv::Point3d va = Xw - ca;
  cv::Point3d vb = Xw - cb;
  const double na = std::sqrt(va.x * va.x + va.y * va.y + va.z * va.z);
  const double nb = std::sqrt(vb.x * vb.x + vb.y * vb.y + vb.z * vb.z);
  if (na < 1e-12 || nb < 1e-12) {
    return 0.0;
  }
  va.x /= na;
  va.y /= na;
  va.z /= na;
  vb.x /= nb;
  vb.y /= nb;
  vb.z /= nb;
  const double dot =
      std::max(-1.0, std::min(1.0, va.x * vb.x + va.y * vb.y + va.z * vb.z));
  return std::acos(dot) * 180.0 / CV_PI;
}

}  // namespace

std::size_t SparseMap::valid_count() const noexcept {
  std::size_t n = 0;
  for (const MapPoint& p : points_) {
    if (p.valid) {
      ++n;
    }
  }
  return n;
}

MapPoint* SparseMap::find(std::int64_t id) {
  for (MapPoint& p : points_) {
    if (p.id == id) {
      return &p;
    }
  }
  return nullptr;
}

const MapPoint* SparseMap::find(std::int64_t id) const {
  for (const MapPoint& p : points_) {
    if (p.id == id) {
      return &p;
    }
  }
  return nullptr;
}

std::int64_t SparseMap::add_point(const cv::Point3d& position,
                                  std::int64_t frame_a, int feature_a,
                                  const cv::Point2f& uv_a,
                                  std::int64_t frame_b, int feature_b,
                                  const cv::Point2f& uv_b,
                                  double reproj_error_px) {
  MapPoint mp;
  mp.id = next_id_++;
  mp.position = position;
  mp.valid = true;
  mp.first_frame = std::min(frame_a, frame_b);
  mp.last_frame = std::max(frame_a, frame_b);
  mp.mean_reproj_error_px = reproj_error_px;
  mp.observations.push_back(
      MapObservation{frame_a, feature_a, uv_a});
  mp.observations.push_back(
      MapObservation{frame_b, feature_b, uv_b});
  mp.observation_count = static_cast<int>(mp.observations.size());
  points_.push_back(std::move(mp));
  return points_.back().id;
}

std::int64_t SparseMap::add_point(const cv::Point3d& position,
                                  std::int64_t frame_a, std::int64_t frame_b,
                                  double reproj_error_px) {
  return add_point(position, frame_a, -1, cv::Point2f(), frame_b, -1,
                   cv::Point2f(), reproj_error_px);
}

bool SparseMap::add_observation(std::int64_t id, std::int64_t frame_index,
                                int feature_index, const cv::Point2f& uv,
                                double reproj_error_px) {
  MapPoint* mp = find(id);
  if (mp == nullptr || !mp->valid) {
    return false;
  }
  if (frame_index < 0) {
    return false;
  }
  for (const MapObservation& obs : mp->observations) {
    if (obs.frame_index == frame_index && obs.feature_index == feature_index &&
        feature_index >= 0) {
      return false;  // duplicate
    }
    if (feature_index < 0 && obs.frame_index == frame_index) {
      return false;  // one anonymous observation per frame
    }
  }

  mp->observations.push_back(
      MapObservation{frame_index, feature_index, uv});
  mp->observation_count = static_cast<int>(mp->observations.size());
  if (mp->first_frame < 0 || frame_index < mp->first_frame) {
    mp->first_frame = frame_index;
  }
  if (frame_index > mp->last_frame) {
    mp->last_frame = frame_index;
  }
  if (reproj_error_px > 0.0 && mp->observation_count > 0) {
    const double n = static_cast<double>(mp->observation_count);
    mp->mean_reproj_error_px =
        ((n - 1.0) * mp->mean_reproj_error_px + reproj_error_px) / n;
  }
  return true;
}

void SparseMap::invalidate(std::int64_t id) {
  if (MapPoint* mp = find(id)) {
    mp->valid = false;
  }
}

void SparseMap::clear() {
  points_.clear();
  next_id_ = 0;
}

cv::Mat projection_matrix(const CameraPose& world_from_camera,
                          const cv::Mat& K) {
  const cv::Mat R_cw = world_from_camera.R_world_camera.t();
  const cv::Mat t_cw = -R_cw * world_from_camera.t_world_camera;
  cv::Mat Rt(3, 4, CV_64F);
  R_cw.copyTo(Rt(cv::Rect(0, 0, 3, 3)));
  t_cw.copyTo(Rt(cv::Rect(3, 0, 1, 3)));
  return K * Rt;
}

TriangulationResult triangulate_and_validate(
    const cv::Point2f& uv_prev, const cv::Point2f& uv_curr,
    const CameraPose& pose_prev, const CameraPose& pose_curr, const cv::Mat& K,
    double min_parallax_deg, double max_reproj_error_px, double min_depth,
    double max_depth) {
  TriangulationResult result;

  if (!pose_prev.valid() || !pose_curr.valid() || K.empty()) {
    result.reject_reason = "invalid pose or camera matrix";
    return result;
  }

  const cv::Mat P1 = projection_matrix(pose_prev, K);
  const cv::Mat P2 = projection_matrix(pose_curr, K);

  cv::Mat pts4d;
  std::vector<cv::Point2f> a{uv_prev};
  std::vector<cv::Point2f> b{uv_curr};
  try {
    cv::triangulatePoints(P1, P2, a, b, pts4d);
  } catch (const cv::Exception& e) {
    result.reject_reason = std::string("triangulatePoints failed: ") + e.err;
    return result;
  }

  if (pts4d.empty() || pts4d.cols < 1 || pts4d.rows < 4) {
    result.reject_reason = "empty triangulation";
    return result;
  }

  pts4d.convertTo(pts4d, CV_64F);
  const double w = pts4d.at<double>(3, 0);
  if (!(std::abs(w) > 1e-12)) {
    result.reject_reason = "homogeneous w ~ 0";
    return result;
  }
  cv::Point3d Xw(pts4d.at<double>(0, 0) / w, pts4d.at<double>(1, 0) / w,
                 pts4d.at<double>(2, 0) / w);
  if (!is_finite_point(Xw)) {
    result.reject_reason = "non-finite 3D point";
    return result;
  }

  const cv::Mat R1 = pose_prev.R_world_camera.t();
  const cv::Mat t1 = -R1 * pose_prev.t_world_camera;
  const cv::Mat R2 = pose_curr.R_world_camera.t();
  const cv::Mat t2 = -R2 * pose_curr.t_world_camera;
  const cv::Mat X =
      (cv::Mat_<double>(3, 1) << Xw.x, Xw.y, Xw.z);
  const cv::Mat Xc1 = R1 * X + t1;
  const cv::Mat Xc2 = R2 * X + t2;
  result.depth_prev = Xc1.at<double>(2, 0);
  result.depth_curr = Xc2.at<double>(2, 0);

  if (!(result.depth_prev >= min_depth) || !(result.depth_curr >= min_depth)) {
    result.reject_reason = "cheirality / depth too small";
    return result;
  }
  if (result.depth_prev > max_depth || result.depth_curr > max_depth) {
    result.reject_reason = "depth too large";
    return result;
  }

  result.parallax_deg = ray_parallax_deg(Xw, pose_prev, pose_curr);
  if (result.parallax_deg < min_parallax_deg) {
    result.reject_reason = "insufficient parallax";
    return result;
  }

  const cv::Point2d proj1 = project_point(Xw, pose_prev, K);
  const cv::Point2d proj2 = project_point(Xw, pose_curr, K);
  const double e1 = std::hypot(proj1.x - uv_prev.x, proj1.y - uv_prev.y);
  const double e2 = std::hypot(proj2.x - uv_curr.x, proj2.y - uv_curr.y);
  result.reproj_error_px = 0.5 * (e1 + e2);
  if (!(result.reproj_error_px <= max_reproj_error_px)) {
    result.reject_reason = "reprojection error too large";
    return result;
  }

  result.point_world = Xw;
  result.accepted = true;
  return result;
}

std::size_t triangulate_correspondences(const FrameCorrespondences& corr,
                                        const CameraPose& pose_prev,
                                        const CameraPose& pose_curr,
                                        const cv::Mat& K,
                                        const MappingConfig& config,
                                        SparseMap& map) {
  if (!corr.valid || corr.points_prev.size() != corr.points_curr.size()) {
    return 0;
  }

  const bool use_mask =
      corr.f_ransac_applied &&
      corr.f_inlier_mask.size() == corr.points_prev.size();

  std::size_t added = 0;
  for (std::size_t i = 0; i < corr.points_prev.size(); ++i) {
    if (use_mask && corr.f_inlier_mask[i] == 0) {
      continue;
    }
    const TriangulationResult tri = triangulate_and_validate(
        corr.points_prev[i], corr.points_curr[i], pose_prev, pose_curr, K,
        config.min_parallax_deg, config.max_reproj_error_px, config.min_depth,
        config.max_depth);
    if (!tri.accepted) {
      continue;
    }
    map.add_point(tri.point_world, corr.prev_index, corr.curr_index,
                  tri.reproj_error_px);
    ++added;
  }
  return added;
}

LandmarkUpdateStats update_landmarks_from_correspondences(
    const FrameCorrespondences& corr, const CameraPose& pose_prev,
    const CameraPose& pose_curr, const cv::Mat& K,
    const MappingConfig& config, SparseMap& map,
    const std::unordered_map<int, std::int64_t>& prev_kp_to_mp,
    std::unordered_map<int, std::int64_t>& out_curr_kp_to_mp) {
  LandmarkUpdateStats stats;
  out_curr_kp_to_mp.clear();

  if (!corr.valid || corr.points_prev.size() != corr.points_curr.size()) {
    return stats;
  }

  const bool have_indices =
      corr.indices_prev.size() == corr.points_prev.size() &&
      corr.indices_curr.size() == corr.points_curr.size();

  const bool use_mask =
      corr.f_ransac_applied &&
      corr.f_inlier_mask.size() == corr.points_prev.size();

  for (std::size_t i = 0; i < corr.points_prev.size(); ++i) {
    if (use_mask && corr.f_inlier_mask[i] == 0) {
      continue;
    }

    const int prev_feat = have_indices ? corr.indices_prev[i] : -1;
    const int curr_feat = have_indices ? corr.indices_curr[i] : -1;

    // Propagate existing landmark if the previous feature is already mapped.
    if (have_indices && prev_feat >= 0) {
      const auto it = prev_kp_to_mp.find(prev_feat);
      if (it != prev_kp_to_mp.end()) {
        const MapPoint* existing = map.find(it->second);
        if (existing != nullptr && existing->valid) {
          double reproj = 0.0;
          bool reject = false;
          if (pose_curr.valid() && !K.empty()) {
            const cv::Point2d proj =
                project_point(existing->position, pose_curr, K);
            reproj = std::hypot(proj.x - corr.points_curr[i].x,
                                proj.y - corr.points_curr[i].y);
            if (reproj > config.max_reproj_error_px * 2.0) {
              reject = true;
            }
          }

          if (!reject &&
              map.add_observation(it->second, corr.curr_index, curr_feat,
                                  corr.points_curr[i], reproj)) {
            ++stats.landmarks_reused;
            ++stats.observations_added;
            if (curr_feat >= 0) {
              out_curr_kp_to_mp[curr_feat] = it->second;
            }
            continue;
          }
          ++stats.associations_rejected;
          // Fall through to triangulation when observation could not be
          // attached (duplicate / bad reproj).
        } else {
          ++stats.associations_rejected;
          // Stale id — fall through and create a new landmark.
        }
      }
    }

    // No usable existing association — triangulate a new landmark.
    const TriangulationResult tri = triangulate_and_validate(
        corr.points_prev[i], corr.points_curr[i], pose_prev, pose_curr, K,
        config.min_parallax_deg, config.max_reproj_error_px, config.min_depth,
        config.max_depth);
    if (!tri.accepted) {
      ++stats.triangulations_rejected;
      continue;
    }

    const std::int64_t id = map.add_point(
        tri.point_world, corr.prev_index, prev_feat, corr.points_prev[i],
        corr.curr_index, curr_feat, corr.points_curr[i], tri.reproj_error_px);
    ++stats.landmarks_created;
    stats.observations_added += 2;
    if (curr_feat >= 0) {
      out_curr_kp_to_mp[curr_feat] = id;
    }
  }

  return stats;
}

void map_point_export_rgb(const MapPoint& point, unsigned char& r,
                          unsigned char& g, unsigned char& b) {
  if (!point.has_semantic_label() || point.semantic_class_id < 0) {
    unlabeled_map_point_rgb(r, g, b);
    return;
  }
  semantic_class_rgb(point.semantic_class_id, r, g, b);
}

MapPlyExportStats write_map_ply(const std::filesystem::path& path,
                                const SparseMap& map,
                                const MapPlyExportOptions& options) {
  MapPlyExportStats stats;
  if (path.empty()) {
    throw MappingError("Map output path is empty.");
  }
  std::error_code ec;
  const auto parent = path.parent_path();
  if (!parent.empty()) {
    std::filesystem::create_directories(parent, ec);
    if (ec) {
      throw MappingError("Cannot create map directory '" + parent.string() +
                         "': " + ec.message());
    }
  }

  const std::size_t n = map.valid_count();
  stats.total_points = n;

  std::ofstream out(path);
  if (!out) {
    throw MappingError("Failed to open map file '" + path.string() +
                       "' for writing.");
  }

  out << "ply\n"
      << "format ascii 1.0\n";
  if (options.semantic_colors) {
    out << "comment Stage 11 semantic sparse map - coordinates are unit-step / "
           "direction-only diagnostic units from Stage 4 VO (NOT metres).\n"
        << "comment RGB is deterministic per semantic class; unlabeled points "
           "use neutral gray.\n";
  } else {
    out << "comment Stage 5 sparse map - coordinates are unit-step / "
           "direction-only diagnostic units from Stage 4 VO (NOT metres).\n";
  }
  out << "element vertex " << n << "\n"
      << "property float x\n"
      << "property float y\n"
      << "property float z\n";
  if (options.semantic_colors) {
    out << "property uchar red\n"
        << "property uchar green\n"
        << "property uchar blue\n"
        << "property int semantic_class_id\n"
        << "property float semantic_confidence\n"
        << "property int semantic_observation_count\n";
  }
  out << "end_header\n";

  double conf_sum = 0.0;
  for (const MapPoint& p : map.points()) {
    if (!p.valid) {
      continue;
    }
    out << p.position.x << ' ' << p.position.y << ' ' << p.position.z;
    if (options.semantic_colors) {
      unsigned char r = 180;
      unsigned char g = 180;
      unsigned char b = 180;
      map_point_export_rgb(p, r, g, b);
      const int class_id = p.has_semantic_label() ? p.semantic_class_id : -1;
      const double conf = p.has_semantic_label() ? p.semantic_confidence : 0.0;
      const int sem_obs =
          p.has_semantic_label() ? p.semantic_observation_count : 0;
      out << ' ' << static_cast<int>(r) << ' ' << static_cast<int>(g) << ' '
          << static_cast<int>(b) << ' ' << class_id << ' ' << conf << ' '
          << sem_obs;
      if (p.has_semantic_label()) {
        ++stats.labeled_points;
        conf_sum += p.semantic_confidence;
        ++stats.class_counts[p.semantic_class_id];
      } else {
        ++stats.unlabeled_points;
      }
    }
    out << '\n';
  }

  if (stats.labeled_points > 0) {
    stats.mean_labeled_confidence =
        conf_sum / static_cast<double>(stats.labeled_points);
  }
  if (!options.semantic_colors) {
    stats.unlabeled_points = stats.total_points;
  }
  return stats;
}

void write_map_csv(const std::filesystem::path& path, const SparseMap& map) {
  if (path.empty()) {
    throw MappingError("Map CSV path is empty.");
  }
  std::error_code ec;
  const auto parent = path.parent_path();
  if (!parent.empty()) {
    std::filesystem::create_directories(parent, ec);
    if (ec) {
      throw MappingError("Cannot create map directory '" + parent.string() +
                         "': " + ec.message());
    }
  }

  std::ofstream out(path);
  if (!out) {
    throw MappingError("Failed to open map CSV '" + path.string() +
                       "' for writing.");
  }

  out << "# Stage 5/10 sparse map CSV\n"
      << "# Coordinates are unit-step / direction-only diagnostic units "
         "(NOT metres).\n"
      << "id,x,y,z,observation_count,valid,first_frame,last_frame,"
         "mean_reproj_error_px,semantic_class_id,semantic_observation_count,"
         "semantic_confidence\n";
  for (const MapPoint& p : map.points()) {
    out << p.id << ',' << p.position.x << ',' << p.position.y << ','
        << p.position.z << ',' << p.observation_count << ','
        << (p.valid ? 1 : 0) << ',' << p.first_frame << ',' << p.last_frame
        << ',' << p.mean_reproj_error_px << ',' << p.semantic_class_id << ','
        << p.semantic_observation_count << ',' << p.semantic_confidence
        << '\n';
  }
}

}  // namespace rtslam
