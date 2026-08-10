#include "rtslam/loop_closure.hpp"

#include <algorithm>
#include <cmath>
#include <unordered_map>

#include <opencv2/calib3d.hpp>

namespace rtslam {
namespace {

bool mat_finite(const cv::Mat& m) {
  if (m.empty() || m.type() != CV_64F) {
    return false;
  }
  for (int r = 0; r < m.rows; ++r) {
    for (int c = 0; c < m.cols; ++c) {
      if (!std::isfinite(m.at<double>(r, c))) {
        return false;
      }
    }
  }
  return true;
}

}  // namespace

const LoopKeyframe* LoopKeyframeDatabase::find(std::int64_t id) const {
  for (const LoopKeyframe& kf : keyframes_) {
    if (kf.id == id) {
      return &kf;
    }
  }
  return nullptr;
}

std::int64_t LoopKeyframeDatabase::add(LoopKeyframe kf) {
  kf.id = next_id_++;
  keyframes_.push_back(std::move(kf));
  return keyframes_.back().id;
}

void LoopKeyframeDatabase::clear() {
  keyframes_.clear();
  next_id_ = 0;
}

bool LoopConstraintStore::try_add(LoopConstraint constraint) {
  const std::int64_t a = std::min(constraint.query_keyframe_id,
                                  constraint.match_keyframe_id);
  const std::int64_t b = std::max(constraint.query_keyframe_id,
                                  constraint.match_keyframe_id);
  for (const LoopConstraint& existing : constraints_) {
    const std::int64_t ea =
        std::min(existing.query_keyframe_id, existing.match_keyframe_id);
    const std::int64_t eb =
        std::max(existing.query_keyframe_id, existing.match_keyframe_id);
    if (ea == a && eb == b) {
      return false;
    }
  }
  constraint.id = next_id_++;
  constraints_.push_back(std::move(constraint));
  return true;
}

void LoopConstraintStore::clear() {
  constraints_.clear();
  next_id_ = 0;
}

LoopClosureDetector::LoopClosureDetector(LoopClosureConfig config,
                                         FeatureConfig feature_config,
                                         std::optional<CameraConfig> camera)
    : config_(std::move(config)),
      feature_config_(std::move(feature_config)),
      camera_(std::move(camera)),
      matcher_(cv::NORM_HAMMING, false) {
  config_.validate();
  feature_config_.validate();
  if (camera_ && camera_->is_calibrated()) {
    camera_->validate_calibrated();
    K_ = camera_->camera_matrix();
  } else {
    camera_.reset();
  }
}

FeatureMatches LoopClosureDetector::match_descriptors(
    const FrameFeatures& train, const FrameFeatures& query) const {
  FeatureMatches result;
  result.stats.prev_keypoints = train.size();
  result.stats.curr_keypoints = query.size();
  if (train.empty() || query.empty()) {
    result.stats.note = "empty descriptors";
    return result;
  }

  std::vector<std::vector<cv::DMatch>> knn;
  matcher_.knnMatch(query.descriptors, train.descriptors, knn, 2);
  result.stats.raw_matches = knn.size();

  std::vector<cv::DMatch> ratio_kept;
  ratio_kept.reserve(knn.size());
  for (const auto& candidates : knn) {
    if (candidates.empty()) {
      continue;
    }
    if (candidates.size() == 1) {
      ratio_kept.push_back(candidates[0]);
      continue;
    }
    if (candidates[0].distance <
        static_cast<float>(feature_config_.ratio) * candidates[1].distance) {
      ratio_kept.push_back(candidates[0]);
    }
  }
  result.stats.ratio_matches = ratio_kept.size();

  std::vector<cv::DMatch> mutual_kept;
  if (feature_config_.mutual) {
    std::vector<std::vector<cv::DMatch>> knn_rev;
    matcher_.knnMatch(train.descriptors, query.descriptors, knn_rev, 1);
    std::unordered_map<int, int> train_to_query;
    train_to_query.reserve(knn_rev.size());
    for (const auto& candidates : knn_rev) {
      if (!candidates.empty()) {
        // Reverse match: queryIdx in train space, trainIdx in query space.
        train_to_query[candidates[0].queryIdx] = candidates[0].trainIdx;
      }
    }
    mutual_kept.reserve(ratio_kept.size());
    for (const cv::DMatch& m : ratio_kept) {
      const auto it = train_to_query.find(m.trainIdx);
      if (it == train_to_query.end() || it->second != m.queryIdx) {
        continue;
      }
      mutual_kept.push_back(m);
    }
  } else {
    mutual_kept = ratio_kept;
  }

  // Unique train/query assignments.
  std::vector<char> used_train(train.descriptors.rows, 0);
  std::vector<char> used_query(query.descriptors.rows, 0);
  std::sort(mutual_kept.begin(), mutual_kept.end(),
            [](const cv::DMatch& a, const cv::DMatch& b) {
              return a.distance < b.distance;
            });
  for (const cv::DMatch& m : mutual_kept) {
    if (m.trainIdx < 0 || m.queryIdx < 0 ||
        m.trainIdx >= train.descriptors.rows ||
        m.queryIdx >= query.descriptors.rows) {
      continue;
    }
    if (used_train[static_cast<std::size_t>(m.trainIdx)] ||
        used_query[static_cast<std::size_t>(m.queryIdx)]) {
      continue;
    }
    used_train[static_cast<std::size_t>(m.trainIdx)] = 1;
    used_query[static_cast<std::size_t>(m.queryIdx)] = 1;
    result.matches.push_back(m);
  }
  result.stats.mutual_matches = result.matches.size();
  return result;
}

std::optional<LoopConstraint> LoopClosureDetector::verify_geometry(
    const LoopKeyframe& query, const LoopKeyframe& match,
    const FeatureMatches& matched) const {
  std::vector<cv::Point2f> pts_match;
  std::vector<cv::Point2f> pts_query;
  pts_match.reserve(matched.matches.size());
  pts_query.reserve(matched.matches.size());
  for (const cv::DMatch& m : matched.matches) {
    if (m.trainIdx < 0 ||
        m.trainIdx >= static_cast<int>(match.features.keypoints.size()) ||
        m.queryIdx < 0 ||
        m.queryIdx >= static_cast<int>(query.features.keypoints.size())) {
      continue;
    }
    pts_match.push_back(
        match.features.keypoints[static_cast<std::size_t>(m.trainIdx)].pt);
    pts_query.push_back(
        query.features.keypoints[static_cast<std::size_t>(m.queryIdx)].pt);
  }
  if (static_cast<int>(pts_match.size()) < config_.min_descriptor_matches) {
    return std::nullopt;
  }

  LoopConstraint constraint;
  constraint.query_keyframe_id = query.id;
  constraint.match_keyframe_id = match.id;
  constraint.query_frame_index = query.frame_index;
  constraint.match_frame_index = match.frame_index;
  constraint.descriptor_matches = pts_match.size();

  const bool use_essential =
      config_.prefer_essential && !K_.empty() && camera_ &&
      camera_->is_calibrated();

  cv::Mat mask;
  if (use_essential) {
    cv::Mat E;
    try {
      E = cv::findEssentialMat(pts_match, pts_query, K_, cv::RANSAC,
                               config_.essential_ransac_confidence,
                               config_.essential_ransac_threshold, mask);
    } catch (const cv::Exception&) {
      return std::nullopt;
    }
    if (E.empty() || !mat_finite(E)) {
      return std::nullopt;
    }

    std::size_t inliers = 0;
    for (int i = 0; i < mask.rows; ++i) {
      if (mask.at<uchar>(i)) {
        ++inliers;
      }
    }
    constraint.geometric_inliers = inliers;
    constraint.inlier_ratio =
        static_cast<double>(inliers) /
        static_cast<double>(std::max<std::size_t>(pts_match.size(), 1));
    if (static_cast<int>(inliers) < config_.min_geometric_inliers ||
        constraint.inlier_ratio < config_.min_inlier_ratio) {
      return std::nullopt;
    }

    cv::Mat R;
    cv::Mat t;
    int chi = 0;
    try {
      chi = cv::recoverPose(E, pts_match, pts_query, K_, R, t, mask);
    } catch (const cv::Exception&) {
      return std::nullopt;
    }
    if (chi < config_.min_geometric_inliers || !mat_finite(R) ||
        !mat_finite(t)) {
      return std::nullopt;
    }
    constraint.R_query_match = R.clone();
    constraint.t_query_match = t.clone();
    constraint.method = "essential";
    // Refresh inlier count from recoverPose mask when available.
    if (!mask.empty()) {
      std::size_t rp = 0;
      for (int i = 0; i < mask.rows; ++i) {
        if (mask.at<uchar>(i)) {
          ++rp;
        }
      }
      constraint.geometric_inliers = rp;
      constraint.inlier_ratio =
          static_cast<double>(rp) /
          static_cast<double>(std::max<std::size_t>(pts_match.size(), 1));
    }
    return constraint;
  }

  // Fundamental-matrix fallback (no metric relative pose).
  cv::Mat F;
  try {
    F = cv::findFundamentalMat(pts_match, pts_query, cv::FM_RANSAC, 3.0, 0.99,
                               mask);
  } catch (const cv::Exception&) {
    return std::nullopt;
  }
  if (F.empty()) {
    return std::nullopt;
  }
  std::size_t inliers = 0;
  if (!mask.empty()) {
    for (int i = 0; i < mask.rows; ++i) {
      if (mask.at<uchar>(i)) {
        ++inliers;
      }
    }
  }
  constraint.geometric_inliers = inliers;
  constraint.inlier_ratio =
      static_cast<double>(inliers) /
      static_cast<double>(std::max<std::size_t>(pts_match.size(), 1));
  if (static_cast<int>(inliers) < config_.min_geometric_inliers ||
      constraint.inlier_ratio < config_.min_inlier_ratio) {
    return std::nullopt;
  }
  constraint.method = "fundamental";
  return constraint;
}

std::optional<LoopConstraint> LoopClosureDetector::detect(
    const LoopKeyframe& query, const LoopKeyframeDatabase& db,
    LoopDetectionStats* stats) const {
  LoopDetectionStats local;
  LoopDetectionStats& st = stats ? *stats : local;

  if (query.features.empty() || db.size() == 0) {
    return std::nullopt;
  }

  std::vector<CandidateScore> candidates;
  const std::size_t n = db.keyframes().size();
  // Query is not yet inserted; its future id equals current DB size.
  const std::int64_t future_query_id = static_cast<std::int64_t>(n);

  for (std::size_t i = 0; i < n; ++i) {
    const LoopKeyframe& cand = db.keyframes()[i];
    if (cand.id < 0) {
      continue;
    }
    if (future_query_id - cand.id <
        static_cast<std::int64_t>(config_.min_keyframe_separation)) {
      continue;
    }
    if (cand.features.empty()) {
      continue;
    }

    ++st.candidates_considered;
    FeatureMatches matched = match_descriptors(cand.features, query.features);
    if (static_cast<int>(matched.matches.size()) <
        config_.min_descriptor_matches) {
      ++st.rejected;
      continue;
    }
    ++st.candidates_matched;
    candidates.push_back(
        CandidateScore{i, matched.matches.size(), std::move(matched)});
  }

  std::sort(candidates.begin(), candidates.end(),
            [](const CandidateScore& a, const CandidateScore& b) {
              return a.match_count > b.match_count;
            });

  const int limit = std::min(config_.max_candidates_to_verify,
                             static_cast<int>(candidates.size()));
  for (int c = 0; c < limit; ++c) {
    const LoopKeyframe& hist = db.keyframes()[candidates[static_cast<std::size_t>(c)].db_index];
    auto verified = verify_geometry(
        query, hist, candidates[static_cast<std::size_t>(c)].matches);
    if (verified) {
      ++st.geometrically_verified;
      ++st.accepted;
      return verified;
    }
    ++st.rejected;
  }
  return std::nullopt;
}

}  // namespace rtslam
