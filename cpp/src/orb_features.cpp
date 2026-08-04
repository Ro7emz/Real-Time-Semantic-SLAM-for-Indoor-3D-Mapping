#include "rtslam/orb_features.hpp"

#include <algorithm>
#include <chrono>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

namespace rtslam {
namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

}  // namespace

OrbExtractor::OrbExtractor(const FeatureConfig& config) {
  config.validate();
  orb_ = cv::ORB::create(config.max_features, static_cast<float>(config.scale_factor),
                         config.n_levels, 31, 0, 2, cv::ORB::HARRIS_SCORE,
                         31, config.fast_threshold);
}

FrameFeatures OrbExtractor::extract(const cv::Mat& image) const {
  FrameFeatures out;
  if (image.empty()) {
    return out;
  }

  cv::Mat gray;
  if (image.channels() == 1) {
    gray = image;
  } else {
    cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
  }

  // Uniformly blank (or nearly blank) images yield no useful corners.
  double min_v = 0.0;
  double max_v = 0.0;
  cv::minMaxLoc(gray, &min_v, &max_v);
  if (max_v - min_v < 1.0) {
    return out;
  }

  orb_->detectAndCompute(gray, cv::noArray(), out.keypoints, out.descriptors);
  if (out.descriptors.empty() ||
      out.descriptors.rows != static_cast<int>(out.keypoints.size())) {
    out.keypoints.clear();
    out.descriptors.release();
  }
  return out;
}

FeatureMatcher::FeatureMatcher(const FeatureConfig& config)
    : config_(config), matcher_(cv::NORM_HAMMING, false) {
  config_.validate();
}

FeatureMatches FeatureMatcher::match(const FrameFeatures& prev,
                                     const FrameFeatures& curr) const {
  FeatureMatches result;
  result.stats.prev_keypoints = prev.size();
  result.stats.curr_keypoints = curr.size();

  if (prev.empty() || curr.empty()) {
    result.stats.note = "empty descriptors";
    return result;
  }

  const auto t0 = Clock::now();
  std::vector<std::vector<cv::DMatch>> knn;
  matcher_.knnMatch(curr.descriptors, prev.descriptors, knn, 2);
  result.stats.raw_matches = knn.size();

  std::vector<cv::DMatch> ratio_kept;
  ratio_kept.reserve(knn.size());
  for (const auto& candidates : knn) {
    if (candidates.empty()) {
      continue;
    }
    if (candidates.size() == 1) {
      // Only one neighbour — keep it; Lowe ratio needs two distances.
      ratio_kept.push_back(candidates[0]);
      continue;
    }
    if (candidates[0].distance <
        static_cast<float>(config_.ratio) * candidates[1].distance) {
      ratio_kept.push_back(candidates[0]);
    }
  }
  result.stats.ratio_matches = ratio_kept.size();

  std::vector<cv::DMatch> mutual_kept;
  if (config_.mutual) {
    std::vector<std::vector<cv::DMatch>> knn_back;
    matcher_.knnMatch(prev.descriptors, curr.descriptors, knn_back, 1);

    std::unordered_map<int, int> train_to_query;
    train_to_query.reserve(knn_back.size());
    for (const auto& candidates : knn_back) {
      if (!candidates.empty()) {
        // candidates[0].queryIdx is in prev (train space of forward match)
        // candidates[0].trainIdx is in curr
        train_to_query[candidates[0].queryIdx] = candidates[0].trainIdx;
      }
    }

    mutual_kept.reserve(ratio_kept.size());
    std::unordered_set<int> used_train;
    std::unordered_set<int> used_query;
    for (const auto& m : ratio_kept) {
      const auto it = train_to_query.find(m.trainIdx);
      if (it == train_to_query.end() || it->second != m.queryIdx) {
        continue;
      }
      if (used_train.count(m.trainIdx) || used_query.count(m.queryIdx)) {
        continue;
      }
      used_train.insert(m.trainIdx);
      used_query.insert(m.queryIdx);
      mutual_kept.push_back(m);
    }
  } else {
    // Still prevent duplicate train/query assignments by greedy distance order.
    std::sort(ratio_kept.begin(), ratio_kept.end(),
              [](const cv::DMatch& a, const cv::DMatch& b) {
                return a.distance < b.distance;
              });
    std::unordered_set<int> used_train;
    std::unordered_set<int> used_query;
    mutual_kept.reserve(ratio_kept.size());
    for (const auto& m : ratio_kept) {
      if (used_train.count(m.trainIdx) || used_query.count(m.queryIdx)) {
        continue;
      }
      used_train.insert(m.trainIdx);
      used_query.insert(m.queryIdx);
      mutual_kept.push_back(m);
    }
  }
  result.stats.mutual_matches = mutual_kept.size();
  result.matches = std::move(mutual_kept);
  result.inlier_mask.assign(result.matches.size(), 1);
  result.stats.ransac_inliers = result.matches.size();
  result.stats.inlier_ratio =
      result.stats.mutual_matches > 0
          ? static_cast<double>(result.stats.ransac_inliers) /
                static_cast<double>(result.stats.mutual_matches)
          : 0.0;
  result.stats.match_ms = elapsed_ms(t0, Clock::now());

  if (config_.ransac) {
    apply_fundamental_ransac(prev, curr, result);
  }
  return result;
}

void FeatureMatcher::apply_fundamental_ransac(const FrameFeatures& prev,
                                              const FrameFeatures& curr,
                                              FeatureMatches& result) const {
  if (result.matches.size() < static_cast<std::size_t>(config_.min_matches)) {
    result.stats.ransac_skipped = true;
    result.stats.note = "RANSAC skipped: fewer than min_matches correspondences";
    result.stats.ransac_inliers = result.matches.size();
    result.stats.inlier_ratio =
        result.stats.mutual_matches > 0
            ? static_cast<double>(result.stats.ransac_inliers) /
                  static_cast<double>(result.stats.mutual_matches)
            : 0.0;
    return;
  }

  std::vector<cv::Point2f> pts_prev;
  std::vector<cv::Point2f> pts_curr;
  pts_prev.reserve(result.matches.size());
  pts_curr.reserve(result.matches.size());
  for (const auto& m : result.matches) {
    pts_prev.push_back(prev.keypoints[static_cast<std::size_t>(m.trainIdx)].pt);
    pts_curr.push_back(curr.keypoints[static_cast<std::size_t>(m.queryIdx)].pt);
  }

  cv::Mat mask;
  cv::Mat F;
  try {
    F = cv::findFundamentalMat(pts_prev, pts_curr, cv::FM_RANSAC,
                               config_.ransac_reproj_threshold,
                               config_.ransac_confidence, mask);
  } catch (const cv::Exception&) {
    result.stats.ransac_skipped = true;
    result.stats.note = "RANSAC skipped: findFundamentalMat failed";
    return;
  }

  if (F.empty() || mask.empty()) {
    result.stats.ransac_skipped = true;
    result.stats.note = "RANSAC skipped: degenerate configuration";
    return;
  }

  result.stats.ransac_ran = true;
  result.inlier_mask.assign(result.matches.size(), 0);
  std::size_t inliers = 0;
  for (int i = 0; i < mask.rows; ++i) {
    const bool ok = mask.at<uchar>(i, 0) != 0;
    result.inlier_mask[static_cast<std::size_t>(i)] = ok ? 1 : 0;
    if (ok) {
      ++inliers;
    }
  }
  result.stats.ransac_inliers = inliers;
  result.stats.inlier_ratio =
      result.stats.mutual_matches > 0
          ? static_cast<double>(inliers) /
                static_cast<double>(result.stats.mutual_matches)
          : 0.0;
}

void draw_feature_overlay(cv::Mat& bgr, const FrameFeatures& prev,
                          const FrameFeatures& curr,
                          const FeatureMatches& matches, bool draw_keypoints,
                          bool draw_matches, const FeatureMatchStats& stats) {
  if (bgr.empty()) {
    return;
  }
  if (bgr.channels() == 1) {
    cv::cvtColor(bgr, bgr, cv::COLOR_GRAY2BGR);
  }

  if (draw_keypoints && !curr.keypoints.empty()) {
    cv::drawKeypoints(bgr, curr.keypoints, bgr, cv::Scalar(0, 255, 255),
                      cv::DrawMatchesFlags::DRAW_RICH_KEYPOINTS);
  }

  if (draw_matches && !matches.matches.empty() && !prev.empty()) {
    for (std::size_t i = 0; i < matches.matches.size(); ++i) {
      const auto& m = matches.matches[i];
      const cv::Point2f& p0 =
          prev.keypoints[static_cast<std::size_t>(m.trainIdx)].pt;
      const cv::Point2f& p1 =
          curr.keypoints[static_cast<std::size_t>(m.queryIdx)].pt;
      const bool inlier =
          i < matches.inlier_mask.size() && matches.inlier_mask[i] != 0;
      const cv::Scalar color =
          inlier ? cv::Scalar(0, 220, 0) : cv::Scalar(0, 0, 220);
      cv::line(bgr, p0, p1, color, 1, cv::LINE_AA);
      cv::circle(bgr, p1, 2, color, cv::FILLED, cv::LINE_AA);
    }
  }

  std::ostringstream banner;
  banner << "kp " << stats.curr_keypoints << "  raw " << stats.raw_matches
         << "  ratio " << stats.ratio_matches << "  mutual "
         << stats.mutual_matches;
  if (stats.ransac_ran) {
    banner << "  F-inliers " << stats.ransac_inliers << " ("
           << static_cast<int>(stats.inlier_ratio * 100.0) << "%)";
  } else if (stats.ransac_skipped) {
    banner << "  F-RANSAC skipped";
  }
  cv::rectangle(bgr, cv::Rect(0, 0, bgr.cols, 28), cv::Scalar(20, 20, 20),
                cv::FILLED);
  cv::putText(bgr, banner.str(), cv::Point(8, 20), cv::FONT_HERSHEY_SIMPLEX,
              0.5, cv::Scalar(240, 240, 240), 1, cv::LINE_AA);
}

}  // namespace rtslam
