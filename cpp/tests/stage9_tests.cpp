// Stage 9 tests — model-independent logic only (no ONNX weights required).

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include "rtslam/pipeline_config.hpp"
#include "rtslam/semantic.hpp"

namespace {

int g_failures = 0;

void expect(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    ++g_failures;
  } else {
    std::cout << "  ok  " << message << '\n';
  }
}

void test_argmax_and_dims() {
  std::cout << "\n[argmax decode]\n";
  // CHW logits: class 2 wins everywhere.
  int sizes[3] = {3, 4, 5};
  cv::Mat logits(3, sizes, CV_32F, cv::Scalar(0));
  for (int y = 0; y < 4; ++y) {
    for (int x = 0; x < 5; ++x) {
      logits.at<float>(0, y, x) = 0.1f;
      logits.at<float>(1, y, x) = 0.2f;
      logits.at<float>(2, y, x) = 0.9f;
    }
  }
  cv::Mat ids;
  cv::Mat conf;
  rtslam::decode_class_argmax(logits, ids, &conf);
  expect(ids.type() == CV_32SC1 && ids.rows == 4 && ids.cols == 5,
         "mask has expected size/type");
  expect(ids.at<int>(0, 0) == 2 && ids.at<int>(3, 4) == 2,
         "argmax selects class 2");
  expect(conf.type() == CV_32FC1 && std::abs(conf.at<float>(0, 0) - 0.9f) < 1e-5f,
         "confidence is max logit");
}

void test_letterbox_roundtrip() {
  std::cout << "\n[letterbox / unletterbox]\n";
  cv::Mat img(240, 320, CV_8UC3, cv::Scalar(10, 20, 30));
  rtslam::LetterboxInfo info;
  cv::Mat boxed = rtslam::letterbox_bgr(img, 256, 256, &info);
  expect(boxed.cols == 256 && boxed.rows == 256, "letterbox output size");
  expect(info.pad_left >= 0 && info.pad_top >= 0, "non-negative padding");

  cv::Mat net_mask(256, 256, CV_32SC1, cv::Scalar(0));
  // Paint a class id only in the content region.
  cv::rectangle(net_mask,
                cv::Rect(info.pad_left, info.pad_top,
                         256 - info.pad_left - info.pad_right,
                         256 - info.pad_top - info.pad_bottom),
                cv::Scalar(7), cv::FILLED);
  cv::Mat restored = rtslam::unletterbox_mask(net_mask, info);
  expect(restored.cols == 320 && restored.rows == 240,
         "restored mask matches original size");
  expect(restored.at<int>(120, 160) == 7, "content class preserved");
}

void test_labels_and_invalid() {
  std::cout << "\n[label lookup]\n";
  const auto path =
      std::filesystem::temp_directory_path() / "rtslam_stage9_labels_tmp.txt";
  {
    std::ofstream out(path);
    out << "# comment\nwall\nfloor\n\nchair\n";
  }
  const auto names = rtslam::load_label_names(path.string());
  expect(names.size() == 3, "loads three labels");
  expect(rtslam::class_name_for_id(names, 0) == "wall", "id 0 = wall");
  expect(rtslam::class_name_for_id(names, 2) == "chair", "id 2 = chair");
  expect(rtslam::class_name_for_id(names, 99) == "class_99",
         "unknown id falls back");
  expect(rtslam::class_name_for_id(names, -1) == "invalid", "negative invalid");
  std::error_code ec;
  std::filesystem::remove(path, ec);
}

void test_overlay() {
  std::cout << "\n[overlay generation]\n";
  cv::Mat bgr(64, 64, CV_8UC3, cv::Scalar(0, 0, 0));
  rtslam::SemanticMask mask;
  mask.width = 64;
  mask.height = 64;
  mask.class_ids = cv::Mat(64, 64, CV_32SC1, cv::Scalar(3));
  mask.class_names = {"a", "b", "c", "door"};
  mask.from_inference = true;
  rtslam::draw_semantic_overlay(bgr, mask, 0.5, true);
  // Overlay should change some pixels away from pure black.
  int nonzero = 0;
  for (int y = 0; y < 64; ++y) {
    for (int x = 0; x < 64; ++x) {
      const cv::Vec3b p = bgr.at<cv::Vec3b>(y, x);
      if (p[0] || p[1] || p[2]) {
        ++nonzero;
      }
    }
  }
  expect(nonzero > 100, "overlay paints coloured pixels");
  const auto ids = rtslam::unique_class_ids(mask.class_ids);
  expect(ids.size() == 1 && ids[0] == 3, "unique class ids");
}

void test_config_validation() {
  std::cout << "\n[semantic config validation]\n";
  rtslam::SemanticConfig cfg;
  cfg.validate();
  expect(true, "default semantic config validates");
  try {
    auto bad = cfg;
    bad.inference_interval = 0;
    bad.validate();
    std::cerr << "FAIL: expected throw on inference_interval\n";
    ++g_failures;
  } catch (const std::exception&) {
    std::cout << "  ok  throws on bad inference_interval\n";
  }
  expect(!cfg.enabled, "semantic disabled by default");
}

void test_ade20k_labels_file() {
  std::cout << "\n[ade20k labels file]\n";
  // Prefer repo-relative path; also try one level up from build/bin.
  std::vector<std::filesystem::path> candidates = {
      "models/semantic/ade20k_labels.txt",
      "../models/semantic/ade20k_labels.txt",
      "../../models/semantic/ade20k_labels.txt",
  };
  std::string path;
  for (const auto& c : candidates) {
    if (std::filesystem::exists(c)) {
      path = c.string();
      break;
    }
  }
  if (path.empty()) {
    std::cout << "  skip ADE20K file check (not found from cwd)\n";
    return;
  }
  try {
    const auto names = rtslam::load_label_names(path);
    expect(names.size() == 150, "ADE20K file has 150 classes");
    expect(names[0] == "wall", "class 0 is wall");
    expect(names[3] == "floor", "class 3 is floor");
  } catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    ++g_failures;
  }
}

}  // namespace

int main() {
  std::cout << "Stage 9 tests (no neural weights required)\n";
  test_argmax_and_dims();
  test_letterbox_roundtrip();
  test_labels_and_invalid();
  test_overlay();
  test_config_validation();
  test_ade20k_labels_file();

  if (g_failures == 0) {
    std::cout << "\nAll stage9 tests passed.\n";
    return EXIT_SUCCESS;
  }
  std::cerr << "\n" << g_failures << " stage9 test(s) failed.\n";
  return EXIT_FAILURE;
}
