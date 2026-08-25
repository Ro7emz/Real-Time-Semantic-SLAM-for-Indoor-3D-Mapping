// Stage 11 tests: annotated semantic visualisation + coloured PLY (no ONNX).

#include <algorithm>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include "rtslam/semantic.hpp"
#include "rtslam/sparse_map.hpp"

namespace {

int g_failures = 0;

void expect(bool cond, const std::string& msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << '\n';
    ++g_failures;
  } else {
    std::cout << "  ok  " << msg << '\n';
  }
}

std::filesystem::path temp_dir() {
  const auto dir =
      std::filesystem::temp_directory_path() / "rtslam_stage11_tests";
  std::filesystem::create_directories(dir);
  return dir;
}

std::string read_file(const std::filesystem::path& path) {
  std::ifstream in(path);
  return std::string((std::istreambuf_iterator<char>(in)),
                     std::istreambuf_iterator<char>());
}

rtslam::SemanticMask make_synthetic_mask(int w, int h) {
  rtslam::SemanticMask mask;
  mask.frame_index = 0;
  mask.width = w;
  mask.height = h;
  mask.class_ids = cv::Mat(h, w, CV_32SC1, cv::Scalar(0));  // wall
  mask.class_names = {"wall", "building", "sky", "floor", "tree", "ceiling",
                      "road", "bed", "windowpane", "grass", "cabinet"};
  // Large bed region (left), large floor (bottom), tiny mirror speck (ignored).
  for (int y = 40; y < 160; ++y) {
    for (int x = 30; x < 180; ++x) {
      mask.class_ids.at<int>(y, x) = 7;  // bed
    }
  }
  for (int y = 180; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      mask.class_ids.at<int>(y, x) = 3;  // floor
    }
  }
  // Tiny region (~9 px) — should be filtered by min_region_pixels.
  for (int y = 10; y < 13; ++y) {
    for (int x = 200; x < 203; ++x) {
      mask.class_ids.at<int>(y, x) = 10;  // cabinet
    }
  }
  mask.from_inference = true;
  return mask;
}

void test_deterministic_class_colors() {
  std::cout << "\n[deterministic class RGB]\n";
  unsigned char r1 = 0, g1 = 0, b1 = 0;
  unsigned char r2 = 0, g2 = 0, b2 = 0;
  rtslam::semantic_class_rgb(7, r1, g1, b1);
  rtslam::semantic_class_rgb(7, r2, g2, b2);
  expect(r1 == r2 && g1 == g2 && b1 == b2, "same class → same RGB");

  unsigned char ra = 0, ga = 0, ba = 0;
  unsigned char rb = 0, gb = 0, bb = 0;
  rtslam::semantic_class_rgb(0, ra, ga, ba);  // wall
  rtslam::semantic_class_rgb(7, rb, gb, bb);  // bed
  expect(!(ra == rb && ga == gb && ba == bb),
         "different classes → different RGB");

  const cv::Scalar bgr = rtslam::semantic_class_color(7);
  expect(static_cast<int>(bgr[2]) == static_cast<int>(r1) &&
             static_cast<int>(bgr[1]) == static_cast<int>(g1) &&
             static_cast<int>(bgr[0]) == static_cast<int>(b1),
         "overlay BGR matches export RGB");
}

void test_unlabeled_neutral_color() {
  std::cout << "\n[unlabeled fallback]\n";
  unsigned char r = 0, g = 0, b = 0;
  rtslam::unlabeled_map_point_rgb(r, g, b);
  expect(r == 180 && g == 180 && b == 180, "neutral gray 180,180,180");

  rtslam::MapPoint p;
  p.semantic_class_id = -1;
  p.semantic_observation_count = 0;
  unsigned char pr = 0, pg = 0, pb = 0;
  rtslam::map_point_export_rgb(p, pr, pg, pb);
  expect(pr == 180 && pg == 180 && pb == 180, "unlabeled MapPoint → neutral");

  p.semantic_class_id = 42;
  p.semantic_observation_count = 0;  // has_semantic_label() false
  rtslam::map_point_export_rgb(p, pr, pg, pb);
  expect(pr == 180 && pg == 180 && pb == 180,
         "incomplete semantic state → neutral");
}

void test_region_label_placement() {
  std::cout << "\n[region labels]\n";
  const int w = 320;
  const int h = 240;
  const rtslam::SemanticMask mask = make_synthetic_mask(w, h);

  const auto regions = rtslam::find_semantic_region_labels(mask, 2500, 12);
  expect(!regions.empty(), "finds at least one large region");
  bool has_bed = false;
  bool has_floor = false;
  bool has_tiny = false;
  for (const auto& r : regions) {
    if (r.class_id == 7) {
      has_bed = true;
    }
    if (r.class_id == 3) {
      has_floor = true;
    }
    if (r.class_id == 10) {
      has_tiny = true;
    }
    expect(r.area >= 2500, "kept region meets min area");
  }
  expect(has_bed, "bed region labelled");
  expect(has_floor, "floor region labelled");
  expect(!has_tiny, "tiny cabinet region filtered");

  const auto tiny_only =
      rtslam::find_semantic_region_labels(mask, /*min*/ 100000, 12);
  expect(tiny_only.empty(), "all regions filtered when min is huge");

  cv::Mat frame(h, w, CV_8UC3, cv::Scalar(40, 40, 40));
  const cv::Mat before = frame.clone();
  rtslam::draw_semantic_overlay(frame, mask, 0.45, false);
  rtslam::draw_semantic_region_labels(frame, mask, 2500, 12);
  expect(frame.cols == w && frame.rows == h, "annotated frame keeps size");
  expect(cv::norm(frame, before, cv::NORM_L1) > 0.0, "overlay changed pixels");

  // White text drawn for BED / FLOOR / WALL — sample near bed centroid.
  bool found_bright = false;
  for (const auto& r : regions) {
    if (r.class_id != 7) {
      continue;
    }
    const int x0 = std::max(0, r.centroid.x - 40);
    const int y0 = std::max(0, r.centroid.y - 20);
    const int x1 = std::min(w, r.centroid.x + 80);
    const int y1 = std::min(h, r.centroid.y + 20);
    for (int y = y0; y < y1 && !found_bright; ++y) {
      for (int x = x0; x < x1; ++x) {
        const cv::Vec3b px = frame.at<cv::Vec3b>(y, x);
        if (px[0] > 200 && px[1] > 200 && px[2] > 200) {
          found_bright = true;
        }
      }
    }
  }
  expect(found_bright, "white label text pixels present near bed");
}

void test_annotated_video_writer_no_gui() {
  std::cout << "\n[annotated video writer]\n";
  const int w = 320;
  const int h = 240;
  const rtslam::SemanticMask mask = make_synthetic_mask(w, h);
  const auto path = temp_dir() / "stage11_annot.mp4";

  cv::VideoWriter writer;
  const int fourcc = cv::VideoWriter::fourcc('m', 'p', '4', 'v');
  expect(writer.open(path.string(), fourcc, 10.0, cv::Size(w, h), true),
         "VideoWriter opens without GUI");
  for (int i = 0; i < 5; ++i) {
    cv::Mat frame(h, w, CV_8UC3, cv::Scalar(30, 30, 30));
    rtslam::draw_semantic_overlay(frame, mask, 0.45, false);
    rtslam::draw_semantic_region_labels(frame, mask, 2500, 8);
    expect(frame.cols == w && frame.rows == h, "frame size preserved");
    writer.write(frame);
  }
  writer.release();
  expect(std::filesystem::exists(path) && std::filesystem::file_size(path) > 0,
         "annotated mp4 written");

  cv::VideoCapture cap(path.string());
  expect(cap.isOpened(), "annotated mp4 readable");
  expect(static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH)) == w,
         "output width matches");
  expect(static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT)) == h,
         "output height matches");
  cv::Mat loaded;
  int n = 0;
  while (cap.read(loaded)) {
    ++n;
    expect(loaded.cols == w && loaded.rows == h, "decoded frame size ok");
  }
  expect(n > 0, "frame count > 0");
}

void test_colored_ply_export() {
  std::cout << "\n[colored PLY export]\n";
  rtslam::SparseMap map;
  const std::int64_t id0 =
      map.add_point({1.0, 2.0, 3.0}, 0, 0, {10.f, 10.f}, 1, 1, {11.f, 11.f},
                    0.5);
  const std::int64_t id1 =
      map.add_point({4.0, 5.0, 6.0}, 0, 2, {20.f, 20.f}, 1, 3, {21.f, 21.f},
                    0.5);
  const std::int64_t id2 =
      map.add_point({7.0, 8.0, 9.0}, 0, 4, {30.f, 30.f}, 1, 5, {31.f, 31.f},
                    0.5);

  auto* bed = map.find(id0);
  bed->add_semantic_observation(7);
  bed->add_semantic_observation(7);
  auto* wall = map.find(id1);
  wall->add_semantic_observation(0);
  (void)id2;

  unsigned char er = 0, eg = 0, eb = 0;
  rtslam::semantic_class_rgb(7, er, eg, eb);

  const auto ply = temp_dir() / "semantic_map.ply";
  rtslam::MapPlyExportOptions opts;
  opts.semantic_colors = true;
  const auto stats = rtslam::write_map_ply(ply, map, opts);
  expect(stats.total_points == 3, "3 valid points exported");
  expect(stats.labeled_points == 2, "2 labelled");
  expect(stats.unlabeled_points == 1, "1 unlabelled");
  const auto it7 = stats.class_counts.find(7);
  const auto it0 = stats.class_counts.find(0);
  expect(it7 != stats.class_counts.end() && it7->second == 1 &&
             it0 != stats.class_counts.end() && it0->second == 1,
         "class counts recorded");

  const std::string text = read_file(ply);
  expect(text.find("property uchar red") != std::string::npos, "header has red");
  expect(text.find("property uchar green") != std::string::npos,
         "header has green");
  expect(text.find("property uchar blue") != std::string::npos,
         "header has blue");
  expect(text.find("property int semantic_class_id") != std::string::npos,
         "header has semantic_class_id");
  expect(text.find("property float semantic_confidence") != std::string::npos,
         "header has semantic_confidence");
  expect(text.find("property int semantic_observation_count") !=
             std::string::npos,
         "header has semantic_observation_count");
  expect(text.find("element vertex 3") != std::string::npos, "vertex count 3");

  std::ostringstream bed_rgb;
  bed_rgb << static_cast<int>(er) << ' ' << static_cast<int>(eg) << ' '
          << static_cast<int>(eb);
  expect(text.find(bed_rgb.str()) != std::string::npos,
         "PLY contains bed class RGB");
  {
    std::istringstream ss(text);
    std::string line;
    bool found_bed = false;
    while (std::getline(ss, line)) {
      if (line.find("1 2 3 ") == 0) {
        found_bed = true;
        expect(line.find(" 7 ") != std::string::npos,
               "bed vertex has class id 7");
        expect(line.find(bed_rgb.str()) != std::string::npos,
               "bed vertex RGB matches class 7");
        break;
      }
    }
    expect(found_bed, "found bed vertex line");
  }

  expect(text.find("7 8 9 180 180 180 -1") != std::string::npos,
         "unlabeled vertex RGB + class -1");
}

void test_legacy_ply_still_works() {
  std::cout << "\n[legacy xyz PLY]\n";
  rtslam::SparseMap map;
  map.add_point({0.5, 0.5, 2.0}, 0, 1, 0.1);
  const auto ply = temp_dir() / "legacy_map.ply";
  rtslam::MapPlyExportOptions opts;
  const auto stats = rtslam::write_map_ply(ply, map, opts);
  expect(stats.total_points == 1, "one point");
  const std::string text = read_file(ply);
  expect(text.find("property uchar red") == std::string::npos,
         "legacy has no RGB properties");
  expect(text.find("property float x") != std::string::npos, "has x");
  expect(text.find("0.5 0.5 2") != std::string::npos ||
             text.find("0.5 0.5 2.0") != std::string::npos,
         "xyz written");
  expect(text.find("NOT metres") != std::string::npos, "scale warning present");
}

void test_invalid_class_no_crash() {
  std::cout << "\n[invalid class export]\n";
  rtslam::SparseMap map;
  const std::int64_t id = map.add_point({1, 1, 1}, 0, 1, 0.0);
  auto* p = map.find(id);
  p->semantic_observation_count = 2;
  p->semantic_class_id = -5;
  p->semantic_confidence = 0.5;
  unsigned char r = 0, g = 0, b = 0;
  rtslam::map_point_export_rgb(*p, r, g, b);
  expect(r == 180 && g == 180 && b == 180, "bad class id → neutral");

  rtslam::MapPlyExportOptions opts;
  opts.semantic_colors = true;
  const auto ply = temp_dir() / "bad_class.ply";
  const auto stats = rtslam::write_map_ply(ply, map, opts);
  expect(stats.total_points == 1, "exported without crash");
  expect(std::filesystem::file_size(ply) > 0, "PLY non-empty");
}

}  // namespace

int main() {
  std::cout << "Stage 11 tests (no neural weights required)\n";
  try {
    test_deterministic_class_colors();
    test_unlabeled_neutral_color();
    test_region_label_placement();
    test_annotated_video_writer_no_gui();
    test_colored_ply_export();
    test_legacy_ply_still_works();
    test_invalid_class_no_crash();
  } catch (const std::exception& e) {
    std::cerr << "EXCEPTION: " << e.what() << '\n';
    return EXIT_FAILURE;
  }
  if (g_failures > 0) {
    std::cerr << "\n" << g_failures << " failure(s)\n";
    return EXIT_FAILURE;
  }
  std::cout << "\nAll Stage 11 tests passed.\n";
  return EXIT_SUCCESS;
}
