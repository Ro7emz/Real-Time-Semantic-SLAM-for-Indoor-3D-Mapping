// Video pipeline application (stages 1-11): decode, optional undistort,
// optional ORB feature matching, optional calibrated monocular VO, optional
// sparse mapping, optional loop-closure detection, optional pose-graph
// optimisation, optional semantic segmentation, optional semantic MapPoint
// fusion, optional annotated semantic video / coloured PLY export, optional
// display.

#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <opencv2/core.hpp>

#include "rtslam/display_stage.hpp"
#include "rtslam/feature_match_stage.hpp"
#include "rtslam/loop_closure_stage.hpp"
#include "rtslam/mapping_stage.hpp"
#include "rtslam/pipeline_config.hpp"
#include "rtslam/pose_graph_stage.hpp"
#include "rtslam/semantic_fusion.hpp"
#include "rtslam/semantic_stage.hpp"
#include "rtslam/undistort_stage.hpp"
#include "rtslam/video_pipeline.hpp"
#include "rtslam/video_source.hpp"
#include "rtslam/visual_odometry_stage.hpp"

namespace {

struct CommandLine {
  std::filesystem::path video_path;
  std::optional<std::filesystem::path> config_path;
  std::optional<bool> display;
  std::optional<bool> undistort;
  std::optional<bool> features;
  std::optional<bool> vo;
  std::optional<bool> mapping;
  std::optional<bool> loop;
  std::optional<bool> pose_graph;
  std::optional<bool> semantic;
  std::optional<bool> semantic_fusion;
  std::optional<bool> draw_keypoints;
  std::optional<bool> draw_matches;
  std::optional<bool> draw_trajectory;
  std::optional<bool> draw_map;
  std::optional<bool> semantic_map_colors;
  std::optional<bool> mutual;
  std::optional<bool> ransac;
  std::optional<int> max_features;
  std::optional<int> max_frames;
  std::optional<int> min_matches;
  std::optional<double> scale;
  std::optional<double> ratio;
  std::optional<double> essential_ransac_threshold;
  std::optional<double> essential_ransac_confidence;
  std::optional<double> min_parallax;
  std::optional<double> max_rotation;
  std::optional<std::string> trajectory_output;
  std::optional<std::string> map_output;
  std::optional<int> loop_min_separation;
  std::optional<int> loop_min_matches;
  std::optional<int> loop_min_inliers;
  std::optional<int> pose_graph_max_iterations;
  std::optional<double> pose_graph_convergence;
  std::optional<std::string> semantic_model;
  std::optional<std::string> semantic_labels;
  std::optional<int> semantic_interval;
  std::optional<bool> draw_semantic;
  std::optional<bool> draw_semantic_labels;
  std::optional<std::string> semantic_video_output;
  bool help = false;
};

class UsageError : public std::runtime_error {
 public:
  explicit UsageError(const std::string& message)
      : std::runtime_error(message) {}
};

void print_usage(std::ostream& out, std::string_view program) {
  out << "Real-Time Semantic SLAM :: video pipeline (stages 1-11)\n\n"
      << "Usage:\n"
      << "  " << program << " <video-path> [options]\n\n"
      << "Options:\n"
      << "  --display              Show the frames in a window (Esc or q to "
         "stop).\n"
      << "  --no-display           Force display off, overriding the config "
         "file.\n"
      << "  --undistort            Undistort frames using camera calibration "
         "from --config.\n"
      << "  --no-undistort         Force undistort off (default).\n"
      << "  --features             Enable ORB detection and inter-frame "
         "matching.\n"
      << "  --no-features          Force features off (default).\n"
      << "  --vo                   Enable calibrated monocular visual "
         "odometry (implies --features; requires --config and --undistort).\n"
      << "  --no-vo                Force VO off (default).\n"
      << "  --map                  Enable sparse 3D mapping (implies --vo).\n"
      << "  --no-map               Force mapping off (default).\n"
      << "  --loop                 Enable loop-closure detection (implies "
         "--vo).\n"
      << "  --no-loop              Force loop closure off (default).\n"
      << "  --pose-graph           Enable pose-graph optimisation (implies "
         "--loop).\n"
      << "  --no-pose-graph        Force pose-graph off (default).\n"
      << "  --pose-graph-max-iterations <n>  Gauss-Newton iteration limit.\n"
      << "  --pose-graph-convergence <eps>  Relative error convergence "
         "threshold.\n"
      << "  --semantic             Enable 2D semantic segmentation (ONNX via "
         "OpenCV DNN; independent of VO).\n"
      << "  --no-semantic          Force semantic off (default).\n"
      << "  --semantic-model <path>  Local ONNX model path.\n"
      << "  --semantic-labels <path> Label list (one name per line).\n"
      << "  --draw-semantic        Overlay class colours (implies --semantic).\n"
      << "  --draw-semantic-labels Region class names on large segments "
         "(implies --draw-semantic).\n"
      << "  --semantic-video-output <path>  Write annotated semantic video "
         "(implies colour overlay).\n"
      << "  --semantic-interval <n> Run inference every n frames.\n"
      << "  --semantic-fusion      Fuse 2D labels into MapPoints (implies "
         "--semantic and --map).\n"
      << "  --no-semantic-fusion   Disable MapPoint fusion (default).\n"
      << "  --semantic-map-colors  Colour map PLY by semantic class (implies "
         "--map; uses MapPoint labels).\n"
      << "  --loop-min-separation <n>  Min keyframe gap for loop candidates.\n"
      << "  --loop-min-matches <n> Minimum descriptor matches for a candidate.\n"
      << "  --loop-min-inliers <n> Minimum geometric inliers to accept a loop.\n"
      << "  --map-output <path>    PLY path for the sparse map (mapping only).\n"
      << "  --draw-map             Overlay map point count (implies --map).\n"
      << "  --trajectory-output <path>  CSV path for the diagnostic "
         "trajectory (VO only).\n"
      << "  --draw-trajectory      Overlay top-down unit-step X-Z path "
         "(implies --vo).\n"
      << "  --draw-keypoints       Overlay ORB keypoints (implies "
         "--features).\n"
      << "  --draw-matches         Overlay match lines / F-RANSAC colours "
         "(implies --features).\n"
      << "  --max-features <n>     ORB maximum features.\n"
      << "  --ratio <r>            Lowe ratio in (0,1).\n"
      << "  --mutual / --no-mutual Mutual consistency check.\n"
      << "  --ransac / --no-ransac Fundamental-matrix RANSAC outlier filter.\n"
      << "  --min-matches <n>      Minimum correspondences for VO.\n"
      << "  --essential-threshold <px>  Essential-matrix RANSAC threshold.\n"
      << "  --essential-confidence <c>  Essential-matrix RANSAC confidence.\n"
      << "  --min-parallax <deg>   Minimum median parallax for VO.\n"
      << "  --max-rotation <deg>   Maximum accepted frame-to-frame rotation.\n"
      << "  --config <path>        Load settings from an OpenCV FileStorage "
         "YAML file.\n"
      << "  --max-frames <n>       Stop after n frames (0 processes all).\n"
      << "  --scale <factor>       Scale factor for the display window.\n"
      << "  -h, --help             Show this message.\n\n"
      << "Notes:\n"
      << "  VO/map coordinates are unit-step / direction-only diagnostic — "
         "NOT metres.\n"
      << "  --loop detects/verifies closures; --pose-graph corrects keyframe "
         "poses (no full BA).\n"
      << "  --semantic runs 2D ONNX segmentation; --semantic-fusion projects "
         "MapPoints into the mask and accumulates class votes.\n"
      << "  --draw-semantic-labels + --semantic-video-output produce the Stage "
         "11 annotated video; --semantic-map-colors colours the PLY.\n"
      << "  Stages 1-8 stay unchanged when --semantic is omitted.\n\n"
      << "Examples:\n"
      << "  " << program << " data/raw/apartment_walk.mp4\n"
      << "  " << program
      << " data/raw/room.mp4 --semantic --semantic-model "
         "models/semantic/segformer_b0_ade20k.onnx "
         "--draw-semantic-labels --display\n"
      << "  " << program
      << " data/raw/room.mp4 --config config/camera_calib.yaml --undistort "
         "--vo --map --semantic --semantic-model "
         "models/semantic/segformer_b0_ade20k.onnx --semantic-fusion "
         "--semantic-map-colors --draw-semantic-labels "
         "--semantic-video-output outputs/videos/demo_semantic.mp4 "
         "--max-frames 60\n"
      << "  " << program
      << " data/raw/room.mp4 --config config/camera_calib.yaml --undistort "
         "--vo --map --loop --pose-graph --display\n";
}

std::string require_value(const std::vector<std::string>& args, std::size_t i,
                          const std::string& flag) {
  if (i + 1 >= args.size()) {
    throw UsageError("Option '" + flag + "' requires a value.");
  }
  return args[i + 1];
}

int parse_int(const std::string& text, const std::string& flag) {
  try {
    std::size_t consumed = 0;
    const int value = std::stoi(text, &consumed);
    if (consumed != text.size()) {
      throw std::invalid_argument("trailing characters");
    }
    return value;
  } catch (const std::exception&) {
    throw UsageError("Option '" + flag + "' expects an integer, got '" + text +
                     "'.");
  }
}

double parse_double(const std::string& text, const std::string& flag) {
  try {
    std::size_t consumed = 0;
    const double value = std::stod(text, &consumed);
    if (consumed != text.size()) {
      throw std::invalid_argument("trailing characters");
    }
    return value;
  } catch (const std::exception&) {
    throw UsageError("Option '" + flag + "' expects a number, got '" + text +
                     "'.");
  }
}

CommandLine parse_command_line(const std::vector<std::string>& args) {
  CommandLine cli;

  for (std::size_t i = 0; i < args.size(); ++i) {
    const std::string& arg = args[i];

    if (arg == "-h" || arg == "--help") {
      cli.help = true;
    } else if (arg == "--display") {
      cli.display = true;
    } else if (arg == "--no-display") {
      cli.display = false;
    } else if (arg == "--undistort") {
      cli.undistort = true;
    } else if (arg == "--no-undistort") {
      cli.undistort = false;
    } else if (arg == "--features") {
      cli.features = true;
    } else if (arg == "--no-features") {
      cli.features = false;
    } else if (arg == "--vo") {
      cli.vo = true;
    } else if (arg == "--no-vo") {
      cli.vo = false;
    } else if (arg == "--map") {
      cli.mapping = true;
    } else if (arg == "--no-map") {
      cli.mapping = false;
    } else if (arg == "--loop") {
      cli.loop = true;
    } else if (arg == "--no-loop") {
      cli.loop = false;
    } else if (arg == "--pose-graph") {
      cli.pose_graph = true;
    } else if (arg == "--no-pose-graph") {
      cli.pose_graph = false;
    } else if (arg == "--semantic") {
      cli.semantic = true;
    } else if (arg == "--no-semantic") {
      cli.semantic = false;
    } else if (arg == "--semantic-fusion") {
      cli.semantic_fusion = true;
      cli.semantic = true;
      cli.mapping = true;
    } else if (arg == "--no-semantic-fusion") {
      cli.semantic_fusion = false;
    } else if (arg == "--semantic-map-colors") {
      cli.semantic_map_colors = true;
      cli.mapping = true;
    } else if (arg == "--draw-semantic") {
      cli.draw_semantic = true;
      cli.semantic = true;
    } else if (arg == "--draw-semantic-labels") {
      cli.draw_semantic_labels = true;
      cli.draw_semantic = true;
      cli.semantic = true;
    } else if (arg == "--semantic-video-output") {
      cli.semantic_video_output = require_value(args, i, arg);
      cli.draw_semantic = true;
      cli.semantic = true;
      ++i;
    } else if (arg == "--draw-map") {
      cli.draw_map = true;
      cli.mapping = true;
    } else if (arg == "--draw-trajectory") {
      cli.draw_trajectory = true;
      cli.vo = true;
    } else if (arg == "--draw-keypoints") {
      cli.draw_keypoints = true;
      cli.features = true;
    } else if (arg == "--draw-matches") {
      cli.draw_matches = true;
      cli.features = true;
    } else if (arg == "--mutual") {
      cli.mutual = true;
    } else if (arg == "--no-mutual") {
      cli.mutual = false;
    } else if (arg == "--ransac") {
      cli.ransac = true;
    } else if (arg == "--no-ransac") {
      cli.ransac = false;
    } else if (arg == "--config") {
      cli.config_path = require_value(args, i, arg);
      ++i;
    } else if (arg == "--trajectory-output") {
      cli.trajectory_output = require_value(args, i, arg);
      ++i;
    } else if (arg == "--map-output") {
      cli.map_output = require_value(args, i, arg);
      ++i;
    } else if (arg == "--loop-min-separation") {
      cli.loop_min_separation = parse_int(require_value(args, i, arg), arg);
      ++i;
    } else if (arg == "--loop-min-matches") {
      cli.loop_min_matches = parse_int(require_value(args, i, arg), arg);
      ++i;
    } else if (arg == "--loop-min-inliers") {
      cli.loop_min_inliers = parse_int(require_value(args, i, arg), arg);
      ++i;
    } else if (arg == "--pose-graph-max-iterations") {
      cli.pose_graph_max_iterations =
          parse_int(require_value(args, i, arg), arg);
      ++i;
    } else if (arg == "--pose-graph-convergence") {
      cli.pose_graph_convergence =
          parse_double(require_value(args, i, arg), arg);
      ++i;
    } else if (arg == "--semantic-model") {
      cli.semantic_model = require_value(args, i, arg);
      ++i;
    } else if (arg == "--semantic-labels") {
      cli.semantic_labels = require_value(args, i, arg);
      ++i;
    } else if (arg == "--semantic-interval") {
      cli.semantic_interval = parse_int(require_value(args, i, arg), arg);
      ++i;
    } else if (arg == "--max-frames") {
      const int value = parse_int(require_value(args, i, arg), arg);
      if (value < 0) {
        throw UsageError("Option '--max-frames' must not be negative.");
      }
      cli.max_frames = value;
      ++i;
    } else if (arg == "--max-features") {
      cli.max_features = parse_int(require_value(args, i, arg), arg);
      ++i;
    } else if (arg == "--min-matches") {
      cli.min_matches = parse_int(require_value(args, i, arg), arg);
      ++i;
    } else if (arg == "--ratio") {
      cli.ratio = parse_double(require_value(args, i, arg), arg);
      ++i;
    } else if (arg == "--essential-threshold") {
      cli.essential_ransac_threshold =
          parse_double(require_value(args, i, arg), arg);
      ++i;
    } else if (arg == "--essential-confidence") {
      cli.essential_ransac_confidence =
          parse_double(require_value(args, i, arg), arg);
      ++i;
    } else if (arg == "--min-parallax") {
      cli.min_parallax = parse_double(require_value(args, i, arg), arg);
      ++i;
    } else if (arg == "--max-rotation") {
      cli.max_rotation = parse_double(require_value(args, i, arg), arg);
      ++i;
    } else if (arg == "--scale") {
      const double value = parse_double(require_value(args, i, arg), arg);
      if (!(value > 0.0)) {
        throw UsageError("Option '--scale' must be greater than 0.");
      }
      cli.scale = value;
      ++i;
    } else if (!arg.empty() && arg.front() == '-') {
      throw UsageError("Unknown option '" + arg + "'.");
    } else if (cli.video_path.empty()) {
      cli.video_path = arg;
    } else {
      throw UsageError("Unexpected extra argument '" + arg +
                       "'. Only one video path is accepted.");
    }
  }

  if (!cli.help && cli.video_path.empty()) {
    throw UsageError("No video path was given.");
  }
  return cli;
}

std::string format_duration(double seconds) {
  if (seconds <= 0.0) {
    return "unknown";
  }
  const int total = static_cast<int>(seconds);
  std::ostringstream out;
  out << total / 60 << "m " << std::setw(2) << std::setfill('0') << total % 60
      << "s";
  return out.str();
}

void print_video_info(const rtslam::VideoSource& source) {
  const rtslam::VideoMetadata& meta = source.metadata();
  std::cout << "Video\n"
            << "  path              : " << source.path().string() << '\n'
            << "  resolution        : " << meta.width << " x " << meta.height
            << '\n';

  std::cout << "  fps (container)   : ";
  if (meta.fps > 0.0) {
    std::cout << std::fixed << std::setprecision(2) << meta.fps << '\n';
  } else {
    std::cout << "unknown\n";
  }

  std::cout << "  frames (reported) : ";
  if (meta.reported_frame_count > 0) {
    std::cout << meta.reported_frame_count << '\n';
  } else {
    std::cout << "unknown\n";
  }

  std::cout << "  duration          : "
            << format_duration(meta.duration_seconds()) << '\n'
            << "  codec             : "
            << (meta.fourcc.empty() ? "unknown" : meta.fourcc) << '\n';
}

/// Prints camera metadata without numerical intrinsics or distortion
/// (privacy: local calibration YAML values must not be echoed).
void print_camera_info(const rtslam::CameraConfig& camera) {
  std::cout << "Camera\n"
            << "  name              : "
            << (camera.name.empty() ? "unnamed" : camera.name) << '\n';
  if (camera.is_calibrated()) {
    std::cout << "  intrinsics        : calibrated (values not printed)\n"
              << "  distortion coeffs : " << camera.distortion.size()
              << " (values not printed)\n"
              << "  calib resolution  : " << camera.width << " x "
              << camera.height << '\n';
    if (camera.rms_error > 0.0) {
      std::cout << std::fixed << std::setprecision(3)
                << "  calib RMS         : " << camera.rms_error << " px\n";
    }
  } else {
    std::cout << "  intrinsics        : not calibrated\n";
  }
}

void print_stats(const rtslam::PipelineStats& stats, double container_fps,
                 bool display_enabled) {
  std::cout << "Processing\n"
            << "  frames decoded    : " << stats.frames_processed << '\n'
            << std::fixed << std::setprecision(3)
            << "  avg decode        : " << stats.avg_decode_ms() << " ms\n"
            << "  avg stages        : " << stats.avg_stages_ms() << " ms\n"
            << "  avg per frame     : " << stats.avg_frame_ms() << " ms\n"
            << std::setprecision(2)
            << "  total time        : " << stats.total_wall_ms / 1000.0
            << " s\n"
            << "  achieved fps      : " << stats.achieved_fps() << '\n';

  if (container_fps > 0.0 && stats.achieved_fps() > 0.0) {
    std::cout << "  real-time factor  : "
              << stats.achieved_fps() / container_fps << " x\n";
  }
  if (display_enabled) {
    std::cout << "  note              : display mode adds GUI and waitKey "
                 "overhead; measure throughput without --display\n";
  }
}

}  // namespace

int main(int argc, char** argv) {
  const std::string program =
      argc > 0 ? std::filesystem::path(argv[0]).filename().string()
               : "video_pipeline";
  const std::vector<std::string> args(argv + (argc > 0 ? 1 : 0), argv + argc);

  CommandLine cli;
  try {
    cli = parse_command_line(args);
  } catch (const UsageError& e) {
    std::cerr << "Error: " << e.what() << "\n\n";
    print_usage(std::cerr, program);
    return EXIT_FAILURE;
  }

  if (cli.help) {
    print_usage(std::cout, program);
    return EXIT_SUCCESS;
  }

  try {
    rtslam::PipelineConfig config;
    if (cli.config_path) {
      config = rtslam::PipelineConfig::load(*cli.config_path);
      std::cout << "Loaded configuration from " << cli.config_path->string()
                << "\n\n";
    }

    // Command line arguments win over the configuration file.
    const bool display = cli.display.value_or(config.video.display);
    bool undistort = cli.undistort.value_or(config.video.undistort);
    bool features = cli.features.value_or(config.features.enabled);
    bool vo = cli.vo.value_or(config.vo.enabled);
    bool mapping = cli.mapping.value_or(config.mapping.enabled);
    bool loop = cli.loop.value_or(config.loop.enabled);
    bool pose_graph = cli.pose_graph.value_or(config.pose_graph.enabled);
    bool semantic = cli.semantic.value_or(config.semantic.enabled);
    bool semantic_fusion =
        cli.semantic_fusion.value_or(config.semantic.fuse_map_points);
    const double scale = cli.scale.value_or(config.video.display_scale);
    const int max_frames = cli.max_frames.value_or(config.video.max_frames);

    if (cli.draw_keypoints) {
      config.features.draw_keypoints = true;
      features = true;
    }
    if (cli.draw_matches) {
      config.features.draw_matches = true;
      features = true;
    }
    if (cli.draw_trajectory) {
      config.vo.draw_trajectory = true;
      vo = true;
    }
    if (cli.draw_map) {
      config.mapping.draw_map = true;
      mapping = true;
    }
    if (cli.semantic_map_colors && *cli.semantic_map_colors) {
      config.mapping.semantic_map_colors = true;
      mapping = true;
    }
    if (cli.max_features) {
      config.features.max_features = *cli.max_features;
    }
    if (cli.ratio) {
      config.features.ratio = *cli.ratio;
    }
    if (cli.mutual) {
      config.features.mutual = *cli.mutual;
    }
    if (cli.ransac) {
      config.features.ransac = *cli.ransac;
    }
    if (cli.min_matches) {
      config.vo.min_matches = *cli.min_matches;
    }
    if (cli.essential_ransac_threshold) {
      config.vo.essential_ransac_threshold = *cli.essential_ransac_threshold;
    }
    if (cli.essential_ransac_confidence) {
      config.vo.essential_ransac_confidence = *cli.essential_ransac_confidence;
    }
    if (cli.min_parallax) {
      config.vo.min_parallax_deg = *cli.min_parallax;
    }
    if (cli.max_rotation) {
      config.vo.max_rotation_deg = *cli.max_rotation;
    }
    if (cli.trajectory_output) {
      config.vo.trajectory_output = *cli.trajectory_output;
    }
    if (cli.map_output) {
      config.mapping.map_output = *cli.map_output;
    }
    if (cli.loop_min_separation) {
      config.loop.min_keyframe_separation = *cli.loop_min_separation;
    }
    if (cli.loop_min_matches) {
      config.loop.min_descriptor_matches = *cli.loop_min_matches;
    }
    if (cli.loop_min_inliers) {
      config.loop.min_geometric_inliers = *cli.loop_min_inliers;
    }
    if (cli.pose_graph_max_iterations) {
      config.pose_graph.max_iterations = *cli.pose_graph_max_iterations;
    }
    if (cli.pose_graph_convergence) {
      config.pose_graph.convergence_threshold = *cli.pose_graph_convergence;
    }
    if (cli.semantic_model) {
      config.semantic.model_path = *cli.semantic_model;
    }
    if (cli.semantic_labels) {
      config.semantic.labels_path = *cli.semantic_labels;
    }
    if (cli.semantic_interval) {
      config.semantic.inference_interval = *cli.semantic_interval;
    }
    if (cli.draw_semantic) {
      config.semantic.draw_semantic = true;
      semantic = true;
    }
    if (cli.draw_semantic_labels && *cli.draw_semantic_labels) {
      config.semantic.draw_semantic_labels = true;
      config.semantic.draw_semantic = true;
      semantic = true;
    }
    if (cli.semantic_video_output) {
      config.semantic.semantic_video_output = *cli.semantic_video_output;
      config.semantic.draw_semantic = true;
      semantic = true;
    }
    if (cli.semantic_fusion && *cli.semantic_fusion) {
      config.semantic.fuse_map_points = true;
      semantic_fusion = true;
      semantic = true;
      mapping = true;
    }
    if (cli.semantic_fusion && !*cli.semantic_fusion) {
      config.semantic.fuse_map_points = false;
      semantic_fusion = false;
    }

    // --pose-graph implies --loop; --map/--loop imply --vo; --vo implies features.
    // --semantic is independent of VO.
    // --semantic-fusion implies --semantic and --map.
    if (semantic_fusion) {
      if (cli.semantic && !*cli.semantic) {
        throw rtslam::SemanticError(
            "--semantic-fusion requires semantic segmentation; remove "
            "--no-semantic.");
      }
      if (cli.mapping && !*cli.mapping) {
        throw rtslam::SemanticError(
            "--semantic-fusion requires sparse mapping; remove --no-map.");
      }
      semantic = true;
      mapping = true;
    }
    if (pose_graph) {
      if (cli.loop && !*cli.loop) {
        throw rtslam::PoseGraphError(
            "--pose-graph requires loop closure; remove --no-loop.");
      }
      loop = true;
    }
    if (mapping) {
      if (cli.vo && !*cli.vo) {
        throw rtslam::MappingError(
            "--map requires visual odometry; remove --no-vo.");
      }
      vo = true;
    }
    if (loop) {
      if (cli.vo && !*cli.vo) {
        throw rtslam::LoopClosureError(
            "--loop requires visual odometry; remove --no-vo.");
      }
      vo = true;
    }
    if (vo) {
      if (cli.features && !*cli.features) {
        throw rtslam::VisualOdometryError(
            "--vo requires feature matching; remove --no-features.");
      }
      features = true;
    }

    config.features.enabled = features;
    config.vo.enabled = vo;
    config.mapping.enabled = mapping;
    config.loop.enabled = loop;
    config.pose_graph.enabled = pose_graph;
    config.semantic.enabled = semantic;
    config.semantic.fuse_map_points = semantic_fusion;
    config.features.validate();
    config.vo.validate();
    config.mapping.validate();
    config.loop.validate();
    config.pose_graph.validate();
    config.semantic.validate();

    if (semantic_fusion && !mapping) {
      throw rtslam::SemanticError("--semantic-fusion requires --map.");
    }
    if (semantic_fusion && !semantic) {
      throw rtslam::SemanticError("--semantic-fusion requires --semantic.");
    }

    if (undistort && !cli.config_path) {
      throw rtslam::CalibrationError(
          "--undistort requires --config pointing at a calibrated camera "
          "YAML.");
    }

    if (vo) {
      if (!cli.config_path) {
        throw rtslam::VisualOdometryError(
            "--vo requires --config pointing at a calibrated camera YAML.");
      }
      if (!config.camera.is_calibrated()) {
        throw rtslam::VisualOdometryError(
            "--vo requires a calibrated camera section in the config file.");
      }
      if (!undistort) {
        throw rtslam::VisualOdometryError(
            "--vo requires --undistort so that frames are remapped with the "
            "calibration before pose estimation.");
      }
      config.camera.validate_calibrated();
    }

    if (mapping && !vo) {
      throw rtslam::MappingError("--map requires --vo.");
    }
    if (loop && !vo) {
      throw rtslam::LoopClosureError("--loop requires --vo.");
    }
    if (pose_graph && !loop) {
      throw rtslam::PoseGraphError("--pose-graph requires --loop.");
    }

    rtslam::VideoSource source(cli.video_path);
    print_video_info(source);
    if (cli.config_path) {
      print_camera_info(config.camera);
    }
    std::cout << std::endl;

    const double container_fps = source.metadata().fps;
    rtslam::VideoPipeline pipeline(std::move(source));

    // Order: undistort → features → vo → mapping → loop → pose_graph →
    // semantic → semantic_fusion → display.
    if (undistort) {
      pipeline.add_stage(
          std::make_shared<rtslam::UndistortStage>(config.camera));
      std::cout << "Undistort stage enabled.\n";
    }

    std::shared_ptr<rtslam::FeatureMatchStage> feature_stage;
    if (features) {
      std::optional<rtslam::CameraConfig> camera_for_meta;
      if (config.camera.is_calibrated()) {
        camera_for_meta = config.camera;
      }
      feature_stage = std::make_shared<rtslam::FeatureMatchStage>(
          config.features, camera_for_meta);
      pipeline.add_stage(feature_stage);
      std::cout << "Feature matching stage enabled"
                << (config.features.ransac ? " (with F-RANSAC)" : "")
                << ".\n";
    }

    std::shared_ptr<rtslam::VisualOdometryStage> vo_stage;
    if (vo) {
      vo_stage = std::make_shared<rtslam::VisualOdometryStage>(config.vo,
                                                               config.camera);
      pipeline.add_stage(vo_stage);
      std::cout << "Visual odometry stage enabled "
                   "(unit-step / direction-only diagnostic trajectory).\n";
    }

    std::shared_ptr<rtslam::MappingStage> mapping_stage;
    if (mapping) {
      mapping_stage = std::make_shared<rtslam::MappingStage>(config.mapping,
                                                             config.camera);
      pipeline.add_stage(mapping_stage);
      std::cout << "Sparse mapping stage enabled "
                   "(persistent triangulated points; diagnostic units).\n";
    }

    std::shared_ptr<rtslam::LoopClosureStage> loop_stage;
    if (loop) {
      std::optional<rtslam::CameraConfig> cam;
      if (config.camera.is_calibrated()) {
        cam = config.camera;
      }
      loop_stage = std::make_shared<rtslam::LoopClosureStage>(
          config.loop, config.features, cam);
      pipeline.add_stage(loop_stage);
      std::cout << "Loop closure detection enabled "
                   "(geometric verify; pose-graph is separate).\n";
    }

    std::shared_ptr<rtslam::PoseGraphStage> pose_graph_stage;
    if (pose_graph) {
      pose_graph_stage = std::make_shared<rtslam::PoseGraphStage>(
          config.pose_graph, loop_stage, mapping_stage);
      pipeline.add_stage(pose_graph_stage);
      std::cout << "Pose-graph optimisation enabled "
                   "(corrects keyframe poses; no full BA).\n";
    }

    std::shared_ptr<rtslam::SemanticStage> semantic_stage;
    if (semantic) {
      semantic_stage =
          std::make_shared<rtslam::SemanticStage>(config.semantic);
      pipeline.add_stage(semantic_stage);
      std::cout << "Semantic segmentation enabled "
                   "(OpenCV DNN / ONNX; 2D only).\n";
    }

    if (semantic_fusion) {
      auto fusion_stage = std::make_shared<rtslam::SemanticFusionStage>(
          config.semantic, config.camera, mapping_stage);
      pipeline.add_stage(fusion_stage);
      std::cout << "Semantic MapPoint fusion enabled "
                   "(2D mask → persistent MapPoint class votes).\n";
    }

    std::shared_ptr<rtslam::DisplayStage> display_stage;
    if (display) {
      rtslam::DisplayStage::Options options;
      options.scale = scale;
      options.wait_key_ms = config.video.wait_key_ms;
      display_stage = std::make_shared<rtslam::DisplayStage>(options);
      pipeline.add_stage(display_stage);
    }

    const rtslam::PipelineStats stats = pipeline.run(max_frames);

    if (stats.frames_processed == 0) {
      std::cerr << "Error: no frames could be decoded from '"
                << cli.video_path.string()
                << "'. The file may be truncated or use an unsupported codec.\n";
      return EXIT_FAILURE;
    }

    print_stats(stats, container_fps, display);

    if (display_stage && display_stage->aborted_by_user()) {
      std::cout << "\nRun stopped by user after " << stats.frames_processed
                << " frames.\n";
    } else if (max_frames > 0 && stats.frames_processed >= max_frames) {
      std::cout << "\nStopped at the --max-frames limit of " << max_frames
                << ".\n";
    }

    return EXIT_SUCCESS;
  } catch (const rtslam::ConfigError& e) {
    std::cerr << "Configuration error: " << e.what() << '\n';
    return EXIT_FAILURE;
  } catch (const rtslam::FeatureConfigError& e) {
    std::cerr << "Feature configuration error: " << e.what() << '\n';
    return EXIT_FAILURE;
  } catch (const rtslam::VisualOdometryConfigError& e) {
    std::cerr << "VO configuration error: " << e.what() << '\n';
    return EXIT_FAILURE;
  } catch (const rtslam::VisualOdometryError& e) {
    std::cerr << "Visual odometry error: " << e.what() << '\n';
    return EXIT_FAILURE;
  } catch (const rtslam::MappingConfigError& e) {
    std::cerr << "Mapping configuration error: " << e.what() << '\n';
    return EXIT_FAILURE;
  } catch (const rtslam::MappingError& e) {
    std::cerr << "Mapping error: " << e.what() << '\n';
    return EXIT_FAILURE;
  } catch (const rtslam::LoopClosureConfigError& e) {
    std::cerr << "Loop configuration error: " << e.what() << '\n';
    return EXIT_FAILURE;
  } catch (const rtslam::LoopClosureError& e) {
    std::cerr << "Loop closure error: " << e.what() << '\n';
    return EXIT_FAILURE;
  } catch (const rtslam::PoseGraphConfigError& e) {
    std::cerr << "Pose-graph configuration error: " << e.what() << '\n';
    return EXIT_FAILURE;
  } catch (const rtslam::PoseGraphError& e) {
    std::cerr << "Pose-graph error: " << e.what() << '\n';
    return EXIT_FAILURE;
  } catch (const rtslam::SemanticConfigError& e) {
    std::cerr << "Semantic configuration error: " << e.what() << '\n';
    return EXIT_FAILURE;
  } catch (const rtslam::SemanticError& e) {
    std::cerr << "Semantic error: " << e.what() << '\n';
    return EXIT_FAILURE;
  } catch (const rtslam::CalibrationError& e) {
    std::cerr << "Calibration error: " << e.what() << '\n';
    return EXIT_FAILURE;
  } catch (const rtslam::VideoSourceError& e) {
    std::cerr << "Video error: " << e.what() << '\n';
    return EXIT_FAILURE;
  } catch (const cv::Exception& e) {
    std::cerr << "OpenCV error: " << e.what() << '\n';
    return EXIT_FAILURE;
  } catch (const std::exception& e) {
    std::cerr << "Unexpected error: " << e.what() << '\n';
    return EXIT_FAILURE;
  }
}
