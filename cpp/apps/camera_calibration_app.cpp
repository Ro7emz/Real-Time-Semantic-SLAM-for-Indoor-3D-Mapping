// Stage 2 application: interactive chessboard capture and camera calibration.

#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

#include "rtslam/camera_calibration.hpp"
#include "rtslam/pipeline_config.hpp"
#include "rtslam/video_source.hpp"

namespace {

struct CommandLine {
  std::optional<std::filesystem::path> video_path;
  std::optional<int> camera_index;
  std::filesystem::path output = "config/camera_calib.yaml";
  std::string camera_name = "calibrated_camera";
  int board_cols = 9;
  int board_rows = 6;
  double square_size = 0.025;
  int min_views = 12;
  double display_scale = 1.0;
  bool auto_accept = false;
  bool help = false;
};

class UsageError : public std::runtime_error {
 public:
  explicit UsageError(const std::string& message)
      : std::runtime_error(message) {}
};

void print_usage(std::ostream& out, std::string_view program) {
  out << "Real-Time Semantic SLAM :: camera calibration (stage 2)\n\n"
      << "Usage:\n"
      << "  " << program << " --video <path> [options]\n"
      << "  " << program << " --camera <index> [options]\n\n"
      << "Options:\n"
      << "  --video <path>         Calibration video file.\n"
      << "  --camera <index>       Webcam index (0 is usually the default).\n"
      << "  --board <cols>x<rows>  Inner-corner counts (default 9x6).\n"
      << "                        This is NOT the number of squares: a board\n"
      << "                        with 10x7 squares has 9x6 inner corners.\n"
      << "  --square-size <m>      Physical square side length in metres "
         "(default 0.025).\n"
      << "  --min-views <n>        Minimum accepted views before calibrate "
         "(default 12).\n"
      << "  --output <path>        Output YAML path (default "
         "config/camera_calib.yaml).\n"
      << "  --name <label>         Camera name written into the YAML.\n"
      << "  --scale <factor>       Display scale (default 1.0).\n"
      << "  --auto-accept          Accept every diverse detection without "
         "waiting for SPACE\n"
      << "                         (useful for scripted / synthetic runs).\n"
      << "  -h, --help             Show this message.\n\n"
      << "Keys (interactive mode):\n"
      << "  SPACE   Accept the current detection if it is diverse enough\n"
      << "  S       Skip the current frame without accepting\n"
      << "  C       Run calibration now (requires --min-views)\n"
      << "  Q/Esc   Quit without saving\n\n"
      << "Example:\n"
      << "  " << program
      << " --video data/raw/calib_chessboard.mp4 --board 9x6 "
         "--square-size 0.025 --output config/camera_calib.yaml\n";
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
      throw std::invalid_argument("trailing");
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
      throw std::invalid_argument("trailing");
    }
    return value;
  } catch (const std::exception&) {
    throw UsageError("Option '" + flag + "' expects a number, got '" + text +
                     "'.");
  }
}

void parse_board(const std::string& text, int& cols, int& rows) {
  const auto x = text.find('x');
  const auto X = text.find('X');
  const auto sep = x != std::string::npos ? x : X;
  if (sep == std::string::npos) {
    throw UsageError(
        "Option '--board' expects <cols>x<rows>, for example 9x6.");
  }
  cols = parse_int(text.substr(0, sep), "--board");
  rows = parse_int(text.substr(sep + 1), "--board");
}

CommandLine parse_command_line(const std::vector<std::string>& args) {
  CommandLine cli;
  for (std::size_t i = 0; i < args.size(); ++i) {
    const std::string& arg = args[i];
    if (arg == "-h" || arg == "--help") {
      cli.help = true;
    } else if (arg == "--video") {
      cli.video_path = require_value(args, i, arg);
      ++i;
    } else if (arg == "--camera") {
      cli.camera_index = parse_int(require_value(args, i, arg), arg);
      ++i;
    } else if (arg == "--board") {
      parse_board(require_value(args, i, arg), cli.board_cols, cli.board_rows);
      ++i;
    } else if (arg == "--square-size") {
      cli.square_size = parse_double(require_value(args, i, arg), arg);
      ++i;
    } else if (arg == "--min-views") {
      cli.min_views = parse_int(require_value(args, i, arg), arg);
      ++i;
    } else if (arg == "--output") {
      cli.output = require_value(args, i, arg);
      ++i;
    } else if (arg == "--name") {
      cli.camera_name = require_value(args, i, arg);
      ++i;
    } else if (arg == "--scale") {
      cli.display_scale = parse_double(require_value(args, i, arg), arg);
      ++i;
    } else if (arg == "--auto-accept") {
      cli.auto_accept = true;
    } else if (!arg.empty() && arg.front() == '-') {
      throw UsageError("Unknown option '" + arg + "'.");
    } else {
      throw UsageError("Unexpected argument '" + arg +
                       "'. Use --video or --camera.");
    }
  }

  if (!cli.help) {
    if (!cli.video_path && !cli.camera_index) {
      throw UsageError("Provide either --video <path> or --camera <index>.");
    }
    if (cli.video_path && cli.camera_index) {
      throw UsageError("Provide only one of --video or --camera.");
    }
    if (!(cli.display_scale > 0.0)) {
      throw UsageError("Option '--scale' must be greater than 0.");
    }
  }
  return cli;
}

void print_result(const rtslam::CalibrationResult& result) {
  const auto& cam = result.camera;
  std::cout << std::fixed << std::setprecision(6);
  std::cout << "\nCalibration result\n"
            << "  resolution              : " << cam.width << " x " << cam.height
            << '\n'
            << "  accepted views          : " << cam.num_views << '\n'
            << "  OpenCV RMS              : " << result.rms_error << " px\n"
            << "  mean reprojection error : " << result.mean_reprojection_error
            << " px\n"
            << "  camera matrix K:\n"
            << "    [ " << cam.fx << ", 0, " << cam.cx << " ]\n"
            << "    [ 0, " << cam.fy << ", " << cam.cy << " ]\n"
            << "    [ 0, 0, 1 ]\n"
            << "  distortion (k1 k2 p1 p2 k3 ...):";
  for (double d : cam.distortion) {
    std::cout << ' ' << d;
  }
  std::cout << "\n  per-view reprojection errors (px):\n";
  for (std::size_t i = 0; i < result.per_view_errors.size(); ++i) {
    std::cout << "    view " << std::setw(3) << (i + 1) << " : "
              << result.per_view_errors[i] << '\n';
  }
}

bool run_calibration_and_save(const rtslam::CalibrationCollector& collector,
                              const CommandLine& cli) {
  const rtslam::CalibrationResult result =
      rtslam::CameraCalibrator::calibrate(collector, cli.camera_name);
  print_result(result);

  rtslam::PipelineConfig config;
  config.camera = result.camera;
  config.video.undistort = false;
  config.save(cli.output);
  std::cout << "\nWrote calibration to " << cli.output.string() << '\n';
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string program =
      argc > 0 ? std::filesystem::path(argv[0]).filename().string()
               : "camera_calibration";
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
    rtslam::ChessboardSpec board;
    board.board_cols = cli.board_cols;
    board.board_rows = cli.board_rows;
    board.square_size = cli.square_size;
    board.validate();

    rtslam::CalibrationCollector::Options collector_opts;
    collector_opts.min_views = cli.min_views;
    rtslam::CalibrationCollector collector(board, collector_opts);
    rtslam::ChessboardDetector detector(board);

    rtslam::VideoSource source =
        cli.video_path ? rtslam::VideoSource(*cli.video_path)
                       : rtslam::VideoSource(*cli.camera_index);

    std::cout << "Calibration capture\n"
              << "  source       : " << source.path().string() << '\n'
              << "  resolution   : " << source.metadata().width << " x "
              << source.metadata().height << '\n'
              << "  board        : " << board.board_cols << "x"
              << board.board_rows << " inner corners\n"
              << "  square size  : " << board.square_size << " m\n"
              << "  min views    : " << collector.min_views() << '\n'
              << "  output       : " << cli.output.string() << "\n\n";

    const std::string window = "rtslam :: camera calibration";
    cv::namedWindow(window, cv::WINDOW_NORMAL);

    rtslam::Frame frame;
    bool quit = false;
    bool calibrated = false;
    std::string flash;

    while (!quit && source.read(frame)) {
      std::vector<cv::Point2f> corners;
      const bool found = detector.detect(frame.image, corners);
      bool just_accepted = false;

      if (found && cli.auto_accept) {
        just_accepted = collector.try_accept(
            corners, frame.image.size(), frame.index);
        flash = just_accepted ? "view accepted" : "too similar - skipped";
      }

      cv::Mat display = frame.image.clone();
      rtslam::draw_calibration_overlay(
          display, corners, board.pattern_size(), found, just_accepted,
          static_cast<int>(collector.size()), collector.min_views(), flash);

      if (cli.display_scale != 1.0) {
        cv::Mat scaled;
        cv::resize(display, scaled, cv::Size(), cli.display_scale,
                   cli.display_scale, cv::INTER_AREA);
        cv::imshow(window, scaled);
      } else {
        cv::imshow(window, display);
      }

      // Pause longer when a board is visible so the user can press SPACE.
      const int wait_ms = cli.auto_accept ? 1 : (found ? 0 : 1);
      const int key = cv::waitKey(wait_ms) & 0xFF;

      if (key == 27 || key == 'q' || key == 'Q') {
        quit = true;
      } else if (key == 's' || key == 'S') {
        flash = "skipped";
      } else if (key == ' ' && found && !cli.auto_accept) {
        just_accepted = collector.try_accept(corners, frame.image.size(),
                                             frame.index);
        flash = just_accepted ? "view accepted"
                              : "rejected - too similar to last view";
      } else if (key == 'c' || key == 'C') {
        if (!collector.has_enough_views()) {
          flash = "need " +
                  std::to_string(collector.min_views() -
                                 static_cast<int>(collector.size())) +
                  " more views";
        } else {
          calibrated = run_calibration_and_save(collector, cli);
          quit = true;
        }
      }

      if (cli.auto_accept && collector.has_enough_views()) {
        calibrated = run_calibration_and_save(collector, cli);
        quit = true;
      }
    }

    cv::destroyWindow(window);
    cv::waitKey(1);

    if (calibrated) {
      return EXIT_SUCCESS;
    }

    if (collector.has_enough_views()) {
      // End of stream with enough views: calibrate automatically.
      calibrated = run_calibration_and_save(collector, cli);
      return calibrated ? EXIT_SUCCESS : EXIT_FAILURE;
    }

    std::cerr << "Calibration aborted with only " << collector.size()
              << " accepted views (need " << collector.min_views() << ").\n";
    return EXIT_FAILURE;
  } catch (const rtslam::CalibrationError& e) {
    std::cerr << "Calibration error: " << e.what() << '\n';
    return EXIT_FAILURE;
  } catch (const rtslam::ConfigError& e) {
    std::cerr << "Configuration error: " << e.what() << '\n';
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
