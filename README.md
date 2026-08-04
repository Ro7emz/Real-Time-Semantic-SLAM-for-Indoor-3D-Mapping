# Real-Time Semantic SLAM for Indoor 3D Mapping

A system that takes a video recorded while walking through a house and produces a
3D map of the interior annotated with the objects it contains. It estimates the
camera trajectory, builds the map, closes loops, detects and tracks indoor
objects, and places those objects into the map.

C++ handles the classical computer vision and SLAM core, where per-frame latency
matters. Python handles deep learning, experimentation and evaluation.

**Status: stage 1 of 9.** The video pipeline is implemented. SLAM, visual
odometry and object detection are not implemented yet — see
[docs/ROADMAP.md](docs/ROADMAP.md).

## Repository layout

```
cpp/                   C++ core and applications
  CMakeLists.txt
  include/rtslam/      public headers
  src/                 implementation, built into the rtslam_core library
  apps/                command line applications
python/                deep learning and experimentation (stages 7-8)
  requirements.txt
  src/
  notebooks/
config/                configuration files, default.yaml is a documented sample
data/
  raw/                 input videos (git-ignored)
  processed/           derived data such as undistorted frames (git-ignored)
outputs/
  trajectories/        estimated camera paths
  maps/                point clouds and semantic maps
  videos/              rendered result videos
  logs/                run logs
scripts/               build and run helpers
docs/                  roadmap and architecture notes
```

`data/` and `outputs/` keep their structure through `.gitkeep` files; their
contents are never committed.

## Requirements

| Dependency | Version | Notes |
| --- | --- | --- |
| CMake | 3.16 or newer | Ships with Visual Studio on Windows. |
| C++ compiler | C++17 | MSVC 2019+, GCC 9+ or Clang 10+. |
| OpenCV | 4.x | Modules used: `core`, `imgproc`, `highgui`, `videoio`. |
| Python | 3.9 or newer | Only needed from stage 7 on. |

Stage 1 is verified on Windows with Visual Studio Community 2026 (MSVC 19.51,
Windows SDK 10.0.26100) and OpenCV 4.12.0 built by vcpkg.

### Installing OpenCV

**Windows via vcpkg** (the setup this project is verified against):

```powershell
git clone https://github.com/microsoft/vcpkg.git C:\vcpkg
C:\vcpkg\bootstrap-vcpkg.bat
C:\vcpkg\vcpkg.exe install "opencv4[core,calib3d,highgui,win32ui,ffmpeg,jpeg,png,fs,thread,intrinsics]:x64-windows"
```

The feature list is deliberate. `ffmpeg` is **not** a default feature and is what
enables MP4 and MOV decoding in `videoio`; `highgui` with `win32ui` is required
for `--display`, since `imshow` throws at runtime without a GUI backend;
`calib3d` is needed from stage 2 on. The default `dnn` feature is skipped
because it pulls in protobuf for a much longer build and object detection runs
on the Python side. Expect roughly 25 minutes, mostly spent compiling ffmpeg.

**Windows, prebuilt** — download from [opencv.org](https://opencv.org/releases/),
extract to `C:\opencv`, and configure with `-DOpenCV_DIR=C:\opencv\build`. The
prebuilt `vc17` libraries link correctly against the VS 2026 toolset, since MSVC
keeps binary compatibility across v140 through v145 as long as linking uses the
newest toolset involved.

**Ubuntu/Debian** — `sudo apt install libopencv-dev cmake build-essential`.
**macOS** — `brew install opencv cmake`.

The `videoio` module needs codec support (FFmpeg on Linux and macOS, the ffmpeg
DLLs on Windows) to open MP4 and MOV files.

## Build

On Windows, use the helper script. It works from an ordinary PowerShell prompt:
`cl`, `cmake` and `ninja` ship inside Visual Studio and are not on the normal
PATH, so the script locates the installation with `vswhere`, loads the developer
environment itself, and then picks up the vcpkg toolchain from `VCPKG_ROOT` or
`C:\vcpkg`.

```powershell
.\scripts\build_cpp.ps1
.\scripts\build_cpp.ps1 -BuildType Debug -Clean
.\scripts\build_cpp.ps1 -VcpkgRoot D:\vcpkg
```

```bash
./scripts/build_cpp.sh                       # Linux and macOS
BUILD_TYPE=Debug ./scripts/build_cpp.sh --clean
```

To configure by hand, from the repository root:

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release `
      -DCMAKE_TOOLCHAIN_FILE=C:\vcpkg\scripts\buildsystems\vcpkg.cmake
cmake --build build --parallel
```

Without vcpkg, replace the toolchain argument with
`-DOpenCV_DIR=/path/to/opencv/build`. Note that a plain `cmake` call needs an
active developer environment — either run it from the "x64 Native Tools Command
Prompt for VS 2026" or invoke `VC\Auxiliary\Build\vcvars64.bat` first.

The executable lands in `build/bin/` (`build/bin/Release/` for multi-config
generators such as Visual Studio). With a dynamic vcpkg triplet, CMake copies the
dependent OpenCV and ffmpeg DLLs next to the executable automatically, so it runs
without any PATH changes.

Useful CMake options: `-DRTSLAM_BUILD_APPS=OFF` to build only the library, and
`-DRTSLAM_WARNINGS_AS_ERRORS=ON` for stricter builds.

## Run

Place a video in `data/raw/` and pass its path:

```powershell
.\build\bin\video_pipeline.exe data\raw\apartment_walk.mp4
```

```bash
./build/bin/video_pipeline data/raw/apartment_walk.mp4
```

Options:

| Option | Effect |
| --- | --- |
| `--display` | Show the frames in a window; Esc or `q` stops the run. |
| `--no-display` | Force display off, overriding the config file. |
| `--config <path>` | Load settings from an OpenCV FileStorage YAML file. |
| `--max-frames <n>` | Stop after `n` frames; `0` processes the whole video. |
| `--scale <factor>` | Scale factor for the display window. |
| `-h`, `--help` | Show usage. |

Example with display and a configuration file:

```powershell
.\build\bin\video_pipeline.exe data\raw\apartment_walk.mp4 `
    --config config\default.yaml --display --scale 0.5
```

Actual output from a 1280x720 clip:

```
Video
  path              : data\raw\synthetic_walk.mp4
  resolution        : 1280 x 720
  fps (container)   : 30.00
  frames (reported) : 300
  duration          : 0m 10s
  codec             : FMP4

Processing
  frames decoded    : 300
  avg decode        : 0.617 ms
  avg stages        : 0.000 ms
  avg per frame     : 0.617 ms
  total time        : 0.18 s
  achieved fps      : 1621.86
  real-time factor  : 54.06 x
```

Reported frame counts come from container metadata and are an estimate for some
codecs, which is why the number of frames actually decoded is reported
separately. Measure throughput without `--display`: the same clip drops from
about 1600 fps to about 70 fps in display mode, because `imshow` and `waitKey`
cost roughly 13 ms per frame. That cost shows up under `avg stages`, separate
from decoding.

The program exits with a non-zero status and a single explanatory line when the
path is missing, points at a directory, or holds a video OpenCV cannot decode.

## Configuration

`config/default.yaml` is a documented sample. It has a `camera` section, whose
intrinsics stay at zero until the calibration stage fills them in, and a `video`
section controlling the pipeline. Command line flags override file values, and
the file is optional. Copy it to `config/local.yaml` for machine-specific
settings; that name is git-ignored.

## Python environment

Not needed for stage 1. When the deep learning stages start:

```bash
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1
source .venv/bin/activate
pip install -r python/requirements.txt
```

## Roadmap

1. **Video pipeline** — reliable decoding, stream properties, timing baseline.
2. **Camera calibration** — intrinsics, distortion, undistortion stage.
3. **Feature extraction and matching** — ORB keypoints, robust matching.
4. **Visual Odometry** — frame-to-frame pose, keyframes, trajectory output.
5. **Sparse 3D mapping** — triangulated map points, local bundle adjustment.
6. **SLAM and loop closure** — place recognition, pose graph optimisation.
7. **Python object detection and tracking** — indoor objects with stable IDs.
8. **Semantic 3D mapping** — objects fused into the map with class labels.
9. **Performance optimization** — profiling, parallelism, real-time targets.

[docs/ROADMAP.md](docs/ROADMAP.md) describes each stage in detail;
[docs/architecture.md](docs/architecture.md) covers the C++ design and how to add
a pipeline stage.
