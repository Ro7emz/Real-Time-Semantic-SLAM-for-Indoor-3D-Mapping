# Real-Time Semantic SLAM for Indoor 3D Mapping

A system that takes a video recorded while walking through a house and produces a
3D map of the interior annotated with the objects it contains. It estimates the
camera trajectory, builds the map, closes loops, detects and tracks indoor
objects, and places those objects into the map.

C++ handles the classical computer vision and SLAM core, where per-frame latency
matters. Python handles deep learning, experimentation and evaluation.

**Status: stage 9 of 10.** Geometric SLAM through pose-graph optimisation is
implemented, plus optional 2D semantic segmentation (OpenCV DNN / ONNX).
Semantic 3D fusion is not implemented yet — see [docs/ROADMAP.md](docs/ROADMAP.md).

Stage 2 was verified with synthetic tests and with one real phone-camera
setup (chessboard capture, calibration YAML load, resolution-matched
undistortion over a full video). Calibration is device- and setting-specific:
repeat it for a different camera, lens, resolution, orientation, zoom, focus
mode, or capture crop/stabilization. Device calibration files such as
`config/camera_calib.yaml` are gitignored and must not be committed.

## Repository layout

```
cpp/                   C++ core and applications
  CMakeLists.txt
  include/rtslam/      public headers
  src/                 implementation, built into the rtslam_core library
  apps/                command line applications
python/                deep learning and experimentation (later stages)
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
| OpenCV | 4.x | Modules: `core`, `imgproc`, `highgui`, `videoio`, `calib3d`, `features2d`. |
| Python | 3.9 or newer | Only needed from the object-detection stage on. |

Stage 1 is verified on Windows with Visual Studio Community 2026 (MSVC 19.51,
Windows SDK 10.0.26100) and OpenCV 4.12.0 built by vcpkg.

### Installing OpenCV

**Windows via vcpkg** (the setup this project is verified against):

```powershell
git clone https://github.com/microsoft/vcpkg.git C:\vcpkg
C:\vcpkg\bootstrap-vcpkg.bat
C:\vcpkg\vcpkg.exe install "opencv4[core,calib3d,highgui,win32ui,ffmpeg,jpeg,png,fs,thread,intrinsics,dnn]:x64-windows"
```

The feature list is deliberate. `ffmpeg` is **not** a default feature and is what
enables MP4 and MOV decoding in `videoio`; `highgui` with `win32ui` is required
for `--display`, since `imshow` throws at runtime without a GUI backend;
`calib3d` is needed from stage 2 on; `dnn` is required for Stage 9 ONNX
segmentation. Expect a longer first build when enabling `dnn` (protobuf).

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
| `--undistort` | Undistort with calibration from `--config` (off by default). |
| `--features` | Enable ORB detection and inter-frame matching (off by default). |
| `--vo` | Enable calibrated monocular VO (implies `--features`; requires `--config` and `--undistort`). |
| `--map` | Enable sparse 3D mapping (implies `--vo`). |
| `--map-output <path>` | PLY path for the sparse map (mapping only). |
| `--draw-map` | Overlay map point count (implies `--map`). |
| `--loop` | Enable loop-closure detection (implies `--vo`). Detects/verifies closures. |
| `--no-loop` | Force loop closure off (default). |
| `--loop-min-separation <n>` | Min keyframe gap for loop candidates. |
| `--loop-min-matches <n>` | Min descriptor matches for a candidate. |
| `--loop-min-inliers <n>` | Min geometric inliers to accept a loop. |
| `--pose-graph` | Enable pose-graph optimisation (implies `--loop`). Corrects keyframe poses; not full BA. |
| `--no-pose-graph` | Force pose-graph off (default). |
| `--pose-graph-max-iterations <n>` | Gauss-Newton iteration limit. |
| `--pose-graph-convergence <eps>` | Relative error convergence threshold. |
| `--semantic` | Enable 2D ONNX semantic segmentation via OpenCV DNN (independent of VO). |
| `--no-semantic` | Force semantic off (default). |
| `--semantic-model <path>` | Local ONNX model path (weights not in Git). |
| `--semantic-labels <path>` | Label list (one name per line). |
| `--draw-semantic` | Overlay class colours (implies `--semantic`). |
| `--semantic-interval <n>` | Run inference every n frames. |
| `--semantic-fusion` | Fuse 2D labels into MapPoints (implies `--semantic` and `--map`). |
| `--no-semantic-fusion` | Disable MapPoint fusion (default). |
| `--trajectory-output <path>` | CSV path for the diagnostic trajectory (VO only). |
| `--draw-trajectory` | Overlay top-down unit-step X–Z path (implies `--vo`). |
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

## Camera calibration (stage 2)

Calibration recovers the pinhole intrinsics `(fx, fy, cx, cy)` and distortion
coefficients of the recording device from a printed chessboard. Those values are
required by every geometric stage that follows and by `--undistort`.

### Squares vs inner corners

OpenCV counts **inner corners**, not black/white squares. A board printed with
10×7 squares has a **9×6** inner-corner pattern — that is what you pass as
`--board 9x6`. Using the square count instead of the corner count is the most
common reason detection fails.

### Recording useful calibration views

1. Print a chessboard (or display a sharp full-screen pattern) and measure one
   square side in metres for `--square-size`.
2. Use the **same camera, resolution, focus mode and zoom** you will use for the
   room video. Autofocus and digital zoom change the intrinsics.
3. Capture 15–30 views that vary pose: tilt, yaw, distance, and cover the image
   edges. Avoid a stack of nearly identical frames — the tool rejects views that
   are too similar to the last accepted one.
4. Keep the whole board visible, sharp and unblurred. Soft focus and motion blur
   destroy corner localisation.

### Calibrate

From a video:

```powershell
.\build\bin\camera_calibration.exe --video data\raw\calib_chessboard.mp4 `
    --board 7x7 --square-size 0.035 --min-views 12 `
    --output config\camera_calib.yaml --name phone_main
```

Use your board's inner-corner counts and measured square size. An 8×8-square
board is `--board 7x7`.

From a webcam:

```powershell
.\build\bin\camera_calibration.exe --camera 0 --board 7x7 --square-size 0.035 `
    --output config\camera_calib.yaml
```

Keys: **SPACE** accept, **S** skip, **C** calibrate when enough views are
accepted, **Q** / Esc quit. Use `--auto-accept` for scripted runs over a
pre-recorded calibration clip.

The tool prints the camera matrix, distortion, OpenCV RMS, mean reprojection
error and per-view errors, then writes a YAML file compatible with the existing
`camera` section.

### Undistort room video

`--undistort` is **off by default**. Enable it only with a calibrated config:

```powershell
.\build\bin\video_pipeline.exe data\raw\apartment_walk.mp4 `
    --config config\camera_calib.yaml --undistort --display
```

If calibration is missing, or the stream resolution does not match the
calibrated width/height, the program exits with a clear error instead of
applying the wrong maps.

Stage 2 was verified on one real phone-camera setup (matched resolution
undistortion over a full capture). Recalibrate whenever the camera, lens,
resolution, orientation, zoom, focus behaviour, or capture crop changes. Keep
device YAML files local and gitignored.

## Feature matching (stage 3)

Stage 3 detects **ORB** keypoints and binary descriptors on each frame, then
matches consecutive frames. Features are **disabled by default**, so the
original Stage 1 command is unchanged.

### Concepts

- **ORB keypoints** are oriented FAST corners with a multi-scale pyramid.
  **ORB descriptors** are 256-bit binary strings (BRIEF-like). Comparing them
  with **Hamming distance** (bit mismatches) is fast and natural for binary
  codes.
- **KNN (k=2)** finds the two nearest neighbours of each current descriptor in
  the previous frame. The **Lowe ratio test** keeps a match only when the best
  distance is clearly better than the second best (`d1 < ratio * d2`), which
  removes ambiguous matches.
- **Mutual consistency** requires that A→B and B→A agree, and that each keypoint
  is used at most once.
- **Fundamental-matrix RANSAC** rejects correspondences that disagree with a
  two-view projective model. It does **not** recover camera pose, scale, or a
  trajectory — that is Stage 4 visual odometry, which will need calibration for
  metric geometry. Stage 3 can run with or without calibration.
- Matching alone is **not** visual odometry: it does not estimate motion or
  build a map.

### Run

Without undistortion (no calibration required):

```powershell
.\build\bin\video_pipeline.exe data\raw\synthetic_walk.mp4 `
    --features --draw-matches --display --max-frames 200
```

After a local calibration (same camera / resolution / orientation as the room
video):

```powershell
.\build\bin\video_pipeline.exe data\raw\calib_chessboard.mp4 `
    --config config\camera_calib.yaml --undistort `
    --features --draw-keypoints --draw-matches --display
```

Useful flags: `--features` / `--no-features`, `--draw-keypoints`,
`--draw-matches`, `--max-features`, `--ratio`, `--mutual` / `--no-mutual`,
`--ransac` / `--no-ransac`. Tunables also live under the `features:` section of
`config/default.yaml`.

On-screen: cyan keypoints, green F-RANSAC inlier match lines, red rejected
matches, plus a compact stats banner. The console prints periodic feature stats
and a run summary when the stage finishes.

### Tests

```powershell
.\scripts\build_cpp.ps1
ctest --test-dir build --output-on-failure
# or:
.\build\bin\stage2_tests.exe
.\build\bin\stage3_tests.exe
```

Stage 3 tests use only synthetic images and an explicit synthetic camera model.
They never read `config/camera_calib.yaml`.

## Visual odometry (stage 4)

Stage 4 estimates relative camera rotation and **translation direction** from
calibrated Stage 3 correspondences, then accumulates a **unit-step /
direction-only diagnostic trajectory**. It is **not** full SLAM: there are no
persistent landmarks, no triangulation-based scale, no loop closure, and no
bundle adjustment.

### Concepts

- The **essential matrix** `E` relates normalised image points between two
  calibrated views: `x2^T E x1 = 0`, with `E = [t]_x R`.
- `cv::findEssentialMat` estimates `E` with RANSAC; `cv::recoverPose` decomposes
  it and picks the `(R, t)` hypothesis that maximises points with positive depth
  (**cheirality**). OpenCV returns `X_curr = R * X_prev + t`
  (`T_curr_prev`). Camera-to-world accumulation uses
  `T_world_curr = T_world_prev * inverse(T_curr_prev)`.
- `t` is a **direction**, not a metric step. Without multi-frame triangulation,
  Stage 4 normalises each accepted translation to length 1 before accumulation.
  Exported `x,y,z` are therefore arbitrary diagnostic units — **not metres** and
  **not** a geometrically scale-consistent path.
- **Parallax** (median viewing-ray angle after undoing relative rotation) must
  be large enough; near **pure rotation** or **stationary** frames are rejected.
- **Planar / homography-dominated** scenes (for example a chessboard filling the
  view) are rejected via an H-vs-E inlier comparison so they are not treated as
  reliable general translation.
- Tracking states: `Initializing` → `Tracking` → `Lost` (soft reinitialization
  after enough accepted poses). Lightweight **keyframes** mark significant
  motion for later stages; they do not build a map yet.

### Requirements

`--vo` requires `--config` with a calibrated camera and `--undistort`. It
implies `--features`. Without those, the program exits with a clear error.
VO is **off by default**, so Stages 1–3 commands stay unchanged. No trajectory
file is written unless VO is enabled.

### Run

```powershell
.\build\bin\video_pipeline.exe data\raw\synthetic_walk.mp4 `
    --config config\camera_calib.yaml --undistort `
    --vo --draw-trajectory --display --max-frames 300 `
    --trajectory-output outputs\trajectories\vo_diag.csv
```

The CSV header states that positions are unit-step diagnostic coordinates.
Trajectory files under `outputs/trajectories/` are gitignored.

A planar chessboard calibration clip is useful only as a **degeneracy /
robustness** check, not as proof of indoor VO. Real-world VO verification needs
a separate textured indoor movement video recorded at the calibrated settings.

### Tests

```powershell
.\scripts\build_cpp.ps1
ctest --test-dir build --output-on-failure
# or:
.\build\bin\stage4_tests.exe
```

Stage 4 tests use synthetic cameras and projected 3D points only.

## Sparse 3D mapping (stages 5–6)

Stage 5 triangulates Stage 3 correspondences using Stage 4 camera-to-world
poses into a **persistent sparse map**. Stage 6 adds **landmark tracking**:
when a matched feature is already associated with a `MapPoint`, that landmark
is reused and a new observation is recorded instead of triangulating a
duplicate.

Map coordinates inherit Stage 4's **unit-step / direction-only diagnostic
scale** — they are **not metres**. Bundle adjustment and pose-graph
correction are still later stages.

### Concepts

- A `MapPoint` stores an ID, 3D position, observation list/count, and validity.
- Stage 3 correspondence keypoint indices propagate associations:
  `prev_feature → MapPoint → curr_feature`.
- New landmarks are triangulated only when no valid prior association exists.
- Basic checks on new points: finite coordinates, positive depth, minimum
  parallax, maximum reprojection error. Tracked observations may also be
  rejected on large reprojection error or duplicates.

### Run

```powershell
.\build\bin\video_pipeline.exe data\raw\synthetic_walk.mp4 `
    --config config\camera_calib.yaml --undistort `
    --vo --map --display --max-frames 300 `
    --map-output outputs\maps\sparse_map.ply
```

Exports ASCII PLY (and optional CSV) under `outputs/maps/` (gitignored).
Console summary reports landmarks created vs reused and observations added.

### Tests

```powershell
.\scripts\build_cpp.ps1
ctest --test-dir build --output-on-failure
.\build\bin\stage5_tests.exe
.\build\bin\stage6_tests.exe
```

## Loop closure detection (stage 7)

Stage 7 detects when the camera revisits a previously stored keyframe and
produces a **geometrically verified** `LoopConstraint`. It does **not** yet
optimise a pose graph or correct the trajectory — that is the next stage.

### Concepts

- On each VO keyframe, Stage 3 ORB features are reused (no second extraction).
- A lightweight `LoopKeyframe` database stores pose + descriptors.
- Candidates are older keyframes past a configurable minimum separation
  (recent neighbours are skipped).
- Descriptor matching uses Hamming KNN with Lowe ratio and mutual/unique
  filters (same style as Stage 3).
- Acceptance requires geometric verification: essential-matrix RANSAC +
  `recoverPose` when calibrated, otherwise fundamental-matrix RANSAC.
- Duplicate constraints between the same keyframe pair are suppressed.
- No Bag-of-Words dependency in this first working version.

### Run

```powershell
.\build\bin\video_pipeline.exe data\raw\synthetic_walk.mp4 `
    --config config\camera_calib.yaml --undistort `
    --vo --loop --display --max-frames 300 `
    --loop-min-separation 8 --loop-min-matches 20 --loop-min-inliers 15
```

`--loop` implies `--vo` (and therefore features). Loop detection is **off by
default**. Console summaries report keyframes stored, candidates, accepted /
rejected loops. Deterministic recognition is covered by `stage7_tests` with
synthetic revisit images (independent of `synthetic_walk` limitations).

### Tests

```powershell
.\scripts\build_cpp.ps1
ctest --test-dir build --output-on-failure
.\build\bin\stage7_tests.exe
```

## Pose-graph optimisation (stage 8)

Stage 8 builds a keyframe **pose graph** from Stage 7 data and runs a
lightweight SE(3) Gauss-Newton solve to correct drift when loop edges exist.
It does **not** perform full bundle adjustment.

### Concepts

- Nodes are loop-detection keyframes (camera-to-world), with the first fixed.
- Odometry edges come from consecutive keyframe VO relatives.
- Loop edges reuse Stage 7 essential `R,t` (translation scaled to the VO
  relative magnitude so monocular unit-step scale stays consistent).
- After optimisation: keyframe poses updated, raw/corrected trajectory CSVs
  under `outputs/trajectories/`, optional sparse-map point transform.

### Run

```powershell
.\build\bin\video_pipeline.exe data\raw\synthetic_walk.mp4 `
    --config config\camera_calib.yaml --undistort `
    --vo --loop --pose-graph --display --max-frames 300
```

`--pose-graph` implies `--loop` (and therefore `--vo`). Off by default.
Deterministic drift/closure behaviour is covered by `stage8_tests` (independent
of `synthetic_walk`).

### Tests

```powershell
.\scripts\build_cpp.ps1
ctest --test-dir build --output-on-failure
.\build\bin\stage8_tests.exe
```

## Semantic segmentation (stage 9) and MapPoint fusion (stage 10)

Stage 9 runs **2D semantic segmentation** with OpenCV DNN on a local ONNX
model and publishes a `SemanticMask` on each frame.

Stage 10 optionally **fuses** those labels into persistent MapPoints
(`--semantic-fusion`): project each valid landmark into the current camera,
sample the mask, and accumulate class votes / confidence. Mapping and tracking
do not depend on fusion success.

### Backend and labels

- **Backend:** OpenCV `dnn` + ONNX (CPU). Requires OpenCV built with `dnn`.
- **Labels:** ADE20K 150-class names in `models/semantic/ade20k_labels.txt`
  (wall, floor, chair, table, sofa, door, windowpane, cabinet, …).
- **Weights:** not shipped. Place an ADE20K ONNX model under
  `models/semantic/` — see that folder’s README.

### Run (segmentation only)

```powershell
.\build\bin\video_pipeline.exe data\raw\synthetic_walk.mp4 `
    --semantic --semantic-model models\semantic\segformer_b0_ade20k.onnx `
    --semantic-labels models\semantic\ade20k_labels.txt `
    --draw-semantic --display --semantic-interval 2 --max-frames 100
```

No VO/map/loop required. If the model path is missing, the app exits with a
clear error.

### Run (2D semantic + MapPoint fusion)

```powershell
.\build\bin\video_pipeline.exe data\raw\synthetic_walk.mp4 `
    --config config\camera_calib.yaml --undistort --vo --map `
    --semantic --semantic-model models\semantic\segformer_b0_ade20k.onnx `
    --semantic-labels models\semantic\ade20k_labels.txt `
    --semantic-fusion --max-frames 60
```

### Tests

```powershell
.\build\bin\stage9_tests.exe
.\build\bin\stage10_tests.exe
```

Stage 9/10 unit tests cover helpers and fusion voting — they do **not**
download neural weights.

## Configuration

`config/default.yaml` is a documented sample. Its `camera` intrinsics stay at
zero — do not invent fake values there. Run `camera_calibration` and point
`--config` at the generated file (for example `config/camera_calib.yaml`, which
is a local artifact). Enable flags for features/VO/mapping/loop/pose_graph/
semantic stay at `0` by default. Command line flags override file values.

## Python environment

Not needed for stages 1–9 geometric/semantic C++ paths. When later Python
experimentation starts:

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
4. **Visual Odometry** — calibrated relative pose, unit-step diagnostic path.
5. **Sparse 3D mapping** — triangulated map points, PLY/CSV export.
6. **Landmark tracking** — multi-frame observations on the same MapPoint.
7. **Loop closure detection** — keyframe DB, candidate retrieval, geometric verify.
8. **Pose-graph optimisation** — apply loop constraints; correct keyframe poses.
9. **Semantic segmentation** — 2D ONNX/OpenCV DNN masks (ADE20K-style).
10. **Semantic 3D mapping** — fuse labels into the sparse map (votes).

[docs/ROADMAP.md](docs/ROADMAP.md) describes each stage in detail;
[docs/architecture.md](docs/architecture.md) covers the C++ design and how to add
a pipeline stage.
