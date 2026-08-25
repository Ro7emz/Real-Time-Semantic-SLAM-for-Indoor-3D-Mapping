# Real-Time Semantic SLAM for Indoor 3D Mapping

Monocular indoor SLAM that turns a walking-through-a-room video into a
**sparse 3D map labelled by semantic class**, plus an optional
**annotated video** with colour overlays and readable class names on image
regions (wall, floor, bed, door, …).

The system estimates camera motion, builds and tracks a sparse landmark map,
detects loop closures, optimises a pose graph, runs **2D semantic
segmentation**, fuses class labels into MapPoints, and exports human-readable
visualisations. It performs **semantic class labelling** (ADE20K-style), not
object-instance detection or per-object tracking.

| | |
| --- | --- |
| **Core** | C++17 + OpenCV (classical SLAM + DNN inference) |
| **Semantics** | OpenCV DNN loading a local ONNX segmentation model (CPU) |
| **Status** | **Stages 1–11 implemented** — see [docs/ROADMAP.md](docs/ROADMAP.md) |

### What you get

1. **Annotated video** — original frames + deterministic class-colour overlay +
   region class names (`--draw-semantic-labels`, `--semantic-video-output`).
2. **Semantic sparse map** — ASCII PLY of MapPoints with RGB and fused class
   metadata (`--semantic-map-colors`, after `--semantic-fusion`).
3. **Geometric SLAM diagnostics** — unit-step VO trajectory and sparse xyz map
   (diagnostic scale, **not metres**).

### Architecture (short)

```
Video → [undistort] → ORB match → VO → sparse map / landmark track
      → loop detect → pose-graph opt
      → semantic (ONNX / OpenCV DNN) → MapPoint fusion
      → annotated video + coloured PLY → [display]
```

All of the above is **opt-in via CLI flags**; Stages 1–8 stay unchanged when
`--semantic` is omitted. Model weights, personal videos, calibration YAMLs, and
run outputs are **gitignored** — only code and sample config ship in Git.

Calibration is device- and setting-specific: repeat it for a different camera,
lens, resolution, orientation, zoom, focus mode, or capture crop/stabilization.
Files such as `config/camera_calib.yaml` are gitignored and must not be
committed.

## Repository layout

```
cpp/                   C++ core and applications
  CMakeLists.txt
  include/rtslam/      public headers
  src/                 implementation (rtslam_core library)
  apps/                command-line applications
  tests/               stage unit tests (no neural weights required)
python/                optional scaffolding only (not the production DNN path)
config/                default.yaml sample; personal *_calib.yaml gitignored
data/
  raw/                 input videos (gitignored contents)
  processed/           derived data (gitignored contents)
outputs/
  trajectories/        VO / pose-graph CSVs (gitignored)
  maps/                PLY / CSV maps (gitignored)
  videos/              annotated result videos (gitignored)
  logs/                run logs (gitignored)
models/semantic/       ADE20K label list + README; *.onnx gitignored
scripts/               build helpers
docs/                  roadmap and architecture
```

`data/` and `outputs/` keep their structure through `.gitkeep` files; their
contents are never committed.

## Requirements

| Dependency | Version | Notes |
| --- | --- | --- |
| CMake | 3.16 or newer | Ships with Visual Studio on Windows. |
| C++ compiler | C++17 | MSVC 2019+, GCC 9+ or Clang 10+. |
| OpenCV | 4.x | `core`, `imgproc`, `highgui`, `videoio`, `calib3d`, `features2d`, **`dnn`**. |
| Python | 3.9+ | **Optional.** Production semantic inference is C++ (OpenCV DNN). |

Verified on Windows with Visual Studio / MSVC and OpenCV 4.12.0 (vcpkg).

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
`calib3d` is needed from stage 2 on; `dnn` is required for ONNX semantic
segmentation. Expect a longer first build when enabling `dnn` (protobuf).

**Windows, prebuilt** — download from [opencv.org](https://opencv.org/releases/),
extract, and configure with `-DOpenCV_DIR=<opencv>/build`. The prebuilt `vc17`
libraries link against newer MSVC toolsets when linking uses the newest
toolset involved.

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
`-DOpenCV_DIR=/path/to/opencv/build`. A plain `cmake` call needs an active
developer environment (for example "x64 Native Tools Command Prompt" or
`vcvars64.bat`).

The executable lands in `build/bin/` (`build/bin/Release/` for multi-config
generators such as Visual Studio). With a dynamic vcpkg triplet, CMake copies the
dependent OpenCV and ffmpeg DLLs next to the executable automatically.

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

### Common options

| Option | Effect |
| --- | --- |
| `--display` / `--no-display` | Show frames (Esc or `q` to stop) / force display off. |
| `--config <path>` | Load OpenCV FileStorage YAML settings. |
| `--max-frames <n>` | Stop after `n` frames; `0` = whole video. |
| `--scale <factor>` | Display window scale. |
| `--undistort` | Undistort using calibration from `--config` (off by default). |
| `--features` | ORB detection + inter-frame matching (off by default). |
| `--vo` | Calibrated monocular VO (implies `--features`; needs `--config` + `--undistort`). |
| `--map` | Sparse 3D mapping (implies `--vo`). |
| `--map-output <path>` | PLY path for the sparse map. |
| `--draw-map` | Overlay map point count (implies `--map`). |
| `--loop` | Loop-closure detection (implies `--vo`). |
| `--pose-graph` | Pose-graph optimisation (implies `--loop`; not full BA). |
| `--semantic` | 2D ONNX semantic segmentation via OpenCV DNN (independent of VO). |
| `--semantic-model <path>` | Local ONNX model path (weights not in Git). |
| `--semantic-labels <path>` | Label list (one name per line). |
| `--draw-semantic` | Class-colour overlay (implies `--semantic`). |
| `--draw-semantic-labels` | Region class names on large segments (implies colour overlay). |
| `--semantic-video-output <path>` | Write annotated semantic video (OpenCV `VideoWriter`). |
| `--semantic-interval <n>` | Run inference every `n` frames (reuse last mask between). |
| `--semantic-fusion` | Fuse 2D labels into MapPoints (implies `--semantic` and `--map`). |
| `--semantic-map-colors` | Colour map PLY by fused semantic class (implies `--map`). |
| `--trajectory-output <path>` | CSV path for the diagnostic VO trajectory. |
| `--draw-trajectory` | Top-down unit-step X–Z overlay (implies `--vo`). |
| `--draw-keypoints` / `--draw-matches` | ORB visualisation (implies `--features`). |
| `-h`, `--help` | Show usage. |

Additional tuning flags (`--max-features`, `--ratio`, `--mutual`, `--ransac`,
`--min-matches`, essential/parallax/rotation thresholds, loop thresholds,
pose-graph iteration/convergence) are documented in `--help` and
`config/default.yaml`.

Example (decode + display only):

```powershell
.\build\bin\video_pipeline.exe data\raw\apartment_walk.mp4 `
    --config config\default.yaml --display --scale 0.5
```

Example Stage 11-style run (needs your own calibrated YAML, video, and ONNX):

```powershell
.\build\bin\video_pipeline.exe data\raw\apartment_walk.mp4 `
    --config config\camera_calib.yaml --undistort --vo --map `
    --semantic --semantic-model models\semantic\segformer_b0_ade20k.onnx `
    --semantic-labels models\semantic\ade20k_labels.txt `
    --semantic-fusion --semantic-map-colors `
    --draw-semantic-labels `
    --semantic-video-output outputs\videos\demo_semantic.mp4 `
    --map-output outputs\maps\demo_semantic.ply `
    --semantic-interval 5
```

Reported frame counts come from container metadata and are an estimate for some
codecs, which is why the number of frames actually decoded is reported
separately. Measure throughput without `--display`: GUI `imshow` / `waitKey`
add substantial per-frame cost under `avg stages`.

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

From a video (example board geometry — use your own measured values):

```powershell
.\build\bin\camera_calibration.exe --video data\raw\calib_chessboard.mp4 `
    --board 7x7 --square-size 0.035 --min-views 12 `
    --output config\camera_calib.yaml --name handheld_camera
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

The tool prints summary errors and writes a YAML file compatible with the
`camera` section. Keep that YAML local (gitignored via `config/*_calib.yaml`).

### Undistort room video

`--undistort` is **off by default**. Enable it only with a calibrated config:

```powershell
.\build\bin\video_pipeline.exe data\raw\apartment_walk.mp4 `
    --config config\camera_calib.yaml --undistort --display
```

If calibration is missing, or the stream resolution does not match the
calibrated width/height, the program exits with a clear error instead of
applying the wrong maps.

Recalibrate whenever the camera, lens, resolution, orientation, zoom, focus
behaviour, or capture crop changes.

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
  trajectory — that is Stage 4 visual odometry, which needs calibration for
  geometric VO. Stage 3 can run with or without calibration.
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
.\build\bin\video_pipeline.exe data\raw\apartment_walk.mp4 `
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
They never read personal calibration files.

## Visual odometry (stage 4)

Stage 4 estimates relative camera rotation and **translation direction** from
calibrated Stage 3 correspondences, then accumulates a **unit-step /
direction-only diagnostic trajectory**. It is **not** full SLAM by itself:
landmarks, loop closure, and pose-graph correction are later stages.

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
- **Planar / homography-dominated** scenes are rejected via an H-vs-E inlier
  comparison so they are not treated as reliable general translation.
- Tracking states: `Initializing` → `Tracking` → `Lost` (soft reinitialization
  after enough accepted poses). Lightweight **keyframes** mark significant
  motion for later stages.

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
scale** — they are **not metres**. Full bundle adjustment is **not**
implemented; pose-graph correction is Stage 8.

### Concepts

- A `MapPoint` stores an ID, 3D position, observation list/count, and validity
  (plus optional Stage 10 semantic fields after fusion).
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
produces a **geometrically verified** `LoopConstraint`. Pose-graph correction
is Stage 8.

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
- No Bag-of-Words dependency in this version.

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
synthetic revisit images.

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
Deterministic drift/closure behaviour is covered by `stage8_tests`.

### Tests

```powershell
.\scripts\build_cpp.ps1
ctest --test-dir build --output-on-failure
.\build\bin\stage8_tests.exe
```

## Semantic segmentation (stage 9) and MapPoint fusion (stage 10)

Stage 9 runs **2D semantic segmentation** in C++ with **OpenCV DNN** on a local
**ONNX** model and publishes a `SemanticMask` on each frame (class ids, optional
confidence, ADE20K names). This is the production deep-learning path — not a
Python runtime pipeline.

Stage 10 optionally **fuses** those labels into persistent MapPoints
(`--semantic-fusion`): project each valid landmark into the current camera,
sample the mask, and accumulate class votes / confidence
(`confidence = winning_votes / total_observations`). Mapping and tracking do
not depend on fusion success.

### Backend and labels

- **Backend:** OpenCV `dnn` + ONNX (CPU by default). Requires OpenCV built with
  `dnn`.
- **Labels:** ADE20K 150-class names in `models/semantic/ade20k_labels.txt`
  (wall, floor, chair, table, sofa, door, windowpane, cabinet, bed, …).
- **Weights:** not shipped. Place an ADE20K ONNX model under
  `models/semantic/` — see that folder’s README (SegFormer-B0 ADE20K is the
  documented example).

### Run (segmentation only)

```powershell
.\build\bin\video_pipeline.exe data\raw\apartment_walk.mp4 `
    --semantic --semantic-model models\semantic\segformer_b0_ade20k.onnx `
    --semantic-labels models\semantic\ade20k_labels.txt `
    --draw-semantic --display --semantic-interval 2 --max-frames 100
```

No VO/map/loop required. If the model path is missing, the app exits with a
clear error. Frames skipped by `--semantic-interval` reuse the last valid mask
so overlays do not disappear between inferences.

### Run (2D semantic + MapPoint fusion)

```powershell
.\build\bin\video_pipeline.exe data\raw\apartment_walk.mp4 `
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

## Semantic visualisation and export (stage 11)

Stage 11 is the final user-facing visualisation layer on top of Stages 9–10.

### Annotated video (primary)

- Semi-transparent **deterministic** class-colour overlay on the original frame
  (same ADE20K class → same colour every run).
- **Region labels:** connected components per class; tiny regions filtered
  (`label_min_region_pixels`, default 2500); one uppercase ADE20K name per
  large region; capped by `label_max_regions` (default 12).
- Live OpenCV display shows the annotated frame when `--display` is on.
- Optional OpenCV `VideoWriter` output via `--semantic-video-output`
  (for example `outputs/videos/demo_semantic.mp4`).
- `--draw-semantic-labels` implies colour overlay; plain `--draw-semantic`
  remains available (legend-style overlay without region names).

### Semantic-coloured PLY (secondary)

- With `--semantic-map-colors` (and fused MapPoints from Stage 10), export
  includes `x y z`, `uchar` RGB, `semantic_class_id`, `semantic_confidence`,
  and `semantic_observation_count`.
- Unlabelled points use neutral gray. Legacy xyz-only PLY remains the default
  when colour export is off.
- Overlay and PLY share the same deterministic palette when possible.

### Tests

```powershell
.\build\bin\stage11_tests.exe
# or full suite:
ctest --test-dir build --output-on-failure
```

Stage 11 tests use synthetic masks / maps only (no ONNX, no GUI required).

## Configuration

`config/default.yaml` is a documented sample. Its `camera` intrinsics stay at
zero — do not invent fake values there. Run `camera_calibration` and point
`--config` at the generated file (for example `config/camera_calib.yaml`, which
is a local artifact and gitignored). Enable flags for features / VO / mapping /
loop / pose_graph / semantic stay at `0` by default. Command-line flags override
file values.

## Python environment

**Not required** for the production pipeline (Stages 1–11). Semantic inference
runs in C++ via OpenCV DNN. The `python/` tree is optional scaffolding for
future experimentation only:

```bash
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1
source .venv/bin/activate
pip install -r python/requirements.txt
```

## Roadmap

1. **Video pipeline** — reliable decoding, stream properties, timing baseline. *(done)*
2. **Camera calibration** — intrinsics, distortion, undistortion stage. *(done)*
3. **Feature extraction and matching** — ORB keypoints, robust matching. *(done)*
4. **Visual odometry** — calibrated relative pose, unit-step diagnostic path. *(done)*
5. **Sparse 3D mapping** — triangulated map points, PLY/CSV export. *(done)*
6. **Landmark tracking** — multi-frame observations on the same MapPoint. *(done)*
7. **Loop closure detection** — keyframe DB, candidate retrieval, geometric verify. *(done)*
8. **Pose-graph optimisation** — apply loop constraints; correct keyframe poses. *(done)*
9. **Semantic segmentation** — 2D ONNX / OpenCV DNN masks (ADE20K-style). *(done)*
10. **Semantic 3D MapPoint fusion** — project landmarks into masks; class votes. *(done)*
11. **Semantic visualisation + export** — annotated video + coloured semantic PLY. *(done)*

[docs/ROADMAP.md](docs/ROADMAP.md) describes each stage in detail;
[docs/architecture.md](docs/architecture.md) covers the C++ design and how to add
a pipeline stage.
