#!/usr/bin/env bash
# Configures and builds the C++ side on Linux and macOS.
#
#   ./scripts/build_cpp.sh
#   BUILD_TYPE=Debug ./scripts/build_cpp.sh
#   ./scripts/build_cpp.sh --clean
#
# Requires cmake, a C++17 compiler and an OpenCV installation.

set -euo pipefail

BUILD_TYPE="${BUILD_TYPE:-Release}"
BUILD_DIR="${BUILD_DIR:-build}"

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

for arg in "$@"; do
    case "$arg" in
        --clean)
            echo "Removing $BUILD_DIR"
            rm -rf "$BUILD_DIR"
            ;;
        *)
            echo "Unknown argument: $arg" >&2
            echo "Usage: $0 [--clean]" >&2
            exit 1
            ;;
    esac
done

configure_args=(-S . -B "$BUILD_DIR" "-DCMAKE_BUILD_TYPE=$BUILD_TYPE")

if [[ -n "${VCPKG_ROOT:-}" && -f "$VCPKG_ROOT/scripts/buildsystems/vcpkg.cmake" ]]; then
    echo "Using vcpkg toolchain $VCPKG_ROOT/scripts/buildsystems/vcpkg.cmake"
    configure_args+=("-DCMAKE_TOOLCHAIN_FILE=$VCPKG_ROOT/scripts/buildsystems/vcpkg.cmake")
elif [[ -n "${OpenCV_DIR:-}" ]]; then
    configure_args+=("-DOpenCV_DIR=$OpenCV_DIR")
fi

echo "Configuring ($BUILD_TYPE)"
cmake "${configure_args[@]}"

echo "Building"
cmake --build "$BUILD_DIR" --config "$BUILD_TYPE" --parallel "$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)"

echo "Done. Binaries are in $BUILD_DIR/bin"
