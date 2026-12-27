#!/usr/bin/env bash
# Build scpr_demo + tests and compile shaders with glslang.
# Vulkan is loaded dynamically, so no vulkan import library is needed.
set -euo pipefail
cd "$(dirname "$0")"

# MSYS2 compilers need their own bin dir on PATH for runtime DLLs.
if [ -d /c/msys64/ucrt64/bin ]; then export PATH="/c/msys64/ucrt64/bin:$PATH"; fi

find_compiler() {
  if [ -n "${CXX:-}" ]; then
    command -v "$CXX" >/dev/null 2>&1 || [ -x "$CXX" ] || {
      echo "CXX is not executable: $CXX" >&2
      return 1
    }
    printf '%s\n' "$CXX"
  elif command -v g++ >/dev/null 2>&1; then
    command -v g++
  elif [ -x /c/msys64/ucrt64/bin/g++.exe ]; then
    printf '%s\n' /c/msys64/ucrt64/bin/g++.exe
  else
    echo "No C++ compiler found; set CXX to g++ or g++.exe" >&2
    return 1
  fi
}

CXX_BIN="$(find_compiler)"
FLAGS=(-std=c++17 -O2 -Wall -Wextra -Wpedantic -Iinclude)
LDLIBS=()
SUFFIX=.exe
case "$OSTYPE" in
  msys*|cygwin*|mingw*) FLAGS+=(-static) ;;
  linux*) LDLIBS+=(-ldl); SUFFIX= ;;
esac

# `build.sh test` is the lightweight CPU-unit-test path and does not need the
# Vulkan SDK. The default build also builds the demo and compiles shaders.
MODE="${1:-all}"
if [ "$MODE" != all ] && [ "$MODE" != test ]; then
  echo "Usage: $0 [all|test]" >&2
  exit 2
fi
if [ "$#" -gt 1 ]; then
  echo "Usage: $0 [all|test]" >&2
  exit 2
fi

PYTHON="${PYTHON:-python3}"
if ! command -v "$PYTHON" >/dev/null 2>&1; then
  echo "Python interpreter not found; set PYTHON" >&2
  exit 1
fi

TEST_BIN="test_scpr$SUFFIX"
if [ "$MODE" = test ]; then
  "$CXX_BIN" "${FLAGS[@]}" src/scpr.cpp src/raster.cpp tests/test_scpr.cpp -o "$TEST_BIN"
  "$PYTHON" tests/make_reference.py tests/reference_sq.csv
  ./"$TEST_BIN" tests/reference_sq.csv
  exit 0
fi

# Locate a Vulkan SDK without baking a user-specific path into the project.
VKSDK="${VULKAN_SDK:-}"
if [ -z "$VKSDK" ]; then
  for candidate in /c/Users/*/VulkanSDK/* /opt/vulkan-sdk/* /usr; do
    if [ -d "$candidate/Include" ] || [ -f /usr/include/vulkan/vulkan.h ]; then
      VKSDK="$candidate"
      break
    fi
  done
fi

GLSLANG="${GLSLANG:-}"
if [ -z "$GLSLANG" ]; then
  if [ -n "$VKSDK" ] && [ -x "$VKSDK/Bin/glslangValidator.exe" ]; then
    GLSLANG="$VKSDK/Bin/glslangValidator.exe"
  elif [ -n "$VKSDK" ] && [ -x "$VKSDK/Bin/glslangValidator" ]; then
    GLSLANG="$VKSDK/Bin/glslangValidator"
  elif command -v glslangValidator >/dev/null 2>&1; then
    GLSLANG="$(command -v glslangValidator)"
  elif command -v glslangValidator.exe >/dev/null 2>&1; then
    GLSLANG="$(command -v glslangValidator.exe)"
  else
    echo "glslangValidator not found; set VULKAN_SDK or GLSLANG" >&2
    exit 1
  fi
fi

VK_INCLUDE=()
if [ -n "${VULKAN_INCLUDE:-}" ]; then
  VK_INCLUDE+=("-I$VULKAN_INCLUDE")
elif [ -n "$VKSDK" ] && [ -d "$VKSDK/Include" ]; then
  VK_INCLUDE+=("-I$VKSDK/Include")
elif [ ! -f /usr/include/vulkan/vulkan.h ]; then
  echo "Vulkan headers not found; set VULKAN_SDK or VULKAN_INCLUDE" >&2
  exit 1
fi

"$GLSLANG" -V shaders/tri.vert -o shaders/tri_vert.spv
"$GLSLANG" -V shaders/tri.frag -o shaders/tri_frag.spv
"$GLSLANG" -V shaders/sq_inside.comp -o shaders/sq_inside.spv
"$GLSLANG" -V shaders/sq_surface.comp -o shaders/sq_surface.spv

DEMO_BIN="scpr_demo$SUFFIX"
"$CXX_BIN" "${FLAGS[@]}" "${VK_INCLUDE[@]}" \
  src/scpr.cpp src/raster.cpp src/vulkan_render.cpp src/main.cpp \
  -o "$DEMO_BIN" "${LDLIBS[@]}"

# Keep the unit-test binary in sync with the final demo build flags too.
"$PYTHON" tests/make_reference.py tests/reference_sq.csv
"$CXX_BIN" "${FLAGS[@]}" "${VK_INCLUDE[@]}" \
  src/scpr.cpp src/raster.cpp tests/test_scpr.cpp -o "$TEST_BIN" "${LDLIBS[@]}"
./"$TEST_BIN" tests/reference_sq.csv
"$PYTHON" tests/test_cli.py "./$DEMO_BIN"
