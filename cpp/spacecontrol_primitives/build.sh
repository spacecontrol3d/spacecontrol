#!/usr/bin/env bash
# Build scpr_demo + tests with MinGW g++ and compile shaders with glslang.
# Vulkan is loaded dynamically, so no vulkan-1.lib is needed.
set -euo pipefail
cd "$(dirname "$0")"

# MSYS2 compilers need their own bin dir on PATH for runtime DLLs.
if [ -d /c/msys64/ucrt64/bin ]; then export PATH="/c/msys64/ucrt64/bin:$PATH"; fi
CXX="${CXX:-/c/msys64/ucrt64/bin/g++.exe}"
VKSDK="${VULKAN_SDK:-/c/Users/bennm/VulkanSDK/1.3.283.0}"
GLSLANG="$VKSDK/Bin/glslangValidator.exe"
FLAGS="-std=c++17 -O2 -Wall -static -Iinclude -I$VKSDK/Include" # static: no MSYS2 DLLs needed at runtime

"$GLSLANG" -V shaders/tri.vert -o shaders/tri_vert.spv
"$GLSLANG" -V shaders/tri.frag -o shaders/tri_frag.spv
"$GLSLANG" -V shaders/sq_inside.comp -o shaders/sq_inside.spv
"$GLSLANG" -V shaders/sq_surface.comp -o shaders/sq_surface.spv

"$CXX" $FLAGS src/scpr.cpp src/raster.cpp src/vulkan_render.cpp src/main.cpp -o scpr_demo.exe
"$CXX" $FLAGS src/scpr.cpp src/raster.cpp tests/test_scpr.cpp -o test_scpr.exe

python3 tests/make_reference.py tests/reference_sq.csv
./test_scpr.exe tests/reference_sq.csv
