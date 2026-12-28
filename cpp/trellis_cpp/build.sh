#!/usr/bin/env bash
# Build trellis-cli / trellis-gui / tests with MinGW g++ (mirrors the scpr
# build.sh pattern). Vulkan is loaded dynamically, so no vulkan-1.lib needed.
# Usage: ./build.sh [test]   (test = also run the test suite)
set -euo pipefail
cd "$(dirname "$0")"

if [ -d /c/msys64/ucrt64/bin ]; then export PATH="/c/msys64/ucrt64/bin:$PATH"; fi
CXX="${CXX:-/c/msys64/ucrt64/bin/g++.exe}"
VKSDK="${VULKAN_SDK:-/c/Users/bennm/VulkanSDK/1.3.283.0}"
GLSLANG="$VKSDK/Bin/glslangValidator.exe"

FLAGS="-std=c++17 -O2 -Wall -Wextra -static -Iinclude -I../spacecontrol_primitives/include -I$VKSDK/Include"
CORE="src/io/json.cpp src/io/sha256.cpp src/io/safetensors.cpp src/io/weights.cpp \
src/io/hf_cache.cpp src/io/image_ppm.cpp src/io/png.cpp src/io/glb.cpp \
src/backend/cpu/cpu_ops.cpp src/backend/cpu/blas.cpp src/backend/vulkan/vulkan_backend.cpp \
src/models/transformer.cpp src/models/clip/tokenizer.cpp src/models/clip/clip_text.cpp \
src/models/dinov2/dinov2.cpp src/models/dit/dit.cpp src/models/dit/trellis_flow.cpp src/models/dit/slat_flow.cpp src/models/sparse/sparse_ops.cpp src/models/vae/conv3d_vae.cpp src/models/vae/trellis_decoders.cpp src/models/vae/slat_mesh.cpp src/models/vae/flexicubes.cpp \
src/pipeline/config.cpp src/pipeline/samplers/euler_sampler.cpp src/pipeline/pipeline.cpp src/pipeline/real_pipeline.cpp \
src/gui/http_server.cpp src/mesh/marching.cpp ../spacecontrol_primitives/src/scpr.cpp"

if [ -x "$GLSLANG" ]; then
  "$GLSLANG" -V shaders/matmul.comp -o shaders/matmul.spv
fi

"$CXX" $FLAGS $CORE src/main_cli.cpp -o trellis-cli.exe -lws2_32
"$CXX" $FLAGS $CORE src/main_gui.cpp -o trellis-gui.exe -lws2_32
"$CXX" $FLAGS $CORE tests/test_trellis.cpp -o test_trellis.exe -lws2_32

if [ "${1:-}" = "test" ]; then
  ./test_trellis.exe
fi
