cmake_minimum_required(VERSION 3.16)
project(trellis_cpp CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Vulkan headers are only needed at compile time; the library is loaded
# dynamically at runtime (no link-time vulkan-1.lib).
find_path(VULKAN_INCLUDE_DIR vulkan/vulkan.h
  HINTS $ENV{VULKAN_SDK}/Include
        /c/Users/bennm/VulkanSDK/1.3.283.0/Include
        /usr/include)
if(VULKAN_INCLUDE_DIR)
  message(STATUS "Vulkan headers: ${VULKAN_INCLUDE_DIR}")
else()
  message(WARNING "Vulkan headers not found; Vulkan backend will be disabled")
endif()

add_library(trellis_core
  src/io/json.cpp
  src/io/sha256.cpp
  src/io/safetensors.cpp
  src/io/weights.cpp
  src/io/hf_cache.cpp
  src/io/image_ppm.cpp
  src/io/png.cpp
  src/io/glb.cpp
  src/backend/cpu/cpu_ops.cpp
  src/backend/cpu/blas.cpp
  src/backend/vulkan/vulkan_backend.cpp
  src/models/transformer.cpp
  src/models/clip/tokenizer.cpp
  src/models/clip/clip_text.cpp
  src/models/dinov2/dinov2.cpp
  src/models/dit/dit.cpp
  src/models/dit/trellis_flow.cpp
  src/models/dit/slat_flow.cpp
  src/models/sparse/sparse_ops.cpp
  src/models/vae/conv3d_vae.cpp
  src/models/vae/trellis_decoders.cpp
  src/models/vae/slat_mesh.cpp
  src/models/vae/flexicubes.cpp
  src/pipeline/config.cpp
  src/pipeline/samplers/euler_sampler.cpp
  src/pipeline/pipeline.cpp
  src/pipeline/real_pipeline.cpp
  src/gui/http_server.cpp
  src/mesh/marching.cpp
  # Reuse the already-verified scpr spatial-control primitives.
  ${CMAKE_CURRENT_SOURCE_DIR}/../spacecontrol_primitives/src/scpr.cpp
)
target_include_directories(trellis_core PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/../spacecontrol_primitives/include
)
if(VULKAN_INCLUDE_DIR)
  target_include_directories(trellis_core PUBLIC ${VULKAN_INCLUDE_DIR})
endif()
if(WIN32)
  target_link_libraries(trellis_core PUBLIC ws2_32)
else()
  target_link_libraries(trellis_core PUBLIC dl)
endif()

add_executable(trellis-cli src/main_cli.cpp)
target_link_libraries(trellis-cli PRIVATE trellis_core)

add_executable(trellis-gui src/main_gui.cpp)
target_link_libraries(trellis-gui PRIVATE trellis_core)

enable_testing()
add_executable(test_trellis tests/test_trellis.cpp)
target_link_libraries(test_trellis PRIVATE trellis_core)
add_test(NAME trellis_tests COMMAND test_trellis
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})

# Compile the Vulkan matmul shader when glslangValidator is available.
find_program(GLSLANG glslangValidator HINTS $ENV{VULKAN_SDK}/Bin)
if(GLSLANG)
  add_custom_command(
    OUTPUT ${CMAKE_CURRENT_SOURCE_DIR}/shaders/matmul.spv
    COMMAND ${GLSLANG} -V ${CMAKE_CURRENT_SOURCE_DIR}/shaders/matmul.comp
            -o ${CMAKE_CURRENT_SOURCE_DIR}/shaders/matmul.spv
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/shaders/matmul.comp
    COMMENT "Compiling matmul.comp")
  add_custom_target(matmul_spv ALL DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/shaders/matmul.spv)
endif()
