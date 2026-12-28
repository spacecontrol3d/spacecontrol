// scpr — SpaceControl primitives, portable C++ (CPU core + Vulkan renderer).
//
// Ported from SpaceControl (MIT, github.com/spacecontrol3d/spacecontrol):
//   gui/gui_text_image.py  -> superquadric mesh generation, merge + AABB
//                             normalization, spatial_control_mesh.ply
//   gui/utils.py           -> 64^3 voxelization of the control mesh
// The TRELLIS encoder / flow models / decoders are NOT ported (they need
// model weights and CUDA kernels); this library produces the conditioning
// inputs (mesh + voxel grid + normalization metadata) for them.
//
// License: MIT (see this directory's LICENSE and the repo-root LICENSE). Derived work; original
// SpaceControl authors retain their copyright.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace scpr {

struct Vec3 {
  float x = 0, y = 0, z = 0;
};
Vec3 operator+(const Vec3& a, const Vec3& b);
Vec3 operator-(const Vec3& a, const Vec3& b);
Vec3 operator*(const Vec3& a, float s);

// Row-major 3x3 rotation matrix (matches numpy `rotation @ v`).
using Mat3 = std::array<float, 9>;
Mat3 identityMat3();
float determinant(const Mat3& m);
Vec3 transform(const Mat3& m, const Vec3& v);

struct Triangle { uint32_t a, b, c; };

struct Mesh {
  std::vector<Vec3> vertices;
  std::vector<Triangle> triangles;
};

struct Superquadric {
  Vec3 scale{1, 1, 1};        // A, B, C; all components must be positive
  float e1 = 2.0f, e2 = 2.0f; // exponents (shape); both must be positive
  Vec3 translation{0, 0, 0};
  Mat3 rotation = identityMat3();
  int resolution = 10;        // N >= 2; vertices = N*N
};

// Validates finite values, positive scales/exponents, and mesh resolution.
// Throws std::invalid_argument for invalid input.
void validateSuperquadric(const Superquadric& sq);

// Exact port of add_superquadric_compact_rot_mat / create_superquadric_mesh.
// Throws std::invalid_argument instead of generating invalid indices/NaNs.
Mesh makeSuperquadric(const Superquadric& sq);

Mesh mergeMeshes(const std::vector<Mesh>& meshes);

// Replicates generate(): center on AABB center, scale so the largest extent
// is 1. Returns (originalCenter, scaleFactor); mesh becomes (v-center)*scale.
// The mesh must be non-empty and contain finite vertices/valid indices.
void normalizeMesh(Mesh& mesh, Vec3& originalCenter, float& scaleFactor);

bool savePly(const Mesh& mesh, const std::string& path);       // ASCII PLY
bool saveObj(const Mesh& mesh, const std::string& path);

struct VoxelGrid {
  int res = 64;                    // 64 x 64 x 64, bounds [-0.5, 0.5]^3
  // C-order [x,y,z], matching SpaceControl's dense torch tensor: z is fastest.
  std::vector<uint8_t> data;       // res^3, index (x*res + y)*res + z
  uint8_t operator()(int x, int y, int z) const {
    return data[(static_cast<std::size_t>(x) * res + static_cast<std::size_t>(y)) * res +
                static_cast<std::size_t>(z)];
  }
  uint8_t& operator()(int x, int y, int z) {
    return data[(static_cast<std::size_t>(x) * res + static_cast<std::size_t>(y)) * res +
                static_cast<std::size_t>(z)];
  }
};

// Checked res^3 element count. Throws std::invalid_argument for res <= 0 and
// std::overflow_error if the count cannot be represented by size_t.
std::size_t voxelCount(int res);

// CPU voxelization of the (normalized) control mesh. Surface voxels by
// default (like Open3D create_from_triangle_mesh_within_bounds); solid=true
// additionally fills the interior using an exterior flood fill.
VoxelGrid voxelize(const Mesh& mesh, int res = 64, bool solid = false);
uint64_t activeVoxels(const VoxelGrid& grid);
bool saveVoxelPly(const VoxelGrid& grid, const std::string& path); // points at voxel centers
bool saveRawGrid(const VoxelGrid& grid, const std::string& path);  // raw uint8, res^3 bytes

// Column-major 4x4 MVP (Vulkan clip space, z in [0,1]) shared by both
// renderers so CPU and Vulkan use the same camera and projection.
std::array<float, 16> makeMVPMatrix(float aspect, float fovYDeg, float nearZ, float farZ);

// Software rasterizer (CPU fallback). Writes binary PPM (P6).
bool renderCpuPPM(const Mesh& mesh, const std::string& path, int width, int height);

// Vulkan offscreen renderer (dynamic loading of vulkan-1.dll; no link-time
// dependency). Returns false if Vulkan/a suitable device is unavailable;
// invalid mesh/image arguments throw std::invalid_argument.
// deviceIndex selects the physical device by ordinal (GPU0, GPU1, ... as in
// vulkaninfo); -1 = first graphics device, or use SCPR_GPU name substring.
bool renderVulkanPPM(const Mesh& mesh, const std::string& path, int width, int height,
                     std::string* error = nullptr, int deviceIndex = -1);

// Vulkan compute voxelization (partial CPU offload, inspired by llama.cpp's
// ggml_backend_offload_op): CPU prepares superquadric params + normalization;
// Vulkan compute shaders evaluate the implicit superquadric field per voxel
// (inside pass) and extract the surface (surface pass). The grid is read back
// only because the CPU writers need it. deviceIndex as above. Invalid
// primitive/normalization/grid arguments throw std::invalid_argument.
bool voxelizeVulkan(const std::vector<Superquadric>& prims, const Vec3& center, float scale,
                    int res, bool solid, std::vector<uint8_t>& outGrid, std::string* error = nullptr,
                    int deviceIndex = -1);

} // namespace scpr
