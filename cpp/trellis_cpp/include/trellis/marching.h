#pragma once
// Mesh extraction from scalar density fields + mesh post-processing.
// Uses marching tetrahedra (each cube split into 6 tets) -- equivalent
// topology to marching cubes, no 256-case table, deterministic output.
// Coordinates map the grid to [-0.5, 0.5]^3 (TRELLIS convention).
#include <array>
#include <cstdint>
#include <vector>

namespace trellis {

struct MeshData {
  std::vector<std::array<float, 3>> vertices;
  std::vector<std::array<float, 3>> normals;  // computed if empty
  std::vector<std::array<uint32_t, 3>> triangles;
  std::vector<std::array<float, 2>> uvs;      // optional
  std::vector<std::array<float, 3>> colors;   // optional linear RGB vertex colors
  bool computeNormals();
};

// Extract an isosurface from a [D,H,W] density field (row-major x + W*(y +
// H*z), i.e. index = d*H*W + h*W + w). `iso` is the threshold.
MeshData marchingTetrahedra(const std::vector<float>& density, int D, int H, int W, float iso = 0.0f);

// Vertex-cluster decimation: merge vertices closer than `cell` (grid hash),
// remap indices, drop degenerate triangles.
MeshData simplifyMesh(const MeshData& mesh, float cell);

// Bounding-box normalize to [-0.5, 0.5]^3 (largest extent 1), like the
// Python postprocessing. Returns original center + scale.
void normalizeMesh(MeshData& mesh, std::array<float, 3>& center, float& scale);

}  // namespace trellis
