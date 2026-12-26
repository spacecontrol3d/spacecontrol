#pragma once
// glTF 2.0 binary (.glb) writer: POSITION / NORMAL / TEXCOORD_0 / indices,
// optional embedded PNG texture + PBR material. Mirrors the attributes the
// Python `postprocessing_utils.to_glb` emits for the mesh path.
#include "trellis/marching.h"
#include <string>
#include <vector>

namespace trellis {

struct GlbOptions {
  bool textured = false;
  std::vector<uint8_t> pngBytes;  // embedded texture (when textured)
  int textureWidth = 256, textureHeight = 256;
  std::string name = "trellis";
};

bool writeGlb(const std::string& path, const MeshData& mesh, const GlbOptions& opts = GlbOptions{},
              std::string* error = nullptr);

// Parse back just enough of a .glb to verify structure (used by tests):
// returns number of meshes, or -1 on error.
int glbMeshCount(const std::string& path);

// Bake a texture from a density+RGB field: assign each face a UV cell in a
// grid atlas, sample the field's RGB at the face centroid, and paint the
// cell with that color. Returns PNG bytes and fills mesh.uvs.
std::vector<uint8_t> bakeTexture(const MeshData& mesh, const std::vector<float>& field,
                                 int D, int H, int W, int atlasSize, MeshData& outMesh);

}  // namespace trellis
