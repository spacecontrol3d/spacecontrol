#include "trellis/marching.h"
#include <algorithm>
#include <cmath>
#include <unordered_map>

namespace trellis {
namespace {
// The 6 tetrahedra of a cube, as corner indices (corner c = x + 2y + 4z).
constexpr int TETS[6][4] = {
    {0, 1, 3, 7}, {0, 3, 2, 7}, {0, 2, 6, 7}, {0, 6, 4, 7}, {0, 4, 5, 7}, {0, 5, 1, 7}};
inline int cornerCoord(int c, int axis) { return (c >> axis) & 1; }
}  // namespace

bool MeshData::computeNormals() {
  if (vertices.empty() || triangles.empty()) return false;
  normals.assign(vertices.size(), {0, 0, 0});
  for (auto& tri : triangles) {
    auto& a = vertices[tri[0]];
    auto& b = vertices[tri[1]];
    auto& c = vertices[tri[2]];
    float ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2];
    float vx = c[0] - a[0], vy = c[1] - a[1], vz = c[2] - a[2];
    float nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    for (uint32_t v : tri) { normals[v][0] += nx; normals[v][1] += ny; normals[v][2] += nz; }
  }
  for (auto& n : normals) {
    float len = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
    if (len > 0) { n[0] /= len; n[1] /= len; n[2] /= len; }
    else n = {0, 0, 1};
  }
  return true;
}

MeshData marchingTetrahedra(const std::vector<float>& density, int D, int H, int W, float iso) {
  MeshData mesh;
  if (D < 2 || H < 2 || W < 2 || density.size() != (size_t)D * H * W) return mesh;
  auto val = [&](int d, int h, int w) { return density[(size_t)(d * H + h) * W + w]; };
  // Cache interpolated edge vertices so shared edges produce identical verts.
  std::unordered_map<uint64_t, uint32_t> edgeCache;
  auto edgeVertex = [&](int d0, int h0, int w0, int d1, int h1, int w1) {
    // Canonical key: order endpoints by linear index.
    int64_t i0 = (int64_t)(d0 * H + h0) * W + w0;
    int64_t i1 = (int64_t)(d1 * H + h1) * W + w1;
    if (i1 < i0) { std::swap(i0, i1); std::swap(d0, d1); std::swap(h0, h1); std::swap(w0, w1); }
    uint64_t key = ((uint64_t)(uint32_t)i0 << 32) | (uint32_t)i1;
    auto it = edgeCache.find(key);
    if (it != edgeCache.end()) return it->second;
    float f0 = val(d0, h0, w0), f1 = val(d1, h1, w1);
    float t = (f1 != f0) ? (iso - f0) / (f1 - f0) : 0.5f;
    t = std::max(0.f, std::min(1.f, t));
    auto toWorld = [&](int d, int h, int w) {
      return std::array<float, 3>{(w + 0.5f) / W - 0.5f, (h + 0.5f) / H - 0.5f, (d + 0.5f) / D - 0.5f};
    };
    auto a = toWorld(d0, h0, w0), b = toWorld(d1, h1, w1);
    std::array<float, 3> p{a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t};
    uint32_t idx = (uint32_t)mesh.vertices.size();
    mesh.vertices.push_back(p);
    edgeCache[key] = idx;
    return idx;
  };

  for (int d = 0; d + 1 < D; ++d)
    for (int h = 0; h + 1 < H; ++h)
      for (int w = 0; w + 1 < W; ++w) {
        auto cornerPos = [&](int c) {
          return std::array<int, 3>{d + cornerCoord(c, 2), h + cornerCoord(c, 1), w + cornerCoord(c, 0)};
        };
        for (auto& tet : TETS) {
          int inside[4];
          int nIn = 0;
          for (int i = 0; i < 4; ++i) {
            auto p = cornerPos(tet[i]);
            if (val(p[0], p[1], p[2]) > iso) inside[nIn++] = i;
          }
          auto ev = [&](int a, int b) {
            auto pa = cornerPos(tet[a]), pb = cornerPos(tet[b]);
            return edgeVertex(pa[0], pa[1], pa[2], pb[0], pb[1], pb[2]);
          };
          if (nIn == 1) {
            int a = inside[0];
            // Triangle on the three edges from the inside vertex.
            uint32_t v[3];
            int k = 0;
            for (int i = 0; i < 4; ++i) if (i != a) v[k++] = ev(a, i);
            mesh.triangles.push_back({v[0], v[1], v[2]});
          } else if (nIn == 3) {
            int out = -1;
            for (int i = 0; i < 4; ++i) if (inside[0] != i && inside[1] != i && inside[2] != i) out = i;
            uint32_t v[3];
            int k = 0;
            for (int i = 0; i < 4; ++i) if (i != out) v[k++] = ev(out, i);
            mesh.triangles.push_back({v[0], v[1], v[2]});
          } else if (nIn == 2) {
            int a = inside[0], b = inside[1];
            int c = -1, e = -1;
            for (int i = 0; i < 4; ++i) if (i != a && i != b) { if (c < 0) c = i; else e = i; }
            uint32_t vab_c = ev(a, c), vab_e = ev(a, e), vbb_c = ev(b, c), vbb_e = ev(b, e);
            mesh.triangles.push_back({vab_c, vab_e, vbb_e});
            mesh.triangles.push_back({vab_c, vbb_e, vbb_c});
          }
        }
      }
  mesh.computeNormals();
  return mesh;
}

MeshData simplifyMesh(const MeshData& mesh, float cell) {
  if (cell <= 0 || mesh.vertices.empty()) return mesh;
  std::unordered_map<uint64_t, uint32_t> remap;
  auto keyOf = [&](const std::array<float, 3>& v) {
    int64_t x = (int64_t)std::floor(v[0] / cell), y = (int64_t)std::floor(v[1] / cell), z = (int64_t)std::floor(v[2] / cell);
    uint64_t h = 1469598103934665603ull;
    for (int64_t c : {x, y, z}) { h ^= (uint64_t)(c + 0x9E3779B97F4A7C15ull); h *= 1099511628211ull; }
    return h;
  };
  MeshData out;
  std::vector<uint32_t> oldToNew(mesh.vertices.size());
  for (size_t i = 0; i < mesh.vertices.size(); ++i) {
    uint64_t k = keyOf(mesh.vertices[i]);
    auto it = remap.find(k);
    if (it == remap.end()) {
      uint32_t id = (uint32_t)out.vertices.size();
      remap[k] = id;
      out.vertices.push_back(mesh.vertices[i]);
      if (!mesh.normals.empty()) out.normals.push_back(mesh.normals[i]);
      if (!mesh.uvs.empty()) out.uvs.push_back(mesh.uvs[i]);
      oldToNew[i] = id;
    } else oldToNew[i] = it->second;
  }
  for (auto& tri : mesh.triangles) {
    std::array<uint32_t, 3> t{oldToNew[tri[0]], oldToNew[tri[1]], oldToNew[tri[2]]};
    if (t[0] == t[1] || t[1] == t[2] || t[0] == t[2]) continue;
    out.triangles.push_back(t);
  }
  if (!out.normals.empty()) out.computeNormals();
  return out;
}

void normalizeMesh(MeshData& mesh, std::array<float, 3>& center, float& scale) {
  if (mesh.vertices.empty()) { center = {0, 0, 0}; scale = 1; return; }
  std::array<float, 3> mn = mesh.vertices[0], mx = mesh.vertices[0];
  for (auto& v : mesh.vertices)
    for (int i = 0; i < 3; ++i) { mn[i] = std::min(mn[i], v[i]); mx[i] = std::max(mx[i], v[i]); }
  center = {(mn[0] + mx[0]) * 0.5f, (mn[1] + mx[1]) * 0.5f, (mn[2] + mx[2]) * 0.5f};
  float extent = std::max({mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2]});
  scale = extent > 0 ? 1.f / extent : 1.f;
  for (auto& v : mesh.vertices)
    for (int i = 0; i < 3; ++i) v[i] = (v[i] - center[i]) * scale;
}

}  // namespace trellis
