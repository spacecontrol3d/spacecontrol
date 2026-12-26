// Core primitives: superquadrics, merge/normalize, PLY/OBJ, voxelization.
#include "scpr/scpr.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>

namespace scpr {

Vec3 operator+(const Vec3& a, const Vec3& b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
Vec3 operator-(const Vec3& a, const Vec3& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vec3 operator*(const Vec3& a, float s) { return {a.x * s, a.y * s, a.z * s}; }

Mat3 identityMat3() { return {1, 0, 0, 0, 1, 0, 0, 0, 1}; }

float determinant(const Mat3& m) {
  return m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) +
         m[2] * (m[3] * m[7] - m[4] * m[6]);
}

Vec3 transform(const Mat3& m, const Vec3& v) {
  return {m[0] * v.x + m[1] * v.y + m[2] * v.z,
          m[3] * v.x + m[4] * v.y + m[5] * v.z,
          m[6] * v.x + m[7] * v.y + m[8] * v.z};
}

// f(o,m) = sign(sin o) * |sin o|^m ; g(o,m) = sign(cos o) * |cos o|^m
static float fpow(float o, float m, bool sine) {
  float s = sine ? std::sin(o) : std::cos(o);
  float a = std::fabs(s);
  float p = (a == 0.0f) ? 0.0f : std::pow(a, m);
  return (s >= 0.0f ? 1.0f : -1.0f) * p;
}

Mesh makeSuperquadric(const Superquadric& sq) {
  const int N = sq.resolution;
  Mesh mesh;
  mesh.vertices.reserve((size_t)N * N);

  const float PI = 3.14159265358979323846f;
  const bool flipU = determinant(sq.rotation) < 0.0f;

  for (int i = 0; i < N; ++i) {          // v index (rows)
    float v = -PI / 2.0f + PI * (float)i / (float)(N - 1);
    for (int j = 0; j < N; ++j) {        // u index (columns)
      int ju = flipU ? (N - 1 - j) : j;  // python: u = u[::-1] when det(rotation)<0
      float u = -PI + 2.0f * PI * (float)ju / (float)(N - 1);
      float x = sq.scale.x * fpow(v, sq.e1, false) * fpow(u, sq.e2, false);
      float y = sq.scale.y * fpow(v, sq.e1, false) * fpow(u, sq.e2, true);
      float z = sq.scale.z * fpow(v, sq.e1, true);
      if (i == 0 || i == N - 1) x = 0.0f; // poles zeroed (x[:N]=0, x[-N:]=0)
      Vec3 p{x, y, z};
      p = transform(sq.rotation, p) + sq.translation;
      mesh.vertices.push_back(p);
    }
  }

  auto idx = [N](int i, int j) { return (uint32_t)(i * N + j); };
  for (int i = 0; i < N - 1; ++i) {
    for (int j = 0; j < N - 1; ++j) {
      mesh.triangles.push_back({idx(i, j), idx(i, j + 1), idx(i + 1, j)});
      mesh.triangles.push_back({idx(i + 1, j), idx(i, j + 1), idx(i + 1, j + 1)});
    }
  }
  for (int i = 0; i < N - 1; ++i) { // connect first/last vertex in each row
    mesh.triangles.push_back({idx(i, N - 1), idx(i, 0), idx(i + 1, N - 1)});
    mesh.triangles.push_back({idx(i + 1, N - 1), idx(i, 0), idx(i + 1, 0)});
  }
  mesh.triangles.push_back({idx(N - 1, N - 1), idx(N - 1, 0), idx(0, N - 1)});
  mesh.triangles.push_back({idx(0, N - 1), idx(N - 1, 0), idx(0, 0)});
  return mesh;
}

Mesh mergeMeshes(const std::vector<Mesh>& meshes) {
  Mesh out;
  for (const auto& m : meshes) {
    uint32_t base = (uint32_t)out.vertices.size();
    out.vertices.insert(out.vertices.end(), m.vertices.begin(), m.vertices.end());
    for (const auto& t : m.triangles) out.triangles.push_back({t.a + base, t.b + base, t.c + base});
  }
  return out;
}

void normalizeMesh(Mesh& mesh, Vec3& originalCenter, float& scaleFactor) {
  Vec3 lo{std::numeric_limits<float>::max(), std::numeric_limits<float>::max(),
          std::numeric_limits<float>::max()};
  Vec3 hi{-lo.x, -lo.y, -lo.z};
  for (const auto& v : mesh.vertices) {
    lo.x = std::min(lo.x, v.x); lo.y = std::min(lo.y, v.y); lo.z = std::min(lo.z, v.z);
    hi.x = std::max(hi.x, v.x); hi.y = std::max(hi.y, v.y); hi.z = std::max(hi.z, v.z);
  }
  originalCenter = (lo + hi) * 0.5f;
  float extent = std::max({hi.x - lo.x, hi.y - lo.y, hi.z - lo.z});
  scaleFactor = extent > 0 ? 1.0f / extent : 1.0f;
  for (auto& v : mesh.vertices) v = (v - originalCenter) * scaleFactor;
}

bool savePly(const Mesh& mesh, const std::string& path) {
  std::ofstream f(path);
  if (!f) return false;
  f << "ply\nformat ascii 1.0\nelement vertex " << mesh.vertices.size() << "\n";
  f << "property float x\nproperty float y\nproperty float z\n";
  f << "element face " << mesh.triangles.size() << "\nproperty list uchar int vertex_indices\nend_header\n";
  f.precision(9);
  for (const auto& v : mesh.vertices) f << v.x << ' ' << v.y << ' ' << v.z << '\n';
  for (const auto& t : mesh.triangles) f << "3 " << t.a << ' ' << t.b << ' ' << t.c << '\n';
  return (bool)f;
}

bool saveObj(const Mesh& mesh, const std::string& path) {
  std::ofstream f(path);
  if (!f) return false;
  f << "# scpr superquadric control mesh (MIT)\n";
  f.precision(9);
  for (const auto& v : mesh.vertices) f << "v " << v.x << ' ' << v.y << ' ' << v.z << '\n';
  for (const auto& t : mesh.triangles) f << "f " << t.a + 1 << ' ' << t.b + 1 << ' ' << t.c + 1 << '\n';
  return (bool)f;
}

// --- voxelization -----------------------------------------------------------

static int voxelIndexOf(float coord, int res) {
  // coord in [-0.5, 0.5]; voxel size 1/res
  int i = (int)std::floor((coord + 0.5f) * (float)res);
  return std::max(0, std::min(res - 1, i));
}

VoxelGrid voxelize(const Mesh& mesh, int res, bool solid) {
  VoxelGrid grid;
  grid.res = res;
  grid.data.assign((size_t)res * res * res, 0);
  const float voxel = 1.0f / (float)res;

  // Surface: densely sample each triangle and mark covered voxels.
  const float step = voxel * 0.35f;
  for (const auto& t : mesh.triangles) {
    const Vec3& a = mesh.vertices[t.a];
    const Vec3& b = mesh.vertices[t.b];
    const Vec3& c = mesh.vertices[t.c];
    float len = std::max({std::fabs(b.x - a.x) + std::fabs(b.y - a.y) + std::fabs(b.z - a.z),
                          std::fabs(c.x - b.x) + std::fabs(c.y - b.y) + std::fabs(c.z - b.z),
                          std::fabs(a.x - c.x) + std::fabs(a.y - c.y) + std::fabs(a.z - c.z)});
    int samples = std::max(1, (int)std::ceil(len / step));
    for (int i = 0; i <= samples; ++i) {
      for (int j = 0; j <= samples - i; ++j) {
        float u = (float)i / samples, v = (float)j / samples, w = 1.0f - u - v;
        Vec3 p = a * w + b * u + c * v;
        int x = voxelIndexOf(p.x, res), y = voxelIndexOf(p.y, res), z = voxelIndexOf(p.z, res);
        grid(x, y, z) = 1;
      }
    }
  }

  if (solid) {
    // Fill interior by flooding the EXTERIOR from the grid boundary through
    // non-surface voxels; whatever is not reachable is inside. Unlike parity
    // ray casting this is correct for unions of overlapping closed meshes
    // (the SpaceControl use case: several superquadrics merged).
    std::vector<uint8_t> exterior(grid.data.size(), 0);
    std::vector<int> stack;
    auto pushIfExterior = [&](int x, int y, int z) {
      if (x < 0 || y < 0 || z < 0 || x >= res || y >= res || z >= res) return;
      size_t i = (size_t)x + res * ((size_t)y + res * (size_t)z);
      if (grid.data[i] || exterior[i]) return;
      exterior[i] = 1; stack.push_back((int)i);
    };
    for (int i = 0; i < res; ++i) {
      for (int j = 0; j < res; ++j) {
        pushIfExterior(0, i, j); pushIfExterior(res - 1, i, j);
        pushIfExterior(i, 0, j); pushIfExterior(i, res - 1, j);
        pushIfExterior(i, j, 0); pushIfExterior(i, j, res - 1);
      }
    }
    while (!stack.empty()) {
      int i = stack.back(); stack.pop_back();
      int x = i % res, y = (i / res) % res, z = i / (res * res);
      pushIfExterior(x + 1, y, z); pushIfExterior(x - 1, y, z);
      pushIfExterior(x, y + 1, z); pushIfExterior(x, y - 1, z);
      pushIfExterior(x, y, z + 1); pushIfExterior(x, y, z - 1);
    }
    for (size_t i = 0; i < grid.data.size(); ++i)
      if (!grid.data[i] && !exterior[i]) grid.data[i] = 1; // interior
  }
  return grid;
}

uint64_t activeVoxels(const VoxelGrid& grid) {
  uint64_t n = 0;
  for (auto v : grid.data) n += v ? 1 : 0;
  return n;
}

bool saveVoxelPly(const VoxelGrid& grid, const std::string& path) {
  std::ofstream f(path);
  if (!f) return false;
  const float voxel = 1.0f / (float)grid.res;
  f << "ply\nformat ascii 1.0\nelement vertex " << activeVoxels(grid) << "\n";
  f << "property float x\nproperty float y\nproperty float z\nend_header\n";
  f.precision(9);
  for (int z = 0; z < grid.res; ++z)
    for (int y = 0; y < grid.res; ++y)
      for (int x = 0; x < grid.res; ++x)
        if (grid(x, y, z))
          f << (x + 0.5f) * voxel - 0.5f << ' ' << (y + 0.5f) * voxel - 0.5f << ' '
            << (z + 0.5f) * voxel - 0.5f << '\n';
  return (bool)f;
}

bool saveRawGrid(const VoxelGrid& grid, const std::string& path) {
  std::ofstream f(path, std::ios::binary);
  if (!f) return false;
  f.write(reinterpret_cast<const char*>(grid.data.data()), (std::streamsize)grid.data.size());
  return (bool)f;
}

// --- shared MVP (Vulkan clip space, column-major) ---------------------------

std::array<float, 16> makeMVPMatrix(float aspect, float fovYDeg, float nearZ, float farZ) {
  // Camera at (0,0,2.2) looking at origin, up +Y. Model already normalized.
  const float PI = 3.14159265358979323846f;
  float f = 1.0f / std::tan(fovYDeg * PI / 360.0f);
  float nz = -nearZ, fz = -farZ; // view space looks down -Z
  (void)nz; (void)fz;
  std::array<float, 16> m{};
  // perspective (Vulkan z: 0..1)
  m[0] = f / aspect;
  m[5] = f;
  m[10] = farZ / (nearZ - farZ);
  m[11] = -1.0f;
  m[14] = (farZ * nearZ) / (nearZ - farZ);
  // translate camera to z=+2.2 (view = translate(0,0,-2.2) * world)
  // view matrix: translation (0,0,-2.2); multiply perspective * view
  std::array<float, 16> view{};
  view[0] = view[5] = view[10] = view[15] = 1.0f;
  view[14] = -2.2f;
  std::array<float, 16> out{};
  for (int c = 0; c < 4; ++c)
    for (int r = 0; r < 4; ++r) {
      float s = 0;
      for (int k = 0; k < 4; ++k) s += m[k * 4 + r] * view[c * 4 + k];
      out[c * 4 + r] = s;
    }
  return out;
}

} // namespace scpr
