// Core primitives: superquadrics, merge/normalize, PLY/OBJ, voxelization.
#include "scpr/scpr.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace scpr {
namespace {

bool finite(float value) { return std::isfinite(value); }
bool finite(const Vec3& value) {
  return finite(value.x) && finite(value.y) && finite(value.z);
}

void validateMesh(const Mesh& mesh) {
  for (const auto& v : mesh.vertices)
    if (!finite(v)) throw std::invalid_argument("mesh contains a non-finite vertex");
  for (const auto& t : mesh.triangles) {
    if (t.a >= mesh.vertices.size() || t.b >= mesh.vertices.size() ||
        t.c >= mesh.vertices.size())
      throw std::invalid_argument("mesh triangle references a missing vertex");
  }
}

void validateGrid(const VoxelGrid& grid) {
  if (grid.data.size() != voxelCount(grid.res))
    throw std::invalid_argument("voxel grid data size does not match its resolution");
}

double edgeLength(const Vec3& a, const Vec3& b) {
  const double dx = static_cast<double>(a.x) - b.x;
  const double dy = static_cast<double>(a.y) - b.y;
  const double dz = static_cast<double>(a.z) - b.z;
  return std::fabs(dx) + std::fabs(dy) + std::fabs(dz);
}

} // namespace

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

void validateSuperquadric(const Superquadric& sq) {
  if (sq.resolution < 2)
    throw std::invalid_argument("superquadric resolution must be at least 2");
  const uint64_t vertices = static_cast<uint64_t>(sq.resolution) * sq.resolution;
  if (vertices > std::numeric_limits<uint32_t>::max())
    throw std::invalid_argument("superquadric exceeds 32-bit vertex indices");
  if (!finite(sq.scale) || sq.scale.x <= 0 || sq.scale.y <= 0 || sq.scale.z <= 0)
    throw std::invalid_argument("superquadric scales must be finite and positive");
  if (!finite(sq.e1) || !finite(sq.e2) || sq.e1 <= 0 || sq.e2 <= 0)
    throw std::invalid_argument("superquadric exponents must be finite and positive");
  if (!finite(sq.translation) ||
      !std::all_of(sq.rotation.begin(), sq.rotation.end(), [](float value) { return finite(value); }))
    throw std::invalid_argument("superquadric transform contains non-finite values");
}

// f(o,m) = sign(sin o) * |sin o|^m ; g(o,m) = sign(cos o) * |cos o|^m
static float fpow(float o, float m, bool sine) {
  float s = sine ? std::sin(o) : std::cos(o);
  float a = std::fabs(s);
  float p = (a == 0.0f) ? 0.0f : std::pow(a, m);
  return (s >= 0.0f ? 1.0f : -1.0f) * p;
}

Mesh makeSuperquadric(const Superquadric& sq) {
  validateSuperquadric(sq);
  const int N = sq.resolution;
  Mesh mesh;
  mesh.vertices.reserve(static_cast<size_t>(N) * N);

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
      if (!finite(p)) throw std::overflow_error("superquadric produced a non-finite vertex");
      mesh.vertices.push_back(p);
    }
  }

  auto idx = [N](int i, int j) {
    return static_cast<uint32_t>(static_cast<size_t>(i) * N + j);
  };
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
    validateMesh(m);
    if (m.vertices.size() > std::numeric_limits<uint32_t>::max() ||
        out.vertices.size() > std::numeric_limits<uint32_t>::max() - m.vertices.size())
      throw std::overflow_error("merged mesh exceeds 32-bit vertex indices");
    const uint32_t base = static_cast<uint32_t>(out.vertices.size());
    out.vertices.insert(out.vertices.end(), m.vertices.begin(), m.vertices.end());
    for (const auto& t : m.triangles)
      out.triangles.push_back({t.a + base, t.b + base, t.c + base});
  }
  return out;
}

void normalizeMesh(Mesh& mesh, Vec3& originalCenter, float& scaleFactor) {
  validateMesh(mesh);
  if (mesh.vertices.empty()) throw std::invalid_argument("cannot normalize an empty mesh");

  double lo[3] = {mesh.vertices[0].x, mesh.vertices[0].y, mesh.vertices[0].z};
  double hi[3] = {lo[0], lo[1], lo[2]};
  for (const auto& v : mesh.vertices) {
    const double p[3] = {v.x, v.y, v.z};
    for (int axis = 0; axis < 3; ++axis) {
      lo[axis] = std::min(lo[axis], p[axis]);
      hi[axis] = std::max(hi[axis], p[axis]);
    }
  }
  double center[3];
  double extent = 0;
  for (int axis = 0; axis < 3; ++axis) {
    center[axis] = (lo[axis] + hi[axis]) * 0.5;
    extent = std::max(extent, hi[axis] - lo[axis]);
  }
  const double scale = extent > 0 ? 1.0 / extent : 1.0;
  if (!std::isfinite(scale) || scale == 0 ||
      std::fabs(scale) > std::numeric_limits<float>::max())
    throw std::overflow_error("mesh normalization scale is not representable");
  const float scaleOut = static_cast<float>(scale);
  if (!std::isfinite(scaleOut) || scaleOut <= 0)
    throw std::overflow_error("mesh normalization scale is not representable");
  float centerOut[3];
  for (int axis = 0; axis < 3; ++axis) {
    if (!std::isfinite(center[axis]) ||
        std::fabs(center[axis]) > std::numeric_limits<float>::max())
      throw std::overflow_error("mesh normalization center is not representable");
    centerOut[axis] = static_cast<float>(center[axis]);
  }

  // Use the same float center/scale that are returned in metadata and sent to
  // the GPU; hidden double-precision values would make the inverse transform
  // subtly disagree with the normalized mesh.
  for (auto& v : mesh.vertices) {
    const double p[3] = {v.x, v.y, v.z};
    float normalized[3];
    for (int axis = 0; axis < 3; ++axis) {
      const double value = (p[axis] - centerOut[axis]) * static_cast<double>(scaleOut);
      if (!std::isfinite(value) || std::fabs(value) > std::numeric_limits<float>::max())
        throw std::overflow_error("normalized mesh coordinate is not representable");
      normalized[axis] = static_cast<float>(value);
    }
    v = {normalized[0], normalized[1], normalized[2]};
  }
  originalCenter = {centerOut[0], centerOut[1], centerOut[2]};
  scaleFactor = scaleOut;
}

bool savePly(const Mesh& mesh, const std::string& path) {
  validateMesh(mesh);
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
  validateMesh(mesh);
  std::ofstream f(path);
  if (!f) return false;
  f << "# scpr superquadric control mesh (MIT)\n";
  f.precision(9);
  for (const auto& v : mesh.vertices) f << "v " << v.x << ' ' << v.y << ' ' << v.z << '\n';
  for (const auto& t : mesh.triangles)
    f << "f " << static_cast<uint64_t>(t.a) + 1 << ' ' << static_cast<uint64_t>(t.b) + 1 << ' '
      << static_cast<uint64_t>(t.c) + 1 << '\n';
  return (bool)f;
}

// --- voxelization -----------------------------------------------------------

size_t voxelCount(int res) {
  if (res <= 0) throw std::invalid_argument("voxel resolution must be positive");
  const size_t r = static_cast<size_t>(res);
  const size_t max = std::numeric_limits<size_t>::max();
  if (r > max / r) throw std::overflow_error("voxel grid dimensions overflow size_t");
  const size_t square = r * r;
  if (square > max / r) throw std::overflow_error("voxel grid element count overflows size_t");
  return square * r;
}

static int voxelIndexOf(float coord, int res) {
  // coord in [-0.5, 0.5]; voxel size 1/res
  int i = (int)std::floor((coord + 0.5f) * (float)res);
  return std::max(0, std::min(res - 1, i));
}

VoxelGrid voxelize(const Mesh& mesh, int res, bool solid) {
  validateMesh(mesh);
  const size_t count = voxelCount(res);
  VoxelGrid grid;
  grid.res = res;
  grid.data.assign(count, 0);
  const float voxel = 1.0f / (float)res;

  // Surface: densely sample each triangle and mark covered voxels.
  const float step = voxel * 0.35f;
  for (const auto& t : mesh.triangles) {
    const Vec3& a = mesh.vertices[t.a];
    const Vec3& b = mesh.vertices[t.b];
    const Vec3& c = mesh.vertices[t.c];
    const double len = std::max({edgeLength(a, b), edgeLength(c, b), edgeLength(a, c)});
    const double needed = std::ceil(static_cast<double>(len) / step);
    if (!std::isfinite(needed) || needed > std::numeric_limits<int>::max())
      throw std::overflow_error("triangle requires too many voxel samples");
    const int samples = std::max(1, static_cast<int>(needed));
    for (int64_t i = 0; i <= samples; ++i) {
      for (int64_t j = 0; j <= samples - i; ++j) {
        const float u = static_cast<float>(i) / static_cast<float>(samples);
        const float v = static_cast<float>(j) / static_cast<float>(samples);
        const float w = 1.0f - u - v;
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
    std::vector<size_t> stack;
    auto pushIfExterior = [&](int x, int y, int z) {
      if (x < 0 || y < 0 || z < 0 || x >= res || y >= res || z >= res) return;
      const size_t i = (static_cast<size_t>(x) * res + static_cast<size_t>(y)) * res + z;
      if (grid.data[i] || exterior[i]) return;
      exterior[i] = 1; stack.push_back(i);
    };
    for (int i = 0; i < res; ++i) {
      for (int j = 0; j < res; ++j) {
        pushIfExterior(0, i, j); pushIfExterior(res - 1, i, j);
        pushIfExterior(i, 0, j); pushIfExterior(i, res - 1, j);
        pushIfExterior(i, j, 0); pushIfExterior(i, j, res - 1);
      }
    }
    while (!stack.empty()) {
      const size_t i = stack.back(); stack.pop_back();
      const int z = static_cast<int>(i % res);
      const int y = static_cast<int>((i / res) % res);
      const int x = static_cast<int>(i / (static_cast<size_t>(res) * res));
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
  validateGrid(grid);
  std::ofstream f(path);
  if (!f) return false;
  const float voxel = 1.0f / (float)grid.res;
  f << "ply\nformat ascii 1.0\nelement vertex " << activeVoxels(grid) << "\n";
  f << "property float x\nproperty float y\nproperty float z\nend_header\n";
  f.precision(9);
  for (int x = 0; x < grid.res; ++x)
    for (int y = 0; y < grid.res; ++y)
      for (int z = 0; z < grid.res; ++z)
        if (grid(x, y, z))
          f << (static_cast<float>(x) + 0.5f) * voxel - 0.5f << ' '
            << (static_cast<float>(y) + 0.5f) * voxel - 0.5f << ' '
            << (static_cast<float>(z) + 0.5f) * voxel - 0.5f << '\n';
  return (bool)f;
}

bool saveRawGrid(const VoxelGrid& grid, const std::string& path) {
  validateGrid(grid);
  std::ofstream f(path, std::ios::binary);
  if (!f) return false;
  f.write(reinterpret_cast<const char*>(grid.data.data()), (std::streamsize)grid.data.size());
  return (bool)f;
}

// --- shared MVP (Vulkan clip space, column-major) ---------------------------

std::array<float, 16> makeMVPMatrix(float aspect, float fovYDeg, float nearZ, float farZ) {
  if (!finite(aspect) || aspect <= 0 || !finite(fovYDeg) || fovYDeg <= 0 || fovYDeg >= 180 ||
      !finite(nearZ) || !finite(farZ) || nearZ <= 0 || farZ <= nearZ)
    throw std::invalid_argument("invalid camera projection parameters");
  // Camera at (0,0,2.2) looking at origin, up +Y. Model already normalized.
  const float PI = 3.14159265358979323846f;
  float f = 1.0f / std::tan(fovYDeg * PI / 360.0f);
  if (!finite(f)) throw std::invalid_argument("field of view produces an invalid projection");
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
      if (!finite(s)) throw std::overflow_error("projection matrix is not finite");
      out[c * 4 + r] = s;
    }
  return out;
}

} // namespace scpr
