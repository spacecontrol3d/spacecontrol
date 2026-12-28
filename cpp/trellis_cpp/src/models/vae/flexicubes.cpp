#include "trellis/flexicubes.h"

#include "trellis/flexicubes_tables.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace trellis {
namespace {

constexpr int kCubeCorners[8][3] = {
    {0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 0},
    {0, 0, 1}, {1, 0, 1}, {0, 1, 1}, {1, 1, 1}};
constexpr int kCubeEdges[12][2] = {
    {0, 1}, {1, 5}, {4, 5}, {0, 4}, {2, 3}, {3, 7},
    {6, 7}, {2, 6}, {2, 0}, {3, 1}, {7, 5}, {6, 4}};

struct VertexAccum {
  float sdf = 0.f;
  float deform[3] = {0.f, 0.f, 0.f};
  float color[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  int count = 0;
};

struct Vertex {
  SparseCoord coord{};
  std::array<float, 3> pos{};
  float sdf = 0.f;
  std::array<float, 3> deform{};
  std::array<float, 6> color{};
};

struct Cube {
  SparseCoord coord{};
  // Dense (resolution+1)^3 vertex ids, matching construct_dense_grid.
  std::array<int32_t, 8> vertex{};
  std::array<bool, 8> occupied{};
  int caseId = 0;
  std::array<int32_t, 12> edgeMap;
  std::array<int32_t, 12> edgeCounts;
  std::array<bool, 12> edgeMask;
  std::array<float, 12> beta{};
  std::array<float, 8> alpha{};
  float gamma = 1.f;
};

struct Problem {
  SparseCoord offset{};
  int replacement = 0;
  int cube = -1;
};

struct EdgeOccurrence {
  int cube = 0;
  int edge = 0;
  std::pair<int32_t, int32_t> key{};
  int unique = -1;
};

inline bool coordLess(const SparseCoord& a, const SparseCoord& b) {
  if (a[0] != b[0]) return a[0] < b[0];
  if (a[1] != b[1]) return a[1] < b[1];
  return a[2] < b[2];
}

inline SparseCoord addCoord(const SparseCoord& a, const SparseCoord& b) {
  return {a[0] + b[0], a[1] + b[1], a[2] + b[2]};
}

inline float sigmoid(float x) {
  if (x >= 0.f) return 1.f / (1.f + std::exp(-x));
  const float e = std::exp(x);
  return e / (1.f + e);
}

inline std::array<float, 3> interpolate(const std::array<float, 3>& p0,
                                        const std::array<float, 3>& p1,
                                        float w0, float w1) {
  const float denominator = w1 - w0;
  if (std::abs(denominator) < 1e-20f) {
    throw std::runtime_error("FlexiCubes edge interpolation has a zero denominator");
  }
  std::array<float, 3> result{};
  for (int k = 0; k < 3; ++k) result[k] = (p0[k] * w1 - p1[k] * w0) / denominator;
  return result;
}

inline std::array<float, 6> interpolateColor(const std::array<float, 6>& c0,
                                             const std::array<float, 6>& c1,
                                             float w0, float w1) {
  const float denominator = w1 - w0;
  if (std::abs(denominator) < 1e-20f) {
    throw std::runtime_error("FlexiCubes color interpolation has a zero denominator");
  }
  std::array<float, 6> result{};
  for (int k = 0; k < 6; ++k) result[k] = (c0[k] * w1 - c1[k] * w0) / denominator;
  return result;
}

}  // namespace

MeshData extractFlexiCubes(const SparseTensor& cubeFeatures, bool useColor,
                           std::string* error) {
  try {
    if (cubeFeatures.resolution <= 0) throw std::runtime_error("FlexiCubes requires a positive resolution");
    if (cubeFeatures.feats.ndim() != 2 || cubeFeatures.feats.dim(0) !=
        static_cast<int64_t>(cubeFeatures.coords.size())) {
      throw std::runtime_error("FlexiCubes input features and coordinates have inconsistent shapes");
    }
    const int channels = useColor ? 101 : 53;
    if (cubeFeatures.feats.dim(1) != channels) {
      throw std::runtime_error("FlexiCubes expected " + std::to_string(channels) +
                               " feature channels, got " + std::to_string(cubeFeatures.feats.dim(1)));
    }
    const int resolution = cubeFeatures.resolution;
    const int resV = resolution + 1;
    const int pointCount = static_cast<int>(cubeFeatures.coords.size());
    const float* features = cubeFeatures.feats.data.data();
    // SparseFeatures2Mesh lays out sdf, deform, weights, then color.
    const int weightBase = 32;
    const int colorBase = 53;
    auto denseId = [&](const SparseCoord& c) -> int32_t {
      return (c[0] * resV + c[1]) * resV + c[2];
    };

    // This is sparse_cube2verts: average each cube corner attribute at its
    // unique vertex.  Keep original point order for scatter-reduce parity.
    std::map<SparseCoord, VertexAccum> accum;
    std::map<SparseCoord, int> activeSource;
    for (int source = 0; source < pointCount; ++source) {
      const SparseCoord& coord = cubeFeatures.coords[source];
      for (int k = 0; k < 3; ++k)
        if (coord[k] < 0 || coord[k] >= resolution)
          throw std::runtime_error("FlexiCubes active cube coordinate is outside the grid");
      if (!activeSource.emplace(coord, source).second)
        throw std::runtime_error("FlexiCubes input contains duplicate cube coordinates");
      const float* cube = features + static_cast<size_t>(source) * channels;
      for (int corner = 0; corner < 8; ++corner) {
        SparseCoord vc = coord;
        for (int k = 0; k < 3; ++k) vc[k] += kCubeCorners[corner][k];
        VertexAccum& a = accum[vc];
        a.sdf += cube[corner] - 1.f / static_cast<float>(resolution);
        for (int k = 0; k < 3; ++k) a.deform[k] += cube[8 + corner * 3 + k];
        if (useColor) for (int k = 0; k < 6; ++k) a.color[k] += cube[colorBase + corner * 6 + k];
        ++a.count;
      }
    }

    // Only attributed vertices need storage.  All other dense vertices are
    // synthesized on demand with get_dense_attrs' defaults: sdf=1, deform=0,
    // raw color=0 (which FlexiCubes sigmoids to 0.5).
    std::unordered_map<int32_t, Vertex> attributed;
    attributed.reserve(accum.size() * 2);
    for (const auto& item : accum) {
      const SparseCoord& coord = item.first;
      const VertexAccum& a = item.second;
      if (a.count <= 0) throw std::runtime_error("FlexiCubes vertex accumulation is empty");
      Vertex v;
      v.coord = coord;
      v.sdf = a.sdf / static_cast<float>(a.count);
      for (int k = 0; k < 3; ++k) {
        v.deform[k] = a.deform[k] / static_cast<float>(a.count);
        const float base = static_cast<float>(coord[k]) / static_cast<float>(resolution) - 0.5f;
        const float factor = (1.f - 1e-8f) / (2.f * static_cast<float>(resolution));
        v.pos[k] = base + factor * std::tanh(v.deform[k]);
      }
      if (useColor) for (int k = 0; k < 6; ++k) v.color[k] = sigmoid(a.color[k] / static_cast<float>(a.count));
      attributed.emplace(denseId(coord), std::move(v));
    }
    auto vertexAt = [&](int32_t id) -> Vertex {
      auto found = attributed.find(id);
      if (found != attributed.end()) return found->second;
      Vertex v;
      const int32_t w = id % resV;
      const int32_t t = id / resV;
      const int32_t h = t % resV;
      const int32_t d = t / resV;
      v.coord = {d, h, w};
      v.sdf = 1.f;
      for (int k = 0; k < 3; ++k) {
        v.pos[k] = static_cast<float>(v.coord[k]) / static_cast<float>(resolution) - 0.5f;
        v.color[k] = 0.5f;
      }
      for (int k = 3; k < 6; ++k) v.color[k] = 0.5f;
      return v;
    };

    // A mixed-sign cube must contain a negative vertex.  Enumerate just the
    // cubes incident to attributed negative vertices; this is exactly the
    // subset of the dense reg_c grid that can be surface, including inactive
    // boundary cubes whose learned weights are the dense zero default.
    std::set<SparseCoord> candidateCoords;
    for (const auto& item : attributed) {
      const Vertex& v = item.second;
      if (v.sdf >= 0.f) continue;
      for (int corner = 0; corner < 8; ++corner) {
        SparseCoord cc{v.coord[0] - kCubeCorners[corner][0],
                       v.coord[1] - kCubeCorners[corner][1],
                       v.coord[2] - kCubeCorners[corner][2]};
        bool inside = true;
        for (int k = 0; k < 3; ++k) if (cc[k] < 0 || cc[k] >= resolution) inside = false;
        if (inside) candidateCoords.insert(cc);
      }
    }

    std::vector<Cube> cubes;
    cubes.reserve(candidateCoords.size());
    for (const SparseCoord& coord : candidateCoords) {
      Cube c;
      c.coord = coord;
      int occupied = 0;
      for (int corner = 0; corner < 8; ++corner) {
        SparseCoord vc = coord;
        for (int k = 0; k < 3; ++k) vc[k] += kCubeCorners[corner][k];
        const int32_t id = denseId(vc);
        const Vertex v = vertexAt(id);
        c.vertex[corner] = id;
        c.occupied[corner] = v.sdf < 0.f;
        if (c.occupied[corner]) {
          ++occupied;
          c.caseId |= 1 << corner;
        }
      }
      auto active = activeSource.find(coord);
      const float* raw = active == activeSource.end() ? nullptr :
          features + static_cast<size_t>(active->second) * channels;
      auto rawAt = [&](int index) -> float { return raw ? raw[index] : 0.f; };
      for (int k = 0; k < 12; ++k) {
        c.beta[k] = std::tanh(rawAt(weightBase + k)) * 0.99f + 1.f;
        c.edgeMap[k] = -1;
        c.edgeCounts[k] = 0;
        c.edgeMask[k] = false;
      }
      for (int k = 0; k < 8; ++k)
        c.alpha[k] = std::tanh(rawAt(weightBase + 12 + k)) * 0.99f + 1.f;
      c.gamma = sigmoid(rawAt(weightBase + 20)) * 0.99f + 0.005f;
      if (occupied > 0 && occupied < 8) cubes.push_back(std::move(c));
    }
    if (cubes.empty()) return MeshData();

    // Resolve complementary-case ambiguity checks using the dense-grid
    // default config for cubes without a problem entry.
    std::map<SparseCoord, int> problemByCoord;
    std::vector<Problem> problems;
    for (int i = 0; i < static_cast<int>(cubes.size()); ++i) {
      const int* check = flexi::kCheckTable[cubes[i].caseId];
      if (check[0] == 1) {
        Problem p;
        p.offset = {check[1], check[2], check[3]};
        p.replacement = check[4];
        p.cube = i;
        problems.push_back(p);
        problemByCoord[cubes[i].coord] = i;
      }
    }
    for (const Problem& p : problems) {
      SparseCoord neighbor = addCoord(cubes[p.cube].coord, p.offset);
      bool inside = true;
      for (int k = 0; k < 3; ++k) if (neighbor[k] < 0 || neighbor[k] >= resolution) inside = false;
      if (!inside) continue;
      // problemByCoord is built from the original case IDs.  Upstream
      // tests problem_config_full, not the case IDs after earlier
      // index_put_ updates; using the mutated IDs here skips inversions
      // when two complementary ambiguous cubes are adjacent.
      auto adjacent = problemByCoord.find(neighbor);
      if (adjacent != problemByCoord.end())
        cubes[p.cube].caseId = p.replacement;
    }

    // Ordered dense-vertex edge pairs, with torch.unique(..., dim=0) ordering.
    std::vector<EdgeOccurrence> occurrences;
    occurrences.reserve(cubes.size() * 12);
    std::map<std::pair<int32_t, int32_t>, int> edgeCounts;
    for (int i = 0; i < static_cast<int>(cubes.size()); ++i) {
      for (int e = 0; e < 12; ++e) {
        EdgeOccurrence o;
        o.cube = i;
        o.edge = e;
        o.key = {cubes[i].vertex[kCubeEdges[e][0]], cubes[i].vertex[kCubeEdges[e][1]]};
        occurrences.push_back(o);
        ++edgeCounts[o.key];
      }
    }
    std::vector<std::pair<int32_t, int32_t>> uniqueEdges;
    uniqueEdges.reserve(edgeCounts.size());
    std::map<std::pair<int32_t, int32_t>, int> uniqueIds;
    for (const auto& item : edgeCounts) {
      const int id = static_cast<int>(uniqueEdges.size());
      uniqueIds[item.first] = id;
      uniqueEdges.push_back(item.first);
    }
    std::vector<bool> edgeIsSurface(uniqueEdges.size(), false);
    std::vector<int> surfaceEdgeIds(uniqueEdges.size(), -1);
    std::vector<std::pair<int32_t, int32_t>> surfaceEdges;
    for (size_t i = 0; i < uniqueEdges.size(); ++i) {
      const auto& e = uniqueEdges[i];
      const bool a = vertexAt(e.first).sdf < 0.f;
      const bool b = vertexAt(e.second).sdf < 0.f;
      edgeIsSurface[i] = (static_cast<int>(a) + static_cast<int>(b)) == 1;
      if (edgeIsSurface[i]) {
        surfaceEdgeIds[i] = static_cast<int>(surfaceEdges.size());
        surfaceEdges.push_back(e);
      }
    }
    for (EdgeOccurrence& o : occurrences) {
      o.unique = uniqueIds.at(o.key);
      Cube& c = cubes[o.cube];
      c.edgeCounts[o.edge] = edgeCounts.at(o.key);
      c.edgeMask[o.edge] = edgeIsSurface[o.unique];
      c.edgeMap[o.edge] = c.edgeMask[o.edge] ? surfaceEdgeIds[o.unique] : -1;
    }

    // Dual vertices are emitted in num_vd/cube/7-edge order, as upstream.
    int totalVd = 0;
    for (const Cube& c : cubes) totalVd += flexi::kNumVdTable[c.caseId];
    std::vector<std::array<float, 3>> dualVertices(totalVd, {0.f, 0.f, 0.f});
    std::vector<float> dualWeight(totalVd, 0.f);
    std::vector<float> dualGamma(totalVd, 1.f);
    std::vector<std::array<float, 6>> dualColors(totalVd, {0.f, 0.f, 0.f, 0.f, 0.f, 0.f});
    std::vector<std::array<int32_t, 12>> vdIdxMap(cubes.size());
    for (auto& row : vdIdxMap) row.fill(0);
    int nextVd = 0;
    for (int num = 0; num <= 4; ++num) {
      for (int ci = 0; ci < static_cast<int>(cubes.size()); ++ci) {
        Cube& c = cubes[ci];
        const int nv = flexi::kNumVdTable[c.caseId];
        if (nv != num) continue;
        for (int j = 0; j < num; ++j) {
          const int vd = nextVd + j;
          dualGamma[vd] = c.gamma;
          for (int k = 0; k < 7; ++k) {
            const int edge = flexi::kDmcTable[c.caseId][j][k];
            if (edge < 0) continue;
            if (edge >= 12) throw std::runtime_error("FlexiCubes table contains an invalid edge");
            const int se = c.edgeMap[edge];
            if (se < 0 || se >= static_cast<int>(surfaceEdges.size()))
              throw std::runtime_error("FlexiCubes dual vertex references a non-surface edge");
            const auto& endpoints = surfaceEdges[se];
            const Vertex v0 = vertexAt(endpoints.first);
            const Vertex v1 = vertexAt(endpoints.second);
            const int a0 = kCubeEdges[edge][0];
            const int a1 = kCubeEdges[edge][1];
            const float w0 = v0.sdf * c.alpha[a0];
            const float w1 = v1.sdf * c.alpha[a1];
            const auto crossing = interpolate(v0.pos, v1.pos, w0, w1);
            const auto color = interpolateColor(v0.color, v1.color, w0, w1);
            dualWeight[vd] += c.beta[edge];
            for (int q = 0; q < 3; ++q) dualVertices[vd][q] += crossing[q] * c.beta[edge];
            if (useColor) for (int q = 0; q < 6; ++q) dualColors[vd][q] += color[q] * c.beta[edge];
            vdIdxMap[ci][edge] = vd;
          }
        }
        nextVd += num;
      }
    }
    if (nextVd != totalVd) throw std::runtime_error("FlexiCubes dual-vertex count mismatch");
    for (int i = 0; i < totalVd; ++i) {
      if (dualWeight[i] <= 0.f) throw std::runtime_error("FlexiCubes dual vertex has zero total weight");
      for (int k = 0; k < 3; ++k) dualVertices[i][k] /= dualWeight[i];
      if (useColor) for (int k = 0; k < 6; ++k) dualColors[i][k] /= dualWeight[i];
    }

    // Four surface cubes around an edge make a quad.  Stable sorting by the
    // unique surface-edge id preserves the reference's within-edge order.
    struct QuadOccurrence { int edge; int vd; };
    std::vector<QuadOccurrence> quadOccurrences;
    for (int ci = 0; ci < static_cast<int>(cubes.size()); ++ci)
      for (int e = 0; e < 12; ++e)
        if (cubes[ci].edgeCounts[e] == 4 && cubes[ci].edgeMask[e])
          quadOccurrences.push_back({cubes[ci].edgeMap[e], vdIdxMap[ci][e]});
    std::stable_sort(quadOccurrences.begin(), quadOccurrences.end(),
                     [](const QuadOccurrence& a, const QuadOccurrence& b) { return a.edge < b.edge; });
    if (quadOccurrences.size() % 4 != 0)
      throw std::runtime_error("FlexiCubes surface edge does not have four cube occurrences");
    struct Quad { std::array<int32_t, 4> vd; bool flip = false; };
    std::vector<Quad> quads;
    quads.reserve(quadOccurrences.size() / 4);
    for (size_t i = 0; i < quadOccurrences.size(); i += 4) {
      Quad q;
      for (int k = 0; k < 4; ++k) q.vd[k] = quadOccurrences[i + k].vd;
      const auto& edge = surfaceEdges[quadOccurrences[i].edge];
      q.flip = vertexAt(edge.first).sdf > 0.f;
      quads.push_back(q);
    }
    std::vector<Quad> oriented;
    oriented.reserve(quads.size());
    for (const Quad& q : quads) if (q.flip) oriented.push_back(q);
    for (const Quad& q : quads) if (!q.flip) oriented.push_back(q);

    MeshData mesh;
    mesh.vertices = std::move(dualVertices);
    if (useColor) {
      mesh.colors.reserve(mesh.vertices.size());
      for (const auto& c : dualColors) mesh.colors.push_back({c[0], c[1], c[2]});
    }
    for (Quad q : oriented) {
      if (q.flip) q.vd = {q.vd[0], q.vd[1], q.vd[3], q.vd[2]};
      else q.vd = {q.vd[2], q.vd[3], q.vd[1], q.vd[0]};
      const float g02 = dualGamma[q.vd[0]] * dualGamma[q.vd[2]];
      const float g13 = dualGamma[q.vd[1]] * dualGamma[q.vd[3]];
      if (g02 > g13) {
        mesh.triangles.push_back({static_cast<uint32_t>(q.vd[0]), static_cast<uint32_t>(q.vd[1]),
                                  static_cast<uint32_t>(q.vd[2])});
        mesh.triangles.push_back({static_cast<uint32_t>(q.vd[0]), static_cast<uint32_t>(q.vd[2]),
                                  static_cast<uint32_t>(q.vd[3])});
      } else {
        mesh.triangles.push_back({static_cast<uint32_t>(q.vd[0]), static_cast<uint32_t>(q.vd[1]),
                                  static_cast<uint32_t>(q.vd[3])});
        mesh.triangles.push_back({static_cast<uint32_t>(q.vd[3]), static_cast<uint32_t>(q.vd[1]),
                                  static_cast<uint32_t>(q.vd[2])});
      }
    }
    mesh.computeNormals();
    return mesh;
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return MeshData();
  }
}

}  // namespace trellis
