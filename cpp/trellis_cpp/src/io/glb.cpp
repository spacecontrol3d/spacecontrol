#include "trellis/glb.h"
#include "trellis/json.h"
#include "trellis/png.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>

namespace trellis {
namespace {
void putU32(std::vector<uint8_t>& out, uint32_t v) {
  out.push_back((uint8_t)v); out.push_back((uint8_t)(v >> 8));
  out.push_back((uint8_t)(v >> 16)); out.push_back((uint8_t)(v >> 24));
}
void putF32(std::vector<uint8_t>& out, float f) {
  uint32_t u; std::memcpy(&u, &f, 4); putU32(out, u);
}
void appendBytes(std::vector<uint8_t>& out, const void* data, size_t len) {
  const uint8_t* p = (const uint8_t*)data;
  out.insert(out.end(), p, p + len);
}
Json vec3Json(const std::array<float, 3>& v) {
  return Json(Json::Array{Json(v[0]), Json(v[1]), Json(v[2])});
}
}  // namespace

bool writeGlb(const std::string& path, const MeshData& mesh, const GlbOptions& opts, std::string* error) {
  if (mesh.vertices.empty() || mesh.triangles.empty()) { if (error) *error = "GLB: empty mesh"; return false; }
  MeshData m = mesh;
  if (m.normals.empty()) m.computeNormals();

  std::vector<uint8_t> bin;
  auto addAccessor = [&](int64_t count, int componentType, const std::string& type, int64_t offset,
                         int64_t byteLength, const std::vector<float>* minMax) {
    Json acc;
    acc.set("bufferView", Json((int64_t)0));  // patched below
    acc.set("componentType", Json(componentType));
    acc.set("count", Json(count));
    acc.set("type", Json(type));
    if (minMax && minMax->size() == 6) {
      acc.set("min", Json(Json::Array{Json((*minMax)[0]), Json((*minMax)[1]), Json((*minMax)[2])}));
      acc.set("max", Json(Json::Array{Json((*minMax)[3]), Json((*minMax)[4]), Json((*minMax)[5])}));
    }
    return acc;
  };
  (void)addAccessor;

  if (!m.colors.empty() && m.colors.size() != m.vertices.size()) {
    if (error) *error = "GLB: vertex color count does not match vertex count";
    return false;
  }
  const bool hasColor = !m.colors.empty();
  // Layout: [positions][normals][uvs?][colors?][indices][png?]
  std::vector<uint8_t> posBytes, norBytes, uvBytes, colorBytes, idxBytes;
  std::vector<float> mn(6, 1e30f), mx(6, -1e30f);
  for (auto& v : m.vertices) {
    putF32(posBytes, v[0]); putF32(posBytes, v[1]); putF32(posBytes, v[2]);
    for (int i = 0; i < 3; ++i) { mn[i] = std::min(mn[i], v[i]); mx[i] = std::max(mx[i], v[i]); }
  }
  for (size_t i = 0; i < m.normals.size(); ++i) {
    putF32(norBytes, m.normals[i][0]); putF32(norBytes, m.normals[i][1]); putF32(norBytes, m.normals[i][2]);
  }
  bool hasUv = opts.textured && m.uvs.size() == m.vertices.size();
  if (hasUv)
    for (auto& uv : m.uvs) { putF32(uvBytes, uv[0]); putF32(uvBytes, uv[1]); }
  if (hasColor)
    for (auto& c : m.colors) { putF32(colorBytes, c[0]); putF32(colorBytes, c[1]); putF32(colorBytes, c[2]); }
  for (auto& tri : m.triangles) {
    putU32(idxBytes, tri[0]); putU32(idxBytes, tri[1]); putU32(idxBytes, tri[2]);
  }
  // BufferViews (single buffer, sequential views, 4-byte aligned).
  struct View { size_t offset, len; };
  std::vector<View> views;
  auto pushView = [&](const std::vector<uint8_t>& b) {
    while (bin.size() % 4) bin.push_back(0);
    View v{(size_t)bin.size(), b.size()};
    appendBytes(bin, b.data(), b.size());
    views.push_back(v);
    return (int64_t)views.size() - 1;
  };
  int64_t posView = pushView(posBytes);
  int64_t norView = pushView(norBytes);
  int64_t uvView = hasUv ? pushView(uvBytes) : -1;
  int64_t colorView = hasColor ? pushView(colorBytes) : -1;
  int64_t idxView = pushView(idxBytes);
  int64_t pngView = -1;
  if (opts.textured && !opts.pngBytes.empty()) pngView = pushView(opts.pngBytes);

  Json root(Json::Object{});
  root.set("asset", Json(Json::Object{{"version", Json("2.0")}, {"generator", Json("trellis_cpp")}}));
  root.set("scene", Json(0));
  root.set("scenes", Json(Json::Array{Json(Json::Object{{"nodes", Json(Json::Array{Json((int64_t)0)})}})}));
  root.set("nodes", Json(Json::Array{Json(Json::Object{{"mesh", Json((int64_t)0)}, {"name", Json(opts.name)}})}));
  // BufferViews
  Json::Array bvArr;
  for (auto& v : views) {
    Json bv;
    bv.set("buffer", Json((int64_t)0));
    bv.set("byteOffset", Json((int64_t)v.offset));
    bv.set("byteLength", Json((int64_t)v.len));
    bvArr.push_back(std::move(bv));
  }
  root.set("bufferViews", Json(std::move(bvArr)));
  // Accessors
  Json::Array accArr;
  auto makeAcc = [&](int64_t view, int64_t count, int ct, const std::string& type, bool withMinMax) {
    Json a;
    a.set("bufferView", Json(view));
    a.set("componentType", Json(ct));
    a.set("count", Json(count));
    a.set("type", Json(type));
    if (withMinMax) {
      a.set("min", Json(Json::Array{Json((float)mn[0]), Json((float)mn[1]), Json((float)mn[2])}));
      a.set("max", Json(Json::Array{Json((float)mx[0]), Json((float)mx[1]), Json((float)mx[2])}));
    }
    accArr.push_back(std::move(a));
    return (int64_t)accArr.size() - 1;
  };
  int64_t posAcc = makeAcc(posView, (int64_t)m.vertices.size(), 5126, "VEC3", true);
  int64_t norAcc = makeAcc(norView, (int64_t)m.normals.size(), 5126, "VEC3", false);
  int64_t uvAcc = hasUv ? makeAcc(uvView, (int64_t)m.uvs.size(), 5126, "VEC2", false) : -1;
  int64_t colorAcc = hasColor ? makeAcc(colorView, (int64_t)m.colors.size(), 5126, "VEC3", false) : -1;
  int64_t idxAcc = makeAcc(idxView, (int64_t)m.triangles.size() * 3, 5125, "SCALAR", false);
  root.set("accessors", Json(std::move(accArr)));

  Json::Object prim;
  Json::Object attrs;
  attrs.emplace_back("POSITION", Json(posAcc));
  attrs.emplace_back("NORMAL", Json(norAcc));
  if (uvAcc >= 0) attrs.emplace_back("TEXCOORD_0", Json(uvAcc));
  if (colorAcc >= 0) attrs.emplace_back("COLOR_0", Json(colorAcc));
  prim.emplace_back("attributes", Json(std::move(attrs)));
  prim.emplace_back("indices", Json(idxAcc));
  if (opts.textured || hasColor) prim.emplace_back("material", Json((int64_t)0));
  Json meshObj;
  meshObj.set("primitives", Json(Json::Array{Json(std::move(prim))}));
  meshObj.set("name", Json(opts.name));
  root.set("meshes", Json(Json::Array{std::move(meshObj)}));
  if (opts.textured || hasColor) {
    Json::Object mat;
    Json::Object pbr;
    if (opts.textured && pngView >= 0) {
      Json::Object base;
      base.emplace_back("texture", Json(Json::Object{{"index", Json((int64_t)0)}}));
      base.emplace_back("scaleFactor", Json(1.0));
      pbr.emplace_back("baseColorTexture", Json(std::move(base)));
    }
    pbr.emplace_back("metallicFactor", Json(0.0));
    pbr.emplace_back("roughnessFactor", Json(0.9));
    mat.emplace_back("pbrMetallicRoughness", Json(std::move(pbr)));
    mat.emplace_back("name", Json(opts.textured ? "textured" : "vertex_color"));
    root.set("materials", Json(Json::Array{std::move(mat)}));
    if (opts.textured && pngView >= 0) {
      root.set("textures", Json(Json::Array{Json(Json::Object{{"source", Json((int64_t)0)}})}));
      root.set("images", Json(Json::Array{Json(Json::Object{{"bufferView", Json(pngView)}, {"mimeType", Json("image/png")}})}));
    }
  }
  Json buffer;
  buffer.set("byteLength", Json((int64_t)bin.size()));
  root.set("buffers", Json(Json::Array{std::move(buffer)}));

  std::string jsonText = dumpJson(root, false);
  while (jsonText.size() % 4) jsonText += ' ';
  std::vector<uint8_t> glb;
  putU32(glb, 0x46546C67);  // 'glTF'
  putU32(glb, 2);
  putU32(glb, (uint32_t)(12 + 8 + jsonText.size() + 8 + bin.size()));
  putU32(glb, (uint32_t)jsonText.size());
  putU32(glb, 0x4E4F534A);  // 'JSON'
  appendBytes(glb, jsonText.data(), jsonText.size());
  putU32(glb, (uint32_t)bin.size());
  putU32(glb, 0x004E4942);  // 'BIN\0'
  appendBytes(glb, bin.data(), bin.size());

  std::ofstream out(path, std::ios::binary);
  if (!out) { if (error) *error = "cannot create " + path; return false; }
  out.write((const char*)glb.data(), (std::streamsize)glb.size());
  return (bool)out;
}

int glbMeshCount(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return -1;
  uint8_t header[12];
  if (!in.read((char*)header, 12)) return -1;
  uint32_t magic = header[0] | (header[1] << 8) | (header[2] << 16) | (header[3] << 24);
  if (magic != 0x46546C67) return -1;
  in.seekg(12);
  uint8_t clen[4];
  if (!in.read((char*)clen, 4)) return -1;
  uint32_t len = clen[0] | (clen[1] << 8) | (clen[2] << 16) | (clen[3] << 24);
  in.seekg(4, std::ios::cur);  // chunk type
  std::string jsonText(len, '\0');
  if (!in.read(&jsonText[0], len)) return -1;
  Json root; std::string err;
  if (!parseJson(jsonText, root, &err)) return -1;
  const Json* accessors = root.find("accessors");
  if (!accessors || !accessors->isArray() || accessors->asArray().empty()) return -1;
  const Json* meshes = root.find("meshes");
  return (meshes && meshes->isArray()) ? (int)meshes->asArray().size() : 0;
}

std::vector<uint8_t> bakeTexture(const MeshData& mesh, const std::vector<float>& field, int D, int H, int W,
                                 int atlasSize, MeshData& outMesh) {
  outMesh = mesh;
  if (mesh.triangles.empty() || field.size() != (size_t)4 * D * H * W) return {};
  // Grid atlas: one cell per face (row-major), cells square.
  int cols = (int)std::ceil(std::sqrt((double)mesh.triangles.size()));
  int rows = (int)std::ceil((double)mesh.triangles.size() / cols);
  int cellW = std::max(1, atlasSize / cols);
  int cellH = std::max(1, atlasSize / rows);
  std::vector<uint8_t> rgba((size_t)atlasSize * atlasSize * 4, 255);
  outMesh.uvs.assign(mesh.vertices.size(), {0, 0});
  auto sampleRgb = [&](const std::array<float, 3>& p) {
    int d = std::max(0, std::min(D - 1, (int)((p[2] + 0.5f) * D)));
    int h = std::max(0, std::min(H - 1, (int)((p[1] + 0.5f) * H)));
    int w = std::max(0, std::min(W - 1, (int)((p[0] + 0.5f) * W)));
    size_t base = ((size_t)(d * H + h) * W + w) * 4;
    std::array<uint8_t, 3> rgb;
    for (int c = 0; c < 3; ++c) {
      float v = field[base + 1 + c];
      rgb[c] = (uint8_t)std::max(0.f, std::min(1.f, v * 0.5f + 0.5f)) * 255;
    }
    return rgb;
  };
  for (size_t fi = 0; fi < mesh.triangles.size(); ++fi) {
    auto& tri = mesh.triangles[fi];
    std::array<float, 3> centroid{0, 0, 0};
    for (uint32_t v : tri) for (int i = 0; i < 3; ++i) centroid[i] += mesh.vertices[v][i] / 3.f;
    auto rgb = sampleRgb(centroid);
    int cellX = (int)(fi % cols) * cellW;
    int cellY = (int)(fi / cols) * cellH;
    // Fill cell with the sampled color (flat shading; documented subset).
    for (int y = cellY; y < std::min(cellY + cellH, atlasSize); ++y)
      for (int x = cellX; x < std::min(cellX + cellW, atlasSize); ++x) {
        size_t o = ((size_t)y * atlasSize + x) * 4;
        rgba[o] = rgb[0]; rgba[o + 1] = rgb[1]; rgba[o + 2] = rgb[2]; rgba[o + 3] = 255;
      }
    // Map the triangle into its cell (planar projection on dominant axis).
    auto& a = mesh.vertices[tri[0]];
    auto& b = mesh.vertices[tri[1]];
    auto& c = mesh.vertices[tri[2]];
    float ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2];
    float vx = c[0] - a[0], vy = c[1] - a[1], vz = c[2] - a[2];
    float nx = std::fabs(uy * vz - uz * vy), ny = std::fabs(uz * vx - ux * vz), nz = std::fabs(ux * vy - uy * vx);
    int axis = (nx >= ny && nx >= nz) ? 0 : (ny >= nz ? 1 : 2);  // drop the dominant normal axis
    auto project = [&](const std::array<float, 3>& p) {
      float u = axis == 0 ? p[1] : p[0];
      float v = axis == 2 ? p[1] : p[2];
      return std::array<float, 2>{u, v};
    };
    std::array<float, 2> pa = project(a), pb = project(b), pc = project(c);
    float mnU = std::min({pa[0], pb[0], pc[0]}), mxU = std::max({pa[0], pb[0], pc[0]});
    float mnV = std::min({pa[1], pb[1], pc[1]}), mxV = std::max({pa[1], pb[1], pc[1]});
    float eps = 1e-6f;
    auto toUv = [&](const std::array<float, 2>& q) {
      float fu = (q[0] - mnU) / std::max(mxU - mnU, eps);
      float fv = (q[1] - mnV) / std::max(mxV - mnV, eps);
      return std::array<float, 2>{(cellX + fu * cellW) / (float)atlasSize,
                                  (cellY + fv * cellH) / (float)atlasSize};
    };
    outMesh.uvs[tri[0]] = toUv(pa);
    outMesh.uvs[tri[1]] = toUv(pb);
    outMesh.uvs[tri[2]] = toUv(pc);
  }
  return encodePngRgba(atlasSize, atlasSize, rgba);
}

}  // namespace trellis
