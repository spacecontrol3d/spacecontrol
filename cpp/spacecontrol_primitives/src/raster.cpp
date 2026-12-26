// CPU software rasterizer (fallback / reference for the Vulkan renderer).
#include "scpr/scpr.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <vector>

namespace scpr {

struct ClipVert {
  float sx, sy, depth; // framebuffer coords + depth
  Vec3 color;
  bool behind;
};

static std::vector<uint8_t> rasterize(const Mesh& mesh, int W, int H,
                                      const std::array<float, 16>& mvp) {
  std::vector<uint8_t> img((size_t)W * H * 3, 24); // dark background
  std::vector<float> zbuf((size_t)W * H, 1.0f);

  std::vector<ClipVert> cv(mesh.vertices.size());
  for (size_t i = 0; i < mesh.vertices.size(); ++i) {
    const Vec3& p = mesh.vertices[i];
    float x = mvp[0] * p.x + mvp[4] * p.y + mvp[8] * p.z + mvp[12];
    float y = mvp[1] * p.x + mvp[5] * p.y + mvp[9] * p.z + mvp[13];
    float z = mvp[2] * p.x + mvp[6] * p.y + mvp[10] * p.z + mvp[14];
    float w = mvp[3] * p.x + mvp[7] * p.y + mvp[11] * p.z + mvp[15];
    ClipVert v;
    v.behind = (w <= 1e-6f);
    float iw = v.behind ? 1.0f : 1.0f / w;
    float nx = x * iw, ny = y * iw, nz = z * iw;
    v.sx = (float)W * 0.5f + nx * (float)W * 0.5f;
    v.sy = (float)H * 0.5f + ny * (float)H * 0.5f;
    v.depth = nz;
    v.color = {0.95f, 0.55f, 0.20f}; // sunset orange control mesh
    cv[i] = v;
  }

  auto shade = [&](int x, int y, float r, float g, float b) {
    if (x < 0 || y < 0 || x >= W || y >= H) return;
    size_t o = ((size_t)y * W + x) * 3;
    img[o] = (uint8_t)std::min(255.0f, r * 255.0f);
    img[o + 1] = (uint8_t)std::min(255.0f, g * 255.0f);
    img[o + 2] = (uint8_t)std::min(255.0f, b * 255.0f);
  };

  for (const auto& t : mesh.triangles) {
    const ClipVert& a = cv[t.a];
    const ClipVert& b = cv[t.b];
    const ClipVert& c = cv[t.c];
    if (a.behind || b.behind || c.behind) continue;
    float minX = std::max(0.0f, std::floor(std::min({a.sx, b.sx, c.sx})));
    float maxX = std::min((float)W - 1, std::ceil(std::max({a.sx, b.sx, c.sx})));
    float minY = std::max(0.0f, std::floor(std::min({a.sy, b.sy, c.sy})));
    float maxY = std::min((float)H - 1, std::ceil(std::max({a.sy, b.sy, c.sy})));
    float area = (b.sx - a.sx) * (c.sy - a.sy) - (b.sy - a.sy) * (c.sx - a.sx);
    if (std::fabs(area) < 1e-9f) continue;
    for (int y = (int)minY; y <= (int)maxY; ++y) {
      for (int x = (int)minX; x <= (int)maxX; ++x) {
        float px = x + 0.5f, py = y + 0.5f;
        float w0 = ((b.sx - px) * (c.sy - py) - (b.sy - py) * (c.sx - px)) / area;
        float w1 = ((c.sx - px) * (a.sy - py) - (c.sy - py) * (a.sx - px)) / area;
        float w2 = 1.0f - w0 - w1;
        if (w0 < 0 || w1 < 0 || w2 < 0) continue;
        float depth = w0 * a.depth + w1 * b.depth + w2 * c.depth;
        size_t pix = (size_t)y * W + x;
        if (depth >= zbuf[pix]) continue;
        zbuf[pix] = depth;
        shade(x, y, w0 * a.color.x + w1 * b.color.x + w2 * c.color.x,
              w0 * a.color.y + w1 * b.color.y + w2 * c.color.y,
              w0 * a.color.z + w1 * b.color.z + w2 * c.color.z);
      }
    }
  }
  return img;
}

bool renderCpuPPM(const Mesh& mesh, const std::string& path, int width, int height) {
  auto mvp = makeMVPMatrix((float)width / height, 50.0f, 0.1f, 100.0f);
  auto img = rasterize(mesh, width, height, mvp);
  std::ofstream f(path, std::ios::binary);
  if (!f) return false;
  f << "P6\n" << width << ' ' << height << "\n255\n";
  f.write(reinterpret_cast<const char*>(img.data()), (std::streamsize)img.size());
  return (bool)f;
}

} // namespace scpr
