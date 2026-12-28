// CPU software rasterizer (fallback / reference for the Vulkan renderer).
#include "scpr/scpr.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace scpr {
namespace {

size_t imagePixelCount(int width, int height) {
  if (width <= 0 || height <= 0) throw std::invalid_argument("image dimensions must be positive");
  const size_t w = static_cast<size_t>(width), h = static_cast<size_t>(height);
  if (w > std::numeric_limits<size_t>::max() / h)
    throw std::overflow_error("image dimensions overflow size_t");
  return w * h;
}

} // namespace

struct ClipVert {
  float sx, sy, depth; // framebuffer coords + depth
  Vec3 color;
  bool behind;
};

static std::vector<uint8_t> rasterize(const Mesh& mesh, int W, int H,
                                      const std::array<float, 16>& mvp) {
  const size_t pixels = imagePixelCount(W, H);
  if (pixels > std::numeric_limits<size_t>::max() / 3)
    throw std::overflow_error("image buffer size overflows size_t");
  std::vector<uint8_t> img(pixels * 3, 0); // dark background, set below
  for (size_t i = 0; i < pixels; ++i) {
    img[i * 3 + 0] = 23;
    img[i * 3 + 1] = 18;
    img[i * 3 + 2] = 26;
  }
  std::vector<float> zbuf(pixels, 1.0f);

  std::vector<ClipVert> cv(mesh.vertices.size());
  for (size_t i = 0; i < mesh.vertices.size(); ++i) {
    const Vec3& p = mesh.vertices[i];
    float x = mvp[0] * p.x + mvp[4] * p.y + mvp[8] * p.z + mvp[12];
    float y = mvp[1] * p.x + mvp[5] * p.y + mvp[9] * p.z + mvp[13];
    float z = mvp[2] * p.x + mvp[6] * p.y + mvp[10] * p.z + mvp[14];
    float w = mvp[3] * p.x + mvp[7] * p.y + mvp[11] * p.z + mvp[15];
    ClipVert v;
    v.behind = !std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) ||
               !std::isfinite(w) || w <= 1e-6f;
    float iw = v.behind ? 1.0f : 1.0f / w;
    float nx = x * iw, ny = y * iw, nz = z * iw;
    v.sx = v.behind ? 0.0f : (float)W * 0.5f + nx * (float)W * 0.5f;
    // Framebuffer rows grow downwards; +Y is up in the image.
    v.sy = v.behind ? 0.0f : (float)H * 0.5f - ny * (float)H * 0.5f;
    v.depth = v.behind ? 0.0f : nz;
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
    if (t.a >= cv.size() || t.b >= cv.size() || t.c >= cv.size())
      throw std::invalid_argument("mesh triangle references a missing vertex");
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
        const float px = static_cast<float>(x) + 0.5f;
        const float py = static_cast<float>(y) + 0.5f;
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
  const size_t pixels = imagePixelCount(width, height);
  if (pixels > std::numeric_limits<size_t>::max() / 3)
    throw std::overflow_error("image buffer size overflows size_t");
  for (const auto& v : mesh.vertices)
    if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z))
      throw std::invalid_argument("mesh contains a non-finite vertex");
  auto mvp = makeMVPMatrix(static_cast<float>(width) / static_cast<float>(height), 50.0f, 0.1f, 100.0f);
  auto img = rasterize(mesh, width, height, mvp);
  std::ofstream f(path, std::ios::binary);
  if (!f) return false;
  f << "P6\n" << width << ' ' << height << "\n255\n";
  f.write(reinterpret_cast<const char*>(img.data()), (std::streamsize)img.size());
  return (bool)f;
}

} // namespace scpr
