#include "trellis/image_ppm.h"
#include <cmath>
#include <fstream>
#include <sstream>

namespace trellis {
namespace {
bool nextToken(std::ifstream& in, std::string& tok) {
  char c;
  while (in.get(c)) {
    if (c == '#') { std::string line; std::getline(in, line); continue; }
    if (std::isspace((unsigned char)c)) continue;
    tok.clear();
    tok += c;
    while (in.get(c) && !std::isspace((unsigned char)c)) tok += c;
    in.unget();
    return true;
  }
  return false;
}
}  // namespace

bool loadPpm(const std::string& path, Image& out, std::string* error) {
  std::ifstream in(path, std::ios::binary);
  if (!in) { if (error) *error = "cannot open " + path; return false; }
  std::string magic;
  if (!nextToken(in, magic) || (magic != "P6" && magic != "P3")) {
    if (error) *error = "not a PPM file: " + path;
    return false;
  }
  std::string wTok, hTok, maxTok;
  if (!nextToken(in, wTok) || !nextToken(in, hTok) || !nextToken(in, maxTok)) {
    if (error) *error = "truncated PPM header";
    return false;
  }
  int w = std::stoi(wTok), h = std::stoi(hTok), maxv = std::stoi(maxTok);
  if (w <= 0 || h <= 0 || maxv <= 0 || maxv > 65535) { if (error) *error = "bad PPM header values"; return false; }
  out.width = w; out.height = h;
  out.rgb.assign((size_t)w * h * 3, 0);
  if (magic == "P6") {
    char single;
    if (!in.get(single)) { if (error) *error = "missing P6 data"; return false; }
    if (maxv < 256) {
      in.read((char*)out.rgb.data(), (std::streamsize)out.rgb.size());
      if ((size_t)in.gcount() != out.rgb.size()) { if (error) *error = "short P6 data"; return false; }
    } else {
      for (size_t i = 0; i < out.rgb.size(); ++i) {
        unsigned char hi, lo;
        if (!in.get((char&)hi) || !in.get((char&)lo)) { if (error) *error = "short P6 16-bit data"; return false; }
        out.rgb[i] = (uint8_t)(((uint16_t)hi << 8 | lo) * 255 / maxv);
      }
    }
  } else {
    for (size_t i = 0; i < out.rgb.size(); ++i) {
      std::string t;
      if (!nextToken(in, t)) { if (error) *error = "short P3 data"; return false; }
      out.rgb[i] = (uint8_t)(std::stoi(t) * 255 / maxv);
    }
  }
  return true;
}

bool savePpm(const std::string& path, const Image& img) {
  std::ofstream out(path, std::ios::binary);
  if (!out) return false;
  out << "P6\n" << img.width << " " << img.height << "\n255\n";
  out.write((const char*)img.rgb.data(), (std::streamsize)img.rgb.size());
  return (bool)out;
}

Tensor preprocessImage(const Image& img, int outSize) {
  static const float mean[3] = {0.485f, 0.456f, 0.406f};
  static const float stdv[3] = {0.229f, 0.224f, 0.225f};
  Tensor out({1, 3, outSize, outSize});
  auto sample = [&](double y, double x, int c) {
    int y0 = (int)std::floor(y), x0 = (int)std::floor(x);
    double fy = y - y0, fx = x - x0;
    auto at = [&](int yy, int xx) -> float {
      yy = std::max(0, std::min(yy, img.height - 1));
      xx = std::max(0, std::min(xx, img.width - 1));
      return img.rgb[((size_t)yy * img.width + xx) * 3 + c] / 255.0f;
    };
    return (float)((1 - fy) * (1 - fx) * at(y0, x0) + (1 - fy) * fx * at(y0, x0 + 1) +
                   fy * (1 - fx) * at(y0 + 1, x0) + fy * fx * at(y0 + 1, x0 + 1));
  };
  for (int c = 0; c < 3; ++c)
    for (int oy = 0; oy < outSize; ++oy)
      for (int ox = 0; ox < outSize; ++ox) {
        double y = (outSize > 1) ? (oy + 0.5) * (img.height / (double)outSize) - 0.5 : 0.0;
        double x = (outSize > 1) ? (ox + 0.5) * (img.width / (double)outSize) - 0.5 : 0.0;
        float v = sample(y, x, c);
        out.data[(size_t)((c * outSize + oy) * outSize + ox)] = (v - mean[c]) / stdv[c];
      }
  return out;
}

}  // namespace trellis
