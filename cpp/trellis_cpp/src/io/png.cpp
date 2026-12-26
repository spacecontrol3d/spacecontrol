#include "trellis/png.h"
#include <cstring>
#include <fstream>

namespace trellis {
namespace {
uint32_t crc32(const uint8_t* data, size_t len) {
  static uint32_t table[256];
  static bool ready = false;
  if (!ready) {
    for (uint32_t i = 0; i < 256; ++i) {
      uint32_t c = i;
      for (int k = 0; k < 8; ++k) c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
      table[i] = c;
    }
    ready = true;
  }
  uint32_t crc = 0xFFFFFFFFu;
  for (size_t i = 0; i < len; ++i) crc = table[(crc ^ data[i]) & 0xFF] ^ (crc >> 8);
  return crc ^ 0xFFFFFFFFu;
}
uint32_t adler32(const uint8_t* data, size_t len) {
  uint32_t a = 1, b = 0;
  for (size_t i = 0; i < len; ++i) { a = (a + data[i]) % 65521; b = (b + a) % 65521; }
  return (b << 16) | a;
}
void put32(std::vector<uint8_t>& out, uint32_t v) {
  out.push_back((uint8_t)(v >> 24)); out.push_back((uint8_t)(v >> 16));
  out.push_back((uint8_t)(v >> 8)); out.push_back((uint8_t)v);
}
void putChunk(std::vector<uint8_t>& out, const char type[4], const uint8_t* data, size_t len) {
  put32(out, (uint32_t)len);
  size_t typePos = out.size();
  out.insert(out.end(), type, type + 4);
  if (len) out.insert(out.end(), data, data + len);
  std::vector<uint8_t> crcInput(out.begin() + (long)typePos, out.end());
  put32(out, crc32(crcInput.data(), crcInput.size()));
}
}  // namespace

std::vector<uint8_t> encodePngRgba(int width, int height, const std::vector<uint8_t>& rgba) {
  // Raw scanlines with filter byte 0.
  std::vector<uint8_t> raw;
  raw.reserve((size_t)height * (1 + (size_t)width * 4));
  for (int y = 0; y < height; ++y) {
    raw.push_back(0);
    raw.insert(raw.end(), rgba.begin() + (size_t)y * width * 4, rgba.begin() + (size_t)(y + 1) * width * 4);
  }
  // zlib stream: header 0x78 0x01, stored DEFLATE blocks (<=65535 bytes),
  // Adler-32 trailer.
  std::vector<uint8_t> z;
  z.push_back(0x78); z.push_back(0x01);
  size_t off = 0;
  do {
    size_t chunk = std::min<size_t>(raw.size() - off, 65535);
    bool last = off + chunk >= raw.size();
    z.push_back(last ? 1 : 0);
    z.push_back((uint8_t)(chunk & 0xFF)); z.push_back((uint8_t)(chunk >> 8));
    z.push_back((uint8_t)(~chunk & 0xFF)); z.push_back((uint8_t)(~chunk >> 8));
    z.insert(z.end(), raw.begin() + (long)off, raw.begin() + (long)(off + chunk));
    off += chunk;
  } while (off < raw.size());
  put32(z, adler32(raw.data(), raw.size()));
  // Assemble PNG.
  std::vector<uint8_t> png = {137, 80, 78, 71, 13, 10, 26, 10};
  uint8_t ihdr[13];
  ihdr[0] = (uint8_t)(width >> 24); ihdr[1] = (uint8_t)(width >> 16); ihdr[2] = (uint8_t)(width >> 8); ihdr[3] = (uint8_t)width;
  ihdr[4] = (uint8_t)(height >> 24); ihdr[5] = (uint8_t)(height >> 16); ihdr[6] = (uint8_t)(height >> 8); ihdr[7] = (uint8_t)height;
  ihdr[8] = 8; ihdr[9] = 6; ihdr[10] = 0; ihdr[11] = 0; ihdr[12] = 0;  // 8-bit RGBA
  putChunk(png, "IHDR", ihdr, 13);
  putChunk(png, "IDAT", z.data(), z.size());
  putChunk(png, "IEND", nullptr, 0);
  return png;
}

bool writePngRgba(const std::string& path, int width, int height, const std::vector<uint8_t>& rgba,
                  std::string* error) {
  if ((int)rgba.size() != width * height * 4) { if (error) *error = "PNG: RGBA buffer size mismatch"; return false; }
  std::vector<uint8_t> png = encodePngRgba(width, height, rgba);
  std::ofstream out(path, std::ios::binary);
  if (!out) { if (error) *error = "cannot create " + path; return false; }
  out.write((const char*)png.data(), (std::streamsize)png.size());
  return (bool)out;
}

}  // namespace trellis
