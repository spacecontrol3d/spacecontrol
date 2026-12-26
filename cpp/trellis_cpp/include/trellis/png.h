#pragma once
// Dependency-free PNG encoder (8-bit RGBA) using stored (uncompressed)
// DEFLATE blocks inside a zlib stream -- valid PNG, no zlib dependency.
#include <cstdint>
#include <string>
#include <vector>

namespace trellis {

bool writePngRgba(const std::string& path, int width, int height,
                  const std::vector<uint8_t>& rgba, std::string* error = nullptr);
std::vector<uint8_t> encodePngRgba(int width, int height, const std::vector<uint8_t>& rgba);

}  // namespace trellis
