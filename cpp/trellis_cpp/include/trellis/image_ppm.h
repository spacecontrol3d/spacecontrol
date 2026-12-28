#pragma once
// Minimal PPM (P6 binary / P3 ASCII) image IO -- the C++ pipeline's image
// input format. PNG/JPEG decoding is intentionally not in the core; callers
// convert uploads to PPM first (the GUI does this for browser uploads).
#include "trellis/tensor.h"
#include <cstdint>
#include <string>
#include <vector>

namespace trellis {

struct Image {
  int width = 0, height = 0;
  std::vector<uint8_t> rgb;  // width*height*3, row-major
};

bool loadPpm(const std::string& path, Image& out, std::string* error = nullptr);
bool savePpm(const std::string& path, const Image& img);

// Resize (bilinear, align_corners=false) to outSize x outSize and apply
// ImageNet normalization -> [1, 3, outSize, outSize] tensor (DINOv2 input).
Tensor preprocessImage(const Image& img, int outSize = 518);

}  // namespace trellis
