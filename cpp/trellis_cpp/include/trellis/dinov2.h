#pragma once
// DINOv2 ViT-L/14 with registers (facebookresearch dinov2_vitl14_reg):
// patch embedding (14x14 conv), cls + 4 register tokens, 24 pre-LN blocks
// with fused qkv, final LayerNorm. Input [N, 3, H, W] with H,W multiples of
// 14. Forward returns all tokens [N, 1+4+P, 1024]; `encode` returns the
// patch tokens only (the conditioning used by TRELLIS image flow models).
#include "trellis/tensor.h"
#include "trellis/weights.h"

namespace trellis {

struct DINOv2Config {
  int hidden = 1024;
  int intermediate = 4096;
  int numHeads = 16;
  int numLayers = 24;
  int patchSize = 14;
  int numRegisters = 4;
  float eps = 1e-6f;
};

class DINOv2Model {
 public:
  DINOv2Model(const DINOv2Config& cfg, WeightStore& ws, bool allowSynthetic = true);
  Tensor forward(const Tensor& x) const;   // [N,3,H,W] -> [N, 1+reg+P, hidden]
  Tensor encode(const Tensor& x) const;    // patch tokens only

 private:
  struct Block {
    Tensor norm1W, norm1B, qkvW, qkvB, projW, projB;
    Tensor norm2W, norm2B, fc1W, fc1B, fc2W, fc2B;
  };
  DINOv2Config cfg_;
  Tensor patchW_, patchB_, clsToken_, regTokens_, posEmb_, finalW_, finalB_;
  std::vector<Block> blocks_;
};

}  // namespace trellis
