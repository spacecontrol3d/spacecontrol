#pragma once
// Dense 3D-conv VAE decoders (CPU fallback for spconv-based TRELLIS decoders):
//  * SparseStructureDecoder: latent [N,4,16,16,16] -> occupancy logits
//    [N,1,64,64,64] via transposed convs (x4 upsampling).
//  * SlatMeshDecoder: slat latent grid [N,8,16,16,16] -> density+RGB fields
//    [N,4,32,32,32] (channel 0 density, 1..3 RGB) via convs + upsampling.
// Sparse (non-cube) slat inputs are densified on the 16^3 grid first.
#include "trellis/tensor.h"
#include "trellis/weights.h"
#include <string>

namespace trellis {

struct SSDecoderConfig {
  int latentChannels = 4;
  int hidden = 32;
  int latentRes = 16;
  int outRes = 64;
};

class SparseStructureDecoder {
 public:
  SparseStructureDecoder(const SSDecoderConfig& cfg, WeightStore& ws, const std::string& prefix,
                         bool allowSynthetic = true);
  Tensor forward(const Tensor& latent) const;  // [N,C,R,R,R] -> [N,1,4R,4R,4R] logits
 private:
  SSDecoderConfig cfg_;
  Tensor conv1W_, conv1B_, up1W_, up1B_, up2W_, up2B_, outW_, outB_;
};

// Encodes a 64^3 binary occupancy grid to a latent [N,4,16,16,16] with
// strided convs (used for the SpaceControl t0 control latent).
class SparseStructureEncoder {
 public:
  SparseStructureEncoder(WeightStore& ws, const std::string& prefix, bool allowSynthetic = true);
  Tensor forward(const Tensor& occupancy) const;  // [N,1,64,64,64] -> [N,4,16,16,16]
 private:
  Tensor down1W_, down1B_, down2W_, down2B_, outW_, outB_;
};

struct SlatDecoderConfig {
  int latentChannels = 8;
  int hidden = 32;
  int latentRes = 16;
  int outRes = 32;
};

class SlatMeshDecoder {
 public:
  SlatMeshDecoder(const SlatDecoderConfig& cfg, WeightStore& ws, const std::string& prefix,
                  bool allowSynthetic = true);
  // latent: [N,C,R,R,R] -> [N,4,2R,2R,2R] (density, r, g, b)
  Tensor forward(const Tensor& latent) const;
 private:
  SlatDecoderConfig cfg_;
  Tensor conv1W_, conv1B_, upW_, upB_, outW_, outB_;
};

}  // namespace trellis
