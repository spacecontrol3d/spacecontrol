#pragma once
// DiT flow model (dense fallback). The Python sparse-structure / slat flow
// models operate on sparse tensors with spconv; this C++ version operates on
// dense grids [N, C, D, H, W] patchified into tokens, with adaLN-style
// conditioning from (timestep, pooled cond). Architecture matches the DiT
// family (input proj, blocks with attention + MLP, final proj); sparse
// occupancy is recovered by thresholding the decoder, not by sparse conv.
// With real checkpoints the weights map by name prefix; without them,
// deterministic synthetic weights are used (flagged).
#include "trellis/tensor.h"
#include "trellis/weights.h"
#include <string>

namespace trellis {

struct DitConfig {
  int inChannels = 4;
  int hidden = 256;
  int numHeads = 8;
  int numLayers = 6;
  int patch = 2;        // 3D patch size (tokens = (D/patch)^3)
  int condDim = 768;    // conditioning token width (CLIP 768 / DINOv2 1024)
  int intermediate = 0; // 0 -> 4*hidden
  float eps = 1e-6f;
};

class DitFlowModel {
 public:
  DitFlowModel(const DitConfig& cfg, WeightStore& ws, const std::string& prefix,
               bool allowSynthetic = true);
  // x: [N, C, D, H, W] (D,H,W multiples of patch), t in [0,1] (scaled to
  // 1000 internally like the Python sampler), cond: [N, T, condDim] or
  // [N, condDim] -> velocity with the same shape as x.
  Tensor forward(const Tensor& x, float t, const Tensor& cond) const;
  int resolution() const { return res_; }
  void setResolution(int r) { res_ = r; }

 private:
  struct Block {
    Tensor ln1W, ln1B, qW, qB, kW, kB, vW, vB, outW, outB;
    Tensor ln2W, ln2B, fc1W, fc1B, fc2W, fc2B;
    Tensor adaW;  // [6*hidden, hidden] -> shift/scale/gate for attn+mlp
  };
  DitConfig cfg_;
  int res_ = 16;
  Tensor inProjW_, inProjB_;
  Tensor tEmbW_, tEmbB_;        // timestep MLP: [hidden, 256] + [4*hidden, hidden]
  Tensor tEmb2W_, tEmb2B_;
  Tensor condProjW_, condProjB_;  // condDim -> hidden
  std::vector<Block> blocks_;
  Tensor finalLnW_, finalLnB_, outProjW_, outProjB_;
};

}  // namespace trellis
