#pragma once
// Shared pre-LN transformer encoder used by CLIP text and DINOv2 image
// towers. Weight names follow Hugging Face conventions
// (encoder.layers.N.self_attn.q_proj.weight, ...mlp.fc1.weight, ...).
#include "trellis/tensor.h"
#include "trellis/weights.h"
#include <string>
#include <vector>

namespace trellis {

struct EncoderConfig {
  int hidden = 768;
  int intermediate = 3072;
  int numHeads = 12;
  int numLayers = 12;
  float layerNormEps = 1e-5f;
  bool mlpGeluExact = true;  // CLIP uses exact GELU; DINOv2 uses GELU too
  // Optional explicit final-norm name.  CLIP stores it at
  // text_model.final_layer_norm, not below text_model.encoder.
  std::string finalNormPrefix;
  // CLIP text is causal; image transformers such as DINOv2 are not.
  bool causalAttention = false;
};

class TransformerEncoder {
 public:
  // Loads weights with prefix `prefix` (e.g. "text_model.encoder.layers").
  // `layerPrefix` pattern: prefix + ".N.self_attn.q_proj.weight" etc.
  // If `prefix` is empty, layer prefix is "encoder.layers.N".
  TransformerEncoder(const EncoderConfig& cfg, WeightStore& ws, const std::string& prefix,
                     bool allowSynthetic = true);
  // x: [B, T, hidden] -> [B, T, hidden] (pre-LN blocks + final LayerNorm).
  Tensor forward(const Tensor& x) const;

 private:
  struct Layer {
    Tensor ln1W, ln1B, qW, qB, kW, kB, vW, vB, outW, outB;
    Tensor ln2W, ln2B, fc1W, fc1B, fc2W, fc2B;
    bool hasBiases = false;
  };
  EncoderConfig cfg_;
  std::vector<Layer> layers_;
  Tensor finalW, finalB;
  bool hasFinalBias_ = false;
};

}  // namespace trellis
