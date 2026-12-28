#pragma once
// CLIP ViT-L/14 text tower (HF `CLIPTextModel`, openai/clip-vit-large-patch14):
// token + positional embeddings, 12 pre-LN layers, final LayerNorm.
// Forward returns last_hidden_state [B, 77, 768] -- the conditioning tensor
// used by the TRELLIS text flow models.
#include "trellis/tensor.h"
#include "trellis/tokenizer.h"
#include "trellis/transformer.h"
#include "trellis/weights.h"
#include <string>

namespace trellis {

struct ClipTextConfig {
  int vocabSize = 49408;
  int hidden = 768;
  int intermediate = 3072;
  int numHeads = 12;
  int numLayers = 12;
  int maxPositions = 77;
  float eps = 1e-5f;
};

class ClipTextModel {
 public:
  ClipTextModel(const ClipTextConfig& cfg, WeightStore& ws, bool allowSynthetic = true);
  // ids: [B, T] (float-encoded ints) -> [B, T, hidden].
  Tensor forward(const Tensor& ids) const;
  // Convenience: tokenize + forward for a single prompt.
  Tensor encode(const ClipTokenizer& tok, const std::string& text) const;

 private:
  ClipTextConfig cfg_;
  Tensor tokenEmb_, posEmb_;
  TransformerEncoder encoder_;
};

}  // namespace trellis
