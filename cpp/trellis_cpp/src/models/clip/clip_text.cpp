#include "trellis/clip_text.h"
#include <cmath>
#include <stdexcept>

namespace trellis {
namespace {
EncoderConfig clipEncoderConfig(const ClipTextConfig& cfg) {
  EncoderConfig out{cfg.hidden, cfg.intermediate, cfg.numHeads, cfg.numLayers, cfg.eps,
                    true, "text_model.final_layer_norm"};
  out.causalAttention = true;
  return out;
}
void requireEmbedding(WeightStore& ws, const std::string& name, Tensor& out,
                      const std::vector<int64_t>& shape, bool allowSynthetic) {
  if (!ws.getShaped(name, out, shape, allowSynthetic))
    throw std::runtime_error("ClipTextModel: missing or mismatched tensor: " + name);
}
}  // namespace

ClipTextModel::ClipTextModel(const ClipTextConfig& cfg, WeightStore& ws, bool allowSynthetic)
    : cfg_(cfg), encoder_(clipEncoderConfig(cfg), ws, "text_model.encoder.layers", allowSynthetic) {
  requireEmbedding(ws, "text_model.embeddings.token_embedding.weight", tokenEmb_,
                   {cfg.vocabSize, cfg.hidden}, allowSynthetic);
  requireEmbedding(ws, "text_model.embeddings.position_embedding.weight", posEmb_,
                   {cfg.maxPositions, cfg.hidden}, allowSynthetic);
}

Tensor ClipTextModel::forward(const Tensor& ids) const {
  if (ids.ndim() != 2) throw std::runtime_error("ClipTextModel: ids must be [B,T]");
  int64_t B = ids.dim(0), T = ids.dim(1);
  Tensor x({B * T, cfg_.hidden});
  for (int64_t b = 0; b < B; ++b)
    for (int64_t t = 0; t < T; ++t) {
      int64_t row = (int64_t)std::llround(ids.data[(size_t)(b * T + t)]);
      if (row < 0 || row >= cfg_.vocabSize) throw std::runtime_error("ClipTextModel: token id out of range");
      for (int d = 0; d < cfg_.hidden; ++d)
        x.data[(size_t)(b * T + t) * cfg_.hidden + d] =
            tokenEmb_.data[(size_t)row * cfg_.hidden + d] + posEmb_.data[(size_t)t * cfg_.hidden + d];
    }
  return encoder_.forward(x.reshape({B, T, cfg_.hidden}));
}

Tensor ClipTextModel::encode(const ClipTokenizer& tok, const std::string& text) const {
  auto ids = tok.encode(text);
  Tensor idTensor({1, (int64_t)ids.size()});
  for (size_t i = 0; i < ids.size(); ++i) idTensor.data[i] = (float)ids[i];
  return forward(idTensor);
}

}  // namespace trellis
