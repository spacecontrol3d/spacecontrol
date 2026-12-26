#include "trellis/dinov2.h"
#include <cstring>
#include <stdexcept>

namespace trellis {
namespace {
void get(WeightStore& ws, const std::string& n, Tensor& out, std::vector<int64_t> shape, bool syn) {
  if (!ws.getShaped(n, out, shape, syn)) throw std::runtime_error("DINOv2: cannot load " + n);
}
}  // namespace

DINOv2Model::DINOv2Model(const DINOv2Config& cfg, WeightStore& ws, bool allowSynthetic) : cfg_(cfg) {
  // HF DINOv2 naming (facebookresearch checkpoints converted to HF format).
  get(ws, "patch_embed.proj.weight", patchW_, {cfg.hidden, 3, cfg.patchSize, cfg.patchSize}, allowSynthetic);
  get(ws, "patch_embed.proj.bias", patchB_, {cfg.hidden}, allowSynthetic);
  get(ws, "cls_token", clsToken_, {1, 1, cfg.hidden}, allowSynthetic);
  get(ws, "register_tokens", regTokens_, {1, cfg.numRegisters, cfg.hidden}, allowSynthetic);
  // Position embeddings cover 1 + registers + 37x37 patches (518px default).
  int grid = 518 / cfg.patchSize;
  get(ws, "pos_embed", posEmb_, {1, 1 + cfg.numRegisters + grid * grid, cfg.hidden}, allowSynthetic);
  for (int i = 0; i < cfg.numLayers; ++i) {
    std::string p = "blocks." + std::to_string(i);
    Block b;
    get(ws, p + ".norm1.weight", b.norm1W, {cfg.hidden}, allowSynthetic);
    get(ws, p + ".norm1.bias", b.norm1B, {cfg.hidden}, allowSynthetic);
    get(ws, p + ".attn.qkv.weight", b.qkvW, {3 * cfg.hidden, cfg.hidden}, allowSynthetic);
    get(ws, p + ".attn.qkv.bias", b.qkvB, {3 * cfg.hidden}, allowSynthetic);
    get(ws, p + ".attn.proj.weight", b.projW, {cfg.hidden, cfg.hidden}, allowSynthetic);
    get(ws, p + ".attn.proj.bias", b.projB, {cfg.hidden}, allowSynthetic);
    get(ws, p + ".norm2.weight", b.norm2W, {cfg.hidden}, allowSynthetic);
    get(ws, p + ".norm2.bias", b.norm2B, {cfg.hidden}, allowSynthetic);
    get(ws, p + ".mlp.fc1.weight", b.fc1W, {cfg.intermediate, cfg.hidden}, allowSynthetic);
    get(ws, p + ".mlp.fc1.bias", b.fc1B, {cfg.intermediate}, allowSynthetic);
    get(ws, p + ".mlp.fc2.weight", b.fc2W, {cfg.hidden, cfg.intermediate}, allowSynthetic);
    get(ws, p + ".mlp.fc2.bias", b.fc2B, {cfg.hidden}, allowSynthetic);
    blocks_.push_back(std::move(b));
  }
  get(ws, "norm.weight", finalW_, {cfg.hidden}, allowSynthetic);
  get(ws, "norm.bias", finalB_, {cfg.hidden}, allowSynthetic);
}

Tensor DINOv2Model::forward(const Tensor& x) const {
  if (x.ndim() != 4 || x.dim(1) != 3) throw std::runtime_error("DINOv2: input must be [N,3,H,W]");
  int64_t N = x.dim(0), H = x.dim(2), W = x.dim(3);
  if (H % cfg_.patchSize || W % cfg_.patchSize) throw std::runtime_error("DINOv2: H,W must be multiples of patch size");
  int64_t gh = H / cfg_.patchSize, gw = W / cfg_.patchSize;
  int64_t P = gh * gw;
  Tensor patches = ops::conv2d(x, patchW_, &patchB_, cfg_.patchSize, 0);  // [N, hidden, gh, gw]
  Tensor tokens({N, 1 + cfg_.numRegisters + P, cfg_.hidden});
  for (int64_t n = 0; n < N; ++n) {
    for (int d = 0; d < cfg_.hidden; ++d) tokens.data[(size_t)(n * tokens.dim(1) * cfg_.hidden + d)] = clsToken_.data[(size_t)d];
    for (int r = 0; r < cfg_.numRegisters; ++r)
      for (int d = 0; d < cfg_.hidden; ++d)
        tokens.data[(size_t)((n * tokens.dim(1) + 1 + r) * cfg_.hidden + d)] = regTokens_.data[(size_t)(r * cfg_.hidden + d)];
    for (int64_t p = 0; p < P; ++p)
      for (int d = 0; d < cfg_.hidden; ++d)
        tokens.data[(size_t)((n * tokens.dim(1) + 1 + cfg_.numRegisters + p) * cfg_.hidden + d)] =
            patches.data[(size_t)(((n * cfg_.hidden + d) * gh + p / gw) * gw + p % gw)];
    // Positional embedding: if the checkpoint grid differs, use the first
    // 1+reg+P entries (documented approximation for non-518 inputs).
    int64_t avail = std::min<int64_t>(posEmb_.dim(1), tokens.dim(1));
    for (int64_t t = 0; t < avail; ++t)
      for (int d = 0; d < cfg_.hidden; ++d)
        tokens.data[(size_t)((n * tokens.dim(1) + t) * cfg_.hidden + d)] += posEmb_.data[(size_t)(t * cfg_.hidden + d)];
  }
  Tensor h = tokens;
  for (auto& b : blocks_) {
    Tensor normed = ops::layernorm(h, &b.norm1W, &b.norm1B, -1, cfg_.eps);
    Tensor qkv = ops::linear(normed, b.qkvW, &b.qkvB);  // [N,T,3*hidden]
    Tensor q({N, h.dim(1), cfg_.hidden}), k({N, h.dim(1), cfg_.hidden}), v({N, h.dim(1), cfg_.hidden});
    for (int64_t i = 0; i < N * h.dim(1); ++i) {
      std::memcpy(&q.data[(size_t)i * cfg_.hidden], &qkv.data[(size_t)i * 3 * cfg_.hidden], sizeof(float) * cfg_.hidden);
      std::memcpy(&k.data[(size_t)i * cfg_.hidden], &qkv.data[(size_t)(i * 3 * cfg_.hidden + cfg_.hidden)], sizeof(float) * cfg_.hidden);
      std::memcpy(&v.data[(size_t)i * cfg_.hidden], &qkv.data[(size_t)(i * 3 * cfg_.hidden + 2 * cfg_.hidden)], sizeof(float) * cfg_.hidden);
    }
    Tensor attended = ops::attentionWithMask(q, k, v, cfg_.numHeads, false);
    h = ops::add(h, ops::linear(attended, b.projW, &b.projB));
    Tensor normed2 = ops::layernorm(h, &b.norm2W, &b.norm2B, -1, cfg_.eps);
    Tensor mlp = ops::gelu(ops::linear(normed2, b.fc1W, &b.fc1B));
    h = ops::add(h, ops::linear(mlp, b.fc2W, &b.fc2B));
  }
  return ops::layernorm(h, &finalW_, &finalB_, -1, cfg_.eps);
}

Tensor DINOv2Model::encode(const Tensor& x) const {
  Tensor all = forward(x);
  int64_t drop = 1 + cfg_.numRegisters;
  Tensor out({all.dim(0), all.dim(1) - drop, all.dim(2)});
  for (int64_t n = 0; n < all.dim(0); ++n)
    std::memcpy(&out.data[(size_t)n * out.numel() / all.dim(0)], &all.data[(size_t)(n * all.dim(1) * all.dim(2) + drop * all.dim(2))],
                sizeof(float) * (size_t)(out.dim(1) * out.dim(2)));
  return out;
}

}  // namespace trellis
