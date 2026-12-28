#include "trellis/transformer.h"
#include <stdexcept>

namespace trellis {
namespace {
void getB(WeightStore& ws, const std::string& name, Tensor& out, const std::vector<int64_t>& shape,
          bool allowSynthetic) {
  if (!ws.getShaped(name, out, shape, allowSynthetic))
    throw std::runtime_error("TransformerEncoder: missing or mismatched tensor: " + name);
}
}  // namespace

TransformerEncoder::TransformerEncoder(const EncoderConfig& cfg, WeightStore& ws,
                                       const std::string& prefix, bool allowSynthetic)
    : cfg_(cfg) {
  std::string base = prefix.empty() ? std::string("encoder.layers") : prefix;
  for (int i = 0; i < cfg.numLayers; ++i) {
    std::string p = base + "." + std::to_string(i);
    Layer L;
    getB(ws, p + ".layer_norm1.weight", L.ln1W, {cfg.hidden}, allowSynthetic);
    getB(ws, p + ".layer_norm1.bias", L.ln1B, {cfg.hidden}, allowSynthetic);
    // CLIP/HF style separate projections; DINOv2 uses qkv fused -- handled by
    // callers via a fused->split adapter in dinov2.cpp, so here we only
    // expect separate projections.
    getB(ws, p + ".self_attn.q_proj.weight", L.qW, {cfg.hidden, cfg.hidden}, allowSynthetic);
    getB(ws, p + ".self_attn.k_proj.weight", L.kW, {cfg.hidden, cfg.hidden}, allowSynthetic);
    getB(ws, p + ".self_attn.v_proj.weight", L.vW, {cfg.hidden, cfg.hidden}, allowSynthetic);
    getB(ws, p + ".self_attn.out_proj.weight", L.outW, {cfg.hidden, cfg.hidden}, allowSynthetic);
    L.hasBiases = ws.has(p + ".self_attn.q_proj.bias") || !allowSynthetic;
    if (L.hasBiases) {
      getB(ws, p + ".self_attn.q_proj.bias", L.qB, {cfg.hidden}, allowSynthetic);
      getB(ws, p + ".self_attn.k_proj.bias", L.kB, {cfg.hidden}, allowSynthetic);
      getB(ws, p + ".self_attn.v_proj.bias", L.vB, {cfg.hidden}, allowSynthetic);
      getB(ws, p + ".self_attn.out_proj.bias", L.outB, {cfg.hidden}, allowSynthetic);
    }
    getB(ws, p + ".layer_norm2.weight", L.ln2W, {cfg.hidden}, allowSynthetic);
    getB(ws, p + ".layer_norm2.bias", L.ln2B, {cfg.hidden}, allowSynthetic);
    getB(ws, p + ".mlp.fc1.weight", L.fc1W, {cfg.intermediate, cfg.hidden}, allowSynthetic);
    getB(ws, p + ".mlp.fc1.bias", L.fc1B, {cfg.intermediate}, allowSynthetic);
    getB(ws, p + ".mlp.fc2.weight", L.fc2W, {cfg.hidden, cfg.intermediate}, allowSynthetic);
    getB(ws, p + ".mlp.fc2.bias", L.fc2B, {cfg.hidden}, allowSynthetic);
    layers_.push_back(std::move(L));
  }
  std::string finalName;
  if (!cfg_.finalNormPrefix.empty()) {
    finalName = cfg_.finalNormPrefix;
  } else if (prefix.empty()) {
    finalName = "layernorm";
  } else {
    std::string finalPrefix = prefix.substr(0, prefix.rfind(".layers"));
    finalName = finalPrefix + ".final_layer_norm";
  }
  hasFinalBias_ = ws.has(finalName + ".bias") || !allowSynthetic;
  getB(ws, finalName + ".weight", finalW, {cfg.hidden}, allowSynthetic);
  if (hasFinalBias_) getB(ws, finalName + ".bias", finalB, {cfg.hidden}, allowSynthetic);
}

Tensor TransformerEncoder::forward(const Tensor& x) const {
  if (x.ndim() != 3 || x.dim(2) != cfg_.hidden) throw std::runtime_error("TransformerEncoder: bad input");
  Tensor h = x;
  for (auto& L : layers_) {
    Tensor normed = ops::layernorm(h, &L.ln1W, &L.ln1B, -1, cfg_.layerNormEps);
    Tensor q = ops::linear(normed, L.qW, L.hasBiases ? &L.qB : nullptr);
    Tensor k = ops::linear(normed, L.kW, L.hasBiases ? &L.kB : nullptr);
    Tensor v = ops::linear(normed, L.vW, L.hasBiases ? &L.vB : nullptr);
    Tensor attended = ops::attentionWithMask(q, k, v, cfg_.numHeads, cfg_.causalAttention);
    Tensor attnOut = ops::linear(attended, L.outW, L.hasBiases ? &L.outB : nullptr);
    h = ops::add(h, attnOut);
    Tensor normed2 = ops::layernorm(h, &L.ln2W, &L.ln2B, -1, cfg_.layerNormEps);
    Tensor mlp = ops::linear(normed2, L.fc1W, &L.fc1B);
    mlp = cfg_.mlpGeluExact ? ops::gelu(mlp) : ops::silu(mlp);
    mlp = ops::linear(mlp, L.fc2W, &L.fc2B);
    h = ops::add(h, mlp);
  }
  return ops::layernorm(h, &finalW, hasFinalBias_ ? &finalB : nullptr, -1, cfg_.layerNormEps);
}

}  // namespace trellis
