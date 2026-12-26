#include "trellis/dit.h"
#include <cstring>
#include <stdexcept>

namespace trellis {
namespace {
void get(WeightStore& ws, const std::string& n, Tensor& out, std::vector<int64_t> shape, bool syn) {
  if (!ws.getShaped(n, out, shape, syn)) throw std::runtime_error("DiT: cannot load " + n);
}
Tensor sliceRows(const Tensor& t, int64_t start, int64_t count) {
  Tensor out({count, t.dim(1)});
  std::memcpy(out.data.data(), &t.data[(size_t)start * t.dim(1)], sizeof(float) * (size_t)count * t.dim(1));
  return out;
}
}  // namespace

DitFlowModel::DitFlowModel(const DitConfig& cfg, WeightStore& ws, const std::string& prefix, bool allowSynthetic)
    : cfg_(cfg) {
  if (cfg_.intermediate == 0) cfg_.intermediate = 4 * cfg_.hidden;
  int p3 = cfg_.patch * cfg_.patch * cfg_.patch;
  get(ws, prefix + ".input_proj.weight", inProjW_, {cfg_.hidden, cfg_.inChannels * p3}, allowSynthetic);
  get(ws, prefix + ".input_proj.bias", inProjB_, {cfg_.hidden}, allowSynthetic);
  get(ws, prefix + ".time_embed.0.weight", tEmbW_, {cfg_.hidden, 256}, allowSynthetic);
  get(ws, prefix + ".time_embed.0.bias", tEmbB_, {cfg_.hidden}, allowSynthetic);
  get(ws, prefix + ".time_embed.2.weight", tEmb2W_, {4 * cfg_.hidden, cfg_.hidden}, allowSynthetic);
  get(ws, prefix + ".time_embed.2.bias", tEmb2B_, {4 * cfg_.hidden}, allowSynthetic);
  get(ws, prefix + ".cond_proj.weight", condProjW_, {cfg_.hidden, cfg_.condDim}, allowSynthetic);
  get(ws, prefix + ".cond_proj.bias", condProjB_, {cfg_.hidden}, allowSynthetic);
  for (int i = 0; i < cfg_.numLayers; ++i) {
    std::string p = prefix + ".blocks." + std::to_string(i);
    Block b;
    get(ws, p + ".norm1.weight", b.ln1W, {cfg_.hidden}, allowSynthetic);
    get(ws, p + ".norm1.bias", b.ln1B, {cfg_.hidden}, allowSynthetic);
    get(ws, p + ".attn.q_proj.weight", b.qW, {cfg_.hidden, cfg_.hidden}, allowSynthetic);
    get(ws, p + ".attn.q_proj.bias", b.qB, {cfg_.hidden}, allowSynthetic);
    get(ws, p + ".attn.k_proj.weight", b.kW, {cfg_.hidden, cfg_.hidden}, allowSynthetic);
    get(ws, p + ".attn.k_proj.bias", b.kB, {cfg_.hidden}, allowSynthetic);
    get(ws, p + ".attn.v_proj.weight", b.vW, {cfg_.hidden, cfg_.hidden}, allowSynthetic);
    get(ws, p + ".attn.v_proj.bias", b.vB, {cfg_.hidden}, allowSynthetic);
    get(ws, p + ".attn.out_proj.weight", b.outW, {cfg_.hidden, cfg_.hidden}, allowSynthetic);
    get(ws, p + ".attn.out_proj.bias", b.outB, {cfg_.hidden}, allowSynthetic);
    get(ws, p + ".norm2.weight", b.ln2W, {cfg_.hidden}, allowSynthetic);
    get(ws, p + ".norm2.bias", b.ln2B, {cfg_.hidden}, allowSynthetic);
    get(ws, p + ".mlp.fc1.weight", b.fc1W, {cfg_.intermediate, cfg_.hidden}, allowSynthetic);
    get(ws, p + ".mlp.fc1.bias", b.fc1B, {cfg_.intermediate}, allowSynthetic);
    get(ws, p + ".mlp.fc2.weight", b.fc2W, {cfg_.hidden, cfg_.intermediate}, allowSynthetic);
    get(ws, p + ".mlp.fc2.bias", b.fc2B, {cfg_.hidden}, allowSynthetic);
    get(ws, p + ".adaLN_modulation.weight", b.adaW, {6 * cfg_.hidden, cfg_.hidden}, allowSynthetic);
    blocks_.push_back(std::move(b));
  }
  get(ws, prefix + ".final_norm.weight", finalLnW_, {cfg_.hidden}, allowSynthetic);
  get(ws, prefix + ".final_norm.bias", finalLnB_, {cfg_.hidden}, allowSynthetic);
  get(ws, prefix + ".output_proj.weight", outProjW_, {cfg_.inChannels * p3, cfg_.hidden}, allowSynthetic);
  get(ws, prefix + ".output_proj.bias", outProjB_, {cfg_.inChannels * p3}, allowSynthetic);
}

Tensor DitFlowModel::forward(const Tensor& x, float t, const Tensor& cond) const {
  if (x.ndim() != 5) throw std::runtime_error("DiT: input must be [N,C,D,H,W]");
  int64_t N = x.dim(0), C = x.dim(1), D = x.dim(2), H = x.dim(3), W = x.dim(4);
  int p = cfg_.patch;
  if (D % p || H % p || W % p) throw std::runtime_error("DiT: spatial dims must be multiples of patch");
  int64_t gd = D / p, gh = H / p, gw = W / p;
  int64_t T = gd * gh * gw;
  // Patchify: token (gd,gh,gw) <- C*p^3 values in (c, pd, ph, pw) order.
  Tensor tokens({N, T, cfg_.hidden});
  Tensor flat({N * T, C * p * p * p});
  for (int64_t n = 0; n < N; ++n)
    for (int64_t zd = 0; zd < gd; ++zd)
      for (int64_t yh = 0; yh < gh; ++yh)
        for (int64_t xw = 0; xw < gw; ++xw) {
          int64_t tok = (zd * gh + yh) * gw + xw;
          int64_t dst = (n * T + tok) * C * p * p * p;
          int k = 0;
          for (int64_t c = 0; c < C; ++c)
            for (int pd = 0; pd < p; ++pd)
              for (int ph = 0; ph < p; ++ph)
                for (int pw = 0; pw < p; ++pw)
                  flat.data[(size_t)dst + k++] =
                      x.data[(size_t)(((n * C + c) * D + zd * p + pd) * H + yh * p + ph) * W + xw * p + pw];
        }
  Tensor proj = ops::linear(flat, inProjW_, &inProjB_);
  tokens = proj.reshape({N, T, cfg_.hidden});

  // Conditioning vector: timestep embedding + pooled cond.
  Tensor temb = ops::silu(ops::linear(ops::sinusoidalEmbedding(1000.f * t, 256), tEmbW_, &tEmbB_));
  temb = ops::linear(temb, tEmb2W_, &tEmb2B_);  // [1, 4*hidden]
  Tensor condPooled;
  if (cond.ndim() == 3) {
    // Mean over token dim.
    Tensor sum({cond.dim(0), cond.dim(2)});
    for (int64_t n = 0; n < cond.dim(0); ++n)
      for (int64_t tt = 0; tt < cond.dim(1); ++tt)
        for (int64_t d = 0; d < cond.dim(2); ++d) sum.data[(size_t)(n * cond.dim(2) + d)] += cond.data[(size_t)((n * cond.dim(1) + tt) * cond.dim(2) + d)];
    condPooled = ops::mulScalar(sum, 1.f / (float)cond.dim(1));
  } else if (cond.ndim() == 2) {
    condPooled = cond;
  } else {
    throw std::runtime_error("DiT: cond must be [N,T,D] or [N,D]");
  }
  Tensor cEmb = ops::linear(condPooled, condProjW_, &condProjB_);  // [N, hidden]
  // Broadcast: c = t_emb[:hidden] + cond embedding (t_emb is per-sample same).
  Tensor cVec({N, cfg_.hidden});
  for (int64_t n = 0; n < N; ++n)
    for (int d = 0; d < cfg_.hidden; ++d)
      cVec.data[(size_t)(n * cfg_.hidden + d)] = temb.data[(size_t)d] + cEmb.data[(size_t)(n * cfg_.hidden + d)];

  Tensor h = tokens;
  for (auto& b : blocks_) {
    // adaLN modulation from cVec: [N, 6*hidden] -> per-sample shift/scale/gate.
    Tensor mod = ops::linear(cVec, b.adaW);  // no bias (adaLN-Zero style)
    Tensor shift1({N, cfg_.hidden}), scale1({N, cfg_.hidden}), gate1({N, cfg_.hidden});
    Tensor shift2({N, cfg_.hidden}), scale2({N, cfg_.hidden}), gate2({N, cfg_.hidden});
    for (int64_t n = 0; n < N; ++n) {
      auto row = [&](int k) { return &mod.data[(size_t)(n * 6 * cfg_.hidden + k * cfg_.hidden)]; };
      std::memcpy(shift1.data.data() + n * cfg_.hidden, row(0), sizeof(float) * cfg_.hidden);
      std::memcpy(scale1.data.data() + n * cfg_.hidden, row(1), sizeof(float) * cfg_.hidden);
      std::memcpy(gate1.data.data() + n * cfg_.hidden, row(2), sizeof(float) * cfg_.hidden);
      std::memcpy(shift2.data.data() + n * cfg_.hidden, row(3), sizeof(float) * cfg_.hidden);
      std::memcpy(scale2.data.data() + n * cfg_.hidden, row(4), sizeof(float) * cfg_.hidden);
      std::memcpy(gate2.data.data() + n * cfg_.hidden, row(5), sizeof(float) * cfg_.hidden);
    }
    auto modulate = [&](const Tensor& normed, const Tensor& shift, const Tensor& scale) {
      Tensor out = normed;
      for (int64_t n = 0; n < N; ++n)
        for (int64_t tt = 0; tt < T; ++tt)
          for (int d = 0; d < cfg_.hidden; ++d)
            out.data[(size_t)((n * T + tt) * cfg_.hidden + d)] =
                normed.data[(size_t)((n * T + tt) * cfg_.hidden + d)] * (1.f + scale.data[(size_t)(n * cfg_.hidden + d)]) +
                shift.data[(size_t)(n * cfg_.hidden + d)];
      return out;
    };
    auto gate = [&](const Tensor& blockOut, const Tensor& g) {
      Tensor out = blockOut;
      for (int64_t n = 0; n < N; ++n)
        for (int64_t tt = 0; tt < T; ++tt)
          for (int d = 0; d < cfg_.hidden; ++d)
            out.data[(size_t)((n * T + tt) * cfg_.hidden + d)] *= g.data[(size_t)(n * cfg_.hidden + d)];
      return out;
    };
    Tensor normed = modulate(ops::layernorm(h, &b.ln1W, &b.ln1B, -1, cfg_.eps), shift1, scale1);
    Tensor q = ops::linear(normed, b.qW, &b.qB), k = ops::linear(normed, b.kW, &b.kB), v = ops::linear(normed, b.vW, &b.vB);
    Tensor attn = ops::linear(ops::attentionWithMask(q, k, v, cfg_.numHeads, false), b.outW, &b.outB);
    h = ops::add(h, gate(attn, gate1));
    Tensor normed2 = modulate(ops::layernorm(h, &b.ln2W, &b.ln2B, -1, cfg_.eps), shift2, scale2);
    Tensor mlp = ops::linear(ops::silu(ops::linear(normed2, b.fc1W, &b.fc1B)), b.fc2W, &b.fc2B);
    h = ops::add(h, gate(mlp, gate2));
  }
  Tensor normed = ops::layernorm(h, &finalLnW_, &finalLnB_, -1, cfg_.eps);
  Tensor outFlat = ops::linear(normed.reshape({N * T, cfg_.hidden}), outProjW_, &outProjB_);
  // Unpatchify.
  Tensor out(x.shape);
  for (int64_t n = 0; n < N; ++n)
    for (int64_t zd = 0; zd < gd; ++zd)
      for (int64_t yh = 0; yh < gh; ++yh)
        for (int64_t xw = 0; xw < gw; ++xw) {
          int64_t tok = (zd * gh + yh) * gw + xw;
          int64_t src = (n * T + tok) * C * p * p * p;
          int k = 0;
          for (int64_t c = 0; c < C; ++c)
            for (int pd = 0; pd < p; ++pd)
              for (int ph = 0; ph < p; ++ph)
                for (int pw = 0; pw < p; ++pw)
                  out.data[(size_t)(((n * C + c) * D + zd * p + pd) * H + yh * p + ph) * W + xw * p + pw] =
                      outFlat.data[(size_t)src + k++];
        }
  return out;
}

}  // namespace trellis
