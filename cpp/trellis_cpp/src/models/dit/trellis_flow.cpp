#include "trellis/trellis_flow.h"
#include "trellis/blas.h"
#include "trellis/json.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace trellis {
namespace {

TrellisSSFlowConfig normalized(TrellisSSFlowConfig cfg) {
  if (cfg.resolution <= 0 || cfg.inChannels <= 0 || cfg.outChannels <= 0 ||
      cfg.modelChannels <= 0 || cfg.condChannels <= 0 || cfg.numBlocks < 0 ||
      cfg.patchSize <= 0 || cfg.numHeadChannels <= 0)
    throw std::runtime_error("TrellisSSFlow: invalid non-positive config value");
  if (cfg.resolution % cfg.patchSize != 0)
    throw std::runtime_error("TrellisSSFlow: resolution must be divisible by patchSize");
  if (cfg.peMode != "ape")
    throw std::runtime_error("TrellisSSFlow: only pe_mode=ape is implemented; rope is not supported");
  if (cfg.numHeads <= 0) {
    if (cfg.modelChannels % cfg.numHeadChannels != 0)
      throw std::runtime_error("TrellisSSFlow: modelChannels is not divisible by numHeadChannels");
    cfg.numHeads = cfg.modelChannels / cfg.numHeadChannels;
  }
  if (cfg.numHeads <= 0 || cfg.modelChannels % cfg.numHeads != 0)
    throw std::runtime_error("TrellisSSFlow: modelChannels is not divisible by numHeads");
  if (cfg.mlpRatio <= 0.0f)
    throw std::runtime_error("TrellisSSFlow: mlpRatio must be positive");
  return cfg;
}

std::vector<NamedTensorShape> makeMap(const TrellisSSFlowConfig& inputCfg) {
  TrellisSSFlowConfig cfg = normalized(inputCfg);
  const int64_t p3 = (int64_t)cfg.patchSize * cfg.patchSize * cfg.patchSize;
  const int64_t grid = cfg.resolution / cfg.patchSize;
  const int64_t tokens = grid * grid * grid;
  const int64_t channels = cfg.modelChannels;
  const int64_t headDim = channels / cfg.numHeads;
  const int64_t mlpHidden = (int64_t)(channels * cfg.mlpRatio);
  std::vector<NamedTensorShape> out;
  auto add = [&](const std::string& name, std::vector<int64_t> shape) {
    out.push_back({name, std::move(shape)});
  };

  add("input_layer.weight", {channels, cfg.inChannels * p3});
  add("input_layer.bias", {channels});
  add("t_embedder.mlp.0.weight", {channels, 256});
  add("t_embedder.mlp.0.bias", {channels});
  add("t_embedder.mlp.2.weight", {channels, channels});
  add("t_embedder.mlp.2.bias", {channels});
  add("pos_emb", {tokens, channels});
  add("out_layer.weight", {cfg.outChannels * p3, channels});
  add("out_layer.bias", {cfg.outChannels * p3});

  if (cfg.shareMod) {
    add("adaLN_modulation.1.weight", {6 * channels, channels});
    add("adaLN_modulation.1.bias", {6 * channels});
  }

  for (int i = 0; i < cfg.numBlocks; ++i) {
    const std::string p = "blocks." + std::to_string(i);
    if (!cfg.shareMod) {
      add(p + ".adaLN_modulation.1.weight", {6 * channels, channels});
      add(p + ".adaLN_modulation.1.bias", {6 * channels});
    }
    // norm1 and norm3 are non-affine in the upstream block.  norm2 is the
    // affine norm immediately before cross-attention.
    add(p + ".norm2.weight", {channels});
    add(p + ".norm2.bias", {channels});

    add(p + ".self_attn.to_qkv.weight", {3 * channels, channels});
    add(p + ".self_attn.to_qkv.bias", {3 * channels});
    add(p + ".self_attn.to_out.weight", {channels, channels});
    add(p + ".self_attn.to_out.bias", {channels});
    if (cfg.qkRmsNorm) {
      add(p + ".self_attn.q_rms_norm.gamma", {cfg.numHeads, headDim});
      add(p + ".self_attn.k_rms_norm.gamma", {cfg.numHeads, headDim});
    }

    add(p + ".cross_attn.to_q.weight", {channels, channels});
    add(p + ".cross_attn.to_q.bias", {channels});
    add(p + ".cross_attn.to_kv.weight", {2 * channels, cfg.condChannels});
    add(p + ".cross_attn.to_kv.bias", {2 * channels});
    add(p + ".cross_attn.to_out.weight", {channels, channels});
    add(p + ".cross_attn.to_out.bias", {channels});
    if (cfg.qkRmsNormCross) {
      add(p + ".cross_attn.q_rms_norm.gamma", {cfg.numHeads, headDim});
      add(p + ".cross_attn.k_rms_norm.gamma", {cfg.numHeads, headDim});
    }

    add(p + ".mlp.mlp.0.weight", {mlpHidden, channels});
    add(p + ".mlp.mlp.0.bias", {mlpHidden});
    add(p + ".mlp.mlp.2.weight", {channels, mlpHidden});
    add(p + ".mlp.mlp.2.bias", {channels});
  }
  return out;
}

Tensor patchify(const Tensor& x, int patch) {
  if (x.ndim() != 5) throw std::runtime_error("TrellisSSFlow: input must be rank 5");
  const int64_t N = x.dim(0), C = x.dim(1), D = x.dim(2), H = x.dim(3), W = x.dim(4);
  if (D % patch || H % patch || W % patch)
    throw std::runtime_error("TrellisSSFlow: spatial dimensions must be divisible by patchSize");
  const int64_t gd = D / patch, gh = H / patch, gw = W / patch;
  const int64_t tokens = gd * gh * gw;
  const int64_t patchChannels = C * patch * patch * patch;
  Tensor flat({N * tokens, patchChannels});
  for (int64_t n = 0; n < N; ++n)
    for (int64_t zd = 0; zd < gd; ++zd)
      for (int64_t yh = 0; yh < gh; ++yh)
        for (int64_t xw = 0; xw < gw; ++xw) {
          const int64_t token = (zd * gh + yh) * gw + xw;
          int64_t k = 0;
          const int64_t dst = (n * tokens + token) * patchChannels;
          // This is the channel order produced by upstream patchify:
          // (channel, patch_d, patch_h, patch_w), then tokens in (d,h,w).
          for (int64_t c = 0; c < C; ++c)
            for (int64_t pd = 0; pd < patch; ++pd)
              for (int64_t ph = 0; ph < patch; ++ph)
                for (int64_t pw = 0; pw < patch; ++pw)
                  flat.data[(size_t)dst + (size_t)k++] =
                      x.data[(size_t)(((n * C + c) * D + zd * patch + pd) * H +
                                      yh * patch + ph) * W + xw * patch + pw];
        }
  return flat;
}

Tensor unpatchify(const Tensor& flat, int64_t N, int64_t outChannels, int64_t resolution,
                  int patch) {
  const int64_t p3 = patch * patch * patch;
  const int64_t grid = resolution / patch;
  const int64_t tokens = grid * grid * grid;
  const int64_t patchChannels = outChannels * p3;
  if (flat.ndim() != 2 || flat.dim(0) != N * tokens || flat.dim(1) != patchChannels)
    throw std::runtime_error("TrellisSSFlow: invalid flat output from out_layer");
  Tensor out({N, outChannels, resolution, resolution, resolution});
  for (int64_t n = 0; n < N; ++n)
    for (int64_t zd = 0; zd < grid; ++zd)
      for (int64_t yh = 0; yh < grid; ++yh)
        for (int64_t xw = 0; xw < grid; ++xw) {
          const int64_t token = (zd * grid + yh) * grid + xw;
          const int64_t src = (n * tokens + token) * patchChannels;
          int64_t k = 0;
          for (int64_t c = 0; c < outChannels; ++c)
            for (int64_t pd = 0; pd < patch; ++pd)
              for (int64_t ph = 0; ph < patch; ++ph)
                for (int64_t pw = 0; pw < patch; ++pw)
                  out.data[(size_t)(((n * outChannels + c) * resolution + zd * patch + pd) *
                                    resolution + yh * patch + ph) * resolution + xw * patch + pw] =
                      flat.data[(size_t)src + (size_t)k++];
        }
  return out;
}

// TRELLIS uses cat([cos(args), sin(args)]), unlike the interleaved sin/cos
// embedding in the older demo DitFlowModel.
Tensor trellisTimestepEmbedding(float t, int dim) {
  Tensor out({1, dim});
  const int half = dim / 2;
  for (int i = 0; i < half; ++i) {
    const float freq = (float)std::exp(-std::log(10000.0) * (double)i / (double)half);
    const float arg = t * freq;
    out.data[(size_t)i] = (float)std::cos(arg);
    out.data[(size_t)(half + i)] = (float)std::sin(arg);
  }
  if (dim & 1) out.data[(size_t)(dim - 1)] = 0.0f;
  return out;
}

Tensor geluTanh(const Tensor& x) {
  Tensor out(x.shape);
  const float c = 0.7978845608028654f;  // sqrt(2/pi)
  for (size_t i = 0; i < x.data.size(); ++i) {
    const float v = x.data[i];
    out.data[i] = 0.5f * v * (1.0f + std::tanh(c * (v + 0.044715f * v * v * v)));
  }
  return out;
}

Tensor rmsNormHeads(const Tensor& x, const Tensor& gamma, int heads, int headDim) {
  if (x.ndim() != 3 || x.dim(2) != heads * headDim ||
      gamma.numel() != (int64_t)heads * headDim)
    throw std::runtime_error("TrellisSSFlow: invalid RMS-norm shapes");
  Tensor out(x.shape);
  const int64_t B = x.dim(0), L = x.dim(1), D = x.dim(2);
  const double scale = std::sqrt((double)headDim);
  for (int64_t b = 0; b < B; ++b)
    for (int64_t l = 0; l < L; ++l)
      for (int h = 0; h < heads; ++h) {
        double norm = 0.0;
        for (int d = 0; d < headDim; ++d) {
          const float v = x.data[(size_t)((b * L + l) * D + h * headDim + d)];
          norm += (double)v * v;
        }
        norm = std::sqrt(norm);
        const double denom = std::max(norm, 1e-12);  // torch.nn.functional.normalize eps
        for (int d = 0; d < headDim; ++d) {
          const size_t off = (size_t)((b * L + l) * D + h * headDim + d);
          const double g = gamma.data[(size_t)(h * headDim + d)];
          out.data[off] = (float)((double)x.data[off] / denom * g * scale);
        }
      }
  return out;
}

// q/k/v use [B,L,D] with heads contiguous in D.  k and v may have a
// different token count for cross-attention.  Keeping only one score row at
// a time avoids a [B,H,L,L] temporary for the 4096-token real checkpoint.
Tensor denseAttention(const Tensor& q, const Tensor& k, const Tensor& v, int heads) {
  if (q.ndim() != 3 || k.ndim() != 3 || v.ndim() != 3 ||
      q.dim(0) != k.dim(0) || q.dim(0) != v.dim(0) ||
      k.dim(1) != v.dim(1) || q.dim(2) != k.dim(2) ||
      q.dim(2) != v.dim(2) || q.dim(2) % heads != 0 || k.dim(1) <= 0)
    throw std::runtime_error("TrellisSSFlow: invalid attention shapes");
  const int64_t B = q.dim(0), L = q.dim(1), Lk = k.dim(1), D = q.dim(2);
  const int headDim = (int)(D / heads);
  const float scale = 1.0f / std::sqrt((float)headDim);
  Tensor out(q.shape);

  if (nativeBlasReady()) {
    // Each head is a pair of large GEMMs.  Materializing one head at a time
    // bounds temporary memory while letting OpenBLAS use all CPU cores.
    bool ok = true;
    for (int64_t b = 0; b < B && ok; ++b) {
      for (int h = 0; h < heads && ok; ++h) {
        Tensor qh({L, headDim}), khT({headDim, Lk}), vh({Lk, headDim});
        for (int64_t i = 0; i < L; ++i)
          for (int d = 0; d < headDim; ++d)
            qh.data[(size_t)(i * headDim + d)] =
                q.data[(size_t)((b * L + i) * D + h * headDim + d)];
        for (int64_t j = 0; j < Lk; ++j)
          for (int d = 0; d < headDim; ++d) {
            khT.data[(size_t)(d * Lk + j)] =
                k.data[(size_t)((b * Lk + j) * D + h * headDim + d)];
            vh.data[(size_t)(j * headDim + d)] =
                v.data[(size_t)((b * Lk + j) * D + h * headDim + d)];
          }
        Tensor scores, attendedHead;
        if (!nativeBlasMatmul(qh, khT, scores)) { ok = false; break; }
        for (int64_t i = 0; i < L; ++i) {
          float* row = scores.data.data() + i * Lk;
          float maximum = -std::numeric_limits<float>::infinity();
          for (int64_t j = 0; j < Lk; ++j) {
            row[j] *= scale;
            maximum = std::max(maximum, row[j]);
          }
          float sum = 0.f;
          for (int64_t j = 0; j < Lk; ++j) {
            row[j] = std::exp(row[j] - maximum);
            sum += row[j];
          }
          for (int64_t j = 0; j < Lk; ++j) row[j] /= sum;
        }
        if (!nativeBlasMatmul(scores, vh, attendedHead)) { ok = false; break; }
        for (int64_t i = 0; i < L; ++i)
          for (int d = 0; d < headDim; ++d)
            out.data[(size_t)((b * L + i) * D + h * headDim + d)] =
                attendedHead.data[(size_t)(i * headDim + d)];
      }
    }
    if (ok) return out;
    out = Tensor(q.shape);
  }

  std::vector<float> scores((size_t)Lk);
  for (int64_t b = 0; b < B; ++b)
    for (int h = 0; h < heads; ++h)
      for (int64_t i = 0; i < L; ++i) {
        float maximum = -std::numeric_limits<float>::infinity();
        for (int64_t j = 0; j < Lk; ++j) {
          float dot = 0.0f;
          for (int d = 0; d < headDim; ++d) {
            const size_t qo = (size_t)((b * L + i) * D + h * headDim + d);
            const size_t ko = (size_t)((b * Lk + j) * D + h * headDim + d);
            dot += q.data[qo] * k.data[ko];
          }
          const float score = dot * scale;
          scores[(size_t)j] = score;
          maximum = std::max(maximum, score);
        }
        float sum = 0.0f;
        for (int64_t j = 0; j < Lk; ++j) {
          const float e = std::exp(scores[(size_t)j] - maximum);
          scores[(size_t)j] = e;
          sum += e;
        }
        for (int64_t j = 0; j < Lk; ++j) scores[(size_t)j] /= sum;
        for (int d = 0; d < headDim; ++d) {
          float acc = 0.0f;
          for (int64_t j = 0; j < Lk; ++j)
            acc += scores[(size_t)j] * v.data[(size_t)((b * Lk + j) * D + h * headDim + d)];
          out.data[(size_t)((b * L + i) * D + h * headDim + d)] = acc;
        }
      }
  return out;
}

Tensor modulate(const Tensor& x, const Tensor& mod, int64_t N, int64_t tokens,
                int64_t channels, int shiftPart, int scalePart) {
  Tensor out(x.shape);
  for (int64_t n = 0; n < N; ++n)
    for (int64_t l = 0; l < tokens; ++l)
      for (int64_t d = 0; d < channels; ++d) {
        const size_t off = (size_t)((n * tokens + l) * channels + d);
        const size_t mo = (size_t)(n * 6 * channels + shiftPart * channels + d);
        const size_t so = (size_t)(n * 6 * channels + scalePart * channels + d);
        out.data[off] = x.data[off] * (1.0f + mod.data[so]) + mod.data[mo];
      }
  return out;
}

Tensor gate(const Tensor& x, const Tensor& mod, int64_t N, int64_t tokens,
            int64_t channels, int part) {
  Tensor out(x.shape);
  for (int64_t n = 0; n < N; ++n)
    for (int64_t l = 0; l < tokens; ++l)
      for (int64_t d = 0; d < channels; ++d) {
        const size_t off = (size_t)((n * tokens + l) * channels + d);
        out.data[off] = x.data[off] * mod.data[(size_t)(n * 6 * channels + part * channels + d)];
      }
  return out;
}

Tensor addResidual(const Tensor& x, const Tensor& y) {
  if (x.shape != y.shape) throw std::runtime_error("TrellisSSFlow: residual shape mismatch");
  Tensor out(x.shape);
  for (size_t i = 0; i < x.data.size(); ++i) out.data[i] = x.data[i] + y.data[i];
  return out;
}

}  // namespace

bool loadTrellisSSFlowConfig(const std::string& path, TrellisSSFlowConfig& out,
                             std::string* error) {
  std::ifstream in(path);
  if (!in) {
    if (error) *error = "cannot open SS flow config: " + path;
    return false;
  }
  std::stringstream ss;
  ss << in.rdbuf();
  Json root;
  std::string jerr;
  if (!parseJson(ss.str(), root, &jerr) || !root.isObject()) {
    if (error) *error = "bad SS flow config JSON: " + jerr;
    return false;
  }
  const std::string name = root.getString("name", "");
  if (!name.empty() && name != "SparseStructureFlowModel") {
    if (error) *error = "config is for " + name + ", not SparseStructureFlowModel";
    return false;
  }
  const Json* args = root.find("args");
  if (!args || !args->isObject()) args = &root;
  out.resolution = (int)args->getInt("resolution", out.resolution);
  out.inChannels = (int)args->getInt("in_channels", out.inChannels);
  out.outChannels = (int)args->getInt("out_channels", out.outChannels);
  out.modelChannels = (int)args->getInt("model_channels", out.modelChannels);
  out.condChannels = (int)args->getInt("cond_channels", out.condChannels);
  out.numBlocks = (int)args->getInt("num_blocks", out.numBlocks);
  out.numHeads = (int)args->getInt("num_heads", out.numHeads);
  out.numHeadChannels = (int)args->getInt("num_head_channels", out.numHeadChannels);
  out.mlpRatio = (float)args->getNum("mlp_ratio", out.mlpRatio);
  out.patchSize = (int)args->getInt("patch_size", out.patchSize);
  out.peMode = args->getString("pe_mode", out.peMode);
  out.qkRmsNorm = args->getBool("qk_rms_norm", out.qkRmsNorm);
  out.qkRmsNormCross = args->getBool("qk_rms_norm_cross", out.qkRmsNormCross);
  out.shareMod = args->getBool("share_mod", out.shareMod);
  try {
    out = normalized(out);
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return false;
  }
  return true;
}

std::vector<NamedTensorShape> trellisSSFlowTensorMap(const TrellisSSFlowConfig& cfg) {
  return makeMap(cfg);
}

bool validateTrellisSSFlowWeights(const TrellisSSFlowConfig& cfg, WeightStore& ws,
                                  std::string* error) {
  try {
    for (const auto& entry : makeMap(cfg)) {
      const SafeTensorInfo* info = ws.findInfo(entry.name);
      if (!info) {
        if (error) *error = "missing tensor: " + entry.name;
        return false;
      }
      if (info->shape != entry.shape) {
        if (error) *error = "shape mismatch for " + entry.name + ": checkpoint has " +
                            std::to_string(info->shape.size()) + "D, expected " +
                            std::to_string(entry.shape.size()) + "D";
        return false;
      }
    }
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return false;
  }
  return true;
}

TrellisSSFlowModel::TrellisSSFlowModel(const TrellisSSFlowConfig& inputCfg, WeightStore& ws,
                                       bool allowSynthetic)
    : cfg_(normalized(inputCfg)) {
  for (const auto& entry : makeMap(cfg_)) {
    Tensor value;
    if (!ws.getShaped(entry.name, value, entry.shape, allowSynthetic))
      throw std::runtime_error("TrellisSSFlow: missing or mismatched tensor: " + entry.name);
    weights_.emplace(entry.name, std::move(value));
  }
}

const Tensor& TrellisSSFlowModel::weight(const std::string& name) const {
  auto it = weights_.find(name);
  if (it == weights_.end()) throw std::runtime_error("TrellisSSFlow: internal weight missing: " + name);
  return it->second;
}

Tensor TrellisSSFlowModel::forward(const Tensor& x, float t, const Tensor& cond) const {
  if (x.ndim() != 5 || x.dim(0) <= 0 || x.dim(1) != cfg_.inChannels ||
      x.dim(2) != cfg_.resolution || x.dim(3) != cfg_.resolution ||
      x.dim(4) != cfg_.resolution)
    throw std::runtime_error("TrellisSSFlow: x must be [N,inChannels,resolution,resolution,resolution]");
  const int64_t N = x.dim(0);
  const int64_t C = cfg_.modelChannels;
  const int64_t grid = cfg_.resolution / cfg_.patchSize;
  const int64_t tokens = grid * grid * grid;
  const int64_t heads = cfg_.numHeads;
  const int64_t headDim = C / heads;

  Tensor context;
  if (cond.ndim() == 2 && cond.dim(0) == N && cond.dim(1) == cfg_.condChannels) {
    context = cond.reshape({N, 1, cfg_.condChannels});
  } else if (cond.ndim() == 3 && cond.dim(0) == N && cond.dim(2) == cfg_.condChannels) {
    context = cond;
  } else {
    throw std::runtime_error("TrellisSSFlow: cond must be [N,contextTokens,condChannels]");
  }
  const int64_t contextTokens = context.dim(1);
  if (contextTokens <= 0) throw std::runtime_error("TrellisSSFlow: cond has no context tokens");

  Tensor flat = patchify(x, cfg_.patchSize);
  Tensor h = ops::linear(flat, weight("input_layer.weight"), &weight("input_layer.bias"))
                 .reshape({N, tokens, C});
  const Tensor& pos = weight("pos_emb");
  for (int64_t n = 0; n < N; ++n)
    for (int64_t l = 0; l < tokens; ++l)
      for (int64_t d = 0; d < C; ++d)
        h.data[(size_t)((n * tokens + l) * C + d)] += pos.data[(size_t)(l * C + d)];

  Tensor tEmb = ops::silu(ops::linear(trellisTimestepEmbedding(1000.0f * t, 256),
                                      weight("t_embedder.mlp.0.weight"),
                                      &weight("t_embedder.mlp.0.bias")));
  tEmb = ops::linear(tEmb, weight("t_embedder.mlp.2.weight"), &weight("t_embedder.mlp.2.bias"));
  // The public API has one scalar timestep; replicate it for a batched input.
  Tensor tBatch({N, C});
  for (int64_t n = 0; n < N; ++n)
    std::memcpy(tBatch.data.data() + n * C, tEmb.data.data(), sizeof(float) * (size_t)C);

  Tensor sharedMod;
  if (cfg_.shareMod)
    sharedMod = ops::linear(ops::silu(tBatch), weight("adaLN_modulation.1.weight"),
                            &weight("adaLN_modulation.1.bias"));

  for (int i = 0; i < cfg_.numBlocks; ++i) {
    const std::string p = "blocks." + std::to_string(i);
    Tensor mod;
    if (cfg_.shareMod) {
      mod = sharedMod;
    } else {
      mod = ops::linear(ops::silu(tBatch), weight(p + ".adaLN_modulation.1.weight"),
                        &weight(p + ".adaLN_modulation.1.bias"));
    }

    Tensor normed = ops::layernorm(h, nullptr, nullptr, -1, 1e-6f);
    normed = modulate(normed, mod, N, tokens, C, 0, 1);

    // Self-attention: to_qkv is [N,L,3,H,headDim] after reshaping.
    Tensor qkv = ops::linear(normed, weight(p + ".self_attn.to_qkv.weight"),
                             &weight(p + ".self_attn.to_qkv.bias"));
    Tensor q({N, tokens, C}), k({N, tokens, C}), v({N, tokens, C});
    for (int64_t n = 0; n < N; ++n)
      for (int64_t l = 0; l < tokens; ++l)
        for (int kind = 0; kind < 3; ++kind)
          for (int64_t hd = 0; hd < heads; ++hd)
            for (int64_t d = 0; d < headDim; ++d) {
              const size_t src = (size_t)((n * tokens + l) * 3 * C +
                                          (kind * heads + hd) * headDim + d);
              const size_t dst = (size_t)((n * tokens + l) * C + hd * headDim + d);
              if (kind == 0) q.data[dst] = qkv.data[src];
              else if (kind == 1) k.data[dst] = qkv.data[src];
              else v.data[dst] = qkv.data[src];
            }
    if (cfg_.qkRmsNorm) {
      q = rmsNormHeads(q, weight(p + ".self_attn.q_rms_norm.gamma"), (int)heads, (int)headDim);
      k = rmsNormHeads(k, weight(p + ".self_attn.k_rms_norm.gamma"), (int)heads, (int)headDim);
    }
    Tensor attended = denseAttention(q, k, v, (int)heads);
    attended = ops::linear(attended, weight(p + ".self_attn.to_out.weight"),
                           &weight(p + ".self_attn.to_out.bias"));
    h = addResidual(h, gate(attended, mod, N, tokens, C, 2));

    // Cross-attention has an affine norm2 and no residual gate.
    normed = ops::layernorm(h, &weight(p + ".norm2.weight"), &weight(p + ".norm2.bias"),
                            -1, 1e-6f);
    Tensor cq = ops::linear(normed, weight(p + ".cross_attn.to_q.weight"),
                            &weight(p + ".cross_attn.to_q.bias"));
    Tensor ckv = ops::linear(context, weight(p + ".cross_attn.to_kv.weight"),
                             &weight(p + ".cross_attn.to_kv.bias"));
    Tensor ck({N, contextTokens, C}), cv({N, contextTokens, C});
    for (int64_t n = 0; n < N; ++n)
      for (int64_t l = 0; l < contextTokens; ++l)
        for (int kind = 0; kind < 2; ++kind)
          for (int64_t hd = 0; hd < heads; ++hd)
            for (int64_t d = 0; d < headDim; ++d) {
              const size_t src = (size_t)((n * contextTokens + l) * 2 * C +
                                          (kind * heads + hd) * headDim + d);
              const size_t dst = (size_t)((n * contextTokens + l) * C + hd * headDim + d);
              if (kind == 0) ck.data[dst] = ckv.data[src];
              else cv.data[dst] = ckv.data[src];
            }
    if (cfg_.qkRmsNormCross) {
      cq = rmsNormHeads(cq, weight(p + ".cross_attn.q_rms_norm.gamma"), (int)heads, (int)headDim);
      ck = rmsNormHeads(ck, weight(p + ".cross_attn.k_rms_norm.gamma"), (int)heads, (int)headDim);
    }
    attended = denseAttention(cq, ck, cv, (int)heads);
    attended = ops::linear(attended, weight(p + ".cross_attn.to_out.weight"),
                           &weight(p + ".cross_attn.to_out.bias"));
    h = addResidual(h, attended);

    normed = ops::layernorm(h, nullptr, nullptr, -1, 1e-6f);
    normed = modulate(normed, mod, N, tokens, C, 3, 4);
    Tensor mlp = ops::linear(normed, weight(p + ".mlp.mlp.0.weight"),
                             &weight(p + ".mlp.mlp.0.bias"));
    mlp = geluTanh(mlp);
    mlp = ops::linear(mlp, weight(p + ".mlp.mlp.2.weight"), &weight(p + ".mlp.mlp.2.bias"));
    h = addResidual(h, gate(mlp, mod, N, tokens, C, 5));
  }

  // Upstream final F.layer_norm has no affine parameters and uses the
  // default PyTorch epsilon (1e-5), rather than the block norm epsilon.
  h = ops::layernorm(h, nullptr, nullptr, -1, 1e-5f);
  Tensor outFlat = ops::linear(h.reshape({N * tokens, C}), weight("out_layer.weight"),
                               &weight("out_layer.bias"));
  return unpatchify(outFlat, N, cfg_.outChannels, cfg_.resolution, cfg_.patchSize);
}

}  // namespace trellis
