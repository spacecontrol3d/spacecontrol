#include "trellis/slat_flow.h"
#include "trellis/json.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace trellis {
namespace {

TrellisSLatFlowConfig normalizedSlat(TrellisSLatFlowConfig cfg) {
  if (cfg.resolution <= 0 || cfg.inChannels <= 0 || cfg.outChannels <= 0 ||
      cfg.modelChannels <= 0 || cfg.condChannels <= 0 || cfg.numBlocks < 0 ||
      cfg.patchSize <= 0 || cfg.numHeadChannels <= 0 || cfg.numIoResBlocks <= 0)
    throw std::runtime_error("TrellisSLatFlow: invalid config");
  if (cfg.peMode != "ape") throw std::runtime_error("TrellisSLatFlow: only pe_mode=ape is supported");
  if (cfg.patchSize != 2 && !cfg.ioBlockChannels.empty())
    throw std::runtime_error("TrellisSLatFlow: sparse IO currently requires patch_size=2");
  if (cfg.ioBlockChannels.size() > 1)
    throw std::runtime_error("TrellisSLatFlow: multi-stage IO is not implemented; refusing approximation");
  for (int c : cfg.ioBlockChannels) if (c <= 0) throw std::runtime_error("TrellisSLatFlow: invalid IO channels");
  if (cfg.numHeads <= 0) {
    if (cfg.modelChannels % cfg.numHeadChannels != 0)
      throw std::runtime_error("TrellisSLatFlow: invalid head count");
    cfg.numHeads = cfg.modelChannels / cfg.numHeadChannels;
  }
  if (cfg.numHeads <= 0 || cfg.modelChannels % cfg.numHeads != 0)
    throw std::runtime_error("TrellisSLatFlow: modelChannels must be divisible by numHeads");
  if (cfg.mlpRatio <= 0.f) throw std::runtime_error("TrellisSLatFlow: invalid mlpRatio");
  return cfg;
}

const Json* requiredObject(const Json& root, const std::string& key) {
  const Json* p = root.find(key);
  if (!p || !p->isObject()) throw std::runtime_error("missing object '" + key + "'");
  return p;
}
int requiredInt(const Json& obj, const std::string& key) {
  const Json* p = obj.find(key);
  if (!p || !p->isNum()) throw std::runtime_error("missing numeric field '" + key + "'");
  return (int)p->asInt();
}
std::vector<int> requiredIntArray(const Json& obj, const std::string& key) {
  const Json* p = obj.find(key);
  if (!p || !p->isArray()) throw std::runtime_error("missing array field '" + key + "'");
  std::vector<int> out;
  for (const auto& v : p->asArray()) {
    if (!v.isNum()) throw std::runtime_error("non-numeric IO channel entry");
    out.push_back((int)v.asInt());
  }
  return out;
}

void addLinearMap(std::vector<NamedTensorShape>& out, const std::string& p, int outC, int inC) {
  out.push_back({p + ".weight", {(int64_t)outC, (int64_t)inC}});
  out.push_back({p + ".bias", {(int64_t)outC}});
}

void addSparseResBlockMap(std::vector<NamedTensorShape>& out, const std::string& p,
                          int inC, int embC, int outC) {
  out.push_back({p + ".norm1.weight", {(int64_t)inC}});
  out.push_back({p + ".norm1.bias", {(int64_t)inC}});
  out.push_back({p + ".conv1.conv.weight", {(int64_t)outC, 3, 3, 3, (int64_t)inC}});
  out.push_back({p + ".conv1.conv.bias", {(int64_t)outC}});
  out.push_back({p + ".conv2.conv.weight", {(int64_t)outC, 3, 3, 3, (int64_t)outC}});
  out.push_back({p + ".conv2.conv.bias", {(int64_t)outC}});
  addLinearMap(out, p + ".emb_layers.1", 2 * outC, embC);
  if (inC != outC) addLinearMap(out, p + ".skip_connection", outC, inC);
}

void addTransformerMap(std::vector<NamedTensorShape>& out, const std::string& p,
                       const TrellisSLatFlowConfig& cfg) {
  const int C = cfg.modelChannels, H = cfg.numHeads, hd = C / H;
  const int mlp = (int)(C * cfg.mlpRatio);
  if (!cfg.shareMod) addLinearMap(out, p + ".adaLN_modulation.1", 6 * C, C);
  out.push_back({p + ".norm2.weight", {(int64_t)C}});
  out.push_back({p + ".norm2.bias", {(int64_t)C}});
  addLinearMap(out, p + ".self_attn.to_qkv", 3 * C, C);
  addLinearMap(out, p + ".self_attn.to_out", C, C);
  if (cfg.qkRmsNorm) {
    out.push_back({p + ".self_attn.q_rms_norm.gamma", {(int64_t)H, hd}});
    out.push_back({p + ".self_attn.k_rms_norm.gamma", {(int64_t)H, hd}});
  }
  addLinearMap(out, p + ".cross_attn.to_q", C, C);
  addLinearMap(out, p + ".cross_attn.to_kv", 2 * C, cfg.condChannels);
  addLinearMap(out, p + ".cross_attn.to_out", C, C);
  if (cfg.qkRmsNormCross) {
    out.push_back({p + ".cross_attn.q_rms_norm.gamma", {(int64_t)H, hd}});
    out.push_back({p + ".cross_attn.k_rms_norm.gamma", {(int64_t)H, hd}});
  }
  addLinearMap(out, p + ".mlp.mlp.0", mlp, C);
  addLinearMap(out, p + ".mlp.mlp.2", C, mlp);
}

std::vector<NamedTensorShape> makeSlatMap(const TrellisSLatFlowConfig& input) {
  TrellisSLatFlowConfig cfg = normalizedSlat(input);
  std::vector<NamedTensorShape> out;
  const int inputC = cfg.ioBlockChannels.empty() ? cfg.modelChannels : cfg.ioBlockChannels[0];
  addLinearMap(out, "input_layer", inputC, cfg.inChannels);
  addLinearMap(out, "t_embedder.mlp.0", cfg.modelChannels, 256);
  addLinearMap(out, "t_embedder.mlp.2", cfg.modelChannels, cfg.modelChannels);
  if (cfg.shareMod) addLinearMap(out, "adaLN_modulation.1", 6 * cfg.modelChannels, cfg.modelChannels);

  if (!cfg.ioBlockChannels.empty()) {
    int index = 0;
    for (size_t stage = 0; stage < cfg.ioBlockChannels.size(); ++stage) {
      const int ch = cfg.ioBlockChannels[stage];
      const int next = stage + 1 < cfg.ioBlockChannels.size() ? cfg.ioBlockChannels[stage + 1] : cfg.modelChannels;
      for (int r = 0; r < cfg.numIoResBlocks - 1; ++r)
        addSparseResBlockMap(out, "input_blocks." + std::to_string(index++), ch, cfg.modelChannels, ch);
      addSparseResBlockMap(out, "input_blocks." + std::to_string(index++), ch, cfg.modelChannels, next);
    }
  }
  for (int i = 0; i < cfg.numBlocks; ++i)
    addTransformerMap(out, "blocks." + std::to_string(i), cfg);

  if (!cfg.ioBlockChannels.empty()) {
    std::vector<int> reversed = cfg.ioBlockChannels;
    std::reverse(reversed.begin(), reversed.end());
    std::vector<int> previous{cfg.modelChannels};
    for (int i = (int)cfg.ioBlockChannels.size() - 1; i >= 1; --i) previous.push_back(cfg.ioBlockChannels[i]);
    int index = 0;
    for (size_t stage = 0; stage < reversed.size(); ++stage) {
      const int ch = reversed[stage], prev = previous[stage];
      const int in = cfg.useSkipConnection ? prev * 2 : prev;
      addSparseResBlockMap(out, "out_blocks." + std::to_string(index++), in, cfg.modelChannels, ch);
      for (int r = 0; r < cfg.numIoResBlocks - 1; ++r) {
        const int skipIn = cfg.useSkipConnection ? ch * 2 : ch;
        addSparseResBlockMap(out, "out_blocks." + std::to_string(index++), skipIn, cfg.modelChannels, ch);
      }
    }
  }
  addLinearMap(out, "out_layer", cfg.outChannels, inputC);
  return out;
}

Tensor timestepEmbedding(float t, int dim) {
  Tensor out({1, dim});
  const int half = dim / 2;
  for (int i = 0; i < half; ++i) {
    const float freq = (float)std::exp(-std::log(10000.0) * (double)i / (double)half);
    const float arg = t * freq;
    out.data[i] = std::cos(arg);
    out.data[half + i] = std::sin(arg);
  }
  if (dim & 1) out.data[dim - 1] = 0.f;
  return out;
}

Tensor modulate(const Tensor& x, const Tensor& mod, int shiftPart, int scalePart) {
  if (mod.ndim() != 2 || mod.dim(0) != 1 || x.ndim() != 2 || mod.dim(1) != 6 * x.dim(1))
    throw std::runtime_error("TrellisSLatFlow: modulation shape mismatch");
  Tensor out(x.shape);
  const int64_t T = x.dim(0), C = x.dim(1);
  for (int64_t i = 0; i < T; ++i)
    for (int64_t c = 0; c < C; ++c) {
      const float shift = mod.data[shiftPart * C + c], scale = mod.data[scalePart * C + c];
      out.data[(size_t)(i * C + c)] = x.data[(size_t)(i * C + c)] * (1.f + scale) + shift;
    }
  return out;
}

Tensor gate(const Tensor& x, const Tensor& mod, int part) {
  Tensor out(x.shape);
  const int64_t T = x.dim(0), C = x.dim(1);
  for (int64_t i = 0; i < T * C; ++i)
    out.data[(size_t)i] = x.data[(size_t)i] * mod.data[(size_t)(part * C + i % C)];
  return out;
}

Tensor add(const Tensor& a, const Tensor& b) {
  if (a.shape != b.shape) throw std::runtime_error("TrellisSLatFlow: residual shape mismatch");
  Tensor out(a.shape);
  for (size_t i = 0; i < a.data.size(); ++i) out.data[i] = a.data[i] + b.data[i];
  return out;
}

Tensor concatenate(const Tensor& a, const Tensor& b) {
  if (a.ndim() != 2 || b.ndim() != 2 || a.dim(0) != b.dim(0))
    throw std::runtime_error("TrellisSLatFlow: skip feature shape mismatch");
  Tensor out({a.dim(0), a.dim(1) + b.dim(1)});
  for (int64_t i = 0; i < a.dim(0); ++i) {
    std::memcpy(out.data.data() + i * out.dim(1), a.data.data() + i * a.dim(1), sizeof(float) * a.dim(1));
    std::memcpy(out.data.data() + i * out.dim(1) + a.dim(1), b.data.data() + i * b.dim(1), sizeof(float) * b.dim(1));
  }
  return out;
}

Tensor asContext(const Tensor& cond) {
  if (cond.ndim() == 2) return cond;
  if (cond.ndim() == 3 && cond.dim(0) == 1) return cond.reshape({cond.dim(1), cond.dim(2)});
  throw std::runtime_error("TrellisSLatFlow: cond must be [tokens,channels] or [1,tokens,channels]");
}

}  // namespace

bool loadTrellisSLatFlowConfig(const std::string& path, TrellisSLatFlowConfig& out,
                               std::string* error) {
  try {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path);
    std::stringstream ss; ss << in.rdbuf();
    Json root; std::string jerr;
    if (!parseJson(ss.str(), root, &jerr)) throw std::runtime_error(jerr);
    if (root.getString("name") != "SLatFlowModel") throw std::runtime_error("sidecar name must be SLatFlowModel");
    const Json* args = requiredObject(root, "args");
    TrellisSLatFlowConfig cfg;
    cfg.resolution = requiredInt(*args, "resolution");
    cfg.inChannels = requiredInt(*args, "in_channels");
    cfg.outChannels = requiredInt(*args, "out_channels");
    cfg.modelChannels = requiredInt(*args, "model_channels");
    cfg.condChannels = requiredInt(*args, "cond_channels");
    cfg.numBlocks = requiredInt(*args, "num_blocks");
    cfg.numHeads = args->getInt("num_heads", 0);
    cfg.numHeadChannels = args->getInt("num_head_channels", 64);
    cfg.mlpRatio = (float)args->getNum("mlp_ratio", 4.0);
    cfg.patchSize = requiredInt(*args, "patch_size");
    cfg.numIoResBlocks = args->getInt("num_io_res_blocks", 2);
    if (args->find("io_block_channels")) cfg.ioBlockChannels = requiredIntArray(*args, "io_block_channels");
    else cfg.ioBlockChannels.clear();
    cfg.peMode = args->getString("pe_mode", "ape");
    cfg.useSkipConnection = args->getBool("use_skip_connection", true);
    cfg.shareMod = args->getBool("share_mod", false);
    cfg.qkRmsNorm = args->getBool("qk_rms_norm", false);
    cfg.qkRmsNormCross = args->getBool("qk_rms_norm_cross", false);
    cfg.useFp16 = args->getBool("use_fp16", false);
    out = normalizedSlat(cfg);
    return true;
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return false;
  }
}

std::vector<NamedTensorShape> trellisSLatFlowTensorMap(const TrellisSLatFlowConfig& cfg) {
  return makeSlatMap(cfg);
}

bool validateTrellisSLatFlowWeights(const TrellisSLatFlowConfig& cfg, WeightStore& ws,
                                    std::string* error) {
  try {
    for (const auto& entry : makeSlatMap(cfg)) {
      const SafeTensorInfo* info = ws.findInfo(entry.name);
      if (!info) { if (error) *error = "missing tensor: " + entry.name; return false; }
      if (info->shape != entry.shape) { if (error) *error = "shape mismatch for " + entry.name; return false; }
      if (info->dtype == DType::UNKNOWN) { if (error) *error = "unsupported dtype for " + entry.name; return false; }
    }
    return true;
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return false;
  }
}

TrellisSLatFlowModel::TrellisSLatFlowModel(const TrellisSLatFlowConfig& input, WeightStore& ws,
                                           bool allowSynthetic)
    : cfg_(normalizedSlat(input)) {
  for (const auto& entry : makeSlatMap(cfg_)) {
    Tensor value;
    if (!ws.getShaped(entry.name, value, entry.shape, allowSynthetic))
      throw std::runtime_error("TrellisSLatFlow: missing or mismatched tensor: " + entry.name);
    weights_.emplace(entry.name, std::move(value));
  }
}

const Tensor& TrellisSLatFlowModel::weight(const std::string& name) const {
  auto it = weights_.find(name);
  if (it == weights_.end()) throw std::runtime_error("TrellisSLatFlow: internal weight missing: " + name);
  return it->second;
}

SparseTensor TrellisSLatFlowModel::resBlock(const SparseTensor& input, const Tensor& tEmb,
                                             const std::string& p, bool downsample, bool upsample) const {
  SparseTensor x = input;
  if (downsample && upsample) throw std::runtime_error("TrellisSLatFlow: both downsample and upsample requested");
  if (downsample) {
    x = sparseDownsample2(x);
    if (std::getenv("TRELLIS_SLAT_DEBUG")) {
      std::fprintf(stderr, "downsample coords=%zu feats=", x.coords.size());
      const size_t count = std::min<size_t>(100, x.feats.data.size());
      for (size_t i = 0; i < count; ++i) std::fprintf(stderr, " %.7g", x.feats.data[i]);
      std::fprintf(stderr, "\n");
    }
  }
  if (upsample) x = sparseUpsample2(x);
  const Tensor& conv1W = weight(p + ".conv1.conv.weight");
  const int outC = (int)conv1W.dim(0);
  // SparseResBlock3d emb_layers is SiLU -> Linear (unlike TimestepEmbedder).
  Tensor emb = ops::linear(ops::silu(tEmb), weight(p + ".emb_layers.1.weight"),
                           &weight(p + ".emb_layers.1.bias"));
  if (emb.dim(1) != 2 * outC) throw std::runtime_error("TrellisSLatFlow: embedding shape mismatch");
  Tensor h = ops::layernorm(x.feats, &weight(p + ".norm1.weight"), &weight(p + ".norm1.bias"), -1, 1e-6f);
  h = ops::silu(h);
  SparseTensor convInput = x;
  convInput.feats = h;
  h = sparseConvSubm(convInput, conv1W, &weight(p + ".conv1.conv.bias")).feats;
  h = ops::layernorm(h, nullptr, nullptr, -1, 1e-6f);
  const int64_t T = h.dim(0);
  for (int64_t i = 0; i < T; ++i)
    for (int64_t c = 0; c < outC; ++c) {
      const size_t off = (size_t)(i * outC + c);
      // torch.chunk(emb_out, 2): first half scale, second half shift.
      h.data[off] = h.data[off] * (1.f + emb.data[c]) + emb.data[outC + c];
    }
  h = ops::silu(h);
  convInput.feats = h;
  h = sparseConvSubm(convInput, weight(p + ".conv2.conv.weight"),
                     &weight(p + ".conv2.conv.bias")).feats;
  Tensor skip = x.feats;
  if (x.feats.dim(1) != outC)
    skip = sparseLinear(x, weight(p + ".skip_connection.weight"), &weight(p + ".skip_connection.bias")).feats;
  SparseTensor result = x;
  result.feats = add(h, skip);
  return result;
}

SparseTensor TrellisSLatFlowModel::transformerBlock(const SparseTensor& x, const Tensor& mod,
                                                     const Tensor& context,
                                                     const std::string& p) const {
  const int C = cfg_.modelChannels, heads = cfg_.numHeads, hd = C / heads;
  Tensor h = modulate(ops::layernorm(x.feats, nullptr, nullptr, -1, 1e-6f), mod, 0, 1);
  Tensor qkv = ops::linear(h, weight(p + ".self_attn.to_qkv.weight"), &weight(p + ".self_attn.to_qkv.bias"));
  Tensor q({x.feats.dim(0), C}), k({x.feats.dim(0), C}), v({x.feats.dim(0), C});
  for (int64_t i = 0; i < x.feats.dim(0); ++i)
    for (int64_t c = 0; c < C; ++c) {
      q.data[(size_t)(i * C + c)] = qkv.data[(size_t)(i * 3 * C + c)];
      k.data[(size_t)(i * C + c)] = qkv.data[(size_t)(i * 3 * C + C + c)];
      v.data[(size_t)(i * C + c)] = qkv.data[(size_t)(i * 3 * C + 2 * C + c)];
    }
  if (cfg_.qkRmsNorm) {
    q = sparseRmsNormHeads(q, weight(p + ".self_attn.q_rms_norm.gamma"), heads, hd);
    k = sparseRmsNormHeads(k, weight(p + ".self_attn.k_rms_norm.gamma"), heads, hd);
  }
  Tensor attended = sparseFullAttention(q, k, v, heads);
  attended = ops::linear(attended, weight(p + ".self_attn.to_out.weight"), &weight(p + ".self_attn.to_out.bias"));
  SparseTensor out = x;
  out.feats = add(x.feats, gate(attended, mod, 2));

  h = ops::layernorm(out.feats, &weight(p + ".norm2.weight"), &weight(p + ".norm2.bias"), -1, 1e-6f);
  Tensor cq = ops::linear(h, weight(p + ".cross_attn.to_q.weight"), &weight(p + ".cross_attn.to_q.bias"));
  Tensor ckv = ops::linear(context, weight(p + ".cross_attn.to_kv.weight"), &weight(p + ".cross_attn.to_kv.bias"));
  const int64_t Lk = context.dim(0);
  Tensor ck({Lk, C}), cv({Lk, C});
  for (int64_t i = 0; i < Lk; ++i)
    for (int64_t c = 0; c < C; ++c) {
      ck.data[(size_t)(i * C + c)] = ckv.data[(size_t)(i * 2 * C + c)];
      cv.data[(size_t)(i * C + c)] = ckv.data[(size_t)(i * 2 * C + C + c)];
    }
  if (cfg_.qkRmsNormCross) {
    cq = sparseRmsNormHeads(cq, weight(p + ".cross_attn.q_rms_norm.gamma"), heads, hd);
    ck = sparseRmsNormHeads(ck, weight(p + ".cross_attn.k_rms_norm.gamma"), heads, hd);
  }
  attended = sparseFullAttention(cq, ck, cv, heads);
  attended = ops::linear(attended, weight(p + ".cross_attn.to_out.weight"), &weight(p + ".cross_attn.to_out.bias"));
  out.feats = add(out.feats, attended);

  h = modulate(ops::layernorm(out.feats, nullptr, nullptr, -1, 1e-6f), mod, 3, 4);
  h = ops::linear(h, weight(p + ".mlp.mlp.0.weight"), &weight(p + ".mlp.mlp.0.bias"));
  h = sparseGeluTanh(h);
  h = ops::linear(h, weight(p + ".mlp.mlp.2.weight"), &weight(p + ".mlp.mlp.2.bias"));
  out.feats = add(out.feats, gate(h, mod, 5));
  return out;
}

SparseTensor TrellisSLatFlowModel::forward(const SparseTensor& x, float t, const Tensor& condInput) const {
  if (x.feats.ndim() != 2 || x.feats.dim(1) != cfg_.inChannels || x.feats.dim(0) != (int64_t)x.coords.size())
    throw std::runtime_error("TrellisSLatFlow: input must be [points,inChannels] with matching coords");
  Tensor context = asContext(condInput);
  if (context.dim(1) != cfg_.condChannels) throw std::runtime_error("TrellisSLatFlow: cond channel mismatch");
  SparseTensor h = sparseLinear(x, weight("input_layer.weight"), &weight("input_layer.bias"));
  auto debug = [](const std::string& name, const SparseTensor& value) {
    if (!std::getenv("TRELLIS_SLAT_DEBUG")) return;
    std::fprintf(stderr, "%s coords=%zu feats=", name.c_str(), value.coords.size());
    const size_t count = std::min<size_t>(100, value.feats.data.size());
    for (size_t i = 0; i < count; ++i) std::fprintf(stderr, " %.7g", value.feats.data[i]);
    std::fprintf(stderr, "\n");
  };
  debug("input", h);
  Tensor tEmb = ops::silu(ops::linear(timestepEmbedding(1000.f * t, 256),
                                      weight("t_embedder.mlp.0.weight"), &weight("t_embedder.mlp.0.bias")));
  tEmb = ops::linear(tEmb, weight("t_embedder.mlp.2.weight"), &weight("t_embedder.mlp.2.bias"));
  Tensor sharedMod;
  if (cfg_.shareMod)
    sharedMod = ops::linear(ops::silu(tEmb), weight("adaLN_modulation.1.weight"), &weight("adaLN_modulation.1.bias"));

  std::vector<Tensor> skips;
  int index = 0;
  if (!cfg_.ioBlockChannels.empty()) {
    for (size_t stage = 0; stage < cfg_.ioBlockChannels.size(); ++stage) {
      const int ch = cfg_.ioBlockChannels[stage];
      const int next = stage + 1 < cfg_.ioBlockChannels.size() ? cfg_.ioBlockChannels[stage + 1] : cfg_.modelChannels;
      (void)ch; (void)next;
      for (int r = 0; r < cfg_.numIoResBlocks - 1; ++r) {
        h = resBlock(h, tEmb, "input_blocks." + std::to_string(index++), false, false);
        debug("input_block." + std::to_string(index - 1), h);
        skips.push_back(h.feats);
      }
      h = resBlock(h, tEmb, "input_blocks." + std::to_string(index++), true, false);
      debug("input_block." + std::to_string(index - 1), h);
      skips.push_back(h.feats);
    }
  }
  if (cfg_.peMode == "ape") {
    Tensor pos = absolutePositionEmbedding(h.coords, cfg_.modelChannels);
    h.feats = add(h.feats, pos);
    debug("position", h);
  }
  for (int i = 0; i < cfg_.numBlocks; ++i) {
    const std::string p = "blocks." + std::to_string(i);
    Tensor mod = cfg_.shareMod ? sharedMod
                               : ops::linear(ops::silu(tEmb), weight(p + ".adaLN_modulation.1.weight"),
                                             &weight(p + ".adaLN_modulation.1.bias"));
    h = transformerBlock(h, mod, context, p);
    debug("transformer." + std::to_string(i), h);
  }

  if (!cfg_.ioBlockChannels.empty()) {
    std::vector<int> reversed = cfg_.ioBlockChannels;
    std::reverse(reversed.begin(), reversed.end());
    std::vector<int> previous{cfg_.modelChannels};
    for (int i = (int)cfg_.ioBlockChannels.size() - 1; i >= 1; --i) previous.push_back(cfg_.ioBlockChannels[i]);
    index = 0;
    size_t skipIndex = skips.size();
    for (size_t stage = 0; stage < reversed.size(); ++stage) {
      if (skipIndex == 0) throw std::runtime_error("TrellisSLatFlow: skip cache underflow");
      if (cfg_.useSkipConnection) {
        h.feats = concatenate(h.feats, skips[--skipIndex]);
      } else --skipIndex;
      h = resBlock(h, tEmb, "out_blocks." + std::to_string(index++), false, true);
      debug("out_block." + std::to_string(index - 1), h);
      for (int r = 0; r < cfg_.numIoResBlocks - 1; ++r) {
        if (skipIndex == 0) throw std::runtime_error("TrellisSLatFlow: skip cache underflow");
        if (cfg_.useSkipConnection) h.feats = concatenate(h.feats, skips[--skipIndex]);
        else --skipIndex;
        h = resBlock(h, tEmb, "out_blocks." + std::to_string(index++), false, false);
        debug("out_block." + std::to_string(index - 1), h);
      }
    }
  }
  debug("before_out_norm", h);
  h.feats = ops::layernorm(h.feats, nullptr, nullptr, -1, 1e-5f);
  h.feats = ops::linear(h.feats, weight("out_layer.weight"), &weight("out_layer.bias"));
  return h;
}

}  // namespace trellis
