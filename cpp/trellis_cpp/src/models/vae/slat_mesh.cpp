#include "trellis/slat_mesh.h"
#include "trellis/json.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace trellis {
namespace {

TrellisSLatMeshConfig normalizedMesh(TrellisSLatMeshConfig cfg) {
  if (cfg.resolution <= 0 || cfg.modelChannels <= 0 || cfg.latentChannels <= 0 ||
      cfg.numBlocks < 0 || cfg.numHeadChannels <= 0 || cfg.windowSize <= 0 || cfg.mlpRatio <= 0.f)
    throw std::runtime_error("TrellisSLatMeshDecoder: invalid config");
  if (cfg.modelChannels % 8 != 0) throw std::runtime_error("TrellisSLatMeshDecoder: modelChannels must be divisible by 8");
  if (cfg.attnMode != "swin" && cfg.attnMode != "full")
    throw std::runtime_error("TrellisSLatMeshDecoder: unsupported attention mode");
  if (cfg.peMode != "ape") throw std::runtime_error("TrellisSLatMeshDecoder: only pe_mode=ape is supported");
  if (cfg.numHeads <= 0) cfg.numHeads = cfg.modelChannels / cfg.numHeadChannels;
  if (cfg.numHeads <= 0 || cfg.modelChannels % cfg.numHeads != 0)
    throw std::runtime_error("TrellisSLatMeshDecoder: invalid head count");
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
void addLinear(std::vector<NamedTensorShape>& out, const std::string& p, int oc, int ic) {
  out.push_back({p + ".weight", {(int64_t)oc, (int64_t)ic}});
  out.push_back({p + ".bias", {(int64_t)oc}});
}
std::vector<NamedTensorShape> makeMeshMap(const TrellisSLatMeshConfig& input) {
  TrellisSLatMeshConfig cfg = normalizedMesh(input);
  std::vector<NamedTensorShape> out;
  addLinear(out, "input_layer", cfg.modelChannels, cfg.latentChannels);
  const int C = cfg.modelChannels, H = cfg.numHeads, hd = C / H, mlp = (int)(C * cfg.mlpRatio);
  for (int i = 0; i < cfg.numBlocks; ++i) {
    const std::string p = "blocks." + std::to_string(i);
    addLinear(out, p + ".attn.to_qkv", 3 * C, C);
    addLinear(out, p + ".attn.to_out", C, C);
    if (cfg.qkRmsNorm) {
      out.push_back({p + ".attn.q_rms_norm.gamma", {(int64_t)H, hd}});
      out.push_back({p + ".attn.k_rms_norm.gamma", {(int64_t)H, hd}});
    }
    addLinear(out, p + ".mlp.mlp.0", mlp, C);
    addLinear(out, p + ".mlp.mlp.2", C, mlp);
  }
  for (int i = 0; i < 2; ++i) {
    const int inC = i == 0 ? C : C / 4;
    const int outC = i == 0 ? C / 4 : C / 8;
    const std::string p = "upsample." + std::to_string(i);
    out.push_back({p + ".act_layers.0.weight", {(int64_t)inC}});
    out.push_back({p + ".act_layers.0.bias", {(int64_t)inC}});
    out.push_back({p + ".out_layers.0.conv.weight", {(int64_t)outC, 3, 3, 3, (int64_t)inC}});
    out.push_back({p + ".out_layers.0.conv.bias", {(int64_t)outC}});
    out.push_back({p + ".out_layers.1.weight", {(int64_t)outC}});
    out.push_back({p + ".out_layers.1.bias", {(int64_t)outC}});
    out.push_back({p + ".out_layers.3.conv.weight", {(int64_t)outC, 3, 3, 3, (int64_t)outC}});
    out.push_back({p + ".out_layers.3.conv.bias", {(int64_t)outC}});
    if (inC != outC) {
      out.push_back({p + ".skip_connection.conv.weight", {(int64_t)outC, 1, 1, 1, (int64_t)inC}});
      out.push_back({p + ".skip_connection.conv.bias", {(int64_t)outC}});
    }
  }
  addLinear(out, "out_layer", cfg.useColor ? 101 : 53, C / 8);
  return out;
}

Tensor groupNorm(const Tensor& x, const Tensor& weight, const Tensor* bias, int groups = 32) {
  if (x.ndim() != 2 || groups <= 0 || x.dim(1) % groups != 0 || weight.numel() != x.dim(1) ||
      (bias && bias->numel() != x.dim(1)))
    throw std::runtime_error("sparse group norm: invalid shape");
  const int64_t T = x.dim(0), C = x.dim(1), groupSize = C / groups;
  Tensor out(x.shape);
  for (int g = 0; g < groups; ++g) {
    double mean = 0.0;
    for (int64_t i = 0; i < T; ++i)
      for (int64_t c = 0; c < groupSize; ++c)
        mean += x.data[(size_t)(i * C + g * groupSize + c)];
    mean /= (double)(T * groupSize);
    double var = 0.0;
    for (int64_t i = 0; i < T; ++i)
      for (int64_t c = 0; c < groupSize; ++c) {
        double d = x.data[(size_t)(i * C + g * groupSize + c)] - mean;
        var += d * d;
      }
    var /= (double)(T * groupSize);
    const double inv = 1.0 / std::sqrt(var + 1e-5);
    for (int64_t i = 0; i < T; ++i)
      for (int64_t c = 0; c < groupSize; ++c) {
        const int64_t channel = g * groupSize + c;
        const size_t off = (size_t)(i * C + channel);
        double y = (x.data[off] - mean) * inv * weight.data[(size_t)channel];
        if (bias) y += bias->data[(size_t)channel];
        out.data[off] = (float)y;
      }
  }
  return out;
}

SparseTensor subdivide(const SparseTensor& x) {
  if (x.feats.ndim() != 2 || x.feats.dim(0) != (int64_t)x.coords.size())
    throw std::runtime_error("subdivide: invalid sparse input");
  const int64_t T = x.coords.size(), C = x.feats.dim(1);
  SparseTensor out = x;
  out.coords.clear();
  out.coords.reserve((size_t)T * 8);
  out.feats = Tensor({T * 8, C});
  out.resolution = x.resolution * 2;
  for (int64_t i = 0; i < T; ++i)
    for (int o = 0; o < 8; ++o) {
      const SparseCoord offset{(o >> 2) & 1, (o >> 1) & 1, o & 1};
      out.coords.push_back({x.coords[i][0] * 2 + offset[0], x.coords[i][1] * 2 + offset[1],
                            x.coords[i][2] * 2 + offset[2]});
      for (int64_t c = 0; c < C; ++c)
        out.feats.data[(size_t)((i * 8 + o) * C + c)] = x.feats.data[(size_t)(i * C + c)];
    }
  return out;
}

Tensor addFeatures(const Tensor& a, const Tensor& b) {
  if (a.shape != b.shape) throw std::runtime_error("slat mesh: residual shape mismatch");
  Tensor out(a.shape);
  for (size_t i = 0; i < a.data.size(); ++i) out.data[i] = a.data[i] + b.data[i];
  return out;
}

}  // namespace

bool loadTrellisSLatMeshConfig(const std::string& path, TrellisSLatMeshConfig& out,
                               std::string* error) {
  try {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path);
    std::stringstream ss; ss << in.rdbuf();
    Json root; std::string jerr;
    if (!parseJson(ss.str(), root, &jerr)) throw std::runtime_error(jerr);
    if (root.getString("name") != "SLatMeshDecoder") throw std::runtime_error("sidecar name must be SLatMeshDecoder");
    const Json* args = requiredObject(root, "args");
    TrellisSLatMeshConfig cfg;
    cfg.resolution = requiredInt(*args, "resolution");
    cfg.modelChannels = requiredInt(*args, "model_channels");
    cfg.latentChannels = requiredInt(*args, "latent_channels");
    cfg.numBlocks = requiredInt(*args, "num_blocks");
    cfg.numHeads = args->getInt("num_heads", 0);
    cfg.numHeadChannels = args->getInt("num_head_channels", 64);
    cfg.mlpRatio = (float)args->getNum("mlp_ratio", 4.0);
    cfg.attnMode = args->getString("attn_mode", "swin");
    cfg.windowSize = args->getInt("window_size", 8);
    cfg.peMode = args->getString("pe_mode", "ape");
    cfg.qkRmsNorm = args->getBool("qk_rms_norm", false);
    cfg.useFp16 = args->getBool("use_fp16", false);
    const Json* rep = args->find("representation_config");
    cfg.useColor = rep && rep->isObject() ? rep->getBool("use_color", false) : false;
    out = normalizedMesh(cfg);
    return true;
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return false;
  }
}

std::vector<NamedTensorShape> trellisSLatMeshTensorMap(const TrellisSLatMeshConfig& cfg) {
  return makeMeshMap(cfg);
}

bool validateTrellisSLatMeshWeights(const TrellisSLatMeshConfig& cfg, WeightStore& ws,
                                    std::string* error) {
  try {
    for (const auto& entry : makeMeshMap(cfg)) {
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

TrellisSLatMeshDecoder::TrellisSLatMeshDecoder(const TrellisSLatMeshConfig& input, WeightStore& ws,
                                               bool allowSynthetic)
    : cfg_(normalizedMesh(input)) {
  for (const auto& entry : makeMeshMap(cfg_)) {
    Tensor value;
    if (!ws.getShaped(entry.name, value, entry.shape, allowSynthetic))
      throw std::runtime_error("TrellisSLatMeshDecoder: missing or mismatched tensor: " + entry.name);
    weights_.emplace(entry.name, std::move(value));
  }
}

const Tensor& TrellisSLatMeshDecoder::weight(const std::string& name) const {
  auto it = weights_.find(name);
  if (it == weights_.end()) throw std::runtime_error("TrellisSLatMeshDecoder: internal weight missing: " + name);
  return it->second;
}

SparseTensor TrellisSLatMeshDecoder::transformerBlock(const SparseTensor& x, int index) const {
  const std::string p = "blocks." + std::to_string(index);
  const int C = cfg_.modelChannels, heads = cfg_.numHeads, hd = C / heads;
  Tensor h = ops::layernorm(x.feats, nullptr, nullptr, -1, 1e-6f);
  Tensor qkv = ops::linear(h, weight(p + ".attn.to_qkv.weight"), &weight(p + ".attn.to_qkv.bias"));
  Tensor q({x.feats.dim(0), C}), k({x.feats.dim(0), C}), v({x.feats.dim(0), C});
  for (int64_t i = 0; i < x.feats.dim(0); ++i)
    for (int64_t c = 0; c < C; ++c) {
      q.data[(size_t)(i * C + c)] = qkv.data[(size_t)(i * 3 * C + c)];
      k.data[(size_t)(i * C + c)] = qkv.data[(size_t)(i * 3 * C + C + c)];
      v.data[(size_t)(i * C + c)] = qkv.data[(size_t)(i * 3 * C + 2 * C + c)];
    }
  if (cfg_.qkRmsNorm) {
    q = sparseRmsNormHeads(q, weight(p + ".attn.q_rms_norm.gamma"), heads, hd);
    k = sparseRmsNormHeads(k, weight(p + ".attn.k_rms_norm.gamma"), heads, hd);
  }
  Tensor attended = cfg_.attnMode == "swin"
                        ? sparseWindowedAttention(q, k, v, x.coords, heads, cfg_.windowSize,
                                                  (index % 2) * (cfg_.windowSize / 2))
                        : sparseFullAttention(q, k, v, heads);
  attended = ops::linear(attended, weight(p + ".attn.to_out.weight"), &weight(p + ".attn.to_out.bias"));
  SparseTensor out = x;
  out.feats = addFeatures(x.feats, attended);
  h = ops::layernorm(out.feats, nullptr, nullptr, -1, 1e-6f);
  h = ops::linear(h, weight(p + ".mlp.mlp.0.weight"), &weight(p + ".mlp.mlp.0.bias"));
  h = sparseGeluTanh(h);
  h = ops::linear(h, weight(p + ".mlp.mlp.2.weight"), &weight(p + ".mlp.mlp.2.bias"));
  out.feats = addFeatures(out.feats, h);
  return out;
}

SparseTensor TrellisSLatMeshDecoder::subdivideBlock(const SparseTensor& x, int index) const {
  const std::string p = "upsample." + std::to_string(index);
  const int inC = index == 0 ? cfg_.modelChannels : cfg_.modelChannels / 4;
  const int outC = index == 0 ? cfg_.modelChannels / 4 : cfg_.modelChannels / 8;
  auto trace = [&](const std::string& name, const SparseTensor& value) {
    if (!std::getenv("TRELLIS_MESH_DEBUG")) return;
    std::fprintf(stderr, "%s coords=%zu feats=", name.c_str(), value.coords.size());
    const size_t count = std::min<size_t>(100, value.feats.data.size());
    for (size_t i = 0; i < count; ++i) std::fprintf(stderr, " %.7g", value.feats.data[i]);
    std::fprintf(stderr, "\n");
  };
  Tensor h = groupNorm(x.feats, weight(p + ".act_layers.0.weight"), &weight(p + ".act_layers.0.bias"));
  SparseTensor hs = x;
  hs.feats = h;
  trace(p + ".act_norm", hs);
  h = ops::silu(h);
  hs.feats = h;
  trace(p + ".act_silu", hs);
  hs = subdivide(hs);
  trace(p + ".sub_h", hs);
  SparseTensor xs = subdivide(x);
  trace(p + ".sub_x", xs);
  hs = sparseConvSubm(hs, weight(p + ".out_layers.0.conv.weight"), &weight(p + ".out_layers.0.conv.bias"));
  trace(p + ".conv0", hs);
  h = groupNorm(hs.feats, weight(p + ".out_layers.1.weight"), &weight(p + ".out_layers.1.bias"));
  hs.feats = h;
  trace(p + ".norm1", hs);
  h = ops::silu(h);
  hs.feats = h;
  hs = sparseConvSubm(hs, weight(p + ".out_layers.3.conv.weight"), &weight(p + ".out_layers.3.conv.bias"));
  trace(p + ".conv3", hs);
  Tensor skip = xs.feats;
  if (inC != outC)
    skip = sparseConvSubm(xs, weight(p + ".skip_connection.conv.weight"),
                          &weight(p + ".skip_connection.conv.bias")).feats;
  SparseTensor skipTensor = xs;
  skipTensor.feats = skip;
  trace(p + ".skip", skipTensor);
  SparseTensor result = xs;
  result.feats = addFeatures(hs.feats, skip);
  return result;
}

SparseTensor TrellisSLatMeshDecoder::forward(const SparseTensor& x) const {
  if (x.feats.ndim() != 2 || x.feats.dim(1) != cfg_.latentChannels ||
      x.feats.dim(0) != (int64_t)x.coords.size())
    throw std::runtime_error("TrellisSLatMeshDecoder: input must be [points,latentChannels]");
  SparseTensor h = sparseLinear(x, weight("input_layer.weight"), &weight("input_layer.bias"));
  auto debug = [](const std::string& name, const SparseTensor& value) {
    if (!std::getenv("TRELLIS_MESH_DEBUG")) return;
    std::fprintf(stderr, "%s coords=%zu feats=", name.c_str(), value.coords.size());
    const size_t count = std::min<size_t>(100, value.feats.data.size());
    for (size_t i = 0; i < count; ++i) std::fprintf(stderr, " %.7g", value.feats.data[i]);
    std::fprintf(stderr, "\n");
  };
  debug("input", h);
  if (cfg_.peMode == "ape") {
    h.feats = addFeatures(h.feats, absolutePositionEmbedding(x.coords, cfg_.modelChannels));
    debug("position", h);
  }
  for (int i = 0; i < cfg_.numBlocks; ++i) {
    h = transformerBlock(h, i);
    debug("transformer." + std::to_string(i), h);
  }
  h = subdivideBlock(h, 0);
  debug("upsample.0", h);
  h = subdivideBlock(h, 1);
  debug("upsample.1", h);
  h.feats = ops::linear(h.feats, weight("out_layer.weight"), &weight("out_layer.bias"));
  debug("out_layer", h);
  if (h.feats.dim(1) != outputChannels()) throw std::runtime_error("TrellisSLatMeshDecoder: output channel mismatch");
  return h;
}

}  // namespace trellis
