#include "trellis/real_decoders.h"
#include "trellis/json.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace trellis {
namespace {

TrellisSSDecoderConfig normalizedSSDecoder(TrellisSSDecoderConfig cfg) {
  if (cfg.outChannels <= 0 || cfg.latentChannels <= 0 || cfg.numResBlocks < 0 ||
      cfg.numResBlocksMiddle < 0 || cfg.channels.empty())
    throw std::runtime_error("TrellisSSDecoder: invalid config");
  for (int c : cfg.channels) if (c <= 0) throw std::runtime_error("TrellisSSDecoder: non-positive channel count");
  if (cfg.normType != "layer" && cfg.normType != "group")
    throw std::runtime_error("TrellisSSDecoder: only layer/group norm sidecars are supported");
  // The published checkpoint uses ChannelLayerNorm.  Group norm is rejected
  // rather than silently treating it as the same operation.
  if (cfg.normType != "layer")
    throw std::runtime_error("TrellisSSDecoder: group norm is not implemented for real checkpoints");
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
    if (!v.isNum()) throw std::runtime_error("non-numeric entry in '" + key + "'");
    out.push_back((int)v.asInt());
  }
  return out;
}

void addResBlockMap(std::vector<NamedTensorShape>& out, const std::string& p, int channels) {
  auto add = [&](const std::string& n, std::vector<int64_t> shape) { out.push_back({n, std::move(shape)}); };
  add(p + ".norm1.weight", {channels});
  add(p + ".norm1.bias", {channels});
  add(p + ".norm2.weight", {channels});
  add(p + ".norm2.bias", {channels});
  add(p + ".conv1.weight", {channels, channels, 3, 3, 3});
  add(p + ".conv1.bias", {channels});
  add(p + ".conv2.weight", {channels, channels, 3, 3, 3});
  add(p + ".conv2.bias", {channels});
}

std::vector<NamedTensorShape> makeSSDecoderMap(const TrellisSSDecoderConfig& input) {
  TrellisSSDecoderConfig cfg = normalizedSSDecoder(input);
  std::vector<NamedTensorShape> out;
  auto add = [&](const std::string& n, std::vector<int64_t> shape) { out.push_back({n, std::move(shape)}); };
  add("input_layer.weight", {cfg.channels[0], cfg.latentChannels, 3, 3, 3});
  add("input_layer.bias", {cfg.channels[0]});
  for (int i = 0; i < cfg.numResBlocksMiddle; ++i)
    addResBlockMap(out, "middle_block." + std::to_string(i), cfg.channels[0]);
  int index = 0;
  for (size_t i = 0; i < cfg.channels.size(); ++i) {
    for (int r = 0; r < cfg.numResBlocks; ++r)
      addResBlockMap(out, "blocks." + std::to_string(index++), cfg.channels[i]);
    if (i + 1 < cfg.channels.size()) {
      const std::string p = "blocks." + std::to_string(index++);
      add(p + ".conv.weight", {cfg.channels[i + 1] * 8, cfg.channels[i], 3, 3, 3});
      add(p + ".conv.bias", {cfg.channels[i + 1] * 8});
    }
  }
  const int last = cfg.channels.back();
  add("out_layer.0.weight", {last});
  add("out_layer.0.bias", {last});
  add("out_layer.2.weight", {cfg.outChannels, last, 3, 3, 3});
  add("out_layer.2.bias", {cfg.outChannels});
  return out;
}

Tensor channelLayerNorm(const Tensor& x, const Tensor* weight, const Tensor* bias, float eps = 1e-5f) {
  if (x.ndim() != 5) throw std::runtime_error("channelLayerNorm: NCDHW input required");
  const int64_t N = x.dim(0), C = x.dim(1), D = x.dim(2), H = x.dim(3), W = x.dim(4);
  if (C <= 0 || (weight && weight->numel() != C) || (bias && bias->numel() != C))
    throw std::runtime_error("channelLayerNorm: channel mismatch");
  Tensor out(x.shape);
  const int64_t voxels = D * H * W;
  for (int64_t n = 0; n < N; ++n) {
    for (int64_t v = 0; v < voxels; ++v) {
      double mean = 0.0;
      for (int64_t c = 0; c < C; ++c)
        mean += x.data[(size_t)((n * C + c) * voxels + v)];
      mean /= (double)C;
      double var = 0.0;
      for (int64_t c = 0; c < C; ++c) {
        double d = x.data[(size_t)((n * C + c) * voxels + v)] - mean;
        var += d * d;
      }
      var /= (double)C;
      const double inv = 1.0 / std::sqrt(var + (double)eps);
      for (int64_t c = 0; c < C; ++c) {
        double y = (x.data[(size_t)((n * C + c) * voxels + v)] - mean) * inv;
        if (weight) y *= weight->data[(size_t)c];
        if (bias) y += bias->data[(size_t)c];
        out.data[(size_t)((n * C + c) * voxels + v)] = (float)y;
      }
    }
  }
  return out;
}

Tensor pixelShuffle3d(const Tensor& x, int outChannels) {
  if (x.ndim() != 5 || outChannels <= 0 || x.dim(1) != outChannels * 8)
    throw std::runtime_error("pixelShuffle3d: expected [N,outChannels*8,D,H,W]");
  const int64_t N = x.dim(0), D = x.dim(2), H = x.dim(3), W = x.dim(4);
  Tensor out({N, outChannels, D * 2, H * 2, W * 2});
  for (int64_t n = 0; n < N; ++n)
    for (int64_t c = 0; c < outChannels; ++c)
      for (int64_t od = 0; od < D * 2; ++od)
        for (int64_t oh = 0; oh < H * 2; ++oh)
          for (int64_t ow = 0; ow < W * 2; ++ow) {
            const int64_t sd = od & 1, sh = oh & 1, sw = ow & 1;
            const int64_t ic = c * 8 + sd * 4 + sh * 2 + sw;
            const size_t src = (size_t)(((n * (outChannels * 8) + ic) * D + od / 2) * H + oh / 2) * W + ow / 2;
            out.data[(size_t)(((n * outChannels + c) * (D * 2) + od) * (H * 2) + oh) * (W * 2) + ow] =
                x.data[src];
          }
  return out;
}

}  // namespace

bool loadTrellisSSDecoderConfig(const std::string& path, TrellisSSDecoderConfig& out,
                                std::string* error) {
  try {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path);
    std::stringstream ss; ss << in.rdbuf();
    Json root; std::string jerr;
    if (!parseJson(ss.str(), root, &jerr)) throw std::runtime_error(jerr);
    if (root.getString("name") != "SparseStructureDecoder")
      throw std::runtime_error("sidecar name must be SparseStructureDecoder");
    const Json* args = requiredObject(root, "args");
    TrellisSSDecoderConfig cfg;
    cfg.outChannels = requiredInt(*args, "out_channels");
    cfg.latentChannels = requiredInt(*args, "latent_channels");
    cfg.numResBlocks = requiredInt(*args, "num_res_blocks");
    cfg.channels = requiredIntArray(*args, "channels");
    cfg.numResBlocksMiddle = args->getInt("num_res_blocks_middle", 2);
    cfg.normType = args->getString("norm_type", "layer");
    cfg.useFp16 = args->getBool("use_fp16", false);
    out = normalizedSSDecoder(cfg);
    return true;
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return false;
  }
}

std::vector<NamedTensorShape> trellisSSDecoderTensorMap(const TrellisSSDecoderConfig& cfg) {
  return makeSSDecoderMap(cfg);
}

bool validateTrellisSSDecoderWeights(const TrellisSSDecoderConfig& cfg, WeightStore& ws,
                                     std::string* error) {
  try {
    for (const auto& entry : makeSSDecoderMap(cfg)) {
      const SafeTensorInfo* info = ws.findInfo(entry.name);
      if (!info) { if (error) *error = "missing tensor: " + entry.name; return false; }
      if (info->shape != entry.shape) {
        if (error) *error = "shape mismatch for " + entry.name;
        return false;
      }
      if (info->dtype == DType::UNKNOWN) {
        if (error) *error = "unsupported dtype for " + entry.name;
        return false;
      }
    }
    return true;
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return false;
  }
}

TrellisSSDecoder::TrellisSSDecoder(const TrellisSSDecoderConfig& input, WeightStore& ws,
                                   bool allowSynthetic)
    : cfg_(normalizedSSDecoder(input)) {
  for (const auto& entry : makeSSDecoderMap(cfg_)) {
    Tensor value;
    if (!ws.getShaped(entry.name, value, entry.shape, allowSynthetic))
      throw std::runtime_error("TrellisSSDecoder: missing or mismatched tensor: " + entry.name);
    weights_.emplace(entry.name, std::move(value));
  }
}

const Tensor& TrellisSSDecoder::weight(const std::string& name) const {
  auto it = weights_.find(name);
  if (it == weights_.end()) throw std::runtime_error("TrellisSSDecoder: internal weight missing: " + name);
  return it->second;
}

Tensor TrellisSSDecoder::resBlock(const Tensor& x, const std::string& p) const {
  Tensor h = channelLayerNorm(x, &weight(p + ".norm1.weight"), &weight(p + ".norm1.bias"));
  h = ops::silu(h);
  h = ops::conv3d(h, weight(p + ".conv1.weight"), &weight(p + ".conv1.bias"), 1, 1);
  h = channelLayerNorm(h, &weight(p + ".norm2.weight"), &weight(p + ".norm2.bias"));
  h = ops::silu(h);
  h = ops::conv3d(h, weight(p + ".conv2.weight"), &weight(p + ".conv2.bias"), 1, 1);
  if (x.dim(1) != h.dim(1)) throw std::runtime_error("TrellisSSDecoder: residual channel mismatch");
  return ops::add(h, x);
}

Tensor TrellisSSDecoder::upsample(const Tensor& x, const std::string& p, int outChannels) const {
  Tensor h = ops::conv3d(x, weight(p + ".conv.weight"), &weight(p + ".conv.bias"), 1, 1);
  return pixelShuffle3d(h, outChannels);
}

Tensor TrellisSSDecoder::forward(const Tensor& latent) const {
  if (latent.ndim() != 5 || latent.dim(1) != cfg_.latentChannels)
    throw std::runtime_error("TrellisSSDecoder: latent must be [N,latentChannels,D,H,W]");
  Tensor h = ops::conv3d(latent, weight("input_layer.weight"), &weight("input_layer.bias"), 1, 1);
  for (int i = 0; i < cfg_.numResBlocksMiddle; ++i)
    h = resBlock(h, "middle_block." + std::to_string(i));
  int index = 0;
  for (size_t i = 0; i < cfg_.channels.size(); ++i) {
    for (int r = 0; r < cfg_.numResBlocks; ++r)
      h = resBlock(h, "blocks." + std::to_string(index++));
    if (i + 1 < cfg_.channels.size())
      h = upsample(h, "blocks." + std::to_string(index++), cfg_.channels[i + 1]);
  }
  h = channelLayerNorm(h, &weight("out_layer.0.weight"), &weight("out_layer.0.bias"));
  h = ops::silu(h);
  return ops::conv3d(h, weight("out_layer.2.weight"), &weight("out_layer.2.bias"), 1, 1);
}

}  // namespace trellis
