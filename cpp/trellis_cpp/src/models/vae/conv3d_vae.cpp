#include "trellis/conv3d_vae.h"
#include <stdexcept>

namespace trellis {
namespace {
void get(WeightStore& ws, const std::string& n, Tensor& out, std::vector<int64_t> shape, bool syn) {
  if (!ws.getShaped(n, out, shape, syn)) throw std::runtime_error("VAE: cannot load " + n);
}
}  // namespace

SparseStructureDecoder::SparseStructureDecoder(const SSDecoderConfig& cfg, WeightStore& ws,
                                               const std::string& prefix, bool allowSynthetic)
    : cfg_(cfg) {
  get(ws, prefix + ".conv1.weight", conv1W_, {cfg.hidden, cfg.latentChannels, 3, 3, 3}, allowSynthetic);
  get(ws, prefix + ".conv1.bias", conv1B_, {cfg.hidden}, allowSynthetic);
  get(ws, prefix + ".up1.weight", up1W_, {cfg.hidden, cfg.hidden, 4, 4, 4}, allowSynthetic);
  get(ws, prefix + ".up1.bias", up1B_, {cfg.hidden}, allowSynthetic);
  get(ws, prefix + ".up2.weight", up2W_, {cfg.hidden, cfg.hidden, 4, 4, 4}, allowSynthetic);
  get(ws, prefix + ".up2.bias", up2B_, {cfg.hidden}, allowSynthetic);
  get(ws, prefix + ".out.weight", outW_, {1, cfg.hidden, 1, 1, 1}, allowSynthetic);
  get(ws, prefix + ".out.bias", outB_, {1}, allowSynthetic);
}

Tensor SparseStructureDecoder::forward(const Tensor& latent) const {
  Tensor h = ops::silu(ops::conv3d(latent, conv1W_, &conv1B_, 1, 1));
  h = ops::silu(ops::convTranspose3d(h, up1W_, &up1B_, 2, 1, 0));  // x2
  h = ops::silu(ops::convTranspose3d(h, up2W_, &up2B_, 2, 1, 0));  // x2 (total x4)
  return ops::conv3d(h, outW_, &outB_, 1, 0);
}

SparseStructureEncoder::SparseStructureEncoder(WeightStore& ws, const std::string& prefix, bool allowSynthetic) {
  get(ws, prefix + ".down1.weight", down1W_, {32, 1, 4, 4, 4}, allowSynthetic);
  get(ws, prefix + ".down1.bias", down1B_, {32}, allowSynthetic);
  get(ws, prefix + ".down2.weight", down2W_, {32, 32, 4, 4, 4}, allowSynthetic);
  get(ws, prefix + ".down2.bias", down2B_, {32}, allowSynthetic);
  get(ws, prefix + ".out.weight", outW_, {4, 32, 1, 1, 1}, allowSynthetic);
  get(ws, prefix + ".out.bias", outB_, {4}, allowSynthetic);
}

Tensor SparseStructureEncoder::forward(const Tensor& occupancy) const {
  Tensor h = ops::silu(ops::conv3d(occupancy, down1W_, &down1B_, 2, 1));  // 64 -> 32
  h = ops::silu(ops::conv3d(h, down2W_, &down2B_, 2, 1));                 // 32 -> 16
  return ops::conv3d(h, outW_, &outB_, 1, 0);
}

SlatMeshDecoder::SlatMeshDecoder(const SlatDecoderConfig& cfg, WeightStore& ws, const std::string& prefix,
                                 bool allowSynthetic)
    : cfg_(cfg) {
  get(ws, prefix + ".conv1.weight", conv1W_, {cfg.hidden, cfg.latentChannels, 3, 3, 3}, allowSynthetic);
  get(ws, prefix + ".conv1.bias", conv1B_, {cfg.hidden}, allowSynthetic);
  get(ws, prefix + ".up.weight", upW_, {cfg.hidden, cfg.hidden, 4, 4, 4}, allowSynthetic);
  get(ws, prefix + ".up.bias", upB_, {cfg.hidden}, allowSynthetic);
  get(ws, prefix + ".out.weight", outW_, {4, cfg.hidden, 1, 1, 1}, allowSynthetic);
  get(ws, prefix + ".out.bias", outB_, {4}, allowSynthetic);
}

Tensor SlatMeshDecoder::forward(const Tensor& latent) const {
  Tensor h = ops::silu(ops::conv3d(latent, conv1W_, &conv1B_, 1, 1));
  h = ops::silu(ops::convTranspose3d(h, upW_, &upB_, 2, 1, 0));  // x2
  return ops::conv3d(h, outW_, &outB_, 1, 0);
}

}  // namespace trellis
