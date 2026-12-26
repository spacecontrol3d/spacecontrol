#pragma once
// Strict real-checkpoint ports for the TRELLIS dense SS decoder and the
// sparse slat mesh decoder.  These names intentionally do not reuse the
// demo SparseStructureDecoder/SlatMeshDecoder loaders.
#include "trellis/trellis_flow.h"
#include "trellis/tensor.h"
#include "trellis/weights.h"
#include <string>
#include <unordered_map>
#include <vector>

namespace trellis {

struct TrellisSSDecoderConfig {
  int outChannels = 1;
  int latentChannels = 8;
  int numResBlocks = 2;
  std::vector<int> channels = {512, 128, 32};
  int numResBlocksMiddle = 2;
  std::string normType = "layer";
  bool useFp16 = true;
};

bool loadTrellisSSDecoderConfig(const std::string& path, TrellisSSDecoderConfig& out,
                                std::string* error = nullptr);
std::vector<NamedTensorShape> trellisSSDecoderTensorMap(const TrellisSSDecoderConfig& cfg);
bool validateTrellisSSDecoderWeights(const TrellisSSDecoderConfig& cfg, WeightStore& ws,
                                     std::string* error = nullptr);

// Dense fp32 CPU reference of upstream SparseStructureDecoder.  The input is
// [N,latentChannels,D,H,W], and the output has outChannels channels at 4x the
// input spatial resolution for the published 16l8 checkpoint.
class TrellisSSDecoder {
 public:
  TrellisSSDecoder(const TrellisSSDecoderConfig& cfg, WeightStore& ws,
                   bool allowSynthetic = false);
  Tensor forward(const Tensor& latent) const;

 private:
  const Tensor& weight(const std::string& name) const;
  Tensor resBlock(const Tensor& x, const std::string& prefix) const;
  Tensor upsample(const Tensor& x, const std::string& prefix, int outChannels) const;
  TrellisSSDecoderConfig cfg_;
  std::unordered_map<std::string, Tensor> weights_;
};

}  // namespace trellis
