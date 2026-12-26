#pragma once
// Strict real-checkpoint port of upstream SLatFlowModel.  Unlike the demo
// DitFlowModel, this operates on coordinate-aware sparse tensors and includes
// the real IO residual blocks, skip connections, and sparse convolutions.
#include "trellis/sparse_ops.h"
#include "trellis/trellis_flow.h"
#include "trellis/weights.h"
#include <string>
#include <unordered_map>
#include <vector>

namespace trellis {

struct TrellisSLatFlowConfig {
  int resolution = 64;
  int inChannels = 8;
  int outChannels = 8;
  int modelChannels = 1280;
  int condChannels = 768;
  int numBlocks = 28;
  int numHeads = 16;
  int numHeadChannels = 64;
  float mlpRatio = 4.f;
  int patchSize = 2;
  int numIoResBlocks = 3;
  std::vector<int> ioBlockChannels = {256};
  std::string peMode = "ape";
  bool useSkipConnection = true;
  bool shareMod = false;
  bool qkRmsNorm = true;
  bool qkRmsNormCross = false;
  bool useFp16 = true;
};

bool loadTrellisSLatFlowConfig(const std::string& path, TrellisSLatFlowConfig& out,
                               std::string* error = nullptr);
std::vector<NamedTensorShape> trellisSLatFlowTensorMap(const TrellisSLatFlowConfig& cfg);
bool validateTrellisSLatFlowWeights(const TrellisSLatFlowConfig& cfg, WeightStore& ws,
                                    std::string* error = nullptr);

class TrellisSLatFlowModel {
 public:
  TrellisSLatFlowModel(const TrellisSLatFlowConfig& cfg, WeightStore& ws,
                       bool allowSynthetic = false);
  // x.coords are at cfg.resolution; x.feats is [points,inChannels].  The
  // returned tensor has the original coordinates and outChannels features.
  SparseTensor forward(const SparseTensor& x, float t, const Tensor& cond) const;

 private:
  const Tensor& weight(const std::string& name) const;
  SparseTensor resBlock(const SparseTensor& x, const Tensor& tEmb,
                        const std::string& prefix, bool downsample, bool upsample) const;
  SparseTensor transformerBlock(const SparseTensor& x, const Tensor& mod,
                                const Tensor& context, const std::string& prefix) const;
  TrellisSLatFlowConfig cfg_;
  std::unordered_map<std::string, Tensor> weights_;
};

}  // namespace trellis
