#pragma once
// Strict real-checkpoint SLatMeshDecoder port (sparse windowed transformer +
// two SparseSubdivideBlock3d stages).  Mesh extraction is deliberately a
// separate operation so FlexiCubes support/fallback status is explicit.
#include "trellis/sparse_ops.h"
#include "trellis/trellis_flow.h"
#include "trellis/weights.h"
#include <string>
#include <unordered_map>
#include <vector>

namespace trellis {

struct TrellisSLatMeshConfig {
  int resolution = 64;
  int modelChannels = 768;
  int latentChannels = 8;
  int numBlocks = 12;
  int numHeads = 12;
  int numHeadChannels = 64;
  float mlpRatio = 4.f;
  std::string attnMode = "swin";
  int windowSize = 8;
  std::string peMode = "ape";
  bool qkRmsNorm = false;
  bool useFp16 = true;
  bool useColor = true;
};

bool loadTrellisSLatMeshConfig(const std::string& path, TrellisSLatMeshConfig& out,
                               std::string* error = nullptr);
std::vector<NamedTensorShape> trellisSLatMeshTensorMap(const TrellisSLatMeshConfig& cfg);
bool validateTrellisSLatMeshWeights(const TrellisSLatMeshConfig& cfg, WeightStore& ws,
                                    std::string* error = nullptr);

class TrellisSLatMeshDecoder {
 public:
  TrellisSLatMeshDecoder(const TrellisSLatMeshConfig& cfg, WeightStore& ws,
                         bool allowSynthetic = false);
  // Returns [points*64,101] features at 4x the input coordinates for the
  // published use_color=true checkpoint.  No mesh is extracted here.
  SparseTensor forward(const SparseTensor& x) const;
  int outputChannels() const { return cfg_.useColor ? 101 : 53; }

 private:
  const Tensor& weight(const std::string& name) const;
  SparseTensor transformerBlock(const SparseTensor& x, int index) const;
  SparseTensor subdivideBlock(const SparseTensor& x, int index) const;
  TrellisSLatMeshConfig cfg_;
  std::unordered_map<std::string, Tensor> weights_;
};

}  // namespace trellis
