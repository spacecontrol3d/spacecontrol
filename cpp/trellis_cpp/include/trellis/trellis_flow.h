#pragma once
// Dense CPU port of TRELLIS SparseStructureFlowModel.
//
// This is a separate, strict mapping from the existing demo DitFlowModel.
// The checkpoint names below are the names in microsoft/TRELLIS-text-xlarge
// (ss_flow_txt_dit_XL_16l8_fp16.safetensors), not aliases invented by the
// demo loader.  The implementation follows trellis/models/sparse_structure_flow.py
// and trellis/modules/transformer/{modulated,blocks}.py.
//
// The model is a dense fp32 reference implementation.  It does not implement
// sparse spconv occupancy, the slat flow, or the VAE decoders yet.  Real
// checkpoints are loaded lazily from safetensors; no weights are embedded in
// the binary.  Synthetic weights are opt-in and are always flagged by
// WeightStore::synthetic().
#include "trellis/tensor.h"
#include "trellis/weights.h"
#include <string>
#include <unordered_map>
#include <vector>

namespace trellis {

struct TrellisSSFlowConfig {
  int resolution = 16;
  int inChannels = 8;
  int outChannels = 8;
  int modelChannels = 1280;
  int condChannels = 768;
  int numBlocks = 28;
  int numHeads = 0;          // 0 -> modelChannels / numHeadChannels
  int numHeadChannels = 64;  // upstream default when num_heads is omitted
  float mlpRatio = 4.0f;
  int patchSize = 1;
  std::string peMode = "ape";
  bool qkRmsNorm = true;
  bool qkRmsNormCross = true;
  bool shareMod = false;
};

struct NamedTensorShape {
  std::string name;
  std::vector<int64_t> shape;
};

// Read the .json sidecar next to a TRELLIS checkpoint (the file containing
// {"name": "SparseStructureFlowModel", "args": {...}}).
bool loadTrellisSSFlowConfig(const std::string& path, TrellisSSFlowConfig& out,
                             std::string* error = nullptr);

// The single source of truth for checkpoint names and shapes.  Keeping this
// separate from forward() also permits metadata-only validation of a large
// checkpoint without reading its tensor payload.
std::vector<NamedTensorShape> trellisSSFlowTensorMap(const TrellisSSFlowConfig& cfg);

// Validate names/shapes using safetensors headers only.  This does not read
// tensor data and therefore works with a header-only range download.
bool validateTrellisSSFlowWeights(const TrellisSSFlowConfig& cfg, WeightStore& ws,
                                  std::string* error = nullptr);

class TrellisSSFlowModel {
 public:
  // allowSynthetic=false is the default for real checkpoints: a missing or
  // mismatched tensor is an error, never a silent random-weight fallback.
  TrellisSSFlowModel(const TrellisSSFlowConfig& cfg, WeightStore& ws,
                     bool allowSynthetic = false);

  // x: [N, inChannels, resolution, resolution, resolution].
  // cond: [N, contextTokens, condChannels] (a [N, condChannels] tensor is
  // treated as one context token).  t is in [0,1], as in the flow sampler;
  // TRELLIS' TimestepEmbedder receives 1000*t internally.
  // Returns velocity with shape [N, outChannels, resolution, resolution,
  // resolution].  Computation is dense fp32 CPU reference math.
  Tensor forward(const Tensor& x, float t, const Tensor& cond) const;

 private:
  const Tensor& weight(const std::string& name) const;
  TrellisSSFlowConfig cfg_;
  std::unordered_map<std::string, Tensor> weights_;
};

}  // namespace trellis
