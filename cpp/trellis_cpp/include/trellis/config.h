#pragma once
// Pipeline manifest: parses gui/pipeline.json (TrellisTextTo3DPipeline args)
// into typed sampler params + model repo ids + slat normalization stats.
#include "trellis/json.h"
#include <string>
#include <unordered_map>
#include <vector>

namespace trellis {

struct SamplerParams {
  int steps = 25;
  float cfgStrength = 7.5f;
  float cfgIntervalLo = 0.5f, cfgIntervalHi = 0.95f;
  float rescaleT = 3.0f;
  float sigmaMin = 1e-5f;
  std::string name = "FlowEulerGuidanceIntervalSampler";
};

struct PipelineConfig {
  std::string name = "TrellisTextTo3DPipeline";
  std::unordered_map<std::string, std::string> models;  // role -> HF repo id
  SamplerParams ssSampler, slatSampler;
  std::vector<float> slatMean, slatStd;
  std::string textCondModel = "openai/clip-vit-large-patch14";
  std::string imageCondModel = "dinov2_vitl14_reg";

  static bool load(const std::string& path, PipelineConfig& out, std::string* error = nullptr);
  static PipelineConfig defaults();  // built-in copy of the SpaceControl manifest
};

}  // namespace trellis
