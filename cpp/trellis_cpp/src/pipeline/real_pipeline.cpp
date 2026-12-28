#include "trellis/pipeline.h"
#include "trellis/clip_text.h"
#include "trellis/euler_sampler.h"
#include "trellis/flexicubes.h"
#include "trellis/glb.h"
#include "trellis/real_decoders.h"
#include "trellis/slat_flow.h"
#include "trellis/slat_mesh.h"
#include "trellis/sparse_ops.h"
#include "trellis/tokenizer.h"
#include "trellis/trellis_flow.h"
#include "trellis/weights.h"
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace trellis {
namespace {

std::string findCheckpointFile(const std::string& root, const std::string& relative,
                               std::string* error) {
  namespace fs = std::filesystem;
  std::error_code ec;
  fs::path candidate = fs::path(root) / fs::path(relative);
  if (fs::is_regular_file(candidate, ec)) return candidate.string();
  const fs::path wanted = candidate.filename();
  std::vector<fs::path> matches;
  for (fs::recursive_directory_iterator it(fs::path(root), ec), end; it != end; it.increment(ec)) {
    if (ec) { if (error) *error = "cannot traverse checkpoint tree: " + ec.message(); return {}; }
    if (it->is_regular_file() && it->path().filename() == wanted &&
        it->path().extension() == ".safetensors") matches.push_back(it->path());
  }
  if (matches.empty()) {
    if (error) *error = "required checkpoint not found: " + relative + " (under " + root + ")";
    return {};
  }
  if (matches.size() != 1) {
    if (error) *error = "ambiguous checkpoint filename " + wanted.string() + "; use the published directory layout";
    return {};
  }
  return matches.front().string();
}

std::string sidecarFor(const std::string& weightsPath) {
  std::filesystem::path p(weightsPath);
  p.replace_extension(".json");
  return p.string();
}

void loadStrictCheckpoint(const std::string& path, WeightStore& ws, const std::string& role,
                          std::string* error) {
  if (!ws.loadFile(path, error)) return;
  if (!ws.isComplete()) {
    if (error) *error = role + " checkpoint is incomplete/truncated: " + path;
    return;
  }
  if (ws.synthetic()) {
    if (error) *error = role + " unexpectedly requested synthetic weights";
    return;
  }
}

PipelineStats failReal(PipelineStats stats, const std::string& message) {
  stats.ok = false;
  stats.syntheticWeights = false;
  stats.message = message;
  return stats;
}

bool validateRealManifest(const PipelineConfig& cfg, std::string* error) {
  auto require = [&](const char* role, const char* expected) {
    auto it = cfg.models.find(role);
    if (it == cfg.models.end() || it->second != expected) {
      if (error) *error = std::string("unsupported real manifest model for ") + role +
                          "; expected " + expected;
      return false;
    }
    return true;
  };
  if (!require("sparse_structure_decoder", "microsoft/TRELLIS-image-large/ckpts/ss_dec_conv3d_16l8_fp16") ||
      !require("sparse_structure_flow_model", "microsoft/TRELLIS-text-xlarge/ckpts/ss_flow_txt_dit_XL_16l8_fp16") ||
      !require("slat_decoder_mesh", "microsoft/TRELLIS-image-large/ckpts/slat_dec_mesh_swin8_B_64l8m256c_fp16") ||
      !require("slat_flow_model_text", "microsoft/TRELLIS-text-xlarge/ckpts/slat_flow_txt_dit_XL_64l8p2_fp16"))
    return false;
  if (cfg.textCondModel != "openai/clip-vit-large-patch14") {
    if (error) *error = "unsupported real text_cond_model: " + cfg.textCondModel;
    return false;
  }
  if (cfg.ssSampler.name != "FlowEulerGuidanceIntervalSampler" ||
      cfg.slatSampler.name != "FlowEulerGuidanceIntervalSampler") {
    if (error) *error = "unsupported real sampler; expected FlowEulerGuidanceIntervalSampler";
    return false;
  }
  if (cfg.slatMean.size() != 8 || cfg.slatStd.size() != 8) {
    if (error) *error = "slat normalization must contain eight mean/std values";
    return false;
  }
  return true;
}

}  // namespace

PipelineStats runRealPipeline(const PipelineOptions& optsIn) {
  PipelineStats stats;
  auto log = [&](const std::string& m) { if (optsIn.log) optsIn.log(m); };
  try {
    if (!optsIn.imagePath.empty())
      return failReal(stats, "real text-to-3D mode currently requires --text; image conditioning is not part of this path");
    if (!optsIn.controlCsv.empty() || !optsIn.controlGrid.empty() || optsIn.t0 != 0.f)
      return failReal(stats, "real spatial control is not implemented; use the explicit synthetic demo for control experiments");
    if (optsIn.ssRes != 16 || optsIn.slatRes != 16)
      return failReal(stats, "real mode uses checkpoint resolutions; --ss-res/--slat-res are demo-only overrides");
    if (optsIn.text.empty()) return failReal(stats, "real-weight mode requires a text prompt");
    if (optsIn.tokenizerDir.empty()) return failReal(stats, "real text mode requires --tokenizer DIR");

    PipelineConfig cfg = PipelineConfig::defaults();
    std::string err;
    if (!optsIn.pipelineJson.empty()) {
      if (!PipelineConfig::load(optsIn.pipelineJson, cfg, &err)) return failReal(stats, "config: " + err);
    }
    if (!validateRealManifest(cfg, &err)) return failReal(stats, err);

    ClipTokenizer tokenizer;
    if (!tokenizer.load(optsIn.tokenizerDir))
      return failReal(stats, "CLIP tokenizer did not load vocab.json + merges.txt from " + optsIn.tokenizerDir);
    stats.tokenizerLoaded = true;
    log("CLIP tokenizer loaded from " + optsIn.tokenizerDir);

    // CLIP and every TRELLIS role have independent, checkpoint-local names.
    const std::string clipPath = findCheckpointFile(optsIn.weightsDir, "clip/model.safetensors", nullptr);
    if (clipPath.empty()) return failReal(stats, "required checkpoint not found: clip/model.safetensors");
    WeightStore clipWeights;
    loadStrictCheckpoint(clipPath, clipWeights, "CLIP", &err);
    if (!err.empty()) return failReal(stats, err);
    ClipTextConfig clipCfg;
    ClipTextModel clip(clipCfg, clipWeights, false);
    Tensor cond = clip.encode(tokenizer, optsIn.text);
    Tensor negCond = clip.encode(tokenizer, "");
    log("real CLIP text conditioning: " + cond.toString());
    clipWeights = WeightStore();

    const std::string ssFlowPath = findCheckpointFile(
        optsIn.weightsDir, "text_xlarge/ckpts/ss_flow_txt_dit_XL_16l8_fp16.safetensors", &err);
    if (ssFlowPath.empty()) return failReal(stats, err);
    TrellisSSFlowConfig ssCfg;
    if (!loadTrellisSSFlowConfig(sidecarFor(ssFlowPath), ssCfg, &err)) return failReal(stats, "SS flow config: " + err);
    WeightStore ssFlowWeights;
    loadStrictCheckpoint(ssFlowPath, ssFlowWeights, "SS flow", &err);
    if (!err.empty()) return failReal(stats, err);
    if (!validateTrellisSSFlowWeights(ssCfg, ssFlowWeights, &err)) return failReal(stats, "SS flow mapping: " + err);
    TrellisSSFlowModel ssFlow(ssCfg, ssFlowWeights, false);
    log("real SS flow checkpoint mapping OK (" + std::to_string(ssFlowWeights.tensorCount()) + " tensors)");

    SamplerParams ssParams = cfg.ssSampler;
    if (optsIn.ssSteps >= 0) ssParams.steps = optsIn.ssSteps;
    if (optsIn.cfgStrength >= 0) ssParams.cfgStrength = optsIn.cfgStrength;
    Rng rng(optsIn.seed);
    Tensor noise = Tensor::randomNormal({1, ssCfg.inChannels, ssCfg.resolution, ssCfg.resolution, ssCfg.resolution}, rng);
    EulerGuidanceIntervalSampler sampler(ssParams.sigmaMin);
    auto ssVelocity = [&](const Tensor& x, float t, const Tensor& c) { return ssFlow.forward(x, t, c); };
    SampleResult ssResult = sampler.sample(ssVelocity, noise, cond, negCond, ssParams);
    log("real SS flow sampling complete");
    ssFlowWeights = WeightStore();

    const std::string ssDecPath = findCheckpointFile(
        optsIn.weightsDir, "image_large/ckpts/ss_dec_conv3d_16l8_fp16.safetensors", &err);
    if (ssDecPath.empty()) return failReal(stats, err);
    TrellisSSDecoderConfig ssDecCfg;
    if (!loadTrellisSSDecoderConfig(sidecarFor(ssDecPath), ssDecCfg, &err)) return failReal(stats, "SS decoder config: " + err);
    WeightStore ssDecWeights;
    loadStrictCheckpoint(ssDecPath, ssDecWeights, "SS decoder", &err);
    if (!err.empty()) return failReal(stats, err);
    if (!validateTrellisSSDecoderWeights(ssDecCfg, ssDecWeights, &err)) return failReal(stats, "SS decoder mapping: " + err);
    TrellisSSDecoder ssDecoder(ssDecCfg, ssDecWeights, false);
    Tensor occupancy = ssDecoder.forward(ssResult.samples);
    for (float v : occupancy.data) if (v > 0.f) ++stats.ssActiveVoxels;
    log("real SS decoder occupancy: " + occupancy.toString() + ", active=" + std::to_string(stats.ssActiveVoxels));
    ssDecWeights = WeightStore();

    // The SS decoder's positive logits define the fixed sparse coordinate
    // set used by upstream slat sampling (torch.argwhere row-major order).
    SparseTensor slatInput;
    slatInput.resolution = (int)occupancy.dim(2);
    const int64_t D = occupancy.dim(2), H = occupancy.dim(3), W = occupancy.dim(4);
    for (int64_t d = 0; d < D; ++d)
      for (int64_t h = 0; h < H; ++h)
        for (int64_t w = 0; w < W; ++w) {
          const size_t off = (size_t)((d * H + h) * W + w);
          if (occupancy.data[off] > 0.f)
            slatInput.coords.push_back({(int32_t)d, (int32_t)h, (int32_t)w});
        }
    if (slatInput.coords.empty()) return failReal(stats, "real SS decoder produced an empty occupancy grid");
    stats.slatActiveVoxels = (int)slatInput.coords.size();
    slatInput.feats = Tensor::randomNormal({(int64_t)slatInput.coords.size(), 8}, rng);

    const std::string slatFlowPath = findCheckpointFile(
        optsIn.weightsDir, "text_xlarge/ckpts/slat_flow_txt_dit_XL_64l8p2_fp16.safetensors", &err);
    if (slatFlowPath.empty()) return failReal(stats, err);
    TrellisSLatFlowConfig slatCfg;
    if (!loadTrellisSLatFlowConfig(sidecarFor(slatFlowPath), slatCfg, &err)) return failReal(stats, "slat flow config: " + err);
    WeightStore slatFlowWeights;
    loadStrictCheckpoint(slatFlowPath, slatFlowWeights, "slat flow", &err);
    if (!err.empty()) return failReal(stats, err);
    if (!validateTrellisSLatFlowWeights(slatCfg, slatFlowWeights, &err)) return failReal(stats, "slat flow mapping: " + err);
    TrellisSLatFlowModel slatFlow(slatCfg, slatFlowWeights, false);
    log("real slat flow checkpoint mapping OK (" + std::to_string(slatFlowWeights.tensorCount()) + " tensors)");

    SamplerParams slatParams = cfg.slatSampler;
    if (optsIn.slatSteps >= 0) slatParams.steps = optsIn.slatSteps;
    if (optsIn.cfgStrength >= 0) slatParams.cfgStrength = optsIn.cfgStrength;
    auto slatVelocity = [&](const Tensor& x, float t, const Tensor& c) {
      SparseTensor sparse = slatInput;
      sparse.feats = x;
      return slatFlow.forward(sparse, t, c).feats;
    };
    EulerGuidanceIntervalSampler slatSampler(slatParams.sigmaMin);
    SampleResult slatResult = slatSampler.sample(slatVelocity, slatInput.feats, cond, negCond, slatParams);
    if (cfg.slatMean.size() != 8 || cfg.slatStd.size() != 8)
      return failReal(stats, "slat normalization must contain eight mean/std values");
    for (int64_t i = 0; i < slatResult.samples.dim(0); ++i)
      for (int c = 0; c < 8; ++c) {
        const size_t off = (size_t)(i * 8 + c);
        slatResult.samples.data[off] = slatResult.samples.data[off] * cfg.slatStd[c] + cfg.slatMean[c];
      }
    slatInput.feats = slatResult.samples;
    log("real slat flow sampling and normalization complete: " + slatInput.feats.toString());
    slatFlowWeights = WeightStore();

    const std::string meshDecPath = findCheckpointFile(
        optsIn.weightsDir, "image_large/ckpts/slat_dec_mesh_swin8_B_64l8m256c_fp16.safetensors", &err);
    if (meshDecPath.empty()) return failReal(stats, err);
    TrellisSLatMeshConfig meshCfg;
    if (!loadTrellisSLatMeshConfig(sidecarFor(meshDecPath), meshCfg, &err)) return failReal(stats, "mesh decoder config: " + err);
    WeightStore meshDecWeights;
    loadStrictCheckpoint(meshDecPath, meshDecWeights, "slat mesh decoder", &err);
    if (!err.empty()) return failReal(stats, err);
    if (!validateTrellisSLatMeshWeights(meshCfg, meshDecWeights, &err)) return failReal(stats, "mesh decoder mapping: " + err);
    TrellisSLatMeshDecoder meshDecoder(meshCfg, meshDecWeights, false);
    SparseTensor cubeFeatures = meshDecoder.forward(slatInput);
    log("real slat mesh decoder features: " + cubeFeatures.feats.toString() +
        ", points=" + std::to_string(cubeFeatures.coords.size()));
    meshDecWeights = WeightStore();

    std::string extractError;
    MeshData mesh = extractFlexiCubes(cubeFeatures, true, &extractError);
    if (!extractError.empty()) return failReal(stats, "FlexiCubes: " + extractError);
    if (mesh.vertices.empty() || mesh.triangles.empty())
      return failReal(stats, "FlexiCubes produced an empty mesh; no GLB was written");
    stats.vertices = static_cast<int>(mesh.vertices.size());
    stats.triangles = static_cast<int>(mesh.triangles.size());
    log("real FlexiCubes extraction: " + std::to_string(stats.vertices) + " verts, " +
        std::to_string(stats.triangles) + " tris, decoded RGB vertex colors");
    std::error_code ec;
    std::filesystem::create_directories(std::filesystem::path(optsIn.outputPath).parent_path(), ec);
    GlbOptions glbOpts;
    glbOpts.textured = false;  // real decoder colors are emitted as COLOR_0
    glbOpts.name = "pelican_real";
    if (!writeGlb(optsIn.outputPath, mesh, glbOpts, &extractError))
      return failReal(stats, "GLB: " + extractError);
    stats.ok = true;
    stats.syntheticWeights = false;
    stats.message = "wrote " + optsIn.outputPath + " (real weights, " +
                    std::to_string(stats.vertices) + " verts, " +
                    std::to_string(stats.triangles) + " tris, COLOR_0)";
    log(stats.message);
    return stats;
  } catch (const std::exception& e) {
    return failReal(stats, std::string("real pipeline: ") + e.what());
  }
}

}  // namespace trellis
