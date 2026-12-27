#include "trellis/pipeline.h"
#include "scpr/scpr.h"
#include "trellis/clip_text.h"
#include "trellis/conv3d_vae.h"
#include "trellis/dinov2.h"
#include "trellis/dit.h"
#include "trellis/euler_sampler.h"
#include "trellis/glb.h"
#include "trellis/image_ppm.h"
#include "trellis/tokenizer.h"
#include "trellis/weights.h"
#include <cmath>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace trellis {

// Implemented in real_pipeline.cpp.  Keeping this entry point separate makes
// it impossible for the demo loader to be selected accidentally by a real
// checkpoint invocation.
PipelineStats runRealPipeline(const PipelineOptions& opts);

namespace {

std::vector<scpr::Superquadric> loadTemplatesCsv(const std::string& path) {
  std::ifstream f(path);
  std::vector<scpr::Superquadric> out;
  std::string line;
  while (std::getline(f, line)) {
    if (line.empty() || line[0] == '#') continue;
    for (auto& c : line) if (c == ',') c = ' ';
    std::istringstream ss(line);
    scpr::Superquadric sq;
    std::string idToken;
    ss >> idToken >> sq.scale.x >> sq.scale.y >> sq.scale.z >> sq.e1 >> sq.e2 >> sq.translation.x >>
        sq.translation.y >> sq.translation.z;
    for (int i = 0; i < 9; ++i) ss >> sq.rotation[i];
    out.push_back(sq);
  }
  return out;
}

// Build a [1,1,64,64,64] occupancy tensor from scpr (CSV) or a raw .u8 grid.
// scpr uses C-order [x,y,z] (z fastest), exactly like this contiguous tensor.
bool buildControlOccupancy(const PipelineOptions& opts, Tensor& occ, std::string* error) {
  std::vector<uint8_t> grid;
  int res = 64;
  if (!opts.controlGrid.empty()) {
    std::ifstream in(opts.controlGrid, std::ios::binary);
    if (!in) { if (error) *error = "cannot open control grid " + opts.controlGrid; return false; }
    grid.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    if (grid.size() != (size_t)64 * 64 * 64) { if (error) *error = "control grid must be 64^3 bytes"; return false; }
  } else if (!opts.controlCsv.empty()) {
    auto prims = loadTemplatesCsv(opts.controlCsv);
    if (prims.empty()) { if (error) *error = "no superquadrics in " + opts.controlCsv; return false; }
    std::vector<scpr::Mesh> parts;
    for (auto sq : prims) { sq.resolution = 40; parts.push_back(scpr::makeSuperquadric(sq)); }
    scpr::Mesh merged = scpr::mergeMeshes(parts);
    scpr::Vec3 center; float scale;
    scpr::normalizeMesh(merged, center, scale);
    scpr::VoxelGrid vg = scpr::voxelize(merged, 64, true);
    grid = vg.data;
  } else {
    return false;
  }
  occ = Tensor({1, 1, res, res, res});
  for (size_t i = 0; i < grid.size(); ++i) occ.data[i] = grid[i] ? 1.f : 0.f;
  return true;
}

}  // namespace

PipelineStats runPipeline(const PipelineOptions& optsIn) {
  PipelineOptions opts = optsIn;
  PipelineStats stats;
  auto log = [&](const std::string& m) { if (opts.log) opts.log(m); };

  const bool realRequested = opts.realWeights || !opts.weightsDir.empty();
  if (opts.demo && realRequested) {
    stats.message = "--demo is synthetic-only and cannot be combined with --real/--weights";
    return stats;
  }
  if (realRequested) {
    if (opts.weightsDir.empty()) {
      stats.message = "real-weight mode requires --weights DIR";
      return stats;
    }
    return runRealPipeline(opts);
  }
  if (!opts.demo) {
    // Synthetic weights are an explicit demo mode, never an implicit fallback
    // for an invocation that omitted the real checkpoint directory.
    stats.message = "no real weights selected; use --weights DIR for real inference or --demo for synthetic demo mode";
    return stats;
  }

  PipelineConfig cfg = PipelineConfig::defaults();
  if (!opts.pipelineJson.empty()) {
    std::string err;
    if (!PipelineConfig::load(opts.pipelineJson, cfg, &err)) {
      stats.message = "config: " + err;
      return stats;
    }
  }
  if (cfg.slatMean.size() != 8 || cfg.slatStd.size() != 8) {
    stats.message = "config: slat normalization must contain eight mean/std values";
    return stats;
  }
  if (opts.demo) {
    opts.ssRes = 8;
    opts.slatRes = 8;
    if (opts.ssSteps < 0) opts.ssSteps = 4;
    if (opts.slatSteps < 0) opts.slatSteps = 4;
  }
  if (opts.ssSteps < 0) opts.ssSteps = cfg.ssSampler.steps;
  if (opts.slatSteps < 0) opts.slatSteps = cfg.slatSampler.steps;
  if (opts.cfgStrength < 0) opts.cfgStrength = cfg.ssSampler.cfgStrength;

  WeightStore ws;
  if (!opts.weightsDir.empty()) {
    std::string err;
    if (!ws.loadDir(opts.weightsDir, &err)) {
      stats.message = "weights: " + err;
      return stats;
    }
    log("loaded " + std::to_string(ws.tensorCount()) + " weight tensors from " + opts.weightsDir);
  } else {
    log("no weights dir: using deterministic synthetic weights (NOT a real model)");
  }
  stats.syntheticWeights = ws.synthetic();

  ClipTokenizer tok;
  if (!opts.tokenizerDir.empty() && tok.load(opts.tokenizerDir)) {
    stats.tokenizerLoaded = true;
    log("CLIP tokenizer loaded from " + opts.tokenizerDir);
  } else {
    log("CLIP tokenizer: hash fallback (no vocab.json/merges.txt)");
  }

  // --- Conditioning -------------------------------------------------------
  Tensor cond, negCond;
  int condDim = 768;
  if (!opts.imagePath.empty()) {
    Image img;
    std::string err;
    if (!loadPpm(opts.imagePath, img, &err)) { stats.message = "image: " + err; return stats; }
    DINOv2Config dcfg;
    DINOv2Model dino(dcfg, ws);
    Tensor input = preprocessImage(img, opts.imageRes);
    cond = dino.encode(input);
    negCond = Tensor(cond.shape, 0.f);  // Python: zeros_like(cond)
    condDim = dcfg.hidden;
    log("DINOv2 image conditioning: " + cond.toString());
  } else {
    if (opts.text.empty()) { stats.message = "no text prompt or image given"; return stats; }
    ClipTextConfig ccfg;
    ClipTextModel clip(ccfg, ws);
    cond = clip.encode(tok, opts.text);
    negCond = clip.encode(tok, "");
    condDim = ccfg.hidden;
    log("CLIP text conditioning: " + cond.toString());
  }
  stats.syntheticWeights = ws.synthetic();

  Rng rng(opts.seed);
  EulerGuidanceIntervalSampler sampler(1e-5f);

  // --- Sparse structure ---------------------------------------------------
  DitConfig ssCfg;
  ssCfg.inChannels = 4;
  ssCfg.condDim = condDim;
  if (opts.demo) { ssCfg.hidden = 128; ssCfg.numLayers = 3; ssCfg.numHeads = 4; ssCfg.patch = 2; }
  else { ssCfg.hidden = 256; ssCfg.numLayers = 6; ssCfg.numHeads = 8; ssCfg.patch = 2; }
  DitFlowModel ssFlow(ssCfg, ws, "ss_flow");
  Tensor noise = Tensor::randomNormal({1, 4, opts.ssRes, opts.ssRes, opts.ssRes}, rng);
  Tensor* controlLatent = nullptr;
  Tensor controlTensor;
  if ((!opts.controlCsv.empty() || !opts.controlGrid.empty()) && opts.t0 > 0.f) {
    Tensor occ;
    std::string err;
    if (buildControlOccupancy(opts, occ, &err)) {
      SparseStructureEncoder encoder(ws, "ss_enc");
      controlTensor = encoder.forward(occ);  // [1,4,16,16,16]
      if ((int)controlTensor.dim(2) != opts.ssRes)
        controlTensor = ops::interpolateTrilinear(controlTensor, opts.ssRes, opts.ssRes, opts.ssRes);
      controlLatent = &controlTensor;
      log("spatial control latent: " + controlTensor.toString() + " (t0=" + std::to_string(opts.t0) + ")");
    } else {
      log("spatial control ignored: " + err);
    }
  }
  SamplerParams ssParams = cfg.ssSampler;
  ssParams.steps = opts.ssSteps;
  ssParams.cfgStrength = (float)opts.cfgStrength;
  auto ssVelocity = [&](const Tensor& x, float t, const Tensor& c) { return ssFlow.forward(x, t, c); };
  auto ssResult = sampler.sample(ssVelocity, noise, cond, negCond, ssParams, controlLatent, opts.t0);

  SSDecoderConfig decCfg;
  decCfg.latentRes = opts.ssRes;
  SparseStructureDecoder ssDec(decCfg, ws, "ss_dec");
  Tensor occLogits = ssDec.forward(ssResult.samples);
  int outRes = (int)occLogits.dim(2);
  std::vector<float> occData(occLogits.data.begin(), occLogits.data.end());
  // Count active voxels at the decoded resolution.
  for (float v : occLogits.data) if (v > 0.f) ++stats.ssActiveVoxels;
  log("SS occupancy " + std::to_string(outRes) + "^3, active=" + std::to_string(stats.ssActiveVoxels));

  // --- Slat ----------------------------------------------------------------
  DitConfig slatCfg;
  slatCfg.inChannels = 8;
  slatCfg.condDim = condDim;
  if (opts.demo) { slatCfg.hidden = 128; slatCfg.numLayers = 3; slatCfg.numHeads = 4; slatCfg.patch = 2; }
  else { slatCfg.hidden = 256; slatCfg.numLayers = 6; slatCfg.numHeads = 8; slatCfg.patch = 2; }
  DitFlowModel slatFlow(slatCfg, ws, "slat_flow");
  Tensor slatNoise = Tensor::randomNormal({1, 8, opts.slatRes, opts.slatRes, opts.slatRes}, rng);
  SamplerParams slatParams = cfg.slatSampler;
  slatParams.steps = opts.slatSteps;
  slatParams.cfgStrength = (float)opts.cfgStrength;
  auto slatVelocity = [&](const Tensor& x, float t, const Tensor& c) { return slatFlow.forward(x, t, c); };
  auto slatResult = sampler.sample(slatVelocity, slatNoise, cond, negCond, slatParams);
  Tensor slat = ops::denormalizeLatent(slatResult.samples, cfg.slatMean, cfg.slatStd);

  // Mask slat latent to the decoded occupancy (downsampled to slatRes):
  // voxels inactive in the SS decode stay zero, mirroring sparse structure.
  if (outRes > 0 && opts.slatRes > 0) {
    int stride = std::max(1, outRes / opts.slatRes);
    for (int d = 0; d < opts.slatRes; ++d)
      for (int h = 0; h < opts.slatRes; ++h)
        for (int w = 0; w < opts.slatRes; ++w) {
          float v = occLogits.data[(size_t)(d * stride * outRes * outRes + h * stride * outRes + w * stride)];
          if (v <= 0.f) {
            for (int c = 0; c < 8; ++c)
              slat.data[(size_t)((c * opts.slatRes + d) * opts.slatRes * opts.slatRes + h * opts.slatRes + w)] = 0.f;
          } else {
            ++stats.slatActiveVoxels;
          }
        }
  }

  SlatDecoderConfig slatDecCfg;
  slatDecCfg.latentRes = opts.slatRes;
  SlatMeshDecoder slatDec(slatDecCfg, ws, "slat_dec_mesh");
  Tensor field = slatDec.forward(slat);  // [1,4,2R,2R,2R]
  int fr = (int)field.dim(2);
  std::vector<float> density((size_t)fr * fr * fr), fieldFlat(field.data.begin(), field.data.end());
  // Density = sigmoid(channel 0); RGB channels 1..3 kept in fieldFlat.
  for (size_t i = 0; i < density.size(); ++i) density[i] = 1.f / (1.f + std::exp(-field.data[i]));

  // Density threshold: 0.5 on the sigmoid is the trained operating point;
  // lower thresholds are a documented degradation for synthetic weights
  // (whose uncalibrated fields may sit entirely below 0.5).
  MeshData mesh;
  for (float iso : {0.5f, 0.35f, 0.2f, 0.1f}) {
    mesh = marchingTetrahedra(density, fr, fr, fr, iso);
    if (!mesh.triangles.empty()) break;
  }
  if (mesh.triangles.empty()) {
    // Fallback: extract from the SS occupancy logits directly so a GLB is
    // always produced (documented degradation).
    log("density field empty; falling back to SS occupancy mesh");
    mesh = marchingTetrahedra(occData, outRes, outRes, outRes, 0.0f);
    if (mesh.triangles.empty()) {
      double meanLogit = 0;
      for (float v : occData) meanLogit += v;
      meanLogit /= std::max<size_t>(1, occData.size());
      mesh = marchingTetrahedra(occData, outRes, outRes, outRes, (float)meanLogit);
    }
  }
  if (mesh.triangles.empty()) { stats.message = "mesh extraction produced no triangles"; return stats; }
  std::array<float, 3> center; float scale = 1;
  normalizeMesh(mesh, center, scale);
  if (opts.simplify) mesh = simplifyMesh(mesh, 0.004f);
  stats.vertices = (int)mesh.vertices.size();
  stats.triangles = (int)mesh.triangles.size();

  std::error_code ec;
  std::filesystem::create_directories(std::filesystem::path(opts.outputPath).parent_path(), ec);
  GlbOptions glbOpts;
  glbOpts.textured = opts.textured && !mesh.triangles.empty();
  if (glbOpts.textured) {
    MeshData texturedMesh;
    glbOpts.pngBytes = bakeTexture(mesh, fieldFlat, fr, fr, fr, 256, texturedMesh);
    if (!glbOpts.pngBytes.empty()) mesh = texturedMesh;
    else glbOpts.textured = false;
  }
  std::string err;
  if (!writeGlb(opts.outputPath, mesh, glbOpts, &err)) { stats.message = "GLB: " + err; return stats; }
  stats.ok = true;
  stats.message = "wrote " + opts.outputPath + " (" + std::to_string(stats.vertices) + " verts, " +
                  std::to_string(stats.triangles) + " tris, textured=" + (glbOpts.textured ? "yes" : "no") + ")";
  log(stats.message);
  return stats;
}

}  // namespace trellis
