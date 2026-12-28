// trellis-cli: text/image -> GLB, C++ only.
//   trellis-cli --text "a red chair" --out out.glb [--demo] [--cpu|--gpu N]
//   trellis-cli --image prompt.ppm --out out.glb
//   trellis-cli --list-devices | --list-models
//   trellis-cli --help
#include "trellis/blas.h"
#include "trellis/config.h"
#include "trellis/pipeline.h"
#include "trellis/real_decoders.h"
#include "trellis/safetensors.h"
#include "trellis/slat_flow.h"
#include "trellis/slat_mesh.h"
#include "trellis/trellis_flow.h"
#include "trellis/vulkan_backend.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

namespace {
void usage() {
  std::cout <<
    "trellis-cli --text \"prompt\" [--image file.ppm] [--out file.glb]\n"
    "Options:\n"
    "  --text STR          text prompt (CLIP)\n"
    "  --image FILE.ppm    image prompt (DINOv2; PPM format)\n"
    "  --out FILE.glb      output path (default output.glb)\n"
    "  --weights DIR       real checkpoint tree (implies --real; recursive)\n"
    "  --real              strict real-weight mode; no synthetic fallback\n"
    "  --tokenizer DIR     dir with vocab.json + merges.txt (required for real text)\n"
    "  --pipeline FILE     pipeline.json manifest (default: built-in)\n"
    "  --blas FILE         optional native OpenBLAS cblas library (or TRELLIS_OPENBLAS)\n"
    "  --seed N            RNG seed (default 42)\n"
    "  --ss-res N          sparse-structure latent resolution (default 16)\n"
    "  --slat-res N        slat latent resolution (default 16)\n"
    "  --steps N           sampler steps for both stages (overrides config)\n"
    "  --cfg F             CFG strength (default from config)\n"
    "  --t0 F              spatial-control blend point (0 = off)\n"
    "  --control-csv FILE  superquadric template CSV (scpr spatial control)\n"
    "  --control-grid FILE raw 64^3 .u8 voxel grid\n"
    "  --image-res N       DINOv2 input size, multiple of 14 (default 224)\n"
    "  --no-texture        untextured GLB\n"
    "  --no-simplify       skip mesh decimation\n"
    "  --demo              explicitly synthetic small fast config (8^3 latents, 4 steps)\n"
    "  --cpu               force CPU backend (default)\n"
    "  --gpu N             Vulkan device ordinal (0-based, names printed first)\n"
    "  --gpu-name STR      Vulkan device name substring (or TRELLIS_GPU env)\n"
    "  --list-devices      enumerate Vulkan devices and exit\n"
    "  --list-models       list models from --pipeline manifest and exit\n"
    "  --inspect-weights FILE\n"
    "                      list safetensors header metadata without reading data\n"
    "  --ss-flow-check FILE\n"
    "                      validate TRELLIS SS flow names/shapes (metadata only)\n"
    "  --ss-flow-config FILE\n"
    "                      SS flow .json sidecar required by --ss-flow-check\n"
    "  --slat-flow-check FILE\n"
    "                      validate real SLatFlowModel names/shapes (metadata only)\n"
    "  --slat-flow-config FILE\n"
    "                      SLat flow .json sidecar required by --slat-flow-check\n"
    "  --ss-dec-check FILE\n"
    "                      validate real SS decoder names/shapes (metadata only)\n"
    "  --ss-dec-config FILE\n"
    "                      SS decoder .json sidecar required by --ss-dec-check\n"
    "  --mesh-dec-check FILE\n"
    "                      validate real slat mesh decoder names/shapes (metadata only)\n"
    "  --mesh-dec-config FILE\n"
    "                      mesh decoder .json sidecar required by --mesh-dec-check\n"
    "  --help              this help\n";
}
}  // namespace

int main(int argc, char** argv) {
  trellis::PipelineOptions opts;
  int gpuOrdinal = -1;
  std::string gpuName;
  bool wantGpu = false, listDevices = false, listModels = false;
  std::string inspectWeights, ssFlowCheck, ssFlowConfig, blasPath;
  std::string slatFlowCheck, slatFlowConfig, ssDecCheck, ssDecConfig, meshDecCheck, meshDecConfig;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&](const char* flag) -> std::string {
      if (i + 1 >= argc) { std::cerr << flag << " needs a value\n"; std::exit(2); }
      return argv[++i];
    };
    if (a == "--help") { usage(); return 0; }
    else if (a == "--text") opts.text = next("--text");
    else if (a == "--image") opts.imagePath = next("--image");
    else if (a == "--out") opts.outputPath = next("--out");
    else if (a == "--weights") { opts.weightsDir = next("--weights"); opts.realWeights = true; }
    else if (a == "--real" || a == "--real-weights") opts.realWeights = true;
    else if (a == "--tokenizer") opts.tokenizerDir = next("--tokenizer");
    else if (a == "--pipeline") opts.pipelineJson = next("--pipeline");
    else if (a == "--blas") blasPath = next("--blas");
    else if (a == "--seed") opts.seed = std::stoull(next("--seed"));
    else if (a == "--ss-res") opts.ssRes = std::stoi(next("--ss-res"));
    else if (a == "--slat-res") opts.slatRes = std::stoi(next("--slat-res"));
    else if (a == "--steps") { opts.ssSteps = std::stoi(next("--steps")); opts.slatSteps = opts.ssSteps; }
    else if (a == "--cfg") opts.cfgStrength = std::stof(next("--cfg"));
    else if (a == "--t0") opts.t0 = std::stof(next("--t0"));
    else if (a == "--control-csv") opts.controlCsv = next("--control-csv");
    else if (a == "--control-grid") opts.controlGrid = next("--control-grid");
    else if (a == "--image-res") opts.imageRes = std::stoi(next("--image-res"));
    else if (a == "--no-texture") opts.textured = false;
    else if (a == "--no-simplify") opts.simplify = false;
    else if (a == "--demo") opts.demo = true;
    else if (a == "--cpu") wantGpu = false;
    else if (a == "--gpu") { wantGpu = true; gpuOrdinal = std::stoi(next("--gpu")); }
    else if (a == "--gpu-name") { wantGpu = true; gpuName = next("--gpu-name"); }
    else if (a == "--list-devices") listDevices = true;
    else if (a == "--list-models") listModels = true;
    else if (a == "--inspect-weights") inspectWeights = next("--inspect-weights");
    else if (a == "--ss-flow-check") ssFlowCheck = next("--ss-flow-check");
    else if (a == "--ss-flow-config") ssFlowConfig = next("--ss-flow-config");
    else if (a == "--slat-flow-check") slatFlowCheck = next("--slat-flow-check");
    else if (a == "--slat-flow-config") slatFlowConfig = next("--slat-flow-config");
    else if (a == "--ss-dec-check") ssDecCheck = next("--ss-dec-check");
    else if (a == "--ss-dec-config") ssDecConfig = next("--ss-dec-config");
    else if (a == "--mesh-dec-check") meshDecCheck = next("--mesh-dec-check");
    else if (a == "--mesh-dec-config") meshDecConfig = next("--mesh-dec-config");
    else { std::cerr << "unknown option: " << a << "\n"; usage(); return 2; }
  }
  if (!inspectWeights.empty()) {
    trellis::SafeTensorsFile file;
    std::string err;
    if (!file.loadHeader(inspectWeights, &err)) {
      std::cerr << "inspect: " << err << "\n";
      return 1;
    }
    std::vector<std::string> names = file.names();
    std::sort(names.begin(), names.end());
    std::cout << "safetensors: " << inspectWeights << "\n"
              << "tensors: " << file.tensorCount() << " (header only; data not read)\n";
    for (const auto& name : names) {
      const trellis::SafeTensorInfo* info = file.info(name);
      std::cout << "  " << name << "  " << trellis::dtypeName(info->dtype) << "  [";
      for (size_t i = 0; i < info->shape.size(); ++i) {
        if (i) std::cout << ",";
        std::cout << info->shape[i];
      }
      std::cout << "]\n";
    }
    return 0;
  }
  if (!ssFlowCheck.empty()) {
    if (ssFlowConfig.empty()) {
      std::cerr << "--ss-flow-check requires --ss-flow-config FILE\n";
      return 2;
    }
    trellis::TrellisSSFlowConfig cfg;
    std::string err;
    if (!trellis::loadTrellisSSFlowConfig(ssFlowConfig, cfg, &err)) {
      std::cerr << "SS flow config: " << err << "\n";
      return 1;
    }
    trellis::WeightStore ws;
    if (!ws.loadFile(ssFlowCheck, &err)) {
      std::cerr << "SS flow checkpoint: " << err << "\n";
      return 1;
    }
    if (!trellis::validateTrellisSSFlowWeights(cfg, ws, &err)) {
      std::cerr << "SS flow mapping mismatch: " << err << "\n";
      return 1;
    }
    std::cout << "SS flow checkpoint mapping OK: "
              << trellis::trellisSSFlowTensorMap(cfg).size()
              << " tensors (metadata only; data not read)\n";
    return 0;
  }
  if (!slatFlowCheck.empty()) {
    if (slatFlowConfig.empty()) { std::cerr << "--slat-flow-check requires --slat-flow-config FILE\n"; return 2; }
    trellis::TrellisSLatFlowConfig cfg;
    std::string err;
    if (!trellis::loadTrellisSLatFlowConfig(slatFlowConfig, cfg, &err)) { std::cerr << "SLat flow config: " << err << "\n"; return 1; }
    trellis::WeightStore ws;
    if (!ws.loadFile(slatFlowCheck, &err)) { std::cerr << "SLat flow checkpoint: " << err << "\n"; return 1; }
    if (!trellis::validateTrellisSLatFlowWeights(cfg, ws, &err)) { std::cerr << "SLat flow mapping mismatch: " << err << "\n"; return 1; }
    std::cout << "SLat flow checkpoint mapping OK: " << trellis::trellisSLatFlowTensorMap(cfg).size()
              << " tensors (metadata only; data not read)\n";
    return 0;
  }
  if (!ssDecCheck.empty()) {
    if (ssDecConfig.empty()) { std::cerr << "--ss-dec-check requires --ss-dec-config FILE\n"; return 2; }
    trellis::TrellisSSDecoderConfig cfg;
    std::string err;
    if (!trellis::loadTrellisSSDecoderConfig(ssDecConfig, cfg, &err)) { std::cerr << "SS decoder config: " << err << "\n"; return 1; }
    trellis::WeightStore ws;
    if (!ws.loadFile(ssDecCheck, &err)) { std::cerr << "SS decoder checkpoint: " << err << "\n"; return 1; }
    if (!trellis::validateTrellisSSDecoderWeights(cfg, ws, &err)) { std::cerr << "SS decoder mapping mismatch: " << err << "\n"; return 1; }
    std::cout << "SS decoder checkpoint mapping OK: " << trellis::trellisSSDecoderTensorMap(cfg).size()
              << " tensors (metadata only; data not read)\n";
    return 0;
  }
  if (!meshDecCheck.empty()) {
    if (meshDecConfig.empty()) { std::cerr << "--mesh-dec-check requires --mesh-dec-config FILE\n"; return 2; }
    trellis::TrellisSLatMeshConfig cfg;
    std::string err;
    if (!trellis::loadTrellisSLatMeshConfig(meshDecConfig, cfg, &err)) { std::cerr << "mesh decoder config: " << err << "\n"; return 1; }
    trellis::WeightStore ws;
    if (!ws.loadFile(meshDecCheck, &err)) { std::cerr << "mesh decoder checkpoint: " << err << "\n"; return 1; }
    if (!trellis::validateTrellisSLatMeshWeights(cfg, ws, &err)) { std::cerr << "mesh decoder mapping mismatch: " << err << "\n"; return 1; }
    std::cout << "slat mesh decoder checkpoint mapping OK: " << trellis::trellisSLatMeshTensorMap(cfg).size()
              << " tensors (metadata only; data not read)\n";
    return 0;
  }
  if (listDevices) {
    trellis::VulkanBackend backend;
    auto devices = backend.enumerate();
    if (devices.empty()) std::cout << "No Vulkan devices found (CPU-only).\n";
    return 0;
  }
  if (listModels) {
    trellis::PipelineConfig cfg = trellis::PipelineConfig::defaults();
    std::string err;
    if (!opts.pipelineJson.empty() && !trellis::PipelineConfig::load(opts.pipelineJson, cfg, &err)) {
      std::cerr << "config: " << err << "\n";
      return 1;
    }
    std::cout << "Pipeline: " << cfg.name << "\n";
    for (auto& kv : cfg.models) std::cout << "  " << kv.first << " = " << kv.second << "\n";
    std::cout << "  text_cond_model = " << cfg.textCondModel << "\n";
    std::cout << "  image_cond_model = " << cfg.imageCondModel << "\n";
    std::cout << "  ss_sampler: steps=" << cfg.ssSampler.steps << " cfg=" << cfg.ssSampler.cfgStrength
              << " interval=[" << cfg.ssSampler.cfgIntervalLo << "," << cfg.ssSampler.cfgIntervalHi << "]\n";
    return 0;
  }
  if (opts.text.empty() && opts.imagePath.empty()) { usage(); return 2; }

  if (!blasPath.empty() || std::getenv("TRELLIS_OPENBLAS")) {
    std::string blasError;
    if (!trellis::initializeNativeBlas(blasPath, &blasError)) {
      std::cerr << "BLAS: " << blasError << "\n";
      return 1;
    }
  }
  std::cout << "[trellis] compute backend: " << trellis::nativeBlasDescription() << std::endl;

  std::string deviceLog;
  trellis::VulkanBackend backend;
  // Device selection happens even on CPU runs only when requested; the
  // pipeline itself currently runs on CPU (Vulkan matmul is exposed via
  // tests/backend), but selection + naming is validated here.
  trellis::selectDevice(backend, gpuOrdinal, gpuName, wantGpu, &deviceLog);
  if (!deviceLog.empty()) std::cout << deviceLog << "\n";

  opts.log = [](const std::string& m) { std::cout << "[trellis] " << m << std::endl; };
  auto stats = trellis::runPipeline(opts);
  if (!stats.ok) {
    std::cerr << "FAILED: " << stats.message << "\n";
    return 1;
  }
  std::cout << stats.message << "\n";
  if (stats.syntheticWeights) std::cout << "(synthetic weights: demo output, not a real TRELLIS model)\n";
  return 0;
}
