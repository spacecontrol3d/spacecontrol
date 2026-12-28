// trellis_cpp unit + integration tests. All expected values are computed
// independently (hand-derived / reference formulas), not from the code under
// test. Vulkan parity is skipped gracefully when no device is present.
#include "trellis/blas.h"
#include "trellis/clip_text.h"
#include "trellis/config.h"
#include "trellis/dinov2.h"
#include "trellis/euler_sampler.h"
#include "trellis/flexicubes.h"
#include "trellis/glb.h"
#include "trellis/hf_cache.h"
#include "trellis/json.h"
#include "trellis/marching.h"
#include "trellis/pipeline.h"
#include "trellis/png.h"
#include "trellis/real_decoders.h"
#include "trellis/safetensors.h"
#include "trellis/sha256.h"
#include "trellis/slat_flow.h"
#include "trellis/slat_mesh.h"
#include "trellis/tokenizer.h"
#include "trellis/trellis_flow.h"
#include "trellis/vulkan_backend.h"
#include "trellis/weights.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

namespace {
int failures = 0;
void check(bool cond, const std::string& name) {
  if (cond) std::cout << "  ok: " << name << std::endl;
  else { std::cout << "  FAIL: " << name << std::endl; ++failures; }
}
bool near(float a, float b, float tol = 1e-5f) { return std::fabs(a - b) <= tol; }
bool nearVec(const trellis::Tensor& t, const std::vector<float>& expect, float tol = 1e-5f) {
  if (t.data.size() != expect.size()) return false;
  for (size_t i = 0; i < expect.size(); ++i) if (!near(t.data[i], expect[i], tol)) return false;
  return true;
}

void testJson() {
  std::cout << "json\n";
  trellis::Json j;
  check(trellis::parseJson(R"({"a": 1, "b": [1.5, true, null], "s": "x\ny"})", j), "parse");
  check(j.getInt("a", -1) == 1, "int field");
  check(j.find("b") && j.find("b")->asArray().size() == 3, "array field");
  check(j.find("s")->asString() == std::string("x\ny"), "escape decode");
  std::string dumped = trellis::dumpJson(j);
  trellis::Json j2;
  check(trellis::parseJson(dumped, j2) && j2.getInt("a", 0) == 1, "roundtrip");
  check(!trellis::parseJson("{bad", j), "reject bad json");
}

void testSha256() {
  std::cout << "sha256\n";
  check(trellis::Sha256::hashBytes("", 0) ==
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        "empty vector");
  check(trellis::Sha256::hashBytes("abc", 3) ==
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        "abc vector");
}

void testSafeTensors() {
  std::cout << "safetensors\n";
  std::string path = "build/test_weights.safetensors";
  std::filesystem::create_directories("build");
  std::vector<std::pair<std::string, std::pair<std::vector<int64_t>, std::vector<float>>>> tensors;
  tensors.push_back({"w", {{2, 2}, {1, 2, 3, 4}}});
  tensors.push_back({"b", {{3}, {0.5f, -1.5f, 2.5f}}});
  check(trellis::writeSafeTensors(path, tensors), "write");
  trellis::SafeTensorsFile f;
  check(f.load(path), "load");
  check(f.tensorCount() == 2, "count");
  std::vector<float> out; std::vector<int64_t> shape;
  check(f.getFloat("w", out, &shape) && shape == std::vector<int64_t>({2, 2}) &&
            out == std::vector<float>({1, 2, 3, 4}),
        "read F32");
  check(near(trellis::halfToFloat(0x3C00), 1.0f), "fp16 1.0");
  check(near(trellis::halfToFloat(0x3555), 0.333251953f, 1e-6f), "fp16 1/3");
  check(trellis::floatToHalf(1.0f) == 0x3C00, "float->fp16");
  check(near(trellis::bf16ToFloat(0x3F80), 1.0f), "bf16 1.0");

  // A safetensors header can be inspected even when the data section is
  // absent (e.g. a range download containing only the header).
  std::ifstream in(path, std::ios::binary);
  uint64_t headerLen = 0;
  in.read(reinterpret_cast<char*>(&headerLen), 8);
  std::vector<char> headerBytes((size_t)headerLen + 8);
  in.seekg(0);
  in.read(headerBytes.data(), (std::streamsize)headerBytes.size());
  const std::string headerOnly = "build/test_weights_header_only.safetensors";
  {
    std::ofstream out(headerOnly, std::ios::binary);
    out.write(headerBytes.data(), (std::streamsize)headerBytes.size());
  }
  trellis::SafeTensorsFile headerFile;
  check(headerFile.loadHeader(headerOnly) && headerFile.tensorCount() == 2,
        "header-only metadata load");
  std::vector<float> unavailable;
  check(!headerFile.getFloat("w", unavailable), "truncated tensor data is rejected");

  auto writeRawHeader = [](const std::string& path, const std::string& text) {
    std::ofstream out(path, std::ios::binary);
    uint64_t length = text.size();
    out.write(reinterpret_cast<const char*>(&length), 8);
    out.write(text.data(), (std::streamsize)text.size());
  };
  writeRawHeader("build/test_bad_dtype.safetensors",
                 R"({"w":{"dtype":"F8_E4M3","shape":[1],"data_offsets":[0,1]}})");
  trellis::SafeTensorsFile badDtype;
  check(!badDtype.loadHeader("build/test_bad_dtype.safetensors"), "unsupported dtype is rejected");
  writeRawHeader("build/test_bad_offsets.safetensors",
                 R"({"w":{"dtype":"F32","shape":[1],"data_offsets":[4,0]}})");
  trellis::SafeTensorsFile badOffsets;
  check(!badOffsets.loadHeader("build/test_bad_offsets.safetensors"), "reversed offsets are rejected");
  writeRawHeader("build/test_bad_metadata.safetensors", R"({"w":42})");
  trellis::SafeTensorsFile badMetadata;
  check(!badMetadata.loadHeader("build/test_bad_metadata.safetensors"), "malformed tensor entry is rejected");
}

void testTensorOps() {
  std::cout << "tensor ops\n";
  trellis::Tensor a({2, 2}, 0.f), b({2, 2}, 0.f);
  a.data = {1, 2, 3, 4};
  b.data = {5, 6, 7, 8};
  check(nearVec(trellis::ops::matmul(a, b), {19, 22, 43, 50}), "matmul");
  check(nearVec(trellis::ops::softmax(trellis::Tensor({3}, 0.f), -1),
                {0.3333333f, 0.3333333f, 0.3333333f}, 1e-6f), "softmax uniform");
  trellis::Tensor lnInput({2}, 0.f);
  lnInput.data = {1, 3};
  // mean 2, var 1 -> [-1, 1]
  check(nearVec(trellis::ops::layernorm(lnInput, nullptr, nullptr, -1, 0.f), {-1, 1}), "layernorm");
  check(near(trellis::ops::gelu(trellis::Tensor({1}, 0.f)).data[0], 0.f), "gelu(0)");
  check(near(trellis::ops::gelu(trellis::Tensor({1}, 1.f)).data[0], 0.8413447f, 1e-6f), "gelu(1)");
  // conv2d: 3x3 input, 2x2 ones kernel, stride 1 -> [[12,16],[24,28]]
  trellis::Tensor x({1, 1, 3, 3}, 0.f), w({1, 1, 2, 2}, 1.f);
  x.data = {1, 2, 3, 4, 5, 6, 7, 8, 9};
  check(nearVec(trellis::ops::conv2d(x, w), {12, 16, 24, 28}), "conv2d");
  // conv3d: 2x2x2 input all ones, kernel 2^3 ones -> single output 8
  trellis::Tensor x3({1, 1, 2, 2, 2}, 1.f), w3({1, 1, 2, 2, 2}, 1.f);
  check(nearVec(trellis::ops::conv3d(x3, w3), {8}), "conv3d");
  // linear: x [1,2] * W^T, W = [[1,0],[0,1],[1,1]] -> [2, 4, 6]
  trellis::Tensor lx({1, 2}, 0.f), lw({3, 2}, 0.f);
  lx.data = {2, 4};
  lw.data = {1, 0, 0, 1, 1, 1};
  check(nearVec(trellis::ops::linear(lx, lw), {2, 4, 6}), "linear");
  // embedding
  trellis::Tensor ids({2}, 0.f), table({3, 2}, 0.f);
  ids.data = {1, 2};
  table.data = {10, 11, 20, 21, 30, 31};
  check(nearVec(trellis::ops::embedding(ids, table), {20, 21, 30, 31}), "embedding");
  // normalizeLatent: (x - mean)/std per channel
  trellis::Tensor lat({1, 2, 2}, 0.f);
  lat.data = {1, 2, 3, 4};
  auto normed = trellis::ops::normalizeLatent(lat, {1, 3}, {1, 2});
  check(nearVec(normed, {0, 1, 0, 0.5f}), "normalizeLatent");
}

void testTokenizer() {
  std::cout << "tokenizer\n";
  std::filesystem::create_directories("build/tok");
  {
    std::ofstream v("build/tok/vocab.json");
    v << R"({"h": 0, "i": 1, "!": 2, "!</w>": 6, "hi</w>": 7})";
  }
  {
    std::ofstream m("build/tok/merges.txt");
    m << "#version: 0.2\nh i</w>\n";
  }
  trellis::ClipTokenizer tok;
  check(tok.load("build/tok"), "load synthetic vocab");
  auto ids = tok.encodeUnpadded(" hi");
  check(ids.size() == 3 && ids[0] == 49406 && ids[1] == 7 && ids[2] == 49407,
        "BPE applies CLIP end-of-word marker (got " + std::to_string(ids.size() > 1 ? (int)ids[1] : -1) + ")");
  auto ids2 = tok.encodeUnpadded("hi!");
  check(ids2.size() == 4 && ids2[1] == 7 && ids2[2] == 6, "word + punctuation pieces");
  auto padded = tok.encode("hi!");
  check(padded.size() == 77 && padded[0] == 49406, "padded to 77");
  trellis::ClipTokenizer fallback;
  auto fids = fallback.encodeUnpadded("hello world");
  check(fids.size() == 4 && fids.front() == 49406 && fids.back() == 49407, "hash fallback shape");
}

void testSampler() {
  std::cout << "sampler\n";
  auto grid = trellis::EulerGuidanceIntervalSampler::timeGrid(2, 3.0f);
  // linspace(1,0,3) = [1, 0.5, 0]; rescaled: t=1 -> 1, t=0.5 -> 1.5/(1+1) = 0.75, t=0 -> 0
  check(grid.size() == 3 && near(grid[0], 1.f) && near(grid[1], 0.75f) && near(grid[2], 0.f),
        "rescaled time grid");
  trellis::EulerGuidanceIntervalSampler sampler;
  trellis::Tensor x0({2}, 0.f), v({2}, 0.f);
  x0.data = {1, 2};
  v.data = {0.5f, -0.5f};
  trellis::Tensor xstart, eps;
  sampler.vToXstartEps(x0, 0.5f, 1e-5f, v, xstart, eps);
  // eps = (1-t)*v + x = 0.5*v + x ; x0 = (1-smin)*x - sigma*v, sigma = smin + (1-smin)*0.5
  check(near(eps.data[0], 1.25f, 1e-5f) && near(eps.data[1], 1.75f, 1e-5f), "v->eps");
  // Constant velocity 1, steps 2, rescale 1: x goes 0 -> -1 (x - (t-t_prev)*v)
  trellis::SamplerParams params;
  params.steps = 2;
  params.rescaleT = 1.0f;
  params.cfgStrength = 7.5f;
  params.cfgIntervalLo = 0.0f;
  params.cfgIntervalHi = 1.0f;
  auto model = [](const trellis::Tensor& x, float, const trellis::Tensor&) {
    trellis::Tensor out(x.shape, 1.f);
    return out;
  };
  auto result = sampler.sample(model, trellis::Tensor({1}, 0.f), trellis::Tensor({1}, 0.f),
                               trellis::Tensor({1}, 0.f), params);
  check(near(result.samples.data[0], -1.0f), "Euler constant velocity");
  // CFG: cond velocity 1, neg velocity 0, strength 1 -> combined 2 inside interval
  auto modelCfg = [](const trellis::Tensor& x, float, const trellis::Tensor& c) {
    trellis::Tensor out(x.shape, c.data.empty() ? 0.f : c.data[0]);
    return out;
  };
  params.cfgStrength = 1.0f;
  auto r2 = sampler.sample(modelCfg, trellis::Tensor({1}, 0.f), trellis::Tensor({1}, 1.f),
                           trellis::Tensor({1}, 0.f), params);
  check(near(r2.samples.data[0], -2.0f), "CFG combination (1+1)*1 - 1*0 = 2");
  // Control blend: t0=0.5, control=10, noise=0 -> start 5, steps with t>0.5 skipped
  trellis::Tensor controlTensor({1}, 10.f);
  auto r3 = sampler.sample(model, trellis::Tensor({1}, 0.f), trellis::Tensor({1}, 0.f),
                           trellis::Tensor({1}, 0.f), params, &controlTensor, 0.5f);
  check(near(r3.samples.data[0], 5.f - 0.5f), "t0 control blend + skip");
}

void testMarching() {
  std::cout << "marching tetrahedra\n";
  // Sphere-ish field on 9^3: density = 1 - r^2 (iso 0 -> sphere radius 1)
  int n = 9;
  std::vector<float> density((size_t)n * n * n);
  for (int d = 0; d < n; ++d)
    for (int h = 0; h < n; ++h)
      for (int w = 0; w < n; ++w) {
        float x = (w + 0.5f) / n - 0.5f, y = (h + 0.5f) / n - 0.5f, z = (d + 0.5f) / n - 0.5f;
        density[(size_t)(d * n + h) * n + w] = 1.f - (x * x + y * y + z * z) / 0.09f;
      }
  auto mesh = trellis::marchingTetrahedra(density, n, n, n, 0.f);
  check(!mesh.triangles.empty(), "sphere produces triangles (" + std::to_string(mesh.triangles.size()) + ")");
  check(mesh.normals.size() == mesh.vertices.size(), "normals computed");
  bool inBounds = true;
  for (auto& v : mesh.vertices)
    for (float c : v) if (c < -0.5f || c > 0.5f) inBounds = false;
  check(inBounds, "vertices in [-0.5,0.5]^3");
  auto simplified = trellis::simplifyMesh(mesh, 0.02f);
  check(simplified.vertices.size() <= mesh.vertices.size(), "simplify does not grow");
}

void testGlbPng() {
  std::cout << "glb/png\n";
  std::vector<uint8_t> rgba(2 * 2 * 4, 128);
  rgba[0] = 255; rgba[1] = 0; rgba[2] = 0; rgba[3] = 255;
  check(trellis::writePngRgba("build/test.png", 2, 2, rgba), "png write");
  trellis::MeshData mesh;
  mesh.vertices = {{0, 0, 0}, {0.1f, 0, 0}, {0, 0.1f, 0}};
  mesh.triangles = {{0, 1, 2}};
  mesh.uvs = {{0, 0}, {1, 0}, {0, 1}};
  trellis::GlbOptions opts;
  opts.textured = true;
  opts.pngBytes = trellis::encodePngRgba(2, 2, rgba);
  check(trellis::writeGlb("build/test.glb", mesh, opts), "glb write");
  check(trellis::glbMeshCount("build/test.glb") == 1, "glb parse-back");
}

void testConfig() {
  std::cout << "config\n";
  trellis::PipelineConfig cfg = trellis::PipelineConfig::defaults();
  check(trellis::PipelineConfig::load("assets/pipeline.json", cfg), "load assets/pipeline.json");
  check(cfg.ssSampler.steps == 25 && near(cfg.ssSampler.cfgStrength, 7.5f) &&
        near(cfg.ssSampler.sigmaMin, 1e-5f, 1e-9f) && near(cfg.ssSampler.rescaleT, 3.0f),
        "ss sampler params");
  check(near(cfg.slatSampler.sigmaMin, 1e-5f, 1e-9f) && near(cfg.slatSampler.rescaleT, 3.0f),
        "slat sampler scalar params");
  check(cfg.slatMean.size() == 8 && cfg.slatStd.size() == 8 &&
        near(cfg.slatMean[0], -2.1687546f, 1e-6f) && near(cfg.slatStd[0], 2.3776507f, 1e-6f),
        "slat normalization replaces defaults without appending");
  check(cfg.models.count("slat_flow_model_text") == 1, "model manifest");
}

void testModelsSynthetic() {
  std::cout << "models (synthetic weights)\n";
  trellis::WeightStore ws;
  trellis::ClipTextConfig ccfg;
  trellis::ClipTextModel clip(ccfg, ws);
  trellis::ClipTokenizer tok;
  auto out = clip.encode(tok, "hello");
  check(out.shape == std::vector<int64_t>({1, 77, 768}), "CLIP output shape");
  check(ws.synthetic(), "synthetic flag set");
  trellis::DINOv2Config dcfg;
  trellis::DINOv2Model dino(dcfg, ws);
  trellis::Tensor input({1, 3, 28, 28}, 0.1f);
  auto tokens = dino.encode(input);
  check(tokens.shape == std::vector<int64_t>({1, 4, 1024}), "DINOv2 patch tokens shape");
}

void testClipCausalAttention() {
  std::cout << "CLIP causal attention\n";
  trellis::ClipTextConfig cfg;
  cfg.vocabSize = 32;
  cfg.hidden = 4;
  cfg.intermediate = 8;
  cfg.numHeads = 2;
  cfg.numLayers = 1;
  cfg.maxPositions = 8;
  trellis::WeightStore ws;
  trellis::ClipTextModel model(cfg, ws, true);
  trellis::Tensor a({1, 4}), b({1, 4});
  a.data = {1, 2, 3, 4};
  b.data = {1, 2, 5, 4};  // only a future token changes
  auto ya = model.forward(a), yb = model.forward(b);
  bool prefixEqual = ya.shape == yb.shape;
  for (int64_t t = 0; t < 2 && prefixEqual; ++t)
    for (int d = 0; d < cfg.hidden; ++d)
      if (!near(ya.data[(size_t)(t * cfg.hidden + d)], yb.data[(size_t)(t * cfg.hidden + d)], 1e-6f))
        prefixEqual = false;
  check(prefixEqual, "future tokens cannot affect earlier CLIP embeddings");
}

void testTrellisSSFlow() {
  std::cout << "TRELLIS SS flow checkpoint mapping\n";
  trellis::TrellisSSFlowConfig cfg;
  cfg.resolution = 2;
  cfg.inChannels = 1;
  cfg.outChannels = 1;
  cfg.modelChannels = 4;
  cfg.condChannels = 3;
  cfg.numBlocks = 1;
  cfg.numHeads = 2;
  cfg.mlpRatio = 2.0f;
  cfg.patchSize = 1;
  cfg.qkRmsNorm = true;
  cfg.qkRmsNormCross = true;
  cfg.shareMod = false;

  auto map = trellis::trellisSSFlowTensorMap(cfg);
  std::vector<std::pair<std::string, std::pair<std::vector<int64_t>, std::vector<float>>>> tensors;
  for (size_t mi = 0; mi < map.size(); ++mi) {
    trellis::Tensor value(map[mi].shape);
    for (int64_t j = 0; j < value.numel(); ++j)
      value.data[(size_t)j] = (float)((int)((mi * 37 + (size_t)j * 17) % 101) - 50) / 1000.0f;
    tensors.push_back({map[mi].name, {map[mi].shape, value.data}});
  }
  const std::string path = "build/tiny_ss_flow.safetensors";
  check(trellis::writeSafeTensors(path, tensors), "write tiny SS flow checkpoint");
  {
    std::ofstream sidecar("build/tiny_ss_flow.json");
    sidecar << R"({"name":"SparseStructureFlowModel","args":{"resolution":2,"in_channels":1,"out_channels":1,"model_channels":4,"cond_channels":3,"num_blocks":1,"num_heads":2,"mlp_ratio":2,"patch_size":1,"pe_mode":"ape","qk_rms_norm":true,"qk_rms_norm_cross":true}})";
  }
  std::string err;
  trellis::TrellisSSFlowConfig parsed;
  check(trellis::loadTrellisSSFlowConfig("build/tiny_ss_flow.json", parsed, &err) &&
            parsed.modelChannels == 4 && parsed.numHeads == 2 && parsed.numBlocks == 1,
        "SS flow sidecar config parsing: " + err);
  trellis::WeightStore ws;
  check(ws.loadFile(path, &err), "load tiny SS flow checkpoint: " + err);
  check(trellis::validateTrellisSSFlowWeights(cfg, ws, &err), "metadata mapping validation: " + err);
  check(!ws.synthetic(), "strict real-name loading does not use synthetic fallback");
  trellis::TrellisSSFlowModel model(cfg, ws, false);
  trellis::Tensor x({1, 1, 2, 2, 2});
  for (size_t i = 0; i < x.data.size(); ++i) x.data[i] = (float)((int)(i % 7) - 3) / 10.0f;
  trellis::Tensor cond({1, 3, 3});
  for (size_t i = 0; i < cond.data.size(); ++i) cond.data[i] = (float)((int)(i % 5) - 2) / 20.0f;
  auto y = model.forward(x, 0.37f, cond);
  check(y.shape == std::vector<int64_t>({1, 1, 2, 2, 2}), "SS flow output shape");
  // Independently computed with a NumPy implementation of the upstream
  // patchify -> adaLN -> self/cross attention -> tanh-GELU -> out_layer graph.
  const std::vector<float> golden = {
      -0.0025325641f, 0.00800753012f, 0.143393263f, -0.0111373663f,
      -0.00757744908f, 0.142276809f, -0.0162875578f, 0.0125728622f};
  check(nearVec(y, golden, 2e-5f), "SS flow forward matches independent golden");
  trellis::WeightStore empty;
  bool strictMissingRejected = false;
  try {
    trellis::TrellisSSFlowModel bad(cfg, empty, false);
  } catch (const std::exception&) {
    strictMissingRejected = true;
  }
  check(strictMissingRejected, "strict loading rejects missing real weights");
  {
    trellis::TrellisSSFlowConfig mediumCfg;
    check(trellis::loadTrellisSSFlowConfig("tests/data/medium_ss_flow.json", mediumCfg, &err),
          "medium SS flow sidecar: " + err);
    trellis::WeightStore mediumWs;
    check(mediumWs.loadFile("tests/data/medium_ss_flow.safetensors", &err) &&
          trellis::validateTrellisSSFlowWeights(mediumCfg, mediumWs, &err),
          "medium SS flow mapping: " + err);
    trellis::TrellisSSFlowModel mediumModel(mediumCfg, mediumWs, false);
    auto readMedium = [](const std::string& path) {
      std::ifstream in(path);
      std::vector<float> values;
      float value;
      while (in >> value) values.push_back(value);
      return values;
    };
    trellis::Tensor mediumX({1, 2, 4, 4, 4}), mediumCond({1, 3, 4});
    mediumX.data = readMedium("tests/data/medium_ss_flow_input.txt");
    mediumCond.data = readMedium("tests/data/medium_ss_flow_cond.txt");
    auto mediumGolden = readMedium("tests/data/medium_ss_flow_golden.txt");
    auto mediumY = mediumModel.forward(mediumX, 0.37f, mediumCond);
    check(mediumX.data.size() == (size_t)mediumX.numel() &&
          mediumCond.data.size() == (size_t)mediumCond.numel() &&
          mediumY.shape == std::vector<int64_t>({1, 2, 4, 4, 4}) &&
          mediumGolden.size() == mediumY.data.size() && nearVec(mediumY, mediumGolden, 2e-5f),
          "medium SS flow matches independent upstream PyTorch");
  }
}

void testTrellisSSDecoder() {
  std::cout << "TRELLIS SS decoder real-name forward oracle\n";
  trellis::TrellisSSDecoderConfig cfg;
  std::string err;
  check(trellis::loadTrellisSSDecoderConfig("tests/data/tiny_ss_dec.json", cfg, &err),
        "SS decoder sidecar: " + err);
  trellis::WeightStore ws;
  check(ws.loadFile("tests/data/tiny_ss_dec.safetensors", &err), "load tiny SS decoder: " + err);
  check(ws.isComplete(), "tiny SS decoder payload complete");
  check(trellis::validateTrellisSSDecoderWeights(cfg, ws, &err), "SS decoder mapping: " + err);
  trellis::TrellisSSDecoder decoder(cfg, ws, false);
  auto readValues = [](const std::string& path) {
    std::ifstream in(path);
    std::vector<float> values;
    float v;
    while (in >> v) values.push_back(v);
    return values;
  };
  auto inputValues = readValues("tests/data/tiny_ss_dec_input.txt");
  auto golden = readValues("tests/data/tiny_ss_dec_golden.txt");
  trellis::Tensor input({1, 1, 2, 2, 2});
  check(inputValues.size() == input.data.size(), "oracle input size");
  input.data = inputValues;
  auto output = decoder.forward(input);
  check(output.shape == std::vector<int64_t>({1, 1, 4, 4, 4}), "SS decoder output shape");
  check(golden.size() == output.data.size() && nearVec(output, golden, 3e-5f),
        "SS decoder matches independent upstream PyTorch forward");
  trellis::WeightStore empty;
  bool rejected = false;
  try { trellis::TrellisSSDecoder bad(cfg, empty, false); } catch (const std::exception&) { rejected = true; }
  check(rejected, "strict SS decoder rejects missing tensors");
  {
    trellis::TrellisSSDecoderConfig mediumCfg;
    check(trellis::loadTrellisSSDecoderConfig("tests/data/medium_ss_dec.json", mediumCfg, &err),
          "medium SS decoder sidecar: " + err);
    trellis::WeightStore mediumWs;
    check(mediumWs.loadFile("tests/data/medium_ss_dec.safetensors", &err) &&
          mediumWs.isComplete() &&
          trellis::validateTrellisSSDecoderWeights(mediumCfg, mediumWs, &err),
          "medium SS decoder mapping: " + err);
    trellis::TrellisSSDecoder mediumDecoder(mediumCfg, mediumWs, false);
    trellis::Tensor mediumInput({1, 2, 2, 2, 2});
    mediumInput.data = readValues("tests/data/medium_ss_dec_input.txt");
    auto mediumGolden = readValues("tests/data/medium_ss_dec_golden.txt");
    auto mediumOutput = mediumDecoder.forward(mediumInput);
    check(mediumInput.data.size() == (size_t)mediumInput.numel() &&
          mediumOutput.shape == std::vector<int64_t>({1, 1, 8, 8, 8}) &&
          mediumGolden.size() == mediumOutput.data.size() && nearVec(mediumOutput, mediumGolden, 3e-5f),
          "medium SS decoder matches independent upstream PyTorch");
  }
}

void testTrellisSLatFlow() {
  std::cout << "TRELLIS slat flow upstream-PyTorch CPU oracle\n";
  trellis::TrellisSLatFlowConfig cfg;
  std::string err;
  check(trellis::loadTrellisSLatFlowConfig("tests/data/tiny_slat.json", cfg, &err),
        "slat flow sidecar: " + err);
  trellis::WeightStore ws;
  check(ws.loadFile("tests/data/tiny_slat.safetensors", &err), "load tiny slat flow: " + err);
  check(ws.isComplete(), "tiny slat flow payload complete");
  check(trellis::validateTrellisSLatFlowWeights(cfg, ws, &err), "slat flow mapping: " + err);
  trellis::TrellisSLatFlowModel model(cfg, ws, false);
  std::ifstream inputFile("tests/data/tiny_slat_input.txt");
  trellis::SparseTensor input;
  input.resolution = 4;
  input.feats = trellis::Tensor({6, 2});
  std::string line;
  int row = 0;
  while (std::getline(inputFile, line)) {
    if (line.empty()) continue;
    std::istringstream ss(line);
    trellis::SparseCoord coord{};
    ss >> coord[0] >> coord[1] >> coord[2];
    input.coords.push_back(coord);
    for (int c = 0; c < 2; ++c) ss >> input.feats.data[(size_t)row * 2 + c];
    ++row;
  }
  trellis::Tensor cond({1, 3, 4});
  std::ifstream condFile("tests/data/tiny_slat_cond.txt");
  for (float& v : cond.data) condFile >> v;
  std::vector<float> golden;
  std::ifstream goldenFile("tests/data/tiny_slat_golden.txt");
  float value;
  while (goldenFile >> value) golden.push_back(value);
  check(row == 6 && golden.size() == 12, "slat flow oracle input/output sizes");
  auto output = model.forward(input, 0.37f, cond);
  const bool slatClose = output.feats.shape == std::vector<int64_t>({6, 2}) &&
                         nearVec(output.feats, golden, 3e-4f);
  if (!slatClose && output.feats.data.size() == golden.size()) {
    float maxDiff = 0.f;
    for (size_t i = 0; i < golden.size(); ++i) maxDiff = std::max(maxDiff, std::fabs(output.feats.data[i] - golden[i]));
    std::cout << "    slat first actual=" << output.feats.data[0] << "," << output.feats.data[1]
              << " golden=" << golden[0] << "," << golden[1] << " maxDiff=" << maxDiff << "\n";
  }
  check(slatClose, "slat flow matches independent upstream PyTorch forward");
  trellis::WeightStore empty;
  bool rejected = false;
  try { trellis::TrellisSLatFlowModel bad(cfg, empty, false); } catch (const std::exception&) { rejected = true; }
  check(rejected, "strict slat flow rejects missing tensors");
}

void testTrellisSLatMesh() {
  std::cout << "TRELLIS slat mesh decoder upstream-PyTorch CPU oracle\n";
  trellis::TrellisSLatMeshConfig cfg;
  std::string err;
  check(trellis::loadTrellisSLatMeshConfig("tests/data/tiny_mesh.json", cfg, &err),
        "mesh decoder sidecar: " + err);
  trellis::WeightStore ws;
  check(ws.loadFile("tests/data/tiny_mesh.safetensors", &err), "load tiny mesh decoder: " + err);
  check(ws.isComplete(), "tiny mesh decoder payload complete");
  check(trellis::validateTrellisSLatMeshWeights(cfg, ws, &err), "mesh decoder mapping: " + err);
  trellis::TrellisSLatMeshDecoder model(cfg, ws, false);
  std::ifstream inputFile("tests/data/tiny_mesh_input.txt");
  trellis::SparseTensor input;
  input.resolution = 4;
  input.feats = trellis::Tensor({3, 2});
  std::string line;
  int row = 0;
  while (std::getline(inputFile, line)) {
    if (line.empty()) continue;
    std::istringstream ss(line);
    trellis::SparseCoord coord{};
    ss >> coord[0] >> coord[1] >> coord[2];
    input.coords.push_back(coord);
    for (int c = 0; c < 2; ++c) ss >> input.feats.data[(size_t)row * 2 + c];
    ++row;
  }
  std::vector<float> golden;
  std::ifstream goldenFile("tests/data/tiny_mesh_golden.txt");
  float value;
  while (goldenFile >> value) golden.push_back(value);
  check(row == 3 && golden.size() == 192 * 101, "mesh decoder oracle input/output sizes");
  auto output = model.forward(input);
  const bool close = output.feats.shape == std::vector<int64_t>({192, 101}) &&
                     nearVec(output.feats, golden, 5e-4f);
  if (!close && output.feats.data.size() == golden.size()) {
    float maxDiff = 0.f;
    for (size_t i = 0; i < golden.size(); ++i)
      maxDiff = std::max(maxDiff, std::fabs(output.feats.data[i] - golden[i]));
    std::cout << "    mesh first actual=" << output.feats.data[0] << " golden=" << golden[0]
              << " maxDiff=" << maxDiff << "\n";
  }
  check(close, "mesh decoder neural output matches independent upstream PyTorch");
  trellis::WeightStore empty;
  bool rejected = false;
  try { trellis::TrellisSLatMeshDecoder bad(cfg, empty, false); } catch (const std::exception&) { rejected = true; }
  check(rejected, "strict mesh decoder rejects missing tensors");
}

void testFlexiCubes() {
  std::cout << "FlexiCubes sparse upstream-PyTorch oracle\n";
  auto runOracle = [&](const std::string& inputPath, const std::string& goldenPath,
                       int resolution, int expectedRows) {
    std::ifstream inputFile(inputPath);
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(inputFile, line)) if (!line.empty()) lines.push_back(line);
    trellis::SparseTensor input;
    input.resolution = resolution;
    input.feats = trellis::Tensor({(int64_t)lines.size(), 101});
    int row = 0;
    for (const std::string& text : lines) {
      std::istringstream ss(text);
      trellis::SparseCoord coord{};
      ss >> coord[0] >> coord[1] >> coord[2];
      input.coords.push_back(coord);
      for (int c = 0; c < 101; ++c) ss >> input.feats.data[(size_t)row * 101 + c];
      ++row;
    }
    check(row == expectedRows && input.coords.size() == (size_t)expectedRows,
          "FlexiCubes oracle input size: " + inputPath);
    std::string error;
    trellis::MeshData mesh = trellis::extractFlexiCubes(input, true, &error);
    check(error.empty(), "FlexiCubes sparse extraction: " + error);
    std::ifstream goldenFile(goldenPath);
    int nv = 0, nf = 0, nc = 0;
    goldenFile >> nv >> nf >> nc;
    std::vector<std::array<float, 6>> goldenVertices(nv);
    for (auto& v : goldenVertices) for (float& x : v) goldenFile >> x;
    std::vector<std::array<uint32_t, 3>> goldenFaces(nf);
    for (auto& f : goldenFaces) goldenFile >> f[0] >> f[1] >> f[2];
    check(mesh.vertices.size() == (size_t)nv && mesh.triangles.size() == (size_t)nf &&
          mesh.colors.size() == (size_t)nv, "FlexiCubes output counts match upstream: " + inputPath);
    bool close = mesh.vertices.size() == (size_t)nv && mesh.colors.size() == (size_t)nv;
    for (size_t i = 0; i < std::min(mesh.vertices.size(), (size_t)nv); ++i) {
      for (int k = 0; k < 3; ++k) {
        if (!near(mesh.vertices[i][k], goldenVertices[i][k], 2e-4f) ||
            !near(mesh.colors[i][k], goldenVertices[i][3 + k], 2e-4f)) close = false;
      }
    }
    bool facesEqual = mesh.triangles.size() == (size_t)nf;
    for (size_t i = 0; i < std::min(mesh.triangles.size(), (size_t)nf); ++i)
      if (mesh.triangles[i] != goldenFaces[i]) facesEqual = false;
    if (!close && nv > 0 && !mesh.vertices.empty()) {
      std::cout << "    first vertex actual=";
      for (float x : mesh.vertices[0]) std::cout << x << " ";
      std::cout << " golden=";
      for (float x : goldenVertices[0]) std::cout << x << " ";
      std::cout << "\n";
    }
    check(close, "FlexiCubes vertices and colors match independent upstream PyTorch: " + inputPath);
    check(facesEqual, "FlexiCubes topology matches independent upstream PyTorch: " + inputPath);
  };
  runOracle("tests/data/tiny_flexi_input.txt", "tests/data/tiny_flexi_golden.txt", 3, 5);
  // This fixture contains adjacent complementary ambiguous cases.  It caught
  // a dual-vertex inversion bug that the original tiny fixture did not hit.
  runOracle("tests/data/large_flexi_input.txt", "tests/data/large_flexi_golden.txt", 4, 18);
}

void testModeSeparation() {
  std::cout << "real/demo mode separation\n";
  trellis::PipelineOptions opts;
  opts.text = "a pelican";
  opts.outputPath = "build/must_not_be_generated.glb";
  std::filesystem::remove(opts.outputPath);
  auto stats = trellis::runPipeline(opts);
  check(!stats.ok && !stats.syntheticWeights &&
        stats.message.find("--demo") != std::string::npos,
        "no-weight invocation cannot silently enter synthetic demo");
  check(!std::filesystem::exists(opts.outputPath), "rejected mode writes no GLB");
  opts.realWeights = true;
  stats = trellis::runPipeline(opts);
  check(!stats.ok && stats.message.find("--weights") != std::string::npos,
        "explicit real mode requires an external checkpoint directory");
  opts.demo = true;
  opts.weightsDir = "weights";
  stats = trellis::runPipeline(opts);
  check(!stats.ok && stats.message.find("synthetic-only") != std::string::npos,
        "demo and real weights are mutually exclusive");
}

void testPipelineDemo() {
  std::cout << "pipeline demo (end-to-end)\n";
  trellis::PipelineOptions opts;
  opts.text = "a red chair";
  opts.demo = true;
  opts.outputPath = "build/demo_output.glb";
  opts.log = [](const std::string& m) { std::cout << "    [pipeline] " << m << "\n"; };
  auto stats = trellis::runPipeline(opts);
  check(stats.ok, "demo pipeline ok: " + stats.message);
  check(stats.triangles > 0, "demo produced triangles");
  check(trellis::glbMeshCount("build/demo_output.glb") == 1, "demo GLB valid");
}

void testVulkanParity() {
  std::cout << "vulkan matmul parity\n";
  trellis::VulkanBackend backend;
  auto devices = backend.enumerate();
  if (devices.empty()) {
    std::cout << "  skipped: no Vulkan devices\n";
    return;
  }
  if (!backend.init(0)) {
    std::cout << "  skipped: Vulkan init failed on GPU0\n";
    return;
  }
  trellis::Tensor a({4, 4}, 0.f), b({4, 4}, 0.f);
  for (int i = 0; i < 16; ++i) { a.data[i] = (float)(i % 5) - 2; b.data[i] = (float)(i % 3) - 1; }
  trellis::Tensor cpu = trellis::ops::matmul(a, b);
  trellis::Tensor gpu;
  if (!backend.matmul(a, b, gpu, "shaders/matmul.spv")) {
    std::cout << "  skipped: matmul.spv not built (run build.sh first)\n";
    return;
  }
  check(gpu.shape == cpu.shape, "gpu shape matches");
  bool ok = true;
  for (size_t i = 0; i < cpu.data.size(); ++i) if (!near(gpu.data[i], cpu.data[i], 1e-5f)) ok = false;
  check(ok, "gpu matmul == cpu matmul");
}

}  // namespace

int main() {
  if (std::getenv("TRELLIS_OPENBLAS")) {
    std::string blasError;
    if (!trellis::initializeNativeBlas("", &blasError)) {
      std::cerr << "BLAS initialization failed: " << blasError << "\n";
      return 2;
    }
  }
  testJson();
  testSha256();
  testSafeTensors();
  testTensorOps();
  testTokenizer();
  testSampler();
  testMarching();
  testGlbPng();
  testConfig();
  testModelsSynthetic();
  testClipCausalAttention();
  testTrellisSSFlow();
  testTrellisSSDecoder();
  testTrellisSLatFlow();
  testTrellisSLatMesh();
  testFlexiCubes();
  testModeSeparation();
  testPipelineDemo();
  testVulkanParity();
  if (failures) {
    std::cout << failures << " FAILURES\n";
    return 1;
  }
  std::cout << "ALL TESTS PASSED\n";
  return 0;
}
