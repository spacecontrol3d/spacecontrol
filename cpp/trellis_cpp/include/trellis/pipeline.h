#pragma once
// TrellisTextTo3DPipeline (C++ port): CLIP/DINOv2 conditioning -> sparse
// structure flow sampling -> SS decode -> slat flow sampling (denormalized
// with pipeline.json stats) -> slat mesh decode -> marching tetrahedra ->
// textured/untextured GLB. Sparse conv and CUDA extensions are replaced by
// dense CPU fallbacks (see docs/SUPPORTED.md). Spatial control reuses the
// scpr library (superquadric CSV -> 64^3 voxel grid -> SS encoder latent).
#include "trellis/config.h"
#include "trellis/marching.h"
#include <functional>
#include <string>

namespace trellis {

struct PipelineOptions {
  std::string text;
  std::string imagePath;      // PPM; empty = text only
  std::string weightsDir;     // real checkpoint tree; empty only for synthetic demo
  std::string tokenizerDir;   // dir with vocab.json + merges.txt
  // Explicit real-weight mode. Supplying --weights also implies this mode;
  // --demo is the sole synthetic path and rejects real weight arguments.
  bool realWeights = false;
  std::string pipelineJson;   // empty = built-in defaults
  std::string outputPath = "output.glb";
  uint64_t seed = 42;
  int ssRes = 16;             // sparse-structure latent resolution
  int slatRes = 16;           // slat latent grid resolution
  int imageRes = 224;         // DINOv2 input size (multiple of 14)
  int ssSteps = -1;           // -1 = from config
  int slatSteps = -1;
  float cfgStrength = -1;     // -1 = from config
  float t0 = 0.f;             // spatial-control blend point (0 = ignore)
  std::string controlCsv;     // superquadric template CSV (scpr)
  std::string controlGrid;    // raw .u8 64^3 grid (alternative to CSV)
  bool textured = true;
  bool simplify = true;
  bool demo = false;          // explicitly synthetic small fast config (8^3 latents, 4 steps)
  std::function<void(const std::string&)> log = [](const std::string&) {};
};

struct PipelineStats {
  bool ok = false;
  bool syntheticWeights = false;
  bool tokenizerLoaded = false;
  int ssActiveVoxels = 0;
  int slatActiveVoxels = 0;
  int vertices = 0, triangles = 0;
  std::string message;
};

PipelineStats runPipeline(const PipelineOptions& opts);

}  // namespace trellis
