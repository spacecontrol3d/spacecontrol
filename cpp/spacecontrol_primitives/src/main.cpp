// scpr_demo — build a SpaceControl-style spatial control from superquadric
// templates, normalize it, voxelize it, and render a preview with Vulkan
// (falling back to the CPU rasterizer).
//
// Usage: scpr_demo [templates/sofa.csv] [outdir] [--solid] [--res N]
#include "scpr/scpr.h"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::vector<scpr::Superquadric> loadTemplates(const std::string& path) {
  std::ifstream f(path);
  if (!f) { std::cerr << "cannot open template file: " << path << "\n"; std::exit(2); }
  std::vector<scpr::Superquadric> out;
  std::string line;
  while (std::getline(f, line)) {
    if (line.empty() || line[0] == '#') continue;
    for (auto& c : line) if (c == ',') c = ' ';
    std::istringstream ss(line);
    scpr::Superquadric sq;
    std::string idToken; // id may be "0" or "0.0"; it is not used numerically
    ss >> idToken >> sq.scale.x >> sq.scale.y >> sq.scale.z >> sq.e1 >> sq.e2 >> sq.translation.x >>
        sq.translation.y >> sq.translation.z;
    for (int i = 0; i < 9; ++i) ss >> sq.rotation[i];
    out.push_back(sq);
  }
  return out;
}

} // namespace

int main(int argc, char** argv) {
  std::string templatePath = "templates/sofa.csv";
  std::string outdir = ".";
  bool solid = false;
  bool forceCpu = false;
  int deviceIndex = -1; // -1 = auto; else Vulkan physical-device ordinal (GPU0, GPU1, ...)
  int res = 64;
  int sqResolution = 100; // matches the SpaceControl GUI
  bool templateSeen = false;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--solid") solid = true;
    else if (a == "--cpu") forceCpu = true;
    else if (a == "--gpu" && i + 1 < argc) deviceIndex = std::atoi(argv[++i]);
    else if (a == "--res" && i + 1 < argc) res = std::atoi(argv[++i]);
    else if (a == "--sq-res" && i + 1 < argc) sqResolution = std::atoi(argv[++i]);
    else if (a[0] != '-') {
      if (!templateSeen) { templatePath = a; templateSeen = true; }
      else outdir = a;
    }
  }

  std::error_code ec;
  std::filesystem::create_directories(outdir, ec); // no-op if it already exists
  auto templates = loadTemplates(templatePath);
  std::vector<scpr::Mesh> parts;
  for (auto sq : templates) { sq.resolution = sqResolution; parts.push_back(scpr::makeSuperquadric(sq)); }
  scpr::Mesh merged = scpr::mergeMeshes(parts);
  scpr::Vec3 center; float scale;
  scpr::normalizeMesh(merged, center, scale);

  std::string meshPly = outdir + "/spatial_control_mesh.ply";
  std::string meshObj = outdir + "/spatial_control_mesh.obj";
  scpr::savePly(merged, meshPly);
  scpr::saveObj(merged, meshObj);

  scpr::VoxelGrid grid;
  grid.res = res;
  std::string voxelBackend = "cpu";
  if (!forceCpu) {
    std::vector<uint8_t> gpuGrid;
    std::string vkError;
    if (scpr::voxelizeVulkan(templates, center, scale, res, solid, gpuGrid, &vkError, deviceIndex)) {
      grid.data = std::move(gpuGrid);
      voxelBackend = deviceIndex >= 0 ? "vulkan-compute(gpu" + std::to_string(deviceIndex) + ")"
                                      : "vulkan-compute";
    } else {
      std::cout << "[cpu] Vulkan voxelization unavailable (" << vkError << "), using CPU\n";
    }
  }
  if (grid.data.empty()) grid = scpr::voxelize(merged, res, solid);
  std::string voxelPly = outdir + "/spatial_control_voxlized.ply";
  std::string rawGrid = outdir + "/spatial_control_grid.u8";
  scpr::saveVoxelPly(grid, voxelPly);
  scpr::saveRawGrid(grid, rawGrid);

  std::string meta = outdir + "/spatial_control_meta.txt";
  {
    std::ofstream f(meta);
    f << "# SpaceControl primitives (C++ port, MIT)\n";
    f << "templates," << templatePath << "\n";
    f << "superquadrics," << templates.size() << "\n";
    f << "resolution_per_sq," << sqResolution << "\n";
    f << "vertices," << merged.vertices.size() << "\n";
    f << "triangles," << merged.triangles.size() << "\n";
    f << "original_center," << center.x << ',' << center.y << ',' << center.z << "\n";
    f << "normalization_scale," << scale << "\n";
    f << "voxel_res," << res << "\n";
    f << "voxel_mode," << (solid ? "solid" : "surface") << "\n";
    f << "voxel_backend," << voxelBackend << "\n";
    f << "vulkan_device_index," << deviceIndex << "\n";
    f << "active_voxels," << scpr::activeVoxels(grid) << "\n";
    f << "# Next step (not ported): TRELLIS sparse_structure_encoder encodes the"
         " res^3 grid; latent normalization mean/std are in gui/pipeline.json.\n";
  }

  std::string preview = outdir + "/preview.ppm";
  std::string vkError;
  bool usedVulkan = !forceCpu && scpr::renderVulkanPPM(merged, preview, 640, 480, &vkError, deviceIndex);
  if (!usedVulkan) {
    if (forceCpu) std::cout << "[cpu] forced CPU rasterizer (--cpu)\n";
    else std::cout << "[cpu] Vulkan unavailable (" << vkError << "), using CPU rasterizer\n";
    scpr::renderCpuPPM(merged, preview, 640, 480);
  } else {
    std::cout << "[vulkan] preview rendered on GPU\n";
  }

  std::cout << "wrote " << meshPly << ", " << meshObj << ", " << voxelPly << ", " << rawGrid
            << ", " << meta << ", " << preview << "\n";
  std::cout << "active voxels: " << scpr::activeVoxels(grid) << " / " << (uint64_t)res * res * res << "\n";
  return 0;
}
