// scpr_demo — build a SpaceControl-style spatial control from superquadric
// templates, normalize it, voxelize it, and render a preview with Vulkan
// (falling back to the CPU rasterizer).
//
// Usage: scpr_demo [templates/sofa.csv] [outdir] [--solid] [--res N]
#include "scpr/scpr.h"

#include <charconv>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;

struct Options {
  std::string templatePath = "templates/sofa.csv";
  std::string outdir = ".";
  bool solid = false;
  bool forceCpu = false;
  bool help = false;
  int deviceIndex = -1; // -1 = auto; else Vulkan physical-device ordinal
  int res = 64;
  int sqResolution = 100; // matches the SpaceControl GUI
};

void usage(std::ostream& out) {
  out << "Usage: scpr_demo [template.csv] [outdir] [options]\n"
         "\n"
         "Build SpaceControl-style mesh, voxel, and preview outputs.\n"
         "Defaults: templates/sofa.csv, output directory '.', 64^3 voxels,\n"
         "          100 vertices per superquadric axis, automatic Vulkan.\n"
         "\n"
         "Options:\n"
         "  --cpu          force CPU voxelization and rasterization\n"
         "  --solid        fill the interior as well as the surface\n"
         "  --gpu N        select Vulkan physical device ordinal (default: -1/auto)\n"
         "  --res N        voxel grid resolution (positive integer)\n"
         "  --sq-res N     superquadric mesh resolution (integer >= 2)\n"
         "  --help         show this help\n"
         "\n"
         "SCPR_GPU selects a Vulkan device by name substring when --gpu is -1.\n"
         "SCPR_SHADER_DIR overrides the directory containing the SPIR-V files.\n";
}

int parseInteger(const std::string& text, const std::string& option) {
  int value = 0;
  const char* first = text.data();
  const char* last = first + text.size();
  const auto result = std::from_chars(first, last, value);
  if (result.ec != std::errc() || result.ptr != last)
    throw std::invalid_argument(option + " expects an integer, got '" + text + "'");
  return value;
}

// Returns true when help was requested. All other malformed arguments throw.
bool parseOptions(int argc, char** argv, Options& options) {
  std::vector<std::string> positional;
  bool positionalOnly = false;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto value = [&]() -> std::string {
      if (i + 1 >= argc) throw std::invalid_argument(arg + " requires a value");
      return argv[++i];
    };
    if (!positionalOnly && arg == "--") {
      positionalOnly = true;
    } else if (!positionalOnly && arg == "--help") {
      options.help = true;
    } else if (!positionalOnly && arg == "--solid") {
      options.solid = true;
    } else if (!positionalOnly && arg == "--cpu") {
      options.forceCpu = true;
    } else if (!positionalOnly && arg == "--gpu") {
      options.deviceIndex = parseInteger(value(), "--gpu");
      if (options.deviceIndex < -1)
        throw std::invalid_argument("--gpu must be -1 (auto) or a non-negative ordinal");
    } else if (!positionalOnly && arg == "--res") {
      options.res = parseInteger(value(), "--res");
      if (options.res <= 0) throw std::invalid_argument("--res must be positive");
    } else if (!positionalOnly && arg == "--sq-res") {
      options.sqResolution = parseInteger(value(), "--sq-res");
      if (options.sqResolution < 2)
        throw std::invalid_argument("--sq-res must be at least 2");
    } else if (!positionalOnly && !arg.empty() && arg[0] == '-') {
      throw std::invalid_argument("unknown option: " + arg);
    } else {
      positional.push_back(arg);
    }
  }
  if (positional.size() > 2) throw std::invalid_argument("expected at most a template and output directory");
  if (!positional.empty()) options.templatePath = positional[0];
  if (positional.size() == 2) options.outdir = positional[1];
  if (options.outdir.empty()) throw std::invalid_argument("output directory must not be empty");
  return options.help;
}

std::vector<scpr::Superquadric> loadTemplates(const std::string& path, int resolution) {
  std::ifstream input(path);
  if (!input) throw std::runtime_error("cannot open template file: " + path);
  std::vector<scpr::Superquadric> out;
  std::string line;
  size_t lineNumber = 0;
  while (std::getline(input, line)) {
    ++lineNumber;
    const size_t comment = line.find('#');
    if (comment != std::string::npos) line.erase(comment);
    const size_t first = line.find_first_not_of(" \t\r");
    if (first == std::string::npos) continue;
    line.erase(0, first);
    for (auto& c : line) if (c == ',') c = ' ';
    std::istringstream fields(line);
    scpr::Superquadric sq;
    sq.resolution = resolution;
    std::string idToken; // id may be "0" or "0.0"; it is not used numerically
    if (!(fields >> idToken >> sq.scale.x >> sq.scale.y >> sq.scale.z >> sq.e1 >> sq.e2 >>
          sq.translation.x >> sq.translation.y >> sq.translation.z >>
          sq.rotation[0] >> sq.rotation[1] >> sq.rotation[2] >> sq.rotation[3] >> sq.rotation[4] >>
          sq.rotation[5] >> sq.rotation[6] >> sq.rotation[7] >> sq.rotation[8])) {
      throw std::runtime_error(path + ":" + std::to_string(lineNumber) +
                               ": expected id, 3 scales, 2 exponents, 3 translations, and 9 rotation values");
    }
    std::string extra;
    if (fields >> extra)
      throw std::runtime_error(path + ":" + std::to_string(lineNumber) + ": too many fields");
    try {
      scpr::validateSuperquadric(sq);
    } catch (const std::exception& e) {
      throw std::runtime_error(path + ":" + std::to_string(lineNumber) + ": " + e.what());
    }
    out.push_back(sq);
  }
  if (out.empty()) throw std::runtime_error("template contains no superquadrics: " + path);
  return out;
}

void requireWrite(bool ok, const fs::path& path) {
  if (!ok) throw std::runtime_error("failed to write " + path.string());
}

fs::path outputPath(const fs::path& directory, const char* filename) {
  return directory / filename;
}

} // namespace

int main(int argc, char** argv) {
  try {
    Options options;
    if (parseOptions(argc, argv, options)) {
      usage(std::cout);
      return 0;
    }
    // Check dimensions before creating directories or writing partial outputs.
    const size_t expectedGridSize = scpr::voxelCount(options.res);

    const fs::path outdir(options.outdir);
    std::error_code ec;
    fs::create_directories(outdir, ec);
    if (ec) throw std::runtime_error("cannot create output directory " + outdir.string() + ": " + ec.message());
    if (!fs::is_directory(outdir, ec) || ec)
      throw std::runtime_error("output path is not a directory: " + outdir.string());

    auto templates = loadTemplates(options.templatePath, options.sqResolution);
    std::vector<scpr::Mesh> parts;
    parts.reserve(templates.size());
    for (auto sq : templates) {
      sq.resolution = options.sqResolution;
      parts.push_back(scpr::makeSuperquadric(sq));
    }
    scpr::Mesh merged = scpr::mergeMeshes(parts);
    scpr::Vec3 center;
    float scale = 1.0f;
    scpr::normalizeMesh(merged, center, scale);

    const fs::path meshPly = outputPath(outdir, "spatial_control_mesh.ply");
    const fs::path meshObj = outputPath(outdir, "spatial_control_mesh.obj");
    requireWrite(scpr::savePly(merged, meshPly.string()), meshPly);
    requireWrite(scpr::saveObj(merged, meshObj.string()), meshObj);

    scpr::VoxelGrid grid;
    grid.res = options.res;
    std::string voxelBackend = "cpu";
    if (!options.forceCpu) {
      std::vector<uint8_t> gpuGrid;
      std::string vkError;
      if (scpr::voxelizeVulkan(templates, center, scale, options.res, options.solid, gpuGrid,
                               &vkError, options.deviceIndex)) {
        if (gpuGrid.size() == expectedGridSize) {
          grid.data = std::move(gpuGrid);
          voxelBackend = options.deviceIndex >= 0
                             ? "vulkan-compute(gpu" + std::to_string(options.deviceIndex) + ")"
                             : "vulkan-compute(auto)";
        } else {
          std::cout << "[cpu] Vulkan returned an invalid grid size, using CPU\n";
        }
      } else {
        std::cout << "[cpu] Vulkan voxelization unavailable (" << vkError << "), using CPU\n";
      }
    }
    if (grid.data.empty()) grid = scpr::voxelize(merged, options.res, options.solid);

    const fs::path voxelPly = outputPath(outdir, "spatial_control_voxlized.ply");
    const fs::path rawGrid = outputPath(outdir, "spatial_control_grid.u8");
    requireWrite(scpr::saveVoxelPly(grid, voxelPly.string()), voxelPly);
    requireWrite(scpr::saveRawGrid(grid, rawGrid.string()), rawGrid);

    const fs::path meta = outputPath(outdir, "spatial_control_meta.txt");
    {
      std::ofstream f(meta);
      if (!f) throw std::runtime_error("failed to write " + meta.string());
      f << std::setprecision(9);
      f << "# SpaceControl primitives (C++ port, MIT)\n";
      f << "templates," << options.templatePath << "\n";
      f << "superquadrics," << templates.size() << "\n";
      f << "resolution_per_sq," << options.sqResolution << "\n";
      f << "vertices," << merged.vertices.size() << "\n";
      f << "triangles," << merged.triangles.size() << "\n";
      f << "original_center," << center.x << ',' << center.y << ',' << center.z << "\n";
      f << "normalization_scale," << scale << "\n";
      f << "voxel_res," << options.res << "\n";
      f << "voxel_mode," << (options.solid ? "solid" : "surface") << "\n";
      f << "voxel_backend," << voxelBackend << "\n";
      f << "vulkan_device_index," << options.deviceIndex << "\n";
      f << "active_voxels," << scpr::activeVoxels(grid) << "\n";
      f << "# Next step (not ported): TRELLIS sparse_structure_encoder encodes the"
           " res^3 grid; latent normalization mean/std are in gui/pipeline.json.\n";
      f.close();
      if (!f) throw std::runtime_error("failed to write " + meta.string());
    }

    const fs::path preview = outputPath(outdir, "preview.ppm");
    std::string vkError;
    bool usedVulkan = !options.forceCpu &&
                      scpr::renderVulkanPPM(merged, preview.string(), 640, 480, &vkError, options.deviceIndex);
    if (!usedVulkan) {
      if (options.forceCpu) std::cout << "[cpu] forced CPU rasterizer (--cpu)\n";
      else std::cout << "[cpu] Vulkan unavailable (" << vkError << "), using CPU rasterizer\n";
      requireWrite(scpr::renderCpuPPM(merged, preview.string(), 640, 480), preview);
    } else {
      std::cout << "[vulkan] preview rendered on GPU\n";
    }

    std::cout << "wrote " << meshPly.string() << ", " << meshObj.string() << ", "
              << voxelPly.string() << ", " << rawGrid.string() << ", " << meta.string() << ", "
              << preview.string() << "\n";
    std::cout << "active voxels: " << scpr::activeVoxels(grid) << " / " << expectedGridSize << "\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "scpr_demo: " << e.what() << "\n";
    std::cerr << "Try --help for usage.\n";
    return 2;
  }
}
