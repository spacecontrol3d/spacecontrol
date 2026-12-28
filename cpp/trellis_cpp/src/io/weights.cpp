#include "trellis/weights.h"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <functional>

namespace trellis {
namespace {
uint64_t hashName(const std::string& s) {
  uint64_t h = 1469598103934665603ull;  // FNV-1a
  for (unsigned char c : s) { h ^= c; h *= 1099511628211ull; }
  return h;
}
}  // namespace

bool WeightStore::loadFile(const std::string& path, std::string* error) {
  SafeTensorsFile f;
  if (!f.load(path, error)) return false;
  // Tensor names are checkpoint-local, not globally unique.  Silently
  // merging two TRELLIS roles would make blocks.0 refer to the wrong model.
  for (const auto& name : f.names()) {
    if (has(name)) {
      if (error) *error = "duplicate tensor '" + name + "' while loading " + path +
                          "; use a separate WeightStore for each checkpoint role";
      return false;
    }
  }
  files_.push_back(std::move(f));
  return true;
}

bool WeightStore::loadDir(const std::string& dir, std::string* error) {
  std::error_code ec;
  if (!std::filesystem::is_directory(dir, ec)) {
    if (error) *error = "weights dir not found: " + dir;
    return false;
  }
  std::vector<std::filesystem::path> paths;
  for (auto& e : std::filesystem::directory_iterator(dir, ec))
    if (e.is_regular_file() && e.path().extension() == ".safetensors") paths.push_back(e.path());
  std::sort(paths.begin(), paths.end());
  if (paths.empty()) {
    if (error) *error = "no .safetensors files in " + dir;
    return false;
  }
  for (auto& p : paths)
    if (!loadFile(p.string(), error)) return false;
  return true;
}

bool WeightStore::loadDirRecursive(const std::string& dir, std::string* error) {
  std::error_code ec;
  if (!std::filesystem::is_directory(dir, ec)) {
    if (error) *error = "weights dir not found: " + dir;
    return false;
  }
  std::vector<std::filesystem::path> paths;
  for (auto& e : std::filesystem::recursive_directory_iterator(dir, ec)) {
    if (ec) { if (error) *error = "cannot traverse weights dir: " + ec.message(); return false; }
    // Only complete, regular safetensors files are considered.  In
    // particular, never mistake an HF `.incomplete` payload for a checkpoint.
    if (e.is_regular_file() && e.path().extension() == ".safetensors") paths.push_back(e.path());
  }
  std::sort(paths.begin(), paths.end());
  if (paths.empty()) {
    if (error) *error = "no complete .safetensors files in " + dir;
    return false;
  }
  for (auto& p : paths)
    if (!loadFile(p.string(), error)) return false;
  return true;
}

bool WeightStore::has(const std::string& name) const {
  for (auto& f : files_)
    if (f.has(name)) return true;
  return false;
}

const SafeTensorInfo* WeightStore::findInfo(const std::string& name) const {
  for (auto& f : files_) {
    const SafeTensorInfo* info = f.info(name);
    if (info) return info;
  }
  return nullptr;
}

Tensor WeightStore::syntheticTensor(const std::string& name, const std::vector<int64_t>& shape) {
  synthetic_ = true;
  Rng rng(hashName(name) ^ 0x5EED12345678ull);
  Tensor t(shape);
  // Xavier-ish scale keeps activations sane for demo runs.
  float scale = 0.02f;
  if (shape.size() == 2 && shape[0] > 0 && shape[1] > 0)
    scale = (float)std::sqrt(2.0 / (double)(shape[0] + shape[1]));
  for (auto& x : t.data) x = rng.normal() * scale;
  return t;
}

bool WeightStore::get(const std::string& name, Tensor& out, bool allowSynthetic) {
  for (auto& f : files_) {
    std::vector<int64_t> shape;
    std::vector<float> data;
    if (f.getFloat(name, data, &shape)) {
      out.shape = shape;
      out.data = std::move(data);
      return true;
    }
  }
  if (allowSynthetic) {
    // No shape hint: caller should use getShaped. Refuse rather than guess.
    return false;
  }
  return false;
}

bool WeightStore::getShaped(const std::string& name, Tensor& out, const std::vector<int64_t>& shape,
                            bool allowSynthetic) {
  Tensor real;
  if (get(name, real, false) && real.shape == shape) {
    out = std::move(real);
    return true;
  }
  if (allowSynthetic) {
    out = syntheticTensor(name, shape);
    return true;
  }
  return false;
}

bool WeightStore::isComplete() const {
  if (files_.empty()) return false;
  for (const auto& f : files_) if (!f.isComplete()) return false;
  return true;
}

size_t WeightStore::tensorCount() const {
  size_t n = 0;
  for (auto& f : files_) n += f.tensorCount();
  return n;
}

}  // namespace trellis
