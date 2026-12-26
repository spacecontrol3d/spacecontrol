#pragma once
// WeightStore: unified access to model weights from safetensors files, with a
// deterministic synthetic fallback so the pipeline runs end-to-end without
// downloads (clearly flagged in logs; synthetic weights are NOT real models).
// Real weights are external data files (see docs/PROVENANCE.md).
#include "trellis/safetensors.h"
#include "trellis/tensor.h"
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace trellis {

class WeightStore {
 public:
  // Load every *.safetensors file in `dir` (non-recursive, sorted by name).
  bool loadDir(const std::string& dir, std::string* error = nullptr);
  // Recursive variant for a real-checkpoint directory tree.  Incomplete HF
  // downloads have an `.incomplete` suffix and are deliberately ignored;
  // callers must separately verify that every required file is complete.
  bool loadDirRecursive(const std::string& dir, std::string* error = nullptr);
  bool loadFile(const std::string& path, std::string* error = nullptr);
  bool has(const std::string& name) const;
  // Metadata-only lookup; the pointer remains valid until files_ is changed.
  const SafeTensorInfo* findInfo(const std::string& name) const;
  // Fetch a tensor by exact name; if missing and `allowSynthetic`, generate a
  // deterministic pseudo-random tensor of the requested shape (seeded by the
  // name hash) and mark the store as synthetic. Returns false if neither.
  bool get(const std::string& name, Tensor& out, bool allowSynthetic = true);
  // Fetch with shape validation; on shape mismatch, fall back to synthetic
  // of the requested shape when allowed (real checkpoints vary by variant).
  bool getShaped(const std::string& name, Tensor& out, const std::vector<int64_t>& shape,
                 bool allowSynthetic = true);
  bool synthetic() const { return synthetic_; }
  bool isComplete() const;
  size_t tensorCount() const;

 private:
  Tensor syntheticTensor(const std::string& name, const std::vector<int64_t>& shape);
  std::vector<SafeTensorsFile> files_;
  bool synthetic_ = false;
};

}  // namespace trellis
