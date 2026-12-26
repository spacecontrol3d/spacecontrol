#pragma once
// Hugging Face cache client: downloads model files into a local cache with
// `sleep 3` rate limiting between requests, resume support (-C -), SHA-256
// verification against a manifest, and an offline mode. Downloads use the
// system `curl` executable (no link-time dependency). Weights stay external
// data files; nothing is embedded in the binary.
#include <string>
#include <vector>

namespace trellis {

struct HfEntry {
  std::string repo;    // e.g. "microsoft/TRELLIS-text-xlarge"
  std::string path;    // e.g. "ckpts/ss_flow_txt_dit_XL_16l8_fp16/model.safetensors"
  std::string sha256;  // expected (empty = record only)
};

struct HfCacheOptions {
  std::string cacheDir = ".trellis_cache";
  bool offline = false;
  int retries = 3;
  int sleepSeconds = 3;  // rate limit between requests (plan requirement)
};

class HfCache {
 public:
  explicit HfCache(HfCacheOptions opts = {}) : opts_(std::move(opts)) {}
  // Local path for a repo file (cache layout mirrors HF: <repo>/<path>).
  std::string localPath(const std::string& repo, const std::string& path) const;
  bool exists(const std::string& repo, const std::string& path) const;
  // Download if missing / verify if present. Returns the local path or "".
  std::string fetch(const HfEntry& entry, std::string* error = nullptr);
  // Load/save the manifest (JSON) recording sha256 + date for provenance.
  bool loadManifest(const std::string& path);
  bool saveManifest(const std::string& path) const;
  void record(const HfEntry& entry, const std::string& actualSha256);
  const std::vector<HfEntry>& entries() const { return entries_; }

 private:
  HfCacheOptions opts_;
  std::vector<HfEntry> entries_;
  std::string manifestPath_;
};

}  // namespace trellis
