#include "trellis/hf_cache.h"
#include "trellis/json.h"
#include "trellis/sha256.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <thread>

namespace trellis {
namespace {
std::string shellQuote(const std::string& s) {
  std::string out = "'";
  for (char c : s) {
    if (c == '\'') out += "'\\''";
    else out += c;
  }
  return out + "'";
}
void rateLimit(int seconds) {
  if (seconds > 0) std::this_thread::sleep_for(std::chrono::seconds(seconds));
}
}  // namespace

std::string HfCache::localPath(const std::string& repo, const std::string& path) const {
  return (std::filesystem::path(opts_.cacheDir) / repo / path).string();
}

bool HfCache::exists(const std::string& repo, const std::string& path) const {
  std::error_code ec;
  return std::filesystem::is_regular_file(localPath(repo, path), ec);
}

std::string HfCache::fetch(const HfEntry& entry, std::string* error) {
  std::string dest = localPath(entry.repo, entry.path);
  std::error_code ec;
  std::filesystem::create_directories(std::filesystem::path(dest).parent_path(), ec);
  if (exists(entry.repo, entry.path)) {
    if (entry.sha256.empty()) return dest;
    bool ok = false;
    std::string actual = Sha256::hashFile(dest, &ok);
    if (ok && actual == entry.sha256) return dest;
    if (error) *error = "cached file sha256 mismatch for " + dest;
    return "";
  }
  if (opts_.offline) {
    if (error) *error = "offline mode: not cached: " + entry.repo + "/" + entry.path;
    return "";
  }
  std::string url = "https://huggingface.co/" + entry.repo + "/resolve/main/" + entry.path;
  for (int attempt = 0; attempt < opts_.retries; ++attempt) {
    rateLimit(opts_.sleepSeconds);
    // -C - resumes partial downloads; -L follows redirects; fail on HTTP errors.
    std::string cmd = "curl -L --fail -C - -o " + shellQuote(dest) + " " + shellQuote(url) + " 2>/dev/null";
    int rc = std::system(cmd.c_str());
    if (rc == 0 && std::filesystem::is_regular_file(dest)) {
      bool ok = false;
      std::string actual = Sha256::hashFile(dest, &ok);
      record(entry, ok ? actual : "");
      if (!entry.sha256.empty() && actual != entry.sha256) {
        if (error) *error = "downloaded sha256 mismatch for " + url;
        return "";
      }
      return dest;
    }
  }
  if (error) *error = "download failed after retries: " + url;
  return "";
}

void HfCache::record(const HfEntry& entry, const std::string& actualSha256) {
  for (auto& e : entries_)
    if (e.repo == entry.repo && e.path == entry.path) {
      if (!actualSha256.empty()) e.sha256 = actualSha256;
      return;
    }
  HfEntry copy = entry;
  if (!actualSha256.empty()) copy.sha256 = actualSha256;
  entries_.push_back(std::move(copy));
}

bool HfCache::loadManifest(const std::string& path) {
  manifestPath_ = path;
  std::ifstream in(path);
  if (!in) return false;
  std::stringstream ss; ss << in.rdbuf();
  Json root; std::string err;
  if (!parseJson(ss.str(), root, &err) || !root.isArray()) return false;
  entries_.clear();
  for (auto& e : root.asArray()) {
    HfEntry entry;
    entry.repo = e.getString("repo");
    entry.path = e.getString("path");
    entry.sha256 = e.getString("sha256");
    entries_.push_back(std::move(entry));
  }
  return true;
}

bool HfCache::saveManifest(const std::string& path) const {
  Json::Array arr;
  for (auto& e : entries_) {
    Json obj;
    obj.set("repo", Json(e.repo));
    obj.set("path", Json(e.path));
    obj.set("sha256", Json(e.sha256));
    arr.push_back(std::move(obj));
  }
  std::ofstream out(path);
  if (!out) return false;
  out << dumpJson(Json(std::move(arr)), true) << "\n";
  return (bool)out;
}

}  // namespace trellis
