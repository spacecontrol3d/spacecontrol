#pragma once
// Self-contained SHA-256 (FIPS 180-4), no crypto library dependency.
#include <cstdint>
#include <string>
#include <vector>

namespace trellis {

class Sha256 {
 public:
  Sha256();
  void update(const void* data, size_t len);
  void update(const std::string& s) { update(s.data(), s.size()); }
  std::string hexDigest();  // finalizes; object must not be reused after
  static std::string hashBytes(const void* data, size_t len);
  static std::string hashFile(const std::string& path, bool* ok = nullptr);

 private:
  void transform(const uint8_t block[64]);
  uint32_t h_[8];
  uint64_t bitLen_ = 0;
  uint8_t buf_[64];
  size_t bufLen_ = 0;
};

}  // namespace trellis
