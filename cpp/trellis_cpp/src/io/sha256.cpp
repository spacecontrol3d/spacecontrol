#include "trellis/sha256.h"
#include <cstring>
#include <fstream>

namespace trellis {
namespace {
constexpr uint32_t K[64] = {
  0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
  0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
  0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
  0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
  0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
  0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
  0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
  0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
inline uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
}  // namespace

Sha256::Sha256() {
  static const uint32_t H0[8] = {0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,
                                 0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
  std::memcpy(h_, H0, sizeof(h_));
}

void Sha256::transform(const uint8_t block[64]) {
  uint32_t w[64];
  for (int i = 0; i < 16; ++i)
    w[i] = ((uint32_t)block[4 * i] << 24) | ((uint32_t)block[4 * i + 1] << 16) |
           ((uint32_t)block[4 * i + 2] << 8) | (uint32_t)block[4 * i + 3];
  for (int i = 16; i < 64; ++i) {
    uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
    uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
    w[i] = w[i - 16] + s0 + w[i - 7] + s1;
  }
  uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3], e = h_[4], f = h_[5], g = h_[6], hh = h_[7];
  for (int i = 0; i < 64; ++i) {
    uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
    uint32_t ch = (e & f) ^ (~e & g);
    uint32_t t1 = hh + S1 + ch + K[i] + w[i];
    uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
    uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
    uint32_t t2 = S0 + maj;
    hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
  }
  h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d; h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += hh;
}

void Sha256::update(const void* data, size_t len) {
  const uint8_t* p = (const uint8_t*)data;
  bitLen_ += (uint64_t)len * 8;
  while (len > 0) {
    size_t take = 64 - bufLen_;
    if (take > len) take = len;
    std::memcpy(buf_ + bufLen_, p, take);
    bufLen_ += take; p += take; len -= take;
    if (bufLen_ == 64) { transform(buf_); bufLen_ = 0; }
  }
}

std::string Sha256::hexDigest() {
  uint64_t bits = bitLen_;
  uint8_t pad = 0x80;
  update(&pad, 1);  // note: this bumps bitLen_ but we use saved `bits`
  uint8_t zero = 0;
  while (bufLen_ != 56) update(&zero, 1);
  uint8_t lenBuf[8];
  for (int i = 0; i < 8; ++i) lenBuf[i] = (uint8_t)(bits >> (56 - 8 * i));
  // Append length without touching bitLen_ accounting (already finalized).
  for (int i = 0; i < 8; ++i) {
    buf_[bufLen_++] = lenBuf[i];
    if (bufLen_ == 64) { transform(buf_); bufLen_ = 0; }
  }
  static const char* hexd = "0123456789abcdef";
  std::string out;
  for (int i = 0; i < 8; ++i)
    for (int s = 28; s >= 0; s -= 4) out += hexd[(h_[i] >> s) & 0xF];
  return out;
}

std::string Sha256::hashBytes(const void* data, size_t len) {
  Sha256 h; h.update(data, len); return h.hexDigest();
}

std::string Sha256::hashFile(const std::string& path, bool* ok) {
  std::ifstream in(path, std::ios::binary);
  if (!in) { if (ok) *ok = false; return ""; }
  Sha256 h;
  char chunk[65536];
  while (in) { in.read(chunk, sizeof(chunk)); std::streamsize n = in.gcount(); if (n > 0) h.update(chunk, (size_t)n); }
  if (ok) *ok = true;
  return h.hexDigest();
}

}  // namespace trellis
