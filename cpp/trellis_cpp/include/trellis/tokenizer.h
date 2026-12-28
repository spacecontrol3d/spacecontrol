#pragma once
// Byte-level BPE tokenizer for CLIP (openai/clip-vit-large-patch14).
// Loads HF `vocab.json` + `merges.txt`; encodes with GPT-2-style
// pre-tokenization and byte-to-unicode mapping. Falls back to a deterministic
// hash tokenizer when no vocab files are available (flagged; not parity).
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace trellis {

struct ClipTokenizer {
  int bos = 49406;
  int eos = 49407;
  int pad = 49407;
  int maxLength = 77;
  bool loaded = false;  // true when vocab/merges were loaded from disk

  // Load vocab.json + merges.txt from a directory. Returns false if absent.
  bool load(const std::string& dir);
  // Encode one prompt -> exactly maxLength ids (BOS ... EOS, padded with EOS).
  std::vector<int64_t> encode(const std::string& text) const;
  // Encode without padding/truncation (BOS + tokens + EOS).
  std::vector<int64_t> encodeUnpadded(const std::string& text) const;

 private:
  std::vector<int64_t> bpe(const std::string& piece) const;
  std::unordered_map<std::string, int> vocab_;
  std::unordered_map<std::string, int> mergeRanks_;  // "A B" -> rank
};

}  // namespace trellis
