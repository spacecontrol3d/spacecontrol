#include "trellis/tokenizer.h"
#include "trellis/json.h"
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace trellis {
namespace {

// GPT-2 bytes_to_unicode: printable bytes map to themselves; all other bytes
// receive code points 256, 257, ... in increasing byte order.
std::vector<int> byteEncoderTable() {
  std::vector<int> table(256);
  int next = 256;
  for (int b = 0; b < 256; ++b) {
    const bool printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) ||
                           (b >= 174 && b <= 255);
    table[(size_t)b] = printable ? b : next++;
  }
  return table;
}

void appendUtf8(std::string& out, uint32_t cp) {
  if (cp < 0x80) out += (char)cp;
  else if (cp < 0x800) {
    out += (char)(0xC0 | (cp >> 6));
    out += (char)(0x80 | (cp & 0x3F));
  } else if (cp < 0x10000) {
    out += (char)(0xE0 | (cp >> 12));
    out += (char)(0x80 | ((cp >> 6) & 0x3F));
    out += (char)(0x80 | (cp & 0x3F));
  } else {
    out += (char)(0xF0 | (cp >> 18));
    out += (char)(0x80 | ((cp >> 12) & 0x3F));
    out += (char)(0x80 | ((cp >> 6) & 0x3F));
    out += (char)(0x80 | (cp & 0x3F));
  }
}

std::string bytesToUnicodeStr(const std::string& bytes, const std::vector<int>& table) {
  std::string out;
  for (unsigned char b : bytes) appendUtf8(out, (uint32_t)table[b]);
  return out;
}

struct Codepoint {
  uint32_t value = 0;
  size_t begin = 0, end = 0;
};

// Decode UTF-8 without throwing on malformed input.  Invalid bytes are kept
// as individual code points so the byte-level BPE can still process them.
std::vector<Codepoint> decodeUtf8(const std::string& text) {
  std::vector<Codepoint> out;
  for (size_t i = 0; i < text.size();) {
    const size_t begin = i;
    const unsigned char c = (unsigned char)text[i];
    uint32_t cp = c;
    size_t len = 1;
    if ((c & 0xE0) == 0xC0) { len = 2; cp = c & 0x1F; }
    else if ((c & 0xF0) == 0xE0) { len = 3; cp = c & 0x0F; }
    else if ((c & 0xF8) == 0xF0) { len = 4; cp = c & 0x07; }
    if (i + len <= text.size()) {
      bool valid = true;
      for (size_t k = 1; k < len; ++k) {
        const unsigned char d = (unsigned char)text[i + k];
        if ((d & 0xC0) != 0x80) { valid = false; break; }
        cp = (cp << 6) | (d & 0x3F);
      }
      if (!valid || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) {
        len = 1;
        cp = c;
      }
    } else {
      len = 1;
      cp = c;
    }
    i += len;
    out.push_back({cp, begin, i});
  }
  return out;
}

bool isWhitespace(uint32_t cp) {
  if (cp == 0x20 || (cp >= 0x09 && cp <= 0x0D) || cp == 0x85 || cp == 0xA0 ||
      cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 ||
      cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000)
    return true;
  return false;
}

bool isNumber(uint32_t cp) {
  if (cp >= '0' && cp <= '9') return true;
  // Common Unicode decimal-digit blocks.  Non-ASCII letters are handled by
  // the default letter branch below; this table covers the usual CLIP text.
  static const uint32_t ranges[][2] = {
      {0x0660, 0x0669}, {0x06F0, 0x06F9}, {0x07C0, 0x07C9},
      {0x0966, 0x096F}, {0x09E6, 0x09EF}, {0x0A66, 0x0A6F},
      {0x0AE6, 0x0AEF}, {0x0B66, 0x0B6F}, {0x0BE6, 0x0BEF},
      {0x0C66, 0x0C6F}, {0x0CE6, 0x0CEF}, {0x0D66, 0x0D6F},
      {0x0DE6, 0x0DEF}, {0x0E50, 0x0E59}, {0x0ED0, 0x0ED9},
      {0x0F20, 0x0F29}, {0x1040, 0x1049}, {0x1090, 0x1099},
      {0x17E0, 0x17E9}, {0x1810, 0x1819}, {0x1946, 0x194F},
      {0x19D0, 0x19D9}, {0x1A80, 0x1A89}, {0x1A90, 0x1A99},
      {0x1B50, 0x1B59}, {0x1BB0, 0x1BB9}, {0x1C40, 0x1C49},
      {0x1C50, 0x1C59}, {0xA620, 0xA629}, {0xA8D0, 0xA8D9},
      {0xA900, 0xA909}, {0xA9D0, 0xA9D9}, {0xA9F0, 0xA9F9},
      {0xAA50, 0xAA59}, {0xABF0, 0xABF9}, {0xFF10, 0xFF19}};
  for (const auto& r : ranges) if (cp >= r[0] && cp <= r[1]) return true;
  return false;
}

bool isPunctuationOrSymbol(uint32_t cp) {
  if (cp < 0x80) return !isWhitespace(cp) && !((cp >= 'A' && cp <= 'Z') ||
                                               (cp >= 'a' && cp <= 'z') ||
                                               (cp >= '0' && cp <= '9'));
  return (cp >= 0x2000 && cp <= 0x206F) || (cp >= 0x2190 && cp <= 0x2BFF) ||
         (cp >= 0x3000 && cp <= 0x303F) || (cp >= 0x1F000 && cp <= 0x1FAFF) ||
         cp == 0x00A1 || cp == 0x00A7 || cp == 0x00AB || cp == 0x00B6 ||
         cp == 0x00B7 || cp == 0x00BF;
}

bool isLetter(uint32_t cp) {
  if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
  if (cp < 0x80 || isWhitespace(cp) || isNumber(cp) || isPunctuationOrSymbol(cp)) return false;
  // C++17 has no Unicode category API.  Treating other non-ASCII code points
  // as letters covers accented text and CJK; punctuation/symbol blocks above
  // are excluded so the common CLIP regex alternatives remain intact.
  return true;
}

bool asciiMatch(const std::string& text, size_t at, const char* token) {
  const size_t n = std::char_traits<char>::length(token);
  if (at + n > text.size()) return false;
  for (size_t i = 0; i < n; ++i) {
    unsigned char a = (unsigned char)text[at + i], b = (unsigned char)token[i];
    if (std::tolower(a) != std::tolower(b)) return false;
  }
  return true;
}

size_t advancePast(const std::vector<Codepoint>& cps, size_t index, size_t byteEnd) {
  while (index < cps.size() && cps[index].begin < byteEnd) ++index;
  return index;
}

// CLIP's slow/fast tokenizer uses the equivalent of:
//   special | contractions | letters+ | number | punctuation+
// Whitespace is skipped; it is not attached to the following word.
std::vector<std::string> pretokenize(const std::string& input) {
  std::string text = input;
  for (char& c : text) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
  const auto cps = decodeUtf8(text);
  std::vector<std::string> pieces;
  size_t i = 0;
  while (i < cps.size()) {
    const size_t at = cps[i].begin;
    if (isWhitespace(cps[i].value)) { ++i; continue; }
    bool matched = false;
    for (const char* special : {"<|startoftext|>", "<|endoftext|>"}) {
      if (asciiMatch(text, at, special)) {
        const size_t end = at + std::char_traits<char>::length(special);
        pieces.push_back(text.substr(at, end - at));
        i = advancePast(cps, i, end);
        matched = true;
        break;
      }
    }
    if (matched) continue;
    for (const char* contraction : {"'re", "'ve", "'ll", "'s", "'t", "'m", "'d"}) {
      if (asciiMatch(text, at, contraction)) {
        const size_t end = at + std::char_traits<char>::length(contraction);
        pieces.push_back(text.substr(at, end - at));
        i = advancePast(cps, i, end);
        matched = true;
        break;
      }
    }
    if (matched) continue;
    const size_t start = at;
    if (isLetter(cps[i].value)) {
      ++i;
      while (i < cps.size() && isLetter(cps[i].value)) ++i;
    } else if (isNumber(cps[i].value)) {
      ++i;  // CLIP's [\\p{N}] alternative consumes one code point.
    } else {
      ++i;
      while (i < cps.size() && !isWhitespace(cps[i].value) &&
             !isLetter(cps[i].value) && !isNumber(cps[i].value)) ++i;
    }
    pieces.push_back(text.substr(start, cps[i - 1].end - start));
  }
  return pieces;
}

bool isSpecial(const std::string& s) {
  return s == "<|startoftext|>" || s == "<|endoftext|>";
}

}  // namespace

bool ClipTokenizer::load(const std::string& dir) {
  std::ifstream vin(dir + "/vocab.json");
  std::ifstream min_(dir + "/merges.txt");
  if (!vin || !min_) return false;
  std::stringstream ss;
  ss << vin.rdbuf();
  Json vocab;
  std::string err;
  if (!parseJson(ss.str(), vocab, &err) || !vocab.isObject()) return false;
  vocab_.clear();
  for (auto& kv : vocab.asObject()) vocab_[kv.first] = (int)kv.second.asInt();
  mergeRanks_.clear();
  std::string line;
  std::getline(min_, line);  // #version: 0.2 header
  int rank = 0;
  while (std::getline(min_, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty()) continue;
    const size_t sp = line.find(' ');
    if (sp == std::string::npos) continue;
    mergeRanks_[line.substr(0, sp) + " " + line.substr(sp + 1)] = rank++;
  }
  loaded = !vocab_.empty() && !mergeRanks_.empty();
  return loaded;
}

std::vector<int64_t> ClipTokenizer::bpe(const std::string& piece) const {
  static const std::vector<int> table = byteEncoderTable();
  if (isSpecial(piece)) {
    auto it = vocab_.find(piece);
    return {it == vocab_.end() ? (int64_t)eos : (int64_t)it->second};
  }
  const std::string mapped = bytesToUnicodeStr(piece, table);
  const auto cps = decodeUtf8(mapped);
  std::vector<std::string> symbols;
  for (const auto& cp : cps) symbols.push_back(mapped.substr(cp.begin, cp.end - cp.begin));
  if (symbols.empty()) return {};
  // Upstream CLIP BPE marks the end of every regex token, not every word
  // fragment produced by a custom whitespace splitter.
  symbols.back() += "</w>";
  while (symbols.size() > 1) {
    int bestRank = -1;
    std::string bestPair;
    for (size_t i = 0; i + 1 < symbols.size(); ++i) {
      auto it = mergeRanks_.find(symbols[i] + " " + symbols[i + 1]);
      if (it != mergeRanks_.end() && (bestRank < 0 || it->second < bestRank)) {
        bestRank = it->second;
        bestPair = symbols[i] + " " + symbols[i + 1];
      }
    }
    if (bestRank < 0) break;
    std::vector<std::string> merged;
    for (size_t i = 0; i < symbols.size();) {
      if (i + 1 < symbols.size() && symbols[i] + " " + symbols[i + 1] == bestPair) {
        merged.push_back(symbols[i] + symbols[i + 1]);
        i += 2;
      } else {
        merged.push_back(symbols[i]);
        ++i;
      }
    }
    symbols = std::move(merged);
  }
  std::vector<int64_t> ids;
  for (const auto& s : symbols) {
    auto it = vocab_.find(s);
    // CLIP's default unknown token is <|endoftext|> (eos), not a dropped
    // symbol.  Dropping unknowns changes both embeddings and sequence length.
    ids.push_back(it == vocab_.end() ? (int64_t)eos : (int64_t)it->second);
  }
  return ids;
}

std::vector<int64_t> ClipTokenizer::encodeUnpadded(const std::string& text) const {
  std::vector<int64_t> ids;
  ids.push_back(bos);
  if (!loaded) {
    // Deterministic explicit-demo fallback; never used for a loaded real
    // tokenizer.  It remains separate from the real BPE path.
    std::istringstream in(text);
    std::string word;
    while (in >> word) {
      uint64_t h = 1469598103934665603ull;
      for (unsigned char c : word) { h ^= c; h *= 1099511628211ull; }
      ids.push_back((int64_t)(h % 49408));
    }
  } else {
    for (const auto& piece : pretokenize(text)) {
      auto sub = bpe(piece);
      ids.insert(ids.end(), sub.begin(), sub.end());
    }
  }
  ids.push_back(eos);
  return ids;
}

std::vector<int64_t> ClipTokenizer::encode(const std::string& text) const {
  auto ids = encodeUnpadded(text);
  if (maxLength <= 0) return {};
  if ((int64_t)ids.size() > maxLength) {
    ids.resize((size_t)maxLength);
    // HF truncation retains the terminal EOS rather than silently dropping
    // it when a prompt exceeds the context window.
    ids.back() = (int64_t)eos;
  }
  while ((int64_t)ids.size() < maxLength) ids.push_back(pad);
  return ids;
}

}  // namespace trellis
