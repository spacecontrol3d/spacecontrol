#include "trellis/safetensors.h"
#include "trellis/json.h"
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>

namespace trellis {

const char* dtypeName(DType d) {
  switch (d) {
    case DType::F64: return "F64";
    case DType::F32: return "F32";
    case DType::F16: return "F16";
    case DType::BF16: return "BF16";
    case DType::I64: return "I64";
    case DType::I32: return "I32";
    case DType::I16: return "I16";
    case DType::I8: return "I8";
    case DType::U8: return "U8";
    case DType::BOOL: return "BOOL";
    default: return "UNKNOWN";
  }
}
DType parseDType(const std::string& s) {
  if (s == "F64") return DType::F64;
  if (s == "F32") return DType::F32;
  if (s == "F16") return DType::F16;
  if (s == "BF16") return DType::BF16;
  if (s == "I64") return DType::I64;
  if (s == "I32") return DType::I32;
  if (s == "I16") return DType::I16;
  if (s == "I8") return DType::I8;
  if (s == "U8") return DType::U8;
  if (s == "BOOL") return DType::BOOL;
  return DType::UNKNOWN;
}
size_t dtypeSize(DType d) {
  switch (d) {
    case DType::F64: case DType::I64: return 8;
    case DType::F32: case DType::I32: return 4;
    case DType::F16: case DType::BF16: case DType::I16: return 2;
    default: return 1;
  }
}

float halfToFloat(uint16_t h) {
  uint32_t sign = (uint32_t)(h & 0x8000) << 16;
  uint32_t exp = (h >> 10) & 0x1F;
  uint32_t mant = h & 0x3FF;
  uint32_t bits;
  if (exp == 0) {
    if (mant == 0) bits = sign;
    else {  // subnormal
      exp = 1;
      while ((mant & 0x400) == 0) { mant <<= 1; --exp; }
      mant &= 0x3FF;
      bits = sign | ((uint32_t)(exp + 112) << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((uint32_t)(exp + 112) << 23) | (mant << 13);
  }
  float f; std::memcpy(&f, &bits, 4); return f;
}

uint16_t floatToHalf(float f) {
  uint32_t x; std::memcpy(&x, &f, 4);
  uint32_t sign = (x >> 16) & 0x8000;
  int exp = (int)((x >> 23) & 0xFF) - 127 + 15;
  uint32_t mant = x & 0x7FFFFF;
  if (((x >> 23) & 0xFF) == 0xFF) return (uint16_t)(sign | 0x7C00 | (mant ? 0x200 : 0));
  if (exp <= 0) {
    if (exp < -10) return (uint16_t)sign;
    mant |= 0x800000;
    uint16_t h = (uint16_t)((mant >> (14 - exp)) + ((mant >> (13 - exp)) & 1));
    return (uint16_t)(sign | h);
  }
  if (exp >= 31) return (uint16_t)(sign | 0x7C00);
  return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

float bf16ToFloat(uint16_t b) {
  uint32_t bits = (uint32_t)b << 16;
  float f; std::memcpy(&f, &bits, 4); return f;
}
uint16_t floatToBf16(float f) {
  uint32_t x; std::memcpy(&x, &f, 4);
  return (uint16_t)((x + 0x7FFF + ((x >> 16) & 1)) >> 16);  // round-to-nearest-even approx
}

namespace {
template <typename T> T readLE(const uint8_t* p) { T v; std::memcpy(&v, p, sizeof(T)); return v; }
}  // namespace

bool SafeTensorsFile::loadHeader(const std::string& path, std::string* error) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) { if (error) *error = "cannot open " + path; return false; }
  std::streamoff size = in.tellg();
  if (size < 8) { if (error) *error = "file too small"; return false; }
  uint8_t prefix[8];
  in.seekg(0);
  if (!in.read((char*)prefix, 8)) { if (error) *error = "short read"; return false; }
  uint64_t headerLen = readLE<uint64_t>(prefix);
  // Only the header is required here. A range-downloaded header (or a
  // truncated checkpoint) can still be inspected without reading tensor data.
  if (headerLen > (uint64_t)size - 8) { if (error) *error = "bad header length"; return false; }
  std::string headerText((size_t)headerLen, '\0');
  if (headerLen && !in.read((char*)headerText.data(), (std::streamsize)headerLen)) {
    if (error) *error = "short safetensors header";
    return false;
  }
  Json header; std::string jerr;
  if (!parseJson(headerText, header, &jerr)) { if (error) *error = "bad safetensors header: " + jerr; return false; }
  if (!header.isObject()) { if (error) *error = "header is not an object"; return false; }
  infos_.clear();
  for (auto& kv : header.asObject()) {
    if (kv.first == "__metadata__") continue;
    if (!kv.second.isObject()) {
      if (error) *error = "safetensors tensor entry is not an object: " + kv.first;
      return false;
    }
    const Json* dtype = kv.second.find("dtype");
    const Json* shape = kv.second.find("shape");
    const Json* off = kv.second.find("data_offsets");
    if (!dtype || !dtype->isString() || !shape || !shape->isArray() ||
        !off || !off->isArray() || off->asArray().size() != 2) {
      if (error) *error = "malformed safetensors tensor metadata: " + kv.first;
      return false;
    }
    SafeTensorInfo info;
    info.dtype = parseDType(dtype->asString());
    if (info.dtype == DType::UNKNOWN) {
      if (error) *error = "unsupported safetensors dtype for " + kv.first + ": " + dtype->asString();
      return false;
    }
    for (const auto& e : shape->asArray()) {
      if (!e.isNum()) {
        if (error) *error = "non-numeric shape in safetensors tensor: " + kv.first;
        return false;
      }
      const double value = e.asNum();
      if (value < 0 || value > 9.0e18 || std::floor(value) != value) {
        if (error) *error = "invalid shape in safetensors tensor: " + kv.first;
        return false;
      }
      info.shape.push_back((int64_t)value);
    }
    uint64_t begin = 0, end = 0;
    for (int i = 0; i < 2; ++i) {
      const Json& e = off->asArray()[(size_t)i];
      if (!e.isNum()) {
        if (error) *error = "non-numeric data offset in safetensors tensor: " + kv.first;
        return false;
      }
      const double value = e.asNum();
      if (value < 0 || value > 9.0e18 || std::floor(value) != value) {
        if (error) *error = "invalid data offset in safetensors tensor: " + kv.first;
        return false;
      }
      if (i == 0) begin = (uint64_t)value;
      else end = (uint64_t)value;
    }
    if (end < begin) {
      if (error) *error = "reversed data offsets in safetensors tensor: " + kv.first;
      return false;
    }
    info.offset = begin;
    info.length = end - begin;
    infos_[kv.first] = info;
  }
  dataStart_ = 8 + headerLen;
  fileSize_ = (uint64_t)size;
  path_ = path;
  return true;
}

bool SafeTensorsFile::isComplete() const {
  if (path_.empty() || dataStart_ > fileSize_) return false;
  const uint64_t available = fileSize_ - dataStart_;
  if (infos_.empty()) return false;
  uint64_t maxEnd = 0;
  for (const auto& kv : infos_) {
    const SafeTensorInfo& info = kv.second;
    if (info.dtype == DType::UNKNOWN) return false;
    uint64_t count = 1;
    for (int64_t d : info.shape) {
      if (d < 0 || (d != 0 && count > std::numeric_limits<uint64_t>::max() / (uint64_t)d)) return false;
      count *= (uint64_t)d;
    }
    if (info.shape.empty()) count = 1;
    const uint64_t itemSize = dtypeSize(info.dtype);
    if (itemSize == 0 || count > std::numeric_limits<uint64_t>::max() / itemSize) return false;
    if (info.length != count * itemSize) return false;
    if (info.offset > std::numeric_limits<uint64_t>::max() - info.length) return false;
    const uint64_t end = info.offset + info.length;
    if (end > available) return false;
    maxEnd = std::max(maxEnd, end);
  }
  // Safetensors data offsets are relative to the data section and the file
  // must contain the complete declared payload (trailing bytes are harmless).
  return maxEnd <= available;
}

const SafeTensorInfo* SafeTensorsFile::info(const std::string& name) const {
  auto it = infos_.find(name);
  return it == infos_.end() ? nullptr : &it->second;
}
std::vector<std::string> SafeTensorsFile::names() const {
  std::vector<std::string> out;
  for (auto& kv : infos_) out.push_back(kv.first);
  return out;
}
bool SafeTensorsFile::getBytes(const std::string& name, std::vector<uint8_t>& out) const {
  const SafeTensorInfo* info = this->info(name);
  if (!info || info->dtype == DType::UNKNOWN || path_.empty()) return false;
  if (info->offset > std::numeric_limits<uint64_t>::max() - dataStart_) return false;
  uint64_t begin = dataStart_ + info->offset;
  if (info->length > std::numeric_limits<uint64_t>::max() - begin) return false;
  if (begin + info->length > fileSize_) return false;  // truncated/range file
  std::ifstream in(path_, std::ios::binary);
  if (!in) return false;
  in.seekg((std::streamoff)begin);
  out.resize((size_t)info->length);
  if (info->length && !in.read((char*)out.data(), (std::streamsize)info->length)) {
    out.clear();
    return false;
  }
  return true;
}

bool SafeTensorsFile::getFloat(const std::string& name, std::vector<float>& out, std::vector<int64_t>* shape) const {
  const SafeTensorInfo* info = this->info(name);
  if (!info || info->dtype == DType::UNKNOWN) return false;
  std::vector<uint8_t> raw;
  if (!getBytes(name, raw)) return false;
  if (shape) *shape = info->shape;
  uint64_t count = 1;
  for (auto d : info->shape) {
    if (d < 0 || (d != 0 && count > std::numeric_limits<uint64_t>::max() / (uint64_t)d)) return false;
    count *= (uint64_t)d;
  }
  if (info->shape.empty()) count = 1;
  const uint64_t itemSize = dtypeSize(info->dtype);
  if (itemSize == 0 || count > std::numeric_limits<uint64_t>::max() / itemSize ||
      info->length != count * itemSize) return false;
  out.resize((size_t)count);
  const uint8_t* p = raw.data();
  switch (info->dtype) {
    case DType::F32: for (size_t i = 0; i < out.size(); ++i) out[i] = readLE<float>(p + 4 * i); break;
    case DType::F64: for (size_t i = 0; i < out.size(); ++i) out[i] = (float)readLE<double>(p + 8 * i); break;
    case DType::F16: for (size_t i = 0; i < out.size(); ++i) out[i] = halfToFloat(readLE<uint16_t>(p + 2 * i)); break;
    case DType::BF16: for (size_t i = 0; i < out.size(); ++i) out[i] = bf16ToFloat(readLE<uint16_t>(p + 2 * i)); break;
    case DType::I64: for (size_t i = 0; i < out.size(); ++i) out[i] = (float)readLE<int64_t>(p + 8 * i); break;
    case DType::I32: for (size_t i = 0; i < out.size(); ++i) out[i] = (float)readLE<int32_t>(p + 4 * i); break;
    case DType::I16: for (size_t i = 0; i < out.size(); ++i) out[i] = (float)readLE<int16_t>(p + 2 * i); break;
    case DType::I8: for (size_t i = 0; i < out.size(); ++i) out[i] = (float)(int8_t)p[i]; break;
    case DType::U8: for (size_t i = 0; i < out.size(); ++i) out[i] = (float)p[i]; break;
    case DType::BOOL: for (size_t i = 0; i < out.size(); ++i) out[i] = p[i] ? 1.f : 0.f; break;
    default: return false;
  }
  return true;
}

bool writeSafeTensors(const std::string& path,
                      const std::vector<std::pair<std::string, std::pair<std::vector<int64_t>, std::vector<float>>>>& tensors,
                      std::string* error) {
  Json header(Json::Object{});
  uint64_t cursor = 0;
  std::vector<std::vector<uint8_t>> blobs;
  for (auto& t : tensors) {
    Json::Object entry;
    entry.emplace_back("dtype", Json("F32"));
    Json::Array shapeArr;
    for (auto d : t.second.first) shapeArr.push_back(Json(d));
    entry.emplace_back("shape", Json(std::move(shapeArr)));
    Json::Array off;
    off.push_back(Json((int64_t)cursor));
    cursor += (uint64_t)t.second.second.size() * 4;
    off.push_back(Json((int64_t)cursor));
    entry.emplace_back("data_offsets", Json(std::move(off)));
    header.set(t.first, Json(std::move(entry)));
    std::vector<uint8_t> blob(t.second.second.size() * 4);
    std::memcpy(blob.data(), t.second.second.data(), blob.size());
    blobs.push_back(std::move(blob));
  }
  std::string headerText = dumpJson(header, false);
  std::ofstream out(path, std::ios::binary);
  if (!out) { if (error) *error = "cannot create " + path; return false; }
  uint64_t len = headerText.size();
  out.write((const char*)&len, 8);
  out.write(headerText.data(), (std::streamsize)headerText.size());
  for (auto& b : blobs) out.write((const char*)b.data(), (std::streamsize)b.size());
  return (bool)out;
}

}  // namespace trellis
