#pragma once
// safetensors reader/writer (https://github.com/huggingface/safetensors spec).
// Header: uint64 LE length, then UTF-8 JSON; tensor data follows, offsets
// relative to the start of the data section. No Python required to read
// weights. Supports F64/F32/F16/BF16/I64/I32/I16/I8/U8/BOOL on read;
// writes F32 (and F16/BF16 when converting from float data).
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace trellis {

enum class DType { F64, F32, F16, BF16, I64, I32, I16, I8, U8, BOOL, UNKNOWN };

struct SafeTensorInfo {
  DType dtype = DType::UNKNOWN;
  std::vector<int64_t> shape;
  uint64_t offset = 0;  // relative to data-section start
  uint64_t length = 0;  // bytes
};

class SafeTensorsFile {
 public:
  // Load only the header/metadata. Tensor data is read lazily by getBytes /
  // getFloat, so multi-GB checkpoints do not require loading the whole file.
  bool loadHeader(const std::string& path, std::string* error = nullptr);
  bool load(const std::string& path, std::string* error = nullptr) { return loadHeader(path, error); }
  bool has(const std::string& name) const { return infos_.count(name) != 0; }
  const SafeTensorInfo* info(const std::string& name) const;
  std::vector<std::string> names() const;
  // Decode a tensor to float32 (F16/BF16/F64/I* all convert; BOOL -> 0/1).
  bool getFloat(const std::string& name, std::vector<float>& out, std::vector<int64_t>* shape = nullptr) const;
  // Raw bytes for a tensor.
  bool getBytes(const std::string& name, std::vector<uint8_t>& out) const;
  size_t tensorCount() const { return infos_.size(); }
  // True when every declared tensor payload is present and each byte count
  // agrees with its dtype/shape.  Header-only files can still be inspected,
  // but real inference must require this check to pass.
  bool isComplete() const;

 private:
  std::string path_;
  uint64_t dataStart_ = 0;
  uint64_t fileSize_ = 0;
  std::unordered_map<std::string, SafeTensorInfo> infos_;
};

// Write F32 tensors. `tensors` maps name -> (shape, data). Returns false on IO error.
bool writeSafeTensors(const std::string& path,
                      const std::vector<std::pair<std::string, std::pair<std::vector<int64_t>, std::vector<float>>>>& tensors,
                      std::string* error = nullptr);

// Half-precision helpers.
float halfToFloat(uint16_t h);
uint16_t floatToHalf(float f);
float bf16ToFloat(uint16_t b);
uint16_t floatToBf16(float f);
const char* dtypeName(DType d);
DType parseDType(const std::string& s);
size_t dtypeSize(DType d);

}  // namespace trellis
