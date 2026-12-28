#pragma once
// Vulkan backend: dynamic loader (no link-time vulkan-1.lib), physical-device
// enumeration with names printed before selection, ordinal (--gpu N) or
// name-substring (TRELLIS_GPU / SCPR_GPU) selection, and a compute matmul
// kernel with CPU parity. Falls back to CPU when Vulkan / SPV is unavailable.
#include "trellis/tensor.h"
#include <string>
#include <vector>

namespace trellis {

struct VulkanDeviceInfo {
  int ordinal = -1;  // 0-based Vulkan enumeration ordinal
  std::string name;
  uint32_t apiVersion = 0;
  bool discreteGpu = false;
};

class VulkanBackend {
 public:
  VulkanBackend() = default;
  ~VulkanBackend();
  VulkanBackend(const VulkanBackend&) = delete;
  VulkanBackend& operator=(const VulkanBackend&) = delete;

  // Enumerate devices; prints names to stdout. Empty if Vulkan unavailable.
  std::vector<VulkanDeviceInfo> enumerate();
  // Select by ordinal (preferred) or name substring; creates instance/device.
  // Returns false (CPU fallback) if selection fails.
  bool init(int ordinal, const std::string& nameSubstring = "");
  bool available() const { return ready_; }
  std::string deviceName() const { return selectedName_; }
  int deviceOrdinal() const { return selectedOrdinal_; }
  // Matmul via compute shader; returns false if not ready (caller uses CPU).
  bool matmul(const Tensor& a, const Tensor& b, Tensor& out, const std::string& spvPath);

 private:
  struct Impl;
  Impl* impl_ = nullptr;
  bool ready_ = false;
  std::string selectedName_;
  int selectedOrdinal_ = -1;
};

// Resolve device selection from CLI/env: --gpu N (ordinal), else TRELLIS_GPU
// or SCPR_GPU name substring, else first device. Prints all device names.
bool selectDevice(VulkanBackend& backend, int ordinal, const std::string& explicitName,
                  bool wantGpu, std::string* log);

}  // namespace trellis
