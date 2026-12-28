#include "trellis/vulkan_backend.h"
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>

#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#include <vulkan/vulkan.h>

namespace trellis {
namespace {

void* loadLibrary(const char* name) {
#if defined(_WIN32)
  return (void*)LoadLibraryA(name);
#else
  return dlopen(name, RTLD_NOW | RTLD_LOCAL);
#endif
}
void* getProc(void* lib, const char* name) {
#if defined(_WIN32)
  return (void*)GetProcAddress((HMODULE)lib, name);
#else
  return dlsym(lib, name);
#endif
}
template <typename T>
T instFn(void* lib, PFN_vkGetInstanceProcAddr getInst, VkInstance inst, const char* name) {
  return reinterpret_cast<T>(getInst(inst, name));
}

bool readSpv(const std::string& path, std::vector<uint32_t>& out) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return false;
  in.seekg(0, std::ios::end);
  std::streamoff size = in.tellg();
  if (size <= 0 || size % 4) return false;
  out.resize((size_t)size / 4);
  in.seekg(0);
  return (bool)in.read((char*)out.data(), size);
}

}  // namespace

struct VulkanBackend::Impl {
  void* lib = nullptr;
  PFN_vkGetInstanceProcAddr getInst = nullptr;
  VkInstance instance = VK_NULL_HANDLE;
  VkPhysicalDevice physical = VK_NULL_HANDLE;
  VkDevice device = VK_NULL_HANDLE;
  VkQueue queue = VK_NULL_HANDLE;
  uint32_t queueFamily = 0;
  VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
  VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
  VkPipeline pipeline = VK_NULL_HANDLE;
  VkCommandPool cmdPool = VK_NULL_HANDLE;
  VkShaderModule shader = VK_NULL_HANDLE;
  std::vector<VkDeviceSize> dummy;
};

VulkanBackend::~VulkanBackend() {
  if (!impl_) return;
  auto* i = impl_;
  // Per-call pipeline/descriptor/pool objects are destroyed at the end of
  // matmul(); only instance/device live for the backend's lifetime.
  // Destroy functions are resolved dynamically too (no link-time lib).
  if (i->device != VK_NULL_HANDLE && i->getInst) {
    auto destroyDevice = instFn<PFN_vkDestroyDevice>(i->lib, i->getInst, i->instance, "vkDestroyDevice");
    if (destroyDevice) destroyDevice(i->device, nullptr);
  }
  if (i->instance != VK_NULL_HANDLE && i->getInst) {
    auto destroyInstance = instFn<PFN_vkDestroyInstance>(i->lib, i->getInst, i->instance, "vkDestroyInstance");
    if (destroyInstance) destroyInstance(i->instance, nullptr);
  }
#if defined(_WIN32)
  FreeLibrary((HMODULE)i->lib);
#else
  dlclose(i->lib);
#endif
  delete i;
}

std::vector<VulkanDeviceInfo> VulkanBackend::enumerate() {
  std::vector<VulkanDeviceInfo> out;
  void* lib = loadLibrary("vulkan-1.dll");
  if (!lib) lib = loadLibrary("libvulkan.so.1");
  if (!lib) lib = loadLibrary("libvulkan.so");
  if (!lib) return out;
  auto getInst = (PFN_vkGetInstanceProcAddr)getProc(lib, "vkGetInstanceProcAddr");
  if (!getInst) return out;
  auto createInstance = (PFN_vkCreateInstance)getProc(lib, "vkCreateInstance");
  if (!createInstance) return out;
  VkApplicationInfo appInfo{VK_STRUCTURE_TYPE_APPLICATION_INFO};
  appInfo.pApplicationName = "trellis_cpp";
  appInfo.apiVersion = VK_API_VERSION_1_0;
  VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  ci.pApplicationInfo = &appInfo;
  VkInstance inst = VK_NULL_HANDLE;
  if (createInstance(&ci, nullptr, &inst) != VK_SUCCESS || !inst) return out;
  auto enumDevices = instFn<PFN_vkEnumeratePhysicalDevices>(lib, getInst, inst, "vkEnumeratePhysicalDevices");
  auto getProps = instFn<PFN_vkGetPhysicalDeviceProperties>(lib, getInst, inst, "vkGetPhysicalDeviceProperties");
  uint32_t count = 0;
  enumDevices(inst, &count, nullptr);
  std::vector<VkPhysicalDevice> devices(count);
  if (count && enumDevices(inst, &count, devices.data()) == VK_SUCCESS) {
    for (uint32_t i = 0; i < count; ++i) {
      VkPhysicalDeviceProperties props{};
      getProps(devices[i], &props);
      VulkanDeviceInfo info;
      info.ordinal = (int)i;
      info.name = props.deviceName;
      info.apiVersion = props.apiVersion;
      info.discreteGpu = props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
      out.push_back(info);
      std::cout << "  GPU" << i << ": " << info.name
                << (info.discreteGpu ? " (discrete)" : "") << "\n";
    }
  }
  auto destroyInstance = instFn<PFN_vkDestroyInstance>(lib, getInst, inst, "vkDestroyInstance");
  if (destroyInstance) destroyInstance(inst, nullptr);
#if defined(_WIN32)
  FreeLibrary((HMODULE)lib);
#else
  dlclose(lib);
#endif
  return out;
}

bool VulkanBackend::init(int ordinal, const std::string& nameSubstring) {
  if (!impl_) impl_ = new Impl();
  auto* i = impl_;
  i->lib = loadLibrary("vulkan-1.dll");
  if (!i->lib) i->lib = loadLibrary("libvulkan.so.1");
  if (!i->lib) i->lib = loadLibrary("libvulkan.so");
  if (!i->lib) return false;
  i->getInst = (PFN_vkGetInstanceProcAddr)getProc(i->lib, "vkGetInstanceProcAddr");
  if (!i->getInst) return false;
  auto createInstance = (PFN_vkCreateInstance)getProc(i->lib, "vkCreateInstance");
  VkApplicationInfo appInfo{VK_STRUCTURE_TYPE_APPLICATION_INFO};
  appInfo.pApplicationName = "trellis_cpp";
  appInfo.apiVersion = VK_API_VERSION_1_0;
  VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  ci.pApplicationInfo = &appInfo;
  if (createInstance(&ci, nullptr, &i->instance) != VK_SUCCESS || !i->instance) return false;
  auto enumDevices = instFn<PFN_vkEnumeratePhysicalDevices>(i->lib, i->getInst, i->instance, "vkEnumeratePhysicalDevices");
  auto getProps = instFn<PFN_vkGetPhysicalDeviceProperties>(i->lib, i->getInst, i->instance, "vkGetPhysicalDeviceProperties");
  auto getQueueFam = instFn<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(i->lib, i->getInst, i->instance, "vkGetPhysicalDeviceQueueFamilyProperties");
  uint32_t count = 0;
  if (enumDevices(i->instance, &count, nullptr) != VK_SUCCESS || !count) return false;
  std::vector<VkPhysicalDevice> devices(count);
  if (enumDevices(i->instance, &count, devices.data()) != VK_SUCCESS) return false;
  int pick = -1;
  if (ordinal >= 0 && ordinal < (int)count) {
    pick = ordinal;
  } else if (!nameSubstring.empty()) {
    for (uint32_t k = 0; k < count; ++k) {
      VkPhysicalDeviceProperties props{};
      getProps(devices[k], &props);
      if (std::string(props.deviceName).find(nameSubstring) != std::string::npos) { pick = (int)k; break; }
    }
  }
  if (pick < 0) pick = 0;
  i->physical = devices[(size_t)pick];
  VkPhysicalDeviceProperties props{};
  getProps(i->physical, &props);
  selectedName_ = props.deviceName;
  selectedOrdinal_ = pick;
  uint32_t famCount = 0;
  getQueueFam(i->physical, &famCount, nullptr);
  std::vector<VkQueueFamilyProperties> fams(famCount);
  getQueueFam(i->physical, &famCount, fams.data());
  bool found = false;
  for (uint32_t k = 0; k < famCount; ++k)
    if (fams[k].queueFlags & VK_QUEUE_COMPUTE_BIT) { i->queueFamily = k; found = true; break; }
  if (!found) return false;
  auto createDevice = instFn<PFN_vkCreateDevice>(i->lib, i->getInst, i->instance, "vkCreateDevice");
  float priority = 1.f;
  VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
  qci.queueFamilyIndex = i->queueFamily;
  qci.queueCount = 1;
  qci.pQueuePriorities = &priority;
  VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
  dci.queueCreateInfoCount = 1;
  dci.pQueueCreateInfos = &qci;
  if (createDevice(i->physical, &dci, nullptr, &i->device) != VK_SUCCESS || !i->device) return false;
  auto getQueue = instFn<PFN_vkGetDeviceQueue>(i->lib, i->getInst, i->instance, "vkGetDeviceQueue");
  getQueue(i->device, i->queueFamily, 0, &i->queue);
  ready_ = true;
  return true;
}

bool VulkanBackend::matmul(const Tensor& a, const Tensor& b, Tensor& out, const std::string& spvPath) {
  if (!ready_ || !impl_) return false;
  if (a.ndim() != 2 || b.ndim() != 2 || a.dim(1) != b.dim(0)) return false;
  auto* i = impl_;
  int64_t M = a.dim(0), K = a.dim(1), N = b.dim(1);
  std::vector<uint32_t> code;
  if (!readSpv(spvPath, code)) return false;
  auto createShaderModule = instFn<PFN_vkCreateShaderModule>(i->lib, i->getInst, i->instance, "vkCreateShaderModule");
  auto createDescriptorSetLayout = instFn<PFN_vkCreateDescriptorSetLayout>(i->lib, i->getInst, i->instance, "vkCreateDescriptorSetLayout");
  auto createPipelineLayout = instFn<PFN_vkCreatePipelineLayout>(i->lib, i->getInst, i->instance, "vkCreatePipelineLayout");
  auto createComputePipelines = instFn<PFN_vkCreateComputePipelines>(i->lib, i->getInst, i->instance, "vkCreateComputePipelines");
  auto allocateDescriptorSets = instFn<PFN_vkAllocateDescriptorSets>(i->lib, i->getInst, i->instance, "vkAllocateDescriptorSets");
  auto updateDescriptorSets = instFn<PFN_vkUpdateDescriptorSets>(i->lib, i->getInst, i->instance, "vkUpdateDescriptorSets");
  auto createBuffer = instFn<PFN_vkCreateBuffer>(i->lib, i->getInst, i->instance, "vkCreateBuffer");
  auto allocateMemory = instFn<PFN_vkAllocateMemory>(i->lib, i->getInst, i->instance, "vkAllocateMemory");
  auto bindBufferMemory = instFn<PFN_vkBindBufferMemory>(i->lib, i->getInst, i->instance, "vkBindBufferMemory");
  auto mapMemory = instFn<PFN_vkMapMemory>(i->lib, i->getInst, i->instance, "vkMapMemory");
  auto unmapMemory = instFn<PFN_vkUnmapMemory>(i->lib, i->getInst, i->instance, "vkUnmapMemory");
  auto createCommandPool = instFn<PFN_vkCreateCommandPool>(i->lib, i->getInst, i->instance, "vkCreateCommandPool");
  auto allocateCommandBuffers = instFn<PFN_vkAllocateCommandBuffers>(i->lib, i->getInst, i->instance, "vkAllocateCommandBuffers");
  auto beginCommandBuffer = instFn<PFN_vkBeginCommandBuffer>(i->lib, i->getInst, i->instance, "vkBeginCommandBuffer");
  auto endCommandBuffer = instFn<PFN_vkEndCommandBuffer>(i->lib, i->getInst, i->instance, "vkEndCommandBuffer");
  auto cmdBindPipeline = instFn<PFN_vkCmdBindPipeline>(i->lib, i->getInst, i->instance, "vkCmdBindPipeline");
  auto cmdBindDescriptorSets = instFn<PFN_vkCmdBindDescriptorSets>(i->lib, i->getInst, i->instance, "vkCmdBindDescriptorSets");
  auto cmdPushConstants = instFn<PFN_vkCmdPushConstants>(i->lib, i->getInst, i->instance, "vkCmdPushConstants");
  auto cmdDispatch = instFn<PFN_vkCmdDispatch>(i->lib, i->getInst, i->instance, "vkCmdDispatch");
  auto queueSubmit = instFn<PFN_vkQueueSubmit>(i->lib, i->getInst, i->instance, "vkQueueSubmit");
  auto createFence = instFn<PFN_vkCreateFence>(i->lib, i->getInst, i->instance, "vkCreateFence");
  auto waitForFences = instFn<PFN_vkWaitForFences>(i->lib, i->getInst, i->instance, "vkWaitForFences");
  auto destroyFence = instFn<PFN_vkDestroyFence>(i->lib, i->getInst, i->instance, "vkDestroyFence");
  auto destroyBuffer = instFn<PFN_vkDestroyBuffer>(i->lib, i->getInst, i->instance, "vkDestroyBuffer");
  auto freeMemory = instFn<PFN_vkFreeMemory>(i->lib, i->getInst, i->instance, "vkFreeMemory");
  auto destroyDescriptorPool = instFn<PFN_vkDestroyDescriptorPool>(i->lib, i->getInst, i->instance, "vkDestroyDescriptorPool");
  auto createDescriptorPool = instFn<PFN_vkCreateDescriptorPool>(i->lib, i->getInst, i->instance, "vkCreateDescriptorPool");
  auto getBufferMemoryRequirements = instFn<PFN_vkGetBufferMemoryRequirements>(i->lib, i->getInst, i->instance, "vkGetBufferMemoryRequirements");
  auto getPhysicalDeviceMemoryProperties = instFn<PFN_vkGetPhysicalDeviceMemoryProperties>(i->lib, i->getInst, i->instance, "vkGetPhysicalDeviceMemoryProperties");
  auto destroyPipeline = instFn<PFN_vkDestroyPipeline>(i->lib, i->getInst, i->instance, "vkDestroyPipeline");
  auto destroyPipelineLayout = instFn<PFN_vkDestroyPipelineLayout>(i->lib, i->getInst, i->instance, "vkDestroyPipelineLayout");
  auto destroyDescriptorSetLayout = instFn<PFN_vkDestroyDescriptorSetLayout>(i->lib, i->getInst, i->instance, "vkDestroyDescriptorSetLayout");
  auto destroyShaderModule = instFn<PFN_vkDestroyShaderModule>(i->lib, i->getInst, i->instance, "vkDestroyShaderModule");
  auto destroyCommandPool = instFn<PFN_vkDestroyCommandPool>(i->lib, i->getInst, i->instance, "vkDestroyCommandPool");

  VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
  smci.codeSize = code.size() * 4;
  smci.pCode = code.data();
  if (createShaderModule(i->device, &smci, nullptr, &i->shader) != VK_SUCCESS) return false;

  VkDescriptorSetLayoutBinding bindings[3]{};
  for (int k = 0; k < 3; ++k) {
    bindings[k].binding = (uint32_t)k;
    bindings[k].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[k].descriptorCount = 1;
    bindings[k].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  }
  VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  dslci.bindingCount = 3;
  dslci.pBindings = bindings;
  if (createDescriptorSetLayout(i->device, &dslci, nullptr, &i->dsl) != VK_SUCCESS) return false;

  VkPushConstantRange pushRange{};
  pushRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  pushRange.offset = 0;
  pushRange.size = 12;
  VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  plci.setLayoutCount = 1;
  plci.pSetLayouts = &i->dsl;
  plci.pushConstantRangeCount = 1;
  plci.pPushConstantRanges = &pushRange;
  if (createPipelineLayout(i->device, &plci, nullptr, &i->pipelineLayout) != VK_SUCCESS) return false;

  VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  cpci.stage.module = i->shader;
  cpci.stage.pName = "main";
  cpci.layout = i->pipelineLayout;
  if (createComputePipelines(i->device, VK_NULL_HANDLE, 1, &cpci, nullptr, &i->pipeline) != VK_SUCCESS) return false;

  // Host-visible coherent buffers.
  auto makeBuffer = [&](VkDeviceSize size, VkBuffer& buf, VkDeviceMemory& mem) -> bool {
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = size;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (createBuffer(i->device, &bci, nullptr, &buf) != VK_SUCCESS) return false;
    VkMemoryRequirements req{};
    getBufferMemoryRequirements(i->device, buf, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    uint32_t typeBits = req.memoryTypeBits;
    VkPhysicalDeviceMemoryProperties mp{};
    getPhysicalDeviceMemoryProperties(i->physical, &mp);
    for (uint32_t t = 0; t < mp.memoryTypeCount; ++t)
      if ((typeBits & (1u << t)) && (mp.memoryTypes[t].propertyFlags & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
                                        (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
        ai.memoryTypeIndex = t;
        break;
      }
    return allocateMemory(i->device, &ai, nullptr, &mem) == VK_SUCCESS &&
           bindBufferMemory(i->device, buf, mem, 0) == VK_SUCCESS;
  };
  VkBuffer bufA, bufB, bufC;
  VkDeviceMemory memA, memB, memC;
  if (!makeBuffer((VkDeviceSize)(a.data.size() * 4), bufA, memA) ||
      !makeBuffer((VkDeviceSize)(b.data.size() * 4), bufB, memB) ||
      !makeBuffer((VkDeviceSize)(M * N * 4), bufC, memC)) return false;
  auto writeBuffer = [&](VkBuffer buf, VkDeviceMemory mem, const void* data, size_t bytes) -> bool {
    void* mapped = nullptr;
    if (mapMemory(i->device, mem, 0, bytes, 0, &mapped) != VK_SUCCESS) return false;
    std::memcpy(mapped, data, bytes);
    unmapMemory(i->device, mem);
    (void)buf;
    return true;
  };
  writeBuffer(bufA, memA, a.data.data(), a.data.size() * 4);
  writeBuffer(bufB, memB, b.data.data(), b.data.size() * 4);
  std::vector<float> cData((size_t)(M * N), 0.f);
  writeBuffer(bufC, memC, cData.data(), cData.size() * 4);

  VkDescriptorPoolSize poolSize{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3};
  VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  dpci.maxSets = 1;
  dpci.poolSizeCount = 1;
  dpci.pPoolSizes = &poolSize;
  VkDescriptorPool pool = VK_NULL_HANDLE;
  if (createDescriptorPool(i->device, &dpci, nullptr, &pool) != VK_SUCCESS) return false;
  VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  dsai.descriptorPool = pool;
  dsai.descriptorSetCount = 1;
  dsai.pSetLayouts = &i->dsl;
  VkDescriptorSet dset = VK_NULL_HANDLE;
  if (allocateDescriptorSets(i->device, &dsai, &dset) != VK_SUCCESS) return false;
  VkDescriptorBufferInfo infos[3]{{bufA, 0, VK_WHOLE_SIZE}, {bufB, 0, VK_WHOLE_SIZE}, {bufC, 0, VK_WHOLE_SIZE}};
  VkWriteDescriptorSet writes[3]{};
  for (int k = 0; k < 3; ++k) {
    writes[k].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[k].dstSet = dset;
    writes[k].dstBinding = (uint32_t)k;
    writes[k].descriptorCount = 1;
    writes[k].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[k].pBufferInfo = &infos[k];
  }
  updateDescriptorSets(i->device, 3, writes, 0, nullptr);

  VkCommandPoolCreateInfo cpci2{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  cpci2.queueFamilyIndex = i->queueFamily;
  if (createCommandPool(i->device, &cpci2, nullptr, &i->cmdPool) != VK_SUCCESS) return false;
  VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  cbai.commandPool = i->cmdPool;
  cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  cbai.commandBufferCount = 1;
  VkCommandBuffer cmd = VK_NULL_HANDLE;
  if (allocateCommandBuffers(i->device, &cbai, &cmd) != VK_SUCCESS) return false;
  VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  beginCommandBuffer(cmd, &cbbi);
  cmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, i->pipeline);
  cmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, i->pipelineLayout, 0, 1, &dset, 0, nullptr);
  uint32_t push[3] = {(uint32_t)M, (uint32_t)N, (uint32_t)K};
  cmdPushConstants(cmd, i->pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), push);
  cmdDispatch(cmd, (uint32_t)((N + 15) / 16), (uint32_t)((M + 15) / 16), 1);
  endCommandBuffer(cmd);
  VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
  VkFence fence = VK_NULL_HANDLE;
  createFence(i->device, &fci, nullptr, &fence);
  VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  submit.commandBufferCount = 1;
  submit.pCommandBuffers = &cmd;
  if (queueSubmit(i->queue, 1, &submit, fence) == VK_SUCCESS) {
    waitForFences(i->device, 1, &fence, VK_TRUE, UINT64_MAX);
    void* mapped = nullptr;
    if (mapMemory(i->device, memC, 0, cData.size() * 4, 0, &mapped) == VK_SUCCESS) {
      std::memcpy(cData.data(), mapped, cData.size() * 4);
      unmapMemory(i->device, memC);
    }
  }
  destroyFence(i->device, fence, nullptr);
  destroyBuffer(i->device, bufA, nullptr); destroyBuffer(i->device, bufB, nullptr); destroyBuffer(i->device, bufC, nullptr);
  freeMemory(i->device, memA, nullptr); freeMemory(i->device, memB, nullptr); freeMemory(i->device, memC, nullptr);
  destroyDescriptorPool(i->device, pool, nullptr);
  // Destroy per-call pipeline objects (owned here, not by the destructor).
  destroyPipeline(i->device, i->pipeline, nullptr); i->pipeline = VK_NULL_HANDLE;
  destroyPipelineLayout(i->device, i->pipelineLayout, nullptr); i->pipelineLayout = VK_NULL_HANDLE;
  destroyDescriptorSetLayout(i->device, i->dsl, nullptr); i->dsl = VK_NULL_HANDLE;
  destroyShaderModule(i->device, i->shader, nullptr); i->shader = VK_NULL_HANDLE;
  destroyCommandPool(i->device, i->cmdPool, nullptr); i->cmdPool = VK_NULL_HANDLE;
  out = Tensor({M, N});
  out.data = std::move(cData);
  return true;
}

bool selectDevice(VulkanBackend& backend, int ordinal, const std::string& explicitName, bool wantGpu,
                  std::string* log) {
  if (!wantGpu) {
    if (log) *log = "CPU backend selected (--cpu)";
    return true;
  }
  std::cout << "Vulkan devices:\n";
  auto devices = backend.enumerate();
  if (devices.empty()) {
    if (log) *log = "Vulkan unavailable; falling back to CPU";
    std::cout << "  (none found; falling back to CPU)\n";
    return true;
  }
  std::string name = explicitName;
  if (name.empty()) {
    const char* env = std::getenv("TRELLIS_GPU");
    if (!env || !*env) env = std::getenv("SCPR_GPU");
    if (env) name = env;
  }
  if (backend.init(ordinal, name)) {
    if (log) *log = "Vulkan device GPU" + std::to_string(backend.deviceOrdinal()) + ": " + backend.deviceName();
    std::cout << "Selected GPU" << backend.deviceOrdinal() << ": " << backend.deviceName() << "\n";
  } else {
    if (log) *log = "Vulkan init failed; falling back to CPU";
  }
  return backend.available();
}

}  // namespace trellis
