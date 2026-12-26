// Vulkan offscreen renderer: draws the control mesh into an offscreen image
// and reads it back as PPM. No window/swapchain, no link-time Vulkan dependency
// (vulkan-1.dll is loaded dynamically), so the same binary also runs where
// Vulkan is absent (caller falls back to the CPU rasterizer).
#include "scpr/scpr.h"

#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>

#include <vulkan/vulkan.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace scpr {
namespace {

#define VKLOAD(name) name = loadProc<PFN_##name>(#name)

struct Api {
  void* lib = nullptr;
  PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr = nullptr;
  PFN_vkCreateInstance vkCreateInstance = nullptr;
  PFN_vkDestroyInstance vkDestroyInstance = nullptr;
  PFN_vkEnumeratePhysicalDevices vkEnumeratePhysicalDevices = nullptr;
  PFN_vkGetPhysicalDeviceProperties vkGetPhysicalDeviceProperties = nullptr;
  PFN_vkGetPhysicalDeviceQueueFamilyProperties vkGetPhysicalDeviceQueueFamilyProperties = nullptr;
  PFN_vkCreateDevice vkCreateDevice = nullptr;
  PFN_vkDestroyDevice vkDestroyDevice = nullptr;
  PFN_vkGetDeviceQueue vkGetDeviceQueue = nullptr;
  PFN_vkDeviceWaitIdle vkDeviceWaitIdle = nullptr;
  PFN_vkCreateCommandPool vkCreateCommandPool = nullptr;
  PFN_vkDestroyCommandPool vkDestroyCommandPool = nullptr;
  PFN_vkAllocateCommandBuffers vkAllocateCommandBuffers = nullptr;
  PFN_vkBeginCommandBuffer vkBeginCommandBuffer = nullptr;
  PFN_vkEndCommandBuffer vkEndCommandBuffer = nullptr;
  PFN_vkCreateBuffer vkCreateBuffer = nullptr;
  PFN_vkDestroyBuffer vkDestroyBuffer = nullptr;
  PFN_vkGetBufferMemoryRequirements vkGetBufferMemoryRequirements = nullptr;
  PFN_vkAllocateMemory vkAllocateMemory = nullptr;
  PFN_vkFreeMemory vkFreeMemory = nullptr;
  PFN_vkBindBufferMemory vkBindBufferMemory = nullptr;
  PFN_vkMapMemory vkMapMemory = nullptr;
  PFN_vkUnmapMemory vkUnmapMemory = nullptr;
  PFN_vkCreateImage vkCreateImage = nullptr;
  PFN_vkDestroyImage vkDestroyImage = nullptr;
  PFN_vkGetImageMemoryRequirements vkGetImageMemoryRequirements = nullptr;
  PFN_vkBindImageMemory vkBindImageMemory = nullptr;
  PFN_vkCreateImageView vkCreateImageView = nullptr;
  PFN_vkDestroyImageView vkDestroyImageView = nullptr;
  PFN_vkCreateRenderPass vkCreateRenderPass = nullptr;
  PFN_vkDestroyRenderPass vkDestroyRenderPass = nullptr;
  PFN_vkCreateFramebuffer vkCreateFramebuffer = nullptr;
  PFN_vkDestroyFramebuffer vkDestroyFramebuffer = nullptr;
  PFN_vkCreateDescriptorSetLayout vkCreateDescriptorSetLayout = nullptr;
  PFN_vkDestroyDescriptorSetLayout vkDestroyDescriptorSetLayout = nullptr;
  PFN_vkCreatePipelineLayout vkCreatePipelineLayout = nullptr;
  PFN_vkDestroyPipelineLayout vkDestroyPipelineLayout = nullptr;
  PFN_vkCreateDescriptorPool vkCreateDescriptorPool = nullptr;
  PFN_vkDestroyDescriptorPool vkDestroyDescriptorPool = nullptr;
  PFN_vkAllocateDescriptorSets vkAllocateDescriptorSets = nullptr;
  PFN_vkUpdateDescriptorSets vkUpdateDescriptorSets = nullptr;
  PFN_vkCreateShaderModule vkCreateShaderModule = nullptr;
  PFN_vkDestroyShaderModule vkDestroyShaderModule = nullptr;
  PFN_vkCreateGraphicsPipelines vkCreateGraphicsPipelines = nullptr;
  PFN_vkCreateComputePipelines vkCreateComputePipelines = nullptr;
  PFN_vkDestroyPipeline vkDestroyPipeline = nullptr;
  PFN_vkCmdDispatch vkCmdDispatch = nullptr;
  PFN_vkCmdPipelineBarrier vkCmdPipelineBarrier = nullptr;
  PFN_vkCmdPushConstants vkCmdPushConstants = nullptr;
  PFN_vkCmdBeginRenderPass vkCmdBeginRenderPass = nullptr;
  PFN_vkCmdEndRenderPass vkCmdEndRenderPass = nullptr;
  PFN_vkCmdBindPipeline vkCmdBindPipeline = nullptr;
  PFN_vkCmdBindVertexBuffers vkCmdBindVertexBuffers = nullptr;
  PFN_vkCmdBindDescriptorSets vkCmdBindDescriptorSets = nullptr;
  PFN_vkCmdDraw vkCmdDraw = nullptr;
  PFN_vkCmdCopyImageToBuffer vkCmdCopyImageToBuffer = nullptr;
  PFN_vkCreateFence vkCreateFence = nullptr;
  PFN_vkDestroyFence vkDestroyFence = nullptr;
  PFN_vkWaitForFences vkWaitForFences = nullptr;
  PFN_vkQueueSubmit vkQueueSubmit = nullptr;
  PFN_vkQueueWaitIdle vkQueueWaitIdle = nullptr;
  VkInstance instance = VK_NULL_HANDLE;
  VkDevice device = VK_NULL_HANDLE;

  template <typename T> T loadProc(const char* name) {
    if (!vkGetInstanceProcAddr) return nullptr;
    VkInstance inst = instance ? instance : VK_NULL_HANDLE;
    return reinterpret_cast<T>(vkGetInstanceProcAddr(inst, name));
  }
  bool loadAll() {
    vkGetInstanceProcAddr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(getProcAddress("vkGetInstanceProcAddr"));
    if (!vkGetInstanceProcAddr) return false;
    VKLOAD(vkCreateInstance);
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "scpr";
    app.apiVersion = VK_API_VERSION_1_0;
    VkInstanceCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ci.pApplicationInfo = &app;
    if (!vkCreateInstance || vkCreateInstance(&ci, nullptr, &instance) != VK_SUCCESS) return false;
    VKLOAD(vkDestroyInstance);
    VKLOAD(vkEnumeratePhysicalDevices);
    VKLOAD(vkGetPhysicalDeviceProperties);
    VKLOAD(vkGetPhysicalDeviceQueueFamilyProperties);
    VKLOAD(vkCreateDevice);
    VKLOAD(vkDestroyDevice);
    VKLOAD(vkGetDeviceQueue);
    VKLOAD(vkDeviceWaitIdle);
    VKLOAD(vkCreateCommandPool);
    VKLOAD(vkDestroyCommandPool);
    VKLOAD(vkAllocateCommandBuffers);
    VKLOAD(vkBeginCommandBuffer);
    VKLOAD(vkEndCommandBuffer);
    VKLOAD(vkCreateBuffer);
    VKLOAD(vkDestroyBuffer);
    VKLOAD(vkGetBufferMemoryRequirements);
    VKLOAD(vkAllocateMemory);
    VKLOAD(vkFreeMemory);
    VKLOAD(vkBindBufferMemory);
    VKLOAD(vkMapMemory);
    VKLOAD(vkUnmapMemory);
    VKLOAD(vkCreateImage);
    VKLOAD(vkDestroyImage);
    VKLOAD(vkGetImageMemoryRequirements);
    VKLOAD(vkBindImageMemory);
    VKLOAD(vkCreateImageView);
    VKLOAD(vkDestroyImageView);
    VKLOAD(vkCreateRenderPass);
    VKLOAD(vkDestroyRenderPass);
    VKLOAD(vkCreateFramebuffer);
    VKLOAD(vkDestroyFramebuffer);
    VKLOAD(vkCreateDescriptorSetLayout);
    VKLOAD(vkDestroyDescriptorSetLayout);
    VKLOAD(vkCreatePipelineLayout);
    VKLOAD(vkDestroyPipelineLayout);
    VKLOAD(vkCreateDescriptorPool);
    VKLOAD(vkDestroyDescriptorPool);
    VKLOAD(vkAllocateDescriptorSets);
    VKLOAD(vkUpdateDescriptorSets);
    VKLOAD(vkCreateShaderModule);
    VKLOAD(vkDestroyShaderModule);
    VKLOAD(vkCreateGraphicsPipelines);
    VKLOAD(vkCreateComputePipelines);
    VKLOAD(vkDestroyPipeline);
    VKLOAD(vkCmdDispatch);
    VKLOAD(vkCmdPipelineBarrier);
    VKLOAD(vkCmdPushConstants);
    VKLOAD(vkCmdBeginRenderPass);
    VKLOAD(vkCmdEndRenderPass);
    VKLOAD(vkCmdBindPipeline);
    VKLOAD(vkCmdBindVertexBuffers);
    VKLOAD(vkCmdBindDescriptorSets);
    VKLOAD(vkCmdDraw);
    VKLOAD(vkCmdCopyImageToBuffer);
    VKLOAD(vkCreateFence);
    VKLOAD(vkDestroyFence);
    VKLOAD(vkWaitForFences);
    VKLOAD(vkQueueSubmit);
    VKLOAD(vkQueueWaitIdle);
    return true;
  }
  void* getProcAddress(const char* name) {
#ifdef _WIN32
    return (void*)GetProcAddress((HMODULE)lib, name);
#else
    return dlsym(lib, name);
#endif
  }
  void unload() {
    if (instance) vkDestroyInstance(instance, nullptr);
#ifdef _WIN32
    if (lib) FreeLibrary((HMODULE)lib);
#else
    if (lib) dlclose(lib);
#endif
    lib = nullptr; instance = VK_NULL_HANDLE;
  }
};

struct GpuBuffer {
  VkBuffer buffer = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  VkDeviceSize size = 0;
};
struct GpuImage {
  VkImage image = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  VkImageView view = VK_NULL_HANDLE;
  VkFormat format = VK_FORMAT_UNDEFINED;
};

uint32_t findMemoryType(Api& api, VkPhysicalDevice phys, uint32_t typeBits,
                        VkMemoryPropertyFlags wanted) {
  VkPhysicalDeviceMemoryProperties props{};
  // loaded through instance-level proc addr
  auto vkGetPhysicalDeviceMemoryProperties =
      api.loadProc<PFN_vkGetPhysicalDeviceMemoryProperties>("vkGetPhysicalDeviceMemoryProperties");
  vkGetPhysicalDeviceMemoryProperties(phys, &props);
  for (uint32_t i = 0; i < props.memoryTypeCount; ++i)
    if ((typeBits & (1u << i)) && (props.memoryTypes[i].propertyFlags & wanted) == wanted) return i;
  return UINT32_MAX;
}

bool createBuffer(Api& api, VkPhysicalDevice phys, VkDeviceSize size,
                  VkBufferUsageFlags usage, VkMemoryPropertyFlags memProps, GpuBuffer& out) {
  VkBufferCreateInfo bci{};
  bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  bci.size = size; bci.usage = usage; bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  if (api.vkCreateBuffer(api.device, &bci, nullptr, &out.buffer) != VK_SUCCESS) return false;
  VkMemoryRequirements mr{};
  api.vkGetBufferMemoryRequirements(api.device, out.buffer, &mr);
  out.size = mr.size;
  uint32_t mt = findMemoryType(api, phys, mr.memoryTypeBits, memProps);
  if (mt == UINT32_MAX) return false;
  VkMemoryAllocateInfo mai{};
  mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  mai.allocationSize = mr.size; mai.memoryTypeIndex = mt;
  if (api.vkAllocateMemory(api.device, &mai, nullptr, &out.memory) != VK_SUCCESS) return false;
  return api.vkBindBufferMemory(api.device, out.buffer, out.memory, 0) == VK_SUCCESS;
}

bool createImage(Api& api, VkPhysicalDevice phys, int w, int h, VkFormat format,
                 VkImageUsageFlags usage, GpuImage& out) {
  out.format = format;
  VkImageCreateInfo ici{};
  ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
  ici.imageType = VK_IMAGE_TYPE_2D;
  ici.format = format;
  ici.extent = {(uint32_t)w, (uint32_t)h, 1};
  ici.mipLevels = 1; ici.arrayLayers = 1;
  ici.samples = VK_SAMPLE_COUNT_1_BIT;
  ici.tiling = VK_IMAGE_TILING_OPTIMAL;
  ici.usage = usage;
  ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  if (api.vkCreateImage(api.device, &ici, nullptr, &out.image) != VK_SUCCESS) return false;
  VkMemoryRequirements mr{};
  api.vkGetImageMemoryRequirements(api.device, out.image, &mr);
  uint32_t mt = findMemoryType(api, phys, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
  if (mt == UINT32_MAX) return false;
  VkMemoryAllocateInfo mai{};
  mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  mai.allocationSize = mr.size; mai.memoryTypeIndex = mt;
  if (api.vkAllocateMemory(api.device, &mai, nullptr, &out.memory) != VK_SUCCESS) return false;
  if (api.vkBindImageMemory(api.device, out.image, out.memory, 0) != VK_SUCCESS) return false;
  VkImageViewCreateInfo ivci{};
  ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
  ivci.image = out.image; ivci.viewType = VK_IMAGE_VIEW_TYPE_2D; ivci.format = format;
  ivci.subresourceRange.aspectMask =
      (format == VK_FORMAT_D32_SFLOAT) ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
  ivci.subresourceRange.baseMipLevel = 0; ivci.subresourceRange.levelCount = 1;
  ivci.subresourceRange.baseArrayLayer = 0; ivci.subresourceRange.layerCount = 1;
  return api.vkCreateImageView(api.device, &ivci, nullptr, &out.view) == VK_SUCCESS;
}

struct DeviceChoice {
  VkPhysicalDevice phys = VK_NULL_HANDLE;
  uint32_t queueFamily = UINT32_MAX;
};

// Lists all physical devices as GPU0, GPU1, ... (vulkaninfo ordinals) and
// selects by ordinal (deviceIndex >= 0) or name substring (SCPR_GPU).
bool chooseDevice(Api& api, int deviceIndex, DeviceChoice& out) {
  uint32_t numPhys = 0;
  if (api.vkEnumeratePhysicalDevices(api.instance, &numPhys, nullptr) != VK_SUCCESS || numPhys == 0)
    return false;
  std::vector<VkPhysicalDevice> phys(numPhys);
  api.vkEnumeratePhysicalDevices(api.instance, &numPhys, phys.data());
  const char* want = std::getenv("SCPR_GPU");
  for (uint32_t i = 0; i < numPhys; ++i) {
    VkPhysicalDeviceProperties props{};
    api.vkGetPhysicalDeviceProperties(phys[i], &props);
    std::cout << "[vulkan] GPU" << i << ": " << props.deviceName << "\n";
    if (deviceIndex >= 0 && (int)i != deviceIndex) continue;
    if (deviceIndex < 0 && want && !std::strstr(props.deviceName, want)) continue;
    uint32_t qCount = 0;
    api.vkGetPhysicalDeviceQueueFamilyProperties(phys[i], &qCount, nullptr);
    std::vector<VkQueueFamilyProperties> qprops(qCount);
    api.vkGetPhysicalDeviceQueueFamilyProperties(phys[i], &qCount, qprops.data());
    for (uint32_t q = 0; q < qCount; ++q) {
      if (qprops[q].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) {
        out.phys = phys[i]; out.queueFamily = q;
        return true;
      }
    }
  }
  return false;
}

bool createDevice(Api& api, const DeviceChoice& choice) {
  float priority = 1.0f;
  VkDeviceQueueCreateInfo qci{};
  qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
  qci.queueFamilyIndex = choice.queueFamily; qci.queueCount = 1; qci.pQueuePriorities = &priority;
  VkDeviceCreateInfo dci{};
  dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
  dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
  if (api.vkCreateDevice(choice.phys, &dci, nullptr, &api.device) != VK_SUCCESS) return false;
  return true;
}

std::vector<uint8_t> readSpv(const std::string& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) return {};
  std::streamsize size = f.tellg();
  f.seekg(0);
  std::vector<uint8_t> data((size_t)size);
  f.read(reinterpret_cast<char*>(data.data()), size);
  return data;
}

} // namespace

bool renderVulkanPPM(const Mesh& mesh, const std::string& path, int W, int H, std::string* error,
                     int deviceIndex) {
  auto fail = [&](const std::string& msg) {
    if (error) *error = msg;
    std::cerr << "[vulkan] " << msg << "\n";
    return false;
  };

  Api api;
#ifdef _WIN32
  api.lib = (void*)LoadLibraryA("vulkan-1.dll");
#else
  api.lib = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
  if (!api.lib) api.lib = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
#endif
  if (!api.lib || !api.loadAll()) return fail("could not load Vulkan loader");

  DeviceChoice choice;
  if (!chooseDevice(api, deviceIndex, choice)) { api.unload(); return fail("no matching graphics device"); }
  VkPhysicalDevice selected = choice.phys;
  uint32_t queueFamily = choice.queueFamily;
  if (!createDevice(api, choice)) { api.unload(); return fail("vkCreateDevice failed"); }
  VkPhysicalDeviceProperties chosenProps{};
  api.vkGetPhysicalDeviceProperties(selected, &chosenProps);
  std::cout << "[vulkan] selected: " << chosenProps.deviceName << "\n";
  VkQueue queue = VK_NULL_HANDLE;
  api.vkGetDeviceQueue(api.device, queueFamily, 0, &queue);

  // ---- geometry: non-indexed triangles, pos3 + color3 ----
  struct V { float pos[3]; float color[3]; };
  std::vector<V> verts;
  verts.reserve(mesh.triangles.size() * 3);
  for (const auto& t : mesh.triangles)
    for (uint32_t idx : {t.a, t.b, t.c}) {
      const Vec3& p = mesh.vertices[idx];
      verts.push_back({{p.x, p.y, p.z}, {0.95f, 0.55f, 0.20f}});
    }
  GpuBuffer vbuf, ubuf, readbuf;
  VkDeviceSize vsize = verts.size() * sizeof(V);
  if (!createBuffer(api, selected, vsize, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, vbuf)) { api.unload(); return fail("vertex buffer"); }
  {
    VkMemoryRequirements mr{};
    api.vkGetBufferMemoryRequirements(api.device, vbuf.buffer, &mr);
    uint32_t mt = findMemoryType(api, selected, mr.memoryTypeBits,
                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    // vertex buffer was device-local; upload through a staging buffer
    GpuBuffer staging;
    if (!createBuffer(api, selected, vsize, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, staging)) {
      api.unload(); return fail("staging buffer");
    }
    void* mapped = nullptr;
    api.vkMapMemory(api.device, staging.memory, 0, vsize, 0, &mapped);
    std::memcpy(mapped, verts.data(), vsize);
    api.vkUnmapMemory(api.device, staging.memory);
    // copy staging -> vertex buffer
    VkCommandPoolCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.queueFamilyIndex = queueFamily;
    VkCommandPool pool = VK_NULL_HANDLE;
    api.vkCreateCommandPool(api.device, &cpci, nullptr, &pool);
    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = pool; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
    VkCommandBuffer cmdBuf = VK_NULL_HANDLE;
    api.vkAllocateCommandBuffers(api.device, &cbai, &cmdBuf);
    VkCommandBufferBeginInfo begin{};
    begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    api.vkBeginCommandBuffer(cmdBuf, &begin);
    VkBufferCopy region{0, 0, vsize};
    // loaded on demand (not in the main table)
    auto vkCmdCopyBuffer = api.loadProc<PFN_vkCmdCopyBuffer>("vkCmdCopyBuffer");
    vkCmdCopyBuffer(cmdBuf, staging.buffer, vbuf.buffer, 1, &region);
    api.vkEndCommandBuffer(cmdBuf);
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO; si.commandBufferCount = 1; si.pCommandBuffers = &cmdBuf;
    api.vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
    api.vkQueueWaitIdle(queue);
    api.vkDestroyCommandPool(api.device, pool, nullptr);
    api.vkDestroyBuffer(api.device, staging.buffer, nullptr);
    api.vkFreeMemory(api.device, staging.memory, nullptr);
    (void)mt;
  }
  auto mvp = makeMVPMatrix((float)W / H, 50.0f, 0.1f, 100.0f);
  if (!createBuffer(api, selected, sizeof(mvp), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, ubuf)) {
    api.unload(); return fail("uniform buffer");
  }
  {
    void* mapped = nullptr;
    api.vkMapMemory(api.device, ubuf.memory, 0, sizeof(mvp), 0, &mapped);
    std::memcpy(mapped, mvp.data(), sizeof(mvp));
    api.vkUnmapMemory(api.device, ubuf.memory);
  }
  if (!createBuffer(api, selected, (VkDeviceSize)W * H * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, readbuf)) {
    api.unload(); return fail("readback buffer");
  }

  GpuImage color, depth;
  if (!createImage(api, selected, W, H, VK_FORMAT_R8G8B8A8_UNORM,
                   VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, color) ||
      !createImage(api, selected, W, H, VK_FORMAT_D32_SFLOAT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, depth)) {
    api.unload(); return fail("images");
  }

  // ---- render pass: color -> TRANSFER_SRC_OPTIMAL, depth attachment ----
  VkAttachmentDescription attachments[2]{};
  attachments[0].format = VK_FORMAT_R8G8B8A8_UNORM;
  attachments[0].samples = VK_SAMPLE_COUNT_1_BIT;
  attachments[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
  attachments[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
  attachments[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  attachments[0].finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
  attachments[1] = attachments[0];
  attachments[1].format = VK_FORMAT_D32_SFLOAT;
  attachments[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
  attachments[1].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
  VkAttachmentReference colorRef{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
  VkAttachmentReference depthRef{1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
  VkSubpassDescription sub{};
  sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
  sub.colorAttachmentCount = 1; sub.pColorAttachments = &colorRef;
  sub.pDepthStencilAttachment = &depthRef;
  VkSubpassDependency deps[2]{};
  deps[0].srcSubpass = VK_SUBPASS_EXTERNAL; deps[0].dstSubpass = 0;
  deps[0].srcStageMask = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
  deps[0].dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                         VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
  deps[0].dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
  deps[1].srcSubpass = 0; deps[1].dstSubpass = VK_SUBPASS_EXTERNAL;
  deps[1].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
  deps[1].dstStageMask = VK_PIPELINE_STAGE_TRANSFER_BIT;
  deps[1].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
  deps[1].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
  VkRenderPassCreateInfo rpci{};
  rpci.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
  rpci.attachmentCount = 2; rpci.pAttachments = attachments;
  rpci.subpassCount = 1; rpci.pSubpasses = &sub;
  rpci.dependencyCount = 2; rpci.pDependencies = deps;
  VkRenderPass renderPass = VK_NULL_HANDLE;
  if (api.vkCreateRenderPass(api.device, &rpci, nullptr, &renderPass) != VK_SUCCESS) {
    api.unload(); return fail("render pass");
  }
  VkImageView views[2] = {color.view, depth.view};
  VkFramebufferCreateInfo fbci{};
  fbci.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
  fbci.renderPass = renderPass; fbci.attachmentCount = 2; fbci.pAttachments = views;
  fbci.width = W; fbci.height = H; fbci.layers = 1;
  VkFramebuffer fb = VK_NULL_HANDLE;
  api.vkCreateFramebuffer(api.device, &fbci, nullptr, &fb);

  // ---- descriptor set: one uniform buffer ----
  VkDescriptorSetLayoutBinding binding{};
  binding.binding = 0; binding.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
  binding.descriptorCount = 1; binding.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
  VkDescriptorSetLayoutCreateInfo dslci{};
  dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  dslci.bindingCount = 1; dslci.pBindings = &binding;
  VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
  api.vkCreateDescriptorSetLayout(api.device, &dslci, nullptr, &dsl);
  VkPipelineLayoutCreateInfo plci{};
  plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  plci.setLayoutCount = 1; plci.pSetLayouts = &dsl;
  VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
  api.vkCreatePipelineLayout(api.device, &plci, nullptr, &pipelineLayout);
  VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1};
  VkDescriptorPoolCreateInfo dpci{};
  dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
  dpci.maxSets = 1; dpci.poolSizeCount = 1; dpci.pPoolSizes = &dps;
  VkDescriptorPool pool = VK_NULL_HANDLE;
  api.vkCreateDescriptorPool(api.device, &dpci, nullptr, &pool);
  VkDescriptorSetAllocateInfo dsai{};
  dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
  dsai.descriptorPool = pool; dsai.descriptorSetCount = 1; dsai.pSetLayouts = &dsl;
  VkDescriptorSet ds = VK_NULL_HANDLE;
  api.vkAllocateDescriptorSets(api.device, &dsai, &ds);
  VkDescriptorBufferInfo dbi{ubuf.buffer, 0, sizeof(mvp)};
  VkWriteDescriptorSet write{};
  write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
  write.dstSet = ds; write.dstBinding = 0; write.descriptorCount = 1;
  write.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER; write.pBufferInfo = &dbi;
  api.vkUpdateDescriptorSets(api.device, 1, &write, 0, nullptr);

  // ---- shaders + pipeline ----
  auto loadShader = [&](const char* path, VkShaderModule& out) {
    auto bytes = readSpv(path);
    if (bytes.empty()) return false;
    VkShaderModuleCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = bytes.size();
    smci.pCode = reinterpret_cast<const uint32_t*>(bytes.data());
    return api.vkCreateShaderModule(api.device, &smci, nullptr, &out) == VK_SUCCESS;
  };
  VkShaderModule vert = VK_NULL_HANDLE, frag = VK_NULL_HANDLE;
  if (!loadShader("shaders/tri_vert.spv", vert) || !loadShader("shaders/tri_frag.spv", frag)) {
    api.unload(); return fail("shader SPV not found (run build.sh first)");
  }
  VkPipelineShaderStageCreateInfo stages[2]{};
  stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT; stages[0].module = vert; stages[0].pName = "main";
  stages[1] = stages[0]; stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT; stages[1].module = frag;
  VkVertexInputAttributeDescription attrs[2]{};
  attrs[0].location = 0; attrs[0].format = VK_FORMAT_R32G32B32_SFLOAT; attrs[0].offset = 0;
  attrs[1].location = 1; attrs[1].format = VK_FORMAT_R32G32B32_SFLOAT; attrs[1].offset = 12;
  VkVertexInputBindingDescription vbind{0, (uint32_t)sizeof(V), VK_VERTEX_INPUT_RATE_VERTEX};
  VkPipelineVertexInputStateCreateInfo vin{};
  vin.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
  vin.vertexBindingDescriptionCount = 1; vin.pVertexBindingDescriptions = &vbind;
  vin.vertexAttributeDescriptionCount = 2; vin.pVertexAttributeDescriptions = attrs;
  VkPipelineInputAssemblyStateCreateInfo ia{};
  ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
  ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
  VkViewport viewport{0, 0, (float)W, (float)H, 0, 1};
  VkRect2D scissor{{0, 0}, {(uint32_t)W, (uint32_t)H}};
  VkPipelineViewportStateCreateInfo vp{};
  vp.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
  vp.viewportCount = 1; vp.pViewports = &viewport; vp.scissorCount = 1; vp.pScissors = &scissor;
  VkPipelineRasterizationStateCreateInfo rs{};
  rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
  rs.polygonMode = VK_POLYGON_MODE_FILL; rs.cullMode = VK_CULL_MODE_NONE;
  rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE; rs.lineWidth = 1.0f;
  VkPipelineMultisampleStateCreateInfo ms{};
  ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
  ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
  VkPipelineDepthStencilStateCreateInfo depthState{};
  depthState.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
  depthState.depthTestEnable = VK_TRUE; depthState.depthWriteEnable = VK_TRUE; depthState.depthCompareOp = VK_COMPARE_OP_LESS;
  VkPipelineColorBlendAttachmentState cba{};
  cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                       VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
  VkPipelineColorBlendStateCreateInfo blendState{};
  blendState.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
  blendState.attachmentCount = 1; blendState.pAttachments = &cba;
  VkGraphicsPipelineCreateInfo gpci{};
  gpci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
  gpci.stageCount = 2; gpci.pStages = stages;
  gpci.pVertexInputState = &vin; gpci.pInputAssemblyState = &ia;
  gpci.pViewportState = &vp; gpci.pRasterizationState = &rs;
  gpci.pMultisampleState = &ms; gpci.pDepthStencilState = &depthState;
  gpci.pColorBlendState = &blendState; gpci.layout = pipelineLayout; gpci.renderPass = renderPass;
  VkPipeline pipeline = VK_NULL_HANDLE;
  if (api.vkCreateGraphicsPipelines(api.device, VK_NULL_HANDLE, 1, &gpci, nullptr, &pipeline) != VK_SUCCESS) {
    api.unload(); return fail("graphics pipeline");
  }

  // ---- command buffer: render + copy to readback buffer ----
  VkCommandPoolCreateInfo cpci{};
  cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
  cpci.queueFamilyIndex = queueFamily;
  VkCommandPool pool2 = VK_NULL_HANDLE;
  api.vkCreateCommandPool(api.device, &cpci, nullptr, &pool2);
  VkCommandBufferAllocateInfo cbai{};
  cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  cbai.commandPool = pool2; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
  VkCommandBuffer cmdBuf = VK_NULL_HANDLE;
  api.vkAllocateCommandBuffers(api.device, &cbai, &cmdBuf);
  VkCommandBufferBeginInfo begin{};
  begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  api.vkBeginCommandBuffer(cmdBuf, &begin);
  VkClearValue clears[2];
  std::memset(clears, 0, sizeof(clears));
  clears[0].color.float32[0] = 0.09f;
  clears[0].color.float32[1] = 0.07f;
  clears[0].color.float32[2] = 0.10f;
  clears[0].color.float32[3] = 1.0f;
  clears[1].depthStencil.depth = 1.0f;
  clears[1].depthStencil.stencil = 0;
  VkRenderPassBeginInfo rpbi{};
  rpbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
  rpbi.renderPass = renderPass; rpbi.framebuffer = fb;
  rpbi.renderArea.extent = {(uint32_t)W, (uint32_t)H};
  rpbi.clearValueCount = 2; rpbi.pClearValues = clears;
  api.vkCmdBeginRenderPass(cmdBuf, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
  api.vkCmdBindPipeline(cmdBuf, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
  VkDeviceSize offset = 0;
  api.vkCmdBindVertexBuffers(cmdBuf, 0, 1, &vbuf.buffer, &offset);
  api.vkCmdBindDescriptorSets(cmdBuf, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout, 0, 1, &ds, 0, nullptr);
  api.vkCmdDraw(cmdBuf, (uint32_t)verts.size(), 1, 0, 0);
  api.vkCmdEndRenderPass(cmdBuf);
  VkBufferImageCopy copy{};
  copy.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
  copy.imageSubresource.layerCount = 1;
  copy.imageExtent = {(uint32_t)W, (uint32_t)H, 1};
  api.vkCmdCopyImageToBuffer(cmdBuf, color.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                             readbuf.buffer, 1, &copy);
  api.vkEndCommandBuffer(cmdBuf);
  VkFenceCreateInfo fci{};
  fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
  VkFence fence = VK_NULL_HANDLE;
  api.vkCreateFence(api.device, &fci, nullptr, &fence);
  VkSubmitInfo si{};
  si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO; si.commandBufferCount = 1; si.pCommandBuffers = &cmdBuf;
  api.vkQueueSubmit(queue, 1, &si, fence);
  api.vkWaitForFences(api.device, 1, &fence, VK_TRUE, UINT64_MAX);

  void* mapped = nullptr;
  api.vkMapMemory(api.device, readbuf.memory, 0, (VkDeviceSize)W * H * 4, 0, &mapped);
  std::ofstream out(path, std::ios::binary);
  if (!out) { api.unload(); return fail("cannot write output PPM"); }
  out << "P6\n" << W << ' ' << H << "\n255\n";
  const uint8_t* rgba = static_cast<const uint8_t*>(mapped);
  for (size_t i = 0; i < (size_t)W * H; ++i) {
    char rgb[3] = {(char)rgba[i * 4 + 0], (char)rgba[i * 4 + 1], (char)rgba[i * 4 + 2]};
    out.write(rgb, 3);
  }
  api.vkUnmapMemory(api.device, readbuf.memory);
  out.close();

  // ---- cleanup ----
  api.vkDestroyFence(api.device, fence, nullptr);
  api.vkDestroyCommandPool(api.device, pool2, nullptr);
  api.vkDestroyPipeline(api.device, pipeline, nullptr);
  api.vkDestroyShaderModule(api.device, vert, nullptr);
  api.vkDestroyShaderModule(api.device, frag, nullptr);
  api.vkDestroyDescriptorPool(api.device, pool, nullptr);
  api.vkDestroyPipelineLayout(api.device, pipelineLayout, nullptr);
  api.vkDestroyDescriptorSetLayout(api.device, dsl, nullptr);
  api.vkDestroyFramebuffer(api.device, fb, nullptr);
  api.vkDestroyRenderPass(api.device, renderPass, nullptr);
  api.vkDestroyImageView(api.device, color.view, nullptr);
  api.vkDestroyImageView(api.device, depth.view, nullptr);
  api.vkDestroyImage(api.device, color.image, nullptr);
  api.vkDestroyImage(api.device, depth.image, nullptr);
  api.vkFreeMemory(api.device, color.memory, nullptr);
  api.vkFreeMemory(api.device, depth.memory, nullptr);
  api.vkDestroyBuffer(api.device, vbuf.buffer, nullptr);
  api.vkFreeMemory(api.device, vbuf.memory, nullptr);
  api.vkDestroyBuffer(api.device, ubuf.buffer, nullptr);
  api.vkFreeMemory(api.device, ubuf.memory, nullptr);
  api.vkDestroyBuffer(api.device, readbuf.buffer, nullptr);
  api.vkFreeMemory(api.device, readbuf.memory, nullptr);
  api.vkDestroyDevice(api.device, nullptr);
  api.unload();
  return true;
}

// --- Vulkan compute voxelization (partial CPU offload) ----------------------

bool voxelizeVulkan(const std::vector<Superquadric>& prims, const Vec3& center, float scale,
                    int res, bool solid, std::vector<uint8_t>& outGrid, std::string* error,
                    int deviceIndex) {
  auto fail = [&](const std::string& msg) {
    if (error) *error = msg;
    std::cerr << "[vulkan-compute] " << msg << "\n";
    return false;
  };
  Api api;
#ifdef _WIN32
  api.lib = (void*)LoadLibraryA("vulkan-1.dll");
#else
  api.lib = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
  if (!api.lib) api.lib = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
#endif
  if (!api.lib || !api.loadAll()) return fail("could not load Vulkan loader");
  DeviceChoice choice;
  if (!chooseDevice(api, deviceIndex, choice)) { api.unload(); return fail("no matching device"); }
  if (!createDevice(api, choice)) { api.unload(); return fail("vkCreateDevice failed"); }
  VkQueue queue = VK_NULL_HANDLE;
  api.vkGetDeviceQueue(api.device, choice.queueFamily, 0, &queue);

  struct alignas(16) Prim {
    float scale[4];
    float exps[4];
    float trans[4];
    float rot[12];
  };
  std::vector<Prim> primData;
  for (const auto& s : prims) {
    Prim p{};
    p.scale[0] = s.scale.x; p.scale[1] = s.scale.y; p.scale[2] = s.scale.z;
    p.exps[0] = s.e1; p.exps[1] = s.e2;
    p.trans[0] = s.translation.x; p.trans[1] = s.translation.y; p.trans[2] = s.translation.z;
    // std430 vec4 rot[3]: each ROW occupies 4 floats (3 + pad). Packing the
    // 9 rotation floats contiguously shifts every row after the first.
    for (int r = 0; r < 3; ++r)
      for (int c = 0; c < 3; ++c) p.rot[r * 4 + c] = s.rotation[r * 3 + c];
    primData.push_back(p);
  }
  const VkDeviceSize paramsSize = primData.size() * sizeof(Prim);
  const VkDeviceSize gridElems = (VkDeviceSize)res * res * res;
  const VkDeviceSize gridBytes = gridElems * sizeof(uint32_t);
  if (std::getenv("SCPR_DEBUG")) {
    std::cout << "[dbg] prims=" << primData.size() << " sizeof(Prim)=" << sizeof(Prim)
              << " paramsSize=" << paramsSize << " res=" << res << " gridElems=" << gridElems
              << " center=" << center.x << ',' << center.y << ',' << center.z << " scale=" << scale
              << " solid=" << solid << "\n";
    for (size_t k = 0; k < primData.size() && k < 2; ++k) {
      std::cout << "[dbg] prim" << k << " scale=" << primData[k].scale[0] << ',' << primData[k].scale[1]
                << ',' << primData[k].scale[2] << " exps=" << primData[k].exps[0] << ','
                << primData[k].exps[1] << " trans=" << primData[k].trans[0] << ','
                << primData[k].trans[1] << ',' << primData[k].trans[2] << " rot0="
                << primData[k].rot[0] << ',' << primData[k].rot[1] << ',' << primData[k].rot[2] << "\n";
    }
  }

  GpuBuffer paramsBuf, insideBuf, outBuf, readBuf;
  if (!createBuffer(api, choice.phys, paramsSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, paramsBuf) ||
      !createBuffer(api, choice.phys, gridBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, insideBuf) ||
      !createBuffer(api, choice.phys, gridBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, outBuf) ||
      !createBuffer(api, choice.phys, gridBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, readBuf)) {
    api.unload(); return fail("buffers");
  }
  {
    void* mapped = nullptr;
    api.vkMapMemory(api.device, paramsBuf.memory, 0, paramsSize, 0, &mapped);
    std::memcpy(mapped, primData.data(), paramsSize);
    api.vkUnmapMemory(api.device, paramsBuf.memory);
  }

  auto makeDSL = [&](VkDescriptorSetLayout& dsl) {
    VkDescriptorSetLayoutBinding b[2]{};
    for (int i = 0; i < 2; ++i) {
      b[i].binding = i; b[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      b[i].descriptorCount = 1; b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    ci.bindingCount = 2; ci.pBindings = b;
    return api.vkCreateDescriptorSetLayout(api.device, &ci, nullptr, &dsl) == VK_SUCCESS;
  };
  VkDescriptorSetLayout dslInside = VK_NULL_HANDLE, dslSurface = VK_NULL_HANDLE;
  if (!makeDSL(dslInside) || !makeDSL(dslSurface)) { api.unload(); return fail("descriptor layouts"); }
  VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 32};
  auto makePipelineLayout = [&](VkDescriptorSetLayout dsl, VkPipelineLayout& out) {
    VkPipelineLayoutCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    ci.setLayoutCount = 1; ci.pSetLayouts = &dsl;
    ci.pushConstantRangeCount = 1; ci.pPushConstantRanges = &pcr;
    return api.vkCreatePipelineLayout(api.device, &ci, nullptr, &out) == VK_SUCCESS;
  };
  VkPipelineLayout plInside = VK_NULL_HANDLE, plSurface = VK_NULL_HANDLE;
  if (!makePipelineLayout(dslInside, plInside) || !makePipelineLayout(dslSurface, plSurface)) {
    api.unload(); return fail("pipeline layouts");
  }
  VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4};
  VkDescriptorPoolCreateInfo dpci{};
  dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
  dpci.maxSets = 2; dpci.poolSizeCount = 1; dpci.pPoolSizes = &dps;
  VkDescriptorPool pool = VK_NULL_HANDLE;
  api.vkCreateDescriptorPool(api.device, &dpci, nullptr, &pool);
  VkDescriptorSetLayout layouts[2] = {dslInside, dslSurface};
  VkDescriptorSetAllocateInfo dsai{};
  dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
  dsai.descriptorPool = pool; dsai.descriptorSetCount = 2; dsai.pSetLayouts = layouts;
  VkDescriptorSet sets[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
  api.vkAllocateDescriptorSets(api.device, &dsai, sets);
  auto writeDesc = [&](VkDescriptorSet set, int binding, VkBuffer buf) {
    VkDescriptorBufferInfo info{buf, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet w{};
    w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w.dstSet = set; w.dstBinding = binding; w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w.pBufferInfo = &info;
    api.vkUpdateDescriptorSets(api.device, 1, &w, 0, nullptr);
  };
  writeDesc(sets[0], 0, paramsBuf.buffer);
  writeDesc(sets[0], 1, insideBuf.buffer);
  writeDesc(sets[1], 0, insideBuf.buffer);
  writeDesc(sets[1], 1, outBuf.buffer);

  auto loadShader = [&](const char* path, VkShaderModule& out) {
    auto bytes = readSpv(path);
    if (bytes.empty()) return false;
    VkShaderModuleCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    ci.codeSize = bytes.size();
    ci.pCode = reinterpret_cast<const uint32_t*>(bytes.data());
    return api.vkCreateShaderModule(api.device, &ci, nullptr, &out) == VK_SUCCESS;
  };
  VkShaderModule modInside = VK_NULL_HANDLE, modSurface = VK_NULL_HANDLE;
  if (!loadShader("shaders/sq_inside.spv", modInside) || !loadShader("shaders/sq_surface.spv", modSurface)) {
    api.unload(); return fail("compute SPV not found (run build.sh first)");
  }
  auto makeComputePipeline = [&](VkShaderModule mod, VkPipelineLayout layout, VkPipeline& out) {
    VkPipelineShaderStageCreateInfo stage{};
    stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; stage.module = mod; stage.pName = "main";
    VkComputePipelineCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    ci.stage = stage; ci.layout = layout;
    return api.vkCreateComputePipelines(api.device, VK_NULL_HANDLE, 1, &ci, nullptr, &out) == VK_SUCCESS;
  };
  VkPipeline pipeInside = VK_NULL_HANDLE, pipeSurface = VK_NULL_HANDLE;
  if (!makeComputePipeline(modInside, plInside, pipeInside) ||
      !makeComputePipeline(modSurface, plSurface, pipeSurface)) {
    api.unload(); return fail("compute pipelines");
  }

  VkCommandPoolCreateInfo cpci{};
  cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
  cpci.queueFamilyIndex = choice.queueFamily;
  VkCommandPool cmdPool = VK_NULL_HANDLE;
  api.vkCreateCommandPool(api.device, &cpci, nullptr, &cmdPool);
  VkCommandBufferAllocateInfo cbai{};
  cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  cbai.commandPool = cmdPool; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
  VkCommandBuffer cmdBuf = VK_NULL_HANDLE;
  api.vkAllocateCommandBuffers(api.device, &cbai, &cmdBuf);
  VkCommandBufferBeginInfo begin{};
  begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  api.vkBeginCommandBuffer(cmdBuf, &begin);

  struct PC { float centerScale[4]; int config[4]; };
  PC pc{};
  pc.centerScale[0] = center.x; pc.centerScale[1] = center.y; pc.centerScale[2] = center.z;
  pc.centerScale[3] = scale;
  pc.config[0] = res; pc.config[1] = (int)prims.size(); pc.config[2] = solid ? 1 : 0;
  const uint32_t groups = (uint32_t)((gridElems + 63) / 64);

  api.vkCmdBindPipeline(cmdBuf, VK_PIPELINE_BIND_POINT_COMPUTE, pipeInside);
  api.vkCmdBindDescriptorSets(cmdBuf, VK_PIPELINE_BIND_POINT_COMPUTE, plInside, 0, 1, &sets[0], 0, nullptr);
  api.vkCmdPushConstants(cmdBuf, plInside, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PC), &pc);
  api.vkCmdDispatch(cmdBuf, groups, 1, 1);
  VkMemoryBarrier barrier{};
  barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
  api.vkCmdPipelineBarrier(cmdBuf, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           0, 1, &barrier, 0, nullptr, 0, nullptr);
  api.vkCmdBindPipeline(cmdBuf, VK_PIPELINE_BIND_POINT_COMPUTE, pipeSurface);
  api.vkCmdBindDescriptorSets(cmdBuf, VK_PIPELINE_BIND_POINT_COMPUTE, plSurface, 0, 1, &sets[1], 0, nullptr);
  api.vkCmdPushConstants(cmdBuf, plSurface, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PC), &pc);
  api.vkCmdDispatch(cmdBuf, groups, 1, 1);
  // Compute writes -> transfer read: required before the readback copy,
  // otherwise the copy can return stale/uninitialized device memory
  // (this caused device-dependent voxel counts in testing).
  VkMemoryBarrier copyBarrier{};
  copyBarrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  copyBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  copyBarrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
  api.vkCmdPipelineBarrier(cmdBuf, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                           0, 1, &copyBarrier, 0, nullptr, 0, nullptr);
  auto vkCmdCopyBuffer = api.loadProc<PFN_vkCmdCopyBuffer>("vkCmdCopyBuffer");
  VkBufferCopy region{0, 0, gridBytes};
  vkCmdCopyBuffer(cmdBuf, outBuf.buffer, readBuf.buffer, 1, &region);
  api.vkEndCommandBuffer(cmdBuf);

  VkFenceCreateInfo fci{};
  fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
  VkFence fence = VK_NULL_HANDLE;
  api.vkCreateFence(api.device, &fci, nullptr, &fence);
  VkSubmitInfo si{};
  si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO; si.commandBufferCount = 1; si.pCommandBuffers = &cmdBuf;
  api.vkQueueSubmit(queue, 1, &si, fence);
  api.vkWaitForFences(api.device, 1, &fence, VK_TRUE, UINT64_MAX);

  void* mapped = nullptr;
  api.vkMapMemory(api.device, readBuf.memory, 0, gridBytes, 0, &mapped);
  outGrid.assign((size_t)gridElems, 0);
  const uint32_t* words = static_cast<const uint32_t*>(mapped);
  if (std::getenv("SCPR_DEBUG")) {
    uint64_t nonzero = 0;
    for (size_t i = 0; i < (size_t)gridElems; ++i) nonzero += words[i] ? 1 : 0;
    std::cout << "[dbg] readback nonzero=" << nonzero << " first words:";
    for (int i = 0; i < 8; ++i) std::cout << ' ' << words[i];
    std::cout << "\n";
  }
  for (size_t i = 0; i < (size_t)gridElems; ++i) outGrid[i] = words[i] ? 1 : 0;
  api.vkUnmapMemory(api.device, readBuf.memory);

  api.vkDestroyFence(api.device, fence, nullptr);
  api.vkDestroyCommandPool(api.device, cmdPool, nullptr);
  api.vkDestroyPipeline(api.device, pipeInside, nullptr);
  api.vkDestroyPipeline(api.device, pipeSurface, nullptr);
  api.vkDestroyShaderModule(api.device, modInside, nullptr);
  api.vkDestroyShaderModule(api.device, modSurface, nullptr);
  api.vkDestroyDescriptorPool(api.device, pool, nullptr);
  api.vkDestroyPipelineLayout(api.device, plInside, nullptr);
  api.vkDestroyPipelineLayout(api.device, plSurface, nullptr);
  api.vkDestroyDescriptorSetLayout(api.device, dslInside, nullptr);
  api.vkDestroyDescriptorSetLayout(api.device, dslSurface, nullptr);
  for (auto* b : {&paramsBuf, &insideBuf, &outBuf, &readBuf}) {
    api.vkDestroyBuffer(api.device, b->buffer, nullptr);
    api.vkFreeMemory(api.device, b->memory, nullptr);
  }
  api.vkDestroyDevice(api.device, nullptr);
  api.unload();
  return true;
}

} // namespace scpr
