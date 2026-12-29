/*
  This file is part of Leela Chess Zero.
  Copyright (C) 2026 The LCZero Authors

  Leela Chess is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.

  Leela Chess is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with Leela Chess.  If not, see <http://www.gnu.org/licenses/>.
*/

#pragma once

#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES 1
#endif

#include <vulkan/vulkan.h>

#include <cstdint>
#include <string>
#include <vector>

namespace lczero {
namespace vulkan_backend {

// Every Vulkan entry point the compute backend uses. Loaded at runtime so lc0
// does not link against vulkan-1.lib / libvulkan.so. Global entry points live
// in VulkanLoader; instance and device entry points live in per-instance and
// per-device dispatch tables so multiple devices cannot overwrite each other.
#define LC0_VULKAN_GLOBAL_FUNCTIONS(X)      \
  X(vkCreateInstance)                       \
  X(vkEnumerateInstanceExtensionProperties) \
  X(vkEnumerateInstanceLayerProperties)

#define LC0_VULKAN_INSTANCE_FUNCTIONS(X)       \
  X(vkGetDeviceProcAddr)                       \
  X(vkDestroyInstance)                         \
  X(vkEnumeratePhysicalDevices)                \
  X(vkGetPhysicalDeviceProperties2)            \
  X(vkGetPhysicalDeviceFeatures2)              \
  X(vkGetPhysicalDeviceQueueFamilyProperties2) \
  X(vkGetPhysicalDeviceMemoryProperties2)      \
  X(vkEnumerateDeviceExtensionProperties)      \
  X(vkCreateDevice)                            \
  X(vkDestroyDevice)

#define LC0_VULKAN_DEBUG_UTILS_FUNCTIONS(X) \
  X(vkCreateDebugUtilsMessengerEXT)         \
  X(vkDestroyDebugUtilsMessengerEXT)

#define LC0_VULKAN_DEVICE_FUNCTIONS(X) \
  X(vkGetDeviceQueue)                  \
  X(vkDeviceWaitIdle)                  \
  X(vkQueueSubmit)                     \
  X(vkQueueWaitIdle)                   \
  X(vkCreateCommandPool)               \
  X(vkDestroyCommandPool)              \
  X(vkResetCommandPool)                \
  X(vkAllocateCommandBuffers)          \
  X(vkFreeCommandBuffers)              \
  X(vkBeginCommandBuffer)              \
  X(vkEndCommandBuffer)                \
  X(vkResetCommandBuffer)              \
  X(vkCmdBindPipeline)                 \
  X(vkCmdBindDescriptorSets)           \
  X(vkCmdPushConstants)                \
  X(vkCmdDispatch)                     \
  X(vkCmdCopyBuffer)                   \
  X(vkCmdFillBuffer)                   \
  X(vkCmdPipelineBarrier)              \
  X(vkAllocateMemory)                  \
  X(vkFreeMemory)                      \
  X(vkMapMemory)                       \
  X(vkUnmapMemory)                     \
  X(vkFlushMappedMemoryRanges)         \
  X(vkInvalidateMappedMemoryRanges)    \
  X(vkBindBufferMemory)                \
  X(vkCreateBuffer)                    \
  X(vkDestroyBuffer)                   \
  X(vkGetBufferMemoryRequirements)     \
  X(vkGetBufferMemoryRequirements2)    \
  X(vkCreateDescriptorSetLayout)       \
  X(vkDestroyDescriptorSetLayout)      \
  X(vkCreateDescriptorPool)            \
  X(vkDestroyDescriptorPool)           \
  X(vkResetDescriptorPool)             \
  X(vkAllocateDescriptorSets)          \
  X(vkFreeDescriptorSets)              \
  X(vkUpdateDescriptorSets)            \
  X(vkCreateShaderModule)              \
  X(vkDestroyShaderModule)             \
  X(vkCreatePipelineLayout)            \
  X(vkDestroyPipelineLayout)           \
  X(vkCreateComputePipelines)          \
  X(vkDestroyPipeline)                 \
  X(vkCreatePipelineCache)             \
  X(vkDestroyPipelineCache)            \
  X(vkMergePipelineCaches)             \
  X(vkGetPipelineCacheData)            \
  X(vkCreateFence)                     \
  X(vkDestroyFence)                    \
  X(vkWaitForFences)                   \
  X(vkResetFences)                     \
  X(vkGetFenceStatus)                  \
  X(vkCreateSemaphore)                 \
  X(vkDestroySemaphore)                \
  X(vkCreateQueryPool)                 \
  X(vkDestroyQueryPool)                \
  X(vkCmdResetQueryPool)               \
  X(vkCmdWriteTimestamp)               \
  X(vkGetQueryPoolResults)

// Optional Vulkan 1.2/1.3 (or KHR extension) device entry points; loaded when
// available and left null on Vulkan 1.1 devices without the extension.
#define LC0_VULKAN_OPTIONAL_DEVICE_FUNCTIONS(X)         \
  X(vkQueueSubmit2, vkQueueSubmit2KHR)                  \
  X(vkCmdPipelineBarrier2, vkCmdPipelineBarrier2KHR)    \
  X(vkCmdWriteTimestamp2, vkCmdWriteTimestamp2KHR)      \
  X(vkSignalSemaphore, vkSignalSemaphoreKHR)            \
  X(vkWaitSemaphores, vkWaitSemaphoresKHR)              \
  X(vkGetSemaphoreCounterValue, vkGetSemaphoreCounterValueKHR)

struct InstanceDispatch {
#define LC0_DECLARE_VULKAN_FN(name) PFN_##name name = nullptr;
  LC0_VULKAN_INSTANCE_FUNCTIONS(LC0_DECLARE_VULKAN_FN)
  LC0_VULKAN_DEBUG_UTILS_FUNCTIONS(LC0_DECLARE_VULKAN_FN)
#undef LC0_DECLARE_VULKAN_FN
};

struct DeviceDispatch {
  PFN_vkDestroyDevice vkDestroyDevice = nullptr;
#define LC0_DECLARE_VULKAN_FN(name) PFN_##name name = nullptr;
  LC0_VULKAN_DEVICE_FUNCTIONS(LC0_DECLARE_VULKAN_FN)
#undef LC0_DECLARE_VULKAN_FN
#define LC0_DECLARE_OPT_VULKAN_FN(name, khr_name) PFN_##name name = nullptr;
  LC0_VULKAN_OPTIONAL_DEVICE_FUNCTIONS(LC0_DECLARE_OPT_VULKAN_FN)
#undef LC0_DECLARE_OPT_VULKAN_FN
};

class VulkanLoader {
 public:
  // Process-wide loader; thread-safe initialization since C++11.
  static VulkanLoader& Get();

  // Test seam: try the given loader library names in order instead of the
  // platform default.
  explicit VulkanLoader(const std::vector<std::string>& library_names);
  ~VulkanLoader() noexcept;
  VulkanLoader(const VulkanLoader&) = delete;
  VulkanLoader& operator=(const VulkanLoader&) = delete;
  VulkanLoader(VulkanLoader&&) = delete;
  VulkanLoader& operator=(VulkanLoader&&) = delete;

  bool Loaded() const { return loaded_; }
  const std::string& Error() const { return error_; }

  // Loader API version, or 1.0 when vkEnumerateInstanceVersion is absent.
  uint32_t ApiVersion() const;

  // Resolve the instance-level table (including vkGetDeviceProcAddr), and
  // optionally the VK_EXT_debug_utils entry points. Throws on failure.
  void LoadInstance(VkInstance instance, InstanceDispatch* dispatch,
                    bool enable_debug_utils) const;

  // Resolve the device-level table for @p device. Throws on failure.
  void LoadDevice(const InstanceDispatch& instance_dispatch, VkDevice device,
                  DeviceDispatch* dispatch) const;

  PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr = nullptr;
  // Optional: absent on older loaders, in which case ApiVersion() returns 1.0.
  PFN_vkEnumerateInstanceVersion vkEnumerateInstanceVersion = nullptr;
#define LC0_DECLARE_VULKAN_FN(name) PFN_##name name = nullptr;
  LC0_VULKAN_GLOBAL_FUNCTIONS(LC0_DECLARE_VULKAN_FN)
#undef LC0_DECLARE_VULKAN_FN

 private:
  VulkanLoader();

  bool OpenLibrary(const std::string& name, std::string* error);
  void UnloadLibrary() noexcept;
  void* LoadSymbol(const char* name) const;
  void ClearFunctions() noexcept;

  void* library_ = nullptr;
  std::string error_;
  bool loaded_ = false;
};

}  // namespace vulkan_backend
}  // namespace lczero
