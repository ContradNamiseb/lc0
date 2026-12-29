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

// clang-format off
// Must come before <vulkan/vulkan.h> so VK_NO_PROTOTYPES takes effect.
#include "vulkan_loader.h"
#include <vulkan/vulkan.h>
// clang-format on

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "utils/exception.h"
#include "utils/logging.h"

namespace lczero {
namespace vulkan_backend {

// Exact storage types used to parameterize templated Vulkan layers, weight
// packers, and VulkanNetwork<DataType> (matching Lc0's CUDA/SYCL DataType).
using fp16 = uint16_t;

template <typename DataType>
inline constexpr bool kIsFp32 = std::is_same_v<DataType, float>;

template <typename DataType>
inline constexpr bool kIsFp16 = std::is_same_v<DataType, fp16>;

constexpr int kNumOutputPolicy = 1858;
// The spec guarantees 128 bytes; the reference Intel GPU reports 256.
constexpr uint32_t kMaxPushConstantBytes = 128;
// Bounded default waits; Windows TDR is about 2 seconds.
constexpr uint64_t kDefaultWaitTimeoutNs = 2'000'000'000ULL;
// Conservative default host-side bump-allocator cap (strictly below 1 GiB,
// 64-byte aligned). VulkanContext::MaxArenaRange() derives the actual per-GPU
// arena limit automatically from maxStorageBufferRange, maxMemoryAllocationSize,
// and maxBufferSize, up to kMaxArenaRange (strictly below 2 GiB so 32-bit
// signed/unsigned offset arithmetic can never overflow on any driver).
constexpr uint64_t kDefaultArenaRange = (1ull << 30) - 64;
constexpr uint64_t kMaxArenaRange = (2ull << 30) - 64;

inline uint64_t DivUp(uint64_t dividend, uint64_t divisor) {
  if (divisor == 0) throw Exception("Division by zero in DivUp.");
  return (dividend / divisor) + (dividend % divisor != 0 ? 1 : 0);
}

inline uint64_t CheckedAdd(uint64_t a, uint64_t b) {
  if (a > std::numeric_limits<uint64_t>::max() - b) {
    throw Exception("Integer overflow in Vulkan backend size calculation.");
  }
  return a + b;
}

inline uint64_t CheckedMul(uint64_t a, uint64_t b) {
  if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) {
    throw Exception("Integer overflow in Vulkan backend size calculation.");
  }
  return a * b;
}

inline std::string VkResultName(VkResult result) {
  switch (result) {
    case VK_SUCCESS:
      return "VK_SUCCESS";
    case VK_NOT_READY:
      return "VK_NOT_READY";
    case VK_TIMEOUT:
      return "VK_TIMEOUT";
    case VK_EVENT_SET:
      return "VK_EVENT_SET";
    case VK_EVENT_RESET:
      return "VK_EVENT_RESET";
    case VK_INCOMPLETE:
      return "VK_INCOMPLETE";
    case VK_ERROR_OUT_OF_HOST_MEMORY:
      return "VK_ERROR_OUT_OF_HOST_MEMORY";
    case VK_ERROR_OUT_OF_DEVICE_MEMORY:
      return "VK_ERROR_OUT_OF_DEVICE_MEMORY";
    case VK_ERROR_INITIALIZATION_FAILED:
      return "VK_ERROR_INITIALIZATION_FAILED";
    case VK_ERROR_DEVICE_LOST:
      return "VK_ERROR_DEVICE_LOST";
    case VK_ERROR_MEMORY_MAP_FAILED:
      return "VK_ERROR_MEMORY_MAP_FAILED";
    case VK_ERROR_LAYER_NOT_PRESENT:
      return "VK_ERROR_LAYER_NOT_PRESENT";
    case VK_ERROR_EXTENSION_NOT_PRESENT:
      return "VK_ERROR_EXTENSION_NOT_PRESENT";
    case VK_ERROR_FEATURE_NOT_PRESENT:
      return "VK_ERROR_FEATURE_NOT_PRESENT";
    case VK_ERROR_INCOMPATIBLE_DRIVER:
      return "VK_ERROR_INCOMPATIBLE_DRIVER";
    case VK_ERROR_TOO_MANY_OBJECTS:
      return "VK_ERROR_TOO_MANY_OBJECTS";
    case VK_ERROR_FORMAT_NOT_SUPPORTED:
      return "VK_ERROR_FORMAT_NOT_SUPPORTED";
    case VK_ERROR_FRAGMENTED_POOL:
      return "VK_ERROR_FRAGMENTED_POOL";
    case VK_ERROR_OUT_OF_POOL_MEMORY:
      return "VK_ERROR_OUT_OF_POOL_MEMORY";
    case VK_PIPELINE_COMPILE_REQUIRED:
      return "VK_PIPELINE_COMPILE_REQUIRED";
    case VK_ERROR_UNKNOWN:
      return "VK_ERROR_UNKNOWN";
    default:
      return "VkResult(" +
             std::to_string(static_cast<int64_t>(static_cast<int>(result))) +
             ")";
  }
}

// Mirrors lc0's CudaError/DxError: log with CERR, then throw Exception with
// the failed expression and source location.
inline void CheckVk(VkResult result, const char* expression, const char* file,
                    int line) {
  if (result == VK_SUCCESS) return;
  std::string message = "Vulkan error: " + VkResultName(result) + " (" +
                        expression + ") (" + file + ":" + std::to_string(line) +
                        ")";
  CERR << message;
  throw Exception(message);
}

#define VK_CHECK(expression)                                             \
  ::lczero::vulkan_backend::CheckVk((expression), #expression, __FILE__, \
                                    __LINE__)

// RAII wrapper for a Vulkan child handle. The parent object is captured
// because every destroy/free call takes the parent handle; freeing a child
// after its parent would be a use-after-free.
template <typename Handle, typename Parent, typename Deleter>
class UniqueHandle {
 public:
  UniqueHandle() = default;
  UniqueHandle(Handle handle, Parent parent)
      : handle_(handle), parent_(parent) {}
  ~UniqueHandle() { Reset(); }
  UniqueHandle(const UniqueHandle&) = delete;
  UniqueHandle& operator=(const UniqueHandle&) = delete;
  UniqueHandle(UniqueHandle&& other) noexcept
      : handle_(other.handle_), parent_(other.parent_) {
    other.handle_ = VK_NULL_HANDLE;
    other.parent_ = Parent{};
  }
  UniqueHandle& operator=(UniqueHandle&& other) noexcept {
    if (this != &other) {
      Reset();
      handle_ = other.handle_;
      parent_ = other.parent_;
      other.handle_ = VK_NULL_HANDLE;
      other.parent_ = Parent{};
    }
    return *this;
  }
  void Reset() noexcept {
    if (handle_ != VK_NULL_HANDLE) {
      Deleter::Destroy(parent_, handle_);
      handle_ = VK_NULL_HANDLE;
    }
    parent_ = Parent{};
  }
  Handle Get() const noexcept { return handle_; }
  Parent GetParent() const noexcept { return parent_; }

 private:
  Handle handle_ = VK_NULL_HANDLE;
  Parent parent_ = Parent{};
};

class Device;

struct DeviceOwner {
  VkDevice device = VK_NULL_HANDLE;
  const DeviceDispatch* dispatch = nullptr;
};

inline DeviceOwner MakeDeviceOwner(const Device& device);

struct InstanceDeleter {
  static void Destroy(InstanceDispatch* dispatch, VkInstance handle) noexcept {
    if (dispatch != nullptr && dispatch->vkDestroyInstance != nullptr) {
      dispatch->vkDestroyInstance(handle, nullptr);
    }
  }
};

struct DeviceDeleter {
  static void Destroy(DeviceDispatch* dispatch, VkDevice handle) noexcept {
    if (dispatch != nullptr && dispatch->vkDestroyDevice != nullptr) {
      dispatch->vkDestroyDevice(handle, nullptr);
    }
  }
};

struct DebugMessengerParent {
  VkInstance instance = VK_NULL_HANDLE;
  const InstanceDispatch* dispatch = nullptr;
};

struct DebugMessengerDeleter {
  static void Destroy(const DebugMessengerParent& parent,
                      VkDebugUtilsMessengerEXT handle) noexcept {
    if (parent.dispatch != nullptr &&
        parent.dispatch->vkDestroyDebugUtilsMessengerEXT != nullptr) {
      parent.dispatch->vkDestroyDebugUtilsMessengerEXT(parent.instance, handle,
                                                       nullptr);
    }
  }
};

struct CommandPoolDeleter {
  static void Destroy(const DeviceOwner& owner, VkCommandPool handle) noexcept {
    if (owner.dispatch != nullptr &&
        owner.dispatch->vkDestroyCommandPool != nullptr) {
      owner.dispatch->vkDestroyCommandPool(owner.device, handle, nullptr);
    }
  }
};
struct BufferDeleter {
  static void Destroy(const DeviceOwner& owner, VkBuffer handle) noexcept {
    if (owner.dispatch != nullptr &&
        owner.dispatch->vkDestroyBuffer != nullptr) {
      owner.dispatch->vkDestroyBuffer(owner.device, handle, nullptr);
    }
  }
};
struct DeviceMemoryDeleter {
  static void Destroy(const DeviceOwner& owner,
                      VkDeviceMemory handle) noexcept {
    if (owner.dispatch != nullptr && owner.dispatch->vkFreeMemory != nullptr) {
      owner.dispatch->vkFreeMemory(owner.device, handle, nullptr);
    }
  }
};
struct ShaderModuleDeleter {
  static void Destroy(const DeviceOwner& owner,
                      VkShaderModule handle) noexcept {
    if (owner.dispatch != nullptr &&
        owner.dispatch->vkDestroyShaderModule != nullptr) {
      owner.dispatch->vkDestroyShaderModule(owner.device, handle, nullptr);
    }
  }
};
struct DescriptorSetLayoutDeleter {
  static void Destroy(const DeviceOwner& owner,
                      VkDescriptorSetLayout handle) noexcept {
    if (owner.dispatch != nullptr &&
        owner.dispatch->vkDestroyDescriptorSetLayout != nullptr) {
      owner.dispatch->vkDestroyDescriptorSetLayout(owner.device, handle,
                                                   nullptr);
    }
  }
};
struct PipelineLayoutDeleter {
  static void Destroy(const DeviceOwner& owner,
                      VkPipelineLayout handle) noexcept {
    if (owner.dispatch != nullptr &&
        owner.dispatch->vkDestroyPipelineLayout != nullptr) {
      owner.dispatch->vkDestroyPipelineLayout(owner.device, handle, nullptr);
    }
  }
};
struct PipelineDeleter {
  static void Destroy(const DeviceOwner& owner, VkPipeline handle) noexcept {
    if (owner.dispatch != nullptr &&
        owner.dispatch->vkDestroyPipeline != nullptr) {
      owner.dispatch->vkDestroyPipeline(owner.device, handle, nullptr);
    }
  }
};
struct PipelineCacheDeleter {
  static void Destroy(const DeviceOwner& owner,
                      VkPipelineCache handle) noexcept {
    if (owner.dispatch != nullptr &&
        owner.dispatch->vkDestroyPipelineCache != nullptr) {
      owner.dispatch->vkDestroyPipelineCache(owner.device, handle, nullptr);
    }
  }
};
struct DescriptorPoolDeleter {
  static void Destroy(const DeviceOwner& owner,
                      VkDescriptorPool handle) noexcept {
    if (owner.dispatch != nullptr &&
        owner.dispatch->vkDestroyDescriptorPool != nullptr) {
      owner.dispatch->vkDestroyDescriptorPool(owner.device, handle, nullptr);
    }
  }
};
struct FenceDeleter {
  static void Destroy(const DeviceOwner& owner, VkFence handle) noexcept {
    if (owner.dispatch != nullptr &&
        owner.dispatch->vkDestroyFence != nullptr) {
      owner.dispatch->vkDestroyFence(owner.device, handle, nullptr);
    }
  }
};
struct SemaphoreDeleter {
  static void Destroy(const DeviceOwner& owner, VkSemaphore handle) noexcept {
    if (owner.dispatch != nullptr &&
        owner.dispatch->vkDestroySemaphore != nullptr) {
      owner.dispatch->vkDestroySemaphore(owner.device, handle, nullptr);
    }
  }
};
struct QueryPoolDeleter {
  static void Destroy(const DeviceOwner& owner, VkQueryPool handle) noexcept {
    if (owner.dispatch != nullptr &&
        owner.dispatch->vkDestroyQueryPool != nullptr) {
      owner.dispatch->vkDestroyQueryPool(owner.device, handle, nullptr);
    }
  }
};

inline std::atomic<int>& ValidationErrorCount() {
  static std::atomic<int> count{0};
  return count;
}

// Owns the optional VK_EXT_debug_utils messenger (enabled by the process-wide
// "validation" backend option, read once when the context is created).
class DebugMessenger {
 public:
  DebugMessenger(VkInstance instance, const InstanceDispatch* dispatch);
  static VKAPI_ATTR VkBool32 VKAPI_CALL
  Callback(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
           VkDebugUtilsMessageTypeFlagsEXT type,
           const VkDebugUtilsMessengerCallbackDataEXT* data, void* user_data);

 private:
  UniqueHandle<VkDebugUtilsMessengerEXT, DebugMessengerParent,
               DebugMessengerDeleter>
      messenger_;
};

inline VkBool32 VKAPI_CALL DebugMessenger::Callback(
    VkDebugUtilsMessageSeverityFlagBitsEXT severity,
    VkDebugUtilsMessageTypeFlagsEXT,
    const VkDebugUtilsMessengerCallbackDataEXT* data, void*) {
  if ((severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) != 0) {
    ValidationErrorCount().fetch_add(1);
  }
  CERR << "Vulkan validation: "
       << (data != nullptr && data->pMessage != nullptr ? data->pMessage
                                                        : "(no message)");
  return VK_FALSE;
}

inline DebugMessenger::DebugMessenger(VkInstance instance,
                                      const InstanceDispatch* dispatch) {
  if (dispatch == nullptr ||
      dispatch->vkCreateDebugUtilsMessengerEXT == nullptr) {
    throw Exception("VK_EXT_debug_utils entry points are not loaded.");
  }
  VkDebugUtilsMessengerCreateInfoEXT info{};
  info.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
  info.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
                         VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
  info.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                     VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                     VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
  info.pfnUserCallback = &DebugMessenger::Callback;
  VkDebugUtilsMessengerEXT handle = VK_NULL_HANDLE;
  VK_CHECK(dispatch->vkCreateDebugUtilsMessengerEXT(instance, &info, nullptr,
                                                    &handle));
  messenger_ = UniqueHandle<VkDebugUtilsMessengerEXT, DebugMessengerParent,
                            DebugMessengerDeleter>(
      handle, DebugMessengerParent{instance, dispatch});
}

// Enumerates a Vulkan array, retrying on VK_INCOMPLETE (the count can grow
// between the count query and the data query).
template <typename T, typename Fn>
std::vector<T> EnumerateVulkanArray(Fn&& fn) {
  uint32_t count = 0;
  for (int attempt = 0; attempt < 100; ++attempt) {
    VkResult result = fn(&count, nullptr);
    if (result == VK_INCOMPLETE) continue;
    VK_CHECK(result);
    std::vector<T> values(count);
    if (count == 0) return values;
    result = fn(&count, values.data());
    if (result == VK_INCOMPLETE) continue;
    VK_CHECK(result);
    values.resize(count);
    return values;
  }
  throw Exception("Vulkan enumeration repeatedly returned VK_INCOMPLETE.");
}

class Instance {
 public:
  explicit Instance(bool enable_validation, const char* app_name = "lc0");
  Instance(const Instance&) = delete;
  Instance& operator=(const Instance&) = delete;
  Instance(Instance&&) = delete;
  Instance& operator=(Instance&&) = delete;
  VkInstance Get() const { return instance_.Get(); }
  const InstanceDispatch& Dispatch() const { return dispatch_; }
  bool ValidationEnabled() const { return validation_enabled_; }

 private:
  InstanceDispatch dispatch_;
  UniqueHandle<VkInstance, InstanceDispatch*, InstanceDeleter> instance_;
  std::unique_ptr<DebugMessenger> debug_messenger_;
  bool validation_enabled_ = false;
};

inline Instance::Instance(bool enable_validation, const char* app_name) {
  VulkanLoader& loader = VulkanLoader::Get();
  if (!loader.Loaded()) throw Exception(loader.Error());
  const uint32_t loader_version = loader.ApiVersion();
  if (VK_API_VERSION_MAJOR(loader_version) < 1 ||
      (VK_API_VERSION_MAJOR(loader_version) == 1 &&
       VK_API_VERSION_MINOR(loader_version) < 1)) {
    throw Exception(
        "Vulkan loader does not support Vulkan 1.1+ (loader version " +
        std::to_string(VK_API_VERSION_MAJOR(loader_version)) + "." +
        std::to_string(VK_API_VERSION_MINOR(loader_version)) + ").");
  }
  auto has_layer = [&loader](const char* name) {
    const std::vector<VkLayerProperties> layers =
        EnumerateVulkanArray<VkLayerProperties>(
            [&loader](uint32_t* count, VkLayerProperties* data) {
              return loader.vkEnumerateInstanceLayerProperties(count, data);
            });
    return std::any_of(layers.begin(), layers.end(), [&](const auto& layer) {
      return std::strcmp(layer.layerName, name) == 0;
    });
  };
  auto has_extension = [&loader](const char* layer_name, const char* name) {
    const std::vector<VkExtensionProperties> extensions =
        EnumerateVulkanArray<VkExtensionProperties>(
            [&loader, layer_name](uint32_t* count,
                                  VkExtensionProperties* data) {
              return loader.vkEnumerateInstanceExtensionProperties(layer_name,
                                                                   count, data);
            });
    return std::any_of(extensions.begin(), extensions.end(),
                       [&](const auto& extension) {
                         return std::strcmp(extension.extensionName, name) == 0;
                       });
  };
  std::vector<const char*> layers;
  std::vector<const char*> extensions;
  if (enable_validation) {
    if (!has_layer("VK_LAYER_KHRONOS_validation")) {
      throw Exception(
          "Validation layer VK_LAYER_KHRONOS_validation is not available.");
    }
    if (!has_extension(nullptr, VK_EXT_DEBUG_UTILS_EXTENSION_NAME) &&
        !has_extension("VK_LAYER_KHRONOS_validation",
                       VK_EXT_DEBUG_UTILS_EXTENSION_NAME)) {
      throw Exception(
          "Instance extension VK_EXT_debug_utils is not available.");
    }
    layers.push_back("VK_LAYER_KHRONOS_validation");
    extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
  }
  VkApplicationInfo app_info{};
  app_info.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
  app_info.pApplicationName = app_name;
  app_info.applicationVersion = VK_MAKE_API_VERSION(0, 0, 1, 0);
  app_info.pEngineName = "lc0";
  app_info.engineVersion = VK_MAKE_API_VERSION(0, 0, 1, 0);
  app_info.apiVersion =
      std::min<uint32_t>(loader_version, VK_API_VERSION_1_3);
  VkInstanceCreateInfo create_info{};
  create_info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
  create_info.pApplicationInfo = &app_info;
  create_info.enabledLayerCount = static_cast<uint32_t>(layers.size());
  create_info.ppEnabledLayerNames = layers.empty() ? nullptr : layers.data();
  create_info.enabledExtensionCount = static_cast<uint32_t>(extensions.size());
  create_info.ppEnabledExtensionNames =
      extensions.empty() ? nullptr : extensions.data();
  VkInstance handle = VK_NULL_HANDLE;
  VK_CHECK(loader.vkCreateInstance(&create_info, nullptr, &handle));
  try {
    loader.LoadInstance(handle, &dispatch_, enable_validation);
  } catch (...) {
    auto destroy = reinterpret_cast<PFN_vkDestroyInstance>(
        loader.vkGetInstanceProcAddr(handle, "vkDestroyInstance"));
    if (destroy != nullptr) destroy(handle, nullptr);
    throw;
  }
  instance_ = UniqueHandle<VkInstance, InstanceDispatch*, InstanceDeleter>(
      handle, &dispatch_);
  if (enable_validation) {
    debug_messenger_ = std::make_unique<DebugMessenger>(handle, &dispatch_);
  }
  validation_enabled_ = enable_validation;
}

struct PhysicalDeviceInfo {
  VkPhysicalDevice physical_device = VK_NULL_HANDLE;
  VkPhysicalDeviceProperties properties{};
  uint32_t queue_family = std::numeric_limits<uint32_t>::max();
};

inline int DeviceTypeRank(VkPhysicalDeviceType type) {
  switch (type) {
    case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:
      return 0;
    case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU:
      return 1;
    case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:
      return 2;
    case VK_PHYSICAL_DEVICE_TYPE_CPU:
      return 3;
    default:
      return 4;
  }
}

// Vulkan 1.1+ compute-capable devices: discrete first, then integrated,
// virtual, CPU, other; ties keep enumeration order.
inline std::vector<PhysicalDeviceInfo> EnumerateComputeDevices(
    const Instance& instance) {
  if (instance.Get() == VK_NULL_HANDLE) {
    throw Exception("Vulkan instance is not valid.");
  }
  const InstanceDispatch& dispatch = instance.Dispatch();
  const std::vector<VkPhysicalDevice> devices =
      EnumerateVulkanArray<VkPhysicalDevice>(
          [&dispatch, instance_handle = instance.Get()](
              uint32_t* count, VkPhysicalDevice* data) {
            return dispatch.vkEnumeratePhysicalDevices(instance_handle, count,
                                                       data);
          });
  std::vector<PhysicalDeviceInfo> result;
  for (VkPhysicalDevice device : devices) {
    VkPhysicalDeviceProperties2 props2{};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    dispatch.vkGetPhysicalDeviceProperties2(device, &props2);
    const uint32_t api = props2.properties.apiVersion;
    if (VK_API_VERSION_MAJOR(api) < 1 ||
        (VK_API_VERSION_MAJOR(api) == 1 && VK_API_VERSION_MINOR(api) < 1)) {
      continue;
    }
    uint32_t family_count = 0;
    dispatch.vkGetPhysicalDeviceQueueFamilyProperties2(device, &family_count,
                                                       nullptr);
    std::vector<VkQueueFamilyProperties2> families(family_count);
    for (auto& family : families) {
      family.sType = VK_STRUCTURE_TYPE_QUEUE_FAMILY_PROPERTIES_2;
    }
    if (family_count != 0) {
      dispatch.vkGetPhysicalDeviceQueueFamilyProperties2(device, &family_count,
                                                         families.data());
    }
    constexpr uint32_t invalid_family = std::numeric_limits<uint32_t>::max();
    uint32_t queue_family = invalid_family;
    for (uint32_t i = 0; i < family_count; ++i) {
      if ((families[i].queueFamilyProperties.queueFlags &
           VK_QUEUE_COMPUTE_BIT) != 0) {
        queue_family = i;
        break;
      }
    }
    if (queue_family == invalid_family) continue;
    PhysicalDeviceInfo info;
    info.physical_device = device;
    info.properties = props2.properties;
    info.queue_family = queue_family;
    result.push_back(info);
  }
  std::stable_sort(
      result.begin(), result.end(),
      [](const PhysicalDeviceInfo& a, const PhysicalDeviceInfo& b) {
        return DeviceTypeRank(a.properties.deviceType) <
               DeviceTypeRank(b.properties.deviceType);
      });
  return result;
}

inline PhysicalDeviceInfo PickPhysicalDevice(const Instance& instance,
                                             int gpu_id) {
  if (gpu_id < 0) throw Exception("Invalid GPU Id: " + std::to_string(gpu_id));
  std::vector<PhysicalDeviceInfo> devices = EnumerateComputeDevices(instance);
  if (devices.empty()) throw Exception("No Vulkan 1.1+ capable device found.");
  if (gpu_id >= static_cast<int>(devices.size())) {
    throw Exception("Invalid GPU Id: " + std::to_string(gpu_id));
  }
  return devices[gpu_id];
}

// Owns VkDevice and the single compute queue selected at creation. Requests
// only the features the active shaders need: core robustBufferAccess,
// timeline semaphores, synchronization2, optional subgroup size control,
// optional shaderFloat16, and optional robustness2/maintenance5 extensions
// when advertised.
class Device {
 public:
  struct Options {
    bool require_float16 = false;
    uint32_t required_subgroup_size = 0;  // 0 = device default.
    bool enable_robustness2 = true;
  };
  Device(const Instance& instance, VkPhysicalDevice physical_device,
         uint32_t queue_family, const Options& options);
  ~Device() = default;
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  Device(Device&&) = delete;
  Device& operator=(Device&&) = delete;
  VkPhysicalDevice PhysicalDeviceHandle() const { return physical_device_; }
  VkDevice Get() const { return device_.Get(); }
  const DeviceDispatch& Dispatch() const { return dispatch_; }
  VkQueue Queue() const { return queue_; }
  uint32_t QueueFamily() const { return queue_family_; }
  const VkPhysicalDeviceProperties& Properties() const { return properties_; }
  const VkPhysicalDeviceMemoryProperties& MemoryProperties() const {
    return memory_properties_;
  }
  bool HasRobustness2() const { return has_robustness2_; }
  bool HasMaintenance4() const { return has_maintenance4_; }
  bool HasMaintenance5() const { return has_maintenance5_; }
  bool HasSynchronization2() const { return has_synchronization2_; }
  bool HasTimelineSemaphore() const { return has_timeline_semaphore_; }
  bool HasShaderFloat16() const { return has_shader_float16_; }
  bool HasStorageBuffer16BitAccess() const { return has_storage_buffer_16bit_; }
  bool HasNativeFp16() const {
    return has_shader_float16_ && has_storage_buffer_16bit_;
  }
  bool HasIntegerDotProduct() const { return has_integer_dot_product_; }
  uint32_t TimestampValidBits() const { return timestamp_valid_bits_; }
  float TimestampPeriod() const { return properties_.limits.timestampPeriod; }
  VkDeviceSize NonCoherentAtomSize() const {
    return properties_.limits.nonCoherentAtomSize;
  }
  bool HasSubgroupSizeControl() const { return has_subgroup_size_control_; }
  bool HasComputeFullSubgroups() const { return has_compute_full_subgroups_; }
  uint32_t MinSubgroupSize() const { return min_subgroup_size_; }
  uint32_t MaxSubgroupSize() const { return max_subgroup_size_; }
  VkShaderStageFlags RequiredSubgroupSizeStages() const {
    return required_subgroup_size_stages_;
  }
  uint32_t MaxComputeWorkgroupSubgroups() const {
    return max_compute_workgroup_subgroups_;
  }
  void WaitIdle() const { VK_CHECK(dispatch_.vkDeviceWaitIdle(device_.Get())); }
  uint32_t FindMemoryType(uint32_t type_bits, VkMemoryPropertyFlags required,
                          VkMemoryPropertyFlags preferred = 0) const;

 private:
  DeviceDispatch dispatch_;
  UniqueHandle<VkDevice, DeviceDispatch*, DeviceDeleter> device_;
  VkPhysicalDevice physical_device_ = VK_NULL_HANDLE;
  VkQueue queue_ = VK_NULL_HANDLE;
  uint32_t queue_family_ = 0;
  VkPhysicalDeviceProperties properties_{};
  VkPhysicalDeviceMemoryProperties memory_properties_{};
  bool has_robustness2_ = false;
  bool has_maintenance4_ = false;
  bool has_maintenance5_ = false;
  bool has_synchronization2_ = false;
  bool has_timeline_semaphore_ = false;
  bool has_shader_float16_ = false;
  bool has_storage_buffer_16bit_ = false;
  bool has_integer_dot_product_ = false;
  bool has_subgroup_size_control_ = false;
  bool has_compute_full_subgroups_ = false;
  uint32_t timestamp_valid_bits_ = 0;
  uint32_t min_subgroup_size_ = 0;
  uint32_t max_subgroup_size_ = 0;
  uint32_t max_compute_workgroup_subgroups_ = 0;
  VkShaderStageFlags required_subgroup_size_stages_ = 0;
};

inline DeviceOwner MakeDeviceOwner(const Device& device) {
  return DeviceOwner{device.Get(), &device.Dispatch()};
}

inline Device::Device(const Instance& instance,
                      VkPhysicalDevice physical_device, uint32_t queue_family,
                      const Options& options) {
  const InstanceDispatch& instance_dispatch = instance.Dispatch();
  if (instance.Get() == VK_NULL_HANDLE || physical_device == VK_NULL_HANDLE) {
    throw Exception("Cannot create Vulkan device from invalid handles.");
  }
  if (options.required_subgroup_size != 0 &&
      (options.required_subgroup_size & (options.required_subgroup_size - 1)) !=
          0) {
    throw Exception("Required subgroup size must be a power of two.");
  }
  VkPhysicalDeviceProperties2 base_props{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
  instance_dispatch.vkGetPhysicalDeviceProperties2(physical_device,
                                                   &base_props);
  const uint32_t api = base_props.properties.apiVersion;
  if (VK_API_VERSION_MAJOR(api) < 1 ||
      (VK_API_VERSION_MAJOR(api) == 1 && VK_API_VERSION_MINOR(api) < 1)) {
    throw Exception("Vulkan device does not support Vulkan 1.1+ (reports " +
                    std::to_string(VK_API_VERSION_MAJOR(api)) + "." +
                    std::to_string(VK_API_VERSION_MINOR(api)) + ").");
  }
  const bool is_vk12 = api >= VK_API_VERSION_1_2;
  const bool is_vk13 = api >= VK_API_VERSION_1_3;
  uint32_t family_count = 0;
  instance_dispatch.vkGetPhysicalDeviceQueueFamilyProperties2(
      physical_device, &family_count, nullptr);
  if (queue_family >= family_count) {
    throw Exception("Invalid Vulkan queue family index: " +
                    std::to_string(queue_family) + ".");
  }
  std::vector<VkQueueFamilyProperties2> families(family_count);
  for (auto& family : families) {
    family.sType = VK_STRUCTURE_TYPE_QUEUE_FAMILY_PROPERTIES_2;
  }
  instance_dispatch.vkGetPhysicalDeviceQueueFamilyProperties2(
      physical_device, &family_count, families.data());
  if (queue_family >= family_count ||
      (families[queue_family].queueFamilyProperties.queueFlags &
       VK_QUEUE_COMPUTE_BIT) == 0) {
    throw Exception("Vulkan queue family does not support compute.");
  }
  const uint32_t timestamp_valid_bits =
      families[queue_family].queueFamilyProperties.timestampValidBits;
  const std::vector<VkExtensionProperties> extensions =
      EnumerateVulkanArray<VkExtensionProperties>(
          [&instance_dispatch, physical_device](uint32_t* count,
                                                VkExtensionProperties* data) {
            return instance_dispatch.vkEnumerateDeviceExtensionProperties(
                physical_device, nullptr, count, data);
          });
  auto has_extension = [&](const char* name) {
    return std::any_of(extensions.begin(), extensions.end(),
                       [&](const auto& extension) {
                         return std::strcmp(extension.extensionName, name) == 0;
                       });
  };
  const bool ext_robustness2 =
      has_extension(VK_EXT_ROBUSTNESS_2_EXTENSION_NAME);
  const bool ext_maintenance4 =
      !is_vk13 && has_extension(VK_KHR_MAINTENANCE_4_EXTENSION_NAME);
  const bool ext_maintenance5 =
      has_extension(VK_KHR_MAINTENANCE_5_EXTENSION_NAME);
  const bool ext_float16_int8 =
      !is_vk12 && has_extension(VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME);
  const bool ext_timeline_semaphore =
      !is_vk12 && has_extension(VK_KHR_TIMELINE_SEMAPHORE_EXTENSION_NAME);
  const bool ext_synchronization2 =
      !is_vk13 && has_extension(VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME);
  const bool ext_subgroup_size_control =
      !is_vk13 && has_extension(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME);

  VkPhysicalDeviceFeatures2 supported{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
  VkPhysicalDevice16BitStorageFeatures f_16bit{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES};
  VkPhysicalDeviceShaderFloat16Int8FeaturesKHR f_float16_int8{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES_KHR};
  VkPhysicalDeviceTimelineSemaphoreFeaturesKHR f_timeline{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES_KHR};
  VkPhysicalDeviceSynchronization2FeaturesKHR f_sync2{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES_KHR};
  VkPhysicalDeviceSubgroupSizeControlFeaturesEXT f_sg_ctrl{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES_EXT};
  VkPhysicalDeviceVulkan11Features f11{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
  VkPhysicalDeviceVulkan12Features f12{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
  VkPhysicalDeviceVulkan13Features f13{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
  VkPhysicalDeviceRobustness2FeaturesEXT f_robust{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT};
  VkPhysicalDeviceMaintenance5FeaturesKHR f_maint5{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR};
  void** feat_next = &supported.pNext;
  if (is_vk13) {
    *feat_next = &f11;
    feat_next = &f11.pNext;
    *feat_next = &f12;
    feat_next = &f12.pNext;
    *feat_next = &f13;
    feat_next = &f13.pNext;
  } else if (is_vk12) {
    *feat_next = &f11;
    feat_next = &f11.pNext;
    *feat_next = &f12;
    feat_next = &f12.pNext;
    if (ext_synchronization2) {
      *feat_next = &f_sync2;
      feat_next = &f_sync2.pNext;
    }
    if (ext_subgroup_size_control) {
      *feat_next = &f_sg_ctrl;
      feat_next = &f_sg_ctrl.pNext;
    }
  } else {
    *feat_next = &f_16bit;
    feat_next = &f_16bit.pNext;
    if (ext_float16_int8) {
      *feat_next = &f_float16_int8;
      feat_next = &f_float16_int8.pNext;
    }
    if (ext_timeline_semaphore) {
      *feat_next = &f_timeline;
      feat_next = &f_timeline.pNext;
    }
    if (ext_synchronization2) {
      *feat_next = &f_sync2;
      feat_next = &f_sync2.pNext;
    }
    if (ext_subgroup_size_control) {
      *feat_next = &f_sg_ctrl;
      feat_next = &f_sg_ctrl.pNext;
    }
  }
  if (ext_robustness2) {
    *feat_next = &f_robust;
    feat_next = &f_robust.pNext;
  }
  if (ext_maintenance5) {
    *feat_next = &f_maint5;
    feat_next = &f_maint5.pNext;
  }
  instance_dispatch.vkGetPhysicalDeviceFeatures2(physical_device, &supported);

  VkPhysicalDeviceSubgroupSizeControlProperties subgroup_props{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES};
  VkPhysicalDeviceProperties2 props2{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
  if (is_vk13 || ext_subgroup_size_control) {
    props2.pNext = &subgroup_props;
  }
  instance_dispatch.vkGetPhysicalDeviceProperties2(physical_device, &props2);

  struct Requirement {
    bool present;
    const char* name;
  };
  const bool has_subgroup_size_control =
      is_vk13 ? (f13.subgroupSizeControl != 0)
              : (ext_subgroup_size_control && f_sg_ctrl.subgroupSizeControl != 0);
  const bool has_compute_full_subgroups =
      has_subgroup_size_control &&
      (is_vk13 ? (f13.computeFullSubgroups != 0)
               : (f_sg_ctrl.computeFullSubgroups != 0));
  const bool has_shader_float16 =
      is_vk12 ? (f12.shaderFloat16 != 0)
              : (ext_float16_int8 && f_float16_int8.shaderFloat16 != 0);
  const bool has_storage_buffer_16bit =
      is_vk12 ? (f11.storageBuffer16BitAccess != 0)
              : (f_16bit.storageBuffer16BitAccess != 0);
  const bool has_uniform_storage_16bit =
      is_vk12 ? (f11.uniformAndStorageBuffer16BitAccess != 0)
              : (f_16bit.uniformAndStorageBuffer16BitAccess != 0);
  const bool has_timeline_semaphore =
      is_vk12 ? (f12.timelineSemaphore != 0)
              : (ext_timeline_semaphore && f_timeline.timelineSemaphore != 0);
  const bool has_synchronization2 =
      is_vk13 ? (f13.synchronization2 != 0)
              : (ext_synchronization2 && f_sync2.synchronization2 != 0);
  const bool has_integer_dot_product =
      is_vk13 && f13.shaderIntegerDotProduct != 0;
  const std::array<Requirement, 3> requirements = {{
      {supported.features.robustBufferAccess != 0, "robustBufferAccess"},
      {options.required_subgroup_size == 0 || has_subgroup_size_control,
       "subgroupSizeControl"},
      {!options.require_float16 || has_shader_float16, "shaderFloat16"},
  }};
  for (const Requirement& requirement : requirements) {
    if (!requirement.present) {
      throw Exception(
          std::string("Device does not support required Vulkan feature: ") +
          requirement.name);
    }
  }
  if (options.required_subgroup_size != 0) {
    if (options.required_subgroup_size < subgroup_props.minSubgroupSize ||
        options.required_subgroup_size > subgroup_props.maxSubgroupSize ||
        (subgroup_props.requiredSubgroupSizeStages &
         VK_SHADER_STAGE_COMPUTE_BIT) == 0) {
      throw Exception("Device cannot provide a subgroup size of " +
                      std::to_string(options.required_subgroup_size) + ".");
    }
  }

  const bool enable_robustness2 = options.enable_robustness2 &&
                                  ext_robustness2 &&
                                  f_robust.robustBufferAccess2 != 0;
  const bool enable_maintenance5 =
      ext_maintenance5 && f_maint5.maintenance5 != 0;
  // Build the device feature enable chain using only structs valid for the
  // device's Vulkan API version.
  supported =
      VkPhysicalDeviceFeatures2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
  supported.features = {};
  supported.features.robustBufferAccess = VK_TRUE;
  std::vector<const char*> enabled_extensions;
  void** enable_next = &supported.pNext;
  if (is_vk13) {
    f11 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    f11.storageBuffer16BitAccess =
        has_storage_buffer_16bit ? VK_TRUE : VK_FALSE;
    f11.uniformAndStorageBuffer16BitAccess =
        has_uniform_storage_16bit ? VK_TRUE : VK_FALSE;
    f12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    f12.shaderFloat16 = has_shader_float16 ? VK_TRUE : VK_FALSE;
    f12.timelineSemaphore = has_timeline_semaphore ? VK_TRUE : VK_FALSE;
    f13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    f13.subgroupSizeControl = has_subgroup_size_control ? VK_TRUE : VK_FALSE;
    f13.computeFullSubgroups = has_compute_full_subgroups ? VK_TRUE : VK_FALSE;
    f13.synchronization2 = has_synchronization2 ? VK_TRUE : VK_FALSE;
    f13.shaderIntegerDotProduct = has_integer_dot_product ? VK_TRUE : VK_FALSE;
    *enable_next = &f11;
    enable_next = &f11.pNext;
    *enable_next = &f12;
    enable_next = &f12.pNext;
    *enable_next = &f13;
    enable_next = &f13.pNext;
  } else if (is_vk12) {
    f11 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    f11.storageBuffer16BitAccess =
        has_storage_buffer_16bit ? VK_TRUE : VK_FALSE;
    f11.uniformAndStorageBuffer16BitAccess =
        has_uniform_storage_16bit ? VK_TRUE : VK_FALSE;
    f12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    f12.shaderFloat16 = has_shader_float16 ? VK_TRUE : VK_FALSE;
    f12.timelineSemaphore = has_timeline_semaphore ? VK_TRUE : VK_FALSE;
    *enable_next = &f11;
    enable_next = &f11.pNext;
    *enable_next = &f12;
    enable_next = &f12.pNext;
    if (has_synchronization2) {
      f_sync2 = {
          VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES_KHR};
      f_sync2.synchronization2 = VK_TRUE;
      *enable_next = &f_sync2;
      enable_next = &f_sync2.pNext;
      enabled_extensions.push_back(VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME);
    }
    if (has_subgroup_size_control) {
      f_sg_ctrl = {
          VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES_EXT};
      f_sg_ctrl.subgroupSizeControl = VK_TRUE;
      f_sg_ctrl.computeFullSubgroups =
          has_compute_full_subgroups ? VK_TRUE : VK_FALSE;
      *enable_next = &f_sg_ctrl;
      enable_next = &f_sg_ctrl.pNext;
      enabled_extensions.push_back(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME);
    }
  } else {
    f_16bit = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES};
    f_16bit.storageBuffer16BitAccess =
        has_storage_buffer_16bit ? VK_TRUE : VK_FALSE;
    f_16bit.uniformAndStorageBuffer16BitAccess =
        has_uniform_storage_16bit ? VK_TRUE : VK_FALSE;
    *enable_next = &f_16bit;
    enable_next = &f_16bit.pNext;
    if (has_shader_float16) {
      f_float16_int8 = {
          VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES_KHR};
      f_float16_int8.shaderFloat16 = VK_TRUE;
      *enable_next = &f_float16_int8;
      enable_next = &f_float16_int8.pNext;
      enabled_extensions.push_back(VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME);
    }
    if (has_timeline_semaphore) {
      f_timeline = {
          VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES_KHR};
      f_timeline.timelineSemaphore = VK_TRUE;
      *enable_next = &f_timeline;
      enable_next = &f_timeline.pNext;
      enabled_extensions.push_back(VK_KHR_TIMELINE_SEMAPHORE_EXTENSION_NAME);
    }
    if (has_synchronization2) {
      f_sync2 = {
          VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES_KHR};
      f_sync2.synchronization2 = VK_TRUE;
      *enable_next = &f_sync2;
      enable_next = &f_sync2.pNext;
      enabled_extensions.push_back(VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME);
    }
    if (has_subgroup_size_control) {
      f_sg_ctrl = {
          VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES_EXT};
      f_sg_ctrl.subgroupSizeControl = VK_TRUE;
      f_sg_ctrl.computeFullSubgroups =
          has_compute_full_subgroups ? VK_TRUE : VK_FALSE;
      *enable_next = &f_sg_ctrl;
      enable_next = &f_sg_ctrl.pNext;
      enabled_extensions.push_back(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME);
    }
  }
  if (enable_robustness2) {
    f_robust = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT};
    f_robust.robustBufferAccess2 = VK_TRUE;
    *enable_next = &f_robust;
    enable_next = &f_robust.pNext;
    enabled_extensions.push_back(VK_EXT_ROBUSTNESS_2_EXTENSION_NAME);
  }
  if (enable_maintenance5) {
    f_maint5 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR};
    f_maint5.maintenance5 = VK_TRUE;
    *enable_next = &f_maint5;
    enable_next = &f_maint5.pNext;
    enabled_extensions.push_back(VK_KHR_MAINTENANCE_5_EXTENSION_NAME);
  }
  static_cast<void>(enable_next);

  const float priority = 1.0f;
  VkDeviceQueueCreateInfo queue_info{};
  queue_info.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
  queue_info.queueFamilyIndex = queue_family;
  queue_info.queueCount = 1;
  queue_info.pQueuePriorities = &priority;
  VkDeviceCreateInfo create_info{};
  create_info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
  create_info.pNext = &supported;
  create_info.queueCreateInfoCount = 1;
  create_info.pQueueCreateInfos = &queue_info;
  create_info.enabledExtensionCount =
      static_cast<uint32_t>(enabled_extensions.size());
  create_info.ppEnabledExtensionNames =
      enabled_extensions.empty() ? nullptr : enabled_extensions.data();

  VkDevice handle = VK_NULL_HANDLE;
  VK_CHECK(instance_dispatch.vkCreateDevice(physical_device, &create_info,
                                            nullptr, &handle));
  try {
    VulkanLoader::Get().LoadDevice(instance_dispatch, handle, &dispatch_);
  } catch (...) {
    if (instance_dispatch.vkDestroyDevice != nullptr) {
      instance_dispatch.vkDestroyDevice(handle, nullptr);
    }
    throw;
  }
  device_ = UniqueHandle<VkDevice, DeviceDispatch*, DeviceDeleter>(handle,
                                                                   &dispatch_);
  dispatch_.vkGetDeviceQueue(handle, queue_family, 0, &queue_);
  if (queue_ == VK_NULL_HANDLE) {
    throw Exception("Failed to retrieve Vulkan compute queue.");
  }
  properties_ = props2.properties;
  VkPhysicalDeviceMemoryProperties2 memory_props{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2};
  instance_dispatch.vkGetPhysicalDeviceMemoryProperties2(physical_device,
                                                         &memory_props);
  memory_properties_ = memory_props.memoryProperties;
  physical_device_ = physical_device;
  queue_family_ = queue_family;
  has_robustness2_ = enable_robustness2;
  has_maintenance4_ = is_vk13 || ext_maintenance4;
  has_maintenance5_ = enable_maintenance5;
  has_synchronization2_ =
      has_synchronization2 && dispatch_.vkCmdPipelineBarrier2 != nullptr;
  has_timeline_semaphore_ =
      has_timeline_semaphore && dispatch_.vkSignalSemaphore != nullptr &&
      dispatch_.vkWaitSemaphores != nullptr &&
      dispatch_.vkGetSemaphoreCounterValue != nullptr;
  has_shader_float16_ = has_shader_float16;
  has_storage_buffer_16bit_ = has_storage_buffer_16bit;
  has_integer_dot_product_ = has_integer_dot_product;
  has_subgroup_size_control_ = has_subgroup_size_control;
  has_compute_full_subgroups_ = has_compute_full_subgroups;
  timestamp_valid_bits_ = timestamp_valid_bits;
  min_subgroup_size_ = subgroup_props.minSubgroupSize;
  max_subgroup_size_ = subgroup_props.maxSubgroupSize;
  max_compute_workgroup_subgroups_ =
      subgroup_props.maxComputeWorkgroupSubgroups;
  required_subgroup_size_stages_ = subgroup_props.requiredSubgroupSizeStages;
}

inline uint32_t Device::FindMemoryType(uint32_t type_bits,
                                       VkMemoryPropertyFlags required,
                                       VkMemoryPropertyFlags preferred) const {
  constexpr uint32_t invalid_type = std::numeric_limits<uint32_t>::max();
  uint32_t fallback = invalid_type;
  for (uint32_t i = 0; i < memory_properties_.memoryTypeCount; ++i) {
    if ((type_bits & (1u << i)) == 0) continue;
    const VkMemoryPropertyFlags flags =
        memory_properties_.memoryTypes[i].propertyFlags;
    if ((flags & required) != required) continue;
    if ((flags & preferred) == preferred) return i;
    if (fallback == invalid_type) fallback = i;
  }
  if (fallback == invalid_type) {
    throw Exception(
        "No Vulkan memory type satisfies the requested properties.");
  }
  return fallback;
}

class CommandBuffer {
 public:
  CommandBuffer(const DeviceOwner& owner, VkCommandPool pool,
                VkCommandBuffer handle)
      : owner_(owner), pool_(pool), handle_(handle) {}
  ~CommandBuffer() noexcept { Release(); }
  CommandBuffer(const CommandBuffer&) = delete;
  CommandBuffer& operator=(const CommandBuffer&) = delete;
  CommandBuffer(CommandBuffer&& other) noexcept
      : owner_(other.owner_), pool_(other.pool_), handle_(other.handle_) {
    other.owner_ = DeviceOwner{};
    other.pool_ = VK_NULL_HANDLE;
    other.handle_ = VK_NULL_HANDLE;
  }
  CommandBuffer& operator=(CommandBuffer&& other) noexcept {
    if (this != &other) {
      Release();
      owner_ = other.owner_;
      pool_ = other.pool_;
      handle_ = other.handle_;
      other.owner_ = DeviceOwner{};
      other.pool_ = VK_NULL_HANDLE;
      other.handle_ = VK_NULL_HANDLE;
    }
    return *this;
  }
  VkCommandBuffer Get() const { return handle_; }
  void Begin(VkCommandBufferUsageFlags usage = 0) const {
    VkCommandBufferBeginInfo info{};
    info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    info.flags = usage;
    VK_CHECK(owner_.dispatch->vkBeginCommandBuffer(handle_, &info));
  }
  void End() const { VK_CHECK(owner_.dispatch->vkEndCommandBuffer(handle_)); }
  void Reset(VkCommandBufferResetFlags flags = 0) const {
    VK_CHECK(owner_.dispatch->vkResetCommandBuffer(handle_, flags));
  }

 private:
  void Release() noexcept {
    if (handle_ != VK_NULL_HANDLE && owner_.dispatch != nullptr &&
        owner_.dispatch->vkFreeCommandBuffers != nullptr) {
      owner_.dispatch->vkFreeCommandBuffers(owner_.device, pool_, 1, &handle_);
    }
    handle_ = VK_NULL_HANDLE;
    pool_ = VK_NULL_HANDLE;
    owner_ = DeviceOwner{};
  }
  DeviceOwner owner_;
  VkCommandPool pool_ = VK_NULL_HANDLE;
  VkCommandBuffer handle_ = VK_NULL_HANDLE;
};

class CommandPool {
 public:
  explicit CommandPool(const Device& device,
                       VkCommandPoolCreateFlags flags =
                           VK_COMMAND_POOL_CREATE_TRANSIENT_BIT |
                           VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT)
      : owner_(MakeDeviceOwner(device)),
        pool_(Create(owner_, device.QueueFamily(), flags), owner_) {}
  ~CommandPool() = default;
  CommandPool(const CommandPool&) = delete;
  CommandPool& operator=(const CommandPool&) = delete;
  CommandPool(CommandPool&& other) noexcept
      : owner_(other.owner_), pool_(std::move(other.pool_)) {
    other.owner_ = DeviceOwner{};
  }
  CommandPool& operator=(CommandPool&& other) noexcept {
    if (this != &other) {
      pool_ = std::move(other.pool_);
      owner_ = other.owner_;
      other.owner_ = DeviceOwner{};
    }
    return *this;
  }
  VkCommandPool Get() const { return pool_.Get(); }
  void Reset(VkCommandPoolResetFlags flags = 0) const {
    VK_CHECK(
        owner_.dispatch->vkResetCommandPool(owner_.device, pool_.Get(), flags));
  }
  CommandBuffer Allocate() const {
    VkCommandBufferAllocateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    info.commandPool = pool_.Get();
    info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    info.commandBufferCount = 1;
    VkCommandBuffer handle = VK_NULL_HANDLE;
    VK_CHECK(owner_.dispatch->vkAllocateCommandBuffers(owner_.device, &info,
                                                       &handle));
    return CommandBuffer(owner_, pool_.Get(), handle);
  }

 private:
  static VkCommandPool Create(const DeviceOwner& owner, uint32_t queue_family,
                              VkCommandPoolCreateFlags flags) {
    VkCommandPoolCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    info.flags = flags;
    info.queueFamilyIndex = queue_family;
    VkCommandPool handle = VK_NULL_HANDLE;
    VK_CHECK(owner.dispatch->vkCreateCommandPool(owner.device, &info, nullptr,
                                                 &handle));
    return handle;
  }
  DeviceOwner owner_;
  UniqueHandle<VkCommandPool, DeviceOwner, CommandPoolDeleter> pool_;
};

class DeviceMemory {
 public:
  DeviceMemory(const Device& device, VkDeviceSize size,
               uint32_t memory_type_index)
      : owner_(MakeDeviceOwner(device)), size_(size) {
    if (size == 0) {
      throw Exception("Vulkan memory allocation size must not be zero.");
    }
    VkMemoryAllocateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    info.allocationSize = size;
    info.memoryTypeIndex = memory_type_index;
    VkDeviceMemory handle = VK_NULL_HANDLE;
    VK_CHECK(owner_.dispatch->vkAllocateMemory(owner_.device, &info, nullptr,
                                               &handle));
    memory_ = UniqueHandle<VkDeviceMemory, DeviceOwner, DeviceMemoryDeleter>(
        handle, owner_);
  }
  ~DeviceMemory() noexcept { Unmap(); }
  DeviceMemory(const DeviceMemory&) = delete;
  DeviceMemory& operator=(const DeviceMemory&) = delete;
  DeviceMemory(DeviceMemory&& other) noexcept
      : owner_(other.owner_),
        memory_(std::move(other.memory_)),
        mapped_(other.mapped_),
        size_(other.size_) {
    other.owner_ = DeviceOwner{};
    other.mapped_ = nullptr;
    other.size_ = 0;
  }
  DeviceMemory& operator=(DeviceMemory&& other) noexcept {
    if (this != &other) {
      Unmap();
      owner_ = other.owner_;
      memory_ = std::move(other.memory_);
      mapped_ = other.mapped_;
      size_ = other.size_;
      other.owner_ = DeviceOwner{};
      other.mapped_ = nullptr;
      other.size_ = 0;
    }
    return *this;
  }
  VkDeviceMemory Get() const { return memory_.Get(); }
  VkDeviceSize Size() const { return size_; }
  void* Map(VkDeviceSize offset = 0, VkDeviceSize size = VK_WHOLE_SIZE) {
    if (mapped_ != nullptr) {
      throw Exception("Vulkan device memory is already mapped.");
    }
    void* mapped = nullptr;
    VK_CHECK(owner_.dispatch->vkMapMemory(owner_.device, memory_.Get(), offset,
                                          size, 0, &mapped));
    mapped_ = mapped;
    return mapped;
  }
  void Unmap() noexcept {
    if (mapped_ != nullptr && owner_.dispatch != nullptr &&
        owner_.dispatch->vkUnmapMemory != nullptr) {
      owner_.dispatch->vkUnmapMemory(owner_.device, memory_.Get());
    }
    mapped_ = nullptr;
  }
  void* Mapped() const { return mapped_; }
  void Flush(VkDeviceSize offset, VkDeviceSize size) const {
    MemoryRange(offset, size, /*flush=*/true);
  }
  void Invalidate(VkDeviceSize offset, VkDeviceSize size) const {
    MemoryRange(offset, size, /*flush=*/false);
  }

 private:
  void MemoryRange(VkDeviceSize offset, VkDeviceSize size, bool flush) const {
    VkMappedMemoryRange range{};
    range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
    range.memory = memory_.Get();
    range.offset = offset;
    range.size = size;
    VK_CHECK(flush ? owner_.dispatch->vkFlushMappedMemoryRanges(owner_.device,
                                                                1, &range)
                   : owner_.dispatch->vkInvalidateMappedMemoryRanges(
                         owner_.device, 1, &range));
  }
  DeviceOwner owner_;
  UniqueHandle<VkDeviceMemory, DeviceOwner, DeviceMemoryDeleter> memory_;
  void* mapped_ = nullptr;
  VkDeviceSize size_ = 0;
};

class Buffer {
 public:
  Buffer(const Device& device, VkDeviceSize size, VkBufferUsageFlags usage)
      : owner_(MakeDeviceOwner(device)), size_(size) {
    if (size == 0) throw Exception("Vulkan buffer size must not be zero.");
    VkBufferCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    info.size = size;
    info.usage = usage;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkBuffer handle = VK_NULL_HANDLE;
    VK_CHECK(owner_.dispatch->vkCreateBuffer(owner_.device, &info, nullptr,
                                             &handle));
    buffer_ =
        UniqueHandle<VkBuffer, DeviceOwner, BufferDeleter>(handle, owner_);
  }
  ~Buffer() = default;
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  Buffer(Buffer&& other) noexcept
      : owner_(other.owner_),
        size_(other.size_),
        buffer_(std::move(other.buffer_)) {
    other.owner_ = DeviceOwner{};
    other.size_ = 0;
  }
  Buffer& operator=(Buffer&& other) noexcept {
    if (this != &other) {
      buffer_ = std::move(other.buffer_);
      owner_ = other.owner_;
      size_ = other.size_;
      other.owner_ = DeviceOwner{};
      other.size_ = 0;
    }
    return *this;
  }
  VkBuffer Get() const { return buffer_.Get(); }
  VkDeviceSize Size() const { return size_; }
  VkMemoryRequirements MemoryRequirements() const {
    VkMemoryRequirements req{};
    owner_.dispatch->vkGetBufferMemoryRequirements(owner_.device, buffer_.Get(),
                                                   &req);
    return req;
  }
  void Bind(VkDeviceMemory memory, VkDeviceSize offset = 0) const {
    VK_CHECK(owner_.dispatch->vkBindBufferMemory(owner_.device, buffer_.Get(),
                                                 memory, offset));
  }

 private:
  DeviceOwner owner_;
  VkDeviceSize size_ = 0;
  UniqueHandle<VkBuffer, DeviceOwner, BufferDeleter> buffer_;
};

// Host-side bump allocator for one VkBuffer (weights arena, activation arena,
// host-visible I/O arena). Offsets are 64-byte aligned byte offsets used as
// descriptor buffer offsets; tensors are never addressed by push-constant
// offsets. max_range is capped from
// VkPhysicalDeviceLimits::maxStorageBufferRange by callers; the default is a
// conservative 1 GiB host-side cap.
class BumpAllocator {
 public:
  struct Slice {
    uint64_t offset = 0;
    uint64_t size = 0;
  };
  explicit BumpAllocator(uint64_t capacity, uint64_t alignment = 64,
                         uint64_t max_range = kDefaultArenaRange)
      : capacity_(capacity),
        alignment_(alignment == 0 ? 64 : alignment),
        max_range_(std::min<uint64_t>(max_range,
                                      std::numeric_limits<uint32_t>::max())) {
    if (max_range == 0) {
      throw Exception("Vulkan arena max range must not be zero.");
    }
    if (capacity_ > std::numeric_limits<uint32_t>::max()) {
      throw Exception("Vulkan arena capacity exceeds 32-bit offset range.");
    }
    if (capacity_ > max_range_) {
      throw Exception("Vulkan arena capacity exceeds max range.");
    }
    if ((alignment_ & (alignment_ - 1)) != 0) {
      throw Exception("Vulkan arena alignment must be a power of two.");
    }
  }
  Slice Allocate(uint64_t bytes) {
    if (bytes == 0) {
      throw Exception("Vulkan arena allocation size must not be zero.");
    }
    if (used_ > capacity_ || bytes > capacity_ - used_) {
      throw Exception("Vulkan arena out of memory.");
    }
    const uint64_t padding = (alignment_ - (used_ % alignment_)) % alignment_;
    if (padding > capacity_ - used_ || bytes > capacity_ - used_ - padding) {
      throw Exception("Vulkan arena out of memory.");
    }
    const uint64_t offset = used_ + padding;
    const uint64_t end = offset + bytes;
    if (offset > max_range_ || bytes > max_range_ - offset ||
        offset > std::numeric_limits<uint32_t>::max() ||
        bytes > std::numeric_limits<uint32_t>::max() ||
        end > std::numeric_limits<uint32_t>::max()) {
      throw Exception("Vulkan arena allocation exceeds allowed range.");
    }
    used_ = end;
    return {offset, bytes};
  }
  void Reset() { used_ = 0; }
  uint64_t Capacity() const { return capacity_; }
  uint64_t Used() const { return used_; }
  uint64_t Alignment() const { return alignment_; }
  uint64_t MaxRange() const { return max_range_; }

 private:
  uint64_t capacity_ = 0;
  uint64_t alignment_ = 64;
  uint64_t max_range_ = kDefaultArenaRange;
  uint64_t used_ = 0;
};

class ShaderModule {
 public:
  ShaderModule(const Device& device, const uint32_t* spirv_words,
               size_t word_count)
      : owner_(MakeDeviceOwner(device)) {
    if (spirv_words == nullptr || word_count == 0) {
      throw Exception("Empty SPIR-V shader module.");
    }
    if (word_count < 5) {
      throw Exception("SPIR-V shader module is too short.");
    }
    if (word_count > std::numeric_limits<size_t>::max() / sizeof(uint32_t)) {
      throw Exception("SPIR-V shader module size overflows.");
    }
    constexpr uint32_t spirv_magic = 0x07230203u;
    if (spirv_words[0] != spirv_magic) {
      throw Exception("Invalid SPIR-V magic number.");
    }
    VkShaderModuleCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    info.codeSize = word_count * sizeof(uint32_t);
    info.pCode = spirv_words;
    VkShaderModule handle = VK_NULL_HANDLE;
    VK_CHECK(owner_.dispatch->vkCreateShaderModule(owner_.device, &info,
                                                   nullptr, &handle));
    module_ = UniqueHandle<VkShaderModule, DeviceOwner, ShaderModuleDeleter>(
        handle, owner_);
  }
  ~ShaderModule() = default;
  ShaderModule(const ShaderModule&) = delete;
  ShaderModule& operator=(const ShaderModule&) = delete;
  ShaderModule(ShaderModule&& other) noexcept
      : owner_(other.owner_), module_(std::move(other.module_)) {
    other.owner_ = DeviceOwner{};
  }
  ShaderModule& operator=(ShaderModule&& other) noexcept {
    if (this != &other) {
      module_ = std::move(other.module_);
      owner_ = other.owner_;
      other.owner_ = DeviceOwner{};
    }
    return *this;
  }
  VkShaderModule Get() const { return module_.Get(); }

 private:
  DeviceOwner owner_;
  UniqueHandle<VkShaderModule, DeviceOwner, ShaderModuleDeleter> module_;
};

class DescriptorSetLayout {
 public:
  DescriptorSetLayout(const Device& device,
                      const std::vector<VkDescriptorSetLayoutBinding>& bindings)
      : owner_(MakeDeviceOwner(device)) {
    if (bindings.empty()) {
      throw Exception("Vulkan descriptor set layout has no bindings.");
    }
    VkDescriptorSetLayoutCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    info.bindingCount = static_cast<uint32_t>(bindings.size());
    info.pBindings = bindings.data();
    VkDescriptorSetLayout handle = VK_NULL_HANDLE;
    VK_CHECK(owner_.dispatch->vkCreateDescriptorSetLayout(owner_.device, &info,
                                                          nullptr, &handle));
    layout_ = UniqueHandle<VkDescriptorSetLayout, DeviceOwner,
                           DescriptorSetLayoutDeleter>(handle, owner_);
  }
  ~DescriptorSetLayout() = default;
  DescriptorSetLayout(const DescriptorSetLayout&) = delete;
  DescriptorSetLayout& operator=(const DescriptorSetLayout&) = delete;
  DescriptorSetLayout(DescriptorSetLayout&& other) noexcept
      : owner_(other.owner_), layout_(std::move(other.layout_)) {
    other.owner_ = DeviceOwner{};
  }
  DescriptorSetLayout& operator=(DescriptorSetLayout&& other) noexcept {
    if (this != &other) {
      layout_ = std::move(other.layout_);
      owner_ = other.owner_;
      other.owner_ = DeviceOwner{};
    }
    return *this;
  }
  VkDescriptorSetLayout Get() const { return layout_.Get(); }

 private:
  DeviceOwner owner_;
  UniqueHandle<VkDescriptorSetLayout, DeviceOwner, DescriptorSetLayoutDeleter>
      layout_;
};

class PipelineLayout {
 public:
  PipelineLayout(const Device& device, const DescriptorSetLayout& set_layout,
                 const std::vector<VkPushConstantRange>& push_constants = {})
      : owner_(MakeDeviceOwner(device)) {
    for (const VkPushConstantRange& range : push_constants) {
      if (range.size == 0 || range.offset % 4 != 0 || range.size % 4 != 0 ||
          range.offset > kMaxPushConstantBytes ||
          range.size > kMaxPushConstantBytes - range.offset) {
        throw Exception("Vulkan push constant range is invalid.");
      }
    }
    VkDescriptorSetLayout set_layout_handle = set_layout.Get();
    VkPipelineLayoutCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    info.setLayoutCount = 1;
    info.pSetLayouts = &set_layout_handle;
    info.pushConstantRangeCount = static_cast<uint32_t>(push_constants.size());
    info.pPushConstantRanges =
        push_constants.empty() ? nullptr : push_constants.data();
    VkPipelineLayout handle = VK_NULL_HANDLE;
    VK_CHECK(owner_.dispatch->vkCreatePipelineLayout(owner_.device, &info,
                                                     nullptr, &handle));
    layout_ =
        UniqueHandle<VkPipelineLayout, DeviceOwner, PipelineLayoutDeleter>(
            handle, owner_);
  }
  ~PipelineLayout() = default;
  PipelineLayout(const PipelineLayout&) = delete;
  PipelineLayout& operator=(const PipelineLayout&) = delete;
  PipelineLayout(PipelineLayout&& other) noexcept
      : owner_(other.owner_), layout_(std::move(other.layout_)) {
    other.owner_ = DeviceOwner{};
  }
  PipelineLayout& operator=(PipelineLayout&& other) noexcept {
    if (this != &other) {
      layout_ = std::move(other.layout_);
      owner_ = other.owner_;
      other.owner_ = DeviceOwner{};
    }
    return *this;
  }
  VkPipelineLayout Get() const { return layout_.Get(); }

 private:
  DeviceOwner owner_;
  UniqueHandle<VkPipelineLayout, DeviceOwner, PipelineLayoutDeleter> layout_;
};

class PipelineCache {
 public:
  explicit PipelineCache(const Device& device,
                         const void* initial_data = nullptr,
                         size_t initial_size = 0)
      : owner_(MakeDeviceOwner(device)) {
    if (initial_data == nullptr && initial_size != 0) {
      throw Exception("Pipeline cache data is null but size is nonzero.");
    }
    VkPipelineCacheCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
    info.initialDataSize = initial_size;
    info.pInitialData = initial_size == 0 ? nullptr : initial_data;
    VkPipelineCache handle = VK_NULL_HANDLE;
    VK_CHECK(owner_.dispatch->vkCreatePipelineCache(owner_.device, &info,
                                                    nullptr, &handle));
    cache_ = UniqueHandle<VkPipelineCache, DeviceOwner, PipelineCacheDeleter>(
        handle, owner_);
  }
  ~PipelineCache() = default;
  PipelineCache(const PipelineCache&) = delete;
  PipelineCache& operator=(const PipelineCache&) = delete;
  PipelineCache(PipelineCache&& other) noexcept
      : owner_(other.owner_), cache_(std::move(other.cache_)) {
    other.owner_ = DeviceOwner{};
  }
  PipelineCache& operator=(PipelineCache&& other) noexcept {
    if (this != &other) {
      cache_ = std::move(other.cache_);
      owner_ = other.owner_;
      other.owner_ = DeviceOwner{};
    }
    return *this;
  }
  VkPipelineCache Get() const { return cache_.Get(); }
  VkResult Merge(const PipelineCache& other) const {
    VkPipelineCache source = other.Get();
    return owner_.dispatch->vkMergePipelineCaches(owner_.device, cache_.Get(),
                                                  1, &source);
  }
  VkResult GetData(size_t* size, void* data) const {
    return owner_.dispatch->vkGetPipelineCacheData(owner_.device, cache_.Get(),
                                                   size, data);
  }

 private:
  DeviceOwner owner_;
  UniqueHandle<VkPipelineCache, DeviceOwner, PipelineCacheDeleter> cache_;
};

class Pipeline {
 public:
  Pipeline(const Device& device, VkPipelineLayout layout, VkPipelineCache cache,
           const ShaderModule& shader, const char* entry_point = "main",
           const std::vector<VkSpecializationMapEntry>& specialization = {},
           const void* specialization_data = nullptr,
           size_t specialization_size = 0, uint32_t required_subgroup_size = 0,
           bool require_full_subgroups = true)
      : owner_(MakeDeviceOwner(device)) {
    if (entry_point == nullptr || entry_point[0] == '\0') {
      throw Exception("Pipeline entry point must not be empty.");
    }
    if (specialization_size != 0 && specialization_data == nullptr) {
      throw Exception("Pipeline specialization data is null.");
    }
    if (!specialization.empty() &&
        (specialization_data == nullptr || specialization_size == 0)) {
      throw Exception("Pipeline specialization data is missing.");
    }
    if (required_subgroup_size != 0) {
      if ((required_subgroup_size & (required_subgroup_size - 1)) != 0) {
        throw Exception("Required subgroup size must be a power of two.");
      }
      if (!device.HasSubgroupSizeControl()) {
        throw Exception("Device does not enable subgroupSizeControl feature.");
      }
      if (required_subgroup_size < device.MinSubgroupSize() ||
          required_subgroup_size > device.MaxSubgroupSize() ||
          (device.RequiredSubgroupSizeStages() & VK_SHADER_STAGE_COMPUTE_BIT) ==
              0) {
        throw Exception("Device cannot provide a subgroup size of " +
                        std::to_string(required_subgroup_size) + ".");
      }
      if (require_full_subgroups && !device.HasComputeFullSubgroups()) {
        throw Exception(
            "Device does not enable computeFullSubgroups feature required by "
            "require_full_subgroups.");
      }
    }
    const bool fixed_subgroup_device =
        device.MinSubgroupSize() != 0 &&
        device.MinSubgroupSize() == device.MaxSubgroupSize();
    const bool use_fixed_full_subgroups =
        required_subgroup_size == 0 && require_full_subgroups &&
        fixed_subgroup_device && device.HasComputeFullSubgroups();
    VkSpecializationInfo specialization_info{};
    specialization_info.mapEntryCount =
        static_cast<uint32_t>(specialization.size());
    specialization_info.pMapEntries =
        specialization.empty() ? nullptr : specialization.data();
    specialization_info.dataSize = specialization_size;
    specialization_info.pData = specialization_data;
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo subgroup_info{};
    // Vulkan structs are zero-initialised and every used field is set below;
    // stage.stage is assigned VK_SHADER_STAGE_COMPUTE_BIT immediately after.
    // NOLINTNEXTLINE(bugprone-invalid-enum-default-initialization)
    VkPipelineShaderStageCreateInfo stage{};
    stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    stage.module = shader.Get();
    stage.pName = entry_point;
    stage.pSpecializationInfo =
        specialization.empty() ? nullptr : &specialization_info;
    if (required_subgroup_size != 0) {
      subgroup_info.sType =
          VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
      subgroup_info.requiredSubgroupSize = required_subgroup_size;
      stage.pNext = &subgroup_info;
      if (require_full_subgroups) {
        stage.flags |=
            VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
      }
    } else if (use_fixed_full_subgroups) {
      // Fixed-size devices cannot pin a required subgroup size; request full
      // subgroups explicitly when the shader workgroup is a multiple of the
      // fixed size and the feature is available.
      stage.flags |= VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
    }
    // NOLINTNEXTLINE(bugprone-invalid-enum-default-initialization)
    VkComputePipelineCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    info.stage = stage;
    info.layout = layout;
    info.basePipelineHandle = VK_NULL_HANDLE;
    info.basePipelineIndex = -1;
    VkPipeline handle = VK_NULL_HANDLE;
    VK_CHECK(owner_.dispatch->vkCreateComputePipelines(
        owner_.device, cache, 1, &info, nullptr, &handle));
    pipeline_ =
        UniqueHandle<VkPipeline, DeviceOwner, PipelineDeleter>(handle, owner_);
  }
  ~Pipeline() = default;
  Pipeline(const Pipeline&) = delete;
  Pipeline& operator=(const Pipeline&) = delete;
  Pipeline(Pipeline&& other) noexcept
      : owner_(other.owner_), pipeline_(std::move(other.pipeline_)) {
    other.owner_ = DeviceOwner{};
  }
  Pipeline& operator=(Pipeline&& other) noexcept {
    if (this != &other) {
      pipeline_ = std::move(other.pipeline_);
      owner_ = other.owner_;
      other.owner_ = DeviceOwner{};
    }
    return *this;
  }
  VkPipeline Get() const { return pipeline_.Get(); }

 private:
  DeviceOwner owner_;
  UniqueHandle<VkPipeline, DeviceOwner, PipelineDeleter> pipeline_;
};

class DescriptorSet {
 public:
  DescriptorSet(const DeviceOwner& owner, VkDescriptorPool pool,
                VkDescriptorSet set)
      : owner_(owner), pool_(pool), set_(set) {}
  ~DescriptorSet() noexcept { Release(); }
  DescriptorSet(const DescriptorSet&) = delete;
  DescriptorSet& operator=(const DescriptorSet&) = delete;
  DescriptorSet(DescriptorSet&& other) noexcept
      : owner_(other.owner_), pool_(other.pool_), set_(other.set_) {
    other.owner_ = DeviceOwner{};
    other.pool_ = VK_NULL_HANDLE;
    other.set_ = VK_NULL_HANDLE;
  }
  DescriptorSet& operator=(DescriptorSet&& other) noexcept {
    if (this != &other) {
      Release();
      owner_ = other.owner_;
      pool_ = other.pool_;
      set_ = other.set_;
      other.owner_ = DeviceOwner{};
      other.pool_ = VK_NULL_HANDLE;
      other.set_ = VK_NULL_HANDLE;
    }
    return *this;
  }
  VkDescriptorSet Get() const { return set_; }
  void WriteStorageBuffer(uint32_t binding, VkBuffer buffer,
                          VkDeviceSize offset, VkDeviceSize range) const {
    VkDescriptorBufferInfo buffer_info{buffer, offset, range};
    VkWriteDescriptorSet write{};
    write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write.dstSet = set_;
    write.dstBinding = binding;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    write.pBufferInfo = &buffer_info;
    owner_.dispatch->vkUpdateDescriptorSets(owner_.device, 1, &write, 0,
                                            nullptr);
  }

 private:
  void Release() noexcept {
    if (set_ != VK_NULL_HANDLE && owner_.dispatch != nullptr &&
        owner_.dispatch->vkFreeDescriptorSets != nullptr) {
      // Destructors must not throw; a failure means the pool is already gone,
      // which validation reports as a programming error.
      static_cast<void>(owner_.dispatch->vkFreeDescriptorSets(owner_.device,
                                                              pool_, 1, &set_));
    }
    set_ = VK_NULL_HANDLE;
    pool_ = VK_NULL_HANDLE;
    owner_ = DeviceOwner{};
  }
  DeviceOwner owner_;
  VkDescriptorPool pool_ = VK_NULL_HANDLE;
  VkDescriptorSet set_ = VK_NULL_HANDLE;
};

class DescriptorPool {
 public:
  DescriptorPool(const Device& device, uint32_t max_sets,
                 const std::vector<VkDescriptorPoolSize>& pool_sizes,
                 VkDescriptorPoolCreateFlags flags =
                     VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT)
      : owner_(MakeDeviceOwner(device)) {
    if (max_sets == 0 || pool_sizes.empty()) {
      throw Exception("Vulkan descriptor pool must have sets and sizes.");
    }
    VkDescriptorPoolCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    info.flags = flags;
    info.maxSets = max_sets;
    info.poolSizeCount = static_cast<uint32_t>(pool_sizes.size());
    info.pPoolSizes = pool_sizes.data();
    VkDescriptorPool handle = VK_NULL_HANDLE;
    VK_CHECK(owner_.dispatch->vkCreateDescriptorPool(owner_.device, &info,
                                                     nullptr, &handle));
    pool_ = UniqueHandle<VkDescriptorPool, DeviceOwner, DescriptorPoolDeleter>(
        handle, owner_);
  }
  ~DescriptorPool() = default;
  DescriptorPool(const DescriptorPool&) = delete;
  DescriptorPool& operator=(const DescriptorPool&) = delete;
  DescriptorPool(DescriptorPool&& other) noexcept
      : owner_(other.owner_), pool_(std::move(other.pool_)) {
    other.owner_ = DeviceOwner{};
  }
  DescriptorPool& operator=(DescriptorPool&& other) noexcept {
    if (this != &other) {
      pool_ = std::move(other.pool_);
      owner_ = other.owner_;
      other.owner_ = DeviceOwner{};
    }
    return *this;
  }
  VkDescriptorPool Get() const { return pool_.Get(); }
  void Reset(VkDescriptorPoolResetFlags flags = 0) const {
    VK_CHECK(owner_.dispatch->vkResetDescriptorPool(owner_.device, pool_.Get(),
                                                    flags));
  }
  DescriptorSet Allocate(const DescriptorSetLayout& layout) const {
    return DescriptorSet(owner_, pool_.Get(), AllocateRaw(layout));
  }
  // Allocates a set reclaimed only when the pool is reset/destroyed (pools
  // created without FREE_DESCRIPTOR_SET_BIT).
  VkDescriptorSet AllocateRaw(const DescriptorSetLayout& layout) const {
    VkDescriptorSetLayout layout_handle = layout.Get();
    VkDescriptorSetAllocateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    info.descriptorPool = pool_.Get();
    info.descriptorSetCount = 1;
    info.pSetLayouts = &layout_handle;
    VkDescriptorSet set = VK_NULL_HANDLE;
    VK_CHECK(
        owner_.dispatch->vkAllocateDescriptorSets(owner_.device, &info, &set));
    return set;
  }
  void WriteStorageBuffers(
      VkDescriptorSet set,
      const std::vector<VkDescriptorBufferInfo>& buffers) const {
    if (buffers.empty() || set == VK_NULL_HANDLE) {
      throw Exception("Cannot update an empty Vulkan descriptor set.");
    }
    std::vector<VkWriteDescriptorSet> writes(buffers.size());
    for (size_t i = 0; i < buffers.size(); ++i) {
      VkWriteDescriptorSet& write = writes[i];
      write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      write.dstSet = set;
      write.dstBinding = static_cast<uint32_t>(i);
      write.descriptorCount = 1;
      write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      write.pBufferInfo = &buffers[i];
    }
    owner_.dispatch->vkUpdateDescriptorSets(
        owner_.device, static_cast<uint32_t>(writes.size()), writes.data(), 0,
        nullptr);
  }

 private:
  DeviceOwner owner_;
  UniqueHandle<VkDescriptorPool, DeviceOwner, DescriptorPoolDeleter> pool_;
};

class Fence {
 public:
  explicit Fence(const Device& device, VkFenceCreateFlags flags = 0)
      : owner_(MakeDeviceOwner(device)) {
    VkFenceCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    info.flags = flags;
    VkFence handle = VK_NULL_HANDLE;
    VK_CHECK(
        owner_.dispatch->vkCreateFence(owner_.device, &info, nullptr, &handle));
    fence_ = UniqueHandle<VkFence, DeviceOwner, FenceDeleter>(handle, owner_);
  }
  ~Fence() = default;
  Fence(const Fence&) = delete;
  Fence& operator=(const Fence&) = delete;
  Fence(Fence&& other) noexcept
      : owner_(other.owner_), fence_(std::move(other.fence_)) {
    other.owner_ = DeviceOwner{};
  }
  Fence& operator=(Fence&& other) noexcept {
    if (this != &other) {
      fence_ = std::move(other.fence_);
      owner_ = other.owner_;
      other.owner_ = DeviceOwner{};
    }
    return *this;
  }
  VkFence Get() const { return fence_.Get(); }
  void Wait(uint64_t timeout = kDefaultWaitTimeoutNs) const {
    VkFence handle = fence_.Get();
    const VkResult result = owner_.dispatch->vkWaitForFences(
        owner_.device, 1, &handle, VK_TRUE, timeout);
    if (result == VK_TIMEOUT) {
      throw Exception("Timed out waiting for Vulkan fence.");
    }
    VK_CHECK(result);
  }
  void Reset() const {
    VkFence handle = fence_.Get();
    VK_CHECK(owner_.dispatch->vkResetFences(owner_.device, 1, &handle));
  }
  VkResult Status() const {
    return owner_.dispatch->vkGetFenceStatus(owner_.device, fence_.Get());
  }

 private:
  DeviceOwner owner_;
  UniqueHandle<VkFence, DeviceOwner, FenceDeleter> fence_;
};

class TimelineSemaphore {
 public:
  explicit TimelineSemaphore(const Device& device, uint64_t initial_value = 0)
      : owner_(MakeDeviceOwner(device)) {
    if (!device.HasTimelineSemaphore()) {
      throw Exception("Vulkan device does not support timeline semaphores.");
    }
    VkSemaphoreTypeCreateInfo type_info{};
    type_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
    type_info.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    type_info.initialValue = initial_value;
    VkSemaphoreCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    info.pNext = &type_info;
    VkSemaphore handle = VK_NULL_HANDLE;
    VK_CHECK(owner_.dispatch->vkCreateSemaphore(owner_.device, &info, nullptr,
                                                &handle));
    semaphore_ = UniqueHandle<VkSemaphore, DeviceOwner, SemaphoreDeleter>(
        handle, owner_);
  }
  ~TimelineSemaphore() = default;
  TimelineSemaphore(const TimelineSemaphore&) = delete;
  TimelineSemaphore& operator=(const TimelineSemaphore&) = delete;
  TimelineSemaphore(TimelineSemaphore&& other) noexcept
      : owner_(other.owner_), semaphore_(std::move(other.semaphore_)) {
    other.owner_ = DeviceOwner{};
  }
  TimelineSemaphore& operator=(TimelineSemaphore&& other) noexcept {
    if (this != &other) {
      semaphore_ = std::move(other.semaphore_);
      owner_ = other.owner_;
      other.owner_ = DeviceOwner{};
    }
    return *this;
  }
  VkSemaphore Get() const { return semaphore_.Get(); }
  uint64_t Value() const {
    uint64_t value = 0;
    VK_CHECK(owner_.dispatch->vkGetSemaphoreCounterValue(
        owner_.device, semaphore_.Get(), &value));
    return value;
  }
  void Signal(uint64_t value) const {
    VkSemaphoreSignalInfo info{};
    info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO;
    info.semaphore = semaphore_.Get();
    info.value = value;
    VK_CHECK(owner_.dispatch->vkSignalSemaphore(owner_.device, &info));
  }
  void Wait(uint64_t value, uint64_t timeout = kDefaultWaitTimeoutNs) const {
    VkSemaphore semaphore = semaphore_.Get();
    VkSemaphoreWaitInfo info{};
    info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
    info.semaphoreCount = 1;
    info.pSemaphores = &semaphore;
    info.pValues = &value;
    const VkResult result =
        owner_.dispatch->vkWaitSemaphores(owner_.device, &info, timeout);
    if (result == VK_TIMEOUT) {
      throw Exception("Timed out waiting for Vulkan timeline semaphore.");
    }
    VK_CHECK(result);
  }

 private:
  DeviceOwner owner_;
  UniqueHandle<VkSemaphore, DeviceOwner, SemaphoreDeleter> semaphore_;
};

class QueryPool {
 public:
  QueryPool(const Device& device, VkQueryType query_type, uint32_t query_count)
      : owner_(MakeDeviceOwner(device)), query_count_(query_count) {
    if (query_count == 0) {
      throw Exception("Vulkan query pool count must not be zero.");
    }
    VkQueryPoolCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    info.queryType = query_type;
    info.queryCount = query_count;
    VkQueryPool handle = VK_NULL_HANDLE;
    VK_CHECK(owner_.dispatch->vkCreateQueryPool(owner_.device, &info, nullptr,
                                                &handle));
    pool_ = UniqueHandle<VkQueryPool, DeviceOwner, QueryPoolDeleter>(handle,
                                                                     owner_);
  }
  ~QueryPool() = default;
  QueryPool(const QueryPool&) = delete;
  QueryPool& operator=(const QueryPool&) = delete;
  QueryPool(QueryPool&& other) noexcept
      : owner_(other.owner_),
        pool_(std::move(other.pool_)),
        query_count_(other.query_count_) {
    other.owner_ = DeviceOwner{};
    other.query_count_ = 0;
  }
  QueryPool& operator=(QueryPool&& other) noexcept {
    if (this != &other) {
      pool_ = std::move(other.pool_);
      owner_ = other.owner_;
      query_count_ = other.query_count_;
      other.owner_ = DeviceOwner{};
      other.query_count_ = 0;
    }
    return *this;
  }
  VkQueryPool Get() const noexcept { return pool_.Get(); }
  uint32_t Count() const noexcept { return query_count_; }

 private:
  DeviceOwner owner_;
  UniqueHandle<VkQueryPool, DeviceOwner, QueryPoolDeleter> pool_;
  uint32_t query_count_ = 0;
};

}  // namespace vulkan_backend
}  // namespace lczero
