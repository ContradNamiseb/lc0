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

#include "vulkan_context.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

#include "utils/logging.h"

namespace lczero {
namespace vulkan_backend {

namespace {

bool HasValidationLayer() {
  VulkanLoader& loader = VulkanLoader::Get();
  if (!loader.Loaded()) throw Exception(loader.Error());
  const std::vector<VkLayerProperties> layers =
      EnumerateVulkanArray<VkLayerProperties>(
          [&loader](uint32_t* count, VkLayerProperties* data) {
            return loader.vkEnumerateInstanceLayerProperties(count, data);
          });
  for (const VkLayerProperties& layer : layers) {
    if (std::strcmp(layer.layerName, "VK_LAYER_KHRONOS_validation") == 0) {
      return true;
    }
  }
  return false;
}

}  // namespace

class VulkanRuntime {
 public:
  VulkanContext& GetContext(int gpu_id, bool validation, bool verbose) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!instance_) {
      if (validation && !HasValidationLayer()) {
        throw Exception(
            "Validation layer VK_LAYER_KHRONOS_validation is not available "
            "(install Vulkan SDK/validation layers or omit validation=true).");
      }
      validation_ = validation;
      validation_decided_ = true;
      instance_ = std::make_unique<Instance>(validation_);
    } else if (validation_decided_ && validation != validation_) {
      CERR << "WARNING: validation option differs from the process-wide "
              "Vulkan decision; keeping validation="
           << (validation_ ? "true" : "false") << ".";
    }
    auto it = contexts_.find(gpu_id);
    if (it != contexts_.end()) return *it->second;
    std::unique_ptr<VulkanContext> context(
        new VulkanContext(*instance_, gpu_id, verbose));
    VulkanContext& ref = *context;
    contexts_.emplace(gpu_id, std::move(context));
    return ref;
  }

 private:
  std::mutex mutex_;
  std::unique_ptr<Instance> instance_;
  bool validation_decided_ = false;
  bool validation_ = false;
  std::unordered_map<int, std::unique_ptr<VulkanContext>> contexts_;
};

namespace {

VulkanRuntime& Runtime() {
  static VulkanRuntime* runtime = new VulkanRuntime();
  return *runtime;
}

}  // namespace

VulkanContext& VulkanContext::Get(int gpu_id, bool validation, bool verbose) {
  return Runtime().GetContext(gpu_id, validation, verbose);
}

namespace {

Device OpenDevice(const Instance& instance, int gpu_id) {
  const PhysicalDeviceInfo physical = PickPhysicalDevice(instance, gpu_id);
  return Device(instance, physical.physical_device, physical.queue_family,
                Device::Options{});
}

}  // namespace

VulkanContext::VulkanContext(const Instance& instance, int gpu_id, bool verbose)
    : gpu_id_(gpu_id), device_(OpenDevice(instance, gpu_id)) {
  const VkPhysicalDeviceProperties& props = device_.Properties();
  const VkPhysicalDeviceLimits& limits = props.limits;
  limits_.properties = limits;
  limits_.max_storage_buffer_range = limits.maxStorageBufferRange;
  if (limits_.max_storage_buffer_range == 0) {
    throw Exception("Vulkan device reports maxStorageBufferRange of zero.");
  }
  limits_.arena_alignment =
      std::max<uint64_t>(64, limits.minStorageBufferOffsetAlignment);
  if ((limits_.arena_alignment & (limits_.arena_alignment - 1)) != 0) {
    throw Exception(
        "Vulkan storage-buffer offset alignment is not a power of "
        "two.");
  }
  limits_.max_push_constants = limits.maxPushConstantsSize;
  if (limits_.max_push_constants < kPushConstantBytes) {
    throw Exception("Device supports only " +
                    std::to_string(limits_.max_push_constants) +
                    " push-constant bytes; Vulkan backend needs " +
                    std::to_string(kPushConstantBytes) + ".");
  }
  limits_.max_storage_buffers_per_stage =
      limits.maxPerStageDescriptorStorageBuffers;
  limits_.max_storage_buffers_per_set = limits.maxDescriptorSetStorageBuffers;
  if (limits_.max_storage_buffers_per_stage < kMaxDescriptorBindings ||
      limits_.max_storage_buffers_per_set < kMaxDescriptorBindings) {
    throw Exception("Device supports only " +
                    std::to_string(limits_.max_storage_buffers_per_stage) +
                    " storage buffers per stage (" +
                    std::to_string(limits_.max_storage_buffers_per_set) +
                    " per set); Vulkan backend kernels need " +
                    std::to_string(kMaxDescriptorBindings) + ".");
  }

  VkPhysicalDeviceSubgroupProperties subgroup_props{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
  VkPhysicalDeviceMaintenance3Properties maint3_props{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES};
  VkPhysicalDeviceMaintenance4Properties maint4_props{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_PROPERTIES};
  subgroup_props.pNext = &maint3_props;
  if (device_.HasMaintenance4()) {
    maint3_props.pNext = &maint4_props;
  }
  VkPhysicalDeviceProperties2 props2{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
  props2.pNext = &subgroup_props;
  instance.Dispatch().vkGetPhysicalDeviceProperties2(
      device_.PhysicalDeviceHandle(), &props2);

  // Derive maxArenaRange automatically from the GPU's reported storage-buffer,
  // memory-allocation, and buffer-size limits, capped to kMaxArenaRange (2 GiB
  // minus alignment) and aligned down to arena_alignment.
  uint64_t arena_cap =
      std::min<uint64_t>(limits_.max_storage_buffer_range, kMaxArenaRange);
  if (maint3_props.maxMemoryAllocationSize > 0) {
    arena_cap =
        std::min<uint64_t>(arena_cap, maint3_props.maxMemoryAllocationSize);
  }
  if (device_.HasMaintenance4() && maint4_props.maxBufferSize > 0) {
    arena_cap = std::min<uint64_t>(arena_cap, maint4_props.maxBufferSize);
  }
  limits_.max_arena_range = arena_cap & ~(limits_.arena_alignment - 1);
  if (limits_.max_arena_range == 0) {
    throw Exception("Vulkan arena range limit is zero.");
  }
  limits_.subgroup_size = subgroup_props.subgroupSize;
  limits_.subgroup_supported_operations = subgroup_props.supportedOperations;
  limits_.max_compute_workgroup_subgroups =
      device_.MaxComputeWorkgroupSubgroups();
  limits_.has_subgroup_size_control = device_.HasSubgroupSizeControl();
  limits_.has_compute_full_subgroups = device_.HasComputeFullSubgroups();
  const bool can_provide_supported_sg =
      IsSupportedSubgroupSize(limits_.subgroup_size) ||
      (limits_.has_subgroup_size_control &&
       (device_.RequiredSubgroupSizeStages() & VK_SHADER_STAGE_COMPUTE_BIT) !=
           0 &&
       ((8u >= device_.MinSubgroupSize() && 8u <= device_.MaxSubgroupSize()) ||
        (16u >= device_.MinSubgroupSize() &&
         16u <= device_.MaxSubgroupSize()) ||
        (32u >= device_.MinSubgroupSize() &&
         32u <= device_.MaxSubgroupSize()) ||
        (64u >= device_.MinSubgroupSize() &&
         64u <= device_.MaxSubgroupSize())));
  limits_.has_subgroup_arithmetic =
      (subgroup_props.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0 &&
      (subgroup_props.supportedOperations &
       VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0 &&
      can_provide_supported_sg;
  limits_.has_shader_float16 = device_.HasShaderFloat16();
  limits_.has_storage_buffer_16bit = device_.HasStorageBuffer16BitAccess();
  limits_.has_integer_dot_product = device_.HasIntegerDotProduct();
  limits_.timestamp_valid_bits = device_.TimestampValidBits();
  limits_.timestamp_period = device_.TimestampPeriod();
  limits_.required_subgroup_size_stages = device_.RequiredSubgroupSizeStages();

  pipeline_cache_ = std::make_unique<PipelineCache>(device_);

  if (verbose) {
    CERR << "Vulkan GPU " << gpu_id_ << ": " << props.deviceName;
    CERR << "Vulkan API " << VK_API_VERSION_MAJOR(props.apiVersion) << "."
         << VK_API_VERSION_MINOR(props.apiVersion) << "."
         << VK_API_VERSION_PATCH(props.apiVersion) << ", driver "
         << props.driverVersion;
    CERR << "Vulkan limits: maxStorageBufferRange="
         << limits_.max_storage_buffer_range
         << ", maxArenaRange=" << limits_.max_arena_range
         << ", maxComputeSharedMemorySize=" << limits.maxComputeSharedMemorySize
         << ", maxComputeWorkGroupInvocations="
         << limits.maxComputeWorkGroupInvocations
         << ", subgroupSize=" << limits_.subgroup_size
         << ", subgroupArithmetic="
         << (limits_.has_subgroup_arithmetic ? "true" : "false")
         << ", maxComputeWorkgroupSubgroups="
         << limits_.max_compute_workgroup_subgroups << ", subgroupSizeControl="
         << (limits_.has_subgroup_size_control ? "true" : "false")
         << ", sync2=" << (device_.HasSynchronization2() ? "true" : "false")
         << ", nativeFp16=" << (HasNativeFp16() ? "true" : "false");
  }
}

KernelId VulkanContext::ResolveKernel(KernelId kernel) const {
  if (limits_.has_subgroup_arithmetic) return kernel;
  switch (kernel) {
    case KernelId::kHeadsWdlMlh:
      return KernelId::kHeadsWdlMlhNoSg;
    case KernelId::kHeadsWdlMlhF32:
      return KernelId::kHeadsWdlMlhF32NoSg;
    case KernelId::kLayernorm:
    case KernelId::kLayernormF16:
      return KernelId::kLayernormNoSg;
    case KernelId::kLayernormF32:
    case KernelId::kLayernormF32Fast:
      return KernelId::kLayernormF32NoSg;
    case KernelId::kAttnQkSoftmax:
      return KernelId::kAttnQkSoftmaxNoSg;
    case KernelId::kAttnQkSoftmaxF32:
      return KernelId::kAttnQkSoftmaxF32NoSg;
    default:
      return kernel;
  }
}

uint32_t VulkanContext::ResolveSubgroupSize(
    uint32_t requested_subgroup_size) const {
  const uint32_t effective_size = requested_subgroup_size == 0
                                      ? limits_.subgroup_size
                                      : requested_subgroup_size;
  if (!IsSupportedSubgroupSize(effective_size)) {
    throw Exception("Device cannot provide a subgroup size of " +
                    std::to_string(effective_size) + ".");
  }
  // Only a fixed-size device guarantees an implicit pipeline subgroup size.
  // Variable-size devices must pin the requested/default size explicitly so
  // the actual gl_SubgroupSize matches the host grids.
  if (effective_size == limits_.subgroup_size &&
      device_.MinSubgroupSize() == device_.MaxSubgroupSize()) {
    return 0;
  }
  if (limits_.has_subgroup_size_control &&
      (limits_.required_subgroup_size_stages & VK_SHADER_STAGE_COMPUTE_BIT) !=
          0 &&
      effective_size >= device_.MinSubgroupSize() &&
      effective_size <= device_.MaxSubgroupSize()) {
    return effective_size;
  }
  throw Exception("Device cannot provide a subgroup size of " +
                  std::to_string(effective_size) + ".");
}

void VulkanContext::ValidateKernel(KernelId kernel,
                                   uint32_t required_subgroup_size) const {
  const ShaderInfo& info = GetShaderInfo(kernel);
  if (info.requires_fp16 && !HasNativeFp16()) {
    throw Exception(
        "Device does not support native FP16 compute/storage "
        "required by kernel " +
        std::string(info.name) + ".");
  }
  const VkPhysicalDeviceLimits& limits = limits_.properties;
  if (info.shared_bytes > limits.maxComputeSharedMemorySize) {
    throw Exception("Device supports only " +
                    std::to_string(limits.maxComputeSharedMemorySize) +
                    " compute shared memory bytes per workgroup; kernel " +
                    info.name + " needs " + std::to_string(info.shared_bytes) +
                    ".");
  }
  if (info.local_size_x == 0 ||
      info.local_size_x > limits.maxComputeWorkGroupInvocations ||
      info.local_size_x > limits.maxComputeWorkGroupSize[0]) {
    throw Exception("Device supports only " +
                    std::to_string(limits.maxComputeWorkGroupInvocations) +
                    " compute invocations per workgroup; kernel " + info.name +
                    " needs " + std::to_string(info.local_size_x) + ".");
  }
  if (info.binding_count > limits_.max_storage_buffers_per_stage ||
      info.binding_count > limits_.max_storage_buffers_per_set) {
    throw Exception("Device supports only " +
                    std::to_string(limits_.max_storage_buffers_per_stage) +
                    " storage buffers per stage; kernel " + info.name +
                    " needs " + std::to_string(info.binding_count) + ".");
  }
  if (info.uses_subgroups && !limits_.has_subgroup_arithmetic) {
    throw Exception(
        "Kernel " + std::string(info.name) +
        " requires Vulkan compute subgroup arithmetic (subgroupSize=" +
        std::to_string(limits_.subgroup_size) +
        "); device does not support it.");
  }
  if (required_subgroup_size == 0) {
    if (info.uses_subgroups &&
        !IsSupportedSubgroupSize(limits_.subgroup_size)) {
      throw Exception(
          "Device cannot provide a supported default subgroup "
          "size (got " +
          std::to_string(limits_.subgroup_size) + ").");
    }
    if (info.uses_subgroups &&
        device_.MinSubgroupSize() != device_.MaxSubgroupSize()) {
      throw Exception(
          "Kernel " + std::string(info.name) +
          " uses subgroups; a device with variable subgroup size requires an "
          "explicit subgroup size.");
    }
  } else {
    if (!IsSupportedSubgroupSize(required_subgroup_size)) {
      throw Exception("Device cannot provide a subgroup size of " +
                      std::to_string(required_subgroup_size) + ".");
    }
    if (!limits_.has_subgroup_size_control ||
        (limits_.required_subgroup_size_stages & VK_SHADER_STAGE_COMPUTE_BIT) ==
            0 ||
        required_subgroup_size < device_.MinSubgroupSize() ||
        required_subgroup_size > device_.MaxSubgroupSize()) {
      throw Exception("Device cannot provide a subgroup size of " +
                      std::to_string(required_subgroup_size) + ".");
    }
  }
  const uint32_t active_subgroup_size = required_subgroup_size != 0
                                            ? required_subgroup_size
                                            : limits_.subgroup_size;
  if (info.uses_subgroups && limits_.max_compute_workgroup_subgroups != 0 &&
      static_cast<uint64_t>(info.local_size_x) >
          static_cast<uint64_t>(active_subgroup_size) *
              limits_.max_compute_workgroup_subgroups) {
    throw Exception(
        "Kernel " + std::string(info.name) + " local size " +
        std::to_string(info.local_size_x) + " exceeds subgroup size " +
        std::to_string(active_subgroup_size) +
        " times maxComputeWorkgroupSubgroups " +
        std::to_string(limits_.max_compute_workgroup_subgroups) + ".");
  }
  if (required_subgroup_size != 0 && info.uses_subgroups &&
      (info.local_size_x % required_subgroup_size) == 0 &&
      !limits_.has_compute_full_subgroups) {
    throw Exception(
        "Device does not enable computeFullSubgroups feature required by "
        "kernel " +
        std::string(info.name) + ".");
  }
  if (required_subgroup_size != 0 &&
      required_subgroup_size > info.local_size_x) {
    throw Exception(
        "Required subgroup size " + std::to_string(required_subgroup_size) +
        " exceeds kernel local size " + std::to_string(info.local_size_x) +
        " for kernel " + info.name + ".");
  }
}

VkDescriptorSetLayout VulkanContext::GetDescriptorSetLayoutLocked(
    uint32_t num_bindings) {
  if (num_bindings == 0 || num_bindings > kMaxDescriptorBindings) {
    throw Exception("Unsupported Vulkan descriptor binding count: " +
                    std::to_string(num_bindings) + ".");
  }
  auto& slot = descriptor_set_layouts_[num_bindings - 1];
  if (slot == nullptr) {
    std::vector<VkDescriptorSetLayoutBinding> bindings(num_bindings);
    for (uint32_t i = 0; i < num_bindings; ++i) {
      bindings[i].binding = i;
      bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      bindings[i].descriptorCount = 1;
      bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
      bindings[i].pImmutableSamplers = nullptr;
    }
    slot = std::make_unique<DescriptorSetLayout>(device_, bindings);
  }
  return slot->Get();
}

VkPipelineLayout VulkanContext::GetPipelineLayoutLocked(uint32_t num_bindings) {
  if (num_bindings == 0 || num_bindings > kMaxDescriptorBindings) {
    throw Exception("Unsupported Vulkan descriptor binding count: " +
                    std::to_string(num_bindings) + ".");
  }
  auto& slot = pipeline_layouts_[num_bindings - 1];
  if (slot == nullptr) {
    auto& layout_slot = descriptor_set_layouts_[num_bindings - 1];
    if (layout_slot == nullptr) {
      GetDescriptorSetLayoutLocked(num_bindings);
    }
    const std::vector<VkPushConstantRange> ranges = {
        {VK_SHADER_STAGE_COMPUTE_BIT, 0, kPushConstantBytes}};
    slot = std::make_unique<PipelineLayout>(device_, *layout_slot, ranges);
  }
  return slot->Get();
}

VkDescriptorSetLayout VulkanContext::GetDescriptorSetLayout(
    uint32_t num_bindings) {
  std::lock_guard<std::mutex> lock(pipeline_mutex_);
  return GetDescriptorSetLayoutLocked(num_bindings);
}

VkPipelineLayout VulkanContext::GetPipelineLayout(uint32_t num_bindings) {
  std::lock_guard<std::mutex> lock(pipeline_mutex_);
  return GetPipelineLayoutLocked(num_bindings);
}

VkPipeline VulkanContext::GetPipeline(KernelId kernel,
                                      uint32_t required_subgroup_size) {
  std::lock_guard<std::mutex> lock(pipeline_mutex_);
  EnsureNotPoisoned();
  ValidateKernel(kernel, required_subgroup_size);
  const PipelineKey key{kernel, required_subgroup_size};
  auto it = pipelines_.find(key);
  if (it != pipelines_.end()) return it->second->Get();
  const ShaderInfo& info = GetShaderInfo(kernel);
  if (info.requires_fp16 && !HasNativeFp16()) {
    throw Exception(
        "Device does not support native FP16 compute/storage "
        "required by kernel " +
        std::string(info.name) + ".");
  }
  const VkPipelineLayout layout = GetPipelineLayoutLocked(info.binding_count);
  ShaderModule module(device_, info.spirv, info.word_count);
  // Subgroup kernels strictly require pinning the resolved subgroup size when
  // explicit (and REQUIRE_FULL_SUBGROUPS_BIT). Non-subgroup fast-path kernels
  // with pin_subgroup_size=true opportunistically pin requiredSubgroupSize as
  // a SIMD-width hint (e.g. SG=16 on Intel) whenever device subgroup-size
  // control and VUID-02756 bounds allow it, degrading cleanly to 0 otherwise
  // without requiring computeFullSubgroups.
  const bool can_pin_subgroup_size =
      required_subgroup_size != 0 && limits_.has_subgroup_size_control &&
      (limits_.required_subgroup_size_stages & VK_SHADER_STAGE_COMPUTE_BIT) !=
          0 &&
      required_subgroup_size >= device_.MinSubgroupSize() &&
      required_subgroup_size <= device_.MaxSubgroupSize() &&
      required_subgroup_size <= info.local_size_x &&
      (limits_.max_compute_workgroup_subgroups == 0 ||
       static_cast<uint64_t>(info.local_size_x) <=
           static_cast<uint64_t>(required_subgroup_size) *
               limits_.max_compute_workgroup_subgroups);
  const uint32_t pipeline_required_subgroup_size =
      info.uses_subgroups ? required_subgroup_size
                          : ((info.pin_subgroup_size && can_pin_subgroup_size)
                                 ? required_subgroup_size
                                 : 0u);
  const uint32_t active_subgroup_size = pipeline_required_subgroup_size != 0
                                            ? pipeline_required_subgroup_size
                                            : limits_.subgroup_size;
  const bool require_full_subgroups =
      info.uses_subgroups && active_subgroup_size != 0 &&
      (info.local_size_x % active_subgroup_size) == 0;
  auto pipeline = std::make_unique<Pipeline>(
      device_, layout, pipeline_cache_->Get(), module, "main",
      std::vector<VkSpecializationMapEntry>{}, nullptr, 0,
      pipeline_required_subgroup_size, require_full_subgroups);
  const VkPipeline handle = pipeline->Get();
  pipelines_.emplace(key, std::move(pipeline));
  return handle;
}

void VulkanContext::LoadPipelineCache(const std::string& path) {
  if (path.empty()) return;
  std::lock_guard<std::mutex> lock(pipeline_mutex_);
  EnsureNotPoisoned();
  std::error_code canonical_error;
  const std::filesystem::path canonical = std::filesystem::weakly_canonical(
      std::filesystem::path(path), canonical_error);
  const std::string cache_key = canonical_error ? path : canonical.string();
  if (loaded_pipeline_cache_paths_.contains(cache_key)) return;
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file) return;
  const std::streamoff file_size = file.tellg();
  if (file_size <= 0) return;
  if (static_cast<uint64_t>(file_size) > kMaxPipelineCacheFileSize) {
    CERR << "WARNING: ignoring oversized Vulkan pipeline cache file '" << path
         << "' (" << file_size << " bytes).";
    return;
  }
  std::vector<char> data(static_cast<size_t>(file_size));
  file.seekg(0, std::ios::beg);
  if (!file.read(data.data(), static_cast<std::streamsize>(data.size()))) {
    CERR << "WARNING: failed to read Vulkan pipeline cache file '" << path
         << "'.";
    return;
  }
  if (data.size() < 32) {
    CERR << "WARNING: ignoring corrupt/truncated Vulkan pipeline cache file '"
         << path << "' (" << data.size() << " bytes).";
    return;
  }
  loaded_pipeline_cache_paths_.insert(cache_key);
  // Corrupt payload bytes are tolerated by vkCreatePipelineCache (it creates
  // an empty cache). Any actual Vulkan error here is an allocation or device
  // failure: poison the context and propagate instead of treating it as a
  // corrupt cache.
  try {
    PipelineCache loaded(device_, data.data(), data.size());
    const VkResult merge = pipeline_cache_->Merge(loaded);
    if (merge != VK_SUCCESS) {
      CheckVk(merge, "vkMergePipelineCaches", __FILE__, __LINE__);
    }
  } catch (...) {
    MarkPoisoned();
    throw;
  }
}

namespace {

uint64_t CurrentProcessId() {
#if defined(_WIN32)
  return static_cast<uint64_t>(GetCurrentProcessId());
#else
  return static_cast<uint64_t>(getpid());
#endif
}

}  // namespace

void VulkanContext::SavePipelineCache(const std::string& path) noexcept {
  if (path.empty()) return;
  try {
    std::vector<char> data;
    {
      std::lock_guard<std::mutex> lock(pipeline_mutex_);
      if (IsPoisoned() || pipeline_cache_ == nullptr) return;

      size_t data_size = 0;
      VkResult result = pipeline_cache_->GetData(&data_size, nullptr);
      if (result != VK_SUCCESS) {
        CERR << "WARNING: vkGetPipelineCacheData failed ("
             << VkResultName(result) << "); not saving Vulkan pipeline cache '"
             << path << "'.";
        return;
      }
      if (data_size == 0) return;
      if (static_cast<uint64_t>(data_size) > kMaxPipelineCacheFileSize) {
        CERR << "WARNING: Vulkan pipeline cache for '" << path << "' is "
             << data_size << " bytes, exceeding the "
             << kMaxPipelineCacheFileSize << " byte limit; not saving.";
        return;
      }

      bool complete = false;
      for (int attempt = 0; attempt < 4; ++attempt) {
        if (data_size == 0 ||
            static_cast<uint64_t>(data_size) > kMaxPipelineCacheFileSize) {
          CERR << "WARNING: Vulkan pipeline cache size grew past the "
               << kMaxPipelineCacheFileSize << " byte limit while saving '"
               << path << "'; not saving.";
          return;
        }
        data.resize(data_size);
        size_t written = data_size;
        result = pipeline_cache_->GetData(&written, data.data());
        if (result == VK_SUCCESS) {
          if (written > data.size()) {
            CERR << "WARNING: vkGetPipelineCacheData reported more bytes ("
                 << written << ") than requested (" << data.size()
                 << ") while saving '" << path << "'; not saving.";
            return;
          }
          data.resize(written);
          complete = true;
          break;
        }
        if (result == VK_INCOMPLETE) {
          // Per the Vulkan spec, *pDataSize on VK_INCOMPLETE is the number of
          // bytes written, not the new total size: query the size again.
          size_t new_size = 0;
          const VkResult query = pipeline_cache_->GetData(&new_size, nullptr);
          if (query != VK_SUCCESS) {
            CERR << "WARNING: vkGetPipelineCacheData size query failed ("
                 << VkResultName(query)
                 << "); not saving Vulkan pipeline "
                    "cache '"
                 << path << "'.";
            return;
          }
          if (new_size == 0 ||
              static_cast<uint64_t>(new_size) > kMaxPipelineCacheFileSize) {
            CERR << "WARNING: Vulkan pipeline cache size " << new_size
                 << " bytes is invalid or exceeds the "
                 << kMaxPipelineCacheFileSize << " byte limit while saving '"
                 << path << "'; not saving.";
            return;
          }
          data_size = new_size;
          continue;
        }
        CERR << "WARNING: vkGetPipelineCacheData failed ("
             << VkResultName(result) << "); not saving Vulkan pipeline cache '"
             << path << "'.";
        return;
      }
      if (!complete || data.empty()) {
        CERR << "WARNING: vkGetPipelineCacheData did not return a complete "
                "cache for '"
             << path << "'; not saving.";
        return;
      }
    }

    // Disk I/O happens outside pipeline_mutex_.
    const std::filesystem::path target(path);
    if (!target.has_filename()) {
      CERR << "WARNING: invalid Vulkan pipeline cache path '" << path
           << "' (missing file name); not saving.";
      return;
    }
    std::error_code status_error;
    if (std::filesystem::is_directory(target, status_error)) {
      CERR << "WARNING: Vulkan pipeline cache path '" << path
           << "' is a directory; not saving.";
      return;
    }
    status_error.clear();

    static std::atomic<uint64_t> temp_counter{0};
    const std::filesystem::path parent = target.parent_path();
    const std::string temp_name =
        target.filename().string() + ".tmp." +
        std::to_string(CurrentProcessId()) + "." +
        std::to_string(temp_counter.fetch_add(1, std::memory_order_relaxed));
    const std::filesystem::path temp = parent / temp_name;
    {
      std::ofstream out(temp, std::ios::binary | std::ios::trunc);
      if (!out) {
        CERR << "WARNING: cannot open Vulkan pipeline cache temporary file '"
             << temp.string() << "' for writing.";
        return;
      }
      out.write(data.data(), static_cast<std::streamsize>(data.size()));
      out.flush();
      out.close();
      if (!out) {
        std::error_code remove_error;
        std::filesystem::remove(temp, remove_error);
        CERR << "WARNING: failed to write Vulkan pipeline cache temporary "
                "file '"
             << temp.string() << "'.";
        return;
      }
    }
#if defined(_WIN32)
    if (!MoveFileExW(temp.c_str(), target.c_str(), MOVEFILE_REPLACE_EXISTING)) {
      const DWORD error = GetLastError();
      std::error_code remove_error;
      std::filesystem::remove(temp, remove_error);
      CERR << "WARNING: failed to replace Vulkan pipeline cache '" << path
           << "' (GetLastError=" << error << ").";
    }
#else
    if (std::rename(temp.c_str(), target.c_str()) != 0) {
      const int error = errno;
      std::error_code remove_error;
      std::filesystem::remove(temp, remove_error);
      CERR << "WARNING: failed to replace Vulkan pipeline cache '" << path
           << "' (" << std::strerror(error) << ").";
    }
#endif
  } catch (...) {
    try {
      CERR << "WARNING: failed to save Vulkan pipeline cache '" << path << "'.";
    } catch (...) {
    }
  }
}

void VulkanContext::EnsureNotPoisoned() const {
  if (poisoned_.load(std::memory_order_acquire)) {
    throw Exception(
        "Vulkan context is poisoned after a previous GPU timeout or device "
        "loss; restart the process.");
  }
}

void VulkanContext::SubmitLocked(VkSubmitInfo* submit_info, VkFence fence,
                                 bool* submitted_out) {
  EnsureNotPoisoned();
  const VkResult result =
      device_.Dispatch().vkQueueSubmit(Queue(), 1, submit_info, fence);
  if (result == VK_SUCCESS || result == VK_ERROR_DEVICE_LOST) {
    if (submitted_out != nullptr) *submitted_out = true;
  }
  if (result != VK_SUCCESS) {
    if (result == VK_ERROR_DEVICE_LOST) MarkPoisoned();
    CheckVk(result, "vkQueueSubmit", __FILE__, __LINE__);
  }
}

void VulkanContext::WaitFence(VkFence fence, uint64_t timeout_ns) const {
  const VkResult result = device_.Dispatch().vkWaitForFences(
      DeviceHandle(), 1, &fence, VK_TRUE, timeout_ns);
  if (result == VK_TIMEOUT) {
    MarkPoisoned();
    throw Exception("Vulkan GPU did not complete within " +
                    std::to_string(timeout_ns / 1000000ULL) +
                    " ms; possible driver hang/TDR.");
  }
  if (result != VK_SUCCESS) {
    MarkPoisoned();
    CheckVk(result, "vkWaitForFences", __FILE__, __LINE__);
  }
}

}  // namespace vulkan_backend
}  // namespace lczero
