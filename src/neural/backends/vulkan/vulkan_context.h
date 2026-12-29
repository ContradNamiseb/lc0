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

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>

#include "vulkan_pipeline.h"

namespace lczero {
namespace vulkan_backend {

constexpr uint32_t kPushConstantBytes = 64;
constexpr uint32_t kMaxDescriptorBindings = 8;
constexpr uint64_t kMaxPipelineCacheFileSize = 64ull * 1024 * 1024;

struct Limits {
  VkPhysicalDeviceLimits properties{};
  uint64_t max_storage_buffer_range = 0;
  uint64_t max_arena_range = 0;
  uint64_t arena_alignment = 64;
  uint32_t max_push_constants = 0;
  uint32_t max_storage_buffers_per_stage = 0;
  uint32_t max_storage_buffers_per_set = 0;
  uint32_t subgroup_size = 0;
  uint32_t max_compute_workgroup_subgroups = 0;
  VkSubgroupFeatureFlags subgroup_supported_operations = 0;
  bool has_subgroup_arithmetic = false;
  bool has_subgroup_size_control = false;
  bool has_compute_full_subgroups = false;
  bool has_shader_float16 = false;
  bool has_storage_buffer_16bit = false;
  bool has_integer_dot_product = false;
  uint32_t timestamp_valid_bits = 0;
  float timestamp_period = 0.0f;
  VkShaderStageFlags required_subgroup_size_stages = 0;
};

// One Vulkan device per physical GPU, owned for the process lifetime by
// VulkanRuntime. Thread-safe for pipeline/layout creation and submit locking.
class VulkanContext {
 public:
  static VulkanContext& Get(int gpu_id, bool validation = false,
                            bool verbose = false);

  VulkanContext(const VulkanContext&) = delete;
  VulkanContext& operator=(const VulkanContext&) = delete;
  VulkanContext(VulkanContext&&) = delete;
  VulkanContext& operator=(VulkanContext&&) = delete;

  int GpuId() const { return gpu_id_; }
  VkDevice DeviceHandle() const { return device_.Get(); }
  const Device& DeviceInfo() const { return device_; }
  const DeviceDispatch& Dispatch() const { return device_.Dispatch(); }
  VkQueue Queue() const { return device_.Queue(); }
  uint32_t QueueFamily() const { return device_.QueueFamily(); }
  const VkPhysicalDeviceProperties& Properties() const {
    return device_.Properties();
  }
  const Limits& LimitsInfo() const { return limits_; }
  uint64_t MaxStorageBufferRange() const {
    return limits_.max_storage_buffer_range;
  }
  uint64_t MaxArenaRange() const { return limits_.max_arena_range; }
  uint64_t ArenaAlignment() const { return limits_.arena_alignment; }
  uint32_t SubgroupSize() const { return limits_.subgroup_size; }
  bool HasSubgroupArithmetic() const { return limits_.has_subgroup_arithmetic; }
  KernelId ResolveKernel(KernelId kernel) const;
  bool HasNativeFp16() const {
    return limits_.has_shader_float16 && limits_.has_storage_buffer_16bit;
  }
  bool HasIntegerDotProduct() const { return limits_.has_integer_dot_product; }
  uint32_t TimestampValidBits() const { return limits_.timestamp_valid_bits; }
  float TimestampPeriod() const { return limits_.timestamp_period; }

  // Returns the VkPipelineShaderStageRequiredSubgroupSizeCreateInfo value
  // (requested size when subgroupSizeControl is available and supports it,
  // 0 when the device's fixed subgroup size already equals the request).
  uint32_t ResolveSubgroupSize(uint32_t requested_subgroup_size) const;
  void ValidateKernel(KernelId kernel, uint32_t required_subgroup_size) const;
  VkPipeline GetPipeline(KernelId kernel, uint32_t required_subgroup_size);

  VkDescriptorSetLayout GetDescriptorSetLayout(uint32_t num_bindings);
  VkPipelineLayout GetPipelineLayout(uint32_t num_bindings);
  void LoadPipelineCache(const std::string& path);
  // Best-effort atomic save of the device pipeline cache. Never throws; warns
  // and leaves the destination untouched on failure. Skips poisoned contexts.
  void SavePipelineCache(const std::string& path) noexcept;

  std::mutex& QueueMutex() { return queue_mutex_; }
  void MarkPoisoned() const {
    poisoned_.store(true, std::memory_order_release);
  }
  bool IsPoisoned() const { return poisoned_.load(std::memory_order_acquire); }
  void EnsureNotPoisoned() const;

  // Must be called with QueueMutex held, or by the owner of all in-flight
  // fences after it has waited for them. When submit_info is actually queued,
  // *submitted_out is set to true if vkQueueSubmit was invoked and returned
  // VK_SUCCESS or VK_ERROR_DEVICE_LOST (so the caller keeps in-flight
  // resources alive); it is left unchanged for pre-submit or other failures.
  void SubmitLocked(VkSubmitInfo* submit_info, VkFence fence,
                    bool* submitted_out = nullptr);
  void WaitFence(VkFence fence, uint64_t timeout_ns) const;

 private:
  friend class VulkanRuntime;
  VulkanContext(const Instance& instance, int gpu_id, bool verbose);

  VkDescriptorSetLayout GetDescriptorSetLayoutLocked(uint32_t num_bindings);
  VkPipelineLayout GetPipelineLayoutLocked(uint32_t num_bindings);

  int gpu_id_ = 0;
  Device device_;
  Limits limits_;
  mutable std::mutex pipeline_mutex_;
  std::array<std::unique_ptr<DescriptorSetLayout>, kMaxDescriptorBindings>
      descriptor_set_layouts_;
  std::array<std::unique_ptr<PipelineLayout>, kMaxDescriptorBindings>
      pipeline_layouts_;
  std::unique_ptr<PipelineCache> pipeline_cache_;
  std::unordered_set<std::string> loaded_pipeline_cache_paths_;
  std::unordered_map<PipelineKey, std::unique_ptr<Pipeline>, PipelineKeyHash>
      pipelines_;
  std::mutex queue_mutex_;
  mutable std::atomic<bool> poisoned_{false};
};

}  // namespace vulkan_backend
}  // namespace lczero
