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
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "vulkan_buffer.h"
#include "vulkan_pipeline.h"

namespace lczero {
namespace vulkan_backend {

// Flat pre-resolved Vulkan handle table owned by VulkanNetwork to eliminate
// per-dispatch mutex locks and hash lookups during command recording.
struct PipelineTable {
  std::array<VkPipeline, static_cast<size_t>(KernelId::kCount)> pipelines{};
  std::array<VkPipelineLayout, kMaxDescriptorBindings + 1> layouts{};
  std::array<VkDescriptorSetLayout, kMaxDescriptorBindings + 1> set_layouts{};
};

// Records compute dispatches into a primary command buffer. One descriptor set
// is allocated per dispatch from the slot's pool; a compute->compute barrier
// follows every dispatch unless omitted for independent branches.
class CommandRecorder {
 public:
  CommandRecorder(VulkanContext& context, VkCommandBuffer command_buffer,
                  VkDescriptorPool descriptor_pool,
                  uint32_t required_subgroup_size,
                  const PipelineTable* pipeline_table = nullptr);

  void EnableTimestamps(VkQueryPool query_pool, uint32_t capacity,
                        std::vector<KernelId>* recorded_kernels) {
    timestamp_pool_ = query_pool;
    timestamp_capacity_ = capacity;
    timestamp_cursor_ = 0;
    profiled_kernels_ = recorded_kernels;
    if (profiled_kernels_ != nullptr) profiled_kernels_->clear();
  }
  uint32_t TimestampCount() const noexcept { return timestamp_cursor_; }

  template <typename Push>
  void Dispatch(KernelId kernel, uint32_t grid_x, uint32_t grid_y,
                uint32_t grid_z, const Push& push,
                std::span<const BufferSlice> bindings,
                bool emit_barrier = true) {
    static_assert(sizeof(Push) <= kPushConstantBytes);
    DispatchRaw(kernel, grid_x, grid_y, grid_z, &push, sizeof(Push), bindings,
                emit_barrier);
  }

  void ComputeBarrier();

  void DispatchRaw(KernelId kernel, uint32_t grid_x, uint32_t grid_y,
                   uint32_t grid_z, const void* push, uint32_t push_size,
                   std::span<const BufferSlice> bindings,
                   bool emit_barrier = true);

 private:
  VulkanContext& context_;
  VkCommandBuffer command_buffer_ = VK_NULL_HANDLE;
  VkDescriptorPool descriptor_pool_ = VK_NULL_HANDLE;
  uint32_t required_subgroup_size_ = 0;
  const PipelineTable* pipeline_table_ = nullptr;
  VkPipeline last_pipeline_ = VK_NULL_HANDLE;
  VkQueryPool timestamp_pool_ = VK_NULL_HANDLE;
  uint32_t timestamp_capacity_ = 0;
  uint32_t timestamp_cursor_ = 0;
  std::vector<KernelId>* profiled_kernels_ = nullptr;
};

}  // namespace vulkan_backend
}  // namespace lczero
