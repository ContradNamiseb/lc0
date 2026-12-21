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

#include <cstdint>
#include <span>

#include "vulkan_buffer.h"
#include "vulkan_pipeline.h"

namespace lczero {
namespace vulkan_backend {

// Records compute dispatches into a primary command buffer. One descriptor set
// is allocated per dispatch from the slot's pool (reset per batch); a
// conservative compute->compute barrier follows every dispatch.
class CommandRecorder {
 public:
  CommandRecorder(VulkanContext& context, VkCommandBuffer command_buffer,
                  VkDescriptorPool descriptor_pool,
                  uint32_t required_subgroup_size);

  template <typename Push>
  void Dispatch(KernelId kernel, uint32_t grid_x, uint32_t grid_y,
                uint32_t grid_z, const Push& push,
                std::span<const BufferSlice> bindings) {
    static_assert(sizeof(Push) <= kPushConstantBytes);
    DispatchRaw(kernel, grid_x, grid_y, grid_z, &push, sizeof(Push), bindings);
  }

  void ComputeBarrier();

  void DispatchRaw(KernelId kernel, uint32_t grid_x, uint32_t grid_y,
                   uint32_t grid_z, const void* push, uint32_t push_size,
                   std::span<const BufferSlice> bindings);

 private:
  VulkanContext& context_;
  VkCommandBuffer command_buffer_ = VK_NULL_HANDLE;
  VkDescriptorPool descriptor_pool_ = VK_NULL_HANDLE;
  uint32_t required_subgroup_size_ = 0;
};

}  // namespace vulkan_backend
}  // namespace lczero
