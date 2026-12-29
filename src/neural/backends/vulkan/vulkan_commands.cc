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

#include "vulkan_commands.h"

#include <array>
#include <string>

namespace lczero {
namespace vulkan_backend {

CommandRecorder::CommandRecorder(VulkanContext& context,
                                 VkCommandBuffer command_buffer,
                                 VkDescriptorPool descriptor_pool,
                                 uint32_t required_subgroup_size,
                                 const PipelineTable* pipeline_table)
    : context_(context),
      command_buffer_(command_buffer),
      descriptor_pool_(descriptor_pool),
      required_subgroup_size_(required_subgroup_size),
      pipeline_table_(pipeline_table) {}

void CommandRecorder::ComputeBarrier() {
  if (command_buffer_ == VK_NULL_HANDLE) {
    throw Exception(
        "Cannot record a Vulkan barrier without a command "
        "buffer.");
  }
  if (context_.DeviceInfo().HasSynchronization2()) {
    VkMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    barrier.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    barrier.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    barrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    barrier.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dependency.memoryBarrierCount = 1;
    dependency.pMemoryBarriers = &barrier;
    context_.Dispatch().vkCmdPipelineBarrier2(command_buffer_, &dependency);
  } else {
    VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask =
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    context_.Dispatch().vkCmdPipelineBarrier(
        command_buffer_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier, 0, nullptr, 0,
        nullptr);
  }
}

void CommandRecorder::DispatchRaw(KernelId kernel, uint32_t grid_x,
                                  uint32_t grid_y, uint32_t grid_z,
                                  const void* push, uint32_t push_size,
                                  std::span<const BufferSlice> bindings,
                                  bool emit_barrier) {
  context_.EnsureNotPoisoned();
  kernel = context_.ResolveKernel(kernel);
  if (command_buffer_ == VK_NULL_HANDLE || descriptor_pool_ == VK_NULL_HANDLE) {
    throw Exception(
        "Cannot record a Vulkan dispatch without command buffer "
        "and descriptor pool.");
  }
  const ShaderInfo& info = GetShaderInfo(kernel);
  const size_t kernel_idx = static_cast<size_t>(kernel);
  const bool fast_cached =
      pipeline_table_ != nullptr &&
      kernel_idx < pipeline_table_->pipelines.size() &&
      pipeline_table_->pipelines[kernel_idx] != VK_NULL_HANDLE;
  if (!fast_cached) {
    context_.ValidateKernel(kernel, required_subgroup_size_);
  }
  if (push == nullptr || push_size == 0 || push_size > kPushConstantBytes) {
    throw Exception("Invalid Vulkan push-constant block for kernel " +
                    std::string(info.name) + ".");
  }
  const VkPhysicalDeviceLimits& limits =
      context_.DeviceInfo().Properties().limits;
  if (grid_x == 0 || grid_y == 0 || grid_z == 0) {
    throw Exception("Vulkan dispatch grid must not be zero for kernel " +
                    std::string(info.name) + ".");
  }
  if (grid_x > limits.maxComputeWorkGroupCount[0] ||
      grid_y > limits.maxComputeWorkGroupCount[1] ||
      grid_z > limits.maxComputeWorkGroupCount[2]) {
    throw Exception("Vulkan dispatch grid exceeds device limits for kernel " +
                    std::string(info.name) + ".");
  }
  if (bindings.empty() || bindings.size() != info.binding_count) {
    throw Exception("Kernel " + std::string(info.name) + " expects " +
                    std::to_string(info.binding_count) + " bindings, got " +
                    std::to_string(bindings.size()) + ".");
  }
  if (bindings.size() > kMaxDescriptorBindings) {
    throw Exception("Kernel " + std::string(info.name) +
                    " exceeds the maximum binding count.");
  }
  const uint64_t max_range = context_.MaxStorageBufferRange();
  const uint64_t alignment = context_.ArenaAlignment();
  std::array<VkDescriptorBufferInfo, kMaxDescriptorBindings> buffer_infos{};
  for (size_t i = 0; i < bindings.size(); ++i) {
    const BufferSlice& slice = bindings[i];
    if (slice.buffer == VK_NULL_HANDLE) {
      throw Exception("Null Vulkan buffer binding for kernel " +
                      std::string(info.name) + ".");
    }
    if (slice.range == 0 || slice.offset > slice.buffer_size ||
        slice.range > slice.buffer_size - slice.offset) {
      throw Exception("Vulkan binding range exceeds buffer size for kernel " +
                      std::string(info.name) + ".");
    }
    if (slice.offset > max_range || slice.range > max_range - slice.offset) {
      throw Exception(
          "Vulkan binding range exceeds maxStorageBufferRange for "
          "kernel " +
          std::string(info.name) + ".");
    }
    if ((slice.offset & (alignment - 1)) != 0) {
      throw Exception("Vulkan binding offset is not aligned for kernel " +
                      std::string(info.name) + ".");
    }
    buffer_infos[i] =
        VkDescriptorBufferInfo{slice.buffer, slice.offset, slice.range};
  }

  const uint32_t binding_count = static_cast<uint32_t>(bindings.size());
  const VkDescriptorSetLayout set_layout =
      fast_cached ? pipeline_table_->set_layouts[binding_count]
                  : context_.GetDescriptorSetLayout(binding_count);
  VkDescriptorSetAllocateInfo alloc{
      VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  alloc.descriptorPool = descriptor_pool_;
  alloc.descriptorSetCount = 1;
  alloc.pSetLayouts = &set_layout;
  VkDescriptorSet set = VK_NULL_HANDLE;
  const VkResult alloc_result = context_.Dispatch().vkAllocateDescriptorSets(
      context_.DeviceHandle(), &alloc, &set);
  if (alloc_result != VK_SUCCESS) {
    if (alloc_result == VK_ERROR_DEVICE_LOST) context_.MarkPoisoned();
    CheckVk(alloc_result, "vkAllocateDescriptorSets", __FILE__, __LINE__);
  }

  std::array<VkWriteDescriptorSet, kMaxDescriptorBindings> writes{};
  for (size_t i = 0; i < bindings.size(); ++i) {
    VkWriteDescriptorSet& write = writes[i];
    write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write.dstSet = set;
    write.dstBinding = static_cast<uint32_t>(i);
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    write.pBufferInfo = &buffer_infos[i];
  }
  context_.Dispatch().vkUpdateDescriptorSets(
      context_.DeviceHandle(), binding_count, writes.data(), 0, nullptr);

  const VkPipeline pipeline =
      fast_cached ? pipeline_table_->pipelines[kernel_idx]
                  : context_.GetPipeline(kernel, required_subgroup_size_);
  const VkPipelineLayout layout =
      fast_cached ? pipeline_table_->layouts[binding_count]
                  : context_.GetPipelineLayout(binding_count);
  if (pipeline != last_pipeline_) {
    context_.Dispatch().vkCmdBindPipeline(
        command_buffer_, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    last_pipeline_ = pipeline;
  }
  context_.Dispatch().vkCmdBindDescriptorSets(command_buffer_,
                                              VK_PIPELINE_BIND_POINT_COMPUTE,
                                              layout, 0, 1, &set, 0, nullptr);
  context_.Dispatch().vkCmdPushConstants(
      command_buffer_, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_size, push);
  const bool record_ts = timestamp_pool_ != VK_NULL_HANDLE &&
                         profiled_kernels_ != nullptr &&
                         timestamp_cursor_ + 2 <= timestamp_capacity_;
  if (record_ts) {
    if (context_.DeviceInfo().HasSynchronization2() &&
        context_.Dispatch().vkCmdWriteTimestamp2 != nullptr) {
      context_.Dispatch().vkCmdWriteTimestamp2(
          command_buffer_, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
          timestamp_pool_, timestamp_cursor_);
    } else {
      context_.Dispatch().vkCmdWriteTimestamp(
          command_buffer_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
          timestamp_pool_, timestamp_cursor_);
    }
  }
  context_.Dispatch().vkCmdDispatch(command_buffer_, grid_x, grid_y, grid_z);
  if (record_ts) {
    if (context_.DeviceInfo().HasSynchronization2() &&
        context_.Dispatch().vkCmdWriteTimestamp2 != nullptr) {
      context_.Dispatch().vkCmdWriteTimestamp2(
          command_buffer_, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
          timestamp_pool_, timestamp_cursor_ + 1);
    } else {
      context_.Dispatch().vkCmdWriteTimestamp(
          command_buffer_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
          timestamp_pool_, timestamp_cursor_ + 1);
    }
    profiled_kernels_->push_back(kernel);
    timestamp_cursor_ += 2;
  }
  if (emit_barrier) ComputeBarrier();
}

}  // namespace vulkan_backend
}  // namespace lczero
