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

#include "vulkan_buffer.h"

#include <cstring>
#include <initializer_list>
#include <limits>
#include <memory>

namespace lczero {
namespace vulkan_backend {

namespace {

struct MemoryCandidate {
  VkMemoryPropertyFlags required = 0;
  VkMemoryPropertyFlags preferred = 0;
  VkMemoryPropertyFlags avoided = 0;
};

uint32_t SelectMemoryType(const VkPhysicalDeviceMemoryProperties& mem_props,
                          uint32_t type_bits,
                          std::initializer_list<MemoryCandidate> candidates) {
  for (const MemoryCandidate& candidate : candidates) {
    uint32_t fallback = std::numeric_limits<uint32_t>::max();
    for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
      if ((type_bits & (1u << i)) == 0) continue;
      const VkMemoryPropertyFlags flags =
          mem_props.memoryTypes[i].propertyFlags;
      if ((flags & candidate.required) != candidate.required) continue;
      if ((flags & candidate.avoided) != 0) continue;
      if ((flags & candidate.preferred) == candidate.preferred) return i;
      if (fallback == std::numeric_limits<uint32_t>::max()) fallback = i;
    }
    if (fallback != std::numeric_limits<uint32_t>::max()) return fallback;
  }
  throw Exception("No Vulkan memory type satisfies the requested properties.");
}

uint32_t SelectStagingMemoryType(
    const VkPhysicalDeviceMemoryProperties& mem_props, uint32_t type_bits) {
  return SelectMemoryType(mem_props, type_bits,
                          {{VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                            VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 0},
                           {VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0}});
}

uint32_t SelectArenaMemoryType(
    const VkPhysicalDeviceMemoryProperties& mem_props, uint32_t type_bits,
    Arena::Kind kind) {
  if (kind == Arena::Kind::kHostIo) {
    // Prefer coherent + cached host-visible memory so CPU readbacks (policy,
    // WDL, moves) avoid uncached write-combining stalls on discrete GPUs while
    // also matching cached unified memory on integrated GPUs.
    return SelectMemoryType(mem_props, type_bits,
                            {{VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                  VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                  VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                              VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0},
                             {VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                  VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                              VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0},
                             {VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                              VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 0}});
  }
  // Device-local arenas (weights and activations): prefer pure DEVICE_LOCAL
  // VRAM first (essential on discrete GPUs with limited BAR and allows GPU
  // memory compression on integrated GPUs), then unified host-visible VRAM,
  // then host-visible fallback (e.g. lavapipe).
  return SelectMemoryType(mem_props, type_bits,
                          {{VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0,
                            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT},
                           {VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                            0},
                           {VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0}});
}

}  // namespace

Arena::Arena(VulkanContext& context, uint64_t capacity,
             VkBufferUsageFlags usage, Kind kind)
    : context_(&context),
      buffer_(context.DeviceInfo(), capacity, usage),
      allocator_(capacity, context.ArenaAlignment(), context.MaxArenaRange()) {
  const VkMemoryRequirements requirements = buffer_.MemoryRequirements();
  const VkPhysicalDeviceMemoryProperties& mem_props =
      context.DeviceInfo().MemoryProperties();
  const uint32_t memory_type =
      SelectArenaMemoryType(mem_props, requirements.memoryTypeBits, kind);
  const VkMemoryPropertyFlags flags =
      mem_props.memoryTypes[memory_type].propertyFlags;
  coherent_ = (flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
  const bool host_visible = (flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;
  memory_ = std::make_unique<DeviceMemory>(context.DeviceInfo(),
                                           requirements.size, memory_type);
  buffer_.Bind(memory_->Get(), 0);
  if (host_visible) {
    mapped_ = memory_->Map();
  } else if (kind == Kind::kHostIo) {
    throw Exception("Vulkan host I/O arena memory is not host-visible.");
  }
}

Arena::~Arena() noexcept {
  if (memory_ != nullptr) memory_->Unmap();
  mapped_ = nullptr;
}

Tensor Arena::Allocate(uint64_t bytes) {
  if (bytes == 0 || bytes > std::numeric_limits<uint32_t>::max()) {
    throw Exception("Invalid Vulkan arena allocation size.");
  }
  const BumpAllocator::Slice slice = allocator_.Allocate(bytes);
  if (slice.offset > std::numeric_limits<uint32_t>::max() ||
      slice.size > std::numeric_limits<uint32_t>::max()) {
    throw Exception("Vulkan arena tensor exceeds 32-bit tensor offsets.");
  }
  return Tensor{static_cast<uint32_t>(slice.offset),
                static_cast<uint32_t>(slice.size)};
}

BufferSlice Arena::Slice(Tensor tensor) const {
  if (tensor.chunk != 0) {
    if (tensor.chunk - 1 >= extra_chunks_.size()) {
      throw Exception("Vulkan arena tensor chunk index out of range.");
    }
    return extra_chunks_[tensor.chunk - 1]->Slice(
        Tensor{tensor.offset, tensor.bytes, 0});
  }
  const uint64_t offset = tensor.offset;
  const uint64_t range = tensor.bytes;
  const uint64_t size = buffer_.Size();
  if (range == 0 || offset > size || range > size - offset ||
      offset > context_->MaxArenaRange() ||
      range > context_->MaxArenaRange() - offset) {
    throw Exception("Vulkan arena tensor slice is outside its buffer range.");
  }
  if ((offset & (context_->ArenaAlignment() - 1)) != 0) {
    throw Exception("Vulkan arena tensor offset is not aligned.");
  }
  return BufferSlice{buffer_.Get(), size, offset, range};
}

uint32_t Arena::AddChunk(uint64_t capacity, VkBufferUsageFlags usage,
                         Kind kind) {
  extra_chunks_.push_back(
      std::make_unique<Arena>(*context_, capacity, usage, kind));
  return static_cast<uint32_t>(extra_chunks_.size());
}

void Arena::Write(const Tensor& tensor, const void* data, uint64_t bytes) {
  if (mapped_ == nullptr) {
    throw Exception("Cannot write device-local Vulkan arena from the host.");
  }
  if (data == nullptr || bytes != tensor.bytes || bytes == 0) {
    throw Exception("Invalid Vulkan arena write size.");
  }
  Slice(tensor);
  std::memcpy(static_cast<std::byte*>(mapped_) + tensor.offset, data,
              static_cast<size_t>(bytes));
  Flush(tensor.offset, tensor.bytes);
}

void Arena::Flush(uint64_t offset, uint64_t size) const {
  if (mapped_ == nullptr || coherent_ || size == 0) return;
  const uint64_t allocation_size = memory_->Size();
  const uint64_t atom = context_->DeviceInfo().NonCoherentAtomSize();
  const MappedRange range =
      AlignMappedRange(offset, size, allocation_size, atom);
  VkMappedMemoryRange mapped_range{};
  mapped_range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
  mapped_range.memory = memory_->Get();
  mapped_range.offset = range.offset;
  mapped_range.size = range.size;
  VK_CHECK(context_->Dispatch().vkFlushMappedMemoryRanges(
      context_->DeviceHandle(), 1, &mapped_range));
}

void Arena::Invalidate(uint64_t offset, uint64_t size) const {
  if (mapped_ == nullptr || coherent_ || size == 0) return;
  const uint64_t allocation_size = memory_->Size();
  const uint64_t atom = context_->DeviceInfo().NonCoherentAtomSize();
  const MappedRange range =
      AlignMappedRange(offset, size, allocation_size, atom);
  VkMappedMemoryRange mapped_range{};
  mapped_range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
  mapped_range.memory = memory_->Get();
  mapped_range.offset = range.offset;
  mapped_range.size = range.size;
  VK_CHECK(context_->Dispatch().vkInvalidateMappedMemoryRanges(
      context_->DeviceHandle(), 1, &mapped_range));
}

void Arena::Upload(const void* data, uint64_t bytes, uint64_t timeout_ns,
                   bool* submitted_out) {
  UploadAt(0, data, bytes, timeout_ns, submitted_out);
}

void Arena::UploadChunk(uint32_t chunk, const void* data, uint64_t bytes,
                        uint64_t timeout_ns, bool* submitted_out) {
  if (chunk == 0) {
    UploadAt(0, data, bytes, timeout_ns, submitted_out);
    return;
  }
  if (chunk - 1 >= extra_chunks_.size()) {
    throw Exception("Vulkan arena upload chunk index out of range.");
  }
  extra_chunks_[chunk - 1]->UploadAt(0, data, bytes, timeout_ns, submitted_out);
}

void Arena::UploadAt(uint64_t offset, const void* data, uint64_t bytes,
                     uint64_t timeout_ns, bool* submitted_out) {
  if (submitted_out != nullptr) *submitted_out = false;
  context_->EnsureNotPoisoned();
  if (bytes == 0) return;
  if (data == nullptr) {
    throw Exception("Vulkan arena upload data must not be null.");
  }
  if (offset > buffer_.Size() || bytes > buffer_.Size() - offset) {
    throw Exception("Vulkan arena upload exceeds buffer size.");
  }
  if (mapped_ != nullptr) {
    std::memcpy(static_cast<std::byte*>(mapped_) + offset, data,
                static_cast<size_t>(bytes));
    Flush(offset, bytes);
    return;
  }
  // Device-local, non host-visible: copy through a temporary host-visible
  // staging buffer using a temporary command buffer and fence. Heap owners are
  // released on wait failure so nothing in flight is destroyed.
  const VkPhysicalDeviceMemoryProperties& mem_props =
      context_->DeviceInfo().MemoryProperties();
  auto staging = std::make_unique<Buffer>(context_->DeviceInfo(), bytes,
                                          VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
  const VkMemoryRequirements req = staging->MemoryRequirements();
  const uint32_t type = SelectStagingMemoryType(mem_props, req.memoryTypeBits);
  auto staging_memory =
      std::make_unique<DeviceMemory>(context_->DeviceInfo(), req.size, type);
  staging->Bind(staging_memory->Get(), 0);
  void* mapped = staging_memory->Map();
  std::memcpy(mapped, data, static_cast<size_t>(bytes));
  const VkMemoryPropertyFlags staging_flags =
      mem_props.memoryTypes[type].propertyFlags;
  if ((staging_flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) == 0) {
    const MappedRange range = AlignMappedRange(
        0, bytes, req.size, context_->DeviceInfo().NonCoherentAtomSize());
    VkMappedMemoryRange range_info{};
    range_info.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
    range_info.memory = staging_memory->Get();
    range_info.offset = range.offset;
    range_info.size = range.size;
    VK_CHECK(context_->Dispatch().vkFlushMappedMemoryRanges(
        context_->DeviceHandle(), 1, &range_info));
  }
  staging_memory->Unmap();

  auto pool = std::make_unique<CommandPool>(context_->DeviceInfo());
  auto cmd = std::make_unique<CommandBuffer>(pool->Allocate());
  cmd->Begin(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT);
  VkBufferCopy copy{};
  copy.srcOffset = 0;
  copy.dstOffset = offset;
  copy.size = bytes;
  context_->Dispatch().vkCmdCopyBuffer(cmd->Get(), staging->Get(),
                                       buffer_.Get(), 1, &copy);
  if (context_->DeviceInfo().HasSynchronization2()) {
    VkMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    barrier.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    barrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    barrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    barrier.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dependency.memoryBarrierCount = 1;
    dependency.pMemoryBarriers = &barrier;
    context_->Dispatch().vkCmdPipelineBarrier2(cmd->Get(), &dependency);
  } else {
    VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask =
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    context_->Dispatch().vkCmdPipelineBarrier(
        cmd->Get(), VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier, 0, nullptr, 0,
        nullptr);
  }
  cmd->End();
  auto fence = std::make_unique<Fence>(context_->DeviceInfo());
  VkCommandBuffer handle = cmd->Get();
  VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  submit.commandBufferCount = 1;
  submit.pCommandBuffers = &handle;
  bool submitted = false;
  try {
    {
      std::lock_guard<std::mutex> lock(context_->QueueMutex());
      context_->SubmitLocked(&submit, fence->Get(), &submitted);
    }
    context_->WaitFence(fence->Get(), timeout_ns);
  } catch (...) {
    if (submitted_out != nullptr) *submitted_out = submitted;
    if (submitted) {
      staging.release();
      staging_memory.release();
      pool.release();
      cmd.release();
      fence.release();
    }
    throw;
  }
  if (submitted_out != nullptr) *submitted_out = submitted;
}

}  // namespace vulkan_backend
}  // namespace lczero
