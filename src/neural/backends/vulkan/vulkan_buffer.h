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

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>

#include "vulkan_context.h"

namespace lczero {
namespace vulkan_backend {

// A 64-byte (or device-aligned) offset into a VkBuffer plus a nonzero byte
// span. Tensors are created only through Arena/Weights so all offsets and
// ranges are checked in 64-bit before reaching Vulkan.
struct Tensor {
  uint32_t offset = 0;
  uint32_t bytes = 0;
  uint32_t chunk = 0;
  bool operator==(const Tensor& other) const = default;
};

struct BufferSlice {
  VkBuffer buffer = VK_NULL_HANDLE;
  uint64_t buffer_size = 0;
  uint64_t offset = 0;
  uint64_t range = 0;
};

struct MappedRange {
  uint64_t offset = 0;
  uint64_t size = 0;
};

// Aligns [offset, offset+size) to nonCoherentAtomSize and clamps it to the
// allocation size. Returns offset=size=0 for an empty range.
inline MappedRange AlignMappedRange(uint64_t offset, uint64_t size,
                                    uint64_t allocation_size,
                                    uint64_t atom_size) {
  if (size == 0) return {};
  if (allocation_size == 0 || offset >= allocation_size) {
    throw Exception("Vulkan mapped memory range starts beyond allocation.");
  }
  if (size > allocation_size - offset) {
    throw Exception("Vulkan mapped memory range exceeds allocation.");
  }
  if (atom_size == 0) {
    throw Exception("Vulkan nonCoherentAtomSize must not be zero.");
  }
  const uint64_t start = offset - (offset % atom_size);
  const uint64_t end = CheckedAdd(offset, size);
  uint64_t aligned_end =
      end > std::numeric_limits<uint64_t>::max() - (atom_size - 1)
          ? std::numeric_limits<uint64_t>::max()
          : ((end + atom_size - 1) / atom_size) * atom_size;
  aligned_end = std::min(aligned_end, allocation_size);
  if (aligned_end <= start) {
    throw Exception("Vulkan aligned mapped memory range is empty.");
  }
  return {start, aligned_end - start};
}

// Owns one VkBuffer and its VkDeviceMemory, with a bump allocator for 64-byte
// aligned tensor slices. Host-visible arenas stay mapped for their lifetime and
// flush/invalidate non-coherent ranges aligned to nonCoherentAtomSize.
class Arena {
 public:
  enum class Kind {
    kHostIo,       // host-visible I/O; prefers coherent+device-local
    kDeviceLocal,  // weights/activations; prefers device-local host-visible
  };

  Arena(VulkanContext& context, uint64_t capacity, VkBufferUsageFlags usage,
        Kind kind);
  ~Arena() noexcept;
  Arena(const Arena&) = delete;
  Arena& operator=(const Arena&) = delete;
  Arena(Arena&&) = delete;
  Arena& operator=(Arena&&) = delete;

  Tensor Allocate(uint64_t bytes);
  BufferSlice Slice(Tensor tensor) const;
  uint32_t AddChunk(uint64_t capacity, VkBufferUsageFlags usage, Kind kind);
  uint32_t ChunkCount() const {
    return static_cast<uint32_t>(1 + extra_chunks_.size());
  }
  uint64_t Capacity() const { return buffer_.Size(); }
  uint64_t Used() const { return allocator_.Used(); }
  bool HostVisible() const { return mapped_ != nullptr; }
  bool Coherent() const { return coherent_; }
  void* Mapped() const { return mapped_; }

  // Writes bytes at a tensor's offset (host-visible arena only).
  void Write(const Tensor& tensor, const void* data, uint64_t bytes);
  // Uploads data into the arena at offset 0. For non-host-visible memory a
  // temporary staging buffer + command buffer + fence is used. On wait failure
  // the staging resources are leaked instead of destroyed while in flight.
  void Upload(const void* data, uint64_t bytes,
              uint64_t timeout_ns = kDefaultWaitTimeoutNs,
              bool* submitted_out = nullptr);
  void UploadChunk(uint32_t chunk, const void* data, uint64_t bytes,
                   uint64_t timeout_ns = kDefaultWaitTimeoutNs,
                   bool* submitted_out = nullptr);
  void UploadAt(uint64_t offset, const void* data, uint64_t bytes,
                uint64_t timeout_ns = kDefaultWaitTimeoutNs,
                bool* submitted_out = nullptr);
  void Flush(uint64_t offset, uint64_t size) const;
  void Invalidate(uint64_t offset, uint64_t size) const;

 private:
  VulkanContext* context_ = nullptr;
  Buffer buffer_;
  std::unique_ptr<DeviceMemory> memory_;
  BumpAllocator allocator_;
  void* mapped_ = nullptr;
  bool coherent_ = false;
  std::vector<std::unique_ptr<Arena>> extra_chunks_;
};

}  // namespace vulkan_backend
}  // namespace lczero
