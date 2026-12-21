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

#include <atomic>
#include <cstdint>
#include <memory>
#include <vector>

#include "neural/network.h"
#include "vulkan_buffer.h"
#include "vulkan_context.h"

namespace lczero {
namespace vulkan_backend {

struct IoArenaPlan {
  Tensor masks;
  Tensor input_values;
  Tensor policy;
  Tensor value;
  Tensor moves;
  uint64_t capacity = 0;
};

IoArenaPlan PlanIoArena(int max_batch_size, bool wdl, uint64_t max_range,
                        uint64_t alignment);

// One pooled compute slot: host-visible I/O buffer with 64-byte aligned
// sub-regions allocated through a BumpAllocator, descriptor pool, command
// pool/buffer, fence and WDL softmax scratch. Destructor never throws and
// never frees in-flight buffers: on a wait timeout it marks the context
// poisoned and leaks the slot objects instead.
class InputsOutputs {
 public:
  InputsOutputs(VulkanContext& context, int max_batch_size, bool wdl,
                uint32_t dispatch_count, uint64_t timeout_ns,
                std::shared_ptr<std::atomic<bool>> timed_out);
  ~InputsOutputs() noexcept;
  InputsOutputs(const InputsOutputs&) = delete;
  InputsOutputs& operator=(const InputsOutputs&) = delete;

  int MaxBatchSize() const { return max_batch_size_; }
  Arena& Io() { return resources_->io; }
  const Arena& Io() const { return resources_->io; }
  CommandPool& CmdPool() { return resources_->cmd_pool; }
  CommandBuffer& Cmd() { return resources_->cmd; }
  DescriptorPool& DescPool() { return resources_->desc_pool; }
  Fence& FenceHandle() { return resources_->fence; }
  VkFence GetFence() const { return resources_->fence.Get(); }
  bool InFlight() const { return in_flight_; }
  void SetInFlight(bool value) { in_flight_ = value; }

  const Tensor& Masks() const { return masks_; }
  const Tensor& InputValues() const { return input_values_; }
  const Tensor& Policy() const { return policy_; }
  const Tensor& Value() const { return value_; }
  const Tensor& Moves() const { return moves_; }

  uint64_t* MasksData();
  float* ValuesData();
  const float* PolicyData() const;
  const float* ValueData() const;
  const float* MovesData() const;
  float* WdlSoftmaxData() { return wdl_softmax_.data(); }
  const float* WdlSoftmaxData() const { return wdl_softmax_.data(); }

  void WriteInput(int batch_index, const InputPlanes& input);
  void FlushInputs(int batch_size);
  void InvalidateOutputs(int batch_size);

 private:
  struct Resources {
    Resources(VulkanContext& context, int max_batch_size, bool wdl,
              uint32_t dispatch_count, uint64_t arena_capacity);
    Arena io;
    DescriptorPool desc_pool;
    CommandPool cmd_pool;
    CommandBuffer cmd;
    Fence fence;
  };

  VulkanContext* context_ = nullptr;
  std::unique_ptr<Resources> resources_;
  std::shared_ptr<std::atomic<bool>> timed_out_;
  int max_batch_size_ = 0;
  bool wdl_ = false;
  uint64_t timeout_ns_ = 0;
  bool in_flight_ = false;
  Tensor masks_;
  Tensor input_values_;
  Tensor policy_;
  Tensor value_;
  Tensor moves_;
  std::vector<float> wdl_softmax_;
};

}  // namespace vulkan_backend
}  // namespace lczero
