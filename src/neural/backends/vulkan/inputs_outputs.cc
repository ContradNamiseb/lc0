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

#include "inputs_outputs.h"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <limits>
#include <utility>

#include "utils/logging.h"

namespace lczero {
namespace vulkan_backend {

InputsOutputs::Resources::Resources(VulkanContext& context, int max_batch_size,
                                    bool wdl, uint32_t dispatch_count,
                                    uint64_t arena_capacity)
    : io(context, arena_capacity,
         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
         Arena::Kind::kHostIo),
      desc_pool(
          context.DeviceInfo(), std::max<uint32_t>(dispatch_count, 1),
          {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            std::max<uint32_t>(dispatch_count, 1) * kMaxDescriptorBindings}},
          0),
      cmd_pool(context.DeviceInfo()),
      cmd(cmd_pool.Allocate()),
      fence(context.DeviceInfo()) {
  (void)max_batch_size;
  (void)wdl;
}

IoArenaPlan PlanIoArena(int max_batch_size, bool wdl, uint64_t max_range,
                        uint64_t alignment) {
  if (max_batch_size <= 0) {
    throw Exception("Invalid Vulkan slot dimensions.");
  }
  const uint64_t batch = static_cast<uint64_t>(max_batch_size);
  const uint64_t masks_bytes =
      CheckedMul(CheckedMul(batch, kInputPlanes), sizeof(uint64_t));
  const uint64_t values_bytes =
      CheckedMul(CheckedMul(batch, kInputPlanes), sizeof(float));
  const uint64_t policy_bytes =
      CheckedMul(CheckedMul(batch, kNumOutputPolicy), sizeof(float));
  const uint64_t value_bytes =
      CheckedMul(CheckedMul(batch, wdl ? 3 : 1), sizeof(float));
  const uint64_t moves_bytes = CheckedMul(batch, sizeof(float));
  BumpAllocator planner(max_range, alignment, max_range);
  const auto plan = [&planner](uint64_t bytes) {
    const BumpAllocator::Slice slice = planner.Allocate(bytes);
    if (slice.offset > std::numeric_limits<uint32_t>::max() ||
        slice.size > std::numeric_limits<uint32_t>::max()) {
      throw Exception("Vulkan I/O tensor exceeds 32-bit offsets.");
    }
    return Tensor{static_cast<uint32_t>(slice.offset),
                  static_cast<uint32_t>(slice.size)};
  };
  IoArenaPlan plan_result;
  plan_result.masks = plan(masks_bytes);
  plan_result.input_values = plan(values_bytes);
  plan_result.policy = plan(policy_bytes);
  plan_result.value = plan(value_bytes);
  plan_result.moves = plan(moves_bytes);
  plan_result.capacity = planner.Used();
  return plan_result;
}

InputsOutputs::InputsOutputs(VulkanContext& context, int max_batch_size,
                             bool wdl, uint32_t dispatch_count,
                             uint64_t timeout_ns,
                             std::shared_ptr<std::atomic<bool>> timed_out)
    : context_(&context),
      timed_out_(std::move(timed_out)),
      max_batch_size_(max_batch_size),
      wdl_(wdl),
      timeout_ns_(timeout_ns) {
  if (max_batch_size <= 0 || dispatch_count == 0) {
    throw Exception("Invalid Vulkan slot dimensions.");
  }
  const uint64_t batch = static_cast<uint64_t>(max_batch_size);
  const uint64_t masks_bytes =
      CheckedMul(CheckedMul(batch, kInputPlanes), sizeof(uint64_t));
  const uint64_t values_bytes =
      CheckedMul(CheckedMul(batch, kInputPlanes), sizeof(float));
  const uint64_t policy_bytes =
      CheckedMul(CheckedMul(batch, kNumOutputPolicy), sizeof(float));
  const uint64_t value_bytes =
      CheckedMul(CheckedMul(batch, wdl ? 3 : 1), sizeof(float));
  const uint64_t moves_bytes = CheckedMul(batch, sizeof(float));

  const IoArenaPlan plan = PlanIoArena(
      max_batch_size, wdl, context.MaxArenaRange(), context.ArenaAlignment());
  const uint64_t arena_capacity = plan.capacity;
  masks_ = plan.masks;
  input_values_ = plan.input_values;
  policy_ = plan.policy;
  value_ = plan.value;
  moves_ = plan.moves;
  resources_ = std::make_unique<Resources>(context, max_batch_size, wdl,
                                           dispatch_count, arena_capacity);
  // Verify that the real arena allocator produces the planned offsets.
  Arena& io = resources_->io;
  const Tensor actual_masks = io.Allocate(masks_bytes);
  const Tensor actual_values = io.Allocate(values_bytes);
  const Tensor actual_policy = io.Allocate(policy_bytes);
  const Tensor actual_value = io.Allocate(value_bytes);
  const Tensor actual_moves = io.Allocate(moves_bytes);
  if (!(actual_masks == masks_) || !(actual_values == input_values_) ||
      !(actual_policy == policy_) || !(actual_value == value_) ||
      !(actual_moves == moves_)) {
    throw Exception("Vulkan I/O arena layout mismatch.");
  }
  // Validate every sub-region binding range eagerly.
  io.Slice(masks_);
  io.Slice(input_values_);
  io.Slice(policy_);
  io.Slice(value_);
  io.Slice(moves_);
  wdl_softmax_.assign(static_cast<size_t>(CheckedMul(batch, 2)), 0.0f);
}

InputsOutputs::~InputsOutputs() noexcept {
  if (resources_ == nullptr) return;
  if (in_flight_) {
    if (context_->IsPoisoned()) {
      if (timed_out_) timed_out_->store(true);
      resources_.release();
      return;
    }
    try {
      context_->WaitFence(resources_->fence.Get(), timeout_ns_);
      in_flight_ = false;
    } catch (...) {
      CERR << "Vulkan backend: timed out waiting for an in-flight slot during "
              "destruction; marking context poisoned and leaking resources.";
      if (timed_out_) timed_out_->store(true);
      context_->MarkPoisoned();
      resources_.release();
      return;
    }
  }
  resources_.reset();
}

uint64_t* InputsOutputs::MasksData() {
  return reinterpret_cast<uint64_t*>(
      static_cast<std::byte*>(resources_->io.Mapped()) + masks_.offset);
}

float* InputsOutputs::ValuesData() {
  return reinterpret_cast<float*>(
      static_cast<std::byte*>(resources_->io.Mapped()) + input_values_.offset);
}

const float* InputsOutputs::PolicyData() const {
  return reinterpret_cast<const float*>(
      static_cast<const std::byte*>(resources_->io.Mapped()) + policy_.offset);
}

const float* InputsOutputs::ValueData() const {
  return reinterpret_cast<const float*>(
      static_cast<const std::byte*>(resources_->io.Mapped()) + value_.offset);
}

const float* InputsOutputs::MovesData() const {
  return reinterpret_cast<const float*>(
      static_cast<const std::byte*>(resources_->io.Mapped()) + moves_.offset);
}

void InputsOutputs::WriteInput(int batch_index, const InputPlanes& input) {
  if (batch_index < 0 || batch_index >= max_batch_size_) {
    throw Exception("Vulkan backend input batch index out of range.");
  }
  if (input.size() != static_cast<size_t>(kInputPlanes)) {
    throw Exception("Vulkan backend input planes size " +
                    std::to_string(input.size()) + " does not match " +
                    std::to_string(kInputPlanes) + ".");
  }
  uint64_t* masks = MasksData() + batch_index * kInputPlanes;
  float* values = ValuesData() + batch_index * kInputPlanes;
  for (int i = 0; i < kInputPlanes; ++i) {
    masks[i] = input[i].mask;
    values[i] = input[i].value;
  }
}

void InputsOutputs::FlushInputs(int batch_size) {
  const uint64_t batch = static_cast<uint64_t>(batch_size);
  resources_->io.Flush(
      masks_.offset,
      CheckedMul(CheckedMul(batch, kInputPlanes), sizeof(uint64_t)));
  resources_->io.Flush(
      input_values_.offset,
      CheckedMul(CheckedMul(batch, kInputPlanes), sizeof(float)));
}

void InputsOutputs::InvalidateOutputs(int batch_size) {
  const uint64_t batch = static_cast<uint64_t>(batch_size);
  resources_->io.Invalidate(
      policy_.offset,
      CheckedMul(CheckedMul(batch, kNumOutputPolicy), sizeof(float)));
  resources_->io.Invalidate(
      value_.offset,
      CheckedMul(CheckedMul(batch, wdl_ ? 3 : 1), sizeof(float)));
  resources_->io.Invalidate(moves_.offset, CheckedMul(batch, sizeof(float)));
}

}  // namespace vulkan_backend
}  // namespace lczero
