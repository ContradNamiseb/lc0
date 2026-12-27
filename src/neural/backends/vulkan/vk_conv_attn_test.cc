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

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "inputs_outputs.h"
#include "network_vulkan.h"
#include "neural/factory.h"
#include "neural/loader.h"
#include "neural/network_legacy.h"
#include "utils/fp16_utils.h"
#include "utils/optionsdict.h"
#include "vulkan_buffer.h"
#include "vulkan_commands.h"
#include "vulkan_context.h"
#include "vulkan_pipeline.h"
#include "vulkan_weights.h"

namespace lczero {
namespace vulkan_backend {
namespace {

uint32_t ChooseTestSubgroupSize(VulkanContext& context) {
  for (uint32_t subgroup_size : {8u, 16u, 32u}) {
    try {
      context.ResolveSubgroupSize(subgroup_size);
      return subgroup_size;
    } catch (const Exception&) {
    }
  }
  throw Exception("Device cannot provide a supported Vulkan subgroup size.");
}

uint32_t ChooseRunnerSubgroupSize(VulkanContext& context, uint32_t requested) {
  if (requested == 0) return ChooseTestSubgroupSize(context);
  context.ResolveSubgroupSize(requested);
  return requested;
}

uint64_t NextRng(uint64_t* state) {
  *state = *state * 6364136223846793005ULL + 1442695040888963407ULL;
  return *state >> 11;
}

float RandFloat(uint64_t* state, float low, float high) {
  const double unit =
      static_cast<double>(NextRng(state) % 1000003ULL) / 1000003.0;
  return static_cast<float>(low + (high - low) * unit);
}

uint16_t RandHalfBits(uint64_t* state, float low, float high) {
  return FP32toFP16(RandFloat(state, low, high));
}

std::vector<uint32_t> PackHalves(const std::vector<uint16_t>& halves) {
  if ((halves.size() % 2) != 0) {
    throw Exception("Odd number of halves in test pack.");
  }
  std::vector<uint32_t> words(halves.size() / 2);
  for (size_t i = 0; i < words.size(); ++i) {
    words[i] = static_cast<uint32_t>(halves[2 * i]) |
               (static_cast<uint32_t>(halves[2 * i + 1]) << 16);
  }
  return words;
}

std::vector<float> DecodeHalves(const std::vector<uint16_t>& halves) {
  std::vector<float> result(halves.size());
  for (size_t i = 0; i < halves.size(); ++i) {
    result[i] = FP16toFP32(halves[i]);
  }
  return result;
}

uint64_t RoundUp64(uint64_t bytes) { return ((bytes + 63) / 64) * 64; }

uint64_t PlanCapacity(std::initializer_list<uint64_t> sizes) {
  uint64_t total = 0;
  for (uint64_t size : sizes) total = CheckedAdd(total, RoundUp64(size));
  return std::max<uint64_t>(total, 64);
}

template <typename T>
void WriteVector(Arena& arena, Tensor tensor, const std::vector<T>& values) {
  if (values.size() * sizeof(T) != tensor.bytes) {
    throw Exception("Test vector size does not match tensor size.");
  }
  arena.Write(tensor, values.data(), tensor.bytes);
}

template <typename T>
std::vector<T> ReadVector(Arena& arena, const Tensor& tensor) {
  arena.Invalidate(tensor.offset, tensor.bytes);
  std::vector<T> values(tensor.bytes / sizeof(T));
  std::memcpy(values.data(),
              static_cast<const std::byte*>(arena.Mapped()) + tensor.offset,
              tensor.bytes);
  return values;
}

std::vector<uint16_t> ReadHalves(Arena& arena, const Tensor& tensor) {
  const std::vector<uint32_t> words = ReadVector<uint32_t>(arena, tensor);
  std::vector<uint16_t> halves(words.size() * 2);
  for (size_t i = 0; i < words.size(); ++i) {
    halves[2 * i] = static_cast<uint16_t>(words[i] & 0xffffu);
    halves[2 * i + 1] = static_cast<uint16_t>(words[i] >> 16);
  }
  return halves;
}

float MishCpu(float x) {
  if (x > 20.0f) return x;
  if (x < -20.0f) return 0.0f;
  const float e = std::exp(x);
  const float n = e * e + 2.0f * e;
  const float d = x / (n + 2.0f);
  return (x <= -0.125f) ? (n * d) : (x - 2.0f * d);
}

float SeluCpu(float x) {
  const float alpha = 1.67326324f;
  const float scale = 1.05070098f;
  return (x > 0.0f) ? (scale * x) : (scale * alpha * (std::exp(x) - 1.0f));
}

float ActivateCpu(float x, uint32_t act) {
  switch (act) {
    case 0:
      return x;
    case 1:
      return std::max(x, 0.0f);
    case 2: {
      const float r = std::max(x, 0.0f);
      return r * r;
    }
    case 3:
      return MishCpu(x);
    case 4:
      return SeluCpu(x);
    default:
      return x;
  }
}

float DotCpu(const float* a, const float* b, int count) {
  float s0 = 0.0f;
  float s1 = 0.0f;
  float s2 = 0.0f;
  float s3 = 0.0f;
  int i = 0;
  for (; i + 3 < count; i += 4) {
    s0 += a[i] * b[i];
    s1 += a[i + 1] * b[i + 1];
    s2 += a[i + 2] * b[i + 2];
    s3 += a[i + 3] * b[i + 3];
  }
  float sum = (s0 + s1) + (s2 + s3);
  for (; i < count; ++i) sum += a[i] * b[i];
  return sum;
}

void ExpectCloseVectors(const std::vector<float>& actual,
                        const std::vector<float>& expected, float atol,
                        float rtol, const char* label) {
  ASSERT_EQ(actual.size(), expected.size()) << label;
  float max_abs = 0.0f;
  size_t worst = 0;
  for (size_t i = 0; i < actual.size(); ++i) {
    ASSERT_TRUE(std::isfinite(actual[i])) << label << " index " << i;
    ASSERT_TRUE(std::isfinite(expected[i])) << label << " ref index " << i;
    const float diff = std::abs(actual[i] - expected[i]);
    if (diff > max_abs) {
      max_abs = diff;
      worst = i;
    }
    const float limit = std::max(
        atol, rtol * std::max(std::abs(actual[i]), std::abs(expected[i])));
    EXPECT_LE(diff, limit) << label << " index " << i << " actual " << actual[i]
                           << " expected " << expected[i] << " diff " << diff
                           << " limit " << limit << " (worst abs " << max_abs
                           << " at " << worst << ")";
  }
  EXPECT_LT(max_abs, std::numeric_limits<float>::infinity()) << label;
}

class GpuRunner {
 public:
  explicit GpuRunner(uint64_t capacity, uint32_t requested_subgroup_size = 0)
      : context_(VulkanContext::Get(0)),
        arena_(
            context_, capacity,
            static_cast<VkBufferUsageFlags>(VK_BUFFER_USAGE_STORAGE_BUFFER_BIT),
            Arena::Kind::kHostIo),
        pool_(context_.DeviceInfo(), 8,
              {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 64}}, 0),
        cmd_pool_(context_.DeviceInfo()),
        cmd_(cmd_pool_.Allocate()),
        fence_(context_.DeviceInfo()),
        subgroup_size_(
            ChooseRunnerSubgroupSize(context_, requested_subgroup_size)),
        required_sg_(context_.ResolveSubgroupSize(subgroup_size_)) {}

  Arena& Data() { return arena_; }
  VulkanContext& Context() { return context_; }
  uint32_t SubgroupSize() const { return subgroup_size_; }
  uint32_t RequiredSg() const { return required_sg_; }

  Tensor Allocate(uint64_t bytes) { return arena_.Allocate(bytes); }

  void Run(KernelId kernel, uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
           const void* push, uint32_t push_size,
           std::span<const BufferSlice> bindings) {
    fence_.Reset();
    pool_.Reset();
    cmd_pool_.Reset();
    cmd_.Begin(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT);
    CommandRecorder recorder(context_, cmd_.Get(), pool_.Get(), required_sg_);
    recorder.DispatchRaw(kernel, grid_x, grid_y, grid_z, push, push_size,
                         bindings);
    cmd_.End();
    VkCommandBuffer handle = cmd_.Get();
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &handle;
    {
      std::lock_guard<std::mutex> lock(context_.QueueMutex());
      context_.SubmitLocked(&submit, fence_.Get());
    }
    context_.WaitFence(fence_.Get(), kDefaultWaitTimeoutNs);
  }

 private:
  VulkanContext& context_;
  Arena arena_;
  DescriptorPool pool_;
  CommandPool cmd_pool_;
  CommandBuffer cmd_;
  Fence fence_;
  uint32_t subgroup_size_ = 0;
  uint32_t required_sg_ = 0;
};

constexpr uint32_t kDm = 192;
constexpr uint32_t kPolicyVecSize = 64 * 64 + 8 * 24;

TEST(ConvAttentionPolicyQkTest, MatchesCpuAtBatches) {
  for (int batch : {1, 3, 7, 16, 256}) {
    uint64_t rng = 0x79a1ULL + batch;
    const size_t qk_halves = static_cast<size_t>(batch) * 64 * 2 * kDm;
    std::vector<uint16_t> qk_h(qk_halves);
    for (uint16_t& h : qk_h) h = RandHalfBits(&rng, -1.0f, 1.0f);
    const size_t logits_count = static_cast<size_t>(batch) * kPolicyVecSize;
    const std::vector<float> initial(logits_count, -12345.0f);
    const uint64_t qk_bytes = qk_halves * 2;
    const uint64_t logits_bytes = logits_count * sizeof(float);
    GpuRunner runner(PlanCapacity({qk_bytes, logits_bytes}));
    Arena& arena = runner.Data();
    Tensor t_qk = runner.Allocate(qk_bytes);
    Tensor t_logits = runner.Allocate(logits_bytes);
    WriteVector(arena, t_qk, PackHalves(qk_h));
    WriteVector(arena, t_logits, initial);
    const float scale = 1.0f / std::sqrt(static_cast<float>(kDm));
    PolicyAttnQkPush push{static_cast<uint32_t>(batch), kDm, scale};
    const std::array<BufferSlice, 2> bindings = {arena.Slice(t_qk),
                                                 arena.Slice(t_logits)};
    runner.Run(KernelId::kPolicyAttnQk, static_cast<uint32_t>(batch), 64, 1,
               &push, sizeof(push), bindings);
    const std::vector<float> out = ReadVector<float>(arena, t_logits);
    const std::vector<float> qk = DecodeHalves(qk_h);
    std::vector<float> expected = initial;
    for (int n = 0; n < batch; ++n) {
      const float* sample_qk = &qk[static_cast<size_t>(n) * 64 * 2 * kDm];
      for (int s = 0; s < 64; ++s) {
        const float* q = sample_qk + s * 2 * kDm;
        for (int j = 0; j < 64; ++j) {
          const float* k = sample_qk + j * 2 * kDm + kDm;
          expected[static_cast<size_t>(n) * kPolicyVecSize + s * 64 + j] =
              DotCpu(q, k, kDm) * scale;
        }
      }
    }
    ExpectCloseVectors(
        out, expected, 2e-3f, 1e-3f,
        ("policy_attn_qk batch=" + std::to_string(batch)).c_str());
  }
}

TEST(ConvAttentionPromotionLogitsTest, MatchesCpuAtBatches) {
  for (int batch : {1, 3, 7, 16, 256}) {
    uint64_t rng = 0x79b2ULL + batch;
    const size_t qk_halves = static_cast<size_t>(batch) * 64 * 2 * kDm;
    std::vector<uint16_t> qk_h(qk_halves);
    for (uint16_t& h : qk_h) h = RandHalfBits(&rng, -1.0f, 1.0f);
    std::vector<uint16_t> ppo_h(4 * kDm);
    for (uint16_t& h : ppo_h) h = RandHalfBits(&rng, -0.5f, 0.5f);
    const size_t logits_count = static_cast<size_t>(batch) * kPolicyVecSize;
    std::vector<float> initial(logits_count, -777.0f);
    for (int n = 0; n < batch; ++n) {
      for (uint32_t i = 0; i < 64 * 64; ++i) {
        initial[static_cast<size_t>(n) * kPolicyVecSize + i] =
            RandFloat(&rng, -4.0f, 4.0f);
      }
    }
    const uint64_t qk_bytes = qk_halves * 2;
    const uint64_t ppo_bytes = ppo_h.size() * 2;
    const uint64_t logits_bytes = logits_count * sizeof(float);
    GpuRunner runner(PlanCapacity({qk_bytes, ppo_bytes, logits_bytes}));
    Arena& arena = runner.Data();
    Tensor t_qk = runner.Allocate(qk_bytes);
    Tensor t_ppo = runner.Allocate(ppo_bytes);
    Tensor t_logits = runner.Allocate(logits_bytes);
    WriteVector(arena, t_qk, PackHalves(qk_h));
    WriteVector(arena, t_ppo, PackHalves(ppo_h));
    WriteVector(arena, t_logits, initial);
    PromotionLogitsPush push{static_cast<uint32_t>(batch), kDm};
    const std::array<BufferSlice, 3> bindings = {
        arena.Slice(t_logits), arena.Slice(t_qk), arena.Slice(t_ppo)};
    runner.Run(KernelId::kPromotionLogits, static_cast<uint32_t>(batch), 1, 1,
               &push, sizeof(push), bindings);
    const std::vector<float> out = ReadVector<float>(arena, t_logits);
    const std::vector<float> qk = DecodeHalves(qk_h);
    const std::vector<float> ppo = DecodeHalves(ppo_h);
    std::vector<float> expected = initial;
    for (int n = 0; n < batch; ++n) {
      float off[8][4];
      for (int w = 0; w < 8; ++w) {
        const float* krow =
            &qk[(static_cast<size_t>(n) * 64 + 56 + w) * 2 * kDm + kDm];
        for (int c = 0; c < 4; ++c) {
          off[w][c] = DotCpu(krow, &ppo[c * kDm], kDm);
        }
      }
      for (int y = 0; y < 8; ++y) {
        for (int x = 0; x < 24; ++x) {
          const int w = x / 3;
          const int c = x % 3;
          const size_t base_idx = static_cast<size_t>(n) * kPolicyVecSize +
                                  (48 + y) * 64 + (56 + w);
          expected[static_cast<size_t>(n) * kPolicyVecSize + 4096 + y * 24 +
                   x] = initial[base_idx] + off[w][c] + off[w][3];
        }
      }
    }
    ExpectCloseVectors(
        out, expected, 2e-3f, 1e-3f,
        ("promotion_logits batch=" + std::to_string(batch)).c_str());
  }
}

TEST(ConvAttentionKernelInfoTest, MatchesShaderMetadata) {
  const ShaderInfo& qk = GetShaderInfo(KernelId::kPolicyAttnQk);
  EXPECT_STREQ(qk.name, "policy_attn_qk");
  EXPECT_EQ(qk.local_size_x, 64u);
  EXPECT_EQ(qk.shared_bytes, 0u);
  EXPECT_EQ(qk.binding_count, 2u);
  EXPECT_FALSE(qk.uses_subgroups);
  const ShaderInfo& promo = GetShaderInfo(KernelId::kPromotionLogits);
  EXPECT_STREQ(promo.name, "promotion_logits");
  EXPECT_EQ(promo.local_size_x, 64u);
  EXPECT_EQ(promo.shared_bytes, 128u);
  EXPECT_EQ(promo.binding_count, 3u);
  EXPECT_FALSE(promo.uses_subgroups);
  const ShaderInfo& se = GetShaderInfo(KernelId::kSeUnit);
  EXPECT_STREQ(se.name, "se_unit");
  EXPECT_EQ(se.local_size_x, 128u);
  EXPECT_EQ(se.shared_bytes, 12800u);
  EXPECT_EQ(se.binding_count, 7u);
  EXPECT_TRUE(se.uses_subgroups);
  EXPECT_EQ(sizeof(PolicyAttnQkPush), 12u);
  EXPECT_EQ(sizeof(PromotionLogitsPush), 8u);
  EXPECT_EQ(sizeof(SeUnitPush), 20u);
}

void RunSeUnitBatch(int batch, uint32_t requested_subgroup_size = 0) {
  const uint32_t c = 192;
  const uint32_t sek = 32;
  uint64_t rng = 0x79c3ULL + batch;
  const size_t x_count = static_cast<size_t>(batch) * 64 * c;
  std::vector<uint16_t> x_h(x_count);
  std::vector<uint16_t> skip_h(x_count);
  std::vector<uint16_t> w1_h(sek * c);
  std::vector<uint16_t> w2_h(2 * c * sek);
  std::vector<float> b1(sek);
  std::vector<float> b2(2 * c);
  for (size_t i = 0; i < x_count; ++i) {
    x_h[i] = RandHalfBits(&rng, -1.0f, 1.0f);
    skip_h[i] = RandHalfBits(&rng, -0.5f, 0.5f);
  }
  for (uint16_t& h : w1_h) h = RandHalfBits(&rng, -0.1f, 0.1f);
  for (uint16_t& h : w2_h) h = RandHalfBits(&rng, -0.05f, 0.05f);
  for (float& v : b1) v = RandFloat(&rng, -0.1f, 0.1f);
  for (float& v : b2) v = RandFloat(&rng, -0.1f, 0.1f);
  const uint64_t cap =
      PlanCapacity({x_count * 2, x_count * 2, w1_h.size() * 2, b1.size() * 4,
                    w2_h.size() * 2, b2.size() * 4, x_count * 2});
  GpuRunner runner(cap, requested_subgroup_size);
  Arena& arena = runner.Data();
  Tensor t_x = runner.Allocate(x_count * 2);
  Tensor t_s = runner.Allocate(x_count * 2);
  Tensor t_w1 = runner.Allocate(w1_h.size() * 2);
  Tensor t_b1 = runner.Allocate(b1.size() * 4);
  Tensor t_w2 = runner.Allocate(w2_h.size() * 2);
  Tensor t_b2 = runner.Allocate(b2.size() * 4);
  Tensor t_y = runner.Allocate(x_count * 2);
  WriteVector(arena, t_x, PackHalves(x_h));
  WriteVector(arena, t_s, PackHalves(skip_h));
  WriteVector(arena, t_w1, PackHalves(w1_h));
  WriteVector(arena, t_b1, b1);
  WriteVector(arena, t_w2, PackHalves(w2_h));
  WriteVector(arena, t_b2, b2);
  SeUnitPush push{static_cast<uint32_t>(batch), c, sek, 3u, 1u};
  const std::array<BufferSlice, 7> bindings = {
      arena.Slice(t_x),  arena.Slice(t_s),  arena.Slice(t_w1),
      arena.Slice(t_b1), arena.Slice(t_w2), arena.Slice(t_b2),
      arena.Slice(t_y)};
  runner.Run(KernelId::kSeUnit, static_cast<uint32_t>(batch), 1, 1, &push,
             sizeof(push), bindings);
  const std::vector<uint16_t> out_h = ReadHalves(arena, t_y);
  const std::vector<float> x = DecodeHalves(x_h);
  const std::vector<float> skip = DecodeHalves(skip_h);
  const std::vector<float> w1 = DecodeHalves(w1_h);
  const std::vector<float> w2 = DecodeHalves(w2_h);
  const std::vector<float> out = DecodeHalves(out_h);
  std::vector<float> expected(x_count);
  for (int n = 0; n < batch; ++n) {
    std::vector<float> avg(c, 0.0f);
    for (uint32_t hw = 0; hw < 64; ++hw) {
      for (uint32_t ch = 0; ch < c; ++ch) {
        avg[ch] += x[(static_cast<size_t>(n) * 64 + hw) * c + ch];
      }
    }
    for (float& v : avg) v /= 64.0f;
    std::vector<float> hid(sek, 0.0f);
    for (uint32_t k = 0; k < sek; ++k) {
      const float acc = b1[k] + DotCpu(avg.data(), &w1[k * c], c);
      hid[k] = ActivateCpu(acc, 3u);
    }
    std::vector<float> sb(2 * c, 0.0f);
    for (uint32_t j = 0; j < 2 * c; ++j) {
      sb[j] = b2[j] + DotCpu(hid.data(), &w2[j * sek], sek);
    }
    for (uint32_t hw = 0; hw < 64; ++hw) {
      for (uint32_t ch = 0; ch < c; ++ch) {
        const size_t idx = (static_cast<size_t>(n) * 64 + hw) * c + ch;
        const float scale = 1.0f / (1.0f + std::exp(-sb[ch]));
        float val = x[idx] * scale + sb[c + ch] + skip[idx];
        val = ActivateCpu(val, 3u);
        expected[idx] = FP16toFP32(FP32toFP16(val));
      }
    }
  }
  ExpectCloseVectors(out, expected, 5e-3f, 2e-3f,
                     ("se_unit C=192 MISH batch=" + std::to_string(batch) +
                      " sg=" + std::to_string(runner.SubgroupSize()))
                         .c_str());
}

TEST(ConvAttentionSeUnitTest, MatchesCpuAtBatches) {
  for (int batch : {1, 3, 7, 16, 256}) RunSeUnitBatch(batch);
}

TEST(ConvAttentionSeUnitTest, ExplicitSubgroupSizes) {
  VulkanContext& context = VulkanContext::Get(0);
  int tested = 0;
  for (uint32_t subgroup_size : {8u, 16u, 32u}) {
    try {
      context.ResolveSubgroupSize(subgroup_size);
    } catch (const Exception&) {
      continue;
    }
    RunSeUnitBatch(1, subgroup_size);
    tested++;
  }
  EXPECT_GT(tested, 0);
}

TEST(ConvAttentionConv3x3DirectTest, MatchesCpuAtBatches) {
  const int c = 192;
  for (int batch : {1, 3, 7, 16, 256}) {
    const int tokens = batch * 64;
    uint64_t rng = 0x79d4ULL + batch * 17;
    std::vector<uint16_t> x_h(static_cast<size_t>(tokens) * c);
    std::vector<uint16_t> w_h(static_cast<size_t>(c) * 9 * c);
    std::vector<float> bias(c);
    for (uint16_t& h : x_h) h = RandHalfBits(&rng, -1.0f, 1.0f);
    for (uint16_t& h : w_h) h = RandHalfBits(&rng, -0.08f, 0.08f);
    for (float& v : bias) v = RandFloat(&rng, -0.1f, 0.1f);
    const uint64_t x_bytes = static_cast<uint64_t>(tokens) * c * 2;
    const uint64_t w_bytes = static_cast<uint64_t>(c) * 9 * c * 2;
    const uint64_t y_bytes = x_bytes;
    GpuRunner runner(
        PlanCapacity({x_bytes, w_bytes, bias.size() * 4, y_bytes}));
    Arena& arena = runner.Data();
    Tensor t_x = runner.Allocate(x_bytes);
    Tensor t_w = runner.Allocate(w_bytes);
    Tensor t_b = runner.Allocate(bias.size() * 4);
    Tensor t_y = runner.Allocate(y_bytes);
    WriteVector(arena, t_x, PackHalves(x_h));
    WriteVector(arena, t_w, PackHalves(w_h));
    WriteVector(arena, t_b, bias);
    Conv3x3DirectPush push{static_cast<uint32_t>(batch),
                           static_cast<uint32_t>(c),
                           static_cast<uint32_t>(c),
                           static_cast<uint32_t>(c),
                           3u,
                           1u};
    const std::array<BufferSlice, 5> bindings = {
        arena.Slice(t_x), arena.Slice(t_w), arena.Slice(t_b), arena.Slice(t_x),
        arena.Slice(t_y)};
    const uint32_t grid_x =
        static_cast<uint32_t>(DivUp(static_cast<uint64_t>(tokens), 4));
    const uint32_t grid_y = static_cast<uint32_t>(
        DivUp(static_cast<uint64_t>(c), (128 / runner.SubgroupSize()) * 8));
    runner.Run(KernelId::kConv3x3Direct, grid_x, grid_y, 1, &push, sizeof(push),
               bindings);
    const std::vector<uint16_t> out_h = ReadHalves(arena, t_y);
    const std::vector<float> x = DecodeHalves(x_h);
    const std::vector<float> w = DecodeHalves(w_h);
    const std::vector<float> out = DecodeHalves(out_h);
    std::vector<float> expected(static_cast<size_t>(tokens) * c);
    for (int n = 0; n < batch; ++n) {
      for (int y = 0; y < 8; ++y) {
        for (int xx = 0; xx < 8; ++xx) {
          const int row = n * 64 + y * 8 + xx;
          for (int co = 0; co < c; ++co) {
            float acc = bias[co];
            for (int ky = 0; ky < 3; ++ky) {
              for (int kx = 0; kx < 3; ++kx) {
                const int iy = y + ky - 1;
                const int ix = xx + kx - 1;
                if (iy < 0 || iy >= 8 || ix < 0 || ix >= 8) continue;
                const int tap = ky * 3 + kx;
                const float* xrow =
                    &x[(static_cast<size_t>(n) * 64 + iy * 8 + ix) * c];
                const float* wrow = &w[(static_cast<size_t>(co) * 9 + tap) * c];
                acc += DotCpu(xrow, wrow, c);
              }
            }
            expected[static_cast<size_t>(row) * c + co] =
                FP16toFP32(FP32toFP16(ActivateCpu(acc, 3u)));
          }
        }
      }
    }
    ExpectCloseVectors(
        out, expected, 5e-3f, 2e-3f,
        ("conv3x3_direct C=192 MISH batch=" + std::to_string(batch)).c_str());
  }
}

TEST(ConvAttentionGemmF16TiledTest, MatchesSeluPolicyEmbeddingAtBatches) {
  const int c = 192;
  for (int batch : {1, 3, 7, 16, 256}) {
    const int m = batch * 64;
    const int k = c;
    const int n = c;
    uint64_t rng = 0x79e5ULL + batch;
    std::vector<uint16_t> a_h(static_cast<size_t>(m) * k);
    std::vector<uint16_t> w_h(static_cast<size_t>(n) * k);
    std::vector<float> bias(n);
    for (uint16_t& h : a_h) h = RandHalfBits(&rng, -1.0f, 1.0f);
    for (uint16_t& h : w_h) h = RandHalfBits(&rng, -0.1f, 0.1f);
    for (float& v : bias) v = RandFloat(&rng, -0.2f, 0.2f);
    const uint64_t a_bytes = static_cast<uint64_t>(m) * k * 2;
    const uint64_t w_bytes = static_cast<uint64_t>(n) * k * 2;
    const uint64_t out_bytes = static_cast<uint64_t>(m) * n * 2;
    GpuRunner runner(
        PlanCapacity({a_bytes, w_bytes, bias.size() * 4, out_bytes}));
    Arena& arena = runner.Data();
    Tensor t_a = runner.Allocate(a_bytes);
    Tensor t_w = runner.Allocate(w_bytes);
    Tensor t_b = runner.Allocate(bias.size() * 4);
    Tensor t_c = runner.Allocate(out_bytes);
    WriteVector(arena, t_a, PackHalves(a_h));
    WriteVector(arena, t_w, PackHalves(w_h));
    WriteVector(arena, t_b, bias);
    GemmF16TiledPush push{static_cast<uint32_t>(m),
                          static_cast<uint32_t>(k),
                          static_cast<uint32_t>(n),
                          static_cast<uint32_t>(n),
                          4u,
                          1u,
                          0u,
                          0u,
                          1.0f};
    const std::array<BufferSlice, 5> bindings = {
        arena.Slice(t_a), arena.Slice(t_w), arena.Slice(t_b), arena.Slice(t_a),
        arena.Slice(t_c)};
    const uint32_t grid_x = static_cast<uint32_t>(DivUp(m, 2));
    const uint32_t grid_y =
        static_cast<uint32_t>(DivUp(n, (128 / runner.SubgroupSize()) * 8));
    runner.Run(KernelId::kGemmF16Tiled, grid_x, grid_y, 1, &push, sizeof(push),
               bindings);
    const std::vector<uint16_t> out_h = ReadHalves(arena, t_c);
    const std::vector<float> a = DecodeHalves(a_h);
    const std::vector<float> w = DecodeHalves(w_h);
    const std::vector<float> out = DecodeHalves(out_h);
    std::vector<float> expected(static_cast<size_t>(m) * n);
    for (int row = 0; row < m; ++row) {
      for (int col = 0; col < n; ++col) {
        const float acc = DotCpu(&a[static_cast<size_t>(row) * k],
                                 &w[static_cast<size_t>(col) * k], k) +
                          bias[col];
        expected[static_cast<size_t>(row) * n + col] =
            FP16toFP32(FP32toFP16(ActivateCpu(acc, 4u)));
      }
    }
    ExpectCloseVectors(
        out, expected, 4e-3f, 1.5e-3f,
        ("gemm_f16_tiled SELU batch=" + std::to_string(batch)).c_str());
  }
}

TEST(ConvAttentionGemmF16TiledTest, OutputPitchMatchesQkLayout) {
  const uint32_t m = 64;
  const uint32_t k = kDm;
  const uint32_t n = kDm;
  const uint32_t npad = 2 * kDm;
  uint64_t rng = 0x79f6ULL;
  std::vector<uint16_t> a_h(static_cast<size_t>(m) * k);
  std::vector<uint16_t> w_h(static_cast<size_t>(n) * k);
  std::vector<float> bias(n);
  std::vector<uint16_t> sentinel(static_cast<size_t>(m) * npad, 0xbeefu);
  for (uint16_t& h : a_h) h = RandHalfBits(&rng, -1.0f, 1.0f);
  for (uint16_t& h : w_h) h = RandHalfBits(&rng, -0.1f, 0.1f);
  for (float& v : bias) v = RandFloat(&rng, -0.2f, 0.2f);
  const uint64_t a_bytes = static_cast<uint64_t>(m) * k * 2;
  const uint64_t w_bytes = static_cast<uint64_t>(n) * k * 2;
  const uint64_t out_bytes = static_cast<uint64_t>(m) * npad * 2;
  GpuRunner runner(
      PlanCapacity({a_bytes, w_bytes, bias.size() * 4, out_bytes}));
  Arena& arena = runner.Data();
  Tensor t_a = runner.Allocate(a_bytes);
  Tensor t_w = runner.Allocate(w_bytes);
  Tensor t_b = runner.Allocate(bias.size() * 4);
  Tensor t_c = runner.Allocate(out_bytes);
  WriteVector(arena, t_a, PackHalves(a_h));
  WriteVector(arena, t_w, PackHalves(w_h));
  WriteVector(arena, t_b, bias);
  const std::vector<float> a = DecodeHalves(a_h);
  const std::vector<float> w = DecodeHalves(w_h);
  std::vector<float> expected_active(static_cast<size_t>(m) * n);
  for (uint32_t row = 0; row < m; ++row) {
    for (uint32_t col = 0; col < n; ++col) {
      expected_active[static_cast<size_t>(row) * n + col] =
          FP16toFP32(FP32toFP16(DotCpu(&a[static_cast<size_t>(row) * k],
                                       &w[static_cast<size_t>(col) * k], k) +
                                bias[col]));
    }
  }
  const uint32_t grid_x = static_cast<uint32_t>(DivUp(m, 2));
  const uint32_t grid_y =
      static_cast<uint32_t>(DivUp(n, (128 / runner.SubgroupSize()) * 8));
  // Q writes columns [0, kDm) of the [m][2*kDm] pitch; the K half stays put.
  {
    WriteVector(arena, t_c, PackHalves(sentinel));
    GemmF16TiledPush push{m, k, n, npad, 0u, 1u, 0u, 0u, 1.0f};
    const std::array<BufferSlice, 5> bindings = {
        arena.Slice(t_a), arena.Slice(t_w), arena.Slice(t_b), arena.Slice(t_a),
        arena.Slice(t_c)};
    runner.Run(KernelId::kGemmF16Tiled, grid_x, grid_y, 1, &push, sizeof(push),
               bindings);
    const std::vector<uint16_t> out_h = ReadHalves(arena, t_c);
    std::vector<float> actual_active(static_cast<size_t>(m) * n);
    for (uint32_t row = 0; row < m; ++row) {
      for (uint32_t col = 0; col < n; ++col) {
        actual_active[static_cast<size_t>(row) * n + col] =
            FP16toFP32(out_h[row * npad + col]);
      }
      for (uint32_t col = n; col < npad; ++col) {
        ASSERT_EQ(out_h[row * npad + col], 0xbeefu)
            << "Q run touched K columns row=" << row << " col=" << col;
      }
    }
    ExpectCloseVectors(actual_active, expected_active, 4e-3f, 1.5e-3f,
                       "gemm_f16_tiled Q columns");
  }
  // K writes columns [kDm, 2*kDm) via DST_COL_OFFSET, leaving Q untouched.
  {
    WriteVector(arena, t_c, PackHalves(sentinel));
    GemmF16TiledPush push{m, k, n, npad, 0u, 1u, 0u, n, 1.0f};
    const std::array<BufferSlice, 5> bindings = {
        arena.Slice(t_a), arena.Slice(t_w), arena.Slice(t_b), arena.Slice(t_a),
        arena.Slice(t_c)};
    runner.Run(KernelId::kGemmF16Tiled, grid_x, grid_y, 1, &push, sizeof(push),
               bindings);
    const std::vector<uint16_t> out_h = ReadHalves(arena, t_c);
    std::vector<float> actual_active(static_cast<size_t>(m) * n);
    for (uint32_t row = 0; row < m; ++row) {
      for (uint32_t col = 0; col < n; ++col) {
        ASSERT_EQ(out_h[row * npad + col], 0xbeefu)
            << "K run touched Q columns row=" << row << " col=" << col;
        actual_active[static_cast<size_t>(row) * n + col] =
            FP16toFP32(out_h[row * npad + n + col]);
      }
    }
    ExpectCloseVectors(actual_active, expected_active, 4e-3f, 1.5e-3f,
                       "gemm_f16_tiled K columns");
  }
}

// ---- ConvAttention validator helpers and tests (no GPU needed) ----

void SetLayerF32(pblczero::Weights::Layer* layer,
                 const std::vector<float>& values) {
  layer->set_encoding(pblczero::Weights::Layer::FLOAT32);
  layer->set_min_val(-1.0f);
  layer->set_max_val(1.0f);
  layer->mutable_dims()->clear();
  layer->add_dims(static_cast<uint32_t>(values.size()));
  layer->set_params(
      std::string_view(reinterpret_cast<const char*>(values.data()),
                       values.size() * sizeof(float)));
}

void SetConvBlockF32(pblczero::Weights::ConvBlock* block, int out_channels,
                     int in_channels, int taps, float weight,
                     float bias = 0.0f) {
  SetLayerF32(
      block->mutable_weights(),
      std::vector<float>(static_cast<size_t>(out_channels) * in_channels * taps,
                         weight));
  SetLayerF32(block->mutable_biases(), std::vector<float>(out_channels, bias));
}

pblczero::Weights MakeMinimalT79Weights() {
  pblczero::Weights weights;
  SetConvBlockF32(weights.mutable_input(), 192, 112, 9, 0.01f);
  auto* residual = weights.add_residual();
  SetConvBlockF32(residual->mutable_conv1(), 192, 192, 9, 0.01f);
  SetConvBlockF32(residual->mutable_conv2(), 192, 192, 9, 0.01f);
  auto* se = residual->mutable_se();
  SetLayerF32(se->mutable_w1(), std::vector<float>(32 * 192, 0.01f));
  SetLayerF32(se->mutable_b1(), std::vector<float>(32, 0.0f));
  SetLayerF32(se->mutable_w2(), std::vector<float>(2 * 192 * 32, 0.01f));
  SetLayerF32(se->mutable_b2(), std::vector<float>(2 * 192, 0.0f));
  SetLayerF32(weights.mutable_ip_pol_w(), std::vector<float>(192 * 192, 0.01f));
  SetLayerF32(weights.mutable_ip_pol_b(), std::vector<float>(192, 0.0f));
  SetLayerF32(weights.mutable_ip2_pol_w(),
              std::vector<float>(192 * 192, 0.01f));
  SetLayerF32(weights.mutable_ip2_pol_b(), std::vector<float>(192, 0.0f));
  SetLayerF32(weights.mutable_ip3_pol_w(),
              std::vector<float>(192 * 192, 0.01f));
  SetLayerF32(weights.mutable_ip3_pol_b(), std::vector<float>(192, 0.0f));
  SetLayerF32(weights.mutable_ip4_pol_w(), std::vector<float>(4 * 192, 0.01f));
  SetConvBlockF32(weights.mutable_value(), 32, 192, 1, 0.01f);
  SetLayerF32(weights.mutable_ip1_val_w(),
              std::vector<float>(128 * 32 * 64, 0.01f));
  SetLayerF32(weights.mutable_ip1_val_b(), std::vector<float>(128, 0.0f));
  SetLayerF32(weights.mutable_ip2_val_w(), std::vector<float>(3 * 128, 0.01f));
  SetLayerF32(weights.mutable_ip2_val_b(), std::vector<float>(3, 0.0f));
  SetConvBlockF32(weights.mutable_moves_left(), 8, 192, 1, 0.01f);
  SetLayerF32(weights.mutable_ip1_mov_w(),
              std::vector<float>(128 * 8 * 64, 0.01f));
  SetLayerF32(weights.mutable_ip1_mov_b(), std::vector<float>(128, 0.0f));
  SetLayerF32(weights.mutable_ip2_mov_w(), std::vector<float>(128, 0.01f));
  SetLayerF32(weights.mutable_ip2_mov_b(), std::vector<float>(1, 0.0f));
  return weights;
}

pblczero::Net MakeValidT79FormatNet() {
  pblczero::Net net;
  net.mutable_format()->set_weights_encoding(pblczero::Format::LINEAR16);
  auto* nf = net.mutable_format()->mutable_network_format();
  nf->set_input(pblczero::NetworkFormat::INPUT_CLASSICAL_112_PLANE);
  nf->set_output(pblczero::NetworkFormat::OUTPUT_WDL);
  nf->set_network(pblczero::NetworkFormat::NETWORK_SE_WITH_HEADFORMAT);
  nf->set_policy(pblczero::NetworkFormat::POLICY_ATTENTION);
  nf->set_value(pblczero::NetworkFormat::VALUE_WDL);
  nf->set_moves_left(pblczero::NetworkFormat::MOVES_LEFT_V1);
  nf->set_default_activation(pblczero::NetworkFormat::DEFAULT_ACTIVATION_MISH);
  nf->set_input_embedding(pblczero::NetworkFormat::INPUT_EMBEDDING_NONE);
  return net;
}

TEST(ConvAttentionValidatorTest, AcceptsMinimalWeights) {
  pblczero::Weights weights = MakeMinimalT79Weights();
  EXPECT_NO_THROW(ValidateConvAttentionWeights(weights));
  MultiHeadWeights folded(weights);
  EXPECT_NO_THROW(ValidateFoldedConvAttentionWeights(folded));

  auto* input = weights.mutable_input();
  SetLayerF32(input->mutable_bn_means(), std::vector<float>(192, 0.0f));
  SetLayerF32(input->mutable_bn_stddivs(), std::vector<float>(192, 1.0f));
  SetLayerF32(input->mutable_bn_gammas(), std::vector<float>(192, 1.0f));
  SetLayerF32(input->mutable_bn_betas(), std::vector<float>(192, 0.0f));
  EXPECT_NO_THROW(ValidateConvAttentionWeights(weights));
  MultiHeadWeights folded_bn(weights);
  EXPECT_NO_THROW(ValidateFoldedConvAttentionWeights(folded_bn));
}

TEST(ConvAttentionValidatorTest, RejectsInt8AndMalformedLayers) {
  {
    pblczero::Weights weights = MakeMinimalT79Weights();
    weights.mutable_ip_pol_w()->set_encoding(
        static_cast<pblczero::Weights::Layer::Encoding>(5));
    try {
      ValidateConvAttentionWeights(weights);
      FAIL() << "INT8 encoding should be rejected";
    } catch (const Exception& e) {
      EXPECT_NE(std::string(e.what()).find("INT8"), std::string::npos)
          << e.what();
    }
  }
  {
    pblczero::Weights weights = MakeMinimalT79Weights();
    weights.mutable_ip_emb_w()->set_encoding(
        static_cast<pblczero::Weights::Layer::Encoding>(5));
    try {
      ValidateConvAttentionWeights(weights);
      FAIL() << "unused INT8 encoding should be rejected";
    } catch (const Exception& e) {
      EXPECT_NE(std::string(e.what()).find("INT8"), std::string::npos)
          << e.what();
    }
  }
  {
    pblczero::Weights weights = MakeMinimalT79Weights();
    weights.mutable_ip4_pol_w()->set_encoding(
        pblczero::Weights::Layer::UNKNOWN_ENCODING);
    try {
      ValidateConvAttentionWeights(weights);
      FAIL() << "unknown encoding should be rejected";
    } catch (const Exception& e) {
      EXPECT_NE(std::string(e.what()).find("unsupported layer encoding"),
                std::string::npos)
          << e.what();
    }
  }
  {
    pblczero::Weights weights = MakeMinimalT79Weights();
    auto* w = weights.mutable_ip2_val_w();
    std::vector<float> values(3 * 128, 1.0f);
    values[3] = std::numeric_limits<float>::quiet_NaN();
    SetLayerF32(w, values);
    try {
      ValidateConvAttentionWeights(weights);
      FAIL() << "NaN layer should be rejected";
    } catch (const Exception& e) {
      EXPECT_NE(std::string(e.what()).find("non-finite"), std::string::npos)
          << e.what();
    }
    values[3] = std::numeric_limits<float>::infinity();
    SetLayerF32(w, values);
    EXPECT_THROW(ValidateConvAttentionWeights(weights), Exception);
    w->set_min_val(std::numeric_limits<float>::quiet_NaN());
    try {
      ValidateConvAttentionWeights(weights);
      FAIL() << "NaN min_val should be rejected";
    } catch (const Exception& e) {
      EXPECT_NE(std::string(e.what()).find("non-finite min_val"),
                std::string::npos)
          << e.what();
    }
    w->set_min_val(-1.0f);
    w->set_max_val(std::numeric_limits<float>::infinity());
    try {
      ValidateConvAttentionWeights(weights);
      FAIL() << "Inf max_val should be rejected";
    } catch (const Exception& e) {
      EXPECT_NE(std::string(e.what()).find("non-finite max_val"),
                std::string::npos)
          << e.what();
    }
  }
  {
    pblczero::Weights weights = MakeMinimalT79Weights();
    auto* w = weights.mutable_ip4_pol_w();
    w->set_params(std::string_view("abc", 3));
    try {
      ValidateConvAttentionWeights(weights);
      FAIL() << "unaligned FLOAT32 params should be rejected";
    } catch (const Exception& e) {
      EXPECT_NE(std::string(e.what()).find("not divisible by element size"),
                std::string::npos)
          << e.what();
    }
    w->set_params(std::string_view("abcd", 4));
    w->mutable_dims()->clear();
    w->add_dims(3);
    w->add_dims(3);
    try {
      ValidateConvAttentionWeights(weights);
      FAIL() << "dims mismatch should be rejected";
    } catch (const Exception& e) {
      EXPECT_NE(std::string(e.what()).find("dims do not match"),
                std::string::npos)
          << e.what();
    }
    w->mutable_dims()->clear();
    w->add_dims(0);
    try {
      ValidateConvAttentionWeights(weights);
      FAIL() << "zero dimension should be rejected";
    } catch (const Exception& e) {
      EXPECT_NE(std::string(e.what()).find("zero dimension"), std::string::npos)
          << e.what();
    }
    w->mutable_dims()->clear();
    w->add_dims(0x80000000u);
    w->add_dims(0x80000000u);
    EXPECT_THROW(ValidateConvAttentionWeights(weights), Exception);
    w->Clear();
    try {
      ValidateConvAttentionWeights(weights);
      FAIL() << "missing required layer should be rejected";
    } catch (const Exception& e) {
      EXPECT_NE(std::string(e.what()).find("missing tensor"), std::string::npos)
          << e.what();
    }
  }
  {
    pblczero::Weights weights = MakeMinimalT79Weights();
    SetConvBlockF32(weights.mutable_input(), 128, 112, 9, 0.01f);
    try {
      ValidateConvAttentionWeights(weights);
      FAIL() << "ConvAttention C=128 should be rejected";
    } catch (const Exception& e) {
      EXPECT_NE(std::string(e.what()).find("residual[0].conv1.weights"),
                std::string::npos)
          << e.what();
    }
  }
  {
    pblczero::Weights weights = MakeMinimalT79Weights();
    SetConvBlockF32(weights.mutable_residual(0)->mutable_conv1(), 128, 192, 9,
                    0.01f);
    EXPECT_THROW(ValidateConvAttentionWeights(weights), Exception);
  }
  {
    pblczero::Weights weights = MakeMinimalT79Weights();
    SetConvBlockF32(weights.mutable_value(), 16, 192, 1, 0.01f);
    try {
      ValidateConvAttentionWeights(weights);
      FAIL() << "ConvAttention value channels 16 should be rejected";
    } catch (const Exception& e) {
      EXPECT_NE(std::string(e.what()).find("ip1_val_w"), std::string::npos)
          << e.what();
    }
  }
  {
    pblczero::Weights weights = MakeMinimalT79Weights();
    SetConvBlockF32(weights.mutable_moves_left(), 4, 192, 1, 0.01f);
    try {
      ValidateConvAttentionWeights(weights);
      FAIL() << "ConvAttention moves-left channels 4 should be rejected";
    } catch (const Exception& e) {
      EXPECT_NE(std::string(e.what()).find("moves_left"), std::string::npos)
          << e.what();
    }
  }
  {
    pblczero::Weights weights = MakeMinimalT79Weights();
    SetLayerF32(weights.mutable_ip_pol_b(), std::vector<float>(128, 0.0f));
    try {
      ValidateConvAttentionWeights(weights);
      FAIL() << "ConvAttention d_model=128 should be rejected";
    } catch (const Exception& e) {
      EXPECT_NE(std::string(e.what()).find("ip_pol_w"), std::string::npos)
          << e.what();
    }
  }
  {
    pblczero::Weights weights = MakeMinimalT79Weights();
    SetLayerF32(weights.mutable_residual(0)->mutable_se()->mutable_b1(),
                std::vector<float>(16, 0.0f));
    try {
      ValidateConvAttentionWeights(weights);
      FAIL() << "ConvAttention se_hidden=16 should be rejected";
    } catch (const Exception& e) {
      EXPECT_NE(std::string(e.what()).find("SE hidden size"), std::string::npos)
          << e.what();
    }
  }
  {
    pblczero::Weights weights = MakeMinimalT79Weights();
    weights.mutable_residual()->clear();
    try {
      ValidateConvAttentionWeights(weights);
      FAIL() << "empty residual tower should be rejected";
    } catch (const Exception& e) {
      EXPECT_NE(std::string(e.what()).find("missing residual tower"),
                std::string::npos)
          << e.what();
    }
  }
}

TEST(ConvAttentionValidatorTest, RejectsSmuggledFieldsAndAsymmetricBn) {
  const auto expect_rejection = [](const pblczero::Weights& weights,
                                   const std::string& needle) {
    try {
      ValidateConvAttentionWeights(weights);
      FAIL() << "Expected rejection: " << needle;
    } catch (const Exception& e) {
      EXPECT_NE(std::string(e.what()).find(needle), std::string::npos)
          << e.what();
    }
  };
  {
    pblczero::Weights weights = MakeMinimalT79Weights();
    weights.mutable_policy_heads();
    expect_rejection(weights, "policy_heads");
  }
  {
    pblczero::Weights weights = MakeMinimalT79Weights();
    weights.mutable_value_heads();
    expect_rejection(weights, "value_heads");
  }
  {
    pblczero::Weights weights = MakeMinimalT79Weights();
    weights.add_pol_encoder();
    expect_rejection(weights, "pol_encoder_head_count");
  }
  {
    pblczero::Weights weights = MakeMinimalT79Weights();
    weights.add_encoder();
    expect_rejection(weights, "Attention encoder body");
  }
  {
    pblczero::Weights weights = MakeMinimalT79Weights();
    weights.mutable_smolgen_w();
    expect_rejection(weights, "Smolgen");
  }
  {
    pblczero::Weights weights = MakeMinimalT79Weights();
    weights.mutable_smolgen_b();
    expect_rejection(weights, "Smolgen");
  }
  {
    pblczero::Weights weights = MakeMinimalT79Weights();
    weights.mutable_policy1();
    expect_rejection(weights, "Legacy policy convolution");
  }
  {
    pblczero::Weights weights = MakeMinimalT79Weights();
    weights.mutable_policy();
    expect_rejection(weights, "Legacy policy convolution");
  }
  {
    pblczero::Weights weights = MakeMinimalT79Weights();
    auto* input = weights.mutable_input();
    SetLayerF32(input->mutable_bn_means(), std::vector<float>(192, 0.0f));
    expect_rejection(weights, "bn_stddivs");
  }
  {
    pblczero::Weights weights = MakeMinimalT79Weights();
    auto* input = weights.mutable_input();
    SetLayerF32(input->mutable_bn_stddivs(), std::vector<float>(192, 1.0f));
    expect_rejection(weights, "partial batch-norm parameters");
  }
  {
    pblczero::Weights weights = MakeMinimalT79Weights();
    auto* input = weights.mutable_input();
    SetLayerF32(input->mutable_bn_means(), std::vector<float>(192, 0.0f));
    SetLayerF32(input->mutable_bn_stddivs(), std::vector<float>(192, 1.0f));
    SetLayerF32(input->mutable_bn_gammas(), std::vector<float>(192, 1.0f));
    expect_rejection(weights, "bn_gammas");
  }
  {
    pblczero::Weights weights = MakeMinimalT79Weights();
    auto* input = weights.mutable_input();
    SetLayerF32(input->mutable_bn_means(), std::vector<float>(192, 0.0f));
    SetLayerF32(input->mutable_bn_stddivs(), std::vector<float>(192, 1.0f));
    SetLayerF32(input->mutable_bn_betas(), std::vector<float>(192, 0.0f));
    expect_rejection(weights, "bn_gammas");
  }
  {
    pblczero::Weights weights = MakeMinimalT79Weights();
    auto* input = weights.mutable_input();
    SetLayerF32(input->mutable_bn_means(), std::vector<float>(192, 0.0f));
    SetLayerF32(input->mutable_bn_stddivs(), std::vector<float>(192, 0.0f));
    expect_rejection(weights, "bn_stddivs");
  }
  {
    pblczero::Weights weights = MakeMinimalT79Weights();
    auto* input = weights.mutable_input();
    SetLayerF32(input->mutable_bn_means(), std::vector<float>(192, 0.0f));
    SetLayerF32(input->mutable_bn_stddivs(), std::vector<float>(192, -1.0f));
    expect_rejection(weights, "bn_stddivs");
  }
  {
    pblczero::Weights weights = MakeMinimalT79Weights();
    auto* input = weights.mutable_input();
    SetLayerF32(input->mutable_bn_means(), std::vector<float>(191, 0.0f));
    SetLayerF32(input->mutable_bn_stddivs(), std::vector<float>(191, 1.0f));
    expect_rejection(weights, "biases and bn_means channel count mismatch");
  }
  {
    pblczero::Weights weights = MakeMinimalT79Weights();
    auto* input = weights.mutable_input();
    SetLayerF32(input->mutable_bn_means(), std::vector<float>(192, 0.0f));
    SetLayerF32(input->mutable_bn_stddivs(), std::vector<float>(192, 1.0f));
    std::vector<float> means(192, 0.0f);
    means[5] = std::numeric_limits<float>::quiet_NaN();
    SetLayerF32(input->mutable_bn_means(), means);
    expect_rejection(weights, "non-finite");
  }
}

TEST(ConvAttentionValidatorTest, RejectsPostBnFoldOverflow) {
  {
    pblczero::Weights raw = MakeMinimalT79Weights();
    auto* input = raw.mutable_input();
    SetLayerF32(input->mutable_weights(),
                std::vector<float>(192 * 112 * 9, 1.0e30f));
    SetLayerF32(input->mutable_bn_means(), std::vector<float>(192, 0.0f));
    SetLayerF32(input->mutable_bn_stddivs(), std::vector<float>(192, 1.0f));
    SetLayerF32(input->mutable_bn_gammas(), std::vector<float>(192, 1.0e30f));
    SetLayerF32(input->mutable_bn_betas(), std::vector<float>(192, 0.0f));
    EXPECT_NO_THROW(ValidateConvAttentionWeights(raw));
    MultiHeadWeights folded(raw);
    try {
      ValidateFoldedConvAttentionWeights(folded);
      FAIL() << "Post-BN-fold non-finite weights should be rejected";
    } catch (const Exception& e) {
      EXPECT_NE(std::string(e.what()).find("non-finite"), std::string::npos)
          << e.what();
    }
    WeightsFile net = MakeValidT79FormatNet();
    *net.mutable_weights() = raw;
    OptionsDict options;
    options.Set<int>("gpu", 999);
    try {
      MakeVulkanNetwork<fp16>(std::optional<WeightsFile>(net), options);
      FAIL() << "Post-BN-fold overflow should be rejected before GPU init";
    } catch (const Exception& e) {
      EXPECT_NE(std::string(e.what()).find("non-finite"), std::string::npos)
          << e.what();
      EXPECT_EQ(std::string(e.what()).find("Invalid GPU Id"), std::string::npos)
          << e.what();
    }
  }
  {
    pblczero::Weights raw = MakeMinimalT79Weights();
    SetLayerF32(raw.mutable_input()->mutable_weights(),
                std::vector<float>(192 * 112 * 9, 1.0e30f));
    EXPECT_NO_THROW(ValidateConvAttentionWeights(raw));
    MultiHeadWeights folded(raw);
    try {
      ValidateFoldedConvAttentionWeights(folded);
      FAIL() << "Out-of-FP16-range folded weights should be rejected";
    } catch (const Exception& e) {
      EXPECT_NE(std::string(e.what()).find("exceeds FP16 range"),
                std::string::npos)
          << e.what();
    }
  }
}

TEST(ConvAttentionFormatTest, RejectsAttentionWithReluActivation) {
  WeightsFile net = MakeValidT79FormatNet();
  *net.mutable_weights() = MakeMinimalT79Weights();
  net.mutable_format()->mutable_network_format()->set_default_activation(
      pblczero::NetworkFormat::DEFAULT_ACTIVATION_RELU);
  const OptionsDict options;
  try {
    MakeVulkanNetwork<fp16>(std::optional<WeightsFile>(net), options);
    FAIL() << "Attention-policy network with RELU should be rejected";
  } catch (const Exception& e) {
    EXPECT_NE(std::string(e.what()).find("DEFAULT_ACTIVATION_MISH"),
              std::string::npos)
        << e.what();
  }
}

std::vector<float> PatternT79Values(size_t count, uint64_t seed, float scale,
                                    float offset = 0.0f) {
  std::vector<float> values(count);
  uint64_t state = seed;
  for (size_t i = 0; i < count; ++i) {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    const int r = static_cast<int>((state >> 33) % 2001ULL) - 1000;
    values[i] = offset + scale * (static_cast<float>(r) / 1000.0f);
  }
  return values;
}

void SetT79LayerPattern(pblczero::Weights::Layer* layer, size_t count,
                        uint64_t seed, float scale, float offset = 0.0f) {
  SetLayerF32(layer, PatternT79Values(count, seed, scale, offset));
}

void SetT79ConvBlockPattern(pblczero::Weights::ConvBlock* block,
                            int out_channels, int in_channels, int taps,
                            uint64_t seed, float scale = 0.02f) {
  SetT79LayerPattern(block->mutable_weights(),
                     static_cast<size_t>(out_channels) * in_channels * taps,
                     seed, scale);
  SetT79LayerPattern(block->mutable_biases(), out_channels, seed + 1, 0.02f);
}

pblczero::Weights MakeGenericT79Weights(int channels, int se_hidden) {
  constexpr int policy_embedding = 72;
  constexpr int policy_d_model = 48;
  constexpr int value_channels = 16;
  constexpr int hidden_value = 64;
  constexpr int moves_channels = 16;
  constexpr int hidden_moves = 80;
  pblczero::Weights weights;
  SetT79ConvBlockPattern(weights.mutable_input(), channels, 112, 9, 0x7901ULL);
  for (int b = 0; b < 2; ++b) {
    auto* residual = weights.add_residual();
    const uint64_t base = 0x7910ULL + b * 100ULL;
    SetT79ConvBlockPattern(residual->mutable_conv1(), channels, channels, 9,
                           base);
    SetT79ConvBlockPattern(residual->mutable_conv2(), channels, channels, 9,
                           base + 10);
    auto* se = residual->mutable_se();
    SetT79LayerPattern(se->mutable_w1(),
                       static_cast<size_t>(se_hidden) * channels, base + 20,
                       0.02f);
    SetT79LayerPattern(se->mutable_b1(), se_hidden, base + 21, 0.02f);
    SetT79LayerPattern(se->mutable_w2(),
                       static_cast<size_t>(2) * channels * se_hidden, base + 22,
                       0.02f);
    SetT79LayerPattern(se->mutable_b2(), static_cast<size_t>(2) * channels,
                       base + 23, 0.02f);
  }
  SetT79LayerPattern(weights.mutable_ip_pol_w(),
                     static_cast<size_t>(policy_embedding) * channels,
                     0x7a01ULL, 0.02f);
  SetT79LayerPattern(weights.mutable_ip_pol_b(), policy_embedding, 0x7a02ULL,
                     0.02f);
  SetT79LayerPattern(weights.mutable_ip2_pol_w(),
                     static_cast<size_t>(policy_d_model) * policy_embedding,
                     0x7a03ULL, 0.02f);
  SetT79LayerPattern(weights.mutable_ip2_pol_b(), policy_d_model, 0x7a04ULL,
                     0.02f);
  SetT79LayerPattern(weights.mutable_ip3_pol_w(),
                     static_cast<size_t>(policy_d_model) * policy_embedding,
                     0x7a05ULL, 0.02f);
  SetT79LayerPattern(weights.mutable_ip3_pol_b(), policy_d_model, 0x7a06ULL,
                     0.02f);
  SetT79LayerPattern(weights.mutable_ip4_pol_w(), 4 * policy_d_model, 0x7a07ULL,
                     0.02f);
  SetT79ConvBlockPattern(weights.mutable_value(), value_channels, channels, 1,
                         0x7b01ULL);
  SetT79LayerPattern(weights.mutable_ip1_val_w(),
                     static_cast<size_t>(hidden_value) * value_channels * 64,
                     0x7b02ULL, 0.02f);
  SetT79LayerPattern(weights.mutable_ip1_val_b(), hidden_value, 0x7b03ULL,
                     0.02f);
  SetT79LayerPattern(weights.mutable_ip2_val_w(), 3 * hidden_value, 0x7b04ULL,
                     0.02f);
  SetT79LayerPattern(weights.mutable_ip2_val_b(), 3, 0x7b05ULL, 0.02f);
  SetT79ConvBlockPattern(weights.mutable_moves_left(), moves_channels, channels,
                         1, 0x7c01ULL);
  SetT79LayerPattern(weights.mutable_ip1_mov_w(),
                     static_cast<size_t>(hidden_moves) * moves_channels * 64,
                     0x7c02ULL, 0.02f);
  SetT79LayerPattern(weights.mutable_ip1_mov_b(), hidden_moves, 0x7c03ULL,
                     0.02f);
  SetT79LayerPattern(weights.mutable_ip2_mov_w(), hidden_moves, 0x7c04ULL,
                     0.02f);
  SetT79LayerPattern(weights.mutable_ip2_mov_b(), 1, 0x7c05ULL, 0.02f);
  return weights;
}

void AddT79PolicyEncoder(pblczero::Weights* weights, int policy_embedding,
                         int heads, int depth, int dff, int layers = 1) {
  const int d_model = heads * depth;
  weights->set_pol_headcount(heads);
  for (int l = 0; l < layers; ++l) {
    auto* enc = weights->add_pol_encoder();
    auto* mha = enc->mutable_mha();
    const uint64_t base = 0x7d00ULL + static_cast<uint64_t>(l) * 100ULL;
    SetT79LayerPattern(mha->mutable_q_w(),
                       static_cast<size_t>(d_model) * policy_embedding,
                       base + 1, 0.02f);
    SetT79LayerPattern(mha->mutable_q_b(), d_model, base + 2, 0.02f);
    SetT79LayerPattern(mha->mutable_k_w(),
                       static_cast<size_t>(d_model) * policy_embedding,
                       base + 3, 0.02f);
    SetT79LayerPattern(mha->mutable_k_b(), d_model, base + 4, 0.02f);
    SetT79LayerPattern(mha->mutable_v_w(),
                       static_cast<size_t>(d_model) * policy_embedding,
                       base + 5, 0.02f);
    SetT79LayerPattern(mha->mutable_v_b(), d_model, base + 6, 0.02f);
    SetT79LayerPattern(mha->mutable_dense_w(),
                       static_cast<size_t>(policy_embedding) * d_model,
                       base + 7, 0.02f);
    SetT79LayerPattern(mha->mutable_dense_b(), policy_embedding, base + 8,
                       0.02f);
    SetT79LayerPattern(enc->mutable_ln1_gammas(), policy_embedding, base + 9,
                       0.1f, 1.0f);
    SetT79LayerPattern(enc->mutable_ln1_betas(), policy_embedding, base + 10,
                       0.02f);
    auto* ffn = enc->mutable_ffn();
    SetT79LayerPattern(ffn->mutable_dense1_w(),
                       static_cast<size_t>(dff) * policy_embedding, base + 11,
                       0.02f);
    SetT79LayerPattern(ffn->mutable_dense1_b(), dff, base + 12, 0.02f);
    SetT79LayerPattern(ffn->mutable_dense2_w(),
                       static_cast<size_t>(policy_embedding) * dff, base + 13,
                       0.02f);
    SetT79LayerPattern(ffn->mutable_dense2_b(), policy_embedding, base + 14,
                       0.02f);
    SetT79LayerPattern(enc->mutable_ln2_gammas(), policy_embedding, base + 15,
                       0.1f, 1.0f);
    SetT79LayerPattern(enc->mutable_ln2_betas(), policy_embedding, base + 16,
                       0.02f);
  }
}

TEST(GenericConvAttentionNetworkTest, NonDefaultAndFusedDimensionsComputeFinite) {
  struct Config {
    int channels;
    int se_hidden;
  };
  const Config configs[] = {{64, 16}, {160, 24}, {192, 40}};
  for (const Config& cfg : configs) {
    pblczero::Weights raw = MakeGenericT79Weights(cfg.channels, cfg.se_hidden);
    EXPECT_NO_THROW(ValidateConvAttentionWeights(raw));
    MultiHeadWeights folded(raw);
    EXPECT_NO_THROW(ValidateFoldedConvAttentionWeights(folded));
    const ConvAttentionWeightBlob blob =
        PrepareConvAttentionWeights(folded, (uint64_t{1} << 30) - 64, 64, true, true);
    EXPECT_EQ(blob.residual_channels, static_cast<uint32_t>(cfg.channels));
    EXPECT_EQ(blob.se_hidden, static_cast<uint32_t>(cfg.se_hidden));
    EXPECT_EQ(blob.policy_embedding_channels, 72u);
    EXPECT_EQ(blob.policy_d_model, 48u);
    EXPECT_EQ(blob.value_channels, 16u);
    EXPECT_EQ(blob.moves_channels, 16u);
    EXPECT_EQ(blob.hidden_value_channels, 64u);
    EXPECT_EQ(blob.hidden_moves_channels, 80u);
    WeightsFile net = MakeValidT79FormatNet();
    *net.mutable_weights() = raw;
    OptionsDict vk_options;
    vk_options.Set<int>("max_batch", 2);
    vk_options.Set<int>("min_batch", 1);
    vk_options.Set<int>("opt_batch", 1);
    vk_options.Set<bool>("debug_checks", true);
    auto vk = NetworkFactory::Get()->Create(
        "vulkan-fp16", std::optional<WeightsFile>(net), vk_options);
    ASSERT_NE(vk.get(), nullptr);
    auto comp = vk->NewComputation();
    for (int sample = 0; sample < 2; ++sample) {
      InputPlanes planes(kInputPlanes);
      uint64_t state = 0x9101ULL + sample * 97ULL;
      for (auto& plane : planes) {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        plane.mask = (state >> 7) & 0x00000000000000ffULL;
        plane.value = (sample == 0) ? 1.0f : 0.5f;
      }
      comp->AddInput(std::move(planes));
    }
    comp->ComputeBlocking();
    for (int i = 0; i < 2; ++i) {
      ASSERT_TRUE(std::isfinite(comp->GetQVal(i)));
      ASSERT_TRUE(std::isfinite(comp->GetDVal(i)));
      ASSERT_TRUE(std::isfinite(comp->GetMVal(i)));
      const double q = comp->GetQVal(i);
      const double d = comp->GetDVal(i);
      const double w = (1.0 - d + q) / 2.0;
      const double l = (1.0 - d - q) / 2.0;
      EXPECT_GE(w, -1e-3);
      EXPECT_GE(l, -1e-3);
      EXPECT_NEAR(w + d + l, 1.0, 1e-5);
      for (int m = 0; m < kNumOutputPolicy; ++m) {
        ASSERT_TRUE(std::isfinite(comp->GetPVal(i, m)));
      }
    }
  }
}

TEST(GenericConvAttentionNetworkTest, PoliciesWithPolicyEncodersValidatePackAndRun) {
  pblczero::Weights raw = MakeGenericT79Weights(64, 16);
  AddT79PolicyEncoder(&raw, 72, 2, 256, 64, 2);
  EXPECT_NO_THROW(ValidateConvAttentionWeights(raw));
  MultiHeadWeights folded(raw);
  EXPECT_NO_THROW(ValidateFoldedConvAttentionWeights(folded));
  const ConvAttentionWeightBlob blob =
      PrepareConvAttentionWeights(folded, (uint64_t{1} << 30) - 64, 64, true, true);
  EXPECT_EQ(blob.policy_embedding_channels, 72u);
  EXPECT_EQ(blob.policy_d_model, 48u);
  EXPECT_EQ(blob.policy_encoder_heads, 2u);
  EXPECT_EQ(blob.policy_encoder_depth, 256u);
  EXPECT_EQ(blob.policy_encoder_d_model, 512u);
  EXPECT_EQ(blob.policy_encoder_dff, 64u);
  ASSERT_EQ(blob.tensors.policy_encoder.size(), 2u);
  EXPECT_GT(blob.tensors.policy_encoder[0].qkv_w.bytes, 0u);
  EXPECT_GT(blob.tensors.policy_encoder[1].qkv_w.bytes, 0u);

  WeightsFile net = MakeValidT79FormatNet();
  *net.mutable_weights() = raw;
  OptionsDict vk_options;
  vk_options.Set<int>("max_batch", 2);
  vk_options.Set<int>("min_batch", 1);
  vk_options.Set<int>("opt_batch", 1);
  vk_options.Set<bool>("debug_checks", true);
  auto vk = NetworkFactory::Get()->Create(
      "vulkan-fp16", std::optional<WeightsFile>(net), vk_options);
  ASSERT_NE(vk.get(), nullptr);
  auto comp = vk->NewComputation();
  for (int sample = 0; sample < 2; ++sample) {
    InputPlanes planes(kInputPlanes);
    uint64_t state = 0x9301ULL + sample * 97ULL;
    for (auto& plane : planes) {
      state = state * 6364136223846793005ULL + 1442695040888963407ULL;
      plane.mask = (state >> 7) & 0x00000000000000ffULL;
      plane.value = (sample == 0) ? 1.0f : 0.5f;
    }
    comp->AddInput(std::move(planes));
  }
  comp->ComputeBlocking();
  for (int i = 0; i < 2; ++i) {
    ASSERT_TRUE(std::isfinite(comp->GetQVal(i)));
    ASSERT_TRUE(std::isfinite(comp->GetDVal(i)));
    ASSERT_TRUE(std::isfinite(comp->GetMVal(i)));
    for (int m = 0; m < kNumOutputPolicy; ++m) {
      ASSERT_TRUE(std::isfinite(comp->GetPVal(i, m)));
    }
  }
}

TEST(ConvAttentionPolicyEncoderValidatorTest, RejectsMalformedPolicyEncoderFields) {
  const auto expect_raw_reject = [](const pblczero::Weights& weights,
                                    const std::string& needle) {
    try {
      ValidateConvAttentionWeights(weights);
      FAIL() << "Expected rejection: " << needle;
    } catch (const Exception& e) {
      EXPECT_NE(std::string(e.what()).find(needle), std::string::npos)
          << e.what();
    }
  };
  {
    pblczero::Weights raw = MakeGenericT79Weights(64, 16);
    AddT79PolicyEncoder(&raw, 72, 2, 256, 64);
    raw.set_pol_headcount(0);
    expect_raw_reject(raw, "pol_encoder_head_count");
  }
  {
    pblczero::Weights raw = MakeGenericT79Weights(64, 16);
    AddT79PolicyEncoder(&raw, 72, 2, 256, 64);
    raw.set_pol_headcount(3);
    expect_raw_reject(raw, "attention head depth");
  }
  {
    pblczero::Weights raw = MakeGenericT79Weights(64, 16);
    AddT79PolicyEncoder(&raw, 72, 2, 256, 64);
    raw.mutable_pol_encoder(0)->mutable_mha()->mutable_smolgen();
    expect_raw_reject(raw, "smolgen");
  }
  {
    pblczero::Weights raw = MakeGenericT79Weights(64, 16);
    AddT79PolicyEncoder(&raw, 72, 2, 256, 64);
    raw.mutable_pol_encoder(0)->mutable_mha()->mutable_q_w()->set_encoding(
        static_cast<pblczero::Weights::Layer::Encoding>(5));
    expect_raw_reject(raw, "INT8");
  }
  {
    pblczero::Weights raw = MakeGenericT79Weights(64, 16);
    AddT79PolicyEncoder(&raw, 72, 2, 256, 64);
    MultiHeadWeights folded(raw);
    EXPECT_NO_THROW(ValidateFoldedConvAttentionWeights(folded));
    folded.policy_heads.at("vanilla").pol_encoder[0].mha.has_smolgen = true;
    EXPECT_THROW(ValidateFoldedConvAttentionWeights(folded), Exception);
  }
  {
    pblczero::Weights raw = MakeGenericT79Weights(64, 16);
    AddT79PolicyEncoder(&raw, 72, 2, 256, 64);
    SetT79LayerPattern(raw.mutable_pol_encoder(0)->mutable_mha()->mutable_q_b(),
                       504, 0x7d99ULL, 0.02f);
    const MultiHeadWeights folded(raw);
    EXPECT_THROW(ValidateFoldedConvAttentionWeights(folded), Exception);
  }
}

std::optional<WeightsFile> LoadT79TestWeights() {
  const char* path = std::getenv("VK_TEST_CONV_ATTN_WEIGHTS");
  if (path == nullptr || *path == '\0') return std::nullopt;
  return LoadWeightsFromFile(path);
}

TEST(ConvAttentionNetworkTest, RealWeightsValidate) {
  auto weights = LoadT79TestWeights();
  if (!weights) GTEST_SKIP() << "VK_TEST_CONV_ATTN_WEIGHTS not set";
  EXPECT_EQ(weights->format().network_format().policy(),
            pblczero::NetworkFormat::POLICY_ATTENTION);
  EXPECT_EQ(weights->format().network_format().default_activation(),
            pblczero::NetworkFormat::DEFAULT_ACTIVATION_MISH);
  EXPECT_NO_THROW(ValidateConvAttentionWeights(weights->weights()));
  MultiHeadWeights folded(weights->weights());
  EXPECT_NO_THROW(ValidateFoldedConvAttentionWeights(folded));
}

TEST(ConvAttentionNetworkTest, ForkInt8Rejected) {
  const char* path = std::getenv("VK_TEST_CONV_ATTN_FORK_INT8_WEIGHTS");
  if (path == nullptr || *path == '\0') {
    GTEST_SKIP() << "VK_TEST_CONV_ATTN_FORK_INT8_WEIGHTS not set";
  }
  const WeightsFile weights = LoadWeightsFromFile(path);
  EXPECT_EQ(weights.format().network_format().policy(),
            pblczero::NetworkFormat::POLICY_ATTENTION);
  bool raw_rejected = false;
  try {
    ValidateConvAttentionWeights(weights.weights());
  } catch (const Exception& e) {
    raw_rejected = true;
    EXPECT_NE(std::string(e.what()).find(
                  "INT8 weight encoding is not supported by the vulkan "
                  "backend yet"),
              std::string::npos)
        << e.what();
    EXPECT_NE(std::string(e.what()).find("LINEAR16"), std::string::npos)
        << e.what();
  }
  EXPECT_TRUE(raw_rejected)
      << "Fork ConvAttention INT8 weights were not rejected by ValidateConvAttentionWeights";
  OptionsDict options;
  options.Set<int>("gpu", 999);
  try {
    MakeVulkanNetwork<fp16>(std::optional<WeightsFile>(weights), options);
    FAIL() << "Fork INT8 ConvAttention net should be rejected";
  } catch (const Exception& e) {
    EXPECT_NE(std::string(e.what()).find(
                  "INT8 weight encoding is not supported by the vulkan "
                  "backend yet"),
              std::string::npos)
        << e.what();
    EXPECT_EQ(std::string(e.what()).find("Invalid GPU Id"), std::string::npos)
        << e.what();
  }
}

TEST(ConvAttentionNetworkTest, SyntheticMinimalComputeFinite) {
  WeightsFile net = MakeValidT79FormatNet();
  *net.mutable_weights() = MakeMinimalT79Weights();
  OptionsDict options;
  options.Set<int>("max_batch", 2);
  options.Set<int>("min_batch", 1);
  options.Set<int>("opt_batch", 1);
  options.Set<bool>("debug_checks", true);
  auto network =
      MakeVulkanNetwork<fp16>(std::optional<WeightsFile>(net), options);
  auto computation = network->NewComputation();
  InputPlanes planes(kInputPlanes);
  for (auto& plane : planes) {
    plane.mask = 0;
    plane.value = 0.0f;
  }
  planes[0].mask = 0x000000000000ffffULL;
  planes[0].value = 1.0f;
  computation->AddInput(InputPlanes(planes));
  planes[0].mask = 0x00000000000000ffULL;
  computation->AddInput(InputPlanes(planes));
  computation->ComputeBlocking();
  ASSERT_EQ(computation->GetBatchSize(), 2);
  for (int i = 0; i < 2; ++i) {
    EXPECT_TRUE(std::isfinite(computation->GetQVal(i)));
    EXPECT_TRUE(std::isfinite(computation->GetDVal(i)));
    EXPECT_TRUE(std::isfinite(computation->GetMVal(i)));
    for (int m = 0; m < kNumOutputPolicy; ++m) {
      ASSERT_TRUE(std::isfinite(computation->GetPVal(i, m)));
    }
  }
}

TEST(ConvAttentionNetworkTest, OptionsRejectedAndAllRead) {
  auto weights = LoadT79TestWeights();
  if (!weights) GTEST_SKIP() << "VK_TEST_CONV_ATTN_WEIGHTS not set";
  auto expect_bad = [&](const char* key, int value, const char* needle) {
    OptionsDict options;
    options.Set<int>(key, value);
    try {
      MakeVulkanNetwork<fp16>(weights, options);
      FAIL() << key << "=" << value << " should be rejected";
    } catch (const Exception& e) {
      EXPECT_NE(std::string(e.what()).find(needle), std::string::npos)
          << key << "=" << value << ": " << e.what();
    }
  };
  expect_bad("max_batch", 0, "max_batch must be positive");
  expect_bad("max_batch", -4, "max_batch must be positive");
  expect_bad("min_batch", 0, "min_batch must be positive");
  expect_bad("opt_batch", -1, "opt_batch must be positive");
  expect_bad("gpu", -1, "Invalid GPU Id");
  expect_bad("subgroup_size", 64, "subgroup size");
  expect_bad("subgroup_size", 4, "subgroup size");
  expect_bad("gpu_timeout_ms", 0, "gpu_timeout_ms must be positive");
  expect_bad("gpu_timeout_ms", -5, "gpu_timeout_ms must be positive");
  {
    OptionsDict options;
    options.Set<int>("max_batch", 4);
    options.Set<int>("min_batch", 1);
    options.Set<int>("opt_batch", 1);
    options.Set<bool>("multi_stream", true);
    EXPECT_THROW(MakeVulkanNetwork<fp16>(weights, options), Exception);
  }
  {
    OptionsDict options;
    options.Set<int>("max_batch", 4);
    options.Set<int>("min_batch", 1);
    options.Set<int>("opt_batch", 1);
    options.Set<int>("res_block_fusing", 1);
    EXPECT_THROW(MakeVulkanNetwork<fp16>(weights, options), Exception);
  }
  {
    OptionsDict options;
    options.Set<int>("min_batch", 8);
    options.Set<int>("max_batch", 4);
    EXPECT_THROW(MakeVulkanNetwork<fp16>(weights, options), Exception);
  }
  {
    OptionsDict options;
    options.Set<int>("max_batch", 4);
    options.Set<int>("min_batch", 1);
    options.Set<int>("opt_batch", 1);
    options.Set<std::string>("policy_head", "missing");
    EXPECT_THROW(MakeVulkanNetwork<fp16>(weights, options), Exception);
  }
  {
    OptionsDict options;
    options.Set<int>("max_batch", 4);
    options.Set<int>("min_batch", 1);
    options.Set<int>("opt_batch", 1);
    options.Set<std::string>("value_head", "missing");
    EXPECT_THROW(MakeVulkanNetwork<fp16>(weights, options), Exception);
  }

  auto options = std::make_unique<OptionsDict>();
  options->Set<int>("gpu", 0);
  options->Set<int>("max_batch", 4);
  options->Set<int>("min_batch", 1);
  options->Set<int>("opt_batch", 1);
  options->Set<bool>("multi_stream", false);
  options->Set<bool>("validation", false);
  options->Set<bool>("verbose", false);
  options->Set<int>("subgroup_size", 32);
  options->Set<std::string>("res_block_fusing", "auto");
  options->Set<std::string>("policy_head", "vanilla");
  options->Set<std::string>("value_head", "winner");
  options->Set<bool>("mlh", true);
  options->Set<std::string>("pipeline_cache", "");
  options->Set<bool>("replay_cache", true);
  options->Set<bool>("debug_dump", false);
  options->Set<int>("gpu_timeout_ms", 2000);
  options->Set<bool>("debug_checks", true);
  {
    auto network = MakeVulkanNetwork<fp16>(weights, *options);
    EXPECT_NE(network.get(), nullptr);
  }
  EXPECT_NO_THROW(options->CheckAllOptionsRead("vulkan"));
  {
    OptionsDict bool_fusing;
    bool_fusing.Set<int>("max_batch", 4);
    bool_fusing.Set<int>("min_batch", 1);
    bool_fusing.Set<int>("opt_batch", 1);
    bool_fusing.Set<bool>("res_block_fusing", true);
    auto network = MakeVulkanNetwork<fp16>(weights, bool_fusing);
    EXPECT_NE(network.get(), nullptr);
    EXPECT_NO_THROW(bool_fusing.CheckAllOptionsRead("vulkan"));
  }
  {
    OptionsDict zero_sg;
    zero_sg.Set<int>("max_batch", 4);
    zero_sg.Set<int>("min_batch", 1);
    zero_sg.Set<int>("opt_batch", 1);
    zero_sg.Set<int>("subgroup_size", 0);
    auto network = MakeVulkanNetwork<fp16>(weights, zero_sg);
    EXPECT_NE(network.get(), nullptr);
    EXPECT_NO_THROW(zero_sg.CheckAllOptionsRead("vulkan"));
  }
  for (int opt = 1; opt <= 7; ++opt) {
    OptionsDict small_opt;
    small_opt.Set<int>("max_batch", 16);
    small_opt.Set<int>("min_batch", 1);
    small_opt.Set<int>("opt_batch", opt);
    auto network = MakeVulkanNetwork<fp16>(weights, small_opt);
    EXPECT_EQ(network->GetPreferredBatchStep(), opt < 7 ? 1 : 7) << opt;
  }
  {
    OptionsDict no_mlh;
    no_mlh.Set<int>("max_batch", 4);
    no_mlh.Set<int>("min_batch", 1);
    no_mlh.Set<int>("opt_batch", 1);
    no_mlh.Set<bool>("mlh", false);
    auto network = MakeVulkanNetwork<fp16>(weights, no_mlh);
    EXPECT_EQ(network->GetCapabilities().moves_left,
              pblczero::NetworkFormat::MOVES_LEFT_NONE);
  }
}

TEST(ConvAttentionNetworkTest, AddInputBoundsAndComputeFinite) {
  auto weights = LoadT79TestWeights();
  if (!weights) GTEST_SKIP() << "VK_TEST_CONV_ATTN_WEIGHTS not set";
  OptionsDict options;
  options.Set<int>("max_batch", 4);
  options.Set<int>("min_batch", 1);
  options.Set<int>("opt_batch", 1);
  options.Set<bool>("debug_checks", true);
  {
    auto network = MakeVulkanNetwork<fp16>(weights, options);
    auto computation = network->NewComputation();
    InputPlanes good(kInputPlanes);
    for (auto& plane : good) {
      plane.mask = 0x0000000100000001ULL;
      plane.value = 1.0f;
    }
    EXPECT_THROW(computation->AddInput(InputPlanes(kInputPlanes - 1)),
                 Exception);
    for (int i = 0; i < 4; ++i) {
      EXPECT_NO_THROW(computation->AddInput(InputPlanes(good)));
    }
    EXPECT_THROW(computation->AddInput(InputPlanes(good)), Exception);
    computation->ComputeBlocking();
    ASSERT_EQ(computation->GetBatchSize(), 4);
    for (int i = 0; i < 4; ++i) {
      const double q = computation->GetQVal(i);
      const double d = computation->GetDVal(i);
      const double m = computation->GetMVal(i);
      ASSERT_TRUE(std::isfinite(q)) << "sample " << i;
      ASSERT_TRUE(std::isfinite(d)) << "sample " << i;
      ASSERT_TRUE(std::isfinite(m)) << "sample " << i;
      const double w = (1.0 - d + q) / 2.0;
      const double l = (1.0 - d - q) / 2.0;
      EXPECT_GE(w, -1e-3) << "sample " << i;
      EXPECT_LE(w, 1.001) << "sample " << i;
      EXPECT_LE(l, 1.001) << "sample " << i;
      EXPECT_GE(l, -1e-3) << "sample " << i;
      EXPECT_GE(d, -1e-3) << "sample " << i;
      EXPECT_LE(d, 1.001) << "sample " << i;
      EXPECT_NEAR(w + d + l, 1.0, 1e-6) << "sample " << i;
      for (int move = 0; move < kNumOutputPolicy; ++move) {
        ASSERT_TRUE(std::isfinite(computation->GetPVal(i, move)))
            << "sample " << i << " move " << move;
      }
    }
    auto empty = network->NewComputation();
    EXPECT_NO_THROW(empty->ComputeBlocking());
  }
  InputPlanes start(kInputPlanes);
  for (auto& plane : start) {
    plane.mask = 0;
    plane.value = 0.0f;
  }
  start[0].mask = 0x000000000000ffffULL;
  start[0].value = 1.0f;
  for (int i = 0; i < 10; ++i) {
    auto network = MakeVulkanNetwork<fp16>(weights, options);
    auto computation = network->NewComputation();
    computation->AddInput(InputPlanes(start));
    computation->ComputeBlocking();
    ASSERT_TRUE(std::isfinite(computation->GetQVal(0))) << "iteration " << i;
    ASSERT_TRUE(std::isfinite(computation->GetDVal(0))) << "iteration " << i;
    ASSERT_TRUE(std::isfinite(computation->GetMVal(0))) << "iteration " << i;
  }
}

}  // namespace
}  // namespace vulkan_backend
}  // namespace lczero

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
