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
#include <filesystem>
#include <fstream>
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
#include "neural/tables/policy_map.h"
#include "utils/fp16_utils.h"
#include "utils/optionsdict.h"
#include "vulkan_buffer.h"
#include "vulkan_commands.h"
#include "vulkan_context.h"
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

std::vector<uint16_t> RandHalves(uint64_t* state, size_t count, float low,
                                 float high) {
  std::vector<uint16_t> result(count);
  for (size_t i = 0; i < count; ++i) {
    result[i] = RandHalfBits(state, low, high);
  }
  return result;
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

float MishCpu(float x) {
  if (x > 20.0f) return x;
  if (x < -20.0f) return 0.0f;
  const float e = std::exp(x);
  const float n = e * e + 2.0f * e;
  const float d = x / (n + 2.0f);
  return (x <= -0.125f) ? (n * d) : (x - 2.0f * d);
}

float SwishCpu(float x) {
  if (x < -88.0f) return 0.0f;
  if (x > 88.0f) return x;
  return x / (1.0f + std::exp(-x));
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
    case 4: {
      const float alpha = 1.67326324f;
      const float scale = 1.05070098f;
      return (x > 0.0f) ? (scale * x) : (scale * alpha * (std::exp(x) - 1.0f));
    }
    case 5:
      return SwishCpu(x);
    case 6:
      return 1.0f / (1.0f + std::exp(-x));
    case 7:
      return std::tanh(x);
    default:
      return x;
  }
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
    EXPECT_LE(diff, limit) << label << " index " << worst << " actual "
                           << actual[i] << " expected " << expected[i];
  }
  EXPECT_LT(max_abs, std::numeric_limits<float>::infinity()) << label;
}

class GpuRunner {
 public:
  explicit GpuRunner(uint64_t capacity)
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
        subgroup_size_(ChooseTestSubgroupSize(context_)),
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

std::vector<uint32_t> BuildPolicyMapIndex(uint32_t channels) {
  std::vector<int32_t> index(channels * 64);
  for (uint32_t hw = 0; hw < 64; ++hw) {
    for (uint32_t c = 0; c < channels; ++c) {
      index[hw * channels + c] =
          c < 73 ? static_cast<int32_t>(kConvPolicyMap[c * 64 + hw]) : -1;
    }
  }
  std::vector<uint32_t> raw(index.size() * sizeof(int32_t) / sizeof(uint32_t));
  std::memcpy(raw.data(), index.data(), index.size() * sizeof(int32_t));
  return raw;
}

TEST(VkHelpersTest, CheckedArithmeticAndAlignedMappedRanges) {
  EXPECT_EQ(CheckedAdd(1, 2), 3u);
  EXPECT_EQ(CheckedMul(3, 4), 12u);
  EXPECT_THROW(CheckedAdd(UINT64_MAX, 1), Exception);
  EXPECT_THROW(CheckedMul(UINT64_MAX, 2), Exception);
  const MappedRange range =
      AlignMappedRange(100, 10, 1024, 64);  // start 64, end 128
  EXPECT_EQ(range.offset, 64u);
  EXPECT_EQ(range.size, 64u);
  EXPECT_EQ(AlignMappedRange(0, 0, 1024, 64).size, 0u);
  EXPECT_EQ(AlignMappedRange(1024 - 4, 4, 1024, 64).size, 64u);
  EXPECT_THROW(AlignMappedRange(1024, 1, 1024, 64), Exception);
  EXPECT_THROW(AlignMappedRange(0, 1025, 1024, 64), Exception);
  EXPECT_THROW(AlignMappedRange(0, 1, 1024, 0), Exception);
}

TEST(ExpandPlanesTest, MatchesCpuAtBatches) {
  for (int batch : {1, 3, 7, 16, 256}) {
    uint64_t rng = 0x123456789ULL + static_cast<uint64_t>(batch);
    const size_t planes = static_cast<size_t>(batch) * 112;
    std::vector<uint64_t> masks(planes);
    std::vector<float> values(planes);
    for (size_t i = 0; i < planes; ++i) {
      masks[i] = (NextRng(&rng) << 32) ^ NextRng(&rng);
      values[i] = RandFloat(&rng, -3.0f, 3.0f);
    }
    const uint64_t out0_bytes = static_cast<uint64_t>(planes) * 64 * 4;
    const uint64_t out1_bytes = static_cast<uint64_t>(batch) * 64 * 112 * 2;
    const uint64_t cap = PlanCapacity(
        {planes * 8, planes * 4, std::max(out0_bytes, out1_bytes)});
    for (uint32_t layout : {0u, 1u}) {
      GpuRunner runner(cap);
      Arena& arena = runner.Data();
      Tensor t_masks = runner.Allocate(planes * 8);
      Tensor t_vals = runner.Allocate(planes * 4);
      const uint64_t out_bytes = layout == 0 ? out0_bytes : out1_bytes;
      Tensor t_out = runner.Allocate(out_bytes);
      WriteVector(arena, t_masks, masks);
      WriteVector(arena, t_vals, values);
      ExpandPlanesPush push{static_cast<uint32_t>(batch), layout, 112u};
      const std::array<BufferSlice, 3> bindings = {
          arena.Slice(t_masks), arena.Slice(t_vals), arena.Slice(t_out)};
      const uint32_t grid = static_cast<uint32_t>(
          DivUp(layout == 0 ? static_cast<uint64_t>(planes) * 64
                            : static_cast<uint64_t>(batch) * 64 * 56,
                layout == 0 ? 512 : 256));
      runner.Run(KernelId::kExpandPlanes, grid, 1, 1, &push, sizeof(push),
                 bindings);
      std::vector<uint32_t> out = ReadVector<uint32_t>(arena, t_out);
      if (layout == 0) {
        for (size_t p = 0; p < planes; ++p) {
          for (uint32_t sq = 0; sq < 64; ++sq) {
            const bool bit = ((masks[p] >> sq) & 1ULL) != 0;
            const float expected = bit ? values[p] : 0.0f;
            uint32_t bits = 0;
            std::memcpy(&bits, &expected, sizeof(bits));
            ASSERT_EQ(out[p * 64 + sq], bits)
                << "batch=" << batch << " plane=" << p << " sq=" << sq;
          }
        }
      } else {
        for (int n = 0; n < batch; ++n) {
          for (uint32_t hw = 0; hw < 64; ++hw) {
            for (uint32_t c = 0; c < 112; c += 2) {
              auto value_at = [&](uint32_t ch) {
                const size_t idx = static_cast<size_t>(n) * 112 + ch;
                return (((masks[idx] >> hw) & 1ULL) != 0) ? values[idx] : 0.0f;
              };
              const uint16_t h0 = FP32toFP16(value_at(c));
              const uint16_t h1 = FP32toFP16(value_at(c + 1));
              const uint32_t expected =
                  static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
              const size_t word_index =
                  (static_cast<size_t>(n) * 64 + hw) * 56 + c / 2;
              ASSERT_EQ(out[word_index], expected)
                  << "layout1 batch=" << batch << " n=" << n << " hw=" << hw
                  << " c=" << c;
            }
          }
        }
      }
    }
  }
}

TEST(GemmF16TiledTest, MatchesCpuAtBatches) {
  for (int batch : {1, 3, 7, 16, 256}) {
    const int m = batch * 64;
    const int k = 128;
    const int n = 32;
    uint64_t rng = 0xabcdefULL + static_cast<uint64_t>(batch);
    std::vector<uint16_t> a_h(m * k);
    std::vector<uint16_t> w_h(n * k);
    std::vector<uint16_t> skip_h(m * n);
    std::vector<float> bias(n);
    for (int i = 0; i < m * k; ++i) a_h[i] = RandHalfBits(&rng, -1.0f, 1.0f);
    for (int i = 0; i < n * k; ++i) w_h[i] = RandHalfBits(&rng, -0.1f, 0.1f);
    for (int i = 0; i < m * n; ++i) skip_h[i] = RandHalfBits(&rng, -0.2f, 0.2f);
    for (int i = 0; i < n; ++i) bias[i] = RandFloat(&rng, -0.2f, 0.2f);
    const uint64_t cap = PlanCapacity(
        {static_cast<uint64_t>(m) * k * 2, static_cast<uint64_t>(n) * k * 2,
         bias.size() * 4, static_cast<uint64_t>(m) * n * 2,
         static_cast<uint64_t>(m) * n * 2});
    GpuRunner runner(cap);
    Arena& arena = runner.Data();
    Tensor t_a = runner.Allocate(static_cast<uint64_t>(m) * k * 2);
    Tensor t_w = runner.Allocate(static_cast<uint64_t>(n) * k * 2);
    Tensor t_b = runner.Allocate(bias.size() * 4);
    Tensor t_s = runner.Allocate(static_cast<uint64_t>(m) * n * 2);
    Tensor t_c = runner.Allocate(static_cast<uint64_t>(m) * n * 2);
    WriteVector(arena, t_a, PackHalves(a_h));
    WriteVector(arena, t_w, PackHalves(w_h));
    WriteVector(arena, t_b, bias);
    WriteVector(arena, t_s, PackHalves(skip_h));
    GemmF16TiledPush push{static_cast<uint32_t>(m),
                          static_cast<uint32_t>(k),
                          static_cast<uint32_t>(n),
                          static_cast<uint32_t>(n),
                          1u,
                          3u,
                          0u,
                          0u,
                          1.0f};
    const std::array<BufferSlice, 5> bindings = {
        arena.Slice(t_a), arena.Slice(t_w), arena.Slice(t_b), arena.Slice(t_s),
        arena.Slice(t_c)};
    const uint32_t grid_x = static_cast<uint32_t>(DivUp(m, 2));
    const uint32_t grid_y =
        static_cast<uint32_t>(DivUp(n, (128 / runner.SubgroupSize()) * 8));
    runner.Run(KernelId::kGemmF16Tiled, grid_x, grid_y, 1, &push, sizeof(push),
               bindings);
    // Read packed uint words back into half storage.
    const std::vector<uint32_t> out_words = ReadVector<uint32_t>(arena, t_c);
    std::vector<uint16_t> out_halves(out_words.size() * 2);
    for (size_t i = 0; i < out_words.size(); ++i) {
      out_halves[2 * i] = static_cast<uint16_t>(out_words[i] & 0xffffu);
      out_halves[2 * i + 1] = static_cast<uint16_t>(out_words[i] >> 16);
    }
    const std::vector<float> a = DecodeHalves(a_h);
    const std::vector<float> w = DecodeHalves(w_h);
    const std::vector<float> skip = DecodeHalves(skip_h);
    const std::vector<float> out = DecodeHalves(out_halves);
    std::vector<float> expected(static_cast<size_t>(m) * n);
    for (int row = 0; row < m; ++row) {
      for (int col = 0; col < n; ++col) {
        float acc = 0.0f;
        for (int kk = 0; kk < k; ++kk) {
          acc += a[row * k + kk] * w[col * k + kk];
        }
        acc += bias[col] + skip[row * n + col];
        acc = std::max(acc, 0.0f);
        expected[row * n + col] = FP16toFP32(FP32toFP16(acc));
      }
    }
    ExpectCloseVectors(out, expected, 3e-3f, 1e-3f, "gemm_f16_tiled");
  }
}

TEST(Conv3x3DirectTest, MatchesCpu) {
  auto run_case = [](int batch, int cin, int cout) {
    const int tokens = batch * 64;
    const int cpad = cin;
    uint64_t rng = 0x5151ULL + batch * 17 + cin * 3 + cout;
    std::vector<uint16_t> x_h(tokens * cpad);
    std::vector<uint16_t> w_h(cout * 9 * cpad);
    std::vector<uint16_t> skip_h(tokens * cout);
    std::vector<float> bias(cout);
    for (int i = 0; i < tokens * cpad; ++i) {
      x_h[i] = RandHalfBits(&rng, -1.0f, 1.0f);
    }
    for (int i = 0; i < cout * 9 * cpad; ++i) {
      w_h[i] = RandHalfBits(&rng, -0.08f, 0.08f);
    }
    for (int i = 0; i < tokens * cout; ++i) {
      skip_h[i] = RandHalfBits(&rng, -0.5f, 0.5f);
    }
    for (int i = 0; i < cout; ++i) bias[i] = RandFloat(&rng, -0.1f, 0.1f);
    const uint64_t cap =
        PlanCapacity({static_cast<uint64_t>(tokens) * cpad * 2,
                      static_cast<uint64_t>(cout) * 9 * cpad * 2,
                      bias.size() * 4, static_cast<uint64_t>(tokens) * cout * 2,
                      static_cast<uint64_t>(tokens) * cout * 2});
    GpuRunner runner(cap);
    Arena& arena = runner.Data();
    Tensor t_x = runner.Allocate(static_cast<uint64_t>(tokens) * cpad * 2);
    Tensor t_w = runner.Allocate(static_cast<uint64_t>(cout) * 9 * cpad * 2);
    Tensor t_b = runner.Allocate(bias.size() * 4);
    Tensor t_s = runner.Allocate(static_cast<uint64_t>(tokens) * cout * 2);
    Tensor t_y = runner.Allocate(static_cast<uint64_t>(tokens) * cout * 2);
    WriteVector(arena, t_x, PackHalves(x_h));
    WriteVector(arena, t_w, PackHalves(w_h));
    WriteVector(arena, t_b, bias);
    WriteVector(arena, t_s, PackHalves(skip_h));
    Conv3x3DirectPush push{static_cast<uint32_t>(batch),
                           static_cast<uint32_t>(cpad),
                           static_cast<uint32_t>(cout),
                           static_cast<uint32_t>(cout),
                           1u,
                           3u};
    const std::array<BufferSlice, 5> bindings = {
        arena.Slice(t_x), arena.Slice(t_w), arena.Slice(t_b), arena.Slice(t_s),
        arena.Slice(t_y)};
    const uint32_t grid_x =
        static_cast<uint32_t>(DivUp(static_cast<uint64_t>(tokens), 4));
    const uint32_t grid_y = static_cast<uint32_t>(
        DivUp(static_cast<uint64_t>(cout), (128 / runner.SubgroupSize()) * 8));
    runner.Run(KernelId::kConv3x3Direct, grid_x, grid_y, 1, &push, sizeof(push),
               bindings);
    const std::vector<uint32_t> out_words = ReadVector<uint32_t>(arena, t_y);
    std::vector<uint16_t> out_h(out_words.size() * 2);
    for (size_t i = 0; i < out_words.size(); ++i) {
      out_h[2 * i] = static_cast<uint16_t>(out_words[i] & 0xffffu);
      out_h[2 * i + 1] = static_cast<uint16_t>(out_words[i] >> 16);
    }
    const std::vector<float> x = DecodeHalves(x_h);
    const std::vector<float> w = DecodeHalves(w_h);
    const std::vector<float> skip = DecodeHalves(skip_h);
    const std::vector<float> out = DecodeHalves(out_h);
    std::vector<float> expected(static_cast<size_t>(tokens) * cout);
    for (int n = 0; n < batch; ++n) {
      for (int y = 0; y < 8; ++y) {
        for (int xx = 0; xx < 8; ++xx) {
          const int row = n * 64 + y * 8 + xx;
          for (int co = 0; co < cout; ++co) {
            float acc = 0.0f;
            for (int ky = 0; ky < 3; ++ky) {
              for (int kx = 0; kx < 3; ++kx) {
                const int iy = y + ky - 1;
                const int ix = xx + kx - 1;
                if (iy < 0 || iy >= 8 || ix < 0 || ix >= 8) continue;
                const int tap = ky * 3 + kx;
                const float* xrow =
                    &x[(static_cast<size_t>(n) * 64 + iy * 8 + ix) * cpad];
                const float* wrow =
                    &w[(static_cast<size_t>(co) * 9 + tap) * cpad];
                for (int ci = 0; ci < cin; ++ci) {
                  acc += xrow[ci] * wrow[ci];
                }
              }
            }
            acc += bias[co] + skip[static_cast<size_t>(row) * cout + co];
            acc = std::max(acc, 0.0f);
            expected[static_cast<size_t>(row) * cout + co] =
                FP16toFP32(FP32toFP16(acc));
          }
        }
      }
    }
    ExpectCloseVectors(out, expected, 4e-3f, 1e-3f,
                       ("conv3x3 batch=" + std::to_string(batch) + " cin=" +
                        std::to_string(cin) + " cout=" + std::to_string(cout))
                           .c_str());
  };
  for (int batch : {1, 3, 7, 16}) run_case(batch, 128, 128);
  run_case(1, 112, 128);
  run_case(1, 128, 80);
  run_case(256, 32, 80);
}

TEST(SeUnitTest, MatchesCpuAtBatches) {
  for (int batch : {1, 3, 7, 16, 256}) {
    const int c = 128;
    const int sek = 32;
    uint64_t rng = 0x777ULL + batch;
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
    for (size_t i = 0; i < w1_h.size(); ++i) {
      w1_h[i] = RandHalfBits(&rng, -0.1f, 0.1f);
    }
    for (size_t i = 0; i < w2_h.size(); ++i) {
      w2_h[i] = RandHalfBits(&rng, -0.05f, 0.05f);
    }
    for (float& v : b1) v = RandFloat(&rng, -0.1f, 0.1f);
    for (float& v : b2) v = RandFloat(&rng, -0.1f, 0.1f);
    const uint64_t cap = PlanCapacity({static_cast<uint64_t>(x_count) * 2,
                                       static_cast<uint64_t>(x_count) * 2,
                                       static_cast<uint64_t>(w1_h.size()) * 2,
                                       static_cast<uint64_t>(b1.size()) * 4,
                                       static_cast<uint64_t>(w2_h.size()) * 2,
                                       static_cast<uint64_t>(b2.size()) * 4,
                                       static_cast<uint64_t>(x_count) * 2});
    GpuRunner runner(cap);
    Arena& arena = runner.Data();
    Tensor t_x = runner.Allocate(static_cast<uint64_t>(x_count) * 2);
    Tensor t_s = runner.Allocate(static_cast<uint64_t>(x_count) * 2);
    Tensor t_w1 = runner.Allocate(static_cast<uint64_t>(w1_h.size()) * 2);
    Tensor t_b1 = runner.Allocate(static_cast<uint64_t>(b1.size()) * 4);
    Tensor t_w2 = runner.Allocate(static_cast<uint64_t>(w2_h.size()) * 2);
    Tensor t_b2 = runner.Allocate(static_cast<uint64_t>(b2.size()) * 4);
    Tensor t_y = runner.Allocate(static_cast<uint64_t>(x_count) * 2);
    WriteVector(arena, t_x, PackHalves(x_h));
    WriteVector(arena, t_s, PackHalves(skip_h));
    WriteVector(arena, t_w1, PackHalves(w1_h));
    WriteVector(arena, t_b1, b1);
    WriteVector(arena, t_w2, PackHalves(w2_h));
    WriteVector(arena, t_b2, b2);
    SeUnitPush push{static_cast<uint32_t>(batch), static_cast<uint32_t>(c),
                    static_cast<uint32_t>(sek), 1u, 1u};
    const std::array<BufferSlice, 7> bindings = {
        arena.Slice(t_x),  arena.Slice(t_s),  arena.Slice(t_w1),
        arena.Slice(t_b1), arena.Slice(t_w2), arena.Slice(t_b2),
        arena.Slice(t_y)};
    runner.Run(KernelId::kSeUnit, static_cast<uint32_t>(batch), 1, 1, &push,
               sizeof(push), bindings);
    const std::vector<uint32_t> out_words = ReadVector<uint32_t>(arena, t_y);
    std::vector<uint16_t> out_h(out_words.size() * 2);
    for (size_t i = 0; i < out_words.size(); ++i) {
      out_h[2 * i] = static_cast<uint16_t>(out_words[i] & 0xffffu);
      out_h[2 * i + 1] = static_cast<uint16_t>(out_words[i] >> 16);
    }
    const std::vector<float> x = DecodeHalves(x_h);
    const std::vector<float> skip = DecodeHalves(skip_h);
    const std::vector<float> w1 = DecodeHalves(w1_h);
    const std::vector<float> w2 = DecodeHalves(w2_h);
    const std::vector<float> out = DecodeHalves(out_h);
    std::vector<float> expected(static_cast<size_t>(x_count));
    for (int n = 0; n < batch; ++n) {
      std::vector<float> avg(c, 0.0f);
      for (int hw = 0; hw < 64; ++hw) {
        for (int ch = 0; ch < c; ++ch) {
          avg[ch] += x[(static_cast<size_t>(n) * 64 + hw) * c + ch];
        }
      }
      for (int ch = 0; ch < c; ++ch) avg[ch] /= 64.0f;
      std::vector<float> hid(sek, 0.0f);
      for (int k = 0; k < sek; ++k) {
        float acc = b1[k];
        for (int ch = 0; ch < c; ++ch) acc += avg[ch] * w1[k * c + ch];
        hid[k] = std::max(acc, 0.0f);
      }
      std::vector<float> sb(2 * c, 0.0f);
      for (int j = 0; j < 2 * c; ++j) {
        float acc = b2[j];
        for (int k = 0; k < sek; ++k) acc += hid[k] * w2[j * sek + k];
        sb[j] = acc;
      }
      for (int hw = 0; hw < 64; ++hw) {
        for (int ch = 0; ch < c; ++ch) {
          const size_t idx = (static_cast<size_t>(n) * 64 + hw) * c + ch;
          const float scale = 1.0f / (1.0f + std::exp(-sb[ch]));
          float val = x[idx] * scale + sb[c + ch] + skip[idx];
          val = std::max(val, 0.0f);
          expected[idx] = FP16toFP32(FP32toFP16(val));
        }
      }
    }
    ExpectCloseVectors(out, expected, 4e-3f, 1e-3f, "se_unit");
  }
}

TEST(SeUnitGenericTest, ArbitraryDimsAndTransposedLayout) {
  struct Config {
    int c;
    int sek;
    bool transposed;
    int batch;
  };
  const Config configs[] = {{96, 16, false, 2},
                            {96, 16, true, 2},
                            {64, 8, true, 3},
                            {192, 48, true, 2}};
  for (const Config& cfg : configs) {
    const int c = cfg.c;
    const int sek = cfg.sek;
    const int batch = cfg.batch;
    uint64_t rng = 0x778ULL + c * 31 + sek * 7 + (cfg.transposed ? 3 : 0);
    const size_t x_count = static_cast<size_t>(batch) * 64 * c;
    std::vector<uint16_t> x_h(x_count);
    std::vector<uint16_t> skip_h(x_count);
    std::vector<uint16_t> w1_h(static_cast<size_t>(sek) * c);
    std::vector<uint16_t> w2_h(static_cast<size_t>(2) * c * sek);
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
    std::vector<uint16_t> gpu_w1 = w1_h;
    std::vector<uint16_t> gpu_w2 = w2_h;
    if (cfg.transposed) {
      gpu_w1.resize(w1_h.size());
      gpu_w2.resize(w2_h.size());
      for (int k = 0; k < sek; ++k) {
        for (int ch = 0; ch < c; ++ch) {
          gpu_w1[static_cast<size_t>(ch) * sek + k] =
              w1_h[static_cast<size_t>(k) * c + ch];
        }
      }
      for (int j = 0; j < 2 * c; ++j) {
        for (int k = 0; k < sek; ++k) {
          gpu_w2[static_cast<size_t>(k) * (2 * c) + j] =
              w2_h[static_cast<size_t>(j) * sek + k];
        }
      }
    }
    const uint64_t cap = PlanCapacity(
        {static_cast<uint64_t>(x_count) * 2, static_cast<uint64_t>(x_count) * 2,
         gpu_w1.size() * 2, b1.size() * 4, gpu_w2.size() * 2, b2.size() * 4,
         static_cast<uint64_t>(x_count) * 2});
    GpuRunner runner(cap);
    Arena& arena = runner.Data();
    Tensor t_x = runner.Allocate(static_cast<uint64_t>(x_count) * 2);
    Tensor t_s = runner.Allocate(static_cast<uint64_t>(x_count) * 2);
    Tensor t_w1 = runner.Allocate(gpu_w1.size() * 2);
    Tensor t_b1 = runner.Allocate(b1.size() * 4);
    Tensor t_w2 = runner.Allocate(gpu_w2.size() * 2);
    Tensor t_b2 = runner.Allocate(b2.size() * 4);
    Tensor t_y = runner.Allocate(static_cast<uint64_t>(x_count) * 2);
    WriteVector(arena, t_x, PackHalves(x_h));
    WriteVector(arena, t_s, PackHalves(skip_h));
    WriteVector(arena, t_w1, PackHalves(gpu_w1));
    WriteVector(arena, t_b1, b1);
    WriteVector(arena, t_w2, PackHalves(gpu_w2));
    WriteVector(arena, t_b2, b2);
    SeUnitPush push{static_cast<uint32_t>(batch), static_cast<uint32_t>(c),
                    static_cast<uint32_t>(sek), 1u,
                    static_cast<uint32_t>(cfg.transposed ? 3u : 1u)};
    const std::array<BufferSlice, 7> bindings = {
        arena.Slice(t_x),  arena.Slice(t_s),  arena.Slice(t_w1),
        arena.Slice(t_b1), arena.Slice(t_w2), arena.Slice(t_b2),
        arena.Slice(t_y)};
    runner.Run(KernelId::kSeUnit, static_cast<uint32_t>(batch), 1, 1, &push,
               sizeof(push), bindings);
    const std::vector<uint32_t> out_words = ReadVector<uint32_t>(arena, t_y);
    std::vector<uint16_t> out_h(out_words.size() * 2);
    for (size_t i = 0; i < out_words.size(); ++i) {
      out_h[2 * i] = static_cast<uint16_t>(out_words[i] & 0xffffu);
      out_h[2 * i + 1] = static_cast<uint16_t>(out_words[i] >> 16);
    }
    const std::vector<float> out = DecodeHalves(out_h);
    const std::vector<float> x = DecodeHalves(x_h);
    const std::vector<float> skip = DecodeHalves(skip_h);
    const std::vector<float> w1 = DecodeHalves(w1_h);
    const std::vector<float> w2 = DecodeHalves(w2_h);
    std::vector<float> expected(x_count);
    for (int n = 0; n < batch; ++n) {
      std::vector<float> avg(c, 0.0f);
      for (int hw = 0; hw < 64; ++hw) {
        for (int ch = 0; ch < c; ++ch) {
          avg[ch] += x[(static_cast<size_t>(n) * 64 + hw) * c + ch];
        }
      }
      for (int ch = 0; ch < c; ++ch) avg[ch] /= 64.0f;
      std::vector<float> hid(sek, 0.0f);
      for (int k = 0; k < sek; ++k) {
        float acc = b1[k];
        for (int ch = 0; ch < c; ++ch) {
          acc += avg[ch] * w1[static_cast<size_t>(k) * c + ch];
        }
        hid[k] = std::max(acc, 0.0f);
      }
      std::vector<float> sb(2 * c, 0.0f);
      for (int j = 0; j < 2 * c; ++j) {
        float acc = b2[j];
        for (int k = 0; k < sek; ++k) {
          acc += hid[k] * w2[static_cast<size_t>(j) * sek + k];
        }
        sb[j] = acc;
      }
      for (int hw = 0; hw < 64; ++hw) {
        for (int ch = 0; ch < c; ++ch) {
          const size_t idx = (static_cast<size_t>(n) * 64 + hw) * c + ch;
          const float scale = 1.0f / (1.0f + std::exp(-sb[ch]));
          float val = x[idx] * scale + sb[c + ch] + skip[idx];
          val = std::max(val, 0.0f);
          expected[idx] = FP16toFP32(FP32toFP16(val));
        }
      }
    }
    ExpectCloseVectors(out, expected, 4e-3f, 1e-3f, "se_unit_generic");
  }
}

TEST(ResidualActTest, MatchesCpuAtBatches) {
  for (int batch : {1, 3, 7, 16, 256}) {
    const uint32_t total = static_cast<uint32_t>(batch) * 512u;
    const uint32_t nrow = 64u;
    const uint32_t rows = total / nrow;
    uint64_t rng = 0x4444ULL + batch;
    std::vector<uint16_t> a_h(total);
    std::vector<uint16_t> b_h(total);
    std::vector<float> cb_bias(nrow);
    std::vector<float> sb(static_cast<size_t>(rows) * 2 * nrow);
    for (uint32_t i = 0; i < total; ++i) {
      a_h[i] = RandHalfBits(&rng, -1.0f, 1.0f);
      b_h[i] = RandHalfBits(&rng, -1.0f, 1.0f);
    }
    for (float& v : cb_bias) v = RandFloat(&rng, -0.3f, 0.3f);
    for (float& v : sb) v = RandFloat(&rng, -0.5f, 0.5f);
    const uint64_t cap = PlanCapacity(
        {static_cast<uint64_t>(total) * 2, static_cast<uint64_t>(total) * 2,
         sb.size() * 4, static_cast<uint64_t>(total) * 2});
    const std::vector<float> a = DecodeHalves(a_h);
    const std::vector<float> b = DecodeHalves(b_h);
    for (uint32_t mode = 0; mode < 4; ++mode) {
      const uint64_t cb_bytes =
          mode == 3 ? sb.size() * 4
                    : std::max<uint64_t>(cb_bias.size() * 4,
                                         static_cast<uint64_t>(nrow) * 4);
      const uint32_t act = mode == 1 ? 3u : (mode == 2 ? 2u : 1u);
      GpuRunner runner(cap);
      Arena& arena = runner.Data();
      Tensor t_a = runner.Allocate(static_cast<uint64_t>(total) * 2);
      Tensor t_b = runner.Allocate(static_cast<uint64_t>(total) * 2);
      Tensor t_cb = runner.Allocate(cb_bytes);
      Tensor t_y = runner.Allocate(static_cast<uint64_t>(total) * 2);
      WriteVector(arena, t_a, PackHalves(a_h));
      WriteVector(arena, t_b, PackHalves(b_h));
      if (mode == 1) {
        WriteVector(arena, t_cb, cb_bias);
      } else if (mode == 3) {
        WriteVector(arena, t_cb, sb);
      } else {
        std::vector<float> zeros(static_cast<size_t>(nrow), 0.0f);
        WriteVector(arena, t_cb, zeros);
      }
      ResidualActPush push{total, nrow, act, mode};
      const std::array<BufferSlice, 4> bindings = {
          arena.Slice(t_a), arena.Slice(t_b), arena.Slice(t_cb),
          arena.Slice(t_y)};
      const uint32_t grid = static_cast<uint32_t>(DivUp(total, 8 * 256));
      runner.Run(KernelId::kResidualAct, grid, 1, 1, &push, sizeof(push),
                 bindings);
      const std::vector<uint32_t> out_words = ReadVector<uint32_t>(arena, t_y);
      std::vector<uint16_t> out_h(out_words.size() * 2);
      for (size_t i = 0; i < out_words.size(); ++i) {
        out_h[2 * i] = static_cast<uint16_t>(out_words[i] & 0xffffu);
        out_h[2 * i + 1] = static_cast<uint16_t>(out_words[i] >> 16);
      }
      const std::vector<float> out = DecodeHalves(out_h);
      std::vector<float> expected(total);
      for (uint32_t i = 0; i < total; ++i) {
        float val = 0.0f;
        if (mode == 0) {
          val = a[i] + b[i];
        } else if (mode == 1) {
          val = a[i] + cb_bias[i % nrow];
        } else if (mode == 2) {
          val = a[i];
        } else {
          const uint32_t r = i / nrow;
          const uint32_t c = i % nrow;
          const size_t base = static_cast<size_t>(r) * 2 * nrow;
          val = a[i] * sb[base + c] + sb[base + nrow + c] + b[i];
        }
        val = ActivateCpu(val, act);
        expected[i] = FP16toFP32(FP32toFP16(val));
      }
      ExpectCloseVectors(out, expected, 4e-3f, 2e-3f,
                         ("residual_act mode=" + std::to_string(mode) +
                          " batch=" + std::to_string(batch))
                             .c_str());
    }
  }
}

TEST(ResidualActTest, MishTailsAndPackClamp) {
  // Check extreme MISH inputs do not overflow/NaN and large sums clamp on
  // fp16 pack instead of becoming Inf.
  const uint32_t total = 64;
  const uint32_t nrow = 64;
  uint64_t rng = 0x999ULL;
  std::vector<uint16_t> a_h(total);
  a_h[0] = FP32toFP16(100.0f);
  a_h[1] = FP32toFP16(-100.0f);
  a_h[2] = FP32toFP16(50.0f);
  a_h[3] = FP32toFP16(-50.0f);
  for (uint32_t i = 4; i < total; ++i) a_h[i] = RandHalfBits(&rng, -5.0f, 5.0f);
  std::vector<uint16_t> b_h(total, FP32toFP16(65504.0f));
  const uint64_t cap = PlanCapacity(
      {total * 2, total * 2, static_cast<uint64_t>(nrow) * 4, total * 2});
  GpuRunner runner(cap);
  Arena& arena = runner.Data();
  Tensor t_a = runner.Allocate(total * 2);
  Tensor t_b = runner.Allocate(total * 2);
  Tensor t_cb = runner.Allocate(nrow * 4);
  Tensor t_y = runner.Allocate(total * 2);
  WriteVector(arena, t_a, PackHalves(a_h));
  WriteVector(arena, t_b, PackHalves(b_h));
  std::vector<float> cb(nrow, 0.0f);
  WriteVector(arena, t_cb, cb);
  ResidualActPush mish_push{total, nrow, 3u, 2u};
  const std::array<BufferSlice, 4> bindings = {
      arena.Slice(t_a), arena.Slice(t_b), arena.Slice(t_cb), arena.Slice(t_y)};
  runner.Run(KernelId::kResidualAct, 1, 1, 1, &mish_push, sizeof(mish_push),
             bindings);
  const std::vector<float> a = DecodeHalves(a_h);
  const std::vector<uint32_t> mish_words = ReadVector<uint32_t>(arena, t_y);
  std::vector<uint16_t> mish_halves(mish_words.size() * 2);
  for (size_t i = 0; i < mish_words.size(); ++i) {
    mish_halves[2 * i] = static_cast<uint16_t>(mish_words[i] & 0xffffu);
    mish_halves[2 * i + 1] = static_cast<uint16_t>(mish_words[i] >> 16);
  }
  const std::vector<float> mish_out = DecodeHalves(mish_halves);
  for (uint32_t i = 0; i < total; ++i) {
    ASSERT_TRUE(std::isfinite(mish_out[i]));
    EXPECT_NEAR(mish_out[i], MishCpu(a[i]), 5e-3f);
  }
  // Pack clamp: 65504 + 65504 must clamp to 65504, not +Inf.
  ResidualActPush sum_push{total, nrow, 0u, 0u};
  WriteVector(arena, t_a, PackHalves(b_h));
  WriteVector(arena, t_cb, cb);
  runner.Run(KernelId::kResidualAct, 1, 1, 1, &sum_push, sizeof(sum_push),
             bindings);
  const std::vector<uint32_t> sum_words = ReadVector<uint32_t>(arena, t_y);
  for (uint32_t word : sum_words) {
    EXPECT_EQ(word, 0x7bff7bffu);  // 65504.0 in both halves
  }
}

TEST(PolicyMapTest, MatchesCpuAtBatches) {
  const uint32_t used = 5120;
  const std::vector<uint32_t> idx_words = BuildPolicyMapIndex(80);
  std::vector<int32_t> idx(used);
  std::memcpy(idx.data(), idx_words.data(), used * sizeof(int32_t));
  for (int batch : {1, 3, 7, 16, 256}) {
    uint64_t rng = 0x2222ULL + batch;
    std::vector<uint16_t> in_h(static_cast<size_t>(batch) * used);
    for (uint16_t& h : in_h) h = RandHalfBits(&rng, -4.0f, 4.0f);
    const uint64_t out_bytes =
        static_cast<uint64_t>(batch) * kNumOutputPolicy * sizeof(float);
    const uint64_t cap = PlanCapacity(
        {static_cast<uint64_t>(batch) * used * 2, used * 4, out_bytes});
    GpuRunner runner(cap);
    Arena& arena = runner.Data();
    Tensor t_in = runner.Allocate(static_cast<uint64_t>(batch) * used * 2);
    Tensor t_idx = runner.Allocate(used * 4);
    Tensor t_out = runner.Allocate(out_bytes);
    WriteVector(arena, t_in, PackHalves(in_h));
    WriteVector(arena, t_idx, idx);
    std::vector<float> sentinel(static_cast<size_t>(batch) * kNumOutputPolicy,
                                -12345.0f);
    WriteVector(arena, t_out, sentinel);
    PolicyMapPush push{static_cast<uint32_t>(batch), used, 0u,
                       static_cast<uint32_t>(kNumOutputPolicy)};
    const std::array<BufferSlice, 3> bindings = {
        arena.Slice(t_in), arena.Slice(t_idx), arena.Slice(t_out)};
    const uint32_t grid =
        static_cast<uint32_t>(DivUp(static_cast<uint64_t>(batch) * used, 256));
    runner.Run(KernelId::kPolicyMap, grid, 1, 1, &push, sizeof(push), bindings);
    const std::vector<float> out = ReadVector<float>(arena, t_out);
    std::vector<float> expected = sentinel;
    const std::vector<float> in = DecodeHalves(in_h);
    for (int n = 0; n < batch; ++n) {
      for (uint32_t e = 0; e < used; ++e) {
        const int32_t j = idx[e];
        if (j >= 0) {
          expected[static_cast<size_t>(n) * kNumOutputPolicy + j] =
              in[static_cast<size_t>(n) * used + e];
        }
      }
    }
    for (size_t i = 0; i < out.size(); ++i) {
      float a = out[i];
      float b = expected[i];
      uint32_t ab = 0;
      uint32_t bb = 0;
      std::memcpy(&ab, &a, 4);
      std::memcpy(&bb, &b, 4);
      ASSERT_EQ(ab, bb) << "policy_map batch=" << batch << " index=" << i;
    }
  }
}

TEST(HeadsWdlMlhTest, MatchesCpuAtBatches) {
  const int hidden = 128;
  for (int batch : {1, 3, 7, 16, 256}) {
    uint64_t rng = 0x8888ULL + batch;
    std::vector<uint16_t> hv_h(static_cast<size_t>(batch) * hidden);
    std::vector<uint16_t> hm_h(static_cast<size_t>(batch) * hidden);
    std::vector<uint16_t> wv_h(3 * hidden);
    std::vector<uint16_t> wm_h(hidden);
    std::vector<float> bv(3);
    std::vector<float> bm(1);
    for (uint16_t& h : hv_h) h = RandHalfBits(&rng, -1.0f, 1.0f);
    for (uint16_t& h : hm_h) h = RandHalfBits(&rng, -1.0f, 1.0f);
    for (uint16_t& h : wv_h) h = RandHalfBits(&rng, -0.1f, 0.1f);
    for (uint16_t& h : wm_h) h = RandHalfBits(&rng, -0.1f, 0.1f);
    for (float& v : bv) v = RandFloat(&rng, -0.2f, 0.2f);
    bm[0] = RandFloat(&rng, -0.2f, 0.2f);
    const uint64_t cap =
        PlanCapacity({static_cast<uint64_t>(batch) * hidden * 2,
                      static_cast<uint64_t>(batch) * hidden * 2, 3 * hidden * 2,
                      12, hidden * 2, 4, static_cast<uint64_t>(batch) * 12,
                      static_cast<uint64_t>(batch) * 4});
    GpuRunner runner(cap);
    Arena& arena = runner.Data();
    Tensor t_hv = runner.Allocate(static_cast<uint64_t>(batch) * hidden * 2);
    Tensor t_hm = runner.Allocate(static_cast<uint64_t>(batch) * hidden * 2);
    Tensor t_wv = runner.Allocate(3 * hidden * 2);
    Tensor t_bv = runner.Allocate(12);
    Tensor t_wm = runner.Allocate(hidden * 2);
    Tensor t_bm = runner.Allocate(4);
    Tensor t_wdl = runner.Allocate(static_cast<uint64_t>(batch) * 12);
    Tensor t_mlh = runner.Allocate(static_cast<uint64_t>(batch) * 4);
    WriteVector(arena, t_hv, PackHalves(hv_h));
    WriteVector(arena, t_hm, PackHalves(hm_h));
    WriteVector(arena, t_wv, PackHalves(wv_h));
    WriteVector(arena, t_bv, bv);
    WriteVector(arena, t_wm, PackHalves(wm_h));
    WriteVector(arena, t_bm, bm);
    HeadsWdlMlhPush push{static_cast<uint32_t>(batch), hidden, hidden, 0u};
    const std::array<BufferSlice, 8> bindings = {
        arena.Slice(t_hv),  arena.Slice(t_hm), arena.Slice(t_wv),
        arena.Slice(t_bv),  arena.Slice(t_wm), arena.Slice(t_bm),
        arena.Slice(t_wdl), arena.Slice(t_mlh)};
    const uint32_t grid =
        static_cast<uint32_t>(DivUp(batch, 128 / runner.SubgroupSize()));
    runner.Run(KernelId::kHeadsWdlMlh, grid, 1, 1, &push, sizeof(push),
               bindings);
    const std::vector<float> wdl = ReadVector<float>(arena, t_wdl);
    const std::vector<float> mlh = ReadVector<float>(arena, t_mlh);
    const std::vector<float> hv = DecodeHalves(hv_h);
    const std::vector<float> hm = DecodeHalves(hm_h);
    const std::vector<float> wv = DecodeHalves(wv_h);
    const std::vector<float> wm = DecodeHalves(wm_h);
    std::vector<float> expected_wdl(static_cast<size_t>(batch) * 3);
    std::vector<float> expected_mlh(batch);
    for (int n = 0; n < batch; ++n) {
      for (int r = 0; r < 3; ++r) {
        float acc = bv[r];
        for (int k = 0; k < hidden; ++k) {
          acc += hv[static_cast<size_t>(n) * hidden + k] * wv[r * hidden + k];
        }
        expected_wdl[static_cast<size_t>(n) * 3 + r] = acc;
      }
      float acc_m = bm[0];
      for (int k = 0; k < hidden; ++k) {
        acc_m += hm[static_cast<size_t>(n) * hidden + k] * wm[k];
      }
      expected_mlh[n] = std::max(acc_m, 0.0f);
    }
    ExpectCloseVectors(wdl, expected_wdl, 3e-3f, 1e-3f, "heads_wdl_mlh wdl");
    ExpectCloseVectors(mlh, expected_mlh, 3e-3f, 1e-3f, "heads_wdl_mlh mlh");
  }
}

// ---- Strict validator and negative tests (no GPU needed) ----

void SetMinimalInputWeights(pblczero::Weights* weights) {
  auto* input = weights->mutable_input();
  const int in_channels = 112;
  const int out_channels = 128;
  std::vector<uint16_t> params(
      static_cast<size_t>(in_channels) * out_channels * 9, FP32toFP16(0.01f));
  pblczero::Weights::Layer layer;
  layer.set_encoding(pblczero::Weights::Layer::LINEAR16);
  layer.set_min_val(-1.0f);
  layer.set_max_val(1.0f);
  layer.set_params(std::string_view(
      reinterpret_cast<const char*>(params.data()), params.size() * 2));
  layer.add_dims(out_channels);
  layer.add_dims(in_channels);
  layer.add_dims(3);
  layer.add_dims(3);
  *input->mutable_weights() = layer;
}

pblczero::Weights MakeMinimalInputWeights() {
  pblczero::Weights weights;
  SetMinimalInputWeights(&weights);
  return weights;
}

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

pblczero::Weights MakeMinimalT74Weights() {
  pblczero::Weights weights;
  SetConvBlockF32(weights.mutable_input(), 128, 112, 9, 0.01f);
  auto* residual = weights.add_residual();
  SetConvBlockF32(residual->mutable_conv1(), 128, 128, 9, 0.01f);
  SetConvBlockF32(residual->mutable_conv2(), 128, 128, 9, 0.01f);
  auto* se = residual->mutable_se();
  SetLayerF32(se->mutable_w1(), std::vector<float>(32 * 128, 0.01f));
  SetLayerF32(se->mutable_b1(), std::vector<float>(32, 0.0f));
  SetLayerF32(se->mutable_w2(), std::vector<float>(2 * 128 * 32, 0.01f));
  SetLayerF32(se->mutable_b2(), std::vector<float>(2 * 128, 0.0f));
  SetConvBlockF32(weights.mutable_policy1(), 128, 128, 9, 0.01f);
  SetConvBlockF32(weights.mutable_policy(), 80, 128, 9, 0.01f);
  SetConvBlockF32(weights.mutable_value(), 32, 128, 1, 0.01f);
  SetLayerF32(weights.mutable_ip1_val_w(),
              std::vector<float>(128 * 32 * 64, 0.01f));
  SetLayerF32(weights.mutable_ip1_val_b(), std::vector<float>(128, 0.0f));
  SetLayerF32(weights.mutable_ip2_val_w(), std::vector<float>(3 * 128, 0.01f));
  SetLayerF32(weights.mutable_ip2_val_b(), std::vector<float>(3, 0.0f));
  SetConvBlockF32(weights.mutable_moves_left(), 8, 128, 1, 0.01f);
  SetLayerF32(weights.mutable_ip1_mov_w(),
              std::vector<float>(128 * 8 * 64, 0.01f));
  SetLayerF32(weights.mutable_ip1_mov_b(), std::vector<float>(128, 0.0f));
  SetLayerF32(weights.mutable_ip2_mov_w(), std::vector<float>(128, 0.01f));
  SetLayerF32(weights.mutable_ip2_mov_b(), std::vector<float>(1, 0.0f));
  return weights;
}

TEST(ValidatorTest, RejectsMalformedAndInt8Layers) {
  {
    pblczero::Weights weights = MakeMinimalInputWeights();
    weights.mutable_input()->mutable_weights()->set_encoding(
        static_cast<pblczero::Weights::Layer::Encoding>(5));
    try {
      ValidateConvWeights(weights);
      FAIL() << "INT8 encoding should be rejected";
    } catch (const Exception& e) {
      EXPECT_NE(std::string(e.what()).find("INT8"), std::string::npos);
    }
  }
  {
    pblczero::Weights weights = MakeMinimalInputWeights();
    pblczero::Weights::Layer* w = weights.mutable_input()->mutable_weights();
    std::vector<float> values(16, 1.0f);
    values[3] = std::numeric_limits<float>::quiet_NaN();
    w->set_encoding(pblczero::Weights::Layer::FLOAT32);
    w->set_params(std::string_view(reinterpret_cast<const char*>(values.data()),
                                   values.size() * sizeof(float)));
    w->mutable_dims()->clear();
    w->add_dims(16);
    EXPECT_THROW(ValidateConvWeights(weights), Exception);
    values[3] = std::numeric_limits<float>::infinity();
    w->set_params(std::string_view(reinterpret_cast<const char*>(values.data()),
                                   values.size() * sizeof(float)));
    EXPECT_THROW(ValidateConvWeights(weights), Exception);
  }
  {
    pblczero::Weights weights = MakeMinimalInputWeights();
    pblczero::Weights::Layer* w = weights.mutable_input()->mutable_weights();
    w->set_params(std::string_view("abc", 3));
    EXPECT_THROW(ValidateConvWeights(weights), Exception);
    w->set_params(std::string_view("abcd", 4));
    w->mutable_dims()->clear();
    w->add_dims(3);
    w->add_dims(3);
    EXPECT_THROW(ValidateConvWeights(weights), Exception);
    w->mutable_dims()->clear();
    w->add_dims(0);
    EXPECT_THROW(ValidateConvWeights(weights), Exception);
    w->mutable_dims()->clear();
    w->add_dims(0x80000000u);
    w->add_dims(0x80000000u);
    EXPECT_THROW(ValidateConvWeights(weights), Exception);
  }
  {
    pblczero::Weights weights = MakeMinimalInputWeights();
    auto set_layer = [](pblczero::Weights::Layer* layer, int elements,
                        float fill) {
      std::vector<float> values(static_cast<size_t>(elements), fill);
      layer->set_encoding(pblczero::Weights::Layer::FLOAT32);
      layer->set_params(
          std::string_view(reinterpret_cast<const char*>(values.data()),
                           values.size() * sizeof(float)));
      layer->mutable_dims()->clear();
      layer->add_dims(elements);
    };
    auto* conv = weights.mutable_input();
    set_layer(conv->mutable_bn_means(), 128, 0.0f);
    set_layer(conv->mutable_bn_stddivs(), 128, 0.0f);
    try {
      ValidateConvWeights(weights);
      FAIL() << "zero bn_stddivs should be rejected";
    } catch (const Exception& e) {
      EXPECT_NE(std::string(e.what()).find("bn_stddivs"), std::string::npos);
    }
    set_layer(conv->mutable_bn_stddivs(), 128, -1.0f);
    try {
      ValidateConvWeights(weights);
      FAIL() << "negative bn_stddivs should be rejected";
    } catch (const Exception& e) {
      EXPECT_NE(std::string(e.what()).find("bn_stddivs"), std::string::npos);
    }
    set_layer(conv->mutable_bn_means(), 128,
              std::numeric_limits<float>::quiet_NaN());
    try {
      ValidateConvWeights(weights);
      FAIL() << "NaN bn_means should be rejected";
    } catch (const Exception& e) {
      EXPECT_NE(std::string(e.what()).find("non-finite"), std::string::npos);
    }
  }
  {
    EXPECT_THROW(ValidateExpectedElements("t", -1, 1), Exception);
    EXPECT_THROW(ValidateExpectedElements("t", 1, -1), Exception);
    EXPECT_THROW(ValidateExpectedElements("t", 0, 0), Exception);
    EXPECT_THROW(ValidateExpectedElements("t", 2, 3), Exception);
    EXPECT_NO_THROW(ValidateExpectedElements("t", 3, 3));
  }
}

TEST(ValidatorTest, RejectsSmuggledFieldsAndAsymmetricBn) {
  const auto expect_validation_error = [](const pblczero::Weights& weights,
                                          const std::string& needle) {
    try {
      ValidateConvWeights(weights);
      FAIL() << "Expected rejection: " << needle;
    } catch (const Exception& e) {
      EXPECT_NE(std::string(e.what()).find(needle), std::string::npos)
          << e.what();
    }
  };
  {
    pblczero::Weights weights = MakeMinimalT74Weights();
    weights.mutable_policy_heads();
    expect_validation_error(weights, "policy_heads");
  }
  {
    pblczero::Weights weights = MakeMinimalT74Weights();
    weights.mutable_value_heads();
    expect_validation_error(weights, "value_heads");
  }
  {
    pblczero::Weights weights = MakeMinimalT74Weights();
    weights.add_pol_encoder();
    expect_validation_error(weights, "Policy encoder");
  }
  {
    pblczero::Weights weights = MakeMinimalT74Weights();
    weights.mutable_smolgen_w();
    expect_validation_error(weights, "Smolgen");
  }
  {
    pblczero::Weights weights = MakeMinimalT74Weights();
    weights.mutable_smolgen_b();
    expect_validation_error(weights, "Smolgen");
  }
  {
    pblczero::Weights weights = MakeMinimalT74Weights();
    weights.mutable_ip_pol_w()->set_encoding(
        static_cast<pblczero::Weights::Layer::Encoding>(5));
    expect_validation_error(weights, "INT8");
  }
  {
    pblczero::Weights weights = MakeMinimalT74Weights();
    weights.mutable_ip_emb_w()->set_encoding(
        static_cast<pblczero::Weights::Layer::Encoding>(5));
    expect_validation_error(weights, "INT8");
  }
  {
    pblczero::Weights weights = MakeMinimalT74Weights();
    weights.mutable_ip_val_b()->set_encoding(
        static_cast<pblczero::Weights::Layer::Encoding>(5));
    expect_validation_error(weights, "INT8");
  }
  {
    pblczero::Weights weights = MakeMinimalInputWeights();
    auto* input = weights.mutable_input();
    SetLayerF32(input->mutable_bn_means(), std::vector<float>(128, 0.0f));
    SetLayerF32(input->mutable_bn_stddivs(), std::vector<float>(128, 1.0f));
    SetLayerF32(input->mutable_bn_gammas(), std::vector<float>(128, 1.0f));
    expect_validation_error(weights, "bn_gammas");
  }
  {
    pblczero::Weights weights = MakeMinimalInputWeights();
    auto* input = weights.mutable_input();
    SetLayerF32(input->mutable_bn_means(), std::vector<float>(128, 0.0f));
    SetLayerF32(input->mutable_bn_stddivs(), std::vector<float>(128, 1.0f));
    SetLayerF32(input->mutable_bn_betas(), std::vector<float>(128, 0.0f));
    expect_validation_error(weights, "bn_gammas");
  }
}

pblczero::Net MakeValidFormatNet();

TEST(ValidatorTest, RejectsPostBnFoldOverflow) {
  pblczero::Weights raw = MakeMinimalT74Weights();
  auto* input = raw.mutable_input();
  SetLayerF32(input->mutable_weights(),
              std::vector<float>(128 * 112 * 9, 1.0e30f));
  SetLayerF32(input->mutable_bn_means(), std::vector<float>(128, 0.0f));
  SetLayerF32(input->mutable_bn_stddivs(), std::vector<float>(128, 1.0f));
  SetLayerF32(input->mutable_bn_gammas(), std::vector<float>(128, 1.0e30f));
  SetLayerF32(input->mutable_bn_betas(), std::vector<float>(128, 0.0f));
  EXPECT_NO_THROW(ValidateConvWeights(raw));

  MultiHeadWeights folded(raw);
  try {
    ValidateFoldedConvWeights(folded);
    FAIL() << "Post-BN-fold overflow should be rejected";
  } catch (const Exception& e) {
    EXPECT_NE(std::string(e.what()).find("non-finite"), std::string::npos)
        << e.what();
  }

  WeightsFile net = MakeValidFormatNet();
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

TEST(FactoryRejectTest, MalformedWeightsRejectedBeforeGpu) {
  OptionsDict options;
  options.Set<int>("gpu", -1);
  const auto expect_message = [&](WeightsFile net, const std::string& needle) {
    std::optional<WeightsFile> opt = net;
    try {
      MakeVulkanNetwork<fp16>(opt, options);
      FAIL() << "Malformed net should be rejected: " << needle;
    } catch (const Exception& e) {
      EXPECT_NE(std::string(e.what()).find(needle), std::string::npos)
          << e.what();
    }
  };
  {
    WeightsFile net = MakeValidFormatNet();
    SetMinimalInputWeights(net.mutable_weights());
    net.mutable_weights()->mutable_input()->mutable_weights()->set_encoding(
        static_cast<pblczero::Weights::Layer::Encoding>(5));
    expect_message(net, "INT8");
  }
  {
    WeightsFile net = MakeValidFormatNet();
    SetMinimalInputWeights(net.mutable_weights());
    auto* layer = net.mutable_weights()->mutable_input()->mutable_weights();
    std::vector<float> values(16, 1.0f);
    values[4] = std::numeric_limits<float>::quiet_NaN();
    layer->set_encoding(pblczero::Weights::Layer::FLOAT32);
    layer->set_params(
        std::string_view(reinterpret_cast<const char*>(values.data()),
                         values.size() * sizeof(float)));
    layer->mutable_dims()->clear();
    layer->add_dims(16);
    expect_message(net, "non-finite");
  }
  {
    WeightsFile net = MakeValidFormatNet();
    SetMinimalInputWeights(net.mutable_weights());
    auto* layer = net.mutable_weights()->mutable_input()->mutable_weights();
    layer->mutable_dims()->clear();
    layer->add_dims(3);
    layer->add_dims(3);
    expect_message(net, "dims");
  }
  {
    WeightsFile net = MakeValidFormatNet();
    SetMinimalInputWeights(net.mutable_weights());
    auto* input = net.mutable_weights()->mutable_input();
    auto* means = input->mutable_bn_means();
    std::vector<float> mean_values(128, 0.0f);
    means->set_encoding(pblczero::Weights::Layer::FLOAT32);
    means->set_params(
        std::string_view(reinterpret_cast<const char*>(mean_values.data()),
                         mean_values.size() * sizeof(float)));
    means->add_dims(128);
    auto* sd = input->mutable_bn_stddivs();
    std::vector<float> values(128, 0.0f);
    sd->set_encoding(pblczero::Weights::Layer::FLOAT32);
    sd->set_params(
        std::string_view(reinterpret_cast<const char*>(values.data()),
                         values.size() * sizeof(float)));
    sd->add_dims(128);
    expect_message(net, "bn_stddivs");
  }
}

TEST(FactoryRejectTest, RegistrationNamesAndPriorities) {
  const std::vector<std::string> names =
      NetworkFactory::Get()->GetBackendsList();
  EXPECT_NE(std::find(names.begin(), names.end(), "vulkan-fp16"), names.end());
  EXPECT_NE(std::find(names.begin(), names.end(), "vulkan-fp32"), names.end());
  EXPECT_NE(std::find(names.begin(), names.end(), "vulkan-auto"), names.end());
  EXPECT_EQ(std::find(names.begin(), names.end(), "vulkan-int8"), names.end());
  EXPECT_EQ(std::find(names.begin(), names.end(), "vulkan"), names.end());
}

pblczero::Net MakeValidFormatNet() {
  pblczero::Net net;
  net.mutable_format()->set_weights_encoding(pblczero::Format::LINEAR16);
  auto* nf = net.mutable_format()->mutable_network_format();
  nf->set_input(pblczero::NetworkFormat::INPUT_CLASSICAL_112_PLANE);
  nf->set_output(pblczero::NetworkFormat::OUTPUT_WDL);
  nf->set_network(pblczero::NetworkFormat::NETWORK_SE_WITH_HEADFORMAT);
  nf->set_policy(pblczero::NetworkFormat::POLICY_CONVOLUTION);
  nf->set_value(pblczero::NetworkFormat::VALUE_WDL);
  nf->set_moves_left(pblczero::NetworkFormat::MOVES_LEFT_V1);
  nf->set_default_activation(pblczero::NetworkFormat::DEFAULT_ACTIVATION_RELU);
  nf->set_input_embedding(pblczero::NetworkFormat::INPUT_EMBEDDING_NONE);
  return net;
}

TEST(FactoryRejectTest, FormatAndOptionValidationWithoutWeights) {
  const OptionsDict empty;
  EXPECT_THROW(MakeVulkanNetwork<fp16>(std::nullopt, empty), Exception);
  {
    std::optional<WeightsFile> net = MakeValidFormatNet();
    EXPECT_THROW(MakeVulkanNetwork<fp16>(net, empty), Exception);
  }
  {
    auto net = MakeValidFormatNet();
    net.mutable_format()->mutable_network_format()->set_value(
        pblczero::NetworkFormat::VALUE_CLASSICAL);
    std::optional<WeightsFile> opt = net;
    EXPECT_THROW(MakeVulkanNetwork<fp16>(opt, empty), Exception);
  }
  {
    auto net = MakeValidFormatNet();
    net.mutable_format()->mutable_network_format()->set_moves_left(
        pblczero::NetworkFormat::MOVES_LEFT_NONE);
    std::optional<WeightsFile> opt = net;
    EXPECT_THROW(MakeVulkanNetwork<fp16>(opt, empty), Exception);
  }
  {
    auto net = MakeValidFormatNet();
    net.mutable_format()->mutable_network_format()->set_network(
        pblczero::NetworkFormat::NETWORK_ATTENTIONBODY_WITH_HEADFORMAT);
    std::optional<WeightsFile> opt = net;
    EXPECT_THROW(MakeVulkanNetwork<fp16>(opt, empty), Exception);
  }
  {
    auto net = MakeValidFormatNet();
    net.mutable_format()->mutable_network_format()->set_policy(
        pblczero::NetworkFormat::POLICY_ATTENTION);
    std::optional<WeightsFile> opt = net;
    EXPECT_THROW(MakeVulkanNetwork<fp16>(opt, empty), Exception);
  }
  {
    auto net = MakeValidFormatNet();
    net.mutable_format()->mutable_network_format()->set_input_embedding(
        pblczero::NetworkFormat::INPUT_EMBEDDING_PE_MAP);
    std::optional<WeightsFile> opt = net;
    EXPECT_THROW(MakeVulkanNetwork<fp16>(opt, empty), Exception);
  }
  {
    auto net = MakeValidFormatNet();
    net.mutable_format()->set_weights_encoding(
        static_cast<pblczero::Format::Encoding>(2));
    std::optional<WeightsFile> opt = net;
    EXPECT_THROW(MakeVulkanNetwork<fp16>(opt, empty), Exception);
  }
}

std::vector<float> PatternValues(size_t count, uint64_t seed, float scale,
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

void SetLayerPattern(pblczero::Weights::Layer* layer, size_t count,
                     uint64_t seed, float scale, float offset = 0.0f) {
  SetLayerF32(layer, PatternValues(count, seed, scale, offset));
}

void SetConvBlockPattern(pblczero::Weights::ConvBlock* block, int out_channels,
                         int in_channels, int taps, uint64_t seed,
                         float scale = 0.02f) {
  SetLayerPattern(block->mutable_weights(),
                  static_cast<size_t>(out_channels) * in_channels * taps, seed,
                  scale);
  SetLayerPattern(block->mutable_biases(), out_channels, seed + 1, 0.02f);
}

void SetSeUnitPattern(pblczero::Weights::SEunit* se, int channels, int sek,
                      uint64_t seed) {
  SetLayerPattern(se->mutable_w1(), static_cast<size_t>(sek) * channels, seed,
                  0.02f);
  SetLayerPattern(se->mutable_b1(), sek, seed + 1, 0.02f);
  SetLayerPattern(se->mutable_w2(), static_cast<size_t>(2) * channels * sek,
                  seed + 2, 0.02f);
  SetLayerPattern(se->mutable_b2(), static_cast<size_t>(2) * channels, seed + 3,
                  0.02f);
}

pblczero::Weights MakeGenericT74Weights(int channels, int se_hidden) {
  constexpr int policy_channels = 88;
  constexpr int value_channels = 16;
  constexpr int hidden_value = 64;
  constexpr int moves_channels = 16;
  constexpr int hidden_moves = 80;
  pblczero::Weights weights;
  SetConvBlockPattern(weights.mutable_input(), channels, 112, 9, 0x7401ULL);
  for (int b = 0; b < 2; ++b) {
    auto* residual = weights.add_residual();
    const uint64_t base = 0x7410ULL + b * 100ULL;
    SetConvBlockPattern(residual->mutable_conv1(), channels, channels, 9, base);
    SetConvBlockPattern(residual->mutable_conv2(), channels, channels, 9,
                        base + 10);
    SetSeUnitPattern(residual->mutable_se(), channels, se_hidden, base + 20);
  }
  SetConvBlockPattern(weights.mutable_policy1(), channels, channels, 9,
                      0x7501ULL);
  SetConvBlockPattern(weights.mutable_policy(), policy_channels, channels, 9,
                      0x7502ULL);
  SetConvBlockPattern(weights.mutable_value(), value_channels, channels, 1,
                      0x7601ULL);
  SetLayerPattern(weights.mutable_ip1_val_w(),
                  static_cast<size_t>(hidden_value) * value_channels * 64,
                  0x7602ULL, 0.02f);
  SetLayerPattern(weights.mutable_ip1_val_b(), hidden_value, 0x7603ULL, 0.02f);
  SetLayerPattern(weights.mutable_ip2_val_w(), 3 * hidden_value, 0x7604ULL,
                  0.02f);
  SetLayerPattern(weights.mutable_ip2_val_b(), 3, 0x7605ULL, 0.02f);
  SetConvBlockPattern(weights.mutable_moves_left(), moves_channels, channels, 1,
                      0x7701ULL);
  SetLayerPattern(weights.mutable_ip1_mov_w(),
                  static_cast<size_t>(hidden_moves) * moves_channels * 64,
                  0x7702ULL, 0.02f);
  SetLayerPattern(weights.mutable_ip1_mov_b(), hidden_moves, 0x7703ULL, 0.02f);
  SetLayerPattern(weights.mutable_ip2_mov_w(), hidden_moves, 0x7704ULL, 0.02f);
  SetLayerPattern(weights.mutable_ip2_mov_b(), 1, 0x7705ULL, 0.02f);
  return weights;
}

void RunGenericT74NetworkCheck(const WeightsFile& net,
                               const OptionsDict& vk_options) {
  auto vk = NetworkFactory::Get()->Create(
      "vulkan-fp16", std::optional<WeightsFile>(net), vk_options);
  ASSERT_NE(vk.get(), nullptr);
  auto comp = vk->NewComputation();
  for (int sample = 0; sample < 2; ++sample) {
    InputPlanes planes(kInputPlanes);
    uint64_t state = 0x9001ULL + sample * 97ULL;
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

TEST(GenericConvNetworkTest, NonDefaultAndFusedDimensionsComputeFinite) {
  struct Config {
    int channels;
    int se_hidden;
  };
  const Config configs[] = {{64, 16}, {96, 16}, {96, 72}, {128, 64}};
  for (const Config& cfg : configs) {
    pblczero::Weights raw = MakeGenericT74Weights(cfg.channels, cfg.se_hidden);
    EXPECT_NO_THROW(ValidateConvWeights(raw));
    MultiHeadWeights folded(raw);
    EXPECT_NO_THROW(ValidateFoldedConvWeights(folded));
    const ConvWeightBlob blob =
        PrepareConvWeights(folded, (uint64_t{1} << 30) - 64, 64, true, true);
    EXPECT_EQ(blob.residual_channels, static_cast<uint32_t>(cfg.channels));
    EXPECT_EQ(blob.se_hidden, static_cast<uint32_t>(cfg.se_hidden));
    EXPECT_EQ(blob.policy_channels, 88u);
    EXPECT_EQ(blob.value_channels, 16u);
    EXPECT_EQ(blob.moves_channels, 16u);
    EXPECT_EQ(blob.hidden_value_channels, 64u);
    EXPECT_EQ(blob.hidden_moves_channels, 80u);
    WeightsFile net = MakeValidFormatNet();
    *net.mutable_weights() = raw;
    OptionsDict vk_options;
    vk_options.Set<int>("max_batch", 2);
    vk_options.Set<int>("min_batch", 1);
    vk_options.Set<int>("opt_batch", 1);
    vk_options.Set<bool>("debug_checks", true);
    RunGenericT74NetworkCheck(net, vk_options);
  }
}

std::optional<WeightsFile> LoadTestWeights() {
  const char* path = std::getenv("VK_TEST_CONV_WEIGHTS");
  if (path == nullptr || *path == '\0') return std::nullopt;
  return LoadWeightsFromFile(path);
}

TEST(VulkanNetworkTest, OptionsRejectedAndAllRead) {
  auto weights = LoadTestWeights();
  if (!weights) GTEST_SKIP() << "VK_TEST_CONV_WEIGHTS not set";
  auto expect_bad = [&](const char* key, int value) {
    OptionsDict options;
    options.Set<int>(key, value);
    EXPECT_THROW(MakeVulkanNetwork<fp16>(weights, options), Exception) << key;
  };
  expect_bad("max_batch", 0);
  expect_bad("max_batch", -4);
  expect_bad("min_batch", 0);
  expect_bad("opt_batch", -1);
  expect_bad("gpu", -1);
  expect_bad("subgroup_size", 64);
  expect_bad("subgroup_size", 4);
  expect_bad("gpu_timeout_ms", 0);
  expect_bad("gpu_timeout_ms", -5);
  {
    OptionsDict options;
    options.Set<bool>("multi_stream", true);
    EXPECT_THROW(MakeVulkanNetwork<fp16>(weights, options), Exception);
  }
  {
    OptionsDict options;
    options.Set<int>("res_block_fusing", 1);
    EXPECT_THROW(MakeVulkanNetwork<fp16>(weights, options), Exception);
  }
  {
    OptionsDict options;
    options.Set<int>("min_batch", 8);
    options.Set<int>("max_batch", 4);
    EXPECT_THROW(MakeVulkanNetwork<fp16>(weights, options), Exception);
  }
  // All documented options set with valid types must be consumed so
  // CheckAllOptionsRead succeeds (catches any unread option).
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
  options->Set<std::string>("winograd", "auto");
  options->Set<bool>("debug_dump", false);
  options->Set<int>("gpu_timeout_ms", 2000);
  options->Set<bool>("debug_checks", true);
  EXPECT_NO_THROW(MakeVulkanNetwork<fp16>(weights, *options));
  EXPECT_NO_THROW(options->CheckAllOptionsRead("vulkan"));
  // Bool form of res_block_fusing is also accepted.
  OptionsDict bool_fusing;
  bool_fusing.Set<int>("max_batch", 4);
  bool_fusing.Set<int>("min_batch", 1);
  bool_fusing.Set<int>("opt_batch", 1);
  bool_fusing.Set<bool>("res_block_fusing", true);
  EXPECT_NO_THROW(MakeVulkanNetwork<fp16>(weights, bool_fusing));
  EXPECT_NO_THROW(bool_fusing.CheckAllOptionsRead("vulkan"));
  // subgroup_size=0 selects the device default subgroup size.
  OptionsDict zero_sg;
  zero_sg.Set<int>("max_batch", 4);
  zero_sg.Set<int>("min_batch", 1);
  zero_sg.Set<int>("opt_batch", 1);
  zero_sg.Set<int>("subgroup_size", 0);
  EXPECT_NO_THROW(MakeVulkanNetwork<fp16>(weights, zero_sg));
  EXPECT_NO_THROW(zero_sg.CheckAllOptionsRead("vulkan"));
  // opt_batch < 7 must not loop in GetPreferredBatchStep().
  for (int opt = 1; opt <= 7; ++opt) {
    OptionsDict small_opt;
    small_opt.Set<int>("max_batch", 16);
    small_opt.Set<int>("min_batch", 1);
    small_opt.Set<int>("opt_batch", opt);
    auto network = MakeVulkanNetwork<fp16>(weights, small_opt);
    EXPECT_EQ(network->GetPreferredBatchStep(), opt < 7 ? 1 : 7) << opt;
  }
  // mlh=false advertises MOVES_LEFT_NONE.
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

TEST(VulkanNetworkTest, AddInputBoundsAndRecreate) {
  auto weights = LoadTestWeights();
  if (!weights) GTEST_SKIP() << "VK_TEST_CONV_WEIGHTS not set";
  OptionsDict options;
  options.Set<int>("max_batch", 4);
  options.Set<int>("min_batch", 1);
  options.Set<int>("opt_batch", 1);
  options.Set<bool>("debug_checks", true);
  {
    auto network = MakeVulkanNetwork<fp16>(weights, options);
    auto computation = network->NewComputation();
    InputPlanes good(kInputPlanes);
    for (int p = 0; p < kInputPlanes; ++p) {
      good[p].mask = 0x0000000100000001ULL;
      good[p].value = 1.0f;
    }
    InputPlanes bad(kInputPlanes - 1);
    EXPECT_THROW(computation->AddInput(InputPlanes(bad)), Exception);
    for (int i = 0; i < 4; ++i) {
      EXPECT_NO_THROW(computation->AddInput(InputPlanes(good)));
    }
    EXPECT_THROW(computation->AddInput(InputPlanes(good)), Exception);
    computation->ComputeBlocking();
    ASSERT_EQ(computation->GetBatchSize(), 4);
    for (int i = 0; i < 4; ++i) {
      EXPECT_TRUE(std::isfinite(computation->GetQVal(i)));
      EXPECT_TRUE(std::isfinite(computation->GetDVal(i)));
      EXPECT_TRUE(std::isfinite(computation->GetMVal(i)));
      for (int m = 0; m < kNumOutputPolicy; ++m) {
        ASSERT_TRUE(std::isfinite(computation->GetPVal(i, m)));
      }
    }
  }
  // Empty batch is a no-op.
  {
    auto network = MakeVulkanNetwork<fp16>(weights, options);
    auto computation = network->NewComputation();
    EXPECT_NO_THROW(computation->ComputeBlocking());
  }
  InputPlanes start(kInputPlanes);
  for (auto& plane : start) {
    plane.mask = 0;
    plane.value = 0.0f;
  }
  start[0].mask = 0x000000000000ffffULL;
  start[0].value = 1.0f;
  for (int i = 0; i < 100; ++i) {
    auto network = MakeVulkanNetwork<fp16>(weights, options);
    auto computation = network->NewComputation();
    computation->AddInput(InputPlanes(start));
    computation->ComputeBlocking();
    ASSERT_TRUE(std::isfinite(computation->GetQVal(0))) << "iteration " << i;
    ASSERT_TRUE(std::isfinite(computation->GetDVal(0))) << "iteration " << i;
    ASSERT_TRUE(std::isfinite(computation->GetMVal(0))) << "iteration " << i;
  }
}

TEST(VulkanNetworkTest, ForkInt8Rejected) {
  const char* path = std::getenv("VK_TEST_FORK_INT8_WEIGHTS");
  if (path == nullptr || *path == '\0') {
    GTEST_SKIP() << "VK_TEST_FORK_INT8_WEIGHTS not set";
  }
  const WeightsFile weights = LoadWeightsFromFile(path);
  const OptionsDict options;
  try {
    MakeVulkanNetwork<fp16>(weights, options);
    FAIL() << "fork INT8 net should be rejected";
  } catch (const Exception& e) {
    EXPECT_NE(std::string(e.what()).find("INT8"), std::string::npos)
        << e.what();
  }
}

TEST(VulkanContextTest, SubgroupAndLimits) {
  VulkanContext& ctx = VulkanContext::Get(0);
  EXPECT_TRUE(IsSupportedSubgroupSize(32));
  EXPECT_FALSE(IsSupportedSubgroupSize(64));
  const Limits& limits = ctx.LimitsInfo();
  const uint32_t default_sg = ctx.SubgroupSize();
  const bool fixed_size =
      ctx.DeviceInfo().MinSubgroupSize() == ctx.DeviceInfo().MaxSubgroupSize();
  const bool controllable =
      limits.has_subgroup_size_control &&
      (limits.required_subgroup_size_stages & VK_SHADER_STAGE_COMPUTE_BIT) != 0;
  for (uint32_t subgroup_size : {8u, 16u, 32u}) {
    const bool in_range = controllable &&
                          subgroup_size >= ctx.DeviceInfo().MinSubgroupSize() &&
                          subgroup_size <= ctx.DeviceInfo().MaxSubgroupSize();
    if (fixed_size && subgroup_size == default_sg) {
      EXPECT_NO_THROW(ctx.ResolveSubgroupSize(subgroup_size)) << subgroup_size;
      EXPECT_EQ(ctx.ResolveSubgroupSize(subgroup_size), 0u) << subgroup_size;
    } else if (in_range) {
      EXPECT_NO_THROW(ctx.ResolveSubgroupSize(subgroup_size)) << subgroup_size;
      EXPECT_EQ(ctx.ResolveSubgroupSize(subgroup_size), subgroup_size)
          << subgroup_size;
    } else {
      EXPECT_THROW(ctx.ResolveSubgroupSize(subgroup_size), Exception)
          << subgroup_size;
    }
  }
  if (!IsSupportedSubgroupSize(default_sg)) {
    EXPECT_THROW(ctx.ResolveSubgroupSize(0), Exception);
  } else if (fixed_size) {
    EXPECT_EQ(ctx.ResolveSubgroupSize(0), 0u);
  } else if (controllable && default_sg >= ctx.DeviceInfo().MinSubgroupSize() &&
             default_sg <= ctx.DeviceInfo().MaxSubgroupSize()) {
    EXPECT_EQ(ctx.ResolveSubgroupSize(0), default_sg);
  } else {
    EXPECT_THROW(ctx.ResolveSubgroupSize(0), Exception);
  }
  EXPECT_THROW(ctx.ResolveSubgroupSize(64), Exception);
  EXPECT_THROW(ctx.ResolveSubgroupSize(4), Exception);
  EXPECT_THROW(ctx.ValidateKernel(KernelId::kGemmF16Tiled, 64), Exception);
  EXPECT_GT(ctx.MaxStorageBufferRange(), 0u);
  EXPECT_GT(ctx.MaxArenaRange(), 0u);
  EXPECT_LE(ctx.MaxArenaRange(), ctx.MaxStorageBufferRange());
  EXPECT_LE(ctx.MaxArenaRange(), kMaxArenaRange);
  EXPECT_EQ(ctx.MaxArenaRange() % ctx.ArenaAlignment(), 0u);
  EXPECT_EQ(ctx.ArenaAlignment() >= 64, true);
  EXPECT_THROW(ctx.GetPipeline(KernelId::kCount, 0), Exception);
  EXPECT_TRUE(GetShaderInfo(KernelId::kGemmF16Tiled).uses_subgroups);
  EXPECT_FALSE(GetShaderInfo(KernelId::kGemmF16Tiled).pin_subgroup_size);
  EXPECT_FALSE(GetShaderInfo(KernelId::kGemmF16Slm).uses_subgroups);
  EXPECT_TRUE(GetShaderInfo(KernelId::kGemmF16Slm).pin_subgroup_size);
  EXPECT_FALSE(GetShaderInfo(KernelId::kGemmF16SlmWinoC16).uses_subgroups);
  EXPECT_TRUE(GetShaderInfo(KernelId::kGemmF16SlmWinoC16).pin_subgroup_size);
  EXPECT_FALSE(GetShaderInfo(KernelId::kWinogradOutSe32).uses_subgroups);
  EXPECT_TRUE(GetShaderInfo(KernelId::kWinogradOutSe32).pin_subgroup_size);
}

TEST(VulkanNetworkTest, ClassicalHeadsAndNonSeResNet) {
  const auto check_net = [](const WeightsFile& net) {
    for (const char* backend : {"vulkan-fp16", "vulkan-fp32"}) {
      OptionsDict opts;
      opts.Set<int>("max_batch", 8);
      auto vk = NetworkFactory::Get()->Create(
          backend, std::optional<WeightsFile>(net), opts);
      ASSERT_NE(vk.get(), nullptr) << backend;
      auto comp = vk->NewComputation();
      for (int sample = 0; sample < 2; ++sample) {
        InputPlanes planes(kInputPlanes);
        uint64_t state = 0x5101ULL + sample * 131ULL;
        for (auto& plane : planes) {
          state = state * 6364136223846793005ULL + 1442695040888963407ULL;
          plane.mask = (state >> 7) & 0x00000000000000ffULL;
          plane.value = (sample == 0) ? 1.0f : 0.5f;
        }
        comp->AddInput(std::move(planes));
      }
      comp->ComputeBlocking();
      for (int i = 0; i < 2; ++i) {
        const float q = comp->GetQVal(i);
        ASSERT_TRUE(std::isfinite(q)) << backend;
        EXPECT_GE(q, -1.0f) << backend;
        EXPECT_LE(q, 1.0f) << backend;
        EXPECT_EQ(comp->GetDVal(i), 0.0f) << backend;
        EXPECT_EQ(comp->GetMVal(i), 0.0f) << backend;
        for (int m = 0; m < kNumOutputPolicy; ++m) {
          ASSERT_TRUE(std::isfinite(comp->GetPVal(i, m))) << backend;
        }
      }
    }
  };

  // Case 1: Tiny SE ResNet (C=16, SE=16) + conv policy + classical value + no
  // MLH.
  {
    WeightsFile net = MakeValidFormatNet();
    auto* nf = net.mutable_format()->mutable_network_format();
    nf->set_output(pblczero::NetworkFormat::OUTPUT_CLASSICAL);
    nf->set_value(pblczero::NetworkFormat::VALUE_CLASSICAL);
    nf->set_moves_left(pblczero::NetworkFormat::MOVES_LEFT_NONE);
    auto* w = net.mutable_weights();
    SetConvBlockPattern(w->mutable_input(), 16, 112, 9, 0x8101ULL);
    for (int b = 0; b < 2; ++b) {
      auto* res = w->add_residual();
      SetConvBlockPattern(res->mutable_conv1(), 16, 16, 9, 0x8110ULL + b * 20);
      SetConvBlockPattern(res->mutable_conv2(), 16, 16, 9, 0x8115ULL + b * 20);
      SetSeUnitPattern(res->mutable_se(), 16, 16, 0x811aULL + b * 20);
    }
    SetConvBlockPattern(w->mutable_policy1(), 16, 16, 9, 0x8201ULL);
    SetConvBlockPattern(w->mutable_policy(), 80, 16, 9, 0x8202ULL);
    SetConvBlockPattern(w->mutable_value(), 32, 16, 1, 0x8301ULL);
    SetLayerPattern(w->mutable_ip1_val_w(), 128 * 32 * 64, 0x8302ULL, 0.02f);
    SetLayerPattern(w->mutable_ip1_val_b(), 128, 0x8303ULL, 0.02f);
    SetLayerPattern(w->mutable_ip2_val_w(), 128, 0x8304ULL, 0.02f);
    SetLayerPattern(w->mutable_ip2_val_b(), 1, 0x8305ULL, 0.02f);
    check_net(net);
  }

  // Case 2: Non-SE classical ResNet (C=32) + dense FC policy + classical value.
  {
    WeightsFile net = MakeValidFormatNet();
    auto* nf = net.mutable_format()->mutable_network_format();
    nf->set_output(pblczero::NetworkFormat::OUTPUT_CLASSICAL);
    nf->set_network(pblczero::NetworkFormat::NETWORK_CLASSICAL_WITH_HEADFORMAT);
    nf->set_policy(pblczero::NetworkFormat::POLICY_CLASSICAL);
    nf->set_value(pblczero::NetworkFormat::VALUE_CLASSICAL);
    nf->set_moves_left(pblczero::NetworkFormat::MOVES_LEFT_NONE);
    auto* w = net.mutable_weights();
    SetConvBlockPattern(w->mutable_input(), 32, 112, 9, 0x8401ULL);
    for (int b = 0; b < 2; ++b) {
      auto* res = w->add_residual();
      SetConvBlockPattern(res->mutable_conv1(), 32, 32, 9, 0x8410ULL + b * 20);
      SetConvBlockPattern(res->mutable_conv2(), 32, 32, 9, 0x8415ULL + b * 20);
    }
    SetConvBlockPattern(w->mutable_policy(), 32, 32, 1, 0x8501ULL);
    SetLayerPattern(w->mutable_ip_pol_w(),
                    static_cast<size_t>(kNumOutputPolicy) * 32 * 64, 0x8502ULL,
                    0.01f);
    SetLayerPattern(w->mutable_ip_pol_b(), kNumOutputPolicy, 0x8503ULL, 0.02f);
    SetConvBlockPattern(w->mutable_value(), 32, 32, 1, 0x8601ULL);
    SetLayerPattern(w->mutable_ip1_val_w(), 128 * 32 * 64, 0x8602ULL, 0.02f);
    SetLayerPattern(w->mutable_ip1_val_b(), 128, 0x8603ULL, 0.02f);
    SetLayerPattern(w->mutable_ip2_val_w(), 128, 0x8604ULL, 0.02f);
    SetLayerPattern(w->mutable_ip2_val_b(), 1, 0x8605ULL, 0.02f);
    check_net(net);
  }
}

TEST(VulkanNetworkTest, SubBatchParity) {
  WeightsFile net = MakeValidFormatNet();
  auto* w = net.mutable_weights();
  SetConvBlockPattern(w->mutable_input(), 16, 112, 9, 0x9101ULL);
  for (int b = 0; b < 2; ++b) {
    auto* res = w->add_residual();
    SetConvBlockPattern(res->mutable_conv1(), 16, 16, 9, 0x9110ULL + b * 20);
    SetConvBlockPattern(res->mutable_conv2(), 16, 16, 9, 0x9115ULL + b * 20);
    SetSeUnitPattern(res->mutable_se(), 16, 16, 0x911aULL + b * 20);
  }
  SetConvBlockPattern(w->mutable_policy1(), 16, 16, 9, 0x9201ULL);
  SetConvBlockPattern(w->mutable_policy(), 80, 16, 9, 0x9202ULL);
  SetConvBlockPattern(w->mutable_value(), 32, 16, 1, 0x9301ULL);
  SetLayerPattern(w->mutable_ip1_val_w(), 128 * 32 * 64, 0x9302ULL, 0.02f);
  SetLayerPattern(w->mutable_ip1_val_b(), 128, 0x9303ULL, 0.02f);
  SetLayerPattern(w->mutable_ip2_val_w(), 3 * 128, 0x9304ULL, 0.02f);
  SetLayerPattern(w->mutable_ip2_val_b(), 3, 0x9305ULL, 0.02f);
  SetConvBlockPattern(w->mutable_moves_left(), 8, 16, 1, 0x9401ULL);
  SetLayerPattern(w->mutable_ip1_mov_w(), 128 * 8 * 64, 0x9402ULL, 0.02f);
  SetLayerPattern(w->mutable_ip1_mov_b(), 128, 0x9403ULL, 0.02f);
  SetLayerPattern(w->mutable_ip2_mov_w(), 128, 0x9404ULL, 0.02f);
  SetLayerPattern(w->mutable_ip2_mov_b(), 1, 0x9405ULL, 0.02f);

  std::vector<InputPlanes> batch_inputs;
  for (int sample = 0; sample < 8; ++sample) {
    InputPlanes planes(kInputPlanes);
    uint64_t state = 0x9501ULL + sample * 257ULL;
    for (auto& plane : planes) {
      state = state * 6364136223846793005ULL + 1442695040888963407ULL;
      plane.mask = (state >> 5) & 0x0000000000000fffULL;
      plane.value = 0.25f + 0.1f * static_cast<float>(sample);
    }
    batch_inputs.push_back(std::move(planes));
  }

  for (const char* backend : {"vulkan-fp16", "vulkan-fp32"}) {
    OptionsDict ref_opts;
    ref_opts.Set<int>("max_batch", 8);
    ref_opts.Set<int>("sub_batch", 8);
    auto ref_net = NetworkFactory::Get()->Create(
        backend, std::optional<WeightsFile>(net), ref_opts);

    OptionsDict split_opts;
    split_opts.Set<int>("max_batch", 8);
    split_opts.Set<int>("sub_batch", 3);
    auto split_net = NetworkFactory::Get()->Create(
        backend, std::optional<WeightsFile>(net), split_opts);

    auto ref_comp = ref_net->NewComputation();
    auto split_comp = split_net->NewComputation();
    for (int i = 0; i < 8; ++i) {
      ref_comp->AddInput(InputPlanes(batch_inputs[i]));
      split_comp->AddInput(InputPlanes(batch_inputs[i]));
    }
    ref_comp->ComputeBlocking();
    split_comp->ComputeBlocking();

    const float tol = std::string(backend) == "vulkan-fp32" ? 1e-5f : 5e-3f;
    for (int i = 0; i < 8; ++i) {
      EXPECT_NEAR(split_comp->GetQVal(i), ref_comp->GetQVal(i), tol)
          << backend << " sample=" << i;
      EXPECT_NEAR(split_comp->GetDVal(i), ref_comp->GetDVal(i), tol)
          << backend << " sample=" << i;
      EXPECT_NEAR(split_comp->GetMVal(i), ref_comp->GetMVal(i), tol)
          << backend << " sample=" << i;
      for (int m = 0; m < kNumOutputPolicy; ++m) {
        ASSERT_NEAR(split_comp->GetPVal(i, m), ref_comp->GetPVal(i, m), tol)
            << backend << " sample=" << i << " move=" << m;
      }
    }
  }
}

TEST(VulkanNetworkTest, SubBatchMinBatchPaddingParity) {
  // Exercises min_batch > 1 with non-divisible batch % sub_batch != 0
  // (max_batch=10, min_batch=4, sub_batch=4 -> chunks 4, 4, tail 2 padded to 4)
  // and WDL staged outputs.
  WeightsFile net = MakeValidFormatNet();
  auto* w = net.mutable_weights();
  SetConvBlockPattern(w->mutable_input(), 16, 112, 9, 0x9601ULL);
  for (int b = 0; b < 2; ++b) {
    auto* res = w->add_residual();
    SetConvBlockPattern(res->mutable_conv1(), 16, 16, 9, 0x9610ULL + b * 20);
    SetConvBlockPattern(res->mutable_conv2(), 16, 16, 9, 0x9615ULL + b * 20);
    SetSeUnitPattern(res->mutable_se(), 16, 16, 0x961aULL + b * 20);
  }
  SetConvBlockPattern(w->mutable_policy1(), 16, 16, 9, 0x9701ULL);
  SetConvBlockPattern(w->mutable_policy(), 80, 16, 9, 0x9702ULL);
  SetConvBlockPattern(w->mutable_value(), 32, 16, 1, 0x9801ULL);
  SetLayerPattern(w->mutable_ip1_val_w(), 128 * 32 * 64, 0x9802ULL, 0.02f);
  SetLayerPattern(w->mutable_ip1_val_b(), 128, 0x9803ULL, 0.02f);
  SetLayerPattern(w->mutable_ip2_val_w(), 3 * 128, 0x9804ULL, 0.02f);
  SetLayerPattern(w->mutable_ip2_val_b(), 3, 0x9805ULL, 0.02f);
  SetConvBlockPattern(w->mutable_moves_left(), 8, 16, 1, 0x9901ULL);
  SetLayerPattern(w->mutable_ip1_mov_w(), 128 * 8 * 64, 0x9902ULL, 0.02f);
  SetLayerPattern(w->mutable_ip1_mov_b(), 128, 0x9903ULL, 0.02f);
  SetLayerPattern(w->mutable_ip2_mov_w(), 128, 0x9904ULL, 0.02f);
  SetLayerPattern(w->mutable_ip2_mov_b(), 1, 0x9905ULL, 0.02f);

  std::vector<InputPlanes> batch_inputs;
  for (int sample = 0; sample < 10; ++sample) {
    InputPlanes planes(kInputPlanes);
    uint64_t state = 0x9a01ULL + sample * 271ULL;
    for (auto& plane : planes) {
      state = state * 6364136223846793005ULL + 1442695040888963407ULL;
      plane.mask = (state >> 5) & 0x0000000000000fffULL;
      plane.value = 0.2f + 0.08f * static_cast<float>(sample);
    }
    batch_inputs.push_back(std::move(planes));
  }

  for (const char* backend : {"vulkan-fp16", "vulkan-fp32"}) {
    OptionsDict ref_opts;
    ref_opts.Set<int>("max_batch", 10);
    ref_opts.Set<int>("min_batch", 1);
    ref_opts.Set<int>("sub_batch", 10);
    auto ref_net = NetworkFactory::Get()->Create(
        backend, std::optional<WeightsFile>(net), ref_opts);

    OptionsDict split_opts;
    split_opts.Set<int>("max_batch", 10);
    split_opts.Set<int>("min_batch", 4);
    split_opts.Set<int>("sub_batch", 4);
    auto split_net = NetworkFactory::Get()->Create(
        backend, std::optional<WeightsFile>(net), split_opts);

    auto ref_comp = ref_net->NewComputation();
    auto split_comp = split_net->NewComputation();
    for (int i = 0; i < 10; ++i) {
      ref_comp->AddInput(InputPlanes(batch_inputs[i]));
      split_comp->AddInput(InputPlanes(batch_inputs[i]));
    }
    ref_comp->ComputeBlocking();
    split_comp->ComputeBlocking();
    ASSERT_EQ(split_comp->GetBatchSize(), 10) << backend;

    const float tol = std::string(backend) == "vulkan-fp32" ? 1e-5f : 5e-3f;
    for (int i = 0; i < 10; ++i) {
      EXPECT_NEAR(split_comp->GetQVal(i), ref_comp->GetQVal(i), tol)
          << backend << " sample=" << i;
      EXPECT_NEAR(split_comp->GetDVal(i), ref_comp->GetDVal(i), tol)
          << backend << " sample=" << i;
      EXPECT_NEAR(split_comp->GetMVal(i), ref_comp->GetMVal(i), tol)
          << backend << " sample=" << i;
      for (int m = 0; m < kNumOutputPolicy; ++m) {
        ASSERT_NEAR(split_comp->GetPVal(i, m), ref_comp->GetPVal(i, m), tol)
            << backend << " sample=" << i << " move=" << m;
      }
    }
  }
}

TEST(VulkanNetworkTest, WinogradOptionOverrideParity) {
  WeightsFile net = MakeValidFormatNet();
  *net.mutable_weights() = MakeGenericT74Weights(32, 16);

  // Invalid winograd option values/types must be rejected cleanly.
  {
    OptionsDict bad_str;
    bad_str.Set<std::string>("winograd", "yes");
    EXPECT_THROW(NetworkFactory::Get()->Create(
                     "vulkan-fp16", std::optional<WeightsFile>(net), bad_str),
                 Exception);
  }
  {
    OptionsDict bad_int;
    bad_int.Set<int>("winograd", 1);
    EXPECT_THROW(NetworkFactory::Get()->Create(
                     "vulkan-fp16", std::optional<WeightsFile>(net), bad_int),
                 Exception);
  }
  {
    OptionsDict bad_float;
    bad_float.Set<float>("winograd", 0.5f);
    EXPECT_THROW(NetworkFactory::Get()->Create(
                     "vulkan-fp16", std::optional<WeightsFile>(net), bad_float),
                 Exception);
  }

  std::vector<InputPlanes> batch_inputs(2);
  for (int sample = 0; sample < 2; ++sample) {
    batch_inputs[sample].resize(kInputPlanes);
    uint64_t state = 0x4201ULL + sample * 103ULL;
    for (auto& plane : batch_inputs[sample]) {
      state = state * 6364136223846793005ULL + 1442695040888963407ULL;
      plane.mask = (state >> 7) & 0x00000000000000ffULL;
      plane.value = (sample == 0) ? 1.0f : 0.25f;
    }
  }

  // Verify winograd=true, winograd=false, and winograd=auto (both bool and
  // string forms) are consumed and produce matching outputs on FP16 and FP32.
  for (const char* backend : {"vulkan-fp16", "vulkan-fp32"}) {
    OptionsDict on_opts;
    on_opts.Set<int>("max_batch", 4);
    on_opts.Set<int>("min_batch", 1);
    on_opts.Set<int>("opt_batch", 2);
    on_opts.Set<bool>("winograd", true);
    auto on_net = NetworkFactory::Get()->Create(
        backend, std::optional<WeightsFile>(net), on_opts);
    EXPECT_NO_THROW(on_opts.CheckAllOptionsRead("vulkan"));

    OptionsDict off_opts;
    off_opts.Set<int>("max_batch", 4);
    off_opts.Set<int>("min_batch", 1);
    off_opts.Set<int>("opt_batch", 2);
    off_opts.Set<bool>("winograd", false);
    auto off_net = NetworkFactory::Get()->Create(
        backend, std::optional<WeightsFile>(net), off_opts);
    EXPECT_NO_THROW(off_opts.CheckAllOptionsRead("vulkan"));

    OptionsDict auto_opts;
    auto_opts.Set<int>("max_batch", 4);
    auto_opts.Set<int>("min_batch", 1);
    auto_opts.Set<int>("opt_batch", 2);
    auto_opts.Set<std::string>("winograd", "auto");
    auto auto_net = NetworkFactory::Get()->Create(
        backend, std::optional<WeightsFile>(net), auto_opts);
    EXPECT_NO_THROW(auto_opts.CheckAllOptionsRead("vulkan"));

    auto on_comp = on_net->NewComputation();
    auto off_comp = off_net->NewComputation();
    auto auto_comp = auto_net->NewComputation();
    for (int i = 0; i < 2; ++i) {
      on_comp->AddInput(InputPlanes(batch_inputs[i]));
      off_comp->AddInput(InputPlanes(batch_inputs[i]));
      auto_comp->AddInput(InputPlanes(batch_inputs[i]));
    }
    on_comp->ComputeBlocking();
    off_comp->ComputeBlocking();
    auto_comp->ComputeBlocking();

    const float tol = std::string(backend) == "vulkan-fp32" ? 1e-4f : 2e-2f;
    for (int i = 0; i < 2; ++i) {
      EXPECT_NEAR(off_comp->GetQVal(i), on_comp->GetQVal(i), tol)
          << backend << " sample=" << i;
      EXPECT_NEAR(off_comp->GetDVal(i), on_comp->GetDVal(i), tol)
          << backend << " sample=" << i;
      EXPECT_NEAR(off_comp->GetMVal(i), on_comp->GetMVal(i), tol)
          << backend << " sample=" << i;
      EXPECT_NEAR(auto_comp->GetQVal(i), on_comp->GetQVal(i), 1e-5f)
          << backend << " sample=" << i;
      for (int m = 0; m < kNumOutputPolicy; ++m) {
        ASSERT_NEAR(off_comp->GetPVal(i, m), on_comp->GetPVal(i, m), tol)
            << backend << " sample=" << i << " move=" << m;
      }
    }
  }
}

}  // namespace
}  // namespace vulkan_backend
}  // namespace lczero

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
