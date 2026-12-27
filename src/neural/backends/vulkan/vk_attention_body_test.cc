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
#include <fstream>
#include <functional>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "inputs_outputs.h"
#include "layers.h"
#include "network_vulkan.h"
#include "neural/factory.h"
#include "neural/loader.h"
#include "neural/network_legacy.h"
#include "neural/tables/attention_policy_map.h"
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

float Fp16Round(float x) { return FP16toFP32(FP32toFP16(x)); }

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
    case 5: {
      if (x < -88.0f) return 0.0f;
      if (x > 88.0f) return x;
      return x / (1.0f + std::exp(-x));
    }
    case 6:
      return 1.0f / (1.0f + std::exp(-x));
    case 7:
      return std::tanh(x);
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
}

void DumpBytesIfRequested(const std::string& name, const void* data,
                          size_t bytes) {
  const char* dir = std::getenv("VK_ATTENTION_BODY_DUMP_DIR");
  if (dir == nullptr || *dir == '\0') return;
  if (name.empty() || name.find('/') != std::string::npos ||
      name.find('\\') != std::string::npos ||
      name.find("..") != std::string::npos) {
    ADD_FAILURE() << "invalid VK_ATTENTION_BODY_DUMP_DIR tensor name: " << name;
    return;
  }
  const std::string path = std::string(dir) + "/" + name + ".bin";
  std::ofstream file(path, std::ios::binary);
  if (!file) {
    ADD_FAILURE() << "cannot open VK_ATTENTION_BODY_DUMP_DIR file: " << path;
    return;
  }
  file.write(static_cast<const char*>(data),
             static_cast<std::streamsize>(bytes));
  if (!file) {
    ADD_FAILURE() << "failed writing VK_ATTENTION_BODY_DUMP_DIR file: " << path;
  }
}

template <typename T>
void DumpVectorIfRequested(const std::string& name,
                           const std::vector<T>& values) {
  DumpBytesIfRequested(name, values.data(), values.size() * sizeof(T));
}

class GpuRunner {
 public:
  explicit GpuRunner(uint64_t capacity, uint32_t requested_subgroup_size = 0)
      : context_(VulkanContext::Get(0)),
        arena_(
            context_, capacity,
            static_cast<VkBufferUsageFlags>(VK_BUFFER_USAGE_STORAGE_BUFFER_BIT),
            Arena::Kind::kHostIo),
        pool_(context_.DeviceInfo(), 256,
              {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2048}}, 0),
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
    RunRecorded([&](CommandRecorder& recorder) {
      recorder.DispatchRaw(kernel, grid_x, grid_y, grid_z, push, push_size,
                           bindings);
    });
  }

  void RunRecorded(const std::function<void(CommandRecorder&)>& record) {
    fence_.Reset();
    pool_.Reset();
    cmd_pool_.Reset();
    cmd_.Begin(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT);
    CommandRecorder recorder(context_, cmd_.Get(), pool_.Get(), required_sg_);
    record(recorder);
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

// ---- Kernel metadata ----

TEST(AttentionBodyKernelInfoTest, MatchesShaderMetadata) {
  const ShaderInfo& pre = GetShaderInfo(KernelId::kInputPreprocessAttn);
  EXPECT_STREQ(pre.name, "input_preprocess_attn");
  EXPECT_EQ(pre.local_size_x, 64u);
  EXPECT_EQ(pre.shared_bytes, 0u);
  EXPECT_EQ(pre.binding_count, 3u);
  EXPECT_FALSE(pre.uses_subgroups);
  const ShaderInfo& gate = GetShaderInfo(KernelId::kInputGating);
  EXPECT_STREQ(gate.name, "input_gating");
  EXPECT_EQ(gate.local_size_x, 256u);
  EXPECT_EQ(gate.shared_bytes, 0u);
  EXPECT_EQ(gate.binding_count, 4u);
  EXPECT_FALSE(gate.uses_subgroups);
  const ShaderInfo& ln = GetShaderInfo(KernelId::kLayernorm);
  EXPECT_STREQ(ln.name, "layernorm");
  EXPECT_EQ(ln.local_size_x, 128u);
  EXPECT_EQ(ln.shared_bytes, 0u);
  EXPECT_EQ(ln.binding_count, 6u);
  EXPECT_TRUE(ln.uses_subgroups);
  const ShaderInfo& qk = GetShaderInfo(KernelId::kAttnQkSoftmax);
  EXPECT_STREQ(qk.name, "attn_qk_softmax");
  EXPECT_EQ(qk.local_size_x, 128u);
  EXPECT_EQ(qk.shared_bytes, 8192u);
  EXPECT_EQ(qk.binding_count, 3u);
  EXPECT_TRUE(qk.uses_subgroups);
  const ShaderInfo& av = GetShaderInfo(KernelId::kAttnAv);
  EXPECT_STREQ(av.name, "attn_av");
  EXPECT_EQ(av.local_size_x, 64u);
  EXPECT_EQ(av.shared_bytes, 4096u);
  EXPECT_EQ(av.binding_count, 3u);
  EXPECT_FALSE(av.uses_subgroups);
  const ShaderInfo& sm = GetShaderInfo(KernelId::kSoftmax64);
  EXPECT_STREQ(sm.name, "softmax64");
  EXPECT_EQ(sm.local_size_x, 128u);
  EXPECT_EQ(sm.shared_bytes, 0u);
  EXPECT_EQ(sm.binding_count, 2u);
  EXPECT_TRUE(sm.uses_subgroups);
  EXPECT_EQ(sizeof(InputPreprocessAttnPush), 8u);
  EXPECT_EQ(sizeof(InputGatingPush), 8u);
  EXPECT_EQ(sizeof(LayernormPush), 28u);
  EXPECT_EQ(sizeof(AttnQkSoftmaxPush), 24u);
  EXPECT_EQ(sizeof(AttnAvPush), 16u);
  EXPECT_EQ(sizeof(Softmax64Push), 4u);
}

// ---- GPU unit tests ----

TEST(AttentionBodyInputPreprocessTest, MatchesCpuAtBatches) {
  for (int batch : {1, 3, 7, 16, 256}) {
    uint64_t rng = 0x1a01ULL + batch;
    const size_t plane_count = static_cast<size_t>(batch) * 112 * 64;
    std::vector<float> planes(plane_count);
    for (float& v : planes) v = RandFloat(&rng, -1.0f, 1.0f);
    std::vector<float> pe(64 * 64);
    for (float& v : pe) v = RandFloat(&rng, -1.0f, 1.0f);
    const uint64_t plane_bytes = plane_count * sizeof(float);
    const uint64_t pe_bytes = pe.size() * sizeof(float);
    const uint64_t out_bytes =
        static_cast<uint64_t>(batch) * 64 * 176 * sizeof(uint16_t);
    GpuRunner runner(PlanCapacity({plane_bytes, pe_bytes, out_bytes}));
    Arena& arena = runner.Data();
    Tensor t_planes = runner.Allocate(plane_bytes);
    Tensor t_pe = runner.Allocate(pe_bytes);
    Tensor t_out = runner.Allocate(out_bytes);
    WriteVector(arena, t_planes, planes);
    WriteVector(arena, t_pe, pe);
    InputPreprocessAttnPush push{static_cast<uint32_t>(batch), 176u};
    const std::array<BufferSlice, 3> bindings = {
        arena.Slice(t_planes), arena.Slice(t_pe), arena.Slice(t_out)};
    runner.Run(KernelId::kInputPreprocessAttn, 64, static_cast<uint32_t>(batch),
               1, &push, sizeof(push), bindings);
    const std::vector<uint16_t> out_h = ReadHalves(arena, t_out);
    const std::vector<float> out = DecodeHalves(out_h);
    std::vector<float> expected(static_cast<size_t>(batch) * 64 * 176);
    for (int n = 0; n < batch; ++n) {
      for (uint32_t hw = 0; hw < 64; ++hw) {
        for (uint32_t c = 0; c < 176; ++c) {
          const float x =
              c < 112 ? planes[(static_cast<size_t>(n) * 112 + c) * 64 + hw]
                      : pe[hw * 64 + (c - 112)];
          expected[(static_cast<size_t>(n) * 64 + hw) * 176 + c] = Fp16Round(x);
        }
      }
    }
    DumpVectorIfRequested<float>("preprocess_in_planes_" +
                                     std::to_string(batch) + "_sg" +
                                     std::to_string(runner.SubgroupSize()),
                                 planes);
    DumpVectorIfRequested<float>("preprocess_out_" + std::to_string(batch) +
                                     "_sg" +
                                     std::to_string(runner.SubgroupSize()),
                                 out);
    ExpectCloseVectors(
        out, expected, 1e-3f, 1e-3f,
        ("input_preprocess_attn batch=" + std::to_string(batch)).c_str());
  }
}

void RunInputGatingBatch(int batch, bool in_place) {
  const uint32_t c = 256;
  uint64_t rng = 0x1a02ULL + batch + (in_place ? 17 : 0);
  const size_t x_count = static_cast<size_t>(batch) * 64 * c;
  std::vector<uint16_t> x_h(x_count);
  std::vector<uint16_t> mult_h(64 * c);
  std::vector<uint16_t> add_h(64 * c);
  for (uint16_t& h : x_h) h = RandHalfBits(&rng, -1.0f, 1.0f);
  for (uint16_t& h : mult_h) h = RandHalfBits(&rng, -1.0f, 1.0f);
  for (uint16_t& h : add_h) h = RandHalfBits(&rng, -0.5f, 0.5f);
  const uint64_t x_bytes = x_count * sizeof(uint16_t);
  const uint64_t gate_bytes = 64 * c * sizeof(uint16_t);
  GpuRunner runner(PlanCapacity({x_bytes, gate_bytes, gate_bytes, x_bytes}));
  Arena& arena = runner.Data();
  Tensor t_x = runner.Allocate(x_bytes);
  Tensor t_mult = runner.Allocate(gate_bytes);
  Tensor t_add = runner.Allocate(gate_bytes);
  Tensor t_y = in_place ? t_x : runner.Allocate(x_bytes);
  WriteVector(arena, t_x, PackHalves(x_h));
  WriteVector(arena, t_mult, PackHalves(mult_h));
  WriteVector(arena, t_add, PackHalves(add_h));
  InputGatingPush push{static_cast<uint32_t>(batch), c};
  const std::array<BufferSlice, 4> bindings = {
      arena.Slice(t_x), arena.Slice(t_mult), arena.Slice(t_add),
      arena.Slice(t_y)};
  const uint64_t values = static_cast<uint64_t>(batch) * 64 * c;
  const uint32_t grid = static_cast<uint32_t>(DivUp(values, 8ull * 256ull));
  runner.Run(KernelId::kInputGating, grid, 1, 1, &push, sizeof(push), bindings);
  const std::vector<float> out = DecodeHalves(ReadHalves(arena, t_y));
  const std::vector<float> x = DecodeHalves(x_h);
  const std::vector<float> mult = DecodeHalves(mult_h);
  const std::vector<float> add = DecodeHalves(add_h);
  std::vector<float> expected(x_count);
  for (int n = 0; n < batch; ++n) {
    for (uint32_t hw = 0; hw < 64; ++hw) {
      for (uint32_t ch = 0; ch < c; ++ch) {
        const size_t idx = (static_cast<size_t>(n) * 64 + hw) * c + ch;
        const size_t gidx = static_cast<size_t>(hw) * c + ch;
        expected[idx] = Fp16Round(x[idx] * mult[gidx] + add[gidx]);
      }
    }
  }
  ExpectCloseVectors(out, expected, 2e-3f, 1e-3f,
                     ("input_gating batch=" + std::to_string(batch) +
                      (in_place ? " inplace" : ""))
                         .c_str());
}

TEST(AttentionBodyInputGatingTest, MatchesCpuAtBatches) {
  for (int batch : {1, 3, 7, 16, 256}) RunInputGatingBatch(batch, false);
  for (int batch : {1, 3, 16}) RunInputGatingBatch(batch, true);
}

struct LayernormParams {
  uint32_t rows;
  uint32_t c;
  uint32_t act;
  bool has_skip;
  bool has_bias;
  float eps;
  float alpha;
};

std::vector<float> RunLayernormCpu(const std::vector<float>& x,
                                   const std::vector<float>& skip,
                                   const std::vector<float>& bias,
                                   const std::vector<float>& gamma,
                                   const std::vector<float>& beta,
                                   const LayernormParams& p) {
  const size_t rows = p.rows;
  const size_t c = p.c;
  std::vector<float> out(rows * c);
  for (size_t r = 0; r < rows; ++r) {
    std::vector<float> v(c);
    float sum = 0.0f;
    for (size_t i = 0; i < c; ++i) {
      float val = x[r * c + i];
      if (p.has_bias) val += bias[i];
      val = ActivateCpu(val, p.act) * p.alpha;
      if (p.has_skip) val += skip[r * c + i];
      v[i] = val;
      sum += val;
    }
    const float mean = sum / static_cast<float>(c);
    float vs = 0.0f;
    for (size_t i = 0; i < c; ++i) {
      const float d = v[i] - mean;
      vs += d * d;
    }
    const float raw_var = vs / static_cast<float>(c);
    const bool stats_ok = (mean >= -1.0e30f) && (mean <= 1.0e30f) &&
                          (raw_var >= 0.0f) && (raw_var <= 1.0e30f);
    const float den = stats_ok ? 1.0f / std::sqrt(raw_var + p.eps) : 0.0f;
    for (size_t i = 0; i < c; ++i) {
      const float val =
          stats_ok ? beta[i] + gamma[i] * ((v[i] - mean) * den) : beta[i];
      out[r * c + i] = Fp16Round(val);
    }
  }
  return out;
}

void RunLayernormTest(const LayernormParams& p, uint64_t rng_base,
                      uint32_t requested_sg = 0) {
  uint64_t rng = rng_base;
  const size_t rows = p.rows;
  const size_t c = p.c;
  const size_t count = rows * c;
  std::vector<uint16_t> x_h(count);
  std::vector<uint16_t> skip_h(p.has_skip ? count : 0);
  for (uint16_t& h : x_h) h = RandHalfBits(&rng, -1.0f, 1.0f);
  for (uint16_t& h : skip_h) h = RandHalfBits(&rng, -0.5f, 0.5f);
  std::vector<float> bias(c, 0.0f);
  std::vector<float> gamma(c);
  std::vector<float> beta(c);
  if (p.has_bias) {
    for (float& v : bias) v = RandFloat(&rng, -0.2f, 0.2f);
  }
  for (float& v : gamma) v = RandFloat(&rng, 0.5f, 1.5f);
  for (float& v : beta) v = RandFloat(&rng, -0.2f, 0.2f);
  const uint64_t x_bytes = count * sizeof(uint16_t);
  const uint64_t skip_bytes = p.has_skip ? count * sizeof(uint16_t) : 0;
  const uint64_t f_bytes = c * sizeof(float);
  uint64_t capacity = 0;
  capacity = RoundUp64(capacity) + RoundUp64(x_bytes);
  capacity += RoundUp64(skip_bytes);
  capacity += RoundUp64(f_bytes) * 4;
  capacity += RoundUp64(x_bytes);
  capacity = std::max<uint64_t>(capacity, 64);
  GpuRunner runner(capacity, requested_sg);
  Arena& arena = runner.Data();
  Tensor t_x = runner.Allocate(x_bytes);
  Tensor t_skip = p.has_skip ? runner.Allocate(skip_bytes) : t_x;
  Tensor t_bias = runner.Allocate(f_bytes);
  Tensor t_gamma = runner.Allocate(f_bytes);
  Tensor t_beta = runner.Allocate(f_bytes);
  Tensor t_y = runner.Allocate(x_bytes);
  WriteVector(arena, t_x, PackHalves(x_h));
  if (p.has_skip) WriteVector(arena, t_skip, PackHalves(skip_h));
  WriteVector(arena, t_bias, bias);
  WriteVector(arena, t_gamma, gamma);
  WriteVector(arena, t_beta, beta);
  LayerArenas arenas{arena, arena, arena};
  ActivationFunction act = ACTIVATION_NONE;
  if (p.act == 0u) {
    act = ACTIVATION_NONE;
  } else if (p.act == 5u) {
    act = ACTIVATION_SWISH;
  } else {
    ADD_FAILURE() << "unsupported test activation " << p.act;
    return;
  }
  LayernormLayer<fp16> layer(t_bias, t_gamma, t_beta, static_cast<int>(c), act,
                       p.has_skip, p.has_bias, p.eps, p.alpha);
  runner.RunRecorded([&](CommandRecorder& rec) {
    layer.Eval(rec, arenas, static_cast<int>(rows), t_x, t_skip, t_y,
               runner.SubgroupSize());
  });
  const std::vector<float> out = DecodeHalves(ReadHalves(arena, t_y));
  const std::vector<float> x = DecodeHalves(x_h);
  const std::vector<float> skip = DecodeHalves(skip_h);
  const std::vector<float> expected =
      RunLayernormCpu(x, skip, bias, gamma, beta, p);
  DumpVectorIfRequested<float>("layernorm_out_rows" + std::to_string(rows) +
                                   "_c" + std::to_string(c) + "_act" +
                                   std::to_string(p.act) + "_sg" +
                                   std::to_string(runner.SubgroupSize()),
                               out);
  ExpectCloseVectors(out, expected, 3e-3f, 2e-3f,
                     ("layernorm rows=" + std::to_string(rows) + " c=" +
                      std::to_string(c) + " act=" + std::to_string(p.act) +
                      " sg=" + std::to_string(runner.SubgroupSize()))
                         .c_str());
}

TEST(AttentionBodyLayernormTest, MatchesCpuAtBatches) {
  for (int batch : {1, 3, 7, 16, 256}) {
    const uint32_t rows = static_cast<uint32_t>(batch * 64);
    LayernormParams encoder{rows,
                            256,
                            0,
                            true,
                            true,
                            1e-6f,
                            static_cast<float>(std::pow(20.0, -0.25))};
    RunLayernormTest(encoder, 0x1a03ULL + batch * 3);
    LayernormParams smol256{
        static_cast<uint32_t>(batch), 256, 5, false, true, 1e-3f, 1.0f};
    RunLayernormTest(smol256, 0x1a04ULL + batch * 5);
    LayernormParams smol2048{
        static_cast<uint32_t>(batch), 2048, 5, false, true, 1e-3f, 1.0f};
    RunLayernormTest(smol2048, 0x1a05ULL + batch * 7);
  }
  uint32_t tested = 0;
  for (uint32_t sg : {8u, 16u, 32u}) {
    VulkanContext& context = VulkanContext::Get(0);
    try {
      context.ResolveSubgroupSize(sg);
    } catch (const Exception&) {
      continue;
    }
    LayernormParams smol256{1, 256, 5, false, true, 1e-3f, 1.0f};
    RunLayernormTest(smol256, 0x1a06ULL + sg, sg);
    LayernormParams encoder{64,
                            256,
                            0,
                            true,
                            true,
                            1e-6f,
                            static_cast<float>(std::pow(20.0, -0.25))};
    RunLayernormTest(encoder, 0x1a16ULL + sg, sg);
    LayernormParams smol2048{1, 2048, 5, false, true, 1e-3f, 1.0f};
    RunLayernormTest(smol2048, 0x1a26ULL + sg, sg);
    tested++;
  }
  EXPECT_GT(tested, 0u);
}

TEST(AttentionBodyLayernormTest, VarianceInfGuardKeepsOutputFinite) {
  const uint32_t rows = 1;
  const uint32_t c = 256;
  std::vector<uint16_t> x_h(c, 0);
  std::vector<float> bias(c);
  for (uint32_t i = 0; i < c; ++i) {
    bias[i] = (i & 1u) ? -1.0e20f : 1.0e20f;
  }
  std::vector<float> gamma(c, 1.0f);
  std::vector<float> beta(c);
  uint64_t rng = 0x1a06ULL;
  for (uint32_t i = 0; i < c; ++i) {
    beta[i] = RandFloat(&rng, -0.5f, 0.5f);
  }
  const uint64_t x_bytes = c * sizeof(uint16_t);
  const uint64_t f_bytes = c * sizeof(float);
  GpuRunner runner(
      PlanCapacity({x_bytes, x_bytes, f_bytes, f_bytes, f_bytes, x_bytes}));
  Arena& arena = runner.Data();
  Tensor t_x = runner.Allocate(x_bytes);
  Tensor t_skip = runner.Allocate(x_bytes);
  Tensor t_bias = runner.Allocate(f_bytes);
  Tensor t_gamma = runner.Allocate(f_bytes);
  Tensor t_beta = runner.Allocate(f_bytes);
  Tensor t_y = runner.Allocate(x_bytes);
  WriteVector(arena, t_x, PackHalves(x_h));
  WriteVector(arena, t_skip, PackHalves(x_h));
  WriteVector(arena, t_bias, bias);
  WriteVector(arena, t_gamma, gamma);
  WriteVector(arena, t_beta, beta);
  LayerArenas arenas{arena, arena, arena};
  LayernormLayer<fp16> layer(t_bias, t_gamma, t_beta, c, ACTIVATION_NONE, false, true,
                       1e-6f, 1.0f);
  runner.RunRecorded([&](CommandRecorder& rec) {
    layer.Eval(rec, arenas, rows, t_x, t_skip, t_y, runner.SubgroupSize());
  });
  const std::vector<float> out = DecodeHalves(ReadHalves(arena, t_y));
  ASSERT_EQ(out.size(), static_cast<size_t>(c));
  for (uint32_t i = 0; i < c; ++i) {
    ASSERT_TRUE(std::isfinite(out[i])) << "index " << i;
    EXPECT_NEAR(out[i], Fp16Round(beta[i]), 2e-3f) << "index " << i;
  }
}

float SafeLogitCpu(float x) {
  if (std::isnan(x)) return -131008.0f;
  return std::clamp(x, -131008.0f, 131008.0f);
}

void RunAttnQkSoftmaxBatch(int batch, bool with_bias, uint32_t requested_sg = 0,
                           uint32_t heads = 8, uint32_t depth = 32) {
  const uint32_t hd = heads * depth;
  uint64_t rng = 0x1a07ULL + batch * 11 + (with_bias ? 1 : 0);
  const size_t qkv_count = static_cast<size_t>(batch) * 64 * 3 * hd;
  const size_t prob_count = static_cast<size_t>(batch) * heads * 64 * 64;
  std::vector<uint16_t> qkv_h(qkv_count);
  for (uint16_t& h : qkv_h) h = RandHalfBits(&rng, -1.0f, 1.0f);
  std::vector<uint16_t> bias_h(with_bias ? prob_count : 0);
  for (uint16_t& h : bias_h) h = RandHalfBits(&rng, -0.75f, 0.75f);
  const uint64_t qkv_bytes = qkv_count * sizeof(uint16_t);
  const uint64_t bias_bytes = bias_h.size() * sizeof(uint16_t);
  const uint64_t prob_bytes = prob_count * sizeof(uint16_t);
  GpuRunner runner(PlanCapacity({qkv_bytes, bias_bytes, prob_bytes}),
                   requested_sg);
  Arena& arena = runner.Data();
  Tensor t_qkv = runner.Allocate(qkv_bytes);
  Tensor t_bias = with_bias ? runner.Allocate(bias_bytes) : t_qkv;
  Tensor t_p = runner.Allocate(prob_bytes);
  WriteVector(arena, t_qkv, PackHalves(qkv_h));
  if (with_bias) WriteVector(arena, t_bias, PackHalves(bias_h));
  LayerArenas arenas{arena, arena, arena};
  AttnQkSoftmaxLayer<fp16> layer(static_cast<int>(heads), static_cast<int>(depth),
                           static_cast<int>(hd), with_bias);
  runner.RunRecorded([&](CommandRecorder& rec) {
    layer.Eval(rec, arenas, batch, t_qkv, t_bias, t_p, runner.SubgroupSize());
  });
  const std::vector<float> out = DecodeHalves(ReadHalves(arena, t_p));
  const std::vector<float> qkv = DecodeHalves(qkv_h);
  const std::vector<float> bias = DecodeHalves(bias_h);
  const float scale = 1.0f / std::sqrt(static_cast<float>(depth));
  std::vector<float> expected(prob_count);
  for (int n = 0; n < batch; ++n) {
    for (uint32_t h = 0; h < heads; ++h) {
      const size_t bhn = static_cast<size_t>(n) * heads + h;
      for (uint32_t s = 0; s < 64; ++s) {
        std::array<float, 64> logits{};
        float mx = -1.0e38f;
        const float* qrow =
            &qkv[(static_cast<size_t>(n) * 64 + s) * 3 * hd + h * depth];
        for (uint32_t j = 0; j < 64; ++j) {
          const float* krow =
              &qkv[(static_cast<size_t>(n) * 64 + j) * 3 * hd + hd + h * depth];
          float a = DotCpu(qrow, krow, static_cast<int>(depth)) * scale;
          if (with_bias) {
            a += bias[(bhn * 64 + s) * 64 + j];
          }
          a = SafeLogitCpu(a);
          logits[j] = a;
          mx = std::max(mx, a);
        }
        float sum = 0.0f;
        for (uint32_t j = 0; j < 64; ++j) {
          logits[j] = std::exp(logits[j] - mx);
          sum += logits[j];
        }
        for (uint32_t j = 0; j < 64; ++j) {
          expected[(bhn * 64 + s) * 64 + j] = Fp16Round(logits[j] / sum);
        }
      }
    }
  }
  DumpVectorIfRequested<float>("attn_qk_p_" + std::to_string(batch) +
                                   (with_bias ? "_bias" : "_nobias") + "_sg" +
                                   std::to_string(runner.SubgroupSize()),
                               out);
  ExpectCloseVectors(out, expected, 4e-3f, 2e-3f,
                     ("attn_qk_softmax batch=" + std::to_string(batch) +
                      " bias=" + (with_bias ? "1" : "0") +
                      " sg=" + std::to_string(runner.SubgroupSize()))
                         .c_str());
}

TEST(AttentionBodyAttnQkSoftmaxTest, MatchesCpuAtBatches) {
  for (int batch : {1, 3, 7, 16, 256}) {
    RunAttnQkSoftmaxBatch(batch, true);
  }
  RunAttnQkSoftmaxBatch(1, false);
  RunAttnQkSoftmaxBatch(3, false);
}

TEST(AttentionBodyAttnQkSoftmaxTest, DepthAboveSixtyFourMatchesCpu) {
  RunAttnQkSoftmaxBatch(1, true, 0, 2, 256);
  RunAttnQkSoftmaxBatch(1, true, 0, 2, 72);
  RunAttnQkSoftmaxBatch(1, false, 0, 2, 72);
}

TEST(AttentionBodyAttnQkSoftmaxTest, ExplicitSubgroupSizes) {
  VulkanContext& context = VulkanContext::Get(0);
  int tested = 0;
  for (uint32_t sg : {8u, 16u, 32u}) {
    try {
      context.ResolveSubgroupSize(sg);
    } catch (const Exception&) {
      continue;
    }
    RunAttnQkSoftmaxBatch(1, true, sg);
    tested++;
  }
  EXPECT_GT(tested, 0);
}

TEST(AttentionBodyAttnQkSoftmaxTest, NanLogitBecomesMaskedEntry) {
  const uint32_t heads = 8;
  const uint32_t depth = 32;
  const uint32_t hd = heads * depth;
  const int batch = 1;
  uint64_t rng = 0x1a08ULL;
  const size_t qkv_count = static_cast<size_t>(batch) * 64 * 3 * hd;
  const size_t prob_count = static_cast<size_t>(batch) * heads * 64 * 64;
  std::vector<uint16_t> qkv_h(qkv_count);
  for (uint16_t& h : qkv_h) h = RandHalfBits(&rng, -0.5f, 0.5f);
  std::vector<uint16_t> bias_h(prob_count);
  for (uint16_t& h : bias_h) h = RandHalfBits(&rng, -0.5f, 0.5f);
  bias_h[5] = FP32toFP16(std::numeric_limits<float>::quiet_NaN());
  const uint64_t qkv_bytes = qkv_count * 2;
  const uint64_t prob_bytes = prob_count * 2;
  GpuRunner runner(PlanCapacity({qkv_bytes, prob_bytes, prob_bytes}));
  Arena& arena = runner.Data();
  Tensor t_qkv = runner.Allocate(qkv_bytes);
  Tensor t_bias = runner.Allocate(prob_bytes);
  Tensor t_p = runner.Allocate(prob_bytes);
  WriteVector(arena, t_qkv, PackHalves(qkv_h));
  WriteVector(arena, t_bias, PackHalves(bias_h));
  LayerArenas arenas{arena, arena, arena};
  AttnQkSoftmaxLayer<fp16> layer(heads, depth, hd, true);
  runner.RunRecorded([&](CommandRecorder& rec) {
    layer.Eval(rec, arenas, batch, t_qkv, t_bias, t_p, runner.SubgroupSize());
  });
  const std::vector<float> out = DecodeHalves(ReadHalves(arena, t_p));
  for (size_t i = 0; i < out.size(); ++i) {
    ASSERT_TRUE(std::isfinite(out[i])) << "index " << i;
  }
  // NaN was mapped to -131008 -> probability ~0.
  EXPECT_NEAR(out[5], 0.0f, 1e-4f);
  for (uint32_t s = 0; s < 64; ++s) {
    double sum = 0.0;
    for (uint32_t j = 0; j < 64; ++j) sum += out[s * 64 + j];
    EXPECT_NEAR(sum, 1.0, 2e-3) << "row " << s;
  }
}

void RunAttnAvBatch(int batch, uint32_t heads, uint32_t depth) {
  const uint32_t hd = heads * depth;
  uint64_t rng = 0x1a09ULL + batch * 13 + heads * 1000 + depth * 17;
  const size_t qkv_count = static_cast<size_t>(batch) * 64 * 3 * hd;
  const size_t prob_count = static_cast<size_t>(batch) * heads * 64 * 64;
  const size_t out_count = static_cast<size_t>(batch) * 64 * hd;
  std::vector<uint16_t> qkv_h(qkv_count);
  std::vector<uint16_t> prob_h(prob_count);
  for (uint16_t& h : qkv_h) h = RandHalfBits(&rng, -1.0f, 1.0f);
  for (uint16_t& h : prob_h) h = RandHalfBits(&rng, 0.0f, 1.0f);
  const uint64_t qkv_bytes = qkv_count * 2;
  const uint64_t prob_bytes = prob_count * 2;
  const uint64_t out_bytes = out_count * 2;
  GpuRunner runner(PlanCapacity({prob_bytes, qkv_bytes, out_bytes}));
  Arena& arena = runner.Data();
  Tensor t_p = runner.Allocate(prob_bytes);
  Tensor t_qkv = runner.Allocate(qkv_bytes);
  Tensor t_o = runner.Allocate(out_bytes);
  WriteVector(arena, t_p, PackHalves(prob_h));
  WriteVector(arena, t_qkv, PackHalves(qkv_h));
  std::array<BufferSlice, 3> bindings = {arena.Slice(t_p), arena.Slice(t_qkv),
                                         arena.Slice(t_o)};
  AttnAvPush push{static_cast<uint32_t>(batch), heads, hd, depth};
  const uint32_t grid_y = (depth + 31u) / 32u;
  runner.Run(KernelId::kAttnAv, static_cast<uint32_t>(batch * heads), grid_y, 1,
             &push, sizeof(push), bindings);
  const std::vector<float> out = DecodeHalves(ReadHalves(arena, t_o));
  const std::vector<float> qkv = DecodeHalves(qkv_h);
  const std::vector<float> prob = DecodeHalves(prob_h);
  std::vector<float> expected(out_count, 0.0f);
  for (int n = 0; n < batch; ++n) {
    for (uint32_t h = 0; h < heads; ++h) {
      const size_t bhn = static_cast<size_t>(n) * heads + h;
      for (uint32_t s = 0; s < 64; ++s) {
        std::vector<float> acc(depth, 0.0f);
        for (uint32_t j = 0; j < 64; ++j) {
          const float p = prob[(bhn * 64 + s) * 64 + j];
          const float* vrow = &qkv[(static_cast<size_t>(n) * 64 + j) * 3 * hd +
                                   2 * hd + h * depth];
          for (uint32_t d = 0; d < depth; ++d) acc[d] += p * vrow[d];
        }
        for (uint32_t d = 0; d < depth; ++d) {
          expected[(static_cast<size_t>(n) * 64 + s) * hd + h * depth + d] =
              Fp16Round(acc[d]);
        }
      }
    }
  }
  DumpVectorIfRequested<float>("attn_av_out_" + std::to_string(batch) + "_h" +
                                   std::to_string(heads) + "_d" +
                                   std::to_string(depth) + "_sg" +
                                   std::to_string(runner.SubgroupSize()),
                               out);
  ExpectCloseVectors(out, expected, 4e-3f, 2e-3f,
                     ("attn_av batch=" + std::to_string(batch) +
                      " depth=" + std::to_string(depth))
                         .c_str());
}

TEST(AttentionBodyAttnAvTest, MatchesCpuAtBatches) {
  for (int batch : {1, 3, 7, 16, 256}) {
    RunAttnAvBatch(batch, 8, 32);
  }
}

TEST(AttentionBodyAttnAvTest, DepthAboveSixtyFourMatchesCpu) {
  RunAttnAvBatch(1, 2, 256);
  RunAttnAvBatch(1, 2, 72);
}

void RunSoftmax64Rows(int rows, uint32_t requested_sg, uint64_t rng_base) {
  uint64_t rng = rng_base;
  std::vector<float> x(static_cast<size_t>(rows) * 64);
  for (float& v : x) v = RandFloat(&rng, -4.0f, 4.0f);
  const uint64_t bytes = x.size() * sizeof(float);
  GpuRunner runner(PlanCapacity({bytes, bytes}), requested_sg);
  Arena& arena = runner.Data();
  Tensor t_x = runner.Allocate(bytes);
  Tensor t_y = runner.Allocate(bytes);
  WriteVector(arena, t_x, x);
  LayerArenas arenas{arena, arena, arena};
  Softmax64Layer layer;
  runner.RunRecorded([&](CommandRecorder& rec) {
    layer.Eval(rec, arenas, rows, t_x, t_y, runner.SubgroupSize());
  });
  const std::vector<float> out = ReadVector<float>(arena, t_y);
  std::vector<float> expected(x.size());
  for (int r = 0; r < rows; ++r) {
    const float* row = &x[static_cast<size_t>(r) * 64];
    float mx = row[0];
    for (int j = 1; j < 64; ++j) mx = std::max(mx, row[j]);
    float sum = 0.0f;
    for (int j = 0; j < 64; ++j) {
      expected[static_cast<size_t>(r) * 64 + j] = std::exp(row[j] - mx);
      sum += expected[static_cast<size_t>(r) * 64 + j];
    }
    for (int j = 0; j < 64; ++j) {
      expected[static_cast<size_t>(r) * 64 + j] /= sum;
    }
  }
  ExpectCloseVectors(out, expected, 1e-5f, 1e-5f,
                     ("softmax64 rows=" + std::to_string(rows) +
                      " sg=" + std::to_string(runner.SubgroupSize()))
                         .c_str());
}

TEST(AttentionBodySoftmax64Test, MatchesCpuAtRows) {
  for (int rows : {1, 3, 7, 16, 256}) {
    RunSoftmax64Rows(rows, 0, 0x1a0aULL + rows);
  }
  uint32_t tested = 0;
  for (uint32_t sg : {8u, 16u, 32u}) {
    VulkanContext& context = VulkanContext::Get(0);
    try {
      context.ResolveSubgroupSize(sg);
    } catch (const Exception&) {
      continue;
    }
    RunSoftmax64Rows(16, sg, 0x1a1aULL + sg);
    tested++;
  }
  EXPECT_GT(tested, 0u);
}

// ---- Smolgen chain and encoder block unit tests ----

std::vector<uint16_t> RandomHalves(uint64_t* rng, size_t count, float low,
                                   float high) {
  std::vector<uint16_t> out(count);
  for (uint16_t& h : out) h = RandHalfBits(rng, low, high);
  return out;
}

std::vector<float> MatmulCpu(const std::vector<float>& a,
                             const std::vector<float>& w,
                             const std::vector<float>& bias, int rows, int k,
                             int n, bool has_bias, uint32_t act) {
  std::vector<float> out(static_cast<size_t>(rows) * n);
  for (int m = 0; m < rows; ++m) {
    const float* arow = &a[static_cast<size_t>(m) * k];
    for (int o = 0; o < n; ++o) {
      float acc = DotCpu(arow, &w[static_cast<size_t>(o) * k], k);
      if (has_bias) acc += bias[o];
      out[static_cast<size_t>(m) * n + o] = Fp16Round(ActivateCpu(acc, act));
    }
  }
  return out;
}

TEST(AttentionBodySmolgenChainTest, MatchesCpuAtBatches) {
  constexpr int embedding_channels = 256;
  constexpr int compress_channels = 32;
  constexpr int hidden_channels = 256;
  constexpr int output_channels = 2048;
  constexpr int head_count = 8;
  constexpr int global_outputs = 4096;
  constexpr int tokens_per_board = 64;
  for (int batch : {1, 3, 7, 16, 256}) {
    uint64_t rng = 0x1a0bULL + batch * 19;
    const size_t tokens = static_cast<size_t>(batch) * tokens_per_board;
    std::vector<uint16_t> x_h =
        RandomHalves(&rng, tokens * embedding_channels, -1, 1);
    std::vector<uint16_t> compress_h =
        RandomHalves(&rng, compress_channels * embedding_channels, -0.1f, 0.1f);
    std::vector<uint16_t> dense1_h = RandomHalves(
        &rng, hidden_channels * (tokens_per_board * compress_channels), -0.05f,
        0.05f);
    std::vector<uint16_t> dense2_h =
        RandomHalves(&rng, output_channels * hidden_channels, -0.05f, 0.05f);
    std::vector<uint16_t> global_h = RandomHalves(
        &rng, global_outputs * (output_channels / head_count), -0.05f, 0.05f);
    std::vector<float> dense1_b(hidden_channels), ln1_g(hidden_channels),
        ln1_b(hidden_channels);
    std::vector<float> dense2_b(output_channels), ln2_g(output_channels),
        ln2_b(output_channels);
    for (float& v : dense1_b) v = RandFloat(&rng, -0.1f, 0.1f);
    for (float& v : ln1_g) v = RandFloat(&rng, 0.5f, 1.5f);
    for (float& v : ln1_b) v = RandFloat(&rng, -0.1f, 0.1f);
    for (float& v : dense2_b) v = RandFloat(&rng, -0.1f, 0.1f);
    for (float& v : ln2_g) v = RandFloat(&rng, 0.5f, 1.5f);
    for (float& v : ln2_b) v = RandFloat(&rng, -0.1f, 0.1f);

    const uint64_t x_bytes = x_h.size() * 2;
    const uint64_t compress_bytes = compress_h.size() * 2;
    const uint64_t dense1_bytes = dense1_h.size() * 2;
    const uint64_t dense2_bytes = dense2_h.size() * 2;
    const uint64_t global_bytes = global_h.size() * 2;
    const uint64_t smol_a_bytes =
        static_cast<uint64_t>(batch) * output_channels * 2;
    const uint64_t smol_b_bytes = smol_a_bytes;
    const uint64_t bias_bytes =
        static_cast<uint64_t>(batch) * head_count * 64 * 64 * 2;
    GpuRunner runner(PlanCapacity(
        {x_bytes, compress_bytes, dense1_bytes, dense2_bytes, global_bytes,
         dense1_b.size() * 4, ln1_g.size() * 4, ln1_b.size() * 4,
         dense2_b.size() * 4, ln2_g.size() * 4, ln2_b.size() * 4, smol_a_bytes,
         smol_b_bytes, bias_bytes}));
    Arena& arena = runner.Data();
    Tensor t_x = runner.Allocate(x_bytes);
    Tensor t_compress = runner.Allocate(compress_bytes);
    Tensor t_dense1 = runner.Allocate(dense1_bytes);
    Tensor t_dense2 = runner.Allocate(dense2_bytes);
    Tensor t_global = runner.Allocate(global_bytes);
    Tensor t_d1b = runner.Allocate(dense1_b.size() * 4);
    Tensor t_ln1g = runner.Allocate(ln1_g.size() * 4);
    Tensor t_ln1b = runner.Allocate(ln1_b.size() * 4);
    Tensor t_d2b = runner.Allocate(dense2_b.size() * 4);
    Tensor t_ln2g = runner.Allocate(ln2_g.size() * 4);
    Tensor t_ln2b = runner.Allocate(ln2_b.size() * 4);
    Tensor t_smol_a = runner.Allocate(smol_a_bytes);
    Tensor t_smol_b = runner.Allocate(smol_b_bytes);
    Tensor t_bias = runner.Allocate(bias_bytes);
    WriteVector(arena, t_x, PackHalves(x_h));
    WriteVector(arena, t_compress, PackHalves(compress_h));
    WriteVector(arena, t_dense1, PackHalves(dense1_h));
    WriteVector(arena, t_dense2, PackHalves(dense2_h));
    WriteVector(arena, t_global, PackHalves(global_h));
    WriteVector(arena, t_d1b, dense1_b);
    WriteVector(arena, t_ln1g, ln1_g);
    WriteVector(arena, t_ln1b, ln1_b);
    WriteVector(arena, t_d2b, dense2_b);
    WriteVector(arena, t_ln2g, ln2_g);
    WriteVector(arena, t_ln2b, ln2_b);
    LayerArenas arenas{arena, arena, arena};
    GemmLayer<fp16> compress_layer(t_compress, Tensor{}, embedding_channels,
                             compress_channels, ACTIVATION_NONE, 0, 0, false);
    GemmLayer<fp16> dense1_layer(t_dense1, Tensor{},
                           tokens_per_board * compress_channels,
                           hidden_channels, ACTIVATION_NONE, 0, 0, false);
    LayernormLayer<fp16> ln1_layer(t_d1b, t_ln1g, t_ln1b, hidden_channels,
                             ACTIVATION_SWISH, false, true, 1e-3f, 1.0f);
    GemmLayer<fp16> dense2_layer(t_dense2, Tensor{}, hidden_channels, output_channels,
                           ACTIVATION_NONE, 0, 0, false);
    LayernormLayer<fp16> ln2_layer(t_d2b, t_ln2g, t_ln2b, output_channels,
                             ACTIVATION_SWISH, false, true, 1e-3f, 1.0f);
    GemmLayer<fp16> global_layer(t_global, Tensor{}, output_channels / head_count,
                           global_outputs, ACTIVATION_NONE, 0, 0, false);
    runner.RunRecorded([&](CommandRecorder& rec) {
      compress_layer.Eval(rec, arenas, static_cast<int>(tokens), t_x, t_smol_a,
                          runner.SubgroupSize());
      dense1_layer.Eval(rec, arenas, batch, t_smol_a, t_smol_b,
                        runner.SubgroupSize());
      ln1_layer.Eval(rec, arenas, batch, t_smol_b, t_smol_b, t_smol_a,
                     runner.SubgroupSize());
      dense2_layer.Eval(rec, arenas, batch, t_smol_a, t_smol_b,
                        runner.SubgroupSize());
      ln2_layer.Eval(rec, arenas, batch, t_smol_b, t_smol_b, t_smol_a,
                     runner.SubgroupSize());
      global_layer.Eval(rec, arenas, batch * head_count, t_smol_a, t_bias,
                        runner.SubgroupSize());
    });
    const std::vector<float> out = DecodeHalves(ReadHalves(arena, t_bias));

    const std::vector<float> x = DecodeHalves(x_h);
    const std::vector<float> compress_w = DecodeHalves(compress_h);
    const std::vector<float> dense1_w = DecodeHalves(dense1_h);
    const std::vector<float> dense2_w = DecodeHalves(dense2_h);
    const std::vector<float> global_w = DecodeHalves(global_h);
    const std::vector<float> compressed =
        MatmulCpu(x, compress_w, {}, static_cast<int>(tokens),
                  embedding_channels, compress_channels, false, 0);
    const std::vector<float> d1_nobias = MatmulCpu(
        compressed, dense1_w, {}, batch, tokens_per_board * compress_channels,
        hidden_channels, false, 0);
    LayernormParams ln1_params{static_cast<uint32_t>(batch),
                               hidden_channels,
                               5,
                               false,
                               true,
                               1e-3f,
                               1.0f};
    const std::vector<float> ln1_ref =
        RunLayernormCpu(d1_nobias, {}, dense1_b, ln1_g, ln1_b, ln1_params);
    const std::vector<float> d2_nobias =
        MatmulCpu(ln1_ref, dense2_w, {}, batch, hidden_channels,
                  output_channels, false, 0);
    LayernormParams ln2_params{static_cast<uint32_t>(batch),
                               output_channels,
                               5,
                               false,
                               true,
                               1e-3f,
                               1.0f};
    const std::vector<float> ln2_ref =
        RunLayernormCpu(d2_nobias, {}, dense2_b, ln2_g, ln2_b, ln2_params);
    const std::vector<float> expected =
        MatmulCpu(ln2_ref, global_w, {}, batch * head_count,
                  output_channels / head_count, global_outputs, false, 0);
    DumpVectorIfRequested<float>("smolgen_bias_" + std::to_string(batch) +
                                     "_sg" +
                                     std::to_string(runner.SubgroupSize()),
                                 out);
    ExpectCloseVectors(
        out, expected, 6e-3f, 3e-3f,
        ("smolgen chain batch=" + std::to_string(batch)).c_str());
  }
}

// Full encoder block CPU reference matching the Vulkan layer ordering.
struct EncoderWeightsHost {
  int channels = 256;
  int heads = 8;
  int depth = 32;
  int dff = 1024;
  int smol_compress = 32;
  int smol_hidden = 256;
  int smol_outputs = 2048;
  std::vector<float> smol_compress_w;
  std::vector<float> smol_dense1_w;
  std::vector<float> smol_dense1_b;
  std::vector<float> smol_ln1_g;
  std::vector<float> smol_ln1_b;
  std::vector<float> smol_dense2_w;
  std::vector<float> smol_dense2_b;
  std::vector<float> smol_ln2_g;
  std::vector<float> smol_ln2_b;
  std::vector<float> smol_global_w;
  std::vector<float> qkv_w;
  std::vector<float> qkv_b;
  std::vector<float> dense_w;
  std::vector<float> dense_b;
  std::vector<float> ln1_g;
  std::vector<float> ln1_b;
  std::vector<float> ffn1_w;
  std::vector<float> ffn1_b;
  std::vector<float> ffn2_w;
  std::vector<float> ffn2_b;
  std::vector<float> ln2_g;
  std::vector<float> ln2_b;
};

TEST(AttentionBodyEncoderBlockTest, MatchesCpuAtBatch1) {
  constexpr int batch = 1;
  constexpr int tokens = batch * 64;
  constexpr int channels = 256;
  constexpr int heads = 8;
  constexpr int depth = 32;
  constexpr int dff = 1024;
  constexpr int smol_compress = 32;
  constexpr int smol_hidden = 256;
  constexpr int smol_outputs = 2048;
  constexpr int global_out = 4096;
  uint64_t rng = 0x1a0cULL;
  EncoderWeightsHost w;
  auto make_f16 = [&](std::vector<float>* target, size_t n, float lo,
                      float hi) {
    std::vector<uint16_t> h = RandomHalves(&rng, n, lo, hi);
    *target = DecodeHalves(h);
  };
  auto make_f32 = [&](std::vector<float>* target, size_t n, float lo,
                      float hi) {
    target->resize(n);
    for (float& v : *target) v = RandFloat(&rng, lo, hi);
  };
  make_f16(&w.smol_compress_w, smol_compress * channels, -0.1f, 0.1f);
  make_f16(&w.smol_dense1_w, smol_hidden * 64 * smol_compress, -0.05f, 0.05f);
  make_f32(&w.smol_dense1_b, smol_hidden, -0.1f, 0.1f);
  make_f32(&w.smol_ln1_g, smol_hidden, 0.5f, 1.5f);
  make_f32(&w.smol_ln1_b, smol_hidden, -0.1f, 0.1f);
  make_f16(&w.smol_dense2_w, smol_outputs * smol_hidden, -0.05f, 0.05f);
  make_f32(&w.smol_dense2_b, smol_outputs, -0.1f, 0.1f);
  make_f32(&w.smol_ln2_g, smol_outputs, 0.5f, 1.5f);
  make_f32(&w.smol_ln2_b, smol_outputs, -0.1f, 0.1f);
  make_f16(&w.smol_global_w, global_out * (smol_outputs / heads), -0.05f,
           0.05f);
  make_f16(&w.qkv_w, 3 * channels * channels, -0.08f, 0.08f);
  make_f32(&w.qkv_b, 3 * channels, -0.1f, 0.1f);
  make_f16(&w.dense_w, channels * channels, -0.08f, 0.08f);
  make_f32(&w.dense_b, channels, -0.1f, 0.1f);
  make_f32(&w.ln1_g, channels, 0.5f, 1.5f);
  make_f32(&w.ln1_b, channels, -0.1f, 0.1f);
  make_f16(&w.ffn1_w, dff * channels, -0.05f, 0.05f);
  make_f32(&w.ffn1_b, dff, -0.1f, 0.1f);
  make_f16(&w.ffn2_w, channels * dff, -0.05f, 0.05f);
  make_f32(&w.ffn2_b, channels, -0.1f, 0.1f);
  make_f32(&w.ln2_g, channels, 0.5f, 1.5f);
  make_f32(&w.ln2_b, channels, -0.1f, 0.1f);
  std::vector<uint16_t> x_h =
      RandomHalves(&rng, tokens * channels, -1.0f, 1.0f);
  const std::vector<float> x = DecodeHalves(x_h);

  auto pack = [](const std::vector<float>& f) {
    std::vector<uint16_t> h(f.size());
    for (size_t i = 0; i < f.size(); ++i) h[i] = FP32toFP16(f[i]);
    return PackHalves(h);
  };
  auto fbytes = [](size_t n) { return n * sizeof(float); };
  auto hbytes = [](size_t n) { return n * sizeof(uint16_t); };
  const uint64_t w_compress = hbytes(w.smol_compress_w.size());
  const uint64_t w_dense1 = hbytes(w.smol_dense1_w.size());
  const uint64_t w_dense2 = hbytes(w.smol_dense2_w.size());
  const uint64_t w_global = hbytes(w.smol_global_w.size());
  const uint64_t w_qkv = hbytes(w.qkv_w.size());
  const uint64_t w_dense = hbytes(w.dense_w.size());
  const uint64_t w_ffn1 = hbytes(w.ffn1_w.size());
  const uint64_t w_ffn2 = hbytes(w.ffn2_w.size());
  const uint64_t act_bytes = hbytes(static_cast<size_t>(tokens) * channels);
  const uint64_t work_bytes = hbytes(static_cast<size_t>(tokens) * dff);
  GpuRunner runner(
      PlanCapacity({w_compress,
                    w_dense1,
                    fbytes(smol_hidden),
                    fbytes(smol_hidden),
                    fbytes(smol_hidden),
                    w_dense2,
                    fbytes(smol_outputs),
                    fbytes(smol_outputs),
                    fbytes(smol_outputs),
                    w_global,
                    w_qkv,
                    fbytes(3 * channels),
                    w_dense,
                    fbytes(channels),
                    fbytes(channels),
                    fbytes(channels),
                    w_ffn1,
                    fbytes(dff),
                    w_ffn2,
                    fbytes(channels),
                    fbytes(channels),
                    fbytes(channels),
                    hbytes(static_cast<size_t>(tokens) * smol_compress),
                    hbytes(static_cast<size_t>(batch) * smol_outputs),
                    hbytes(static_cast<size_t>(batch) * smol_outputs),
                    hbytes(static_cast<size_t>(batch) * heads * 64 * 64),
                    act_bytes,
                    act_bytes,
                    work_bytes,
                    act_bytes,
                    hbytes(static_cast<size_t>(tokens) * 3 * channels),
                    hbytes(static_cast<size_t>(batch) * heads * 64 * 64)}));
  Arena& arena = runner.Data();
  EncoderWeightTensors tw;
  tw.smolgen.compress_w = runner.Allocate(w_compress);
  tw.smolgen.dense1_w = runner.Allocate(w_dense1);
  tw.smolgen.dense1_b = runner.Allocate(fbytes(smol_hidden));
  tw.smolgen.ln1_gamma = runner.Allocate(fbytes(smol_hidden));
  tw.smolgen.ln1_beta = runner.Allocate(fbytes(smol_hidden));
  tw.smolgen.dense2_w = runner.Allocate(w_dense2);
  tw.smolgen.dense2_b = runner.Allocate(fbytes(smol_outputs));
  tw.smolgen.ln2_gamma = runner.Allocate(fbytes(smol_outputs));
  tw.smolgen.ln2_beta = runner.Allocate(fbytes(smol_outputs));
  Tensor smol_global = runner.Allocate(w_global);
  tw.qkv_w = runner.Allocate(w_qkv);
  tw.qkv_b = runner.Allocate(fbytes(3 * channels));
  tw.dense_w = runner.Allocate(w_dense);
  tw.dense_b = runner.Allocate(fbytes(channels));
  tw.ln1_gamma = runner.Allocate(fbytes(channels));
  tw.ln1_beta = runner.Allocate(fbytes(channels));
  tw.ffn1_w = runner.Allocate(w_ffn1);
  tw.ffn1_b = runner.Allocate(fbytes(dff));
  tw.ffn2_w = runner.Allocate(w_ffn2);
  tw.ffn2_b = runner.Allocate(fbytes(channels));
  tw.ln2_gamma = runner.Allocate(fbytes(channels));
  tw.ln2_beta = runner.Allocate(fbytes(channels));
  Tensor t_smol_a =
      runner.Allocate(hbytes(static_cast<size_t>(batch) * smol_outputs));
  Tensor t_smol_b =
      runner.Allocate(hbytes(static_cast<size_t>(batch) * smol_outputs));
  Tensor t_bias =
      runner.Allocate(hbytes(static_cast<size_t>(batch) * heads * 64 * 64));
  Tensor t_x = runner.Allocate(act_bytes);
  Tensor t_x1 = runner.Allocate(act_bytes);
  Tensor t_work = runner.Allocate(work_bytes);
  Tensor t_work2 = runner.Allocate(act_bytes);
  Tensor t_qkv =
      runner.Allocate(hbytes(static_cast<size_t>(tokens) * 3 * channels));
  Tensor t_prob =
      runner.Allocate(hbytes(static_cast<size_t>(batch) * heads * 64 * 64));
  WriteVector(arena, tw.smolgen.compress_w, pack(w.smol_compress_w));
  WriteVector(arena, tw.smolgen.dense1_w, pack(w.smol_dense1_w));
  WriteVector(arena, tw.smolgen.dense1_b, w.smol_dense1_b);
  WriteVector(arena, tw.smolgen.ln1_gamma, w.smol_ln1_g);
  WriteVector(arena, tw.smolgen.ln1_beta, w.smol_ln1_b);
  WriteVector(arena, tw.smolgen.dense2_w, pack(w.smol_dense2_w));
  WriteVector(arena, tw.smolgen.dense2_b, w.smol_dense2_b);
  WriteVector(arena, tw.smolgen.ln2_gamma, w.smol_ln2_g);
  WriteVector(arena, tw.smolgen.ln2_beta, w.smol_ln2_b);
  WriteVector(arena, smol_global, pack(w.smol_global_w));
  WriteVector(arena, tw.qkv_w, pack(w.qkv_w));
  WriteVector(arena, tw.qkv_b, w.qkv_b);
  WriteVector(arena, tw.dense_w, pack(w.dense_w));
  WriteVector(arena, tw.dense_b, w.dense_b);
  WriteVector(arena, tw.ln1_gamma, w.ln1_g);
  WriteVector(arena, tw.ln1_beta, w.ln1_b);
  WriteVector(arena, tw.ffn1_w, pack(w.ffn1_w));
  WriteVector(arena, tw.ffn1_b, w.ffn1_b);
  WriteVector(arena, tw.ffn2_w, pack(w.ffn2_w));
  WriteVector(arena, tw.ffn2_b, w.ffn2_b);
  WriteVector(arena, tw.ln2_gamma, w.ln2_g);
  WriteVector(arena, tw.ln2_beta, w.ln2_b);
  WriteVector(arena, t_x, pack(x));
  LayerArenas arenas{arena, arena, arena};
  const float alpha = static_cast<float>(std::pow(20.0, -0.25));
  EncoderBlockLayer<fp16> layer(tw, smol_global, channels, heads, depth, channels,
                          dff, smol_compress, smol_hidden, smol_outputs,
                          ACTIVATION_SWISH, ACTIVATION_RELU_2, 1e-6f, alpha);
  runner.RunRecorded([&](CommandRecorder& rec) {
    layer.Eval(rec, arenas, batch, t_x, t_x1, t_work, t_work2, t_qkv, t_prob,
               t_bias, t_smol_a, t_smol_b, runner.SubgroupSize());
  });
  const std::vector<float> out = DecodeHalves(ReadHalves(arena, t_x));
  DumpVectorIfRequested<float>(
      "encoder_block_out_sg" + std::to_string(runner.SubgroupSize()), out);

  // CPU reference.
  const std::vector<float> compressed = MatmulCpu(
      x, w.smol_compress_w, {}, tokens, channels, smol_compress, false, 0);
  const std::vector<float> d1 =
      MatmulCpu(compressed, w.smol_dense1_w, {}, batch, tokens * smol_compress,
                smol_hidden, false, 0);
  const std::vector<float> ln1 =
      RunLayernormCpu(d1, {}, w.smol_dense1_b, w.smol_ln1_g, w.smol_ln1_b,
                      LayernormParams{static_cast<uint32_t>(batch), smol_hidden,
                                      5, false, true, 1e-3f, 1.0f});
  const std::vector<float> d2 = MatmulCpu(ln1, w.smol_dense2_w, {}, batch,
                                          smol_hidden, smol_outputs, false, 0);
  const std::vector<float> ln2 = RunLayernormCpu(
      d2, {}, w.smol_dense2_b, w.smol_ln2_g, w.smol_ln2_b,
      LayernormParams{static_cast<uint32_t>(batch), smol_outputs, 5, false,
                      true, 1e-3f, 1.0f});
  const std::vector<float> bias =
      MatmulCpu(ln2, w.smol_global_w, {}, batch * heads, smol_outputs / heads,
                global_out, false, 0);
  const std::vector<float> qkv =
      MatmulCpu(x, w.qkv_w, w.qkv_b, tokens, channels, 3 * channels, true, 0);
  const float scale = 1.0f / std::sqrt(static_cast<float>(depth));
  std::vector<float> prob(static_cast<size_t>(batch) * heads * 64 * 64);
  for (int n = 0; n < batch; ++n) {
    for (int h = 0; h < heads; ++h) {
      const size_t bhn = static_cast<size_t>(n) * heads + h;
      for (int s = 0; s < 64; ++s) {
        std::array<float, 64> logits{};
        float mx = -1.0e38f;
        const float* qrow =
            &qkv[(static_cast<size_t>(n) * 64 + s) * 3 * channels + h * depth];
        for (int j = 0; j < 64; ++j) {
          const float* krow =
              &qkv[(static_cast<size_t>(n) * 64 + j) * 3 * channels + channels +
                   h * depth];
          float a =
              DotCpu(qrow, krow, depth) * scale + bias[(bhn * 64 + s) * 64 + j];
          a = SafeLogitCpu(a);
          logits[j] = a;
          mx = std::max(mx, a);
        }
        float sum = 0.0f;
        for (int j = 0; j < 64; ++j) {
          logits[j] = std::exp(logits[j] - mx);
          sum += logits[j];
        }
        for (int j = 0; j < 64; ++j) {
          prob[(bhn * 64 + s) * 64 + j] = Fp16Round(logits[j] / sum);
        }
      }
    }
  }
  std::vector<float> attn(static_cast<size_t>(tokens) * channels, 0.0f);
  for (int n = 0; n < batch; ++n) {
    for (int h = 0; h < heads; ++h) {
      const size_t bhn = static_cast<size_t>(n) * heads + h;
      for (int s = 0; s < 64; ++s) {
        float acc[32] = {};
        for (int j = 0; j < 64; ++j) {
          const float p = prob[(bhn * 64 + s) * 64 + j];
          const float* vrow =
              &qkv[(static_cast<size_t>(n) * 64 + j) * 3 * channels +
                   2 * channels + h * depth];
          for (int d = 0; d < depth; ++d) acc[d] += p * vrow[d];
        }
        for (int d = 0; d < depth; ++d) {
          attn[(static_cast<size_t>(n) * 64 + s) * channels + h * depth + d] =
              Fp16Round(acc[d]);
        }
      }
    }
  }
  const std::vector<float> dense =
      MatmulCpu(attn, w.dense_w, {}, tokens, channels, channels, false, 0);
  const std::vector<float> ln1_enc =
      RunLayernormCpu(dense, x, w.dense_b, w.ln1_g, w.ln1_b,
                      LayernormParams{static_cast<uint32_t>(tokens), channels,
                                      0, true, true, 1e-6f, alpha});
  const std::vector<float> ffn1 =
      MatmulCpu(ln1_enc, w.ffn1_w, w.ffn1_b, tokens, channels, dff, true, 2);
  const std::vector<float> ffn2 =
      MatmulCpu(ffn1, w.ffn2_w, {}, tokens, dff, channels, false, 0);
  const std::vector<float> expected =
      RunLayernormCpu(ffn2, ln1_enc, w.ffn2_b, w.ln2_g, w.ln2_b,
                      LayernormParams{static_cast<uint32_t>(tokens), channels,
                                      0, true, true, 1e-6f, alpha});
  ExpectCloseVectors(out, expected, 2.5e-2f, 1.5e-2f, "encoder block");
}

// ---- AttentionBody validator and network tests ----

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

void SetLayerF32Const(pblczero::Weights::Layer* layer, size_t count,
                      float value) {
  SetLayerF32(layer, std::vector<float>(count, value));
}

void SetT1SmolgenF32(pblczero::Weights::Smolgen* smol) {
  SetLayerF32Const(smol->mutable_compress(), 32 * 256, 0.01f);
  SetLayerF32Const(smol->mutable_dense1_w(), 256 * 2048, 0.01f);
  SetLayerF32Const(smol->mutable_dense1_b(), 256, 0.0f);
  SetLayerF32Const(smol->mutable_ln1_gammas(), 256, 1.0f);
  SetLayerF32Const(smol->mutable_ln1_betas(), 256, 0.0f);
  SetLayerF32Const(smol->mutable_dense2_w(), 2048 * 256, 0.01f);
  SetLayerF32Const(smol->mutable_dense2_b(), 2048, 0.0f);
  SetLayerF32Const(smol->mutable_ln2_gammas(), 2048, 1.0f);
  SetLayerF32Const(smol->mutable_ln2_betas(), 2048, 0.0f);
}

void SetT1EncoderF32(pblczero::Weights::EncoderLayer* enc) {
  auto* mha = enc->mutable_mha();
  SetLayerF32Const(mha->mutable_q_w(), 256 * 256, 0.01f);
  SetLayerF32Const(mha->mutable_q_b(), 256, 0.0f);
  SetLayerF32Const(mha->mutable_k_w(), 256 * 256, 0.01f);
  SetLayerF32Const(mha->mutable_k_b(), 256, 0.0f);
  SetLayerF32Const(mha->mutable_v_w(), 256 * 256, 0.01f);
  SetLayerF32Const(mha->mutable_v_b(), 256, 0.0f);
  SetLayerF32Const(mha->mutable_dense_w(), 256 * 256, 0.01f);
  SetLayerF32Const(mha->mutable_dense_b(), 256, 0.0f);
  SetT1SmolgenF32(mha->mutable_smolgen());
  SetLayerF32Const(enc->mutable_ln1_gammas(), 256, 1.0f);
  SetLayerF32Const(enc->mutable_ln1_betas(), 256, 0.0f);
  auto* ffn = enc->mutable_ffn();
  SetLayerF32Const(ffn->mutable_dense1_w(), 1024 * 256, 0.01f);
  SetLayerF32Const(ffn->mutable_dense1_b(), 1024, 0.0f);
  SetLayerF32Const(ffn->mutable_dense2_w(), 256 * 1024, 0.01f);
  SetLayerF32Const(ffn->mutable_dense2_b(), 256, 0.0f);
  SetLayerF32Const(enc->mutable_ln2_gammas(), 256, 1.0f);
  SetLayerF32Const(enc->mutable_ln2_betas(), 256, 0.0f);
}

pblczero::Weights MakeMinimalT1Weights() {
  pblczero::Weights weights;
  SetLayerF32Const(weights.mutable_ip_emb_w(), 256 * (112 + 64), 0.01f);
  SetLayerF32Const(weights.mutable_ip_emb_b(), 256, 0.0f);
  SetLayerF32Const(weights.mutable_ip_mult_gate(), 64 * 256, 1.0f);
  SetLayerF32Const(weights.mutable_ip_add_gate(), 64 * 256, 0.0f);
  SetT1EncoderF32(weights.add_encoder());
  weights.set_headcount(8);
  SetLayerF32Const(weights.mutable_smolgen_w(), 64 * 64 * 256, 0.01f);
  SetLayerF32Const(weights.mutable_ip_pol_w(), 256 * 256, 0.01f);
  SetLayerF32Const(weights.mutable_ip_pol_b(), 256, 0.0f);
  SetLayerF32Const(weights.mutable_ip2_pol_w(), 256 * 256, 0.01f);
  SetLayerF32Const(weights.mutable_ip2_pol_b(), 256, 0.0f);
  SetLayerF32Const(weights.mutable_ip3_pol_w(), 256 * 256, 0.01f);
  SetLayerF32Const(weights.mutable_ip3_pol_b(), 256, 0.0f);
  SetLayerF32Const(weights.mutable_ip4_pol_w(), 4 * 256, 0.01f);
  SetLayerF32Const(weights.mutable_ip_val_w(), 32 * 256, 0.01f);
  SetLayerF32Const(weights.mutable_ip_val_b(), 32, 0.0f);
  SetLayerF32Const(weights.mutable_ip1_val_w(), 128 * 32 * 64, 0.01f);
  SetLayerF32Const(weights.mutable_ip1_val_b(), 128, 0.0f);
  SetLayerF32Const(weights.mutable_ip2_val_w(), 3 * 128, 0.01f);
  SetLayerF32Const(weights.mutable_ip2_val_b(), 3, 0.0f);
  SetLayerF32Const(weights.mutable_ip_mov_w(), 8 * 256, 0.01f);
  SetLayerF32Const(weights.mutable_ip_mov_b(), 8, 0.0f);
  SetLayerF32Const(weights.mutable_ip1_mov_w(), 128 * 8 * 64, 0.01f);
  SetLayerF32Const(weights.mutable_ip1_mov_b(), 128, 0.0f);
  SetLayerF32Const(weights.mutable_ip2_mov_w(), 128, 0.01f);
  SetLayerF32Const(weights.mutable_ip2_mov_b(), 1, 0.0f);
  return weights;
}

pblczero::Net MakeValidT1FormatNet() {
  pblczero::Net net;
  net.mutable_format()->set_weights_encoding(pblczero::Format::LINEAR16);
  auto* nf = net.mutable_format()->mutable_network_format();
  nf->set_input(pblczero::NetworkFormat::INPUT_CLASSICAL_112_PLANE);
  nf->set_output(pblczero::NetworkFormat::OUTPUT_WDL);
  nf->set_network(
      pblczero::NetworkFormat::NETWORK_ATTENTIONBODY_WITH_HEADFORMAT);
  nf->set_policy(pblczero::NetworkFormat::POLICY_ATTENTION);
  nf->set_value(pblczero::NetworkFormat::VALUE_WDL);
  nf->set_moves_left(pblczero::NetworkFormat::MOVES_LEFT_V1);
  nf->set_default_activation(pblczero::NetworkFormat::DEFAULT_ACTIVATION_MISH);
  nf->set_input_embedding(pblczero::NetworkFormat::INPUT_EMBEDDING_PE_MAP);
  nf->set_ffn_activation(pblczero::NetworkFormat::ACTIVATION_RELU_2);
  nf->set_smolgen_activation(pblczero::NetworkFormat::ACTIVATION_SWISH);
  return net;
}

std::vector<float> PatternT1Values(size_t count, uint64_t seed, float scale,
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

void SetT1LayerPattern(pblczero::Weights::Layer* layer, size_t count,
                       uint64_t seed, float scale, float offset = 0.0f) {
  SetLayerF32(layer, PatternT1Values(count, seed, scale, offset));
}

pblczero::Weights MakeGenericT1Weights(int depth) {
  constexpr int embedding = 96;
  constexpr int heads = 4;
  const int d_model = heads * depth;
  constexpr int dff = 32;
  constexpr int smol_compress = 16;
  constexpr int smol_hidden = 32;
  constexpr int smol_outputs = 64;
  constexpr int policy_embedding = 48;
  constexpr int policy_d_model = 24;
  constexpr int value_channels = 16;
  constexpr int hidden_value = 24;
  constexpr int moves_channels = 8;
  constexpr int hidden_moves = 40;
  pblczero::Weights weights;
  SetT1LayerPattern(weights.mutable_ip_emb_w(),
                    static_cast<size_t>(embedding) * (112 + 64), 0x101ULL,
                    0.02f);
  SetT1LayerPattern(weights.mutable_ip_emb_b(), embedding, 0x102ULL, 0.02f);
  SetT1LayerPattern(weights.mutable_ip_mult_gate(),
                    static_cast<size_t>(64) * embedding, 0x103ULL, 0.05f, 0.5f);
  SetT1LayerPattern(weights.mutable_ip_add_gate(),
                    static_cast<size_t>(64) * embedding, 0x104ULL, 0.02f);
  weights.set_headcount(heads);
  for (int b = 0; b < 2; ++b) {
    auto* enc = weights.add_encoder();
    auto* mha = enc->mutable_mha();
    const uint64_t base = 0x200ULL + b * 100ULL;
    SetT1LayerPattern(mha->mutable_q_w(),
                      static_cast<size_t>(d_model) * embedding, base + 1,
                      0.02f);
    SetT1LayerPattern(mha->mutable_q_b(), d_model, base + 2, 0.02f);
    SetT1LayerPattern(mha->mutable_k_w(),
                      static_cast<size_t>(d_model) * embedding, base + 3,
                      0.02f);
    SetT1LayerPattern(mha->mutable_k_b(), d_model, base + 4, 0.02f);
    SetT1LayerPattern(mha->mutable_v_w(),
                      static_cast<size_t>(d_model) * embedding, base + 5,
                      0.02f);
    SetT1LayerPattern(mha->mutable_v_b(), d_model, base + 6, 0.02f);
    SetT1LayerPattern(mha->mutable_dense_w(),
                      static_cast<size_t>(embedding) * d_model, base + 7,
                      0.02f);
    SetT1LayerPattern(mha->mutable_dense_b(), embedding, base + 8, 0.02f);
    auto* smol = mha->mutable_smolgen();
    SetT1LayerPattern(smol->mutable_compress(),
                      static_cast<size_t>(smol_compress) * embedding, base + 9,
                      0.02f);
    SetT1LayerPattern(smol->mutable_dense1_w(),
                      static_cast<size_t>(smol_hidden) * 64 * smol_compress,
                      base + 10, 0.02f);
    SetT1LayerPattern(smol->mutable_dense1_b(), smol_hidden, base + 11, 0.02f);
    SetT1LayerPattern(smol->mutable_ln1_gammas(), smol_hidden, base + 12, 0.1f,
                      1.0f);
    SetT1LayerPattern(smol->mutable_ln1_betas(), smol_hidden, base + 13, 0.02f);
    SetT1LayerPattern(smol->mutable_dense2_w(),
                      static_cast<size_t>(smol_outputs) * smol_hidden,
                      base + 14, 0.02f);
    SetT1LayerPattern(smol->mutable_dense2_b(), smol_outputs, base + 15, 0.02f);
    SetT1LayerPattern(smol->mutable_ln2_gammas(), smol_outputs, base + 16, 0.1f,
                      1.0f);
    SetT1LayerPattern(smol->mutable_ln2_betas(), smol_outputs, base + 17,
                      0.02f);
    SetT1LayerPattern(enc->mutable_ln1_gammas(), embedding, base + 18, 0.1f,
                      1.0f);
    SetT1LayerPattern(enc->mutable_ln1_betas(), embedding, base + 19, 0.02f);
    auto* ffn = enc->mutable_ffn();
    SetT1LayerPattern(ffn->mutable_dense1_w(),
                      static_cast<size_t>(dff) * embedding, base + 20, 0.02f);
    SetT1LayerPattern(ffn->mutable_dense1_b(), dff, base + 21, 0.02f);
    SetT1LayerPattern(ffn->mutable_dense2_w(),
                      static_cast<size_t>(embedding) * dff, base + 22, 0.02f);
    SetT1LayerPattern(ffn->mutable_dense2_b(), embedding, base + 23, 0.02f);
    SetT1LayerPattern(enc->mutable_ln2_gammas(), embedding, base + 24, 0.1f,
                      1.0f);
    SetT1LayerPattern(enc->mutable_ln2_betas(), embedding, base + 25, 0.02f);
  }
  SetT1LayerPattern(weights.mutable_smolgen_w(),
                    static_cast<size_t>(64 * 64) * (smol_outputs / heads),
                    0x301ULL, 0.02f);
  SetT1LayerPattern(weights.mutable_ip_pol_w(),
                    static_cast<size_t>(policy_embedding) * embedding, 0x302ULL,
                    0.02f);
  SetT1LayerPattern(weights.mutable_ip_pol_b(), policy_embedding, 0x303ULL,
                    0.02f);
  SetT1LayerPattern(weights.mutable_ip2_pol_w(),
                    static_cast<size_t>(policy_d_model) * policy_embedding,
                    0x304ULL, 0.02f);
  SetT1LayerPattern(weights.mutable_ip2_pol_b(), policy_d_model, 0x305ULL,
                    0.02f);
  SetT1LayerPattern(weights.mutable_ip3_pol_w(),
                    static_cast<size_t>(policy_d_model) * policy_embedding,
                    0x306ULL, 0.02f);
  SetT1LayerPattern(weights.mutable_ip3_pol_b(), policy_d_model, 0x307ULL,
                    0.02f);
  SetT1LayerPattern(weights.mutable_ip4_pol_w(), 4 * policy_d_model, 0x308ULL,
                    0.02f);
  SetT1LayerPattern(weights.mutable_ip_val_w(),
                    static_cast<size_t>(value_channels) * embedding, 0x401ULL,
                    0.02f);
  SetT1LayerPattern(weights.mutable_ip_val_b(), value_channels, 0x402ULL,
                    0.02f);
  SetT1LayerPattern(weights.mutable_ip1_val_w(),
                    static_cast<size_t>(hidden_value) * value_channels * 64,
                    0x403ULL, 0.02f);
  SetT1LayerPattern(weights.mutable_ip1_val_b(), hidden_value, 0x404ULL, 0.02f);
  SetT1LayerPattern(weights.mutable_ip2_val_w(), 3 * hidden_value, 0x405ULL,
                    0.02f);
  SetT1LayerPattern(weights.mutable_ip2_val_b(), 3, 0x406ULL, 0.02f);
  SetT1LayerPattern(weights.mutable_ip_mov_w(),
                    static_cast<size_t>(moves_channels) * embedding, 0x501ULL,
                    0.02f);
  SetT1LayerPattern(weights.mutable_ip_mov_b(), moves_channels, 0x502ULL,
                    0.02f);
  SetT1LayerPattern(weights.mutable_ip1_mov_w(),
                    static_cast<size_t>(hidden_moves) * moves_channels * 64,
                    0x503ULL, 0.02f);
  SetT1LayerPattern(weights.mutable_ip1_mov_b(), hidden_moves, 0x504ULL, 0.02f);
  SetT1LayerPattern(weights.mutable_ip2_mov_w(), hidden_moves, 0x505ULL, 0.02f);
  SetT1LayerPattern(weights.mutable_ip2_mov_b(), 1, 0x506ULL, 0.02f);
  return weights;
}

TEST(GenericAttentionBodyNetworkTest, NonDefaultDimensionsComputeFinite) {
  for (int depth : {16, 32, 64, 128}) {
    pblczero::Weights raw = MakeGenericT1Weights(depth);
    EXPECT_NO_THROW(ValidateAttentionBodyWeights(raw));
    MultiHeadWeights folded(raw);
    EXPECT_NO_THROW(ValidateFoldedAttentionBodyWeights(folded));
    const AttentionBodyWeightBlob blob =
        PrepareAttentionBodyWeights(folded, (uint64_t{1} << 30) - 64, 64, true);
    EXPECT_EQ(blob.embedding_channels, 96u);
    EXPECT_EQ(blob.encoder_heads, 4u);
    EXPECT_EQ(blob.encoder_depth, static_cast<uint32_t>(depth));
    EXPECT_EQ(blob.encoder_d_model, static_cast<uint32_t>(4 * depth));
    EXPECT_EQ(blob.encoder_dff, 32u);
    EXPECT_EQ(blob.smolgen_compress, 16u);
    EXPECT_EQ(blob.smolgen_hidden, 32u);
    EXPECT_EQ(blob.smolgen_outputs, 64u);
    EXPECT_EQ(blob.policy_embedding_channels, 48u);
    EXPECT_EQ(blob.policy_d_model, 24u);
    EXPECT_EQ(blob.value_channels, 16u);
    EXPECT_EQ(blob.moves_channels, 8u);
    EXPECT_EQ(blob.hidden_value_channels, 24u);
    EXPECT_EQ(blob.hidden_moves_channels, 40u);
    WeightsFile net = MakeValidT1FormatNet();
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
      uint64_t state = 0x9201ULL + sample * 97ULL;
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

TEST(AttentionBodyLayerValidationTest, RejectsInvalidLayerArguments) {
  const Tensor dummy{0, 4096};
  EXPECT_THROW(InputPreprocessAttnLayer<fp16>(160), Exception);
  EXPECT_THROW(InputGatingLayer<fp16>(250), Exception);
  EXPECT_THROW(LayernormLayer<fp16>(dummy, dummy, dummy, 250, ACTIVATION_NONE, false,
                              true, 1e-6f, 1.0f),
               Exception);
  EXPECT_THROW(LayernormLayer<fp16>(dummy, dummy, dummy, 256, ACTIVATION_NONE, false,
                              true, 0.0f, 1.0f),
               Exception);
  EXPECT_NO_THROW(AttnQkSoftmaxLayer<fp16>(8, 16, 128, true));
  EXPECT_NO_THROW(AttnAvLayer<fp16>(8, 16, 128));
  EXPECT_NO_THROW(AttnQkSoftmaxLayer<fp16>(2, 256, 512, false));
  EXPECT_NO_THROW(AttnAvLayer<fp16>(2, 256, 512));
  EXPECT_NO_THROW(AttnQkSoftmaxLayer<fp16>(2, 72, 144, true));
  EXPECT_NO_THROW(AttnAvLayer<fp16>(2, 72, 144));
  EXPECT_THROW(AttnQkSoftmaxLayer<fp16>(8, 12, 96, true), Exception);
  EXPECT_THROW(AttnQkSoftmaxLayer<fp16>(2, 1032, 2064, false), Exception);
  EXPECT_THROW(AttnAvLayer<fp16>(2, 1032, 2064), Exception);
  EXPECT_THROW(GemmLayer<fp16>(dummy, dummy, 250, 256, ACTIVATION_NONE), Exception);
}

TEST(AttentionBodyValidatorTest, AcceptsMinimalWeights) {
  pblczero::Weights weights = MakeMinimalT1Weights();
  EXPECT_NO_THROW(ValidateAttentionBodyWeights(weights));
  MultiHeadWeights folded(weights);
  EXPECT_NO_THROW(ValidateFoldedAttentionBodyWeights(folded));
}

TEST(AttentionBodyValidatorTest, RejectsInt8AndMalformedLayers) {
  {
    pblczero::Weights weights = MakeMinimalT1Weights();
    weights.mutable_encoder(0)->mutable_mha()->mutable_q_w()->set_encoding(
        static_cast<pblczero::Weights::Layer::Encoding>(5));
    try {
      ValidateAttentionBodyWeights(weights);
      FAIL() << "INT8 encoding should be rejected";
    } catch (const Exception& e) {
      EXPECT_NE(std::string(e.what()).find("INT8"), std::string::npos)
          << e.what();
      EXPECT_NE(std::string(e.what()).find("LINEAR16"), std::string::npos)
          << e.what();
    }
  }
  {
    pblczero::Weights weights = MakeMinimalT1Weights();
    weights.mutable_ip_emb_preproc_w()->set_encoding(
        static_cast<pblczero::Weights::Layer::Encoding>(5));
    try {
      ValidateAttentionBodyWeights(weights);
      FAIL() << "unused INT8 encoding should be rejected";
    } catch (const Exception& e) {
      EXPECT_NE(std::string(e.what()).find("INT8"), std::string::npos)
          << e.what();
    }
  }
  {
    pblczero::Weights weights = MakeMinimalT1Weights();
    weights.mutable_ip4_pol_w()->set_encoding(
        pblczero::Weights::Layer::UNKNOWN_ENCODING);
    try {
      ValidateAttentionBodyWeights(weights);
      FAIL() << "unknown encoding should be rejected";
    } catch (const Exception& e) {
      EXPECT_NE(std::string(e.what()).find("unsupported layer encoding"),
                std::string::npos)
          << e.what();
    }
  }
  {
    pblczero::Weights weights = MakeMinimalT1Weights();
    auto* w = weights.mutable_ip2_val_w();
    std::vector<float> values(3 * 128, 1.0f);
    values[3] = std::numeric_limits<float>::quiet_NaN();
    SetLayerF32(w, values);
    try {
      ValidateAttentionBodyWeights(weights);
      FAIL() << "NaN layer should be rejected";
    } catch (const Exception& e) {
      EXPECT_NE(std::string(e.what()).find("non-finite"), std::string::npos)
          << e.what();
    }
    values[3] = std::numeric_limits<float>::infinity();
    SetLayerF32(w, values);
    EXPECT_THROW(ValidateAttentionBodyWeights(weights), Exception);
    values[3] = 1.0f;
    SetLayerF32(w, values);
    w->set_min_val(std::numeric_limits<float>::quiet_NaN());
    try {
      ValidateAttentionBodyWeights(weights);
      FAIL() << "NaN min_val should be rejected";
    } catch (const Exception& e) {
      EXPECT_NE(std::string(e.what()).find("non-finite min_val"),
                std::string::npos)
          << e.what();
    }
    w->set_min_val(-1.0f);
    w->set_max_val(std::numeric_limits<float>::infinity());
    try {
      ValidateAttentionBodyWeights(weights);
      FAIL() << "Inf max_val should be rejected";
    } catch (const Exception& e) {
      EXPECT_NE(std::string(e.what()).find("non-finite max_val"),
                std::string::npos)
          << e.what();
    }
  }
  {
    pblczero::Weights weights = MakeMinimalT1Weights();
    auto* w = weights.mutable_ip4_pol_w();
    w->set_params(std::string_view("abc", 3));
    try {
      ValidateAttentionBodyWeights(weights);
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
      ValidateAttentionBodyWeights(weights);
      FAIL() << "dims mismatch should be rejected";
    } catch (const Exception& e) {
      EXPECT_NE(std::string(e.what()).find("dims do not match"),
                std::string::npos)
          << e.what();
    }
    w->mutable_dims()->clear();
    w->add_dims(0);
    try {
      ValidateAttentionBodyWeights(weights);
      FAIL() << "zero dimension should be rejected";
    } catch (const Exception& e) {
      EXPECT_NE(std::string(e.what()).find("zero dimension"), std::string::npos)
          << e.what();
    }
    w->mutable_dims()->clear();
    w->add_dims(0x80000000u);
    w->add_dims(0x80000000u);
    EXPECT_THROW(ValidateAttentionBodyWeights(weights), Exception);
    w->Clear();
    try {
      ValidateAttentionBodyWeights(weights);
      FAIL() << "missing required layer should be rejected";
    } catch (const Exception& e) {
      EXPECT_NE(std::string(e.what()).find("missing tensor"), std::string::npos)
          << e.what();
    }
  }
  {
    pblczero::Weights weights = MakeMinimalT1Weights();
    weights.mutable_encoder()->clear();
    try {
      ValidateAttentionBodyWeights(weights);
      FAIL() << "empty encoder stack should be rejected";
    } catch (const Exception& e) {
      EXPECT_NE(std::string(e.what()).find("missing attention encoder stack"),
                std::string::npos)
          << e.what();
    }
  }
  {
    pblczero::Weights weights = MakeMinimalT1Weights();
    weights.set_headcount(4);
    try {
      ValidateAttentionBodyWeights(weights);
      FAIL() << "headcount 4 should be rejected";
    } catch (const Exception& e) {
      EXPECT_NE(std::string(e.what()).find("smolgen_w"), std::string::npos)
          << e.what();
    }
  }
  {
    pblczero::Weights weights = MakeMinimalT1Weights();
    weights.mutable_encoder(0)->mutable_mha()->mutable_q_w()->Clear();
    try {
      ValidateAttentionBodyWeights(weights);
      FAIL() << "missing encoder q_w should be rejected";
    } catch (const Exception& e) {
      EXPECT_NE(std::string(e.what()).find("encoder[0].mha.q_w"),
                std::string::npos)
          << e.what();
    }
  }
  {
    pblczero::Weights weights = MakeMinimalT1Weights();
    weights.mutable_encoder(0)
        ->mutable_mha()
        ->mutable_smolgen()
        ->mutable_compress()
        ->Clear();
    try {
      ValidateAttentionBodyWeights(weights);
      FAIL() << "missing encoder smolgen should be rejected";
    } catch (const Exception& e) {
      EXPECT_NE(std::string(e.what()).find("encoder[0].mha.smolgen"),
                std::string::npos)
          << e.what();
    }
  }
  {
    pblczero::Weights weights = MakeMinimalT1Weights();
    SetLayerF32Const(weights.mutable_ip_emb_w(), 256 * 176 - 8, 0.01f);
    try {
      ValidateAttentionBodyWeights(weights);
      FAIL() << "wrong ip_emb_w size should be rejected";
    } catch (const Exception& e) {
      EXPECT_NE(std::string(e.what()).find("ip_emb_w"), std::string::npos)
          << e.what();
    }
  }
  {
    pblczero::Weights weights = MakeMinimalT1Weights();
    SetLayerF32Const(weights.mutable_ip_pol_b(), 255, 0.0f);
    try {
      ValidateAttentionBodyWeights(weights);
      FAIL() << "wrong policy DM should be rejected";
    } catch (const Exception& e) {
      EXPECT_NE(std::string(e.what()).find("ip_pol_b"), std::string::npos)
          << e.what();
    }
  }
  {
    pblczero::Weights weights = MakeMinimalT1Weights();
    SetLayerF32Const(weights.mutable_ip_val_b(), 16, 0.0f);
    try {
      ValidateAttentionBodyWeights(weights);
      FAIL() << "wrong value channels should be rejected";
    } catch (const Exception& e) {
      EXPECT_NE(std::string(e.what()).find("ip_val_w"), std::string::npos)
          << e.what();
    }
  }
  {
    pblczero::Weights weights = MakeMinimalT1Weights();
    weights.mutable_smolgen_w()->Clear();
    try {
      ValidateAttentionBodyWeights(weights);
      FAIL() << "missing smolgen_w should be rejected";
    } catch (const Exception& e) {
      EXPECT_NE(std::string(e.what()).find("smolgen_w"), std::string::npos)
          << e.what();
    }
  }
  {
    pblczero::Weights weights = MakeMinimalT1Weights();
    std::vector<float> values(256, 1.0f);
    values[0] = std::numeric_limits<float>::quiet_NaN();
    SetLayerF32(weights.mutable_encoder(0)->mutable_ln1_gammas(), values);
    EXPECT_THROW(ValidateAttentionBodyWeights(weights), Exception);
  }
}

TEST(AttentionBodyValidatorTest, RejectsUnexpectedFieldsAndLegacyBlocks) {
  const auto expect_rejection = [](const pblczero::Weights& weights,
                                   const std::string& needle) {
    try {
      ValidateAttentionBodyWeights(weights);
      FAIL() << "Expected rejection: " << needle;
    } catch (const Exception& e) {
      EXPECT_NE(std::string(e.what()).find(needle), std::string::npos)
          << e.what();
    }
  };
  {
    pblczero::Weights weights = MakeMinimalT1Weights();
    weights.add_residual();
    expect_rejection(weights, "residual");
  }
  {
    pblczero::Weights weights = MakeMinimalT1Weights();
    weights.mutable_policy1();
    expect_rejection(weights, "Legacy policy convolution");
  }
  {
    pblczero::Weights weights = MakeMinimalT1Weights();
    weights.mutable_policy();
    expect_rejection(weights, "Legacy policy convolution");
  }
  {
    pblczero::Weights weights = MakeMinimalT1Weights();
    weights.mutable_input();
    expect_rejection(weights, "unexpected input conv block");
  }
  {
    pblczero::Weights weights = MakeMinimalT1Weights();
    weights.mutable_value();
    expect_rejection(weights, "unexpected value conv block");
  }
  {
    pblczero::Weights weights = MakeMinimalT1Weights();
    weights.mutable_moves_left();
    expect_rejection(weights, "unexpected moves-left conv block");
  }
  {
    pblczero::Weights weights = MakeMinimalT1Weights();
    weights.mutable_policy_heads();
    expect_rejection(weights, "policy_heads");
  }
  {
    pblczero::Weights weights = MakeMinimalT1Weights();
    weights.mutable_value_heads();
    expect_rejection(weights, "value_heads");
  }
  {
    pblczero::Weights weights = MakeMinimalT1Weights();
    weights.add_pol_encoder();
    expect_rejection(weights, "Policy encoder stack");
  }
  {
    pblczero::Weights weights = MakeMinimalT1Weights();
    weights.mutable_smolgen_b();
    expect_rejection(weights, "smolgen_b");
  }
  {
    pblczero::Weights weights = MakeMinimalT1Weights();
    SetLayerF32Const(weights.mutable_ip_emb_preproc_w(), 16, 0.01f);
    expect_rejection(weights, "unexpected tensor for PE_MAP attention body");
  }
  {
    pblczero::Weights weights = MakeMinimalT1Weights();
    SetLayerF32Const(weights.mutable_ip_emb_ffn()->mutable_dense1_w(), 16,
                     0.01f);
    expect_rejection(weights, "unexpected tensor for PE_MAP attention body");
  }
  {
    pblczero::Weights weights = MakeMinimalT1Weights();
    SetLayerF32Const(weights.mutable_encoder(0)->mutable_mha()->mutable_rpe_q(),
                     16, 0.01f);
    expect_rejection(weights, "unexpected tensor for PE_MAP attention body");
  }
}

TEST(AttentionBodyValidatorTest, RejectsPostFoldOverflowAndNonFinite) {
  {
    pblczero::Weights raw = MakeMinimalT1Weights();
    SetLayerF32Const(raw.mutable_ip_emb_w(), 256 * 176, 1.0e30f);
    EXPECT_NO_THROW(ValidateAttentionBodyWeights(raw));
    MultiHeadWeights folded(raw);
    try {
      ValidateFoldedAttentionBodyWeights(folded);
      FAIL() << "Out-of-FP16-range folded weights should be rejected";
    } catch (const Exception& e) {
      EXPECT_NE(std::string(e.what()).find("exceeds FP16 range"),
                std::string::npos)
          << e.what();
    }
    WeightsFile net = MakeValidT1FormatNet();
    *net.mutable_weights() = raw;
    OptionsDict options;
    options.Set<int>("gpu", 999);
    try {
      MakeVulkanNetwork<fp16>(std::optional<WeightsFile>(net), options);
      FAIL() << "Overflow should be rejected before GPU init";
    } catch (const Exception& e) {
      EXPECT_NE(std::string(e.what()).find("exceeds FP16 range"),
                std::string::npos)
          << e.what();
      EXPECT_EQ(std::string(e.what()).find("Invalid GPU Id"), std::string::npos)
          << e.what();
    }
  }
  {
    MultiHeadWeights folded(MakeMinimalT1Weights());
    folded.ip_emb_w[3] = std::numeric_limits<float>::quiet_NaN();
    try {
      ValidateFoldedAttentionBodyWeights(folded);
      FAIL() << "Non-finite folded weight should be rejected";
    } catch (const Exception& e) {
      EXPECT_NE(std::string(e.what()).find("non-finite"), std::string::npos)
          << e.what();
    }
  }
  {
    MultiHeadWeights folded(MakeMinimalT1Weights());
    folded.encoder[0].ln2_gammas[3] = std::numeric_limits<float>::infinity();
    try {
      ValidateFoldedAttentionBodyWeights(folded);
      FAIL() << "Non-finite folded LN gamma should be rejected";
    } catch (const Exception& e) {
      EXPECT_NE(std::string(e.what()).find("non-finite"), std::string::npos)
          << e.what();
    }
  }
  {
    MultiHeadWeights folded(MakeMinimalT1Weights());
    folded.smolgen_w[7] = 70000.0f;
    try {
      ValidateFoldedAttentionBodyWeights(folded);
      FAIL() << "Out-of-range folded smolgen weight should be rejected";
    } catch (const Exception& e) {
      EXPECT_NE(std::string(e.what()).find("exceeds FP16 range"),
                std::string::npos)
          << e.what();
    }
  }
}

TEST(AttentionBodyFormatTest, RejectsUnsupportedFormats) {
  const auto expect_format_error = [](WeightsFile net,
                                      const std::string& needle) {
    OptionsDict options;
    options.Set<int>("gpu", 999);
    try {
      MakeVulkanNetwork<fp16>(std::optional<WeightsFile>(net), options);
      FAIL() << "Expected format rejection: " << needle;
    } catch (const Exception& e) {
      EXPECT_NE(std::string(e.what()).find(needle), std::string::npos)
          << e.what();
      EXPECT_EQ(std::string(e.what()).find("Invalid GPU Id"), std::string::npos)
          << e.what();
    }
  };
  {
    WeightsFile net = MakeValidT1FormatNet();
    *net.mutable_weights() = MakeMinimalT1Weights();
    net.mutable_format()->mutable_network_format()->set_default_activation(
        pblczero::NetworkFormat::DEFAULT_ACTIVATION_RELU);
    expect_format_error(net, "DEFAULT_ACTIVATION_MISH");
  }
  {
    WeightsFile net = MakeValidT1FormatNet();
    *net.mutable_weights() = MakeMinimalT1Weights();
    net.mutable_format()->mutable_network_format()->set_input_embedding(
        pblczero::NetworkFormat::INPUT_EMBEDDING_NONE);
    expect_format_error(net, "INPUT_EMBEDDING_PE_MAP");
  }
  {
    WeightsFile net = MakeValidT1FormatNet();
    *net.mutable_weights() = MakeMinimalT1Weights();
    net.mutable_format()->mutable_network_format()->set_ffn_activation(
        static_cast<pblczero::NetworkFormat::ActivationFunction>(99));
    expect_format_error(net, "not supported");
  }
  {
    WeightsFile net = MakeValidT1FormatNet();
    *net.mutable_weights() = MakeMinimalT1Weights();
    net.mutable_format()->mutable_network_format()->set_smolgen_activation(
        static_cast<pblczero::NetworkFormat::ActivationFunction>(99));
    expect_format_error(net, "not supported");
  }
  {
    WeightsFile net = MakeValidT1FormatNet();
    *net.mutable_weights() = MakeMinimalT1Weights();
    net.mutable_format()->mutable_network_format()->set_policy(
        pblczero::NetworkFormat::POLICY_CONVOLUTION);
    expect_format_error(net, "POLICY_ATTENTION");
  }
  {
    WeightsFile net = MakeValidT1FormatNet();
    *net.mutable_weights() = MakeMinimalT1Weights();
    net.mutable_format()->set_weights_encoding(pblczero::Format::UNKNOWN);
    expect_format_error(net, "Weight encoding");
  }
  {
    WeightsFile net = MakeValidT1FormatNet();
    *net.mutable_weights() = MakeMinimalT1Weights();
    net.mutable_format()->mutable_network_format()->set_network(
        pblczero::NetworkFormat::NETWORK_SE);
    expect_format_error(net, "not supported");
  }
}

TEST(AttentionBodyNetworkTest, SyntheticMinimalComputeFinite) {
  WeightsFile net = MakeValidT1FormatNet();
  *net.mutable_weights() = MakeMinimalT1Weights();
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

std::optional<WeightsFile> LoadT1TestWeights() {
  const char* path = std::getenv("VK_TEST_ATTENTION_BODY_WEIGHTS");
  if (path == nullptr || *path == '\0') return std::nullopt;
  return LoadWeightsFromFile(path);
}

TEST(AttentionBodyNetworkTest, RealWeightsValidate) {
  auto weights = LoadT1TestWeights();
  if (!weights) GTEST_SKIP() << "VK_TEST_ATTENTION_BODY_WEIGHTS not set";
  const auto nf = weights->format().network_format();
  EXPECT_EQ(nf.network(),
            pblczero::NetworkFormat::NETWORK_ATTENTIONBODY_WITH_HEADFORMAT);
  EXPECT_EQ(nf.policy(), pblczero::NetworkFormat::POLICY_ATTENTION);
  EXPECT_EQ(nf.input_embedding(),
            pblczero::NetworkFormat::INPUT_EMBEDDING_PE_MAP);
  EXPECT_EQ(nf.default_activation(),
            pblczero::NetworkFormat::DEFAULT_ACTIVATION_MISH);
  EXPECT_EQ(nf.ffn_activation(), pblczero::NetworkFormat::ACTIVATION_RELU_2);
  EXPECT_EQ(nf.smolgen_activation(), pblczero::NetworkFormat::ACTIVATION_SWISH);
  EXPECT_NO_THROW(ValidateAttentionBodyWeights(weights->weights()));
  MultiHeadWeights folded(weights->weights());
  EXPECT_NO_THROW(ValidateFoldedAttentionBodyWeights(folded));
  EXPECT_EQ(folded.encoder.size(), 10u);
  EXPECT_EQ(folded.encoder_head_count, 8);
  const AttentionBodyWeightBlob blob = PrepareAttentionBodyWeights(folded, kDefaultArenaRange, 64);
  EXPECT_EQ(blob.bytes_used, blob.bytes.size());
  EXPECT_GT(blob.bytes_used, 0u);
  EXPECT_LT(blob.bytes_used, kDefaultArenaRange);
}

TEST(AttentionBodyNetworkTest, ForkInt8Rejected) {
  const char* path = std::getenv("VK_TEST_ATTENTION_BODY_FORK_INT8_WEIGHTS");
  if (path == nullptr || *path == '\0') {
    GTEST_SKIP() << "VK_TEST_ATTENTION_BODY_FORK_INT8_WEIGHTS not set";
  }
  const WeightsFile weights = LoadWeightsFromFile(path);
  EXPECT_EQ(weights.format().network_format().policy(),
            pblczero::NetworkFormat::POLICY_ATTENTION);
  const auto is_int8 = [](const pblczero::Weights::Layer& layer) {
    return static_cast<int>(layer.encoding()) == 5;
  };
  const pblczero::Weights& raw = weights.weights();
  bool has_encoding5 = is_int8(raw.ip_emb_w()) || is_int8(raw.ip_emb_b()) ||
                       is_int8(raw.ip_mult_gate()) ||
                       is_int8(raw.ip_add_gate()) || is_int8(raw.smolgen_w()) ||
                       is_int8(raw.ip_pol_w()) || is_int8(raw.ip_pol_b()) ||
                       is_int8(raw.ip2_pol_w()) || is_int8(raw.ip2_pol_b()) ||
                       is_int8(raw.ip3_pol_w()) || is_int8(raw.ip3_pol_b()) ||
                       is_int8(raw.ip4_pol_w()) || is_int8(raw.ip_val_w()) ||
                       is_int8(raw.ip_val_b()) || is_int8(raw.ip1_val_w()) ||
                       is_int8(raw.ip1_val_b()) || is_int8(raw.ip2_val_w()) ||
                       is_int8(raw.ip2_val_b()) || is_int8(raw.ip_mov_w()) ||
                       is_int8(raw.ip_mov_b()) || is_int8(raw.ip1_mov_w()) ||
                       is_int8(raw.ip1_mov_b()) || is_int8(raw.ip2_mov_w()) ||
                       is_int8(raw.ip2_mov_b());
  for (const auto& enc : raw.encoder()) {
    const auto& mha = enc.mha();
    has_encoding5 = has_encoding5 || is_int8(mha.q_w()) || is_int8(mha.q_b()) ||
                    is_int8(mha.k_w()) || is_int8(mha.k_b()) ||
                    is_int8(mha.v_w()) || is_int8(mha.v_b()) ||
                    is_int8(mha.dense_w()) || is_int8(mha.dense_b()) ||
                    is_int8(enc.ln1_gammas()) || is_int8(enc.ln1_betas()) ||
                    is_int8(enc.ln2_gammas()) || is_int8(enc.ln2_betas());
    const auto& ffn = enc.ffn();
    has_encoding5 = has_encoding5 || is_int8(ffn.dense1_w()) ||
                    is_int8(ffn.dense1_b()) || is_int8(ffn.dense2_w()) ||
                    is_int8(ffn.dense2_b());
    if (mha.has_smolgen()) {
      const auto& smol = mha.smolgen();
      has_encoding5 = has_encoding5 || is_int8(smol.compress()) ||
                      is_int8(smol.dense1_w()) || is_int8(smol.dense1_b()) ||
                      is_int8(smol.ln1_gammas()) || is_int8(smol.ln1_betas()) ||
                      is_int8(smol.dense2_w()) || is_int8(smol.dense2_b()) ||
                      is_int8(smol.ln2_gammas()) || is_int8(smol.ln2_betas());
    }
  }
  EXPECT_TRUE(has_encoding5)
      << "Fork AttentionBody INT8 file has no encoding=5 layer to reject";
  bool raw_rejected = false;
  try {
    ValidateAttentionBodyWeights(weights.weights());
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
      << "Fork AttentionBody INT8 weights were not rejected by ValidateAttentionBodyWeights";
  OptionsDict options;
  options.Set<int>("gpu", 999);
  try {
    MakeVulkanNetwork<fp16>(std::optional<WeightsFile>(weights), options);
    FAIL() << "Fork INT8 AttentionBody net should be rejected";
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

TEST(AttentionBodyNetworkTest, MemoryBudgetAtBatch256) {
  auto weights = LoadT1TestWeights();
  if (!weights) GTEST_SKIP() << "VK_TEST_ATTENTION_BODY_WEIGHTS not set";
  OptionsDict options;
  options.Set<int>("max_batch", 256);
  options.Set<int>("min_batch", 1);
  options.Set<int>("opt_batch", 1);
  options.Set<bool>("debug_checks", true);
  auto network = MakeVulkanNetwork<fp16>(weights, options);
  auto* vk_network = dynamic_cast<VulkanNetwork<fp16>*>(network.get());
  ASSERT_NE(vk_network, nullptr);
  const VulkanMemoryBudget budget = vk_network->GetMemoryBudget();
  constexpr uint64_t limit = (uint64_t{1} << 30) - 64;
  std::cout << "ATTENTION_BODY_B256_BUDGET weights_bytes=" << budget.weights_bytes
            << " activations_bytes=" << budget.activations_bytes
            << " io_bytes=" << budget.io_bytes
            << " total_bytes=" << budget.Total() << " limit=" << limit << "\n";
  EXPECT_GT(budget.weights_bytes, 0u);
  EXPECT_GT(budget.activations_bytes, 0u);
  EXPECT_GT(budget.io_bytes, 0u);
  EXPECT_LT(budget.Total(), limit);
  auto computation = network->NewComputation();
  InputPlanes planes(kInputPlanes);
  for (auto& plane : planes) {
    plane.mask = 0;
    plane.value = 0.0f;
  }
  planes[0].mask = 0x000000000000ffffULL;
  planes[0].value = 1.0f;
  computation->AddInput(InputPlanes(planes));
  computation->ComputeBlocking();
  ASSERT_TRUE(std::isfinite(computation->GetQVal(0)));
  ASSERT_TRUE(std::isfinite(computation->GetDVal(0)));
  ASSERT_TRUE(std::isfinite(computation->GetMVal(0)));
}

TEST(AttentionBodyNetworkTest, OptionsRejectedAndAllRead) {
  auto weights = LoadT1TestWeights();
  if (!weights) GTEST_SKIP() << "VK_TEST_ATTENTION_BODY_WEIGHTS not set";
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
  {
    OptionsDict auto_sg;
    auto_sg.Set<int>("max_batch", 4);
    auto_sg.Set<int>("min_batch", 1);
    auto_sg.Set<int>("opt_batch", 1);
    auto network = MakeVulkanNetwork<fp16>(weights, auto_sg);
    ASSERT_NE(network.get(), nullptr);
    VulkanNetwork<fp16>* vk_network = static_cast<VulkanNetwork<fp16>*>(network.get());
    EXPECT_TRUE(IsSupportedSubgroupSize(vk_network->SubgroupSize()));
    VulkanContext& context = VulkanContext::Get(0);
    const Device& device = context.DeviceInfo();
    const bool fixed_16 =
        device.MinSubgroupSize() == 16 && device.MaxSubgroupSize() == 16;
    const bool pin_16 =
        device.HasSubgroupSizeControl() &&
        (device.RequiredSubgroupSizeStages() & VK_SHADER_STAGE_COMPUTE_BIT) !=
            0 &&
        device.MinSubgroupSize() <= 16 && 16 <= device.MaxSubgroupSize();
    const bool subgroups_fit =
        device.MaxComputeWorkgroupSubgroups() == 0 ||
        16u * device.MaxComputeWorkgroupSubgroups() >= 128u;
    if ((fixed_16 || pin_16) && subgroups_fit) {
      EXPECT_EQ(vk_network->SubgroupSize(), 16u);
    }
    EXPECT_NO_THROW(auto_sg.CheckAllOptionsRead("vulkan"));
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

TEST(AttentionBodyNetworkTest, AddInputBoundsAndComputeFinite) {
  auto weights = LoadT1TestWeights();
  if (!weights) GTEST_SKIP() << "VK_TEST_ATTENTION_BODY_WEIGHTS not set";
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
  for (int i = 0; i < 5; ++i) {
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
