/*
  This file is part of Leela Chess Zero.
  Copyright (C) 2026 The LCZero Authors

  This program is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.

  This program is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with Leela Chess.  If not, see <http://www.gnu.org/licenses/>.
*/

// Numerical parity for the SM 6.4 DP4A INT8 Winograd F(2x2,3x3) dynamic trunk
// conv (shaders/dp4a_winograd_f2.hlsl, Dp4aWinogradF2Layer): runs all three
// passes on this machine's real D3D12 adapter at production shapes (T74
// C=128 ReLU, N=2) and checks the GPU result against two independent CPU
// references written straight from the F(2x2,3x3) math:
//   (a) a CPU Winograd-dynamic simulation (transform -> per-point-per-tile
//       symmetric int8 quantize with runtime ceiling scales -> per-point
//       GEMM -> inverse + bias + act), which must match closely (only
//       HLSL-vs-CPU rounding of the quantizer may differ by an LSB or two);
//   (b) direct FP32 spatial convolution, which must match within the INT8
//       noise floor. A math/transcription bug in the shader misses both by
//       orders of magnitude more than the INT8 noise.

#include <d3d12.h>
#include <d3d12sdklayers.h>
#include <dxgi1_6.h>
#include <gtest/gtest.h>
#include <wrl/client.h>

#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include "neural/backends/directml/inputs_outputs.h"
#include "neural/backends/directml/layers.h"

namespace lczero {
namespace directml_backend {
namespace {

using Microsoft::WRL::ComPtr;

// Exact F(2x2,3x3) input transform, from the definition (not copied from
// any implementation under test).
void CpuInputTransform(const float d[4][4], float v[4][4]) {
  float e[4][4];
  for (int y = 0; y < 4; ++y) {
    e[y][0] = d[y][0] - d[y][2];
    e[y][1] = d[y][1] + d[y][2];
    e[y][2] = d[y][2] - d[y][1];
    e[y][3] = d[y][1] - d[y][3];
  }
  for (int b = 0; b < 4; ++b) {
    v[0][b] = e[0][b] - e[2][b];
    v[1][b] = e[1][b] + e[2][b];
    v[2][b] = e[2][b] - e[1][b];
    v[3][b] = e[1][b] - e[3][b];
  }
}

// Inverse: Y = A^T M A with A^T rows [1,1,1,0] / [0,1,-1,-1].
void CpuInverseTransform(const float m[4][4], float y[2][2]) {
  // At[x][a] rows.
  const float At[2][4] = {{1.0f, 1.0f, 1.0f, 0.0f}, {0.0f, 1.0f, -1.0f, -1.0f}};
  for (int x = 0; x < 2; ++x) {
    for (int yy = 0; yy < 2; ++yy) {
      float s = 0.0f;
      for (int a = 0; a < 4; ++a)
        for (int b = 0; b < 4; ++b) s += At[x][a] * m[a][b] * At[yy][b];
      y[x][yy] = s;
    }
  }
}

float CpuActivate(float x, bool mish) {
  if (!mish) return x > 0.0f ? x : 0.0f;
  float sp = (x > 0.0f ? x : 0.0f) + std::log(1.0f + std::exp(-std::fabs(x)));
  return x * std::tanh(sp);
}

// CPU Winograd-dynamic reference: transform -> per-(point,tile) ceiling
// quantize (banker's, like the loader) -> per-point GEMM (double
// accumulate) -> inverse + bias + act. Mirrors the shader contract.
std::vector<float> CpuWinoDynamicRef(int N, int C,
                                     const std::vector<float>& input /*NCHW*/,
                                     const std::vector<int8_t>& uq /*[16,C,C]*/,
                                     const std::vector<float>& wsc,
                                     const std::vector<float>& bias, bool mish,
                                     bool do_act) {
  const int T = 16;
  std::vector<float> out(N * C * 64, 0.0f);
  auto at = [&](int n, int c, int y, int x) -> float {
    return input[((n * C + c) * 8 + y) * 8 + x];
  };
  for (int n = 0; n < N; ++n) {
    for (int t = 0; t < T; ++t) {
      const int ti = t / 4, tj = t % 4;
      // Per output channel.
      for (int co = 0; co < C; ++co) {
        float Mp[4][4] = {};
        // GEMM over Cin with per-(point,tile) dynamic activation scales:
        // accumulate in double like a careful reference (shader uses int32).
        for (int p = 0; p < 16; ++p) {
          const int a = p / 4, b = p % 4;
          // Per-tile ceiling scale for this point.
          float amax = 0.0f;
          for (int ci = 0; ci < C; ++ci) {
            float dd[4][4];
            for (int y = 0; y < 4; ++y)
              for (int x = 0; x < 4; ++x) {
                int py = 2 * ti + y - 1, px = 2 * tj + x - 1;
                dd[y][x] = (py >= 0 && py < 8 && px >= 0 && px < 8)
                               ? at(n, ci, py, px)
                               : 0.0f;
              }
            float vv[4][4];
            CpuInputTransform(dd, vv);
            amax = std::max(amax, std::fabs(vv[a][b]));
          }
          const float sc = std::max(amax, 1e-6f) / 127.0f;
          double acc = 0.0;
          for (int ci = 0; ci < C; ++ci) {
            float dd[4][4];
            for (int y = 0; y < 4; ++y)
              for (int x = 0; x < 4; ++x) {
                int py = 2 * ti + y - 1, px = 2 * tj + x - 1;
                dd[y][x] = (py >= 0 && py < 8 && px >= 0 && px < 8)
                               ? at(n, ci, py, px)
                               : 0.0f;
              }
            float vv[4][4];
            CpuInputTransform(dd, vv);
            float v = vv[a][b];
            int q = static_cast<int>(std::nearbyint(v / sc));
            q = std::max(-127, std::min(127, q));
            const int8_t w8 = uq[(static_cast<size_t>(p) * C + co) * C + ci];
            acc += static_cast<double>(q) * static_cast<double>(w8);
          }
          Mp[a][b] = static_cast<float>(
              acc * static_cast<double>(sc) *
              static_cast<double>(wsc[static_cast<size_t>(p) * C + co]));
        }
        float y[2][2];
        CpuInverseTransform(Mp, y);
        for (int x = 0; x < 2; ++x)
          for (int yy = 0; yy < 2; ++yy) {
            float v = y[x][yy] + bias[co];
            if (do_act) v = CpuActivate(v, mish);
            out[((n * C + co) * 8 + (2 * ti + x)) * 8 + (2 * tj + yy)] = v;
          }
      }
    }
  }
  return out;
}

std::vector<float> CpuDirectConv3x3(
    int N, int C, const std::vector<float>& input,
    const std::vector<float>& weights /*[C,C,3,3]*/,
    const std::vector<float>& bias, bool mish, bool do_act) {
  std::vector<float> out(N * C * 64, 0.0f);
  for (int n = 0; n < N; ++n)
    for (int co = 0; co < C; ++co) {
      for (int y = 0; y < 8; ++y)
        for (int x = 0; x < 8; ++x) {
          double acc = bias[co];
          for (int ci = 0; ci < C; ++ci)
            for (int ky = 0; ky < 3; ++ky)
              for (int kx = 0; kx < 3; ++kx) {
                int iy = y + ky - 1, ix = x + kx - 1;
                float iv = (iy >= 0 && iy < 8 && ix >= 0 && ix < 8)
                               ? input[((n * C + ci) * 8 + iy) * 8 + ix]
                               : 0.0f;
                acc += static_cast<double>(iv) *
                       weights[((co * C + ci) * 3 + ky) * 3 + kx];
              }
          float v = static_cast<float>(acc);
          if (do_act) v = CpuActivate(v, mish);
          out[((n * C + co) * 8 + y) * 8 + x] = v;
        }
    }
  return out;
}

struct TestDevice {
  ComPtr<ID3D12Device> device;
  ComPtr<ID3D12CommandQueue> queue;
  ComPtr<ID3D12Fence> fence;
  uint64_t fence_value = 0;

  static bool TryCreate(TestDevice* out) {
    // Temporary diagnostics: D3D12 debug layer to catch silent API misuse.
    {
      ComPtr<ID3D12Debug> dbg;
      if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&dbg)))) {
        dbg->EnableDebugLayer();
      }
    }
    ComPtr<IDXGIFactory4> factory;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) return false;
    ComPtr<IDXGIAdapter1> adapter;
    bool found = false;
    for (UINT i = 0;
         factory->EnumAdapters1(i, &adapter) != DXGI_ERROR_NOT_FOUND; ++i) {
      DXGI_ADAPTER_DESC1 desc;
      adapter->GetDesc1(&desc);
      if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) continue;
      if (SUCCEEDED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_11_0,
                                      IID_PPV_ARGS(&out->device)))) {
        found = true;
        break;
      }
    }
    if (!found) return false;
    D3D12_COMMAND_QUEUE_DESC qdesc = {};
    qdesc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    out->device->CreateCommandQueue(&qdesc, IID_PPV_ARGS(&out->queue));
    out->device->CreateFence(0, D3D12_FENCE_FLAG_NONE,
                             IID_PPV_ARGS(&out->fence));
    return true;
  }

  void RunAndWait(ID3D12GraphicsCommandList* list) {
    ID3D12CommandList* lists[] = {list};
    queue->ExecuteCommandLists(1, lists);
    queue->Signal(fence.Get(), ++fence_value);
    while (fence->GetCompletedValue() < fence_value) {
    }
  }
};

void RunWinoCase(int C, bool mish, bool do_act, int kN = 2) {
  TestDevice dev;
  if (!TestDevice::TryCreate(&dev)) {
    GTEST_SKIP() << "No hardware D3D12 adapter available on this machine.";
  }
  std::mt19937 rng(1234 + C + (mish ? 1000 : 0) + (do_act ? 7 : 0) + kN);
  std::uniform_real_distribution<float> dval(-1.0f, 1.0f);
  std::uniform_real_distribution<float> wval(-0.2f, 0.2f);
  auto rvec = [&](size_t n, auto& d) {
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng);
    return v;
  };
  const auto input = rvec(kN * C * 64, dval);
  // Random spatial weights -> exact U transform in double (as the loader).
  auto w_spatial = rvec(C * C * 9, wval);
  const double G[4][3] = {
      {1, 0, 0}, {0.5, 0.5, 0.5}, {0.5, -0.5, 0.5}, {0, 0, 1}};
  std::vector<int8_t> uq(16 * C * C);
  std::vector<float> wsc(16 * C);
  for (int p = 0; p < 16; ++p) {
    const int a = p / 4, b = p % 4;
    for (int co = 0; co < C; ++co) {
      double mx = 0.0;
      for (int ci = 0; ci < C; ++ci) {
        double acc = 0.0;
        for (int e = 0; e < 3; ++e)
          for (int f = 0; f < 3; ++f)
            acc +=
                G[a][e] * w_spatial[((co * C + ci) * 3 + e) * 3 + f] * G[b][f];
        mx = std::max(mx, std::fabs(acc));
      }
      const float sc = static_cast<float>(std::max(mx / 127.0, 1e-9));
      wsc[p * C + co] = sc;
      for (int ci = 0; ci < C; ++ci) {
        double acc = 0.0;
        for (int e = 0; e < 3; ++e)
          for (int f = 0; f < 3; ++f)
            acc +=
                G[a][e] * w_spatial[((co * C + ci) * 3 + e) * 3 + f] * G[b][f];
        int q = static_cast<int>(std::nearbyint(acc / sc));
        q = std::max(-127, std::min(127, q));
        uq[(static_cast<size_t>(p) * C + co) * C + ci] = static_cast<int8_t>(q);
      }
    }
  }
  const auto bias = rvec(C, dval);
  // Scale/bias upload payload: float2 {w_scale, bias} per (p, co).
  std::vector<float> sb(16 * C * 2);
  for (int p = 0; p < 16; ++p)
    for (int co = 0; co < C; ++co) {
      sb[(static_cast<size_t>(p) * C + co) * 2 + 0] = wsc[p * C + co];
      sb[(static_cast<size_t>(p) * C + co) * 2 + 1] = bias[co];
    }

  Dp4aWinogradF2Layer layer(dev.device.Get(), static_cast<uint32_t>(C),
                            mish ? ACTIVATION_MISH : ACTIVATION_RELU);

  auto upload = [&](const void* data, size_t bytes) {
    auto buf =
        detail::CreateBuffer(dev.device.Get(), bytes, D3D12_HEAP_TYPE_UPLOAD,
                             D3D12_RESOURCE_STATE_GENERIC_READ);
    void* mapped = nullptr;
    buf->Map(0, nullptr, &mapped);
    std::memcpy(mapped, data, bytes);
    buf->Unmap(0, nullptr);
    return buf;
  };
  // V_q [16, N*16, C] int8, row_scales [N,16,16] fp32, M [16,N*16,C] int32.
  const size_t nt = static_cast<size_t>(kN) * 16u;
  auto vq_buf = detail::CreateBuffer(
      dev.device.Get(), 16u * nt * C, D3D12_HEAP_TYPE_DEFAULT,
      D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
      D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
  auto sc_buf = detail::CreateBuffer(
      dev.device.Get(), static_cast<size_t>(kN) * 256u * sizeof(float),
      D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
      D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
  auto m_buf = detail::CreateBuffer(
      dev.device.Get(), 16u * nt * C * sizeof(int32_t), D3D12_HEAP_TYPE_DEFAULT,
      D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
      D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
  auto out_buf = detail::CreateBuffer(
      dev.device.Get(), static_cast<size_t>(kN) * C * 64u * sizeof(float),
      D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
      D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
  auto readback_buf = detail::CreateBuffer(
      dev.device.Get(), static_cast<size_t>(kN) * C * 64u * sizeof(float),
      D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
  auto in_buf = upload(input.data(), input.size() * sizeof(float));
  // k4-major [16, K4, C] words, matching PackWinoF2ForDp4a in layers.cc:
  // the word for (point p, channel-group k4, output co) packs input
  // channels k4*4..k4*4+3 of uq row (p, co).
  const size_t k4n = static_cast<size_t>(C) / 4u;
  std::vector<uint32_t> uq_words(16u * k4n * static_cast<size_t>(C), 0u);
  for (int p = 0; p < 16; ++p) {
    for (size_t k4 = 0; k4 < k4n; ++k4) {
      for (int co = 0; co < C; ++co) {
        const int8_t* row =
            uq.data() + (static_cast<size_t>(p) * C + co) * C + k4 * 4u;
        uq_words[(static_cast<size_t>(p) * k4n + k4) * C + co] =
            static_cast<uint32_t>(static_cast<uint8_t>(row[0])) |
            (static_cast<uint32_t>(static_cast<uint8_t>(row[1])) << 8) |
            (static_cast<uint32_t>(static_cast<uint8_t>(row[2])) << 16) |
            (static_cast<uint32_t>(static_cast<uint8_t>(row[3])) << 24);
      }
    }
  }
  auto uq_buf = upload(uq_words.data(), uq_words.size() * sizeof(uint32_t));
  auto sb_buf = upload(sb.data(), sb.size() * sizeof(float));

  ComPtr<ID3D12CommandAllocator> allocator;
  ComPtr<ID3D12GraphicsCommandList> list;
  dev.device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT,
                                     IID_PPV_ARGS(&allocator));
  dev.device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT,
                                allocator.Get(), nullptr, IID_PPV_ARGS(&list));
  // Copy-path self-test (independent of compute): upload -> readback must
  // round-trip exactly. If this fails, the harness (not the shader) is broken.
  {
    auto copy_rb = detail::CreateBuffer(
        dev.device.Get(), input.size() * sizeof(float),
        D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
    list->CopyBufferRegion(copy_rb.Get(), 0, in_buf.Get(), 0,
                           input.size() * sizeof(float));
    list->Close();
    dev.RunAndWait(list.Get());
    float* cp = nullptr;
    copy_rb->Map(0, nullptr, reinterpret_cast<void**>(&cp));
    size_t bad = 0;
    for (size_t i = 0; i < input.size(); ++i)
      if (cp[i] != input[i]) ++bad;
    copy_rb->Unmap(0, nullptr);
    EXPECT_EQ(bad, 0u);
    allocator->Reset();
    dev.device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT,
                                  allocator.Get(), nullptr,
                                  IID_PPV_ARGS(&list));
  }
  if (do_act) {
    layer.RecordTransformQuantize(list.Get(), kN, DmlPtr(in_buf.Get(), 0),
                                  DmlPtr(vq_buf.Get(), 0),
                                  DmlPtr(sc_buf.Get(), 0));
    layer.RecordGemm(list.Get(), kN, DmlPtr(vq_buf.Get(), 0),
                     DmlPtr(uq_buf.Get(), 0), DmlPtr(m_buf.Get(), 0));
    layer.RecordInverseAct(list.Get(), kN, DmlPtr(m_buf.Get(), 0),
                           DmlPtr(sc_buf.Get(), 0), DmlPtr(sb_buf.Get(), 0),
                           DmlPtr(out_buf.Get(), 0));
  } else {
    layer.RecordTransformQuantize(list.Get(), kN, DmlPtr(in_buf.Get(), 0),
                                  DmlPtr(vq_buf.Get(), 0),
                                  DmlPtr(sc_buf.Get(), 0));
    layer.RecordGemm(list.Get(), kN, DmlPtr(vq_buf.Get(), 0),
                     DmlPtr(uq_buf.Get(), 0), DmlPtr(m_buf.Get(), 0));
    layer.RecordInverseBias(list.Get(), kN, DmlPtr(m_buf.Get(), 0),
                            DmlPtr(sc_buf.Get(), 0), DmlPtr(sb_buf.Get(), 0),
                            DmlPtr(out_buf.Get(), 0));
  }
  D3D12_RESOURCE_BARRIER barrier = {};
  barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
  barrier.Transition.pResource = out_buf.Get();
  barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
  barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
  barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
  list->ResourceBarrier(1, &barrier);
  list->CopyBufferRegion(readback_buf.Get(), 0, out_buf.Get(), 0,
                         static_cast<size_t>(kN) * C * 64u * sizeof(float));
  list->Close();
  dev.RunAndWait(list.Get());

  float* got = nullptr;
  readback_buf->Map(0, nullptr, reinterpret_cast<void**>(&got));

  const auto ref = CpuWinoDynamicRef(kN, C, input, uq, wsc, bias, mish, do_act);
  const auto spatial =
      CpuDirectConv3x3(kN, C, input, w_spatial, bias, mish, do_act);
  int bad_wino = 0;
  float max_wino = 0.0f;
  int bad_sp = 0;
  float max_sp = 0.0f, mean_sp = 0.0f;
  for (size_t i = 0; i < ref.size(); ++i) {
    float dw = std::fabs(got[i] - ref[i]);
    max_wino = std::max(max_wino, dw);
    if (dw > 0.1f) {
      if (bad_wino < 5)
        ADD_FAILURE() << "wino-ref mismatch at " << i << ": gpu=" << got[i]
                      << " cpu=" << ref[i];
      ++bad_wino;
    }
    float ds = std::fabs(got[i] - spatial[i]);
    max_sp = std::max(max_sp, ds);
    mean_sp += ds;
    if (ds > 3.0f) ++bad_sp;
  }
  mean_sp /= ref.size();
  readback_buf->Unmap(0, nullptr);
  EXPECT_EQ(bad_wino, 0) << "winograd-dynamic mismatches (max " << max_wino
                         << ")";
  // INT8 noise floor on O(1) signals; a math bug misses by far more.
  EXPECT_EQ(bad_sp, 0) << "vs-direct-conv outliers (max " << max_sp << ", mean "
                       << mean_sp << ")";
  EXPECT_LT(mean_sp, 0.1f);
}

TEST(WinoF2DirectML, Conv1ActMatchesCpuWinogradDynamic) {
  RunWinoCase(128, false, true);  // T74 ReLU conv1-style.
}

TEST(WinoF2DirectML, Conv2BiasMatchesCpuWinogradDynamic) {
  RunWinoCase(128, false, false);  // T74 ReLU conv2-style.
}

TEST(WinoF2DirectML, Conv1ActMish192MatchesCpuWinogradDynamic) {
  RunWinoCase(192, true, true);  // T79 Mish conv1-style.
}

TEST(WinoF2DirectML, Conv2BiasMish192MatchesCpuWinogradDynamic) {
  RunWinoCase(192, true, false);  // T79 Mish conv2-style.
}

TEST(WinoF2DirectML, Conv1ActBatch1MatchesCpuWinogradDynamic) {
  RunWinoCase(128, false, true, 1);  // Engine evals batch 1; N=1 coverage.
}

// Sanity: run the PROVEN Dp4aGemm dynamic-quant entry through this same
// harness (same buffers/command list/fence/readback pattern). If this
// writes and WinoF2 doesn't, the Winograd shader/root-sig/PSO is at fault;
// if this also writes nothing, the harness path itself is broken.
TEST(WinoF2DirectML, HarnessSanityDynRowQuant) {
  TestDevice dev;
  if (!TestDevice::TryCreate(&dev)) {
    GTEST_SKIP() << "No hardware D3D12 adapter available on this machine.";
  }
  const uint32_t M = 8, K = 64;
  std::vector<float> src(M * K, 0.5f);
  auto src_buf = detail::CreateBuffer(
      dev.device.Get(), src.size() * sizeof(float), D3D12_HEAP_TYPE_UPLOAD,
      D3D12_RESOURCE_STATE_GENERIC_READ);
  {
    void* mapped = nullptr;
    src_buf->Map(0, nullptr, &mapped);
    std::memcpy(mapped, src.data(), src.size() * sizeof(float));
    src_buf->Unmap(0, nullptr);
  }
  auto dst_buf = detail::CreateBuffer(
      dev.device.Get(), M * K / 4 * sizeof(uint32_t), D3D12_HEAP_TYPE_DEFAULT,
      D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
      D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
  auto sc_buf = detail::CreateBuffer(
      dev.device.Get(), M * sizeof(float), D3D12_HEAP_TYPE_DEFAULT,
      D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
      D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
  auto rb = detail::CreateBuffer(dev.device.Get(), M * K / 4 * sizeof(uint32_t),
                                 D3D12_HEAP_TYPE_READBACK,
                                 D3D12_RESOURCE_STATE_COPY_DEST);
  auto sc_rb = detail::CreateBuffer(dev.device.Get(), M * sizeof(float),
                                    D3D12_HEAP_TYPE_READBACK,
                                    D3D12_RESOURCE_STATE_COPY_DEST);
  Dp4aGemmLayer gemm(dev.device.Get(), ACTIVATION_NONE);
  ComPtr<ID3D12CommandAllocator> allocator;
  ComPtr<ID3D12GraphicsCommandList> list;
  dev.device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT,
                                     IID_PPV_ARGS(&allocator));
  dev.device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT,
                                allocator.Get(), nullptr, IID_PPV_ARGS(&list));
  gemm.RecordDynRowQuantize(list.Get(), M, K, DmlPtr(src_buf.Get(), 0),
                            DmlPtr(dst_buf.Get(), 0), DmlPtr(sc_buf.Get(), 0));
  D3D12_RESOURCE_BARRIER b[2] = {};
  ID3D12Resource* rs[2] = {dst_buf.Get(), sc_buf.Get()};
  for (int i = 0; i < 2; ++i) {
    b[i].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b[i].Transition.pResource = rs[i];
    b[i].Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    b[i].Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
    b[i].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
  }
  list->ResourceBarrier(2, b);
  list->CopyBufferRegion(rb.Get(), 0, dst_buf.Get(), 0, M * K / 4 * 4u);
  list->CopyBufferRegion(sc_rb.Get(), 0, sc_buf.Get(), 0, M * 4u);
  HRESULT close_hr = list->Close();
  EXPECT_EQ(close_hr, S_OK);
  dev.RunAndWait(list.Get());
  uint32_t* rq = nullptr;
  rb->Map(0, nullptr, reinterpret_cast<void**>(&rq));
  float* rs2 = nullptr;
  sc_rb->Map(0, nullptr, reinterpret_cast<void**>(&rs2));
  EXPECT_NE(rq[0], 0u);
  EXPECT_GT(rs2[0], 0.0f);
  rb->Unmap(0, nullptr);
  sc_rb->Unmap(0, nullptr);
}

int main(int argc, char** argv);
}  // namespace
}  // namespace directml_backend
}  // namespace lczero

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
