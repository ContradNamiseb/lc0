/*
  This file is part of Leela Chess Zero.
  Copyright (C) 2026 The LCZero Authors

  Leela Chess Zero is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.
*/

#pragma once

#include <cstdint>
#include <vector>

#include <sycl/sycl.hpp>
#if defined(__INTEL_LLVM_COMPILER) && !defined(USE_CUBLAS) && \
    !defined(USE_HIPBLAS)
#include <sycl/ext/intel/esimd.hpp>
#define SYCL_ESIMD_DP4A_AVAILABLE 1
#else
#define SYCL_ESIMD_DP4A_AVAILABLE 0
#endif

#include "neural/backends/shared/activation.h"
#include "utils/exception.h"

namespace lczero {
namespace sycldnn_backend {
namespace esimd_dp4a {

#if SYCL_ESIMD_DP4A_AVAILABLE
namespace esimd = sycl::ext::intel::esimd;

static constexpr int kBorderIdx[36] = {
    0,  1,  2,  3,  4,  5,  6,  7,  8,  9,
    10, 19, 20, 29, 30, 39, 40, 49, 50, 59,
    60, 69, 70, 79, 80, 89,
    90, 91, 92, 93, 94, 95, 96, 97, 98, 99};

template <int N>
ESIMD_INLINE esimd::simd<int32_t, N> dp4a_s8s8(esimd::simd<int32_t, N> acc,
                                               esimd::simd<int32_t, N> a_s8,
                                               esimd::simd<int32_t, N> b_s8) {
#if defined(__SYCL_DEVICE_ONLY__)
  return __esimd_ssdp4a<int32_t, int32_t, int32_t, int32_t, N>(
      acc.data(), a_s8.data(), b_s8.data());
#else
  return acc;
#endif
}

template <ActivationFunction kAct>
ESIMD_INLINE esimd::simd<float, 16> activate16(esimd::simd<float, 16> x) {
  if constexpr (kAct == ACTIVATION_RELU) {
    return esimd::max<float>(x, 0.0f);
  } else if constexpr (kAct == ACTIVATION_MISH) {
    esimd::simd<float, 16> ax = esimd::abs<float>(x);
    esimd::simd<float, 16> sp =
        esimd::max<float>(x, 0.0f) +
        esimd::log<float>(1.0f + esimd::exp<float>(-ax));
    esimd::simd<float, 16> e2 = esimd::exp<float>(-2.0f * sp);
    return x * ((1.0f - e2) / (1.0f + e2));
  } else {
    return x;
  }
}
#endif  // SYCL_ESIMD_DP4A_AVAILABLE

// Pack OIHW int8 weights [C, C, 3, 3] -> [C/32, C/4, 9, 2, 16] int32_t
// (each int32_t packs 4 consecutive input channels for one output channel).
inline std::vector<int32_t> packWeightsB16OC32(const std::vector<int8_t>& w_oihw,
                                               int C) {
  const int k4_count = C / 4;
  const int n_oc_blks = C / 32;
  std::vector<int32_t> out(
      static_cast<size_t>(n_oc_blks) * k4_count * 9 * 2 * 16, 0);
  for (int ob = 0; ob < n_oc_blks; ++ob) {
    for (int k4 = 0; k4 < k4_count; ++k4) {
      for (int tap = 0; tap < 9; ++tap) {
        for (int s = 0; s < 2; ++s) {
          for (int l = 0; l < 16; ++l) {
            const int co = ob * 32 + s * 16 + l;
            uint32_t packed = 0;
            for (int i = 0; i < 4; ++i) {
              const int ci = k4 * 4 + i;
              const int8_t val =
                  w_oihw[(static_cast<size_t>(co) * C + ci) * 9 + tap];
              packed |=
                  (static_cast<uint32_t>(static_cast<uint8_t>(val)) << (8 * i));
            }
            const size_t idx =
                (((((static_cast<size_t>(ob) * k4_count + k4) * 9 + tap) * 2 +
                   s) *
                  16) +
                 l);
            out[idx] = static_cast<int32_t>(packed);
          }
        }
      }
    }
  }
  return out;
}

// Coalesced NHWC DataType [N, 64, C] -> padded B16 s8 [B16, 100, C/4, 16]
// Uses 2-3 KB SLM transpose so global reads are coalesced along C and global
// writes are 100% coalesced 64-byte cache lines along board lane bl=0..15.
#if SYCL_ESIMD_DP4A_AVAILABLE
template <typename DataType>
void launchQuantizeNhwcToB16(int32_t* dst_b16, const DataType* src_nhwc, int N,
                             int C, float inv_scale, int zp, int32_t pad_i32,
                             sycl::queue& q) {
  const int k4_count = C >> 2;
  const int B16 = (N + 15) >> 4;
  const float fzp = static_cast<float>(zp);
  // 1 workgroup per (b16, pix=0..63), 64 threads = 4x16.
  q.submit([&](sycl::handler& cgh) {
    // Padded [k4_count][17] avoids 16-way SLM bank conflicts on transpose.
    sycl::local_accessor<int32_t, 1> smem(
        sycl::range<1>(static_cast<size_t>(k4_count) * 17), cgh);
    cgh.parallel_for(
        sycl::nd_range<3>(sycl::range<3>(B16, 64, 64),
                          sycl::range<3>(1, 1, 64)),
        [=](sycl::nd_item<3> item) {
          const int b16 = static_cast<int>(item.get_group(0));
          const int pix = static_cast<int>(item.get_group(1));
          const int tid = static_cast<int>(item.get_local_id(2));  // 0..63
          const int y = pix >> 3;
          const int x = pix & 7;

          // 1. Coalesced read across k4 for each board bl=0..15.
          // Split 64 threads as 4 boards x 16 k4 lanes (4 iterations cover 16 boards).
          const int sub_b = tid >> 4;   // 0..3
          const int sub_k = tid & 15;   // 0..15
          for (int bg = 0; bg < 16; bg += 4) {
            const int bl = bg + sub_b;
            const int n = b16 * 16 + bl;
            for (int k4 = sub_k; k4 < k4_count; k4 += 16) {
              int32_t pk = pad_i32;
              if (n < N) {
                const size_t src_base =
                    (static_cast<size_t>(n) * 64 + pix) * C + (k4 << 2);
                uint32_t u = 0;
                if constexpr (std::is_same<DataType, sycl::half>::value) {
                  const sycl::half4 h4 =
                      reinterpret_cast<const sycl::half4*>(src_nhwc)[src_base >> 2];
                  const sycl::float4 qf = sycl::clamp(
                      sycl::rint(h4.convert<float>() * inv_scale + fzp),
                      sycl::float4(0.0f), sycl::float4(255.0f));
                  const sycl::uchar4 qu =
                      qf.convert<uint8_t>() ^ sycl::uchar4(0x80u);
                  u = sycl::bit_cast<uint32_t>(qu);
                } else {
                  const sycl::float4 f4 =
                      reinterpret_cast<const sycl::float4*>(src_nhwc)[src_base >> 2];
                  const sycl::float4 qf = sycl::clamp(
                      sycl::rint(f4 * inv_scale + fzp),
                      sycl::float4(0.0f), sycl::float4(255.0f));
                  const sycl::uchar4 qu =
                      qf.convert<uint8_t>() ^ sycl::uchar4(0x80u);
                  u = sycl::bit_cast<uint32_t>(qu);
                }
                pk = static_cast<int32_t>(u);
              }
              smem[k4 * 17 + bl] = pk;
            }
          }
          item.barrier(sycl::access::fence_space::local_space);

          // 2. Coalesced 64B store along bl=0..15 for each k4.
          const int bl = tid & 15;
          const int k_grp = tid >> 4;  // 0..3
          const size_t b16_base = static_cast<size_t>(b16) * 100 * k4_count;
          const int p100 = (y + 1) * 10 + (x + 1);
          const size_t dst_pix_base = (b16_base + static_cast<size_t>(p100) * k4_count) * 16 + bl;
          for (int k4 = k_grp; k4 < k4_count; k4 += 4) {
            dst_b16[dst_pix_base + static_cast<size_t>(k4) * 16] =
                smem[k4 * 17 + bl];
          }

          // 3. Coalesced border fill (pix 0..35 each fill one border position).
          if (pix < 36) {
            const int bp = kBorderIdx[pix];
            const size_t b_base = (b16_base + static_cast<size_t>(bp) * k4_count) * 16 + bl;
            for (int k4 = k_grp; k4 < k4_count; k4 += 4) {
              dst_b16[b_base + static_cast<size_t>(k4) * 16] = pad_i32;
            }
          }
        });
  });
}

// Conv1 ESIMD B16xOC32: s8 padded B16 -> fused dequant + eff_bias + act +
// requant -> s8 padded B16 (including 36 border pixels).
template <int C, ActivationFunction kAct>
void launchConv1RequantB16(sycl::queue& q, int B16, const int32_t* act_in,
                           const int32_t* w_packed, const float* comb_scale,
                           const float* eff_bias, float out_inv_scale,
                           int out_zp, int32_t out_pad_i32,
                           int32_t* act_out_s8) {
  constexpr int K4 = C / 4;
  constexpr int N_OC_BLKS = C / 32;
  const float out_fzp = static_cast<float>(out_zp);
  sycl::range<3> global(B16, 64, N_OC_BLKS);
  q.submit([&](sycl::handler& h) {
    h.parallel_for(global, [=](sycl::item<3> it) SYCL_ESIMD_KERNEL {
      const int b16 = static_cast<int>(it.get_id(0));
      const int pix = static_cast<int>(it.get_id(1));
      const int ob = static_cast<int>(it.get_id(2));
      const int y = pix >> 3;
      const int x = pix & 7;

      esimd::simd<int32_t, 16> acc[16][2];
      #pragma unroll
      for (int b = 0; b < 16; ++b) {
        acc[b][0] = 0;
        acc[b][1] = 0;
      }

      const int32_t* in_base = act_in + static_cast<size_t>(b16) * (100 * K4 * 16);
      const int32_t* w_base = w_packed + static_cast<size_t>(ob) * (K4 * 9 * 2 * 16);

      for (int k4 = 0; k4 < K4; ++k4) {
        #pragma unroll
        for (int dy = 0; dy < 3; ++dy) {
          #pragma unroll
          for (int dx = 0; dx < 3; ++dx) {
            const int tap = dy * 3 + dx;
            const size_t a_off =
                ((static_cast<size_t>(y + dy) * 10 + (x + dx)) * K4 + k4) * 16;
            esimd::simd<int32_t, 16> a_vec =
                esimd::block_load<int32_t, 16>(in_base + a_off);

            const size_t w_off = (static_cast<size_t>(k4) * 9 + tap) * 32;
            esimd::simd<int32_t, 16> w0 =
                esimd::block_load<int32_t, 16>(w_base + w_off);
            esimd::simd<int32_t, 16> w1 =
                esimd::block_load<int32_t, 16>(w_base + w_off + 16);

            #pragma unroll
            for (int b = 0; b < 16; ++b) {
              esimd::simd<int32_t, 16> ab(static_cast<int32_t>(a_vec[b]));
              acc[b][0] = dp4a_s8s8<16>(acc[b][0], ab, w0);
              acc[b][1] = dp4a_s8s8<16>(acc[b][1], ab, w1);
            }
          }
        }
      }

      const int co_base = ob * 32;
      esimd::simd<float, 16> sc0 = esimd::block_load<float, 16>(comb_scale + co_base);
      esimd::simd<float, 16> sc1 = esimd::block_load<float, 16>(comb_scale + co_base + 16);
      esimd::simd<float, 16> bi0 = esimd::block_load<float, 16>(eff_bias + co_base);
      esimd::simd<float, 16> bi1 = esimd::block_load<float, 16>(eff_bias + co_base + 16);

      int32_t* out_base =
          act_out_s8 +
          (static_cast<size_t>(b16) * 100 + static_cast<size_t>(y + 1) * 10 +
           (x + 1)) *
              (K4 * 16);
      const int k4_base = ob * 8;

      // s = 0 (channels co_base + 0..15) -- #pragma unroll keeps acc[16][2] in GRFs!
      {
        esimd::simd<int32_t, 16> packed_k[4];
        #pragma unroll
        for (int b = 0; b < 16; ++b) {
          esimd::simd<float, 16> f =
              activate16<kAct>(esimd::convert<float>(acc[b][0]) * sc0 + bi0);
          esimd::simd<float, 16> qf =
              esimd::rnde<float>(f * out_inv_scale + out_fzp);
          qf = esimd::min<float>(esimd::max<float>(qf, 0.0f), 255.0f);
          esimd::simd<uint8_t, 16> q8 =
              esimd::convert<uint8_t>(esimd::convert<int32_t>(qf)) ^
              static_cast<uint8_t>(0x80u);
          auto q32 = q8.template bit_cast_view<int32_t>();
          packed_k[0][b] = q32[0];
          packed_k[1][b] = q32[1];
          packed_k[2][b] = q32[2];
          packed_k[3][b] = q32[3];
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          esimd::block_store<int32_t, 16>(
              out_base + static_cast<size_t>(k4_base + j) * 16, packed_k[j]);
        }
      }
      // s = 1 (channels co_base + 16..31)
      {
        esimd::simd<int32_t, 16> packed_k[4];
        #pragma unroll
        for (int b = 0; b < 16; ++b) {
          esimd::simd<float, 16> f =
              activate16<kAct>(esimd::convert<float>(acc[b][1]) * sc1 + bi1);
          esimd::simd<float, 16> qf =
              esimd::rnde<float>(f * out_inv_scale + out_fzp);
          qf = esimd::min<float>(esimd::max<float>(qf, 0.0f), 255.0f);
          esimd::simd<uint8_t, 16> q8 =
              esimd::convert<uint8_t>(esimd::convert<int32_t>(qf)) ^
              static_cast<uint8_t>(0x80u);
          auto q32 = q8.template bit_cast_view<int32_t>();
          packed_k[0][b] = q32[0];
          packed_k[1][b] = q32[1];
          packed_k[2][b] = q32[2];
          packed_k[3][b] = q32[3];
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          esimd::block_store<int32_t, 16>(
              out_base + static_cast<size_t>(k4_base + 4 + j) * 16, packed_k[j]);
        }
      }

      // Fill 36 border pixels (pixels 0..35 each fill one border position).
      if (pix < 36) {
        const int bp = kBorderIdx[pix];
        int32_t* b_out =
            act_out_s8 +
            (static_cast<size_t>(b16) * 100 + bp) * (K4 * 16) +
            static_cast<size_t>(k4_base) * 16;
        esimd::simd<int32_t, 16> pad_v(out_pad_i32);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          esimd::block_store<int32_t, 16>(b_out + j * 16, pad_v);
        }
      }
    });
  });
}

// Conv2 ESIMD B16xOC32: s8 padded B16 -> NHWC DataType [N, 64, C].
template <int C, typename DataType>
void launchConv2NhwcB16(sycl::queue& q, int N, int B16, const int32_t* act_in,
                        const int32_t* w_packed, const float* comb_scale,
                        const float* eff_bias, DataType* act_out_nhwc) {
  constexpr int K4 = C / 4;
  constexpr int N_OC_BLKS = C / 32;
  sycl::range<3> global(B16, 64, N_OC_BLKS);
  q.submit([&](sycl::handler& h) {
    h.parallel_for(global, [=](sycl::item<3> it) SYCL_ESIMD_KERNEL {
      const int b16 = static_cast<int>(it.get_id(0));
      const int pix = static_cast<int>(it.get_id(1));
      const int ob = static_cast<int>(it.get_id(2));
      const int y = pix >> 3;
      const int x = pix & 7;

      esimd::simd<int32_t, 16> acc[16][2];
      #pragma unroll
      for (int b = 0; b < 16; ++b) {
        acc[b][0] = 0;
        acc[b][1] = 0;
      }

      const int32_t* in_base = act_in + static_cast<size_t>(b16) * (100 * K4 * 16);
      const int32_t* w_base = w_packed + static_cast<size_t>(ob) * (K4 * 9 * 2 * 16);

      for (int k4 = 0; k4 < K4; ++k4) {
        #pragma unroll
        for (int dy = 0; dy < 3; ++dy) {
          #pragma unroll
          for (int dx = 0; dx < 3; ++dx) {
            const int tap = dy * 3 + dx;
            const size_t a_off =
                ((static_cast<size_t>(y + dy) * 10 + (x + dx)) * K4 + k4) * 16;
            esimd::simd<int32_t, 16> a_vec =
                esimd::block_load<int32_t, 16>(in_base + a_off);

            const size_t w_off = (static_cast<size_t>(k4) * 9 + tap) * 32;
            esimd::simd<int32_t, 16> w0 =
                esimd::block_load<int32_t, 16>(w_base + w_off);
            esimd::simd<int32_t, 16> w1 =
                esimd::block_load<int32_t, 16>(w_base + w_off + 16);

            #pragma unroll
            for (int b = 0; b < 16; ++b) {
              esimd::simd<int32_t, 16> ab(static_cast<int32_t>(a_vec[b]));
              acc[b][0] = dp4a_s8s8<16>(acc[b][0], ab, w0);
              acc[b][1] = dp4a_s8s8<16>(acc[b][1], ab, w1);
            }
          }
        }
      }

      const int co_base = ob * 32;
      esimd::simd<float, 16> sc0 = esimd::block_load<float, 16>(comb_scale + co_base);
      esimd::simd<float, 16> sc1 = esimd::block_load<float, 16>(comb_scale + co_base + 16);
      esimd::simd<float, 16> bi0 = esimd::block_load<float, 16>(eff_bias + co_base);
      esimd::simd<float, 16> bi1 = esimd::block_load<float, 16>(eff_bias + co_base + 16);

      // Static #pragma unroll keeps acc[16][2] 100% GRF-resident (no spill!).
      #pragma unroll
      for (int b = 0; b < 16; ++b) {
        if (b16 * 16 + b < N) {
          DataType* dst = act_out_nhwc +
                          ((static_cast<size_t>(b16 * 16 + b) * 64 + pix) * C +
                           co_base);
          esimd::simd<float, 16> f0 = esimd::convert<float>(acc[b][0]) * sc0 + bi0;
          esimd::simd<float, 16> f1 = esimd::convert<float>(acc[b][1]) * sc1 + bi1;
          if constexpr (std::is_same<DataType, sycl::half>::value) {
            esimd::block_store<sycl::half, 16>(dst, esimd::convert<sycl::half>(f0));
            esimd::block_store<sycl::half, 16>(dst + 16, esimd::convert<sycl::half>(f1));
          } else {
            esimd::block_store<float, 16>(dst, f0);
            esimd::block_store<float, 16>(dst + 16, f1);
          }
        }
      }
    });
  });
}
#else
template <typename DataType>
void launchQuantizeNhwcToB16(int32_t*, const DataType*, int, int, float, int,
                             int32_t, sycl::queue&) {
  throw Exception("SYCL ESIMD DP4A kernels require Intel LLVM SYCL compiler.");
}

template <int C, ActivationFunction kAct>
void launchConv1RequantB16(sycl::queue&, int, const int32_t*, const int32_t*,
                           const float*, const float*, float, int, int32_t,
                           int32_t*) {
  throw Exception("SYCL ESIMD DP4A kernels require Intel LLVM SYCL compiler.");
}

template <int C, typename DataType>
void launchConv2NhwcB16(sycl::queue&, int, int, const int32_t*, const int32_t*,
                        const float*, const float*, DataType*) {
  throw Exception("SYCL ESIMD DP4A kernels require Intel LLVM SYCL compiler.");
}
#endif  // SYCL_ESIMD_DP4A_AVAILABLE

}  // namespace esimd_dp4a
}  // namespace sycldnn_backend
}  // namespace lczero
