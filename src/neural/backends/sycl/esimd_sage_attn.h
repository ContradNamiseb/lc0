/*
  This file is part of Leela Chess Zero.
  Copyright (C) 2026 The LCZero Authors

  Leela Chess is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.
*/

#pragma once

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

#include <cstdint>
#include <type_traits>

namespace lczero {
namespace sycldnn_backend {
namespace esimd_sage {

namespace esimd = sycl::ext::intel::esimd;

template <int N>
ESIMD_INLINE esimd::simd<int32_t, N> dp4a_s8s8(esimd::simd<int32_t, N> acc,
                                               esimd::simd<int32_t, N> a_s8,
                                               esimd::simd<int32_t, N> b_s8) {
#if defined(__SYCL_DEVICE_ONLY__)
  return __esimd_ssdp4a<int32_t, int32_t, int32_t, int32_t, N>(
      acc.data(), a_s8.data(), b_s8.data());
#else
  (void)a_s8;
  (void)b_s8;
  return acc;
#endif
}

ESIMD_INLINE float hsum64(esimd::simd<float, 64> v) {
  esimd::simd<float, 32> v32 = v.select<32, 1>(0) + v.select<32, 1>(32);
  esimd::simd<float, 16> v16 = v32.select<16, 1>(0) + v32.select<16, 1>(16);
  esimd::simd<float, 8> v8 = v16.select<8, 1>(0) + v16.select<8, 1>(8);
  esimd::simd<float, 4> v4 = v8.select<4, 1>(0) + v8.select<4, 1>(4);
  return (v4[0] + v4[1]) + (v4[2] + v4[3]);
}

template <typename T>
ESIMD_INLINE esimd::simd<uint32_t, 32> quant_v_row_u32(
    esimd::simd<T, 32> raw, esimd::simd<float, 32> inv_v) {
  esimd::simd<float, 32> vr =
      esimd::rnde<float>(esimd::convert<float>(raw) * inv_v);
  vr = esimd::min<float>(esimd::max<float>(vr, -127.0f), 127.0f);
  return esimd::convert<uint32_t>(esimd::convert<int32_t>(vr) & 255);
}

// Hardware DP4A ESIMD SageAttention for D=32 MHA blocks (seq=64).
// 8 ESIMD work-items per (batch n, head h); each work-item owns 8 tokens
// and executes native 16-wide __esimd_ssdp4a for both QK^T and P*V, plus
// optional fused static uint8 quantization directly into int8_act_buf.
template <typename T>
void launchSageAttnD32(int N, int H, const T* q_ptr, const T* k_ptr,
                       const T* v_ptr, const T* bias_ptr, T* out_fp,
                       uint8_t* out_u8, float out_inv_scale, float out_zp,
                       float scale, sycl::queue& sycl_queue) {
  // SLM byte offsets (12,288 B = 12 KB exact, all 32-byte aligned):
  constexpr uint32_t kOffQ     = 0u;      // Q_i8[64][8]   int32  (2,048 B)
  constexpr uint32_t kOffK     = 2048u;   // K_i8[8][64]   int32  (2,048 B)
  constexpr uint32_t kOffQSc   = 4096u;   // q_scale[64]   float  (  256 B)
  constexpr uint32_t kOffKSc   = 4352u;   // k_scale[64]   float  (  256 B)
  constexpr uint32_t kOffPart  = 4608u;   // part[8][32]   float  (1,024 B)
  constexpr uint32_t kOffKMean = 5632u;   // k_mean[32]    float  (  128 B)
  constexpr uint32_t kOffP     = 5760u;   // P_i8[64][16]  int32  (4,096 B)
  constexpr uint32_t kOffPSc   = 9856u;   // p_scale[64]   float  (  256 B)
  constexpr uint32_t kOffV     = 10112u;  // V_i8[16][32]  int32  (2,048 B)
  constexpr uint32_t kOffVSc   = 12160u;  // v_scale[32]   float  (  128 B)

  sycl_queue.submit([&](sycl::handler& cgh) {
    cgh.parallel_for(
        sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(N) * 8u,
                                         static_cast<size_t>(H)),
                          sycl::range<2>(8u, 1u)),
        [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
          esimd::slm_init<12288u>();

          const uint32_t n = static_cast<uint32_t>(item.get_group(0));
          const uint32_t h = static_cast<uint32_t>(item.get_group(1));
          const uint32_t ty = static_cast<uint32_t>(item.get_local_id(0));
          const uint32_t r0 = ty << 3;
          const uint32_t HD = static_cast<uint32_t>(H) * 32u;
          const uint32_t b = n * static_cast<uint32_t>(H) + h;
          const size_t head_base =
              static_cast<size_t>(n * 64u + r0) * HD + h * 32u;

          // =================================================================
          // Phase 1A: Load & dynamically quantize Q [8 rows x 32] -> SLM Q_i8
          // =================================================================
          {
            esimd::simd<float, 8> q_sc_vec;
            #pragma unroll
            for (uint32_t r = 0u; r < 8u; ++r) {
              esimd::simd<float, 32> qf = esimd::convert<float>(
                  esimd::block_load<T, 32>(q_ptr + head_base +
                                           static_cast<size_t>(r) * HD));
              const float mx = esimd::hmax<float>(esimd::abs(qf));
              const float q_sc = (mx > 1e-6f ? mx : 1e-6f) * (1.0f / 127.0f);
              const float q_inv = 1.0f / q_sc;
              q_sc_vec[r] = q_sc * scale;
              esimd::simd<float, 32> qr = esimd::rnde<float>(qf * q_inv);
              qr = esimd::min<float>(esimd::max<float>(qr, -127.0f), 127.0f);
              esimd::simd<int8_t, 32> q8 =
                  esimd::convert<int8_t>(esimd::convert<int32_t>(qr));
              esimd::simd<int32_t, 8> qp =
                  q8.template bit_cast_view<int32_t>();
              esimd::slm_block_store<int32_t, 8>(kOffQ + (r0 + r) * 32u, qp);
            }
            esimd::slm_block_store<float, 8>(kOffQSc + ty * 32u, q_sc_vec);
          }

          // =================================================================
          // Phase 1B: Load K, compute mean(K), smooth & quantize -> SLM K_i8
          // =================================================================
          {
            esimd::simd<T, 32> k_raw[8];
            esimd::simd<float, 32> ksum = 0.0f;
            #pragma unroll
            for (uint32_t r = 0u; r < 8u; ++r) {
              k_raw[r] = esimd::block_load<T, 32>(
                  k_ptr + head_base + static_cast<size_t>(r) * HD);
              ksum += esimd::convert<float>(k_raw[r]);
            }
            esimd::slm_block_store<float, 32>(kOffPart + ty * 128u, ksum);
            esimd::barrier();

            if (ty == 0u) {
              esimd::simd<float, 32> tot = 0.0f;
              #pragma unroll
              for (uint32_t w = 0u; w < 8u; ++w) {
                tot += esimd::slm_block_load<float, 32>(kOffPart + w * 128u);
              }
              esimd::slm_block_store<float, 32>(kOffKMean, tot * (1.0f / 64.0f));
            }
            esimd::barrier();

            const esimd::simd<float, 32> km =
                esimd::slm_block_load<float, 32>(kOffKMean);
            esimd::simd<float, 8> k_sc_vec;
            esimd::simd<int32_t, 8> k_col[8];
            #pragma unroll
            for (uint32_t r = 0u; r < 8u; ++r) {
              esimd::simd<float, 32> kf = esimd::convert<float>(k_raw[r]) - km;
              const float mx = esimd::hmax<float>(esimd::abs(kf));
              const float k_sc = (mx > 1e-6f ? mx : 1e-6f) * (1.0f / 127.0f);
              const float k_inv = 1.0f / k_sc;
              k_sc_vec[r] = k_sc;
              esimd::simd<float, 32> kr = esimd::rnde<float>(kf * k_inv);
              kr = esimd::min<float>(esimd::max<float>(kr, -127.0f), 127.0f);
              esimd::simd<int8_t, 32> k8 =
                  esimd::convert<int8_t>(esimd::convert<int32_t>(kr));
              auto kp = k8.template bit_cast_view<int32_t>();
              #pragma unroll
              for (uint32_t k4 = 0u; k4 < 8u; ++k4) {
                k_col[k4][r] = kp[k4];
              }
            }
            esimd::slm_block_store<float, 8>(kOffKSc + ty * 32u, k_sc_vec);
            #pragma unroll
            for (uint32_t k4 = 0u; k4 < 8u; ++k4) {
              esimd::slm_block_store<int32_t, 8>(
                  kOffK + k4 * 256u + ty * 32u, k_col[k4]);
            }
          }
          esimd::barrier();

          // =================================================================
          // Phase 2: Hardware DP4A QK^T + SmolgenBias + Softmax -> SLM P_i8
          // =================================================================
          {
            const esimd::simd<float, 16> ksc0 =
                esimd::slm_block_load<float, 16>(kOffKSc + 0u);
            const esimd::simd<float, 16> ksc1 =
                esimd::slm_block_load<float, 16>(kOffKSc + 64u);
            const esimd::simd<float, 16> ksc2 =
                esimd::slm_block_load<float, 16>(kOffKSc + 128u);
            const esimd::simd<float, 16> ksc3 =
                esimd::slm_block_load<float, 16>(kOffKSc + 192u);
            const esimd::simd<float, 8> q_sc_vec =
                esimd::slm_block_load<float, 8>(kOffQSc + ty * 32u);
            const size_t bias_head = static_cast<size_t>(b) * 4096u;
            esimd::simd<float, 8> p_sc_vec;

            for (uint32_t r = 0u; r < 8u; ++r) {
              const uint32_t rr = r0 + r;
              const esimd::simd<int32_t, 8> q_row =
                  esimd::slm_block_load<int32_t, 8>(kOffQ + rr * 32u);
              esimd::simd<int32_t, 16> a0 = 0;
              esimd::simd<int32_t, 16> a1 = 0;
              esimd::simd<int32_t, 16> a2 = 0;
              esimd::simd<int32_t, 16> a3 = 0;

              #pragma unroll
              for (uint32_t k4 = 0u; k4 < 8u; ++k4) {
                const uint32_t kb = kOffK + k4 * 256u;
                const esimd::simd<int32_t, 16> qv(static_cast<int32_t>(q_row[k4]));
                a0 = dp4a_s8s8<16>(a0, qv, esimd::slm_block_load<int32_t, 16>(kb + 0u));
                a1 = dp4a_s8s8<16>(a1, qv, esimd::slm_block_load<int32_t, 16>(kb + 64u));
                a2 = dp4a_s8s8<16>(a2, qv, esimd::slm_block_load<int32_t, 16>(kb + 128u));
                a3 = dp4a_s8s8<16>(a3, qv, esimd::slm_block_load<int32_t, 16>(kb + 192u));
              }

              const float qs = q_sc_vec[r];
              esimd::simd<float, 64> s;
              s.select<16, 1>(0) = esimd::convert<float>(a0) * (qs * ksc0);
              s.select<16, 1>(16) = esimd::convert<float>(a1) * (qs * ksc1);
              s.select<16, 1>(32) = esimd::convert<float>(a2) * (qs * ksc2);
              s.select<16, 1>(48) = esimd::convert<float>(a3) * (qs * ksc3);
              if (bias_ptr != nullptr) {
                const size_t bo = bias_head + static_cast<size_t>(rr) * 64u;
                s.select<32, 1>(0) +=
                    esimd::convert<float>(esimd::block_load<T, 32>(bias_ptr + bo));
                s.select<32, 1>(32) += esimd::convert<float>(
                    esimd::block_load<T, 32>(bias_ptr + bo + 32u));
              }
              const float rmx = esimd::hmax<float>(s);
              const esimd::simd<float, 64> e = esimd::exp(s - rmx);
              const float rsum = hsum64(e);
              p_sc_vec[r] = 1.0f / (rsum * 127.0f);
              esimd::simd<float, 64> qpf = esimd::rnde<float>(e * 127.0f);
              qpf = esimd::min<float>(esimd::max<float>(qpf, 0.0f), 127.0f);
              esimd::simd<int8_t, 64> qp8 =
                  esimd::convert<int8_t>(esimd::convert<int32_t>(qpf));
              esimd::simd<int32_t, 16> qp32 =
                  qp8.template bit_cast_view<int32_t>();
              esimd::slm_block_store<int32_t, 16>(kOffP + rr * 64u, qp32);
            }
            esimd::slm_block_store<float, 8>(kOffPSc + ty * 32u, p_sc_vec);
          }

          // =================================================================
          // Phase 3: Load V [8 rows x 32], per-channel INT8 quantize -> SLM V_i8
          // =================================================================
          {
            esimd::simd<T, 32> v_raw[8];
            esimd::simd<float, 32> vmax = 0.0f;
            #pragma unroll
            for (uint32_t r = 0u; r < 8u; ++r) {
              v_raw[r] = esimd::block_load<T, 32>(
                  v_ptr + head_base + static_cast<size_t>(r) * HD);
              vmax = esimd::max<float>(vmax, esimd::abs(esimd::convert<float>(v_raw[r])));
            }
            esimd::slm_block_store<float, 32>(kOffPart + ty * 128u, vmax);
            esimd::barrier();

            if (ty == 0u) {
              esimd::simd<float, 32> mx = 0.0f;
              #pragma unroll
              for (uint32_t w = 0u; w < 8u; ++w) {
                mx = esimd::max<float>(
                    mx, esimd::slm_block_load<float, 32>(kOffPart + w * 128u));
              }
              esimd::slm_block_store<float, 32>(
                  kOffVSc, esimd::max<float>(mx, 1e-6f) * (1.0f / 127.0f));
            }
            esimd::barrier();

            const esimd::simd<float, 32> inv_v =
                1.0f / esimd::slm_block_load<float, 32>(kOffVSc);
            #pragma unroll
            for (uint32_t g = 0u; g < 2u; ++g) {
              const esimd::simd<uint32_t, 32> b0 =
                  quant_v_row_u32(v_raw[g * 4u + 0u], inv_v);
              const esimd::simd<uint32_t, 32> b1 =
                  quant_v_row_u32(v_raw[g * 4u + 1u], inv_v);
              const esimd::simd<uint32_t, 32> b2 =
                  quant_v_row_u32(v_raw[g * 4u + 2u], inv_v);
              const esimd::simd<uint32_t, 32> b3 =
                  quant_v_row_u32(v_raw[g * 4u + 3u], inv_v);
              const esimd::simd<uint32_t, 32> packed =
                  b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
              esimd::slm_block_store<uint32_t, 32>(
                  kOffV + (ty * 2u + g) * 128u, packed);
            }
          }
          esimd::barrier();

          // =================================================================
          // Phase 4: Hardware DP4A P*V -> fused static u8 or FP16/FP32 output
          // =================================================================
          {
            const esimd::simd<float, 16> vsc0 =
                esimd::slm_block_load<float, 16>(kOffVSc + 0u);
            const esimd::simd<float, 16> vsc1 =
                esimd::slm_block_load<float, 16>(kOffVSc + 64u);
            const esimd::simd<float, 8> p_sc_vec =
                esimd::slm_block_load<float, 8>(kOffPSc + ty * 32u);

            for (uint32_t r = 0u; r < 8u; ++r) {
              const uint32_t rr = r0 + r;
              const esimd::simd<int32_t, 16> p_row =
                  esimd::slm_block_load<int32_t, 16>(kOffP + rr * 64u);
              esimd::simd<int32_t, 16> o0 = 0;
              esimd::simd<int32_t, 16> o1 = 0;

              #pragma unroll
              for (uint32_t kk = 0u; kk < 16u; ++kk) {
                const uint32_t vb = kOffV + kk * 128u;
                const esimd::simd<int32_t, 16> pv(static_cast<int32_t>(p_row[kk]));
                o0 = dp4a_s8s8<16>(o0, pv, esimd::slm_block_load<int32_t, 16>(vb + 0u));
                o1 = dp4a_s8s8<16>(o1, pv, esimd::slm_block_load<int32_t, 16>(vb + 64u));
              }

              const float ps = p_sc_vec[r];
              esimd::simd<float, 32> val;
              val.select<16, 1>(0) = esimd::convert<float>(o0) * (ps * vsc0);
              val.select<16, 1>(16) = esimd::convert<float>(o1) * (ps * vsc1);
              const size_t dst_off = head_base + static_cast<size_t>(r) * HD;
              if (out_u8 != nullptr) {
                esimd::simd<float, 32> qf =
                    esimd::rnde<float>(val * out_inv_scale + out_zp);
                qf = esimd::min<float>(esimd::max<float>(qf, 0.0f), 255.0f);
                esimd::simd<uint8_t, 32> q8 =
                    esimd::convert<uint8_t>(esimd::convert<int32_t>(qf));
                esimd::block_store<uint8_t, 32>(out_u8 + dst_off, q8);
              } else {
                esimd::block_store<T, 32>(out_fp + dst_off,
                                          esimd::convert<T>(val));
              }
            }
          }
        });
  });
}

}  // namespace esimd_sage
}  // namespace sycldnn_backend
}  // namespace lczero
