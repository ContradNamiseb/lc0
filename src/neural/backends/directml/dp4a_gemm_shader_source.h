#pragma once

// Generated verbatim from shaders/dp4a_gemm.hlsl by concatenating its
// exact bytes into a raw string literal -- do not hand-edit; edit the .hlsl
// file and regenerate. Compiled at runtime with DXC (cs_6_4).

namespace lczero {
namespace directml_backend {

inline constexpr char kDp4aGemmShaderSource[] = R"HLSL(
// SM 6.4 DP4A INT8 GEMM kernels for Transformer EncoderBlock projections
// (MHA QKV, MHA dense out-proj, FFN dense1+act+requant, FFN dense2).
//
// Activations are quantized to uint8 [0, 255] with scale/zp matching blas-int8,
// then shifted by -128 (XOR 0x80) into signed int8 [-128, 127] so all inner
// products use hardware dot4add_i8packed(s8, s8, s32). The (128 - zp) * sum(w)
// correction (plus optional layer bias) is folded once at load time into
// scale_bias[col] = {act_scale * w_scale[col], bias[col] + corr[col]}.
//
// Matrix shapes:
//   A_i8 : [M, K/4]   uint32 (4 packed s8 input channels per word)
//   W_i8 : [K/4, N]   uint32 (4 packed s8 K-channels per word, contiguous in N)
//   SB   : [N]        float2 {scale, folded_bias}
//   Out  : [M, N]     float  (Dp4aGemmFp32) or [M, N/4] uint32 (Dp4aGemmActRequantI8)
//
// Requires K % 32 == 0 and N % 4 == 0 (always true for transformer encoders).
// Uses RWByteAddressBuffer Load4/Store4 over D3D12 raw root UAVs.
//
// 64x64 workgroup tile ([numthreads(16, 8, 1)] = 128 threads, BK=32):
// each thread computes an 8x4 output register tile (32 int32 accumulators),
// with 1 Load4 of A and 1 Load4 of B per thread per K-step, broadcast SLM A
// reads, and zero-bank-conflict split SLM B reads.

float4 Activate4(float4 v) {
#if defined(ACT_RELU_2)
  float4 r = max(v, 0.0f);
  return r * r;
#elif defined(ACT_MISH)
  float4 sp = max(v, 0.0f) + log(1.0f + exp(-abs(v)));
  return v * tanh(sp);
#elif defined(ACT_SWISH)
  return v / (1.0f + exp(-v));
#elif defined(ACT_RELU)
  return max(v, 0.0f);
#else
  return v;
#endif
}

uint Pack4S8(float4 v, float inv_scale, uint zp) {
  int4 q = (int4)round(v * inv_scale + (float)zp);
  q = clamp(q, 0, 255);
  uint4 s = (uint4)(q ^ 128);
  return s.x | (s.y << 8) | (s.z << 16) | (s.w << 24);
}

// ===========================================================================
// Entry 1: Quantize FP32 [M, K] -> packed signed int8 [M, K/4] (uint32).
// Dispatch: (ceil(K4 / 64), M, 1)
// ===========================================================================
cbuffer QuantGemmParams : register(b0) {
  uint q_M;
  uint q_K4;
  float q_inv_scale;
  uint q_zp;
};

RWByteAddressBuffer q_src : register(u0);
RWByteAddressBuffer q_dst : register(u1);

[numthreads(64, 1, 1)]
void QuantizeFp32ToI8(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID) {
  const uint k4 = gid.x * 64u + tid.x;
  const uint m = gid.y;
  if (k4 >= q_K4 || m >= q_M) return;

  const uint idx = m * q_K4 + k4;
  const float4 x = asfloat(q_src.Load4(idx << 4));
  q_dst.Store(idx << 2, Pack4S8(x, q_inv_scale, q_zp));
}

// ===========================================================================
// Shared GEMM resources for Entry 2 (Fp32) & Entry 3 (ActRequantI8)
// ===========================================================================
cbuffer GemmParams : register(b0) {
  uint g_M;
  uint g_N;
  uint g_K4;
  float g_out_inv_scale;
  uint g_out_zp;
  uint g_pad0;
  uint g_pad1;
  uint g_pad2;
};

RWByteAddressBuffer g_a   : register(u0);
RWByteAddressBuffer g_w   : register(u1);
RWByteAddressBuffer g_sb  : register(u2);
RWByteAddressBuffer g_out : register(u3);

groupshared uint as_tile[8][65];
groupshared uint bs0[8][16];
groupshared uint bs1[8][16];
groupshared uint bs2[8][16];
groupshared uint bs3[8][16];

// ===========================================================================
// Entry 2: INT8 DP4A GEMM -> FP32 [M, N].
// Dispatch: (ceil(N / 64), ceil(M / 64), 1)
// ===========================================================================
[numthreads(16, 8, 1)]
void Dp4aGemmFp32(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID) {
  const uint tx = tid.x;
  const uint ty = tid.y;
  const uint flat_tid = (ty << 4) + tx;

  const uint m_base = gid.y << 6;
  const uint n_base = gid.x << 6;

  const uint a_row = flat_tid >> 1;
  const uint a_k4_off = (flat_tid & 1u) << 2;
  const uint a_gm = m_base + a_row;

  const uint b_kk = flat_tid >> 4;
  const uint b_ng = flat_tid & 15u;
  const uint b_gn = n_base + (b_ng << 2);

  const uint r0 = ty << 3;

  int4 acc0 = int4(0, 0, 0, 0);
  int4 acc1 = int4(0, 0, 0, 0);
  int4 acc2 = int4(0, 0, 0, 0);
  int4 acc3 = int4(0, 0, 0, 0);
  int4 acc4 = int4(0, 0, 0, 0);
  int4 acc5 = int4(0, 0, 0, 0);
  int4 acc6 = int4(0, 0, 0, 0);
  int4 acc7 = int4(0, 0, 0, 0);

  for (uint k4_base = 0u; k4_base < g_K4; k4_base += 8u) {
    uint4 a4 = uint4(0u, 0u, 0u, 0u);
    if (a_gm < g_M) {
      a4 = g_a.Load4((a_gm * g_K4 + k4_base + a_k4_off) << 2);
    }
    as_tile[a_k4_off + 0u][a_row] = a4.x;
    as_tile[a_k4_off + 1u][a_row] = a4.y;
    as_tile[a_k4_off + 2u][a_row] = a4.z;
    as_tile[a_k4_off + 3u][a_row] = a4.w;

    uint4 b4 = uint4(0u, 0u, 0u, 0u);
    if (b_gn < g_N) {
      b4 = g_w.Load4(((k4_base + b_kk) * g_N + b_gn) << 2);
    }
    bs0[b_kk][b_ng] = b4.x;
    bs1[b_kk][b_ng] = b4.y;
    bs2[b_kk][b_ng] = b4.z;
    bs3[b_kk][b_ng] = b4.w;

    GroupMemoryBarrierWithGroupSync();

    for (uint kk = 0u; kk < 8u; ++kk) {
      const uint b0 = bs0[kk][tx];
      const uint b1 = bs1[kk][tx];
      const uint b2 = bs2[kk][tx];
      const uint b3 = bs3[kk][tx];

      const uint av0 = as_tile[kk][r0 + 0u];
      acc0.x = dot4add_i8packed(av0, b0, acc0.x);
      acc0.y = dot4add_i8packed(av0, b1, acc0.y);
      acc0.z = dot4add_i8packed(av0, b2, acc0.z);
      acc0.w = dot4add_i8packed(av0, b3, acc0.w);

      const uint av1 = as_tile[kk][r0 + 1u];
      acc1.x = dot4add_i8packed(av1, b0, acc1.x);
      acc1.y = dot4add_i8packed(av1, b1, acc1.y);
      acc1.z = dot4add_i8packed(av1, b2, acc1.z);
      acc1.w = dot4add_i8packed(av1, b3, acc1.w);

      const uint av2 = as_tile[kk][r0 + 2u];
      acc2.x = dot4add_i8packed(av2, b0, acc2.x);
      acc2.y = dot4add_i8packed(av2, b1, acc2.y);
      acc2.z = dot4add_i8packed(av2, b2, acc2.z);
      acc2.w = dot4add_i8packed(av2, b3, acc2.w);

      const uint av3 = as_tile[kk][r0 + 3u];
      acc3.x = dot4add_i8packed(av3, b0, acc3.x);
      acc3.y = dot4add_i8packed(av3, b1, acc3.y);
      acc3.z = dot4add_i8packed(av3, b2, acc3.z);
      acc3.w = dot4add_i8packed(av3, b3, acc3.w);

      const uint av4 = as_tile[kk][r0 + 4u];
      acc4.x = dot4add_i8packed(av4, b0, acc4.x);
      acc4.y = dot4add_i8packed(av4, b1, acc4.y);
      acc4.z = dot4add_i8packed(av4, b2, acc4.z);
      acc4.w = dot4add_i8packed(av4, b3, acc4.w);

      const uint av5 = as_tile[kk][r0 + 5u];
      acc5.x = dot4add_i8packed(av5, b0, acc5.x);
      acc5.y = dot4add_i8packed(av5, b1, acc5.y);
      acc5.z = dot4add_i8packed(av5, b2, acc5.z);
      acc5.w = dot4add_i8packed(av5, b3, acc5.w);

      const uint av6 = as_tile[kk][r0 + 6u];
      acc6.x = dot4add_i8packed(av6, b0, acc6.x);
      acc6.y = dot4add_i8packed(av6, b1, acc6.y);
      acc6.z = dot4add_i8packed(av6, b2, acc6.z);
      acc6.w = dot4add_i8packed(av6, b3, acc6.w);

      const uint av7 = as_tile[kk][r0 + 7u];
      acc7.x = dot4add_i8packed(av7, b0, acc7.x);
      acc7.y = dot4add_i8packed(av7, b1, acc7.y);
      acc7.z = dot4add_i8packed(av7, b2, acc7.z);
      acc7.w = dot4add_i8packed(av7, b3, acc7.w);
    }

    GroupMemoryBarrierWithGroupSync();
  }

  const uint col = n_base + (tx << 2);
  if (col >= g_N) return;

  const uint sb_byte = col << 3;
  const float4 sb01 = asfloat(g_sb.Load4(sb_byte));
  const float4 sb23 = asfloat(g_sb.Load4(sb_byte + 16u));
  const float4 sc = float4(sb01.x, sb01.z, sb23.x, sb23.z);
  const float4 bi = float4(sb01.y, sb01.w, sb23.y, sb23.w);

  const uint gm0 = m_base + r0;
  if (gm0 + 0u < g_M) g_out.Store4(((gm0 + 0u) * g_N + col) << 2, asuint(float4(acc0) * sc + bi));
  if (gm0 + 1u < g_M) g_out.Store4(((gm0 + 1u) * g_N + col) << 2, asuint(float4(acc1) * sc + bi));
  if (gm0 + 2u < g_M) g_out.Store4(((gm0 + 2u) * g_N + col) << 2, asuint(float4(acc2) * sc + bi));
  if (gm0 + 3u < g_M) g_out.Store4(((gm0 + 3u) * g_N + col) << 2, asuint(float4(acc3) * sc + bi));
  if (gm0 + 4u < g_M) g_out.Store4(((gm0 + 4u) * g_N + col) << 2, asuint(float4(acc4) * sc + bi));
  if (gm0 + 5u < g_M) g_out.Store4(((gm0 + 5u) * g_N + col) << 2, asuint(float4(acc5) * sc + bi));
  if (gm0 + 6u < g_M) g_out.Store4(((gm0 + 6u) * g_N + col) << 2, asuint(float4(acc6) * sc + bi));
  if (gm0 + 7u < g_M) g_out.Store4(((gm0 + 7u) * g_N + col) << 2, asuint(float4(acc7) * sc + bi));
}

// ===========================================================================
// Entry 3: INT8 DP4A GEMM + Activation + Requant -> packed s8 [M, N/4].
// Dispatch: (ceil(N / 64), ceil(M / 64), 1)
// ===========================================================================
[numthreads(16, 8, 1)]
void Dp4aGemmActRequantI8(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID) {
  const uint tx = tid.x;
  const uint ty = tid.y;
  const uint flat_tid = (ty << 4) + tx;

  const uint m_base = gid.y << 6;
  const uint n_base = gid.x << 6;

  const uint a_row = flat_tid >> 1;
  const uint a_k4_off = (flat_tid & 1u) << 2;
  const uint a_gm = m_base + a_row;

  const uint b_kk = flat_tid >> 4;
  const uint b_ng = flat_tid & 15u;
  const uint b_gn = n_base + (b_ng << 2);

  const uint r0 = ty << 3;

  int4 acc0 = int4(0, 0, 0, 0);
  int4 acc1 = int4(0, 0, 0, 0);
  int4 acc2 = int4(0, 0, 0, 0);
  int4 acc3 = int4(0, 0, 0, 0);
  int4 acc4 = int4(0, 0, 0, 0);
  int4 acc5 = int4(0, 0, 0, 0);
  int4 acc6 = int4(0, 0, 0, 0);
  int4 acc7 = int4(0, 0, 0, 0);

  for (uint k4_base = 0u; k4_base < g_K4; k4_base += 8u) {
    uint4 a4 = uint4(0u, 0u, 0u, 0u);
    if (a_gm < g_M) {
      a4 = g_a.Load4((a_gm * g_K4 + k4_base + a_k4_off) << 2);
    }
    as_tile[a_k4_off + 0u][a_row] = a4.x;
    as_tile[a_k4_off + 1u][a_row] = a4.y;
    as_tile[a_k4_off + 2u][a_row] = a4.z;
    as_tile[a_k4_off + 3u][a_row] = a4.w;

    uint4 b4 = uint4(0u, 0u, 0u, 0u);
    if (b_gn < g_N) {
      b4 = g_w.Load4(((k4_base + b_kk) * g_N + b_gn) << 2);
    }
    bs0[b_kk][b_ng] = b4.x;
    bs1[b_kk][b_ng] = b4.y;
    bs2[b_kk][b_ng] = b4.z;
    bs3[b_kk][b_ng] = b4.w;

    GroupMemoryBarrierWithGroupSync();

    for (uint kk = 0u; kk < 8u; ++kk) {
      const uint b0 = bs0[kk][tx];
      const uint b1 = bs1[kk][tx];
      const uint b2 = bs2[kk][tx];
      const uint b3 = bs3[kk][tx];

      const uint av0 = as_tile[kk][r0 + 0u];
      acc0.x = dot4add_i8packed(av0, b0, acc0.x);
      acc0.y = dot4add_i8packed(av0, b1, acc0.y);
      acc0.z = dot4add_i8packed(av0, b2, acc0.z);
      acc0.w = dot4add_i8packed(av0, b3, acc0.w);

      const uint av1 = as_tile[kk][r0 + 1u];
      acc1.x = dot4add_i8packed(av1, b0, acc1.x);
      acc1.y = dot4add_i8packed(av1, b1, acc1.y);
      acc1.z = dot4add_i8packed(av1, b2, acc1.z);
      acc1.w = dot4add_i8packed(av1, b3, acc1.w);

      const uint av2 = as_tile[kk][r0 + 2u];
      acc2.x = dot4add_i8packed(av2, b0, acc2.x);
      acc2.y = dot4add_i8packed(av2, b1, acc2.y);
      acc2.z = dot4add_i8packed(av2, b2, acc2.z);
      acc2.w = dot4add_i8packed(av2, b3, acc2.w);

      const uint av3 = as_tile[kk][r0 + 3u];
      acc3.x = dot4add_i8packed(av3, b0, acc3.x);
      acc3.y = dot4add_i8packed(av3, b1, acc3.y);
      acc3.z = dot4add_i8packed(av3, b2, acc3.z);
      acc3.w = dot4add_i8packed(av3, b3, acc3.w);

      const uint av4 = as_tile[kk][r0 + 4u];
      acc4.x = dot4add_i8packed(av4, b0, acc4.x);
      acc4.y = dot4add_i8packed(av4, b1, acc4.y);
      acc4.z = dot4add_i8packed(av4, b2, acc4.z);
      acc4.w = dot4add_i8packed(av4, b3, acc4.w);

      const uint av5 = as_tile[kk][r0 + 5u];
      acc5.x = dot4add_i8packed(av5, b0, acc5.x);
      acc5.y = dot4add_i8packed(av5, b1, acc5.y);
      acc5.z = dot4add_i8packed(av5, b2, acc5.z);
      acc5.w = dot4add_i8packed(av5, b3, acc5.w);

      const uint av6 = as_tile[kk][r0 + 6u];
      acc6.x = dot4add_i8packed(av6, b0, acc6.x);
      acc6.y = dot4add_i8packed(av6, b1, acc6.y);
      acc6.z = dot4add_i8packed(av6, b2, acc6.z);
      acc6.w = dot4add_i8packed(av6, b3, acc6.w);

      const uint av7 = as_tile[kk][r0 + 7u];
      acc7.x = dot4add_i8packed(av7, b0, acc7.x);
      acc7.y = dot4add_i8packed(av7, b1, acc7.y);
      acc7.z = dot4add_i8packed(av7, b2, acc7.z);
      acc7.w = dot4add_i8packed(av7, b3, acc7.w);
    }

    GroupMemoryBarrierWithGroupSync();
  }

  const uint col = n_base + (tx << 2);
  if (col >= g_N) return;

  const uint sb_byte = col << 3;
  const float4 sb01 = asfloat(g_sb.Load4(sb_byte));
  const float4 sb23 = asfloat(g_sb.Load4(sb_byte + 16u));
  const float4 sc = float4(sb01.x, sb01.z, sb23.x, sb23.z);
  const float4 bi = float4(sb01.y, sb01.w, sb23.y, sb23.w);

  const uint n4 = g_N >> 2;
  const uint col4 = col >> 2;
  const uint gm0 = m_base + r0;
  if (gm0 + 0u < g_M) g_out.Store(((gm0 + 0u) * n4 + col4) << 2, Pack4S8(Activate4(float4(acc0) * sc + bi), g_out_inv_scale, g_out_zp));
  if (gm0 + 1u < g_M) g_out.Store(((gm0 + 1u) * n4 + col4) << 2, Pack4S8(Activate4(float4(acc1) * sc + bi), g_out_inv_scale, g_out_zp));
  if (gm0 + 2u < g_M) g_out.Store(((gm0 + 2u) * n4 + col4) << 2, Pack4S8(Activate4(float4(acc2) * sc + bi), g_out_inv_scale, g_out_zp));
  if (gm0 + 3u < g_M) g_out.Store(((gm0 + 3u) * n4 + col4) << 2, Pack4S8(Activate4(float4(acc3) * sc + bi), g_out_inv_scale, g_out_zp));
  if (gm0 + 4u < g_M) g_out.Store(((gm0 + 4u) * n4 + col4) << 2, Pack4S8(Activate4(float4(acc4) * sc + bi), g_out_inv_scale, g_out_zp));
  if (gm0 + 5u < g_M) g_out.Store(((gm0 + 5u) * n4 + col4) << 2, Pack4S8(Activate4(float4(acc5) * sc + bi), g_out_inv_scale, g_out_zp));
  if (gm0 + 6u < g_M) g_out.Store(((gm0 + 6u) * n4 + col4) << 2, Pack4S8(Activate4(float4(acc6) * sc + bi), g_out_inv_scale, g_out_zp));
  if (gm0 + 7u < g_M) g_out.Store(((gm0 + 7u) * n4 + col4) << 2, Pack4S8(Activate4(float4(acc7) * sc + bi), g_out_inv_scale, g_out_zp));
}
)HLSL";

}  // namespace directml_backend
}  // namespace lczero
