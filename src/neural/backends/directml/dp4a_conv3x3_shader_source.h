#pragma once

// Generated verbatim from shaders/dp4a_conv3x3.hlsl -- do not hand-edit;
// edit the .hlsl file and regenerate.

namespace lczero {
namespace directml_backend {

inline constexpr char kDp4aConv3x3ShaderSource[] = R"HLSL(
// SM 6.4 DP4A INT8 3x3 convolution kernels for SE-ResNet residual blocks
// (T74 C=128 ReLU, T79 C=192 Mish).
//
// Activations are quantized to uint8 [0, 255] with scale/zp matching blas-int8,
// then shifted by -128 (XOR 0x80) into signed int8 [-128, 127] so all inner
// products use hardware dot4add_i8packed(s8, s8, s32). The (128 - zp) * sum(w)
// correction is folded once at load time into scale_bias[co].y.
//
// Padded NHWC layout: [N, 10, 10, C/4] packed uint32 (4 int8 channels/word),
// with the 1-pixel border pre-filled with s_pad = (zp ^ 0x80) replicated x4 so
// the 3x3 inner loop has zero bounds branches.
//
// Repacked weights: [C/4, 9, C] uint32 viewed as raw bytes for 16-byte Load4
// (4 consecutive output channels per uint4).
//
// 8x4 full-row register tile ([numthreads(16, 8, 1)] = 128 threads):
// each thread computes an entire 8-pixel board row x 4 consecutive channels
// (32 DP4As per single Load4 weight read = 16 Ops/byte L1 weight reuse;
// 10 SLM loads feed 96 DP4As across kw=0..2; zero epilogue shuffle in conv1;
// coalesced Store4 writes in conv2).
//
// Compile-time defines:
//   CIN_  - input channels (multiple of 64; e.g. 128 or 192)
//   COUT_ - output channels (multiple of 4; padding to a multiple of 64 is
//           handled with clamped loads and guarded stores, e.g. policy 80)
//   MISH_ACTIVATION - define for Mish activation; otherwise ReLU.
#ifndef CIN_
#define CIN_ 192
#endif
#ifndef COUT_
#define COUT_ 192
#endif

static const uint kC4in = CIN_ / 4u;
static const uint kC4out = COUT_ / 4u;

static const uint kBorderIdx[36] = {
    0u,  1u,  2u,  3u,  4u,  5u,  6u,  7u,  8u,  9u,
    10u, 19u, 20u, 29u, 30u, 39u, 40u, 49u, 50u, 59u,
    60u, 69u, 70u, 79u, 80u, 89u,
    90u, 91u, 92u, 93u, 94u, 95u, 96u, 97u, 98u, 99u
};

float Activate(float x) {
#ifdef MISH_ACTIVATION
  float softplus = (x > 0.0f ? x : 0.0f) + log(1.0f + exp(-abs(x)));
  return x * tanh(softplus);
#else
  return x > 0.0f ? x : 0.0f;
#endif
}

uint QuantizeByteS8(float x, float inv_scale, uint zp) {
  int q = (int)round(x * inv_scale + (float)zp);
  q = clamp(q, 0, 255);
  return (uint)(q ^ 128);
}

uint Pack4ChannelsS8(int a0, int a1, int a2, int a3,
                     float2 sb0, float2 sb1, float2 sb2, float2 sb3,
                     float inv_scale, uint zp) {
  uint q0 = QuantizeByteS8(Activate(sb0.x * (float)a0 + sb0.y), inv_scale, zp);
  uint q1 = QuantizeByteS8(Activate(sb1.x * (float)a1 + sb1.y), inv_scale, zp);
  uint q2 = QuantizeByteS8(Activate(sb2.x * (float)a2 + sb2.y), inv_scale, zp);
  uint q3 = QuantizeByteS8(Activate(sb3.x * (float)a3 + sb3.y), inv_scale, zp);
  return q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
}

// ===========================================================================
// Entry 1: Quantize FP32 NCHW [N, CIN, 8, 8] -> padded signed-int8 NHWC
//          [N, 10, 10, CIN/4] (uint32).
// Dispatch: (CIN / 64, N, 1); requires CIN % 64 == 0.
// ===========================================================================
cbuffer QuantParams : register(b0) {
  uint q_batch;
  float q_inv_scale;
  uint q_zp;
  uint q_s_pad_u32;
};

RWStructuredBuffer<float> q_src_nchw : register(u0);
RWStructuredBuffer<uint> q_dst_nhwc : register(u1);

groupshared uint q_tile[64][17];

[numthreads(64, 1, 1)]
void QuantizeNchwToPaddedNhwcI8(uint3 gid : SV_GroupID,
                                uint3 tid : SV_GroupThreadID) {
  const uint n = gid.y;
  if (n >= q_batch) return;
  const uint c4_base = gid.x * 16u;
  const uint p = tid.x;

  for (uint i = 0u; i < 16u; ++i) {
    const uint c = (c4_base + i) * 4u;
    const uint base = n * CIN_ * 64u + c * 64u + p;
    uint b0 = QuantizeByteS8(q_src_nchw[base + 0u], q_inv_scale, q_zp);
    uint b1 = QuantizeByteS8(q_src_nchw[base + 64u], q_inv_scale, q_zp);
    uint b2 = QuantizeByteS8(q_src_nchw[base + 128u], q_inv_scale, q_zp);
    uint b3 = QuantizeByteS8(q_src_nchw[base + 192u], q_inv_scale, q_zp);
    q_tile[p][i] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
  }
  GroupMemoryBarrierWithGroupSync();

  const uint i_lane = tid.x & 15u;
  const uint r_grp = tid.x >> 4;
  const uint dst_c4 = c4_base + i_lane;
  const uint board_base = n * 100u * kC4in;

  for (uint p_idx = r_grp; p_idx < 64u; p_idx += 4u) {
    const uint r = (p_idx >> 3) + 1u;
    const uint c = (p_idx & 7u) + 1u;
    q_dst_nhwc[board_base + (r * 10u + c) * kC4in + dst_c4] =
        q_tile[p_idx][i_lane];
  }
  for (uint b_idx = r_grp; b_idx < 36u; b_idx += 4u) {
    q_dst_nhwc[board_base + kBorderIdx[b_idx] * kC4in + dst_c4] = q_s_pad_u32;
  }
}

// ===========================================================================
// Shared DP4A 3x3 Conv resources for Entry 2 (Requant) & Entry 3 (FloatNchw)
// ===========================================================================
cbuffer ConvParams : register(b0) {
  uint c_batch;
  float c_out_inv_scale;
  uint c_out_zp;
  uint c_out_s_pad_u32;
};

RWStructuredBuffer<uint> c_src_nhwc : register(u0);
RWByteAddressBuffer c_weights_raw : register(u1);
RWStructuredBuffer<float> c_scale_bias : register(u2);
RWByteAddressBuffer c_dst_raw : register(u3);

// 6.5 KB groupshared (bank-conflict-free broadcast reads across tx=0..15).
groupshared uint sh_act[16][101];

#define DP4A_ROW_TAP(w_vec, p0, p1, p2, p3, p4, p5, p6, p7) \
  a00 = dot4add_i8packed(p0, w_vec.x, a00); \
  a01 = dot4add_i8packed(p0, w_vec.y, a01); \
  a02 = dot4add_i8packed(p0, w_vec.z, a02); \
  a03 = dot4add_i8packed(p0, w_vec.w, a03); \
  a10 = dot4add_i8packed(p1, w_vec.x, a10); \
  a11 = dot4add_i8packed(p1, w_vec.y, a11); \
  a12 = dot4add_i8packed(p1, w_vec.z, a12); \
  a13 = dot4add_i8packed(p1, w_vec.w, a13); \
  a20 = dot4add_i8packed(p2, w_vec.x, a20); \
  a21 = dot4add_i8packed(p2, w_vec.y, a21); \
  a22 = dot4add_i8packed(p2, w_vec.z, a22); \
  a23 = dot4add_i8packed(p2, w_vec.w, a23); \
  a30 = dot4add_i8packed(p3, w_vec.x, a30); \
  a31 = dot4add_i8packed(p3, w_vec.y, a31); \
  a32 = dot4add_i8packed(p3, w_vec.z, a32); \
  a33 = dot4add_i8packed(p3, w_vec.w, a33); \
  a40 = dot4add_i8packed(p4, w_vec.x, a40); \
  a41 = dot4add_i8packed(p4, w_vec.y, a41); \
  a42 = dot4add_i8packed(p4, w_vec.z, a42); \
  a43 = dot4add_i8packed(p4, w_vec.w, a43); \
  a50 = dot4add_i8packed(p5, w_vec.x, a50); \
  a51 = dot4add_i8packed(p5, w_vec.y, a51); \
  a52 = dot4add_i8packed(p5, w_vec.z, a52); \
  a53 = dot4add_i8packed(p5, w_vec.w, a53); \
  a60 = dot4add_i8packed(p6, w_vec.x, a60); \
  a61 = dot4add_i8packed(p6, w_vec.y, a61); \
  a62 = dot4add_i8packed(p6, w_vec.z, a62); \
  a63 = dot4add_i8packed(p6, w_vec.w, a63); \
  a70 = dot4add_i8packed(p7, w_vec.x, a70); \
  a71 = dot4add_i8packed(p7, w_vec.y, a71); \
  a72 = dot4add_i8packed(p7, w_vec.z, a72); \
  a73 = dot4add_i8packed(p7, w_vec.w, a73);

// ===========================================================================
// Entry 2: Conv1 DP4A 3x3 + fused dequant + bias + activation + requantize
// Dispatch: (ceil(COUT / 64), N, 1); output lanes with co >= COUT_ use
// clamped loads and guarded stores (no early return: the group barriers
// must stay converged).
// ===========================================================================
[numthreads(16, 8, 1)]
void Dp4aConv3x3Requant(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID) {
  const uint n = gid.y;
  if (n >= c_batch) return;
  const uint tx = tid.x;
  const uint ty = tid.y;
  const uint c4_base = gid.x * 16u;
  const uint dst_c4 = c4_base + tx;
  const uint co0 = dst_c4 * 4u;
  // Clamped twins for out-of-range lanes (COUT_ % 64 != 0, e.g. policy 80):
  // loads stay in bounds, results are discarded by the guarded stores.
  const uint co_rd = min(co0, COUT_ - 4u);
  const uint dst_c4_rd = co_rd >> 2u;
  // Input and output padded boards differ when CIN_ != COUT_.
  const uint board_base_in = n * 100u * kC4in;
  const uint board_base = n * 100u * kC4out;

  int a00 = 0, a01 = 0, a02 = 0, a03 = 0;
  int a10 = 0, a11 = 0, a12 = 0, a13 = 0;
  int a20 = 0, a21 = 0, a22 = 0, a23 = 0;
  int a30 = 0, a31 = 0, a32 = 0, a33 = 0;
  int a40 = 0, a41 = 0, a42 = 0, a43 = 0;
  int a50 = 0, a51 = 0, a52 = 0, a53 = 0;
  int a60 = 0, a61 = 0, a62 = 0, a63 = 0;
  int a70 = 0, a71 = 0, a72 = 0, a73 = 0;

  [loop]
  for (uint c4_tile = 0u; c4_tile < kC4in; c4_tile += 16u) {
    for (uint p = ty; p < 100u; p += 8u) {
      sh_act[tx][p] = c_src_nhwc[board_base_in + p * kC4in + (c4_tile + tx)];
    }
    GroupMemoryBarrierWithGroupSync();

    [loop]
    for (uint k4 = 0u; k4 < 16u; ++k4) {
      const uint w_k_base = (c4_tile + k4) * 9u * kC4out + dst_c4_rd;

      [loop]
      for (uint kh = 0u; kh < 3u; ++kh) {
        const uint p_row = (ty + kh) * 10u;
        const uint x0 = sh_act[k4][p_row + 0u];
        const uint x1 = sh_act[k4][p_row + 1u];
        const uint x2 = sh_act[k4][p_row + 2u];
        const uint x3 = sh_act[k4][p_row + 3u];
        const uint x4 = sh_act[k4][p_row + 4u];
        const uint x5 = sh_act[k4][p_row + 5u];
        const uint x6 = sh_act[k4][p_row + 6u];
        const uint x7 = sh_act[k4][p_row + 7u];
        const uint x8 = sh_act[k4][p_row + 8u];
        const uint x9 = sh_act[k4][p_row + 9u];

        const uint w_row_base = w_k_base + kh * 3u * kC4out;
        uint4 w = c_weights_raw.Load4((w_row_base + 0u * kC4out) << 4);
        DP4A_ROW_TAP(w, x0, x1, x2, x3, x4, x5, x6, x7);
        w = c_weights_raw.Load4((w_row_base + 1u * kC4out) << 4);
        DP4A_ROW_TAP(w, x1, x2, x3, x4, x5, x6, x7, x8);
        w = c_weights_raw.Load4((w_row_base + 2u * kC4out) << 4);
        DP4A_ROW_TAP(w, x2, x3, x4, x5, x6, x7, x8, x9);
      }
    }
    GroupMemoryBarrierWithGroupSync();
  }

  const float2 sb0 = float2(c_scale_bias[co_rd * 2u], c_scale_bias[co_rd * 2u + 1u]);
  const float2 sb1 = float2(c_scale_bias[(co_rd + 1u) * 2u], c_scale_bias[(co_rd + 1u) * 2u + 1u]);
  const float2 sb2 = float2(c_scale_bias[(co_rd + 2u) * 2u], c_scale_bias[(co_rd + 2u) * 2u + 1u]);
  const float2 sb3 = float2(c_scale_bias[(co_rd + 3u) * 2u], c_scale_bias[(co_rd + 3u) * 2u + 1u]);

  const uint out_r = ty + 1u;
  if (co0 < COUT_) {
    c_dst_raw.Store((board_base + (out_r * 10u + 1u) * kC4out + dst_c4) << 2, Pack4ChannelsS8(a00, a01, a02, a03, sb0, sb1, sb2, sb3, c_out_inv_scale, c_out_zp));
    c_dst_raw.Store((board_base + (out_r * 10u + 2u) * kC4out + dst_c4) << 2, Pack4ChannelsS8(a10, a11, a12, a13, sb0, sb1, sb2, sb3, c_out_inv_scale, c_out_zp));
    c_dst_raw.Store((board_base + (out_r * 10u + 3u) * kC4out + dst_c4) << 2, Pack4ChannelsS8(a20, a21, a22, a23, sb0, sb1, sb2, sb3, c_out_inv_scale, c_out_zp));
    c_dst_raw.Store((board_base + (out_r * 10u + 4u) * kC4out + dst_c4) << 2, Pack4ChannelsS8(a30, a31, a32, a33, sb0, sb1, sb2, sb3, c_out_inv_scale, c_out_zp));
    c_dst_raw.Store((board_base + (out_r * 10u + 5u) * kC4out + dst_c4) << 2, Pack4ChannelsS8(a40, a41, a42, a43, sb0, sb1, sb2, sb3, c_out_inv_scale, c_out_zp));
    c_dst_raw.Store((board_base + (out_r * 10u + 6u) * kC4out + dst_c4) << 2, Pack4ChannelsS8(a50, a51, a52, a53, sb0, sb1, sb2, sb3, c_out_inv_scale, c_out_zp));
    c_dst_raw.Store((board_base + (out_r * 10u + 7u) * kC4out + dst_c4) << 2, Pack4ChannelsS8(a60, a61, a62, a63, sb0, sb1, sb2, sb3, c_out_inv_scale, c_out_zp));
    c_dst_raw.Store((board_base + (out_r * 10u + 8u) * kC4out + dst_c4) << 2, Pack4ChannelsS8(a70, a71, a72, a73, sb0, sb1, sb2, sb3, c_out_inv_scale, c_out_zp));

    for (uint b_idx = ty; b_idx < 36u; b_idx += 8u) {
      c_dst_raw.Store((board_base + kBorderIdx[b_idx] * kC4out + dst_c4) << 2, c_out_s_pad_u32);
    }
  }
}

// ===========================================================================
// Entry 3: Conv2 DP4A 3x3 + dequant + bias -> FP32 NCHW [N, COUT, 8, 8].
// Uses Store4 (16-byte vector stores, 4x fewer write transactions per row).
// Dispatch: (ceil(COUT / 64), N, 1); out-of-range lanes use clamped loads
// and guarded stores (no early return: the group barriers must converge).
// ===========================================================================
[numthreads(16, 8, 1)]
void Dp4aConv3x3FloatNchw(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID) {
  const uint n = gid.y;
  if (n >= c_batch) return;
  const uint tx = tid.x;
  const uint ty = tid.y;
  const uint c4_base = gid.x * 16u;
  const uint dst_c4 = c4_base + tx;
  const uint co0 = dst_c4 * 4u;
  const uint co_rd = min(co0, COUT_ - 4u);
  const uint dst_c4_rd = co_rd >> 2u;
  const uint board_base_in = n * 100u * kC4in;

  int a00 = 0, a01 = 0, a02 = 0, a03 = 0;
  int a10 = 0, a11 = 0, a12 = 0, a13 = 0;
  int a20 = 0, a21 = 0, a22 = 0, a23 = 0;
  int a30 = 0, a31 = 0, a32 = 0, a33 = 0;
  int a40 = 0, a41 = 0, a42 = 0, a43 = 0;
  int a50 = 0, a51 = 0, a52 = 0, a53 = 0;
  int a60 = 0, a61 = 0, a62 = 0, a63 = 0;
  int a70 = 0, a71 = 0, a72 = 0, a73 = 0;

  [loop]
  for (uint c4_tile = 0u; c4_tile < kC4in; c4_tile += 16u) {
    for (uint p = ty; p < 100u; p += 8u) {
      sh_act[tx][p] = c_src_nhwc[board_base_in + p * kC4in + (c4_tile + tx)];
    }
    GroupMemoryBarrierWithGroupSync();

    [loop]
    for (uint k4 = 0u; k4 < 16u; ++k4) {
      const uint w_k_base = (c4_tile + k4) * 9u * kC4out + dst_c4_rd;

      [loop]
      for (uint kh = 0u; kh < 3u; ++kh) {
        const uint p_row = (ty + kh) * 10u;
        const uint x0 = sh_act[k4][p_row + 0u];
        const uint x1 = sh_act[k4][p_row + 1u];
        const uint x2 = sh_act[k4][p_row + 2u];
        const uint x3 = sh_act[k4][p_row + 3u];
        const uint x4 = sh_act[k4][p_row + 4u];
        const uint x5 = sh_act[k4][p_row + 5u];
        const uint x6 = sh_act[k4][p_row + 6u];
        const uint x7 = sh_act[k4][p_row + 7u];
        const uint x8 = sh_act[k4][p_row + 8u];
        const uint x9 = sh_act[k4][p_row + 9u];

        const uint w_row_base = w_k_base + kh * 3u * kC4out;
        uint4 w = c_weights_raw.Load4((w_row_base + 0u * kC4out) << 4);
        DP4A_ROW_TAP(w, x0, x1, x2, x3, x4, x5, x6, x7);
        w = c_weights_raw.Load4((w_row_base + 1u * kC4out) << 4);
        DP4A_ROW_TAP(w, x1, x2, x3, x4, x5, x6, x7, x8);
        w = c_weights_raw.Load4((w_row_base + 2u * kC4out) << 4);
        DP4A_ROW_TAP(w, x2, x3, x4, x5, x6, x7, x8, x9);
      }
    }
    GroupMemoryBarrierWithGroupSync();
  }

  const uint pix_byte = ty * 32u;
  const uint n_byte = n * COUT_ * 256u;

  const float2 sb0 = float2(c_scale_bias[co_rd * 2u], c_scale_bias[co_rd * 2u + 1u]);
  const uint off0 = n_byte + co0 * 256u + pix_byte;
  const float2 sb1 = float2(c_scale_bias[(co_rd + 1u) * 2u], c_scale_bias[(co_rd + 1u) * 2u + 1u]);
  const uint off1 = n_byte + (co0 + 1u) * 256u + pix_byte;
  const float2 sb2 = float2(c_scale_bias[(co_rd + 2u) * 2u], c_scale_bias[(co_rd + 2u) * 2u + 1u]);
  const uint off2 = n_byte + (co0 + 2u) * 256u + pix_byte;
  const float2 sb3 = float2(c_scale_bias[(co_rd + 3u) * 2u], c_scale_bias[(co_rd + 3u) * 2u + 1u]);
  const uint off3 = n_byte + (co0 + 3u) * 256u + pix_byte;
  if (co0 < COUT_) {
    c_dst_raw.Store4(off0 + 0u, asuint(float4(sb0.x * (float)a00 + sb0.y, sb0.x * (float)a10 + sb0.y, sb0.x * (float)a20 + sb0.y, sb0.x * (float)a30 + sb0.y)));
    c_dst_raw.Store4(off0 + 16u, asuint(float4(sb0.x * (float)a40 + sb0.y, sb0.x * (float)a50 + sb0.y, sb0.x * (float)a60 + sb0.y, sb0.x * (float)a70 + sb0.y)));

    c_dst_raw.Store4(off1 + 0u, asuint(float4(sb1.x * (float)a01 + sb1.y, sb1.x * (float)a11 + sb1.y, sb1.x * (float)a21 + sb1.y, sb1.x * (float)a31 + sb1.y)));
    c_dst_raw.Store4(off1 + 16u, asuint(float4(sb1.x * (float)a41 + sb1.y, sb1.x * (float)a51 + sb1.y, sb1.x * (float)a61 + sb1.y, sb1.x * (float)a71 + sb1.y)));

    c_dst_raw.Store4(off2 + 0u, asuint(float4(sb2.x * (float)a02 + sb2.y, sb2.x * (float)a12 + sb2.y, sb2.x * (float)a22 + sb2.y, sb2.x * (float)a32 + sb2.y)));
    c_dst_raw.Store4(off2 + 16u, asuint(float4(sb2.x * (float)a42 + sb2.y, sb2.x * (float)a52 + sb2.y, sb2.x * (float)a62 + sb2.y, sb2.x * (float)a72 + sb2.y)));

    c_dst_raw.Store4(off3 + 0u, asuint(float4(sb3.x * (float)a03 + sb3.y, sb3.x * (float)a13 + sb3.y, sb3.x * (float)a23 + sb3.y, sb3.x * (float)a33 + sb3.y)));
    c_dst_raw.Store4(off3 + 16u, asuint(float4(sb3.x * (float)a43 + sb3.y, sb3.x * (float)a53 + sb3.y, sb3.x * (float)a63 + sb3.y, sb3.x * (float)a73 + sb3.y)));
  }
}

// ===========================================================================
// Dynamic per-position path (QCALv2 dynamic sites): activations are quantized
// per input position (no zero point, true signed int8), so there is no
// (128 - zp) correction: out = acc * pos_scale * w_scale + bias.
// ===========================================================================
cbuffer DynPosQuantParams : register(b0) {
  uint pq_batch;
  uint pq_cin;
};

RWStructuredBuffer<float> pq_src_nchw : register(u0);
RWStructuredBuffer<uint> pq_dst_nhwc : register(u1);
RWByteAddressBuffer pq_scales : register(u2);

// Entry 4: Dynamic per-position quantize: FP32 NCHW [N, CIN, 8, 8] ->
// padded signed-int8 NHWC [N, 10, 10, CIN/4] (uint32, border zeros) +
// pos_scales[N * 64] (float, scale = max(pos_absmax, 1e-6) / 127).
// Dispatch: (1, N, 1) with [64,1,1] threads (one per board position).
// Requires CIN % 4 == 0.
[numthreads(64, 1, 1)]
void QuantizeDynPosNchwToPaddedNhwcI8(uint3 gid : SV_GroupID,
                                      uint3 tid : SV_GroupThreadID) {
  const uint n = gid.y;
  if (n >= pq_batch) return;
  const uint pos = tid.x;
  const uint pr = pos >> 3;
  const uint pc = pos & 7u;
  const uint cin = pq_cin;
  const uint base = n * cin * 64u + pos;
  float mx = 0.0f;
  for (uint ch = 0u; ch < cin; ++ch) {
    mx = max(mx, abs(pq_src_nchw[base + ch * 64u]));
  }
  const float scale = max(mx, 1e-6f) / 127.0f;
  pq_scales.Store((n * 64u + pos) << 2, asuint(scale));
  const float inv = 1.0f / scale;
  const uint k4n = cin >> 2;
  const uint board = n * 100u * k4n;
  for (uint c4 = 0u; c4 < k4n; ++c4) {
    const uint c = c4 * 4u;
    const float4 x = float4(pq_src_nchw[base + (c + 0u) * 64u],
                            pq_src_nchw[base + (c + 1u) * 64u],
                            pq_src_nchw[base + (c + 2u) * 64u],
                            pq_src_nchw[base + (c + 3u) * 64u]);
    const int4 q = clamp((int4)round(x * inv), -127, 127);
    const uint4 s = (uint4)(q & 255);
    pq_dst_nhwc[board + ((pr + 1u) * 10u + (pc + 1u)) * k4n + c4] =
        s.x | (s.y << 8) | (s.z << 16) | (s.w << 24);
  }
  for (uint w = tid.x; w < 36u * k4n; w += 64u) {
    pq_dst_nhwc[board + kBorderIdx[w % 36u] * k4n + (w / 36u)] = 0u;
  }
}

// Dynamic conv epilogue inputs (Entries 5 & 6 share the traversal).
RWByteAddressBuffer c_pos_scales : register(u4);

// Entry 5: Dynamic 3x3 conv + dequant + bias + activation -> FP32 NCHW.
// Per-tap accumulation with that tap's input-position scale:
// out[r, co] = sum_taps acc_t * pos_scale[t] * w_scale[co] + bias[co].
// Dispatch: (ceil(COUT / 64), N, 1); same lane guards as Entries 2 & 3.
[numthreads(16, 8, 1)]
void Dp4aConvDynPosActFloatNchw(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID) {
  const uint n = gid.y;
  if (n >= c_batch) return;
  const uint tx = tid.x;
  const uint ty = tid.y;
  const uint dst_c4 = gid.x * 16u + tx;
  const uint co0 = dst_c4 * 4u;
  const uint co_rd = min(co0, COUT_ - 4u);
  const uint dst_c4_rd = co_rd >> 2u;
  const uint board_base_in = n * 100u * kC4in;
  const uint scales_base = n * 64u;

  float o00 = 0, o01 = 0, o02 = 0, o03 = 0;
  float o10 = 0, o11 = 0, o12 = 0, o13 = 0;
  float o20 = 0, o21 = 0, o22 = 0, o23 = 0;
  float o30 = 0, o31 = 0, o32 = 0, o33 = 0;
  float o40 = 0, o41 = 0, o42 = 0, o43 = 0;
  float o50 = 0, o51 = 0, o52 = 0, o53 = 0;
  float o60 = 0, o61 = 0, o62 = 0, o63 = 0;
  float o70 = 0, o71 = 0, o72 = 0, o73 = 0;


  // Tap-split traversal mirrors Dp4aConv3x3Requant's proven k4-outer nest
  // (a tap-outer nest hung the Iris Xe driver here), folding each tap
  // straight into the float accumulators with its input-position scale.
  // NOTE: dot4add_i8packed's accumulator must be a variable (zacc); a
  // literal 0 there crashes DXC (internal compiler error on this toolchain).
  [loop]
  for (uint c4_tile = 0u; c4_tile < kC4in; c4_tile += 16u) {
    for (uint p = ty; p < 100u; p += 8u) {
      sh_act[tx][p] = c_src_nhwc[board_base_in + p * kC4in + (c4_tile + tx)];
    }
    GroupMemoryBarrierWithGroupSync();

    [loop]
    for (uint k4 = 0u; k4 < 16u; ++k4) {
      const uint w_k_base = (c4_tile + k4) * 9u * kC4out + dst_c4_rd;

      [loop]
      for (uint kh = 0u; kh < 3u; ++kh) {
        const uint p_row = (ty + kh) * 10u;
        const uint x0 = sh_act[k4][p_row + 0u];
        const uint x1 = sh_act[k4][p_row + 1u];
        const uint x2 = sh_act[k4][p_row + 2u];
        const uint x3 = sh_act[k4][p_row + 3u];
        const uint x4 = sh_act[k4][p_row + 4u];
        const uint x5 = sh_act[k4][p_row + 5u];
        const uint x6 = sh_act[k4][p_row + 6u];
        const uint x7 = sh_act[k4][p_row + 7u];
        const uint x8 = sh_act[k4][p_row + 8u];
        const uint x9 = sh_act[k4][p_row + 9u];

        const uint w_row_base = w_k_base + kh * 3u * kC4out;
        const uint ir = ty + kh;
        const bool row_inner = (ir >= 1u && ir <= 8u);
        const uint rr = min(max(ir, 1u), 8u) - 1u;
        int zacc = 0;
        // kw = 0 tap: output col c reads input col c+0.
        uint4 w0 = c_weights_raw.Load4((w_row_base + 0u * kC4out) << 4);
        float s0_0=0,s0_1=0,s0_2=0,s0_3=0,s0_4=0,s0_5=0,s0_6=0,s0_7=0;
        if (row_inner) {
          s0_1 = asfloat(c_pos_scales.Load((scales_base + rr * 8u + 0u) << 2));
          s0_2 = asfloat(c_pos_scales.Load((scales_base + rr * 8u + 1u) << 2));
          s0_3 = asfloat(c_pos_scales.Load((scales_base + rr * 8u + 2u) << 2));
          s0_4 = asfloat(c_pos_scales.Load((scales_base + rr * 8u + 3u) << 2));
          s0_5 = asfloat(c_pos_scales.Load((scales_base + rr * 8u + 4u) << 2));
          s0_6 = asfloat(c_pos_scales.Load((scales_base + rr * 8u + 5u) << 2));
          s0_7 = asfloat(c_pos_scales.Load((scales_base + rr * 8u + 6u) << 2));
        }
        o00 += (float)dot4add_i8packed(x0, w0.x, zacc) * s0_0;
        o01 += (float)dot4add_i8packed(x0, w0.y, zacc) * s0_0;
        o02 += (float)dot4add_i8packed(x0, w0.z, zacc) * s0_0;
        o03 += (float)dot4add_i8packed(x0, w0.w, zacc) * s0_0;
        o10 += (float)dot4add_i8packed(x1, w0.x, zacc) * s0_1;
        o11 += (float)dot4add_i8packed(x1, w0.y, zacc) * s0_1;
        o12 += (float)dot4add_i8packed(x1, w0.z, zacc) * s0_1;
        o13 += (float)dot4add_i8packed(x1, w0.w, zacc) * s0_1;
        o20 += (float)dot4add_i8packed(x2, w0.x, zacc) * s0_2;
        o21 += (float)dot4add_i8packed(x2, w0.y, zacc) * s0_2;
        o22 += (float)dot4add_i8packed(x2, w0.z, zacc) * s0_2;
        o23 += (float)dot4add_i8packed(x2, w0.w, zacc) * s0_2;
        o30 += (float)dot4add_i8packed(x3, w0.x, zacc) * s0_3;
        o31 += (float)dot4add_i8packed(x3, w0.y, zacc) * s0_3;
        o32 += (float)dot4add_i8packed(x3, w0.z, zacc) * s0_3;
        o33 += (float)dot4add_i8packed(x3, w0.w, zacc) * s0_3;
        o40 += (float)dot4add_i8packed(x4, w0.x, zacc) * s0_4;
        o41 += (float)dot4add_i8packed(x4, w0.y, zacc) * s0_4;
        o42 += (float)dot4add_i8packed(x4, w0.z, zacc) * s0_4;
        o43 += (float)dot4add_i8packed(x4, w0.w, zacc) * s0_4;
        o50 += (float)dot4add_i8packed(x5, w0.x, zacc) * s0_5;
        o51 += (float)dot4add_i8packed(x5, w0.y, zacc) * s0_5;
        o52 += (float)dot4add_i8packed(x5, w0.z, zacc) * s0_5;
        o53 += (float)dot4add_i8packed(x5, w0.w, zacc) * s0_5;
        o60 += (float)dot4add_i8packed(x6, w0.x, zacc) * s0_6;
        o61 += (float)dot4add_i8packed(x6, w0.y, zacc) * s0_6;
        o62 += (float)dot4add_i8packed(x6, w0.z, zacc) * s0_6;
        o63 += (float)dot4add_i8packed(x6, w0.w, zacc) * s0_6;
        o70 += (float)dot4add_i8packed(x7, w0.x, zacc) * s0_7;
        o71 += (float)dot4add_i8packed(x7, w0.y, zacc) * s0_7;
        o72 += (float)dot4add_i8packed(x7, w0.z, zacc) * s0_7;
        o73 += (float)dot4add_i8packed(x7, w0.w, zacc) * s0_7;
        // kw = 1 tap: output col c reads input col c+1.
        uint4 w1 = c_weights_raw.Load4((w_row_base + 1u * kC4out) << 4);
        float s1_0=0,s1_1=0,s1_2=0,s1_3=0,s1_4=0,s1_5=0,s1_6=0,s1_7=0;
        if (row_inner) {
          s1_0 = asfloat(c_pos_scales.Load((scales_base + rr * 8u + 0u) << 2));
          s1_1 = asfloat(c_pos_scales.Load((scales_base + rr * 8u + 1u) << 2));
          s1_2 = asfloat(c_pos_scales.Load((scales_base + rr * 8u + 2u) << 2));
          s1_3 = asfloat(c_pos_scales.Load((scales_base + rr * 8u + 3u) << 2));
          s1_4 = asfloat(c_pos_scales.Load((scales_base + rr * 8u + 4u) << 2));
          s1_5 = asfloat(c_pos_scales.Load((scales_base + rr * 8u + 5u) << 2));
          s1_6 = asfloat(c_pos_scales.Load((scales_base + rr * 8u + 6u) << 2));
          s1_7 = asfloat(c_pos_scales.Load((scales_base + rr * 8u + 7u) << 2));
        }
        o00 += (float)dot4add_i8packed(x1, w1.x, zacc) * s1_0;
        o01 += (float)dot4add_i8packed(x1, w1.y, zacc) * s1_0;
        o02 += (float)dot4add_i8packed(x1, w1.z, zacc) * s1_0;
        o03 += (float)dot4add_i8packed(x1, w1.w, zacc) * s1_0;
        o10 += (float)dot4add_i8packed(x2, w1.x, zacc) * s1_1;
        o11 += (float)dot4add_i8packed(x2, w1.y, zacc) * s1_1;
        o12 += (float)dot4add_i8packed(x2, w1.z, zacc) * s1_1;
        o13 += (float)dot4add_i8packed(x2, w1.w, zacc) * s1_1;
        o20 += (float)dot4add_i8packed(x3, w1.x, zacc) * s1_2;
        o21 += (float)dot4add_i8packed(x3, w1.y, zacc) * s1_2;
        o22 += (float)dot4add_i8packed(x3, w1.z, zacc) * s1_2;
        o23 += (float)dot4add_i8packed(x3, w1.w, zacc) * s1_2;
        o30 += (float)dot4add_i8packed(x4, w1.x, zacc) * s1_3;
        o31 += (float)dot4add_i8packed(x4, w1.y, zacc) * s1_3;
        o32 += (float)dot4add_i8packed(x4, w1.z, zacc) * s1_3;
        o33 += (float)dot4add_i8packed(x4, w1.w, zacc) * s1_3;
        o40 += (float)dot4add_i8packed(x5, w1.x, zacc) * s1_4;
        o41 += (float)dot4add_i8packed(x5, w1.y, zacc) * s1_4;
        o42 += (float)dot4add_i8packed(x5, w1.z, zacc) * s1_4;
        o43 += (float)dot4add_i8packed(x5, w1.w, zacc) * s1_4;
        o50 += (float)dot4add_i8packed(x6, w1.x, zacc) * s1_5;
        o51 += (float)dot4add_i8packed(x6, w1.y, zacc) * s1_5;
        o52 += (float)dot4add_i8packed(x6, w1.z, zacc) * s1_5;
        o53 += (float)dot4add_i8packed(x6, w1.w, zacc) * s1_5;
        o60 += (float)dot4add_i8packed(x7, w1.x, zacc) * s1_6;
        o61 += (float)dot4add_i8packed(x7, w1.y, zacc) * s1_6;
        o62 += (float)dot4add_i8packed(x7, w1.z, zacc) * s1_6;
        o63 += (float)dot4add_i8packed(x7, w1.w, zacc) * s1_6;
        o70 += (float)dot4add_i8packed(x8, w1.x, zacc) * s1_7;
        o71 += (float)dot4add_i8packed(x8, w1.y, zacc) * s1_7;
        o72 += (float)dot4add_i8packed(x8, w1.z, zacc) * s1_7;
        o73 += (float)dot4add_i8packed(x8, w1.w, zacc) * s1_7;
        // kw = 2 tap: output col c reads input col c+2.
        uint4 w2 = c_weights_raw.Load4((w_row_base + 2u * kC4out) << 4);
        float s2_0=0,s2_1=0,s2_2=0,s2_3=0,s2_4=0,s2_5=0,s2_6=0,s2_7=0;
        if (row_inner) {
          s2_0 = asfloat(c_pos_scales.Load((scales_base + rr * 8u + 1u) << 2));
          s2_1 = asfloat(c_pos_scales.Load((scales_base + rr * 8u + 2u) << 2));
          s2_2 = asfloat(c_pos_scales.Load((scales_base + rr * 8u + 3u) << 2));
          s2_3 = asfloat(c_pos_scales.Load((scales_base + rr * 8u + 4u) << 2));
          s2_4 = asfloat(c_pos_scales.Load((scales_base + rr * 8u + 5u) << 2));
          s2_5 = asfloat(c_pos_scales.Load((scales_base + rr * 8u + 6u) << 2));
          s2_6 = asfloat(c_pos_scales.Load((scales_base + rr * 8u + 7u) << 2));
        }
        o00 += (float)dot4add_i8packed(x2, w2.x, zacc) * s2_0;
        o01 += (float)dot4add_i8packed(x2, w2.y, zacc) * s2_0;
        o02 += (float)dot4add_i8packed(x2, w2.z, zacc) * s2_0;
        o03 += (float)dot4add_i8packed(x2, w2.w, zacc) * s2_0;
        o10 += (float)dot4add_i8packed(x3, w2.x, zacc) * s2_1;
        o11 += (float)dot4add_i8packed(x3, w2.y, zacc) * s2_1;
        o12 += (float)dot4add_i8packed(x3, w2.z, zacc) * s2_1;
        o13 += (float)dot4add_i8packed(x3, w2.w, zacc) * s2_1;
        o20 += (float)dot4add_i8packed(x4, w2.x, zacc) * s2_2;
        o21 += (float)dot4add_i8packed(x4, w2.y, zacc) * s2_2;
        o22 += (float)dot4add_i8packed(x4, w2.z, zacc) * s2_2;
        o23 += (float)dot4add_i8packed(x4, w2.w, zacc) * s2_2;
        o30 += (float)dot4add_i8packed(x5, w2.x, zacc) * s2_3;
        o31 += (float)dot4add_i8packed(x5, w2.y, zacc) * s2_3;
        o32 += (float)dot4add_i8packed(x5, w2.z, zacc) * s2_3;
        o33 += (float)dot4add_i8packed(x5, w2.w, zacc) * s2_3;
        o40 += (float)dot4add_i8packed(x6, w2.x, zacc) * s2_4;
        o41 += (float)dot4add_i8packed(x6, w2.y, zacc) * s2_4;
        o42 += (float)dot4add_i8packed(x6, w2.z, zacc) * s2_4;
        o43 += (float)dot4add_i8packed(x6, w2.w, zacc) * s2_4;
        o50 += (float)dot4add_i8packed(x7, w2.x, zacc) * s2_5;
        o51 += (float)dot4add_i8packed(x7, w2.y, zacc) * s2_5;
        o52 += (float)dot4add_i8packed(x7, w2.z, zacc) * s2_5;
        o53 += (float)dot4add_i8packed(x7, w2.w, zacc) * s2_5;
        o60 += (float)dot4add_i8packed(x8, w2.x, zacc) * s2_6;
        o61 += (float)dot4add_i8packed(x8, w2.y, zacc) * s2_6;
        o62 += (float)dot4add_i8packed(x8, w2.z, zacc) * s2_6;
        o63 += (float)dot4add_i8packed(x8, w2.w, zacc) * s2_6;
        o70 += (float)dot4add_i8packed(x9, w2.x, zacc) * s2_7;
        o71 += (float)dot4add_i8packed(x9, w2.y, zacc) * s2_7;
        o72 += (float)dot4add_i8packed(x9, w2.z, zacc) * s2_7;
        o73 += (float)dot4add_i8packed(x9, w2.w, zacc) * s2_7;
      }
    }
    GroupMemoryBarrierWithGroupSync();
  }
  const uint pix_byte = ty * 32u;
  const uint n_byte = n * COUT_ * 256u;
  const float2 sb0 = float2(c_scale_bias[co_rd * 2u], c_scale_bias[co_rd * 2u + 1u]);
  const float2 sb1 = float2(c_scale_bias[(co_rd + 1u) * 2u], c_scale_bias[(co_rd + 1u) * 2u + 1u]);
  const float2 sb2 = float2(c_scale_bias[(co_rd + 2u) * 2u], c_scale_bias[(co_rd + 2u) * 2u + 1u]);
  const float2 sb3 = float2(c_scale_bias[(co_rd + 3u) * 2u], c_scale_bias[(co_rd + 3u) * 2u + 1u]);
  if (co0 < COUT_) {
    const uint off0 = n_byte + co0 * 256u + pix_byte;
    c_dst_raw.Store4(off0 + 0u, asuint(float4(Activate(sb0.x * o00 + sb0.y), Activate(sb0.x * o10 + sb0.y), Activate(sb0.x * o20 + sb0.y), Activate(sb0.x * o30 + sb0.y))));
    c_dst_raw.Store4(off0 + 16u, asuint(float4(Activate(sb0.x * o40 + sb0.y), Activate(sb0.x * o50 + sb0.y), Activate(sb0.x * o60 + sb0.y), Activate(sb0.x * o70 + sb0.y))));
    const uint off1 = n_byte + (co0 + 1u) * 256u + pix_byte;
    c_dst_raw.Store4(off1 + 0u, asuint(float4(Activate(sb1.x * o01 + sb1.y), Activate(sb1.x * o11 + sb1.y), Activate(sb1.x * o21 + sb1.y), Activate(sb1.x * o31 + sb1.y))));
    c_dst_raw.Store4(off1 + 16u, asuint(float4(Activate(sb1.x * o41 + sb1.y), Activate(sb1.x * o51 + sb1.y), Activate(sb1.x * o61 + sb1.y), Activate(sb1.x * o71 + sb1.y))));
    const uint off2 = n_byte + (co0 + 2u) * 256u + pix_byte;
    c_dst_raw.Store4(off2 + 0u, asuint(float4(Activate(sb2.x * o02 + sb2.y), Activate(sb2.x * o12 + sb2.y), Activate(sb2.x * o22 + sb2.y), Activate(sb2.x * o32 + sb2.y))));
    c_dst_raw.Store4(off2 + 16u, asuint(float4(Activate(sb2.x * o42 + sb2.y), Activate(sb2.x * o52 + sb2.y), Activate(sb2.x * o62 + sb2.y), Activate(sb2.x * o72 + sb2.y))));
    const uint off3 = n_byte + (co0 + 3u) * 256u + pix_byte;
    c_dst_raw.Store4(off3 + 0u, asuint(float4(Activate(sb3.x * o03 + sb3.y), Activate(sb3.x * o13 + sb3.y), Activate(sb3.x * o23 + sb3.y), Activate(sb3.x * o33 + sb3.y))));
    c_dst_raw.Store4(off3 + 16u, asuint(float4(Activate(sb3.x * o43 + sb3.y), Activate(sb3.x * o53 + sb3.y), Activate(sb3.x * o63 + sb3.y), Activate(sb3.x * o73 + sb3.y))));
  }
}

// Entry 6: Dynamic 3x3 conv + dequant + bias -> FP32 NCHW (no activation).
// Same traversal as Entry 5; the activation is applied by the caller path.
[numthreads(16, 8, 1)]
void Dp4aConvDynPosFloatNchw(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID) {
  const uint n = gid.y;
  if (n >= c_batch) return;
  const uint tx = tid.x;
  const uint ty = tid.y;
  const uint dst_c4 = gid.x * 16u + tx;
  const uint co0 = dst_c4 * 4u;
  const uint co_rd = min(co0, COUT_ - 4u);
  const uint dst_c4_rd = co_rd >> 2u;
  const uint board_base_in = n * 100u * kC4in;
  const uint scales_base = n * 64u;

  float o00 = 0, o01 = 0, o02 = 0, o03 = 0;
  float o10 = 0, o11 = 0, o12 = 0, o13 = 0;
  float o20 = 0, o21 = 0, o22 = 0, o23 = 0;
  float o30 = 0, o31 = 0, o32 = 0, o33 = 0;
  float o40 = 0, o41 = 0, o42 = 0, o43 = 0;
  float o50 = 0, o51 = 0, o52 = 0, o53 = 0;
  float o60 = 0, o61 = 0, o62 = 0, o63 = 0;
  float o70 = 0, o71 = 0, o72 = 0, o73 = 0;


  // Tap-split traversal mirrors Dp4aConv3x3Requant's proven k4-outer nest
  // (a tap-outer nest hung the Iris Xe driver here), folding each tap
  // straight into the float accumulators with its input-position scale.
  // NOTE: dot4add_i8packed's accumulator must be a variable (zacc); a
  // literal 0 there crashes DXC (internal compiler error on this toolchain).
  [loop]
  for (uint c4_tile = 0u; c4_tile < kC4in; c4_tile += 16u) {
    for (uint p = ty; p < 100u; p += 8u) {
      sh_act[tx][p] = c_src_nhwc[board_base_in + p * kC4in + (c4_tile + tx)];
    }
    GroupMemoryBarrierWithGroupSync();

    [loop]
    for (uint k4 = 0u; k4 < 16u; ++k4) {
      const uint w_k_base = (c4_tile + k4) * 9u * kC4out + dst_c4_rd;

      [loop]
      for (uint kh = 0u; kh < 3u; ++kh) {
        const uint p_row = (ty + kh) * 10u;
        const uint x0 = sh_act[k4][p_row + 0u];
        const uint x1 = sh_act[k4][p_row + 1u];
        const uint x2 = sh_act[k4][p_row + 2u];
        const uint x3 = sh_act[k4][p_row + 3u];
        const uint x4 = sh_act[k4][p_row + 4u];
        const uint x5 = sh_act[k4][p_row + 5u];
        const uint x6 = sh_act[k4][p_row + 6u];
        const uint x7 = sh_act[k4][p_row + 7u];
        const uint x8 = sh_act[k4][p_row + 8u];
        const uint x9 = sh_act[k4][p_row + 9u];

        const uint w_row_base = w_k_base + kh * 3u * kC4out;
        const uint ir = ty + kh;
        const bool row_inner = (ir >= 1u && ir <= 8u);
        const uint rr = min(max(ir, 1u), 8u) - 1u;
        int zacc = 0;
        // kw = 0 tap: output col c reads input col c+0.
        uint4 w0 = c_weights_raw.Load4((w_row_base + 0u * kC4out) << 4);
        float s0_0=0,s0_1=0,s0_2=0,s0_3=0,s0_4=0,s0_5=0,s0_6=0,s0_7=0;
        if (row_inner) {
          s0_1 = asfloat(c_pos_scales.Load((scales_base + rr * 8u + 0u) << 2));
          s0_2 = asfloat(c_pos_scales.Load((scales_base + rr * 8u + 1u) << 2));
          s0_3 = asfloat(c_pos_scales.Load((scales_base + rr * 8u + 2u) << 2));
          s0_4 = asfloat(c_pos_scales.Load((scales_base + rr * 8u + 3u) << 2));
          s0_5 = asfloat(c_pos_scales.Load((scales_base + rr * 8u + 4u) << 2));
          s0_6 = asfloat(c_pos_scales.Load((scales_base + rr * 8u + 5u) << 2));
          s0_7 = asfloat(c_pos_scales.Load((scales_base + rr * 8u + 6u) << 2));
        }
        o00 += (float)dot4add_i8packed(x0, w0.x, zacc) * s0_0;
        o01 += (float)dot4add_i8packed(x0, w0.y, zacc) * s0_0;
        o02 += (float)dot4add_i8packed(x0, w0.z, zacc) * s0_0;
        o03 += (float)dot4add_i8packed(x0, w0.w, zacc) * s0_0;
        o10 += (float)dot4add_i8packed(x1, w0.x, zacc) * s0_1;
        o11 += (float)dot4add_i8packed(x1, w0.y, zacc) * s0_1;
        o12 += (float)dot4add_i8packed(x1, w0.z, zacc) * s0_1;
        o13 += (float)dot4add_i8packed(x1, w0.w, zacc) * s0_1;
        o20 += (float)dot4add_i8packed(x2, w0.x, zacc) * s0_2;
        o21 += (float)dot4add_i8packed(x2, w0.y, zacc) * s0_2;
        o22 += (float)dot4add_i8packed(x2, w0.z, zacc) * s0_2;
        o23 += (float)dot4add_i8packed(x2, w0.w, zacc) * s0_2;
        o30 += (float)dot4add_i8packed(x3, w0.x, zacc) * s0_3;
        o31 += (float)dot4add_i8packed(x3, w0.y, zacc) * s0_3;
        o32 += (float)dot4add_i8packed(x3, w0.z, zacc) * s0_3;
        o33 += (float)dot4add_i8packed(x3, w0.w, zacc) * s0_3;
        o40 += (float)dot4add_i8packed(x4, w0.x, zacc) * s0_4;
        o41 += (float)dot4add_i8packed(x4, w0.y, zacc) * s0_4;
        o42 += (float)dot4add_i8packed(x4, w0.z, zacc) * s0_4;
        o43 += (float)dot4add_i8packed(x4, w0.w, zacc) * s0_4;
        o50 += (float)dot4add_i8packed(x5, w0.x, zacc) * s0_5;
        o51 += (float)dot4add_i8packed(x5, w0.y, zacc) * s0_5;
        o52 += (float)dot4add_i8packed(x5, w0.z, zacc) * s0_5;
        o53 += (float)dot4add_i8packed(x5, w0.w, zacc) * s0_5;
        o60 += (float)dot4add_i8packed(x6, w0.x, zacc) * s0_6;
        o61 += (float)dot4add_i8packed(x6, w0.y, zacc) * s0_6;
        o62 += (float)dot4add_i8packed(x6, w0.z, zacc) * s0_6;
        o63 += (float)dot4add_i8packed(x6, w0.w, zacc) * s0_6;
        o70 += (float)dot4add_i8packed(x7, w0.x, zacc) * s0_7;
        o71 += (float)dot4add_i8packed(x7, w0.y, zacc) * s0_7;
        o72 += (float)dot4add_i8packed(x7, w0.z, zacc) * s0_7;
        o73 += (float)dot4add_i8packed(x7, w0.w, zacc) * s0_7;
        // kw = 1 tap: output col c reads input col c+1.
        uint4 w1 = c_weights_raw.Load4((w_row_base + 1u * kC4out) << 4);
        float s1_0=0,s1_1=0,s1_2=0,s1_3=0,s1_4=0,s1_5=0,s1_6=0,s1_7=0;
        if (row_inner) {
          s1_0 = asfloat(c_pos_scales.Load((scales_base + rr * 8u + 0u) << 2));
          s1_1 = asfloat(c_pos_scales.Load((scales_base + rr * 8u + 1u) << 2));
          s1_2 = asfloat(c_pos_scales.Load((scales_base + rr * 8u + 2u) << 2));
          s1_3 = asfloat(c_pos_scales.Load((scales_base + rr * 8u + 3u) << 2));
          s1_4 = asfloat(c_pos_scales.Load((scales_base + rr * 8u + 4u) << 2));
          s1_5 = asfloat(c_pos_scales.Load((scales_base + rr * 8u + 5u) << 2));
          s1_6 = asfloat(c_pos_scales.Load((scales_base + rr * 8u + 6u) << 2));
          s1_7 = asfloat(c_pos_scales.Load((scales_base + rr * 8u + 7u) << 2));
        }
        o00 += (float)dot4add_i8packed(x1, w1.x, zacc) * s1_0;
        o01 += (float)dot4add_i8packed(x1, w1.y, zacc) * s1_0;
        o02 += (float)dot4add_i8packed(x1, w1.z, zacc) * s1_0;
        o03 += (float)dot4add_i8packed(x1, w1.w, zacc) * s1_0;
        o10 += (float)dot4add_i8packed(x2, w1.x, zacc) * s1_1;
        o11 += (float)dot4add_i8packed(x2, w1.y, zacc) * s1_1;
        o12 += (float)dot4add_i8packed(x2, w1.z, zacc) * s1_1;
        o13 += (float)dot4add_i8packed(x2, w1.w, zacc) * s1_1;
        o20 += (float)dot4add_i8packed(x3, w1.x, zacc) * s1_2;
        o21 += (float)dot4add_i8packed(x3, w1.y, zacc) * s1_2;
        o22 += (float)dot4add_i8packed(x3, w1.z, zacc) * s1_2;
        o23 += (float)dot4add_i8packed(x3, w1.w, zacc) * s1_2;
        o30 += (float)dot4add_i8packed(x4, w1.x, zacc) * s1_3;
        o31 += (float)dot4add_i8packed(x4, w1.y, zacc) * s1_3;
        o32 += (float)dot4add_i8packed(x4, w1.z, zacc) * s1_3;
        o33 += (float)dot4add_i8packed(x4, w1.w, zacc) * s1_3;
        o40 += (float)dot4add_i8packed(x5, w1.x, zacc) * s1_4;
        o41 += (float)dot4add_i8packed(x5, w1.y, zacc) * s1_4;
        o42 += (float)dot4add_i8packed(x5, w1.z, zacc) * s1_4;
        o43 += (float)dot4add_i8packed(x5, w1.w, zacc) * s1_4;
        o50 += (float)dot4add_i8packed(x6, w1.x, zacc) * s1_5;
        o51 += (float)dot4add_i8packed(x6, w1.y, zacc) * s1_5;
        o52 += (float)dot4add_i8packed(x6, w1.z, zacc) * s1_5;
        o53 += (float)dot4add_i8packed(x6, w1.w, zacc) * s1_5;
        o60 += (float)dot4add_i8packed(x7, w1.x, zacc) * s1_6;
        o61 += (float)dot4add_i8packed(x7, w1.y, zacc) * s1_6;
        o62 += (float)dot4add_i8packed(x7, w1.z, zacc) * s1_6;
        o63 += (float)dot4add_i8packed(x7, w1.w, zacc) * s1_6;
        o70 += (float)dot4add_i8packed(x8, w1.x, zacc) * s1_7;
        o71 += (float)dot4add_i8packed(x8, w1.y, zacc) * s1_7;
        o72 += (float)dot4add_i8packed(x8, w1.z, zacc) * s1_7;
        o73 += (float)dot4add_i8packed(x8, w1.w, zacc) * s1_7;
        // kw = 2 tap: output col c reads input col c+2.
        uint4 w2 = c_weights_raw.Load4((w_row_base + 2u * kC4out) << 4);
        float s2_0=0,s2_1=0,s2_2=0,s2_3=0,s2_4=0,s2_5=0,s2_6=0,s2_7=0;
        if (row_inner) {
          s2_0 = asfloat(c_pos_scales.Load((scales_base + rr * 8u + 1u) << 2));
          s2_1 = asfloat(c_pos_scales.Load((scales_base + rr * 8u + 2u) << 2));
          s2_2 = asfloat(c_pos_scales.Load((scales_base + rr * 8u + 3u) << 2));
          s2_3 = asfloat(c_pos_scales.Load((scales_base + rr * 8u + 4u) << 2));
          s2_4 = asfloat(c_pos_scales.Load((scales_base + rr * 8u + 5u) << 2));
          s2_5 = asfloat(c_pos_scales.Load((scales_base + rr * 8u + 6u) << 2));
          s2_6 = asfloat(c_pos_scales.Load((scales_base + rr * 8u + 7u) << 2));
        }
        o00 += (float)dot4add_i8packed(x2, w2.x, zacc) * s2_0;
        o01 += (float)dot4add_i8packed(x2, w2.y, zacc) * s2_0;
        o02 += (float)dot4add_i8packed(x2, w2.z, zacc) * s2_0;
        o03 += (float)dot4add_i8packed(x2, w2.w, zacc) * s2_0;
        o10 += (float)dot4add_i8packed(x3, w2.x, zacc) * s2_1;
        o11 += (float)dot4add_i8packed(x3, w2.y, zacc) * s2_1;
        o12 += (float)dot4add_i8packed(x3, w2.z, zacc) * s2_1;
        o13 += (float)dot4add_i8packed(x3, w2.w, zacc) * s2_1;
        o20 += (float)dot4add_i8packed(x4, w2.x, zacc) * s2_2;
        o21 += (float)dot4add_i8packed(x4, w2.y, zacc) * s2_2;
        o22 += (float)dot4add_i8packed(x4, w2.z, zacc) * s2_2;
        o23 += (float)dot4add_i8packed(x4, w2.w, zacc) * s2_2;
        o30 += (float)dot4add_i8packed(x5, w2.x, zacc) * s2_3;
        o31 += (float)dot4add_i8packed(x5, w2.y, zacc) * s2_3;
        o32 += (float)dot4add_i8packed(x5, w2.z, zacc) * s2_3;
        o33 += (float)dot4add_i8packed(x5, w2.w, zacc) * s2_3;
        o40 += (float)dot4add_i8packed(x6, w2.x, zacc) * s2_4;
        o41 += (float)dot4add_i8packed(x6, w2.y, zacc) * s2_4;
        o42 += (float)dot4add_i8packed(x6, w2.z, zacc) * s2_4;
        o43 += (float)dot4add_i8packed(x6, w2.w, zacc) * s2_4;
        o50 += (float)dot4add_i8packed(x7, w2.x, zacc) * s2_5;
        o51 += (float)dot4add_i8packed(x7, w2.y, zacc) * s2_5;
        o52 += (float)dot4add_i8packed(x7, w2.z, zacc) * s2_5;
        o53 += (float)dot4add_i8packed(x7, w2.w, zacc) * s2_5;
        o60 += (float)dot4add_i8packed(x8, w2.x, zacc) * s2_6;
        o61 += (float)dot4add_i8packed(x8, w2.y, zacc) * s2_6;
        o62 += (float)dot4add_i8packed(x8, w2.z, zacc) * s2_6;
        o63 += (float)dot4add_i8packed(x8, w2.w, zacc) * s2_6;
        o70 += (float)dot4add_i8packed(x9, w2.x, zacc) * s2_7;
        o71 += (float)dot4add_i8packed(x9, w2.y, zacc) * s2_7;
        o72 += (float)dot4add_i8packed(x9, w2.z, zacc) * s2_7;
        o73 += (float)dot4add_i8packed(x9, w2.w, zacc) * s2_7;
      }
    }
    GroupMemoryBarrierWithGroupSync();
  }
  const uint pix_byte = ty * 32u;
  const uint n_byte = n * COUT_ * 256u;
  const float2 sb0 = float2(c_scale_bias[co_rd * 2u], c_scale_bias[co_rd * 2u + 1u]);
  const float2 sb1 = float2(c_scale_bias[(co_rd + 1u) * 2u], c_scale_bias[(co_rd + 1u) * 2u + 1u]);
  const float2 sb2 = float2(c_scale_bias[(co_rd + 2u) * 2u], c_scale_bias[(co_rd + 2u) * 2u + 1u]);
  const float2 sb3 = float2(c_scale_bias[(co_rd + 3u) * 2u], c_scale_bias[(co_rd + 3u) * 2u + 1u]);
  if (co0 < COUT_) {
    const uint off0 = n_byte + co0 * 256u + pix_byte;
    c_dst_raw.Store4(off0 + 0u, asuint(float4(sb0.x * o00 + sb0.y, sb0.x * o10 + sb0.y, sb0.x * o20 + sb0.y, sb0.x * o30 + sb0.y)));
    c_dst_raw.Store4(off0 + 16u, asuint(float4(sb0.x * o40 + sb0.y, sb0.x * o50 + sb0.y, sb0.x * o60 + sb0.y, sb0.x * o70 + sb0.y)));
    const uint off1 = n_byte + (co0 + 1u) * 256u + pix_byte;
    c_dst_raw.Store4(off1 + 0u, asuint(float4(sb1.x * o01 + sb1.y, sb1.x * o11 + sb1.y, sb1.x * o21 + sb1.y, sb1.x * o31 + sb1.y)));
    c_dst_raw.Store4(off1 + 16u, asuint(float4(sb1.x * o41 + sb1.y, sb1.x * o51 + sb1.y, sb1.x * o61 + sb1.y, sb1.x * o71 + sb1.y)));
    const uint off2 = n_byte + (co0 + 2u) * 256u + pix_byte;
    c_dst_raw.Store4(off2 + 0u, asuint(float4(sb2.x * o02 + sb2.y, sb2.x * o12 + sb2.y, sb2.x * o22 + sb2.y, sb2.x * o32 + sb2.y)));
    c_dst_raw.Store4(off2 + 16u, asuint(float4(sb2.x * o42 + sb2.y, sb2.x * o52 + sb2.y, sb2.x * o62 + sb2.y, sb2.x * o72 + sb2.y)));
    const uint off3 = n_byte + (co0 + 3u) * 256u + pix_byte;
    c_dst_raw.Store4(off3 + 0u, asuint(float4(sb3.x * o03 + sb3.y, sb3.x * o13 + sb3.y, sb3.x * o23 + sb3.y, sb3.x * o33 + sb3.y)));
    c_dst_raw.Store4(off3 + 16u, asuint(float4(sb3.x * o43 + sb3.y, sb3.x * o53 + sb3.y, sb3.x * o63 + sb3.y, sb3.x * o73 + sb3.y)));
  }
}
)HLSL";

}  // namespace directml_backend
}  // namespace lczero
