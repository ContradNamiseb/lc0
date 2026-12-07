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
//   CHANNELS_       - C (must be a positive multiple of 64; e.g. 128 or 192)
//   MISH_ACTIVATION - define for Mish activation; otherwise ReLU.
#ifndef CHANNELS_
#define CHANNELS_ 192
#endif

static const uint kC4 = CHANNELS_ / 4u;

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
// Entry 1: Quantize FP32 NCHW [N, C, 8, 8] -> padded signed-int8 NHWC
//          [N, 10, 10, C/4] (uint32).
// Dispatch: (C / 64, N, 1)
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
    const uint base = n * CHANNELS_ * 64u + c * 64u + p;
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
  const uint board_base = n * 100u * kC4;

  for (uint p_idx = r_grp; p_idx < 64u; p_idx += 4u) {
    const uint r = (p_idx >> 3) + 1u;
    const uint c = (p_idx & 7u) + 1u;
    q_dst_nhwc[board_base + (r * 10u + c) * kC4 + dst_c4] =
        q_tile[p_idx][i_lane];
  }
  for (uint b_idx = r_grp; b_idx < 36u; b_idx += 4u) {
    q_dst_nhwc[board_base + kBorderIdx[b_idx] * kC4 + dst_c4] = q_s_pad_u32;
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
// Dispatch: (C / 64, N, 1)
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
  const uint board_base = n * 100u * kC4;

  int a00 = 0, a01 = 0, a02 = 0, a03 = 0;
  int a10 = 0, a11 = 0, a12 = 0, a13 = 0;
  int a20 = 0, a21 = 0, a22 = 0, a23 = 0;
  int a30 = 0, a31 = 0, a32 = 0, a33 = 0;
  int a40 = 0, a41 = 0, a42 = 0, a43 = 0;
  int a50 = 0, a51 = 0, a52 = 0, a53 = 0;
  int a60 = 0, a61 = 0, a62 = 0, a63 = 0;
  int a70 = 0, a71 = 0, a72 = 0, a73 = 0;

  [loop]
  for (uint c4_tile = 0u; c4_tile < kC4; c4_tile += 16u) {
    for (uint p = ty; p < 100u; p += 8u) {
      sh_act[tx][p] = c_src_nhwc[board_base + p * kC4 + (c4_tile + tx)];
    }
    GroupMemoryBarrierWithGroupSync();

    [loop]
    for (uint k4 = 0u; k4 < 16u; ++k4) {
      const uint w_k_base = (c4_tile + k4) * 9u * kC4 + dst_c4;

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

        const uint w_row_base = w_k_base + kh * 3u * kC4;
        uint4 w = c_weights_raw.Load4((w_row_base + 0u * kC4) << 4);
        DP4A_ROW_TAP(w, x0, x1, x2, x3, x4, x5, x6, x7);
        w = c_weights_raw.Load4((w_row_base + 1u * kC4) << 4);
        DP4A_ROW_TAP(w, x1, x2, x3, x4, x5, x6, x7, x8);
        w = c_weights_raw.Load4((w_row_base + 2u * kC4) << 4);
        DP4A_ROW_TAP(w, x2, x3, x4, x5, x6, x7, x8, x9);
      }
    }
    GroupMemoryBarrierWithGroupSync();
  }

  const float2 sb0 = float2(c_scale_bias[(co0 + 0u) * 2u], c_scale_bias[(co0 + 0u) * 2u + 1u]);
  const float2 sb1 = float2(c_scale_bias[(co0 + 1u) * 2u], c_scale_bias[(co0 + 1u) * 2u + 1u]);
  const float2 sb2 = float2(c_scale_bias[(co0 + 2u) * 2u], c_scale_bias[(co0 + 2u) * 2u + 1u]);
  const float2 sb3 = float2(c_scale_bias[(co0 + 3u) * 2u], c_scale_bias[(co0 + 3u) * 2u + 1u]);

  const uint out_r = ty + 1u;
  c_dst_raw.Store((board_base + (out_r * 10u + 1u) * kC4 + dst_c4) << 2, Pack4ChannelsS8(a00, a01, a02, a03, sb0, sb1, sb2, sb3, c_out_inv_scale, c_out_zp));
  c_dst_raw.Store((board_base + (out_r * 10u + 2u) * kC4 + dst_c4) << 2, Pack4ChannelsS8(a10, a11, a12, a13, sb0, sb1, sb2, sb3, c_out_inv_scale, c_out_zp));
  c_dst_raw.Store((board_base + (out_r * 10u + 3u) * kC4 + dst_c4) << 2, Pack4ChannelsS8(a20, a21, a22, a23, sb0, sb1, sb2, sb3, c_out_inv_scale, c_out_zp));
  c_dst_raw.Store((board_base + (out_r * 10u + 4u) * kC4 + dst_c4) << 2, Pack4ChannelsS8(a30, a31, a32, a33, sb0, sb1, sb2, sb3, c_out_inv_scale, c_out_zp));
  c_dst_raw.Store((board_base + (out_r * 10u + 5u) * kC4 + dst_c4) << 2, Pack4ChannelsS8(a40, a41, a42, a43, sb0, sb1, sb2, sb3, c_out_inv_scale, c_out_zp));
  c_dst_raw.Store((board_base + (out_r * 10u + 6u) * kC4 + dst_c4) << 2, Pack4ChannelsS8(a50, a51, a52, a53, sb0, sb1, sb2, sb3, c_out_inv_scale, c_out_zp));
  c_dst_raw.Store((board_base + (out_r * 10u + 7u) * kC4 + dst_c4) << 2, Pack4ChannelsS8(a60, a61, a62, a63, sb0, sb1, sb2, sb3, c_out_inv_scale, c_out_zp));
  c_dst_raw.Store((board_base + (out_r * 10u + 8u) * kC4 + dst_c4) << 2, Pack4ChannelsS8(a70, a71, a72, a73, sb0, sb1, sb2, sb3, c_out_inv_scale, c_out_zp));

  for (uint b_idx = ty; b_idx < 36u; b_idx += 8u) {
    c_dst_raw.Store((board_base + kBorderIdx[b_idx] * kC4 + dst_c4) << 2, c_out_s_pad_u32);
  }
}

// ===========================================================================
// Entry 3: Conv2 DP4A 3x3 + dequant + bias -> FP32 NCHW [N, C, 8, 8].
// Uses Store4 (16-byte vector stores, 4x fewer write transactions per row).
// Dispatch: (C / 64, N, 1)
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
  const uint board_base = n * 100u * kC4;

  int a00 = 0, a01 = 0, a02 = 0, a03 = 0;
  int a10 = 0, a11 = 0, a12 = 0, a13 = 0;
  int a20 = 0, a21 = 0, a22 = 0, a23 = 0;
  int a30 = 0, a31 = 0, a32 = 0, a33 = 0;
  int a40 = 0, a41 = 0, a42 = 0, a43 = 0;
  int a50 = 0, a51 = 0, a52 = 0, a53 = 0;
  int a60 = 0, a61 = 0, a62 = 0, a63 = 0;
  int a70 = 0, a71 = 0, a72 = 0, a73 = 0;

  [loop]
  for (uint c4_tile = 0u; c4_tile < kC4; c4_tile += 16u) {
    for (uint p = ty; p < 100u; p += 8u) {
      sh_act[tx][p] = c_src_nhwc[board_base + p * kC4 + (c4_tile + tx)];
    }
    GroupMemoryBarrierWithGroupSync();

    [loop]
    for (uint k4 = 0u; k4 < 16u; ++k4) {
      const uint w_k_base = (c4_tile + k4) * 9u * kC4 + dst_c4;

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

        const uint w_row_base = w_k_base + kh * 3u * kC4;
        uint4 w = c_weights_raw.Load4((w_row_base + 0u * kC4) << 4);
        DP4A_ROW_TAP(w, x0, x1, x2, x3, x4, x5, x6, x7);
        w = c_weights_raw.Load4((w_row_base + 1u * kC4) << 4);
        DP4A_ROW_TAP(w, x1, x2, x3, x4, x5, x6, x7, x8);
        w = c_weights_raw.Load4((w_row_base + 2u * kC4) << 4);
        DP4A_ROW_TAP(w, x2, x3, x4, x5, x6, x7, x8, x9);
      }
    }
    GroupMemoryBarrierWithGroupSync();
  }

  const uint pix_byte = ty * 32u;
  const uint n_byte = n * CHANNELS_ * 256u;

  const float2 sb0 = float2(c_scale_bias[(co0 + 0u) * 2u], c_scale_bias[(co0 + 0u) * 2u + 1u]);
  const uint off0 = n_byte + (co0 + 0u) * 256u + pix_byte;
  c_dst_raw.Store4(off0 + 0u, asuint(float4(sb0.x * (float)a00 + sb0.y, sb0.x * (float)a10 + sb0.y, sb0.x * (float)a20 + sb0.y, sb0.x * (float)a30 + sb0.y)));
  c_dst_raw.Store4(off0 + 16u, asuint(float4(sb0.x * (float)a40 + sb0.y, sb0.x * (float)a50 + sb0.y, sb0.x * (float)a60 + sb0.y, sb0.x * (float)a70 + sb0.y)));

  const float2 sb1 = float2(c_scale_bias[(co0 + 1u) * 2u], c_scale_bias[(co0 + 1u) * 2u + 1u]);
  const uint off1 = n_byte + (co0 + 1u) * 256u + pix_byte;
  c_dst_raw.Store4(off1 + 0u, asuint(float4(sb1.x * (float)a01 + sb1.y, sb1.x * (float)a11 + sb1.y, sb1.x * (float)a21 + sb1.y, sb1.x * (float)a31 + sb1.y)));
  c_dst_raw.Store4(off1 + 16u, asuint(float4(sb1.x * (float)a41 + sb1.y, sb1.x * (float)a51 + sb1.y, sb1.x * (float)a61 + sb1.y, sb1.x * (float)a71 + sb1.y)));

  const float2 sb2 = float2(c_scale_bias[(co0 + 2u) * 2u], c_scale_bias[(co0 + 2u) * 2u + 1u]);
  const uint off2 = n_byte + (co0 + 2u) * 256u + pix_byte;
  c_dst_raw.Store4(off2 + 0u, asuint(float4(sb2.x * (float)a02 + sb2.y, sb2.x * (float)a12 + sb2.y, sb2.x * (float)a22 + sb2.y, sb2.x * (float)a32 + sb2.y)));
  c_dst_raw.Store4(off2 + 16u, asuint(float4(sb2.x * (float)a42 + sb2.y, sb2.x * (float)a52 + sb2.y, sb2.x * (float)a62 + sb2.y, sb2.x * (float)a72 + sb2.y)));

  const float2 sb3 = float2(c_scale_bias[(co0 + 3u) * 2u], c_scale_bias[(co0 + 3u) * 2u + 1u]);
  const uint off3 = n_byte + (co0 + 3u) * 256u + pix_byte;
  c_dst_raw.Store4(off3 + 0u, asuint(float4(sb3.x * (float)a03 + sb3.y, sb3.x * (float)a13 + sb3.y, sb3.x * (float)a23 + sb3.y, sb3.x * (float)a33 + sb3.y)));
  c_dst_raw.Store4(off3 + 16u, asuint(float4(sb3.x * (float)a43 + sb3.y, sb3.x * (float)a53 + sb3.y, sb3.x * (float)a63 + sb3.y, sb3.x * (float)a73 + sb3.y)));
}
)HLSL";

}  // namespace directml_backend
}  // namespace lczero
