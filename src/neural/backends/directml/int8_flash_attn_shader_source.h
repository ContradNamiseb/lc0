#pragma once

// Generated verbatim from shaders/int8_flash_attn.hlsl by concatenating its
// exact bytes into a raw string literal -- do not hand-edit; edit the .hlsl
// file and regenerate. Compiled at runtime with DXC (cs_6_4).

namespace lczero {
namespace directml_backend {

inline constexpr char kInt8FlashAttnShaderSource[] = R"HLSL(
// SM 6.4 DP4A INT8 FlashAttention for DirectML MHA blocks (D = 32, seq = 64).
// Mean(K)-smoothed INT8 K quantization follows Zhang et al. (ICLR 2025,
// SageAttention, arXiv:2410.02367; SageAttention2, arXiv:2411.10958); this
// kernel diverges by using per-row max-normalized q_P = round(127 * exp(s - m))
// with fused Smolgen bias.
//
// Replaces the head-split transpose, FP32 DML attention graph (QK^T +
// SmolgenBias + Softmax + Attn*V), and merge transpose with one SM 6.4
// compute shader:
//   1. Dynamic per-token symmetric INT8 Q and mean(K)-smoothed INT8 K.
//   2. DP4A QK^T (dot4add_i8packed) + SmolgenBias + single-pass in-wave
//      FP32 Softmax -> per-row signed INT8 P in [0, 127] (exact identity:
//      p / p_max = exp(s - row_max), zero per-element division).
//   3. Dynamic per-channel symmetric INT8 V (wave-packed across 4 rows).
//   4. DP4A P*V (dot4add_i8packed) -> coalesced FP32 token-major Store4.
//
// Workgroup: [numthreads(16, 8, 1)] = 128 threads per (head, batch).
// Requires WaveGetLaneCount() >= 16 (sub-group 16-lane butterfly reductions
// work identically on SIMD16, Wave32, and Wave64).

cbuffer Int8FlashAttnConstants : register(b0) {
  uint sa_batch;    // N
  uint sa_heads;    // H
  uint sa_has_bias; // 1 = add Smolgen bias, 0 = skip
  float sa_scale;   // 1 / sqrt(32)
};

RWByteAddressBuffer sa_qkv  : register(u0); // [N*64, 3*H*32] fp32
RWByteAddressBuffer sa_bias : register(u1); // [N*H, 64, 64] fp32
RWByteAddressBuffer sa_out  : register(u2); // [N*64, H*32] fp32

groupshared uint  s_q[8][65];
groupshared uint  s_k[8][65];
groupshared uint  s_p[64][17];
groupshared uint  s_v[16][33];
groupshared float s_part[8][32];
groupshared float s_kmean[32];
groupshared float s_q_scale[64];
groupshared float s_k_scale[64];
groupshared float s_p_scale[64];
groupshared float s_v_scale[32];

uint Pack4S8Dyn(int4 q) {
  uint4 s = (uint4)(q & 255);
  return s.x | (s.y << 8) | (s.z << 16) | (s.w << 24);
}

float Sub16Max(float v) {
  const uint lane = WaveGetLaneIndex();
  v = max(v, WaveReadLaneAt(v, lane ^ 1u));
  v = max(v, WaveReadLaneAt(v, lane ^ 2u));
  v = max(v, WaveReadLaneAt(v, lane ^ 4u));
  v = max(v, WaveReadLaneAt(v, lane ^ 8u));
  return v;
}

float Sub16Sum(float v) {
  const uint lane = WaveGetLaneIndex();
  v += WaveReadLaneAt(v, lane ^ 1u);
  v += WaveReadLaneAt(v, lane ^ 2u);
  v += WaveReadLaneAt(v, lane ^ 4u);
  v += WaveReadLaneAt(v, lane ^ 8u);
  return v;
}

float4 Sub8EvenOddSum4(float4 v) {
  const uint lane = WaveGetLaneIndex();
  v += WaveReadLaneAt(v, lane ^ 2u);
  v += WaveReadLaneAt(v, lane ^ 4u);
  v += WaveReadLaneAt(v, lane ^ 8u);
  return v;
}

float4 Sub8EvenOddMax4(float4 v) {
  const uint lane = WaveGetLaneIndex();
  v = max(v, WaveReadLaneAt(v, lane ^ 2u));
  v = max(v, WaveReadLaneAt(v, lane ^ 4u));
  v = max(v, WaveReadLaneAt(v, lane ^ 8u));
  return v;
}

uint4 Pack4RowsU4(int4 q, uint base_lane) {
  const uint4 u = (uint4)(q & 255);
  const uint4 b0 = WaveReadLaneAt(u, base_lane);
  const uint4 b1 = WaveReadLaneAt(u, base_lane + 2u);
  const uint4 b2 = WaveReadLaneAt(u, base_lane + 4u);
  const uint4 b3 = WaveReadLaneAt(u, base_lane + 6u);
  return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

#define SOFTMAX_QUANT_ROW(ACC, ROW_OFF)                                        \
  {                                                                            \
    const uint rr = r0 + (ROW_OFF);                                            \
    float4 s4 = float4(ACC) * (s_q_scale[rr] * k_sc4);                         \
    if (sa_has_bias != 0u) {                                                   \
      s4 += asfloat(sa_bias.Load4((bias_head + rr * 64u + col) << 2));         \
    }                                                                          \
    const float lmx = max(max(s4.x, s4.y), max(s4.z, s4.w));                   \
    const float rmx = Sub16Max(lmx);                                           \
    const float4 e4 = exp(s4 - rmx);                                           \
    const float rsum = Sub16Sum((e4.x + e4.y) + (e4.z + e4.w));                \
    const int4 qp = clamp((int4)round(e4 * 127.0f), 0, 127);                   \
    s_p[rr][tx] = Pack4S8Dyn(qp);                                              \
    if (tx == 0u) {                                                            \
      s_p_scale[rr] = 1.0f / (rsum * 127.0f);                                  \
    }                                                                          \
  }

[numthreads(16, 8, 1)]
void Int8FlashAttnD32(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
  const uint h = gid.x;
  const uint n = gid.y;
  if (h >= sa_heads || n >= sa_batch) return;

  const uint tx = tid.x;
  const uint ty = tid.y;
  const uint flat = (ty << 4) + tx;
  const uint lane = WaveGetLaneIndex();

  const uint HD = sa_heads * 32u;
  const uint b = n * sa_heads + h;
  const uint row = flat >> 1;      // 0..63
  const uint half_id = flat & 1u;  // 0 -> cols 0..15, 1 -> cols 16..31
  const uint c0 = half_id << 4;
  const uint k4_off = half_id << 2;
  const uint tok_base = (n * 64u + row) * 3u * HD + h * 32u + c0;

  // =========================================================================
  // Phase 1A: Load & dynamically quantize Q [64, 32] -> s_q[8][65]
  // =========================================================================
  {
    const uint qb = tok_base << 2;
    const float4 q0 = asfloat(sa_qkv.Load4(qb + 0u));
    const float4 q1 = asfloat(sa_qkv.Load4(qb + 16u));
    const float4 q2 = asfloat(sa_qkv.Load4(qb + 32u));
    const float4 q3 = asfloat(sa_qkv.Load4(qb + 48u));

    const float4 am = max(max(abs(q0), abs(q1)), max(abs(q2), abs(q3)));
    float mx = max(max(am.x, am.y), max(am.z, am.w));
    mx = max(mx, WaveReadLaneAt(mx, lane ^ 1u));
    const float q_sc = max(mx, 1e-6f) / 127.0f;
    const float q_inv = 1.0f / q_sc;
    if (half_id == 0u) {
      s_q_scale[row] = q_sc * sa_scale;
    }
    s_q[k4_off + 0u][row] = Pack4S8Dyn(clamp((int4)round(q0 * q_inv), -127, 127));
    s_q[k4_off + 1u][row] = Pack4S8Dyn(clamp((int4)round(q1 * q_inv), -127, 127));
    s_q[k4_off + 2u][row] = Pack4S8Dyn(clamp((int4)round(q2 * q_inv), -127, 127));
    s_q[k4_off + 3u][row] = Pack4S8Dyn(clamp((int4)round(q3 * q_inv), -127, 127));
  }

  // =========================================================================
  // Phase 1B: Load K [64, 32], compute mean(K), smooth & quantize -> s_k[8][65]
  // =========================================================================
  {
    const uint kb = (tok_base + HD) << 2;
    float4 k0 = asfloat(sa_qkv.Load4(kb + 0u));
    float4 k1 = asfloat(sa_qkv.Load4(kb + 16u));
    float4 k2 = asfloat(sa_qkv.Load4(kb + 32u));
    float4 k3 = asfloat(sa_qkv.Load4(kb + 48u));

    const float4 ks0 = Sub8EvenOddSum4(k0);
    const float4 ks1 = Sub8EvenOddSum4(k1);
    const float4 ks2 = Sub8EvenOddSum4(k2);
    const float4 ks3 = Sub8EvenOddSum4(k3);
    if (tx < 2u) {
      s_part[ty][c0 + 0u] = ks0.x;  s_part[ty][c0 + 1u] = ks0.y;
      s_part[ty][c0 + 2u] = ks0.z;  s_part[ty][c0 + 3u] = ks0.w;
      s_part[ty][c0 + 4u] = ks1.x;  s_part[ty][c0 + 5u] = ks1.y;
      s_part[ty][c0 + 6u] = ks1.z;  s_part[ty][c0 + 7u] = ks1.w;
      s_part[ty][c0 + 8u] = ks2.x;  s_part[ty][c0 + 9u] = ks2.y;
      s_part[ty][c0 + 10u] = ks2.z; s_part[ty][c0 + 11u] = ks2.w;
      s_part[ty][c0 + 12u] = ks3.x; s_part[ty][c0 + 13u] = ks3.y;
      s_part[ty][c0 + 14u] = ks3.z; s_part[ty][c0 + 15u] = ks3.w;
    }
    GroupMemoryBarrierWithGroupSync();

    if (flat < 32u) {
      float sum = s_part[0][flat] + s_part[1][flat] + s_part[2][flat] + s_part[3][flat] +
                  s_part[4][flat] + s_part[5][flat] + s_part[6][flat] + s_part[7][flat];
      s_kmean[flat] = sum * (1.0f / 64.0f);
    }
    GroupMemoryBarrierWithGroupSync();

    k0 -= float4(s_kmean[c0 + 0u],  s_kmean[c0 + 1u],  s_kmean[c0 + 2u],  s_kmean[c0 + 3u]);
    k1 -= float4(s_kmean[c0 + 4u],  s_kmean[c0 + 5u],  s_kmean[c0 + 6u],  s_kmean[c0 + 7u]);
    k2 -= float4(s_kmean[c0 + 8u],  s_kmean[c0 + 9u],  s_kmean[c0 + 10u], s_kmean[c0 + 11u]);
    k3 -= float4(s_kmean[c0 + 12u], s_kmean[c0 + 13u], s_kmean[c0 + 14u], s_kmean[c0 + 15u]);

    const float4 am = max(max(abs(k0), abs(k1)), max(abs(k2), abs(k3)));
    float mx = max(max(am.x, am.y), max(am.z, am.w));
    mx = max(mx, WaveReadLaneAt(mx, lane ^ 1u));
    const float k_sc = max(mx, 1e-6f) / 127.0f;
    const float k_inv = 1.0f / k_sc;
    if (half_id == 0u) {
      s_k_scale[row] = k_sc;
    }
    s_k[k4_off + 0u][row] = Pack4S8Dyn(clamp((int4)round(k0 * k_inv), -127, 127));
    s_k[k4_off + 1u][row] = Pack4S8Dyn(clamp((int4)round(k1 * k_inv), -127, 127));
    s_k[k4_off + 2u][row] = Pack4S8Dyn(clamp((int4)round(k2 * k_inv), -127, 127));
    s_k[k4_off + 3u][row] = Pack4S8Dyn(clamp((int4)round(k3 * k_inv), -127, 127));
  }
  GroupMemoryBarrierWithGroupSync();

  // =========================================================================
  // Phase 2: DP4A QK^T + SmolgenBias + In-Wave Softmax -> s_p[64][17]
  // =========================================================================
  {
    const uint r0 = ty << 3;
    const uint col = tx << 2;
    int4 acc0 = int4(0, 0, 0, 0);
    int4 acc1 = int4(0, 0, 0, 0);
    int4 acc2 = int4(0, 0, 0, 0);
    int4 acc3 = int4(0, 0, 0, 0);
    int4 acc4 = int4(0, 0, 0, 0);
    int4 acc5 = int4(0, 0, 0, 0);
    int4 acc6 = int4(0, 0, 0, 0);
    int4 acc7 = int4(0, 0, 0, 0);

    [unroll]
    for (uint kk = 0u; kk < 8u; ++kk) {
      const uint kv0 = s_k[kk][col + 0u];
      const uint kv1 = s_k[kk][col + 1u];
      const uint kv2 = s_k[kk][col + 2u];
      const uint kv3 = s_k[kk][col + 3u];

      const uint qv0 = s_q[kk][r0 + 0u];
      acc0.x = dot4add_i8packed(qv0, kv0, acc0.x);
      acc0.y = dot4add_i8packed(qv0, kv1, acc0.y);
      acc0.z = dot4add_i8packed(qv0, kv2, acc0.z);
      acc0.w = dot4add_i8packed(qv0, kv3, acc0.w);

      const uint qv1 = s_q[kk][r0 + 1u];
      acc1.x = dot4add_i8packed(qv1, kv0, acc1.x);
      acc1.y = dot4add_i8packed(qv1, kv1, acc1.y);
      acc1.z = dot4add_i8packed(qv1, kv2, acc1.z);
      acc1.w = dot4add_i8packed(qv1, kv3, acc1.w);

      const uint qv2 = s_q[kk][r0 + 2u];
      acc2.x = dot4add_i8packed(qv2, kv0, acc2.x);
      acc2.y = dot4add_i8packed(qv2, kv1, acc2.y);
      acc2.z = dot4add_i8packed(qv2, kv2, acc2.z);
      acc2.w = dot4add_i8packed(qv2, kv3, acc2.w);

      const uint qv3 = s_q[kk][r0 + 3u];
      acc3.x = dot4add_i8packed(qv3, kv0, acc3.x);
      acc3.y = dot4add_i8packed(qv3, kv1, acc3.y);
      acc3.z = dot4add_i8packed(qv3, kv2, acc3.z);
      acc3.w = dot4add_i8packed(qv3, kv3, acc3.w);

      const uint qv4 = s_q[kk][r0 + 4u];
      acc4.x = dot4add_i8packed(qv4, kv0, acc4.x);
      acc4.y = dot4add_i8packed(qv4, kv1, acc4.y);
      acc4.z = dot4add_i8packed(qv4, kv2, acc4.z);
      acc4.w = dot4add_i8packed(qv4, kv3, acc4.w);

      const uint qv5 = s_q[kk][r0 + 5u];
      acc5.x = dot4add_i8packed(qv5, kv0, acc5.x);
      acc5.y = dot4add_i8packed(qv5, kv1, acc5.y);
      acc5.z = dot4add_i8packed(qv5, kv2, acc5.z);
      acc5.w = dot4add_i8packed(qv5, kv3, acc5.w);

      const uint qv6 = s_q[kk][r0 + 6u];
      acc6.x = dot4add_i8packed(qv6, kv0, acc6.x);
      acc6.y = dot4add_i8packed(qv6, kv1, acc6.y);
      acc6.z = dot4add_i8packed(qv6, kv2, acc6.z);
      acc6.w = dot4add_i8packed(qv6, kv3, acc6.w);

      const uint qv7 = s_q[kk][r0 + 7u];
      acc7.x = dot4add_i8packed(qv7, kv0, acc7.x);
      acc7.y = dot4add_i8packed(qv7, kv1, acc7.y);
      acc7.z = dot4add_i8packed(qv7, kv2, acc7.z);
      acc7.w = dot4add_i8packed(qv7, kv3, acc7.w);
    }

    const float4 k_sc4 = float4(s_k_scale[col + 0u], s_k_scale[col + 1u],
                                s_k_scale[col + 2u], s_k_scale[col + 3u]);
    const uint bias_head = b * 4096u;
    SOFTMAX_QUANT_ROW(acc0, 0u)
    SOFTMAX_QUANT_ROW(acc1, 1u)
    SOFTMAX_QUANT_ROW(acc2, 2u)
    SOFTMAX_QUANT_ROW(acc3, 3u)
    SOFTMAX_QUANT_ROW(acc4, 4u)
    SOFTMAX_QUANT_ROW(acc5, 5u)
    SOFTMAX_QUANT_ROW(acc6, 6u)
    SOFTMAX_QUANT_ROW(acc7, 7u)
  }

  // =========================================================================
  // Phase 3: Load V [64, 32], per-channel INT8 quantize, wave-pack -> s_v[16][33]
  // =========================================================================
  {
    const uint vb = (tok_base + 2u * HD) << 2;
    const float4 v0 = asfloat(sa_qkv.Load4(vb + 0u));
    const float4 v1 = asfloat(sa_qkv.Load4(vb + 16u));
    const float4 v2 = asfloat(sa_qkv.Load4(vb + 32u));
    const float4 v3 = asfloat(sa_qkv.Load4(vb + 48u));

    const float4 vm0 = Sub8EvenOddMax4(abs(v0));
    const float4 vm1 = Sub8EvenOddMax4(abs(v1));
    const float4 vm2 = Sub8EvenOddMax4(abs(v2));
    const float4 vm3 = Sub8EvenOddMax4(abs(v3));
    if (tx < 2u) {
      s_part[ty][c0 + 0u] = vm0.x;  s_part[ty][c0 + 1u] = vm0.y;
      s_part[ty][c0 + 2u] = vm0.z;  s_part[ty][c0 + 3u] = vm0.w;
      s_part[ty][c0 + 4u] = vm1.x;  s_part[ty][c0 + 5u] = vm1.y;
      s_part[ty][c0 + 6u] = vm1.z;  s_part[ty][c0 + 7u] = vm1.w;
      s_part[ty][c0 + 8u] = vm2.x;  s_part[ty][c0 + 9u] = vm2.y;
      s_part[ty][c0 + 10u] = vm2.z; s_part[ty][c0 + 11u] = vm2.w;
      s_part[ty][c0 + 12u] = vm3.x; s_part[ty][c0 + 13u] = vm3.y;
      s_part[ty][c0 + 14u] = vm3.z; s_part[ty][c0 + 15u] = vm3.w;
    }
    GroupMemoryBarrierWithGroupSync();

    if (flat < 32u) {
      float mx = max(max(max(s_part[0][flat], s_part[1][flat]),
                         max(s_part[2][flat], s_part[3][flat])),
                     max(max(s_part[4][flat], s_part[5][flat]),
                         max(s_part[6][flat], s_part[7][flat])));
      s_v_scale[flat] = max(mx, 1e-6f) / 127.0f;
    }
    GroupMemoryBarrierWithGroupSync();

    const float4 iv0 = 1.0f / float4(s_v_scale[c0 + 0u],  s_v_scale[c0 + 1u],
                                     s_v_scale[c0 + 2u],  s_v_scale[c0 + 3u]);
    const float4 iv1 = 1.0f / float4(s_v_scale[c0 + 4u],  s_v_scale[c0 + 5u],
                                     s_v_scale[c0 + 6u],  s_v_scale[c0 + 7u]);
    const float4 iv2 = 1.0f / float4(s_v_scale[c0 + 8u],  s_v_scale[c0 + 9u],
                                     s_v_scale[c0 + 10u], s_v_scale[c0 + 11u]);
    const float4 iv3 = 1.0f / float4(s_v_scale[c0 + 12u], s_v_scale[c0 + 13u],
                                     s_v_scale[c0 + 14u], s_v_scale[c0 + 15u]);

    const int4 qv0 = clamp((int4)round(v0 * iv0), -127, 127);
    const int4 qv1 = clamp((int4)round(v1 * iv1), -127, 127);
    const int4 qv2 = clamp((int4)round(v2 * iv2), -127, 127);
    const int4 qv3 = clamp((int4)round(v3 * iv3), -127, 127);

    // Pack 4 consecutive rows (row & ~3 + 0..3) via non-divergent wave reads.
    const uint base_lane = lane & ~6u;
    const uint4 p0 = Pack4RowsU4(qv0, base_lane);
    const uint4 p1 = Pack4RowsU4(qv1, base_lane);
    const uint4 p2 = Pack4RowsU4(qv2, base_lane);
    const uint4 p3 = Pack4RowsU4(qv3, base_lane);
    if ((row & 3u) == 0u) {
      const uint j4 = row >> 2;
      s_v[j4][c0 + 0u] = p0.x;  s_v[j4][c0 + 1u] = p0.y;
      s_v[j4][c0 + 2u] = p0.z;  s_v[j4][c0 + 3u] = p0.w;
      s_v[j4][c0 + 4u] = p1.x;  s_v[j4][c0 + 5u] = p1.y;
      s_v[j4][c0 + 6u] = p1.z;  s_v[j4][c0 + 7u] = p1.w;
      s_v[j4][c0 + 8u] = p2.x;  s_v[j4][c0 + 9u] = p2.y;
      s_v[j4][c0 + 10u] = p2.z; s_v[j4][c0 + 11u] = p2.w;
      s_v[j4][c0 + 12u] = p3.x; s_v[j4][c0 + 13u] = p3.y;
      s_v[j4][c0 + 14u] = p3.z; s_v[j4][c0 + 15u] = p3.w;
    }
  }
  GroupMemoryBarrierWithGroupSync();

  // =========================================================================
  // Phase 4: DP4A P*V ([64,64] x [64,32] -> [64,32]) + coalesced Store4
  // =========================================================================
  {
    const uint oc = (tx & 7u) << 2;
    const uint or0 = ((ty << 1) + (tx >> 3)) << 2;

    int4 o0 = int4(0, 0, 0, 0);
    int4 o1 = int4(0, 0, 0, 0);
    int4 o2 = int4(0, 0, 0, 0);
    int4 o3 = int4(0, 0, 0, 0);

    [unroll]
    for (uint kk = 0u; kk < 16u; ++kk) {
      const uint vv0 = s_v[kk][oc + 0u];
      const uint vv1 = s_v[kk][oc + 1u];
      const uint vv2 = s_v[kk][oc + 2u];
      const uint vv3 = s_v[kk][oc + 3u];

      const uint pv0 = s_p[or0 + 0u][kk];
      o0.x = dot4add_i8packed(pv0, vv0, o0.x);
      o0.y = dot4add_i8packed(pv0, vv1, o0.y);
      o0.z = dot4add_i8packed(pv0, vv2, o0.z);
      o0.w = dot4add_i8packed(pv0, vv3, o0.w);

      const uint pv1 = s_p[or0 + 1u][kk];
      o1.x = dot4add_i8packed(pv1, vv0, o1.x);
      o1.y = dot4add_i8packed(pv1, vv1, o1.y);
      o1.z = dot4add_i8packed(pv1, vv2, o1.z);
      o1.w = dot4add_i8packed(pv1, vv3, o1.w);

      const uint pv2 = s_p[or0 + 2u][kk];
      o2.x = dot4add_i8packed(pv2, vv0, o2.x);
      o2.y = dot4add_i8packed(pv2, vv1, o2.y);
      o2.z = dot4add_i8packed(pv2, vv2, o2.z);
      o2.w = dot4add_i8packed(pv2, vv3, o2.w);

      const uint pv3 = s_p[or0 + 3u][kk];
      o3.x = dot4add_i8packed(pv3, vv0, o3.x);
      o3.y = dot4add_i8packed(pv3, vv1, o3.y);
      o3.z = dot4add_i8packed(pv3, vv2, o3.z);
      o3.w = dot4add_i8packed(pv3, vv3, o3.w);
    }

    const float4 vsc4 = float4(s_v_scale[oc + 0u], s_v_scale[oc + 1u],
                               s_v_scale[oc + 2u], s_v_scale[oc + 3u]);
    const uint out_col = h * 32u + oc;
    sa_out.Store4(((n * 64u + or0 + 0u) * HD + out_col) << 2,
                  asuint(float4(o0) * (s_p_scale[or0 + 0u] * vsc4)));
    sa_out.Store4(((n * 64u + or0 + 1u) * HD + out_col) << 2,
                  asuint(float4(o1) * (s_p_scale[or0 + 1u] * vsc4)));
    sa_out.Store4(((n * 64u + or0 + 2u) * HD + out_col) << 2,
                  asuint(float4(o2) * (s_p_scale[or0 + 2u] * vsc4)));
    sa_out.Store4(((n * 64u + or0 + 3u) * HD + out_col) << 2,
                  asuint(float4(o3) * (s_p_scale[or0 + 3u] * vsc4)));
  }
}
)HLSL";

}  // namespace directml_backend
}  // namespace lczero
