#pragma once

// Generated verbatim from shaders/ln_quantize.hlsl -- do not hand-edit;
// edit the .hlsl file and regenerate.

namespace lczero {
namespace directml_backend {

inline constexpr char kLnQuantizeShaderSource[] = R"HLSL(
// Fused LayerNorm + dynamic per-row symmetric int8 quantize for the DirectML
// backend.
//
// Computes exactly the y of the LayerNorm entry in layer_norm.hlsl:
//
//   t = act(input + bias) * alpha + skip
//   y = gamma * (t - mean) / sqrt(var + eps) + beta
//
// (population variance over the channel dimension, same reciprocal form --
// 1/sqrt rather than rsqrt, per that file's 2e-4 parity note), then applies
// the QuantizeDynRowFp32ToI8 contract from dp4a_gemm.hlsl in the same
// dispatch: scale = max(row_absmax, 1e-6) / 127, q = clamp(round(y / scale),
// -127, 127), packed 4 signed bytes per uint word plus one float scale per
// row.
//
// Why: the dynamic-row INT8 path (Smolgen MLP) normalizes into an fp32 buffer
// and immediately re-reads it in a separate quantize dispatch. That costs a
// dispatch plus a full [rows, channels] fp32 round-trip per site (two per
// encoder on transformer nets). This kernel keeps y in the row's groupshared
// tile (or recomputes it past LQ_MAX_CHANNELS, the same fallback LayerNorm
// uses) and emits packed int8 + scales directly.
//
// out_fp32 = 1 also stores y to output_buf (reserved for a future MHA-tail
// use, where the second LayerNorm still needs ln1 as its skip input); 0
// skips the fp32 store (Smolgen ln1/ln2, whose outputs feed only the
// quantizer). output_buf must still bind a valid address either way (a null
// root descriptor removes the device), it is simply never written when 0.
//
// Lives in its own file (rather than as a second entry in layer_norm.hlsl)
// because FXC codegen for one entry point is measurably sensitive to
// unrelated file content: appending this entry to layer_norm.hlsl shifted
// KDA parity outputs by ~2-5e-3 with zero changes to the LayerNorm entry or
// any caller. Separate translation units keep the proven kernels bit-stable.

#ifndef INPUT_TYPE4
#define INPUT_TYPE4 float4
#endif

#define LQ_GROUP_SIZE 64
// 1024 floats = 4KB of the 64KB shared local memory, matching LayerNorm.
#define LQ_MAX_CHANNELS 1024

#define LQ_FLAG_HAS_BIAS 1u
#define LQ_FLAG_HAS_SKIP 2u

// Mirrors lczero::ActivationFunction (neural/tables/activation_function.h).
#define LQ_ACT_DEFAULT 0u
#define LQ_ACT_MISH    1u
#define LQ_ACT_RELU    2u
#define LQ_ACT_NONE    3u
#define LQ_ACT_TANH    4u
#define LQ_ACT_SIGMOID 5u
#define LQ_ACT_SELU    6u
#define LQ_ACT_SWISH   7u
#define LQ_ACT_RELU_2  8u

cbuffer LayerNormQuantConstants : register(b0) {
  uint lq_rows;       // row count (tokens or batches)
  uint lq_channels;   // C, normalized over
  uint lq_flags;      // LQ_FLAG_*
  uint lq_activation; // LQ_ACT_*
  float lq_alpha;     // skip-connection scale
  float lq_eps;       // variance epsilon
  uint lq_out_fp32;   // 1 = also store fp32 y to output_buf
  uint lq_subrows;    // quantize sub-rows per LN row (1 = same granularity)
};

// All buffers stay in D3D12_RESOURCE_STATE_UNORDERED_ACCESS throughout this
// backend, so every input is a raw UAV root descriptor, not an SRV (same
// reason as layer_norm.hlsl).
RWStructuredBuffer<INPUT_TYPE4> lq_input : register(u0);
// bias/skip are always bound to a valid resource; when the corresponding
// LQ_FLAG_ bit is clear they alias lq_input and are never read.
RWStructuredBuffer<INPUT_TYPE4> lq_bias : register(u1);
RWStructuredBuffer<INPUT_TYPE4> lq_skip : register(u2);
RWStructuredBuffer<INPUT_TYPE4> lq_gamma : register(u3);
RWStructuredBuffer<INPUT_TYPE4> lq_beta : register(u4);
RWStructuredBuffer<INPUT_TYPE4> lq_output : register(u5);
// Packed signed int8 words and per-row scales (the Dp4aGemmLayer dynamic
// GEMM contract).
RWByteAddressBuffer lq_dst : register(u6);
RWByteAddressBuffer lq_scales : register(u7);

groupshared float4 lq_row4[LQ_MAX_CHANNELS / 4];
groupshared float lq_partial[LQ_GROUP_SIZE];
groupshared float lq_subinv[64];

float lq_activate(float x, uint act) {
  switch (act) {
    case LQ_ACT_RELU:
      return max(x, 0.0f);
    case LQ_ACT_MISH: {
      float sp = x > 20.0f ? x : log(1.0f + exp(x));
      return x * tanh(sp);
    }
    case LQ_ACT_TANH:
      return tanh(x);
    case LQ_ACT_SIGMOID:
      return 1.0f / (1.0f + exp(-x));
    case LQ_ACT_SELU: {
      const float kAlpha = 1.67326324f;
      const float kScale = 1.05070098f;
      return x > 0.0f ? kScale * x : kScale * kAlpha * (exp(x) - 1.0f);
    }
    case LQ_ACT_SWISH:
      return x / (1.0f + exp(-x));
    case LQ_ACT_RELU_2: {
      float r = max(x, 0.0f);
      return r * r;
    }
    default:  // LQ_ACT_NONE, LQ_ACT_DEFAULT
      return x;
  }
}

float4 lq_activate4(float4 x, uint act) {
  return float4(lq_activate(x.x, act), lq_activate(x.y, act),
                lq_activate(x.z, act), lq_activate(x.w, act));
}

// t as defined above, recomputed from global memory (the > LQ_MAX_CHANNELS
// path).
float4 lq_compute4(uint base4, uint c4, uint flags, uint act, float alpha) {
  float4 v = (float4)lq_input[base4 + c4];
  if ((flags & LQ_FLAG_HAS_BIAS) != 0u) {
    v += (float4)lq_bias[c4];
  }
  v = lq_activate4(v, act) * alpha;
  if ((flags & LQ_FLAG_HAS_SKIP) != 0u) {
    v += (float4)lq_skip[base4 + c4];
  }
  return v;
}

float lq_group_sum(float v, uint lane) {
#if __SHADER_TARGET_MAJOR >= 6
  // SM6 path: reduce inside each wave first, then combine the per-wave sums
  // through groupshared memory.
  const uint wave_size = WaveGetLaneCount();
  const uint lane_in_wave = WaveGetLaneIndex();
  const uint wave = lane / wave_size;
  const uint wave_count = (LQ_GROUP_SIZE + wave_size - 1u) / wave_size;
  const float wave_sum = WaveActiveSum(v);
  if (lane_in_wave == 0u) lq_partial[wave] = wave_sum;
  GroupMemoryBarrierWithGroupSync();
  float total = 0.0f;
  if (wave == 0u) {
    total = lane_in_wave < wave_count ? lq_partial[lane_in_wave] : 0.0f;
    total = WaveActiveSum(total);
  }
  if (lane == 0u) lq_partial[0] = total;
  GroupMemoryBarrierWithGroupSync();
  return lq_partial[0];
#else
  lq_partial[lane] = v;
  GroupMemoryBarrierWithGroupSync();
  [unroll]
  for (uint s = LQ_GROUP_SIZE / 2u; s > 0u; s >>= 1u) {
    if (lane < s) lq_partial[lane] += lq_partial[lane + s];
    GroupMemoryBarrierWithGroupSync();
  }
  float total = lq_partial[0];
  // The caller reuses lq_partial for the next reduction, so every lane must
  // be done reading before any lane writes again.
  GroupMemoryBarrierWithGroupSync();
  return total;
#endif
}

float lq_group_max(float v, uint lane) {
#if __SHADER_TARGET_MAJOR >= 6
  const uint wave_size = WaveGetLaneCount();
  const uint lane_in_wave = WaveGetLaneIndex();
  const uint wave = lane / wave_size;
  const uint wave_count = (LQ_GROUP_SIZE + wave_size - 1u) / wave_size;
  const float wave_max = WaveActiveMax(v);
  if (lane_in_wave == 0u) lq_partial[wave] = wave_max;
  GroupMemoryBarrierWithGroupSync();
  float total = 0.0f;
  if (wave == 0u) {
    total = lane_in_wave < wave_count ? lq_partial[lane_in_wave] : 0.0f;
    total = WaveActiveMax(total);
  }
  if (lane == 0u) lq_partial[0] = total;
  GroupMemoryBarrierWithGroupSync();
  return lq_partial[0];
#else
  lq_partial[lane] = v;
  GroupMemoryBarrierWithGroupSync();
  [unroll]
  for (uint s = LQ_GROUP_SIZE / 2u; s > 0u; s >>= 1u) {
    if (lane < s) lq_partial[lane] = max(lq_partial[lane], lq_partial[lane + s]);
    GroupMemoryBarrierWithGroupSync();
  }
  float total = lq_partial[0];
  GroupMemoryBarrierWithGroupSync();
  return total;
#endif
}

[numthreads(LQ_GROUP_SIZE, 1, 1)]
void LayerNormQuantizeDynRow(uint3 gtid : SV_GroupID, uint3 tid : SV_GroupThreadID) {
  const uint row = gtid.x;
  // Whole-group condition, so the barriers below are still uniformly
  // reached by every thread that survives.
  if (row >= lq_rows) return;

  const uint lane = tid.x;
  const uint c4_count = lq_channels >> 2;
  const uint base4 = row * c4_count;
  const bool cached = lq_channels <= LQ_MAX_CHANNELS;

  // 1. mean of t.
  float s = 0.0f;
  for (uint c4 = lane; c4 < c4_count; c4 += LQ_GROUP_SIZE) {
    const float4 v = lq_compute4(base4, c4, lq_flags, lq_activation, lq_alpha);
    if (cached) lq_row4[c4] = v;
    s += v.x + v.y + v.z + v.w;
  }
  if (cached) GroupMemoryBarrierWithGroupSync();
  s = lq_group_sum(s, lane);
  const float mean = s / (float)lq_channels;

  // 2. variance of t.
  float sq = 0.0f;
  for (uint c4 = lane; c4 < c4_count; c4 += LQ_GROUP_SIZE) {
    const float4 t =
        (cached ? lq_row4[c4]
                : lq_compute4(base4, c4, lq_flags, lq_activation, lq_alpha)) -
        mean;
    sq += dot(t, t);
  }
  sq = lq_group_sum(sq, lane);
  // 1/sqrt rather than rsqrt(): rsqrt is an approximation on some drivers and
  // this backend is held to a 2e-4 parity bar against BLAS.
  const float inv_std = 1.0f / sqrt(sq / (float)lq_channels + lq_eps);

  // 3. normalized y + per-sub-row absmax. y is cached over t (t is dead
  // after the variance) when it fits; sub-row u owns elements
  // [u*w, (u+1)*w) with w = channels/subrows. Sub-rows let one LN feed a
  // finer-grained quantizer (Smolgen ln2: LN over D2 = H*gen, quantized as
  // [B*H, gen]); subrows=1 is the same-granularity case. The c4 loops below
  // start at the sub-row's own base so every lane of the group works the
  // same sub-row together (no divergence).
  const uint sub = max(lq_subrows, 1u);
  const uint w = lq_channels / sub;
  const uint w4 = w >> 2;
  for (uint u = 0u; u < sub; ++u) {
    const uint u4 = u * w4;
    float mx = 0.0f;
    for (uint c4 = u4 + lane; c4 < u4 + w4; c4 += LQ_GROUP_SIZE) {
      const float4 t =
          cached ? lq_row4[c4]
                 : lq_compute4(base4, c4, lq_flags, lq_activation, lq_alpha);
      const float4 g = (float4)lq_gamma[c4];
      const float4 b = (float4)lq_beta[c4];
      const float4 y = (t - mean) * inv_std * g + b;
      if (cached) lq_row4[c4] = y;
      mx = max(mx, max(max(abs(y.x), abs(y.y)), max(abs(y.z), abs(y.w))));
    }
    mx = lq_group_max(mx, lane);
    if (lane == 0u) {
      // Same dynamic contract as QuantizeDynRowFp32ToI8 in dp4a_gemm.hlsl.
      const float sc = max(mx, 1e-6f) / 127.0f;
      lq_scales.Store((row * sub + u) << 2, asuint(sc));
      lq_subinv[u] = 1.0f / sc;
    }
    GroupMemoryBarrierWithGroupSync();
    const float inv = lq_subinv[u];

    // 4. pack this sub-row (from the cached y, or recomputed past
    // LQ_MAX_CHANNELS).
    for (uint c4 = u4 + lane; c4 < u4 + w4; c4 += LQ_GROUP_SIZE) {
      float4 y;
      if (cached) {
        y = lq_row4[c4];
      } else {
        const float4 t =
            lq_compute4(base4, c4, lq_flags, lq_activation, lq_alpha);
        const float4 g = (float4)lq_gamma[c4];
        const float4 b = (float4)lq_beta[c4];
        y = (t - mean) * inv_std * g + b;
      }
      const int4 q = clamp((int4)round(y * inv), -127, 127);
      const uint4 words = (uint4)(q & 255);
      lq_dst.Store(((row * sub + u) * w4 + (c4 - u4)) << 2,
                   words.x | (words.y << 8) | (words.z << 16) | (words.w << 24));
      if (lq_out_fp32 != 0u) {
        lq_output[base4 + c4] = (INPUT_TYPE4)y;
      }
    }
  }
}
)HLSL";

}  // namespace directml_backend
}  // namespace lczero
