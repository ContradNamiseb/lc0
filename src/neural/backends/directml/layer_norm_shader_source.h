#pragma once

// Generated verbatim from shaders/layer_norm.hlsl by concatenating its exact
// bytes into a raw string literal -- do not hand-edit; edit the .hlsl file
// and regenerate.

namespace lczero {
namespace directml_backend {

inline constexpr char kLayerNormShaderSource[] = R"HLSL(
// Fused layer normalization for the DirectML backend, a direct port of the
// SYCL backend's layer_norm_kernel (common_kernels.dp.cpp):
//
//   t = act(input + bias) * alpha + skip
//   y = gamma * (t - mean) / sqrt(var + eps) + beta
//
// with mean/var taken over the channel dimension of each [row, channels]
// token row (population variance, matching DML's REDUCE_FUNCTION_AVERAGE).
//
// Why this is hand-written HLSL rather than a dml::Graph subexpression: the
// composed form needs ~10 DML nodes (bias add, activation, alpha scale, skip
// add, two Reduces, two broadcast views, Sqrt, Recip, two Mul, Add), and
// DirectML executes every node as its own dispatch with a barrier between,
// each one streaming the whole [tokens, channels] tensor through memory. One
// encoder's two LayerNorms therefore cost ~20 dispatches and ~16 full-tensor
// round trips for what is a single pass of arithmetic. This kernel does it in
// one dispatch and (for the common case) one read of the input.
//
// One thread group per token row; the row is cached in groupshared memory so
// passes 2 and 3 do not re-read global memory. Channels are processed four
// at a time: every shipped width here is a multiple of four, and the float4
// streams halve the instruction count and use 16-byte transactions on this
// bandwidth-bound kernel. Rows wider than LN_MAX_CHANNELS fall back to
// recomputing t from global memory.

#ifndef INPUT_TYPE4
#define INPUT_TYPE4 float4
#endif

#define LN_GROUP_SIZE 64
// 1024 floats = 4KB of the 64KB shared local memory. Every shipped MHA
// embedding is 256; the wider fallback stays correct for >1024 channels.
#define LN_MAX_CHANNELS 1024

#define LN_FLAG_HAS_BIAS 1u
#define LN_FLAG_HAS_SKIP 2u

// Mirrors lczero::ActivationFunction (neural/tables/activation_function.h).
#define LN_ACT_DEFAULT 0u
#define LN_ACT_MISH    1u
#define LN_ACT_RELU    2u
#define LN_ACT_NONE    3u
#define LN_ACT_TANH    4u
#define LN_ACT_SIGMOID 5u
#define LN_ACT_SELU    6u
#define LN_ACT_SWISH   7u
#define LN_ACT_RELU_2  8u

cbuffer LayerNormConstants : register(b0) {
  uint rows;        // token count, N * 64
  uint channels;    // C, normalized over
  uint flags;       // LN_FLAG_*
  uint activation;  // LN_ACT_*
  float alpha;      // skip-connection scale
  float eps;        // variance epsilon
  uint pad0;
  uint pad1;
};

// All buffers stay in D3D12_RESOURCE_STATE_UNORDERED_ACCESS throughout this
// backend, so every input is a raw UAV root descriptor, not an SRV.
RWStructuredBuffer<INPUT_TYPE4> input_buf : register(u0);
// bias/skip are always bound to a valid resource; when the corresponding
// LN_FLAG_ bit is clear they are aliases of input_buf and never read. A null
// root descriptor removes the device on this driver, so absence is a flag,
// not a null.
RWStructuredBuffer<INPUT_TYPE4> bias_buf : register(u1);
RWStructuredBuffer<INPUT_TYPE4> skip_buf : register(u2);
RWStructuredBuffer<INPUT_TYPE4> gamma_buf : register(u3);
RWStructuredBuffer<INPUT_TYPE4> beta_buf : register(u4);
RWStructuredBuffer<INPUT_TYPE4> output_buf : register(u5);

groupshared float4 ln_row4[LN_MAX_CHANNELS / 4];
groupshared float ln_partial[LN_GROUP_SIZE];

float ln_activate(float x, uint act) {
  switch (act) {
    case LN_ACT_RELU:
      return max(x, 0.0f);
    case LN_ACT_MISH: {
      // x * tanh(softplus(x)), the composition activate() uses; the
      // large-x guard keeps exp() from overflowing where softplus is
      // already linear.
      float sp = x > 20.0f ? x : log(1.0f + exp(x));
      return x * tanh(sp);
    }
    case LN_ACT_TANH:
      return tanh(x);
    case LN_ACT_SIGMOID:
      return 1.0f / (1.0f + exp(-x));
    case LN_ACT_SELU: {
      const float kAlpha = 1.67326324f;
      const float kScale = 1.05070098f;
      return x > 0.0f ? kScale * x : kScale * kAlpha * (exp(x) - 1.0f);
    }
    case LN_ACT_SWISH:
      return x / (1.0f + exp(-x));
    case LN_ACT_RELU_2: {
      float r = max(x, 0.0f);
      return r * r;
    }
    default:  // LN_ACT_NONE, LN_ACT_DEFAULT
      return x;
  }
}

float4 ln_activate4(float4 x, uint act) {
  return float4(ln_activate(x.x, act), ln_activate(x.y, act),
                ln_activate(x.z, act), ln_activate(x.w, act));
}

// t as defined above, recomputed from global memory (the > LN_MAX_CHANNELS
// path).
float4 ln_compute4(uint base4, uint c4) {
  float4 v = (float4)input_buf[base4 + c4];
  if ((flags & LN_FLAG_HAS_BIAS) != 0u) {
    v += (float4)bias_buf[c4];
  }
  v = ln_activate4(v, activation) * alpha;
  if ((flags & LN_FLAG_HAS_SKIP) != 0u) {
    v += (float4)skip_buf[base4 + c4];
  }
  return v;
}

float ln_group_sum(float v, uint lane) {
#if __SHADER_TARGET_MAJOR >= 6
  // SM6 path: reduce inside each wave first, then combine the per-wave sums
  // through groupshared memory. Two barriers instead of the tree's 2*log2(N)
  // (the tree costs 14 per row here; two reductions per row).
  const uint wave_size = WaveGetLaneCount();
  const uint lane_in_wave = WaveGetLaneIndex();
  const uint wave = lane / wave_size;
  const uint wave_count = (LN_GROUP_SIZE + wave_size - 1u) / wave_size;
  const float wave_sum = WaveActiveSum(v);
  if (lane_in_wave == 0u) ln_partial[wave] = wave_sum;
  GroupMemoryBarrierWithGroupSync();
  float total = 0.0f;
  if (wave == 0u) {
    total = lane_in_wave < wave_count ? ln_partial[lane_in_wave] : 0.0f;
    total = WaveActiveSum(total);
  }
  if (lane == 0u) ln_partial[0] = total;
  GroupMemoryBarrierWithGroupSync();
  return ln_partial[0];
#else
  ln_partial[lane] = v;
  GroupMemoryBarrierWithGroupSync();
  [unroll]
  for (uint s = LN_GROUP_SIZE / 2u; s > 0u; s >>= 1u) {
    if (lane < s) ln_partial[lane] += ln_partial[lane + s];
    GroupMemoryBarrierWithGroupSync();
  }
  float total = ln_partial[0];
  // The caller reuses ln_partial for the next reduction, so every lane must
  // be done reading before any lane writes again.
  GroupMemoryBarrierWithGroupSync();
  return total;
#endif
}

[numthreads(LN_GROUP_SIZE, 1, 1)]
void LayerNorm(uint3 gtid : SV_GroupID, uint3 tid : SV_GroupThreadID) {
  const uint row = gtid.x;
  // Whole-group condition, so the barriers below are still uniformly
  // reached by every thread that survives.
  if (row >= rows) return;

  const uint lane = tid.x;
  const uint c4_count = channels >> 2;
  const uint base4 = row * c4_count;
  const bool cached = channels <= LN_MAX_CHANNELS;

  // 1. mean of t
  float s = 0.0f;
  for (uint c4 = lane; c4 < c4_count; c4 += LN_GROUP_SIZE) {
    const float4 v = ln_compute4(base4, c4);
    if (cached) ln_row4[c4] = v;
    s += v.x + v.y + v.z + v.w;
  }
  if (cached) GroupMemoryBarrierWithGroupSync();
  s = ln_group_sum(s, lane);
  const float mean = s / (float)channels;

  // 2. variance of t
  float sq = 0.0f;
  for (uint c4 = lane; c4 < c4_count; c4 += LN_GROUP_SIZE) {
    const float4 v =
        (cached ? ln_row4[c4] : ln_compute4(base4, c4)) - mean;
    sq += dot(v, v);
  }
  sq = ln_group_sum(sq, lane);
  // 1/sqrt rather than rsqrt(): rsqrt is an approximation on some drivers and
  // this backend is held to a 2e-4 parity bar against BLAS.
  const float inv_std = 1.0f / sqrt(sq / (float)channels + eps);

  // 3. normalize, scale, shift
  for (uint c4 = lane; c4 < c4_count; c4 += LN_GROUP_SIZE) {
    const float4 t = cached ? ln_row4[c4] : ln_compute4(base4, c4);
    const float4 g = (float4)gamma_buf[c4];
    const float4 b = (float4)beta_buf[c4];
    const float4 y = (t - mean) * inv_std * g + b;
    output_buf[base4 + c4] = (INPUT_TYPE4)y;
  }
}
)HLSL";

}  // namespace directml_backend
}  // namespace lczero
