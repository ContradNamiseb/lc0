#pragma once

namespace lczero {
namespace directml_backend {

inline constexpr char kKdaRmsGateShaderSource[] = R"HLSL(
// Fused RMS normalization and Sigmoid gating for the DirectML backend:
//
//   if (has_rms_norm)
//     x = x * rsqrt(mean(x^2) + eps) * gamma
//   if (has_gate)
//     x = x * sigmoid(gate)
//   output = x
//
// Fused into a single compute shader pass with groupshared row caching and
// parallel sum-of-squares reduction. Eliminates the ~10 composed DML graph nodes
// and multi-pass device memory streaming per encoder block.

#ifndef INPUT_TYPE
#define INPUT_TYPE float
#endif

#define RMS_GROUP_SIZE 64
#define RMS_MAX_CHANNELS 2048

#define RMS_FLAG_HAS_NORM 1u
#define RMS_FLAG_HAS_GATE 2u

cbuffer KdaRmsGateConstants : register(b0) {
  uint rows;        // token count, N * 64
  uint channels;    // VD = heads * value_dim
  uint flags;       // RMS_FLAG_*
  float eps;        // kda_rms_norm_epsilon_
};

RWStructuredBuffer<INPUT_TYPE> input_buf : register(u0);
RWStructuredBuffer<INPUT_TYPE> gate_buf : register(u1);
RWStructuredBuffer<INPUT_TYPE> gamma_buf : register(u2);
RWStructuredBuffer<INPUT_TYPE> output_buf : register(u3);

groupshared float row_cache[RMS_MAX_CHANNELS];
groupshared float partial_sum[RMS_GROUP_SIZE];

float rms_group_sum(float v, uint lane) {
  partial_sum[lane] = v;
  GroupMemoryBarrierWithGroupSync();
  [unroll]
  for (uint s = RMS_GROUP_SIZE / 2u; s > 0u; s >>= 1u) {
    if (lane < s) partial_sum[lane] += partial_sum[lane + s];
    GroupMemoryBarrierWithGroupSync();
  }
  float total = partial_sum[0];
  GroupMemoryBarrierWithGroupSync();
  return total;
}

[numthreads(RMS_GROUP_SIZE, 1, 1)]
void KdaRmsGate(uint3 gtid : SV_GroupID, uint3 tid : SV_GroupThreadID) {
  const uint row = gtid.x;
  if (row >= rows) return;

  const uint lane = tid.x;
  const uint base = row * channels;
  const bool cached = channels <= RMS_MAX_CHANNELS;

  float sum_sq = 0.0f;
  for (uint c = lane; c < channels; c += RMS_GROUP_SIZE) {
    float x = (float)input_buf[base + c];
    if (cached) row_cache[c] = x;
    sum_sq += x * x;
  }
  if (cached) GroupMemoryBarrierWithGroupSync();

  float inv_std = 1.0f;
  if ((flags & RMS_FLAG_HAS_NORM) != 0u) {
    sum_sq = rms_group_sum(sum_sq, lane);
    inv_std = 1.0f / sqrt(sum_sq / (float)channels + eps);
  }

  for (uint c2 = lane; c2 < channels; c2 += RMS_GROUP_SIZE) {
    float x = cached ? row_cache[c2] : (float)input_buf[base + c2];
    if ((flags & RMS_FLAG_HAS_NORM) != 0u) {
      x = x * inv_std * (float)gamma_buf[c2];
    }
    if ((flags & RMS_FLAG_HAS_GATE) != 0u) {
      float g = (float)gate_buf[base + c2];
      float sig = 1.0f / (1.0f + exp(-g));
      x = x * sig;
    }
    output_buf[base + c2] = (INPUT_TYPE)x;
  }
}
)HLSL";

}  // namespace directml_backend
}  // namespace lczero
