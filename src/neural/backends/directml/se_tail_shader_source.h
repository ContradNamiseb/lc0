#pragma once

// Generated verbatim from shaders/se_tail.hlsl by concatenating its exact
// bytes into a raw string literal -- do not hand-edit; edit the .hlsl file
// and regenerate.

namespace lczero {
namespace directml_backend {

inline constexpr char kSeTailShaderSource[] = R"HLSL(
// Fused squeeze-excitation + residual + activation tail for the SE-ResNet
// conv tower (T74/T79). Replaces the DML graph's Reduce -> Gemm -> Gemm ->
// Slice -> Sigmoid -> broadcast multiply/add -> activation chain with one
// dispatch per residual block.
//
// Layout: NCHW [N, C, 8, 8]. SE weights use the net's own storage:
//   w1[se_filter * C + in_channel]      ([SE_FILTERS, C])
//   w2[out_channel * SE_FILTERS + sf]   ([2*C, SE_FILTERS])
// One workgroup per sample; one thread per channel. CHANNELS_ and
// SE_FILTERS_ are compile-time defines supplied by SeTailLayer.
#ifndef CHANNELS_
#define CHANNELS_ 128
#endif
#ifndef SE_FILTERS_
#define SE_FILTERS_ 32
#endif

RWStructuredBuffer<float> se_input : register(u0);
RWStructuredBuffer<float> skip_input : register(u1);
RWStructuredBuffer<float> w1 : register(u2);
RWStructuredBuffer<float> b1 : register(u3);
RWStructuredBuffer<float> w2 : register(u4);
RWStructuredBuffer<float> b2 : register(u5);
RWStructuredBuffer<float> tail_out : register(u6);

groupshared float avg[CHANNELS_];
groupshared float h1[SE_FILTERS_];
groupshared float gamma_sh[CHANNELS_];
groupshared float beta_sh[CHANNELS_];

float Activate(float x) {
#ifdef MISH_ACTIVATION
  float softplus = (x > 0.0f ? x : 0.0f) + log(1.0f + exp(-abs(x)));
  return x * tanh(softplus);
#else
  return x > 0.0f ? x : 0.0f;
#endif
}

[numthreads(CHANNELS_, 1, 1)]
void SeTail(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID) {
  const uint n = gid.x;
  const uint c = tid.x;
  const uint plane = n * CHANNELS_ * 64u + c * 64u;

  float sum = 0.0f;
  for (uint i = 0; i < 64u; ++i) sum += se_input[plane + i];
  avg[c] = sum * (1.0f / 64.0f);
  GroupMemoryBarrierWithGroupSync();

  for (uint j = c; j < SE_FILTERS_; j += CHANNELS_) {
    float acc = b1[j];
    for (uint ci = 0; ci < CHANNELS_; ++ci) {
      acc += avg[ci] * w1[j * CHANNELS_ + ci];
    }
    h1[j] = Activate(acc);
  }
  GroupMemoryBarrierWithGroupSync();

  float gamma_pre = b2[c];
  float beta = b2[CHANNELS_ + c];
  for (uint j = 0; j < SE_FILTERS_; ++j) {
    const float hj = h1[j];
    gamma_pre += hj * w2[c * SE_FILTERS_ + j];
    beta += hj * w2[(CHANNELS_ + c) * SE_FILTERS_ + j];
  }
  gamma_sh[c] = 1.0f / (1.0f + exp(-gamma_pre));
  beta_sh[c] = beta;
  GroupMemoryBarrierWithGroupSync();

  // Pixel-major final apply: consecutive threads touch consecutive pixels,
  // coalescing the three NCHW streams instead of striding by 64 floats.
  for (uint idx = c; idx < CHANNELS_ * 64u; idx += CHANNELS_) {
    const uint p = idx & 63u;
    const uint cc = idx >> 6;
    const uint off = n * CHANNELS_ * 64u + cc * 64u + p;
    tail_out[off] =
        Activate(gamma_sh[cc] * se_input[off] + beta_sh[cc] + skip_input[off]);
  }
}
)HLSL";

}  // namespace directml_backend
}  // namespace lczero
