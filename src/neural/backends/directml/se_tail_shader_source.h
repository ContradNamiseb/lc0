#pragma once

// Generated verbatim from shaders/se_tail.hlsl -- do not hand-edit;
// edit the .hlsl file and regenerate.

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
// Uses RWByteAddressBuffer Load4/Store4 for 100% coalesced 16-byte accesses
// over D3D12 root UAVs (safe in both FXC cs_5_1 and DXC cs_6_0).
#ifndef CHANNELS_
#define CHANNELS_ 128
#endif
#ifndef SE_FILTERS_
#define SE_FILTERS_ 32
#endif

RWByteAddressBuffer se_input : register(u0);
RWByteAddressBuffer skip_input : register(u1);
RWStructuredBuffer<float> w1 : register(u2);
RWStructuredBuffer<float> b1 : register(u3);
RWStructuredBuffer<float> w2 : register(u4);
RWStructuredBuffer<float> b2 : register(u5);
RWByteAddressBuffer tail_out : register(u6);

groupshared float avg[CHANNELS_];
groupshared float red_buf[CHANNELS_];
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

float4 Activate4(float4 v) {
#ifdef MISH_ACTIVATION
  float4 sp = max(v, 0.0f) + log(1.0f + exp(-abs(v)));
  return v * tanh(sp);
#else
  return max(v, 0.0f);
#endif
}

[numthreads(CHANNELS_, 1, 1)]
void SeTail(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID) {
  const uint n = gid.x;
  const uint c = tid.x;
  const uint sample_byte_base = n * CHANNELS_ * 256u;

  // Coalesced global average pooling: groups of 16 threads read the 16
  // contiguous float4s (256 bytes) of one channel at a time, eliminating
  // stride-64 scattered loads across SIMD16 waves.
  const uint lane16 = c & 15u;
  const uint grp16 = c >> 4;
  const uint num_grps = CHANNELS_ >> 4;
  for (uint iter = 0u; iter < 16u; ++iter) {
    const uint ch = iter * num_grps + grp16;
    const uint byte_off = sample_byte_base + ch * 256u + lane16 * 16u;
    const float4 v = asfloat(se_input.Load4(byte_off));
    red_buf[c] = (v.x + v.y) + (v.z + v.w);
    GroupMemoryBarrierWithGroupSync();
    if (lane16 < 8u) red_buf[c] += red_buf[c + 8u];
    GroupMemoryBarrierWithGroupSync();
    if (lane16 < 4u) red_buf[c] += red_buf[c + 4u];
    GroupMemoryBarrierWithGroupSync();
    if (lane16 < 2u) red_buf[c] += red_buf[c + 2u];
    GroupMemoryBarrierWithGroupSync();
    if (lane16 == 0u) {
      avg[ch] = (red_buf[c] + red_buf[c + 1u]) * (1.0f / 64.0f);
    }
    GroupMemoryBarrierWithGroupSync();
  }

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
  for (uint k = 0u; k < SE_FILTERS_; ++k) {
    const float hk = h1[k];
    gamma_pre += hk * w2[c * SE_FILTERS_ + k];
    beta += hk * w2[(CHANNELS_ + c) * SE_FILTERS_ + k];
  }
  gamma_sh[c] = 1.0f / (1.0f + exp(-gamma_pre));
  beta_sh[c] = beta;
  GroupMemoryBarrierWithGroupSync();

  // Coalesced float4 pixel-major final apply: 16 float4s per channel.
  for (uint idx4 = c; idx4 < CHANNELS_ * 16u; idx4 += CHANNELS_) {
    const uint cc = idx4 >> 4;
    const uint byte_off = sample_byte_base + idx4 * 16u;
    const float4 h2v = asfloat(se_input.Load4(byte_off));
    const float4 skv = asfloat(skip_input.Load4(byte_off));
    const float4 res = Activate4(gamma_sh[cc] * h2v + beta_sh[cc] + skv);
    tail_out.Store4(byte_off, asuint(res));
  }
}
)HLSL";

}  // namespace directml_backend
}  // namespace lczero
