/*
  This file is part of Leela Chess Zero.
  Copyright (C) 2026 The LCZero Authors

  Leela Chess is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.

  Leela Chess is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with Leela Chess.  If not, see <http://www.gnu.org/licenses/>.
*/

// Shared helpers for the lc0 Vulkan compute kernels (GLSL 450, Vulkan 1.1+).
// fp16 tensors are always accessed through uint words +
// unpackHalf2x16/packHalf2x16, so no shader needs GL_EXT_shader_16bit_storage.
#ifndef LC0_COMMON_GLSL
#define LC0_COMMON_GLSL

// Activation ids (runtime push-constant selectors). Same formulas as the CPU
// reference: upstream 33195d50:src/neural/backends/shared/activation.cc:56-84.
const uint ACT_NONE = 0u;
const uint ACT_RELU = 1u;
const uint ACT_RELU2 = 2u;
const uint ACT_MISH = 3u;
const uint ACT_SELU = 4u;
const uint ACT_SWISH = 5u;
const uint ACT_SIGMOID = 6u;
const uint ACT_TANH = 7u;

// x * tanh(softplus(x)), written the way the CPU reference writes it (branch
// at -0.125, not the -0.6 of the CUDA kernel). Tail guards keep exp(x) and
// e*e finite for |x| > 20 (exp(20)^2 is still exact in fp32; for very negative
// x the result tends to 0, and for x > 20 mish(x) differs from x by < 1e-8).
float mish(float x) {
  if (x > 20.0f) return x;
  if (x < -20.0f) return 0.0f;
  float e = exp(x);
  float n = e * e + 2.0f * e;
  float d = x / (n + 2.0f);
  return (x <= -0.125f) ? (n * d) : (x - 2.0f * d);
}

float selu(float x) {
  const float alpha = 1.67326324f;
  const float scale = 1.05070098f;
  return (x > 0.0f) ? (scale * x) : (scale * alpha * (exp(x) - 1.0f));
}

float activate(float x, const uint act) {
  switch (act) {
    case ACT_RELU:
      return max(x, 0.0f);
    case ACT_RELU2: {
      float r = max(x, 0.0f);
      return r * r;
    }
    case ACT_MISH:
      return mish(x);
    case ACT_SELU:
      return selu(x);
    case ACT_SWISH:
      if (x < -88.0f) return 0.0f;
      if (x > 88.0f) return x;
      return x / (1.0f + exp(-x));
    case ACT_SIGMOID:
      return 1.0f / (1.0f + exp(-x));
    case ACT_TANH:
      return tanh(x);
    default:
      return x;
  }
}

// Clamps to the finite fp16 range and maps NaN to 0 so an overflowing FP16
// accumulation tile can never poison downstream FP32 reductions/stores.
vec4 sanitize_finite(vec4 v) {
  v = clamp(v, vec4(-65504.0f), vec4(65504.0f));
  return vec4(v.x == v.x ? v.x : 0.0f, v.y == v.y ? v.y : 0.0f,
              v.z == v.z ? v.z : 0.0f, v.w == v.w ? v.w : 0.0f);
}

// fp16 storage saturates to +/-Inf above 65504; clamp before packing so
// overflow from activation/bias paths stays a large finite fp16 instead.
uint packHalf2x16Clamped(vec2 v) {
  v = clamp(v, vec2(-65504.0f), vec2(65504.0f));
  v = vec2(v.x == v.x ? v.x : 0.0f, v.y == v.y ? v.y : 0.0f);
  return packHalf2x16(v);
}

#ifdef NO_SUBGROUPS
// Emulate a 16-lane subgroup reduction in workgroup shared memory for Vulkan
// 1.1 devices without VK_SUBGROUP_FEATURE_ARITHMETIC_BIT or with subgroupSize
// < 8 (e.g. ARM Mali-G71 Bifrost SG=4). Assumes local_size_x == 128 (8 virtual
// groups of 16 lanes). Every invocation in the workgroup must reach each
// reduction call uniformly.
#define LC0_SG_SIZE 16u
#define LC0_SG_LANE (gl_LocalInvocationIndex & 15u)
#define LC0_SG_ID (gl_LocalInvocationIndex >> 4u)
shared float lc0_sg_red[128];

float lc0_subgroup_add(float val) {
  const uint tid = gl_LocalInvocationIndex;
  const uint lane = tid & 15u;
  const uint base = tid & ~15u;
  lc0_sg_red[tid] = val;
  barrier();
  if (lane < 8u) lc0_sg_red[tid] += lc0_sg_red[tid + 8u];
  barrier();
  if (lane < 4u) lc0_sg_red[tid] += lc0_sg_red[tid + 4u];
  barrier();
  if (lane < 2u) lc0_sg_red[tid] += lc0_sg_red[tid + 2u];
  barrier();
  if (lane == 0u) lc0_sg_red[base] += lc0_sg_red[base + 1u];
  barrier();
  const float result = lc0_sg_red[base];
  barrier();
  return result;
}

float lc0_subgroup_max(float val) {
  const uint tid = gl_LocalInvocationIndex;
  const uint lane = tid & 15u;
  const uint base = tid & ~15u;
  lc0_sg_red[tid] = val;
  barrier();
  if (lane < 8u) lc0_sg_red[tid] = max(lc0_sg_red[tid], lc0_sg_red[tid + 8u]);
  barrier();
  if (lane < 4u) lc0_sg_red[tid] = max(lc0_sg_red[tid], lc0_sg_red[tid + 4u]);
  barrier();
  if (lane < 2u) lc0_sg_red[tid] = max(lc0_sg_red[tid], lc0_sg_red[tid + 2u]);
  barrier();
  if (lane == 0u) lc0_sg_red[base] = max(lc0_sg_red[base], lc0_sg_red[base + 1u]);
  barrier();
  const float result = lc0_sg_red[base];
  barrier();
  return result;
}
#else
#define LC0_SG_SIZE gl_SubgroupSize
#define LC0_SG_LANE gl_SubgroupInvocationID
#define LC0_SG_ID gl_SubgroupID
#define lc0_subgroup_add(v) subgroupAdd(v)
#define lc0_subgroup_max(v) subgroupMax(v)
#endif

#endif
