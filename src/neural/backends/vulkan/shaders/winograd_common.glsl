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

// Diagonally-rescaled Winograd F(4x4, 3x3) in-register FP32 transform helpers.
//
// Exact power-of-2 diagonal rescaling of Lavin F(4x4, 3x3):
//   alpha = [1/4, 1/4, 1/4, 1/2, 1/2, 1/4] on B^T
//   beta  = [4,   4,   4,   8,   8,   2  ] on G  (in vulkan_weights.cc)
//   inv(alpha * beta) = [1, 1, 1, 1/4, 1/4, 2] on A^T
// Reduces 2D V dynamic range by 14x, U condition ratio by ~100x, and A^T noise
// amplification by 16x for FP16 storage while keeping convolution algebra exact.
#ifndef LC0_WINOGRAD_COMMON_GLSL
#define LC0_WINOGRAD_COMMON_GLSL

void wino_bt_6(const float x0, const float x1, const float x2, const float x3,
               const float x4, const float x5, out float y0, out float y1,
               out float y2, out float y3, out float y4, out float y5) {
  y0 = x0 - 1.25f * x2 + 0.25f * x4;
  y1 = -(x1 + x2) + 0.25f * (x3 + x4);
  y2 = (x1 - x2) + 0.25f * (x4 - x3);
  y3 = -x1 - 0.5f * x2 + x3 + 0.5f * x4;
  y4 = x1 - 0.5f * x2 - x3 + 0.5f * x4;
  y5 = x1 - 1.25f * x3 + 0.25f * x5;
}

void wino_at_6(const float m0, const float m1, const float m2, const float m3,
               const float m4, const float m5, out float o0, out float o1,
               out float o2, out float o3) {
  const float s12 = m1 + m2;
  const float d12 = m1 - m2;
  const float s34 = m3 + m4;
  const float d34 = m3 - m4;
  o0 = m0 + s12 + 0.25f * s34;
  o1 = d12 + 0.5f * d34;
  o2 = s12 + s34;
  o3 = d12 + 2.0f * d34 + 2.0f * m5;
}

// Clamps to finite fp16 range (NaN -> 0) before casting to float16_t.
float16_t to_f16_clamped(const float x) {
  const float c = clamp(x, -65504.0f, 65504.0f);
  return float16_t(c == c ? c : 0.0f);
}

#endif
