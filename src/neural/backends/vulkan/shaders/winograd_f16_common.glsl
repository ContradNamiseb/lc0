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

#ifndef LC0_WINOGRAD_F16_COMMON_GLSL
#define LC0_WINOGRAD_F16_COMMON_GLSL

#include "winograd_common.glsl"

// Clamps to finite fp16 range (and maps NaN to 0) before casting to float16_t.
float16_t to_f16_clamped(const float x) {
  const float c = clamp(x, -65504.0f, 65504.0f);
  return float16_t(c == c ? c : 0.0f);
}

#endif
