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

#pragma once

#include <cstdint>

namespace lczero {
namespace vulkan_backend {

// Push-constant blocks matching the GLSL shaders byte for byte. Static sizes
// are checked in Dispatch against the reserved 64-byte push-constant range.

struct ExpandPlanesPush {
  uint32_t n;
  uint32_t layout;
  uint32_t cpad;
};
static_assert(sizeof(ExpandPlanesPush) == 12);

struct GemmF16TiledPush {
  uint32_t m;
  uint32_t kpad;
  uint32_t nlog;
  uint32_t npad;
  uint32_t act;
  uint32_t flags;
  uint32_t rows_per_w;
  uint32_t dst_col_offset;
  float out_scale;
};
static_assert(sizeof(GemmF16TiledPush) == 36);

struct GemmF16SlmPush {
  uint32_t m;
  uint32_t k;
  uint32_t nlog;
  uint32_t npad;
  uint32_t act;
  uint32_t flags;
  uint32_t dst_col_offset;
  uint32_t batch_count;
  uint32_t a_stride;
  uint32_t w_stride;
  uint32_t c_stride;
  float out_scale;
};
static_assert(sizeof(GemmF16SlmPush) == 48);

struct Conv3x3DirectPush {
  uint32_t nb;
  uint32_t cpad;
  uint32_t nlog;
  uint32_t npad;
  uint32_t act;
  uint32_t flags;
};
static_assert(sizeof(Conv3x3DirectPush) == 24);

struct SeUnitPush {
  uint32_t nb;
  uint32_t c;
  uint32_t sek;
  uint32_t act;
  uint32_t flags;
};
static_assert(sizeof(SeUnitPush) == 20);

struct ResidualActPush {
  uint32_t total;
  uint32_t nrow;
  uint32_t act;
  uint32_t mode;
};
static_assert(sizeof(ResidualActPush) == 16);

struct PolicyAttnQkPush {
  uint32_t nb;
  uint32_t d_model;
  float scale;
};
static_assert(sizeof(PolicyAttnQkPush) == 12);

struct PromotionLogitsPush {
  uint32_t n;
  uint32_t d_model;
};
static_assert(sizeof(PromotionLogitsPush) == 8);

struct PolicyMapPush {
  uint32_t n;
  uint32_t used;
  uint32_t in_f32;
  uint32_t outsz;
};
static_assert(sizeof(PolicyMapPush) == 16);

struct HeadsWdlMlhPush {
  uint32_t nb;
  uint32_t kv;
  uint32_t km;
  uint32_t wdl_softmax;
};
static_assert(sizeof(HeadsWdlMlhPush) == 16);

struct InputPreprocessAttnPush {
  uint32_t n;
  uint32_t opad;
};
static_assert(sizeof(InputPreprocessAttnPush) == 8);

struct InputGatingPush {
  uint32_t nb;
  uint32_t c;
};
static_assert(sizeof(InputGatingPush) == 8);

struct LayernormPush {
  uint32_t rows;
  uint32_t c;
  uint32_t act;
  uint32_t has_skip;
  uint32_t has_bias;
  float eps;
  float alpha;
};
static_assert(sizeof(LayernormPush) == 28);

struct AttnQkSoftmaxPush {
  uint32_t nb;
  uint32_t h;
  uint32_t hd;
  uint32_t d;
  uint32_t flags;
  float scale;
};
static_assert(sizeof(AttnQkSoftmaxPush) == 24);

struct AttnAvPush {
  uint32_t nb;
  uint32_t h;
  uint32_t hd;
  uint32_t d;
};
static_assert(sizeof(AttnAvPush) == 16);

struct Softmax64Push {
  uint32_t rows;
};
static_assert(sizeof(Softmax64Push) == 4);

struct WinogradInputPush {
  uint32_t nb;
  uint32_t c;
};
static_assert(sizeof(WinogradInputPush) == 8);

struct WinogradOutInPush {
  uint32_t nb;
  uint32_t c;
  uint32_t act;
  uint32_t flags;
};
static_assert(sizeof(WinogradOutInPush) == 16);

struct WinogradOutSePush {
  uint32_t nb;
  uint32_t c;
  uint32_t sek;
  uint32_t act;
  uint32_t flags;
};
static_assert(sizeof(WinogradOutSePush) == 20);

}  // namespace vulkan_backend
}  // namespace lczero
