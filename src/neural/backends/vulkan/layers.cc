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

#include "layers.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <string>

#include "neural/tables/activation_function.h"

namespace lczero {
namespace vulkan_backend {

uint32_t ActivationId(ActivationFunction activation) {
  switch (activation) {
    case ACTIVATION_NONE:
      return 0;
    case ACTIVATION_RELU:
      return 1;
    case ACTIVATION_RELU_2:
      return 2;
    case ACTIVATION_MISH:
      return 3;
    case ACTIVATION_SELU:
      return 4;
    case ACTIVATION_SWISH:
      return 5;
    case ACTIVATION_SIGMOID:
      return 6;
    case ACTIVATION_TANH:
      return 7;
    default:
      throw Exception("Unsupported activation function in Vulkan backend: " +
                      std::to_string(static_cast<int>(activation)) + ".");
  }
}

namespace {

uint32_t GridForColumns(uint32_t nlog, uint32_t subgroup_size) {
  const uint32_t nsub = 128u / subgroup_size;
  const uint32_t columns_per_workgroup = nsub * 8u;
  return static_cast<uint32_t>(DivUp(nlog, columns_per_workgroup));
}

uint32_t BatchGrid(int n, uint32_t tiles_per_workgroup) {
  if (n <= 0) throw Exception("Vulkan batch size must be positive.");
  return static_cast<uint32_t>(
      DivUp(static_cast<uint64_t>(n), tiles_per_workgroup));
}

}  // namespace

void ExpandPlanesLayer::Eval(CommandRecorder& recorder,
                             const LayerArenas& arenas, int n, Tensor masks,
                             Tensor values, Tensor output) const {
  if (n <= 0) throw Exception("Vulkan batch size must be positive.");
  const uint64_t tokens =
      CheckedMul(CheckedMul(static_cast<uint64_t>(n), 64), 56);
  const uint32_t grid =
      static_cast<uint32_t>(DivUp(tokens, 256));  // 256 invocations/workgroup
  ExpandPlanesPush push{static_cast<uint32_t>(n), 1u, 112u};
  const std::array<BufferSlice, 3> bindings = {
      arenas.io.Slice(masks), arenas.io.Slice(values),
      arenas.activations.Slice(output)};
  recorder.Dispatch(KernelId::kExpandPlanes, grid, 1, 1, push, bindings);
}

Conv3x3Layer::Conv3x3Layer(Tensor weights, Tensor bias, int input_channels,
                           int output_channels, ActivationFunction activation)
    : weights_(weights),
      bias_(bias),
      input_channels_(input_channels),
      output_channels_(output_channels),
      activation_(ActivationId(activation)) {
  if (input_channels_ <= 0 || (input_channels_ % 8) != 0 ||
      output_channels_ <= 0 || (output_channels_ % 8) != 0) {
    throw Exception("Vulkan conv3x3 channels must be positive multiples of 8.");
  }
}

void Conv3x3Layer::Eval(CommandRecorder& recorder, const LayerArenas& arenas,
                        int n, Tensor input, Tensor output,
                        uint32_t subgroup_size) const {
  if (n <= 0) throw Exception("Vulkan batch size must be positive.");
  const uint32_t grid_x =
      static_cast<uint32_t>(DivUp(CheckedMul(static_cast<uint64_t>(n), 64), 4));
  const uint32_t grid_y =
      GridForColumns(static_cast<uint32_t>(output_channels_), subgroup_size);
  const Conv3x3DirectPush push{static_cast<uint32_t>(n),
                               static_cast<uint32_t>(input_channels_),
                               static_cast<uint32_t>(output_channels_),
                               static_cast<uint32_t>(output_channels_),
                               activation_,
                               1u};
  const std::array<BufferSlice, 5> bindings = {
      arenas.activations.Slice(input), arenas.weights.Slice(weights_),
      arenas.weights.Slice(bias_), arenas.activations.Slice(input),
      arenas.activations.Slice(output)};
  recorder.Dispatch(KernelId::kConv3x3Direct, grid_x, grid_y, 1, push,
                    bindings);
}

SeUnitLayer::SeUnitLayer(Tensor w1, Tensor b1, Tensor w2, Tensor b2,
                         int channels, int se_hidden,
                         ActivationFunction activation)
    : w1_(w1),
      b1_(b1),
      w2_(w2),
      b2_(b2),
      channels_(channels),
      se_hidden_(se_hidden),
      activation_(ActivationId(activation)) {
  if (channels_ <= 0 || channels_ > 192 || (channels_ % 8) != 0 ||
      se_hidden_ <= 0 || se_hidden_ > 32 || (se_hidden_ % 8) != 0) {
    throw Exception("Unsupported Vulkan SE unit dimensions.");
  }
}

void SeUnitLayer::Eval(CommandRecorder& recorder, const LayerArenas& arenas,
                       int n, Tensor input, Tensor skip, Tensor output) const {
  if (n <= 0) throw Exception("Vulkan batch size must be positive.");
  const SeUnitPush push{static_cast<uint32_t>(n),
                        static_cast<uint32_t>(channels_),
                        static_cast<uint32_t>(se_hidden_), activation_, 1u};
  const std::array<BufferSlice, 7> bindings = {
      arenas.activations.Slice(input), arenas.activations.Slice(skip),
      arenas.weights.Slice(w1_),       arenas.weights.Slice(b1_),
      arenas.weights.Slice(w2_),       arenas.weights.Slice(b2_),
      arenas.activations.Slice(output)};
  recorder.Dispatch(KernelId::kSeUnit, static_cast<uint32_t>(n), 1, 1, push,
                    bindings);
}

GemmLayer::GemmLayer(Tensor weights, Tensor bias, int k_dim, int n_dim,
                     ActivationFunction activation, int output_pitch,
                     int dst_col_offset)
    : weights_(weights),
      bias_(bias),
      k_dim_(k_dim),
      n_dim_(n_dim),
      output_pitch_(output_pitch == 0 ? n_dim : output_pitch),
      dst_col_offset_(dst_col_offset),
      activation_(ActivationId(activation)) {
  if (k_dim_ <= 0 || (k_dim_ % 8) != 0 || n_dim_ <= 0 || (n_dim_ % 8) != 0 ||
      output_pitch_ < n_dim_ || (output_pitch_ % 8) != 0 ||
      dst_col_offset_ < 0 || (dst_col_offset_ % 8) != 0 ||
      dst_col_offset_ > output_pitch_ - n_dim_) {
    throw Exception("Vulkan GEMM dimensions must be positive multiples of 8.");
  }
}

void GemmLayer::Eval(CommandRecorder& recorder, const LayerArenas& arenas,
                     int m, Tensor input, Tensor output,
                     uint32_t subgroup_size) const {
  if (m <= 0) throw Exception("Vulkan GEMM M must be positive.");
  const uint32_t grid_x = static_cast<uint32_t>(DivUp(m, 2));
  const uint32_t grid_y =
      GridForColumns(static_cast<uint32_t>(n_dim_), subgroup_size);
  const GemmF16TiledPush push{static_cast<uint32_t>(m),
                              static_cast<uint32_t>(k_dim_),
                              static_cast<uint32_t>(n_dim_),
                              static_cast<uint32_t>(output_pitch_),
                              activation_,
                              1u,
                              0u,
                              static_cast<uint32_t>(dst_col_offset_),
                              1.0f};
  const std::array<BufferSlice, 5> bindings = {
      arenas.activations.Slice(input), arenas.weights.Slice(weights_),
      arenas.weights.Slice(bias_), arenas.activations.Slice(input),
      arenas.activations.Slice(output)};
  recorder.Dispatch(KernelId::kGemmF16Tiled, grid_x, grid_y, 1, push, bindings);
}

PolicyMapLayer::PolicyMapLayer(Tensor index, int used_size, bool input_f32)
    : index_(index), used_size_(used_size), input_f32_(input_f32) {
  if (used_size_ <= 0 || (used_size_ % 8) != 0) {
    throw Exception("Vulkan policy map USED must be a positive multiple of 8.");
  }
}

void PolicyMapLayer::Eval(CommandRecorder& recorder, const LayerArenas& arenas,
                          int n, Tensor input, Tensor output) const {
  if (n <= 0) throw Exception("Vulkan batch size must be positive.");
  const uint64_t total =
      CheckedMul(static_cast<uint64_t>(n), static_cast<uint64_t>(used_size_));
  const uint32_t grid = static_cast<uint32_t>(DivUp(total, 256));
  const PolicyMapPush push{
      static_cast<uint32_t>(n), static_cast<uint32_t>(used_size_),
      input_f32_ ? 1u : 0u, static_cast<uint32_t>(kNumOutputPolicy)};
  const std::array<BufferSlice, 3> bindings = {arenas.activations.Slice(input),
                                               arenas.weights.Slice(index_),
                                               arenas.io.Slice(output)};
  recorder.Dispatch(KernelId::kPolicyMap, grid, 1, 1, push, bindings);
}

PolicyAttnQkLayer::PolicyAttnQkLayer(int dm) : dm_(dm) {
  if (dm_ <= 0 || (dm_ % 8) != 0) {
    throw Exception("Vulkan policy attention DM must be a multiple of 8.");
  }
}

void PolicyAttnQkLayer::Eval(CommandRecorder& recorder,
                             const LayerArenas& arenas, int n, Tensor qk,
                             Tensor logits, float scale) const {
  if (n <= 0) throw Exception("Vulkan batch size must be positive.");
  const std::array<BufferSlice, 2> bindings = {
      arenas.activations.Slice(qk), arenas.activations.Slice(logits)};
  const PolicyAttnQkPush push{static_cast<uint32_t>(n),
                              static_cast<uint32_t>(dm_), scale};
  recorder.Dispatch(KernelId::kPolicyAttnQk, static_cast<uint32_t>(n), 64, 1,
                    push, bindings);
}

PromotionLogitsLayer::PromotionLogitsLayer(int dm) : dm_(dm) {
  if (dm_ <= 0 || (dm_ % 8) != 0) {
    throw Exception("Vulkan promotion DM must be a multiple of 8.");
  }
}

void PromotionLogitsLayer::Eval(CommandRecorder& recorder,
                                const LayerArenas& arenas, int n, Tensor qk,
                                Tensor ppo, Tensor logits) const {
  if (n <= 0) throw Exception("Vulkan batch size must be positive.");
  const std::array<BufferSlice, 3> bindings = {arenas.activations.Slice(logits),
                                               arenas.activations.Slice(qk),
                                               arenas.weights.Slice(ppo)};
  const PromotionLogitsPush push{static_cast<uint32_t>(n),
                                 static_cast<uint32_t>(dm_)};
  recorder.Dispatch(KernelId::kPromotionLogits, static_cast<uint32_t>(n), 1, 1,
                    push, bindings);
}

PolicyAttentionHeadLayer::PolicyAttentionHeadLayer(GemmLayer embed, GemmLayer q,
                                                   GemmLayer k, Tensor ppo,
                                                   PolicyMapLayer map, int dm)
    : embed_(embed),
      q_(q),
      k_(k),
      ppo_(ppo),
      map_(map),
      qk_layer_(dm),
      promo_layer_(dm),
      dm_(dm) {
  if (dm_ <= 0 || (dm_ % 8) != 0) {
    throw Exception("Vulkan policy attention DM must be a multiple of 8.");
  }
}

void PolicyAttentionHeadLayer::Eval(CommandRecorder& recorder,
                                    const LayerArenas& arenas, int n,
                                    Tensor input, Tensor embed, Tensor qk,
                                    Tensor logits, Tensor output,
                                    uint32_t subgroup_size) const {
  if (n <= 0) throw Exception("Vulkan batch size must be positive.");
  const uint64_t rows = CheckedMul(static_cast<uint64_t>(n), 64);
  embed_.Eval(recorder, arenas, static_cast<int>(rows), input, embed,
              subgroup_size);
  // Both GEMMs bind the whole QK buffer (64-byte aligned arena slice); K is
  // written at column DM via the GEMM push-constant destination offset so no
  // binding ever starts at an unaligned in-buffer offset.
  q_.Eval(recorder, arenas, static_cast<int>(rows), embed, qk, subgroup_size);
  k_.Eval(recorder, arenas, static_cast<int>(rows), embed, qk, subgroup_size);
  qk_layer_.Eval(recorder, arenas, n, qk, logits,
                 1.0f / std::sqrt(static_cast<float>(dm_)));
  promo_layer_.Eval(recorder, arenas, n, qk, ppo_, logits);
  map_.Eval(recorder, arenas, n, logits, output);
}

HeadsLayer::HeadsLayer(Tensor wv, Tensor bv, Tensor wm, Tensor bm,
                       int hidden_size)
    : wv_(wv), bv_(bv), wm_(wm), bm_(bm), hidden_size_(hidden_size) {
  if (hidden_size_ <= 0 || (hidden_size_ % 8) != 0) {
    throw Exception("Vulkan heads hidden size must be a multiple of 8.");
  }
}

void HeadsLayer::Eval(CommandRecorder& recorder, const LayerArenas& arenas,
                      int n, Tensor hv, Tensor hm, Tensor wdl, Tensor mlh,
                      uint32_t subgroup_size) const {
  if (n <= 0) throw Exception("Vulkan batch size must be positive.");
  const uint32_t nsub = 128u / subgroup_size;
  const uint32_t grid = BatchGrid(n, nsub);
  const HeadsWdlMlhPush push{static_cast<uint32_t>(n),
                             static_cast<uint32_t>(hidden_size_), 0u};
  const std::array<BufferSlice, 8> bindings = {
      arenas.activations.Slice(hv), arenas.activations.Slice(hm),
      arenas.weights.Slice(wv_),    arenas.weights.Slice(bv_),
      arenas.weights.Slice(wm_),    arenas.weights.Slice(bm_),
      arenas.io.Slice(wdl),         arenas.io.Slice(mlh)};
  recorder.Dispatch(KernelId::kHeadsWdlMlh, grid, 1, 1, push, bindings);
}

ResidualBlockLayer::ResidualBlockLayer(Conv3x3Layer conv1, Conv3x3Layer conv2,
                                       SeUnitLayer se)
    : conv1_(conv1), conv2_(conv2), se_(se) {}

void ResidualBlockLayer::Eval(CommandRecorder& recorder,
                              const LayerArenas& arenas, int n, Tensor input,
                              Tensor scratch, Tensor scratch2,
                              uint32_t subgroup_size) const {
  conv1_.Eval(recorder, arenas, n, input, scratch, subgroup_size);
  conv2_.Eval(recorder, arenas, n, scratch, scratch2, subgroup_size);
  se_.Eval(recorder, arenas, n, scratch2, input, scratch);
}

PolicyHeadLayer::PolicyHeadLayer(Conv3x3Layer conv1, Conv3x3Layer conv2,
                                 PolicyMapLayer map)
    : conv1_(conv1), conv2_(conv2), map_(map) {}

void PolicyHeadLayer::Eval(CommandRecorder& recorder, const LayerArenas& arenas,
                           int n, Tensor input, Tensor scratch1,
                           Tensor scratch2, Tensor output,
                           uint32_t subgroup_size) const {
  conv1_.Eval(recorder, arenas, n, input, scratch1, subgroup_size);
  conv2_.Eval(recorder, arenas, n, scratch1, scratch2, subgroup_size);
  map_.Eval(recorder, arenas, n, scratch2, output);
}

FcHeadLayer::FcHeadLayer(GemmLayer conv, GemmLayer fc) : conv_(conv), fc_(fc) {}

void FcHeadLayer::Eval(CommandRecorder& recorder, const LayerArenas& arenas,
                       int n, Tensor input, Tensor scratch, Tensor output,
                       uint32_t subgroup_size) const {
  const int rows = static_cast<int>(
      CheckedMul(static_cast<uint64_t>(n), 64));  // safe for n <= max_batch
  conv_.Eval(recorder, arenas, rows, input, scratch, subgroup_size);
  fc_.Eval(recorder, arenas, n, scratch, output, subgroup_size);
}

}  // namespace vulkan_backend
}  // namespace lczero
