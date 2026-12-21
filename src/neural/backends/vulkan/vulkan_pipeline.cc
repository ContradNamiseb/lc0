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

#include "vulkan_pipeline.h"

#include "shaders.h"

namespace lczero {
namespace vulkan_backend {

namespace {

template <size_t N>
constexpr uint32_t ArrayWords(const uint32_t (&)[N]) {
  return static_cast<uint32_t>(N);
}

}  // namespace

const ShaderInfo& GetShaderInfo(KernelId kernel) {
  static const ShaderInfo shaders[] = {
      {"expand_planes", kExpandPlanesSpv, ArrayWords(kExpandPlanesSpv), 256, 0,
       3, false},
      {"conv3x3_direct", kConv3x3DirectSpv, ArrayWords(kConv3x3DirectSpv), 128,
       0, 5, true},
      {"se_unit", kSeUnitSpv, ArrayWords(kSeUnitSpv), 128, 14720, 7, true},
      {"gemm_f16_tiled", kGemmF16TiledSpv, ArrayWords(kGemmF16TiledSpv), 128, 0,
       5, true},
      {"residual_act", kResidualActSpv, ArrayWords(kResidualActSpv), 256, 0, 4,
       false},
      {"policy_attn_qk", kPolicyAttnQkSpv, ArrayWords(kPolicyAttnQkSpv), 64, 0,
       2, false},
      {"promotion_logits", kPromotionLogitsSpv, ArrayWords(kPromotionLogitsSpv),
       64, 128, 3, false},
      {"policy_map", kPolicyMapSpv, ArrayWords(kPolicyMapSpv), 256, 0, 3,
       false},
      {"heads_wdl_mlh", kHeadsWdlMlhSpv, ArrayWords(kHeadsWdlMlhSpv), 128, 2048,
       8, true},
      {"input_preprocess_attn", kInputPreprocessAttnSpv,
       ArrayWords(kInputPreprocessAttnSpv), 64, 0, 3, false},
      {"input_gating", kInputGatingSpv, ArrayWords(kInputGatingSpv), 256, 0, 4,
       false},
      {"layernorm", kLayernormSpv, ArrayWords(kLayernormSpv), 128, 0, 6, true},
      {"attn_qk_softmax", kAttnQkSoftmaxSpv, ArrayWords(kAttnQkSoftmaxSpv), 128,
       4096, 3, true},
      {"attn_av", kAttnAvSpv, ArrayWords(kAttnAvSpv), 64, 1024, 3, false},
      {"softmax64", kSoftmax64Spv, ArrayWords(kSoftmax64Spv), 128, 0, 2, true},
  };
  const uint32_t index = static_cast<uint32_t>(kernel);
  if (index >= static_cast<uint32_t>(KernelId::kCount)) {
    throw Exception("Unknown Vulkan kernel id.");
  }
  return shaders[index];
}

}  // namespace vulkan_backend
}  // namespace lczero
