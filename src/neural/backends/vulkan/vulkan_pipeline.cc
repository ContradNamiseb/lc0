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

#include <array>
#include <iterator>

#include "shaders.h"

namespace lczero {
namespace vulkan_backend {

const ShaderInfo& GetShaderInfo(KernelId kernel) {
  static constexpr std::array<ShaderInfo, static_cast<size_t>(KernelId::kCount)>
      shaders = {{
          {"expand_planes", kExpandPlanesSpv, std::size(kExpandPlanesSpv), 256,
           0, 3, false, false, false},
          {"conv3x3_direct", kConv3x3DirectSpv, std::size(kConv3x3DirectSpv),
           128, 0, 5, true, false, false},
          {"se_unit", kSeUnitSpv, std::size(kSeUnitSpv), 128, 12800, 7, true,
           false, false},
          {"gemm_f16_tiled", kGemmF16TiledSpv, std::size(kGemmF16TiledSpv), 128,
           0, 5, true, false, false},
          {"residual_act", kResidualActSpv, std::size(kResidualActSpv), 256, 0,
           4, false, false, false},
          {"policy_attn_qk", kPolicyAttnQkSpv, std::size(kPolicyAttnQkSpv), 64,
           0, 2, false, false, false},
          {"promotion_logits", kPromotionLogitsSpv,
           std::size(kPromotionLogitsSpv), 64, 128, 3, false, false, false},
          {"policy_map", kPolicyMapSpv, std::size(kPolicyMapSpv), 256, 0, 3,
           false, false, false},
          {"heads_wdl_mlh", kHeadsWdlMlhSpv, std::size(kHeadsWdlMlhSpv), 128, 0,
           8, true, false, false},
          {"input_preprocess_attn", kInputPreprocessAttnSpv,
           std::size(kInputPreprocessAttnSpv), 64, 0, 3, false, false, false},
          {"input_gating", kInputGatingSpv, std::size(kInputGatingSpv), 256, 0,
           4, false, false, false},
          {"layernorm", kLayernormSpv, std::size(kLayernormSpv), 128, 0, 6,
           true, false, false},
          {"attn_qk_softmax", kAttnQkSoftmaxSpv, std::size(kAttnQkSoftmaxSpv),
           128, 8192, 3, true, false, false},
          {"attn_av", kAttnAvSpv, std::size(kAttnAvSpv), 64, 4096, 3, false,
           false, false},
          {"softmax64", kSoftmax64Spv, std::size(kSoftmax64Spv), 128, 0, 2,
           true, false, false},
          {"gemm_f16_slm", kGemmF16SlmSpv, std::size(kGemmF16SlmSpv), 256,
           16384, 5, false, true, true},
          {"gemm_f16_slm_wino_c16", kGemmF16SlmWinoC16Spv,
           std::size(kGemmF16SlmWinoC16Spv), 64, 2560, 5, false, true, true},
          {"gemm_f16_slm_small", kGemmF16SlmSmallSpv,
           std::size(kGemmF16SlmSmallSpv), 64, 5120, 5, false, true, true},
          {"gemm_f16_tinym", kGemmF16TinyMSpv, std::size(kGemmF16TinyMSpv), 128,
           8192, 5, false, true, true},
          {"winograd_input", kWinogradInputSpv, std::size(kWinogradInputSpv),
           64, 0, 2, false, true, true},
          {"winograd_out_in", kWinogradOutInSpv, std::size(kWinogradOutInSpv),
           128, 4096, 5, false, true, true},
          {"winograd_out_gap", kWinogradOutGapSpv,
           std::size(kWinogradOutGapSpv), 128, 512, 4, false, true, true},
          {"se_fc", kSeFcSpv, std::size(kSeFcSpv), 128, 5632, 6, false, false,
           false},
          {"se_apply_wino_in", kSeApplyWinoInSpv, std::size(kSeApplyWinoInSpv),
           128, 4096, 5, false, true, true},
          {"winograd_out_se_32", kWinogradOutSe32Spv,
           std::size(kWinogradOutSe32Spv), 64, 4864, 8, false, true, true},
          {"winograd_out_se_128", kWinogradOutSe128Spv,
           std::size(kWinogradOutSe128Spv), 256, 19456, 8, false, true, true},
          {"winograd_out_se_192", kWinogradOutSe192Spv,
           std::size(kWinogradOutSe192Spv), 384, 28672, 8, false, true, true},
          {"attn_fused", kAttnFusedSpv, std::size(kAttnFusedSpv), 256, 10240, 3,
           true, true, false},
          {"layernorm_f16", kLayernormF16Spv, std::size(kLayernormF16Spv), 128,
           0, 6, true, true, false},
          {"policy_attn_qk_f16", kPolicyAttnQkF16Spv,
           std::size(kPolicyAttnQkF16Spv), 128, 6144, 2, false, true, true},
          {"conv3x3_direct_f32", kConv3x3DirectF32Spv,
           std::size(kConv3x3DirectF32Spv), 128, 0, 5, true, false, false},
          {"se_unit_f32", kSeUnitF32Spv, std::size(kSeUnitF32Spv), 128, 12800,
           7, true, false, false},
          {"gemm_f32_tiled", kGemmF32TiledSpv, std::size(kGemmF32TiledSpv), 128,
           0, 5, true, false, false},
          {"residual_act_f32", kResidualActF32Spv,
           std::size(kResidualActF32Spv), 256, 0, 4, false, false, false},
          {"policy_attn_qk_f32", kPolicyAttnQkF32Spv,
           std::size(kPolicyAttnQkF32Spv), 64, 0, 2, false, false, false},
          {"promotion_logits_f32", kPromotionLogitsF32Spv,
           std::size(kPromotionLogitsF32Spv), 64, 128, 3, false, false, false},
          {"heads_wdl_mlh_f32", kHeadsWdlMlhF32Spv,
           std::size(kHeadsWdlMlhF32Spv), 128, 0, 8, true, false, false},
          {"input_preprocess_attn_f32", kInputPreprocessAttnF32Spv,
           std::size(kInputPreprocessAttnF32Spv), 64, 0, 3, false, false,
           false},
          {"input_gating_f32", kInputGatingF32Spv,
           std::size(kInputGatingF32Spv), 256, 0, 4, false, false, false},
          {"layernorm_f32", kLayernormF32Spv, std::size(kLayernormF32Spv), 128,
           0, 6, true, false, false},
          {"attn_qk_softmax_f32", kAttnQkSoftmaxF32Spv,
           std::size(kAttnQkSoftmaxF32Spv), 128, 8192, 3, true, false, false},
          {"attn_av_f32", kAttnAvF32Spv, std::size(kAttnAvF32Spv), 64, 8192, 3,
           false, false, false},
          {"gemm_f32_slm", kGemmF32SlmSpv, std::size(kGemmF32SlmSpv), 256, 8192,
           5, false, false, true},
          {"gemm_f32_slm_small", kGemmF32SlmSmallSpv,
           std::size(kGemmF32SlmSmallSpv), 64, 5120, 5, false, false, true},
          {"gemm_f32_tinym", kGemmF32TinyMSpv, std::size(kGemmF32TinyMSpv), 128,
           8192, 5, false, false, true},
          {"winograd_input_f32", kWinogradInputF32Spv,
           std::size(kWinogradInputF32Spv), 64, 0, 2, false, false, true},
          {"winograd_out_in_f32", kWinogradOutInF32Spv,
           std::size(kWinogradOutInF32Spv), 128, 8192, 5, false, false, true},
          {"winograd_out_gap_f32", kWinogradOutGapF32Spv,
           std::size(kWinogradOutGapF32Spv), 128, 512, 4, false, false, true},
          {"se_fc_f32", kSeFcF32Spv, std::size(kSeFcF32Spv), 128, 5632, 6,
           false, false, false},
          {"se_apply_wino_in_f32", kSeApplyWinoInF32Spv,
           std::size(kSeApplyWinoInF32Spv), 128, 8192, 5, false, false, true},
          {"attn_fused_f32", kAttnFusedF32Spv, std::size(kAttnFusedF32Spv), 256,
           20480, 3, true, false, false},
          {"layernorm_f32_fast", kLayernormF32FastSpv,
           std::size(kLayernormF32FastSpv), 128, 0, 6, true, false, false},
          {"policy_attn_qk_f32_fast", kPolicyAttnQkF32FastSpv,
           std::size(kPolicyAttnQkF32FastSpv), 128, 12288, 2, false, false,
           true},
          {"heads_wdl_mlh_nosg", kHeadsWdlMlhNoSgSpv,
           std::size(kHeadsWdlMlhNoSgSpv), 128, 512, 8, false, false, false},
          {"heads_wdl_mlh_f32_nosg", kHeadsWdlMlhF32NoSgSpv,
           std::size(kHeadsWdlMlhF32NoSgSpv), 128, 512, 8, false, false, false},
          {"layernorm_nosg", kLayernormNoSgSpv, std::size(kLayernormNoSgSpv),
           128, 512, 6, false, false, false},
          {"layernorm_f32_nosg", kLayernormF32NoSgSpv,
           std::size(kLayernormF32NoSgSpv), 128, 512, 6, false, false, false},
          {"attn_qk_softmax_nosg", kAttnQkSoftmaxNoSgSpv,
           std::size(kAttnQkSoftmaxNoSgSpv), 128, 8704, 3, false, false, false},
          {"attn_qk_softmax_f32_nosg", kAttnQkSoftmaxF32NoSgSpv,
           std::size(kAttnQkSoftmaxF32NoSgSpv), 128, 8704, 3, false, false,
           false},
      }};
  const uint32_t index = static_cast<uint32_t>(kernel);
  if (index >= static_cast<uint32_t>(KernelId::kCount)) {
    throw Exception("Unknown Vulkan kernel id.");
  }
  return shaders[index];
}

}  // namespace vulkan_backend
}  // namespace lczero
