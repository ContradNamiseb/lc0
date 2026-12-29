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

// Generated SPIR-V headers (build/src/neural/backends/vulkan/shaders).
#include "attn_av_f32_spv.h"
#include "attn_av_spv.h"
#include "attn_fused_f32_spv.h"
#include "attn_fused_spv.h"
#include "attn_qk_softmax_f32_spv.h"
#include "attn_qk_softmax_spv.h"
#include "conv3x3_direct_f32_spv.h"
#include "conv3x3_direct_spv.h"
#include "expand_planes_spv.h"
#include "gemm_f16_slm_small_spv.h"
#include "gemm_f16_slm_spv.h"
#include "gemm_f16_slm_wino_c16_spv.h"
#include "gemm_f16_tiled_spv.h"
#include "gemm_f16_tinym_spv.h"
#include "gemm_f32_slm_small_spv.h"
#include "gemm_f32_slm_spv.h"
#include "gemm_f32_tiled_spv.h"
#include "gemm_f32_tinym_spv.h"
#include "heads_wdl_mlh_f32_spv.h"
#include "heads_wdl_mlh_spv.h"
#include "input_gating_f32_spv.h"
#include "input_gating_spv.h"
#include "input_preprocess_attn_f32_spv.h"
#include "input_preprocess_attn_spv.h"
#include "layernorm_f16_spv.h"
#include "layernorm_f32_fast_spv.h"
#include "layernorm_f32_spv.h"
#include "layernorm_spv.h"
#include "policy_attn_qk_f16_spv.h"
#include "policy_attn_qk_f32_fast_spv.h"
#include "policy_attn_qk_f32_spv.h"
#include "policy_attn_qk_spv.h"
#include "policy_map_spv.h"
#include "promotion_logits_f32_spv.h"
#include "promotion_logits_spv.h"
#include "residual_act_f32_spv.h"
#include "residual_act_spv.h"
#include "se_apply_wino_in_f32_spv.h"
#include "se_apply_wino_in_spv.h"
#include "se_fc_f32_spv.h"
#include "se_fc_spv.h"
#include "se_unit_f32_spv.h"
#include "se_unit_spv.h"
#include "softmax64_spv.h"
#include "winograd_input_f32_spv.h"
#include "winograd_input_spv.h"
#include "winograd_out_gap_f32_spv.h"
#include "winograd_out_gap_spv.h"
#include "winograd_out_in_f32_spv.h"
#include "winograd_out_in_spv.h"
#include "winograd_out_se_128_spv.h"
#include "winograd_out_se_192_spv.h"
#include "winograd_out_se_32_spv.h"
#include "heads_wdl_mlh_nosg_spv.h"
#include "heads_wdl_mlh_f32_nosg_spv.h"
#include "layernorm_nosg_spv.h"
#include "layernorm_f32_nosg_spv.h"
#include "attn_qk_softmax_nosg_spv.h"
#include "attn_qk_softmax_f32_nosg_spv.h"
