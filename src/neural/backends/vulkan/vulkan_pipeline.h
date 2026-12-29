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

#include <cstddef>
#include <cstdint>
#include <functional>

#include "vulkan_common.h"

namespace lczero {
namespace vulkan_backend {

enum class KernelId : uint32_t {
  kExpandPlanes = 0,
  kConv3x3Direct,
  kSeUnit,
  kGemmF16Tiled,
  kResidualAct,
  kPolicyAttnQk,
  kPromotionLogits,
  kPolicyMap,
  kHeadsWdlMlh,
  kInputPreprocessAttn,
  kInputGating,
  kLayernorm,
  kAttnQkSoftmax,
  kAttnAv,
  kSoftmax64,
  kGemmF16Slm,
  kGemmF16SlmWinoC16,
  kGemmF16SlmSmall,
  kGemmF16TinyM,
  kWinogradInput,
  kWinogradOutIn,
  kWinogradOutGap,
  kSeFc,
  kSeApplyWinoIn,
  kWinogradOutSe32,
  kWinogradOutSe128,
  kWinogradOutSe192,
  kAttnFused,
  kLayernormF16,
  kPolicyAttnQkF16,
  kConv3x3DirectF32,
  kSeUnitF32,
  kGemmF32Tiled,
  kResidualActF32,
  kPolicyAttnQkF32,
  kPromotionLogitsF32,
  kHeadsWdlMlhF32,
  kInputPreprocessAttnF32,
  kInputGatingF32,
  kLayernormF32,
  kAttnQkSoftmaxF32,
  kAttnAvF32,
  kGemmF32Slm,
  kGemmF32SlmSmall,
  kGemmF32TinyM,
  kWinogradInputF32,
  kWinogradOutInF32,
  kWinogradOutGapF32,
  kSeFcF32,
  kSeApplyWinoInF32,
  kAttnFusedF32,
  kLayernormF32Fast,
  kPolicyAttnQkF32Fast,
  kHeadsWdlMlhNoSg,
  kHeadsWdlMlhF32NoSg,
  kLayernormNoSg,
  kLayernormF32NoSg,
  kAttnQkSoftmaxNoSg,
  kAttnQkSoftmaxF32NoSg,
  kCount,
};

struct ShaderInfo {
  const char* name = nullptr;
  const uint32_t* spirv = nullptr;
  size_t word_count = 0;
  uint32_t local_size_x = 0;
  uint32_t shared_bytes = 0;
  uint32_t binding_count = 0;
  bool uses_subgroups = false;
  bool requires_fp16 = false;
  bool pin_subgroup_size = false;
};

const ShaderInfo& GetShaderInfo(KernelId kernel);

inline bool IsSupportedSubgroupSize(uint32_t subgroup_size) {
  return subgroup_size == 8 || subgroup_size == 16 || subgroup_size == 32;
}

struct PipelineKey {
  KernelId kernel = KernelId::kExpandPlanes;
  uint32_t required_subgroup_size = 0;
  bool operator==(const PipelineKey& other) const = default;
};

struct PipelineKeyHash {
  size_t operator()(const PipelineKey& key) const noexcept {
    return std::hash<uint32_t>{}((static_cast<uint32_t>(key.kernel) << 16) ^
                                 key.required_subgroup_size);
  }
};

}  // namespace vulkan_backend
}  // namespace lczero
