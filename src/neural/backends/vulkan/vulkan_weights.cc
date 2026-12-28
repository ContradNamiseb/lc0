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

#include "vulkan_weights.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "neural/network.h"
#include "neural/tables/attention_policy_map.h"
#include "neural/tables/policy_map.h"
#include "utils/exception.h"
#include "utils/fp16_utils.h"
#include "utils/weights_adapter.h"

namespace lczero {
namespace vulkan_backend {

namespace {

struct LayerMeta {
  uint64_t elements = 0;
  int encoding = 1;
};

std::string Invalid(const std::string& name, const std::string& detail) {
  return "Invalid net for vulkan backend: " + name + ": " + detail;
}

LayerMeta CheckLayer(const pblczero::Weights::Layer& layer,
                     const std::string& name, bool required,
                     bool require_positive = false) {
  const int encoding =
      layer.has_encoding()
          ? static_cast<int>(layer.encoding())
          : static_cast<int>(pblczero::Weights::Layer::LINEAR16);
  if (encoding == 5) {
    throw Exception(
        "INT8 weight encoding is not supported by the vulkan backend yet "
        "(use blas-int8/sycl-int8 or a LINEAR16 net).");
  }
  if (encoding < 1 || encoding > 4) {
    throw Exception(Invalid(
        name, "unsupported layer encoding " + std::to_string(encoding)));
  }
  if (layer.has_min_val() && !std::isfinite(layer.min_val())) {
    throw Exception(Invalid(name, "non-finite min_val"));
  }
  if (layer.has_max_val() && !std::isfinite(layer.max_val())) {
    throw Exception(Invalid(name, "non-finite max_val"));
  }
  const uint64_t element_size = encoding == 4 ? 4 : 2;
  if (layer.params().empty()) {
    if (required) {
      throw Exception(Invalid(name, "missing tensor"));
    }
    return LayerMeta{0, encoding};
  }
  if (layer.params().size() % element_size != 0) {
    throw Exception(Invalid(name, "parameter byte size " +
                                      std::to_string(layer.params().size()) +
                                      " is not divisible by element size " +
                                      std::to_string(element_size)));
  }
  const uint64_t elements = layer.params().size() / element_size;
  if (!layer.dims().empty()) {
    uint64_t product = 1;
    for (uint32_t dim : layer.dims()) {
      if (dim == 0) throw Exception(Invalid(name, "zero dimension"));
      product = CheckedMul(product, dim);
    }
    if (CheckedMul(product, element_size) != layer.params().size()) {
      throw Exception(Invalid(name, "dims do not match parameter byte size " +
                                        std::to_string(layer.params().size())));
    }
  }
  const LayerAdapter adapter(layer);
  if (adapter.size() != elements) {
    throw Exception(Invalid(name, "adapter element count mismatch"));
  }
  const std::vector<float> values = adapter.as_vector();
  for (size_t i = 0; i < values.size(); ++i) {
    if (!std::isfinite(values[i])) {
      throw Exception(
          Invalid(name, "non-finite value at index " + std::to_string(i)));
    }
    if (require_positive && values[i] <= 0.0f) {
      throw Exception(Invalid(
          name,
          "zero, negative or non-finite value at index " + std::to_string(i)));
    }
  }
  return LayerMeta{elements, encoding};
}

void CheckExpectedInternal(const std::string& name, uint64_t got,
                           uint64_t expected) {
  if (expected == 0 || got != expected) {
    throw Exception("Invalid net for vulkan backend: " + name + ": got " +
                    std::to_string(got) + " elements, expected " +
                    std::to_string(expected) + ".");
  }
}

uint64_t ValidateConvBlock(const pblczero::Weights::ConvBlock& block,
                           const std::string& name, uint64_t input_channels,
                           bool one_by_one) {
  const LayerMeta weights =
      CheckLayer(block.weights(), name + ".weights", true);
  const LayerMeta biases = CheckLayer(block.biases(), name + ".biases", false);
  const LayerMeta bn_means =
      CheckLayer(block.bn_means(), name + ".bn_means", false);
  const LayerMeta bn_stddivs =
      CheckLayer(block.bn_stddivs(), name + ".bn_stddivs", false, true);
  const LayerMeta bn_gammas =
      CheckLayer(block.bn_gammas(), name + ".bn_gammas", false);
  const LayerMeta bn_betas =
      CheckLayer(block.bn_betas(), name + ".bn_betas", false);

  uint64_t output_channels = 0;
  if (biases.elements != 0) output_channels = biases.elements;
  if (bn_means.elements != 0) {
    if (output_channels != 0 && output_channels != bn_means.elements) {
      throw Exception(Invalid(name,
                              "biases and bn_means channel count "
                              "mismatch"));
    }
    output_channels = bn_means.elements;
  }
  if (output_channels == 0) {
    if (bn_gammas.elements != 0) output_channels = bn_gammas.elements;
    if (bn_betas.elements != 0) {
      if (output_channels != 0 && output_channels != bn_betas.elements) {
        throw Exception(Invalid(name, "BN parameter channel count mismatch"));
      }
      output_channels = bn_betas.elements;
    }
  }
  if (output_channels == 0) {
    throw Exception(Invalid(name, "cannot determine output channels"));
  }
  if (biases.elements != 0) {
    CheckExpectedInternal(name + ".biases", biases.elements, output_channels);
  }
  if (bn_means.elements != 0) {
    CheckExpectedInternal(name + ".bn_means", bn_means.elements,
                          output_channels);
    if (bn_stddivs.elements == 0) {
      throw Exception(Invalid(name + ".bn_stddivs", "missing tensor"));
    }
    CheckExpectedInternal(name + ".bn_stddivs", bn_stddivs.elements,
                          output_channels);
    const bool has_gammas = bn_gammas.elements != 0;
    const bool has_betas = bn_betas.elements != 0;
    if (has_gammas != has_betas) {
      throw Exception(Invalid(
          name, "bn_gammas and bn_betas must both be present or both absent"));
    }
    if (has_gammas) {
      CheckExpectedInternal(name + ".bn_gammas", bn_gammas.elements,
                            output_channels);
      CheckExpectedInternal(name + ".bn_betas", bn_betas.elements,
                            output_channels);
    }
  } else if (bn_stddivs.elements != 0 || bn_gammas.elements != 0 ||
             bn_betas.elements != 0) {
    throw Exception(Invalid(name, "partial batch-norm parameters"));
  }

  const uint64_t taps = one_by_one ? 1 : 9;
  uint64_t in_channels = input_channels;
  if (in_channels == 0) {
    const uint64_t divisor = CheckedMul(output_channels, taps);
    if (weights.elements % divisor != 0) {
      throw Exception(Invalid(name + ".weights",
                              "element count is not divisible by output "
                              "channels times taps"));
    }
    in_channels = weights.elements / divisor;
  }
  if (in_channels == 0) {
    throw Exception(Invalid(name + ".weights", "zero input channels"));
  }
  const uint64_t expected =
      CheckedMul(CheckedMul(output_channels, in_channels), taps);
  CheckExpectedInternal(name + ".weights", weights.elements, expected);
  return output_channels;
}

void ValidateSeUnitShapes(const std::string& name, uint64_t channels,
                          uint64_t w1, uint64_t b1, uint64_t w2, uint64_t b2) {
  if (b1 == 0 || (b1 % 8) != 0 || b1 > kMaxSeHidden) {
    throw Exception(
        Invalid(name + ".b1", "SE hidden size " + std::to_string(b1) +
                                  " is not supported (must be a positive "
                                  "multiple of 8 and <= " +
                                  std::to_string(kMaxSeHidden) + ")"));
  }
  const uint64_t hidden = b1;
  if (w1 != CheckedMul(hidden, channels)) {
    throw Exception(
        Invalid(name + ".w1", "element count does not match SE hidden size " +
                                  std::to_string(hidden) + " and channels " +
                                  std::to_string(channels)));
  }
  if (w2 != CheckedMul(CheckedMul(2, channels), hidden)) {
    throw Exception(
        Invalid(name + ".w2", "element count does not match SE hidden size " +
                                  std::to_string(hidden) + " and channels " +
                                  std::to_string(channels)));
  }
  if (b2 != CheckedMul(2, channels)) {
    throw Exception(
        Invalid(name + ".b2", "element count must equal 2*channels"));
  }
}

void ValidateSeUnit(const pblczero::Weights::SEunit& se,
                    const std::string& name, uint64_t channels) {
  const LayerMeta w1 = CheckLayer(se.w1(), name + ".w1", true);
  const LayerMeta b1 = CheckLayer(se.b1(), name + ".b1", true);
  const LayerMeta w2 = CheckLayer(se.w2(), name + ".w2", true);
  const LayerMeta b2 = CheckLayer(se.b2(), name + ".b2", true);
  ValidateSeUnitShapes(name, channels, w1.elements, b1.elements, w2.elements,
                       b2.elements);
}

}  // namespace

void ValidateExpectedElements(const std::string& name, int64_t got,
                              int64_t expected) {
  if (expected <= 0 || got < 0 || got != expected) {
    throw Exception("Invalid net for vulkan backend: " + name + ": got " +
                    std::to_string(got) + " elements, expected " +
                    std::to_string(expected) + ".");
  }
}

namespace {

void ValidateUnusedLayer(const pblczero::Weights::Layer& layer,
                         const std::string& name) {
  CheckLayer(layer, name, false);
}

void ValidateUnusedConvBlock(const pblczero::Weights::ConvBlock& block,
                             const std::string& name) {
  ValidateUnusedLayer(block.weights(), name + ".weights");
  ValidateUnusedLayer(block.biases(), name + ".biases");
  ValidateUnusedLayer(block.bn_means(), name + ".bn_means");
  ValidateUnusedLayer(block.bn_stddivs(), name + ".bn_stddivs");
  ValidateUnusedLayer(block.bn_gammas(), name + ".bn_gammas");
  ValidateUnusedLayer(block.bn_betas(), name + ".bn_betas");
}

void ValidateUnusedEmptyLayer(const pblczero::Weights::Layer& layer,
                              const std::string& name) {
  const LayerMeta meta = CheckLayer(layer, name, false);
  if (meta.elements != 0) {
    throw Exception(Invalid(name, "unexpected tensor for PE_MAP attention body"));
  }
}

void CheckFoldedFloats(const std::string& name,
                       const std::vector<float>& values, bool fp16_range) {
  for (size_t i = 0; i < values.size(); ++i) {
    const float value = values[i];
    if (!std::isfinite(value)) {
      throw Exception(Invalid(
          name, "non-finite folded value at index " + std::to_string(i)));
    }
    if (fp16_range && std::abs(value) > 65504.0f) {
      throw Exception(Invalid(
          name,
          "folded value exceeds FP16 range at index " + std::to_string(i)));
    }
  }
}

void ValidateFoldedConvBlock(const MultiHeadWeights::ConvBlock& block,
                             const std::string& name, uint64_t out_channels,
                             uint64_t in_channels, uint64_t taps,
                             bool fp16_range = true) {
  if (block.biases.size() != out_channels) {
    throw Exception(Invalid(name + ".biases", "folded bias count mismatch"));
  }
  if (block.weights.size() != out_channels * in_channels * taps) {
    throw Exception(Invalid(name + ".weights", "folded weight count mismatch"));
  }
  CheckFoldedFloats(name + ".weights", block.weights, fp16_range);
  CheckFoldedFloats(name + ".biases", block.biases, false);
}

}  // namespace

namespace {

void RequirePositiveMultipleOf8(const std::string& name, uint64_t value) {
  if (value == 0 || (value % 8) != 0) {
    throw Exception(Invalid(name, "value " + std::to_string(value) +
                                      " must be a positive multiple of 8"));
  }
}

void RequireResidualChannels(const std::string& name, uint64_t channels) {
  RequirePositiveMultipleOf8(name, channels);
  if (channels > kMaxSeChannels) {
    throw Exception(Invalid(name, "channel count " + std::to_string(channels) +
                                      " exceeds Vulkan SE limit " +
                                      std::to_string(kMaxSeChannels)));
  }
}

}  // namespace

void ValidateConvWeights(const pblczero::Weights& weights,
                        const WeightFormatFlags& flags) {
  if (!weights.encoder().empty()) {
    throw Exception(
        "Attention encoder body is not supported by the vulkan backend yet.");
  }
  if (!weights.pol_encoder().empty()) {
    throw Exception(
        "Policy encoder stack is not supported by the vulkan backend yet.");
  }
  if (weights.has_policy_heads()) {
    throw Exception(
        "Multi-head policy_heads is not supported by the vulkan backend yet.");
  }
  if (weights.has_value_heads()) {
    throw Exception(
        "Multi-head value_heads is not supported by the vulkan backend yet.");
  }
  if (weights.has_smolgen_w() || weights.has_smolgen_b()) {
    throw Exception("Smolgen is not supported by the vulkan backend yet.");
  }

  // Validate raw encodings of fields that conv/classical ResNets do not use so INT8/unknown
  // encodings cannot hitchhike on empty or extra tensors.
  ValidateUnusedLayer(weights.ip_emb_preproc_w(), "ip_emb_preproc_w");
  ValidateUnusedLayer(weights.ip_emb_preproc_b(), "ip_emb_preproc_b");
  ValidateUnusedLayer(weights.ip_emb_w(), "ip_emb_w");
  ValidateUnusedLayer(weights.ip_emb_b(), "ip_emb_b");
  ValidateUnusedLayer(weights.ip_emb_ln_gammas(), "ip_emb_ln_gammas");
  ValidateUnusedLayer(weights.ip_emb_ln_betas(), "ip_emb_ln_betas");
  ValidateUnusedLayer(weights.ip_mult_gate(), "ip_mult_gate");
  ValidateUnusedLayer(weights.ip_add_gate(), "ip_add_gate");
  ValidateUnusedLayer(weights.ip_emb_ffn().dense1_w(), "ip_emb_ffn.dense1_w");
  ValidateUnusedLayer(weights.ip_emb_ffn().dense1_b(), "ip_emb_ffn.dense1_b");
  ValidateUnusedLayer(weights.ip_emb_ffn().dense2_w(), "ip_emb_ffn.dense2_w");
  ValidateUnusedLayer(weights.ip_emb_ffn().dense2_b(), "ip_emb_ffn.dense2_b");
  ValidateUnusedLayer(weights.ip_emb_ffn_ln_gammas(), "ip_emb_ffn_ln_gammas");
  ValidateUnusedLayer(weights.ip_emb_ffn_ln_betas(), "ip_emb_ffn_ln_betas");
  if (flags.conv_policy) {
    ValidateUnusedLayer(weights.ip_pol_w(), "ip_pol_w");
    ValidateUnusedLayer(weights.ip_pol_b(), "ip_pol_b");
  }
  ValidateUnusedLayer(weights.ip2_pol_w(), "ip2_pol_w");
  ValidateUnusedLayer(weights.ip2_pol_b(), "ip2_pol_b");
  ValidateUnusedLayer(weights.ip3_pol_w(), "ip3_pol_w");
  ValidateUnusedLayer(weights.ip3_pol_b(), "ip3_pol_b");
  ValidateUnusedLayer(weights.ip4_pol_w(), "ip4_pol_w");
  ValidateUnusedLayer(weights.ip_val_w(), "ip_val_w");
  ValidateUnusedLayer(weights.ip_val_b(), "ip_val_b");
  ValidateUnusedLayer(weights.ip_mov_w(), "ip_mov_w");
  ValidateUnusedLayer(weights.ip_mov_b(), "ip_mov_b");

  const uint64_t channels =
      ValidateConvBlock(weights.input(), "input", 112, false);
  RequireResidualChannels("input", channels);
  if (weights.residual().empty()) {
    throw Exception(Invalid("residual", "missing residual tower"));
  }
  for (size_t b = 0; b < weights.residual().size(); ++b) {
    const auto& block = weights.residual(b);
    const std::string prefix = "residual[" + std::to_string(b) + "]";
    const uint64_t c1 =
        ValidateConvBlock(block.conv1(), prefix + ".conv1", channels, false);
    const uint64_t c2 =
        ValidateConvBlock(block.conv2(), prefix + ".conv2", channels, false);
    if (c1 != channels || c2 != channels) {
      throw Exception(Invalid(prefix, "residual conv channels must equal " +
                                          std::to_string(channels)));
    }
    if (block.has_se() || flags.require_se) {
      ValidateSeUnit(block.se(), prefix + ".se", channels);
    } else {
      ValidateUnusedLayer(block.se().w1(), prefix + ".se.w1");
      ValidateUnusedLayer(block.se().b1(), prefix + ".se.b1");
      ValidateUnusedLayer(block.se().w2(), prefix + ".se.w2");
      ValidateUnusedLayer(block.se().b2(), prefix + ".se.b2");
    }
  }

  // Policy head (convolution or classical dense FC).
  if (flags.conv_policy) {
    const uint64_t policy1_channels =
        ValidateConvBlock(weights.policy1(), "policy1", channels, false);
    if (policy1_channels != channels) {
      throw Exception(Invalid("policy1",
                              "policy conv1 output channels must "
                              "equal the residual width"));
    }
    const uint64_t policy_channels =
        ValidateConvBlock(weights.policy(), "policy", channels, false);
    RequirePositiveMultipleOf8("policy", policy_channels);
    if (policy_channels < 73) {
      throw Exception(
          Invalid("policy", "policy conv requires at least 73 output channels"));
    }
  } else {
    ValidateUnusedConvBlock(weights.policy1(), "policy1");
    if (weights.has_policy1()) {
      throw Exception(
          Invalid("policy1", "unexpected policy1 conv block for classical policy"));
    }
    const uint64_t policy_channels =
        ValidateConvBlock(weights.policy(), "policy", channels, true);
    RequirePositiveMultipleOf8("policy", policy_channels);
    const LayerMeta ip_pol_b =
        CheckLayer(weights.ip_pol_b(), "ip_pol_b", true);
    const LayerMeta ip_pol_w =
        CheckLayer(weights.ip_pol_w(), "ip_pol_w", true);
    CheckExpectedInternal("ip_pol_b", ip_pol_b.elements, kNumOutputPolicy);
    CheckExpectedInternal(
        "ip_pol_w", ip_pol_w.elements,
        CheckedMul(static_cast<uint64_t>(kNumOutputPolicy),
                   CheckedMul(policy_channels, 64)));
  }

  // Value head.
  const uint64_t value_channels =
      ValidateConvBlock(weights.value(), "value", channels, true);
  RequirePositiveMultipleOf8("value", value_channels);
  const LayerMeta ip1_val_b =
      CheckLayer(weights.ip1_val_b(), "ip1_val_b", true);
  const LayerMeta ip1_val_w =
      CheckLayer(weights.ip1_val_w(), "ip1_val_w", true);
  const LayerMeta ip2_val_b =
      CheckLayer(weights.ip2_val_b(), "ip2_val_b", true);
  const LayerMeta ip2_val_w =
      CheckLayer(weights.ip2_val_w(), "ip2_val_w", true);
  RequirePositiveMultipleOf8("ip1_val_b", ip1_val_b.elements);
  const uint64_t hidden_value = ip1_val_b.elements;
  const uint64_t val_outputs = flags.wdl ? 3 : 1;
  CheckExpectedInternal(
      "ip1_val_w", ip1_val_w.elements,
      CheckedMul(hidden_value, CheckedMul(value_channels, 64)));
  CheckExpectedInternal("ip2_val_b", ip2_val_b.elements, val_outputs);
  CheckExpectedInternal("ip2_val_w", ip2_val_w.elements,
                        CheckedMul(val_outputs, hidden_value));

  // Moves-left head (optional).
  if (flags.moves_left) {
    const uint64_t moves_channels =
        ValidateConvBlock(weights.moves_left(), "moves_left", channels, true);
    RequirePositiveMultipleOf8("moves_left", moves_channels);
    const LayerMeta ip1_mov_b =
        CheckLayer(weights.ip1_mov_b(), "ip1_mov_b", true);
    const LayerMeta ip1_mov_w =
        CheckLayer(weights.ip1_mov_w(), "ip1_mov_w", true);
    const LayerMeta ip2_mov_b =
        CheckLayer(weights.ip2_mov_b(), "ip2_mov_b", true);
    const LayerMeta ip2_mov_w =
        CheckLayer(weights.ip2_mov_w(), "ip2_mov_w", true);
    RequirePositiveMultipleOf8("ip1_mov_b", ip1_mov_b.elements);
    const uint64_t hidden_moves = ip1_mov_b.elements;
    CheckExpectedInternal(
        "ip1_mov_w", ip1_mov_w.elements,
        CheckedMul(hidden_moves, CheckedMul(moves_channels, 64)));
    CheckExpectedInternal("ip2_mov_b", ip2_mov_b.elements, 1);
    CheckExpectedInternal("ip2_mov_w", ip2_mov_w.elements, hidden_moves);
  } else {
    ValidateUnusedConvBlock(weights.moves_left(), "moves_left");
    ValidateUnusedLayer(weights.ip1_mov_b(), "ip1_mov_b");
    ValidateUnusedLayer(weights.ip1_mov_w(), "ip1_mov_w");
    ValidateUnusedLayer(weights.ip2_mov_b(), "ip2_mov_b");
    ValidateUnusedLayer(weights.ip2_mov_w(), "ip2_mov_w");
  }
}

void ValidateConvAttentionWeights(const pblczero::Weights& weights,
                        const WeightFormatFlags& flags) {
  if (!weights.encoder().empty()) {
    throw Exception(
        "Attention encoder body is not supported by the vulkan backend yet.");
  }
  if (weights.has_policy_heads()) {
    throw Exception(
        "Multi-head policy_heads is not supported by the vulkan backend yet.");
  }
  if (weights.has_value_heads()) {
    throw Exception(
        "Multi-head value_heads is not supported by the vulkan backend yet.");
  }
  if (weights.has_smolgen_w() || weights.has_smolgen_b()) {
    throw Exception("Smolgen is not supported by the vulkan backend yet.");
  }
  ValidateUnusedConvBlock(weights.policy1(), "policy1");
  ValidateUnusedConvBlock(weights.policy(), "policy");
  if (weights.has_policy1() || weights.has_policy()) {
    throw Exception(
        "Legacy policy convolution is not supported by the vulkan backend "
        "for attention-policy networks.");
  }
  ValidateUnusedLayer(weights.ip_emb_preproc_w(), "ip_emb_preproc_w");
  ValidateUnusedLayer(weights.ip_emb_preproc_b(), "ip_emb_preproc_b");
  ValidateUnusedLayer(weights.ip_emb_w(), "ip_emb_w");
  ValidateUnusedLayer(weights.ip_emb_b(), "ip_emb_b");
  ValidateUnusedLayer(weights.ip_emb_ln_gammas(), "ip_emb_ln_gammas");
  ValidateUnusedLayer(weights.ip_emb_ln_betas(), "ip_emb_ln_betas");
  ValidateUnusedLayer(weights.ip_mult_gate(), "ip_mult_gate");
  ValidateUnusedLayer(weights.ip_add_gate(), "ip_add_gate");
  ValidateUnusedLayer(weights.ip_emb_ffn().dense1_w(), "ip_emb_ffn.dense1_w");
  ValidateUnusedLayer(weights.ip_emb_ffn().dense1_b(), "ip_emb_ffn.dense1_b");
  ValidateUnusedLayer(weights.ip_emb_ffn().dense2_w(), "ip_emb_ffn.dense2_w");
  ValidateUnusedLayer(weights.ip_emb_ffn().dense2_b(), "ip_emb_ffn.dense2_b");
  ValidateUnusedLayer(weights.ip_emb_ffn_ln_gammas(), "ip_emb_ffn_ln_gammas");
  ValidateUnusedLayer(weights.ip_emb_ffn_ln_betas(), "ip_emb_ffn_ln_betas");
  ValidateUnusedLayer(weights.ip_val_w(), "ip_val_w");
  ValidateUnusedLayer(weights.ip_val_b(), "ip_val_b");
  ValidateUnusedLayer(weights.ip_mov_w(), "ip_mov_w");
  ValidateUnusedLayer(weights.ip_mov_b(), "ip_mov_b");

  const uint64_t channels =
      ValidateConvBlock(weights.input(), "input", 112, false);
  RequireResidualChannels("input", channels);
  if (weights.residual().empty()) {
    throw Exception(Invalid("residual", "missing residual tower"));
  }
  for (size_t b = 0; b < weights.residual().size(); ++b) {
    const auto& block = weights.residual(b);
    const std::string prefix = "residual[" + std::to_string(b) + "]";
    const uint64_t c1 =
        ValidateConvBlock(block.conv1(), prefix + ".conv1", channels, false);
    const uint64_t c2 =
        ValidateConvBlock(block.conv2(), prefix + ".conv2", channels, false);
    if (c1 != channels || c2 != channels) {
      throw Exception(Invalid(prefix, "residual conv channels must equal " +
                                          std::to_string(channels)));
    }
    if (block.has_se() || flags.require_se) {
      ValidateSeUnit(block.se(), prefix + ".se", channels);
    } else {
      ValidateUnusedLayer(block.se().w1(), prefix + ".se.w1");
      ValidateUnusedLayer(block.se().b1(), prefix + ".se.b1");
      ValidateUnusedLayer(block.se().w2(), prefix + ".se.w2");
      ValidateUnusedLayer(block.se().b2(), prefix + ".se.b2");
    }
  }

  // Attention policy head (legacy/raw fields, no policy encoders).
  const LayerMeta ip_pol_w = CheckLayer(weights.ip_pol_w(), "ip_pol_w", true);
  const LayerMeta ip_pol_b = CheckLayer(weights.ip_pol_b(), "ip_pol_b", true);
  const LayerMeta ip2_pol_w =
      CheckLayer(weights.ip2_pol_w(), "ip2_pol_w", true);
  const LayerMeta ip2_pol_b =
      CheckLayer(weights.ip2_pol_b(), "ip2_pol_b", true);
  const LayerMeta ip3_pol_w =
      CheckLayer(weights.ip3_pol_w(), "ip3_pol_w", true);
  const LayerMeta ip3_pol_b =
      CheckLayer(weights.ip3_pol_b(), "ip3_pol_b", true);
  const LayerMeta ip4_pol_w =
      CheckLayer(weights.ip4_pol_w(), "ip4_pol_w", true);
  RequirePositiveMultipleOf8("ip_pol_b", ip_pol_b.elements);
  const uint64_t policy_embedding = ip_pol_b.elements;
  CheckExpectedInternal("ip_pol_w", ip_pol_w.elements,
                        CheckedMul(policy_embedding, channels));
  RequirePositiveMultipleOf8("ip2_pol_b", ip2_pol_b.elements);
  const uint64_t policy_d_model = ip2_pol_b.elements;
  CheckExpectedInternal("ip2_pol_w", ip2_pol_w.elements,
                        CheckedMul(policy_d_model, policy_embedding));
  CheckExpectedInternal("ip3_pol_b", ip3_pol_b.elements, policy_d_model);
  CheckExpectedInternal("ip3_pol_w", ip3_pol_w.elements,
                        CheckedMul(policy_d_model, policy_embedding));
  CheckExpectedInternal("ip4_pol_w", ip4_pol_w.elements,
                        CheckedMul(4, policy_d_model));

  if (!weights.pol_encoder().empty()) {
    if (weights.pol_headcount() <= 0) {
      throw Exception(Invalid("pol_encoder_head_count",
                              "policy encoder head count must be positive"));
    }
    const uint64_t heads = static_cast<uint64_t>(weights.pol_headcount());
    bool have_dims = false;
    uint64_t encoder_d_model = 0;
    uint64_t encoder_depth = 0;
    uint64_t encoder_dff = 0;
    for (size_t e = 0; e < weights.pol_encoder().size(); ++e) {
      const auto& enc = weights.pol_encoder(e);
      const auto& mha = enc.mha();
      const auto& ffn = enc.ffn();
      const std::string prefix = "pol_encoder[" + std::to_string(e) + "]";
      if (mha.has_smolgen()) {
        throw Exception(Invalid(prefix + ".mha.smolgen",
                                "smolgen is not supported in policy encoders"));
      }
      if (mha.has_rpe_q() || mha.has_rpe_k() || mha.has_rpe_v()) {
        throw Exception(Invalid(prefix + ".mha.rpe", "RPE is not supported"));
      }
      const auto require_meta = [&](const pblczero::Weights::Layer& layer,
                                    const std::string& name) {
        return CheckLayer(layer, name, true);
      };
      const auto check = [](const LayerMeta& meta, const std::string& name,
                            uint64_t expected) {
        CheckExpectedInternal(name, meta.elements, expected);
      };
      const LayerMeta q_b = require_meta(mha.q_b(), prefix + ".mha.q_b");
      RequirePositiveMultipleOf8(prefix + ".mha.q_b", q_b.elements);
      const uint64_t layer_d_model = q_b.elements;
      const uint64_t layer_depth =
          (layer_d_model % heads == 0) ? layer_d_model / heads : 0;
      if (layer_depth == 0 || (layer_depth % 8) != 0 ||
          layer_depth > kMaxAttentionDepth) {
        throw Exception(Invalid(prefix + ".mha",
                                "unsupported attention head depth " +
                                    std::to_string(layer_depth) +
                                    " (must be a multiple of 8 <= " +
                                    std::to_string(kMaxAttentionDepth) + ")"));
      }
      check(require_meta(mha.q_w(), prefix + ".mha.q_w"), prefix + ".mha.q_w",
            CheckedMul(layer_d_model, policy_embedding));
      check(require_meta(mha.k_b(), prefix + ".mha.k_b"), prefix + ".mha.k_b",
            layer_d_model);
      check(require_meta(mha.k_w(), prefix + ".mha.k_w"), prefix + ".mha.k_w",
            CheckedMul(layer_d_model, policy_embedding));
      check(require_meta(mha.v_b(), prefix + ".mha.v_b"), prefix + ".mha.v_b",
            layer_d_model);
      check(require_meta(mha.v_w(), prefix + ".mha.v_w"), prefix + ".mha.v_w",
            CheckedMul(layer_d_model, policy_embedding));
      check(require_meta(mha.dense_w(), prefix + ".mha.dense_w"),
            prefix + ".mha.dense_w",
            CheckedMul(policy_embedding, layer_d_model));
      check(require_meta(mha.dense_b(), prefix + ".mha.dense_b"),
            prefix + ".mha.dense_b", policy_embedding);
      check(require_meta(enc.ln1_gammas(), prefix + ".ln1_gammas"),
            prefix + ".ln1_gammas", policy_embedding);
      check(require_meta(enc.ln1_betas(), prefix + ".ln1_betas"),
            prefix + ".ln1_betas", policy_embedding);
      const LayerMeta dense1_b =
          require_meta(ffn.dense1_b(), prefix + ".ffn.dense1_b");
      RequirePositiveMultipleOf8(prefix + ".ffn.dense1_b", dense1_b.elements);
      const uint64_t layer_dff = dense1_b.elements;
      check(require_meta(ffn.dense1_w(), prefix + ".ffn.dense1_w"),
            prefix + ".ffn.dense1_w", CheckedMul(layer_dff, policy_embedding));
      check(require_meta(ffn.dense2_w(), prefix + ".ffn.dense2_w"),
            prefix + ".ffn.dense2_w", CheckedMul(policy_embedding, layer_dff));
      check(require_meta(ffn.dense2_b(), prefix + ".ffn.dense2_b"),
            prefix + ".ffn.dense2_b", policy_embedding);
      check(require_meta(enc.ln2_gammas(), prefix + ".ln2_gammas"),
            prefix + ".ln2_gammas", policy_embedding);
      check(require_meta(enc.ln2_betas(), prefix + ".ln2_betas"),
            prefix + ".ln2_betas", policy_embedding);
      if (!have_dims) {
        have_dims = true;
        encoder_d_model = layer_d_model;
        encoder_depth = layer_depth;
        encoder_dff = layer_dff;
      } else if (layer_d_model != encoder_d_model ||
                 layer_depth != encoder_depth || layer_dff != encoder_dff) {
        throw Exception(Invalid(
            prefix,
            "all policy encoder layers must have identical dimensions"));
      }
    }
  }

  const uint64_t value_channels =
      ValidateConvBlock(weights.value(), "value", channels, true);
  RequirePositiveMultipleOf8("value", value_channels);
  const LayerMeta ip1_val_b =
      CheckLayer(weights.ip1_val_b(), "ip1_val_b", true);
  const LayerMeta ip1_val_w =
      CheckLayer(weights.ip1_val_w(), "ip1_val_w", true);
  const LayerMeta ip2_val_b =
      CheckLayer(weights.ip2_val_b(), "ip2_val_b", true);
  const LayerMeta ip2_val_w =
      CheckLayer(weights.ip2_val_w(), "ip2_val_w", true);
  RequirePositiveMultipleOf8("ip1_val_b", ip1_val_b.elements);
  const uint64_t hidden_value = ip1_val_b.elements;
  const uint64_t val_outputs = flags.wdl ? 3 : 1;
  CheckExpectedInternal(
      "ip1_val_w", ip1_val_w.elements,
      CheckedMul(hidden_value, CheckedMul(value_channels, 64)));
  CheckExpectedInternal("ip2_val_b", ip2_val_b.elements, val_outputs);
  CheckExpectedInternal("ip2_val_w", ip2_val_w.elements,
                        CheckedMul(val_outputs, hidden_value));

  if (flags.moves_left) {
    const uint64_t moves_channels =
        ValidateConvBlock(weights.moves_left(), "moves_left", channels, true);
    RequirePositiveMultipleOf8("moves_left", moves_channels);
    const LayerMeta ip1_mov_b =
        CheckLayer(weights.ip1_mov_b(), "ip1_mov_b", true);
    const LayerMeta ip1_mov_w =
        CheckLayer(weights.ip1_mov_w(), "ip1_mov_w", true);
    const LayerMeta ip2_mov_b =
        CheckLayer(weights.ip2_mov_b(), "ip2_mov_b", true);
    const LayerMeta ip2_mov_w =
        CheckLayer(weights.ip2_mov_w(), "ip2_mov_w", true);
    RequirePositiveMultipleOf8("ip1_mov_b", ip1_mov_b.elements);
    const uint64_t hidden_moves = ip1_mov_b.elements;
    CheckExpectedInternal(
        "ip1_mov_w", ip1_mov_w.elements,
        CheckedMul(hidden_moves, CheckedMul(moves_channels, 64)));
    CheckExpectedInternal("ip2_mov_b", ip2_mov_b.elements, 1);
    CheckExpectedInternal("ip2_mov_w", ip2_mov_w.elements, hidden_moves);
  } else {
    ValidateUnusedConvBlock(weights.moves_left(), "moves_left");
    ValidateUnusedLayer(weights.ip1_mov_b(), "ip1_mov_b");
    ValidateUnusedLayer(weights.ip1_mov_w(), "ip1_mov_w");
    ValidateUnusedLayer(weights.ip2_mov_b(), "ip2_mov_b");
    ValidateUnusedLayer(weights.ip2_mov_w(), "ip2_mov_w");
  }
}

template <typename DataType>
void ValidateFoldedConvAttentionWeights(const MultiHeadWeights& weights,
                                        const WeightFormatFlags& flags) {
  if (weights.residual.empty()) {
    throw Exception(Invalid("residual", "missing residual tower"));
  }
  if (!weights.policy_heads.contains("vanilla")) {
    throw Exception(Invalid("policy_heads", "missing vanilla head"));
  }
  if (!weights.value_heads.contains("winner")) {
    throw Exception(Invalid("value_heads", "missing winner head"));
  }
  const auto& policy_head = weights.policy_heads.at("vanilla");
  const auto& value_head = weights.value_heads.at("winner");
  if (weights.input.biases.empty()) {
    throw Exception(Invalid("input", "missing folded input biases"));
  }
  const uint64_t channels = weights.input.biases.size();
  RequireResidualChannels("input", channels);
  if (weights.input.weights.size() !=
      CheckedMul(channels, CheckedMul(112, 9))) {
    throw Exception(Invalid("input", "unexpected folded element count"));
  }
  constexpr bool check_fp16 = kIsFp16<DataType>;
  CheckFoldedFloats("input.weights", weights.input.weights, check_fp16);
  CheckFoldedFloats("input.biases", weights.input.biases, false);
  for (size_t b = 0; b < weights.residual.size(); ++b) {
    const auto& block = weights.residual[b];
    const std::string prefix = "residual[" + std::to_string(b) + "]";
    ValidateFoldedConvBlock(block.conv1, prefix + ".conv1", channels, channels,
                            9, check_fp16);
    ValidateFoldedConvBlock(block.conv2, prefix + ".conv2", channels, channels,
                            9, check_fp16);
    if (block.has_se || flags.require_se) {
      ValidateSeUnitShapes(prefix + ".se", channels, block.se.w1.size(),
                           block.se.b1.size(), block.se.w2.size(),
                           block.se.b2.size());
      CheckFoldedFloats(prefix + ".se.w1", block.se.w1, check_fp16);
      CheckFoldedFloats(prefix + ".se.b1", block.se.b1, false);
      CheckFoldedFloats(prefix + ".se.w2", block.se.w2, check_fp16);
      CheckFoldedFloats(prefix + ".se.b2", block.se.b2, false);
    }
  }
  RequirePositiveMultipleOf8("ip_pol_b", policy_head.ip_pol_b.size());
  const uint64_t policy_embedding = policy_head.ip_pol_b.size();
  if (policy_head.ip_pol_w.size() != CheckedMul(policy_embedding, channels)) {
    throw Exception(Invalid("ip_pol_w", "element count mismatch"));
  }
  RequirePositiveMultipleOf8("ip2_pol_b", policy_head.ip2_pol_b.size());
  const uint64_t policy_d_model = policy_head.ip2_pol_b.size();
  if (policy_head.ip2_pol_w.size() !=
          CheckedMul(policy_d_model, policy_embedding) ||
      policy_head.ip3_pol_b.size() != policy_d_model ||
      policy_head.ip3_pol_w.size() !=
          CheckedMul(policy_d_model, policy_embedding) ||
      policy_head.ip4_pol_w.size() != CheckedMul(4, policy_d_model)) {
    throw Exception(
        Invalid("policy", "unexpected folded attention-policy dims"));
  }
  CheckFoldedFloats("ip_pol_w", policy_head.ip_pol_w, check_fp16);
  CheckFoldedFloats("ip_pol_b", policy_head.ip_pol_b, false);
  CheckFoldedFloats("ip2_pol_w", policy_head.ip2_pol_w, check_fp16);
  CheckFoldedFloats("ip2_pol_b", policy_head.ip2_pol_b, false);
  CheckFoldedFloats("ip3_pol_w", policy_head.ip3_pol_w, check_fp16);
  CheckFoldedFloats("ip3_pol_b", policy_head.ip3_pol_b, false);
  CheckFoldedFloats("ip4_pol_w", policy_head.ip4_pol_w, check_fp16);

  if (!policy_head.pol_encoder.empty()) {
    if (policy_head.pol_encoder_head_count <= 0) {
      throw Exception(Invalid("pol_encoder_head_count",
                              "policy encoder head count must be positive"));
    }
    const uint64_t heads =
        static_cast<uint64_t>(policy_head.pol_encoder_head_count);
    bool have_dims = false;
    uint64_t encoder_d_model = 0;
    uint64_t encoder_depth = 0;
    uint64_t encoder_dff = 0;
    for (size_t e = 0; e < policy_head.pol_encoder.size(); ++e) {
      const auto& layer = policy_head.pol_encoder[e];
      const std::string prefix = "pol_encoder[" + std::to_string(e) + "]";
      if (layer.mha.has_smolgen) {
        throw Exception(Invalid(prefix + ".mha.smolgen",
                                "smolgen is not supported in policy encoders"));
      }
      const auto check = [&](const std::string& name,
                             const std::vector<float>& values,
                             uint64_t expected, bool fp16_range) {
        CheckExpectedInternal(name, values.size(), expected);
        CheckFoldedFloats(name, values, fp16_range && check_fp16);
      };
      if (layer.mha.q_b.empty()) {
        throw Exception(Invalid(prefix + ".mha.q_b", "missing folded biases"));
      }
      RequirePositiveMultipleOf8(prefix + ".mha.q_b", layer.mha.q_b.size());
      const uint64_t layer_d_model = layer.mha.q_b.size();
      const uint64_t layer_depth =
          (layer_d_model % heads == 0) ? layer_d_model / heads : 0;
      if (layer_depth == 0 || (layer_depth % 8) != 0 ||
          layer_depth > kMaxAttentionDepth) {
        throw Exception(Invalid(prefix + ".mha",
                                "unsupported attention head depth " +
                                    std::to_string(layer_depth) +
                                    " (must be a multiple of 8 <= " +
                                    std::to_string(kMaxAttentionDepth) + ")"));
      }
      check(prefix + ".mha.q_w", layer.mha.q_w,
            CheckedMul(layer_d_model, policy_embedding), true);
      check(prefix + ".mha.q_b", layer.mha.q_b, layer_d_model, false);
      check(prefix + ".mha.k_w", layer.mha.k_w,
            CheckedMul(layer_d_model, policy_embedding), true);
      check(prefix + ".mha.k_b", layer.mha.k_b, layer_d_model, false);
      check(prefix + ".mha.v_w", layer.mha.v_w,
            CheckedMul(layer_d_model, policy_embedding), true);
      check(prefix + ".mha.v_b", layer.mha.v_b, layer_d_model, false);
      check(prefix + ".mha.dense_w", layer.mha.dense_w,
            CheckedMul(policy_embedding, layer_d_model), true);
      check(prefix + ".mha.dense_b", layer.mha.dense_b, policy_embedding,
            false);
      check(prefix + ".ln1_gammas", layer.ln1_gammas, policy_embedding, false);
      check(prefix + ".ln1_betas", layer.ln1_betas, policy_embedding, false);
      if (layer.ffn.dense1_b.empty()) {
        throw Exception(
            Invalid(prefix + ".ffn.dense1_b", "missing folded biases"));
      }
      RequirePositiveMultipleOf8(prefix + ".ffn.dense1_b",
                                 layer.ffn.dense1_b.size());
      const uint64_t layer_dff = layer.ffn.dense1_b.size();
      check(prefix + ".ffn.dense1_w", layer.ffn.dense1_w,
            CheckedMul(layer_dff, policy_embedding), true);
      check(prefix + ".ffn.dense1_b", layer.ffn.dense1_b, layer_dff, false);
      check(prefix + ".ffn.dense2_w", layer.ffn.dense2_w,
            CheckedMul(policy_embedding, layer_dff), true);
      check(prefix + ".ffn.dense2_b", layer.ffn.dense2_b, policy_embedding,
            false);
      check(prefix + ".ln2_gammas", layer.ln2_gammas, policy_embedding, false);
      check(prefix + ".ln2_betas", layer.ln2_betas, policy_embedding, false);
      if (!have_dims) {
        have_dims = true;
        encoder_d_model = layer_d_model;
        encoder_depth = layer_depth;
        encoder_dff = layer_dff;
      } else if (layer_d_model != encoder_d_model ||
                 layer_depth != encoder_depth || layer_dff != encoder_dff) {
        throw Exception(Invalid(
            prefix,
            "all policy encoder layers must have identical dimensions"));
      }
    }
  }

  const uint64_t value_channels = value_head.value.biases.size();
  RequirePositiveMultipleOf8("value", value_channels);
  ValidateFoldedConvBlock(value_head.value, "value", value_channels, channels,
                          1, check_fp16);
  RequirePositiveMultipleOf8("ip1_val_b", value_head.ip1_val_b.size());
  const uint64_t hidden_value = value_head.ip1_val_b.size();
  const uint64_t val_outputs = flags.wdl ? 3 : 1;
  if (value_head.ip1_val_w.size() !=
          CheckedMul(hidden_value, CheckedMul(value_channels, 64)) ||
      value_head.ip2_val_w.size() != CheckedMul(val_outputs, hidden_value) ||
      value_head.ip2_val_b.size() != val_outputs) {
    throw Exception(Invalid("value", "unexpected folded head dimensions"));
  }
  CheckFoldedFloats("ip1_val_w", value_head.ip1_val_w, check_fp16);
  CheckFoldedFloats("ip1_val_b", value_head.ip1_val_b, false);
  CheckFoldedFloats("ip2_val_w", value_head.ip2_val_w, check_fp16);
  CheckFoldedFloats("ip2_val_b", value_head.ip2_val_b, false);

  if (flags.moves_left) {
    const uint64_t moves_channels = weights.moves_left.biases.size();
    RequirePositiveMultipleOf8("moves_left", moves_channels);
    ValidateFoldedConvBlock(weights.moves_left, "moves_left", moves_channels,
                            channels, 1, check_fp16);
    RequirePositiveMultipleOf8("ip1_mov_b", weights.ip1_mov_b.size());
    const uint64_t hidden_moves = weights.ip1_mov_b.size();
    if (weights.ip1_mov_w.size() !=
            CheckedMul(hidden_moves, CheckedMul(moves_channels, 64)) ||
        weights.ip2_mov_w.size() != hidden_moves ||
        weights.ip2_mov_b.size() != 1) {
      throw Exception(
          Invalid("moves_left", "unexpected folded head dimensions"));
    }
    CheckFoldedFloats("ip1_mov_w", weights.ip1_mov_w, check_fp16);
    CheckFoldedFloats("ip1_mov_b", weights.ip1_mov_b, false);
    CheckFoldedFloats("ip2_mov_w", weights.ip2_mov_w, check_fp16);
    CheckFoldedFloats("ip2_mov_b", weights.ip2_mov_b, false);
  }
}

void ValidateAttentionBodyWeights(const pblczero::Weights& weights,
                       const AttentionBodyFormatFlags& flags) {
  if (weights.encoder().empty()) {
    throw Exception(Invalid("encoder", "missing attention encoder stack"));
  }
  if (weights.residual().size() != 0) {
    throw Exception(
        Invalid("residual", "Attention body network has no residual tower"));
  }
  if (weights.has_input()) {
    throw Exception(Invalid("input", "unexpected input conv block for attention body"));
  }
  if (weights.has_policy1() || weights.has_policy()) {
    throw Exception(
        Invalid("policy", "Legacy policy convolution is not supported for attention body"));
  }
  if (weights.has_value()) {
    throw Exception(Invalid("value", "unexpected value conv block for attention body"));
  }
  if (weights.has_moves_left()) {
    throw Exception(
        Invalid("moves_left", "unexpected moves-left conv block for attention body"));
  }
  if (!flags.multihead && weights.has_policy_heads()) {
    throw Exception(
        "Multi-head policy_heads is not supported by the vulkan backend yet.");
  }
  if (!flags.multihead && weights.has_value_heads()) {
    throw Exception(
        "Multi-head value_heads is not supported by the vulkan backend yet.");
  }
  if (!weights.pol_encoder().empty()) {
    throw Exception(
        "Policy encoder stack is not supported by the vulkan backend yet.");
  }
  if (weights.has_smolgen_b()) {
    throw Exception(Invalid("smolgen_b", "unexpected smolgen_b for attention body"));
  }

  const auto require_meta = [](const pblczero::Weights::Layer& layer,
                               const std::string& name) {
    return CheckLayer(layer, name, true);
  };
  const auto check = [](const LayerMeta& meta, const std::string& name,
                        uint64_t expected) {
    CheckExpectedInternal(name, meta.elements, expected);
  };

  uint64_t preproc_channels = 64;
  if (flags.pe_dense) {
    const LayerMeta pre_b =
        require_meta(weights.ip_emb_preproc_b(), "ip_emb_preproc_b");
    if (pre_b.elements == 0 || (pre_b.elements % 64) != 0) {
      throw Exception(Invalid("ip_emb_preproc_b",
                              "element count must be a positive multiple of 64"));
    }
    preproc_channels = pre_b.elements / 64;
    RequirePositiveMultipleOf8("ip_emb_preproc_b/64", preproc_channels);
    check(require_meta(weights.ip_emb_preproc_w(), "ip_emb_preproc_w"),
          "ip_emb_preproc_w", CheckedMul(pre_b.elements, 64 * 12));
  } else {
    ValidateUnusedEmptyLayer(weights.ip_emb_preproc_w(), "ip_emb_preproc_w");
    ValidateUnusedEmptyLayer(weights.ip_emb_preproc_b(), "ip_emb_preproc_b");
    ValidateUnusedEmptyLayer(weights.ip_emb_ln_gammas(), "ip_emb_ln_gammas");
    ValidateUnusedEmptyLayer(weights.ip_emb_ln_betas(), "ip_emb_ln_betas");
    ValidateUnusedEmptyLayer(weights.ip_emb_ffn().dense1_w(),
                             "ip_emb_ffn.dense1_w");
    ValidateUnusedEmptyLayer(weights.ip_emb_ffn().dense1_b(),
                             "ip_emb_ffn.dense1_b");
    ValidateUnusedEmptyLayer(weights.ip_emb_ffn().dense2_w(),
                             "ip_emb_ffn.dense2_w");
    ValidateUnusedEmptyLayer(weights.ip_emb_ffn().dense2_b(),
                             "ip_emb_ffn.dense2_b");
    ValidateUnusedEmptyLayer(weights.ip_emb_ffn_ln_gammas(),
                             "ip_emb_ffn_ln_gammas");
    ValidateUnusedEmptyLayer(weights.ip_emb_ffn_ln_betas(),
                             "ip_emb_ffn_ln_betas");
  }

  const LayerMeta ip_emb_w = require_meta(weights.ip_emb_w(), "ip_emb_w");
  const LayerMeta ip_emb_b = require_meta(weights.ip_emb_b(), "ip_emb_b");
  RequirePositiveMultipleOf8("ip_emb_b", ip_emb_b.elements);
  const uint64_t embedding = ip_emb_b.elements;
  check(ip_emb_w, "ip_emb_w", CheckedMul(embedding, 112 + preproc_channels));
  if (flags.pe_dense) {
    check(require_meta(weights.ip_emb_ln_gammas(), "ip_emb_ln_gammas"),
          "ip_emb_ln_gammas", embedding);
    check(require_meta(weights.ip_emb_ln_betas(), "ip_emb_ln_betas"),
          "ip_emb_ln_betas", embedding);
    const LayerMeta mult_gate =
        CheckLayer(weights.ip_mult_gate(), "ip_mult_gate", false);
    const LayerMeta add_gate =
        CheckLayer(weights.ip_add_gate(), "ip_add_gate", false);
    if ((mult_gate.elements != 0) != (add_gate.elements != 0)) {
      throw Exception(
          Invalid("ip_mult_gate",
                  "ip_mult_gate and ip_add_gate must both be present or absent"));
    }
    if (mult_gate.elements != 0) {
      check(mult_gate, "ip_mult_gate", CheckedMul(64, embedding));
      check(add_gate, "ip_add_gate", CheckedMul(64, embedding));
    }
    const auto& emb_ffn = weights.ip_emb_ffn();
    const LayerMeta emb_ffn_d1_b =
        require_meta(emb_ffn.dense1_b(), "ip_emb_ffn.dense1_b");
    RequirePositiveMultipleOf8("ip_emb_ffn.dense1_b", emb_ffn_d1_b.elements);
    const uint64_t emb_dff = emb_ffn_d1_b.elements;
    check(require_meta(emb_ffn.dense1_w(), "ip_emb_ffn.dense1_w"),
          "ip_emb_ffn.dense1_w", CheckedMul(emb_dff, embedding));
    check(require_meta(emb_ffn.dense2_w(), "ip_emb_ffn.dense2_w"),
          "ip_emb_ffn.dense2_w", CheckedMul(embedding, emb_dff));
    check(require_meta(emb_ffn.dense2_b(), "ip_emb_ffn.dense2_b"),
          "ip_emb_ffn.dense2_b", embedding);
    check(
        require_meta(weights.ip_emb_ffn_ln_gammas(), "ip_emb_ffn_ln_gammas"),
        "ip_emb_ffn_ln_gammas", embedding);
    check(require_meta(weights.ip_emb_ffn_ln_betas(), "ip_emb_ffn_ln_betas"),
          "ip_emb_ffn_ln_betas", embedding);
  } else {
    check(require_meta(weights.ip_mult_gate(), "ip_mult_gate"), "ip_mult_gate",
          CheckedMul(64, embedding));
    check(require_meta(weights.ip_add_gate(), "ip_add_gate"), "ip_add_gate",
          CheckedMul(64, embedding));
  }

  const uint64_t heads = weights.headcount();
  if (heads == 0) {
    throw Exception(
        Invalid("headcount", "attention head count must be positive"));
  }
  bool have_dims = false;
  uint64_t d_model = 0;
  uint64_t depth = 0;
  uint64_t dff = 0;
  uint64_t smol_compress = 0;
  uint64_t smol_hidden = 0;
  uint64_t smol_outputs = 0;
  for (size_t b = 0; b < weights.encoder().size(); ++b) {
    const auto& enc = weights.encoder(b);
    const std::string prefix = "encoder[" + std::to_string(b) + "]";
    const auto& mha = enc.mha();
    const LayerMeta q_b = require_meta(mha.q_b(), prefix + ".mha.q_b");
    RequirePositiveMultipleOf8(prefix + ".mha.q_b", q_b.elements);
    const uint64_t layer_d_model = q_b.elements;
    const uint64_t layer_depth =
        (layer_d_model % heads == 0) ? layer_d_model / heads : 0;
    if (layer_depth == 0 || (layer_depth % 8) != 0 ||
        layer_depth > kMaxAttentionDepth) {
      throw Exception(Invalid(prefix + ".mha",
                              "unsupported attention head depth " +
                                  std::to_string(layer_depth) +
                                  " (must be a multiple of 8 <= " +
                                  std::to_string(kMaxAttentionDepth) + ")"));
    }
    check(require_meta(mha.q_w(), prefix + ".mha.q_w"), prefix + ".mha.q_w",
          CheckedMul(layer_d_model, embedding));
    check(require_meta(mha.k_w(), prefix + ".mha.k_w"), prefix + ".mha.k_w",
          CheckedMul(layer_d_model, embedding));
    check(require_meta(mha.k_b(), prefix + ".mha.k_b"), prefix + ".mha.k_b",
          layer_d_model);
    check(require_meta(mha.v_w(), prefix + ".mha.v_w"), prefix + ".mha.v_w",
          CheckedMul(layer_d_model, embedding));
    check(require_meta(mha.v_b(), prefix + ".mha.v_b"), prefix + ".mha.v_b",
          layer_d_model);
    check(require_meta(mha.dense_w(), prefix + ".mha.dense_w"),
          prefix + ".mha.dense_w", CheckedMul(embedding, layer_d_model));
    check(require_meta(mha.dense_b(), prefix + ".mha.dense_b"),
          prefix + ".mha.dense_b", embedding);
    ValidateUnusedEmptyLayer(mha.rpe_q(), prefix + ".mha.rpe_q");
    ValidateUnusedEmptyLayer(mha.rpe_k(), prefix + ".mha.rpe_k");
    ValidateUnusedEmptyLayer(mha.rpe_v(), prefix + ".mha.rpe_v");
    if (!mha.has_smolgen()) {
      throw Exception(Invalid(prefix + ".mha.smolgen", "missing tensor"));
    }
    const auto& smol = mha.smolgen();
    const LayerMeta compress =
        require_meta(smol.compress(), prefix + ".mha.smolgen.compress");
    if (compress.elements == 0 || (compress.elements % embedding) != 0) {
      throw Exception(Invalid(prefix + ".mha.smolgen.compress",
                              "element count is not divisible by embedding"));
    }
    const uint64_t layer_compress = compress.elements / embedding;
    RequirePositiveMultipleOf8(prefix + ".mha.smolgen.compress",
                               layer_compress);
    const LayerMeta dense1_b =
        require_meta(smol.dense1_b(), prefix + ".mha.smolgen.dense1_b");
    RequirePositiveMultipleOf8(prefix + ".mha.smolgen.dense1_b",
                               dense1_b.elements);
    const uint64_t layer_hidden = dense1_b.elements;
    check(require_meta(smol.dense1_w(), prefix + ".mha.smolgen.dense1_w"),
          prefix + ".mha.smolgen.dense1_w",
          CheckedMul(layer_hidden, CheckedMul(64, layer_compress)));
    check(require_meta(smol.ln1_gammas(), prefix + ".mha.smolgen.ln1_gammas"),
          prefix + ".mha.smolgen.ln1_gammas", layer_hidden);
    check(require_meta(smol.ln1_betas(), prefix + ".mha.smolgen.ln1_betas"),
          prefix + ".mha.smolgen.ln1_betas", layer_hidden);
    const LayerMeta dense2_b =
        require_meta(smol.dense2_b(), prefix + ".mha.smolgen.dense2_b");
    RequirePositiveMultipleOf8(prefix + ".mha.smolgen.dense2_b",
                               dense2_b.elements);
    const uint64_t layer_outputs = dense2_b.elements;
    if ((layer_outputs % heads) != 0 || (((layer_outputs / heads) % 8) != 0)) {
      throw Exception(
          Invalid(prefix + ".mha.smolgen.dense2_b",
                  "outputs per head must be a positive multiple of 8"));
    }
    check(require_meta(smol.dense2_w(), prefix + ".mha.smolgen.dense2_w"),
          prefix + ".mha.smolgen.dense2_w",
          CheckedMul(layer_outputs, layer_hidden));
    check(require_meta(smol.ln2_gammas(), prefix + ".mha.smolgen.ln2_gammas"),
          prefix + ".mha.smolgen.ln2_gammas", layer_outputs);
    check(require_meta(smol.ln2_betas(), prefix + ".mha.smolgen.ln2_betas"),
          prefix + ".mha.smolgen.ln2_betas", layer_outputs);
    check(require_meta(enc.ln1_gammas(), prefix + ".ln1_gammas"),
          prefix + ".ln1_gammas", embedding);
    check(require_meta(enc.ln1_betas(), prefix + ".ln1_betas"),
          prefix + ".ln1_betas", embedding);
    check(require_meta(enc.ln2_gammas(), prefix + ".ln2_gammas"),
          prefix + ".ln2_gammas", embedding);
    check(require_meta(enc.ln2_betas(), prefix + ".ln2_betas"),
          prefix + ".ln2_betas", embedding);
    const auto& ffn = enc.ffn();
    const LayerMeta dense1_b_ffn =
        require_meta(ffn.dense1_b(), prefix + ".ffn.dense1_b");
    RequirePositiveMultipleOf8(prefix + ".ffn.dense1_b", dense1_b_ffn.elements);
    const uint64_t layer_dff = dense1_b_ffn.elements;
    check(require_meta(ffn.dense1_w(), prefix + ".ffn.dense1_w"),
          prefix + ".ffn.dense1_w", CheckedMul(layer_dff, embedding));
    check(require_meta(ffn.dense2_w(), prefix + ".ffn.dense2_w"),
          prefix + ".ffn.dense2_w", CheckedMul(embedding, layer_dff));
    check(require_meta(ffn.dense2_b(), prefix + ".ffn.dense2_b"),
          prefix + ".ffn.dense2_b", embedding);

    if (!have_dims) {
      have_dims = true;
      d_model = layer_d_model;
      depth = layer_depth;
      dff = layer_dff;
      smol_compress = layer_compress;
      smol_hidden = layer_hidden;
      smol_outputs = layer_outputs;
    } else if (layer_d_model != d_model || layer_depth != depth ||
               layer_dff != dff || layer_compress != smol_compress ||
               layer_hidden != smol_hidden || layer_outputs != smol_outputs) {
      throw Exception(Invalid(
          prefix,
          "all attention encoder layers must have identical dimensions"));
    }
  }
  const LayerMeta smolgen_w = require_meta(weights.smolgen_w(), "smolgen_w");
  if (smolgen_w.elements != CheckedMul(64 * 64, smol_outputs / heads)) {
    throw Exception(
        Invalid("smolgen_w",
                "expected " +
                    std::to_string(CheckedMul(64 * 64, smol_outputs / heads)) +
                    " elements for headcount " + std::to_string(heads) +
                    ", got " + std::to_string(smolgen_w.elements)));
  }

  // Attention policy head(s).
  const auto validate_attn_policy_layers =
      [&](const pblczero::Weights::Layer& pol_w,
          const pblczero::Weights::Layer& pol_b,
          const pblczero::Weights::Layer& pol2_w,
          const pblczero::Weights::Layer& pol2_b,
          const pblczero::Weights::Layer& pol3_w,
          const pblczero::Weights::Layer& pol3_b,
          const pblczero::Weights::Layer& pol4_w, const std::string& prefix) {
        const LayerMeta ip_pol_w = require_meta(pol_w, prefix + "ip_pol_w");
        const LayerMeta ip_pol_b = require_meta(pol_b, prefix + "ip_pol_b");
        RequirePositiveMultipleOf8(prefix + "ip_pol_b", ip_pol_b.elements);
        const uint64_t policy_embedding = ip_pol_b.elements;
        check(ip_pol_w, prefix + "ip_pol_w",
              CheckedMul(policy_embedding, embedding));
        const LayerMeta ip2_pol_b = require_meta(pol2_b, prefix + "ip2_pol_b");
        RequirePositiveMultipleOf8(prefix + "ip2_pol_b", ip2_pol_b.elements);
        const uint64_t policy_d_model = ip2_pol_b.elements;
        check(require_meta(pol2_w, prefix + "ip2_pol_w"), prefix + "ip2_pol_w",
              CheckedMul(policy_d_model, policy_embedding));
        check(require_meta(pol3_w, prefix + "ip3_pol_w"), prefix + "ip3_pol_w",
              CheckedMul(policy_d_model, policy_embedding));
        check(require_meta(pol3_b, prefix + "ip3_pol_b"), prefix + "ip3_pol_b",
              policy_d_model);
        check(require_meta(pol4_w, prefix + "ip4_pol_w"), prefix + "ip4_pol_w",
              CheckedMul(4, policy_d_model));
      };
  if (weights.has_policy_heads()) {
    const auto& ph = weights.policy_heads();
    const bool has_shared = ph.has_ip_pol_w() && ph.has_ip_pol_b();
    if (ph.has_ip_pol_w()) ValidateUnusedLayer(ph.ip_pol_w(), "policy_heads.ip_pol_w");
    if (ph.has_ip_pol_b()) ValidateUnusedLayer(ph.ip_pol_b(), "policy_heads.ip_pol_b");
    const auto check_sub_pol = [&](const pblczero::Weights::PolicyHead& sub,
                                   const std::string& name, bool selected) {
      const auto& pw = sub.has_ip_pol_w()
                           ? sub.ip_pol_w()
                           : (has_shared ? ph.ip_pol_w() : weights.ip_pol_w());
      const auto& pb = sub.has_ip_pol_b()
                           ? sub.ip_pol_b()
                           : (has_shared ? ph.ip_pol_b() : weights.ip_pol_b());
      if (selected) {
        if (!sub.pol_encoder().empty()) {
          throw Exception(Invalid(name + ".pol_encoder",
                                  "policy encoders in attention-body multihead "
                                  "are not supported yet"));
        }
        validate_attn_policy_layers(pw, pb, sub.ip2_pol_w(), sub.ip2_pol_b(),
                                    sub.ip3_pol_w(), sub.ip3_pol_b(),
                                    sub.ip4_pol_w(), name + ".");
      } else {
        ValidateUnusedLayer(sub.ip_pol_w(), name + ".ip_pol_w");
        ValidateUnusedLayer(sub.ip_pol_b(), name + ".ip_pol_b");
        ValidateUnusedLayer(sub.ip2_pol_w(), name + ".ip2_pol_w");
        ValidateUnusedLayer(sub.ip2_pol_b(), name + ".ip2_pol_b");
        ValidateUnusedLayer(sub.ip3_pol_w(), name + ".ip3_pol_w");
        ValidateUnusedLayer(sub.ip3_pol_b(), name + ".ip3_pol_b");
        ValidateUnusedLayer(sub.ip4_pol_w(), name + ".ip4_pol_w");
      }
    };
    bool found = false;
    if (ph.has_vanilla()) {
      const bool sel = flags.policy_head == "vanilla";
      found = found || sel;
      check_sub_pol(ph.vanilla(), "policy_heads.vanilla", sel);
    }
    if (ph.has_optimistic_st()) {
      const bool sel = flags.policy_head == "optimistic";
      found = found || sel;
      check_sub_pol(ph.optimistic_st(), "policy_heads.optimistic_st", sel);
    }
    if (ph.has_soft()) {
      const bool sel = flags.policy_head == "soft";
      found = found || sel;
      check_sub_pol(ph.soft(), "policy_heads.soft", sel);
    }
    if (ph.has_opponent()) {
      const bool sel = flags.policy_head == "opponent";
      found = found || sel;
      check_sub_pol(ph.opponent(), "policy_heads.opponent", sel);
    }
    if (!found) {
      throw Exception("The policy head you specified '" + flags.policy_head +
                      "' does not exist in this net.");
    }
  } else {
    validate_attn_policy_layers(weights.ip_pol_w(), weights.ip_pol_b(),
                                weights.ip2_pol_w(), weights.ip2_pol_b(),
                                weights.ip3_pol_w(), weights.ip3_pol_b(),
                                weights.ip4_pol_w(), "");
  }

  // Attention-body value head(s) (FC input is the embedding directly).
  const uint64_t val_outputs = flags.wdl ? 3 : 1;
  const auto validate_value_layers =
      [&](const pblczero::Weights::Layer& vw,
          const pblczero::Weights::Layer& vb,
          const pblczero::Weights::Layer& v1w,
          const pblczero::Weights::Layer& v1b,
          const pblczero::Weights::Layer& v2w,
          const pblczero::Weights::Layer& v2b, const std::string& prefix) {
        const LayerMeta ip_val_w = require_meta(vw, prefix + "ip_val_w");
        const LayerMeta ip_val_b = require_meta(vb, prefix + "ip_val_b");
        RequirePositiveMultipleOf8(prefix + "ip_val_b", ip_val_b.elements);
        const uint64_t value_channels = ip_val_b.elements;
        check(ip_val_w, prefix + "ip_val_w",
              CheckedMul(value_channels, embedding));
        const LayerMeta ip1_val_b = require_meta(v1b, prefix + "ip1_val_b");
        RequirePositiveMultipleOf8(prefix + "ip1_val_b", ip1_val_b.elements);
        const uint64_t hidden_value = ip1_val_b.elements;
        check(require_meta(v1w, prefix + "ip1_val_w"), prefix + "ip1_val_w",
              CheckedMul(hidden_value, CheckedMul(value_channels, 64)));
        check(require_meta(v2b, prefix + "ip2_val_b"), prefix + "ip2_val_b",
              val_outputs);
        check(require_meta(v2w, prefix + "ip2_val_w"), prefix + "ip2_val_w",
              CheckedMul(val_outputs, hidden_value));
      };
  if (weights.has_value_heads()) {
    const auto& vh = weights.value_heads();
    const auto check_sub_val = [&](const pblczero::Weights::ValueHead& sub,
                                   const std::string& name, bool selected) {
      if (selected) {
        validate_value_layers(sub.ip_val_w(), sub.ip_val_b(), sub.ip1_val_w(),
                              sub.ip1_val_b(), sub.ip2_val_w(), sub.ip2_val_b(),
                              name + ".");
      } else {
        ValidateUnusedLayer(sub.ip_val_w(), name + ".ip_val_w");
        ValidateUnusedLayer(sub.ip_val_b(), name + ".ip_val_b");
        ValidateUnusedLayer(sub.ip1_val_w(), name + ".ip1_val_w");
        ValidateUnusedLayer(sub.ip1_val_b(), name + ".ip1_val_b");
        ValidateUnusedLayer(sub.ip2_val_w(), name + ".ip2_val_w");
        ValidateUnusedLayer(sub.ip2_val_b(), name + ".ip2_val_b");
      }
      ValidateUnusedLayer(sub.ip_val_err_w(), name + ".ip_val_err_w");
      ValidateUnusedLayer(sub.ip_val_err_b(), name + ".ip_val_err_b");
      ValidateUnusedLayer(sub.ip_val_cat_w(), name + ".ip_val_cat_w");
      ValidateUnusedLayer(sub.ip_val_cat_b(), name + ".ip_val_cat_b");
    };
    bool found = false;
    if (vh.has_winner()) {
      const bool sel = flags.value_head == "winner";
      found = found || sel;
      check_sub_val(vh.winner(), "value_heads.winner", sel);
    }
    if (vh.has_q()) {
      const bool sel = flags.value_head == "q";
      found = found || sel;
      check_sub_val(vh.q(), "value_heads.q", sel);
    }
    if (vh.has_st()) {
      const bool sel = flags.value_head == "st";
      found = found || sel;
      check_sub_val(vh.st(), "value_heads.st", sel);
    }
    if (!found) {
      throw Exception("The value head you specified '" + flags.value_head +
                      "' does not exist in this net.");
    }
  } else {
    validate_value_layers(weights.ip_val_w(), weights.ip_val_b(),
                          weights.ip1_val_w(), weights.ip1_val_b(),
                          weights.ip2_val_w(), weights.ip2_val_b(), "");
  }

  if (flags.moves_left) {
    const LayerMeta ip_mov_w = require_meta(weights.ip_mov_w(), "ip_mov_w");
    const LayerMeta ip_mov_b = require_meta(weights.ip_mov_b(), "ip_mov_b");
    RequirePositiveMultipleOf8("ip_mov_b", ip_mov_b.elements);
    const uint64_t moves_channels = ip_mov_b.elements;
    check(ip_mov_w, "ip_mov_w", CheckedMul(moves_channels, embedding));
    const LayerMeta ip1_mov_b = require_meta(weights.ip1_mov_b(), "ip1_mov_b");
    RequirePositiveMultipleOf8("ip1_mov_b", ip1_mov_b.elements);
    const uint64_t hidden_moves = ip1_mov_b.elements;
    check(require_meta(weights.ip1_mov_w(), "ip1_mov_w"), "ip1_mov_w",
          CheckedMul(hidden_moves, CheckedMul(moves_channels, 64)));
    check(require_meta(weights.ip2_mov_b(), "ip2_mov_b"), "ip2_mov_b", 1);
    check(require_meta(weights.ip2_mov_w(), "ip2_mov_w"), "ip2_mov_w",
          hidden_moves);
  } else {
    ValidateUnusedLayer(weights.ip_mov_w(), "ip_mov_w");
    ValidateUnusedLayer(weights.ip_mov_b(), "ip_mov_b");
    ValidateUnusedLayer(weights.ip1_mov_w(), "ip1_mov_w");
    ValidateUnusedLayer(weights.ip1_mov_b(), "ip1_mov_b");
    ValidateUnusedLayer(weights.ip2_mov_w(), "ip2_mov_w");
    ValidateUnusedLayer(weights.ip2_mov_b(), "ip2_mov_b");
  }
  (void)depth;
}

template <typename DataType>
void ValidateFoldedAttentionBodyWeights(const MultiHeadWeights& weights,
                                        const AttentionBodyFormatFlags& flags) {
  if (!weights.residual.empty()) {
    throw Exception(
        Invalid("residual", "Attention body network has no residual tower"));
  }
  if (weights.encoder.empty()) {
    throw Exception(Invalid("encoder", "missing attention encoder stack"));
  }
  if (weights.encoder_head_count <= 0) {
    throw Exception(
        Invalid("headcount", "attention head count must be positive"));
  }
  const uint64_t heads = static_cast<uint64_t>(weights.encoder_head_count);
  if (!weights.has_smolgen) {
    throw Exception(Invalid("smolgen_w", "missing tensor"));
  }
  if (!weights.policy_heads.contains(flags.policy_head)) {
    throw Exception(Invalid("policy_heads",
                            "missing '" + flags.policy_head + "' head"));
  }
  if (!weights.value_heads.contains(flags.value_head)) {
    throw Exception(
        Invalid("value_heads", "missing '" + flags.value_head + "' head"));
  }
  const auto& policy_head = weights.policy_heads.at(flags.policy_head);
  const auto& value_head = weights.value_heads.at(flags.value_head);
  if (!policy_head.pol_encoder.empty()) {
    throw Exception(Invalid("policy", "policy encoders are not supported"));
  }
  if (!policy_head.policy1.weights.empty() ||
      !policy_head.policy1.biases.empty() ||
      !policy_head.policy.weights.empty() ||
      !policy_head.policy.biases.empty()) {
    throw Exception(
        Invalid("policy", "legacy policy convolution is not supported for attention body"));
  }
  if (!value_head.value.weights.empty() || !value_head.value.biases.empty()) {
    throw Exception(Invalid("value", "unexpected value conv for attention body"));
  }
  if (!weights.moves_left.weights.empty() ||
      !weights.moves_left.biases.empty()) {
    throw Exception(Invalid("moves_left", "unexpected moves-left conv for attention body"));
  }

  constexpr bool check_fp16 = kIsFp16<DataType>;
  const auto check = [](const std::string& name,
                        const std::vector<float>& values, uint64_t expected,
                        bool fp16_range) {
    CheckExpectedInternal(name, values.size(), expected);
    CheckFoldedFloats(name, values, fp16_range && check_fp16);
  };

  if (weights.ip_emb_b.empty()) {
    throw Exception(Invalid("ip_emb_b", "missing folded biases"));
  }
  const uint64_t embedding = weights.ip_emb_b.size();
  RequirePositiveMultipleOf8("ip_emb_b", embedding);
  uint64_t preproc_channels = 64;
  if (flags.pe_dense) {
    if (weights.ip_emb_preproc_b.empty() ||
        (weights.ip_emb_preproc_b.size() % 64) != 0) {
      throw Exception(Invalid("ip_emb_preproc_b",
                              "element count must be a positive multiple of 64"));
    }
    preproc_channels = weights.ip_emb_preproc_b.size() / 64;
    RequirePositiveMultipleOf8("ip_emb_preproc_b/64", preproc_channels);
    check("ip_emb_preproc_w", weights.ip_emb_preproc_w,
          CheckedMul(weights.ip_emb_preproc_b.size(), 64 * 12), true);
    check("ip_emb_preproc_b", weights.ip_emb_preproc_b,
          CheckedMul(64, preproc_channels), false);
    check("ip_emb_w", weights.ip_emb_w,
          CheckedMul(embedding, 112 + preproc_channels), true);
    check("ip_emb_b", weights.ip_emb_b, embedding, false);
    check("ip_emb_ln_gammas", weights.ip_emb_ln_gammas, embedding, false);
    check("ip_emb_ln_betas", weights.ip_emb_ln_betas, embedding, false);
    if (!weights.ip_mult_gate.empty() || !weights.ip_add_gate.empty()) {
      check("ip_mult_gate", weights.ip_mult_gate, CheckedMul(64, embedding),
            true);
      check("ip_add_gate", weights.ip_add_gate, CheckedMul(64, embedding),
            true);
    }
    if (weights.ip_emb_ffn.dense1_b.empty()) {
      throw Exception(Invalid("ip_emb_ffn.dense1_b", "missing folded biases"));
    }
    const uint64_t emb_dff = weights.ip_emb_ffn.dense1_b.size();
    RequirePositiveMultipleOf8("ip_emb_ffn.dense1_b", emb_dff);
    check("ip_emb_ffn.dense1_w", weights.ip_emb_ffn.dense1_w,
          CheckedMul(emb_dff, embedding), true);
    check("ip_emb_ffn.dense1_b", weights.ip_emb_ffn.dense1_b, emb_dff, false);
    check("ip_emb_ffn.dense2_w", weights.ip_emb_ffn.dense2_w,
          CheckedMul(embedding, emb_dff), true);
    check("ip_emb_ffn.dense2_b", weights.ip_emb_ffn.dense2_b, embedding, false);
    check("ip_emb_ffn_ln_gammas", weights.ip_emb_ffn_ln_gammas, embedding,
          false);
    check("ip_emb_ffn_ln_betas", weights.ip_emb_ffn_ln_betas, embedding, false);
  } else {
    check("ip_emb_w", weights.ip_emb_w, CheckedMul(embedding, 112 + 64), true);
    check("ip_emb_b", weights.ip_emb_b, embedding, false);
    check("ip_mult_gate", weights.ip_mult_gate, CheckedMul(64, embedding),
          true);
    check("ip_add_gate", weights.ip_add_gate, CheckedMul(64, embedding), true);
  }

  bool have_dims = false;
  uint64_t d_model = 0;
  uint64_t depth = 0;
  uint64_t dff = 0;
  uint64_t smol_compress = 0;
  uint64_t smol_hidden = 0;
  uint64_t smol_outputs = 0;
  for (size_t b = 0; b < weights.encoder.size(); ++b) {
    const auto& layer = weights.encoder[b];
    const std::string prefix = "encoder[" + std::to_string(b) + "]";
    if (layer.mha.q_b.empty()) {
      throw Exception(Invalid(prefix + ".mha.q_b", "missing folded biases"));
    }
    RequirePositiveMultipleOf8(prefix + ".mha.q_b", layer.mha.q_b.size());
    const uint64_t layer_d_model = layer.mha.q_b.size();
    const uint64_t layer_depth =
        (layer_d_model % heads == 0) ? layer_d_model / heads : 0;
    if (layer_depth == 0 || (layer_depth % 8) != 0 ||
        layer_depth > kMaxAttentionDepth) {
      throw Exception(Invalid(prefix + ".mha",
                              "unsupported attention head depth " +
                                  std::to_string(layer_depth) +
                                  " (must be a multiple of 8 <= " +
                                  std::to_string(kMaxAttentionDepth) + ")"));
    }
    check(prefix + ".mha.q_w", layer.mha.q_w,
          CheckedMul(layer_d_model, embedding), true);
    check(prefix + ".mha.q_b", layer.mha.q_b, layer_d_model, false);
    check(prefix + ".mha.k_w", layer.mha.k_w,
          CheckedMul(layer_d_model, embedding), true);
    check(prefix + ".mha.k_b", layer.mha.k_b, layer_d_model, false);
    check(prefix + ".mha.v_w", layer.mha.v_w,
          CheckedMul(layer_d_model, embedding), true);
    check(prefix + ".mha.v_b", layer.mha.v_b, layer_d_model, false);
    check(prefix + ".mha.dense_w", layer.mha.dense_w,
          CheckedMul(embedding, layer_d_model), true);
    check(prefix + ".mha.dense_b", layer.mha.dense_b, embedding, false);
    if (!layer.mha.has_smolgen) {
      throw Exception(Invalid(prefix + ".mha.smolgen", "missing tensor"));
    }
    const auto& smol = layer.mha.smolgen;
    if (smol.compress.size() % embedding != 0) {
      throw Exception(Invalid(prefix + ".mha.smolgen.compress",
                              "element count is not divisible by embedding"));
    }
    const uint64_t layer_compress = smol.compress.size() / embedding;
    RequirePositiveMultipleOf8(prefix + ".mha.smolgen.compress",
                               layer_compress);
    if (smol.dense1_b.empty()) {
      throw Exception(
          Invalid(prefix + ".mha.smolgen.dense1_b", "missing folded biases"));
    }
    RequirePositiveMultipleOf8(prefix + ".mha.smolgen.dense1_b",
                               smol.dense1_b.size());
    const uint64_t layer_hidden = smol.dense1_b.size();
    check(prefix + ".smolgen.compress", smol.compress,
          CheckedMul(layer_compress, embedding), true);
    check(prefix + ".smolgen.dense1_w", smol.dense1_w,
          CheckedMul(layer_hidden, CheckedMul(64, layer_compress)), true);
    check(prefix + ".smolgen.dense1_b", smol.dense1_b, layer_hidden, false);
    check(prefix + ".smolgen.ln1_gammas", smol.ln1_gammas, layer_hidden, false);
    check(prefix + ".smolgen.ln1_betas", smol.ln1_betas, layer_hidden, false);
    if (smol.dense2_b.empty()) {
      throw Exception(
          Invalid(prefix + ".mha.smolgen.dense2_b", "missing folded biases"));
    }
    RequirePositiveMultipleOf8(prefix + ".mha.smolgen.dense2_b",
                               smol.dense2_b.size());
    const uint64_t layer_outputs = smol.dense2_b.size();
    if ((layer_outputs % heads) != 0 || (((layer_outputs / heads) % 8) != 0)) {
      throw Exception(
          Invalid(prefix + ".mha.smolgen.dense2_b",
                  "outputs per head must be a positive multiple of 8"));
    }
    check(prefix + ".smolgen.dense2_w", smol.dense2_w,
          CheckedMul(layer_outputs, layer_hidden), true);
    check(prefix + ".smolgen.dense2_b", smol.dense2_b, layer_outputs, false);
    check(prefix + ".smolgen.ln2_gammas", smol.ln2_gammas, layer_outputs,
          false);
    check(prefix + ".smolgen.ln2_betas", smol.ln2_betas, layer_outputs, false);
    check(prefix + ".ln1_gammas", layer.ln1_gammas, embedding, false);
    check(prefix + ".ln1_betas", layer.ln1_betas, embedding, false);
    check(prefix + ".ln2_gammas", layer.ln2_gammas, embedding, false);
    check(prefix + ".ln2_betas", layer.ln2_betas, embedding, false);
    if (layer.ffn.dense1_b.empty()) {
      throw Exception(
          Invalid(prefix + ".ffn.dense1_b", "missing folded biases"));
    }
    RequirePositiveMultipleOf8(prefix + ".ffn.dense1_b",
                               layer.ffn.dense1_b.size());
    const uint64_t layer_dff = layer.ffn.dense1_b.size();
    check(prefix + ".ffn.dense1_w", layer.ffn.dense1_w,
          CheckedMul(layer_dff, embedding), true);
    check(prefix + ".ffn.dense1_b", layer.ffn.dense1_b, layer_dff, false);
    check(prefix + ".ffn.dense2_w", layer.ffn.dense2_w,
          CheckedMul(embedding, layer_dff), true);
    check(prefix + ".ffn.dense2_b", layer.ffn.dense2_b, embedding, false);

    if (!have_dims) {
      have_dims = true;
      d_model = layer_d_model;
      depth = layer_depth;
      dff = layer_dff;
      smol_compress = layer_compress;
      smol_hidden = layer_hidden;
      smol_outputs = layer_outputs;
    } else if (layer_d_model != d_model || layer_depth != depth ||
               layer_dff != dff || layer_compress != smol_compress ||
               layer_hidden != smol_hidden || layer_outputs != smol_outputs) {
      throw Exception(Invalid(
          prefix,
          "all attention encoder layers must have identical dimensions"));
    }
  }
  const uint64_t smol_out_per_head = smol_outputs / heads;
  if (weights.smolgen_w.size() != CheckedMul(64 * 64, smol_out_per_head)) {
    throw Exception(Invalid(
        "smolgen_w",
        "expected " + std::to_string(CheckedMul(64 * 64, smol_out_per_head)) +
            " elements for headcount " + std::to_string(heads) + ", got " +
            std::to_string(weights.smolgen_w.size())));
  }
  CheckFoldedFloats("smolgen_w", weights.smolgen_w, check_fp16);

  if (policy_head.ip_pol_b.empty()) {
    throw Exception(Invalid("ip_pol_b", "missing folded biases"));
  }
  RequirePositiveMultipleOf8("ip_pol_b", policy_head.ip_pol_b.size());
  const uint64_t policy_embedding = policy_head.ip_pol_b.size();
  check("ip_pol_w", policy_head.ip_pol_w,
        CheckedMul(policy_embedding, embedding), true);
  check("ip_pol_b", policy_head.ip_pol_b, policy_embedding, false);
  if (policy_head.ip2_pol_b.empty()) {
    throw Exception(Invalid("ip2_pol_b", "missing folded biases"));
  }
  RequirePositiveMultipleOf8("ip2_pol_b", policy_head.ip2_pol_b.size());
  const uint64_t policy_d_model = policy_head.ip2_pol_b.size();
  check("ip2_pol_w", policy_head.ip2_pol_w,
        CheckedMul(policy_d_model, policy_embedding), true);
  check("ip2_pol_b", policy_head.ip2_pol_b, policy_d_model, false);
  check("ip3_pol_w", policy_head.ip3_pol_w,
        CheckedMul(policy_d_model, policy_embedding), true);
  check("ip3_pol_b", policy_head.ip3_pol_b, policy_d_model, false);
  check("ip4_pol_w", policy_head.ip4_pol_w, CheckedMul(4, policy_d_model),
        true);

  if (value_head.ip_val_b.empty()) {
    throw Exception(Invalid("ip_val_b", "missing folded biases"));
  }
  RequirePositiveMultipleOf8("ip_val_b", value_head.ip_val_b.size());
  const uint64_t value_channels = value_head.ip_val_b.size();
  check("ip_val_w", value_head.ip_val_w, CheckedMul(value_channels, embedding),
        true);
  check("ip_val_b", value_head.ip_val_b, value_channels, false);
  if (value_head.ip1_val_b.empty()) {
    throw Exception(Invalid("ip1_val_b", "missing folded biases"));
  }
  RequirePositiveMultipleOf8("ip1_val_b", value_head.ip1_val_b.size());
  const uint64_t hidden_value = value_head.ip1_val_b.size();
  const uint64_t val_outputs = flags.wdl ? 3 : 1;
  check("ip1_val_w", value_head.ip1_val_w,
        CheckedMul(hidden_value, CheckedMul(value_channels, 64)), true);
  check("ip1_val_b", value_head.ip1_val_b, hidden_value, false);
  check("ip2_val_w", value_head.ip2_val_w,
        CheckedMul(val_outputs, hidden_value), true);
  check("ip2_val_b", value_head.ip2_val_b, val_outputs, false);

  if (flags.moves_left) {
    if (weights.ip_mov_b.empty()) {
      throw Exception(Invalid("ip_mov_b", "missing folded biases"));
    }
    RequirePositiveMultipleOf8("ip_mov_b", weights.ip_mov_b.size());
    const uint64_t moves_channels = weights.ip_mov_b.size();
    check("ip_mov_w", weights.ip_mov_w, CheckedMul(moves_channels, embedding),
          true);
    check("ip_mov_b", weights.ip_mov_b, moves_channels, false);
    if (weights.ip1_mov_b.empty()) {
      throw Exception(Invalid("ip1_mov_b", "missing folded biases"));
    }
    RequirePositiveMultipleOf8("ip1_mov_b", weights.ip1_mov_b.size());
    const uint64_t hidden_moves = weights.ip1_mov_b.size();
    check("ip1_mov_w", weights.ip1_mov_w,
          CheckedMul(hidden_moves, CheckedMul(moves_channels, 64)), true);
    check("ip1_mov_b", weights.ip1_mov_b, hidden_moves, false);
    check("ip2_mov_w", weights.ip2_mov_w, hidden_moves, true);
    check("ip2_mov_b", weights.ip2_mov_b, 1, false);
  }
  (void)depth;
  (void)d_model;
  (void)dff;
  (void)smol_compress;
  (void)smol_hidden;
}

template <typename DataType>
void ValidateFoldedConvWeights(const MultiHeadWeights& weights,
                               const WeightFormatFlags& flags) {
  if (weights.residual.empty()) {
    throw Exception(Invalid("residual", "missing residual tower"));
  }
  if (!weights.policy_heads.contains("vanilla")) {
    throw Exception(Invalid("policy_heads", "missing vanilla head"));
  }
  if (!weights.value_heads.contains("winner")) {
    throw Exception(Invalid("value_heads", "missing winner head"));
  }
  const auto& policy_head = weights.policy_heads.at("vanilla");
  const auto& value_head = weights.value_heads.at("winner");
  if (weights.input.biases.empty()) {
    throw Exception(Invalid("input", "missing folded input biases"));
  }
  const uint64_t channels = weights.input.biases.size();
  RequireResidualChannels("input", channels);
  if (weights.input.weights.size() !=
      CheckedMul(channels, CheckedMul(112, 9))) {
    throw Exception(Invalid("input", "unexpected folded element count"));
  }
  constexpr bool check_fp16 = kIsFp16<DataType>;
  CheckFoldedFloats("input.weights", weights.input.weights, check_fp16);
  CheckFoldedFloats("input.biases", weights.input.biases, false);
  for (size_t b = 0; b < weights.residual.size(); ++b) {
    const auto& block = weights.residual[b];
    const std::string prefix = "residual[" + std::to_string(b) + "]";
    ValidateFoldedConvBlock(block.conv1, prefix + ".conv1", channels, channels,
                            9, check_fp16);
    ValidateFoldedConvBlock(block.conv2, prefix + ".conv2", channels, channels,
                            9, check_fp16);
    if (block.has_se || flags.require_se) {
      ValidateSeUnitShapes(prefix + ".se", channels, block.se.w1.size(),
                           block.se.b1.size(), block.se.w2.size(),
                           block.se.b2.size());
      CheckFoldedFloats(prefix + ".se.w1", block.se.w1, check_fp16);
      CheckFoldedFloats(prefix + ".se.b1", block.se.b1, false);
      CheckFoldedFloats(prefix + ".se.w2", block.se.w2, check_fp16);
      CheckFoldedFloats(prefix + ".se.b2", block.se.b2, false);
    }
  }
  if (flags.conv_policy) {
    ValidateFoldedConvBlock(policy_head.policy1, "policy1", channels, channels,
                            9, check_fp16);
    const uint64_t policy_channels = policy_head.policy.biases.size();
    RequirePositiveMultipleOf8("policy", policy_channels);
    if (policy_channels < 73) {
      throw Exception(
          Invalid("policy", "policy conv requires at least 73 output channels"));
    }
    ValidateFoldedConvBlock(policy_head.policy, "policy", policy_channels,
                            channels, 9, check_fp16);
  } else {
    const uint64_t policy_channels = policy_head.policy.biases.size();
    RequirePositiveMultipleOf8("policy", policy_channels);
    ValidateFoldedConvBlock(policy_head.policy, "policy", policy_channels,
                            channels, 1, check_fp16);
    CheckExpectedInternal("ip_pol_b", policy_head.ip_pol_b.size(),
                          kNumOutputPolicy);
    CheckExpectedInternal(
        "ip_pol_w", policy_head.ip_pol_w.size(),
        CheckedMul(static_cast<uint64_t>(kNumOutputPolicy),
                   CheckedMul(policy_channels, 64)));
    CheckFoldedFloats("ip_pol_w", policy_head.ip_pol_w, check_fp16);
    CheckFoldedFloats("ip_pol_b", policy_head.ip_pol_b, false);
  }

  const uint64_t value_channels = value_head.value.biases.size();
  RequirePositiveMultipleOf8("value", value_channels);
  ValidateFoldedConvBlock(value_head.value, "value", value_channels, channels,
                          1, check_fp16);
  RequirePositiveMultipleOf8("ip1_val_b", value_head.ip1_val_b.size());
  const uint64_t hidden_value = value_head.ip1_val_b.size();
  const uint64_t val_outputs = flags.wdl ? 3 : 1;
  if (value_head.ip1_val_w.size() !=
          CheckedMul(hidden_value, CheckedMul(value_channels, 64)) ||
      value_head.ip2_val_w.size() != CheckedMul(val_outputs, hidden_value) ||
      value_head.ip2_val_b.size() != val_outputs) {
    throw Exception(Invalid("value", "unexpected folded head dimensions"));
  }
  CheckFoldedFloats("ip1_val_w", value_head.ip1_val_w, check_fp16);
  CheckFoldedFloats("ip1_val_b", value_head.ip1_val_b, false);
  CheckFoldedFloats("ip2_val_w", value_head.ip2_val_w, check_fp16);
  CheckFoldedFloats("ip2_val_b", value_head.ip2_val_b, false);

  if (flags.moves_left) {
    const uint64_t moves_channels = weights.moves_left.biases.size();
    RequirePositiveMultipleOf8("moves_left", moves_channels);
    ValidateFoldedConvBlock(weights.moves_left, "moves_left", moves_channels,
                            channels, 1, check_fp16);
    RequirePositiveMultipleOf8("ip1_mov_b", weights.ip1_mov_b.size());
    const uint64_t hidden_moves = weights.ip1_mov_b.size();
    if (weights.ip1_mov_w.size() !=
            CheckedMul(hidden_moves, CheckedMul(moves_channels, 64)) ||
        weights.ip2_mov_w.size() != hidden_moves ||
        weights.ip2_mov_b.size() != 1) {
      throw Exception(
          Invalid("moves_left", "unexpected folded head dimensions"));
    }
    CheckFoldedFloats("ip1_mov_w", weights.ip1_mov_w, check_fp16);
    CheckFoldedFloats("ip1_mov_b", weights.ip1_mov_b, false);
    CheckFoldedFloats("ip2_mov_w", weights.ip2_mov_w, check_fp16);
    CheckFoldedFloats("ip2_mov_b", weights.ip2_mov_b, false);
  }
}

namespace {

class WeightBuilder {
 public:
  WeightBuilder(uint64_t max_range, uint64_t alignment)
      : max_range_(max_range),
        alignment_(alignment),
        allocator_(max_range, alignment, max_range) {
    chunks_.emplace_back();
  }

  Tensor AppendBytes(const void* data, uint64_t bytes) {
    if (bytes == 0 || data == nullptr) {
      throw Exception("Cannot append an empty Vulkan weight tensor.");
    }
    if (bytes > max_range_ || bytes > std::numeric_limits<uint32_t>::max()) {
      throw Exception("Vulkan weight tensor exceeds arena max range.");
    }
    // Roll over to a new <max_range chunk when the current chunk cannot fit
    // this tensor while keeping every individual VkBuffer strictly <= max_range.
    if (allocator_.Used() > 0) {
      const uint64_t aligned =
          AlignUp(allocator_.Used(), alignment_);
      if (aligned > max_range_ || bytes > max_range_ - aligned) {
        chunks_.emplace_back();
        allocator_ = BumpAllocator(max_range_, alignment_, max_range_);
      }
    }
    const BumpAllocator::Slice slice = allocator_.Allocate(bytes);
    if (slice.offset > std::numeric_limits<uint32_t>::max() ||
        slice.size > std::numeric_limits<uint32_t>::max() ||
        slice.offset + slice.size > max_range_) {
      throw Exception("Vulkan weight tensor exceeds 32-bit range.");
    }
    auto& chunk = chunks_.back();
    const size_t prev = chunk.size();
    const size_t end = static_cast<size_t>(slice.offset + slice.size);
    if (chunk.size() < end) chunk.resize(end, std::byte{0});
    std::memcpy(chunk.data() + slice.offset, data, static_cast<size_t>(bytes));
    if (chunk.size() > prev) {
      bytes_used_ = CheckedAdd(bytes_used_, chunk.size() - prev);
    }
    return Tensor{static_cast<uint32_t>(slice.offset),
                  static_cast<uint32_t>(slice.size),
                  static_cast<uint32_t>(chunks_.size() - 1)};
  }

  Tensor AppendU32(const std::vector<uint32_t>& words) {
    return AppendBytes(words.data(),
                       CheckedMul(words.size(), sizeof(uint32_t)));
  }

  Tensor AppendF32(const std::vector<float>& values, uint64_t expected) {
    if (values.size() != expected) {
      throw Exception(Invalid("weight bias", "got " +
                                                 std::to_string(values.size()) +
                                                 " elements, expected " +
                                                 std::to_string(expected)));
    }
    return AppendBytes(values.data(), CheckedMul(values.size(), sizeof(float)));
  }

  Tensor AppendI32(const std::vector<int32_t>& values) {
    return AppendBytes(values.data(),
                       CheckedMul(values.size(), sizeof(int32_t)));
  }

  std::vector<std::byte> TakeBytes() { return std::move(chunks_[0]); }
  std::vector<std::vector<std::byte>> TakeExtraChunks() {
    std::vector<std::vector<std::byte>> extra;
    if (chunks_.size() > 1) {
      extra.reserve(chunks_.size() - 1);
      for (size_t i = 1; i < chunks_.size(); ++i) {
        extra.push_back(std::move(chunks_[i]));
      }
    }
    return extra;
  }
  uint64_t BytesUsed() const { return bytes_used_; }

 private:
  static uint64_t AlignUp(uint64_t value, uint64_t alignment) {
    if (alignment <= 1) return value;
    const uint64_t rem = value % alignment;
    if (rem == 0) return value;
    return CheckedAdd(value, alignment - rem);
  }

  uint64_t max_range_ = 0;
  uint64_t alignment_ = 64;
  BumpAllocator allocator_;
  std::vector<std::vector<std::byte>> chunks_;
  uint64_t bytes_used_ = 0;
};

std::vector<uint32_t> PackF16Pairs(const std::vector<float>& values) {
  if ((values.size() % 2) != 0) {
    throw Exception("Cannot pack an odd number of fp16 values.");
  }
  std::vector<uint32_t> words(values.size() / 2);
  for (size_t i = 0; i < words.size(); ++i) {
    const uint16_t low = FP32toFP16(values[2 * i]);
    const uint16_t high = FP32toFP16(values[2 * i + 1]);
    words[i] = static_cast<uint32_t>(low) | (static_cast<uint32_t>(high) << 16);
  }
  return words;
}

// Packs row-major W[N][K] into transposed [K][N] fp16 pairs for gemm_f16_slm.
std::vector<uint32_t> PackF16Transposed(const std::vector<float>& values,
                                        uint64_t n_dim, uint64_t k_dim) {
  if ((n_dim % 2) != 0 || values.size() != CheckedMul(n_dim, k_dim)) {
    throw Exception("Invalid dimensions for transposed fp16 weight packing.");
  }
  const uint64_t n_pairs = n_dim / 2;
  std::vector<uint32_t> words(static_cast<size_t>(CheckedMul(k_dim, n_pairs)));
  for (uint64_t k = 0; k < k_dim; ++k) {
    for (uint64_t p = 0; p < n_pairs; ++p) {
      const uint64_t n0 = p * 2;
      const uint16_t h0 =
          FP32toFP16(values[static_cast<size_t>(n0 * k_dim + k)]);
      const uint16_t h1 =
          FP32toFP16(values[static_cast<size_t>((n0 + 1) * k_dim + k)]);
      words[static_cast<size_t>(k * n_pairs + p)] =
          static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
    }
  }
  return words;
}

// Packs row-major W[N][K] into transposed [K][N] fp32 for gemm_f32_slm.
std::vector<float> PackF32Transposed(const std::vector<float>& values,
                                     uint64_t n_dim, uint64_t k_dim) {
  if (values.size() != CheckedMul(n_dim, k_dim)) {
    throw Exception("Invalid dimensions for transposed fp32 weight packing.");
  }
  std::vector<float> out(values.size());
  for (uint64_t k = 0; k < k_dim; ++k) {
    for (uint64_t n = 0; n < n_dim; ++n) {
      out[static_cast<size_t>(k * n_dim + n)] =
          values[static_cast<size_t>(n * k_dim + k)];
    }
  }
  return out;
}

std::vector<uint32_t> PackGemmF16(const std::vector<float>& values,
                                  uint64_t n_dim, uint64_t k_dim,
                                  bool transpose) {
  return transpose ? PackF16Transposed(values, n_dim, k_dim)
                   : PackF16Pairs(values);
}

std::vector<float> TransformConv3x3Winograd4x4F32(
    const std::vector<float>& source, uint64_t out_channels,
    uint64_t in_channels, const char* name) {
  CheckExpectedInternal(name, source.size(),
                        CheckedMul(CheckedMul(out_channels, in_channels), 9));
  static constexpr float g[6][3] = {
      {1.0f, 0.0f, 0.0f},
      {-2.0f / 3.0f, -2.0f / 3.0f, -2.0f / 3.0f},
      {-2.0f / 3.0f, 2.0f / 3.0f, -2.0f / 3.0f},
      {1.0f / 3.0f, 2.0f / 3.0f, 4.0f / 3.0f},
      {1.0f / 3.0f, -2.0f / 3.0f, 4.0f / 3.0f},
      {0.0f, 0.0f, 2.0f},
  };
  // Output layout: [36][Cin][Cout] native float (pre-transposed for batched
  // gemm_f32_slm).
  const uint64_t slice_elems = CheckedMul(in_channels, out_channels);
  std::vector<float> out(static_cast<size_t>(CheckedMul(36, slice_elems)),
                         0.0f);
  for (uint64_t c = 0; c < in_channels; ++c) {
    for (uint64_t o = 0; o < out_channels; ++o) {
      const float* w = &source[static_cast<size_t>((o * in_channels + c) * 9)];
      float tmp[6][3];
      for (int i = 0; i < 6; ++i) {
        for (int dx = 0; dx < 3; ++dx) {
          tmp[i][dx] = g[i][0] * w[0 * 3 + dx] + g[i][1] * w[1 * 3 + dx] +
                       g[i][2] * w[2 * 3 + dx];
        }
      }
      for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 6; ++j) {
          const uint64_t p = static_cast<uint64_t>(i * 6 + j);
          out[static_cast<size_t>(p * slice_elems + c * out_channels + o)] =
              tmp[i][0] * g[j][0] + tmp[i][1] * g[j][1] + tmp[i][2] * g[j][2];
        }
      }
    }
  }
  return out;
}

template <typename DataType>
Tensor AppendGemm(WeightBuilder& builder, const std::vector<float>& values,
                  uint64_t n_dim, uint64_t k_dim, bool transpose) {
  const uint64_t expected = CheckedMul(n_dim, k_dim);
  if constexpr (kIsFp32<DataType>) {
    if (transpose) {
      return builder.AppendF32(PackF32Transposed(values, n_dim, k_dim),
                               expected);
    }
    return builder.AppendF32(values, expected);
  } else {
    return builder.AppendU32(PackGemmF16(values, n_dim, k_dim, transpose));
  }
}

template <typename DataType>
Tensor AppendStorageVector(WeightBuilder& builder,
                           const std::vector<float>& values) {
  if constexpr (kIsFp32<DataType>) {
    return builder.AppendF32(values, values.size());
  } else {
    return builder.AppendU32(PackF16Pairs(values));
  }
}

std::vector<float> RepackConv3x3F32(const std::vector<float>& source,
                                    uint64_t out_channels, uint64_t in_channels,
                                    const char* name) {
  CheckExpectedInternal(name, source.size(),
                        CheckedMul(CheckedMul(out_channels, in_channels), 9));
  std::vector<float> out(source.size());
  for (uint64_t o = 0; o < out_channels; ++o) {
    for (uint64_t t = 0; t < 9; ++t) {
      for (uint64_t c = 0; c < in_channels; ++c) {
        out[static_cast<size_t>((o * 9 + t) * in_channels + c)] =
            source[static_cast<size_t>((o * in_channels + c) * 9 + t)];
      }
    }
  }
  return out;
}

std::vector<uint32_t> RepackConv3x3(const std::vector<float>& source,
                                    uint64_t out_channels, uint64_t in_channels,
                                    const char* name) {
  CheckExpectedInternal(name, source.size(),
                        CheckedMul(CheckedMul(out_channels, in_channels), 9));
  if (in_channels % 2 != 0) {
    throw Exception("Conv3x3 input channels must be even.");
  }
  const uint64_t pairs = in_channels / 2;
  std::vector<uint32_t> words(
      static_cast<size_t>(CheckedMul(CheckedMul(out_channels, 9), pairs)));
  for (uint64_t o = 0; o < out_channels; ++o) {
    for (uint64_t t = 0; t < 9; ++t) {
      for (uint64_t p = 0; p < pairs; ++p) {
        const uint64_t c0 = p * 2;
        const float w0 =
            source[static_cast<size_t>((o * in_channels + c0) * 9 + t)];
        const float w1 =
            source[static_cast<size_t>((o * in_channels + c0 + 1) * 9 + t)];
        const uint16_t h0 = FP32toFP16(w0);
        const uint16_t h1 = FP32toFP16(w1);
        words[static_cast<size_t>((o * 9 + t) * pairs + p)] =
            static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
      }
    }
  }
  return words;
}

std::vector<uint32_t> TransformConv3x3Winograd4x4(
    const std::vector<float>& source, uint64_t out_channels,
    uint64_t in_channels, const char* name) {
  CheckExpectedInternal(name, source.size(),
                        CheckedMul(CheckedMul(out_channels, in_channels), 9));
  if ((out_channels % 2) != 0) {
    throw Exception("Winograd Conv3x3 output channels must be even.");
  }
  // Diagonally-rescaled G = diag(4, 4, 4, 8, 8, 2) * G_std, paired with
  // B^T_scaled and A^T_scaled in winograd_common.glsl for optimal FP16 range.
  static constexpr float g[6][3] = {
      {1.0f, 0.0f, 0.0f},
      {-2.0f / 3.0f, -2.0f / 3.0f, -2.0f / 3.0f},
      {-2.0f / 3.0f, 2.0f / 3.0f, -2.0f / 3.0f},
      {1.0f / 3.0f, 2.0f / 3.0f, 4.0f / 3.0f},
      {1.0f / 3.0f, -2.0f / 3.0f, 4.0f / 3.0f},
      {0.0f, 0.0f, 2.0f},
  };
  // Output layout: [36][Cin][Cout] fp16 pairs (pre-transposed for batched
  // GEMM).
  const uint64_t out_pairs = out_channels / 2;
  const uint64_t slice_words = CheckedMul(in_channels, out_pairs);
  std::vector<uint32_t> words(static_cast<size_t>(CheckedMul(36, slice_words)),
                              0);
  auto transform_one = [&](uint64_t o, uint64_t c, float u[36]) {
    const float* w = &source[static_cast<size_t>((o * in_channels + c) * 9)];
    float tmp[6][3];
    for (int i = 0; i < 6; ++i) {
      for (int dx = 0; dx < 3; ++dx) {
        tmp[i][dx] = g[i][0] * w[0 * 3 + dx] + g[i][1] * w[1 * 3 + dx] +
                     g[i][2] * w[2 * 3 + dx];
      }
    }
    for (int i = 0; i < 6; ++i) {
      for (int j = 0; j < 6; ++j) {
        u[i * 6 + j] =
            tmp[i][0] * g[j][0] + tmp[i][1] * g[j][1] + tmp[i][2] * g[j][2];
      }
    }
  };
  float u0[36];
  float u1[36];
  for (uint64_t c = 0; c < in_channels; ++c) {
    for (uint64_t op = 0; op < out_pairs; ++op) {
      transform_one(op * 2, c, u0);
      transform_one(op * 2 + 1, c, u1);
      for (uint64_t p = 0; p < 36; ++p) {
        const uint16_t h0 = FP32toFP16(u0[p]);
        const uint16_t h1 = FP32toFP16(u1[p]);
        words[static_cast<size_t>(p * slice_words + c * out_pairs + op)] =
            static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
      }
    }
  }
  return words;
}

std::vector<uint32_t> PackConv3x3F16(const std::vector<float>& source,
                                     uint64_t out_channels,
                                     uint64_t in_channels, const char* name,
                                     bool use_winograd) {
  return use_winograd ? TransformConv3x3Winograd4x4(source, out_channels,
                                                    in_channels, name)
                      : RepackConv3x3(source, out_channels, in_channels, name);
}

template <typename DataType>
Tensor AppendConv3x3(WeightBuilder& builder, const std::vector<float>& source,
                     uint64_t out_channels, uint64_t in_channels,
                     const char* name, bool use_winograd) {
  if constexpr (kIsFp32<DataType>) {
    if (use_winograd) {
      const std::vector<float> wino = TransformConv3x3Winograd4x4F32(
          source, out_channels, in_channels, name);
      return builder.AppendF32(wino, wino.size());
    }
    return builder.AppendF32(
        RepackConv3x3F32(source, out_channels, in_channels, name),
        CheckedMul(CheckedMul(out_channels, in_channels), 9));
  } else {
    return builder.AppendU32(
        PackConv3x3F16(source, out_channels, in_channels, name, use_winograd));
  }
}

// W[out][in] where in is (channel * 64 + hw) is rearranged to lc0 NHWC token
// order (hw * channel + channel) for the SE-net FC hidden layers.
std::vector<float> ReorderHeadColumns(const std::vector<float>& source,
                                      uint64_t hidden, uint64_t channels,
                                      const char* name) {
  const uint64_t inputs = channels * 64;
  CheckExpectedInternal(name, source.size(), CheckedMul(hidden, inputs));
  std::vector<float> reordered(source.size());
  for (uint64_t o = 0; o < hidden; ++o) {
    for (uint64_t hw = 0; hw < 64; ++hw) {
      for (uint64_t c = 0; c < channels; ++c) {
        reordered[static_cast<size_t>(o * inputs + hw * channels + c)] =
            source[static_cast<size_t>(o * inputs + c * 64 + hw)];
      }
    }
  }
  return reordered;
}

std::vector<int32_t> BuildConvPolicyIndex(uint64_t channels) {
  const uint64_t used = channels * 64;
  std::vector<int32_t> index(used);
  for (uint64_t hw = 0; hw < 64; ++hw) {
    for (uint64_t c = 0; c < channels; ++c) {
      index[static_cast<size_t>(hw * channels + c)] =
          c < 73 ? static_cast<int32_t>(kConvPolicyMap[c * 64 + hw]) : -1;
    }
  }
  return index;
}

std::vector<int32_t> BuildDensePolicyIndex(uint64_t padded_outputs) {
  std::vector<int32_t> index(static_cast<size_t>(padded_outputs), -1);
  for (int32_t i = 0; i < kNumOutputPolicy; ++i) {
    index[static_cast<size_t>(i)] = i;
  }
  return index;
}

std::vector<int32_t> BuildAttnPolicyIndex() {
  constexpr size_t attn_used = 64 * 64 + 8 * 24;
  std::vector<int32_t> index(attn_used);
  for (size_t i = 0; i < attn_used; ++i) {
    index[i] = static_cast<int32_t>(kAttnPolicyMap[i]);
  }
  return index;
}

}  // namespace

template <typename DataType>
ConvWeightBlob PrepareConvWeights(const MultiHeadWeights& weights,
                                  uint64_t max_range, uint64_t alignment,
                                  bool transpose_gemm, bool use_winograd,
                                  const WeightFormatFlags& flags) {
  ValidateFoldedConvWeights<DataType>(weights, flags);
  WeightBuilder builder(max_range, alignment);
  ConvWeightBlob blob;
  ConvWeightTensors& tensors = blob.tensors;
  const auto& policy_head = weights.policy_heads.at("vanilla");
  const auto& value_head = weights.value_heads.at("winner");
  const bool wino = use_winograd;
  const bool trans = transpose_gemm;
  const auto append_conv3 = [&](const std::vector<float>& src, uint64_t oc,
                                uint64_t ic, const char* name) {
    return AppendConv3x3<DataType>(builder, src, oc, ic, name, wino);
  };
  const auto append_gemm = [&](const std::vector<float>& src, uint64_t n_dim,
                               uint64_t k_dim, bool do_trans) {
    return AppendGemm<DataType>(builder, src, n_dim, k_dim, do_trans);
  };
  const auto append_pairs = [&](const std::vector<float>& src) {
    return AppendStorageVector<DataType>(builder, src);
  };

  const uint64_t channels = weights.input.biases.size();
  if (channels == 0) {
    throw Exception(Invalid("input.biases", "missing folded biases"));
  }
  blob.residual_channels = static_cast<uint32_t>(channels);
  tensors.input_w =
      append_conv3(weights.input.weights, channels, 112, "input.weights");
  tensors.input_b = builder.AppendF32(weights.input.biases, channels);

  tensors.residual.resize(weights.residual.size());
  for (size_t b = 0; b < weights.residual.size(); ++b) {
    const auto& block = weights.residual[b];
    ResidualWeightTensors& out = tensors.residual[b];
    const std::string prefix = "residual[" + std::to_string(b) + "]";
    out.conv1_w = append_conv3(block.conv1.weights, channels, channels,
                               (prefix + ".conv1.weights").c_str());
    out.conv1_b = builder.AppendF32(block.conv1.biases, channels);
    out.conv2_w = append_conv3(block.conv2.weights, channels, channels,
                               (prefix + ".conv2.weights").c_str());
    out.conv2_b = builder.AppendF32(block.conv2.biases, channels);
    out.has_se = block.has_se;
    if (block.has_se) {
      const uint64_t se_hidden = block.se.b1.size();
      blob.se_hidden = static_cast<uint32_t>(se_hidden);
      out.se_w1 = append_gemm(block.se.w1, se_hidden, channels, wino);
      out.se_b1 = builder.AppendF32(block.se.b1, se_hidden);
      out.se_w2 = append_gemm(block.se.w2, 2 * channels, se_hidden, wino);
      out.se_b2 = builder.AppendF32(block.se.b2, 2 * channels);
      if (wino) {
        std::vector<float> b1b2;
        b1b2.reserve(static_cast<size_t>(se_hidden + 2 * channels));
        b1b2.insert(b1b2.end(), block.se.b1.begin(), block.se.b1.end());
        b1b2.insert(b1b2.end(), block.se.b2.begin(), block.se.b2.end());
        out.se_b1b2 = builder.AppendF32(b1b2, se_hidden + 2 * channels);
      }
    }
  }

  blob.policy_channels =
      static_cast<uint32_t>(policy_head.policy.biases.size());
  if (flags.conv_policy) {
    tensors.policy1_w = append_conv3(policy_head.policy1.weights, channels,
                                     channels, "policy1.weights");
    tensors.policy1_b = builder.AppendF32(policy_head.policy1.biases, channels);
    tensors.policy_w = append_conv3(policy_head.policy.weights,
                                    blob.policy_channels, channels,
                                    "policy.weights");
    tensors.policy_b =
        builder.AppendF32(policy_head.policy.biases, blob.policy_channels);
    tensors.policy_idx =
        builder.AppendI32(BuildConvPolicyIndex(blob.policy_channels));
  } else {
    tensors.policy_w = append_gemm(policy_head.policy.weights,
                                   blob.policy_channels, channels, trans);
    tensors.policy_b =
        builder.AppendF32(policy_head.policy.biases, blob.policy_channels);
    constexpr uint64_t dense_pad =
        (static_cast<uint64_t>(kNumOutputPolicy) + 7u) & ~uint64_t{7u};
    blob.policy_dense_outputs = static_cast<uint32_t>(dense_pad);
    std::vector<float> dense_w = ReorderHeadColumns(
        policy_head.ip_pol_w, kNumOutputPolicy, blob.policy_channels,
        "ip_pol_w");
    dense_w.resize(static_cast<size_t>(CheckedMul(
                       dense_pad,
                       CheckedMul(static_cast<uint64_t>(blob.policy_channels),
                                  64))),
                   0.0f);
    tensors.policy_dense_w = append_gemm(
        dense_w, dense_pad, static_cast<uint64_t>(blob.policy_channels) * 64,
        trans);
    std::vector<float> dense_b = policy_head.ip_pol_b;
    dense_b.resize(static_cast<size_t>(dense_pad), 0.0f);
    tensors.policy_dense_b = builder.AppendF32(dense_b, dense_pad);
    tensors.policy_idx = builder.AppendI32(BuildDensePolicyIndex(dense_pad));
  }

  blob.value_channels = static_cast<uint32_t>(value_head.value.biases.size());
  if (value_head.value.weights.size() !=
      static_cast<size_t>(blob.value_channels * channels)) {
    throw Exception(Invalid("value.weights", "unexpected element count"));
  }
  tensors.value_w = append_gemm(value_head.value.weights, blob.value_channels,
                                channels, trans);
  tensors.value_b =
      builder.AppendF32(value_head.value.biases, blob.value_channels);

  const uint64_t hidden_value = value_head.ip1_val_b.size();
  const uint64_t val_outputs = flags.wdl ? 3 : 1;
  blob.hidden_value_channels = static_cast<uint32_t>(hidden_value);
  if (value_head.ip1_val_w.size() !=
      hidden_value * static_cast<uint64_t>(blob.value_channels) * 64) {
    throw Exception(Invalid("ip1_val_w", "unexpected element count"));
  }
  tensors.ip1_val_w = append_gemm(
      ReorderHeadColumns(value_head.ip1_val_w, hidden_value,
                         blob.value_channels, "ip1_val_w"),
      hidden_value, blob.value_channels * 64, trans);
  tensors.ip1_val_b = builder.AppendF32(value_head.ip1_val_b, hidden_value);
  if (value_head.ip2_val_w.size() != val_outputs * hidden_value) {
    throw Exception(Invalid("ip2_val_w", "unexpected element count"));
  }
  tensors.ip2_val_w = append_pairs(value_head.ip2_val_w);
  tensors.ip2_val_b = builder.AppendF32(value_head.ip2_val_b, val_outputs);

  if (flags.moves_left) {
    blob.moves_channels =
        static_cast<uint32_t>(weights.moves_left.biases.size());
    if (weights.moves_left.weights.size() !=
        static_cast<size_t>(blob.moves_channels * channels)) {
      throw Exception(Invalid("moves_left.weights", "unexpected element count"));
    }
    tensors.moves_w = append_gemm(weights.moves_left.weights,
                                  blob.moves_channels, channels, trans);
    tensors.moves_b =
        builder.AppendF32(weights.moves_left.biases, blob.moves_channels);
    const uint64_t hidden_moves = weights.ip1_mov_b.size();
    blob.hidden_moves_channels = static_cast<uint32_t>(hidden_moves);
    if (weights.ip1_mov_w.size() !=
        hidden_moves * static_cast<uint64_t>(blob.moves_channels) * 64) {
      throw Exception(Invalid("ip1_mov_w", "unexpected element count"));
    }
    tensors.ip1_mov_w = append_gemm(
        ReorderHeadColumns(weights.ip1_mov_w, hidden_moves,
                           blob.moves_channels, "ip1_mov_w"),
        hidden_moves, blob.moves_channels * 64, trans);
    tensors.ip1_mov_b = builder.AppendF32(weights.ip1_mov_b, hidden_moves);
    if (weights.ip2_mov_w.size() != hidden_moves) {
      throw Exception(Invalid("ip2_mov_w", "unexpected element count"));
    }
    tensors.ip2_mov_w = append_pairs(weights.ip2_mov_w);
    tensors.ip2_mov_b = builder.AppendF32(weights.ip2_mov_b, 1);
  }

  blob.bytes = builder.TakeBytes();
  blob.extra_chunks = builder.TakeExtraChunks();
  blob.bytes_used = builder.BytesUsed();
  uint64_t total_chunk_bytes = blob.bytes.size();
  if (blob.bytes.size() > max_range) {
    throw Exception("Vulkan weights chunk exceeds the arena max range.");
  }
  for (const auto& chunk : blob.extra_chunks) {
    if (chunk.size() > max_range) {
      throw Exception("Vulkan weights chunk exceeds the arena max range.");
    }
    total_chunk_bytes = CheckedAdd(total_chunk_bytes, chunk.size());
  }
  if (total_chunk_bytes != blob.bytes_used) {
    throw Exception("Vulkan weights chunk byte total mismatch.");
  }
  return blob;
}

template <typename DataType>
ConvAttentionWeightBlob PrepareConvAttentionWeights(
    const MultiHeadWeights& weights, uint64_t max_range, uint64_t alignment,
    bool transpose_gemm, bool use_winograd, const WeightFormatFlags& flags) {
  ValidateFoldedConvAttentionWeights<DataType>(weights, flags);
  WeightBuilder builder(max_range, alignment);
  ConvAttentionWeightBlob blob;
  ConvAttentionWeightTensors& tensors = blob.tensors;
  const auto& policy_head = weights.policy_heads.at("vanilla");
  const auto& value_head = weights.value_heads.at("winner");
  const bool wino = use_winograd;
  const bool trans = transpose_gemm;
  const auto append_conv3 = [&](const std::vector<float>& src, uint64_t oc,
                                uint64_t ic, const char* name) {
    return AppendConv3x3<DataType>(builder, src, oc, ic, name, wino);
  };
  const auto append_gemm = [&](const std::vector<float>& src, uint64_t n_dim,
                               uint64_t k_dim, bool do_trans) {
    return AppendGemm<DataType>(builder, src, n_dim, k_dim, do_trans);
  };
  const auto append_pairs = [&](const std::vector<float>& src) {
    return AppendStorageVector<DataType>(builder, src);
  };

  const uint64_t channels = weights.input.biases.size();
  if (channels == 0) {
    throw Exception(Invalid("input.biases", "missing folded biases"));
  }
  blob.residual_channels = static_cast<uint32_t>(channels);
  tensors.input_w =
      append_conv3(weights.input.weights, channels, 112, "input.weights");
  tensors.input_b = builder.AppendF32(weights.input.biases, channels);

  tensors.residual.resize(weights.residual.size());
  for (size_t b = 0; b < weights.residual.size(); ++b) {
    const auto& block = weights.residual[b];
    ResidualWeightTensors& out = tensors.residual[b];
    const std::string prefix = "residual[" + std::to_string(b) + "]";
    out.conv1_w = append_conv3(block.conv1.weights, channels, channels,
                               (prefix + ".conv1.weights").c_str());
    out.conv1_b = builder.AppendF32(block.conv1.biases, channels);
    out.conv2_w = append_conv3(block.conv2.weights, channels, channels,
                               (prefix + ".conv2.weights").c_str());
    out.conv2_b = builder.AppendF32(block.conv2.biases, channels);
    out.has_se = block.has_se;
    if (block.has_se) {
      const uint64_t se_hidden = block.se.b1.size();
      blob.se_hidden = static_cast<uint32_t>(se_hidden);
      out.se_w1 = append_gemm(block.se.w1, se_hidden, channels, wino);
      out.se_b1 = builder.AppendF32(block.se.b1, se_hidden);
      out.se_w2 = append_gemm(block.se.w2, 2 * channels, se_hidden, wino);
      out.se_b2 = builder.AppendF32(block.se.b2, 2 * channels);
      if (wino) {
        std::vector<float> b1b2;
        b1b2.reserve(static_cast<size_t>(se_hidden + 2 * channels));
        b1b2.insert(b1b2.end(), block.se.b1.begin(), block.se.b1.end());
        b1b2.insert(b1b2.end(), block.se.b2.begin(), block.se.b2.end());
        out.se_b1b2 = builder.AppendF32(b1b2, se_hidden + 2 * channels);
      }
    }
  }

  const uint64_t policy_embedding = policy_head.ip_pol_b.size();
  const uint64_t policy_d_model = policy_head.ip2_pol_b.size();
  blob.policy_embedding_channels = static_cast<uint32_t>(policy_embedding);
  blob.policy_d_model = static_cast<uint32_t>(policy_d_model);
  tensors.policy_embed_w =
      append_gemm(policy_head.ip_pol_w, policy_embedding, channels, trans);
  tensors.policy_embed_b =
      builder.AppendF32(policy_head.ip_pol_b, policy_embedding);
  tensors.policy_q_w = append_gemm(policy_head.ip2_pol_w, policy_d_model,
                                   policy_embedding, trans);
  tensors.policy_q_b = builder.AppendF32(policy_head.ip2_pol_b, policy_d_model);
  tensors.policy_k_w = append_gemm(policy_head.ip3_pol_w, policy_d_model,
                                   policy_embedding, trans);
  tensors.policy_k_b = builder.AppendF32(policy_head.ip3_pol_b, policy_d_model);
  if (trans) {
    std::vector<float> qk_w;
    qk_w.reserve(policy_head.ip2_pol_w.size() + policy_head.ip3_pol_w.size());
    qk_w.insert(qk_w.end(), policy_head.ip2_pol_w.begin(),
                policy_head.ip2_pol_w.end());
    qk_w.insert(qk_w.end(), policy_head.ip3_pol_w.begin(),
                policy_head.ip3_pol_w.end());
    tensors.policy_qk_w =
        append_gemm(qk_w, 2 * policy_d_model, policy_embedding, true);
    std::vector<float> qk_b;
    qk_b.reserve(static_cast<size_t>(2 * policy_d_model));
    qk_b.insert(qk_b.end(), policy_head.ip2_pol_b.begin(),
                policy_head.ip2_pol_b.end());
    qk_b.insert(qk_b.end(), policy_head.ip3_pol_b.begin(),
                policy_head.ip3_pol_b.end());
    tensors.policy_qk_b = builder.AppendF32(qk_b, 2 * policy_d_model);
  }
  tensors.policy_ppo_w = append_pairs(policy_head.ip4_pol_w);
  tensors.policy_idx = builder.AppendI32(BuildAttnPolicyIndex());

  if (!policy_head.pol_encoder.empty()) {
    const uint64_t heads =
        static_cast<uint64_t>(policy_head.pol_encoder_head_count);
    const uint64_t pe_d_model = policy_head.pol_encoder[0].mha.q_b.size();
    const uint64_t pe_dff = policy_head.pol_encoder[0].ffn.dense1_b.size();
    blob.policy_encoder_heads = static_cast<uint32_t>(heads);
    blob.policy_encoder_depth = static_cast<uint32_t>(pe_d_model / heads);
    blob.policy_encoder_d_model = static_cast<uint32_t>(pe_d_model);
    blob.policy_encoder_dff = static_cast<uint32_t>(pe_dff);
    tensors.policy_encoder.resize(policy_head.pol_encoder.size());
    for (size_t e = 0; e < policy_head.pol_encoder.size(); ++e) {
      const auto& layer = policy_head.pol_encoder[e];
      PolicyEncoderWeightTensors& out = tensors.policy_encoder[e];
      std::vector<float> qkv_w;
      qkv_w.reserve(3 * layer.mha.q_w.size());
      qkv_w.insert(qkv_w.end(), layer.mha.q_w.begin(), layer.mha.q_w.end());
      qkv_w.insert(qkv_w.end(), layer.mha.k_w.begin(), layer.mha.k_w.end());
      qkv_w.insert(qkv_w.end(), layer.mha.v_w.begin(), layer.mha.v_w.end());
      out.qkv_w = append_gemm(qkv_w, 3 * pe_d_model, policy_embedding, trans);
      std::vector<float> qkv_b;
      qkv_b.reserve(3 * layer.mha.q_b.size());
      qkv_b.insert(qkv_b.end(), layer.mha.q_b.begin(), layer.mha.q_b.end());
      qkv_b.insert(qkv_b.end(), layer.mha.k_b.begin(), layer.mha.k_b.end());
      qkv_b.insert(qkv_b.end(), layer.mha.v_b.begin(), layer.mha.v_b.end());
      out.qkv_b = builder.AppendF32(qkv_b, 3 * pe_d_model);
      out.dense_w =
          append_gemm(layer.mha.dense_w, policy_embedding, pe_d_model, trans);
      out.dense_b = builder.AppendF32(layer.mha.dense_b, policy_embedding);
      out.ln1_gamma = builder.AppendF32(layer.ln1_gammas, policy_embedding);
      out.ln1_beta = builder.AppendF32(layer.ln1_betas, policy_embedding);
      out.ffn1_w =
          append_gemm(layer.ffn.dense1_w, pe_dff, policy_embedding, trans);
      out.ffn1_b = builder.AppendF32(layer.ffn.dense1_b, pe_dff);
      out.ffn2_w =
          append_gemm(layer.ffn.dense2_w, policy_embedding, pe_dff, trans);
      out.ffn2_b = builder.AppendF32(layer.ffn.dense2_b, policy_embedding);
      out.ln2_gamma = builder.AppendF32(layer.ln2_gammas, policy_embedding);
      out.ln2_beta = builder.AppendF32(layer.ln2_betas, policy_embedding);
    }
  }

  blob.value_channels = static_cast<uint32_t>(value_head.value.biases.size());
  if (value_head.value.weights.size() !=
      static_cast<size_t>(blob.value_channels * channels)) {
    throw Exception(Invalid("value.weights", "unexpected element count"));
  }
  tensors.value_w = append_gemm(value_head.value.weights, blob.value_channels,
                                channels, trans);
  tensors.value_b =
      builder.AppendF32(value_head.value.biases, blob.value_channels);
  const uint64_t hidden_value = value_head.ip1_val_b.size();
  const uint64_t val_outputs = flags.wdl ? 3 : 1;
  blob.hidden_value_channels = static_cast<uint32_t>(hidden_value);
  if (value_head.ip1_val_w.size() !=
      hidden_value * static_cast<uint64_t>(blob.value_channels) * 64) {
    throw Exception(Invalid("ip1_val_w", "unexpected element count"));
  }
  tensors.ip1_val_w = append_gemm(
      ReorderHeadColumns(value_head.ip1_val_w, hidden_value,
                         blob.value_channels, "ip1_val_w"),
      hidden_value, blob.value_channels * 64, trans);
  tensors.ip1_val_b = builder.AppendF32(value_head.ip1_val_b, hidden_value);
  if (value_head.ip2_val_w.size() != val_outputs * hidden_value) {
    throw Exception(Invalid("ip2_val_w", "unexpected element count"));
  }
  tensors.ip2_val_w = append_pairs(value_head.ip2_val_w);
  tensors.ip2_val_b = builder.AppendF32(value_head.ip2_val_b, val_outputs);

  if (flags.moves_left) {
    blob.moves_channels =
        static_cast<uint32_t>(weights.moves_left.biases.size());
    if (weights.moves_left.weights.size() !=
        static_cast<size_t>(blob.moves_channels * channels)) {
      throw Exception(Invalid("moves_left.weights", "unexpected element count"));
    }
    tensors.moves_w = append_gemm(weights.moves_left.weights,
                                  blob.moves_channels, channels, trans);
    tensors.moves_b =
        builder.AppendF32(weights.moves_left.biases, blob.moves_channels);
    const uint64_t hidden_moves = weights.ip1_mov_b.size();
    blob.hidden_moves_channels = static_cast<uint32_t>(hidden_moves);
    if (weights.ip1_mov_w.size() !=
        hidden_moves * static_cast<uint64_t>(blob.moves_channels) * 64) {
      throw Exception(Invalid("ip1_mov_w", "unexpected element count"));
    }
    tensors.ip1_mov_w = append_gemm(
        ReorderHeadColumns(weights.ip1_mov_w, hidden_moves,
                           blob.moves_channels, "ip1_mov_w"),
        hidden_moves, blob.moves_channels * 64, trans);
    tensors.ip1_mov_b = builder.AppendF32(weights.ip1_mov_b, hidden_moves);
    if (weights.ip2_mov_w.size() != hidden_moves) {
      throw Exception(Invalid("ip2_mov_w", "unexpected element count"));
    }
    tensors.ip2_mov_w = append_pairs(weights.ip2_mov_w);
    tensors.ip2_mov_b = builder.AppendF32(weights.ip2_mov_b, 1);
  }

  blob.bytes = builder.TakeBytes();
  blob.extra_chunks = builder.TakeExtraChunks();
  blob.bytes_used = builder.BytesUsed();
  uint64_t total_chunk_bytes = blob.bytes.size();
  if (blob.bytes.size() > max_range) {
    throw Exception("Vulkan weights chunk exceeds the arena max range.");
  }
  for (const auto& chunk : blob.extra_chunks) {
    if (chunk.size() > max_range) {
      throw Exception("Vulkan weights chunk exceeds the arena max range.");
    }
    total_chunk_bytes = CheckedAdd(total_chunk_bytes, chunk.size());
  }
  if (total_chunk_bytes != blob.bytes_used) {
    throw Exception("Vulkan weights chunk byte total mismatch.");
  }
  return blob;
}

template <typename DataType>
AttentionBodyWeightBlob PrepareAttentionBodyWeights(
    const MultiHeadWeights& weights, uint64_t max_range, uint64_t alignment,
    bool transpose_gemm, const AttentionBodyFormatFlags& flags) {
  ValidateFoldedAttentionBodyWeights<DataType>(weights, flags);
  WeightBuilder builder(max_range, alignment);
  AttentionBodyWeightBlob blob;
  AttentionBodyWeightTensors& tensors = blob.tensors;
  const auto& policy_head = weights.policy_heads.at(flags.policy_head);
  const auto& value_head = weights.value_heads.at(flags.value_head);
  const bool trans = transpose_gemm;

  const auto append_storage = [&builder](const std::vector<float>& values,
                                         uint64_t expected, const char* name) {
    CheckExpectedInternal(name, values.size(), expected);
    return AppendStorageVector<DataType>(builder, values);
  };
  const auto append_gemm = [&builder, trans](const std::vector<float>& values,
                                             uint64_t n_dim, uint64_t k_dim,
                                             const char* name) {
    CheckExpectedInternal(name, values.size(), CheckedMul(n_dim, k_dim));
    return AppendGemm<DataType>(builder, values, n_dim, k_dim, trans);
  };
  const auto append_f32 = [&builder](const std::vector<float>& values,
                                     uint64_t expected, const char* name) {
    CheckExpectedInternal(name, values.size(), expected);
    return builder.AppendF32(values, expected);
  };

  const uint64_t embedding = weights.ip_emb_b.size();
  const uint64_t heads = weights.encoder_head_count;
  const auto& first_layer = weights.encoder[0];
  const uint64_t d_model = first_layer.mha.q_b.size();
  const uint64_t depth = d_model / heads;
  const uint64_t dff = first_layer.ffn.dense1_b.size();
  const uint64_t smol_compress =
      first_layer.mha.smolgen.compress.size() / embedding;
  const uint64_t smol_hidden = first_layer.mha.smolgen.dense1_b.size();
  const uint64_t smol_outputs = first_layer.mha.smolgen.dense2_b.size();

  blob.embedding_channels = static_cast<uint32_t>(embedding);
  blob.encoder_heads = static_cast<uint32_t>(heads);
  blob.encoder_depth = static_cast<uint32_t>(depth);
  blob.encoder_d_model = static_cast<uint32_t>(d_model);
  blob.encoder_dff = static_cast<uint32_t>(dff);
  blob.smolgen_compress = static_cast<uint32_t>(smol_compress);
  blob.smolgen_hidden = static_cast<uint32_t>(smol_hidden);
  blob.smolgen_outputs = static_cast<uint32_t>(smol_outputs);

  const auto pack_gates = [&builder](const std::vector<float>& source,
                                     uint64_t channels, const char* name) {
    CheckExpectedInternal(name, source.size(), CheckedMul(64, channels));
    std::vector<float> reordered(64 * channels);
    for (uint64_t hw = 0; hw < 64; ++hw) {
      for (uint64_t c = 0; c < channels; ++c) {
        reordered[static_cast<size_t>(hw * channels + c)] =
            source[static_cast<size_t>(c * 64 + hw)];
      }
    }
    return AppendStorageVector<DataType>(builder, reordered);
  };

  if (flags.pe_dense) {
    const uint64_t preproc_channels = weights.ip_emb_preproc_b.size() / 64;
    blob.preproc_channels = static_cast<uint32_t>(preproc_channels);
    tensors.ip_emb_preproc_w = append_gemm(
        weights.ip_emb_preproc_w, 64 * preproc_channels, 64 * 12,
        "ip_emb_preproc_w");
    tensors.ip_emb_preproc_b = append_f32(
        weights.ip_emb_preproc_b, 64 * preproc_channels, "ip_emb_preproc_b");
    tensors.ip_emb_w = append_gemm(weights.ip_emb_w, embedding,
                                   112 + preproc_channels, "ip_emb_w");
    tensors.ip_emb_b = append_f32(weights.ip_emb_b, embedding, "ip_emb_b");
    tensors.ip_emb_ln_gamma =
        append_f32(weights.ip_emb_ln_gammas, embedding, "ip_emb_ln_gammas");
    tensors.ip_emb_ln_beta =
        append_f32(weights.ip_emb_ln_betas, embedding, "ip_emb_ln_betas");
    blob.has_input_gating =
        !weights.ip_mult_gate.empty() && !weights.ip_add_gate.empty();
    if (blob.has_input_gating) {
      tensors.gate_mult =
          pack_gates(weights.ip_mult_gate, embedding, "ip_mult_gate");
      tensors.gate_add =
          pack_gates(weights.ip_add_gate, embedding, "ip_add_gate");
    }
    const uint64_t emb_dff = weights.ip_emb_ffn.dense1_b.size();
    blob.emb_ffn_dff = static_cast<uint32_t>(emb_dff);
    tensors.ip_emb_ffn1_w = append_gemm(weights.ip_emb_ffn.dense1_w, emb_dff,
                                        embedding, "ip_emb_ffn.dense1_w");
    tensors.ip_emb_ffn1_b = append_f32(weights.ip_emb_ffn.dense1_b, emb_dff,
                                       "ip_emb_ffn.dense1_b");
    tensors.ip_emb_ffn2_w = append_gemm(weights.ip_emb_ffn.dense2_w, embedding,
                                        emb_dff, "ip_emb_ffn.dense2_w");
    tensors.ip_emb_ffn2_b = append_f32(weights.ip_emb_ffn.dense2_b, embedding,
                                       "ip_emb_ffn.dense2_b");
    tensors.ip_emb_ffn_ln_gamma = append_f32(
        weights.ip_emb_ffn_ln_gammas, embedding, "ip_emb_ffn_ln_gammas");
    tensors.ip_emb_ffn_ln_beta = append_f32(
        weights.ip_emb_ffn_ln_betas, embedding, "ip_emb_ffn_ln_betas");
  } else {
    blob.preproc_channels = 64;
    blob.has_input_gating = true;
    tensors.ip_emb_w =
        append_gemm(weights.ip_emb_w, embedding, 112 + 64, "ip_emb_w");
    tensors.ip_emb_b = append_f32(weights.ip_emb_b, embedding, "ip_emb_b");
    tensors.gate_mult =
        pack_gates(weights.ip_mult_gate, embedding, "ip_mult_gate");
    tensors.gate_add = pack_gates(weights.ip_add_gate, embedding, "ip_add_gate");
    std::vector<float> pos_encoding(64 * 64);
    for (int hw = 0; hw < 64; ++hw) {
      for (int c = 0; c < 64; ++c) {
        pos_encoding[static_cast<size_t>(hw * 64 + c)] = kPosEncoding[hw][c];
      }
    }
    tensors.pos_encoding = append_f32(pos_encoding, 64 * 64, "pos_encoding");
  }

  tensors.encoder.resize(weights.encoder.size());
  for (size_t b = 0; b < weights.encoder.size(); ++b) {
    const auto& layer = weights.encoder[b];
    EncoderWeightTensors& out = tensors.encoder[b];
    const std::string prefix = "encoder[" + std::to_string(b) + "]";
    std::vector<float> qkv_w;
    qkv_w.reserve(3 * d_model * embedding);
    qkv_w.insert(qkv_w.end(), layer.mha.q_w.begin(), layer.mha.q_w.end());
    qkv_w.insert(qkv_w.end(), layer.mha.k_w.begin(), layer.mha.k_w.end());
    qkv_w.insert(qkv_w.end(), layer.mha.v_w.begin(), layer.mha.v_w.end());
    out.qkv_w =
        append_gemm(qkv_w, 3 * d_model, embedding, (prefix + ".qkv_w").c_str());
    std::vector<float> qkv_b;
    qkv_b.reserve(3 * d_model);
    qkv_b.insert(qkv_b.end(), layer.mha.q_b.begin(), layer.mha.q_b.end());
    qkv_b.insert(qkv_b.end(), layer.mha.k_b.begin(), layer.mha.k_b.end());
    qkv_b.insert(qkv_b.end(), layer.mha.v_b.begin(), layer.mha.v_b.end());
    out.qkv_b = append_f32(qkv_b, 3 * d_model, (prefix + ".qkv_b").c_str());
    out.dense_w = append_gemm(layer.mha.dense_w, embedding, d_model,
                              (prefix + ".dense_w").c_str());
    out.dense_b =
        append_f32(layer.mha.dense_b, embedding, (prefix + ".dense_b").c_str());
    out.ln1_gamma = append_f32(layer.ln1_gammas, embedding,
                               (prefix + ".ln1_gammas").c_str());
    out.ln1_beta =
        append_f32(layer.ln1_betas, embedding, (prefix + ".ln1_betas").c_str());
    out.ffn1_w = append_gemm(layer.ffn.dense1_w, dff, embedding,
                             (prefix + ".ffn.dense1_w").c_str());
    out.ffn1_b =
        append_f32(layer.ffn.dense1_b, dff, (prefix + ".ffn.dense1_b").c_str());
    out.ffn2_w = append_gemm(layer.ffn.dense2_w, embedding, dff,
                             (prefix + ".ffn.dense2_w").c_str());
    out.ffn2_b = append_f32(layer.ffn.dense2_b, embedding,
                            (prefix + ".ffn.dense2_b").c_str());
    out.ln2_gamma = append_f32(layer.ln2_gammas, embedding,
                               (prefix + ".ln2_gammas").c_str());
    out.ln2_beta =
        append_f32(layer.ln2_betas, embedding, (prefix + ".ln2_betas").c_str());
    const auto& smol = layer.mha.smolgen;
    out.smolgen.compress_w =
        append_gemm(smol.compress, smol_compress, embedding,
                    (prefix + ".smolgen.compress").c_str());
    out.smolgen.dense1_w =
        append_gemm(smol.dense1_w, smol_hidden, 64 * smol_compress,
                    (prefix + ".smolgen.dense1_w").c_str());
    out.smolgen.dense1_b = append_f32(smol.dense1_b, smol_hidden,
                                      (prefix + ".smolgen.dense1_b").c_str());
    out.smolgen.ln1_gamma = append_f32(
        smol.ln1_gammas, smol_hidden, (prefix + ".smolgen.ln1_gammas").c_str());
    out.smolgen.ln1_beta = append_f32(smol.ln1_betas, smol_hidden,
                                      (prefix + ".smolgen.ln1_betas").c_str());
    out.smolgen.dense2_w = append_gemm(smol.dense2_w, smol_outputs, smol_hidden,
                                       (prefix + ".smolgen.dense2_w").c_str());
    out.smolgen.dense2_b = append_f32(smol.dense2_b, smol_outputs,
                                      (prefix + ".smolgen.dense2_b").c_str());
    out.smolgen.ln2_gamma =
        append_f32(smol.ln2_gammas, smol_outputs,
                   (prefix + ".smolgen.ln2_gammas").c_str());
    out.smolgen.ln2_beta = append_f32(smol.ln2_betas, smol_outputs,
                                      (prefix + ".smolgen.ln2_betas").c_str());
  }
  tensors.smolgen_global_w = append_gemm(weights.smolgen_w, 64 * 64,
                                         smol_outputs / heads, "smolgen_w");

  const uint64_t policy_embedding = policy_head.ip_pol_b.size();
  const uint64_t policy_d_model = policy_head.ip2_pol_b.size();
  blob.policy_embedding_channels = static_cast<uint32_t>(policy_embedding);
  blob.policy_d_model = static_cast<uint32_t>(policy_d_model);
  tensors.policy_embed_w = append_gemm(policy_head.ip_pol_w, policy_embedding,
                                       embedding, "ip_pol_w");
  tensors.policy_embed_b =
      append_f32(policy_head.ip_pol_b, policy_embedding, "ip_pol_b");
  tensors.policy_q_w = append_gemm(policy_head.ip2_pol_w, policy_d_model,
                                   policy_embedding, "ip2_pol_w");
  tensors.policy_q_b =
      append_f32(policy_head.ip2_pol_b, policy_d_model, "ip2_pol_b");
  tensors.policy_k_w = append_gemm(policy_head.ip3_pol_w, policy_d_model,
                                   policy_embedding, "ip3_pol_w");
  tensors.policy_k_b =
      append_f32(policy_head.ip3_pol_b, policy_d_model, "ip3_pol_b");
  if (trans) {
    std::vector<float> qk_w;
    qk_w.reserve(policy_head.ip2_pol_w.size() + policy_head.ip3_pol_w.size());
    qk_w.insert(qk_w.end(), policy_head.ip2_pol_w.begin(),
                policy_head.ip2_pol_w.end());
    qk_w.insert(qk_w.end(), policy_head.ip3_pol_w.begin(),
                policy_head.ip3_pol_w.end());
    tensors.policy_qk_w =
        append_gemm(qk_w, 2 * policy_d_model, policy_embedding, "ip_pol_qk_w");
    std::vector<float> qk_b;
    qk_b.reserve(static_cast<size_t>(2 * policy_d_model));
    qk_b.insert(qk_b.end(), policy_head.ip2_pol_b.begin(),
                policy_head.ip2_pol_b.end());
    qk_b.insert(qk_b.end(), policy_head.ip3_pol_b.begin(),
                policy_head.ip3_pol_b.end());
    tensors.policy_qk_b = append_f32(qk_b, 2 * policy_d_model, "ip_pol_qk_b");
  }
  tensors.policy_ppo_w =
      append_storage(policy_head.ip4_pol_w, 4 * policy_d_model, "ip4_pol_w");
  tensors.policy_idx = builder.AppendI32(BuildAttnPolicyIndex());

  const uint64_t value_channels = value_head.ip_val_b.size();
  const uint64_t hidden_value = value_head.ip1_val_b.size();
  const uint64_t val_outputs = flags.wdl ? 3 : 1;
  blob.value_channels = static_cast<uint32_t>(value_channels);
  blob.hidden_value_channels = static_cast<uint32_t>(hidden_value);
  tensors.value_w =
      append_gemm(value_head.ip_val_w, value_channels, embedding, "ip_val_w");
  tensors.value_b = append_f32(value_head.ip_val_b, value_channels, "ip_val_b");
  tensors.ip1_val_w = append_gemm(value_head.ip1_val_w, hidden_value,
                                  value_channels * 64, "ip1_val_w");
  tensors.ip1_val_b =
      append_f32(value_head.ip1_val_b, hidden_value, "ip1_val_b");
  tensors.ip2_val_w = append_storage(value_head.ip2_val_w,
                                     val_outputs * hidden_value, "ip2_val_w");
  tensors.ip2_val_b =
      append_f32(value_head.ip2_val_b, val_outputs, "ip2_val_b");

  if (flags.moves_left) {
    const uint64_t moves_channels = weights.ip_mov_b.size();
    const uint64_t hidden_moves = weights.ip1_mov_b.size();
    blob.moves_channels = static_cast<uint32_t>(moves_channels);
    blob.hidden_moves_channels = static_cast<uint32_t>(hidden_moves);
    tensors.moves_w =
        append_gemm(weights.ip_mov_w, moves_channels, embedding, "ip_mov_w");
    tensors.moves_b = append_f32(weights.ip_mov_b, moves_channels, "ip_mov_b");
    tensors.ip1_mov_w = append_gemm(weights.ip1_mov_w, hidden_moves,
                                    moves_channels * 64, "ip1_mov_w");
    tensors.ip1_mov_b =
        append_f32(weights.ip1_mov_b, hidden_moves, "ip1_mov_b");
    tensors.ip2_mov_w =
        append_storage(weights.ip2_mov_w, hidden_moves, "ip2_mov_w");
    tensors.ip2_mov_b = append_f32(weights.ip2_mov_b, 1, "ip2_mov_b");
  }

  blob.bytes = builder.TakeBytes();
  blob.extra_chunks = builder.TakeExtraChunks();
  blob.bytes_used = builder.BytesUsed();
  uint64_t total_chunk_bytes = blob.bytes.size();
  if (blob.bytes.size() > max_range) {
    throw Exception("Vulkan weights chunk exceeds the arena max range.");
  }
  for (const auto& chunk : blob.extra_chunks) {
    if (chunk.size() > max_range) {
      throw Exception("Vulkan weights chunk exceeds the arena max range.");
    }
    total_chunk_bytes = CheckedAdd(total_chunk_bytes, chunk.size());
  }
  if (total_chunk_bytes != blob.bytes_used) {
    throw Exception("Vulkan weights chunk byte total mismatch.");
  }
  return blob;
}

template void ValidateFoldedConvWeights<fp16>(const MultiHeadWeights&,
                                              const WeightFormatFlags&);
template void ValidateFoldedConvWeights<float>(const MultiHeadWeights&,
                                               const WeightFormatFlags&);
template void ValidateFoldedConvAttentionWeights<fp16>(
    const MultiHeadWeights&, const WeightFormatFlags&);
template void ValidateFoldedConvAttentionWeights<float>(
    const MultiHeadWeights&, const WeightFormatFlags&);
template void ValidateFoldedAttentionBodyWeights<fp16>(
    const MultiHeadWeights&, const AttentionBodyFormatFlags&);
template void ValidateFoldedAttentionBodyWeights<float>(
    const MultiHeadWeights&, const AttentionBodyFormatFlags&);

template ConvWeightBlob PrepareConvWeights<fp16>(const MultiHeadWeights&,
                                                 uint64_t, uint64_t, bool, bool,
                                                 const WeightFormatFlags&);
template ConvWeightBlob PrepareConvWeights<float>(const MultiHeadWeights&,
                                                  uint64_t, uint64_t, bool,
                                                  bool,
                                                  const WeightFormatFlags&);
template ConvAttentionWeightBlob PrepareConvAttentionWeights<fp16>(
    const MultiHeadWeights&, uint64_t, uint64_t, bool, bool,
    const WeightFormatFlags&);
template ConvAttentionWeightBlob PrepareConvAttentionWeights<float>(
    const MultiHeadWeights&, uint64_t, uint64_t, bool, bool,
    const WeightFormatFlags&);
template AttentionBodyWeightBlob PrepareAttentionBodyWeights<fp16>(
    const MultiHeadWeights&, uint64_t, uint64_t, bool,
    const AttentionBodyFormatFlags&);
template AttentionBodyWeightBlob PrepareAttentionBodyWeights<float>(
    const MultiHeadWeights&, uint64_t, uint64_t, bool,
    const AttentionBodyFormatFlags&);

}  // namespace vulkan_backend
}  // namespace lczero
