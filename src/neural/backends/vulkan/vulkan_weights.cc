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
  if (layer.has_min_val() && layer.has_max_val() &&
      layer.min_val() > layer.max_val()) {
    throw Exception(Invalid(name, "min_val is greater than max_val"));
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

void ValidateSeUnit(const pblczero::Weights::SEunit& se,
                    const std::string& name, uint64_t channels) {
  const LayerMeta w1 = CheckLayer(se.w1(), name + ".w1", true);
  const LayerMeta b1 = CheckLayer(se.b1(), name + ".b1", true);
  const LayerMeta w2 = CheckLayer(se.w2(), name + ".w2", true);
  const LayerMeta b2 = CheckLayer(se.b2(), name + ".b2", true);
  if (b1.elements != 32) {
    throw Exception(
        Invalid(name + ".b1", "SE hidden size " + std::to_string(b1.elements) +
                                  " is not supported (requires 32)"));
  }
  const uint64_t hidden = b1.elements;
  CheckExpectedInternal(name + ".w1", w1.elements,
                        CheckedMul(hidden, channels));
  CheckExpectedInternal(name + ".w2", w2.elements,
                        CheckedMul(CheckedMul(2, channels), hidden));
  CheckExpectedInternal(name + ".b2", b2.elements, CheckedMul(2, channels));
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
    throw Exception(Invalid(name, "unexpected tensor for PE_MAP T1"));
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
                             uint64_t in_channels, uint64_t taps) {
  if (block.biases.size() != out_channels) {
    throw Exception(Invalid(name + ".biases", "folded bias count mismatch"));
  }
  if (block.weights.size() != out_channels * in_channels * taps) {
    throw Exception(Invalid(name + ".weights", "folded weight count mismatch"));
  }
  CheckFoldedFloats(name + ".weights", block.weights, true);
  CheckFoldedFloats(name + ".biases", block.biases, false);
}

}  // namespace

void ValidateT74Weights(const pblczero::Weights& weights) {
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

  // Validate raw encodings of fields that T74 does not use so INT8/unknown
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
  ValidateUnusedLayer(weights.ip_pol_w(), "ip_pol_w");
  ValidateUnusedLayer(weights.ip_pol_b(), "ip_pol_b");
  ValidateUnusedLayer(weights.ip2_pol_w(), "ip2_pol_w");
  ValidateUnusedLayer(weights.ip2_pol_b(), "ip2_pol_b");
  ValidateUnusedLayer(weights.ip3_pol_w(), "ip3_pol_w");
  ValidateUnusedLayer(weights.ip3_pol_b(), "ip3_pol_b");
  ValidateUnusedLayer(weights.ip4_pol_w(), "ip4_pol_w");
  ValidateUnusedLayer(weights.ip_val_w(), "ip_val_w");
  ValidateUnusedLayer(weights.ip_val_b(), "ip_val_b");
  ValidateUnusedLayer(weights.ip_mov_w(), "ip_mov_w");
  ValidateUnusedLayer(weights.ip_mov_b(), "ip_mov_b");

  const uint64_t input_channels = 112;
  const uint64_t channels =
      ValidateConvBlock(weights.input(), "input", input_channels, false);
  if (channels == 0 || channels % 8 != 0 || channels > 192) {
    throw Exception(Invalid(
        "input", "unsupported channel count " + std::to_string(channels)));
  }
  if (channels != 128) {
    throw Exception(Invalid("input",
                            "only C=128 residual networks are "
                            "supported by the vulkan backend yet"));
  }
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
    ValidateSeUnit(block.se(), prefix + ".se", channels);
  }

  // Policy head (convolution).
  const uint64_t policy1_channels =
      ValidateConvBlock(weights.policy1(), "policy1", channels, false);
  if (policy1_channels != channels) {
    throw Exception(Invalid("policy1",
                            "policy conv1 output channels must "
                            "equal the residual width"));
  }
  const uint64_t policy_channels =
      ValidateConvBlock(weights.policy(), "policy", channels, false);
  if (policy_channels != 80) {
    throw Exception(Invalid("policy",
                            "only 80 conv-policy channels "
                            "(USED=5120) are supported by the "
                            "vulkan backend yet"));
  }

  // Value head.
  const uint64_t value_channels =
      ValidateConvBlock(weights.value(), "value", channels, true);
  if (value_channels != 32) {
    throw Exception(Invalid("value", "T74 requires 32 value channels"));
  }
  const LayerMeta ip1_val_b =
      CheckLayer(weights.ip1_val_b(), "ip1_val_b", true);
  const LayerMeta ip1_val_w =
      CheckLayer(weights.ip1_val_w(), "ip1_val_w", true);
  const LayerMeta ip2_val_b =
      CheckLayer(weights.ip2_val_b(), "ip2_val_b", true);
  const LayerMeta ip2_val_w =
      CheckLayer(weights.ip2_val_w(), "ip2_val_w", true);
  if (ip1_val_b.elements != 128) {
    throw Exception(Invalid("ip1_val_b", "T74 requires hidden size 128"));
  }
  const uint64_t hidden = ip1_val_b.elements;
  CheckExpectedInternal("ip1_val_w", ip1_val_w.elements,
                        CheckedMul(hidden, CheckedMul(value_channels, 64)));
  CheckExpectedInternal("ip2_val_b", ip2_val_b.elements, 3);
  CheckExpectedInternal("ip2_val_w", ip2_val_w.elements, CheckedMul(3, hidden));

  // Moves-left head.
  const uint64_t moves_channels =
      ValidateConvBlock(weights.moves_left(), "moves_left", channels, true);
  if (moves_channels != 8) {
    throw Exception(
        Invalid("moves_left", "T74 requires 8 moves-left channels"));
  }
  const LayerMeta ip1_mov_b =
      CheckLayer(weights.ip1_mov_b(), "ip1_mov_b", true);
  const LayerMeta ip1_mov_w =
      CheckLayer(weights.ip1_mov_w(), "ip1_mov_w", true);
  const LayerMeta ip2_mov_b =
      CheckLayer(weights.ip2_mov_b(), "ip2_mov_b", true);
  const LayerMeta ip2_mov_w =
      CheckLayer(weights.ip2_mov_w(), "ip2_mov_w", true);
  CheckExpectedInternal("ip1_mov_b", ip1_mov_b.elements, hidden);
  CheckExpectedInternal(
      "ip1_mov_w", ip1_mov_w.elements,
      CheckedMul(ip1_mov_b.elements, CheckedMul(moves_channels, 64)));
  CheckExpectedInternal("ip2_mov_b", ip2_mov_b.elements, 1);
  CheckExpectedInternal("ip2_mov_w", ip2_mov_w.elements, hidden);
}

void ValidateT79Weights(const pblczero::Weights& weights) {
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
  ValidateUnusedConvBlock(weights.policy1(), "policy1");
  ValidateUnusedConvBlock(weights.policy(), "policy");
  if (weights.has_policy1() || weights.has_policy()) {
    throw Exception(
        "Legacy policy convolution is not supported by the vulkan backend "
        "for T79.");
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
  if (channels != 192) {
    throw Exception(Invalid("input", "T79 requires C=192 residual networks"));
  }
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
      throw Exception(Invalid(prefix, "residual conv channels must equal 192"));
    }
    ValidateSeUnit(block.se(), prefix + ".se", channels);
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
  if (ip_pol_b.elements != 192 || ip2_pol_b.elements != 192 ||
      ip3_pol_b.elements != 192) {
    throw Exception(Invalid("policy", "T79 requires DM/embedding size 192"));
  }
  CheckExpectedInternal("ip_pol_w", ip_pol_w.elements, 192 * 192);
  CheckExpectedInternal("ip2_pol_w", ip2_pol_w.elements, 192 * 192);
  CheckExpectedInternal("ip3_pol_w", ip3_pol_w.elements, 192 * 192);
  CheckExpectedInternal("ip4_pol_w", ip4_pol_w.elements, 4 * 192);

  const uint64_t value_channels =
      ValidateConvBlock(weights.value(), "value", channels, true);
  if (value_channels != 32) {
    throw Exception(Invalid("value", "T79 requires 32 value channels"));
  }
  const LayerMeta ip1_val_b =
      CheckLayer(weights.ip1_val_b(), "ip1_val_b", true);
  const LayerMeta ip1_val_w =
      CheckLayer(weights.ip1_val_w(), "ip1_val_w", true);
  const LayerMeta ip2_val_b =
      CheckLayer(weights.ip2_val_b(), "ip2_val_b", true);
  const LayerMeta ip2_val_w =
      CheckLayer(weights.ip2_val_w(), "ip2_val_w", true);
  if (ip1_val_b.elements != 128) {
    throw Exception(Invalid("ip1_val_b", "T79 requires hidden size 128"));
  }
  CheckExpectedInternal("ip1_val_w", ip1_val_w.elements, 128 * 32 * 64);
  CheckExpectedInternal("ip2_val_b", ip2_val_b.elements, 3);
  CheckExpectedInternal("ip2_val_w", ip2_val_w.elements, 3 * 128);

  const uint64_t moves_channels =
      ValidateConvBlock(weights.moves_left(), "moves_left", channels, true);
  if (moves_channels != 8) {
    throw Exception(
        Invalid("moves_left", "T79 requires 8 moves-left channels"));
  }
  const LayerMeta ip1_mov_b =
      CheckLayer(weights.ip1_mov_b(), "ip1_mov_b", true);
  const LayerMeta ip1_mov_w =
      CheckLayer(weights.ip1_mov_w(), "ip1_mov_w", true);
  const LayerMeta ip2_mov_b =
      CheckLayer(weights.ip2_mov_b(), "ip2_mov_b", true);
  const LayerMeta ip2_mov_w =
      CheckLayer(weights.ip2_mov_w(), "ip2_mov_w", true);
  CheckExpectedInternal("ip1_mov_b", ip1_mov_b.elements, 128);
  CheckExpectedInternal("ip1_mov_w", ip1_mov_w.elements, 128 * 8 * 64);
  CheckExpectedInternal("ip2_mov_b", ip2_mov_b.elements, 1);
  CheckExpectedInternal("ip2_mov_w", ip2_mov_w.elements, 128);
}

void ValidateFoldedT79Weights(const MultiHeadWeights& weights) {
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
  if (!policy_head.pol_encoder.empty()) {
    throw Exception(Invalid("policy", "policy encoders are not supported"));
  }
  const uint64_t channels = 192;
  if (weights.input.biases.size() != channels ||
      weights.input.weights.size() != channels * 112 * 9) {
    throw Exception(Invalid("input", "unexpected folded element count"));
  }
  CheckFoldedFloats("input.weights", weights.input.weights, true);
  CheckFoldedFloats("input.biases", weights.input.biases, false);
  for (size_t b = 0; b < weights.residual.size(); ++b) {
    const auto& block = weights.residual[b];
    const std::string prefix = "residual[" + std::to_string(b) + "]";
    ValidateFoldedConvBlock(block.conv1, prefix + ".conv1", channels, channels,
                            9);
    ValidateFoldedConvBlock(block.conv2, prefix + ".conv2", channels, channels,
                            9);
    if (block.se.b1.size() != 32 || block.se.w1.size() != 32 * channels ||
        block.se.w2.size() != 2 * channels * 32 ||
        block.se.b2.size() != 2 * channels) {
      throw Exception(
          Invalid(prefix + ".se", "unexpected folded element count"));
    }
    CheckFoldedFloats(prefix + ".se.w1", block.se.w1, true);
    CheckFoldedFloats(prefix + ".se.b1", block.se.b1, false);
    CheckFoldedFloats(prefix + ".se.w2", block.se.w2, true);
    CheckFoldedFloats(prefix + ".se.b2", block.se.b2, false);
  }
  const uint64_t dm = 192;
  if (policy_head.ip_pol_w.size() != dm * dm ||
      policy_head.ip_pol_b.size() != dm ||
      policy_head.ip2_pol_w.size() != dm * dm ||
      policy_head.ip2_pol_b.size() != dm ||
      policy_head.ip3_pol_w.size() != dm * dm ||
      policy_head.ip3_pol_b.size() != dm ||
      policy_head.ip4_pol_w.size() != 4 * dm) {
    throw Exception(
        Invalid("policy", "unexpected folded attention-policy dims"));
  }
  CheckFoldedFloats("ip_pol_w", policy_head.ip_pol_w, true);
  CheckFoldedFloats("ip_pol_b", policy_head.ip_pol_b, false);
  CheckFoldedFloats("ip2_pol_w", policy_head.ip2_pol_w, true);
  CheckFoldedFloats("ip2_pol_b", policy_head.ip2_pol_b, false);
  CheckFoldedFloats("ip3_pol_w", policy_head.ip3_pol_w, true);
  CheckFoldedFloats("ip3_pol_b", policy_head.ip3_pol_b, false);
  CheckFoldedFloats("ip4_pol_w", policy_head.ip4_pol_w, true);
  ValidateFoldedConvBlock(value_head.value, "value", 32, channels, 1);
  if (value_head.ip1_val_w.size() != 128 * 32 * 64 ||
      value_head.ip1_val_b.size() != 128 ||
      value_head.ip2_val_w.size() != 3 * 128 ||
      value_head.ip2_val_b.size() != 3) {
    throw Exception(Invalid("value", "unexpected folded head dimensions"));
  }
  CheckFoldedFloats("ip1_val_w", value_head.ip1_val_w, true);
  CheckFoldedFloats("ip1_val_b", value_head.ip1_val_b, false);
  CheckFoldedFloats("ip2_val_w", value_head.ip2_val_w, true);
  CheckFoldedFloats("ip2_val_b", value_head.ip2_val_b, false);
  ValidateFoldedConvBlock(weights.moves_left, "moves_left", 8, channels, 1);
  if (weights.ip1_mov_w.size() != 128 * 8 * 64 ||
      weights.ip1_mov_b.size() != 128 || weights.ip2_mov_w.size() != 128 ||
      weights.ip2_mov_b.size() != 1) {
    throw Exception(Invalid("moves_left", "unexpected folded head dimensions"));
  }
  CheckFoldedFloats("ip1_mov_w", weights.ip1_mov_w, true);
  CheckFoldedFloats("ip1_mov_b", weights.ip1_mov_b, false);
  CheckFoldedFloats("ip2_mov_w", weights.ip2_mov_w, true);
  CheckFoldedFloats("ip2_mov_b", weights.ip2_mov_b, false);
}

namespace {

constexpr uint64_t kT1Embedding = 256;
constexpr uint64_t kT1Heads = 8;
constexpr uint64_t kT1Dff = 1024;
constexpr uint64_t kT1SmolCompress = 32;
constexpr uint64_t kT1SmolHidden = 256;
constexpr uint64_t kT1SmolOutputs = 2048;

}  // namespace

void ValidateT1Weights(const pblczero::Weights& weights) {
  if (weights.encoder().empty()) {
    throw Exception(Invalid("encoder", "missing attention encoder stack"));
  }
  if (weights.residual().size() != 0) {
    throw Exception(
        Invalid("residual", "T1 attention body has no residual tower"));
  }
  if (weights.has_input()) {
    throw Exception(Invalid("input", "unexpected input conv block for T1"));
  }
  if (weights.has_policy1() || weights.has_policy()) {
    throw Exception(
        Invalid("policy", "Legacy policy convolution is not supported for T1"));
  }
  if (weights.has_value()) {
    throw Exception(Invalid("value", "unexpected value conv block for T1"));
  }
  if (weights.has_moves_left()) {
    throw Exception(
        Invalid("moves_left", "unexpected moves-left conv block for T1"));
  }
  if (weights.has_policy_heads()) {
    throw Exception(
        "Multi-head policy_heads is not supported by the vulkan backend yet.");
  }
  if (weights.has_value_heads()) {
    throw Exception(
        "Multi-head value_heads is not supported by the vulkan backend yet.");
  }
  if (!weights.pol_encoder().empty()) {
    throw Exception(
        "Policy encoder stack is not supported by the vulkan backend yet.");
  }
  if (weights.has_smolgen_b()) {
    throw Exception(Invalid("smolgen_b", "unexpected smolgen_b for T1"));
  }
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

  const auto require = [](const pblczero::Weights::Layer& layer,
                          const std::string& name, uint64_t expected) {
    const LayerMeta meta = CheckLayer(layer, name, true);
    CheckExpectedInternal(name, meta.elements, expected);
    return meta;
  };

  require(weights.ip_emb_w(), "ip_emb_w", kT1Embedding * (112 + 64));
  require(weights.ip_emb_b(), "ip_emb_b", kT1Embedding);
  require(weights.ip_mult_gate(), "ip_mult_gate", 64 * kT1Embedding);
  require(weights.ip_add_gate(), "ip_add_gate", 64 * kT1Embedding);
  if (!weights.has_smolgen_w()) {
    throw Exception(Invalid("smolgen_w", "missing tensor"));
  }
  require(weights.smolgen_w(), "smolgen_w", 64 * 64 * kT1Embedding);

  if (weights.headcount() != kT1Heads) {
    throw Exception(Invalid("headcount", "T1 requires 8 attention heads"));
  }
  for (size_t b = 0; b < weights.encoder().size(); ++b) {
    const auto& enc = weights.encoder(b);
    const std::string prefix = "encoder[" + std::to_string(b) + "]";
    const auto& mha = enc.mha();
    require(mha.q_w(), prefix + ".mha.q_w", kT1Embedding * kT1Embedding);
    require(mha.q_b(), prefix + ".mha.q_b", kT1Embedding);
    require(mha.k_w(), prefix + ".mha.k_w", kT1Embedding * kT1Embedding);
    require(mha.k_b(), prefix + ".mha.k_b", kT1Embedding);
    require(mha.v_w(), prefix + ".mha.v_w", kT1Embedding * kT1Embedding);
    require(mha.v_b(), prefix + ".mha.v_b", kT1Embedding);
    require(mha.dense_w(), prefix + ".mha.dense_w",
            kT1Embedding * kT1Embedding);
    require(mha.dense_b(), prefix + ".mha.dense_b", kT1Embedding);
    ValidateUnusedEmptyLayer(mha.rpe_q(), prefix + ".mha.rpe_q");
    ValidateUnusedEmptyLayer(mha.rpe_k(), prefix + ".mha.rpe_k");
    ValidateUnusedEmptyLayer(mha.rpe_v(), prefix + ".mha.rpe_v");
    if (!mha.has_smolgen()) {
      throw Exception(Invalid(prefix + ".mha.smolgen", "missing tensor"));
    }
    const auto& smol = mha.smolgen();
    require(smol.compress(), prefix + ".mha.smolgen.compress",
            kT1SmolCompress * kT1Embedding);
    require(smol.dense1_w(), prefix + ".mha.smolgen.dense1_w",
            kT1SmolHidden * 64 * kT1SmolCompress);
    require(smol.dense1_b(), prefix + ".mha.smolgen.dense1_b", kT1SmolHidden);
    require(smol.ln1_gammas(), prefix + ".mha.smolgen.ln1_gammas",
            kT1SmolHidden);
    require(smol.ln1_betas(), prefix + ".mha.smolgen.ln1_betas", kT1SmolHidden);
    require(smol.dense2_w(), prefix + ".mha.smolgen.dense2_w",
            kT1SmolOutputs * kT1SmolHidden);
    require(smol.dense2_b(), prefix + ".mha.smolgen.dense2_b", kT1SmolOutputs);
    require(smol.ln2_gammas(), prefix + ".mha.smolgen.ln2_gammas",
            kT1SmolOutputs);
    require(smol.ln2_betas(), prefix + ".mha.smolgen.ln2_betas",
            kT1SmolOutputs);
    require(enc.ln1_gammas(), prefix + ".ln1_gammas", kT1Embedding);
    require(enc.ln1_betas(), prefix + ".ln1_betas", kT1Embedding);
    require(enc.ln2_gammas(), prefix + ".ln2_gammas", kT1Embedding);
    require(enc.ln2_betas(), prefix + ".ln2_betas", kT1Embedding);
    const auto& ffn = enc.ffn();
    require(ffn.dense1_w(), prefix + ".ffn.dense1_w", kT1Dff * kT1Embedding);
    require(ffn.dense1_b(), prefix + ".ffn.dense1_b", kT1Dff);
    require(ffn.dense2_w(), prefix + ".ffn.dense2_w", kT1Embedding * kT1Dff);
    require(ffn.dense2_b(), prefix + ".ffn.dense2_b", kT1Embedding);
  }

  require(weights.ip_pol_w(), "ip_pol_w", kT1Embedding * kT1Embedding);
  require(weights.ip_pol_b(), "ip_pol_b", kT1Embedding);
  require(weights.ip2_pol_w(), "ip2_pol_w", kT1Embedding * kT1Embedding);
  require(weights.ip2_pol_b(), "ip2_pol_b", kT1Embedding);
  require(weights.ip3_pol_w(), "ip3_pol_w", kT1Embedding * kT1Embedding);
  require(weights.ip3_pol_b(), "ip3_pol_b", kT1Embedding);
  require(weights.ip4_pol_w(), "ip4_pol_w", 4 * kT1Embedding);

  require(weights.ip_val_w(), "ip_val_w", 32 * kT1Embedding);
  require(weights.ip_val_b(), "ip_val_b", 32);
  require(weights.ip1_val_w(), "ip1_val_w", 128 * 32 * 64);
  require(weights.ip1_val_b(), "ip1_val_b", 128);
  require(weights.ip2_val_w(), "ip2_val_w", 3 * 128);
  require(weights.ip2_val_b(), "ip2_val_b", 3);

  require(weights.ip_mov_w(), "ip_mov_w", 8 * kT1Embedding);
  require(weights.ip_mov_b(), "ip_mov_b", 8);
  require(weights.ip1_mov_w(), "ip1_mov_w", 128 * 8 * 64);
  require(weights.ip1_mov_b(), "ip1_mov_b", 128);
  require(weights.ip2_mov_w(), "ip2_mov_w", 128);
  require(weights.ip2_mov_b(), "ip2_mov_b", 1);
}

void ValidateFoldedT1Weights(const MultiHeadWeights& weights) {
  if (!weights.residual.empty()) {
    throw Exception(
        Invalid("residual", "T1 attention body has no residual tower"));
  }
  if (weights.encoder.empty()) {
    throw Exception(Invalid("encoder", "missing attention encoder stack"));
  }
  if (weights.encoder_head_count != 8) {
    throw Exception(Invalid("headcount", "T1 requires 8 attention heads"));
  }
  if (!weights.has_smolgen) {
    throw Exception(Invalid("smolgen_w", "missing tensor"));
  }
  if (!weights.policy_heads.contains("vanilla")) {
    throw Exception(Invalid("policy_heads", "missing vanilla head"));
  }
  if (!weights.value_heads.contains("winner")) {
    throw Exception(Invalid("value_heads", "missing winner head"));
  }
  const auto& policy_head = weights.policy_heads.at("vanilla");
  const auto& value_head = weights.value_heads.at("winner");
  if (!policy_head.pol_encoder.empty()) {
    throw Exception(Invalid("policy", "policy encoders are not supported"));
  }
  if (!policy_head.policy1.weights.empty() ||
      !policy_head.policy1.biases.empty() ||
      !policy_head.policy.weights.empty() ||
      !policy_head.policy.biases.empty()) {
    throw Exception(
        Invalid("policy", "legacy policy convolution is not supported for T1"));
  }
  if (!value_head.value.weights.empty() || !value_head.value.biases.empty()) {
    throw Exception(Invalid("value", "unexpected value conv for T1"));
  }
  if (!weights.moves_left.weights.empty() ||
      !weights.moves_left.biases.empty()) {
    throw Exception(Invalid("moves_left", "unexpected moves-left conv for T1"));
  }

  const auto check = [](const std::string& name,
                        const std::vector<float>& values, uint64_t expected,
                        bool fp16_range) {
    CheckExpectedInternal(name, values.size(), expected);
    CheckFoldedFloats(name, values, fp16_range);
  };
  check("ip_emb_w", weights.ip_emb_w, kT1Embedding * (112 + 64), true);
  check("ip_emb_b", weights.ip_emb_b, kT1Embedding, false);
  check("ip_mult_gate", weights.ip_mult_gate, 64 * kT1Embedding, true);
  check("ip_add_gate", weights.ip_add_gate, 64 * kT1Embedding, true);
  check("smolgen_w", weights.smolgen_w, 64 * 64 * kT1Embedding, true);

  for (size_t b = 0; b < weights.encoder.size(); ++b) {
    const auto& layer = weights.encoder[b];
    const std::string prefix = "encoder[" + std::to_string(b) + "]";
    check(prefix + ".mha.q_w", layer.mha.q_w, kT1Embedding * kT1Embedding,
          true);
    check(prefix + ".mha.q_b", layer.mha.q_b, kT1Embedding, false);
    check(prefix + ".mha.k_w", layer.mha.k_w, kT1Embedding * kT1Embedding,
          true);
    check(prefix + ".mha.k_b", layer.mha.k_b, kT1Embedding, false);
    check(prefix + ".mha.v_w", layer.mha.v_w, kT1Embedding * kT1Embedding,
          true);
    check(prefix + ".mha.v_b", layer.mha.v_b, kT1Embedding, false);
    check(prefix + ".mha.dense_w", layer.mha.dense_w,
          kT1Embedding * kT1Embedding, true);
    check(prefix + ".mha.dense_b", layer.mha.dense_b, kT1Embedding, false);
    if (!layer.mha.has_smolgen) {
      throw Exception(Invalid(prefix + ".mha.smolgen", "missing tensor"));
    }
    const auto& smol = layer.mha.smolgen;
    check(prefix + ".smolgen.compress", smol.compress,
          kT1SmolCompress * kT1Embedding, true);
    check(prefix + ".smolgen.dense1_w", smol.dense1_w,
          kT1SmolHidden * 64 * kT1SmolCompress, true);
    check(prefix + ".smolgen.dense1_b", smol.dense1_b, kT1SmolHidden, false);
    check(prefix + ".smolgen.ln1_gammas", smol.ln1_gammas, kT1SmolHidden,
          false);
    check(prefix + ".smolgen.ln1_betas", smol.ln1_betas, kT1SmolHidden, false);
    check(prefix + ".smolgen.dense2_w", smol.dense2_w,
          kT1SmolOutputs * kT1SmolHidden, true);
    check(prefix + ".smolgen.dense2_b", smol.dense2_b, kT1SmolOutputs, false);
    check(prefix + ".smolgen.ln2_gammas", smol.ln2_gammas, kT1SmolOutputs,
          false);
    check(prefix + ".smolgen.ln2_betas", smol.ln2_betas, kT1SmolOutputs, false);
    check(prefix + ".ln1_gammas", layer.ln1_gammas, kT1Embedding, false);
    check(prefix + ".ln1_betas", layer.ln1_betas, kT1Embedding, false);
    check(prefix + ".ln2_gammas", layer.ln2_gammas, kT1Embedding, false);
    check(prefix + ".ln2_betas", layer.ln2_betas, kT1Embedding, false);
    check(prefix + ".ffn.dense1_w", layer.ffn.dense1_w, kT1Dff * kT1Embedding,
          true);
    check(prefix + ".ffn.dense1_b", layer.ffn.dense1_b, kT1Dff, false);
    check(prefix + ".ffn.dense2_w", layer.ffn.dense2_w, kT1Embedding * kT1Dff,
          true);
    check(prefix + ".ffn.dense2_b", layer.ffn.dense2_b, kT1Embedding, false);
  }

  check("ip_pol_w", policy_head.ip_pol_w, kT1Embedding * kT1Embedding, true);
  check("ip_pol_b", policy_head.ip_pol_b, kT1Embedding, false);
  check("ip2_pol_w", policy_head.ip2_pol_w, kT1Embedding * kT1Embedding, true);
  check("ip2_pol_b", policy_head.ip2_pol_b, kT1Embedding, false);
  check("ip3_pol_w", policy_head.ip3_pol_w, kT1Embedding * kT1Embedding, true);
  check("ip3_pol_b", policy_head.ip3_pol_b, kT1Embedding, false);
  check("ip4_pol_w", policy_head.ip4_pol_w, 4 * kT1Embedding, true);

  check("ip_val_w", value_head.ip_val_w, 32 * kT1Embedding, true);
  check("ip_val_b", value_head.ip_val_b, 32, false);
  check("ip1_val_w", value_head.ip1_val_w, 128 * 32 * 64, true);
  check("ip1_val_b", value_head.ip1_val_b, 128, false);
  check("ip2_val_w", value_head.ip2_val_w, 3 * 128, true);
  check("ip2_val_b", value_head.ip2_val_b, 3, false);

  check("ip_mov_w", weights.ip_mov_w, 8 * kT1Embedding, true);
  check("ip_mov_b", weights.ip_mov_b, 8, false);
  check("ip1_mov_w", weights.ip1_mov_w, 128 * 8 * 64, true);
  check("ip1_mov_b", weights.ip1_mov_b, 128, false);
  check("ip2_mov_w", weights.ip2_mov_w, 128, true);
  check("ip2_mov_b", weights.ip2_mov_b, 1, false);
}

void ValidateFoldedT74Weights(const MultiHeadWeights& weights) {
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
  const uint64_t channels = 128;

  if (weights.input.biases.size() != channels ||
      weights.input.weights.size() != channels * 112 * 9) {
    throw Exception(Invalid("input", "unexpected folded element count"));
  }
  CheckFoldedFloats("input.weights", weights.input.weights, true);
  CheckFoldedFloats("input.biases", weights.input.biases, false);
  for (size_t b = 0; b < weights.residual.size(); ++b) {
    const auto& block = weights.residual[b];
    const std::string prefix = "residual[" + std::to_string(b) + "]";
    ValidateFoldedConvBlock(block.conv1, prefix + ".conv1", channels, channels,
                            9);
    ValidateFoldedConvBlock(block.conv2, prefix + ".conv2", channels, channels,
                            9);
    if (block.se.b1.size() != 32 || block.se.w1.size() != 32 * channels ||
        block.se.w2.size() != 2 * channels * 32 ||
        block.se.b2.size() != 2 * channels) {
      throw Exception(
          Invalid(prefix + ".se", "unexpected folded element count"));
    }
    CheckFoldedFloats(prefix + ".se.w1", block.se.w1, true);
    CheckFoldedFloats(prefix + ".se.b1", block.se.b1, false);
    CheckFoldedFloats(prefix + ".se.w2", block.se.w2, true);
    CheckFoldedFloats(prefix + ".se.b2", block.se.b2, false);
  }
  ValidateFoldedConvBlock(policy_head.policy1, "policy1", channels, channels,
                          9);
  ValidateFoldedConvBlock(policy_head.policy, "policy", 80, channels, 9);
  ValidateFoldedConvBlock(value_head.value, "value", 32, channels, 1);
  CheckFoldedFloats("ip1_val_w", value_head.ip1_val_w, true);
  CheckFoldedFloats("ip1_val_b", value_head.ip1_val_b, false);
  CheckFoldedFloats("ip2_val_w", value_head.ip2_val_w, true);
  CheckFoldedFloats("ip2_val_b", value_head.ip2_val_b, false);
  if (value_head.ip1_val_w.size() != 128 * 32 * 64 ||
      value_head.ip1_val_b.size() != 128 ||
      value_head.ip2_val_w.size() != 3 * 128 ||
      value_head.ip2_val_b.size() != 3) {
    throw Exception(Invalid("value", "unexpected folded head dimensions"));
  }
  ValidateFoldedConvBlock(weights.moves_left, "moves_left", 8, channels, 1);
  CheckFoldedFloats("ip1_mov_w", weights.ip1_mov_w, true);
  CheckFoldedFloats("ip1_mov_b", weights.ip1_mov_b, false);
  CheckFoldedFloats("ip2_mov_w", weights.ip2_mov_w, true);
  CheckFoldedFloats("ip2_mov_b", weights.ip2_mov_b, false);
  if (weights.ip1_mov_w.size() != 128 * 8 * 64 ||
      weights.ip1_mov_b.size() != 128 || weights.ip2_mov_w.size() != 128 ||
      weights.ip2_mov_b.size() != 1) {
    throw Exception(Invalid("moves_left", "unexpected folded head dimensions"));
  }
}

namespace {

class WeightBuilder {
 public:
  WeightBuilder(uint64_t max_range, uint64_t alignment)
      : max_range_(max_range), allocator_(max_range, alignment, max_range) {}

  Tensor AppendBytes(const void* data, uint64_t bytes) {
    if (bytes == 0 || data == nullptr) {
      throw Exception("Cannot append an empty Vulkan weight tensor.");
    }
    const BumpAllocator::Slice slice = allocator_.Allocate(bytes);
    if (slice.offset > std::numeric_limits<uint32_t>::max() ||
        slice.size > std::numeric_limits<uint32_t>::max() ||
        slice.offset + slice.size > max_range_) {
      throw Exception("Vulkan weight tensor exceeds 32-bit range.");
    }
    const size_t end = static_cast<size_t>(slice.offset + slice.size);
    if (bytes_.size() < end) bytes_.resize(end, std::byte{0});
    std::memcpy(bytes_.data() + slice.offset, data, static_cast<size_t>(bytes));
    bytes_used_ = std::max<uint64_t>(bytes_used_, end);
    return Tensor{static_cast<uint32_t>(slice.offset),
                  static_cast<uint32_t>(slice.size)};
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

  std::vector<std::byte> TakeBytes() { return std::move(bytes_); }
  uint64_t BytesUsed() const { return bytes_used_; }

 private:
  uint64_t max_range_ = 0;
  BumpAllocator allocator_;
  std::vector<std::byte> bytes_;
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

std::vector<uint32_t> PackGemmF16(const std::vector<float>& values,
                                  uint64_t n_dim, uint64_t k_dim,
                                  bool transpose) {
  return transpose ? PackF16Transposed(values, n_dim, k_dim)
                   : PackF16Pairs(values);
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

std::vector<int32_t> BuildAttnPolicyIndex() {
  constexpr size_t attn_used = 64 * 64 + 8 * 24;
  std::vector<int32_t> index(attn_used);
  for (size_t i = 0; i < attn_used; ++i) {
    index[i] = static_cast<int32_t>(kAttnPolicyMap[i]);
  }
  return index;
}

}  // namespace

T74WeightBlob PrepareT74Weights(const MultiHeadWeights& weights,
                                uint64_t max_range, uint64_t alignment,
                                bool transpose_gemm, bool use_winograd) {
  ValidateFoldedT74Weights(weights);
  WeightBuilder builder(max_range, alignment);
  T74WeightBlob blob;
  T74WeightTensors& tensors = blob.tensors;
  const auto& policy_head = weights.policy_heads.at("vanilla");
  const auto& value_head = weights.value_heads.at("winner");

  const uint64_t channels = weights.input.biases.size();
  if (channels != 128) {
    throw Exception(Invalid("input.biases", "expected C=128"));
  }
  if (weights.input.weights.size() != channels * 112 * 9) {
    throw Exception(Invalid("input.weights", "unexpected element count"));
  }
  blob.residual_channels = static_cast<uint32_t>(channels);
  tensors.input_w = builder.AppendU32(PackConv3x3F16(
      weights.input.weights, channels, 112, "input.weights", use_winograd));
  tensors.input_b = builder.AppendF32(weights.input.biases, channels);

  tensors.residual.resize(weights.residual.size());
  for (size_t b = 0; b < weights.residual.size(); ++b) {
    const auto& block = weights.residual[b];
    ResidualWeightTensors& out = tensors.residual[b];
    const std::string prefix = "residual[" + std::to_string(b) + "]";
    out.conv1_w = builder.AppendU32(
        PackConv3x3F16(block.conv1.weights, channels, channels,
                       (prefix + ".conv1.weights").c_str(), use_winograd));
    out.conv1_b = builder.AppendF32(block.conv1.biases, channels);
    out.conv2_w = builder.AppendU32(
        PackConv3x3F16(block.conv2.weights, channels, channels,
                       (prefix + ".conv2.weights").c_str(), use_winograd));
    out.conv2_b = builder.AppendF32(block.conv2.biases, channels);
    const uint64_t se_hidden = block.se.b1.size();
    if (se_hidden != 32) {
      throw Exception(Invalid(prefix + ".se.b1", "expected SEK=32"));
    }
    blob.se_hidden = static_cast<uint32_t>(se_hidden);
    out.se_w1 = builder.AppendU32(
        PackGemmF16(block.se.w1, se_hidden, channels, use_winograd));
    out.se_b1 = builder.AppendF32(block.se.b1, se_hidden);
    out.se_w2 = builder.AppendU32(
        PackGemmF16(block.se.w2, 2 * channels, se_hidden, use_winograd));
    out.se_b2 = builder.AppendF32(block.se.b2, 2 * channels);
    if (use_winograd) {
      std::vector<float> b1b2;
      b1b2.reserve(static_cast<size_t>(se_hidden + 2 * channels));
      b1b2.insert(b1b2.end(), block.se.b1.begin(), block.se.b1.end());
      b1b2.insert(b1b2.end(), block.se.b2.begin(), block.se.b2.end());
      out.se_b1b2 = builder.AppendF32(b1b2, se_hidden + 2 * channels);
    }
  }

  blob.policy_channels =
      static_cast<uint32_t>(policy_head.policy.biases.size());
  if (blob.policy_channels != 80) {
    throw Exception(Invalid("policy.biases", "expected 80 channels"));
  }
  tensors.policy1_w = builder.AppendU32(
      PackConv3x3F16(policy_head.policy1.weights, channels, channels,
                     "policy1.weights", use_winograd));
  tensors.policy1_b = builder.AppendF32(policy_head.policy1.biases, channels);
  tensors.policy_w = builder.AppendU32(
      PackConv3x3F16(policy_head.policy.weights, blob.policy_channels, channels,
                     "policy.weights", use_winograd));
  tensors.policy_b =
      builder.AppendF32(policy_head.policy.biases, blob.policy_channels);
  tensors.policy_idx =
      builder.AppendI32(BuildConvPolicyIndex(blob.policy_channels));

  blob.value_channels = static_cast<uint32_t>(value_head.value.biases.size());
  if (blob.value_channels != 32) {
    throw Exception(Invalid("value.biases", "expected 32 channels"));
  }
  if (value_head.value.weights.size() !=
      static_cast<size_t>(blob.value_channels * channels)) {
    throw Exception(Invalid("value.weights", "unexpected element count"));
  }
  tensors.value_w = builder.AppendU32(PackGemmF16(
      value_head.value.weights, blob.value_channels, channels, transpose_gemm));
  tensors.value_b =
      builder.AppendF32(value_head.value.biases, blob.value_channels);

  const uint64_t hidden = value_head.ip1_val_b.size();
  if (hidden != 128) {
    throw Exception(Invalid("ip1_val_b", "expected hidden size 128"));
  }
  blob.hidden_channels = static_cast<uint32_t>(hidden);
  if (value_head.ip1_val_w.size() != hidden * blob.value_channels * 64) {
    throw Exception(Invalid("ip1_val_w", "unexpected element count"));
  }
  tensors.ip1_val_w = builder.AppendU32(
      PackGemmF16(ReorderHeadColumns(value_head.ip1_val_w, hidden,
                                     blob.value_channels, "ip1_val_w"),
                  hidden, blob.value_channels * 64, transpose_gemm));
  tensors.ip1_val_b = builder.AppendF32(value_head.ip1_val_b, hidden);
  if (value_head.ip2_val_w.size() != 3 * hidden) {
    throw Exception(Invalid("ip2_val_w", "unexpected element count"));
  }
  tensors.ip2_val_w = builder.AppendU32(PackF16Pairs(value_head.ip2_val_w));
  tensors.ip2_val_b = builder.AppendF32(value_head.ip2_val_b, 3);

  blob.moves_channels = static_cast<uint32_t>(weights.moves_left.biases.size());
  if (blob.moves_channels != 8) {
    throw Exception(Invalid("moves_left.biases", "expected 8 channels"));
  }
  if (weights.moves_left.weights.size() !=
      static_cast<size_t>(blob.moves_channels * channels)) {
    throw Exception(Invalid("moves_left.weights", "unexpected element count"));
  }
  tensors.moves_w = builder.AppendU32(PackGemmF16(weights.moves_left.weights,
                                                  blob.moves_channels, channels,
                                                  transpose_gemm));
  tensors.moves_b =
      builder.AppendF32(weights.moves_left.biases, blob.moves_channels);
  if (weights.ip1_mov_b.size() != hidden) {
    throw Exception(Invalid("ip1_mov_b", "expected hidden size 128"));
  }
  if (weights.ip1_mov_w.size() != hidden * blob.moves_channels * 64) {
    throw Exception(Invalid("ip1_mov_w", "unexpected element count"));
  }
  tensors.ip1_mov_w = builder.AppendU32(
      PackGemmF16(ReorderHeadColumns(weights.ip1_mov_w, hidden,
                                     blob.moves_channels, "ip1_mov_w"),
                  hidden, blob.moves_channels * 64, transpose_gemm));
  tensors.ip1_mov_b = builder.AppendF32(weights.ip1_mov_b, hidden);
  if (weights.ip2_mov_w.size() != hidden) {
    throw Exception(Invalid("ip2_mov_w", "unexpected element count"));
  }
  tensors.ip2_mov_w = builder.AppendU32(PackF16Pairs(weights.ip2_mov_w));
  tensors.ip2_mov_b = builder.AppendF32(weights.ip2_mov_b, 1);

  blob.bytes = builder.TakeBytes();
  blob.bytes_used = builder.BytesUsed();
  if (blob.bytes.size() != blob.bytes_used || blob.bytes_used > max_range) {
    throw Exception("Vulkan weights exceed the arena max range.");
  }
  return blob;
}

T79WeightBlob PrepareT79Weights(const MultiHeadWeights& weights,
                                uint64_t max_range, uint64_t alignment,
                                bool transpose_gemm, bool use_winograd) {
  ValidateFoldedT79Weights(weights);
  WeightBuilder builder(max_range, alignment);
  T79WeightBlob blob;
  T79WeightTensors& tensors = blob.tensors;
  const auto& policy_head = weights.policy_heads.at("vanilla");
  const auto& value_head = weights.value_heads.at("winner");

  const uint64_t channels = weights.input.biases.size();
  if (channels != 192) {
    throw Exception(Invalid("input.biases", "expected C=192"));
  }
  if (weights.input.weights.size() != channels * 112 * 9) {
    throw Exception(Invalid("input.weights", "unexpected element count"));
  }
  blob.residual_channels = static_cast<uint32_t>(channels);
  tensors.input_w = builder.AppendU32(PackConv3x3F16(
      weights.input.weights, channels, 112, "input.weights", use_winograd));
  tensors.input_b = builder.AppendF32(weights.input.biases, channels);

  tensors.residual.resize(weights.residual.size());
  for (size_t b = 0; b < weights.residual.size(); ++b) {
    const auto& block = weights.residual[b];
    ResidualWeightTensors& out = tensors.residual[b];
    const std::string prefix = "residual[" + std::to_string(b) + "]";
    out.conv1_w = builder.AppendU32(
        PackConv3x3F16(block.conv1.weights, channels, channels,
                       (prefix + ".conv1.weights").c_str(), use_winograd));
    out.conv1_b = builder.AppendF32(block.conv1.biases, channels);
    out.conv2_w = builder.AppendU32(
        PackConv3x3F16(block.conv2.weights, channels, channels,
                       (prefix + ".conv2.weights").c_str(), use_winograd));
    out.conv2_b = builder.AppendF32(block.conv2.biases, channels);
    const uint64_t se_hidden = block.se.b1.size();
    if (se_hidden != 32) {
      throw Exception(Invalid(prefix + ".se.b1", "expected SEK=32"));
    }
    blob.se_hidden = static_cast<uint32_t>(se_hidden);
    out.se_w1 = builder.AppendU32(
        PackGemmF16(block.se.w1, se_hidden, channels, use_winograd));
    out.se_b1 = builder.AppendF32(block.se.b1, se_hidden);
    out.se_w2 = builder.AppendU32(
        PackGemmF16(block.se.w2, 2 * channels, se_hidden, use_winograd));
    out.se_b2 = builder.AppendF32(block.se.b2, 2 * channels);
    if (use_winograd) {
      std::vector<float> b1b2;
      b1b2.reserve(static_cast<size_t>(se_hidden + 2 * channels));
      b1b2.insert(b1b2.end(), block.se.b1.begin(), block.se.b1.end());
      b1b2.insert(b1b2.end(), block.se.b2.begin(), block.se.b2.end());
      out.se_b1b2 = builder.AppendF32(b1b2, se_hidden + 2 * channels);
    }
  }

  const uint64_t dm = policy_head.ip_pol_b.size();
  if (dm != 192) {
    throw Exception(Invalid("ip_pol_b", "expected policy DM=192"));
  }
  blob.policy_d_model = static_cast<uint32_t>(dm);
  tensors.policy_embed_w = builder.AppendU32(
      PackGemmF16(policy_head.ip_pol_w, dm, channels, transpose_gemm));
  tensors.policy_embed_b = builder.AppendF32(policy_head.ip_pol_b, dm);
  tensors.policy_q_w = builder.AppendU32(
      PackGemmF16(policy_head.ip2_pol_w, dm, dm, transpose_gemm));
  tensors.policy_q_b = builder.AppendF32(policy_head.ip2_pol_b, dm);
  tensors.policy_k_w = builder.AppendU32(
      PackGemmF16(policy_head.ip3_pol_w, dm, dm, transpose_gemm));
  tensors.policy_k_b = builder.AppendF32(policy_head.ip3_pol_b, dm);
  if (transpose_gemm) {
    std::vector<float> qk_w;
    qk_w.reserve(policy_head.ip2_pol_w.size() + policy_head.ip3_pol_w.size());
    qk_w.insert(qk_w.end(), policy_head.ip2_pol_w.begin(),
                policy_head.ip2_pol_w.end());
    qk_w.insert(qk_w.end(), policy_head.ip3_pol_w.begin(),
                policy_head.ip3_pol_w.end());
    tensors.policy_qk_w =
        builder.AppendU32(PackGemmF16(qk_w, 2 * dm, dm, true));
    std::vector<float> qk_b;
    qk_b.reserve(static_cast<size_t>(2 * dm));
    qk_b.insert(qk_b.end(), policy_head.ip2_pol_b.begin(),
                policy_head.ip2_pol_b.end());
    qk_b.insert(qk_b.end(), policy_head.ip3_pol_b.begin(),
                policy_head.ip3_pol_b.end());
    tensors.policy_qk_b = builder.AppendF32(qk_b, 2 * dm);
  }
  tensors.policy_ppo_w = builder.AppendU32(PackF16Pairs(policy_head.ip4_pol_w));
  tensors.policy_idx = builder.AppendI32(BuildAttnPolicyIndex());

  blob.value_channels = static_cast<uint32_t>(value_head.value.biases.size());
  if (blob.value_channels != 32) {
    throw Exception(Invalid("value.biases", "expected 32 channels"));
  }
  if (value_head.value.weights.size() !=
      static_cast<size_t>(blob.value_channels * channels)) {
    throw Exception(Invalid("value.weights", "unexpected element count"));
  }
  tensors.value_w = builder.AppendU32(PackGemmF16(
      value_head.value.weights, blob.value_channels, channels, transpose_gemm));
  tensors.value_b =
      builder.AppendF32(value_head.value.biases, blob.value_channels);
  const uint64_t hidden = value_head.ip1_val_b.size();
  if (hidden != 128) {
    throw Exception(Invalid("ip1_val_b", "expected hidden size 128"));
  }
  blob.hidden_channels = static_cast<uint32_t>(hidden);
  if (value_head.ip1_val_w.size() != hidden * blob.value_channels * 64) {
    throw Exception(Invalid("ip1_val_w", "unexpected element count"));
  }
  tensors.ip1_val_w = builder.AppendU32(
      PackGemmF16(ReorderHeadColumns(value_head.ip1_val_w, hidden,
                                     blob.value_channels, "ip1_val_w"),
                  hidden, blob.value_channels * 64, transpose_gemm));
  tensors.ip1_val_b = builder.AppendF32(value_head.ip1_val_b, hidden);
  if (value_head.ip2_val_w.size() != 3 * hidden) {
    throw Exception(Invalid("ip2_val_w", "unexpected element count"));
  }
  tensors.ip2_val_w = builder.AppendU32(PackF16Pairs(value_head.ip2_val_w));
  tensors.ip2_val_b = builder.AppendF32(value_head.ip2_val_b, 3);

  blob.moves_channels = static_cast<uint32_t>(weights.moves_left.biases.size());
  if (blob.moves_channels != 8) {
    throw Exception(Invalid("moves_left.biases", "expected 8 channels"));
  }
  if (weights.moves_left.weights.size() !=
      static_cast<size_t>(blob.moves_channels * channels)) {
    throw Exception(Invalid("moves_left.weights", "unexpected element count"));
  }
  tensors.moves_w = builder.AppendU32(PackGemmF16(weights.moves_left.weights,
                                                  blob.moves_channels, channels,
                                                  transpose_gemm));
  tensors.moves_b =
      builder.AppendF32(weights.moves_left.biases, blob.moves_channels);
  if (weights.ip1_mov_b.size() != hidden) {
    throw Exception(Invalid("ip1_mov_b", "expected hidden size 128"));
  }
  if (weights.ip1_mov_w.size() != hidden * blob.moves_channels * 64) {
    throw Exception(Invalid("ip1_mov_w", "unexpected element count"));
  }
  tensors.ip1_mov_w = builder.AppendU32(
      PackGemmF16(ReorderHeadColumns(weights.ip1_mov_w, hidden,
                                     blob.moves_channels, "ip1_mov_w"),
                  hidden, blob.moves_channels * 64, transpose_gemm));
  tensors.ip1_mov_b = builder.AppendF32(weights.ip1_mov_b, hidden);
  if (weights.ip2_mov_w.size() != hidden) {
    throw Exception(Invalid("ip2_mov_w", "unexpected element count"));
  }
  tensors.ip2_mov_w = builder.AppendU32(PackF16Pairs(weights.ip2_mov_w));
  tensors.ip2_mov_b = builder.AppendF32(weights.ip2_mov_b, 1);

  blob.bytes = builder.TakeBytes();
  blob.bytes_used = builder.BytesUsed();
  if (blob.bytes.size() != blob.bytes_used || blob.bytes_used > max_range) {
    throw Exception("Vulkan weights exceed the arena max range.");
  }
  return blob;
}

T1WeightBlob PrepareT1Weights(const MultiHeadWeights& weights,
                              uint64_t max_range, uint64_t alignment,
                              bool transpose_gemm) {
  ValidateFoldedT1Weights(weights);
  WeightBuilder builder(max_range, alignment);
  T1WeightBlob blob;
  T1WeightTensors& tensors = blob.tensors;
  const auto& policy_head = weights.policy_heads.at("vanilla");
  const auto& value_head = weights.value_heads.at("winner");

  const auto append_f16 = [&builder](const std::vector<float>& values,
                                     uint64_t expected, const char* name) {
    CheckExpectedInternal(name, values.size(), expected);
    return builder.AppendU32(PackF16Pairs(values));
  };
  const auto append_gemm = [&builder, transpose_gemm](
                               const std::vector<float>& values, uint64_t n_dim,
                               uint64_t k_dim, const char* name) {
    CheckExpectedInternal(name, values.size(), CheckedMul(n_dim, k_dim));
    return builder.AppendU32(PackGemmF16(values, n_dim, k_dim, transpose_gemm));
  };
  const auto append_f32 = [&builder](const std::vector<float>& values,
                                     uint64_t expected, const char* name) {
    CheckExpectedInternal(name, values.size(), expected);
    return builder.AppendF32(values, expected);
  };

  blob.embedding_channels = static_cast<uint32_t>(kT1Embedding);
  blob.encoder_heads = 8;
  blob.encoder_depth = 32;
  blob.encoder_dff = static_cast<uint32_t>(kT1Dff);
  blob.smolgen_compress = static_cast<uint32_t>(kT1SmolCompress);
  blob.smolgen_hidden = static_cast<uint32_t>(kT1SmolHidden);
  blob.smolgen_outputs = static_cast<uint32_t>(kT1SmolOutputs);
  blob.value_channels = 32;
  blob.moves_channels = 8;
  blob.hidden_channels = 128;

  tensors.ip_emb_w =
      append_gemm(weights.ip_emb_w, kT1Embedding, 112 + 64, "ip_emb_w");
  tensors.ip_emb_b = append_f32(weights.ip_emb_b, kT1Embedding, "ip_emb_b");
  const auto pack_gates = [&builder](const std::vector<float>& source,
                                     uint64_t channels, const char* name) {
    CheckExpectedInternal(name, source.size(), 64 * channels);
    std::vector<float> reordered(64 * channels);
    for (uint64_t hw = 0; hw < 64; ++hw) {
      for (uint64_t c = 0; c < channels; ++c) {
        reordered[static_cast<size_t>(hw * channels + c)] =
            source[static_cast<size_t>(c * 64 + hw)];
      }
    }
    return builder.AppendU32(PackF16Pairs(reordered));
  };
  tensors.gate_mult =
      pack_gates(weights.ip_mult_gate, kT1Embedding, "ip_mult_gate");
  tensors.gate_add =
      pack_gates(weights.ip_add_gate, kT1Embedding, "ip_add_gate");
  std::vector<float> pos_encoding(64 * 64);
  for (int hw = 0; hw < 64; ++hw) {
    for (int c = 0; c < 64; ++c) {
      pos_encoding[static_cast<size_t>(hw * 64 + c)] = kPosEncoding[hw][c];
    }
  }
  tensors.pos_encoding = append_f32(pos_encoding, 64 * 64, "pos_encoding");

  tensors.encoder.resize(weights.encoder.size());
  for (size_t b = 0; b < weights.encoder.size(); ++b) {
    const auto& layer = weights.encoder[b];
    EncoderWeightTensors& out = tensors.encoder[b];
    const std::string prefix = "encoder[" + std::to_string(b) + "]";
    std::vector<float> qkv_w;
    qkv_w.reserve(3 * kT1Embedding * kT1Embedding);
    qkv_w.insert(qkv_w.end(), layer.mha.q_w.begin(), layer.mha.q_w.end());
    qkv_w.insert(qkv_w.end(), layer.mha.k_w.begin(), layer.mha.k_w.end());
    qkv_w.insert(qkv_w.end(), layer.mha.v_w.begin(), layer.mha.v_w.end());
    out.qkv_w = append_gemm(qkv_w, 3 * kT1Embedding, kT1Embedding,
                            (prefix + ".qkv_w").c_str());
    std::vector<float> qkv_b;
    qkv_b.reserve(3 * kT1Embedding);
    qkv_b.insert(qkv_b.end(), layer.mha.q_b.begin(), layer.mha.q_b.end());
    qkv_b.insert(qkv_b.end(), layer.mha.k_b.begin(), layer.mha.k_b.end());
    qkv_b.insert(qkv_b.end(), layer.mha.v_b.begin(), layer.mha.v_b.end());
    out.qkv_b =
        append_f32(qkv_b, 3 * kT1Embedding, (prefix + ".qkv_b").c_str());
    out.dense_w = append_gemm(layer.mha.dense_w, kT1Embedding, kT1Embedding,
                              (prefix + ".dense_w").c_str());
    out.dense_b = append_f32(layer.mha.dense_b, kT1Embedding,
                             (prefix + ".dense_b").c_str());
    out.ln1_gamma = append_f32(layer.ln1_gammas, kT1Embedding,
                               (prefix + ".ln1_gammas").c_str());
    out.ln1_beta = append_f32(layer.ln1_betas, kT1Embedding,
                              (prefix + ".ln1_betas").c_str());
    out.ffn1_w = append_gemm(layer.ffn.dense1_w, kT1Dff, kT1Embedding,
                             (prefix + ".ffn.dense1_w").c_str());
    out.ffn1_b = append_f32(layer.ffn.dense1_b, kT1Dff,
                            (prefix + ".ffn.dense1_b").c_str());
    out.ffn2_w = append_gemm(layer.ffn.dense2_w, kT1Embedding, kT1Dff,
                             (prefix + ".ffn.dense2_w").c_str());
    out.ffn2_b = append_f32(layer.ffn.dense2_b, kT1Embedding,
                            (prefix + ".ffn.dense2_b").c_str());
    out.ln2_gamma = append_f32(layer.ln2_gammas, kT1Embedding,
                               (prefix + ".ln2_gammas").c_str());
    out.ln2_beta = append_f32(layer.ln2_betas, kT1Embedding,
                              (prefix + ".ln2_betas").c_str());
    const auto& smol = layer.mha.smolgen;
    out.smolgen.compress_w =
        append_gemm(smol.compress, kT1SmolCompress, kT1Embedding,
                    (prefix + ".smolgen.compress").c_str());
    out.smolgen.dense1_w =
        append_gemm(smol.dense1_w, kT1SmolHidden, 64 * kT1SmolCompress,
                    (prefix + ".smolgen.dense1_w").c_str());
    out.smolgen.dense1_b = append_f32(smol.dense1_b, kT1SmolHidden,
                                      (prefix + ".smolgen.dense1_b").c_str());
    out.smolgen.ln1_gamma =
        append_f32(smol.ln1_gammas, kT1SmolHidden,
                   (prefix + ".smolgen.ln1_gammas").c_str());
    out.smolgen.ln1_beta = append_f32(smol.ln1_betas, kT1SmolHidden,
                                      (prefix + ".smolgen.ln1_betas").c_str());
    out.smolgen.dense2_w =
        append_gemm(smol.dense2_w, kT1SmolOutputs, kT1SmolHidden,
                    (prefix + ".smolgen.dense2_w").c_str());
    out.smolgen.dense2_b = append_f32(smol.dense2_b, kT1SmolOutputs,
                                      (prefix + ".smolgen.dense2_b").c_str());
    out.smolgen.ln2_gamma =
        append_f32(smol.ln2_gammas, kT1SmolOutputs,
                   (prefix + ".smolgen.ln2_gammas").c_str());
    out.smolgen.ln2_beta = append_f32(smol.ln2_betas, kT1SmolOutputs,
                                      (prefix + ".smolgen.ln2_betas").c_str());
  }
  tensors.smolgen_global_w =
      append_gemm(weights.smolgen_w, 64 * 64, kT1Embedding, "smolgen_w");

  tensors.policy_embed_w =
      append_gemm(policy_head.ip_pol_w, kT1Embedding, kT1Embedding, "ip_pol_w");
  tensors.policy_embed_b =
      append_f32(policy_head.ip_pol_b, kT1Embedding, "ip_pol_b");
  tensors.policy_q_w = append_gemm(policy_head.ip2_pol_w, kT1Embedding,
                                   kT1Embedding, "ip2_pol_w");
  tensors.policy_q_b =
      append_f32(policy_head.ip2_pol_b, kT1Embedding, "ip2_pol_b");
  tensors.policy_k_w = append_gemm(policy_head.ip3_pol_w, kT1Embedding,
                                   kT1Embedding, "ip3_pol_w");
  tensors.policy_k_b =
      append_f32(policy_head.ip3_pol_b, kT1Embedding, "ip3_pol_b");
  if (transpose_gemm) {
    std::vector<float> qk_w;
    qk_w.reserve(policy_head.ip2_pol_w.size() + policy_head.ip3_pol_w.size());
    qk_w.insert(qk_w.end(), policy_head.ip2_pol_w.begin(),
                policy_head.ip2_pol_w.end());
    qk_w.insert(qk_w.end(), policy_head.ip3_pol_w.begin(),
                policy_head.ip3_pol_w.end());
    tensors.policy_qk_w =
        append_gemm(qk_w, 2 * kT1Embedding, kT1Embedding, "ip_pol_qk_w");
    std::vector<float> qk_b;
    qk_b.reserve(static_cast<size_t>(2 * kT1Embedding));
    qk_b.insert(qk_b.end(), policy_head.ip2_pol_b.begin(),
                policy_head.ip2_pol_b.end());
    qk_b.insert(qk_b.end(), policy_head.ip3_pol_b.begin(),
                policy_head.ip3_pol_b.end());
    tensors.policy_qk_b = append_f32(qk_b, 2 * kT1Embedding, "ip_pol_qk_b");
  }
  tensors.policy_ppo_w =
      append_f16(policy_head.ip4_pol_w, 4 * kT1Embedding, "ip4_pol_w");
  tensors.policy_idx = builder.AppendI32(BuildAttnPolicyIndex());

  tensors.value_w =
      append_gemm(value_head.ip_val_w, 32, kT1Embedding, "ip_val_w");
  tensors.value_b = append_f32(value_head.ip_val_b, 32, "ip_val_b");
  tensors.ip1_val_w =
      append_gemm(value_head.ip1_val_w, 128, 32 * 64, "ip1_val_w");
  tensors.ip1_val_b = append_f32(value_head.ip1_val_b, 128, "ip1_val_b");
  tensors.ip2_val_w = append_f16(value_head.ip2_val_w, 3 * 128, "ip2_val_w");
  tensors.ip2_val_b = append_f32(value_head.ip2_val_b, 3, "ip2_val_b");

  tensors.moves_w = append_gemm(weights.ip_mov_w, 8, kT1Embedding, "ip_mov_w");
  tensors.moves_b = append_f32(weights.ip_mov_b, 8, "ip_mov_b");
  tensors.ip1_mov_w = append_gemm(weights.ip1_mov_w, 128, 8 * 64, "ip1_mov_w");
  tensors.ip1_mov_b = append_f32(weights.ip1_mov_b, 128, "ip1_mov_b");
  tensors.ip2_mov_w = append_f16(weights.ip2_mov_w, 128, "ip2_mov_w");
  tensors.ip2_mov_b = append_f32(weights.ip2_mov_b, 1, "ip2_mov_b");

  blob.bytes = builder.TakeBytes();
  blob.bytes_used = builder.BytesUsed();
  if (blob.bytes.size() != blob.bytes_used || blob.bytes_used > max_range) {
    throw Exception("Vulkan weights exceed the arena max range.");
  }
  return blob;
}
}  // namespace vulkan_backend
}  // namespace lczero
