/*
 This file is part of Leela Chess Zero.
 Copyright (C) 2018-2019 The LCZero Authors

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

#include "neural/network_legacy.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <utility>

#include "utils/exception.h"
#include "utils/logging.h"
#include "utils/weights_adapter.h"

namespace lczero {
namespace {
static constexpr float kEpsilon = 1e-5f;

std::vector<float> DequantizeInt8RowMajor(const std::vector<int8_t>& w_i8,
                                          const std::vector<float>& scales,
                                          const char* name) {
  if (scales.empty() || w_i8.size() % scales.size() != 0) {
    throw Exception(std::string("Invalid INT8 weight/scale dims for ") + name);
  }
  const size_t rows = scales.size();
  const size_t cols = w_i8.size() / rows;
  std::vector<float> out(w_i8.size());
  for (size_t r = 0; r < rows; ++r) {
    const float s = scales[r];
    const size_t base = r * cols;
    for (size_t c = 0; c < cols; ++c) {
      out[base + c] = static_cast<float>(w_i8[base + c]) * s;
    }
  }
  return out;
}

static constexpr float kUniformRelTol = 1e-6f;
static constexpr double kZeroPointTol = 1e-3;

bool LayerHasInt8WithScales(const pblczero::Weights::Layer& layer) {
  return layer.encoding() == pblczero::Weights::Layer::INT8 &&
         layer.scales_size() > 0;
}

std::vector<float> DecodeLayerWeights(
    const pblczero::Weights::Layer& layer,
    const pblczero::Weights::Layer& bias_layer, const std::string& name) {
  if (layer.encoding() == pblczero::Weights::Layer::INT8 &&
      layer.scales_size() == 0) {
    throw Exception("INT8 layer missing per-row scales for " + name);
  }
  auto weights = LayerAdapter(layer, name.c_str()).as_vector();
  if (layer.encoding() == pblczero::Weights::Layer::INT8) {
    const size_t bias_size = LayerAdapter(bias_layer).size();
    if (bias_size != 0 && bias_size != layer.scales_size()) {
      throw Exception("Invalid INT8 weight/bias dimensions for " + name);
    }
  }
  return weights;
}

struct IndexedInt8Sites {
  std::vector<const pblczero::Weights::Int8Site*> residual_conv1;
  std::vector<const pblczero::Weights::Int8Site*> residual_conv2;
  std::vector<const pblczero::Weights::Int8Site*> attn_in;
  std::vector<const pblczero::Weights::Int8Site*> attn_out;
  std::vector<const pblczero::Weights::Int8Site*> ffn_in;
  std::vector<const pblczero::Weights::Int8Site*> ffn_mid;
  const pblczero::Weights::Int8Site* input_conv = nullptr;
  std::vector<const pblczero::Weights::Int8Site*> smolgen_compress;
  std::vector<const pblczero::Weights::Int8Site*> smolgen_dense1;
  std::vector<const pblczero::Weights::Int8Site*> smolgen_dense2;
  const pblczero::Weights::Int8Site* smolgen_global = nullptr;
  const pblczero::Weights::Int8Site* policy_conv1 = nullptr;
  const pblczero::Weights::Int8Site* policy_conv2 = nullptr;
  const pblczero::Weights::Int8Site* attn_pol_emb = nullptr;
  const pblczero::Weights::Int8Site* attn_pol_qk = nullptr;
  const pblczero::Weights::Int8Site* ip_emb = nullptr;
  const pblczero::Weights::Int8Site* ip_emb_ffn_in = nullptr;
  const pblczero::Weights::Int8Site* ip_emb_ffn_mid = nullptr;
  // Per-sub sites for value/mlh heads (kind 19/20, block=sub). Index 0/1/2
  // correspond to sub 0/1/2; resnet uses [0] for conv and [1] for dense.
  const pblczero::Weights::Int8Site* value_head[3] = {nullptr, nullptr,
                                                      nullptr};
  const pblczero::Weights::Int8Site* mlh_head[3] = {nullptr, nullptr, nullptr};
};

constexpr uint32_t kFlagDynamicAct = 0x0001u;
constexpr uint32_t kFlagSq109 = 0x0002u;
constexpr uint32_t kFlagLnSmooth = 0x0004u;
constexpr uint32_t kFlagWinogradF2 = 0x0008u;

bool SiteHasDynamicAct(const pblczero::Weights::Int8Site& site) {
  return site.has_flags() && ((site.flags() & kFlagDynamicAct) != 0u);
}

void AssignInt8SiteSlot(
    const pblczero::Weights::Int8Site& site, size_t block, size_t limit,
    const char* kind_name,
    std::vector<const pblczero::Weights::Int8Site*>* slots) {
  if (block >= limit) {
    throw Exception(std::string("INT8 calibration site ") + kind_name +
                    " block " + std::to_string(block) + " out of range");
  }
  if ((*slots)[block] != nullptr) {
    throw Exception(std::string("Duplicate INT8 calibration site for ") +
                    kind_name + " block " + std::to_string(block));
  }
  (*slots)[block] = &site;
}

IndexedInt8Sites IndexInt8Sites(const pblczero::Weights& weights,
                                bool log_unknown = false) {
  IndexedInt8Sites sites;
  const size_t num_res = weights.residual_size();
  const size_t num_enc = weights.encoder_size();
  sites.residual_conv1.assign(num_res, nullptr);
  sites.residual_conv2.assign(num_res, nullptr);
  sites.attn_in.assign(num_enc, nullptr);
  sites.attn_out.assign(num_enc, nullptr);
  sites.ffn_in.assign(num_enc, nullptr);
  sites.ffn_mid.assign(num_enc, nullptr);
  sites.smolgen_compress.assign(num_enc, nullptr);
  sites.smolgen_dense1.assign(num_enc, nullptr);
  sites.smolgen_dense2.assign(num_enc, nullptr);
  if (!weights.has_int8_calibration()) return sites;

  for (const auto& site : weights.int8_calibration().site()) {
    const auto kind = site.kind();
    switch (kind) {
      case pblczero::Weights::Int8Site::ATTN_IN:
      case pblczero::Weights::Int8Site::ATTN_OUT:
      case pblczero::Weights::Int8Site::FFN_IN:
      case pblczero::Weights::Int8Site::FFN_MID:
      case pblczero::Weights::Int8Site::RESIDUAL_CONV1:
      case pblczero::Weights::Int8Site::RESIDUAL_CONV2:
      case pblczero::Weights::Int8Site::INPUT_CONV:
      case pblczero::Weights::Int8Site::SMOLGEN_COMPRESS:
      case pblczero::Weights::Int8Site::SMOLGEN_DENSE1:
      case pblczero::Weights::Int8Site::SMOLGEN_DENSE2:
      case pblczero::Weights::Int8Site::SMOLGEN_GLOBAL:
      case pblczero::Weights::Int8Site::POLICY_CONV1:
      case pblczero::Weights::Int8Site::POLICY_CONV2:
      case pblczero::Weights::Int8Site::ATTN_POL_EMB:
      case pblczero::Weights::Int8Site::ATTN_POL_QK:
      case pblczero::Weights::Int8Site::IP_EMB:
      case pblczero::Weights::Int8Site::IP_EMB_FFN_IN:
      case pblczero::Weights::Int8Site::IP_EMB_FFN_MID:
      case pblczero::Weights::Int8Site::VALUE_HEAD:
      case pblczero::Weights::Int8Site::MLH_HEAD:
        if (!site.has_block()) {
          throw Exception("INT8 calibration site missing block index");
        }
        break;
      default:
        if (log_unknown) {
          CERR << "WARNING: Ignoring unknown INT8 calibration site kind "
               << static_cast<int>(kind) << ".";
        }
        continue;
    }
    const size_t block = site.block();
    switch (kind) {
      case pblczero::Weights::Int8Site::RESIDUAL_CONV1:
        AssignInt8SiteSlot(site, block, num_res, "RESIDUAL_CONV1",
                           &sites.residual_conv1);
        break;
      case pblczero::Weights::Int8Site::RESIDUAL_CONV2:
        AssignInt8SiteSlot(site, block, num_res, "RESIDUAL_CONV2",
                           &sites.residual_conv2);
        break;
      case pblczero::Weights::Int8Site::ATTN_IN:
        AssignInt8SiteSlot(site, block, num_enc, "ATTN_IN", &sites.attn_in);
        break;
      case pblczero::Weights::Int8Site::ATTN_OUT:
        AssignInt8SiteSlot(site, block, num_enc, "ATTN_OUT", &sites.attn_out);
        break;
      case pblczero::Weights::Int8Site::FFN_IN:
        AssignInt8SiteSlot(site, block, num_enc, "FFN_IN", &sites.ffn_in);
        break;
      case pblczero::Weights::Int8Site::FFN_MID:
        AssignInt8SiteSlot(site, block, num_enc, "FFN_MID", &sites.ffn_mid);
        break;
      case pblczero::Weights::Int8Site::SMOLGEN_COMPRESS:
        AssignInt8SiteSlot(site, block, num_enc, "SMOLGEN_COMPRESS",
                           &sites.smolgen_compress);
        break;
      case pblczero::Weights::Int8Site::SMOLGEN_DENSE1:
        AssignInt8SiteSlot(site, block, num_enc, "SMOLGEN_DENSE1",
                           &sites.smolgen_dense1);
        break;
      case pblczero::Weights::Int8Site::SMOLGEN_DENSE2:
        AssignInt8SiteSlot(site, block, num_enc, "SMOLGEN_DENSE2",
                           &sites.smolgen_dense2);
        break;
      case pblczero::Weights::Int8Site::INPUT_CONV:
        if (sites.input_conv != nullptr) {
          throw Exception("Duplicate INT8 calibration site for INPUT_CONV");
        }
        sites.input_conv = &site;
        break;
      case pblczero::Weights::Int8Site::SMOLGEN_GLOBAL:
        if (sites.smolgen_global != nullptr) {
          throw Exception("Duplicate INT8 calibration site for SMOLGEN_GLOBAL");
        }
        sites.smolgen_global = &site;
        break;
      case pblczero::Weights::Int8Site::POLICY_CONV1:
        if (sites.policy_conv1 != nullptr) {
          throw Exception("Duplicate INT8 calibration site for POLICY_CONV1");
        }
        sites.policy_conv1 = &site;
        break;
      case pblczero::Weights::Int8Site::POLICY_CONV2:
        if (sites.policy_conv2 != nullptr) {
          throw Exception("Duplicate INT8 calibration site for POLICY_CONV2");
        }
        sites.policy_conv2 = &site;
        break;
      case pblczero::Weights::Int8Site::ATTN_POL_EMB:
        if (sites.attn_pol_emb != nullptr) {
          throw Exception("Duplicate INT8 calibration site for ATTN_POL_EMB");
        }
        sites.attn_pol_emb = &site;
        break;
      case pblczero::Weights::Int8Site::ATTN_POL_QK:
        if (sites.attn_pol_qk != nullptr) {
          throw Exception("Duplicate INT8 calibration site for ATTN_POL_QK");
        }
        sites.attn_pol_qk = &site;
        break;
      case pblczero::Weights::Int8Site::IP_EMB:
        if (sites.ip_emb != nullptr) {
          throw Exception("Duplicate INT8 calibration site for IP_EMB");
        }
        sites.ip_emb = &site;
        break;
      case pblczero::Weights::Int8Site::IP_EMB_FFN_IN:
        if (sites.ip_emb_ffn_in != nullptr) {
          throw Exception("Duplicate INT8 calibration site for IP_EMB_FFN_IN");
        }
        sites.ip_emb_ffn_in = &site;
        break;
      case pblczero::Weights::Int8Site::IP_EMB_FFN_MID:
        if (sites.ip_emb_ffn_mid != nullptr) {
          throw Exception("Duplicate INT8 calibration site for IP_EMB_FFN_MID");
        }
        sites.ip_emb_ffn_mid = &site;
        break;
      case pblczero::Weights::Int8Site::VALUE_HEAD:
        if (site.block() >= 3) {
          throw Exception("INT8 calibration site VALUE_HEAD block out of range");
        }
        if (sites.value_head[site.block()] != nullptr) {
          throw Exception("Duplicate INT8 calibration site for VALUE_HEAD");
        }
        sites.value_head[site.block()] = &site;
        break;
      case pblczero::Weights::Int8Site::MLH_HEAD:
        if (site.block() >= 3) {
          throw Exception("INT8 calibration site MLH_HEAD block out of range");
        }
        if (sites.mlh_head[site.block()] != nullptr) {
          throw Exception("Duplicate INT8 calibration site for MLH_HEAD");
        }
        sites.mlh_head[site.block()] = &site;
        break;
      default:
        break;
    }
  }
  return sites;
}

bool TryReadUniformChannelLayer(const pblczero::Weights::Layer& layer,
                                size_t expected_len, const char* field_name,
                                float* out_value) {
  if (layer.encoding() == pblczero::Weights::Layer::INT8) return false;
  const auto values = LayerAdapter(layer).as_vector();
  if (values.size() != expected_len) return false;
  const float ref = values[0];
  for (float v : values) {
    if (!std::isfinite(v)) return false;
    const float tol = kUniformRelTol * std::max(std::fabs(ref), std::fabs(v));
    if (std::fabs(v - ref) > tol) return false;
  }
  (void)field_name;
  *out_value = ref;
  return true;
}

bool TryParseActivationSite(const pblczero::Weights::Int8Site& site,
                            size_t in_channels, float* act_scale,
                            uint8_t* act_zp) {
  if (in_channels == 0) return false;
  if (site.has_s()) {
    if (site.s().encoding() == pblczero::Weights::Layer::INT8) return false;
    const auto s_vals = LayerAdapter(site.s()).as_vector();
    if (s_vals.size() != in_channels) return false;
    for (float v : s_vals) {
      if (!std::isfinite(v) || std::fabs(v - 1.0f) > kUniformRelTol) {
        return false;
      }
    }
  }
  if (!site.has_r()) return false;
  float r0 = 0.0f;
  if (!TryReadUniformChannelLayer(site.r(), in_channels, "r", &r0) ||
      r0 <= 0.0f) {
    return false;
  }
  float m0 = 0.0f;
  if (site.has_m() &&
      !TryReadUniformChannelLayer(site.m(), in_channels, "m", &m0)) {
    return false;
  }
  const double zp_exact =
      128.0 - static_cast<double>(m0) * static_cast<double>(r0);
  const double zp_rounded = std::round(zp_exact);
  if (!std::isfinite(zp_exact) ||
      std::fabs(zp_exact - zp_rounded) > kZeroPointTol || zp_rounded < 0.0 ||
      zp_rounded > 255.0) {
    return false;
  }
  const float scale = static_cast<float>(1.0 / static_cast<double>(r0));
  if (!std::isfinite(scale) || scale <= 0.0f) return false;
  *act_scale = scale;
  *act_zp = static_cast<uint8_t>(static_cast<int>(zp_rounded));
  return true;
}

bool TryExtractMatrixInt8(const pblczero::Weights::Layer& layer,
                          std::vector<int8_t>* out_i8,
                          std::vector<float>* out_scales,
                          size_t* out_in_channels) {
  if (!LayerHasInt8WithScales(layer)) return false;
  *out_i8 = LayerAdapter(layer).as_int8_vector();
  *out_scales = std::vector<float>(layer.scales().begin(),
                                   layer.scales().end());
  if (out_scales->empty() || out_i8->size() % out_scales->size() != 0) {
    return false;
  }
  *out_in_channels = out_i8->size() / out_scales->size();
  return true;
}

// Stage-3 QCALv2 overloads with diagnostic reason and layer names.
// These keep both sides: the SYCL 4-arg helpers above plus the QCALv2 5-arg
// variants used by dynamic-act plumbing.
bool TryReadUniformChannelLayer(const pblczero::Weights::Layer& layer,
                                size_t expected_len, const char* field_name,
                                float* out_value, std::string* reason) {
  if (layer.encoding() == pblczero::Weights::Layer::INT8) {
    *reason = std::string(field_name) + " cannot be INT8-encoded";
    return false;
  }
  const auto values = LayerAdapter(layer).as_vector();
  if (values.size() != expected_len) {
    *reason = std::string(field_name) + " length " +
              std::to_string(values.size()) + " != input channels " +
              std::to_string(expected_len);
    return false;
  }
  const float ref = values[0];
  for (float v : values) {
    if (!std::isfinite(v)) {
      *reason = std::string(field_name) + " contains non-finite values";
      return false;
    }
    const float tol = kUniformRelTol * std::max(std::fabs(ref), std::fabs(v));
    if (std::fabs(v - ref) > tol) {
      *reason = std::string("per-channel ") + field_name +
                " is not supported by this backend yet";
      return false;
    }
  }
  *out_value = ref;
  return true;
}

bool TryParseActivationSite(const pblczero::Weights::Int8Site& site,
                            size_t in_channels, float* act_scale,
                            uint8_t* act_zp, std::string* reason) {
  if (in_channels == 0) {
    *reason = "invalid zero input channels";
    return false;
  }
  if (site.has_s()) {
    if (site.s().encoding() == pblczero::Weights::Layer::INT8) {
      *reason = "s cannot be INT8-encoded";
      return false;
    }
    const auto s_vals = LayerAdapter(site.s()).as_vector();
    if (s_vals.size() != in_channels) {
      *reason = "s length " + std::to_string(s_vals.size()) +
                " != input channels " + std::to_string(in_channels);
      return false;
    }
    for (float v : s_vals) {
      if (!std::isfinite(v) || std::fabs(v - 1.0f) > kUniformRelTol) {
        *reason =
            "smoothing prescale s != 1 is not supported by this backend yet";
        return false;
      }
    }
  }
  if (!site.has_r()) {
    *reason = "missing activation reciprocal r";
    return false;
  }
  float r0 = 0.0f;
  if (!TryReadUniformChannelLayer(site.r(), in_channels, "r", &r0, reason)) {
    return false;
  }
  if (r0 <= 0.0f) {
    *reason = "non-positive activation reciprocal r";
    return false;
  }
  float m0 = 0.0f;
  if (site.has_m() &&
      !TryReadUniformChannelLayer(site.m(), in_channels, "m", &m0, reason)) {
    return false;
  }
  const double zp_exact =
      128.0 - static_cast<double>(m0) * static_cast<double>(r0);
  const double zp_rounded = std::round(zp_exact);
  if (!std::isfinite(zp_exact) ||
      std::fabs(zp_exact - zp_rounded) > kZeroPointTol || zp_rounded < 0.0 ||
      zp_rounded > 255.0) {
    *reason = "derived zero-point out of range or non-integer";
    return false;
  }
  const float scale = static_cast<float>(1.0 / static_cast<double>(r0));
  if (!std::isfinite(scale) || scale <= 0.0f) {
    *reason = "derived activation scale is invalid";
    return false;
  }
  *act_scale = scale;
  *act_zp = static_cast<uint8_t>(static_cast<int>(zp_rounded));
  return true;
}

bool TryExtractMatrixInt8(const pblczero::Weights::Layer& layer,
                          const char* name, std::vector<int8_t>* out_i8,
                          std::vector<float>* out_scales,
                          size_t* out_in_channels) {
  if (!LayerHasInt8WithScales(layer)) return false;
  const LayerAdapter adapter(layer, name ? name : "int8");
  *out_i8 = adapter.as_int8_vector();
  *out_scales = std::vector<float>(layer.scales().begin(),
                                   layer.scales().end());
  if (out_scales->empty() || out_i8->size() % out_scales->size() != 0) {
    return false;
  }
  *out_in_channels = out_i8->size() / out_scales->size();
  return true;
}

std::string IndexedBlockName(const char* prefix, int block_idx,
                             const char* suffix) {
  if (block_idx < 0) return suffix ? suffix : "";
  return std::string(prefix) + "[" + std::to_string(block_idx) + "]." + suffix;
}

}  // namespace

BaseWeights::BaseWeights(const pblczero::Weights& weights)
    : input(weights.input(), IndexInt8Sites(weights, false).input_conv,
            "input"),
      ip_emb_preproc_w(LayerAdapter(weights.ip_emb_preproc_w()).as_vector()),
      ip_emb_preproc_b(LayerAdapter(weights.ip_emb_preproc_b()).as_vector()),
      ip_emb_w(LayerAdapter(weights.ip_emb_w()).as_vector()),
      ip_emb_b(LayerAdapter(weights.ip_emb_b()).as_vector()),
      ip_emb_ln_gammas(LayerAdapter(weights.ip_emb_ln_gammas()).as_vector()),
      ip_emb_ln_betas(LayerAdapter(weights.ip_emb_ln_betas()).as_vector()),
      ip_mult_gate(LayerAdapter(weights.ip_mult_gate()).as_vector()),
      ip_add_gate(LayerAdapter(weights.ip_add_gate()).as_vector()),
      ip_emb_ffn(weights.ip_emb_ffn()),
      ip_emb_ffn_ln_gammas(
          LayerAdapter(weights.ip_emb_ffn_ln_gammas()).as_vector()),
      ip_emb_ffn_ln_betas(
          LayerAdapter(weights.ip_emb_ffn_ln_betas()).as_vector()),
      moves_left(weights.moves_left()),
      ip_mov_w(LayerAdapter(weights.ip_mov_w()).as_vector()),
      ip_mov_b(LayerAdapter(weights.ip_mov_b()).as_vector()),
      ip1_mov_w(LayerAdapter(weights.ip1_mov_w()).as_vector()),
      ip1_mov_b(LayerAdapter(weights.ip1_mov_b()).as_vector()),
      ip2_mov_w(LayerAdapter(weights.ip2_mov_w()).as_vector()),
      ip2_mov_b(LayerAdapter(weights.ip2_mov_b()).as_vector()),
      smolgen_w(LayerAdapter(weights.smolgen_w()).as_vector()),
      has_smolgen(weights.has_smolgen_w()) {
  const IndexedInt8Sites sites = IndexInt8Sites(weights, true);
  // Re-wire input/moves_left with sites when present (avoids double index).
  // input/moves_left were constructed with a throwaway index above; rebuild
  // them here with the real sites to keep construction single-sourced.
  input = ConvBlock(weights.input(), sites.input_conv, "input");
  // Only wire moves_left conv when it actually carries conv weights; the
  // transformer MLH sites (kind 20 matmuls) must not attach to an empty conv.
  const bool has_moves_conv =
      LayerAdapter(weights.moves_left().weights()).size() != 0;
  if (has_moves_conv) {
    moves_left = ConvBlock(weights.moves_left(), sites.mlh_head[0],
                           "moves_left");
  }
  // Wire ip_emb_ffn when QCALv2 sites for kinds 17/18 are present.
  if (sites.ip_emb_ffn_in != nullptr || sites.ip_emb_ffn_mid != nullptr) {
    ip_emb_ffn = FFN(weights.ip_emb_ffn(), sites.ip_emb_ffn_in,
                     sites.ip_emb_ffn_mid, "ip_emb_ffn");
  }
  for (int i = 0; i < static_cast<int>(weights.residual_size()); ++i) {
    residual.emplace_back(weights.residual(i), sites.residual_conv1[i],
                          sites.residual_conv2[i], i);
  }
  encoder_head_count = weights.headcount();
  for (size_t i = 0; i < weights.encoder_size(); ++i) {
    encoder.emplace_back(weights.encoder(i), sites.attn_in[i],
                         sites.attn_out[i], sites.ffn_in[i], sites.ffn_mid[i],
                         sites.smolgen_compress[i], sites.smolgen_dense1[i],
                         sites.smolgen_dense2[i], static_cast<int>(i));
  }
  if (sites.smolgen_global != nullptr &&
      LayerHasInt8WithScales(weights.smolgen_w())) {
    std::vector<int8_t> tmp_i8;
    std::vector<float> tmp_sc;
    size_t in_ch = 0;
    TryExtractMatrixInt8(weights.smolgen_w(), "smolgen_w", &tmp_i8, &tmp_sc,
                         &in_ch);
    if (SiteHasDynamicAct(*sites.smolgen_global)) {
      has_smolgen_w_int8 = true;
      smolgen_w_i8 = std::move(tmp_i8);
      smolgen_w_scales = std::move(tmp_sc);
      smolgen_w_dynamic_act = true;
    } else {
      std::string reason;
      float sc = 0.0f;
      uint8_t zp = 0;
      if (!TryParseActivationSite(*sites.smolgen_global, in_ch, &sc, &zp,
                                  &reason)) {
        CERR << "WARNING: Disabling INT8 for smolgen_w (" << reason
             << "); running layer in FP32.";
      } else {
        has_smolgen_w_int8 = true;
        smolgen_w_i8 = std::move(tmp_i8);
        smolgen_w_scales = std::move(tmp_sc);
        smolgen_w_act_scale = sc;
        smolgen_w_act_zp = zp;
        smolgen_w_dynamic_act = false;
      }
    }
  }
  // Wire ip_emb INT8 (kind 16, SQ109 plane 109) when present.
  // Follows Smolgen/MHA style: dynamic sites skip act_scale, static sites
  // parse r/m. SQ109 flag preserved from the site; FP32 ip_emb_w is divided
  // back by 100 in column 109 so the FP32 fallback never sees a 100x blowup
  // (INT8 weights keep x100, runtime must divide input plane 109 by 100).
  if (sites.ip_emb != nullptr && LayerHasInt8WithScales(weights.ip_emb_w())) {
    std::vector<int8_t> tmp_i8;
    std::vector<float> tmp_sc;
    size_t in_ch = 0;
    TryExtractMatrixInt8(weights.ip_emb_w(), "ip_emb_w", &tmp_i8, &tmp_sc,
                         &in_ch);
    const bool sq109 = (sites.ip_emb->has_flags() &&
                        ((sites.ip_emb->flags() & kFlagSq109) != 0u));
    ip_emb_sq109 = sq109;
    if (SiteHasDynamicAct(*sites.ip_emb)) {
      has_ip_emb_int8 = true;
      ip_emb_w_i8 = std::move(tmp_i8);
      ip_emb_w_scales = std::move(tmp_sc);
      ip_emb_dynamic_act = true;
    } else {
      std::string reason;
      float sc = 0.0f;
      uint8_t zp = 0;
      if (!TryParseActivationSite(*sites.ip_emb, in_ch, &sc, &zp, &reason)) {
        CERR << "WARNING: Disabling INT8 for ip_emb (" << reason
             << "); running layer in FP32.";
        ip_emb_sq109 = false;
      } else {
        has_ip_emb_int8 = true;
        ip_emb_w_i8 = std::move(tmp_i8);
        ip_emb_w_scales = std::move(tmp_sc);
        ip_emb_act_scale = sc;
        ip_emb_act_zp = zp;
        ip_emb_dynamic_act = false;
      }
    }
    // FP32 fallback: divide the baked x100 back out of column 109 so
    // rule50>=10 inputs (plane 109 >= 10) match the original FP32 net.
    if (sq109 && has_ip_emb_int8) {
      const size_t n_out = ip_emb_b.size();
      if (n_out != 0 && ip_emb_w.size() == n_out * in_ch && in_ch > 109) {
        for (size_t o = 0; o < n_out; ++o) {
          ip_emb_w[o * in_ch + 109u] /= 100.0f;
        }
      }
    }
  }
  // Wire MLH head INT8 (kind 20, subs 0/1/2 per-layer) when present.
  auto enable_mlh = [&](const pblczero::Weights::Layer& layer,
                        const pblczero::Weights::Int8Site* site,
                        const char* lname, std::vector<int8_t>* out_i8,
                        Vec* out_scales, bool* out_dynamic, float* out_scale,
                        uint8_t* out_zp, bool* out_has) {
    if (site == nullptr) return;
    if (!LayerHasInt8WithScales(layer)) {
      CERR << "WARNING: Disabling INT8 for " << lname
           << " (float weights at INT8 site); running layer in FP32.";
      return;
    }
    std::vector<int8_t> tmp_i8;
    std::vector<float> tmp_scales;
    size_t in_ch = 0;
    TryExtractMatrixInt8(layer, lname, &tmp_i8, &tmp_scales, &in_ch);
    if (SiteHasDynamicAct(*site)) {
      *out_has = true;
      *out_i8 = std::move(tmp_i8);
      *out_scales = std::move(tmp_scales);
      *out_dynamic = true;
      return;
    }
    std::string reason;
    float sc = 0.0f;
    uint8_t zp = 0;
    if (!TryParseActivationSite(*site, in_ch, &sc, &zp, &reason)) {
      CERR << "WARNING: Disabling INT8 for " << lname << " (" << reason
           << "); running layer in FP32.";
      return;
    }
    *out_has = true;
    *out_i8 = std::move(tmp_i8);
    *out_scales = std::move(tmp_scales);
    *out_scale = sc;
    *out_zp = zp;
    *out_dynamic = false;
  };
  enable_mlh(weights.ip_mov_w(), sites.mlh_head[0], "ip_mov_w", &ip_mov_w_i8,
             &ip_mov_w_scales, &ip_mov_dynamic_act, &ip_mov_act_scale,
             &ip_mov_act_zp, &has_ip_mov_int8);
  enable_mlh(weights.ip1_mov_w(), sites.mlh_head[1], "ip1_mov_w",
             &ip1_mov_w_i8, &ip1_mov_w_scales, &ip1_mov_dynamic_act,
             &ip1_mov_act_scale, &ip1_mov_act_zp, &has_ip1_mov_int8);
  enable_mlh(weights.ip2_mov_w(), sites.mlh_head[2], "ip2_mov_w",
             &ip2_mov_w_i8, &ip2_mov_w_scales, &ip2_mov_dynamic_act,
             &ip2_mov_act_scale, &ip2_mov_act_zp, &has_ip2_mov_int8);
}

BaseWeights::SEunit::SEunit(const pblczero::Weights::SEunit& se)
    : w1(LayerAdapter(se.w1()).as_vector()),
      b1(LayerAdapter(se.b1()).as_vector()),
      w2(LayerAdapter(se.w2()).as_vector()),
      b2(LayerAdapter(se.b2()).as_vector()) {}

BaseWeights::Residual::Residual(
    const pblczero::Weights::Residual& residual,
    const pblczero::Weights::Int8Site* conv1_site,
    const pblczero::Weights::Int8Site* conv2_site, int block_idx)
    : conv1(residual.conv1(), conv1_site,
            IndexedBlockName("residual", block_idx, "conv1").c_str()),
      conv2(residual.conv2(), conv2_site,
            IndexedBlockName("residual", block_idx, "conv2").c_str()),
      se(residual.se()),
      has_se(residual.has_se()) {}

BaseWeights::ConvBlock::ConvBlock(const pblczero::Weights::ConvBlock& block,
                                  const pblczero::Weights::Int8Site* site,
                                  const char* name)
    : biases(LayerAdapter(block.biases()).as_vector()),
      bn_gammas(LayerAdapter(block.bn_gammas()).as_vector()),
      bn_betas(LayerAdapter(block.bn_betas()).as_vector()),
      bn_means(LayerAdapter(block.bn_means()).as_vector()),
      bn_stddivs(LayerAdapter(block.bn_stddivs()).as_vector()) {
  if (block.weights().encoding() == pblczero::Weights::Layer::INT8 &&
      (!bn_means.empty() || !bn_stddivs.empty() || !bn_gammas.empty() ||
       !bn_betas.empty())) {
    throw Exception("INT8 ConvBlock weights must have BatchNorm pre-folded.");
  }

  // Legacy trunk-only format: per-layer w_scales on the ConvBlock itself.
  if (block.weights().encoding() == pblczero::Weights::Layer::INT8 &&
      block.has_w_scales()) {
    if (block.act_scale() <= 0.0f || block.act_zp() > 255) {
      throw Exception("Invalid ConvBlock INT8 activation scale or zero-point.");
    }
    w_scales = LayerAdapter(block.w_scales()).as_vector();
    if (biases.size() != w_scales.size()) {
      throw Exception("INT8 ConvBlock bias/scale dimensions mismatch");
    }
    has_int8 = true;
    weights_i8 = LayerAdapter(block.weights()).as_int8_vector();
    act_scale = block.act_scale();
    act_zp = static_cast<uint8_t>(block.act_zp());
    // Populate dequantized FP32 weights so non-INT8 backends stay functional.
    weights = DequantizeInt8RowMajor(weights_i8, w_scales, "conv.weights");
    return;
  }

  const std::string layer_name = name ? name : "conv.weights";
  weights = DecodeLayerWeights(block.weights(), block.biases(), layer_name);
  if (weights.size() == 0) {
    // Empty ConvBlock.
    return;
  }

  if (bn_betas.size() == 0) {
    // Old net without gamma and beta.
    for (auto i = size_t{0}; i < bn_means.size(); i++) {
      bn_betas.emplace_back(0.0f);
      bn_gammas.emplace_back(1.0f);
    }
  }
  if (biases.size() == 0) {
    for (auto i = size_t{0}; i < bn_means.size(); i++) {
      biases.emplace_back(0.0f);
    }
  }

  // Stage 6B: for Winograd F2 sites the proto biases are already BN-folded
  // by the loader (which also applied the FBC delta). The fold below must
  // still run for the (unfolded) FP32 spatial weights kept for fallback,
  // but it must not refold the biases, so stash them for the site branch.
  const bool keep_wino_biases =
      site != nullptr && site->has_flags() &&
      ((site->flags() & kFlagWinogradF2) != 0u) &&
      site->has_winograd_f2_weights();
  const std::vector<float> wino_biases =
      keep_wino_biases ? biases : std::vector<float>();

  if (bn_means.size() == 0) {
    // No batch norm. Still parse the INT8 site below.
  } else {
    // Fold batch norm into weights and biases.
    // Variance to gamma.
    for (auto i = size_t{0}; i < bn_stddivs.size(); i++) {
      bn_gammas[i] *= 1.0f / std::sqrt(bn_stddivs[i] + kEpsilon);
      bn_means[i] -= biases[i];
    }

    auto outputs = biases.size();

    // We can treat the [inputs, filter_size, filter_size] dimensions as one.
    auto inputs = weights.size() / outputs;

    for (auto o = size_t{0}; o < outputs; o++) {
      for (auto c = size_t{0}; c < inputs; c++) {
        weights[o * inputs + c] *= bn_gammas[o];
      }

      biases[o] = -bn_gammas[o] * bn_means[o] + bn_betas[o];
    }

    // Batch norm weights are not needed anymore.
    bn_stddivs.clear();
    bn_means.clear();
    bn_betas.clear();
    bn_gammas.clear();
  }

  // Stage 6B: Winograd F(2x2,3x3) dynamic INT8 trunk conv. U_q + scales come
  // from the site record; FP32 spatial weights stay valid for fallback.
  if (site != nullptr && site->has_flags() &&
      ((site->flags() & kFlagWinogradF2) != 0u)) {
    // The fold above refolded the already-folded proto biases (with FBC
    // delta); restore the loader's values (see the keep_wino_biases stash).
    // This also keeps the FP32 fallback below numerically valid.
    if (!wino_biases.empty()) biases = wino_biases;
    if (!site->has_winograd_f2_weights()) {
      CERR << "WARNING: Disabling Winograd INT8 for " << name
           << " (site lacks winograd_f2_weights); running layer in FP32.";
      return;
    }
    const auto& wl = site->winograd_f2_weights();
    if (wl.encoding() != pblczero::Weights::Layer::INT8 ||
        wl.scales_size() == 0 || (wl.scales_size() % 16) != 0) {
      CERR << "WARNING: Disabling Winograd INT8 for " << name
           << " (malformed winograd_f2_weights); running layer in FP32.";
      return;
    }
    const size_t w_out = biases.empty() ? 0 : biases.size();
    const size_t w_row = weights.empty() || w_out == 0
                             ? 0
                             : weights.size() / w_out;
    if (w_out == 0 || w_row < 9 || w_row % 9 != 0 ||
        static_cast<size_t>(wl.scales_size()) != 16 * w_out) {
      CERR << "WARNING: Disabling Winograd INT8 for " << name
           << " (winograd scales/channel mismatch); running layer in FP32.";
      return;
    }
    const size_t w_in = w_row / 9;
    if (LayerAdapter(wl).size() != 16 * w_out * w_in) {
      CERR << "WARNING: Disabling Winograd INT8 for " << name
           << " (winograd weight size mismatch); running layer in FP32.";
      return;
    }
    has_int8 = true;
    weights_i8 = LayerAdapter(wl, name).as_int8_vector();
    w_scales.assign(wl.scales().begin(), wl.scales().end());
    dynamic_act = true;
    winograd_f2 = true;
    return;
  }

  if (site == nullptr || !LayerHasInt8WithScales(block.weights())) {
    if (site != nullptr) {
      const char* warn_name = name ? name : "conv";
      CERR << "WARNING: Disabling INT8 for " << warn_name
           << " (float weights at INT8 site are not supported by this backend "
              "yet); running layer in FP32.";
    }
    return;
  }

  const size_t out_channels = block.weights().scales_size();
  if (out_channels == 0) return;
  if (biases.size() != out_channels) {
    throw Exception("INT8 ConvBlock bias/scale dimensions mismatch");
  }
  const size_t row_size = weights.size() / out_channels;
  if (row_size < 9 || row_size % 9 != 0) {
    const char* warn_name = name ? name : "conv";
    CERR << "WARNING: Disabling INT8 for " << warn_name
         << " (conv row size not divisible by 9); running layer in FP32.";
    return;
  }
  const size_t in_channels = row_size / 9;
  const char* safe_name = name ? name : "conv";
  const std::string safe_layer = layer_name;
  if (SiteHasDynamicAct(*site)) {
    has_int8 = true;
    weights_i8 = LayerAdapter(block.weights(), safe_name).as_int8_vector();
    w_scales = std::vector<float>(block.weights().scales().begin(),
                                  block.weights().scales().end());
    dynamic_act = true;
    return;
  }
  std::string reason;
  float candidate_scale = 0.0f;
  uint8_t candidate_zp = 0;
  if (!TryParseActivationSite(*site, in_channels, &candidate_scale,
                              &candidate_zp, &reason)) {
    CERR << "WARNING: Disabling INT8 for " << safe_name << " (" << reason
         << "); running layer in FP32.";
    return;
  }

  has_int8 = true;
  weights_i8 =
      LayerAdapter(block.weights(), safe_layer.c_str()).as_int8_vector();
  w_scales = std::vector<float>(block.weights().scales().begin(),
                                block.weights().scales().end());
  act_scale = candidate_scale;
  act_zp = candidate_zp;
  dynamic_act = false;
}

BaseWeights::MHA::MHA(const pblczero::Weights::MHA& mha,
                      const pblczero::Weights::Int8Site* attn_in_site,
                      const pblczero::Weights::Int8Site* attn_out_site,
                      const pblczero::Weights::Int8Site* smolgen_compress_site,
                      const pblczero::Weights::Int8Site* smolgen_dense1_site,
                      const pblczero::Weights::Int8Site* smolgen_dense2_site,
                      const char* name)
    : q_b(LayerAdapter(mha.q_b()).as_vector()),
      k_b(LayerAdapter(mha.k_b()).as_vector()),
      v_b(LayerAdapter(mha.v_b()).as_vector()),
      dense_b(LayerAdapter(mha.dense_b()).as_vector()),
      smolgen(Smolgen(mha.smolgen(), smolgen_compress_site,
                      smolgen_dense1_site, smolgen_dense2_site,
                      name ? name : "mha")),
      has_smolgen(mha.has_smolgen()) {
  const char* safe_name = name ? name : "mha";
  const std::string base(safe_name);
  if (mha.has_rpe_q() || mha.has_rpe_k() || mha.has_rpe_v()) {
    throw Exception("RPE weights file not supported.");
  }

  // Legacy trunk-only format: per-layer w_scales on the MHA itself.
  // Kept for repo-specific backends; also populates Stage-3 split gates.
  const bool legacy_int8 =
      mha.q_w().encoding() == pblczero::Weights::Layer::INT8 &&
      mha.k_w().encoding() == pblczero::Weights::Layer::INT8 &&
      mha.v_w().encoding() == pblczero::Weights::Layer::INT8 &&
      mha.dense_w().encoding() == pblczero::Weights::Layer::INT8 &&
      mha.has_q_w_scales() && mha.has_k_w_scales() &&
      mha.has_v_w_scales() && mha.has_dense_w_scales();
  if (legacy_int8) {
    if (mha.qkv_act_scale() <= 0.0f || mha.dense_act_scale() <= 0.0f ||
        mha.qkv_act_zp() > 255 || mha.dense_act_zp() > 255) {
      throw Exception("Invalid MHA INT8 activation scale or zero-point.");
    }
    has_int8 = true;
    has_qkv_int8 = true;
    has_dense_int8 = true;
    q_w_i8 = LayerAdapter(mha.q_w()).as_int8_vector();
    k_w_i8 = LayerAdapter(mha.k_w()).as_int8_vector();
    v_w_i8 = LayerAdapter(mha.v_w()).as_int8_vector();
    dense_w_i8 = LayerAdapter(mha.dense_w()).as_int8_vector();
    q_w_scales = LayerAdapter(mha.q_w_scales()).as_vector();
    k_w_scales = LayerAdapter(mha.k_w_scales()).as_vector();
    v_w_scales = LayerAdapter(mha.v_w_scales()).as_vector();
    dense_w_scales = LayerAdapter(mha.dense_w_scales()).as_vector();
    qkv_act_scale = mha.qkv_act_scale();
    qkv_act_zp = static_cast<uint8_t>(mha.qkv_act_zp());
    dense_act_scale = mha.dense_act_scale();
    dense_act_zp = static_cast<uint8_t>(mha.dense_act_zp());
    qkv_dynamic_act = false;
    dense_dynamic_act = false;
    // Also populate dequantized FP32 vectors so non-INT8 backends stay functional.
    q_w = DequantizeInt8RowMajor(q_w_i8, q_w_scales, "mha.q_w");
    k_w = DequantizeInt8RowMajor(k_w_i8, k_w_scales, "mha.k_w");
    v_w = DequantizeInt8RowMajor(v_w_i8, v_w_scales, "mha.v_w");
    dense_w = DequantizeInt8RowMajor(dense_w_i8, dense_w_scales, "mha.dense_w");
    return;
  }

  q_w = DecodeLayerWeights(mha.q_w(), mha.q_b(), base + ".q_w");
  k_w = DecodeLayerWeights(mha.k_w(), mha.k_b(), base + ".k_w");
  v_w = DecodeLayerWeights(mha.v_w(), mha.v_b(), base + ".v_w");
  dense_w = DecodeLayerWeights(mha.dense_w(), mha.dense_b(), base + ".dense_w");

  bool qkv_ok = false;
  if (attn_in_site != nullptr) {
    if (!LayerHasInt8WithScales(mha.q_w()) ||
        !LayerHasInt8WithScales(mha.k_w()) ||
        !LayerHasInt8WithScales(mha.v_w())) {
      CERR << "WARNING: Disabling INT8 for " << safe_name
           << ".qkv (float weights at INT8 site are not supported by this "
              "backend yet); running layer in FP32.";
    } else {
      std::vector<int8_t> q_i8, k_i8, v_i8;
      std::vector<float> q_scales, k_scales, v_scales;
      size_t q_in = 0, k_in = 0, v_in = 0;
      // Keep both: SYCL 4-arg validated extract plus QCALv2 named extract.
      // Use the validated 4-arg form; fall back to named form for diagnostics.
      const bool q_ok =
          TryExtractMatrixInt8(mha.q_w(), &q_i8, &q_scales, &q_in);
      const bool k_ok =
          TryExtractMatrixInt8(mha.k_w(), &k_i8, &k_scales, &k_in);
      const bool v_ok =
          TryExtractMatrixInt8(mha.v_w(), &v_i8, &v_scales, &v_in);
      if (!q_ok || !k_ok || !v_ok) {
        TryExtractMatrixInt8(mha.q_w(), "mha.q_w", &q_i8, &q_scales, &q_in);
        TryExtractMatrixInt8(mha.k_w(), "mha.k_w", &k_i8, &k_scales, &k_in);
        TryExtractMatrixInt8(mha.v_w(), "mha.v_w", &v_i8, &v_scales, &v_in);
      }
      std::string reason;
      float qkv_scale = 0.0f;
      uint8_t qkv_zp = 0;
      const bool qkv_dynamic = SiteHasDynamicAct(*attn_in_site);
      if (q_in != k_in || q_in != v_in) {
        CERR << "WARNING: Disabling INT8 for " << safe_name
             << ".qkv (mismatched Q/K/V input dimensions); running layer in "
                "FP32.";
      } else if (qkv_dynamic) {
        has_qkv_int8 = true;
        q_w_i8 = std::move(q_i8);
        k_w_i8 = std::move(k_i8);
        v_w_i8 = std::move(v_i8);
        q_w_scales = std::move(q_scales);
        k_w_scales = std::move(k_scales);
        v_w_scales = std::move(v_scales);
        qkv_dynamic_act = true;
        qkv_ok = true;
      } else if (!TryParseActivationSite(*attn_in_site, q_in, &qkv_scale,
                                         &qkv_zp, &reason)) {
        CERR << "WARNING: Disabling INT8 for " << safe_name << ".qkv ("
             << reason << "); running layer in FP32.";
      } else {
        has_qkv_int8 = true;
        q_w_i8 = std::move(q_i8);
        k_w_i8 = std::move(k_i8);
        v_w_i8 = std::move(v_i8);
        q_w_scales = std::move(q_scales);
        k_w_scales = std::move(k_scales);
        v_w_scales = std::move(v_scales);
        qkv_act_scale = qkv_scale;
        qkv_act_zp = qkv_zp;
        qkv_dynamic_act = false;
        qkv_ok = true;
      }
      // Also support the legacy SYCL static parse without reason.
      if (!qkv_ok && !has_qkv_int8) {
        float scale = 0.0f;
        uint8_t zp = 0;
        if (q_in == k_in && q_in == v_in && q_ok && k_ok && v_ok &&
            TryParseActivationSite(*attn_in_site, q_in, &scale, &zp)) {
          // Repopulate via validated path if the reason-string path missed
          // due to stale scales; keeps both sides.
          TryExtractMatrixInt8(mha.q_w(), &q_i8, &q_scales, &q_in);
          TryExtractMatrixInt8(mha.k_w(), &k_i8, &k_scales, &k_in);
          TryExtractMatrixInt8(mha.v_w(), &v_i8, &v_scales, &v_in);
          has_qkv_int8 = true;
          q_w_i8 = std::move(q_i8);
          k_w_i8 = std::move(k_i8);
          v_w_i8 = std::move(v_i8);
          q_w_scales = std::move(q_scales);
          k_w_scales = std::move(k_scales);
          v_w_scales = std::move(v_scales);
          qkv_act_scale = scale;
          qkv_act_zp = zp;
          qkv_dynamic_act = false;
          qkv_ok = true;
        }
      }
    }
  }

  bool dense_ok = false;
  if (attn_out_site != nullptr) {
    if (!LayerHasInt8WithScales(mha.dense_w())) {
      CERR << "WARNING: Disabling INT8 for " << safe_name
           << ".dense (float weights at INT8 site are not supported by this "
              "backend yet); running layer in FP32.";
    } else {
      std::vector<int8_t> d_i8;
      std::vector<float> d_scales;
      size_t d_in = 0;
      TryExtractMatrixInt8(mha.dense_w(), "mha.dense_w", &d_i8, &d_scales,
                           &d_in);
      std::string reason;
      float d_scale = 0.0f;
      uint8_t d_zp = 0;
      if (SiteHasDynamicAct(*attn_out_site)) {
        has_dense_int8 = true;
        dense_w_i8 = std::move(d_i8);
        dense_w_scales = std::move(d_scales);
        dense_dynamic_act = true;
        dense_ok = true;
      } else if (!TryParseActivationSite(*attn_out_site, d_in, &d_scale, &d_zp,
                                         &reason)) {
        CERR << "WARNING: Disabling INT8 for " << safe_name << ".dense ("
             << reason << "); running layer in FP32.";
      } else {
        has_dense_int8 = true;
        dense_w_i8 = std::move(d_i8);
        dense_w_scales = std::move(d_scales);
        dense_act_scale = d_scale;
        dense_act_zp = d_zp;
        dense_dynamic_act = false;
        dense_ok = true;
      }
      if (!dense_ok) {
        float scale = 0.0f;
        uint8_t zp = 0;
        std::vector<int8_t> d2_i8;
        std::vector<float> d2_scales;
        size_t d2_in = 0;
        if (TryExtractMatrixInt8(mha.dense_w(), &d2_i8, &d2_scales, &d2_in) &&
            TryParseActivationSite(*attn_out_site, d2_in, &scale, &zp)) {
          has_dense_int8 = true;
          dense_w_i8 = std::move(d2_i8);
          dense_w_scales = std::move(d2_scales);
          dense_act_scale = scale;
          dense_act_zp = zp;
          dense_dynamic_act = false;
          dense_ok = true;
        }
      }
    }
  }

  // The SYCL static path consumes all four projections together.
  // Keep both gates: unified has_int8 plus per-site split gates.
  has_int8 = qkv_ok && dense_ok;
  if (has_qkv_int8 && has_dense_int8) has_int8 = true;
}

BaseWeights::FFN::FFN(const pblczero::Weights::FFN& ffn,
                      const pblczero::Weights::Int8Site* ffn_in_site,
                      const pblczero::Weights::Int8Site* ffn_mid_site,
                      const char* name)
    : dense1_b(LayerAdapter(ffn.dense1_b()).as_vector()),
      dense2_b(LayerAdapter(ffn.dense2_b()).as_vector()) {
  const char* safe_name = name ? name : "ffn";
  const std::string base(safe_name);
  // Legacy trunk-only format: per-layer w_scales on the FFN itself.
  // Kept for repo-specific backends; also populates Stage-3 split gates.
  const bool legacy_int8 =
      ffn.dense1_w().encoding() == pblczero::Weights::Layer::INT8 &&
      ffn.dense2_w().encoding() == pblczero::Weights::Layer::INT8 &&
      ffn.has_dense1_w_scales() && ffn.has_dense2_w_scales();
  if (legacy_int8) {
    if (ffn.dense1_act_scale() <= 0.0f || ffn.dense2_act_scale() <= 0.0f ||
        ffn.dense1_act_zp() > 255 || ffn.dense2_act_zp() > 255) {
      throw Exception("Invalid FFN INT8 activation scale or zero-point.");
    }
    has_int8 = true;
    has_dense1_int8 = true;
    has_dense2_int8 = true;
    dense1_w_i8 = LayerAdapter(ffn.dense1_w()).as_int8_vector();
    dense2_w_i8 = LayerAdapter(ffn.dense2_w()).as_int8_vector();
    dense1_w_scales = LayerAdapter(ffn.dense1_w_scales()).as_vector();
    dense2_w_scales = LayerAdapter(ffn.dense2_w_scales()).as_vector();
    dense1_act_scale = ffn.dense1_act_scale();
    dense1_act_zp = static_cast<uint8_t>(ffn.dense1_act_zp());
    dense2_act_scale = ffn.dense2_act_scale();
    dense2_act_zp = static_cast<uint8_t>(ffn.dense2_act_zp());
    dense1_dynamic_act = false;
    dense2_dynamic_act = false;
    dense1_w =
        DequantizeInt8RowMajor(dense1_w_i8, dense1_w_scales, "ffn.dense1_w");
    dense2_w =
        DequantizeInt8RowMajor(dense2_w_i8, dense2_w_scales, "ffn.dense2_w");
    return;
  }

  dense1_w = DecodeLayerWeights(ffn.dense1_w(), ffn.dense1_b(), base + ".dense1_w");
  dense2_w = DecodeLayerWeights(ffn.dense2_w(), ffn.dense2_b(), base + ".dense2_w");

  bool dense1_ok = false;
  if (ffn_in_site != nullptr) {
    if (!LayerHasInt8WithScales(ffn.dense1_w())) {
      CERR << "WARNING: Disabling INT8 for " << safe_name
           << ".dense1 (float weights at INT8 site are not supported by this "
              "backend yet); running layer in FP32.";
    } else {
      std::vector<int8_t> d1_i8;
      std::vector<float> d1_scales;
      size_t d1_in = 0;
      // Keep both extract forms.
      const bool v_ok =
          TryExtractMatrixInt8(ffn.dense1_w(), &d1_i8, &d1_scales, &d1_in);
      if (!v_ok) {
        TryExtractMatrixInt8(ffn.dense1_w(), "ffn.dense1_w", &d1_i8, &d1_scales,
                             &d1_in);
      }
      std::string reason;
      float d1_scale = 0.0f;
      uint8_t d1_zp = 0;
      if (SiteHasDynamicAct(*ffn_in_site)) {
        has_dense1_int8 = true;
        dense1_w_i8 = std::move(d1_i8);
        dense1_w_scales = std::move(d1_scales);
        dense1_dynamic_act = true;
        dense1_ok = true;
      } else if (!TryParseActivationSite(*ffn_in_site, d1_in, &d1_scale, &d1_zp,
                                         &reason)) {
        CERR << "WARNING: Disabling INT8 for " << safe_name << ".dense1 ("
             << reason << "); running layer in FP32.";
      } else {
        has_dense1_int8 = true;
        dense1_w_i8 = std::move(d1_i8);
        dense1_w_scales = std::move(d1_scales);
        dense1_act_scale = d1_scale;
        dense1_act_zp = d1_zp;
        dense1_dynamic_act = false;
        dense1_ok = true;
      }
      if (!dense1_ok) {
        float scale = 0.0f;
        uint8_t zp = 0;
        std::vector<int8_t> t_i8;
        std::vector<float> t_sc;
        size_t t_in = 0;
        if (TryExtractMatrixInt8(ffn.dense1_w(), &t_i8, &t_sc, &t_in) &&
            TryParseActivationSite(*ffn_in_site, t_in, &scale, &zp)) {
          has_dense1_int8 = true;
          dense1_w_i8 = std::move(t_i8);
          dense1_w_scales = std::move(t_sc);
          dense1_act_scale = scale;
          dense1_act_zp = zp;
          dense1_dynamic_act = false;
          dense1_ok = true;
        }
      }
    }
  }

  bool dense2_ok = false;
  if (ffn_mid_site != nullptr) {
    if (!LayerHasInt8WithScales(ffn.dense2_w())) {
      CERR << "WARNING: Disabling INT8 for " << safe_name
           << ".dense2 (float weights at INT8 site are not supported by this "
              "backend yet); running layer in FP32.";
    } else {
      std::vector<int8_t> d2_i8;
      std::vector<float> d2_scales;
      size_t d2_in = 0;
      const bool v_ok =
          TryExtractMatrixInt8(ffn.dense2_w(), &d2_i8, &d2_scales, &d2_in);
      if (!v_ok) {
        TryExtractMatrixInt8(ffn.dense2_w(), "ffn.dense2_w", &d2_i8, &d2_scales,
                             &d2_in);
      }
      std::string reason;
      float d2_scale = 0.0f;
      uint8_t d2_zp = 0;
      if (SiteHasDynamicAct(*ffn_mid_site)) {
        has_dense2_int8 = true;
        dense2_w_i8 = std::move(d2_i8);
        dense2_w_scales = std::move(d2_scales);
        dense2_dynamic_act = true;
        dense2_ok = true;
      } else if (!TryParseActivationSite(*ffn_mid_site, d2_in, &d2_scale, &d2_zp,
                                         &reason)) {
        CERR << "WARNING: Disabling INT8 for " << safe_name << ".dense2 ("
             << reason << "); running layer in FP32.";
      } else {
        has_dense2_int8 = true;
        dense2_w_i8 = std::move(d2_i8);
        dense2_w_scales = std::move(d2_scales);
        dense2_act_scale = d2_scale;
        dense2_act_zp = d2_zp;
        dense2_dynamic_act = false;
        dense2_ok = true;
      }
      if (!dense2_ok) {
        float scale = 0.0f;
        uint8_t zp = 0;
        std::vector<int8_t> t_i8;
        std::vector<float> t_sc;
        size_t t_in = 0;
        if (TryExtractMatrixInt8(ffn.dense2_w(), &t_i8, &t_sc, &t_in) &&
            TryParseActivationSite(*ffn_mid_site, t_in, &scale, &zp)) {
          has_dense2_int8 = true;
          dense2_w_i8 = std::move(t_i8);
          dense2_w_scales = std::move(t_sc);
          dense2_act_scale = scale;
          dense2_act_zp = zp;
          dense2_dynamic_act = false;
          dense2_ok = true;
        }
      }
    }
  }

  // The SYCL static path consumes both FFN projections together.
  // Keep both gates.
  has_int8 = dense1_ok && dense2_ok;
  if (has_dense1_int8 && has_dense2_int8) has_int8 = true;
}

BaseWeights::EncoderLayer::EncoderLayer(
    const pblczero::Weights::EncoderLayer& encoder,
    const pblczero::Weights::Int8Site* attn_in_site,
    const pblczero::Weights::Int8Site* attn_out_site,
    const pblczero::Weights::Int8Site* ffn_in_site,
    const pblczero::Weights::Int8Site* ffn_mid_site,
    const pblczero::Weights::Int8Site* smolgen_compress_site,
    const pblczero::Weights::Int8Site* smolgen_dense1_site,
    const pblczero::Weights::Int8Site* smolgen_dense2_site, int block_idx)
    : mha(encoder.mha(), attn_in_site, attn_out_site, smolgen_compress_site,
          smolgen_dense1_site, smolgen_dense2_site,
          IndexedBlockName("encoder", block_idx, "mha").c_str()),
      ln1_gammas(LayerAdapter(encoder.ln1_gammas()).as_vector()),
      ln1_betas(LayerAdapter(encoder.ln1_betas()).as_vector()),
      ffn(FFN(encoder.ffn(), ffn_in_site, ffn_mid_site,
              IndexedBlockName("encoder", block_idx, "ffn").c_str())),
      ln2_gammas(LayerAdapter(encoder.ln2_gammas()).as_vector()),
      ln2_betas(LayerAdapter(encoder.ln2_betas()).as_vector()) {}

BaseWeights::Smolgen::Smolgen(
    const pblczero::Weights::Smolgen& smolgen,
    const pblczero::Weights::Int8Site* compress_site,
    const pblczero::Weights::Int8Site* dense1_site,
    const pblczero::Weights::Int8Site* dense2_site, const char* name)
    : compress(LayerAdapter(smolgen.compress()).as_vector()),
      dense1_w(LayerAdapter(smolgen.dense1_w()).as_vector()),
      dense1_b(LayerAdapter(smolgen.dense1_b()).as_vector()),
      ln1_gammas(LayerAdapter(smolgen.ln1_gammas()).as_vector()),
      ln1_betas(LayerAdapter(smolgen.ln1_betas()).as_vector()),
      dense2_w(LayerAdapter(smolgen.dense2_w()).as_vector()),
      dense2_b(LayerAdapter(smolgen.dense2_b()).as_vector()),
      ln2_gammas(LayerAdapter(smolgen.ln2_gammas()).as_vector()),
      ln2_betas(LayerAdapter(smolgen.ln2_betas()).as_vector()) {
  auto enable_mat = [](const pblczero::Weights::Layer& layer,
                        const pblczero::Weights::Int8Site* site,
                        const char* lname, std::vector<int8_t>* out_i8,
                        Vec* out_scales, bool* out_dynamic,
                        float* out_scale, uint8_t* out_zp, bool* out_has) {
    if (site == nullptr) return;
    if (!LayerHasInt8WithScales(layer)) {
      CERR << "WARNING: Disabling INT8 for " << lname
           << " (float weights at INT8 site are not supported by this backend "
              "yet); running layer in FP32.";
      return;
    }
    std::vector<int8_t> tmp_i8;
    std::vector<float> tmp_scales;
    size_t in_ch = 0;
    TryExtractMatrixInt8(layer, lname, &tmp_i8, &tmp_scales, &in_ch);
    if (SiteHasDynamicAct(*site)) {
      *out_has = true;
      *out_i8 = std::move(tmp_i8);
      *out_scales = std::move(tmp_scales);
      *out_dynamic = true;
      return;
    }
    std::string reason;
    float sc = 0.0f;
    uint8_t zp = 0;
    if (!TryParseActivationSite(*site, in_ch, &sc, &zp, &reason)) {
      CERR << "WARNING: Disabling INT8 for " << lname << " (" << reason
           << "); running layer in FP32.";
      return;
    }
    *out_has = true;
    *out_i8 = std::move(tmp_i8);
    *out_scales = std::move(tmp_scales);
    *out_scale = sc;
    *out_zp = zp;
    *out_dynamic = false;
  };
  std::string base(name ? name : "smolgen");
  enable_mat(smolgen.compress(), compress_site, (base + ".compress").c_str(),
             &compress_i8, &compress_scales, &compress_dynamic_act,
             &compress_act_scale, &compress_act_zp, &has_compress_int8);
  enable_mat(smolgen.dense1_w(), dense1_site, (base + ".dense1_w").c_str(),
             &dense1_w_i8, &dense1_w_scales, &dense1_dynamic_act,
             &dense1_act_scale, &dense1_act_zp, &has_dense1_int8);
  enable_mat(smolgen.dense2_w(), dense2_site, (base + ".dense2_w").c_str(),
             &dense2_w_i8, &dense2_w_scales, &dense2_dynamic_act,
             &dense2_act_scale, &dense2_act_zp, &has_dense2_int8);
}

MultiHeadWeights::PolicyHead::PolicyHead(
    const pblczero::Weights::PolicyHead& policyhead, Vec& w, Vec& b)
    : _ip_pol_w(LayerAdapter(policyhead.ip_pol_w()).as_vector()),
      _ip_pol_b(LayerAdapter(policyhead.ip_pol_b()).as_vector()),
      ip_pol_w(_ip_pol_w.empty() ? w : _ip_pol_w),
      ip_pol_b(_ip_pol_b.empty() ? b : _ip_pol_b),
      policy1(policyhead.policy1()),
      policy(policyhead.policy()),
      ip2_pol_w(LayerAdapter(policyhead.ip2_pol_w()).as_vector()),
      ip2_pol_b(LayerAdapter(policyhead.ip2_pol_b()).as_vector()),
      ip3_pol_w(LayerAdapter(policyhead.ip3_pol_w()).as_vector()),
      ip3_pol_b(LayerAdapter(policyhead.ip3_pol_b()).as_vector()),
      ip4_pol_w(LayerAdapter(policyhead.ip4_pol_w()).as_vector()) {
  pol_encoder_head_count = policyhead.pol_headcount();
  for (const auto& enc : policyhead.pol_encoder()) {
    pol_encoder.emplace_back(enc);
  }
}

MultiHeadWeights::ValueHead::ValueHead(
    const pblczero::Weights::ValueHead& valuehead)
    : value(valuehead.value()),
      ip_val_w(LayerAdapter(valuehead.ip_val_w()).as_vector()),
      ip_val_b(LayerAdapter(valuehead.ip_val_b()).as_vector()),
      ip1_val_w(LayerAdapter(valuehead.ip1_val_w()).as_vector()),
      ip1_val_b(LayerAdapter(valuehead.ip1_val_b()).as_vector()),
      ip2_val_w(LayerAdapter(valuehead.ip2_val_w()).as_vector()),
      ip2_val_b(LayerAdapter(valuehead.ip2_val_b()).as_vector()),
      ip_val_err_w(LayerAdapter(valuehead.ip_val_err_w()).as_vector()),
      ip_val_err_b(LayerAdapter(valuehead.ip_val_err_b()).as_vector()) {}

namespace {
void TryEnableAttnPolInt8(const pblczero::Weights& weights,
                          const IndexedInt8Sites& sites, const char* owner,
                          bool* has_attn, std::vector<int8_t>* ip_i8,
                          std::vector<int8_t>* ip2_i8,
                          std::vector<int8_t>* ip3_i8,
                          std::vector<int8_t>* ip4_i8, BaseWeights::Vec* ip_sc,
                          BaseWeights::Vec* ip2_sc, BaseWeights::Vec* ip3_sc,
                          BaseWeights::Vec* ip4_sc, bool* dyn, float* sc,
                          uint8_t* zp) {
  const auto* emb_site = sites.attn_pol_emb;
  const auto* qk_site = sites.attn_pol_qk;
  const pblczero::Weights::Int8Site* site =
      (emb_site != nullptr ? emb_site : qk_site);
  if (site == nullptr) return;
  // Require all present weight layers to be INT8; otherwise fall back.
  bool any_int8 = LayerHasInt8WithScales(weights.ip_pol_w()) ||
                  LayerHasInt8WithScales(weights.ip2_pol_w()) ||
                  LayerHasInt8WithScales(weights.ip3_pol_w()) ||
                  LayerHasInt8WithScales(weights.ip4_pol_w());
  if (!any_int8) return;
  auto get_scales = [](const pblczero::Weights::Layer& l) {
    return l.scales();
  };
  // Populate per-layer i8/scales for layers that are INT8; leave others empty.
  if (LayerHasInt8WithScales(weights.ip_pol_w())) {
    size_t in_ch = 0;
    TryExtractMatrixInt8(weights.ip_pol_w(), "ip_pol_w", ip_i8, ip_sc, &in_ch);
    (void)get_scales;
  }
  if (LayerHasInt8WithScales(weights.ip2_pol_w())) {
    size_t in_ch = 0;
    std::vector<int8_t> t8;
    BaseWeights::Vec tsc;
    TryExtractMatrixInt8(weights.ip2_pol_w(), "ip2_pol_w", &t8, &tsc, &in_ch);
    *ip2_i8 = std::move(t8);
    *ip2_sc = std::move(tsc);
  }
  if (LayerHasInt8WithScales(weights.ip3_pol_w())) {
    size_t in_ch = 0;
    std::vector<int8_t> t8;
    BaseWeights::Vec tsc;
    TryExtractMatrixInt8(weights.ip3_pol_w(), "ip3_pol_w", &t8, &tsc, &in_ch);
    *ip3_i8 = std::move(t8);
    *ip3_sc = std::move(tsc);
  }
  if (LayerHasInt8WithScales(weights.ip4_pol_w())) {
    size_t in_ch = 0;
    std::vector<int8_t> t8;
    BaseWeights::Vec tsc;
    TryExtractMatrixInt8(weights.ip4_pol_w(), "ip4_pol_w", &t8, &tsc, &in_ch);
    *ip4_i8 = std::move(t8);
    *ip4_sc = std::move(tsc);
  }
  size_t in_ch = 0;
  if (LayerHasInt8WithScales(weights.ip_pol_w())) {
    TryExtractMatrixInt8(weights.ip_pol_w(), "ip_pol_w", ip_i8, ip_sc, &in_ch);
  } else if (LayerHasInt8WithScales(weights.ip2_pol_w())) {
    TryExtractMatrixInt8(weights.ip2_pol_w(), "ip2_pol_w", ip_i8, ip_sc,
                         &in_ch);
  } else {
    return;
  }
  if (SiteHasDynamicAct(*site)) {
    *has_attn = true;
    *dyn = true;
    return;
  }
  std::string reason;
  float csc = 0.0f;
  uint8_t czp = 0;
  if (!TryParseActivationSite(*site, in_ch, &csc, &czp, &reason)) {
    CERR << "WARNING: Disabling INT8 for " << owner << ".attn_pol (" << reason
         << "); running layer in FP32.";
    ip_i8->clear();
    ip2_i8->clear();
    ip3_i8->clear();
    ip4_i8->clear();
    return;
  }
  *has_attn = true;
  *dyn = false;
  *sc = csc;
  *zp = czp;
}
}  // namespace

LegacyWeights::LegacyWeights(const pblczero::Weights& weights)
    : BaseWeights(weights),
      policy1(weights.policy1()),
      policy(weights.policy()),
      ip_pol_w(LayerAdapter(weights.ip_pol_w()).as_vector()),
      ip_pol_b(LayerAdapter(weights.ip_pol_b()).as_vector()),
      ip2_pol_w(LayerAdapter(weights.ip2_pol_w()).as_vector()),
      ip2_pol_b(LayerAdapter(weights.ip2_pol_b()).as_vector()),
      ip3_pol_w(LayerAdapter(weights.ip3_pol_w()).as_vector()),
      ip3_pol_b(LayerAdapter(weights.ip3_pol_b()).as_vector()),
      ip4_pol_w(LayerAdapter(weights.ip4_pol_w()).as_vector()),
      value(weights.value()),
      ip_val_w(LayerAdapter(weights.ip_val_w()).as_vector()),
      ip_val_b(LayerAdapter(weights.ip_val_b()).as_vector()),
      ip1_val_w(LayerAdapter(weights.ip1_val_w()).as_vector()),
      ip1_val_b(LayerAdapter(weights.ip1_val_b()).as_vector()),
      ip2_val_w(LayerAdapter(weights.ip2_val_w()).as_vector()),
      ip2_val_b(LayerAdapter(weights.ip2_val_b()).as_vector()) {
  pol_encoder_head_count = weights.pol_headcount();
  for (const auto& enc : weights.pol_encoder()) {
    pol_encoder.emplace_back(enc);
  }
  const IndexedInt8Sites lsites = IndexInt8Sites(weights, true);
  if (lsites.policy_conv1 != nullptr &&
      LayerAdapter(weights.policy1().weights()).size() != 0) {
    policy1 = ConvBlock(weights.policy1(), lsites.policy_conv1, "policy1");
  }
  if (lsites.policy_conv2 != nullptr &&
      LayerAdapter(weights.policy().weights()).size() != 0) {
    policy = ConvBlock(weights.policy(), lsites.policy_conv2, "policy");
  }
  if (lsites.value_head[0] != nullptr &&
      LayerAdapter(weights.value().weights()).size() != 0) {
    value = ConvBlock(weights.value(), lsites.value_head[0], "value");
  }
  TryEnableAttnPolInt8(weights, lsites, "legacy", &has_attn_pol_int8,
                       &ip_pol_w_i8, &ip2_pol_w_i8, &ip3_pol_w_i8,
                       &ip4_pol_w_i8, &ip_pol_w_scales, &ip2_pol_w_scales,
                       &ip3_pol_w_scales, &ip4_pol_w_scales,
                       &attn_pol_dynamic_act, &attn_pol_act_scale,
                       &attn_pol_act_zp);
  // Dedicated promo flag mirrors the shared site when ip4 itself is INT8.
  if (has_attn_pol_int8 && LayerHasInt8WithScales(weights.ip4_pol_w())) {
    has_ip4_pol_int8 = true;
    ip4_pol_dynamic_act = attn_pol_dynamic_act;
    ip4_pol_act_scale = attn_pol_act_scale;
    ip4_pol_act_zp = attn_pol_act_zp;
  }
  // Wire value head INT8 (kind 19, subs 0/1/2 per-layer).
  auto enable_val = [&](const pblczero::Weights::Layer& layer,
                        const pblczero::Weights::Int8Site* site,
                        const char* lname, std::vector<int8_t>* out_i8,
                        Vec* out_scales, bool* out_dynamic, float* out_scale,
                        uint8_t* out_zp, bool* out_has) {
    if (site == nullptr) return;
    if (!LayerHasInt8WithScales(layer)) return;
    std::vector<int8_t> tmp_i8;
    std::vector<float> tmp_scales;
    size_t in_ch = 0;
    TryExtractMatrixInt8(layer, lname, &tmp_i8, &tmp_scales, &in_ch);
    if (SiteHasDynamicAct(*site)) {
      *out_has = true;
      *out_i8 = std::move(tmp_i8);
      *out_scales = std::move(tmp_scales);
      *out_dynamic = true;
      return;
    }
    std::string reason;
    float sc = 0.0f;
    uint8_t zp = 0;
    if (!TryParseActivationSite(*site, in_ch, &sc, &zp, &reason)) {
      CERR << "WARNING: Disabling INT8 for " << lname << " (" << reason
           << "); running layer in FP32.";
      return;
    }
    *out_has = true;
    *out_i8 = std::move(tmp_i8);
    *out_scales = std::move(tmp_scales);
    *out_scale = sc;
    *out_zp = zp;
    *out_dynamic = false;
  };
  enable_val(weights.ip_val_w(), lsites.value_head[0], "ip_val_w",
             &ip_val_w_i8, &ip_val_w_scales, &ip_val_dynamic_act,
             &ip_val_act_scale, &ip_val_act_zp, &has_ip_val_int8);
  enable_val(weights.ip1_val_w(), lsites.value_head[1], "ip1_val_w",
             &ip1_val_w_i8, &ip1_val_w_scales, &ip1_val_dynamic_act,
             &ip1_val_act_scale, &ip1_val_act_zp, &has_ip1_val_int8);
  enable_val(weights.ip2_val_w(), lsites.value_head[2], "ip2_val_w",
             &ip2_val_w_i8, &ip2_val_w_scales, &ip2_val_dynamic_act,
             &ip2_val_act_scale, &ip2_val_act_zp, &has_ip2_val_int8);
}

MultiHeadWeights::MultiHeadWeights(const pblczero::Weights& weights)
    : BaseWeights(weights),
      ip_pol_w(LayerAdapter(weights.policy_heads().has_ip_pol_w()
                                ? weights.policy_heads().ip_pol_w()
                                : weights.ip_pol_w())
                   .as_vector()),
      ip_pol_b(LayerAdapter(weights.policy_heads().has_ip_pol_b()
                                ? weights.policy_heads().ip_pol_b()
                                : weights.ip_pol_b())
                   .as_vector()) {
  policy_heads.emplace(std::piecewise_construct,
                       std::forward_as_tuple("vanilla"),
                       std::forward_as_tuple(weights.policy_heads().vanilla(),
                                             ip_pol_w, ip_pol_b));
  if (weights.has_policy_heads()) {
    if (weights.policy_heads().has_optimistic_st()) {
      policy_heads.emplace(
          std::piecewise_construct, std::forward_as_tuple("optimistic"),
          std::forward_as_tuple(weights.policy_heads().optimistic_st(),
                                ip_pol_w, ip_pol_b));
    }
    if (weights.policy_heads().has_soft()) {
      policy_heads.emplace(std::piecewise_construct,
                           std::forward_as_tuple("soft"),
                           std::forward_as_tuple(weights.policy_heads().soft(),
                                                 ip_pol_w, ip_pol_b));
    }
    if (weights.policy_heads().has_opponent()) {
      policy_heads.emplace(
          std::piecewise_construct, std::forward_as_tuple("opponent"),
          std::forward_as_tuple(weights.policy_heads().opponent(), ip_pol_w,
                                ip_pol_b));
    }
  } else {
    if (weights.has_policy() || weights.has_policy1() ||
        weights.has_ip_pol_w()) {
      const IndexedInt8Sites msites = IndexInt8Sites(weights, true);
      auto& vanilla = policy_heads.at("vanilla");
      if (msites.policy_conv1 != nullptr &&
          LayerAdapter(weights.policy1().weights()).size() != 0) {
        vanilla.policy1 =
            ConvBlock(weights.policy1(), msites.policy_conv1, "policy1");
      } else {
        vanilla.policy1 = ConvBlock(weights.policy1());
      }
      if (msites.policy_conv2 != nullptr &&
          LayerAdapter(weights.policy().weights()).size() != 0) {
        vanilla.policy =
            ConvBlock(weights.policy(), msites.policy_conv2, "policy");
      } else {
        vanilla.policy = ConvBlock(weights.policy());
      }
      vanilla.ip2_pol_w = LayerAdapter(weights.ip2_pol_w()).as_vector();
      vanilla.ip2_pol_b = LayerAdapter(weights.ip2_pol_b()).as_vector();
      vanilla.ip3_pol_w = LayerAdapter(weights.ip3_pol_w()).as_vector();
      vanilla.ip3_pol_b = LayerAdapter(weights.ip3_pol_b()).as_vector();
      vanilla.ip4_pol_w = LayerAdapter(weights.ip4_pol_w()).as_vector();
      // Populate attn_pol INT8 for the vanilla head from top-level weights.
      TryEnableAttnPolInt8(weights, msites, "vanilla", &vanilla.has_attn_pol_int8,
                           &vanilla.ip_pol_w_i8, &vanilla.ip2_pol_w_i8,
                           &vanilla.ip3_pol_w_i8, &vanilla.ip4_pol_w_i8,
                           &vanilla.ip_pol_w_scales, &vanilla.ip2_pol_w_scales,
                           &vanilla.ip3_pol_w_scales, &vanilla.ip4_pol_w_scales,
                           &vanilla.attn_pol_dynamic_act,
                           &vanilla.attn_pol_act_scale,
                           &vanilla.attn_pol_act_zp);
      if (vanilla.has_attn_pol_int8 &&
          LayerHasInt8WithScales(weights.ip4_pol_w())) {
        vanilla.has_ip4_pol_int8 = true;
        vanilla.ip4_pol_dynamic_act = vanilla.attn_pol_dynamic_act;
        vanilla.ip4_pol_act_scale = vanilla.attn_pol_act_scale;
        vanilla.ip4_pol_act_zp = vanilla.attn_pol_act_zp;
      }
      // Also wire per-head policy convs when the head carries its own.
      // (Single-head fallback already handled above via top-level sites.)
      vanilla.pol_encoder_head_count = weights.pol_headcount();
      for (const auto& enc : weights.pol_encoder()) {
        vanilla.pol_encoder.emplace_back(enc);
      }
    } else {
      throw Exception("Could not find valid policy head weights.");
    }
  }
  // When multi-head protos carry their own policy heads, wire each head's
  // convs if global QCALv2 sites exist and the head's layers are INT8.
  {
    const IndexedInt8Sites gsites = IndexInt8Sites(weights, false);
    if (weights.has_policy_heads()) {
      const auto& ph = weights.policy_heads();
      auto wire_head = [&](const pblczero::Weights::PolicyHead& proto,
                           PolicyHead* head) {
        if (gsites.policy_conv1 != nullptr &&
            LayerAdapter(proto.policy1().weights()).size() != 0 &&
            LayerHasInt8WithScales(proto.policy1().weights())) {
          head->policy1 =
              ConvBlock(proto.policy1(), gsites.policy_conv1, "policy1");
        }
        if (gsites.policy_conv2 != nullptr &&
            LayerAdapter(proto.policy().weights()).size() != 0 &&
            LayerHasInt8WithScales(proto.policy().weights())) {
          head->policy =
              ConvBlock(proto.policy(), gsites.policy_conv2, "policy");
        }
      };
      auto it = policy_heads.find("vanilla");
      if (it != policy_heads.end()) wire_head(ph.vanilla(), &it->second);
      if (ph.has_optimistic_st()) {
        auto jt = policy_heads.find("optimistic");
        if (jt != policy_heads.end())
          wire_head(ph.optimistic_st(), &jt->second);
      }
      if (ph.has_soft()) {
        auto jt = policy_heads.find("soft");
        if (jt != policy_heads.end()) wire_head(ph.soft(), &jt->second);
      }
      if (ph.has_opponent()) {
        auto jt = policy_heads.find("opponent");
        if (jt != policy_heads.end())
          wire_head(ph.opponent(), &jt->second);
      }
    }
  }

  value_heads.emplace("winner", weights.value_heads().winner());
  if (weights.has_value_heads()) {
    if (weights.value_heads().has_q()) {
      value_heads.emplace("q", weights.value_heads().q());
    }
    if (weights.value_heads().has_st()) {
      value_heads.emplace("st", weights.value_heads().st());
    }
  } else {
    if (weights.has_value() || weights.has_ip_val_w()) {
      auto& winner = value_heads.at("winner");
      winner.value = ConvBlock(weights.value());
      winner.ip_val_w = LayerAdapter(weights.ip_val_w()).as_vector();
      winner.ip_val_b = LayerAdapter(weights.ip_val_b()).as_vector();
      winner.ip1_val_w = LayerAdapter(weights.ip1_val_w()).as_vector();
      winner.ip1_val_b = LayerAdapter(weights.ip1_val_b()).as_vector();
      winner.ip2_val_w = LayerAdapter(weights.ip2_val_w()).as_vector();
      winner.ip2_val_b = LayerAdapter(weights.ip2_val_b()).as_vector();
      // Wire value head INT8 (kind 19 per-sub) for single-head fallback.
      const IndexedInt8Sites vsites = IndexInt8Sites(weights, true);
      auto enable_v = [&](const pblczero::Weights::Layer& layer,
                          const pblczero::Weights::Int8Site* site,
                          const char* lname, std::vector<int8_t>* out_i8,
                          Vec* out_scales, bool* out_dynamic, float* out_scale,
                          uint8_t* out_zp, bool* out_has) {
        if (site == nullptr || !LayerHasInt8WithScales(layer)) return;
        std::vector<int8_t> t8;
        Vec tsc;
        size_t in_ch = 0;
        TryExtractMatrixInt8(layer, lname, &t8, &tsc, &in_ch);
        if (SiteHasDynamicAct(*site)) {
          *out_has = true;
          *out_i8 = std::move(t8);
          *out_scales = std::move(tsc);
          *out_dynamic = true;
          return;
        }
        std::string reason;
        float sc = 0.0f;
        uint8_t zp = 0;
        if (!TryParseActivationSite(*site, in_ch, &sc, &zp, &reason)) return;
        *out_has = true;
        *out_i8 = std::move(t8);
        *out_scales = std::move(tsc);
        *out_scale = sc;
        *out_zp = zp;
        *out_dynamic = false;
      };
      enable_v(weights.ip_val_w(), vsites.value_head[0], "ip_val_w",
               &winner.ip_val_w_i8, &winner.ip_val_w_scales,
               &winner.ip_val_dynamic_act, &winner.ip_val_act_scale,
               &winner.ip_val_act_zp, &winner.has_ip_val_int8);
      enable_v(weights.ip1_val_w(), vsites.value_head[1], "ip1_val_w",
               &winner.ip1_val_w_i8, &winner.ip1_val_w_scales,
               &winner.ip1_val_dynamic_act, &winner.ip1_val_act_scale,
               &winner.ip1_val_act_zp, &winner.has_ip1_val_int8);
      enable_v(weights.ip2_val_w(), vsites.value_head[2], "ip2_val_w",
               &winner.ip2_val_w_i8, &winner.ip2_val_w_scales,
               &winner.ip2_val_dynamic_act, &winner.ip2_val_act_scale,
               &winner.ip2_val_act_zp, &winner.has_ip2_val_int8);
    } else {
      throw Exception("Could not find valid value head weights.");
    }
  }
}

namespace {

bool ConvBlockHasInt8(const pblczero::Weights::ConvBlock& block) {
  return block.weights().encoding() == pblczero::Weights::Layer::INT8 &&
         (block.has_w_scales() || block.weights().scales_size() > 0);
}

bool LayerIsInt8(const pblczero::Weights::Layer& layer,
                 bool has_legacy_scales) {
  return layer.encoding() == pblczero::Weights::Layer::INT8 &&
         (layer.scales_size() > 0 || has_legacy_scales);
}

bool SmolgenHasInt8(const pblczero::Weights::MHA& mha,
                    const pblczero::Weights::Int8Site* c,
                    const pblczero::Weights::Int8Site* d1,
                    const pblczero::Weights::Int8Site* d2) {
  if (c != nullptr && LayerHasInt8WithScales(mha.smolgen().compress()))
    return true;
  if (d1 != nullptr && LayerHasInt8WithScales(mha.smolgen().dense1_w()))
    return true;
  if (d2 != nullptr && LayerHasInt8WithScales(mha.smolgen().dense2_w()))
    return true;
  return false;
}

bool AttnPolHasInt8(const pblczero::Weights& w,
                    const pblczero::Weights::Int8Site* emb,
                    const pblczero::Weights::Int8Site* qk) {
  const pblczero::Weights::Int8Site* site =
      (emb != nullptr ? emb : qk);
  if (site == nullptr) return false;
  return LayerHasInt8WithScales(w.ip_pol_w()) ||
         LayerHasInt8WithScales(w.ip2_pol_w()) ||
         LayerHasInt8WithScales(w.ip3_pol_w()) ||
         LayerHasInt8WithScales(w.ip4_pol_w());
}

bool MhaHasInt8(const pblczero::Weights::MHA& mha,
                const pblczero::Weights::Int8Site* attn_in_site,
                const pblczero::Weights::Int8Site* attn_out_site) {
  const bool qkv_int8 =
      attn_in_site != nullptr && LayerHasInt8WithScales(mha.q_w()) &&
      LayerHasInt8WithScales(mha.k_w()) && LayerHasInt8WithScales(mha.v_w());
  const bool dense_int8 =
      attn_out_site != nullptr && LayerHasInt8WithScales(mha.dense_w());
  return qkv_int8 || dense_int8;
}

bool FfnHasInt8Site(const pblczero::Weights::FFN& ffn,
                    const pblczero::Weights::Int8Site* ffn_in_site,
                    const pblczero::Weights::Int8Site* ffn_mid_site) {
  const bool dense1_int8 =
      ffn_in_site != nullptr && LayerHasInt8WithScales(ffn.dense1_w());
  const bool dense2_int8 =
      ffn_mid_site != nullptr && LayerHasInt8WithScales(ffn.dense2_w());
  return dense1_int8 || dense2_int8;
}

bool ConvBlockHasInt8Site(const pblczero::Weights::ConvBlock& block,
                          const pblczero::Weights::Int8Site* site) {
  return site != nullptr && LayerHasInt8WithScales(block.weights());
}

bool MhaHasInt8(const pblczero::Weights::MHA& mha) {
  return LayerIsInt8(mha.q_w(), mha.has_q_w_scales()) &&
         LayerIsInt8(mha.k_w(), mha.has_k_w_scales()) &&
         LayerIsInt8(mha.v_w(), mha.has_v_w_scales()) &&
         LayerIsInt8(mha.dense_w(), mha.has_dense_w_scales());
}

bool FfnHasInt8(const pblczero::Weights::FFN& ffn) {
  return LayerIsInt8(ffn.dense1_w(), ffn.has_dense1_w_scales()) &&
         LayerIsInt8(ffn.dense2_w(), ffn.has_dense2_w_scales());
}

bool EncodersHaveInt8(
    const std::vector<pblczero::Weights::EncoderLayer>& encoders) {
  for (const auto& enc : encoders) {
    if (MhaHasInt8(enc.mha()) || FfnHasInt8(enc.ffn())) return true;
  }
  return false;
}

}  // namespace

bool WeightsHaveInt8Residual(const pblczero::Weights& weights) {
  // Keep both: SYCL legacy trunk-only check plus QCALv2 site-based check.
  for (const auto& res : weights.residual()) {
    if (ConvBlockHasInt8(res.conv1()) || ConvBlockHasInt8(res.conv2())) {
      return true;
    }
  }
  const IndexedInt8Sites sites = IndexInt8Sites(weights, false);
  for (size_t i = 0; i < weights.residual_size(); ++i) {
    const auto& res = weights.residual(i);
    if (ConvBlockHasInt8Site(res.conv1(), sites.residual_conv1[i]) ||
        ConvBlockHasInt8Site(res.conv2(), sites.residual_conv2[i])) {
      return true;
    }
  }
  if (sites.input_conv != nullptr &&
      LayerHasInt8WithScales(weights.input().weights()))
    return true;
  if (sites.policy_conv1 != nullptr &&
      LayerHasInt8WithScales(weights.policy1().weights()))
    return true;
  if (sites.policy_conv2 != nullptr &&
      LayerHasInt8WithScales(weights.policy().weights()))
    return true;
  if (sites.value_head[0] != nullptr &&
      LayerHasInt8WithScales(weights.value().weights()))
    return true;
  if ((sites.mlh_head[0] != nullptr &&
       LayerHasInt8WithScales(weights.moves_left().weights())) ||
      (sites.mlh_head[0] != nullptr &&
       LayerHasInt8WithScales(weights.ip_mov_w())) ||
      (sites.mlh_head[1] != nullptr &&
       LayerHasInt8WithScales(weights.ip1_mov_w())) ||
      (sites.mlh_head[2] != nullptr &&
       LayerHasInt8WithScales(weights.ip2_mov_w())) ||
      (sites.value_head[0] != nullptr &&
       LayerHasInt8WithScales(weights.ip_val_w())) ||
      (sites.value_head[1] != nullptr &&
       LayerHasInt8WithScales(weights.ip1_val_w())) ||
      (sites.value_head[2] != nullptr &&
       LayerHasInt8WithScales(weights.ip2_val_w())))
    return true;
  if (AttnPolHasInt8(weights, sites.attn_pol_emb, sites.attn_pol_qk))
    return true;
  if (sites.smolgen_global != nullptr &&
      LayerHasInt8WithScales(weights.smolgen_w()))
    return true;
  if (sites.ip_emb != nullptr && LayerHasInt8WithScales(weights.ip_emb_w()))
    return true;
  return false;
}

bool WeightsHaveInt8Encoders(const pblczero::Weights& weights) {
  // Keep both: SYCL legacy encoder check plus QCALv2 site-based check.
  if (EncodersHaveInt8(weights.encoder()) ||
      EncodersHaveInt8(weights.pol_encoder())) {
    return true;
  }
  if (weights.has_policy_heads() &&
      EncodersHaveInt8(weights.policy_heads().vanilla().pol_encoder())) {
    return true;
  }
  const IndexedInt8Sites sites = IndexInt8Sites(weights, false);
  for (size_t i = 0; i < weights.encoder_size(); ++i) {
    const auto& enc = weights.encoder(i);
    if (MhaHasInt8(enc.mha(), sites.attn_in[i], sites.attn_out[i]) ||
        FfnHasInt8Site(enc.ffn(), sites.ffn_in[i], sites.ffn_mid[i]) ||
        SmolgenHasInt8(enc.mha(), sites.smolgen_compress[i],
                       sites.smolgen_dense1[i], sites.smolgen_dense2[i])) {
      return true;
    }  }
  return false;
}

bool WeightsHaveInt8(const pblczero::Weights& weights) {
  return WeightsHaveInt8Residual(weights) || WeightsHaveInt8Encoders(weights);
}

}  // namespace lczero
