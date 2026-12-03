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
};

void AssignInt8SiteSlot(const pblczero::Weights::Int8Site& site, size_t block,
                        size_t limit, const char* kind_name,
                        std::vector<const pblczero::Weights::Int8Site*>* slots) {
  if (block >= limit) {
    throw Exception(std::string("INT8 calibration site ") + kind_name +
                    " block out of range");
  }
  if ((*slots)[block] != nullptr) {
    throw Exception(std::string("Duplicate INT8 calibration site for ") +
                    kind_name);
  }
  (*slots)[block] = &site;
}

IndexedInt8Sites IndexInt8Sites(const pblczero::Weights& weights) {
  IndexedInt8Sites sites;
  const size_t num_res = weights.residual_size();
  const size_t num_enc = weights.encoder_size();
  sites.residual_conv1.assign(num_res, nullptr);
  sites.residual_conv2.assign(num_res, nullptr);
  sites.attn_in.assign(num_enc, nullptr);
  sites.attn_out.assign(num_enc, nullptr);
  sites.ffn_in.assign(num_enc, nullptr);
  sites.ffn_mid.assign(num_enc, nullptr);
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
        if (!site.has_block()) {
          throw Exception("INT8 calibration site missing block index");
        }
        break;
      default:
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
}  // namespace

BaseWeights::BaseWeights(const pblczero::Weights& weights)
    : input(weights.input()),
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
  const IndexedInt8Sites sites = IndexInt8Sites(weights);
  for (size_t i = 0; i < weights.residual_size(); ++i) {
    residual.emplace_back(weights.residual(i), sites.residual_conv1[i],
                          sites.residual_conv2[i]);
  }
  encoder_head_count = weights.headcount();
  for (size_t i = 0; i < weights.encoder_size(); ++i) {
    encoder.emplace_back(weights.encoder(i), sites.attn_in[i],
                         sites.attn_out[i], sites.ffn_in[i], sites.ffn_mid[i]);
  }
}

BaseWeights::SEunit::SEunit(const pblczero::Weights::SEunit& se)
    : w1(LayerAdapter(se.w1()).as_vector()),
      b1(LayerAdapter(se.b1()).as_vector()),
      w2(LayerAdapter(se.w2()).as_vector()),
      b2(LayerAdapter(se.b2()).as_vector()) {}

BaseWeights::Residual::Residual(
    const pblczero::Weights::Residual& residual,
    const pblczero::Weights::Int8Site* conv1_site,
    const pblczero::Weights::Int8Site* conv2_site)
    : conv1(residual.conv1(), conv1_site, "residual.conv1"),
      conv2(residual.conv2(), conv2_site, "residual.conv2"),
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

  if (site == nullptr || !LayerHasInt8WithScales(block.weights())) return;

  const size_t out_channels = block.weights().scales_size();
  if (out_channels == 0) return;
  if (biases.size() != out_channels) {
    throw Exception("INT8 ConvBlock bias/scale dimensions mismatch");
  }
  const size_t row_size = weights.size() / out_channels;
  if (row_size < 9 || row_size % 9 != 0) return;
  const size_t in_channels = row_size / 9;
  if (!TryParseActivationSite(*site, in_channels, &act_scale, &act_zp)) return;

  has_int8 = true;
  weights_i8 = LayerAdapter(block.weights(), layer_name.c_str()).as_int8_vector();
  w_scales = std::vector<float>(block.weights().scales().begin(),
                                block.weights().scales().end());
}

BaseWeights::MHA::MHA(const pblczero::Weights::MHA& mha,
                      const pblczero::Weights::Int8Site* attn_in_site,
                      const pblczero::Weights::Int8Site* attn_out_site)
    : q_b(LayerAdapter(mha.q_b()).as_vector()),
      k_b(LayerAdapter(mha.k_b()).as_vector()),
      v_b(LayerAdapter(mha.v_b()).as_vector()),
      dense_b(LayerAdapter(mha.dense_b()).as_vector()),
      smolgen(Smolgen(mha.smolgen())),
      has_smolgen(mha.has_smolgen()) {
  if (mha.has_rpe_q() || mha.has_rpe_k() || mha.has_rpe_v()) {
    throw Exception("RPE weights file not supported.");
  }

  // Legacy trunk-only format: per-layer w_scales on the MHA itself.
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
    // Also populate dequantized FP32 vectors so non-INT8 backends stay functional.
    q_w = DequantizeInt8RowMajor(q_w_i8, q_w_scales, "mha.q_w");
    k_w = DequantizeInt8RowMajor(k_w_i8, k_w_scales, "mha.k_w");
    v_w = DequantizeInt8RowMajor(v_w_i8, v_w_scales, "mha.v_w");
    dense_w = DequantizeInt8RowMajor(dense_w_i8, dense_w_scales, "mha.dense_w");
    return;
  }

  q_w = DecodeLayerWeights(mha.q_w(), mha.q_b(), "mha.q_w");
  k_w = DecodeLayerWeights(mha.k_w(), mha.k_b(), "mha.k_w");
  v_w = DecodeLayerWeights(mha.v_w(), mha.v_b(), "mha.v_w");
  dense_w = DecodeLayerWeights(mha.dense_w(), mha.dense_b(), "mha.dense_w");

  bool qkv_ok = false;
  if (attn_in_site != nullptr && LayerHasInt8WithScales(mha.q_w()) &&
      LayerHasInt8WithScales(mha.k_w()) &&
      LayerHasInt8WithScales(mha.v_w())) {
    std::vector<int8_t> q_i8, k_i8, v_i8;
    std::vector<float> q_scales, k_scales, v_scales;
    size_t q_in = 0, k_in = 0, v_in = 0;
    if (TryExtractMatrixInt8(mha.q_w(), &q_i8, &q_scales, &q_in) &&
        TryExtractMatrixInt8(mha.k_w(), &k_i8, &k_scales, &k_in) &&
        TryExtractMatrixInt8(mha.v_w(), &v_i8, &v_scales, &v_in) &&
        q_in == k_in && q_in == v_in) {
      float scale = 0.0f;
      uint8_t zp = 0;
      if (TryParseActivationSite(*attn_in_site, q_in, &scale, &zp)) {
        q_w_i8 = std::move(q_i8);
        k_w_i8 = std::move(k_i8);
        v_w_i8 = std::move(v_i8);
        q_w_scales = std::move(q_scales);
        k_w_scales = std::move(k_scales);
        v_w_scales = std::move(v_scales);
        qkv_act_scale = scale;
        qkv_act_zp = zp;
        qkv_ok = true;
      }
    }
  }

  bool dense_ok = false;
  if (attn_out_site != nullptr && LayerHasInt8WithScales(mha.dense_w())) {
    std::vector<int8_t> d_i8;
    std::vector<float> d_scales;
    size_t d_in = 0;
    if (TryExtractMatrixInt8(mha.dense_w(), &d_i8, &d_scales, &d_in)) {
      float scale = 0.0f;
      uint8_t zp = 0;
      if (TryParseActivationSite(*attn_out_site, d_in, &scale, &zp)) {
        dense_w_i8 = std::move(d_i8);
        dense_w_scales = std::move(d_scales);
        dense_act_scale = scale;
        dense_act_zp = zp;
        dense_ok = true;
      }
    }
  }

  // The SYCL static path consumes all four projections together.
  has_int8 = qkv_ok && dense_ok;
}

BaseWeights::FFN::FFN(const pblczero::Weights::FFN& ffn,
                      const pblczero::Weights::Int8Site* ffn_in_site,
                      const pblczero::Weights::Int8Site* ffn_mid_site)
    : dense1_b(LayerAdapter(ffn.dense1_b()).as_vector()),
      dense2_b(LayerAdapter(ffn.dense2_b()).as_vector()) {
  // Legacy trunk-only format: per-layer w_scales on the FFN itself.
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
    dense1_w_i8 = LayerAdapter(ffn.dense1_w()).as_int8_vector();
    dense2_w_i8 = LayerAdapter(ffn.dense2_w()).as_int8_vector();
    dense1_w_scales = LayerAdapter(ffn.dense1_w_scales()).as_vector();
    dense2_w_scales = LayerAdapter(ffn.dense2_w_scales()).as_vector();
    dense1_act_scale = ffn.dense1_act_scale();
    dense1_act_zp = static_cast<uint8_t>(ffn.dense1_act_zp());
    dense2_act_scale = ffn.dense2_act_scale();
    dense2_act_zp = static_cast<uint8_t>(ffn.dense2_act_zp());
    dense1_w =
        DequantizeInt8RowMajor(dense1_w_i8, dense1_w_scales, "ffn.dense1_w");
    dense2_w =
        DequantizeInt8RowMajor(dense2_w_i8, dense2_w_scales, "ffn.dense2_w");
    return;
  }

  dense1_w = DecodeLayerWeights(ffn.dense1_w(), ffn.dense1_b(), "ffn.dense1_w");
  dense2_w = DecodeLayerWeights(ffn.dense2_w(), ffn.dense2_b(), "ffn.dense2_w");

  bool dense1_ok = false;
  if (ffn_in_site != nullptr && LayerHasInt8WithScales(ffn.dense1_w())) {
    std::vector<int8_t> d1_i8;
    std::vector<float> d1_scales;
    size_t d1_in = 0;
    if (TryExtractMatrixInt8(ffn.dense1_w(), &d1_i8, &d1_scales, &d1_in)) {
      float scale = 0.0f;
      uint8_t zp = 0;
      if (TryParseActivationSite(*ffn_in_site, d1_in, &scale, &zp)) {
        dense1_w_i8 = std::move(d1_i8);
        dense1_w_scales = std::move(d1_scales);
        dense1_act_scale = scale;
        dense1_act_zp = zp;
        dense1_ok = true;
      }
    }
  }

  bool dense2_ok = false;
  if (ffn_mid_site != nullptr && LayerHasInt8WithScales(ffn.dense2_w())) {
    std::vector<int8_t> d2_i8;
    std::vector<float> d2_scales;
    size_t d2_in = 0;
    if (TryExtractMatrixInt8(ffn.dense2_w(), &d2_i8, &d2_scales, &d2_in)) {
      float scale = 0.0f;
      uint8_t zp = 0;
      if (TryParseActivationSite(*ffn_mid_site, d2_in, &scale, &zp)) {
        dense2_w_i8 = std::move(d2_i8);
        dense2_w_scales = std::move(d2_scales);
        dense2_act_scale = scale;
        dense2_act_zp = zp;
        dense2_ok = true;
      }
    }
  }

  // The SYCL static path consumes both FFN projections together.
  has_int8 = dense1_ok && dense2_ok;
}

BaseWeights::EncoderLayer::EncoderLayer(
    const pblczero::Weights::EncoderLayer& encoder,
    const pblczero::Weights::Int8Site* attn_in_site,
    const pblczero::Weights::Int8Site* attn_out_site,
    const pblczero::Weights::Int8Site* ffn_in_site,
    const pblczero::Weights::Int8Site* ffn_mid_site)
    : mha(MHA(encoder.mha(), attn_in_site, attn_out_site)),
      ln1_gammas(LayerAdapter(encoder.ln1_gammas()).as_vector()),
      ln1_betas(LayerAdapter(encoder.ln1_betas()).as_vector()),
      ffn(FFN(encoder.ffn(), ffn_in_site, ffn_mid_site)),
      ln2_gammas(LayerAdapter(encoder.ln2_gammas()).as_vector()),
      ln2_betas(LayerAdapter(encoder.ln2_betas()).as_vector()) {}

BaseWeights::Smolgen::Smolgen(const pblczero::Weights::Smolgen& smolgen)
    : compress(LayerAdapter(smolgen.compress()).as_vector()),
      dense1_w(LayerAdapter(smolgen.dense1_w()).as_vector()),
      dense1_b(LayerAdapter(smolgen.dense1_b()).as_vector()),
      ln1_gammas(LayerAdapter(smolgen.ln1_gammas()).as_vector()),
      ln1_betas(LayerAdapter(smolgen.ln1_betas()).as_vector()),
      dense2_w(LayerAdapter(smolgen.dense2_w()).as_vector()),
      dense2_b(LayerAdapter(smolgen.dense2_b()).as_vector()),
      ln2_gammas(LayerAdapter(smolgen.ln2_gammas()).as_vector()),
      ln2_betas(LayerAdapter(smolgen.ln2_betas()).as_vector()) {}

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
      auto& vanilla = policy_heads.at("vanilla");
      vanilla.policy1 = ConvBlock(weights.policy1());
      vanilla.policy = ConvBlock(weights.policy());
      vanilla.ip2_pol_w = LayerAdapter(weights.ip2_pol_w()).as_vector();
      vanilla.ip2_pol_b = LayerAdapter(weights.ip2_pol_b()).as_vector();
      vanilla.ip3_pol_w = LayerAdapter(weights.ip3_pol_w()).as_vector();
      vanilla.ip3_pol_b = LayerAdapter(weights.ip3_pol_b()).as_vector();
      vanilla.ip4_pol_w = LayerAdapter(weights.ip4_pol_w()).as_vector();
      vanilla.pol_encoder_head_count = weights.pol_headcount();
      for (const auto& enc : weights.pol_encoder()) {
        vanilla.pol_encoder.emplace_back(enc);
      }
    } else {
      throw Exception("Could not find valid policy head weights.");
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
  for (const auto& res : weights.residual()) {
    if (ConvBlockHasInt8(res.conv1()) || ConvBlockHasInt8(res.conv2())) {
      return true;
    }
  }
  return false;
}

bool WeightsHaveInt8Encoders(const pblczero::Weights& weights) {
  if (EncodersHaveInt8(weights.encoder()) ||
      EncodersHaveInt8(weights.pol_encoder())) {
    return true;
  }
  if (weights.has_policy_heads() &&
      EncodersHaveInt8(weights.policy_heads().vanilla().pol_encoder())) {
    return true;
  }
  return false;
}

bool WeightsHaveInt8(const pblczero::Weights& weights) {
  return WeightsHaveInt8Residual(weights) || WeightsHaveInt8Encoders(weights);
}

}  // namespace lczero
