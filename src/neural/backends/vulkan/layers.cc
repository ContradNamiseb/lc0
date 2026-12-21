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

void RequireBytes(const Tensor& tensor, uint64_t bytes, const char* name) {
  if (tensor.bytes < bytes) {
    throw Exception(std::string("Vulkan ") + name +
                    " tensor is smaller than the dispatch requires (" +
                    std::to_string(tensor.bytes) + " < " +
                    std::to_string(bytes) + ").");
  }
}

uint64_t RowsBytes(uint64_t rows, uint64_t channels) {
  return CheckedMul(CheckedMul(rows, channels), sizeof(uint16_t));
}

void ValidateSubgroupSize(uint32_t subgroup_size) {
  if (!IsSupportedSubgroupSize(subgroup_size)) {
    throw Exception("Device cannot provide a supported subgroup size.");
  }
}

}  // namespace

void ExpandPlanesLayer::Eval(CommandRecorder& recorder,
                             const LayerArenas& arenas, int n, Tensor masks,
                             Tensor values, Tensor output,
                             uint32_t layout) const {
  if (n <= 0) throw Exception("Vulkan batch size must be positive.");
  if (layout > 1u) throw Exception("Invalid Vulkan expand_planes layout.");
  const uint64_t tokens =
      CheckedMul(CheckedMul(static_cast<uint64_t>(n), 64), 56);
  const uint32_t grid =
      static_cast<uint32_t>(DivUp(tokens, 256));  // 256 invocations/workgroup
  ExpandPlanesPush push{static_cast<uint32_t>(n), layout, 112u};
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
                     int dst_col_offset, bool has_bias)
    : weights_(weights),
      bias_(bias),
      k_dim_(k_dim),
      n_dim_(n_dim),
      output_pitch_(output_pitch == 0 ? n_dim : output_pitch),
      dst_col_offset_(dst_col_offset),
      activation_(ActivationId(activation)),
      has_bias_(has_bias) {
  if (k_dim_ <= 0 || (k_dim_ % 8) != 0 || n_dim_ <= 0 || (n_dim_ % 8) != 0 ||
      output_pitch_ < n_dim_ || (output_pitch_ % 8) != 0 ||
      dst_col_offset_ < 0 || (dst_col_offset_ % 8) != 0 ||
      dst_col_offset_ > output_pitch_ - n_dim_) {
    throw Exception("Vulkan GEMM dimensions must be positive multiples of 8.");
  }
  if (has_bias_ && bias_.bytes == 0) {
    throw Exception("Vulkan GEMM bias tensor is missing.");
  }
}

void GemmLayer::Eval(CommandRecorder& recorder, const LayerArenas& arenas,
                     int m, Tensor input, Tensor output,
                     uint32_t subgroup_size) const {
  if (m <= 0) throw Exception("Vulkan GEMM M must be positive.");
  ValidateSubgroupSize(subgroup_size);
  const uint64_t rows = static_cast<uint64_t>(m);
  RequireBytes(input, RowsBytes(rows, static_cast<uint64_t>(k_dim_)),
               "GEMM input");
  RequireBytes(output, RowsBytes(rows, static_cast<uint64_t>(output_pitch_)),
               "GEMM output");
  RequireBytes(
      weights_,
      RowsBytes(static_cast<uint64_t>(n_dim_), static_cast<uint64_t>(k_dim_)),
      "GEMM weight");
  if (has_bias_) {
    RequireBytes(bias_,
                 CheckedMul(static_cast<uint64_t>(n_dim_), sizeof(float)),
                 "GEMM bias");
  }
  const uint32_t grid_x = static_cast<uint32_t>(DivUp(rows, 2));
  const uint32_t grid_y =
      GridForColumns(static_cast<uint32_t>(n_dim_), subgroup_size);
  const GemmF16TiledPush push{static_cast<uint32_t>(m),
                              static_cast<uint32_t>(k_dim_),
                              static_cast<uint32_t>(n_dim_),
                              static_cast<uint32_t>(output_pitch_),
                              activation_,
                              has_bias_ ? 1u : 0u,
                              0u,
                              static_cast<uint32_t>(dst_col_offset_),
                              1.0f};
  const std::array<BufferSlice, 5> bindings = {
      arenas.activations.Slice(input), arenas.weights.Slice(weights_),
      has_bias_ ? arenas.weights.Slice(bias_) : arenas.weights.Slice(weights_),
      arenas.activations.Slice(input), arenas.activations.Slice(output)};
  recorder.Dispatch(KernelId::kGemmF16Tiled, grid_x, grid_y, 1, push, bindings);
}

InputPreprocessAttnLayer::InputPreprocessAttnLayer(int channels)
    : channels_(channels) {
  if (channels_ != 176) {
    throw Exception(
        "Vulkan input_preprocess_attn requires 176 channels (112+64).");
  }
}

void InputPreprocessAttnLayer::Eval(CommandRecorder& recorder,
                                    const LayerArenas& arenas, int n,
                                    Tensor planes, Tensor pos_encoding,
                                    Tensor output) const {
  if (n <= 0) throw Exception("Vulkan batch size must be positive.");
  const uint64_t batch = static_cast<uint64_t>(n);
  RequireBytes(
      planes, CheckedMul(CheckedMul(batch, 112), CheckedMul(64, sizeof(float))),
      "input_preprocess_attn planes");
  RequireBytes(pos_encoding, CheckedMul(CheckedMul(64, 64), sizeof(float)),
               "input_preprocess_attn pos_encoding");
  RequireBytes(
      output,
      RowsBytes(CheckedMul(batch, 64), static_cast<uint64_t>(channels_)),
      "input_preprocess_attn output");
  const InputPreprocessAttnPush push{static_cast<uint32_t>(n),
                                     static_cast<uint32_t>(channels_)};
  const std::array<BufferSlice, 3> bindings = {
      arenas.activations.Slice(planes), arenas.weights.Slice(pos_encoding),
      arenas.activations.Slice(output)};
  recorder.Dispatch(KernelId::kInputPreprocessAttn, 64,
                    static_cast<uint32_t>(n), 1, push, bindings);
}

InputGatingLayer::InputGatingLayer(int channels) : channels_(channels) {
  if (channels_ <= 0 || (channels_ % 8) != 0) {
    throw Exception(
        "Vulkan input_gating channels must be a positive multiple of 8.");
  }
}

void InputGatingLayer::Eval(CommandRecorder& recorder,
                            const LayerArenas& arenas, int n, Tensor input,
                            Tensor mult, Tensor add, Tensor output) const {
  if (n <= 0) throw Exception("Vulkan batch size must be positive.");
  const uint64_t values = CheckedMul(CheckedMul(static_cast<uint64_t>(n), 64),
                                     static_cast<uint64_t>(channels_));
  RequireBytes(input, CheckedMul(values, sizeof(uint16_t)),
               "input_gating input");
  RequireBytes(output, CheckedMul(values, sizeof(uint16_t)),
               "input_gating output");
  const uint64_t gate_bytes = RowsBytes(64, static_cast<uint64_t>(channels_));
  RequireBytes(mult, gate_bytes, "input_gating mult");
  RequireBytes(add, gate_bytes, "input_gating add");
  const uint32_t grid = static_cast<uint32_t>(DivUp(values, 8ull * 256ull));
  const InputGatingPush push{static_cast<uint32_t>(n),
                             static_cast<uint32_t>(channels_)};
  const std::array<BufferSlice, 4> bindings = {
      arenas.activations.Slice(input), arenas.weights.Slice(mult),
      arenas.weights.Slice(add), arenas.activations.Slice(output)};
  recorder.Dispatch(KernelId::kInputGating, grid, 1, 1, push, bindings);
}

LayernormLayer::LayernormLayer(Tensor bias, Tensor gamma, Tensor beta,
                               int channels, ActivationFunction activation,
                               bool has_skip, bool has_bias, float eps,
                               float alpha)
    : bias_(bias),
      gamma_(gamma),
      beta_(beta),
      channels_(channels),
      activation_(ActivationId(activation)),
      has_skip_(has_skip),
      has_bias_(has_bias),
      eps_(eps),
      alpha_(alpha) {
  if (channels_ <= 0 || (channels_ % 8) != 0) {
    throw Exception(
        "Vulkan layernorm channels must be a positive multiple of 8.");
  }
  if (!std::isfinite(eps_) || eps_ <= 0.0f || !std::isfinite(alpha_) ||
      alpha_ <= 0.0f) {
    throw Exception("Vulkan layernorm eps/alpha must be finite and positive.");
  }
  if (has_bias_ && bias_.bytes == 0) {
    throw Exception("Vulkan layernorm bias tensor is missing.");
  }
  const uint64_t channel_bytes =
      CheckedMul(static_cast<uint64_t>(channels_), sizeof(float));
  if (gamma_.bytes < channel_bytes || beta_.bytes < channel_bytes) {
    throw Exception("Vulkan layernorm gamma/beta tensor is too small.");
  }
}

void LayernormLayer::Eval(CommandRecorder& recorder, const LayerArenas& arenas,
                          int rows, Tensor input, Tensor skip, Tensor output,
                          uint32_t subgroup_size) const {
  if (rows <= 0) throw Exception("Vulkan layernorm rows must be positive.");
  ValidateSubgroupSize(subgroup_size);
  const uint64_t row_count = static_cast<uint64_t>(rows);
  const uint64_t bytes = RowsBytes(row_count, static_cast<uint64_t>(channels_));
  RequireBytes(input, bytes, "layernorm input");
  RequireBytes(output, bytes, "layernorm output");
  if (has_skip_) RequireBytes(skip, bytes, "layernorm skip");
  const uint64_t channel_bytes =
      CheckedMul(static_cast<uint64_t>(channels_), sizeof(float));
  if (has_bias_) RequireBytes(bias_, channel_bytes, "layernorm bias");
  RequireBytes(gamma_, channel_bytes, "layernorm gamma");
  RequireBytes(beta_, channel_bytes, "layernorm beta");
  const auto overlaps = [](Tensor a, Tensor b) {
    const uint64_t a_end =
        static_cast<uint64_t>(a.offset) + static_cast<uint64_t>(a.bytes);
    const uint64_t b_end =
        static_cast<uint64_t>(b.offset) + static_cast<uint64_t>(b.bytes);
    return static_cast<uint64_t>(a.offset) < b_end &&
           static_cast<uint64_t>(b.offset) < a_end;
  };
  if (overlaps(output, input) || (has_skip_ && overlaps(output, skip))) {
    throw Exception("Vulkan layernorm output must not alias input/skip.");
  }
  const uint32_t nsub = 128u / subgroup_size;
  const uint32_t grid = static_cast<uint32_t>(DivUp(row_count, nsub));
  const LayernormPush push{static_cast<uint32_t>(rows),
                           static_cast<uint32_t>(channels_),
                           activation_,
                           has_skip_ ? 1u : 0u,
                           has_bias_ ? 1u : 0u,
                           eps_,
                           alpha_};
  const std::array<BufferSlice, 6> bindings = {
      arenas.activations.Slice(input),
      has_skip_ ? arenas.activations.Slice(skip)
                : arenas.activations.Slice(input),
      has_bias_ ? arenas.weights.Slice(bias_) : arenas.weights.Slice(gamma_),
      arenas.weights.Slice(gamma_),
      arenas.weights.Slice(beta_),
      arenas.activations.Slice(output)};
  recorder.Dispatch(KernelId::kLayernorm, grid, 1, 1, push, bindings);
}

AttnQkSoftmaxLayer::AttnQkSoftmaxLayer(int heads, int depth, int channels,
                                       bool has_bias)
    : heads_(heads), depth_(depth), channels_(channels), has_bias_(has_bias) {
  if (heads_ <= 0 || depth_ != 32 || channels_ != heads_ * depth_ ||
      channels_ <= 0 || (channels_ % 8) != 0) {
    throw Exception(
        "Vulkan attn_qk_softmax requires depth=32 and channels=heads*depth.");
  }
}

void AttnQkSoftmaxLayer::Eval(CommandRecorder& recorder,
                              const LayerArenas& arenas, int n, Tensor qkv,
                              Tensor bias, Tensor output,
                              uint32_t subgroup_size) const {
  if (n <= 0) throw Exception("Vulkan batch size must be positive.");
  ValidateSubgroupSize(subgroup_size);
  if (64u % (2u * subgroup_size) != 0u) {
    throw Exception("Vulkan attn_qk_softmax requires 2*SG to divide 64.");
  }
  const uint64_t batch = static_cast<uint64_t>(n);
  const uint64_t qkv_bytes = RowsBytes(CheckedMul(CheckedMul(batch, 64), 3),
                                       static_cast<uint64_t>(channels_));
  RequireBytes(qkv, qkv_bytes, "attn_qk_softmax qkv");
  const uint64_t prob_bytes = RowsBytes(
      CheckedMul(CheckedMul(batch, static_cast<uint64_t>(heads_)), 64), 64);
  if (has_bias_) RequireBytes(bias, prob_bytes, "attn_qk_softmax bias");
  RequireBytes(output, prob_bytes, "attn_qk_softmax output");
  const uint32_t nsub = 128u / subgroup_size;
  const uint32_t grid_y = static_cast<uint32_t>(DivUp(64, nsub));
  const uint64_t bhn = CheckedMul(batch, static_cast<uint64_t>(heads_));
  const AttnQkSoftmaxPush push{
      static_cast<uint32_t>(n), static_cast<uint32_t>(heads_),
      static_cast<uint32_t>(channels_), has_bias_ ? 1u : 0u,
      1.0f / std::sqrt(static_cast<float>(depth_))};
  const std::array<BufferSlice, 3> bindings = {
      arenas.activations.Slice(qkv),
      has_bias_ ? arenas.activations.Slice(bias)
                : arenas.activations.Slice(qkv),
      arenas.activations.Slice(output)};
  recorder.Dispatch(KernelId::kAttnQkSoftmax, static_cast<uint32_t>(bhn),
                    grid_y, 1, push, bindings);
}

AttnAvLayer::AttnAvLayer(int heads, int depth, int channels)
    : heads_(heads), depth_(depth), channels_(channels) {
  if (heads_ <= 0 || depth_ != 32 || channels_ != heads_ * depth_ ||
      channels_ <= 0 || (channels_ % 8) != 0) {
    throw Exception(
        "Vulkan attn_av requires depth=32 and channels=heads*depth.");
  }
}

void AttnAvLayer::Eval(CommandRecorder& recorder, const LayerArenas& arenas,
                       int n, Tensor prob, Tensor qkv, Tensor output) const {
  if (n <= 0) throw Exception("Vulkan batch size must be positive.");
  const uint64_t batch = static_cast<uint64_t>(n);
  const uint64_t prob_bytes = RowsBytes(
      CheckedMul(CheckedMul(batch, static_cast<uint64_t>(heads_)), 64), 64);
  const uint64_t qkv_bytes = RowsBytes(CheckedMul(CheckedMul(batch, 64), 3),
                                       static_cast<uint64_t>(channels_));
  const uint64_t out_bytes =
      RowsBytes(CheckedMul(batch, 64), static_cast<uint64_t>(channels_));
  RequireBytes(prob, prob_bytes, "attn_av prob");
  RequireBytes(qkv, qkv_bytes, "attn_av qkv");
  RequireBytes(output, out_bytes, "attn_av output");
  const AttnAvPush push{static_cast<uint32_t>(n), static_cast<uint32_t>(heads_),
                        static_cast<uint32_t>(channels_)};
  const uint64_t bhn = CheckedMul(batch, static_cast<uint64_t>(heads_));
  const std::array<BufferSlice, 3> bindings = {
      arenas.activations.Slice(prob), arenas.activations.Slice(qkv),
      arenas.activations.Slice(output)};
  recorder.Dispatch(KernelId::kAttnAv, static_cast<uint32_t>(bhn), 1, 1, push,
                    bindings);
}

void Softmax64Layer::Eval(CommandRecorder& recorder, const LayerArenas& arenas,
                          int rows, Tensor input, Tensor output,
                          uint32_t subgroup_size) const {
  if (rows <= 0) throw Exception("Vulkan softmax64 rows must be positive.");
  ValidateSubgroupSize(subgroup_size);
  const uint64_t bytes =
      CheckedMul(CheckedMul(static_cast<uint64_t>(rows), 64), sizeof(float));
  RequireBytes(input, bytes, "softmax64 input");
  RequireBytes(output, bytes, "softmax64 output");
  const uint32_t nsub = 128u / subgroup_size;
  const uint32_t grid =
      static_cast<uint32_t>(DivUp(static_cast<uint64_t>(rows), nsub));
  const Softmax64Push push{static_cast<uint32_t>(rows)};
  const std::array<BufferSlice, 2> bindings = {
      arenas.activations.Slice(input), arenas.activations.Slice(output)};
  recorder.Dispatch(KernelId::kSoftmax64, grid, 1, 1, push, bindings);
}

EncoderBlockLayer::EncoderBlockLayer(
    const EncoderWeightTensors& weights, Tensor smolgen_global_w, int channels,
    int heads, int depth, int dff, int smolgen_compress, int smolgen_hidden,
    int smolgen_outputs, ActivationFunction smolgen_activation,
    ActivationFunction ffn_activation, float ln_eps, float alpha)
    : smol_compress_(weights.smolgen.compress_w, Tensor{}, channels,
                     smolgen_compress, ACTIVATION_NONE, 0, 0, false),
      smol_dense1_(weights.smolgen.dense1_w, Tensor{}, 64 * smolgen_compress,
                   smolgen_hidden, ACTIVATION_NONE, 0, 0, false),
      smol_ln1_(weights.smolgen.dense1_b, weights.smolgen.ln1_gamma,
                weights.smolgen.ln1_beta, smolgen_hidden, smolgen_activation,
                false, true, 1e-3f, 1.0f),
      smol_dense2_(weights.smolgen.dense2_w, Tensor{}, smolgen_hidden,
                   smolgen_outputs, ACTIVATION_NONE, 0, 0, false),
      smol_ln2_(weights.smolgen.dense2_b, weights.smolgen.ln2_gamma,
                weights.smolgen.ln2_beta, smolgen_outputs, smolgen_activation,
                false, true, 1e-3f, 1.0f),
      smol_global_(smolgen_global_w, Tensor{}, smolgen_outputs / heads, 4096,
                   ACTIVATION_NONE, 0, 0, false),
      qkv_(weights.qkv_w, weights.qkv_b, channels, 3 * channels,
           ACTIVATION_NONE),
      attn_qk_(heads, depth, channels, true),
      attn_av_(heads, depth, channels),
      dense_(weights.dense_w, Tensor{}, channels, channels, ACTIVATION_NONE, 0,
             0, false),
      ln1_(weights.dense_b, weights.ln1_gamma, weights.ln1_beta, channels,
           ACTIVATION_NONE, true, true, ln_eps, alpha),
      ffn1_(weights.ffn1_w, weights.ffn1_b, channels, dff, ffn_activation),
      ffn2_(weights.ffn2_w, Tensor{}, dff, channels, ACTIVATION_NONE, 0, 0,
            false),
      ln2_(weights.ffn2_b, weights.ln2_gamma, weights.ln2_beta, channels,
           ACTIVATION_NONE, true, true, ln_eps, alpha),
      channels_(channels),
      heads_(heads),
      depth_(depth),
      dff_(dff),
      smolgen_compress_(smolgen_compress),
      smolgen_hidden_(smolgen_hidden),
      smolgen_outputs_(smolgen_outputs) {
  if (channels_ <= 0 || (channels_ % 8) != 0 || heads_ <= 0 || depth_ != 32 ||
      channels_ != heads_ * depth_ || dff_ <= 0 || (dff_ % 8) != 0 ||
      smolgen_compress_ <= 0 || smolgen_hidden_ <= 0 ||
      (smolgen_hidden_ % 8) != 0 || smolgen_outputs_ <= 0 ||
      (smolgen_outputs_ % 8) != 0 || (smolgen_outputs_ % heads_) != 0 ||
      (smolgen_outputs_ / heads_) != 256) {
    throw Exception("Unsupported Vulkan T1 encoder dimensions.");
  }
}

void EncoderBlockLayer::Eval(CommandRecorder& recorder,
                             const LayerArenas& arenas, int n, Tensor x,
                             Tensor x1, Tensor work, Tensor work2, Tensor qkv,
                             Tensor prob, Tensor smolgen_bias, Tensor smolgen_a,
                             Tensor smolgen_b, uint32_t subgroup_size) const {
  if (n <= 0) throw Exception("Vulkan batch size must be positive.");
  const int tokens = static_cast<int>(CheckedMul(static_cast<uint64_t>(n), 64));
  const int heads_rows = static_cast<int>(
      CheckedMul(static_cast<uint64_t>(n), static_cast<uint64_t>(heads_)));
  // Smolgen weight generation first (CUDA EncoderBlock::Eval order).
  smol_compress_.Eval(recorder, arenas, tokens, x, smolgen_a, subgroup_size);
  smol_dense1_.Eval(recorder, arenas, n, smolgen_a, smolgen_b, subgroup_size);
  smol_ln1_.Eval(recorder, arenas, n, smolgen_b, x, smolgen_a, subgroup_size);
  smol_dense2_.Eval(recorder, arenas, n, smolgen_a, smolgen_b, subgroup_size);
  smol_ln2_.Eval(recorder, arenas, n, smolgen_b, x, smolgen_a, subgroup_size);
  smol_global_.Eval(recorder, arenas, heads_rows, smolgen_a, smolgen_bias,
                    subgroup_size);
  // Multi-head self-attention.
  qkv_.Eval(recorder, arenas, tokens, x, qkv, subgroup_size);
  attn_qk_.Eval(recorder, arenas, n, qkv, smolgen_bias, prob, subgroup_size);
  attn_av_.Eval(recorder, arenas, n, prob, qkv, work2);
  dense_.Eval(recorder, arenas, tokens, work2, work, subgroup_size);
  ln1_.Eval(recorder, arenas, tokens, work, x, x1, subgroup_size);
  // Feed-forward network + second layer norm; new x lands back in `x`.
  ffn1_.Eval(recorder, arenas, tokens, x1, work, subgroup_size);
  ffn2_.Eval(recorder, arenas, tokens, work, work2, subgroup_size);
  ln2_.Eval(recorder, arenas, tokens, work2, x1, x, subgroup_size);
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
