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

template <typename DataType>
uint64_t RowsBytes(uint64_t rows, uint64_t channels) {
  return CheckedMul(CheckedMul(rows, channels), sizeof(DataType));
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
  if (layout > 2u) throw Exception("Invalid Vulkan expand_planes layout.");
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

template <typename DataType>
Conv3x3Layer<DataType>::Conv3x3Layer(Tensor weights, Tensor bias,
                                     int input_channels, int output_channels,
                                     ActivationFunction activation)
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

template <typename DataType>
void Conv3x3Layer<DataType>::Eval(CommandRecorder& recorder,
                                  const LayerArenas& arenas, int n,
                                  Tensor input, Tensor output,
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
  constexpr KernelId kernel = kIsFp32<DataType> ? KernelId::kConv3x3DirectF32
                                                : KernelId::kConv3x3Direct;
  recorder.Dispatch(kernel, grid_x, grid_y, 1, push, bindings);
}

template <typename DataType>
SeUnitLayer<DataType>::SeUnitLayer(Tensor w1, Tensor b1, Tensor w2, Tensor b2,
                                   int channels, int se_hidden,
                                   ActivationFunction activation,
                                   bool transposed_weights)
    : w1_(w1),
      b1_(b1),
      w2_(w2),
      b2_(b2),
      channels_(channels),
      se_hidden_(se_hidden),
      activation_(ActivationId(activation)),
      transposed_weights_(transposed_weights) {
  if (channels_ <= 0 || channels_ > static_cast<int>(kMaxSeChannels) ||
      (channels_ % 8) != 0 || se_hidden_ <= 0 ||
      se_hidden_ > static_cast<int>(kMaxSeHidden) || (se_hidden_ % 8) != 0) {
    throw Exception("Unsupported Vulkan SE unit dimensions.");
  }
}

template <typename DataType>
void SeUnitLayer<DataType>::Eval(CommandRecorder& recorder,
                                 const LayerArenas& arenas, int n, Tensor input,
                                 Tensor skip, Tensor output) const {
  if (n <= 0) throw Exception("Vulkan batch size must be positive.");
  const SeUnitPush push{static_cast<uint32_t>(n),
                        static_cast<uint32_t>(channels_),
                        static_cast<uint32_t>(se_hidden_), activation_,
                        transposed_weights_ ? 3u : 1u};
  const std::array<BufferSlice, 7> bindings = {
      arenas.activations.Slice(input), arenas.activations.Slice(skip),
      arenas.weights.Slice(w1_),       arenas.weights.Slice(b1_),
      arenas.weights.Slice(w2_),       arenas.weights.Slice(b2_),
      arenas.activations.Slice(output)};
  constexpr KernelId kernel =
      kIsFp32<DataType> ? KernelId::kSeUnitF32 : KernelId::kSeUnit;
  recorder.Dispatch(kernel, static_cast<uint32_t>(n), 1, 1, push, bindings);
}

template <typename DataType>
GemmLayer<DataType>::GemmLayer(Tensor weights, Tensor bias, int k_dim,
                               int n_dim, ActivationFunction activation,
                               int output_pitch, int dst_col_offset,
                               bool has_bias, bool use_slm, bool output_f32)
    : weights_(weights),
      bias_(bias),
      k_dim_(k_dim),
      n_dim_(n_dim),
      output_pitch_(output_pitch == 0 ? n_dim : output_pitch),
      dst_col_offset_(dst_col_offset),
      activation_(ActivationId(activation)),
      has_bias_(has_bias),
      use_slm_(use_slm),
      output_f32_(output_f32 || kIsFp32<DataType>) {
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

template <typename DataType>
void GemmLayer<DataType>::Eval(CommandRecorder& recorder,
                               const LayerArenas& arenas, int m, Tensor input,
                               Tensor output, uint32_t subgroup_size,
                               bool emit_barrier) const {
  if (m <= 0) throw Exception("Vulkan GEMM M must be positive.");
  ValidateSubgroupSize(subgroup_size);
  const uint64_t rows = static_cast<uint64_t>(m);
  RequireBytes(input, RowsBytes<DataType>(rows, static_cast<uint64_t>(k_dim_)),
               "GEMM input");
  const uint64_t out_bytes =
      output_f32_
          ? RowsBytes<float>(rows, static_cast<uint64_t>(output_pitch_))
          : RowsBytes<DataType>(rows, static_cast<uint64_t>(output_pitch_));
  RequireBytes(output, out_bytes, "GEMM output");
  RequireBytes(weights_,
               RowsBytes<DataType>(static_cast<uint64_t>(n_dim_),
                                   static_cast<uint64_t>(k_dim_)),
               "GEMM weight");
  if (has_bias_) {
    RequireBytes(bias_,
                 CheckedMul(static_cast<uint64_t>(n_dim_), sizeof(float)),
                 "GEMM bias");
  }
  const std::array<BufferSlice, 5> bindings = {
      arenas.activations.Slice(input), arenas.weights.Slice(weights_),
      has_bias_ ? arenas.weights.Slice(bias_) : arenas.weights.Slice(weights_),
      arenas.activations.Slice(input), arenas.activations.Slice(output)};
  const uint32_t flags = (has_bias_ ? 1u : 0u) | (output_f32_ ? 4u : 0u);
  if (use_slm_) {
    const GemmF16SlmPush push{static_cast<uint32_t>(m),
                              static_cast<uint32_t>(k_dim_),
                              static_cast<uint32_t>(n_dim_),
                              static_cast<uint32_t>(output_pitch_),
                              activation_,
                              flags,
                              static_cast<uint32_t>(dst_col_offset_),
                              1u,
                              0u,
                              0u,
                              0u,
                              1.0f};
    const uint64_t large_tiles =
        DivUp(rows, 64u) * DivUp(static_cast<uint64_t>(n_dim_), 64u);
    // Low-M, large-K FC heads (e.g. value/moves head FC1: M<=128, K=512..2048,
    // N=128) under-utilize the GPU with BM=16, BN=64 (only 2-8 WGs). Use the
    // tiled 16-way Split-K kernel (8x16 output tiles) for full occupancy.
    if (m <= 8 ||
        (kIsFp16<DataType> && m <= 128 && k_dim_ >= 512 && large_tiles < 24)) {
      const uint32_t grid_x =
          kIsFp32<DataType> ? 1u : static_cast<uint32_t>(DivUp(rows, 8u));
      const uint32_t grid_y =
          static_cast<uint32_t>(DivUp(static_cast<uint64_t>(n_dim_), 16u));
      constexpr KernelId tiny_kernel =
          kIsFp32<DataType> ? KernelId::kGemmF32TinyM : KernelId::kGemmF16TinyM;
      recorder.Dispatch(tiny_kernel, grid_x, grid_y, 1, push, bindings,
                        emit_barrier);
      return;
    }
    const bool use_small = (m <= 32) || (large_tiles < 24);
    const uint32_t bm = use_small ? 16u : 64u;
    const uint32_t grid_x = static_cast<uint32_t>(DivUp(rows, bm));
    const uint32_t grid_y =
        static_cast<uint32_t>(DivUp(static_cast<uint64_t>(n_dim_), 64u));
    const KernelId slm_kernel =
        kIsFp32<DataType>
            ? (use_small ? KernelId::kGemmF32SlmSmall : KernelId::kGemmF32Slm)
            : (use_small ? KernelId::kGemmF16SlmSmall : KernelId::kGemmF16Slm);
    recorder.Dispatch(slm_kernel, grid_x, grid_y, 1, push, bindings,
                      emit_barrier);
    return;
  }
  const uint32_t grid_x = static_cast<uint32_t>(DivUp(rows, 2));
  const uint32_t grid_y =
      GridForColumns(static_cast<uint32_t>(n_dim_), subgroup_size);
  const GemmF16TiledPush push{static_cast<uint32_t>(m),
                              static_cast<uint32_t>(k_dim_),
                              static_cast<uint32_t>(n_dim_),
                              static_cast<uint32_t>(output_pitch_),
                              activation_,
                              flags,
                              0u,
                              static_cast<uint32_t>(dst_col_offset_),
                              1.0f};
  constexpr KernelId tiled_kernel =
      kIsFp32<DataType> ? KernelId::kGemmF32Tiled : KernelId::kGemmF16Tiled;
  recorder.Dispatch(tiled_kernel, grid_x, grid_y, 1, push, bindings,
                    emit_barrier);
}

template <typename DataType>
InputPreprocessAttnLayer<DataType>::InputPreprocessAttnLayer(int channels,
                                                             uint32_t mode)
    : channels_(channels), mode_(mode) {
  if (mode_ == 0u) {
    if (channels_ != 176) {
      throw Exception(
          "Vulkan input_preprocess_attn requires 176 channels (112+64).");
    }
  } else if (mode_ == 1u) {
    if (channels_ != 12) {
      throw Exception(
          "Vulkan input_preprocess_attn mode 1 requires 12 channels.");
    }
  } else if (mode_ == 2u) {
    if (channels_ <= 112 || (channels_ % 8) != 0) {
      throw Exception(
          "Vulkan input_preprocess_attn mode 2 requires >112 multiple-of-8 "
          "channels.");
    }
  } else {
    throw Exception("Invalid Vulkan input_preprocess_attn mode.");
  }
}

template <typename DataType>
void InputPreprocessAttnLayer<DataType>::Eval(CommandRecorder& recorder,
                                              const LayerArenas& arenas, int n,
                                              Tensor planes,
                                              Tensor pos_encoding,
                                              Tensor output) const {
  if (n <= 0) throw Exception("Vulkan batch size must be positive.");
  const uint64_t batch = static_cast<uint64_t>(n);
  RequireBytes(
      planes, CheckedMul(CheckedMul(batch, 112), CheckedMul(64, sizeof(float))),
      "input_preprocess_attn planes");
  if (mode_ == 0u) {
    RequireBytes(pos_encoding, CheckedMul(CheckedMul(64, 64), sizeof(float)),
                 "input_preprocess_attn pos_encoding");
  } else if (mode_ == 2u) {
    RequireBytes(pos_encoding,
                 RowsBytes<DataType>(CheckedMul(batch, 64),
                                     static_cast<uint64_t>(channels_ - 112)),
                 "input_preprocess_attn dense_pe");
  }
  RequireBytes(output,
               RowsBytes<DataType>(CheckedMul(batch, 64),
                                   static_cast<uint64_t>(channels_)),
               "input_preprocess_attn output");
  const InputPreprocessAttnPush push{
      static_cast<uint32_t>(n),
      (mode_ << 30u) | static_cast<uint32_t>(channels_)};
  const BufferSlice pe_slice =
      (mode_ == 0u) ? arenas.weights.Slice(pos_encoding)
                    : ((mode_ == 2u) ? arenas.activations.Slice(pos_encoding)
                                     : arenas.activations.Slice(planes));
  const std::array<BufferSlice, 3> bindings = {
      arenas.activations.Slice(planes), pe_slice,
      arenas.activations.Slice(output)};
  constexpr KernelId kernel = kIsFp32<DataType>
                                  ? KernelId::kInputPreprocessAttnF32
                                  : KernelId::kInputPreprocessAttn;
  recorder.Dispatch(kernel, 64, static_cast<uint32_t>(n), 1, push, bindings);
}

template <typename DataType>
InputGatingLayer<DataType>::InputGatingLayer(int channels)
    : channels_(channels) {
  if (channels_ <= 0 || (channels_ % 8) != 0) {
    throw Exception(
        "Vulkan input_gating channels must be a positive multiple of 8.");
  }
}

template <typename DataType>
void InputGatingLayer<DataType>::Eval(CommandRecorder& recorder,
                                      const LayerArenas& arenas, int n,
                                      Tensor input, Tensor mult, Tensor add,
                                      Tensor output) const {
  if (n <= 0) throw Exception("Vulkan batch size must be positive.");
  const uint64_t values = CheckedMul(CheckedMul(static_cast<uint64_t>(n), 64),
                                     static_cast<uint64_t>(channels_));
  RequireBytes(input, CheckedMul(values, sizeof(DataType)),
               "input_gating input");
  RequireBytes(output, CheckedMul(values, sizeof(DataType)),
               "input_gating output");
  const uint64_t gate_bytes =
      RowsBytes<DataType>(64, static_cast<uint64_t>(channels_));
  RequireBytes(mult, gate_bytes, "input_gating mult");
  RequireBytes(add, gate_bytes, "input_gating add");
  const uint32_t grid = static_cast<uint32_t>(DivUp(values, 8ull * 256ull));
  const InputGatingPush push{static_cast<uint32_t>(n),
                             static_cast<uint32_t>(channels_)};
  const std::array<BufferSlice, 4> bindings = {
      arenas.activations.Slice(input), arenas.weights.Slice(mult),
      arenas.weights.Slice(add), arenas.activations.Slice(output)};
  constexpr KernelId kernel =
      kIsFp32<DataType> ? KernelId::kInputGatingF32 : KernelId::kInputGating;
  recorder.Dispatch(kernel, grid, 1, 1, push, bindings);
}

template <typename DataType>
LayernormLayer<DataType>::LayernormLayer(Tensor bias, Tensor gamma, Tensor beta,
                                         int channels,
                                         ActivationFunction activation,
                                         bool has_skip, bool has_bias,
                                         float eps, float alpha, bool use_fast)
    : bias_(bias),
      gamma_(gamma),
      beta_(beta),
      channels_(channels),
      activation_(ActivationId(activation)),
      has_skip_(has_skip),
      has_bias_(has_bias),
      eps_(eps),
      alpha_(alpha),
      use_fast_(use_fast) {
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

template <typename DataType>
void LayernormLayer<DataType>::Eval(CommandRecorder& recorder,
                                    const LayerArenas& arenas, int rows,
                                    Tensor input, Tensor skip, Tensor output,
                                    uint32_t subgroup_size) const {
  if (rows <= 0) throw Exception("Vulkan layernorm rows must be positive.");
  ValidateSubgroupSize(subgroup_size);
  const uint64_t row_count = static_cast<uint64_t>(rows);
  const uint64_t bytes =
      RowsBytes<DataType>(row_count, static_cast<uint64_t>(channels_));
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
  const KernelId kernel =
      kIsFp32<DataType>
          ? (use_fast_ ? KernelId::kLayernormF32Fast : KernelId::kLayernormF32)
          : (use_fast_ ? KernelId::kLayernormF16 : KernelId::kLayernorm);
  recorder.Dispatch(kernel, grid, 1, 1, push, bindings);
}

template <typename DataType>
AttnQkSoftmaxLayer<DataType>::AttnQkSoftmaxLayer(int heads, int depth,
                                                 int channels, bool has_bias)
    : heads_(heads), depth_(depth), channels_(channels), has_bias_(has_bias) {
  if (heads_ <= 0 || depth_ <= 0 ||
      depth_ > static_cast<int>(kMaxAttentionDepth) || (depth_ % 8) != 0 ||
      channels_ != heads_ * depth_ || channels_ <= 0 || (channels_ % 8) != 0) {
    throw Exception(
        "Vulkan attn_qk_softmax requires positive multiple-of-8 depth up to "
        "the Vulkan attention limit and channels=heads*depth.");
  }
}

template <typename DataType>
void AttnQkSoftmaxLayer<DataType>::Eval(CommandRecorder& recorder,
                                        const LayerArenas& arenas, int n,
                                        Tensor qkv, Tensor bias, Tensor output,
                                        uint32_t subgroup_size) const {
  if (n <= 0) throw Exception("Vulkan batch size must be positive.");
  ValidateSubgroupSize(subgroup_size);
  if (64u % (2u * subgroup_size) != 0u) {
    throw Exception("Vulkan attn_qk_softmax requires 2*SG to divide 64.");
  }
  const uint64_t batch = static_cast<uint64_t>(n);
  const uint64_t qkv_bytes = RowsBytes<DataType>(
      CheckedMul(CheckedMul(batch, 64), 3), static_cast<uint64_t>(channels_));
  RequireBytes(qkv, qkv_bytes, "attn_qk_softmax qkv");
  const uint64_t prob_bytes = RowsBytes<DataType>(
      CheckedMul(CheckedMul(batch, static_cast<uint64_t>(heads_)), 64), 64);
  if (has_bias_) RequireBytes(bias, prob_bytes, "attn_qk_softmax bias");
  RequireBytes(output, prob_bytes, "attn_qk_softmax output");
  const uint32_t nsub = 128u / subgroup_size;
  const uint32_t grid_y = static_cast<uint32_t>(DivUp(64, nsub));
  const uint64_t bhn = CheckedMul(batch, static_cast<uint64_t>(heads_));
  const AttnQkSoftmaxPush push{static_cast<uint32_t>(n),
                               static_cast<uint32_t>(heads_),
                               static_cast<uint32_t>(channels_),
                               static_cast<uint32_t>(depth_),
                               has_bias_ ? 1u : 0u,
                               1.0f / std::sqrt(static_cast<float>(depth_))};
  const std::array<BufferSlice, 3> bindings = {
      arenas.activations.Slice(qkv),
      has_bias_ ? arenas.activations.Slice(bias)
                : arenas.activations.Slice(qkv),
      arenas.activations.Slice(output)};
  constexpr KernelId kernel = kIsFp32<DataType> ? KernelId::kAttnQkSoftmaxF32
                                                : KernelId::kAttnQkSoftmax;
  recorder.Dispatch(kernel, static_cast<uint32_t>(bhn), grid_y, 1, push,
                    bindings);
}

template <typename DataType>
AttnAvLayer<DataType>::AttnAvLayer(int heads, int depth, int channels)
    : heads_(heads), depth_(depth), channels_(channels) {
  if (heads_ <= 0 || depth_ <= 0 ||
      depth_ > static_cast<int>(kMaxAttentionDepth) || (depth_ % 8) != 0 ||
      channels_ != heads_ * depth_ || channels_ <= 0 || (channels_ % 8) != 0) {
    throw Exception(
        "Vulkan attn_av requires positive multiple-of-8 depth up to the "
        "Vulkan attention limit and channels=heads*depth.");
  }
}

template <typename DataType>
void AttnAvLayer<DataType>::Eval(CommandRecorder& recorder,
                                 const LayerArenas& arenas, int n, Tensor prob,
                                 Tensor qkv, Tensor output) const {
  if (n <= 0) throw Exception("Vulkan batch size must be positive.");
  const uint64_t batch = static_cast<uint64_t>(n);
  const uint64_t prob_bytes = RowsBytes<DataType>(
      CheckedMul(CheckedMul(batch, static_cast<uint64_t>(heads_)), 64), 64);
  const uint64_t qkv_bytes = RowsBytes<DataType>(
      CheckedMul(CheckedMul(batch, 64), 3), static_cast<uint64_t>(channels_));
  const uint64_t out_bytes = RowsBytes<DataType>(
      CheckedMul(batch, 64), static_cast<uint64_t>(channels_));
  RequireBytes(prob, prob_bytes, "attn_av prob");
  RequireBytes(qkv, qkv_bytes, "attn_av qkv");
  RequireBytes(output, out_bytes, "attn_av output");
  const AttnAvPush push{static_cast<uint32_t>(n), static_cast<uint32_t>(heads_),
                        static_cast<uint32_t>(channels_),
                        static_cast<uint32_t>(depth_)};
  const uint64_t bhn = CheckedMul(batch, static_cast<uint64_t>(heads_));
  const uint32_t grid_y =
      static_cast<uint32_t>(DivUp(static_cast<uint64_t>(depth_), 32u));
  const std::array<BufferSlice, 3> bindings = {
      arenas.activations.Slice(prob), arenas.activations.Slice(qkv),
      arenas.activations.Slice(output)};
  constexpr KernelId kernel =
      kIsFp32<DataType> ? KernelId::kAttnAvF32 : KernelId::kAttnAv;
  recorder.Dispatch(kernel, static_cast<uint32_t>(bhn), grid_y, 1, push,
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

template <typename DataType>
EncoderBlockLayer<DataType>::EncoderBlockLayer(
    const EncoderWeightTensors& weights, Tensor smolgen_global_w, int channels,
    int heads, int depth, int d_model, int dff, int smolgen_compress,
    int smolgen_hidden, int smolgen_outputs,
    ActivationFunction smolgen_activation, ActivationFunction ffn_activation,
    float ln_eps, float alpha, bool use_slm, bool use_fused_attn)
    : smol_compress_(weights.smolgen.compress_w, Tensor{}, channels,
                     smolgen_compress, ACTIVATION_NONE, 0, 0, false, use_slm,
                     false),
      smol_dense1_(weights.smolgen.dense1_w, Tensor{}, 64 * smolgen_compress,
                   smolgen_hidden, ACTIVATION_NONE, 0, 0, false, use_slm,
                   false),
      smol_ln1_(weights.smolgen.dense1_b, weights.smolgen.ln1_gamma,
                weights.smolgen.ln1_beta, smolgen_hidden, smolgen_activation,
                false, true, 1e-3f, 1.0f, use_slm),
      smol_dense2_(weights.smolgen.dense2_w, Tensor{}, smolgen_hidden,
                   smolgen_outputs, ACTIVATION_NONE, 0, 0, false, use_slm,
                   false),
      smol_ln2_(weights.smolgen.dense2_b, weights.smolgen.ln2_gamma,
                weights.smolgen.ln2_beta, smolgen_outputs, smolgen_activation,
                false, true, 1e-3f, 1.0f, use_slm),
      smol_global_(smolgen_global_w, Tensor{}, smolgen_outputs / heads, 4096,
                   ACTIVATION_NONE, 0, 0, false, use_slm, false),
      qkv_(weights.qkv_w, weights.qkv_b, channels, 3 * d_model, ACTIVATION_NONE,
           0, 0, true, use_slm, false),
      attn_qk_(heads, depth, d_model, true),
      attn_av_(heads, depth, d_model),
      dense_(weights.dense_w, Tensor{}, d_model, channels, ACTIVATION_NONE, 0,
             0, false, use_slm, false),
      ln1_(weights.dense_b, weights.ln1_gamma, weights.ln1_beta, channels,
           ACTIVATION_NONE, true, true, ln_eps, alpha, use_slm),
      ffn1_(weights.ffn1_w, weights.ffn1_b, channels, dff, ffn_activation, 0, 0,
            true, use_slm, false),
      ffn2_(weights.ffn2_w, Tensor{}, dff, channels, ACTIVATION_NONE, 0, 0,
            false, use_slm, false),
      ln2_(weights.ffn2_b, weights.ln2_gamma, weights.ln2_beta, channels,
           ACTIVATION_NONE, true, true, ln_eps, alpha, use_slm),
      channels_(channels),
      heads_(heads),
      depth_(depth),
      d_model_(d_model),
      dff_(dff),
      smolgen_compress_(smolgen_compress),
      smolgen_hidden_(smolgen_hidden),
      smolgen_outputs_(smolgen_outputs),
      use_fused_attn_(use_fused_attn) {
  if (channels_ <= 0 || (channels_ % 8) != 0 || heads_ <= 0 || depth_ <= 0 ||
      depth_ > static_cast<int>(kMaxAttentionDepth) || (depth_ % 8) != 0 ||
      d_model_ <= 0 || (d_model_ % 8) != 0 || d_model_ != heads_ * depth_ ||
      dff_ <= 0 || (dff_ % 8) != 0 || smolgen_compress_ <= 0 ||
      (smolgen_compress_ % 8) != 0 || smolgen_hidden_ <= 0 ||
      (smolgen_hidden_ % 8) != 0 || smolgen_outputs_ <= 0 ||
      (smolgen_outputs_ % 8) != 0 || (smolgen_outputs_ % heads_) != 0 ||
      ((smolgen_outputs_ / heads_) % 8) != 0 ||
      (use_fused_attn_ && depth_ != 32)) {
    throw Exception("Unsupported Vulkan attention encoder dimensions.");
  }
}

template <typename DataType>
void EncoderBlockLayer<DataType>::Eval(
    CommandRecorder& recorder, const LayerArenas& arenas, int n, Tensor state,
    Tensor residual, Tensor scratch, Tensor scratch2, Tensor qkv, Tensor probs,
    Tensor smolgen_bias, Tensor smolgen_a, Tensor smolgen_b,
    uint32_t subgroup_size) const {
  if (n <= 0) throw Exception("Vulkan batch size must be positive.");
  const int tokens = static_cast<int>(CheckedMul(static_cast<uint64_t>(n), 64));
  const int heads_rows = static_cast<int>(
      CheckedMul(static_cast<uint64_t>(n), static_cast<uint64_t>(heads_)));
  // Smolgen weight generation first (CUDA EncoderBlock::Eval order).
  smol_compress_.Eval(recorder, arenas, tokens, state, smolgen_a,
                      subgroup_size);
  smol_dense1_.Eval(recorder, arenas, n, smolgen_a, smolgen_b, subgroup_size);
  smol_ln1_.Eval(recorder, arenas, n, smolgen_b, state, smolgen_a,
                 subgroup_size);
  smol_dense2_.Eval(recorder, arenas, n, smolgen_a, smolgen_b, subgroup_size);
  smol_ln2_.Eval(recorder, arenas, n, smolgen_b, state, smolgen_a,
                 subgroup_size);
  // smol_global_ writes smolgen_bias; qkv_ reads state and writes qkv
  // (disjoint), so qkv_'s trailing barrier synchronizes both before
  // self-attention.
  smol_global_.Eval(recorder, arenas, heads_rows, smolgen_a, smolgen_bias,
                    subgroup_size, /*emit_barrier=*/false);
  // Multi-head self-attention.
  qkv_.Eval(recorder, arenas, tokens, state, qkv, subgroup_size);
  if (use_fused_attn_) {
    const AttnQkSoftmaxPush push{static_cast<uint32_t>(n),
                                 static_cast<uint32_t>(heads_),
                                 static_cast<uint32_t>(d_model_),
                                 static_cast<uint32_t>(depth_),
                                 1u,
                                 1.0f / std::sqrt(static_cast<float>(depth_))};
    const std::array<BufferSlice, 3> bindings = {
        arenas.activations.Slice(qkv), arenas.activations.Slice(smolgen_bias),
        arenas.activations.Slice(scratch2)};
    constexpr KernelId fused_kernel =
        kIsFp32<DataType> ? KernelId::kAttnFusedF32 : KernelId::kAttnFused;
    recorder.Dispatch(fused_kernel, static_cast<uint32_t>(heads_rows), 1u, 1u,
                      push, bindings);
  } else {
    attn_qk_.Eval(recorder, arenas, n, qkv, smolgen_bias, probs, subgroup_size);
    attn_av_.Eval(recorder, arenas, n, probs, qkv, scratch2);
  }
  dense_.Eval(recorder, arenas, tokens, scratch2, scratch, subgroup_size);
  ln1_.Eval(recorder, arenas, tokens, scratch, state, residual, subgroup_size);
  // Feed-forward network + second layer norm; updated state lands in `state`.
  ffn1_.Eval(recorder, arenas, tokens, residual, scratch, subgroup_size);
  ffn2_.Eval(recorder, arenas, tokens, scratch, scratch2, subgroup_size);
  ln2_.Eval(recorder, arenas, tokens, scratch2, residual, state, subgroup_size);
}

PolicyMapLayer::PolicyMapLayer(Tensor index, int used_size, bool input_f32)
    : index_(index), used_size_(used_size), input_f32_(input_f32) {
  if (used_size_ <= 0 || (used_size_ % 8) != 0) {
    throw Exception("Vulkan policy map USED must be a positive multiple of 8.");
  }
}

void PolicyMapLayer::Eval(CommandRecorder& recorder, const LayerArenas& arenas,
                          int n, Tensor input, Tensor output,
                          bool emit_barrier) const {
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
  recorder.Dispatch(KernelId::kPolicyMap, grid, 1, 1, push, bindings,
                    emit_barrier);
}

template <typename DataType>
PolicyAttnQkLayer<DataType>::PolicyAttnQkLayer(int d_model, bool use_fast)
    : d_model_(d_model), use_fast_(use_fast) {
  if (d_model_ <= 0 || (d_model_ % 8) != 0) {
    throw Exception("Vulkan policy attention d_model must be a multiple of 8.");
  }
}

template <typename DataType>
void PolicyAttnQkLayer<DataType>::Eval(CommandRecorder& recorder,
                                       const LayerArenas& arenas, int n,
                                       Tensor qk, Tensor logits,
                                       float scale) const {
  if (n <= 0) throw Exception("Vulkan batch size must be positive.");
  const std::array<BufferSlice, 2> bindings = {
      arenas.activations.Slice(qk), arenas.activations.Slice(logits)};
  const PolicyAttnQkPush push{static_cast<uint32_t>(n),
                              static_cast<uint32_t>(d_model_), scale};
  if (use_fast_) {
    constexpr KernelId fast_kernel = kIsFp32<DataType>
                                         ? KernelId::kPolicyAttnQkF32Fast
                                         : KernelId::kPolicyAttnQkF16;
    recorder.Dispatch(fast_kernel, static_cast<uint32_t>(n), 2u, 1u, push,
                      bindings);
    return;
  }
  constexpr KernelId base_kernel =
      kIsFp32<DataType> ? KernelId::kPolicyAttnQkF32 : KernelId::kPolicyAttnQk;
  recorder.Dispatch(base_kernel, static_cast<uint32_t>(n), 64, 1, push,
                    bindings);
}

template <typename DataType>
PromotionLogitsLayer<DataType>::PromotionLogitsLayer(int d_model)
    : d_model_(d_model) {
  if (d_model_ <= 0 || (d_model_ % 8) != 0) {
    throw Exception("Vulkan promotion d_model must be a multiple of 8.");
  }
}

template <typename DataType>
void PromotionLogitsLayer<DataType>::Eval(CommandRecorder& recorder,
                                          const LayerArenas& arenas, int n,
                                          Tensor qk, Tensor promo_w,
                                          Tensor logits) const {
  if (n <= 0) throw Exception("Vulkan batch size must be positive.");
  const std::array<BufferSlice, 3> bindings = {arenas.activations.Slice(logits),
                                               arenas.activations.Slice(qk),
                                               arenas.weights.Slice(promo_w)};
  const PromotionLogitsPush push{static_cast<uint32_t>(n),
                                 static_cast<uint32_t>(d_model_)};
  constexpr KernelId kernel = kIsFp32<DataType> ? KernelId::kPromotionLogitsF32
                                                : KernelId::kPromotionLogits;
  recorder.Dispatch(kernel, static_cast<uint32_t>(n), 1, 1, push, bindings);
}

template <typename DataType>
PolicyEncoderBlockLayer<DataType>::PolicyEncoderBlockLayer(
    const PolicyEncoderWeightTensors& weights, int embedding, int heads,
    int depth, int d_model, int dff, ActivationFunction ffn_activation,
    float ln_eps, float alpha, bool use_slm)
    : qkv_(weights.qkv_w, weights.qkv_b, embedding, 3 * d_model,
           ACTIVATION_NONE, 0, 0, true, use_slm, false),
      attn_qk_(heads, depth, d_model, /*has_bias=*/false),
      attn_av_(heads, depth, d_model),
      dense_(weights.dense_w, Tensor{}, d_model, embedding, ACTIVATION_NONE, 0,
             0, false, use_slm, false),
      ln1_(weights.dense_b, weights.ln1_gamma, weights.ln1_beta, embedding,
           ACTIVATION_NONE, true, true, ln_eps, alpha, use_slm),
      ffn1_(weights.ffn1_w, weights.ffn1_b, embedding, dff, ffn_activation, 0,
            0, true, use_slm, false),
      ffn2_(weights.ffn2_w, Tensor{}, dff, embedding, ACTIVATION_NONE, 0, 0,
            false, use_slm, false),
      ln2_(weights.ffn2_b, weights.ln2_gamma, weights.ln2_beta, embedding,
           ACTIVATION_NONE, true, true, ln_eps, alpha, use_slm),
      embedding_(embedding),
      heads_(heads),
      depth_(depth),
      d_model_(d_model),
      dff_(dff) {
  if (embedding_ <= 0 || (embedding_ % 8) != 0 || heads_ <= 0 || depth_ <= 0 ||
      depth_ > static_cast<int>(kMaxAttentionDepth) || (depth_ % 8) != 0 ||
      d_model_ <= 0 || (d_model_ % 8) != 0 || d_model_ != heads_ * depth_ ||
      dff_ <= 0 || (dff_ % 8) != 0) {
    throw Exception("Unsupported Vulkan policy encoder dimensions.");
  }
}

template <typename DataType>
void PolicyEncoderBlockLayer<DataType>::Eval(CommandRecorder& recorder,
                                             const LayerArenas& arenas, int n,
                                             Tensor state, Tensor residual,
                                             Tensor scratch, Tensor scratch2,
                                             Tensor qkv, Tensor probs,
                                             uint32_t subgroup_size) const {
  if (n <= 0) throw Exception("Vulkan batch size must be positive.");
  const int tokens = static_cast<int>(CheckedMul(static_cast<uint64_t>(n), 64));
  qkv_.Eval(recorder, arenas, tokens, state, qkv, subgroup_size);
  attn_qk_.Eval(recorder, arenas, n, qkv, qkv, probs, subgroup_size);
  attn_av_.Eval(recorder, arenas, n, probs, qkv, scratch2);
  dense_.Eval(recorder, arenas, tokens, scratch2, scratch, subgroup_size);
  ln1_.Eval(recorder, arenas, tokens, scratch, state, residual, subgroup_size);
  ffn1_.Eval(recorder, arenas, tokens, residual, scratch, subgroup_size);
  ffn2_.Eval(recorder, arenas, tokens, scratch, scratch2, subgroup_size);
  ln2_.Eval(recorder, arenas, tokens, scratch2, residual, state, subgroup_size);
}

template <typename DataType>
PolicyAttentionHeadLayer<DataType>::PolicyAttentionHeadLayer(
    GemmLayer<DataType> embed, GemmLayer<DataType> q, GemmLayer<DataType> k,
    Tensor promo_w, PolicyMapLayer map, int d_model, bool use_fast_qk,
    bool fused_qk)
    : embed_(embed),
      q_(q),
      k_(k),
      promo_w_(promo_w),
      map_(map),
      qk_layer_(d_model, use_fast_qk),
      promo_layer_(d_model),
      d_model_(d_model),
      fused_qk_(fused_qk) {
  if (d_model_ <= 0 || (d_model_ % 8) != 0) {
    throw Exception("Vulkan policy attention d_model must be a multiple of 8.");
  }
}

template <typename DataType>
void PolicyAttentionHeadLayer<DataType>::EvalEmbed(
    CommandRecorder& recorder, const LayerArenas& arenas, int n, Tensor input,
    Tensor embed, uint32_t subgroup_size) const {
  if (n <= 0) throw Exception("Vulkan batch size must be positive.");
  const uint64_t rows = CheckedMul(static_cast<uint64_t>(n), 64);
  embed_.Eval(recorder, arenas, static_cast<int>(rows), input, embed,
              subgroup_size);
}

template <typename DataType>
void PolicyAttentionHeadLayer<DataType>::EvalAttention(
    CommandRecorder& recorder, const LayerArenas& arenas, int n, Tensor embed,
    Tensor qk, Tensor logits, Tensor output, uint32_t subgroup_size,
    bool emit_barrier) const {
  if (n <= 0) throw Exception("Vulkan batch size must be positive.");
  const uint64_t rows = CheckedMul(static_cast<uint64_t>(n), 64);
  if (fused_qk_) {
    q_.Eval(recorder, arenas, static_cast<int>(rows), embed, qk, subgroup_size);
  } else {
    // Both GEMMs bind the whole QK buffer (64-byte aligned arena slice); K is
    // written at column d_model via the GEMM push-constant destination offset
    // so no binding ever starts at an unaligned in-buffer offset.
    q_.Eval(recorder, arenas, static_cast<int>(rows), embed, qk, subgroup_size);
    k_.Eval(recorder, arenas, static_cast<int>(rows), embed, qk, subgroup_size);
  }
  qk_layer_.Eval(recorder, arenas, n, qk, logits,
                 1.0f / std::sqrt(static_cast<float>(d_model_)));
  promo_layer_.Eval(recorder, arenas, n, qk, promo_w_, logits);
  map_.Eval(recorder, arenas, n, logits, output, emit_barrier);
}

template <typename DataType>
void PolicyAttentionHeadLayer<DataType>::Eval(
    CommandRecorder& recorder, const LayerArenas& arenas, int n, Tensor input,
    Tensor embed, Tensor qk, Tensor logits, Tensor output,
    uint32_t subgroup_size, bool emit_barrier) const {
  EvalEmbed(recorder, arenas, n, input, embed, subgroup_size);
  EvalAttention(recorder, arenas, n, embed, qk, logits, output, subgroup_size,
                emit_barrier);
}

template <typename DataType>
HeadsLayer<DataType>::HeadsLayer(Tensor value_w, Tensor value_b, Tensor moves_w,
                                 Tensor moves_b, int hidden_value,
                                 int hidden_moves, bool wdl)
    : value_w_(value_w),
      value_b_(value_b),
      moves_w_(moves_w),
      moves_b_(moves_b),
      hidden_value_(hidden_value),
      hidden_moves_(hidden_moves),
      wdl_(wdl) {
  if (hidden_value_ <= 0 || (hidden_value_ % 8) != 0 || hidden_moves_ < 0 ||
      (hidden_moves_ % 8) != 0) {
    throw Exception(
        "Vulkan heads hidden sizes must be non-negative multiples of 8.");
  }
}

template <typename DataType>
void HeadsLayer<DataType>::Eval(CommandRecorder& recorder,
                                const LayerArenas& arenas, int n,
                                Tensor value_hidden, Tensor moves_hidden,
                                Tensor wdl, Tensor mlh, uint32_t subgroup_size,
                                bool emit_barrier) const {
  if (n <= 0) throw Exception("Vulkan batch size must be positive.");
  const uint32_t nsub = 128u / subgroup_size;
  const uint32_t grid = BatchGrid(n, nsub);
  const uint32_t flags = wdl_ ? 0u : 2u;
  const HeadsWdlMlhPush push{static_cast<uint32_t>(n),
                             static_cast<uint32_t>(hidden_value_),
                             static_cast<uint32_t>(hidden_moves_), flags};
  const bool has_mlh = hidden_moves_ > 0;
  const std::array<BufferSlice, 8> bindings = {
      arenas.activations.Slice(value_hidden),
      arenas.activations.Slice(has_mlh ? moves_hidden : value_hidden),
      arenas.weights.Slice(value_w_),
      arenas.weights.Slice(value_b_),
      arenas.weights.Slice(has_mlh ? moves_w_ : value_w_),
      arenas.weights.Slice(has_mlh ? moves_b_ : value_b_),
      arenas.io.Slice(wdl),
      arenas.io.Slice(mlh)};
  constexpr KernelId kernel =
      kIsFp32<DataType> ? KernelId::kHeadsWdlMlhF32 : KernelId::kHeadsWdlMlh;
  recorder.Dispatch(kernel, grid, 1, 1, push, bindings, emit_barrier);
}

template <typename DataType>
ResidualBlockLayer<DataType>::ResidualBlockLayer(Conv3x3Layer<DataType> conv1,
                                                 Conv3x3Layer<DataType> conv2,
                                                 SeUnitLayer<DataType> se)
    : conv1_(conv1), conv2_(conv2), se_(se) {}

template <typename DataType>
ResidualBlockLayer<DataType>::ResidualBlockLayer(Conv3x3Layer<DataType> conv1,
                                                 Conv3x3Layer<DataType> conv2,
                                                 int channels,
                                                 ActivationFunction activation)
    : conv1_(conv1),
      conv2_(conv2),
      channels_(channels),
      activation_(ActivationId(activation)) {
  if (channels_ <= 0 || (channels_ % 8) != 0) {
    throw Exception(
        "Vulkan residual channels must be positive multiples of 8.");
  }
}

template <typename DataType>
void ResidualBlockLayer<DataType>::Eval(CommandRecorder& recorder,
                                        const LayerArenas& arenas, int n,
                                        Tensor residual, Tensor conv_hidden,
                                        Tensor conv_out,
                                        uint32_t subgroup_size) const {
  conv1_.Eval(recorder, arenas, n, residual, conv_hidden, subgroup_size);
  conv2_.Eval(recorder, arenas, n, conv_hidden, conv_out, subgroup_size);
  if (se_.has_value()) {
    se_->Eval(recorder, arenas, n, conv_out, residual, conv_hidden);
    return;
  }
  const uint64_t total = CheckedMul(CheckedMul(static_cast<uint64_t>(n), 64u),
                                    static_cast<uint64_t>(channels_));
  const uint32_t grid = static_cast<uint32_t>(DivUp(total, 8u * 256u));
  const ResidualActPush push{static_cast<uint32_t>(total),
                             static_cast<uint32_t>(channels_), activation_, 0u};
  const std::array<BufferSlice, 4> bindings = {
      arenas.activations.Slice(conv_out), arenas.activations.Slice(residual),
      arenas.activations.Slice(conv_out),
      arenas.activations.Slice(conv_hidden)};
  constexpr KernelId kernel =
      kIsFp32<DataType> ? KernelId::kResidualActF32 : KernelId::kResidualAct;
  recorder.Dispatch(kernel, grid, 1, 1, push, bindings);
}

template <typename DataType>
PolicyHeadLayer<DataType>::PolicyHeadLayer(Conv3x3Layer<DataType> conv1,
                                           Conv3x3Layer<DataType> conv2,
                                           PolicyMapLayer map)
    : conv1_(conv1), conv2_(conv2), map_(map) {}

template <typename DataType>
void PolicyHeadLayer<DataType>::Eval(CommandRecorder& recorder,
                                     const LayerArenas& arenas, int n,
                                     Tensor input, Tensor scratch1,
                                     Tensor scratch2, Tensor output,
                                     uint32_t subgroup_size) const {
  conv1_.Eval(recorder, arenas, n, input, scratch1, subgroup_size);
  conv2_.Eval(recorder, arenas, n, scratch1, scratch2, subgroup_size);
  map_.Eval(recorder, arenas, n, scratch2, output);
}

template <typename DataType>
DensePolicyHeadLayer<DataType>::DensePolicyHeadLayer(GemmLayer<DataType> conv,
                                                     GemmLayer<DataType> fc,
                                                     PolicyMapLayer map)
    : conv_(conv), fc_(fc), map_(map) {}

template <typename DataType>
void DensePolicyHeadLayer<DataType>::Eval(CommandRecorder& recorder,
                                          const LayerArenas& arenas, int n,
                                          Tensor input, Tensor scratch,
                                          Tensor logits_f32, Tensor output,
                                          uint32_t subgroup_size,
                                          bool emit_barrier) const {
  const int rows = static_cast<int>(CheckedMul(static_cast<uint64_t>(n), 64));
  conv_.Eval(recorder, arenas, rows, input, scratch, subgroup_size);
  fc_.Eval(recorder, arenas, n, scratch, logits_f32, subgroup_size);
  map_.Eval(recorder, arenas, n, logits_f32, output, emit_barrier);
}

namespace {

template <typename DataType>
void DispatchWinogradGemm(CommandRecorder& recorder, const LayerArenas& arenas,
                          int n, int in_channels, int out_channels,
                          Tensor weights, Tensor v_in, Tensor m_out) {
  if (n <= 0) throw Exception("Vulkan batch size must be positive.");
  if (in_channels <= 0 || (in_channels % 8) != 0 || out_channels <= 0 ||
      (out_channels % 8) != 0) {
    throw Exception(
        "Vulkan Winograd GEMM channels must be positive multiples of 8.");
  }
  const uint32_t m_rows =
      static_cast<uint32_t>(CheckedMul(static_cast<uint64_t>(n), 4));
  const uint32_t k = static_cast<uint32_t>(in_channels);
  const uint32_t out_c = static_cast<uint32_t>(out_channels);
  RequireBytes(weights, CheckedMul(36u, RowsBytes<DataType>(k, out_c)),
               "Winograd GEMM weight");
  RequireBytes(v_in, CheckedMul(36u, RowsBytes<DataType>(m_rows, k)),
               "Winograd GEMM input");
  RequireBytes(m_out, CheckedMul(36u, RowsBytes<DataType>(m_rows, out_c)),
               "Winograd GEMM output");
  const bool use_small = m_rows <= 32u;
  const uint32_t bm = use_small ? 16u : 64u;
  const uint32_t grid_x = static_cast<uint32_t>(DivUp(m_rows, bm));
  const uint32_t grid_y = static_cast<uint32_t>(DivUp(out_c, 64u));
  // For FP16: A/W strides are f16vec4 units, C_STRIDE is uint (fp16-pair)
  // units. For FP32: A/W/C strides are all vec4 units.
  const uint32_t c_stride =
      kIsFp32<DataType> ? (m_rows * (out_c >> 2u)) : (m_rows * (out_c >> 1u));
  const GemmF16SlmPush push{
      m_rows,
      k,
      out_c,
      out_c,
      0u,  // ACT_NONE
      0u,  // no bias, no skip
      0u,  // dst_col_offset
      36u,
      m_rows * (k >> 2u),  // A_STRIDE (vec4 / f16vec4 units)
      k * (out_c >> 2u),   // W_STRIDE (vec4 / f16vec4 units)
      c_stride,
      1.0f};
  const std::array<BufferSlice, 5> bindings = {
      arenas.activations.Slice(v_in), arenas.weights.Slice(weights),
      arenas.weights.Slice(weights), arenas.activations.Slice(v_in),
      arenas.activations.Slice(m_out)};
  if (m_rows <= 8u && k >= 256u) {
    const uint32_t tiny_grid_y = static_cast<uint32_t>(DivUp(out_c, 16u));
    constexpr KernelId tiny_kernel =
        kIsFp32<DataType> ? KernelId::kGemmF32TinyM : KernelId::kGemmF16TinyM;
    recorder.Dispatch(tiny_kernel, 1u, tiny_grid_y, 36u, push, bindings);
    return;
  }
  if constexpr (kIsFp32<DataType>) {
    recorder.Dispatch(
        use_small ? KernelId::kGemmF32SlmSmall : KernelId::kGemmF32Slm, grid_x,
        grid_y, 36u, push, bindings);
  } else {
    // Small-channel Winograd convolutions (e.g. C=16/32 ResNets) waste
    // 75-87.5% of lanes/K-steps in BN=64, BK=32; use BN=16, BK=16.
    if (k <= 32u || out_c <= 32u) {
      const uint32_t c16_gx = static_cast<uint32_t>(DivUp(m_rows, 64u));
      const uint32_t c16_gy = static_cast<uint32_t>(DivUp(out_c, 16u));
      recorder.Dispatch(KernelId::kGemmF16SlmWinoC16, c16_gx, c16_gy, 36u, push,
                        bindings);
      return;
    }
    const KernelId gemm_kernel =
        use_small ? KernelId::kGemmF16SlmSmall : KernelId::kGemmF16Slm;
    recorder.Dispatch(gemm_kernel, grid_x, grid_y, 36u, push, bindings);
  }
}

template <typename DataType>
void DispatchWinogradInputTransform(CommandRecorder& recorder,
                                    const LayerArenas& arenas, int n,
                                    int channels, Tensor source,
                                    Tensor destination) {
  const uint32_t nb = static_cast<uint32_t>(n);
  const WinogradInputPush in_push{nb, static_cast<uint32_t>(channels)};
  const std::array<BufferSlice, 2> in_bindings = {
      arenas.activations.Slice(source), arenas.activations.Slice(destination)};
  constexpr KernelId kernel = kIsFp32<DataType> ? KernelId::kWinogradInputF32
                                                : KernelId::kWinogradInput;
  recorder.Dispatch(
      kernel,
      static_cast<uint32_t>(DivUp(static_cast<uint64_t>(channels), 64u)),
      nb * 4u, 1u, in_push, in_bindings);
}

}  // namespace

template <typename DataType>
WinogradInputConvLayer<DataType>::WinogradInputConvLayer(
    Tensor weights, Tensor bias, int input_channels, int output_channels,
    ActivationFunction activation)
    : weights_(weights),
      bias_(bias),
      input_channels_(input_channels),
      output_channels_(output_channels),
      activation_(ActivationId(activation)) {
  if (input_channels_ <= 0 || (input_channels_ % 8) != 0 ||
      output_channels_ <= 0 || (output_channels_ % 8) != 0) {
    throw Exception(
        "Vulkan Winograd input conv channels must be positive multiples of 8.");
  }
  RequireBytes(weights_,
               CheckedMul(36u, RowsBytes<DataType>(
                                   static_cast<uint64_t>(input_channels_),
                                   static_cast<uint64_t>(output_channels_))),
               "Winograd input weight");
  RequireBytes(
      bias_, CheckedMul(static_cast<uint64_t>(output_channels_), sizeof(float)),
      "Winograd input bias");
}

template <typename DataType>
void WinogradInputConvLayer<DataType>::Eval(CommandRecorder& recorder,
                                            const LayerArenas& arenas, int n,
                                            Tensor x_nhwc, Tensor v_buf,
                                            Tensor m_buf, Tensor y_out) const {
  if (n <= 0) throw Exception("Vulkan batch size must be positive.");
  const uint32_t nb = static_cast<uint32_t>(n);
  DispatchWinogradInputTransform<DataType>(recorder, arenas, n, input_channels_,
                                           x_nhwc, v_buf);

  DispatchWinogradGemm<DataType>(recorder, arenas, n, input_channels_,
                                 output_channels_, weights_, v_buf, m_buf);

  // FLAGS=3: write both NHWC skip (y_out) and block-0 conv1 V (v_buf).
  const WinogradOutInPush out_push{nb, static_cast<uint32_t>(output_channels_),
                                   activation_, 3u};
  const std::array<BufferSlice, 5> out_bindings = {
      arenas.activations.Slice(m_buf), arenas.weights.Slice(bias_),
      arenas.activations.Slice(y_out), arenas.activations.Slice(v_buf),
      arenas.activations.Slice(m_buf)};
  constexpr KernelId out_in_kernel = kIsFp32<DataType>
                                         ? KernelId::kWinogradOutInF32
                                         : KernelId::kWinogradOutIn;
  recorder.Dispatch(out_in_kernel,
                    static_cast<uint32_t>(
                        DivUp(static_cast<uint64_t>(output_channels_), 32u)),
                    nb, 1u, out_push, out_bindings);
}

template <typename DataType>
WinogradResidualBlockLayer<DataType>::WinogradResidualBlockLayer(
    const ResidualWeightTensors& weights, int channels, int se_hidden,
    ActivationFunction activation, bool write_v_next)
    : conv1_w_(weights.conv1_w),
      conv1_b_(weights.conv1_b),
      conv2_w_(weights.conv2_w),
      conv2_b_(weights.conv2_b),
      se_w1_(weights.se_w1),
      se_b1_(weights.se_b1),
      se_b1b2_(weights.se_b1b2),
      se_w2_(weights.se_w2),
      se_b2_(weights.se_b2),
      channels_(channels),
      se_hidden_(se_hidden),
      activation_(ActivationId(activation)),
      has_se_(weights.has_se),
      write_v_next_(write_v_next),
      fused_se_(kIsFp16<DataType> && weights.has_se && channels > 0 &&
                channels <= 192 && (channels % 8) == 0 && se_hidden > 0 &&
                (se_hidden % 8) == 0 &&
                se_hidden <= static_cast<int>(kMaxWinogradFusedSeHidden)) {
  if (channels_ <= 0 || channels_ > static_cast<int>(kMaxSeChannels) ||
      (channels_ % 8) != 0) {
    throw Exception("Unsupported Vulkan Winograd residual channels.");
  }
  if (has_se_ && !fused_se_) {
    se_unit_.emplace(weights.se_w1, weights.se_b1, weights.se_w2, weights.se_b2,
                     channels, se_hidden, activation,
                     /*transposed_weights=*/true);
  }
}

template <typename DataType>
void WinogradResidualBlockLayer<DataType>::Eval(
    CommandRecorder& recorder, const LayerArenas& arenas, int n, Tensor skip,
    Tensor y_out, Tensor v_buf, Tensor m_buf, Tensor se_gap, Tensor se_sb,
    Tensor y_tmp) const {
  if (n <= 0) throw Exception("Vulkan batch size must be positive.");
  const uint32_t nb = static_cast<uint32_t>(n);
  const uint32_t c = static_cast<uint32_t>(channels_);
  constexpr KernelId out_in_kernel = kIsFp32<DataType>
                                         ? KernelId::kWinogradOutInF32
                                         : KernelId::kWinogradOutIn;

  DispatchWinogradGemm<DataType>(recorder, arenas, n, channels_, channels_,
                                 conv1_w_, v_buf, m_buf);

  // FLAGS=2: fused conv1 OutputTransform + bias + act + conv2 InputTransform.
  const WinogradOutInPush out1_push{nb, c, activation_, 2u};
  const std::array<BufferSlice, 5> out1_bindings = {
      arenas.activations.Slice(m_buf), arenas.weights.Slice(conv1_b_),
      arenas.activations.Slice(y_out), arenas.activations.Slice(v_buf),
      arenas.activations.Slice(m_buf)};
  recorder.Dispatch(out_in_kernel, static_cast<uint32_t>(DivUp(c, 32u)), nb, 1u,
                    out1_push, out1_bindings);

  DispatchWinogradGemm<DataType>(recorder, arenas, n, channels_, channels_,
                                 conv2_w_, v_buf, m_buf);

  if (!has_se_) {
    const uint32_t flags = 1u | (write_v_next_ ? 2u : 0u) | 4u;
    const WinogradOutInPush out2_push{nb, c, activation_, flags};
    const std::array<BufferSlice, 5> out2_bindings = {
        arenas.activations.Slice(m_buf), arenas.weights.Slice(conv2_b_),
        arenas.activations.Slice(y_out), arenas.activations.Slice(v_buf),
        arenas.activations.Slice(skip)};
    recorder.Dispatch(out_in_kernel, static_cast<uint32_t>(DivUp(c, 32u)), nb,
                      1u, out2_push, out2_bindings);
    return;
  }

  if constexpr (kIsFp16<DataType>) {
    if (fused_se_) {
      const KernelId se_kernel =
          (channels_ <= 32)
              ? KernelId::kWinogradOutSe32
              : ((channels_ <= 128) ? KernelId::kWinogradOutSe128
                                    : KernelId::kWinogradOutSe192);
      const WinogradOutSePush se_push{nb, c, static_cast<uint32_t>(se_hidden_),
                                      activation_, write_v_next_ ? 1u : 0u};
      const std::array<BufferSlice, 8> se_bindings = {
          arenas.activations.Slice(m_buf), arenas.weights.Slice(conv2_b_),
          arenas.activations.Slice(skip),  arenas.weights.Slice(se_w1_),
          arenas.weights.Slice(se_b1b2_),  arenas.weights.Slice(se_w2_),
          arenas.activations.Slice(y_out), arenas.activations.Slice(v_buf)};
      recorder.Dispatch(se_kernel, nb, 1u, 1u, se_push, se_bindings);
      return;
    }
  }

  // Pipelined Winograd+SE path for arbitrary C/SEK (and all FP32 SE blocks):
  //   1) winograd_out_gap writes conv2 NHWC output to y_tmp and FP32 GAP to
  //      se_gap (eliminates SE unit's full [NB][64][C] DRAM read for GAP).
  //   2) se_fc computes sigmoid(scale) and bias into se_sb from se_gap.
  //   3) se_apply_wino_in reads y_tmp/skip/se_sb readonly, writes y_out and
  //      optionally fuses the next block's Winograd input transform into v_buf.
  if (se_gap.bytes != 0 && se_sb.bytes != 0 && y_tmp.bytes != 0) {
    const uint32_t grid_x = static_cast<uint32_t>(DivUp(c, 32u));
    const WinogradOutInPush gap_push{nb, c, 0u, 0u};
    const std::array<BufferSlice, 4> gap_bindings = {
        arenas.activations.Slice(m_buf), arenas.weights.Slice(conv2_b_),
        arenas.activations.Slice(y_tmp), arenas.activations.Slice(se_gap)};
    constexpr KernelId gap_kernel = kIsFp32<DataType>
                                        ? KernelId::kWinogradOutGapF32
                                        : KernelId::kWinogradOutGap;
    recorder.Dispatch(gap_kernel, grid_x, nb, 1u, gap_push, gap_bindings);

    const SeUnitPush fc_push{nb, c, static_cast<uint32_t>(se_hidden_),
                             activation_, 0u};
    const std::array<BufferSlice, 6> fc_bindings = {
        arenas.activations.Slice(se_gap), arenas.weights.Slice(se_w1_),
        arenas.weights.Slice(se_b1_),     arenas.weights.Slice(se_w2_),
        arenas.weights.Slice(se_b2_),     arenas.activations.Slice(se_sb)};
    constexpr KernelId fc_kernel =
        kIsFp32<DataType> ? KernelId::kSeFcF32 : KernelId::kSeFc;
    recorder.Dispatch(fc_kernel, nb, 1u, 1u, fc_push, fc_bindings);

    const WinogradOutInPush apply_push{nb, c, activation_,
                                       write_v_next_ ? 1u : 0u};
    const std::array<BufferSlice, 5> apply_bindings = {
        arenas.activations.Slice(y_tmp), arenas.activations.Slice(skip),
        arenas.activations.Slice(se_sb), arenas.activations.Slice(y_out),
        arenas.activations.Slice(v_buf)};
    constexpr KernelId apply_kernel = kIsFp32<DataType>
                                          ? KernelId::kSeApplyWinoInF32
                                          : KernelId::kSeApplyWinoIn;
    recorder.Dispatch(apply_kernel, grid_x, nb, 1u, apply_push, apply_bindings);
    return;
  }

  // Fallback generic Winograd residual path when se_gap/se_sb are omitted.
  const WinogradOutInPush out2_push{nb, c, 0u /*ACT_NONE*/, 1u};
  const std::array<BufferSlice, 5> out2_bindings = {
      arenas.activations.Slice(m_buf), arenas.weights.Slice(conv2_b_),
      arenas.activations.Slice(v_buf), arenas.activations.Slice(m_buf),
      arenas.activations.Slice(m_buf)};
  recorder.Dispatch(out_in_kernel, static_cast<uint32_t>(DivUp(c, 32u)), nb, 1u,
                    out2_push, out2_bindings);
  se_unit_->Eval(recorder, arenas, n, v_buf, skip, y_out);
  if (write_v_next_) {
    DispatchWinogradInputTransform<DataType>(recorder, arenas, n, channels_,
                                             y_out, v_buf);
  }
}

template <typename DataType>
WinogradPolicyHeadLayer<DataType>::WinogradPolicyHeadLayer(
    Tensor policy1_w, Tensor policy1_b, Tensor policy2_w, Tensor policy2_b,
    int channels, int policy_channels, ActivationFunction activation,
    PolicyMapLayer map)
    : policy1_w_(policy1_w),
      policy1_b_(policy1_b),
      policy2_w_(policy2_w),
      policy2_b_(policy2_b),
      channels_(channels),
      policy_channels_(policy_channels),
      activation_(ActivationId(activation)),
      map_(map) {
  if (channels_ <= 0 || (channels_ % 8) != 0 || policy_channels_ <= 0 ||
      (policy_channels_ % 8) != 0) {
    throw Exception(
        "Vulkan Winograd policy head channels must be positive multiples of "
        "8.");
  }
  RequireBytes(
      policy1_w_,
      CheckedMul(36u, RowsBytes<DataType>(static_cast<uint64_t>(channels_),
                                          static_cast<uint64_t>(channels_))),
      "Winograd policy1 weight");
  RequireBytes(policy1_b_,
               CheckedMul(static_cast<uint64_t>(channels_), sizeof(float)),
               "Winograd policy1 bias");
  RequireBytes(policy2_w_,
               CheckedMul(36u, RowsBytes<DataType>(
                                   static_cast<uint64_t>(channels_),
                                   static_cast<uint64_t>(policy_channels_))),
               "Winograd policy2 weight");
  RequireBytes(
      policy2_b_,
      CheckedMul(static_cast<uint64_t>(policy_channels_), sizeof(float)),
      "Winograd policy2 bias");
}

template <typename DataType>
void WinogradPolicyHeadLayer<DataType>::Eval(CommandRecorder& recorder,
                                             const LayerArenas& arenas, int n,
                                             Tensor v_buf, Tensor m_buf,
                                             Tensor nhwc_scratch,
                                             Tensor output) const {
  if (n <= 0) throw Exception("Vulkan batch size must be positive.");
  const uint32_t nb = static_cast<uint32_t>(n);
  constexpr KernelId out_in_kernel = kIsFp32<DataType>
                                         ? KernelId::kWinogradOutInF32
                                         : KernelId::kWinogradOutIn;

  DispatchWinogradGemm<DataType>(recorder, arenas, n, channels_, channels_,
                                 policy1_w_, v_buf, m_buf);
  const WinogradOutInPush p1_push{nb, static_cast<uint32_t>(channels_),
                                  activation_, 2u};
  const std::array<BufferSlice, 5> p1_bindings = {
      arenas.activations.Slice(m_buf), arenas.weights.Slice(policy1_b_),
      arenas.activations.Slice(nhwc_scratch), arenas.activations.Slice(v_buf),
      arenas.activations.Slice(m_buf)};
  recorder.Dispatch(
      out_in_kernel,
      static_cast<uint32_t>(DivUp(static_cast<uint64_t>(channels_), 32u)), nb,
      1u, p1_push, p1_bindings);

  DispatchWinogradGemm<DataType>(recorder, arenas, n, channels_,
                                 policy_channels_, policy2_w_, v_buf, m_buf);
  const WinogradOutInPush p2_push{nb, static_cast<uint32_t>(policy_channels_),
                                  0u, 1u};  // ACT_NONE, NHWC write only
  const std::array<BufferSlice, 5> p2_bindings = {
      arenas.activations.Slice(m_buf), arenas.weights.Slice(policy2_b_),
      arenas.activations.Slice(nhwc_scratch), arenas.activations.Slice(v_buf),
      arenas.activations.Slice(m_buf)};
  recorder.Dispatch(out_in_kernel,
                    static_cast<uint32_t>(
                        DivUp(static_cast<uint64_t>(policy_channels_), 32u)),
                    nb, 1u, p2_push, p2_bindings);

  map_.Eval(recorder, arenas, n, nhwc_scratch, output);
}

template <typename DataType>
FcHeadLayer<DataType>::FcHeadLayer(GemmLayer<DataType> conv,
                                   GemmLayer<DataType> fc)
    : conv_(conv), fc_(fc) {}

template <typename DataType>
void FcHeadLayer<DataType>::Eval(CommandRecorder& recorder,
                                 const LayerArenas& arenas, int n, Tensor input,
                                 Tensor scratch, Tensor output,
                                 uint32_t subgroup_size) const {
  const int rows = static_cast<int>(
      CheckedMul(static_cast<uint64_t>(n), 64));  // safe for n <= max_batch
  conv_.Eval(recorder, arenas, rows, input, scratch, subgroup_size);
  fc_.Eval(recorder, arenas, n, scratch, output, subgroup_size);
}

template class Conv3x3Layer<fp16>;
template class Conv3x3Layer<float>;
template class SeUnitLayer<fp16>;
template class SeUnitLayer<float>;
template class GemmLayer<fp16>;
template class GemmLayer<float>;
template class InputPreprocessAttnLayer<fp16>;
template class InputPreprocessAttnLayer<float>;
template class InputGatingLayer<fp16>;
template class InputGatingLayer<float>;
template class LayernormLayer<fp16>;
template class LayernormLayer<float>;
template class AttnQkSoftmaxLayer<fp16>;
template class AttnQkSoftmaxLayer<float>;
template class AttnAvLayer<fp16>;
template class AttnAvLayer<float>;
template class EncoderBlockLayer<fp16>;
template class EncoderBlockLayer<float>;
template class PolicyAttnQkLayer<fp16>;
template class PolicyAttnQkLayer<float>;
template class PromotionLogitsLayer<fp16>;
template class PromotionLogitsLayer<float>;
template class PolicyEncoderBlockLayer<fp16>;
template class PolicyEncoderBlockLayer<float>;
template class PolicyAttentionHeadLayer<fp16>;
template class PolicyAttentionHeadLayer<float>;
template class HeadsLayer<fp16>;
template class HeadsLayer<float>;
template class ResidualBlockLayer<fp16>;
template class ResidualBlockLayer<float>;
template class PolicyHeadLayer<fp16>;
template class PolicyHeadLayer<float>;
template class DensePolicyHeadLayer<fp16>;
template class DensePolicyHeadLayer<float>;
template class WinogradInputConvLayer<fp16>;
template class WinogradInputConvLayer<float>;
template class WinogradResidualBlockLayer<fp16>;
template class WinogradResidualBlockLayer<float>;
template class WinogradPolicyHeadLayer<fp16>;
template class WinogradPolicyHeadLayer<float>;
template class FcHeadLayer<fp16>;
template class FcHeadLayer<float>;

}  // namespace vulkan_backend
}  // namespace lczero
