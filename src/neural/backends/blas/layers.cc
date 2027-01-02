/*
 This file is part of Leela Chess Zero.
 Copyright (C) 2018-2026 The LCZero Authors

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

#include "neural/backends/blas/layers.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>

#include "neural/backends/blas/blas.h"
#include "neural/backends/blas/convolution1.h"
#include "neural/backends/blas/encoder.h"
#include "neural/backends/blas/fully_connected_layer.h"
#include "neural/backends/blas/se_unit.h"
#include "neural/tables/attention_policy_map.h"
#include "utils/exception.h"

#ifdef USE_ISPC
#include "activation_ispc.h"
#endif

namespace lczero {
namespace blas_backend {
namespace {

template <typename T>
using EigenMatrixMap =
    Eigen::Map<Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>>;
template <typename T>
using ConstEigenMatrixMap =
    Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>>;
template <typename T>
using EigenStridedMatrixMap =
    Eigen::Map<Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>, 0,
               Eigen::OuterStride<>>;
template <typename T>
using ConstEigenStridedMatrixMap =
    Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>, 0,
               Eigen::OuterStride<>>;

inline bool UseCustomFp32Gemm(SimdIsa simd_isa) {
#if defined(USE_BLAS) && defined(USE_BLAS_AVX)
  return simd_isa != SimdIsa::kNone;
#elif defined(USE_BLAS)
  (void)simd_isa;
  return false;
#else
  (void)simd_isa;
  return true;
#endif
}

#if !defined(USE_BLAS) && defined(USE_BLAS_AVX)
void RunStridedMhaQk(size_t batch_size, size_t heads, size_t head_dim,
                     size_t d_model, float scaling, bool has_smolgen,
                     const float* q_all, const float* k_all, float* qk_all,
                     BlasThreadPool* pool) {
  const size_t total_heads = batch_size * heads;
  auto run_heads = [&](size_t head_begin, size_t head_end, size_t /*tid*/) {
    for (size_t linear_head = head_begin; linear_head < head_end;
         ++linear_head) {
      const size_t batch = linear_head / heads;
      const size_t head_index = linear_head % heads;
      const float* q_head =
          q_all + batch * kSquares * d_model + head_index * head_dim;
      const float* k_head =
          k_all + batch * kSquares * d_model + head_index * head_dim;
      float* qk_head = qk_all + linear_head * kSquares * kSquares;
      for (size_t q_sq = 0; q_sq < kSquares; ++q_sq) {
        const float* q_row = q_head + q_sq * d_model;
        float* qk_row = qk_head + q_sq * kSquares;
        for (size_t k_sq = 0; k_sq < kSquares; ++k_sq) {
          const float* k_row = k_head + k_sq * d_model;
          float sum = 0.0f;
          for (size_t dim = 0; dim < head_dim; ++dim) {
            sum += q_row[dim] * k_row[dim];
          }
          qk_row[k_sq] = (has_smolgen ? qk_row[k_sq] : 0.0f) + scaling * sum;
        }
      }
    }
  };
  if (pool && pool->num_threads() > 1 && total_heads >= 2) {
    pool->ParallelFor(total_heads, 1, run_heads);
  } else {
    run_heads(0, total_heads, 0);
  }
}

void RunStridedMhaAttnV(size_t batch_size, size_t heads, size_t head_dim,
                        size_t d_model, const float* qk_all, const float* v_all,
                        float* attn_all, BlasThreadPool* pool) {
  const size_t total_heads = batch_size * heads;
  auto run_heads = [&](size_t head_begin, size_t head_end, size_t /*tid*/) {
    for (size_t linear_head = head_begin; linear_head < head_end;
         ++linear_head) {
      const size_t batch = linear_head / heads;
      const size_t head_index = linear_head % heads;
      const float* prob_head = qk_all + linear_head * kSquares * kSquares;
      const float* v_head =
          v_all + batch * kSquares * d_model + head_index * head_dim;
      float* out_head =
          attn_all + batch * kSquares * d_model + head_index * head_dim;
      for (size_t q_sq = 0; q_sq < kSquares; ++q_sq) {
        float* out_row = out_head + q_sq * d_model;
        std::memset(out_row, 0, head_dim * sizeof(float));
        const float* prob_row = prob_head + q_sq * kSquares;
        for (size_t v_sq = 0; v_sq < kSquares; ++v_sq) {
          const float prob = prob_row[v_sq];
          const float* v_row = v_head + v_sq * d_model;
          for (size_t dim = 0; dim < head_dim; ++dim) {
            out_row[dim] += prob * v_row[dim];
          }
        }
      }
    }
  };
  if (pool && pool->num_threads() > 1 && total_heads >= 2) {
    pool->ParallelFor(total_heads, 1, run_heads);
  } else {
    run_heads(0, total_heads, 0);
  }
}
#endif  // !USE_BLAS && USE_BLAS_AVX

void RunPrepAttentionInputPeMap(size_t batch_size, size_t input_channels,
                                size_t pe_channels, const float* input_nchw,
                                const float* pos_encoding, float* output_nhwc,
                                BlasThreadPool* pool, SimdIsa simd_isa) {
  const size_t embedding_input_size = input_channels + pe_channels;
  auto run_slice = [&](size_t batch_begin, size_t batch_end, size_t /*tid*/) {
    const size_t count = batch_end - batch_begin;
    const float* src = input_nchw + batch_begin * kSquares * input_channels;
    float* dst = output_nhwc + batch_begin * kSquares * embedding_input_size;
#ifdef LC0_HAS_AVX512_FP32
    if (simd_isa == SimdIsa::kAvx512) {
      PrepAttentionInputPeMapAvx512(count, input_channels, pe_channels, src,
                                    pos_encoding, dst);
      return;
    }
#endif
#ifdef LC0_HAS_AVX2_FP32
    if (simd_isa == SimdIsa::kAvx2) {
      PrepAttentionInputPeMapAvx2(count, input_channels, pe_channels, src,
                                  pos_encoding, dst);
      return;
    }
#endif
    (void)simd_isa;
    for (size_t batch = 0; batch < count; ++batch) {
      for (size_t square = 0; square < kSquares; ++square) {
        float* row = dst + (batch * kSquares + square) * embedding_input_size;
        for (size_t channel = 0; channel < input_channels; ++channel) {
          row[channel] =
              src[batch * kSquares * input_channels + channel * kSquares +
                  square];
        }
        for (size_t channel = 0; channel < pe_channels; ++channel) {
          row[input_channels + channel] =
              pos_encoding[square * pe_channels + channel];
        }
      }
    }
  };

  if (pool && pool->num_threads() > 1 && batch_size >= 4 &&
      simd_isa != SimdIsa::kNone) {
    pool->ParallelFor(batch_size, 2, run_slice);
  } else {
    run_slice(0, batch_size, 0);
  }
}

[[maybe_unused]] void RunApplyInputGating(size_t batch_size,
                                          size_t embedding_size,
                         float* flow_nhwc, const float* mult_nhwc,
                         const float* add_nhwc, BlasThreadPool* pool,
                         SimdIsa simd_isa) {
  auto run_slice = [&](size_t batch_begin, size_t batch_end, size_t /*tid*/) {
    const size_t count = batch_end - batch_begin;
    float* flow_slice = flow_nhwc + batch_begin * kSquares * embedding_size;
#ifdef LC0_HAS_AVX512_FP32
    if (simd_isa == SimdIsa::kAvx512) {
      ApplyInputGatingAvx512(count, embedding_size, flow_slice, mult_nhwc,
                             add_nhwc);
      return;
    }
#endif
#ifdef LC0_HAS_AVX2_FP32
    if (simd_isa == SimdIsa::kAvx2) {
      ApplyInputGatingAvx2(count, embedding_size, flow_slice, mult_nhwc,
                           add_nhwc);
      return;
    }
#endif
    (void)simd_isa;
    const size_t board_stride = kSquares * embedding_size;
    for (size_t batch = 0; batch < count; ++batch) {
      float* board = flow_slice + batch * board_stride;
      for (size_t idx = 0; idx < board_stride; ++idx) {
        board[idx] = board[idx] * mult_nhwc[idx] + add_nhwc[idx];
      }
    }
  };

  if (pool && pool->num_threads() > 1 && batch_size >= 4) {
    pool->ParallelFor(batch_size, 2, run_slice);
  } else {
    run_slice(0, batch_size, 0);
  }
}

[[maybe_unused]] bool HasFusedMha32(SimdIsa simd_isa) {
#ifdef LC0_HAS_AVX512_FP32
  if (simd_isa == SimdIsa::kAvx512) return true;
#endif
#ifdef LC0_HAS_AVX2_FP32
  if (simd_isa == SimdIsa::kAvx2) return true;
#endif
  (void)simd_isa;
  return false;
}

[[maybe_unused]] void RunMhaAttentionHead32(size_t d_model, float scaling,
                                            const float* q_board,
                           const float* k_board, const float* v_board,
                           const float* smolgen_bias, size_t head_index,
                           float* attn_board, SimdIsa simd_isa) {
#ifdef LC0_HAS_AVX512_FP32
  if (simd_isa == SimdIsa::kAvx512) {
    MhaAttentionHead32Avx512(d_model, scaling, q_board, k_board, v_board,
                             smolgen_bias, head_index, attn_board);
    return;
  }
#endif
#ifdef LC0_HAS_AVX2_FP32
  if (simd_isa == SimdIsa::kAvx2) {
    MhaAttentionHead32Avx2(d_model, scaling, q_board, k_board, v_board,
                           smolgen_bias, head_index, attn_board);
    return;
  }
#endif
  (void)d_model;
  (void)scaling;
  (void)q_board;
  (void)k_board;
  (void)v_board;
  (void)smolgen_bias;
  (void)head_index;
  (void)attn_board;
  (void)simd_isa;
}

[[maybe_unused]] bool RunSoftmax64Simd(size_t rows, float* data,
                                       BlasThreadPool* pool,
                      SimdIsa simd_isa) {
  bool supported = false;
#ifdef LC0_HAS_AVX512_FP32
  if (simd_isa == SimdIsa::kAvx512) supported = true;
#endif
#ifdef LC0_HAS_AVX2_FP32
  if (simd_isa == SimdIsa::kAvx2) supported = true;
#endif
  if (!supported) {
    (void)rows;
    (void)data;
    (void)pool;
    (void)simd_isa;
    return false;
  }

  auto run_slice = [&](size_t row_begin, size_t row_end, size_t /*tid*/) {
    const size_t count = row_end - row_begin;
    float* slice = data + row_begin * kSquares;
#ifdef LC0_HAS_AVX512_FP32
    if (simd_isa == SimdIsa::kAvx512) {
      Softmax64Avx512(count, slice);
      return;
    }
#endif
#ifdef LC0_HAS_AVX2_FP32
    if (simd_isa == SimdIsa::kAvx2) {
      Softmax64Avx2(count, slice);
      return;
    }
#endif
    (void)count;
    (void)slice;
  };

  if (pool && pool->num_threads() > 1 && rows >= 32) {
    pool->ParallelFor(rows, 16, run_slice);
  } else {
    run_slice(0, rows, 0);
  }
  return true;
}

[[maybe_unused]] bool RunAttentionPolicyPromoSimd(size_t policy_d_model,
                                                  const float* k_board,
                                 const float* ip4_pol_w, float* logits_board,
                                 SimdIsa simd_isa) {
#ifdef LC0_HAS_AVX512_FP32
  if (simd_isa == SimdIsa::kAvx512) {
    AttentionPolicyPromoAvx512(policy_d_model, k_board, ip4_pol_w,
                               logits_board);
    return true;
  }
#endif
#ifdef LC0_HAS_AVX2_FP32
  if (simd_isa == SimdIsa::kAvx2) {
    AttentionPolicyPromoAvx2(policy_d_model, k_board, ip4_pol_w, logits_board);
    return true;
  }
#endif
  (void)policy_d_model;
  (void)k_board;
  (void)ip4_pol_w;
  (void)logits_board;
  (void)simd_isa;
  return false;
}

}  // namespace

template <bool use_eigen>
Workspace<use_eigen>::Workspace(size_t max_convolution_input_channels,
                                size_t max_convolution_output_channels)
    : max_convolution_input_channels_(max_convolution_input_channels),
      max_convolution_output_channels_(max_convolution_output_channels) {}

template <bool use_eigen>
WinogradConvolution3<use_eigen>& Workspace<use_eigen>::Winograd(
    size_t batch_size) {
  if (batch_size > winograd_batch_size_) {
    winograd_ = std::make_unique<WinogradConvolution3<use_eigen>>(
        batch_size, max_convolution_input_channels_,
        max_convolution_output_channels_, simd_isa, pool);
    winograd_batch_size_ = batch_size;
  }
  return *winograd_;
}

template <bool use_eigen>
ConvLayer<use_eigen>::ConvLayer(const MultiHeadWeights::ConvBlock& weights,
                                size_t input_channels, size_t filter_size,
                                ActivationFunction activation, SimdIsa simd_isa)
    : BaseLayer<use_eigen>(weights.biases.size() * kSquares),
      weights_(weights),
      input_channels_(input_channels),
      output_channels_(weights.biases.size()),
      filter_size_(filter_size),
      activation_(activation),
      simd_isa_(use_eigen ? SimdIsa::kNone : simd_isa) {
  assert(filter_size == 1 || filter_size == 3);
}

template <bool use_eigen>
void ConvLayer<use_eigen>::Eval(size_t batch_size, float* output,
                                const float* input,
                                Workspace<use_eigen>& workspace) const {
  if (filter_size_ == 3) {
    workspace.Winograd(batch_size)
        .Forward(batch_size, input_channels_, output_channels_, input,
                 weights_.weights.data(), output);
  } else {
    Convolution1<use_eigen>::Forward(batch_size, input_channels_,
                                     output_channels_, input,
                                     weights_.weights.data(), output,
                                     workspace.pool, simd_isa_);
  }
  BiasActivate(batch_size, output_channels_, output, weights_.biases.data(),
               activation_);
}

template <bool use_eigen>
ResidualBlock<use_eigen>::ResidualBlock(
    const MultiHeadWeights::Residual& weights, size_t channels,
    ActivationFunction activation, SimdIsa simd_isa)
    : BaseLayer<use_eigen>(channels * kSquares),
      weights_(weights),
      channels_(channels),
      activation_(activation),
      simd_isa_(use_eigen ? SimdIsa::kNone : simd_isa) {
  if constexpr (!use_eigen) {
    if (weights_.has_se && UseCustomFp32Gemm(simd_isa_)) {
      const auto& se = weights_.se;
      const size_t se_k = se.b1.size();
      if (se_k > 0 && channels_ > 0) {
        se_w1_transposed_ =
            TransposeMatrixFp32(se.w1.data(), se_k, channels_);
        se_w2_transposed_ =
            TransposeMatrixFp32(se.w2.data(), 2 * channels_, se_k);
      }
    }
  }
}

template <bool use_eigen>
void ResidualBlock<use_eigen>::Eval(size_t batch_size, float* output,
                                    const float* input,
                                    Workspace<use_eigen>& workspace) const {
  const size_t tensor_size = batch_size * channels_ * kSquares;
  // The skip connection is added into `output` in place.
  if (output != input) std::memcpy(output, input, tensor_size * sizeof(float));
  std::vector<float>& conv1_output = workspace.buffers[0];
  std::vector<float>& conv2_output = workspace.buffers[1];
  GrowBuffer(conv1_output, tensor_size);
  GrowBuffer(conv2_output, tensor_size);
  auto& winograd = workspace.Winograd(batch_size);

  const auto& conv1 = weights_.conv1;
  const auto& conv2 = weights_.conv2;
  winograd.Forward(batch_size, channels_, channels_, output,
                   conv1.weights.data(), conv1_output.data());
  BiasActivate(batch_size, channels_, conv1_output.data(), conv1.biases.data(),
               activation_);
  winograd.Forward(batch_size, channels_, channels_, conv1_output.data(),
                   conv2.weights.data(), conv2_output.data());

  if (weights_.has_se) {
    // No activation here: the SE unit adds the bias and the skip connection
    // and activates.
    const auto& se = weights_.se;
    const size_t se_fc_outputs = se.b1.size();
    std::vector<float>& se_pool = workspace.buffers[2];
    std::vector<float>& se_fc1 = workspace.buffers[3];
    GrowBuffer(se_pool, 2 * channels_ * batch_size);
    GrowBuffer(se_fc1, batch_size * se_fc_outputs);
    ApplySEUnit<use_eigen>(
        batch_size, channels_, se_fc_outputs, conv2_output.data(),
        conv2.biases.data(), output, se.w1.data(), se.b1.data(), se.w2.data(),
        se.b2.data(), output, activation_, se_pool.data(), se_fc1.data(),
        se_w1_transposed_.empty() ? nullptr : se_w1_transposed_.data(),
        se_w2_transposed_.empty() ? nullptr : se_w2_transposed_.data(),
        workspace.pool, simd_isa_);
  } else {
    BiasResidual(batch_size, channels_, output, conv2.biases.data(),
                 conv2_output.data(), activation_);
  }
}

template <bool use_eigen>
DenseLayer<use_eigen>::DenseLayer(const std::vector<float>& weights,
                                  const std::vector<float>& biases,
                                  size_t input_size,
                                  ActivationFunction activation,
                                  SimdIsa simd_isa)
    : BaseLayer<use_eigen>(biases.size()),
      weights_(weights),
      biases_(biases),
      input_size_(input_size),
      activation_(activation),
      simd_isa_(use_eigen ? SimdIsa::kNone : simd_isa) {
  if constexpr (!use_eigen) {
    if (UseCustomFp32Gemm(simd_isa_) && !biases_.empty() && input_size_ > 0) {
      weights_transposed_ =
          TransposeMatrixFp32(weights_.data(), biases_.size(), input_size_);
    }
  }
}

template <bool use_eigen>
void DenseLayer<use_eigen>::Eval(size_t batch_size, float* output,
                                 const float* input,
                                 Workspace<use_eigen>& workspace) const {
  if constexpr (!use_eigen) {
    if (UseCustomFp32Gemm(simd_isa_)) {
      RunGemmFp32(batch_size, biases_.size(), input_size_, input,
                  weights_transposed_.data(), biases_.data(), activation_,
                  output, workspace.pool, simd_isa_);
      return;
    }
  }
  (void)workspace;
  FullyConnectedLayer<use_eigen>::Forward1D(
      batch_size, input_size_, biases_.size(), input, weights_.data(),
      biases_.data(), activation_, output);
}

template <bool use_eigen>
EmbeddingLayer<use_eigen>::EmbeddingLayer(const std::vector<float>& weights,
                                          const std::vector<float>& biases,
                                          size_t input_channels,
                                          ActivationFunction activation,
                                          SimdIsa simd_isa)
    : BaseLayer<use_eigen>(biases.size() * kSquares),
      weights_(weights),
      biases_(biases),
      input_channels_(input_channels),
      activation_(activation),
      simd_isa_(use_eigen ? SimdIsa::kNone : simd_isa) {
  if constexpr (!use_eigen) {
    if (UseCustomFp32Gemm(simd_isa_) && !biases_.empty() &&
        input_channels_ > 0) {
      weights_transposed_ =
          TransposeMatrixFp32(weights_.data(), biases_.size(), input_channels_);
    }
  }
}

template <bool use_eigen>
void EmbeddingLayer<use_eigen>::Eval(
    size_t batch_size, float* output, const float* input,
    Workspace<use_eigen>& workspace) const {
  if constexpr (!use_eigen) {
    if (UseCustomFp32Gemm(simd_isa_)) {
      RunGemmFp32(batch_size * kSquares, biases_.size(), input_channels_, input,
                  weights_transposed_.data(), biases_.data(), activation_,
                  output, workspace.pool, simd_isa_);
      return;
    }
  }
  (void)workspace;
  FullyConnectedLayer<use_eigen>::Forward1D(
      batch_size * kSquares, input_channels_, biases_.size(), input,
      weights_.data(), biases_.data(), activation_, output);
}

template <bool use_eigen>
PolicyMapLayer<use_eigen>::PolicyMapLayer(const short* map, size_t used_inputs,
                                          size_t input_stride)
    : BaseLayer<use_eigen>(kNumOutputPolicy),
      map_(map),
      used_inputs_(used_inputs),
      input_stride_(input_stride) {}

template <bool use_eigen>
void PolicyMapLayer<use_eigen>::Eval(
    size_t batch_size, float* output, const float* input,
    Workspace<use_eigen>& /*workspace*/) const {
  for (size_t batch = 0; batch < batch_size; batch++) {
    float* policy = output + batch * kNumOutputPolicy;
    const float* logits = input + batch * input_stride_;
    std::fill(policy, policy + kNumOutputPolicy, 0.0f);
    for (size_t i = 0; i < used_inputs_; i++) {
      const auto policy_index = map_[i];
      if (policy_index >= 0) policy[policy_index] = logits[i];
    }
  }
}

template <bool use_eigen>
EncoderBlock<use_eigen>::EncoderBlock(
    const MultiHeadWeights::EncoderLayer& weights,
    const std::vector<float>& smolgen_global_weights, size_t embedding_size,
    size_t heads, ActivationFunction smolgen_activation,
    ActivationFunction ffn_activation, float alpha, float default_epsilon,
    SimdIsa simd_isa,
    const std::vector<float>* smolgen_global_weights_transposed)
    : weights_(weights),
      smolgen_global_weights_(smolgen_global_weights),
      smolgen_global_weights_transposed_(smolgen_global_weights_transposed),
      embedding_size_(embedding_size),
      heads_(heads),
      smolgen_activation_(smolgen_activation),
      ffn_activation_(ffn_activation),
      alpha_(alpha),
      default_epsilon_(default_epsilon),
      simd_isa_(use_eigen ? SimdIsa::kNone : simd_isa) {
  const size_t d_model = weights_.mha.q_b.size();
  if (embedding_size_ == 0 || heads_ == 0 || d_model == 0 ||
      d_model % heads_ != 0) {
    throw Exception("Invalid encoder dimensions in BLAS backend.");
  }
  if constexpr (!use_eigen) {
    if (UseCustomFp32Gemm(simd_isa_)) {
      const auto& mha = weights_.mha;
      const auto& ffn = weights_.ffn;
      const size_t ffn_hidden_size = ffn.dense1_b.size();
      const size_t ffn_out_size = ffn.dense2_b.size();

      if (d_model > 0 && embedding_size_ > 0) {
        q_w_transposed_ =
            TransposeMatrixFp32(mha.q_w.data(), d_model, embedding_size_);
        k_w_transposed_ =
            TransposeMatrixFp32(mha.k_w.data(), d_model, embedding_size_);
        v_w_transposed_ =
            TransposeMatrixFp32(mha.v_w.data(), d_model, embedding_size_);
        dense_w_transposed_ =
            TransposeMatrixFp32(mha.dense_w.data(), embedding_size_, d_model);
      }
      if (ffn_hidden_size > 0 && embedding_size_ > 0) {
        ffn_dense1_w_transposed_ = TransposeMatrixFp32(
            ffn.dense1_w.data(), ffn_hidden_size, embedding_size_);
      }
      if (ffn_out_size > 0 && ffn_hidden_size > 0) {
        ffn_dense2_w_transposed_ = TransposeMatrixFp32(
            ffn.dense2_w.data(), ffn_out_size, ffn_hidden_size);
      }
      if (mha.has_smolgen) {
        const size_t hidden_channels =
            mha.smolgen.compress.size() / embedding_size_;
        const size_t hidden_size = mha.smolgen.dense1_b.size();
        const size_t generated_size = mha.smolgen.dense2_b.size();
        if (hidden_channels > 0 && embedding_size_ > 0) {
          smolgen_compress_transposed_ = TransposeMatrixFp32(
              mha.smolgen.compress.data(), hidden_channels, embedding_size_);
        }
        if (hidden_size > 0 && hidden_channels > 0) {
          smolgen_dense1_w_transposed_ = TransposeMatrixFp32(
              mha.smolgen.dense1_w.data(), hidden_size,
              kSquares * hidden_channels);
        }
        if (generated_size > 0 && hidden_size > 0) {
          smolgen_dense2_w_transposed_ = TransposeMatrixFp32(
              mha.smolgen.dense2_w.data(), generated_size, hidden_size);
        }
      }
    }
  }
}

template <bool use_eigen>
void EncoderBlock<use_eigen>::Eval(size_t batch_size, std::vector<float>& flow,
                                   std::vector<float>& buffer2,
                                   std::vector<float>& buffer3,
                                   std::vector<float>& buffer4,
                                   Workspace<use_eigen>& workspace) const {
  const auto& mha = weights_.mha;
  const auto& ffn = weights_.ffn;
  const size_t d_model = mha.q_b.size();
  const size_t ffn_hidden_size = ffn.dense1_b.size();
  const size_t hidden_channels =
      mha.has_smolgen ? mha.smolgen.compress.size() / embedding_size_ : 0;
  const size_t hidden_size = mha.has_smolgen ? mha.smolgen.dense1_b.size() : 0;
  const size_t generated_size =
      mha.has_smolgen ? mha.smolgen.dense2_b.size() : 0;
  const size_t heads = heads_;
  const bool use_custom_gemm = UseCustomFp32Gemm(simd_isa_);

  auto run_fc = [&](size_t rows, size_t input_size, size_t output_size,
                    const float* input_ptr, const float* weights_raw,
                    const std::vector<float>& weights_t, const float* biases,
                    ActivationFunction activation, float* output_ptr) {
    if constexpr (!use_eigen) {
      if (use_custom_gemm) {
        RunGemmFp32(rows, output_size, input_size, input_ptr, weights_t.data(),
                    biases, activation, output_ptr, workspace.pool, simd_isa_);
        return;
      }
    }
    (void)weights_t;
    (void)use_custom_gemm;
    FullyConnectedLayer<use_eigen>::Forward1D(
        rows, input_size, output_size, input_ptr, weights_raw, biases,
        activation, output_ptr);
  };

  GrowBuffer(flow, batch_size * std::max(embedding_size_, d_model) * kSquares);
  GrowBuffer(buffer2, batch_size * std::max(std::max(d_model, hidden_channels) *
                                                kSquares,
                                            generated_size));
  GrowBuffer(buffer3,
             batch_size *
                 std::max(std::max(embedding_size_, d_model) * kSquares,
                          hidden_size));
  GrowBuffer(
      buffer4,
      batch_size * kSquares * std::max(kSquares * heads, ffn_hidden_size));

  // Smolgen.
  if (mha.has_smolgen) {
    float* qk = buffer4.data();

    // Compress.
    run_fc(batch_size * kSquares, embedding_size_, hidden_channels, flow.data(),
           mha.smolgen.compress.data(), smolgen_compress_transposed_, nullptr,
           ACTIVATION_NONE, buffer2.data());

    // Dense 1.
    run_fc(batch_size, kSquares * hidden_channels, hidden_size, buffer2.data(),
           mha.smolgen.dense1_w.data(), smolgen_dense1_w_transposed_,
           mha.smolgen.dense1_b.data(), smolgen_activation_, buffer3.data());
    // Layer Norm.
    RunLayerNorm2DWithSkip(
        batch_size, hidden_size, buffer3.data(), 1.0f, nullptr,
        mha.smolgen.ln1_gammas.data(), mha.smolgen.ln1_betas.data(), 1e-3f,
        workspace.pool, simd_isa_);

    // Dense 2.
    run_fc(batch_size, hidden_size, generated_size, buffer3.data(),
           mha.smolgen.dense2_w.data(), smolgen_dense2_w_transposed_,
           mha.smolgen.dense2_b.data(), smolgen_activation_, buffer2.data());
    // Layer Norm.
    RunLayerNorm2DWithSkip(
        batch_size, generated_size, buffer2.data(), 1.0f, nullptr,
        mha.smolgen.ln2_gammas.data(), mha.smolgen.ln2_betas.data(), 1e-3f,
        workspace.pool, simd_isa_);

    // Global smolgen weights.
    bool used_custom_smolgen_global = false;
    if constexpr (!use_eigen) {
      if (use_custom_gemm && smolgen_global_weights_transposed_ != nullptr &&
          !smolgen_global_weights_transposed_->empty()) {
        RunGemmFp32(batch_size * heads, kSquares * kSquares,
                    generated_size / heads, buffer2.data(),
                    smolgen_global_weights_transposed_->data(), nullptr,
                    ACTIVATION_NONE, qk, workspace.pool, simd_isa_);
        used_custom_smolgen_global = true;
      }
    }
    if (!used_custom_smolgen_global) {
      FullyConnectedLayer<use_eigen>::Forward1D(
          batch_size * heads, generated_size / heads, kSquares * kSquares,
          buffer2.data(), smolgen_global_weights_.data(), (const float*)nullptr,
          ACTIVATION_NONE, qk);
    }
  }

  // Q
  run_fc(batch_size * kSquares, embedding_size_, d_model, flow.data(),
         mha.q_w.data(), q_w_transposed_, mha.q_b.data(), ACTIVATION_NONE,
         buffer2.data());
  // K
  run_fc(batch_size * kSquares, embedding_size_, d_model, flow.data(),
         mha.k_w.data(), k_w_transposed_, mha.k_b.data(), ACTIVATION_NONE,
         buffer3.data());

  // MHA (Q, K, V)
  const int head_dim = static_cast<int>(d_model / heads);
  const int row_stride = static_cast<int>(d_model);  // heads * head_dim
  const float scaling = 1.0f / sqrtf(static_cast<float>(head_dim));

  bool used_fused_mha = false;
  if constexpr (!use_eigen) {
    if (head_dim == 32 && d_model == heads * 32 && HasFusedMha32(simd_isa_)) {
      used_fused_mha = true;
      // Compute V into workspace.mha_v so Q (buffer2), K (buffer3), V (mha_v),
      // and optional smolgen bias (buffer4) are all live for fused MHA.
      GrowBuffer(workspace.mha_v, batch_size * kSquares * d_model);
      run_fc(batch_size * kSquares, embedding_size_, d_model, flow.data(),
             mha.v_w.data(), v_w_transposed_, mha.v_b.data(), ACTIVATION_NONE,
             workspace.mha_v.data());

      const size_t total_heads = batch_size * heads;
      const float* q_all = buffer2.data();
      const float* k_all = buffer3.data();
      const float* v_all = workspace.mha_v.data();
      const float* smolgen_all = mha.has_smolgen ? buffer4.data() : nullptr;
      float* attn_all = buffer2.data();

      auto run_heads = [&](size_t head_begin, size_t head_end,
                           size_t /*tid*/) {
        for (size_t linear_head = head_begin; linear_head < head_end;
             ++linear_head) {
          const size_t batch = linear_head / heads;
          const size_t head_index = linear_head % heads;
          const size_t board_offset = batch * kSquares * d_model;
          const float* smolgen_bias =
              smolgen_all ? smolgen_all + linear_head * kSquares * kSquares
                          : nullptr;
          RunMhaAttentionHead32(d_model, scaling, q_all + board_offset,
                                k_all + board_offset, v_all + board_offset,
                                smolgen_bias, head_index,
                                attn_all + board_offset, simd_isa_);
        }
      };

      if (workspace.pool && workspace.pool->num_threads() > 1 &&
          total_heads >= 2) {
        workspace.pool->ParallelFor(total_heads, 1, run_heads);
      } else {
        run_heads(0, total_heads, 0);
      }
    }
  }

  if (!used_fused_mha) {
    // matmul(Q, K) for all heads per batch.
    bool used_custom_qk = false;
#if !defined(USE_BLAS) && defined(USE_BLAS_AVX)
    if constexpr (!use_eigen) {
      RunStridedMhaQk(batch_size, heads, static_cast<size_t>(head_dim), d_model,
                      scaling, mha.has_smolgen, buffer2.data(), buffer3.data(),
                      buffer4.data(), workspace.pool);
      used_custom_qk = true;
    }
#endif
    if (!used_custom_qk) {
      for (size_t batch = 0; batch < batch_size; batch++) {
        const size_t batch_start = batch * kSquares * d_model;
        float* qk = &buffer4[batch * kSquares * kSquares * heads];
        const float* q = &buffer2[batch_start];
        const float* k = &buffer3[batch_start];

        for (size_t head_index = 0; head_index < heads; head_index++) {
          const float* q_head = &q[head_index * head_dim];
          const float* k_head = &k[head_index * head_dim];
          float* qk_head = &qk[head_index * kSquares * kSquares];
          const float beta = mha.has_smolgen ? 1.0f : 0.0f;
          if (use_eigen) {
            auto qk_mat = EigenMatrixMap<float>(qk_head, kSquares, kSquares);
            qk_mat.noalias() =
                beta * qk_mat +
                scaling *
                    ConstEigenStridedMatrixMap<float>(
                        k_head, head_dim, kSquares,
                        Eigen::OuterStride<>(row_stride))
                        .transpose() *
                    ConstEigenStridedMatrixMap<float>(
                        q_head, head_dim, kSquares,
                        Eigen::OuterStride<>(row_stride));
          } else {
#ifdef USE_BLAS
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, kSquares,
                        kSquares, head_dim, scaling, q_head, row_stride, k_head,
                        row_stride, beta, qk_head, kSquares);
#else
            throw Exception("Blas backend internal error");
#endif
          }
        }
      }
    }

    // Apply Softmax.
    float* qk = buffer4.data();
    const size_t softmax_rows = batch_size * heads * kSquares;
    bool used_simd_softmax = false;
    if constexpr (!use_eigen) {
      if (simd_isa_ != SimdIsa::kNone) {
        used_simd_softmax =
            RunSoftmax64Simd(softmax_rows, qk, workspace.pool, simd_isa_);
      }
    }
    if (!used_simd_softmax) {
      for (size_t row_offset = 0; row_offset < softmax_rows * kSquares;
           row_offset += kSquares) {
#if defined(USE_ISPC)
        if (!use_eigen) {
          ispc::SoftmaxActivation(kSquares, qk + row_offset, qk + row_offset);
          continue;
        }
#endif
        SoftmaxActivation(kSquares, qk + row_offset, qk + row_offset);
      }
    }

    // V
    run_fc(batch_size * kSquares, embedding_size_, d_model, flow.data(),
           mha.v_w.data(), v_w_transposed_, mha.v_b.data(), ACTIVATION_NONE,
           buffer3.data());

    // matmul(softmax(QK), V) for all heads per batch.
    bool used_custom_attnv = false;
#if !defined(USE_BLAS) && defined(USE_BLAS_AVX)
    if constexpr (!use_eigen) {
      RunStridedMhaAttnV(batch_size, heads, static_cast<size_t>(head_dim),
                         d_model, buffer4.data(), buffer3.data(),
                         buffer2.data(), workspace.pool);
      used_custom_attnv = true;
    }
#endif
    if (!used_custom_attnv) {
      for (size_t batch = 0; batch < batch_size; batch++) {
        const size_t batch_start = batch * kSquares * d_model;
        float* attention = &buffer2[batch_start];
        const float* v = &buffer3[batch_start];
        const float* batch_qk = &buffer4[batch * kSquares * kSquares * heads];
        for (size_t head_index = 0; head_index < heads; head_index++) {
          const float* qk_head = &batch_qk[head_index * kSquares * kSquares];
          const float* v_head = &v[head_index * head_dim];
          float* attn_head = &attention[head_index * head_dim];
          if (use_eigen) {
            auto attn_mat = EigenStridedMatrixMap<float>(
                attn_head, head_dim, kSquares,
                Eigen::OuterStride<>(row_stride));
            attn_mat.noalias() =
                ConstEigenStridedMatrixMap<float>(
                    v_head, head_dim, kSquares,
                    Eigen::OuterStride<>(row_stride)) *
                ConstEigenMatrixMap<float>(qk_head, kSquares, kSquares);
          } else {
#ifdef USE_BLAS
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, kSquares,
                        head_dim, kSquares, 1.0f, qk_head, kSquares, v_head,
                        row_stride, 0.0f, attn_head, row_stride);
#else
            throw Exception("Blas backend internal error");
#endif
          }
        }
      }
    }
  }

  // Fully connected final MHA layer.
  run_fc(batch_size * kSquares, d_model, embedding_size_, buffer2.data(),
         mha.dense_w.data(), dense_w_transposed_, mha.dense_b.data(),
         ACTIVATION_NONE, buffer3.data());

  // Layer Norm + skip connection.
  RunLayerNorm2DWithSkip(batch_size * kSquares, embedding_size_, buffer3.data(),
                         alpha_, flow.data(), weights_.ln1_gammas.data(),
                         weights_.ln1_betas.data(), default_epsilon_,
                         workspace.pool, simd_isa_);
  std::swap(buffer3, flow);

  // FFN.
  run_fc(batch_size * kSquares, embedding_size_, ffn_hidden_size, flow.data(),
         ffn.dense1_w.data(), ffn_dense1_w_transposed_, ffn.dense1_b.data(),
         ffn_activation_, buffer4.data());

  run_fc(batch_size * kSquares, ffn_hidden_size, ffn.dense2_b.size(),
         buffer4.data(), ffn.dense2_w.data(), ffn_dense2_w_transposed_,
         ffn.dense2_b.data(), ACTIVATION_NONE, buffer3.data());

  // Layer Norm + skip connection.
  RunLayerNorm2DWithSkip(batch_size * kSquares, embedding_size_, buffer3.data(),
                         alpha_, flow.data(), weights_.ln2_gammas.data(),
                         weights_.ln2_betas.data(), default_epsilon_,
                         workspace.pool, simd_isa_);
  std::swap(buffer3, flow);
}

template <bool use_eigen>
AttentionBody<use_eigen>::AttentionBody(const MultiHeadWeights& weights,
                                        size_t input_channels,
                                        bool has_residual_tower,
                                        bool is_pe_dense_embedding,
                                        ActivationFunction default_activation,
                                        ActivationFunction smolgen_activation,
                                        ActivationFunction ffn_activation,
                                        SimdIsa simd_isa)
    : BaseLayer<use_eigen>(weights.ip_emb_b.size() * kSquares),
      weights_(weights),
      input_channels_(input_channels),
      embedding_size_(weights.ip_emb_b.size()),
      position_encoding_channels_(
          is_pe_dense_embedding ? weights.ip_emb_preproc_b.size() / kSquares
                                : kNumPosEncodingChannels),
      has_residual_tower_(has_residual_tower),
      is_pe_dense_embedding_(is_pe_dense_embedding),
      default_activation_(default_activation),
      ffn_activation_(ffn_activation),
      alpha_(static_cast<float>(pow(2.0 * weights.encoder.size(), -0.25))),
      simd_isa_(use_eigen ? SimdIsa::kNone : simd_isa) {
  if (embedding_size_ == 0) {
    throw Exception("Attention body embedding size must be positive.");
  }
  if constexpr (!use_eigen) {
    if (UseCustomFp32Gemm(simd_isa_)) {
      const size_t embedding_input_size =
          has_residual_tower_ ? input_channels_
                              : input_channels_ + position_encoding_channels_;
      if (embedding_size_ > 0 && embedding_input_size > 0) {
        ip_emb_w_transposed_ = TransposeMatrixFp32(
            weights_.ip_emb_w.data(), embedding_size_, embedding_input_size);
      }
      if (is_pe_dense_embedding_) {
        const size_t preproc_out = weights_.ip_emb_preproc_b.size();
        if (preproc_out > 0) {
          ip_emb_preproc_w_transposed_ = TransposeMatrixFp32(
              weights_.ip_emb_preproc_w.data(), preproc_out, kSquares * 12);
        }
        const auto& ffn = weights_.ip_emb_ffn;
        const size_t ffn_hidden_size = ffn.dense1_b.size();
        const size_t ffn_out_size = ffn.dense2_b.size();
        if (ffn_hidden_size > 0 && embedding_size_ > 0) {
          ip_emb_ffn_dense1_w_transposed_ = TransposeMatrixFp32(
              ffn.dense1_w.data(), ffn_hidden_size, embedding_size_);
        }
        if (ffn_out_size > 0 && ffn_hidden_size > 0) {
          ip_emb_ffn_dense2_w_transposed_ = TransposeMatrixFp32(
              ffn.dense2_w.data(), ffn_out_size, ffn_hidden_size);
        }
      }
      if (!weights_.ip_mult_gate.empty() && !weights_.ip_add_gate.empty()) {
        ip_mult_gate_nhwc_ = TransposeMatrixFp32(weights_.ip_mult_gate.data(),
                                                 embedding_size_, kSquares);
        ip_add_gate_nhwc_ = TransposeMatrixFp32(weights_.ip_add_gate.data(),
                                                embedding_size_, kSquares);
      }
      if (!weights_.smolgen_w.empty()) {
        const size_t smolgen_cols =
            weights_.smolgen_w.size() / (kSquares * kSquares);
        if (smolgen_cols > 0) {
          smolgen_global_weights_transposed_ = TransposeMatrixFp32(
              weights_.smolgen_w.data(), kSquares * kSquares, smolgen_cols);
        }
      }
    }
  }
  const std::vector<float>* smolgen_w_t =
      smolgen_global_weights_transposed_.empty()
          ? nullptr
          : &smolgen_global_weights_transposed_;
  for (const auto& layer : weights.encoder) {
    encoders_.emplace_back(layer, weights.smolgen_w, embedding_size_,
                           weights.encoder_head_count, smolgen_activation,
                           ffn_activation, alpha_,
                           is_pe_dense_embedding ? 1e-3f : 1e-6f, simd_isa_,
                           smolgen_w_t);
  }
}

template <bool use_eigen>
void AttentionBody<use_eigen>::Eval(size_t batch_size, float* output,
                                    const float* input,
                                    Workspace<use_eigen>& workspace) const {
  std::vector<float>& flow = workspace.buffers[0];
  std::vector<float>& buffer2 = workspace.buffers[1];
  std::vector<float>& buffer3 = workspace.buffers[2];
  std::vector<float>& buffer4 = workspace.buffers[3];
  const bool use_custom_gemm = UseCustomFp32Gemm(simd_isa_);
  (void)use_custom_gemm;

  // The embedding's input: the residual tower's output, or the planes with
  // the position encoding appended, in NHWC order.
  const size_t embedding_input_size =
      has_residual_tower_ ? input_channels_
                          : input_channels_ + position_encoding_channels_;
  GrowBuffer(buffer3, batch_size * kSquares * embedding_input_size);
  float* embedding_input = buffer3.data();

  if (has_residual_tower_) {
    NchwToNhwcFast(batch_size, input_channels_, input, embedding_input,
                   workspace.pool, simd_isa_);
  } else if (!is_pe_dense_embedding_) {
    RunPrepAttentionInputPeMap(batch_size, input_channels_,
                               position_encoding_channels_, input,
                               &kPosEncoding[0][0], embedding_input,
                               workspace.pool, simd_isa_);
  } else {
    // NCHW to NHWC conversion of 12-channel slice of input.
    GrowBuffer(buffer4, batch_size * kSquares * 12);
    for (size_t batch = 0; batch < batch_size; batch++) {
      for (size_t square = 0; square < kSquares; square++) {
        for (size_t channel = 0; channel < 12; channel++) {
          buffer4[batch * kSquares * 12 + square * 12 + channel] =
              input[batch * kSquares * input_channels_ + channel * kSquares +
                    square];
        }
      }
    }
    // Dense embedding preprocess layer.
    GrowBuffer(buffer2, batch_size * weights_.ip_emb_preproc_b.size());
    if constexpr (!use_eigen) {
      if (use_custom_gemm) {
        RunGemmFp32(batch_size, weights_.ip_emb_preproc_b.size(), kSquares * 12,
                    buffer4.data(), ip_emb_preproc_w_transposed_.data(),
                    weights_.ip_emb_preproc_b.data(), ACTIVATION_NONE,
                    buffer2.data(), workspace.pool, simd_isa_);
      } else {
        FullyConnectedLayer<use_eigen>::Forward1D(
            batch_size, kSquares * 12, weights_.ip_emb_preproc_b.size(),
            buffer4.data(), weights_.ip_emb_preproc_w.data(),
            weights_.ip_emb_preproc_b.data(), ACTIVATION_NONE, buffer2.data());
      }
    } else {
      FullyConnectedLayer<use_eigen>::Forward1D(
          batch_size, kSquares * 12, weights_.ip_emb_preproc_b.size(),
          buffer4.data(), weights_.ip_emb_preproc_w.data(),
          weights_.ip_emb_preproc_b.data(), ACTIVATION_NONE, buffer2.data());
    }

    const size_t pe_channels = position_encoding_channels_;
    for (size_t batch = 0; batch < batch_size; batch++) {
      for (size_t square = 0; square < kSquares; square++) {
        float* row = embedding_input +
                     (batch * kSquares + square) * embedding_input_size;
        // Input NCHW to NHWC conversion.
        for (size_t channel = 0; channel < input_channels_; channel++) {
          row[channel] =
              input[batch * kSquares * input_channels_ + channel * kSquares +
                    square];
        }
        // Position encoding concat.
        for (size_t channel = 0; channel < pe_channels; channel++) {
          row[input_channels_ + channel] =
              buffer2[batch * kSquares * pe_channels + square * pe_channels +
                      channel];
        }
      }
    }
  }

  // Input embedding.
  GrowBuffer(flow, batch_size * kSquares * embedding_size_);
  if constexpr (!use_eigen) {
    if (use_custom_gemm) {
      RunGemmFp32(batch_size * kSquares, embedding_size_, embedding_input_size,
                  embedding_input, ip_emb_w_transposed_.data(),
                  weights_.ip_emb_b.data(), default_activation_, flow.data(),
                  workspace.pool, simd_isa_);
    } else {
      FullyConnectedLayer<use_eigen>::Forward1D(
          batch_size * kSquares, embedding_input_size, embedding_size_,
          embedding_input, weights_.ip_emb_w.data(), weights_.ip_emb_b.data(),
          default_activation_, flow.data());
    }
  } else {
    FullyConnectedLayer<use_eigen>::Forward1D(
        batch_size * kSquares, embedding_input_size, embedding_size_,
        embedding_input, weights_.ip_emb_w.data(), weights_.ip_emb_b.data(),
        default_activation_, flow.data());
  }

  // Layer norm for new encoding.
  if (is_pe_dense_embedding_) {
    RunLayerNorm2DWithSkip(batch_size * kSquares, embedding_size_, flow.data(),
                           1.0f, nullptr, weights_.ip_emb_ln_gammas.data(),
                           weights_.ip_emb_ln_betas.data(), 1e-3f,
                           workspace.pool, simd_isa_);
  }

  // Input gating
  if (!weights_.ip_mult_gate.empty() && !weights_.ip_add_gate.empty()) {
    bool used_simd_gating = false;
    if constexpr (!use_eigen) {
      if (!ip_mult_gate_nhwc_.empty()) {
        RunApplyInputGating(batch_size, embedding_size_, flow.data(),
                            ip_mult_gate_nhwc_.data(), ip_add_gate_nhwc_.data(),
                            workspace.pool, simd_isa_);
        used_simd_gating = true;
      }
    }
    if (!used_simd_gating) {
      for (size_t batch = 0; batch < batch_size; batch++) {
        for (size_t square = 0; square < kSquares; square++) {
          for (size_t embedding_idx = 0; embedding_idx < embedding_size_;
               embedding_idx++) {
            const size_t index = batch * kSquares * embedding_size_ +
                                 square * embedding_size_ + embedding_idx;
            flow[index] =
                flow[index] * weights_.ip_mult_gate[embedding_idx * kSquares +
                                                    square] +
                weights_.ip_add_gate[embedding_idx * kSquares + square];
          }
        }
      }
    }
  }

  // FFN in embedding for new encoding.
  if (is_pe_dense_embedding_) {
    const auto& ffn = weights_.ip_emb_ffn;
    const size_t ffn_hidden_size = ffn.dense1_b.size();
    GrowBuffer(buffer3, batch_size * kSquares * ffn_hidden_size);
    GrowBuffer(buffer2, batch_size * kSquares * ffn.dense2_b.size());
    // FFN dense 1 and dense 2.
    if constexpr (!use_eigen) {
      if (use_custom_gemm) {
        RunGemmFp32(batch_size * kSquares, ffn_hidden_size, embedding_size_,
                    flow.data(), ip_emb_ffn_dense1_w_transposed_.data(),
                    ffn.dense1_b.data(), ffn_activation_, buffer3.data(),
                    workspace.pool, simd_isa_);
        RunGemmFp32(batch_size * kSquares, ffn.dense2_b.size(), ffn_hidden_size,
                    buffer3.data(), ip_emb_ffn_dense2_w_transposed_.data(),
                    ffn.dense2_b.data(), ACTIVATION_NONE, buffer2.data(),
                    workspace.pool, simd_isa_);
      } else {
        FullyConnectedLayer<use_eigen>::Forward1D(
            batch_size * kSquares, embedding_size_, ffn_hidden_size,
            flow.data(), ffn.dense1_w.data(), ffn.dense1_b.data(),
            ffn_activation_, buffer3.data());
        FullyConnectedLayer<use_eigen>::Forward1D(
            batch_size * kSquares, ffn_hidden_size, ffn.dense2_b.size(),
            buffer3.data(), ffn.dense2_w.data(), ffn.dense2_b.data(),
            ACTIVATION_NONE, buffer2.data());
      }
    } else {
      FullyConnectedLayer<use_eigen>::Forward1D(
          batch_size * kSquares, embedding_size_, ffn_hidden_size, flow.data(),
          ffn.dense1_w.data(), ffn.dense1_b.data(), ffn_activation_,
          buffer3.data());
      FullyConnectedLayer<use_eigen>::Forward1D(
          batch_size * kSquares, ffn_hidden_size, ffn.dense2_b.size(),
          buffer3.data(), ffn.dense2_w.data(), ffn.dense2_b.data(),
          ACTIVATION_NONE, buffer2.data());
    }

    // Layer Norm.
    RunLayerNorm2DWithSkip(batch_size * kSquares, ffn.dense2_b.size(),
                           buffer2.data(), alpha_, flow.data(),
                           weights_.ip_emb_ffn_ln_gammas.data(),
                           weights_.ip_emb_ffn_ln_betas.data(), 1e-3f,
                           workspace.pool, simd_isa_);

    std::swap(flow, buffer2);
  }

  // Attention body encoders.
  for (const auto& encoder : encoders_) {
    encoder.Eval(batch_size, flow, buffer2, buffer3, buffer4, workspace);
  }

  std::memcpy(output, flow.data(),
              batch_size * kSquares * embedding_size_ * sizeof(float));
}

template <bool use_eigen>
AttentionPolicyHead<use_eigen>::AttentionPolicyHead(
    const MultiHeadWeights::PolicyHead& weights,
    const std::vector<float>& smolgen_global_weights, size_t input_channels,
    bool attention_body, ActivationFunction default_activation,
    ActivationFunction smolgen_activation, ActivationFunction ffn_activation,
    SimdIsa simd_isa)
    : BaseLayer<use_eigen>(kAttentionPolicyOutputs),
      weights_(weights),
      input_channels_(input_channels),
      attention_body_(attention_body),
      default_activation_(default_activation),
      simd_isa_(use_eigen ? SimdIsa::kNone : simd_isa) {
  const size_t policy_embedding_size = weights.ip_pol_b.size();
  const size_t policy_d_model = weights.ip2_pol_b.size();
  if (policy_d_model == 0) {
    throw Exception("Attention policy head d_model must be positive.");
  }
  if constexpr (!use_eigen) {
    if (UseCustomFp32Gemm(simd_isa_)) {
      if (policy_embedding_size > 0 && input_channels_ > 0) {
        ip_pol_w_transposed_ = TransposeMatrixFp32(
            weights_.ip_pol_w.data(), policy_embedding_size, input_channels_);
      }
      if (policy_d_model > 0 && policy_embedding_size > 0) {
        ip2_pol_w_transposed_ = TransposeMatrixFp32(
            weights_.ip2_pol_w.data(), policy_d_model, policy_embedding_size);
        ip3_pol_w_transposed_ = TransposeMatrixFp32(
            weights_.ip3_pol_w.data(), policy_d_model, policy_embedding_size);
      }
      if (!weights.pol_encoder.empty() && !smolgen_global_weights.empty()) {
        const size_t smolgen_cols =
            smolgen_global_weights.size() / (kSquares * kSquares);
        if (smolgen_cols > 0) {
          smolgen_global_weights_transposed_ = TransposeMatrixFp32(
              smolgen_global_weights.data(), kSquares * kSquares, smolgen_cols);
        }
      }
    }
  }
  const std::vector<float>* smolgen_w_t =
      smolgen_global_weights_transposed_.empty()
          ? nullptr
          : &smolgen_global_weights_transposed_;
  for (const auto& layer : weights.pol_encoder) {
    encoders_.emplace_back(
        layer, smolgen_global_weights, policy_embedding_size,
        weights.pol_encoder_head_count,
        attention_body ? smolgen_activation : ACTIVATION_NONE,
        attention_body ? ffn_activation : ACTIVATION_SELU, 1.0f, 1e-6f,
        simd_isa_, smolgen_w_t);
  }
}

template <bool use_eigen>
void AttentionPolicyHead<use_eigen>::Eval(
    size_t batch_size, float* output, const float* input,
    Workspace<use_eigen>& workspace) const {
  std::vector<float>& flow = workspace.buffers[0];
  std::vector<float>& buffer2 = workspace.buffers[1];
  std::vector<float>& buffer3 = workspace.buffers[2];
  std::vector<float>& buffer4 = workspace.buffers[3];
  const bool use_custom_gemm = UseCustomFp32Gemm(simd_isa_);
  (void)use_custom_gemm;

  const float* embedding_input = input;
  if (!attention_body_) {
    GrowBuffer(buffer2, batch_size * kSquares * input_channels_);
    NchwToNhwcFast(batch_size, input_channels_, input, buffer2.data(),
                   workspace.pool, simd_isa_);
    embedding_input = buffer2.data();
  }

  const size_t policy_embedding_size = weights_.ip_pol_b.size();
  const ActivationFunction pol_emb_activation =
      attention_body_
          ? default_activation_
          : ACTIVATION_SELU;  // SELU activation hardcoded for apmish nets.
  GrowBuffer(flow, batch_size * kSquares * policy_embedding_size);
  // Policy Embedding.
  if constexpr (!use_eigen) {
    if (use_custom_gemm) {
      RunGemmFp32(batch_size * kSquares, policy_embedding_size, input_channels_,
                  embedding_input, ip_pol_w_transposed_.data(),
                  weights_.ip_pol_b.data(), pol_emb_activation, flow.data(),
                  workspace.pool, simd_isa_);
    } else {
      FullyConnectedLayer<use_eigen>::Forward1D(
          batch_size * kSquares, input_channels_, policy_embedding_size,
          embedding_input, weights_.ip_pol_w.data(), weights_.ip_pol_b.data(),
          pol_emb_activation, flow.data());
    }
  } else {
    FullyConnectedLayer<use_eigen>::Forward1D(
        batch_size * kSquares, input_channels_, policy_embedding_size,
        embedding_input, weights_.ip_pol_w.data(), weights_.ip_pol_b.data(),
        pol_emb_activation, flow.data());
  }

  for (const auto& encoder : encoders_) {
    encoder.Eval(batch_size, flow, buffer2, buffer3, buffer4, workspace);
  }

  const size_t policy_d_model = weights_.ip2_pol_b.size();
  GrowBuffer(buffer2, batch_size * kSquares * policy_d_model);
  GrowBuffer(buffer3, batch_size * kSquares * policy_d_model);

  // Q and K
  if constexpr (!use_eigen) {
    if (use_custom_gemm) {
      RunGemmFp32(batch_size * kSquares, policy_d_model, policy_embedding_size,
                  flow.data(), ip2_pol_w_transposed_.data(),
                  weights_.ip2_pol_b.data(), ACTIVATION_NONE, buffer2.data(),
                  workspace.pool, simd_isa_);
      RunGemmFp32(batch_size * kSquares, policy_d_model, policy_embedding_size,
                  flow.data(), ip3_pol_w_transposed_.data(),
                  weights_.ip3_pol_b.data(), ACTIVATION_NONE, buffer3.data(),
                  workspace.pool, simd_isa_);
    } else {
      FullyConnectedLayer<use_eigen>::Forward1D(
          batch_size * kSquares, policy_embedding_size, policy_d_model,
          flow.data(), weights_.ip2_pol_w.data(), weights_.ip2_pol_b.data(),
          ACTIVATION_NONE, buffer2.data());
      FullyConnectedLayer<use_eigen>::Forward1D(
          batch_size * kSquares, policy_embedding_size, policy_d_model,
          flow.data(), weights_.ip3_pol_w.data(), weights_.ip3_pol_b.data(),
          ACTIVATION_NONE, buffer3.data());
    }
  } else {
    FullyConnectedLayer<use_eigen>::Forward1D(
        batch_size * kSquares, policy_embedding_size, policy_d_model,
        flow.data(), weights_.ip2_pol_w.data(), weights_.ip2_pol_b.data(),
        ACTIVATION_NONE, buffer2.data());
    FullyConnectedLayer<use_eigen>::Forward1D(
        batch_size * kSquares, policy_embedding_size, policy_d_model,
        flow.data(), weights_.ip3_pol_w.data(), weights_.ip3_pol_b.data(),
        ACTIVATION_NONE, buffer3.data());
  }

  const int policy_d_model_int = static_cast<int>(policy_d_model);
  const float scaling = 1.0f / sqrtf(static_cast<float>(policy_d_model_int));
  bool used_custom_policy_qk = false;
  if constexpr (!use_eigen) {
    if (use_custom_gemm) {
      RunPolicyQkMatmul(batch_size, policy_d_model, scaling, buffer2.data(),
                        buffer3.data(), output, kAttentionPolicyOutputs,
                        workspace.pool, simd_isa_);
      used_custom_policy_qk = true;
    }
  }
  if (!used_custom_policy_qk) {
    for (size_t batch = 0; batch < batch_size; batch++) {
      const float* q_batch = &buffer2[batch * kSquares * policy_d_model];
      const float* k_batch = &buffer3[batch * kSquares * policy_d_model];
      float* logits_batch = output + batch * kAttentionPolicyOutputs;
      if (use_eigen) {
        auto logits_mat = EigenMatrixMap<float>(logits_batch, kSquares, kSquares);
        logits_mat.noalias() =
            scaling *
            ConstEigenMatrixMap<float>(k_batch, policy_d_model_int, kSquares)
                .transpose() *
            ConstEigenMatrixMap<float>(q_batch, policy_d_model_int, kSquares);
      } else {
#ifdef USE_BLAS
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, kSquares, kSquares,
                    policy_d_model_int, scaling, q_batch, policy_d_model_int,
                    k_batch, policy_d_model_int, 0.0f, logits_batch, kSquares);
#else
        throw Exception("Blas backend internal error");
#endif
      }
    }
  }
  // Promotion offset calculation.
  for (size_t batch = 0; batch < batch_size; batch++) {
    float* logits = output + batch * kAttentionPolicyOutputs;
    const float* k_board = &buffer3[batch * kSquares * policy_d_model];
    if constexpr (!use_eigen) {
      if (simd_isa_ != SimdIsa::kNone &&
          RunAttentionPolicyPromoSimd(policy_d_model, k_board,
                                      weights_.ip4_pol_w.data(), logits,
                                      simd_isa_)) {
        continue;
      }
    }
    float promotion_offsets[4][8];
    // This is so small that SGEMM seems slower.
    for (int promo_idx = 0; promo_idx < 4; promo_idx++) {
      for (int file = 0; file < 8; file++) {
        float sum = 0;
        for (size_t channel = 0; channel < policy_d_model; channel++) {
          sum += k_board[(56 + file) * policy_d_model + channel] *
                 weights_.ip4_pol_w[promo_idx * policy_d_model + channel];
        }
        promotion_offsets[promo_idx][file] = sum;
      }
    }
    for (int promo_idx = 0; promo_idx < 3; promo_idx++) {
      for (int file = 0; file < 8; file++) {
        promotion_offsets[promo_idx][file] += promotion_offsets[3][file];
      }
    }
    for (int rank_offset = 0; rank_offset < 8; rank_offset++) {  // y in cuda
      for (int file = 0; file < 8; file++) {                     // w in cuda
        for (int promo_idx = 0; promo_idx < 3; promo_idx++) {    // c in cuda
          logits[64 * 64 + 24 * rank_offset + 3 * file + promo_idx] =
              logits[(48 + rank_offset) * 64 + 56 + file] +
              promotion_offsets[promo_idx][file];
        }
      }
    }
  }
}

template <bool use_eigen>
ValueHead<use_eigen>::ValueHead(const MultiHeadWeights::ValueHead& weights,
                                size_t input_channels, bool attention_body,
                                bool wdl, ActivationFunction default_activation,
                                bool wdl_err, SimdIsa simd_isa)
    : BaseLayer<use_eigen>((wdl && !wdl_err) ? 3 : 1),
      weights_(weights),
      input_channels_(input_channels),
      attention_body_(attention_body),
      wdl_(wdl),
      wdl_err_(wdl_err),
      default_activation_(default_activation),
      simd_isa_(use_eigen ? SimdIsa::kNone : simd_isa) {
  if constexpr (!use_eigen) {
    if (UseCustomFp32Gemm(simd_isa_)) {
      const size_t input_planes = attention_body_
                                      ? weights_.ip_val_b.size()
                                      : weights_.value.biases.size();
      if (attention_body_ && input_planes > 0 && input_channels_ > 0) {
        ip_val_w_transposed_ = TransposeMatrixFp32(
            weights_.ip_val_w.data(), input_planes, input_channels_);
      }
      const size_t value_channels = weights_.ip1_val_b.size();
      if (value_channels > 0 && input_planes > 0) {
        ip1_val_w_transposed_ = TransposeMatrixFp32(
            weights_.ip1_val_w.data(), value_channels, input_planes * kSquares);
      }
      if (value_channels > 0) {
        if (wdl_err_) {
          if (!weights_.ip_val_err_w.empty()) {
            ip_val_err_w_transposed_ = TransposeMatrixFp32(
                weights_.ip_val_err_w.data(), 1, value_channels);
          }
        } else if (!weights_.ip2_val_w.empty()) {
          const size_t final_outputs = wdl_ ? 3 : 1;
          ip2_val_w_transposed_ = TransposeMatrixFp32(
              weights_.ip2_val_w.data(), final_outputs, value_channels);
        }
      }
    }
  }
}

template <bool use_eigen>
void ValueHead<use_eigen>::Eval(size_t batch_size, float* output,
                                const float* input,
                                Workspace<use_eigen>& workspace) const {
  const size_t input_planes =
      attention_body_ ? weights_.ip_val_b.size() : weights_.value.biases.size();
  const size_t value_channels = weights_.ip1_val_b.size();
  const bool use_custom_gemm = UseCustomFp32Gemm(simd_isa_);
  (void)use_custom_gemm;
  std::vector<float>& head = workspace.buffers[0];
  std::vector<float>& hidden = workspace.buffers[1];
  GrowBuffer(head, batch_size * input_planes * kSquares);
  GrowBuffer(hidden, batch_size * value_channels);

  if (attention_body_) {
    if constexpr (!use_eigen) {
      if (use_custom_gemm) {
        RunGemmFp32(batch_size * kSquares, input_planes, input_channels_, input,
                    ip_val_w_transposed_.data(), weights_.ip_val_b.data(),
                    default_activation_, head.data(), workspace.pool,
                    simd_isa_);
      } else {
        FullyConnectedLayer<use_eigen>::Forward1D(
            batch_size * kSquares, input_channels_, input_planes, input,
            weights_.ip_val_w.data(), weights_.ip_val_b.data(),
            default_activation_, head.data());
      }
    } else {
      FullyConnectedLayer<use_eigen>::Forward1D(
          batch_size * kSquares, input_channels_, input_planes, input,
          weights_.ip_val_w.data(), weights_.ip_val_b.data(),
          default_activation_, head.data());
    }
  } else {
    Convolution1<use_eigen>::Forward(batch_size, input_channels_, input_planes,
                                     input, weights_.value.weights.data(),
                                     head.data(), workspace.pool, simd_isa_);
    BiasActivate(batch_size, input_planes, head.data(),
                 weights_.value.biases.data(), default_activation_);
  }

  if constexpr (!use_eigen) {
    if (use_custom_gemm) {
      RunGemmFp32(batch_size, value_channels, input_planes * kSquares,
                  head.data(), ip1_val_w_transposed_.data(),
                  weights_.ip1_val_b.data(), default_activation_, hidden.data(),
                  workspace.pool, simd_isa_);
    } else {
      FullyConnectedLayer<use_eigen>::Forward1D(
          batch_size, input_planes * kSquares, value_channels, head.data(),
          weights_.ip1_val_w.data(), weights_.ip1_val_b.data(),
          default_activation_,  // Activation On
          hidden.data());
    }
  } else {
    FullyConnectedLayer<use_eigen>::Forward1D(
        batch_size, input_planes * kSquares, value_channels, head.data(),
        weights_.ip1_val_w.data(), weights_.ip1_val_b.data(),
        default_activation_,  // Activation On
        hidden.data());
  }

  // Now get the score
  if (wdl_ && !wdl_err_) {
    std::vector<float>& wdl = workspace.buffers[2];
    GrowBuffer(wdl, 3 * batch_size);
    if constexpr (!use_eigen) {
      if (use_custom_gemm) {
        RunGemmFp32(batch_size, 3, value_channels, hidden.data(),
                    ip2_val_w_transposed_.data(), weights_.ip2_val_b.data(),
                    ACTIVATION_NONE, wdl.data(), workspace.pool, simd_isa_);
      } else {
        FullyConnectedLayer<use_eigen>::Forward1D(
            batch_size, value_channels, 3, hidden.data(),
            weights_.ip2_val_w.data(), weights_.ip2_val_b.data(),
            ACTIVATION_NONE, wdl.data());
      }
    } else {
      FullyConnectedLayer<use_eigen>::Forward1D(
          batch_size, value_channels, 3, hidden.data(),
          weights_.ip2_val_w.data(), weights_.ip2_val_b.data(),
          ACTIVATION_NONE,  // Activation Off
          wdl.data());
    }
    for (size_t batch = 0; batch < batch_size; batch++) {
      SoftmaxActivation(3, &wdl[batch * 3], output + batch * 3);
    }
  } else if (!wdl_err_) {
    bool used_custom_val = false;
    if constexpr (!use_eigen) {
      if (use_custom_gemm) {
        RunGemmFp32(batch_size, 1, value_channels, hidden.data(),
                    ip2_val_w_transposed_.data(), weights_.ip2_val_b.data(),
                    ACTIVATION_TANH, output, workspace.pool, simd_isa_);
        used_custom_val = true;
      }
    }
    if (!used_custom_val) {
      for (size_t batch = 0; batch < batch_size; batch++) {
        const double winrate = FullyConnectedLayer<use_eigen>::Forward0D(
                                   value_channels, weights_.ip2_val_w.data(),
                                   &hidden[batch * value_channels]) +
                               weights_.ip2_val_b[0];
        output[batch] = static_cast<float>(std::tanh(winrate));
      }
    }
  } else {
    bool used_custom_err = false;
    if constexpr (!use_eigen) {
      if (use_custom_gemm) {
        RunGemmFp32(batch_size, 1, value_channels, hidden.data(),
                    ip_val_err_w_transposed_.data(),
                    weights_.ip_val_err_b.data(), ACTIVATION_SIGMOID, output,
                    workspace.pool, simd_isa_);
        used_custom_err = true;
      }
    }
    if (!used_custom_err) {
      for (size_t batch = 0; batch < batch_size; batch++) {
        const double err = FullyConnectedLayer<use_eigen>::Forward0D(
                               value_channels, weights_.ip_val_err_w.data(),
                               &hidden[batch * value_channels]) +
                           weights_.ip_val_err_b[0];
        output[batch] = Activate(static_cast<float>(err), ACTIVATION_SIGMOID);
      }
    }
  }
}

template class Workspace<true>;
template class ConvLayer<true>;
template class ResidualBlock<true>;
template class DenseLayer<true>;
template class EmbeddingLayer<true>;
template class PolicyMapLayer<true>;
template class EncoderBlock<true>;
template class AttentionBody<true>;
template class AttentionPolicyHead<true>;
template class ValueHead<true>;
#if defined(USE_BLAS) || defined(USE_BLAS_AVX)
template class Workspace<false>;
template class ConvLayer<false>;
template class ResidualBlock<false>;
template class DenseLayer<false>;
template class EmbeddingLayer<false>;
template class PolicyMapLayer<false>;
template class EncoderBlock<false>;
template class AttentionBody<false>;
template class AttentionPolicyHead<false>;
template class ValueHead<false>;
#endif

}  // namespace blas_backend
}  // namespace lczero
