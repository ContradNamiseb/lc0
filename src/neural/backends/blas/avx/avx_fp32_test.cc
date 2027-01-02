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

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

#include "neural/backends/blas/avx/avx_helpers.h"
#include "neural/backends/blas/avx/avx_kernels.h"
#include "neural/backends/shared/activation.h"
#include "utils/exception.h"

namespace lczero {
namespace blas_backend {
namespace {

constexpr size_t kSquares = 64;
constexpr size_t kAttentionPolicyOutputs = 64 * 64 + 8 * 24;

std::vector<float> MakeRandomFloats(size_t count, uint32_t seed,
                                    float low = -1.5f, float high = 1.5f) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(low, high);
  std::vector<float> values(count);
  for (size_t i = 0; i < count; ++i) {
    values[i] = dist(rng);
  }
  return values;
}

void NchwToNhwcReference(size_t batch_size, size_t channels, const float* input,
                         float* output) {
  for (size_t batch = 0; batch < batch_size; ++batch) {
    for (size_t square = 0; square < kSquares; ++square) {
      for (size_t channel = 0; channel < channels; ++channel) {
        output[(batch * kSquares + square) * channels + channel] =
            input[(batch * channels + channel) * kSquares + square];
      }
    }
  }
}

void NhwcToNchwReference(size_t batch_size, size_t channels, const float* input,
                         float* output) {
  for (size_t batch = 0; batch < batch_size; ++batch) {
    for (size_t channel = 0; channel < channels; ++channel) {
      for (size_t square = 0; square < kSquares; ++square) {
        output[(batch * channels + channel) * kSquares + square] =
            input[(batch * kSquares + square) * channels + channel];
      }
    }
  }
}

void LayerNorm2DWithSkipReference(size_t rows, size_t channels, float* data,
                                  float alpha, const float* skip,
                                  const float* gammas, const float* betas,
                                  float epsilon) {
  for (size_t row = 0; row < rows; ++row) {
    float* row_data = data + row * channels;
    double sum = 0.0;
    if (skip != nullptr) {
      const float* skip_row = skip + row * channels;
      for (size_t channel = 0; channel < channels; ++channel) {
        row_data[channel] = row_data[channel] * alpha + skip_row[channel];
        sum += static_cast<double>(row_data[channel]);
      }
    } else {
      for (size_t channel = 0; channel < channels; ++channel) {
        row_data[channel] *= alpha;
        sum += static_cast<double>(row_data[channel]);
      }
    }
    const double mean = sum / static_cast<double>(channels);
    double var_sum = 0.0;
    for (size_t channel = 0; channel < channels; ++channel) {
      const double diff = static_cast<double>(row_data[channel]) - mean;
      var_sum += diff * diff;
    }
    const double inv_std =
        1.0 / std::sqrt(var_sum / static_cast<double>(channels) +
                        static_cast<double>(epsilon));
    for (size_t channel = 0; channel < channels; ++channel) {
      const double normalized =
          (static_cast<double>(row_data[channel]) - mean) * inv_std;
      row_data[channel] = static_cast<float>(
          static_cast<double>(betas[channel]) +
          static_cast<double>(gammas[channel]) * normalized);
    }
  }
}

void GemmFp32Reference(size_t rows, size_t outputs, size_t inputs,
                       const float* input, const float* weights_row_major,
                       const float* biases, ActivationFunction activation,
                       float* output) {
  for (size_t row = 0; row < rows; ++row) {
    for (size_t output_idx = 0; output_idx < outputs; ++output_idx) {
      double acc = biases ? static_cast<double>(biases[output_idx]) : 0.0;
      for (size_t input_idx = 0; input_idx < inputs; ++input_idx) {
        acc += static_cast<double>(input[row * inputs + input_idx]) *
               static_cast<double>(
                   weights_row_major[output_idx * inputs + input_idx]);
      }
      output[row * outputs + output_idx] =
          Activate(static_cast<float>(acc), activation);
    }
  }
}

void PolicyQkMatmulReference(size_t policy_d_model, float scaling,
                             const float* q_board, const float* k_board,
                             float* logits_board) {
  for (size_t q_sq = 0; q_sq < kSquares; ++q_sq) {
    for (size_t k_sq = 0; k_sq < kSquares; ++k_sq) {
      double sum = 0.0;
      for (size_t dim = 0; dim < policy_d_model; ++dim) {
        sum += static_cast<double>(q_board[q_sq * policy_d_model + dim]) *
               static_cast<double>(k_board[k_sq * policy_d_model + dim]);
      }
      logits_board[q_sq * kSquares + k_sq] =
          static_cast<float>(sum * static_cast<double>(scaling));
    }
  }
}

void VerifyWinogradAndConv1ZeroCopyLayouts(SimdIsa isa) {
  BlasThreadPool pool(4);
  uint32_t seed = 9500;

  // 1. Winograd tile GEMM zero-copy identity:
  //    Col-major M[out x (B*16)] = W[out x in] * V[in x (B*16)]
  //    <=> Row-major M^T[(B*16) x out] = V^T[(B*16) x in] * W^T[in x out].
  for (size_t output_channels : {size_t{19}, size_t{64}, size_t{128}}) {
    const size_t input_channels = 145;  // > KC=128 to exercise K-blocking
    const size_t batch_size = 3;
    const size_t tile_cols = batch_size * 16;
    const auto w_colmajor =
        MakeRandomFloats(output_channels * input_channels, seed++, -0.5f, 0.5f);
    const auto v_colmajor =
        MakeRandomFloats(input_channels * tile_cols, seed++, -0.8f, 0.8f);
    std::vector<float> expected_m(output_channels * tile_cols, 0.0f);
    std::vector<float> actual_m(output_channels * tile_cols, -7.0f);

    for (size_t col = 0; col < tile_cols; ++col) {
      for (size_t row = 0; row < output_channels; ++row) {
        double acc = 0.0;
        for (size_t k = 0; k < input_channels; ++k) {
          acc += static_cast<double>(w_colmajor[k * output_channels + row]) *
                 static_cast<double>(v_colmajor[col * input_channels + k]);
        }
        expected_m[col * output_channels + row] = static_cast<float>(acc);
      }
    }

    RunGemmFp32(tile_cols, output_channels, input_channels, v_colmajor.data(),
                w_colmajor.data(), nullptr, ACTIVATION_NONE, actual_m.data(),
                &pool, isa);
    for (size_t idx = 0; idx < expected_m.size(); ++idx) {
      EXPECT_NEAR(actual_m[idx], expected_m[idx], 2e-4f)
          << "Winograd zero-copy out=" << output_channels << " idx=" << idx;
    }
  }

  // 2. Conv1 1x1 zero-copy identity:
  //    output[out][64] = weights[out][in] * input[in][64].
  for (size_t output_channels : {size_t{1}, size_t{32}, size_t{73}}) {
    const size_t input_channels = 160;
    const auto weights =
        MakeRandomFloats(output_channels * input_channels, seed++, -0.5f, 0.5f);
    const auto input =
        MakeRandomFloats(input_channels * kSquares, seed++, -0.8f, 0.8f);
    std::vector<float> expected(output_channels * kSquares, 0.0f);
    std::vector<float> actual(output_channels * kSquares, -9.0f);

    for (size_t out_ch = 0; out_ch < output_channels; ++out_ch) {
      for (size_t sq = 0; sq < kSquares; ++sq) {
        double acc = 0.0;
        for (size_t in_ch = 0; in_ch < input_channels; ++in_ch) {
          acc += static_cast<double>(weights[out_ch * input_channels + in_ch]) *
                 static_cast<double>(input[in_ch * kSquares + sq]);
        }
        expected[out_ch * kSquares + sq] = static_cast<float>(acc);
      }
    }

    RunGemmFp32(output_channels, kSquares, input_channels, weights.data(),
                input.data(), nullptr, ACTIVATION_NONE, actual.data(), &pool,
                isa);
    for (size_t idx = 0; idx < expected.size(); ++idx) {
      EXPECT_NEAR(actual[idx], expected[idx], 2e-4f)
          << "Conv1 zero-copy out=" << output_channels << " idx=" << idx;
    }
  }
}

#if defined(LC0_HAS_AVX512_FP32) || defined(LC0_HAS_AVX2_FP32)

void PrepAttentionInputPeMapReference(size_t batch_size, size_t input_channels,
                                      size_t pe_channels,
                                      const float* input_nchw,
                                      const float* pos_encoding,
                                      float* output_nhwc) {
  const size_t embedding_input_size = input_channels + pe_channels;
  for (size_t batch = 0; batch < batch_size; ++batch) {
    for (size_t square = 0; square < kSquares; ++square) {
      float* row =
          output_nhwc + (batch * kSquares + square) * embedding_input_size;
      for (size_t channel = 0; channel < input_channels; ++channel) {
        row[channel] =
            input_nchw[(batch * input_channels + channel) * kSquares + square];
      }
      for (size_t channel = 0; channel < pe_channels; ++channel) {
        row[input_channels + channel] =
            pos_encoding[square * pe_channels + channel];
      }
    }
  }
}

void ApplyInputGatingReference(size_t batch_size, size_t embedding_size,
                               float* flow_nhwc, const float* mult_nhwc,
                               const float* add_nhwc) {
  const size_t board_stride = kSquares * embedding_size;
  for (size_t batch = 0; batch < batch_size; ++batch) {
    float* board = flow_nhwc + batch * board_stride;
    for (size_t idx = 0; idx < board_stride; ++idx) {
      board[idx] = board[idx] * mult_nhwc[idx] + add_nhwc[idx];
    }
  }
}

void AttentionPolicyPromoReference(size_t policy_d_model, const float* k_board,
                                   const float* ip4_pol_w,
                                   float* logits_board) {
  float promotion_offsets[4][8];
  for (int promo = 0; promo < 4; ++promo) {
    for (int dest_file = 0; dest_file < 8; ++dest_file) {
      double sum = 0.0;
      for (size_t dim = 0; dim < policy_d_model; ++dim) {
        sum += static_cast<double>(
                   k_board[(56 + dest_file) * policy_d_model + dim]) *
               static_cast<double>(ip4_pol_w[promo * policy_d_model + dim]);
      }
      promotion_offsets[promo][dest_file] = static_cast<float>(sum);
    }
  }
  for (int promo = 0; promo < 3; ++promo) {
    for (int dest_file = 0; dest_file < 8; ++dest_file) {
      promotion_offsets[promo][dest_file] += promotion_offsets[3][dest_file];
    }
  }
  for (int src_file = 0; src_file < 8; ++src_file) {
    for (int dest_file = 0; dest_file < 8; ++dest_file) {
      for (int promo = 0; promo < 3; ++promo) {
        logits_board[64 * 64 + 24 * src_file + 3 * dest_file + promo] =
            logits_board[(48 + src_file) * 64 + 56 + dest_file] +
            promotion_offsets[promo][dest_file];
      }
    }
  }
}

void Softmax64Reference(size_t rows, float* data) {
  for (size_t row = 0; row < rows; ++row) {
    float* row_data = data + row * kSquares;
    float max_val = row_data[0];
    for (size_t col = 1; col < kSquares; ++col) {
      max_val = std::max(max_val, row_data[col]);
    }
    double denom = 0.0;
    double exps[kSquares];
    for (size_t col = 0; col < kSquares; ++col) {
      exps[col] = std::exp(static_cast<double>(row_data[col] - max_val));
      denom += exps[col];
    }
    for (size_t col = 0; col < kSquares; ++col) {
      row_data[col] = static_cast<float>(exps[col] / denom);
    }
  }
}

void MhaAttentionHead32Reference(size_t d_model, float scaling,
                                 const float* q_board, const float* k_board,
                                 const float* v_board,
                                 const float* smolgen_bias, size_t head_index,
                                 float* attn_board) {
  constexpr size_t kDepth = 32;
  const size_t head_offset = head_index * kDepth;
  float scores[kSquares * kSquares];
  for (size_t q_sq = 0; q_sq < kSquares; ++q_sq) {
    const float* q_row = q_board + q_sq * d_model + head_offset;
    for (size_t k_sq = 0; k_sq < kSquares; ++k_sq) {
      const float* k_row = k_board + k_sq * d_model + head_offset;
      double dot = 0.0;
      for (size_t dim = 0; dim < kDepth; ++dim) {
        dot += static_cast<double>(q_row[dim]) * static_cast<double>(k_row[dim]);
      }
      double score = dot * static_cast<double>(scaling);
      if (smolgen_bias != nullptr) {
        score += static_cast<double>(smolgen_bias[q_sq * kSquares + k_sq]);
      }
      scores[q_sq * kSquares + k_sq] = static_cast<float>(score);
    }
  }
  Softmax64Reference(kSquares, scores);

  for (size_t q_sq = 0; q_sq < kSquares; ++q_sq) {
    float* out_row = attn_board + q_sq * d_model + head_offset;
    for (size_t dim = 0; dim < kDepth; ++dim) {
      double acc = 0.0;
      for (size_t v_sq = 0; v_sq < kSquares; ++v_sq) {
        acc += static_cast<double>(scores[q_sq * kSquares + v_sq]) *
               static_cast<double>(
                   v_board[v_sq * d_model + head_offset + dim]);
      }
      out_row[dim] = static_cast<float>(acc);
    }
  }
}

using GemmFn = void (*)(size_t, size_t, size_t, size_t, size_t, size_t,
                        const float*, const float*, const float*,
                        ActivationFunction, float*);
using LayoutFn = void (*)(size_t, size_t, const float*, float*);
using PrepPeFn = void (*)(size_t, size_t, size_t, const float*, const float*,
                          float*);
using GatingFn = void (*)(size_t, size_t, float*, const float*, const float*);
using PolicyPromoFn = void (*)(size_t, const float*, const float*, float*);
using PolicyQkFn = void (*)(size_t, float, const float*, const float*, float*);
using Softmax64Fn = void (*)(size_t, float*);
using LayerNormFn = void (*)(size_t, size_t, float*, float, const float*,
                             const float*, const float*, float);
using MhaHead32Fn = void (*)(size_t, float, const float*, const float*,
                             const float*, const float*, size_t, float*);

void VerifyGemmKernel(GemmFn kernel, SimdIsa isa) {
  const ActivationFunction activations[] = {
      ACTIVATION_NONE, ACTIVATION_RELU, ACTIVATION_RELU_2,
      ACTIVATION_MISH, ACTIVATION_SELU, ACTIVATION_SWISH,
      ACTIVATION_TANH,
  };
  const size_t output_sizes[] = {1, 15, 16, 17, 31, 32, 33, 64};
  const size_t row_sizes[] = {1, 3, 4, 7, 8, 13};
  const size_t input_sizes[] = {1, 7, 33};

  uint32_t seed = 1000;
  for (ActivationFunction activation : activations) {
    for (size_t outputs : output_sizes) {
      for (size_t rows : row_sizes) {
        const size_t inputs = input_sizes[(rows + outputs) % 3];
        const auto input = MakeRandomFloats(rows * inputs, seed++, -1.0f, 1.0f);
        const auto weights =
            MakeRandomFloats(outputs * inputs, seed++, -0.5f, 0.5f);
        const auto weights_t =
            TransposeMatrixFp32(weights.data(), outputs, inputs);
        const auto biases = MakeRandomFloats(outputs, seed++, -0.5f, 0.5f);

        std::vector<float> expected(rows * outputs, 0.0f);
        std::vector<float> actual(rows * outputs, -999.0f);

        GemmFp32Reference(rows, outputs, inputs, input.data(), weights.data(),
                          biases.data(), activation, expected.data());
        kernel(0, rows, 0, outputs, outputs, inputs, input.data(),
               weights_t.data(), biases.data(), activation, actual.data());

        for (size_t idx = 0; idx < expected.size(); ++idx) {
          const float tol =
              std::max(1e-4f, std::fabs(expected[idx]) * 1e-4f);
          EXPECT_NEAR(actual[idx], expected[idx], tol)
              << "activation=" << activation << " rows=" << rows
              << " outputs=" << outputs << " inputs=" << inputs
              << " idx=" << idx;
        }
      }
    }
  }

  // Verify null biases and sub-tile row/column slicing.
  {
    const size_t rows = 13;
    const size_t outputs = 37;
    const size_t inputs = 29;
    const auto input = MakeRandomFloats(rows * inputs, 7771, -1.0f, 1.0f);
    const auto weights = MakeRandomFloats(outputs * inputs, 7772, -0.5f, 0.5f);
    const auto weights_t = TransposeMatrixFp32(weights.data(), outputs, inputs);
    std::vector<float> expected(rows * outputs, 0.0f);
    std::vector<float> actual(rows * outputs, -123.0f);

    GemmFp32Reference(rows, outputs, inputs, input.data(), weights.data(),
                      nullptr, ACTIVATION_NONE, expected.data());
    kernel(0, 5, 0, 16, outputs, inputs, input.data(), weights_t.data(),
           nullptr, ACTIVATION_NONE, actual.data());
    kernel(0, 5, 16, outputs, outputs, inputs, input.data(), weights_t.data(),
           nullptr, ACTIVATION_NONE, actual.data());
    kernel(5, rows, 0, 16, outputs, inputs, input.data(), weights_t.data(),
           nullptr, ACTIVATION_NONE, actual.data());
    kernel(5, rows, 16, outputs, outputs, inputs, input.data(),
           weights_t.data(), nullptr, ACTIVATION_NONE, actual.data());

    for (size_t idx = 0; idx < expected.size(); ++idx) {
      EXPECT_NEAR(actual[idx], expected[idx], 1e-4f) << "subtile idx=" << idx;
    }
  }

  // Verify cache-blocked multi-KC + multi-MC GEMM (inputs > 256, rows > 512,
  // odd outputs and biases == nullptr).
  {
    const size_t rows = 530;
    const size_t outputs = 37;
    const size_t inputs = 300;
    const auto input = MakeRandomFloats(rows * inputs, 7801, -0.5f, 0.5f);
    const auto weights = MakeRandomFloats(outputs * inputs, 7802, -0.3f, 0.3f);
    const auto weights_t = TransposeMatrixFp32(weights.data(), outputs, inputs);
    std::vector<float> expected(rows * outputs, 0.0f);
    std::vector<float> actual(rows * outputs, -33.0f);

    GemmFp32Reference(rows, outputs, inputs, input.data(), weights.data(),
                      nullptr, ACTIVATION_SWISH, expected.data());
    kernel(0, rows, 0, outputs, outputs, inputs, input.data(), weights_t.data(),
           nullptr, ACTIVATION_SWISH, actual.data());
    for (size_t idx = 0; idx < expected.size(); ++idx) {
      const float tol = std::max(2e-4f, std::fabs(expected[idx]) * 2e-4f);
      EXPECT_NEAR(actual[idx], expected[idx], tol) << "blocked idx=" << idx;
    }
  }

  // Verify RunGemmFp32 with multi-threaded BlasThreadPool across dispatch
  // regimes (row-parallel, col-parallel, small-row parallel).
  {
    BlasThreadPool pool(4);
    const struct {
      size_t rows;
      size_t outputs;
      size_t inputs;
    } shapes[] = {
        {64, 65, 48},  // row-parallel
        {4, 129, 256}, // col-parallel
        {3, 24, 1024}, // small-row parallel
        {1, 17, 64},   // single-row inline
    };
    for (const auto& shape : shapes) {
      const auto input =
          MakeRandomFloats(shape.rows * shape.inputs, seed++, -0.8f, 0.8f);
      const auto weights =
          MakeRandomFloats(shape.outputs * shape.inputs, seed++, -0.4f, 0.4f);
      const auto weights_t =
          TransposeMatrixFp32(weights.data(), shape.outputs, shape.inputs);
      const auto biases = MakeRandomFloats(shape.outputs, seed++, -0.5f, 0.5f);

      std::vector<float> expected(shape.rows * shape.outputs, 0.0f);
      std::vector<float> actual(shape.rows * shape.outputs, 0.0f);
      GemmFp32Reference(shape.rows, shape.outputs, shape.inputs, input.data(),
                        weights.data(), biases.data(), ACTIVATION_MISH,
                        expected.data());
      RunGemmFp32(shape.rows, shape.outputs, shape.inputs, input.data(),
                  weights_t.data(), biases.data(), ACTIVATION_MISH,
                  actual.data(), &pool, isa);
      for (size_t idx = 0; idx < expected.size(); ++idx) {
        EXPECT_NEAR(actual[idx], expected[idx], 2e-4f)
            << "RunGemmFp32 rows=" << shape.rows
            << " outputs=" << shape.outputs << " inputs=" << shape.inputs
            << " idx=" << idx;
      }
    }
  }
}

void VerifyNanPropagation(GemmFn kernel) {
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  const ActivationFunction activations[] = {
      ACTIVATION_MISH,
      ACTIVATION_SWISH,
      ACTIVATION_SELU,
  };
  for (size_t outputs : {size_t{16}, size_t{17}}) {
    const size_t rows = 4;
    const size_t inputs = 1;
    std::vector<float> input(rows, 0.5f);
    input[0] = qnan;
    input[2] = qnan;
    std::vector<float> weights_t(inputs * outputs, 1.0f);
    std::vector<float> biases(outputs, 0.0f);
    for (ActivationFunction activation : activations) {
      std::vector<float> actual(rows * outputs, 0.0f);
      kernel(0, rows, 0, outputs, outputs, inputs, input.data(),
             weights_t.data(), biases.data(), activation, actual.data());
      for (size_t row = 0; row < rows; ++row) {
        for (size_t col = 0; col < outputs; ++col) {
          const float value = actual[row * outputs + col];
          if (row == 0 || row == 2) {
            EXPECT_TRUE(std::isnan(value))
                << "Expected NaN propagation act=" << activation
                << " outputs=" << outputs << " row=" << row << " col=" << col;
          } else {
            EXPECT_FALSE(std::isnan(value))
                << "Unexpected NaN act=" << activation
                << " outputs=" << outputs << " row=" << row << " col=" << col;
          }
        }
      }
    }
  }
}

void VerifyLayoutKernel(LayoutFn to_nhwc, LayoutFn to_nchw, SimdIsa isa) {
  const size_t channel_counts[] = {1, 7, 8, 19, 64, 112};
  BlasThreadPool pool(4);
  uint32_t seed = 2000;
  for (size_t channels : channel_counts) {
    for (size_t batch_size : {size_t{1}, size_t{5}}) {
      const size_t count = batch_size * channels * kSquares;
      const auto input = MakeRandomFloats(count, seed++);
      const auto nhwc_input = MakeRandomFloats(count, seed++);
      std::vector<float> ref_nhwc(count, 0.0f);
      std::vector<float> ref_nchw(count, 0.0f);
      std::vector<float> simd_nhwc(count, 0.0f);
      std::vector<float> simd_nchw(count, 0.0f);
      std::vector<float> round_trip_nchw(count, 0.0f);
      std::vector<float> fast_nhwc(count, 0.0f);
      std::vector<float> fast_nchw(count, 0.0f);

      NchwToNhwcReference(batch_size, channels, input.data(), ref_nhwc.data());
      NhwcToNchwReference(batch_size, channels, nhwc_input.data(),
                          ref_nchw.data());
      to_nhwc(batch_size, channels, input.data(), simd_nhwc.data());
      to_nchw(batch_size, channels, nhwc_input.data(), simd_nchw.data());
      to_nchw(batch_size, channels, simd_nhwc.data(), round_trip_nchw.data());

      NchwToNhwcFast(batch_size, channels, input.data(), fast_nhwc.data(),
                     &pool, isa);
      NhwcToNchwFast(batch_size, channels, fast_nhwc.data(), fast_nchw.data(),
                     &pool, isa);

      for (size_t idx = 0; idx < count; ++idx) {
        EXPECT_FLOAT_EQ(simd_nhwc[idx], ref_nhwc[idx])
            << "channels=" << channels << " batch=" << batch_size
            << " idx=" << idx;
        EXPECT_FLOAT_EQ(simd_nchw[idx], ref_nchw[idx])
            << "NhwcToNchw channels=" << channels << " batch=" << batch_size
            << " idx=" << idx;
        EXPECT_FLOAT_EQ(round_trip_nchw[idx], input[idx])
            << "round-trip channels=" << channels << " idx=" << idx;
        EXPECT_FLOAT_EQ(fast_nhwc[idx], ref_nhwc[idx])
            << "NchwToNhwcFast channels=" << channels << " idx=" << idx;
        EXPECT_FLOAT_EQ(fast_nchw[idx], input[idx])
            << "NhwcToNchwFast channels=" << channels << " idx=" << idx;
      }
    }
  }
}

void VerifyPrepPeKernel(PrepPeFn kernel) {
  const struct {
    size_t batch_size;
    size_t input_channels;
    size_t pe_channels;
  } cases[] = {
      {1, 112, 64},
      {5, 112, 64},
      {3, 13, 19},
      {2, 7, 1},
  };
  uint32_t seed = 3000;
  for (const auto& test_case : cases) {
    const size_t input_count =
        test_case.batch_size * test_case.input_channels * kSquares;
    const size_t pe_count = kSquares * test_case.pe_channels;
    const size_t output_count =
        test_case.batch_size * kSquares *
        (test_case.input_channels + test_case.pe_channels);

    const auto input = MakeRandomFloats(input_count, seed++);
    const auto pos_encoding = MakeRandomFloats(pe_count, seed++);
    std::vector<float> expected(output_count, 0.0f);
    std::vector<float> actual(output_count, -77.0f);

    PrepAttentionInputPeMapReference(
        test_case.batch_size, test_case.input_channels, test_case.pe_channels,
        input.data(), pos_encoding.data(), expected.data());
    kernel(test_case.batch_size, test_case.input_channels,
           test_case.pe_channels, input.data(), pos_encoding.data(),
           actual.data());

    for (size_t idx = 0; idx < output_count; ++idx) {
      EXPECT_FLOAT_EQ(actual[idx], expected[idx])
          << "in_ch=" << test_case.input_channels
          << " pe_ch=" << test_case.pe_channels << " idx=" << idx;
    }
  }
}

void VerifyInputGatingKernel(GatingFn kernel) {
  uint32_t seed = 4000;
  for (size_t embedding_size : {size_t{17}, size_t{64}, size_t{256}}) {
    for (size_t batch_size : {size_t{1}, size_t{4}}) {
      const size_t total = batch_size * kSquares * embedding_size;
      const auto initial = MakeRandomFloats(total, seed++);
      const auto mult = MakeRandomFloats(kSquares * embedding_size, seed++);
      const auto add = MakeRandomFloats(kSquares * embedding_size, seed++);

      std::vector<float> expected = initial;
      std::vector<float> actual = initial;
      ApplyInputGatingReference(batch_size, embedding_size, expected.data(),
                                mult.data(), add.data());
      kernel(batch_size, embedding_size, actual.data(), mult.data(),
             add.data());

      for (size_t idx = 0; idx < total; ++idx) {
        EXPECT_NEAR(actual[idx], expected[idx], 1e-6f)
            << "embedding_size=" << embedding_size << " idx=" << idx;
      }
    }
  }
}

void VerifyAttentionPolicyPromoKernel(PolicyPromoFn kernel) {
  uint32_t seed = 5000;
  for (size_t policy_d_model :
       {size_t{15}, size_t{16}, size_t{17}, size_t{32}, size_t{64},
        size_t{73}}) {
    const auto k_board = MakeRandomFloats(kSquares * policy_d_model, seed++);
    const auto ip4_pol_w = MakeRandomFloats(4 * policy_d_model, seed++);
    const auto initial_logits =
        MakeRandomFloats(kAttentionPolicyOutputs, seed++);

    std::vector<float> expected = initial_logits;
    std::vector<float> actual = initial_logits;

    AttentionPolicyPromoReference(policy_d_model, k_board.data(),
                                  ip4_pol_w.data(), expected.data());
    kernel(policy_d_model, k_board.data(), ip4_pol_w.data(), actual.data());

    for (size_t idx = 0; idx < kAttentionPolicyOutputs; ++idx) {
      EXPECT_NEAR(actual[idx], expected[idx], 2e-4f)
          << "policy_d_model=" << policy_d_model << " idx=" << idx;
    }
  }
}

void VerifyPolicyQkMatmulKernel(PolicyQkFn kernel, SimdIsa isa) {
  BlasThreadPool pool(4);
  uint32_t seed = 5500;
  for (size_t policy_d_model :
       {size_t{0}, size_t{1}, size_t{15}, size_t{16}, size_t{17}, size_t{64},
        size_t{73}, size_t{131}}) {
    const float scaling =
        policy_d_model > 0
            ? 1.0f / std::sqrt(static_cast<float>(policy_d_model))
            : 1.0f;
    const size_t batch_size = 5;
    const auto q_all =
        MakeRandomFloats(batch_size * kSquares * policy_d_model, seed++, -1.0f,
                         1.0f);
    const auto k_all =
        MakeRandomFloats(batch_size * kSquares * policy_d_model, seed++, -1.0f,
                         1.0f);

    std::vector<float> expected(batch_size * kAttentionPolicyOutputs, 0.0f);
    std::vector<float> actual_direct(batch_size * kAttentionPolicyOutputs,
                                     -11.0f);
    std::vector<float> actual_parallel(batch_size * kAttentionPolicyOutputs,
                                       -22.0f);

    for (size_t batch = 0; batch < batch_size; ++batch) {
      const float* q_board = q_all.data() + batch * kSquares * policy_d_model;
      const float* k_board = k_all.data() + batch * kSquares * policy_d_model;
      PolicyQkMatmulReference(policy_d_model, scaling, q_board, k_board,
                              expected.data() +
                                  batch * kAttentionPolicyOutputs);
      kernel(policy_d_model, scaling, q_board, k_board,
             actual_direct.data() + batch * kAttentionPolicyOutputs);
    }

    RunPolicyQkMatmul(batch_size, policy_d_model, scaling, q_all.data(),
                      k_all.data(), actual_parallel.data(),
                      kAttentionPolicyOutputs, &pool, isa);

    for (size_t batch = 0; batch < batch_size; ++batch) {
      for (size_t idx = 0; idx < kSquares * kSquares; ++idx) {
        const size_t offset = batch * kAttentionPolicyOutputs + idx;
        EXPECT_NEAR(actual_direct[offset], expected[offset], 2e-4f)
            << "PolicyQk direct d_model=" << policy_d_model
            << " batch=" << batch << " idx=" << idx;
        EXPECT_NEAR(actual_parallel[offset], expected[offset], 2e-4f)
            << "PolicyQk parallel d_model=" << policy_d_model
            << " batch=" << batch << " idx=" << idx;
      }
    }
  }
}

void VerifySoftmax64Kernel(Softmax64Fn kernel) {
  // Random rows with typical logit range.
  const size_t rows = 37;
  auto input = MakeRandomFloats(rows * kSquares, 6001, -10.0f, 10.0f);
  // Row 0: extreme range to test overflow/underflow safety.
  for (size_t col = 0; col < kSquares; ++col) {
    input[col] = -100.0f + static_cast<float>(col) * (200.0f / 63.0f);
  }
  // Row 1: constant values -> uniform 1/64.
  for (size_t col = 0; col < kSquares; ++col) {
    input[kSquares + col] = 42.0f;
  }

  std::vector<float> expected = input;
  std::vector<float> actual = input;
  Softmax64Reference(rows, expected.data());
  kernel(rows, actual.data());

  for (size_t row = 0; row < rows; ++row) {
    float row_sum = 0.0f;
    for (size_t col = 0; col < kSquares; ++col) {
      const size_t idx = row * kSquares + col;
      EXPECT_NEAR(actual[idx], expected[idx], 1e-5f)
          << "row=" << row << " col=" << col;
      row_sum += actual[idx];
    }
    EXPECT_NEAR(row_sum, 1.0f, 1e-5f) << "row=" << row;
  }
}

void VerifyLayerNormKernel(LayerNormFn kernel, SimdIsa isa) {
  BlasThreadPool pool(4);
  uint32_t seed = 7000;
  for (size_t channels :
       {size_t{17}, size_t{32}, size_t{100}, size_t{256}, size_t{384}}) {
    for (bool has_skip : {false, true}) {
      const size_t rows = 40;
      const auto initial = MakeRandomFloats(rows * channels, seed++);
      const auto skip = MakeRandomFloats(rows * channels, seed++);
      const auto gammas = MakeRandomFloats(channels, seed++, 0.2f, 2.0f);
      const auto betas = MakeRandomFloats(channels, seed++, -0.5f, 0.5f);
      const float alpha = has_skip ? 0.65f : 1.0f;
      const float epsilon = (channels == 256) ? 1e-3f : 1e-6f;

      std::vector<float> expected = initial;
      std::vector<float> actual = initial;
      std::vector<float> actual_parallel = initial;

      LayerNorm2DWithSkipReference(rows, channels, expected.data(), alpha,
                                   has_skip ? skip.data() : nullptr,
                                   gammas.data(), betas.data(), epsilon);
      kernel(rows, channels, actual.data(), alpha,
             has_skip ? skip.data() : nullptr, gammas.data(), betas.data(),
             epsilon);
      RunLayerNorm2DWithSkip(rows, channels, actual_parallel.data(), alpha,
                             has_skip ? skip.data() : nullptr, gammas.data(),
                             betas.data(), epsilon, &pool, isa);

      for (size_t idx = 0; idx < expected.size(); ++idx) {
        EXPECT_NEAR(actual[idx], expected[idx], 1e-4f)
            << "channels=" << channels << " skip=" << has_skip
            << " idx=" << idx;
        EXPECT_NEAR(actual_parallel[idx], expected[idx], 1e-4f)
            << "parallel channels=" << channels << " skip=" << has_skip
            << " idx=" << idx;
      }
    }
  }
}

void VerifyMhaHead32Kernel(MhaHead32Fn kernel) {
  constexpr size_t kHeads = 8;
  constexpr size_t kDepth = 32;
  constexpr size_t kDModel = kHeads * kDepth;
  const float scaling = 1.0f / std::sqrt(static_cast<float>(kDepth));

  uint32_t seed = 8000;
  for (bool has_smolgen : {false, true}) {
    const auto q_board = MakeRandomFloats(kSquares * kDModel, seed++);
    const auto k_board = MakeRandomFloats(kSquares * kDModel, seed++);
    const auto v_board = MakeRandomFloats(kSquares * kDModel, seed++);
    const auto smolgen_all =
        MakeRandomFloats(kHeads * kSquares * kSquares, seed++);

    std::vector<float> expected(kSquares * kDModel, 0.0f);
    std::vector<float> actual_out_of_place(kSquares * kDModel, -55.0f);
    std::vector<float> actual_in_place = q_board;

    for (size_t head_index = 0; head_index < kHeads; ++head_index) {
      const float* smolgen_bias =
          has_smolgen ? smolgen_all.data() + head_index * kSquares * kSquares
                      : nullptr;
      MhaAttentionHead32Reference(kDModel, scaling, q_board.data(),
                                  k_board.data(), v_board.data(), smolgen_bias,
                                  head_index, expected.data());
      kernel(kDModel, scaling, q_board.data(), k_board.data(), v_board.data(),
             smolgen_bias, head_index, actual_out_of_place.data());
      kernel(kDModel, scaling, actual_in_place.data(), k_board.data(),
             v_board.data(), smolgen_bias, head_index, actual_in_place.data());
    }

    for (size_t idx = 0; idx < expected.size(); ++idx) {
      EXPECT_NEAR(actual_out_of_place[idx], expected[idx], 1e-4f)
          << "out-of-place smolgen=" << has_smolgen << " idx=" << idx;
      EXPECT_NEAR(actual_in_place[idx], expected[idx], 1e-4f)
          << "in-place smolgen=" << has_smolgen << " idx=" << idx;
    }
  }
}

#endif  // defined(LC0_HAS_AVX512_FP32) || defined(LC0_HAS_AVX2_FP32)

// ---- ISA selection tests ----

TEST(BlasAvxFp32Test, SelectSimdIsaForCapsAutoAndExplicit) {
  const CpuSimdCaps none_caps{false, false};
  const CpuSimdCaps avx2_caps{true, false};
  const CpuSimdCaps both_caps{true, true};

  // Auto selection picks highest compiled + runtime supported ISA.
  EXPECT_EQ(SelectSimdIsaForCaps("auto", both_caps, true, true),
            SimdIsa::kAvx512);
  EXPECT_EQ(SelectSimdIsaForCaps("", both_caps, true, true), SimdIsa::kAvx512);
  EXPECT_EQ(SelectSimdIsaForCaps("auto", both_caps, false, true),
            SimdIsa::kAvx2);
  EXPECT_EQ(SelectSimdIsaForCaps("auto", avx2_caps, true, true),
            SimdIsa::kAvx2);
  EXPECT_EQ(SelectSimdIsaForCaps("auto", none_caps, true, true),
            SimdIsa::kNone);
  EXPECT_EQ(SelectSimdIsaForCaps("auto", both_caps, false, false),
            SimdIsa::kNone);

  // Explicit none / off / false.
  EXPECT_EQ(SelectSimdIsaForCaps("none", both_caps, true, true),
            SimdIsa::kNone);
  EXPECT_EQ(SelectSimdIsaForCaps("off", both_caps, true, true), SimdIsa::kNone);
  EXPECT_EQ(SelectSimdIsaForCaps("false", both_caps, true, true),
            SimdIsa::kNone);

  // Explicit avx512 / avx2 when available.
  EXPECT_EQ(SelectSimdIsaForCaps("avx512", both_caps, true, true),
            SimdIsa::kAvx512);
  EXPECT_EQ(SelectSimdIsaForCaps("avx2", both_caps, true, true),
            SimdIsa::kAvx2);
  EXPECT_EQ(SelectSimdIsaForCaps("avx2", avx2_caps, false, true),
            SimdIsa::kAvx2);

  // Missing ISA throws Exception (either missing CPU cap or not compiled).
  EXPECT_THROW(SelectSimdIsaForCaps("avx512", avx2_caps, true, true),
               Exception);
  EXPECT_THROW(SelectSimdIsaForCaps("avx512", both_caps, false, true),
               Exception);
  EXPECT_THROW(SelectSimdIsaForCaps("avx2", none_caps, true, true), Exception);
  EXPECT_THROW(SelectSimdIsaForCaps("avx2", avx2_caps, true, false), Exception);

  // Unknown option throws Exception.
  EXPECT_THROW(SelectSimdIsaForCaps("sse4", both_caps, true, true), Exception);

  // Names are stable and readable.
  EXPECT_STREQ(SimdIsaName(SimdIsa::kAvx512), "AVX-512");
  EXPECT_STREQ(SimdIsaName(SimdIsa::kAvx2), "AVX2");
  EXPECT_STREQ(SimdIsaName(SimdIsa::kNone), "none");

  EXPECT_STREQ(RuntimeCpuSimdCapsName(both_caps), "AVX-512 + AVX2+FMA");
  EXPECT_STREQ(RuntimeCpuSimdCapsName(avx2_caps), "AVX2+FMA");
  EXPECT_STREQ(RuntimeCpuSimdCapsName(none_caps), "none");

  // Fallback helper warns and falls back cleanly instead of throwing on
  // unavailable explicit AVX tiers.
  const SimdSelectionResult fallback_to_avx2 =
      SelectSimdIsaWithFallbackForCaps("avx512", avx2_caps, true, true);
  EXPECT_EQ(fallback_to_avx2.selected_isa, SimdIsa::kAvx2);
  EXPECT_NE(fallback_to_avx2.warning.find("not supported by this CPU"),
            std::string::npos);

  const SimdSelectionResult unbuilt_avx512_fallback =
      SelectSimdIsaWithFallbackForCaps("avx512", both_caps, false, true);
  EXPECT_EQ(unbuilt_avx512_fallback.selected_isa, SimdIsa::kAvx2);
  EXPECT_NE(
      unbuilt_avx512_fallback.warning.find("not compiled into this binary"),
      std::string::npos);

  const SimdSelectionResult unbuilt_avx2_fallback =
      SelectSimdIsaWithFallbackForCaps("avx2", both_caps, false, false);
  EXPECT_EQ(unbuilt_avx2_fallback.selected_isa, SimdIsa::kNone);
  EXPECT_NE(unbuilt_avx2_fallback.warning.find("not compiled into this binary"),
            std::string::npos);

  const SimdSelectionResult unsupported_avx2_fallback =
      SelectSimdIsaWithFallbackForCaps("avx2", none_caps, false, true);
  EXPECT_EQ(unsupported_avx2_fallback.selected_isa, SimdIsa::kNone);
  EXPECT_NE(unsupported_avx2_fallback.warning.find("not supported by this CPU"),
            std::string::npos);

  EXPECT_THROW(SelectSimdIsaWithFallbackForCaps("sse4", both_caps, true, true),
               Exception);
}

// ---- AlignedBuffer tests ----

TEST(BlasAvxFp32Test, AlignedBufferAlignmentGrowthResizeZeroAndMove) {
  AlignedBuffer<float> buf;
  EXPECT_TRUE(buf.empty());
  EXPECT_EQ(buf.size(), 0u);
  EXPECT_EQ(buf.data(), nullptr);

  buf.Resize(17);
  EXPECT_FALSE(buf.empty());
  EXPECT_EQ(buf.size(), 17u);
  ASSERT_NE(buf.data(), nullptr);
  EXPECT_EQ(reinterpret_cast<uintptr_t>(buf.data()) % 64u, 0u);

  // Shrinking keeps allocation.
  const float* ptr_before_shrink = buf.data();
  buf.Resize(5);
  EXPECT_EQ(buf.size(), 5u);
  EXPECT_EQ(buf.data(), ptr_before_shrink);

  // Growing beyond capacity reallocates and preserves 64-byte alignment.
  buf.Resize(4096);
  EXPECT_EQ(buf.size(), 4096u);
  EXPECT_EQ(reinterpret_cast<uintptr_t>(buf.data()) % 64u, 0u);
  for (size_t i = 0; i < buf.size(); ++i) {
    buf.data()[i] = static_cast<float>(i + 1);
  }

  // ResizeZero clears all elements.
  buf.ResizeZero(1024);
  EXPECT_EQ(buf.size(), 1024u);
  for (size_t i = 0; i < buf.size(); ++i) {
    EXPECT_FLOAT_EQ(buf.data()[i], 0.0f);
  }
  buf.data()[0] = 3.25f;
  buf.data()[1023] = -7.5f;

  // Move constructor transfers ownership cleanly.
  const float* original_ptr = buf.data();
  AlignedBuffer<float> moved(std::move(buf));
  EXPECT_TRUE(buf.empty());
  EXPECT_EQ(buf.data(), nullptr);
  EXPECT_EQ(moved.size(), 1024u);
  EXPECT_EQ(moved.data(), original_ptr);
  EXPECT_FLOAT_EQ(moved.data()[0], 3.25f);
  EXPECT_FLOAT_EQ(moved.data()[1023], -7.5f);

  // Move assignment transfers ownership and frees previous target buffer.
  AlignedBuffer<float> assigned;
  assigned.Resize(128);
  assigned = std::move(moved);
  EXPECT_TRUE(moved.empty());
  EXPECT_EQ(moved.data(), nullptr);
  EXPECT_EQ(assigned.size(), 1024u);
  EXPECT_EQ(assigned.data(), original_ptr);
  EXPECT_FLOAT_EQ(assigned.data()[0], 3.25f);
  EXPECT_FLOAT_EQ(assigned.data()[1023], -7.5f);
}

// ---- BlasThreadPool tests ----

TEST(BlasAvxFp32Test, ThreadPoolSingleThreadInline) {
  BlasThreadPool pool(1);
  EXPECT_EQ(pool.num_threads(), 1);

  std::vector<int> visited(64, 0);
  size_t call_count = 0;
  pool.ParallelFor(visited.size(), 4,
                   [&](size_t begin, size_t end, size_t tid) {
                     EXPECT_EQ(tid, 0u);
                     ++call_count;
                     for (size_t i = begin; i < end; ++i) {
                       visited[i] += 1;
                     }
                   });
  EXPECT_EQ(call_count, 1u);
  for (int count : visited) {
    EXPECT_EQ(count, 1);
  }

  // Zero items is a no-op.
  bool ran = false;
  pool.ParallelFor(0, 1, [&](size_t, size_t, size_t) { ran = true; });
  EXPECT_FALSE(ran);
}

TEST(BlasAvxFp32Test, ThreadPoolMultiThreadPartitionCompleteness) {
  BlasThreadPool pool(4);
  EXPECT_EQ(pool.num_threads(), 4);

  for (size_t total : {size_t{1}, size_t{3}, size_t{17}, size_t{1000}}) {
    for (size_t min_chunk : {size_t{1}, size_t{4}, size_t{300}}) {
      std::vector<std::atomic<int>> hits(total);
      for (auto& hit : hits) hit.store(0, std::memory_order_relaxed);

      pool.ParallelFor(total, min_chunk,
                       [&](size_t begin, size_t end, size_t tid) {
                         EXPECT_LT(tid, 4u);
                         for (size_t i = begin; i < end; ++i) {
                           hits[i].fetch_add(1, std::memory_order_relaxed);
                         }
                       });

      for (size_t i = 0; i < total; ++i) {
        EXPECT_EQ(hits[i].load(), 1)
            << "total=" << total << " min_chunk=" << min_chunk << " i=" << i;
      }
    }
  }
}

TEST(BlasAvxFp32Test, ThreadPoolNestedAndConcurrentFallback) {
  BlasThreadPool pool(4);

  // Nested ParallelFor from inside an active ParallelFor must fall back inline
  // without deadlocking.
  std::vector<std::atomic<int>> outer_hits(32);
  for (auto& hit : outer_hits) hit.store(0, std::memory_order_relaxed);

  pool.ParallelFor(32, 4, [&](size_t b0, size_t b1, size_t /*tid*/) {
    for (size_t i = b0; i < b1; ++i) {
      int nested_sum = 0;
      pool.ParallelFor(16, 2, [&](size_t nb0, size_t nb1, size_t ntid) {
        EXPECT_EQ(ntid, 0u);
        for (size_t j = nb0; j < nb1; ++j) nested_sum += 1;
      });
      outer_hits[i].store(nested_sum, std::memory_order_relaxed);
    }
  });
  for (size_t i = 0; i < outer_hits.size(); ++i) {
    EXPECT_EQ(outer_hits[i].load(), 16);
  }

  // Concurrent external callers contend on busy_ and run safely inline.
  constexpr int kCallers = 6;
  std::vector<std::thread> callers;
  std::atomic<int> failures{0};
  for (int caller = 0; caller < kCallers; ++caller) {
    callers.emplace_back([&]() {
      for (int iter = 0; iter < 50; ++iter) {
        std::vector<int> values(128, 0);
        pool.ParallelFor(values.size(), 8,
                         [&](size_t b0, size_t b1, size_t /*tid*/) {
                           for (size_t idx = b0; idx < b1; ++idx) {
                             values[idx] += 1;
                           }
                         });
        for (int v : values) {
          if (v != 1) failures.fetch_add(1, std::memory_order_relaxed);
        }
      }
    });
  }
  for (auto& t : callers) t.join();
  EXPECT_EQ(failures.load(), 0);
}

TEST(BlasAvxFp32Test, ThreadPoolExceptionPropagationAndRecovery) {
  BlasThreadPool pool(4);

  // Worker thread throws -> propagated to caller.
  EXPECT_THROW(
      pool.ParallelFor(64, 4,
                       [](size_t /*begin*/, size_t /*end*/, size_t tid) {
                         if (tid == 2) {
                           throw std::runtime_error("worker failure");
                         }
                       }),
      std::runtime_error);

  // Main thread throws -> waits for workers and propagates to caller.
  EXPECT_THROW(
      pool.ParallelFor(64, 4,
                       [](size_t /*begin*/, size_t /*end*/, size_t tid) {
                         if (tid == 0) {
                           throw std::runtime_error("main failure");
                         }
                       }),
      std::runtime_error);

  // Pool remains usable after exceptions.
  std::vector<int> recovered(64, 0);
  pool.ParallelFor(recovered.size(), 4,
                   [&](size_t begin, size_t end, size_t /*tid*/) {
                     for (size_t i = begin; i < end; ++i) recovered[i] = 1;
                   });
  for (int v : recovered) EXPECT_EQ(v, 1);
}

// ---- Scalar fallback helper tests (run on all CPUs) ----

TEST(BlasAvxFp32Test, ScalarFallbackHelpers) {
  BlasThreadPool pool(2);
  const auto input = MakeRandomFloats(5 * 19 * kSquares, 9001);
  std::vector<float> expected_nhwc(input.size(), 0.0f);
  std::vector<float> expected_nchw(input.size(), 0.0f);
  std::vector<float> actual_nhwc(input.size(), 0.0f);
  std::vector<float> actual_nchw(input.size(), 0.0f);

  NchwToNhwcReference(5, 19, input.data(), expected_nhwc.data());
  NhwcToNchwReference(5, 19, expected_nhwc.data(), expected_nchw.data());
  NchwToNhwcFast(5, 19, input.data(), actual_nhwc.data(), &pool,
                 SimdIsa::kNone);
  NhwcToNchwFast(5, 19, actual_nhwc.data(), actual_nchw.data(), &pool,
                 SimdIsa::kNone);
  for (size_t idx = 0; idx < input.size(); ++idx) {
    EXPECT_FLOAT_EQ(actual_nhwc[idx], expected_nhwc[idx]);
    EXPECT_FLOAT_EQ(actual_nchw[idx], expected_nchw[idx]);
    EXPECT_FLOAT_EQ(actual_nchw[idx], input[idx]);
  }

  const size_t rows = 16;
  const size_t channels = 48;
  auto ln_data = MakeRandomFloats(rows * channels, 9002);
  const auto ln_skip = MakeRandomFloats(rows * channels, 9003);
  const auto gammas = MakeRandomFloats(channels, 9004, 0.5f, 1.5f);
  const auto betas = MakeRandomFloats(channels, 9005, -0.5f, 0.5f);
  std::vector<float> ln_expected = ln_data;
  LayerNorm2DWithSkipReference(rows, channels, ln_expected.data(), 0.8f,
                               ln_skip.data(), gammas.data(), betas.data(),
                               1e-5f);
  RunLayerNorm2DWithSkip(rows, channels, ln_data.data(), 0.8f, ln_skip.data(),
                         gammas.data(), betas.data(), 1e-5f, &pool,
                         SimdIsa::kNone);
  for (size_t idx = 0; idx < ln_expected.size(); ++idx) {
    EXPECT_NEAR(ln_data[idx], ln_expected[idx], 1e-4f);
  }

  // Verify standalone scalar RunGemmFp32 across activations + null biases.
  uint32_t seed = 9100;
  const ActivationFunction activations[] = {
      ACTIVATION_NONE, ACTIVATION_RELU, ACTIVATION_RELU_2, ACTIVATION_MISH,
      ACTIVATION_SELU, ACTIVATION_SWISH, ACTIVATION_TANH,  ACTIVATION_SIGMOID,
  };
  for (ActivationFunction activation : activations) {
    const size_t gemm_rows = 11;
    const size_t outputs = 23;
    const size_t inputs = 19;
    const auto gemm_in = MakeRandomFloats(gemm_rows * inputs, seed++, -1.0f, 1.0f);
    const auto gemm_w = MakeRandomFloats(outputs * inputs, seed++, -0.5f, 0.5f);
    const auto gemm_wt = TransposeMatrixFp32(gemm_w.data(), outputs, inputs);
    const auto gemm_b = MakeRandomFloats(outputs, seed++, -0.5f, 0.5f);
    std::vector<float> expected(gemm_rows * outputs, 0.0f);
    std::vector<float> actual(gemm_rows * outputs, 0.0f);
    GemmFp32Reference(gemm_rows, outputs, inputs, gemm_in.data(), gemm_w.data(),
                      activation == ACTIVATION_NONE ? nullptr : gemm_b.data(),
                      activation, expected.data());
    RunGemmFp32(gemm_rows, outputs, inputs, gemm_in.data(), gemm_wt.data(),
                activation == ACTIVATION_NONE ? nullptr : gemm_b.data(),
                activation, actual.data(), &pool, SimdIsa::kNone);
    for (size_t idx = 0; idx < expected.size(); ++idx) {
      const float tol = std::max(1e-4f, std::fabs(expected[idx]) * 1e-4f);
      EXPECT_NEAR(actual[idx], expected[idx], tol)
          << "scalar GEMM act=" << activation << " idx=" << idx;
    }
  }

  // Verify standalone scalar RunPolicyQkMatmul & Winograd/Conv1 zero-copy.
  {
    const size_t policy_d_model = 35;
    const size_t batch_size = 3;
    const float scaling = 1.0f / std::sqrt(static_cast<float>(policy_d_model));
    const auto q_all =
        MakeRandomFloats(batch_size * kSquares * policy_d_model, seed++);
    const auto k_all =
        MakeRandomFloats(batch_size * kSquares * policy_d_model, seed++);
    std::vector<float> expected(batch_size * kAttentionPolicyOutputs, 0.0f);
    std::vector<float> actual(batch_size * kAttentionPolicyOutputs, 0.0f);
    for (size_t batch = 0; batch < batch_size; ++batch) {
      PolicyQkMatmulReference(
          policy_d_model, scaling,
          q_all.data() + batch * kSquares * policy_d_model,
          k_all.data() + batch * kSquares * policy_d_model,
          expected.data() + batch * kAttentionPolicyOutputs);
    }
    RunPolicyQkMatmul(batch_size, policy_d_model, scaling, q_all.data(),
                      k_all.data(), actual.data(), kAttentionPolicyOutputs,
                      &pool, SimdIsa::kNone);
    for (size_t batch = 0; batch < batch_size; ++batch) {
      for (size_t idx = 0; idx < kSquares * kSquares; ++idx) {
        EXPECT_NEAR(actual[batch * kAttentionPolicyOutputs + idx],
                    expected[batch * kAttentionPolicyOutputs + idx], 1e-4f);
      }
    }
  }

  VerifyWinogradAndConv1ZeroCopyLayouts(SimdIsa::kNone);
}

// ---- AVX-512 FP32 kernel tests ----

#ifdef LC0_HAS_AVX512_FP32
TEST(BlasAvxFp32Test, GemmFp32Avx512) {
  if (!CpuSupportsAvx512Fp32()) GTEST_SKIP() << "AVX-512 not supported on CPU";
  VerifyGemmKernel(&GemmFp32Avx512, SimdIsa::kAvx512);
  VerifyNanPropagation(&GemmFp32Avx512);
  VerifyWinogradAndConv1ZeroCopyLayouts(SimdIsa::kAvx512);
}

TEST(BlasAvxFp32Test, LayoutTransposeAvx512) {
  if (!CpuSupportsAvx512Fp32()) GTEST_SKIP() << "AVX-512 not supported on CPU";
  VerifyLayoutKernel(&NchwToNhwcAvx512, &NhwcToNchwAvx512, SimdIsa::kAvx512);
}

TEST(BlasAvxFp32Test, PrepAttentionInputPeMapAvx512) {
  if (!CpuSupportsAvx512Fp32()) GTEST_SKIP() << "AVX-512 not supported on CPU";
  VerifyPrepPeKernel(&PrepAttentionInputPeMapAvx512);
}

TEST(BlasAvxFp32Test, ApplyInputGatingAvx512) {
  if (!CpuSupportsAvx512Fp32()) GTEST_SKIP() << "AVX-512 not supported on CPU";
  VerifyInputGatingKernel(&ApplyInputGatingAvx512);
}

TEST(BlasAvxFp32Test, AttentionPolicyPromoAvx512) {
  if (!CpuSupportsAvx512Fp32()) GTEST_SKIP() << "AVX-512 not supported on CPU";
  VerifyAttentionPolicyPromoKernel(&AttentionPolicyPromoAvx512);
}

TEST(BlasAvxFp32Test, PolicyQkMatmulAvx512) {
  if (!CpuSupportsAvx512Fp32()) GTEST_SKIP() << "AVX-512 not supported on CPU";
  VerifyPolicyQkMatmulKernel(&PolicyQkMatmulAvx512, SimdIsa::kAvx512);
}

TEST(BlasAvxFp32Test, Softmax64Avx512) {
  if (!CpuSupportsAvx512Fp32()) GTEST_SKIP() << "AVX-512 not supported on CPU";
  VerifySoftmax64Kernel(&Softmax64Avx512);
}

TEST(BlasAvxFp32Test, LayerNorm2DWithSkipAvx512) {
  if (!CpuSupportsAvx512Fp32()) GTEST_SKIP() << "AVX-512 not supported on CPU";
  VerifyLayerNormKernel(&LayerNorm2DWithSkipAvx512, SimdIsa::kAvx512);
}

TEST(BlasAvxFp32Test, MhaAttentionHead32Avx512) {
  if (!CpuSupportsAvx512Fp32()) GTEST_SKIP() << "AVX-512 not supported on CPU";
  VerifyMhaHead32Kernel(&MhaAttentionHead32Avx512);
}
#endif

// ---- AVX2+FMA FP32 kernel tests ----

#ifdef LC0_HAS_AVX2_FP32
TEST(BlasAvxFp32Test, GemmFp32Avx2) {
  if (!CpuSupportsAvx2Fp32()) GTEST_SKIP() << "AVX2+FMA not supported on CPU";
  VerifyGemmKernel(&GemmFp32Avx2, SimdIsa::kAvx2);
  VerifyNanPropagation(&GemmFp32Avx2);
  VerifyWinogradAndConv1ZeroCopyLayouts(SimdIsa::kAvx2);
}

TEST(BlasAvxFp32Test, LayoutTransposeAvx2) {
  if (!CpuSupportsAvx2Fp32()) GTEST_SKIP() << "AVX2+FMA not supported on CPU";
  VerifyLayoutKernel(&NchwToNhwcAvx2, &NhwcToNchwAvx2, SimdIsa::kAvx2);
}

TEST(BlasAvxFp32Test, PrepAttentionInputPeMapAvx2) {
  if (!CpuSupportsAvx2Fp32()) GTEST_SKIP() << "AVX2+FMA not supported on CPU";
  VerifyPrepPeKernel(&PrepAttentionInputPeMapAvx2);
}

TEST(BlasAvxFp32Test, ApplyInputGatingAvx2) {
  if (!CpuSupportsAvx2Fp32()) GTEST_SKIP() << "AVX2+FMA not supported on CPU";
  VerifyInputGatingKernel(&ApplyInputGatingAvx2);
}

TEST(BlasAvxFp32Test, AttentionPolicyPromoAvx2) {
  if (!CpuSupportsAvx2Fp32()) GTEST_SKIP() << "AVX2+FMA not supported on CPU";
  VerifyAttentionPolicyPromoKernel(&AttentionPolicyPromoAvx2);
}

TEST(BlasAvxFp32Test, PolicyQkMatmulAvx2) {
  if (!CpuSupportsAvx2Fp32()) GTEST_SKIP() << "AVX2+FMA not supported on CPU";
  VerifyPolicyQkMatmulKernel(&PolicyQkMatmulAvx2, SimdIsa::kAvx2);
}

TEST(BlasAvxFp32Test, Softmax64Avx2) {
  if (!CpuSupportsAvx2Fp32()) GTEST_SKIP() << "AVX2+FMA not supported on CPU";
  VerifySoftmax64Kernel(&Softmax64Avx2);
}

TEST(BlasAvxFp32Test, LayerNorm2DWithSkipAvx2) {
  if (!CpuSupportsAvx2Fp32()) GTEST_SKIP() << "AVX2+FMA not supported on CPU";
  VerifyLayerNormKernel(&LayerNorm2DWithSkipAvx2, SimdIsa::kAvx2);
}

TEST(BlasAvxFp32Test, MhaAttentionHead32Avx2) {
  if (!CpuSupportsAvx2Fp32()) GTEST_SKIP() << "AVX2+FMA not supported on CPU";
  VerifyMhaHead32Kernel(&MhaAttentionHead32Avx2);
}
#endif

}  // namespace
}  // namespace blas_backend
}  // namespace lczero

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
