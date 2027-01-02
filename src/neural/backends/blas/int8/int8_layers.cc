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

#include "neural/backends/blas/int8/int8_layers.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>

#include "utils/exception.h"

#ifdef USE_ISPC
#include "int8_layers_ispc.h"
#endif

namespace lczero {
namespace blas_backend {
namespace {

constexpr size_t kSquares = 64;
constexpr size_t kFilterTaps = 9;
constexpr size_t kPadSquares = 10 * 10;

#ifndef USE_ISPC
// Adding and subtracting 1.5 * 2^23 rounds a float in [0, 2^22) to the
// nearest integer, ties to even, like rint(), in a form compilers vectorize.
constexpr float kRoundingConstant = 12582912.0f;

void QuantizeToUint8Scalar(size_t count, const float* input,
                           float inverse_scale, float zero_point,
                           uint8_t* output) {
  for (size_t i = 0; i < count; ++i) {
    const float value =
        std::min(std::max(input[i] * inverse_scale + zero_point, 0.0f), 255.0f);
    output[i] = static_cast<uint8_t>(
        static_cast<int>((value + kRoundingConstant) - kRoundingConstant));
  }
}
#endif

}  // namespace

bool IsAvx512VnniSupportedForCaps(bool cpu_has_avx512_vnni,
                                  bool compiled_avx512_vnni) {
  return compiled_avx512_vnni && cpu_has_avx512_vnni;
}

void QuantizeToUint8(size_t count, const float* input, float inverse_scale,
                     float zero_point, uint8_t* output, BlasThreadPool* pool) {
  auto run_slice = [&](size_t begin, size_t end, size_t /*tid*/) {
    const size_t length = end - begin;
    const float* src = input + begin;
    uint8_t* dst = output + begin;
#ifdef USE_AVX512_VNNI
    if (CpuSupportsAvx512Vnni()) {
      QuantizeToUint8Avx512(length, src, inverse_scale, zero_point, dst);
      return;
    }
#endif
#ifdef USE_ISPC
    ispc::QuantizeToUint8(length, src, inverse_scale, zero_point, dst);
#else
    QuantizeToUint8Scalar(length, src, inverse_scale, zero_point, dst);
#endif
  };

  if (pool && pool->num_threads() > 1 && count >= 16384) {
    // Partition in 64-byte aligned chunks to avoid false sharing.
    const size_t blocks = (count + 63) / 64;
    pool->ParallelFor(blocks, 64, [&](size_t block_begin, size_t block_end,
                                      size_t tid) {
      const size_t item_begin = block_begin * 64;
      const size_t item_end = std::min(count, block_end * 64);
      run_slice(item_begin, item_end, tid);
    });
  } else {
    run_slice(0, count, 0);
  }
}

void DequantizeRows(size_t rows, size_t outputs, const int32_t* accumulators,
                    const float* scales, const int32_t* corrections,
                    float* output) {
#ifdef USE_ISPC
  ispc::DequantizeRows(rows, outputs, accumulators, scales, corrections,
                       output);
#else
  for (size_t row = 0; row < rows; ++row) {
    const size_t row_offset = row * outputs;
    const int32_t* row_accumulators = accumulators + row_offset;
    float* row_output = output + row_offset;
    for (size_t col = 0; col < outputs; ++col) {
      row_output[col] =
          scales[col] * static_cast<float>(row_accumulators[col] -
                                           corrections[col]);
    }
  }
#endif
}

// Weight packing helpers

void PackGemmWeights(const int8_t* source, size_t outputs, size_t inputs,
                     size_t nr, AlignedBuffer<int8_t>& destination) {
  const size_t k_groups = (inputs + 3) / 4;
  const size_t n_blocks = (outputs + nr - 1) / nr;
  const size_t total_bytes = n_blocks * k_groups * nr * 4;
  destination.ResizeZero(total_bytes);
  int8_t* out = destination.data();

  for (size_t n_block = 0; n_block < n_blocks; ++n_block) {
    const size_t n_offset = n_block * nr;
    const size_t n_valid = std::min(nr, outputs - n_offset);
    int8_t* block_destination = out + n_block * k_groups * nr * 4;
    for (size_t k_group = 0; k_group < k_groups; ++k_group) {
      const size_t k_offset = k_group * 4;
      const size_t k_valid = std::min<size_t>(4, inputs - k_offset);
      int8_t* group_destination = block_destination + k_group * nr * 4;
      for (size_t output_lane = 0; output_lane < n_valid; ++output_lane) {
        const int8_t* weight_row =
            source + (n_offset + output_lane) * inputs + k_offset;
        for (size_t byte_index = 0; byte_index < k_valid; ++byte_index) {
          group_destination[output_lane * 4 + byte_index] =
              weight_row[byte_index];
        }
      }
    }
  }
}

void PackConv3x3Weights(const int8_t* source, size_t outputs,
                        size_t input_channels, size_t nr,
                        AlignedBuffer<int8_t>& destination) {
  const size_t k_groups = (input_channels + 3) / 4;
  const size_t n_blocks = (outputs + nr - 1) / nr;
  const size_t tap_stride = k_groups * nr * 4;
  destination.ResizeZero(n_blocks * kFilterTaps * tap_stride);
  int8_t* out = destination.data();
  const size_t row_stride = input_channels * kFilterTaps;

  for (size_t n_block = 0; n_block < n_blocks; ++n_block) {
    const size_t n_offset = n_block * nr;
    const size_t n_valid = std::min(nr, outputs - n_offset);
    for (size_t tap = 0; tap < kFilterTaps; ++tap) {
      int8_t* tap_destination =
          out + (n_block * kFilterTaps + tap) * tap_stride;
      for (size_t k_group = 0; k_group < k_groups; ++k_group) {
        const size_t channel_offset = k_group * 4;
        const size_t channel_valid =
            std::min<size_t>(4, input_channels - channel_offset);
        int8_t* group_destination = tap_destination + k_group * nr * 4;
        for (size_t output_lane = 0; output_lane < n_valid; ++output_lane) {
          const int8_t* weight_row =
              source + (n_offset + output_lane) * row_stride;
          for (size_t byte_index = 0; byte_index < channel_valid;
               ++byte_index) {
            group_destination[output_lane * 4 + byte_index] =
                weight_row[(channel_offset + byte_index) * kFilterTaps + tap];
          }
        }
      }
    }
  }
}

// Int8Layer

Int8Layer::Int8Layer(const std::vector<int8_t>& weights,
                     const std::vector<float>& weight_scales, float input_scale,
                     uint8_t input_zero_point, bool is_conv3x3,
                     bool allow_nr48)
    : outputs_(weight_scales.size()),
      inverse_input_scale_(1.0f / input_scale),
      input_zero_point_(input_zero_point) {
  if (outputs_ == 0 || weights.size() % outputs_ != 0) {
    throw Exception("INT8 weights don't match their scales.");
  }
  inputs_ = weights.size() / outputs_;
  output_scales_.resize(outputs_);
  zero_point_corrections_.resize(outputs_);
  for (size_t output_index = 0; output_index < outputs_; ++output_index) {
    int32_t weight_sum = 0;
    for (size_t input_index = 0; input_index < inputs_; ++input_index) {
      weight_sum += weights[output_index * inputs_ + input_index];
    }
    zero_point_corrections_[output_index] =
        static_cast<int32_t>(input_zero_point) * weight_sum;
    output_scales_[output_index] = input_scale * weight_scales[output_index];
  }

  if (is_conv3x3) {
    const size_t input_channels = inputs_ / kFilterTaps;
    conv_nr_ = (allow_nr48 && (outputs_ % 48) == 0) ? 48 : 32;
    PackConv3x3Weights(weights.data(), outputs_, input_channels, conv_nr_,
                       packed_weights_);
  } else {
    PackGemmWeights(weights.data(), outputs_, inputs_, 32, packed_weights_);
  }
}

void Int8Layer::QuantizeInput(size_t count, const float* input, uint8_t* output,
                              BlasThreadPool* pool) const {
  QuantizeToUint8(count, input, inverse_input_scale_,
                  static_cast<float>(input_zero_point_), output, pool);
}

void Int8Layer::Forward(size_t rows, const uint8_t* quantized_input,
                        const float* biases, ActivationFunction activation,
                        float* output, Int8Scratch& scratch) const {
#ifdef USE_AVX512_VNNI
  if (CpuSupportsAvx512Vnni()) {
    if (scratch.pool && scratch.pool->num_threads() > 1 && rows >= 16) {
      // Partition in strips of 8 rows so each thread gets full MR=8 tiles.
      const size_t strips = (rows + 7) / 8;
      scratch.pool->ParallelFor(strips, 2,
                                [&](size_t strip_begin, size_t strip_end,
                                    size_t /*tid*/) {
                                  const size_t row_begin = strip_begin * 8;
                                  const size_t row_end =
                                      std::min(rows, strip_end * 8);
                                  if (row_begin < row_end) {
                                    GemmEpilogueAvx512(
                                        row_begin, row_end, outputs_, inputs_,
                                        quantized_input, packed_weights_.data(),
                                        output_scales_.data(),
                                        zero_point_corrections_.data(), biases,
                                        activation, output);
                                  }
                                });
    } else {
      GemmEpilogueAvx512(0, rows, outputs_, inputs_, quantized_input,
                         packed_weights_.data(), output_scales_.data(),
                         zero_point_corrections_.data(), biases, activation,
                         output);
    }
    return;
  }
#endif
  (void)rows;
  (void)quantized_input;
  (void)biases;
  (void)activation;
  (void)output;
  (void)scratch;
  throw Exception("Int8Layer::Forward requires AVX-512 VNNI.");
}

void Int8Layer::ForwardQuantized(size_t rows, const uint8_t* quantized_input,
                                 const float* biases,
                                 ActivationFunction activation,
                                 float out_inverse_scale,
                                 uint8_t out_zero_point,
                                 uint8_t* quantized_output,
                                 Int8Scratch& scratch) const {
#ifdef USE_AVX512_VNNI
  if (CpuSupportsAvx512Vnni()) {
    const float out_zp_float = static_cast<float>(out_zero_point);
    if (scratch.pool && scratch.pool->num_threads() > 1 && rows >= 16) {
      const size_t strips = (rows + 7) / 8;
      scratch.pool->ParallelFor(strips, 2,
                                [&](size_t strip_begin, size_t strip_end,
                                    size_t /*tid*/) {
                                  const size_t row_begin = strip_begin * 8;
                                  const size_t row_end =
                                      std::min(rows, strip_end * 8);
                                  if (row_begin < row_end) {
                                    GemmEpilogueQuantizeAvx512(
                                        row_begin, row_end, outputs_, inputs_,
                                        quantized_input, packed_weights_.data(),
                                        output_scales_.data(),
                                        zero_point_corrections_.data(), biases,
                                        activation, out_inverse_scale,
                                        out_zp_float, quantized_output);
                                  }
                                });
    } else {
      GemmEpilogueQuantizeAvx512(
          0, rows, outputs_, inputs_, quantized_input, packed_weights_.data(),
          output_scales_.data(), zero_point_corrections_.data(), biases,
          activation, out_inverse_scale, out_zp_float, quantized_output);
    }
    return;
  }
#endif
  (void)rows;
  (void)quantized_input;
  (void)biases;
  (void)activation;
  (void)out_inverse_scale;
  (void)out_zero_point;
  (void)quantized_output;
  (void)scratch;
  throw Exception("Int8Layer::ForwardQuantized requires AVX-512 VNNI.");
}

void Int8Layer::Forward(size_t rows, const float* input, const float* biases,
                        ActivationFunction activation, float* output,
                        Int8Scratch& scratch) const {
  scratch.quantized_input.Resize(rows * inputs_);
  QuantizeInput(rows * inputs_, input, scratch.quantized_input.data(),
                scratch.pool);
  Forward(rows, scratch.quantized_input.data(), biases, activation, output,
          scratch);
}

void Int8Layer::RunResidualBlockNhwc(
    size_t batch_size, size_t channels, float* tensor_nhwc,
    const Int8Layer& conv1, const float* conv1_biases, const Int8Layer& conv2,
    const float* conv2_biases, ActivationFunction activation,
    const ResidualSeParams& se, Int8Scratch& scratch) {
  assert(conv1.conv_nr_ == conv2.conv_nr_);
#ifdef USE_AVX512_VNNI
  const size_t max_threads =
      scratch.pool ? static_cast<size_t>(scratch.pool->num_threads()) : 1;
  if (scratch.conv3_scratch.size() < max_threads) {
    scratch.conv3_scratch.resize(max_threads);
  }
  const size_t padded_channels = ((channels + 3) / 4) * 4;

  auto run_boards = [&](size_t batch_begin, size_t batch_end, size_t tid) {
    Conv3x3ThreadScratch& thread_scratch = scratch.conv3_scratch[tid];
    const size_t num_boards = batch_end - batch_begin;
    thread_scratch.pad1.Resize(kPadSquares * padded_channels);
    thread_scratch.pad2.Resize(kPadSquares * padded_channels);
    Conv3x3ScratchView view;
    view.pad1 = thread_scratch.pad1.data();
    view.pad2 = thread_scratch.pad2.data();
    if (se.has_se) {
      thread_scratch.conv2_output.Resize(kSquares * channels);
      thread_scratch.avg_pool.Resize(channels);
      thread_scratch.se_fc1.Resize(se.se_fc_outputs);
      thread_scratch.se_fc2.Resize(2 * channels);
      view.conv2_output = thread_scratch.conv2_output.data();
      view.avg_pool = thread_scratch.avg_pool.data();
      view.se_fc1 = thread_scratch.se_fc1.data();
      view.se_fc2 = thread_scratch.se_fc2.data();
    }
    ResidualBlockBoardsAvx512(
        num_boards, channels, tensor_nhwc + batch_begin * kSquares * channels,
        conv1.packed_weights_.data(), conv1.output_scales_.data(),
        conv1.zero_point_corrections_.data(), conv1_biases,
        conv1.inverse_input_scale_, conv1.input_zero_point_,
        conv2.packed_weights_.data(), conv2.output_scales_.data(),
        conv2.zero_point_corrections_.data(), conv2_biases,
        conv2.inverse_input_scale_, conv2.input_zero_point_, activation, se,
        view, conv1.conv_nr_);
  };

  if (scratch.pool && scratch.pool->num_threads() > 1 && batch_size > 1) {
    scratch.pool->ParallelFor(batch_size, 1, run_boards);
  } else {
    run_boards(0, batch_size, 0);
  }
#else
  (void)batch_size;
  (void)channels;
  (void)tensor_nhwc;
  (void)conv1;
  (void)conv1_biases;
  (void)conv2;
  (void)conv2_biases;
  (void)activation;
  (void)se;
  (void)scratch;
  throw Exception("RunResidualBlockNhwc requires AVX-512 VNNI.");
#endif
}

void Int8Layer::Convolve3Nhwc(size_t batch_size, const float* input_nhwc,
                              float* output_nhwc, Int8Scratch& scratch,
                              const float* biases,
                              ActivationFunction activation) const {
#ifdef USE_AVX512_VNNI
  const size_t input_channels = inputs_ / kFilterTaps;
  const size_t padded_channels = ((input_channels + 3) / 4) * 4;
  const size_t max_threads =
      scratch.pool ? static_cast<size_t>(scratch.pool->num_threads()) : 1;
  if (scratch.conv3_scratch.size() < max_threads) {
    scratch.conv3_scratch.resize(max_threads);
  }

  auto run_boards = [&](size_t batch_begin, size_t batch_end, size_t tid) {
    Conv3x3ThreadScratch& thread_scratch = scratch.conv3_scratch[tid];
    thread_scratch.pad1.Resize(kPadSquares * padded_channels);
    Conv3x3ScratchView view;
    view.pad1 = thread_scratch.pad1.data();
    for (size_t batch = batch_begin; batch < batch_end; ++batch) {
      const float* in_board = input_nhwc + batch * kSquares * input_channels;
      float* out_board = output_nhwc + batch * kSquares * outputs_;
      Conv3x3NhwcBoardAvx512(input_channels, outputs_, in_board,
                             packed_weights_.data(), output_scales_.data(),
                             zero_point_corrections_.data(),
                             inverse_input_scale_, input_zero_point_, out_board,
                             view, biases, activation, conv_nr_);
    }
  };

  if (scratch.pool && scratch.pool->num_threads() > 1 && batch_size > 1) {
    scratch.pool->ParallelFor(batch_size, 1, run_boards);
  } else {
    run_boards(0, batch_size, 0);
  }
#else
  (void)batch_size;
  (void)input_nhwc;
  (void)output_nhwc;
  (void)scratch;
  (void)biases;
  (void)activation;
  throw Exception("Convolve3Nhwc requires AVX-512 VNNI.");
#endif
}

void Int8Layer::Convolve3NchwToNhwc(size_t batch_size, const float* input_nchw,
                                    float plane109_scale, float* output_nhwc,
                                    Int8Scratch& scratch, const float* biases,
                                    ActivationFunction activation) const {
#ifdef USE_AVX512_VNNI
  const size_t input_channels = inputs_ / kFilterTaps;
  const size_t padded_channels = ((input_channels + 3) / 4) * 4;
  const size_t max_threads =
      scratch.pool ? static_cast<size_t>(scratch.pool->num_threads()) : 1;
  if (scratch.conv3_scratch.size() < max_threads) {
    scratch.conv3_scratch.resize(max_threads);
  }

  auto run_boards = [&](size_t batch_begin, size_t batch_end, size_t tid) {
    Conv3x3ThreadScratch& thread_scratch = scratch.conv3_scratch[tid];
    thread_scratch.pad1.Resize(kPadSquares * padded_channels);
    thread_scratch.nhwc_board.Resize(kSquares * input_channels);
    Conv3x3ScratchView view;
    view.pad1 = thread_scratch.pad1.data();
    view.nhwc_board = thread_scratch.nhwc_board.data();
    for (size_t batch = batch_begin; batch < batch_end; ++batch) {
      const float* in_board = input_nchw + batch * kSquares * input_channels;
      float* out_board = output_nhwc + batch * kSquares * outputs_;
      Conv3x3NhwcBoardAvx512(input_channels, outputs_, in_board,
                             packed_weights_.data(), output_scales_.data(),
                             zero_point_corrections_.data(),
                             inverse_input_scale_, input_zero_point_, out_board,
                             view, biases, activation, conv_nr_,
                             /*input_is_nchw=*/true, plane109_scale);
    }
  };

  if (scratch.pool && scratch.pool->num_threads() > 1 && batch_size > 1) {
    scratch.pool->ParallelFor(batch_size, 1, run_boards);
  } else {
    run_boards(0, batch_size, 0);
  }
#else
  (void)batch_size;
  (void)input_nchw;
  (void)plane109_scale;
  (void)output_nhwc;
  (void)scratch;
  (void)biases;
  (void)activation;
  throw Exception("Convolve3NchwToNhwc requires AVX-512 VNNI.");
#endif
}

void Int8Layer::Convolve3(size_t batch_size, const float* input, float* output,
                          Int8Scratch& scratch) const {
  const size_t input_channels = inputs_ / kFilterTaps;
  scratch.nhwc_input.Resize(batch_size * kSquares * input_channels);
  scratch.nhwc_output.Resize(batch_size * kSquares * outputs_);
  NchwToNhwcLayout(batch_size, input_channels, input, scratch.nhwc_input.data(),
                   scratch.pool);
  Convolve3Nhwc(batch_size, scratch.nhwc_input.data(),
                scratch.nhwc_output.data(), scratch);
  NhwcToNchwLayout(batch_size, outputs_, scratch.nhwc_output.data(), output,
                   scratch.pool);
}

// DynamicInt8Weights

DynamicInt8Weights::DynamicInt8Weights(const float* weights_fp32,
                                       size_t outputs, size_t inputs)
    : inputs_(inputs),
      outputs_(outputs),
      weight_scales_(outputs, 0.0f),
      weight_sum_scaled_(outputs, 0.0f) {
  std::vector<int8_t> weights_quantized(outputs * inputs, 0);
  for (size_t output_index = 0; output_index < outputs; ++output_index) {
    const float* row = weights_fp32 + output_index * inputs;
    float max_abs = 0.0f;
    for (size_t input_index = 0; input_index < inputs; ++input_index) {
      max_abs = std::max(max_abs, std::abs(row[input_index]));
    }
    if (max_abs == 0.0f) continue;
    const float scale = max_abs / 127.0f;
    const float inverse_scale = 127.0f / max_abs;
    int32_t weight_sum = 0;
    int8_t* dst = weights_quantized.data() + output_index * inputs;
    for (size_t input_index = 0; input_index < inputs; ++input_index) {
      const float q_float =
          std::clamp(row[input_index] * inverse_scale, -127.0f, 127.0f);
      const int32_t q_int = static_cast<int32_t>(std::lround(q_float));
      dst[input_index] = static_cast<int8_t>(q_int);
      weight_sum += q_int;
    }
    weight_scales_[output_index] = scale;
    weight_sum_scaled_[output_index] = scale * static_cast<float>(weight_sum);
  }
  PackGemmWeights(weights_quantized.data(), outputs_, inputs_, 32,
                  packed_weights_);
}

void DynamicInt8Weights::PrepareDynamicRows(size_t rows, const float* input,
                                            Int8Scratch& scratch) const {
#ifdef USE_AVX512_VNNI
  // Use quantized_input2 so any pre-quantized QKV buffer in quantized_input
  // stays intact across Smolgen.
  scratch.quantized_input2.Resize(rows * inputs_);
  if (scratch.dynamic_scales.size() < rows) {
    scratch.dynamic_scales.resize(rows);
  }
  if (scratch.dynamic_mins.size() < rows) {
    scratch.dynamic_mins.resize(rows);
  }
  uint8_t* quantized_input = scratch.quantized_input2.data();
  float* row_scales = scratch.dynamic_scales.data();
  float* row_mins = scratch.dynamic_mins.data();

  BlasThreadPool* pool = scratch.pool;
  if (pool && pool->num_threads() > 1 && rows * inputs_ >= 16384 && rows >= 8) {
    pool->ParallelFor(rows, 4,
                      [&](size_t row_begin, size_t row_end, size_t /*tid*/) {
                        QuantizeDynamicRowsAvx512(
                            row_end - row_begin, inputs_,
                            input + row_begin * inputs_,
                            quantized_input + row_begin * inputs_,
                            row_scales + row_begin, row_mins + row_begin);
                      });
  } else {
    QuantizeDynamicRowsAvx512(rows, inputs_, input, quantized_input, row_scales,
                              row_mins);
  }
#else
  (void)rows;
  (void)input;
  (void)scratch;
  throw Exception("DynamicInt8Weights requires AVX-512 VNNI.");
#endif
}

void DynamicInt8Weights::ForwardPrepared(size_t rows, const float* biases,
                                         ActivationFunction activation,
                                         float* output,
                                         Int8Scratch& scratch) const {
#ifdef USE_AVX512_VNNI
  const uint8_t* quantized_input = scratch.quantized_input2.data();
  const float* row_scales = scratch.dynamic_scales.data();
  const float* row_mins = scratch.dynamic_mins.data();
  BlasThreadPool* pool = scratch.pool;

  const size_t n_blocks = (outputs_ + 31) / 32;
  if (pool && pool->num_threads() > 1) {
    const size_t num_threads = static_cast<size_t>(pool->num_threads());
    const size_t row_strips = (rows + 7) / 8;
    // Partition by rows when there are enough 8-row strips for all threads;
    // otherwise partition by 32-column output blocks (crucial for small-M
    // Smolgen dense1/dense2 where rows == batch_size).
    if (row_strips >= num_threads * 2) {
      pool->ParallelFor(
          row_strips, 2,
          [&](size_t strip_begin, size_t strip_end, size_t /*tid*/) {
            const size_t row_begin = strip_begin * 8;
            const size_t row_end = std::min(rows, strip_end * 8);
            if (row_begin < row_end) {
              GemmDynamicEpilogueAvx512(
                  row_begin, row_end, 0, n_blocks, outputs_, inputs_,
                  quantized_input, row_scales, row_mins, packed_weights_.data(),
                  weight_scales_.data(), weight_sum_scaled_.data(), biases,
                  activation, output);
            }
          });
    } else if (n_blocks >= 2) {
      pool->ParallelFor(
          n_blocks, 1,
          [&](size_t block_begin, size_t block_end, size_t /*tid*/) {
            if (block_begin < block_end) {
              GemmDynamicEpilogueAvx512(
                  0, rows, block_begin, block_end, outputs_, inputs_,
                  quantized_input, row_scales, row_mins, packed_weights_.data(),
                  weight_scales_.data(), weight_sum_scaled_.data(), biases,
                  activation, output);
            }
          });
    } else {
      GemmDynamicEpilogueAvx512(0, rows, 0, n_blocks, outputs_, inputs_,
                                quantized_input, row_scales, row_mins,
                                packed_weights_.data(), weight_scales_.data(),
                                weight_sum_scaled_.data(), biases, activation,
                                output);
    }
  } else {
    GemmDynamicEpilogueAvx512(0, rows, 0, n_blocks, outputs_, inputs_,
                              quantized_input, row_scales, row_mins,
                              packed_weights_.data(), weight_scales_.data(),
                              weight_sum_scaled_.data(), biases, activation,
                              output);
  }
#else
  (void)rows;
  (void)biases;
  (void)activation;
  (void)output;
  (void)scratch;
  throw Exception("DynamicInt8Weights requires AVX-512 VNNI.");
#endif
}

void DynamicInt8Weights::Forward(size_t rows, const float* input,
                                 const float* biases,
                                 ActivationFunction activation, float* output,
                                 Int8Scratch& scratch) const {
  PrepareDynamicRows(rows, input, scratch);
  ForwardPrepared(rows, biases, activation, output, scratch);
}

// DynamicConv3x3Int8

DynamicConv3x3Int8::DynamicConv3x3Int8(const float* weights_oihw,
                                       size_t output_channels,
                                       size_t input_channels)
    : input_channels_(input_channels),
      output_channels_(output_channels),
      weight_scales_(output_channels, 0.0f),
      weight_sums_(output_channels, 0) {
  const size_t row_len = input_channels * kFilterTaps;
  std::vector<int8_t> weights_quantized(output_channels * row_len, 0);
  for (size_t output_channel = 0; output_channel < output_channels;
       ++output_channel) {
    const float* src = weights_oihw + output_channel * row_len;
    float max_abs = 0.0f;
    for (size_t i = 0; i < row_len; ++i) {
      max_abs = std::max(max_abs, std::abs(src[i]));
    }
    if (max_abs == 0.0f) continue;
    const float scale = max_abs / 127.0f;
    const float inverse_scale = 127.0f / max_abs;
    int32_t weight_sum = 0;
    int8_t* dst = weights_quantized.data() + output_channel * row_len;
    for (size_t i = 0; i < row_len; ++i) {
      const float q_float = std::clamp(src[i] * inverse_scale, -127.0f, 127.0f);
      const int32_t q_int = static_cast<int32_t>(std::lround(q_float));
      dst[i] = static_cast<int8_t>(q_int);
      weight_sum += q_int;
    }
    weight_scales_[output_channel] = scale;
    weight_sums_[output_channel] = weight_sum;
  }
  PackConv3x3Weights(weights_quantized.data(), output_channels_,
                     input_channels_, 32, packed_weights_);
}

void DynamicConv3x3Int8::ForwardNhwc(size_t batch_size, const float* input_nhwc,
                                     const float* biases,
                                     ActivationFunction activation,
                                     float* output_nhwc,
                                     Int8Scratch& scratch) const {
  if (input_channels_ == 0) return;
#ifdef USE_AVX512_VNNI
  const size_t padded_channels = ((input_channels_ + 3) / 4) * 4;
  const size_t max_threads =
      scratch.pool ? static_cast<size_t>(scratch.pool->num_threads()) : 1;
  if (scratch.conv3_scratch.size() < max_threads) {
    scratch.conv3_scratch.resize(max_threads);
  }

  auto run_boards = [&](size_t batch_begin, size_t batch_end, size_t tid) {
    Conv3x3ThreadScratch& thread_scratch = scratch.conv3_scratch[tid];
    thread_scratch.pad1.Resize(kPadSquares * padded_channels);
    thread_scratch.board_scales.Resize(output_channels_);
    thread_scratch.board_zp_corr.Resize(output_channels_);
    Conv3x3ScratchView view;
    view.pad1 = thread_scratch.pad1.data();
    float* board_scales = thread_scratch.board_scales.data();
    int32_t* board_zp_corr = thread_scratch.board_zp_corr.data();
    const size_t board_in_elems = kSquares * input_channels_;

    for (size_t batch = batch_begin; batch < batch_end; ++batch) {
      const float* in_board = input_nhwc + batch * board_in_elems;
      float* out_board = output_nhwc + batch * kSquares * output_channels_;

      float min_val = in_board[0];
      float max_val = min_val;
      for (size_t i = 1; i < board_in_elems; ++i) {
        const float value = in_board[i];
        if (value < min_val) min_val = value;
        if (value > max_val) max_val = value;
      }
      // Include 0.0f so zero-padded board borders are represented accurately.
      if (min_val > 0.0f) min_val = 0.0f;
      if (max_val < 0.0f) max_val = 0.0f;
      const float range = max_val - min_val;
      const bool valid_range = range > 1e-12f;
      const float in_scale = valid_range ? (range / 255.0f) : 1.0f;
      const float inv_in_scale = valid_range ? (255.0f / range) : 0.0f;
      const uint8_t zero_point =
          (!valid_range || min_val == 0.0f)
              ? uint8_t{0}
              : static_cast<uint8_t>(std::clamp<int>(
                    static_cast<int>(std::lround(-min_val * inv_in_scale)), 0,
                    255));

      for (size_t output_channel = 0; output_channel < output_channels_;
           ++output_channel) {
        board_scales[output_channel] =
            in_scale * weight_scales_[output_channel];
        board_zp_corr[output_channel] =
            static_cast<int32_t>(zero_point) * weight_sums_[output_channel];
      }

      Conv3x3NhwcBoardAvx512(input_channels_, output_channels_, in_board,
                             packed_weights_.data(), board_scales,
                             board_zp_corr, inv_in_scale, zero_point, out_board,
                             view, biases, activation);
    }
  };

  if (scratch.pool && scratch.pool->num_threads() > 1 && batch_size > 1) {
    scratch.pool->ParallelFor(batch_size, 1, run_boards);
  } else {
    run_boards(0, batch_size, 0);
  }
#else
  (void)batch_size;
  (void)input_nhwc;
  (void)biases;
  (void)activation;
  (void)output_nhwc;
  (void)scratch;
  throw Exception("DynamicConv3x3Int8 requires AVX-512 VNNI.");
#endif
}

}  // namespace blas_backend
}  // namespace lczero
