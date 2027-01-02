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
#include <vector>

#include "neural/backends/blas/int8/int8_vnni.h"
#include "neural/backends/shared/activation.h"

namespace lczero {
namespace blas_backend {

// Pure C++ / AVX-512 quantization and dequantization helpers (no ISPC).
// Static Int8Site quantization clamps to [1, 255] (signed [-127, 127] shifted
// by +128 per proto/net.proto):
// q = clamp(rint(x * inverse_scale + zero_point), 1, 255).
void QuantizeToUint8(size_t count, const float* input, float inverse_scale,
                     float zero_point, uint8_t* output,
                     BlasThreadPool* pool = nullptr);

// output[row][col] = scales[col] * (accumulators[row][col] - corrections[col]).
// Used by int8_vnni_test.cc.
void DequantizeRows(size_t rows, size_t outputs, const int32_t* accumulators,
                    const float* scales, const int32_t* corrections,
                    float* output);

// Temporaries of the INT8 layers, kept in the computation's workspace.
// Buffers grow once and never shrink, avoiding per-call heap allocations.
struct Int8Scratch {
  AlignedBuffer<uint8_t> quantized_input;
  // Secondary uint8 buffer for fused producer->consumer pipelines (e.g. FFN1
  // writing quantized input directly for FFN2 without touching FP32 scratch).
  AlignedBuffer<uint8_t> quantized_input2;
  // Per-row dynamic activation scale/min buffers for dynamic W8A8 layers.
  std::vector<float> dynamic_scales;
  std::vector<float> dynamic_mins;
  // NHWC staging buffers for single-layer NCHW Convolve3.
  AlignedBuffer<float> nhwc_input;
  AlignedBuffer<float> nhwc_output;
  // Per-thread scratch for direct 9-tap NHWC AVX-512 VNNI convolutions.
  std::vector<Conv3x3ThreadScratch> conv3_scratch;
  // Non-owning pointer to the network's shared thread pool (nullptr for 1
  // thread).
  BlasThreadPool* pool = nullptr;
};

// One static W8A8 layer executed with AVX-512 VNNI: int8 weights with one scale
// per output channel, and the scale and zero point that quantize the layer's
// input to uint8. Computes
//   y[o] = output_scales[o] * (sum_k q[k] * w[o][k] - zero_point * sum_k
//   w[o][k])
// with q = clamp(rint(x / input_scale + zero_point), 1, 255) for calibrated
// Int8Site layers (zero_point in [1, 255], equivalent to signed [-127, 127]).
class Int8Layer {
 public:
  // `weights` is row-major [outputs][inputs] and only read during construction
  // (packed immediately into VNNI layout). When `is_conv3x3` is true, packs the
  // 3x3 weights for direct 9-tap NHWC convolution instead of GEMM.
  Int8Layer(const std::vector<int8_t>& weights,
            const std::vector<float>& weight_scales, float input_scale,
            uint8_t input_zero_point, bool is_conv3x3 = false,
            bool allow_nr48 = false);

  size_t inputs() const { return inputs_; }
  size_t outputs() const { return outputs_; }
  float inverse_input_scale() const { return inverse_input_scale_; }
  uint8_t input_zero_point() const { return input_zero_point_; }

  // Quantizes `count` floats of this layer's input.
  void QuantizeInput(size_t count, const float* input, uint8_t* output,
                     BlasThreadPool* pool = nullptr) const;

  // output[r][o] = activation(y[r][o] + biases[o]) for `rows` rows of an
  // already quantized input [rows][inputs].
  void Forward(size_t rows, const uint8_t* quantized_input, const float* biases,
               ActivationFunction activation, float* output,
               Int8Scratch& scratch) const;

  // Fused GEMM + activation + requantization directly to uint8 output for a
  // downstream INT8 layer.
  void ForwardQuantized(size_t rows, const uint8_t* quantized_input,
                        const float* biases, ActivationFunction activation,
                        float out_inverse_scale, uint8_t out_zero_point,
                        uint8_t* quantized_output, Int8Scratch& scratch) const;

  // Quantizes `input` [rows][inputs] and runs Forward().
  void Forward(size_t rows, const float* input, const float* biases,
               ActivationFunction activation, float* output,
               Int8Scratch& scratch) const;

  // A 3x3 convolution of an NCHW tensor with these weights ([outputs]
  // [inputs / 9][3][3]), without bias or activation.
  void Convolve3(size_t batch_size, const float* input, float* output,
                 Int8Scratch& scratch) const;

  // A 3x3 convolution on an NHWC tensor [batch_size][64][in_c] -> [64][out_c],
  // with optional fused bias and activation.
  void Convolve3Nhwc(size_t batch_size, const float* input_nhwc,
                     float* output_nhwc, Int8Scratch& scratch,
                     const float* biases = nullptr,
                     ActivationFunction activation = ACTIVATION_NONE) const;

  // SmoothQuant-109 3x3 convolution reading NCHW directly on each worker
  // thread (board-local L1/L2 transpose + plane-109 scale + pad1 quantize)
  // and writing NHWC.
  void Convolve3NchwToNhwc(
      size_t batch_size, const float* input_nchw, float plane109_scale,
      float* output_nhwc, Int8Scratch& scratch, const float* biases = nullptr,
      ActivationFunction activation = ACTIVATION_NONE) const;

  // Runs a complete fused NHWC residual block (conv1 -> bias1 + act ->
  // requant -> conv2 -> optional SE + skip + act) in-place on `tensor_nhwc`.
  static void RunResidualBlockNhwc(size_t batch_size, size_t channels,
                                   float* tensor_nhwc, const Int8Layer& conv1,
                                   const float* conv1_biases,
                                   const Int8Layer& conv2,
                                   const float* conv2_biases,
                                   ActivationFunction activation,
                                   const ResidualSeParams& se,
                                   Int8Scratch& scratch);

 private:
  size_t inputs_;
  size_t outputs_;
  size_t conv_nr_ = 32;
  AlignedBuffer<int8_t> packed_weights_;
  std::vector<float> output_scales_;
  std::vector<int32_t> zero_point_corrections_;
  float inverse_input_scale_;
  uint8_t input_zero_point_;
};

// Runtime-quantized W8A8 linear layer (per-channel symmetric int8 weights +
// per-row dynamic asymmetric uint8 activations). Packs FP32 weights once at
// network load time without requiring calibrated INT8 weights in the net file.
class DynamicInt8Weights {
 public:
  DynamicInt8Weights(const float* weights_fp32, size_t outputs, size_t inputs);

  size_t inputs() const { return inputs_; }
  size_t outputs() const { return outputs_; }

  void PrepareDynamicRows(size_t rows, const float* input,
                          Int8Scratch& scratch) const;

  void ForwardPrepared(size_t rows, const float* biases,
                       ActivationFunction activation, float* output,
                       Int8Scratch& scratch) const;

  void Forward(size_t rows, const float* input, const float* biases,
               ActivationFunction activation, float* output,
               Int8Scratch& scratch) const;

 private:
  size_t inputs_;
  size_t outputs_;
  AlignedBuffer<int8_t> packed_weights_;
  std::vector<float> weight_scales_;
  std::vector<float> weight_sum_scaled_;
};

// Runtime-quantized W8A8 3x3 direct-NHWC convolution (per-channel symmetric
// int8 weights + per-board dynamic uint8 activations).
class DynamicConv3x3Int8 {
 public:
  DynamicConv3x3Int8(const float* weights_oihw, size_t output_channels,
                     size_t input_channels);

  void ForwardNhwc(size_t batch_size, const float* input_nhwc,
                   const float* biases, ActivationFunction activation,
                   float* output_nhwc, Int8Scratch& scratch) const;

 private:
  size_t input_channels_;
  size_t output_channels_;
  AlignedBuffer<int8_t> packed_weights_;
  std::vector<float> weight_scales_;
  std::vector<int32_t> weight_sums_;
};

}  // namespace blas_backend
}  // namespace lczero
