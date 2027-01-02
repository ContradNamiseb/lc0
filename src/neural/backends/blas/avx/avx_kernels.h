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

// Minimal POD-only header included by ISA-specific translation units
// (avx512_fp32.cc, avx2_fp32.cc). Intentionally includes no STL headers or
// inline/template definitions so per-file /arch or -m flags cannot emit
// VEX/EVEX instructions into shared COMDAT functions across the binary.

#include <cstddef>
#include <cstdint>

#include "neural/tables/activation_function.h"

namespace lczero {

// Declared here without pulling in activation.h (<vector>) for the rare
// fallback activation path inside ISA translation units.
float Activate(float val, ActivationFunction activation);

namespace blas_backend {

#ifdef LC0_HAS_AVX512_FP32
void GemmFp32Avx512(size_t row_begin, size_t row_end, size_t col_begin,
                    size_t col_end, size_t outputs, size_t inputs,
                    const float* input, const float* weights_transposed,
                    const float* biases, ActivationFunction activation,
                    float* output);

void NchwToNhwcAvx512(size_t batch_size, size_t channels, const float* input,
                      float* output);
void NhwcToNchwAvx512(size_t batch_size, size_t channels, const float* input,
                      float* output);

void PrepAttentionInputPeMapAvx512(size_t batch_size, size_t input_channels,
                                   size_t pe_channels, const float* input_nchw,
                                   const float* pos_encoding,
                                   float* output_nhwc);

void ApplyInputGatingAvx512(size_t batch_size, size_t embedding_size,
                            float* flow_nhwc, const float* mult_nhwc,
                            const float* add_nhwc);

void AttentionPolicyPromoAvx512(size_t policy_d_model, const float* k_board,
                                const float* ip4_pol_w, float* logits_board);

// Computes scaled 64x64 attention policy Q * K^T for a single board:
// logits_board[r * 64 + c] = scaling * dot(Q[r], K[c]).
void PolicyQkMatmulAvx512(size_t policy_d_model, float scaling,
                          const float* q_board, const float* k_board,
                          float* logits_board);

// Computes one attention head (head_index, depth == 32) on a single 64-square
// board: attn_h = Softmax(Q_h * K_h^T * scaling [+ smolgen_bias]) * V_h.
// `attn_board` may alias `q_board` because heads write disjoint 128-byte
// slices after reading their Q row tile.
void MhaAttentionHead32Avx512(size_t d_model, float scaling,
                              const float* q_board, const float* k_board,
                              const float* v_board, const float* smolgen_bias,
                              size_t head_index, float* attn_board);

// In-place AVX-512 Softmax over `rows` rows of exactly 64 floats each.
void Softmax64Avx512(size_t rows, float* data);

// In-place AVX-512 LayerNorm with optional skip connection.
void LayerNorm2DWithSkipAvx512(size_t rows, size_t channels, float* data,
                               float alpha, const float* skip,
                               const float* gammas, const float* betas,
                               float epsilon);
#endif

#ifdef LC0_HAS_AVX2_FP32
void GemmFp32Avx2(size_t row_begin, size_t row_end, size_t col_begin,
                  size_t col_end, size_t outputs, size_t inputs,
                  const float* input, const float* weights_transposed,
                  const float* biases, ActivationFunction activation,
                  float* output);

void NchwToNhwcAvx2(size_t batch_size, size_t channels, const float* input,
                    float* output);
void NhwcToNchwAvx2(size_t batch_size, size_t channels, const float* input,
                    float* output);

void PrepAttentionInputPeMapAvx2(size_t batch_size, size_t input_channels,
                                 size_t pe_channels, const float* input_nchw,
                                 const float* pos_encoding, float* output_nhwc);

void ApplyInputGatingAvx2(size_t batch_size, size_t embedding_size,
                          float* flow_nhwc, const float* mult_nhwc,
                          const float* add_nhwc);

void AttentionPolicyPromoAvx2(size_t policy_d_model, const float* k_board,
                              const float* ip4_pol_w, float* logits_board);

void PolicyQkMatmulAvx2(size_t policy_d_model, float scaling,
                        const float* q_board, const float* k_board,
                        float* logits_board);

void MhaAttentionHead32Avx2(size_t d_model, float scaling, const float* q_board,
                            const float* k_board, const float* v_board,
                            const float* smolgen_bias, size_t head_index,
                            float* attn_board);

void Softmax64Avx2(size_t rows, float* data);

void LayerNorm2DWithSkipAvx2(size_t rows, size_t channels, float* data,
                             float alpha, const float* skip,
                             const float* gammas, const float* betas,
                             float epsilon);
#endif

}  // namespace blas_backend
}  // namespace lczero
