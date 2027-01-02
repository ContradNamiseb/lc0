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

// Compiled with AVX-512 FP32 flags; includes only POD headers (no STL) so no
// shared COMDAT functions can acquire EVEX/VEX instructions.

#include <immintrin.h>

#include <cstring>

#include "neural/backends/blas/avx/avx_kernels.h"

namespace lczero {
namespace blas_backend {
namespace {

constexpr size_t kSquares = 64;

inline size_t MinSize(size_t a, size_t b) { return a < b ? a : b; }

// Fast, overflow-safe AVX-512 exp(x) accurate to ~1-2 ULP across [-87, 88].
inline __m512 ExpPsAvx512(__m512 x) {
  const __m512 min_x = _mm512_set1_ps(-87.3f);
  const __m512 max_x = _mm512_set1_ps(88.0f);
  x = _mm512_max_ps(min_x, _mm512_min_ps(max_x, x));

  const __m512 log2_e = _mm512_set1_ps(1.44269504088896341f);
  const __m512 ln2_hi = _mm512_set1_ps(0.693359375f);
  const __m512 ln2_lo = _mm512_set1_ps(-2.12194440e-4f);

  const __m512 k =
      _mm512_roundscale_ps(_mm512_mul_ps(x, log2_e), _MM_FROUND_TO_NEAREST_INT);
  __m512 r = _mm512_fnmadd_ps(k, ln2_hi, x);
  r = _mm512_fnmadd_ps(k, ln2_lo, r);

  // Degree-6 polynomial on [-ln2/2, ln2/2].
  __m512 poly = _mm512_set1_ps(1.38888889e-3f);
  poly = _mm512_fmadd_ps(poly, r, _mm512_set1_ps(8.33333333e-3f));
  poly = _mm512_fmadd_ps(poly, r, _mm512_set1_ps(4.16666667e-2f));
  poly = _mm512_fmadd_ps(poly, r, _mm512_set1_ps(1.66666667e-1f));
  poly = _mm512_fmadd_ps(poly, r, _mm512_set1_ps(0.5f));
  poly = _mm512_fmadd_ps(poly, r, _mm512_set1_ps(1.0f));
  poly = _mm512_fmadd_ps(poly, r, _mm512_set1_ps(1.0f));

  const __m512i exp_bits = _mm512_slli_epi32(
      _mm512_add_epi32(_mm512_cvtps_epi32(k), _mm512_set1_epi32(127)), 23);
  return _mm512_mul_ps(poly, _mm512_castsi512_ps(exp_bits));
}

inline __m512 RcpNrPsAvx512(__m512 d) {
  const __m512 two = _mm512_set1_ps(2.0f);
  const __m512 r0 = _mm512_rcp14_ps(d);
  return _mm512_mul_ps(r0, _mm512_fnmadd_ps(d, r0, two));
}

inline __m512 MishPsAvx512(__m512 x) {
  const __m512 cap = _mm512_set1_ps(20.0f);
  const __m512 two = _mm512_set1_ps(2.0f);
  const __m512 threshold = _mm512_set1_ps(-0.125f);
  const __mmask16 large_mask = _mm512_cmp_ps_mask(x, cap, _CMP_GT_OQ);
  const __m512 clamped = _mm512_min_ps(cap, x);
  const __m512 exp_val = ExpPsAvx512(clamped);
  const __m512 num =
      _mm512_fmadd_ps(exp_val, exp_val, _mm512_add_ps(exp_val, exp_val));
  const __m512 denom =
      _mm512_mul_ps(clamped, RcpNrPsAvx512(_mm512_add_ps(num, two)));
  const __mmask16 neg_mask = _mm512_cmp_ps_mask(clamped, threshold, _CMP_LE_OQ);
  const __m512 pos_branch = _mm512_fnmadd_ps(two, denom, clamped);
  const __m512 neg_branch = _mm512_mul_ps(num, denom);
  const __m512 result = _mm512_mask_blend_ps(neg_mask, pos_branch, neg_branch);
  return _mm512_mask_blend_ps(large_mask, result, x);
}

inline __m512 SwishPsAvx512(__m512 x) {
  const __m512 one = _mm512_set1_ps(1.0f);
  const __m512 neg_x = _mm512_sub_ps(_mm512_setzero_ps(), x);
  return _mm512_mul_ps(x,
                       RcpNrPsAvx512(_mm512_add_ps(one, ExpPsAvx512(neg_x))));
}

inline __m512 SeluPsAvx512(__m512 x) {
  const __m512 scale = _mm512_set1_ps(1.05070098f);
  const __m512 alpha_scale = _mm512_set1_ps(1.67326324f * 1.05070098f);
  const __m512 one = _mm512_set1_ps(1.0f);
  const __mmask16 pos_mask =
      _mm512_cmp_ps_mask(x, _mm512_setzero_ps(), _CMP_GT_OQ);
  const __m512 pos = _mm512_mul_ps(scale, x);
  const __m512 neg =
      _mm512_mul_ps(alpha_scale, _mm512_sub_ps(ExpPsAvx512(x), one));
  return _mm512_mask_blend_ps(pos_mask, neg, pos);
}

inline __m512 ApplyActivationVec(__m512 values, ActivationFunction activation) {
  switch (activation) {
    case ACTIVATION_NONE:
      return values;
    case ACTIVATION_RELU:
      return _mm512_max_ps(values, _mm512_setzero_ps());
    case ACTIVATION_RELU_2: {
      __m512 relu = _mm512_max_ps(values, _mm512_setzero_ps());
      return _mm512_mul_ps(relu, relu);
    }
    case ACTIVATION_MISH:
      return MishPsAvx512(values);
    case ACTIVATION_SELU:
      return SeluPsAvx512(values);
    case ACTIVATION_SWISH:
      return SwishPsAvx512(values);
    default: {
      alignas(64) float tmp[16];
      _mm512_store_ps(tmp, values);
      for (int i = 0; i < 16; ++i) tmp[i] = Activate(tmp[i], activation);
      return _mm512_load_ps(tmp);
    }
  }
}

template <ActivationFunction Act>
inline __m512 ApplyActivationStatic(__m512 values,
                                    ActivationFunction runtime_activation) {
  if constexpr (Act == ACTIVATION_NONE) {
    (void)runtime_activation;
    return values;
  } else if constexpr (Act == ACTIVATION_RELU) {
    (void)runtime_activation;
    return _mm512_max_ps(values, _mm512_setzero_ps());
  } else if constexpr (Act == ACTIVATION_RELU_2) {
    (void)runtime_activation;
    __m512 relu = _mm512_max_ps(values, _mm512_setzero_ps());
    return _mm512_mul_ps(relu, relu);
  } else if constexpr (Act == ACTIVATION_MISH) {
    (void)runtime_activation;
    return MishPsAvx512(values);
  } else if constexpr (Act == ACTIVATION_SELU) {
    (void)runtime_activation;
    return SeluPsAvx512(values);
  } else if constexpr (Act == ACTIVATION_SWISH) {
    (void)runtime_activation;
    return SwishPsAvx512(values);
  } else {
    return ApplyActivationVec(values, runtime_activation);
  }
}

inline void Transpose8x8(const float* source, size_t source_stride,
                         float* destination, size_t destination_stride) {
  __m256 r0 = _mm256_loadu_ps(source + 0 * source_stride);
  __m256 r1 = _mm256_loadu_ps(source + 1 * source_stride);
  __m256 r2 = _mm256_loadu_ps(source + 2 * source_stride);
  __m256 r3 = _mm256_loadu_ps(source + 3 * source_stride);
  __m256 r4 = _mm256_loadu_ps(source + 4 * source_stride);
  __m256 r5 = _mm256_loadu_ps(source + 5 * source_stride);
  __m256 r6 = _mm256_loadu_ps(source + 6 * source_stride);
  __m256 r7 = _mm256_loadu_ps(source + 7 * source_stride);

  __m256 t0 = _mm256_unpacklo_ps(r0, r1);
  __m256 t1 = _mm256_unpackhi_ps(r0, r1);
  __m256 t2 = _mm256_unpacklo_ps(r2, r3);
  __m256 t3 = _mm256_unpackhi_ps(r2, r3);
  __m256 t4 = _mm256_unpacklo_ps(r4, r5);
  __m256 t5 = _mm256_unpackhi_ps(r4, r5);
  __m256 t6 = _mm256_unpacklo_ps(r6, r7);
  __m256 t7 = _mm256_unpackhi_ps(r6, r7);

  __m256 s0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
  __m256 s1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
  __m256 s2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
  __m256 s3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
  __m256 s4 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
  __m256 s5 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
  __m256 s6 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
  __m256 s7 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));

  _mm256_storeu_ps(destination + 0 * destination_stride,
                   _mm256_permute2f128_ps(s0, s4, 0x20));
  _mm256_storeu_ps(destination + 1 * destination_stride,
                   _mm256_permute2f128_ps(s1, s5, 0x20));
  _mm256_storeu_ps(destination + 2 * destination_stride,
                   _mm256_permute2f128_ps(s2, s6, 0x20));
  _mm256_storeu_ps(destination + 3 * destination_stride,
                   _mm256_permute2f128_ps(s3, s7, 0x20));
  _mm256_storeu_ps(destination + 4 * destination_stride,
                   _mm256_permute2f128_ps(s0, s4, 0x31));
  _mm256_storeu_ps(destination + 5 * destination_stride,
                   _mm256_permute2f128_ps(s1, s5, 0x31));
  _mm256_storeu_ps(destination + 6 * destination_stride,
                   _mm256_permute2f128_ps(s2, s6, 0x31));
  _mm256_storeu_ps(destination + 7 * destination_stride,
                   _mm256_permute2f128_ps(s3, s7, 0x31));
}

constexpr size_t kGemmKcAvx512 = 128;  // 128 * 32 * 4 = 16 KB (L1d resident)
constexpr size_t kGemmMcAvx512 =
    512;  // Outer row-block size (no A-packing; keeps C rows warm in L2).

inline void PackBPanel32Avx512(const float* weights_transposed, size_t outputs,
                               size_t k_begin, size_t k_len, size_t col,
                               size_t col_rem,
                               float b_panel[kGemmKcAvx512][32]) {
  if (col_rem == 32) {
    for (size_t k = 0; k < k_len; ++k) {
      const float* src = weights_transposed + (k_begin + k) * outputs + col;
      _mm512_store_ps(&b_panel[k][0], _mm512_loadu_ps(src));
      _mm512_store_ps(&b_panel[k][16], _mm512_loadu_ps(src + 16));
    }
  } else if (col_rem > 16) {
    const __mmask16 mask1 =
        static_cast<__mmask16>((1u << (col_rem - 16)) - 1u);
    for (size_t k = 0; k < k_len; ++k) {
      const float* src = weights_transposed + (k_begin + k) * outputs + col;
      _mm512_store_ps(&b_panel[k][0], _mm512_loadu_ps(src));
      _mm512_store_ps(&b_panel[k][16], _mm512_maskz_loadu_ps(mask1, src + 16));
    }
  } else {
    const __mmask16 mask0 =
        col_rem == 16 ? static_cast<__mmask16>(0xFFFF)
                      : static_cast<__mmask16>((1u << col_rem) - 1u);
    const __m512 zero = _mm512_setzero_ps();
    for (size_t k = 0; k < k_len; ++k) {
      const float* src = weights_transposed + (k_begin + k) * outputs + col;
      _mm512_store_ps(&b_panel[k][0], _mm512_maskz_loadu_ps(mask0, src));
      _mm512_store_ps(&b_panel[k][16], zero);
    }
  }
}

template <ActivationFunction Act, size_t kRows>
inline void GemmFp32RowsPackedAvx512(
    size_t row, size_t col, size_t col_rem, size_t outputs, size_t inputs,
    size_t k_begin, size_t k_len, bool first_k, bool last_k, const float* input,
    const float b_panel[kGemmKcAvx512][32], const float* biases,
    ActivationFunction runtime_activation, float* output) {
  const bool full_tile = (col_rem == 32);
  const __mmask16 mask0 =
      full_tile ? static_cast<__mmask16>(0xFFFF)
                : static_cast<__mmask16>(
                      col_rem >= 16 ? 0xFFFF : ((1u << col_rem) - 1u));
  const __mmask16 mask1 =
      full_tile ? static_cast<__mmask16>(0xFFFF)
                : static_cast<__mmask16>(
                      col_rem > 16 ? ((1u << (col_rem - 16)) - 1u) : 0u);

  const float* input_rows[kRows];
  __m512 acc0[kRows];
  __m512 acc1[kRows];
  for (size_t r = 0; r < kRows; ++r) {
    input_rows[r] = input + (row + r) * inputs + k_begin;
    if (first_k) {
      acc0[r] = _mm512_setzero_ps();
      acc1[r] = _mm512_setzero_ps();
    } else {
      const float* dst = output + (row + r) * outputs + col;
      if (full_tile) {
        acc0[r] = _mm512_loadu_ps(dst);
        acc1[r] = _mm512_loadu_ps(dst + 16);
      } else if (mask1) {
        acc0[r] = _mm512_loadu_ps(dst);
        acc1[r] = _mm512_maskz_loadu_ps(mask1, dst + 16);
      } else {
        acc0[r] = _mm512_maskz_loadu_ps(mask0, dst);
        acc1[r] = _mm512_setzero_ps();
      }
    }
  }

  size_t k = 0;
  if (mask1) {
    for (; k + 4 <= k_len; k += 4) {
      for (size_t unroll = 0; unroll < 4; ++unroll) {
        const __m512 w0 = _mm512_load_ps(&b_panel[k + unroll][0]);
        const __m512 w1 = _mm512_load_ps(&b_panel[k + unroll][16]);
        for (size_t r = 0; r < kRows; ++r) {
          const __m512 a_val = _mm512_set1_ps(input_rows[r][k + unroll]);
          acc0[r] = _mm512_fmadd_ps(a_val, w0, acc0[r]);
          acc1[r] = _mm512_fmadd_ps(a_val, w1, acc1[r]);
        }
      }
    }
    for (; k < k_len; ++k) {
      const __m512 w0 = _mm512_load_ps(&b_panel[k][0]);
      const __m512 w1 = _mm512_load_ps(&b_panel[k][16]);
      for (size_t r = 0; r < kRows; ++r) {
        const __m512 a_val = _mm512_set1_ps(input_rows[r][k]);
        acc0[r] = _mm512_fmadd_ps(a_val, w0, acc0[r]);
        acc1[r] = _mm512_fmadd_ps(a_val, w1, acc1[r]);
      }
    }
  } else {
    for (; k + 4 <= k_len; k += 4) {
      for (size_t unroll = 0; unroll < 4; ++unroll) {
        const __m512 w0 = _mm512_load_ps(&b_panel[k + unroll][0]);
        for (size_t r = 0; r < kRows; ++r) {
          const __m512 a_val = _mm512_set1_ps(input_rows[r][k + unroll]);
          acc0[r] = _mm512_fmadd_ps(a_val, w0, acc0[r]);
        }
      }
    }
    for (; k < k_len; ++k) {
      const __m512 w0 = _mm512_load_ps(&b_panel[k][0]);
      for (size_t r = 0; r < kRows; ++r) {
        const __m512 a_val = _mm512_set1_ps(input_rows[r][k]);
        acc0[r] = _mm512_fmadd_ps(a_val, w0, acc0[r]);
      }
    }
  }

  if (!last_k) {
    for (size_t r = 0; r < kRows; ++r) {
      float* dst = output + (row + r) * outputs + col;
      if (full_tile) {
        _mm512_storeu_ps(dst, acc0[r]);
        _mm512_storeu_ps(dst + 16, acc1[r]);
      } else if (mask1) {
        _mm512_storeu_ps(dst, acc0[r]);
        _mm512_mask_storeu_ps(dst + 16, mask1, acc1[r]);
      } else {
        _mm512_mask_storeu_ps(dst, mask0, acc0[r]);
      }
    }
    return;
  }

  const __m512 bias0 =
      biases ? (full_tile ? _mm512_loadu_ps(biases + col)
                          : _mm512_maskz_loadu_ps(mask0, biases + col))
             : _mm512_setzero_ps();
  const __m512 bias1 =
      biases && mask1
          ? (full_tile ? _mm512_loadu_ps(biases + col + 16)
                       : _mm512_maskz_loadu_ps(mask1, biases + col + 16))
          : _mm512_setzero_ps();

  for (size_t r = 0; r < kRows; ++r) {
    float* dst = output + (row + r) * outputs + col;
    __m512 v0 = _mm512_add_ps(acc0[r], bias0);
    v0 = ApplyActivationStatic<Act>(v0, runtime_activation);
    if (full_tile) {
      __m512 v1 = _mm512_add_ps(acc1[r], bias1);
      v1 = ApplyActivationStatic<Act>(v1, runtime_activation);
      _mm512_storeu_ps(dst, v0);
      _mm512_storeu_ps(dst + 16, v1);
    } else if (mask1) {
      __m512 v1 = _mm512_add_ps(acc1[r], bias1);
      v1 = ApplyActivationStatic<Act>(v1, runtime_activation);
      _mm512_storeu_ps(dst, v0);
      _mm512_mask_storeu_ps(dst + 16, mask1, v1);
    } else {
      _mm512_mask_storeu_ps(dst, mask0, v0);
    }
  }
}

template <ActivationFunction Act, size_t kRows>
inline void GemmFp32RowsAvx512(
    size_t row, size_t col, size_t col_rem, size_t outputs, size_t inputs,
    const float* input, const float* weights_transposed, const float* biases,
    ActivationFunction runtime_activation, float* output) {
  const bool full_tile = (col_rem == 32);
  const __mmask16 mask0 =
      full_tile ? 0xFFFF
                : static_cast<__mmask16>(
                      col_rem >= 16 ? 0xFFFF : ((1u << col_rem) - 1u));
  const __mmask16 mask1 =
      full_tile ? 0xFFFF
                : static_cast<__mmask16>(
                      col_rem > 16 ? ((1u << (col_rem - 16)) - 1u) : 0u);

  const float* input_rows[kRows];
  __m512 acc0[kRows];
  __m512 acc1[kRows];
  for (size_t r = 0; r < kRows; ++r) {
    input_rows[r] = input + (row + r) * inputs;
    acc0[r] = _mm512_setzero_ps();
    acc1[r] = _mm512_setzero_ps();
  }

  size_t k = 0;
  if (full_tile) {
    for (; k + 4 <= inputs; k += 4) {
      for (size_t unroll = 0; unroll < 4; ++unroll) {
        const float* weight_row =
            weights_transposed + (k + unroll) * outputs + col;
        const __m512 w0 = _mm512_loadu_ps(weight_row);
        const __m512 w1 = _mm512_loadu_ps(weight_row + 16);
        for (size_t r = 0; r < kRows; ++r) {
          const __m512 a_val = _mm512_set1_ps(input_rows[r][k + unroll]);
          acc0[r] = _mm512_fmadd_ps(a_val, w0, acc0[r]);
          acc1[r] = _mm512_fmadd_ps(a_val, w1, acc1[r]);
        }
      }
    }
    for (; k < inputs; ++k) {
      const float* weight_row = weights_transposed + k * outputs + col;
      const __m512 w0 = _mm512_loadu_ps(weight_row);
      const __m512 w1 = _mm512_loadu_ps(weight_row + 16);
      for (size_t r = 0; r < kRows; ++r) {
        const __m512 a_val = _mm512_set1_ps(input_rows[r][k]);
        acc0[r] = _mm512_fmadd_ps(a_val, w0, acc0[r]);
        acc1[r] = _mm512_fmadd_ps(a_val, w1, acc1[r]);
      }
    }
  } else if (mask1) {
    for (; k < inputs; ++k) {
      const float* weight_row = weights_transposed + k * outputs + col;
      const __m512 w0 = _mm512_loadu_ps(weight_row);
      const __m512 w1 = _mm512_maskz_loadu_ps(mask1, weight_row + 16);
      for (size_t r = 0; r < kRows; ++r) {
        const __m512 a_val = _mm512_set1_ps(input_rows[r][k]);
        acc0[r] = _mm512_fmadd_ps(a_val, w0, acc0[r]);
        acc1[r] = _mm512_fmadd_ps(a_val, w1, acc1[r]);
      }
    }
  } else {
    for (; k < inputs; ++k) {
      const float* weight_row = weights_transposed + k * outputs + col;
      const __m512 w0 = _mm512_maskz_loadu_ps(mask0, weight_row);
      for (size_t r = 0; r < kRows; ++r) {
        const __m512 a_val = _mm512_set1_ps(input_rows[r][k]);
        acc0[r] = _mm512_fmadd_ps(a_val, w0, acc0[r]);
      }
    }
  }

  const __m512 bias0 =
      biases ? (full_tile ? _mm512_loadu_ps(biases + col)
                          : _mm512_maskz_loadu_ps(mask0, biases + col))
             : _mm512_setzero_ps();
  const __m512 bias1 =
      biases && mask1
          ? (full_tile ? _mm512_loadu_ps(biases + col + 16)
                       : _mm512_maskz_loadu_ps(mask1, biases + col + 16))
          : _mm512_setzero_ps();

  for (size_t r = 0; r < kRows; ++r) {
    float* dst = output + (row + r) * outputs + col;
    __m512 v0 = _mm512_add_ps(acc0[r], bias0);
    v0 = ApplyActivationStatic<Act>(v0, runtime_activation);
    if (full_tile) {
      __m512 v1 = _mm512_add_ps(acc1[r], bias1);
      v1 = ApplyActivationStatic<Act>(v1, runtime_activation);
      _mm512_storeu_ps(dst, v0);
      _mm512_storeu_ps(dst + 16, v1);
    } else if (mask1) {
      __m512 v1 = _mm512_add_ps(acc1[r], bias1);
      v1 = ApplyActivationStatic<Act>(v1, runtime_activation);
      _mm512_storeu_ps(dst, v0);
      _mm512_mask_storeu_ps(dst + 16, mask1, v1);
    } else {
      _mm512_mask_storeu_ps(dst, mask0, v0);
    }
  }
}

template <ActivationFunction Act>
void GemmFp32Avx512Impl(size_t row_begin, size_t row_end, size_t col_begin,
                        size_t col_end, size_t outputs, size_t inputs,
                        const float* input, const float* weights_transposed,
                        const float* biases,
                        ActivationFunction runtime_activation, float* output) {
  // For tiny row counts (<= 4) or zero inputs, stream directly without packing
  // B into a scratch panel.
  if (inputs == 0 || row_end - row_begin <= 4) {
    for (size_t col = col_begin; col < col_end; col += 32) {
      const size_t col_rem = MinSize(32, col_end - col);
      size_t row = row_begin;
      if (row + 4 <= row_end) {
        GemmFp32RowsAvx512<Act, 4>(row, col, col_rem, outputs, inputs, input,
                                   weights_transposed, biases,
                                   runtime_activation, output);
        row += 4;
      }
      for (; row < row_end; ++row) {
        GemmFp32RowsAvx512<Act, 1>(row, col, col_rem, outputs, inputs, input,
                                   weights_transposed, biases,
                                   runtime_activation, output);
      }
    }
    return;
  }

  alignas(64) float b_panel[kGemmKcAvx512][32];
  for (size_t row_block = row_begin; row_block < row_end;
       row_block += kGemmMcAvx512) {
    const size_t mb_end = MinSize(row_block + kGemmMcAvx512, row_end);
    for (size_t k_begin = 0; k_begin < inputs; k_begin += kGemmKcAvx512) {
      const size_t k_len = MinSize(kGemmKcAvx512, inputs - k_begin);
      const bool first_k = (k_begin == 0);
      const bool last_k = (k_begin + k_len == inputs);
      for (size_t col = col_begin; col < col_end; col += 32) {
        const size_t col_rem = MinSize(32, col_end - col);
        PackBPanel32Avx512(weights_transposed, outputs, k_begin, k_len, col,
                           col_rem, b_panel);
        size_t row = row_block;
        for (; row + 8 <= mb_end; row += 8) {
          GemmFp32RowsPackedAvx512<Act, 8>(
              row, col, col_rem, outputs, inputs, k_begin, k_len, first_k,
              last_k, input, b_panel, biases, runtime_activation, output);
        }
        if (row + 4 <= mb_end) {
          GemmFp32RowsPackedAvx512<Act, 4>(
              row, col, col_rem, outputs, inputs, k_begin, k_len, first_k,
              last_k, input, b_panel, biases, runtime_activation, output);
          row += 4;
        }
        for (; row < mb_end; ++row) {
          GemmFp32RowsPackedAvx512<Act, 1>(
              row, col, col_rem, outputs, inputs, k_begin, k_len, first_k,
              last_k, input, b_panel, biases, runtime_activation, output);
        }
      }
    }
  }
}

}  // namespace

void GemmFp32Avx512(size_t row_begin, size_t row_end, size_t col_begin,
                    size_t col_end, size_t outputs, size_t inputs,
                    const float* input, const float* weights_transposed,
                    const float* biases, ActivationFunction activation,
                    float* output) {
  if (row_begin >= row_end || col_begin >= col_end) return;
  switch (activation) {
    case ACTIVATION_NONE:
      GemmFp32Avx512Impl<ACTIVATION_NONE>(
          row_begin, row_end, col_begin, col_end, outputs, inputs, input,
          weights_transposed, biases, activation, output);
      break;
    case ACTIVATION_RELU:
      GemmFp32Avx512Impl<ACTIVATION_RELU>(
          row_begin, row_end, col_begin, col_end, outputs, inputs, input,
          weights_transposed, biases, activation, output);
      break;
    case ACTIVATION_RELU_2:
      GemmFp32Avx512Impl<ACTIVATION_RELU_2>(
          row_begin, row_end, col_begin, col_end, outputs, inputs, input,
          weights_transposed, biases, activation, output);
      break;
    case ACTIVATION_MISH:
      GemmFp32Avx512Impl<ACTIVATION_MISH>(
          row_begin, row_end, col_begin, col_end, outputs, inputs, input,
          weights_transposed, biases, activation, output);
      break;
    case ACTIVATION_SELU:
      GemmFp32Avx512Impl<ACTIVATION_SELU>(
          row_begin, row_end, col_begin, col_end, outputs, inputs, input,
          weights_transposed, biases, activation, output);
      break;
    case ACTIVATION_SWISH:
      GemmFp32Avx512Impl<ACTIVATION_SWISH>(
          row_begin, row_end, col_begin, col_end, outputs, inputs, input,
          weights_transposed, biases, activation, output);
      break;
    default:
      GemmFp32Avx512Impl<ACTIVATION_DEFAULT>(
          row_begin, row_end, col_begin, col_end, outputs, inputs, input,
          weights_transposed, biases, activation, output);
      break;
  }
}

void NchwToNhwcAvx512(size_t batch_size, size_t channels, const float* input,
                      float* output) {
  for (size_t batch = 0; batch < batch_size; ++batch) {
    const float* source = input + batch * channels * kSquares;
    float* destination = output + batch * kSquares * channels;
    size_t channel = 0;
    for (; channel + 8 <= channels; channel += 8) {
      for (size_t square = 0; square < kSquares; square += 8) {
        Transpose8x8(source + channel * kSquares + square, kSquares,
                     destination + square * channels + channel, channels);
      }
    }
    for (; channel < channels; ++channel) {
      for (size_t square = 0; square < kSquares; ++square) {
        destination[square * channels + channel] =
            source[channel * kSquares + square];
      }
    }
  }
}

void NhwcToNchwAvx512(size_t batch_size, size_t channels, const float* input,
                      float* output) {
  for (size_t batch = 0; batch < batch_size; ++batch) {
    const float* source = input + batch * kSquares * channels;
    float* destination = output + batch * channels * kSquares;
    size_t channel = 0;
    for (; channel + 8 <= channels; channel += 8) {
      for (size_t square = 0; square < kSquares; square += 8) {
        Transpose8x8(source + square * channels + channel, channels,
                     destination + channel * kSquares + square, kSquares);
      }
    }
    for (; channel < channels; ++channel) {
      for (size_t square = 0; square < kSquares; ++square) {
        destination[channel * kSquares + square] =
            source[square * channels + channel];
      }
    }
  }
}

void PrepAttentionInputPeMapAvx512(size_t batch_size, size_t input_channels,
                                   size_t pe_channels, const float* input_nchw,
                                   const float* pos_encoding,
                                   float* output_nhwc) {
  const size_t embedding_input_size = input_channels + pe_channels;
  const size_t rem_pe = pe_channels & 15;
  const __mmask16 pe_mask =
      rem_pe ? static_cast<__mmask16>((1u << rem_pe) - 1u) : 0u;

  for (size_t batch = 0; batch < batch_size; ++batch) {
    const float* src = input_nchw + batch * kSquares * input_channels;
    float* dst = output_nhwc + batch * kSquares * embedding_input_size;
    size_t channel = 0;
    for (; channel + 8 <= input_channels; channel += 8) {
      for (size_t square = 0; square < kSquares; square += 8) {
        Transpose8x8(src + channel * kSquares + square, kSquares,
                     dst + square * embedding_input_size + channel,
                     embedding_input_size);
      }
    }
    for (; channel < input_channels; ++channel) {
      for (size_t square = 0; square < kSquares; ++square) {
        dst[square * embedding_input_size + channel] =
            src[channel * kSquares + square];
      }
    }
    for (size_t square = 0; square < kSquares; ++square) {
      const float* pe_src = pos_encoding + square * pe_channels;
      float* pe_dst = dst + square * embedding_input_size + input_channels;
      size_t j = 0;
      for (; j + 16 <= pe_channels; j += 16) {
        _mm512_storeu_ps(pe_dst + j, _mm512_loadu_ps(pe_src + j));
      }
      if (rem_pe) {
        _mm512_mask_storeu_ps(pe_dst + j, pe_mask,
                              _mm512_maskz_loadu_ps(pe_mask, pe_src + j));
      }
    }
  }
}

void ApplyInputGatingAvx512(size_t batch_size, size_t embedding_size,
                            float* flow_nhwc, const float* mult_nhwc,
                            const float* add_nhwc) {
  const size_t board_stride = kSquares * embedding_size;
  for (size_t batch = 0; batch < batch_size; ++batch) {
    float* board = flow_nhwc + batch * board_stride;
    size_t idx = 0;
    for (; idx + 16 <= board_stride; idx += 16) {
      const __m512 f = _mm512_loadu_ps(board + idx);
      const __m512 m = _mm512_loadu_ps(mult_nhwc + idx);
      const __m512 a = _mm512_loadu_ps(add_nhwc + idx);
      _mm512_storeu_ps(board + idx, _mm512_fmadd_ps(f, m, a));
    }
    for (; idx < board_stride; ++idx) {
      board[idx] = board[idx] * mult_nhwc[idx] + add_nhwc[idx];
    }
  }
}

void AttentionPolicyPromoAvx512(size_t policy_d_model, const float* k_board,
                                const float* ip4_pol_w, float* logits_board) {
  float promotion_offsets[4][8];
  const size_t rem = policy_d_model & 15;
  const __mmask16 rem_mask =
      rem ? static_cast<__mmask16>((1u << rem) - 1u) : 0u;

  for (int j = 0; j < 8; ++j) {
    const float* k_row = k_board + (56 + j) * policy_d_model;
    for (int i = 0; i < 4; ++i) {
      const float* w_row = ip4_pol_w + i * policy_d_model;
      __m512 acc0 = _mm512_setzero_ps();
      __m512 acc1 = _mm512_setzero_ps();
      size_t k = 0;
      for (; k + 32 <= policy_d_model; k += 32) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(k_row + k),
                               _mm512_loadu_ps(w_row + k), acc0);
        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(k_row + k + 16),
                               _mm512_loadu_ps(w_row + k + 16), acc1);
      }
      for (; k + 16 <= policy_d_model; k += 16) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(k_row + k),
                               _mm512_loadu_ps(w_row + k), acc0);
      }
      if (rem) {
        acc0 =
            _mm512_fmadd_ps(_mm512_maskz_loadu_ps(rem_mask, k_row + k),
                            _mm512_maskz_loadu_ps(rem_mask, w_row + k), acc0);
      }
      promotion_offsets[i][j] = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
    }
  }
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 8; ++j) {
      promotion_offsets[i][j] += promotion_offsets[3][j];
    }
  }
  for (int k = 0; k < 8; ++k) {
    for (int j = 0; j < 8; ++j) {
      const float base = logits_board[(48 + k) * 64 + 56 + j];
      for (int i = 0; i < 3; ++i) {
        logits_board[64 * 64 + 24 * k + 3 * j + i] =
            base + promotion_offsets[i][j];
      }
    }
  }
}

void PolicyQkMatmulAvx512(size_t policy_d_model, float scaling,
                          const float* q_board, const float* k_board,
                          float* logits_board) {
  if (policy_d_model == 0) {
    std::memset(logits_board, 0, kSquares * kSquares * sizeof(float));
    return;
  }
  constexpr size_t kBlock = 64;
  alignas(64) float k_panel[kBlock][kSquares];
  const __m512 scale_vec = _mm512_set1_ps(scaling);

  for (size_t k_begin = 0; k_begin < policy_d_model; k_begin += kBlock) {
    const size_t k_len = MinSize(kBlock, policy_d_model - k_begin);
    const bool first_k = (k_begin == 0);

    // Transpose K[64][k_len] -> k_panel[k_len][64] and pre-scale.
    size_t k = 0;
    for (; k + 8 <= k_len; k += 8) {
      for (size_t square = 0; square < kSquares; square += 8) {
        Transpose8x8(k_board + square * policy_d_model + k_begin + k,
                     policy_d_model, &k_panel[k][square], kSquares);
      }
    }
    for (; k < k_len; ++k) {
      for (size_t square = 0; square < kSquares; ++square) {
        k_panel[k][square] = k_board[square * policy_d_model + k_begin + k];
      }
    }
    for (size_t kp = 0; kp < k_len; ++kp) {
      float* kp_row = &k_panel[kp][0];
      _mm512_store_ps(kp_row + 0,
                      _mm512_mul_ps(_mm512_load_ps(kp_row + 0), scale_vec));
      _mm512_store_ps(kp_row + 16,
                      _mm512_mul_ps(_mm512_load_ps(kp_row + 16), scale_vec));
      _mm512_store_ps(kp_row + 32,
                      _mm512_mul_ps(_mm512_load_ps(kp_row + 32), scale_vec));
      _mm512_store_ps(kp_row + 48,
                      _mm512_mul_ps(_mm512_load_ps(kp_row + 48), scale_vec));
    }

    for (size_t row = 0; row < kSquares; row += 4) {
      const float* q0 = q_board + (row + 0) * policy_d_model + k_begin;
      const float* q1 = q_board + (row + 1) * policy_d_model + k_begin;
      const float* q2 = q_board + (row + 2) * policy_d_model + k_begin;
      const float* q3 = q_board + (row + 3) * policy_d_model + k_begin;

      __m512 c00, c01, c02, c03;
      __m512 c10, c11, c12, c13;
      __m512 c20, c21, c22, c23;
      __m512 c30, c31, c32, c33;
      if (first_k) {
        c00 = c01 = c02 = c03 = _mm512_setzero_ps();
        c10 = c11 = c12 = c13 = _mm512_setzero_ps();
        c20 = c21 = c22 = c23 = _mm512_setzero_ps();
        c30 = c31 = c32 = c33 = _mm512_setzero_ps();
      } else {
        float* dst = logits_board + row * kSquares;
        c00 = _mm512_loadu_ps(dst + 0 * 64 + 0);
        c01 = _mm512_loadu_ps(dst + 0 * 64 + 16);
        c02 = _mm512_loadu_ps(dst + 0 * 64 + 32);
        c03 = _mm512_loadu_ps(dst + 0 * 64 + 48);
        c10 = _mm512_loadu_ps(dst + 1 * 64 + 0);
        c11 = _mm512_loadu_ps(dst + 1 * 64 + 16);
        c12 = _mm512_loadu_ps(dst + 1 * 64 + 32);
        c13 = _mm512_loadu_ps(dst + 1 * 64 + 48);
        c20 = _mm512_loadu_ps(dst + 2 * 64 + 0);
        c21 = _mm512_loadu_ps(dst + 2 * 64 + 16);
        c22 = _mm512_loadu_ps(dst + 2 * 64 + 32);
        c23 = _mm512_loadu_ps(dst + 2 * 64 + 48);
        c30 = _mm512_loadu_ps(dst + 3 * 64 + 0);
        c31 = _mm512_loadu_ps(dst + 3 * 64 + 16);
        c32 = _mm512_loadu_ps(dst + 3 * 64 + 32);
        c33 = _mm512_loadu_ps(dst + 3 * 64 + 48);
      }

      for (size_t kp = 0; kp < k_len; ++kp) {
        const __m512 b0 = _mm512_load_ps(&k_panel[kp][0]);
        const __m512 b1 = _mm512_load_ps(&k_panel[kp][16]);
        const __m512 b2 = _mm512_load_ps(&k_panel[kp][32]);
        const __m512 b3 = _mm512_load_ps(&k_panel[kp][48]);

        const __m512 a0 = _mm512_set1_ps(q0[kp]);
        c00 = _mm512_fmadd_ps(a0, b0, c00);
        c01 = _mm512_fmadd_ps(a0, b1, c01);
        c02 = _mm512_fmadd_ps(a0, b2, c02);
        c03 = _mm512_fmadd_ps(a0, b3, c03);

        const __m512 a1 = _mm512_set1_ps(q1[kp]);
        c10 = _mm512_fmadd_ps(a1, b0, c10);
        c11 = _mm512_fmadd_ps(a1, b1, c11);
        c12 = _mm512_fmadd_ps(a1, b2, c12);
        c13 = _mm512_fmadd_ps(a1, b3, c13);

        const __m512 a2 = _mm512_set1_ps(q2[kp]);
        c20 = _mm512_fmadd_ps(a2, b0, c20);
        c21 = _mm512_fmadd_ps(a2, b1, c21);
        c22 = _mm512_fmadd_ps(a2, b2, c22);
        c23 = _mm512_fmadd_ps(a2, b3, c23);

        const __m512 a3 = _mm512_set1_ps(q3[kp]);
        c30 = _mm512_fmadd_ps(a3, b0, c30);
        c31 = _mm512_fmadd_ps(a3, b1, c31);
        c32 = _mm512_fmadd_ps(a3, b2, c32);
        c33 = _mm512_fmadd_ps(a3, b3, c33);
      }

      float* dst = logits_board + row * kSquares;
      _mm512_storeu_ps(dst + 0 * 64 + 0, c00);
      _mm512_storeu_ps(dst + 0 * 64 + 16, c01);
      _mm512_storeu_ps(dst + 0 * 64 + 32, c02);
      _mm512_storeu_ps(dst + 0 * 64 + 48, c03);
      _mm512_storeu_ps(dst + 1 * 64 + 0, c10);
      _mm512_storeu_ps(dst + 1 * 64 + 16, c11);
      _mm512_storeu_ps(dst + 1 * 64 + 32, c12);
      _mm512_storeu_ps(dst + 1 * 64 + 48, c13);
      _mm512_storeu_ps(dst + 2 * 64 + 0, c20);
      _mm512_storeu_ps(dst + 2 * 64 + 16, c21);
      _mm512_storeu_ps(dst + 2 * 64 + 32, c22);
      _mm512_storeu_ps(dst + 2 * 64 + 48, c23);
      _mm512_storeu_ps(dst + 3 * 64 + 0, c30);
      _mm512_storeu_ps(dst + 3 * 64 + 16, c31);
      _mm512_storeu_ps(dst + 3 * 64 + 32, c32);
      _mm512_storeu_ps(dst + 3 * 64 + 48, c33);
    }
  }
}

void Softmax64Avx512(size_t rows, float* data) {
  for (size_t row_idx = 0; row_idx < rows; ++row_idx) {
    float* row = data + row_idx * 64;
    __m512 v0 = _mm512_loadu_ps(row + 0);
    __m512 v1 = _mm512_loadu_ps(row + 16);
    __m512 v2 = _mm512_loadu_ps(row + 32);
    __m512 v3 = _mm512_loadu_ps(row + 48);

    const __m512 max_v =
        _mm512_max_ps(_mm512_max_ps(v0, v1), _mm512_max_ps(v2, v3));
    const __m512 max_s = _mm512_set1_ps(_mm512_reduce_max_ps(max_v));

    v0 = ExpPsAvx512(_mm512_sub_ps(v0, max_s));
    v1 = ExpPsAvx512(_mm512_sub_ps(v1, max_s));
    v2 = ExpPsAvx512(_mm512_sub_ps(v2, max_s));
    v3 = ExpPsAvx512(_mm512_sub_ps(v3, max_s));

    const __m512 sum_v =
        _mm512_add_ps(_mm512_add_ps(v0, v1), _mm512_add_ps(v2, v3));
    const float sum = _mm512_reduce_add_ps(sum_v);
    const __m512 inv_sum = _mm512_set1_ps(1.0f / sum);

    _mm512_storeu_ps(row + 0, _mm512_mul_ps(v0, inv_sum));
    _mm512_storeu_ps(row + 16, _mm512_mul_ps(v1, inv_sum));
    _mm512_storeu_ps(row + 32, _mm512_mul_ps(v2, inv_sum));
    _mm512_storeu_ps(row + 48, _mm512_mul_ps(v3, inv_sum));
  }
}

void MhaAttentionHead32Avx512(size_t d_model, float scaling,
                              const float* q_board, const float* k_board,
                              const float* v_board, const float* smolgen_bias,
                              size_t head_index, float* attn_board) {
  const size_t head_offset = head_index * 32;
  alignas(64) float k_transposed[32][64];
  alignas(64) float v_packed[64][32];

  // Transpose K_h[64][32] -> k_transposed[32][64] and pre-scale by scaling.
  for (size_t channel = 0; channel < 32; channel += 8) {
    for (size_t square = 0; square < 64; square += 8) {
      Transpose8x8(k_board + square * d_model + head_offset + channel, d_model,
                   &k_transposed[channel][square], 64);
    }
  }
  const __m512 scale_vec = _mm512_set1_ps(scaling);
  float* k_transposed_flat = &k_transposed[0][0];
  for (size_t i = 0; i < 32 * 64; i += 64) {
    _mm512_store_ps(
        k_transposed_flat + i + 0,
        _mm512_mul_ps(_mm512_load_ps(k_transposed_flat + i + 0), scale_vec));
    _mm512_store_ps(
        k_transposed_flat + i + 16,
        _mm512_mul_ps(_mm512_load_ps(k_transposed_flat + i + 16), scale_vec));
    _mm512_store_ps(
        k_transposed_flat + i + 32,
        _mm512_mul_ps(_mm512_load_ps(k_transposed_flat + i + 32), scale_vec));
    _mm512_store_ps(
        k_transposed_flat + i + 48,
        _mm512_mul_ps(_mm512_load_ps(k_transposed_flat + i + 48), scale_vec));
  }

  // Pack strided V_h[64][32] contiguously so Attn*V stays in L1d.
  for (size_t square = 0; square < 64; ++square) {
    const float* v_src = v_board + square * d_model + head_offset;
    _mm512_store_ps(&v_packed[square][0], _mm512_loadu_ps(v_src + 0));
    _mm512_store_ps(&v_packed[square][16], _mm512_loadu_ps(v_src + 16));
  }

  alignas(64) float q_tile[4][32];
  alignas(64) float prob_tile[4][64];

  for (size_t row = 0; row < 64; row += 4) {
    for (size_t i = 0; i < 4; ++i) {
      const float* q_src = q_board + (row + i) * d_model + head_offset;
      _mm512_store_ps(&q_tile[i][0], _mm512_loadu_ps(q_src + 0));
      _mm512_store_ps(&q_tile[i][16], _mm512_loadu_ps(q_src + 16));
    }

    __m512 c00, c01, c02, c03;
    __m512 c10, c11, c12, c13;
    __m512 c20, c21, c22, c23;
    __m512 c30, c31, c32, c33;
    if (smolgen_bias != nullptr) {
      const float* smolgen_bias_row = smolgen_bias + row * 64;
      c00 = _mm512_loadu_ps(smolgen_bias_row + 0 * 64 + 0);
      c01 = _mm512_loadu_ps(smolgen_bias_row + 0 * 64 + 16);
      c02 = _mm512_loadu_ps(smolgen_bias_row + 0 * 64 + 32);
      c03 = _mm512_loadu_ps(smolgen_bias_row + 0 * 64 + 48);
      c10 = _mm512_loadu_ps(smolgen_bias_row + 1 * 64 + 0);
      c11 = _mm512_loadu_ps(smolgen_bias_row + 1 * 64 + 16);
      c12 = _mm512_loadu_ps(smolgen_bias_row + 1 * 64 + 32);
      c13 = _mm512_loadu_ps(smolgen_bias_row + 1 * 64 + 48);
      c20 = _mm512_loadu_ps(smolgen_bias_row + 2 * 64 + 0);
      c21 = _mm512_loadu_ps(smolgen_bias_row + 2 * 64 + 16);
      c22 = _mm512_loadu_ps(smolgen_bias_row + 2 * 64 + 32);
      c23 = _mm512_loadu_ps(smolgen_bias_row + 2 * 64 + 48);
      c30 = _mm512_loadu_ps(smolgen_bias_row + 3 * 64 + 0);
      c31 = _mm512_loadu_ps(smolgen_bias_row + 3 * 64 + 16);
      c32 = _mm512_loadu_ps(smolgen_bias_row + 3 * 64 + 32);
      c33 = _mm512_loadu_ps(smolgen_bias_row + 3 * 64 + 48);
    } else {
      c00 = c01 = c02 = c03 = _mm512_setzero_ps();
      c10 = c11 = c12 = c13 = _mm512_setzero_ps();
      c20 = c21 = c22 = c23 = _mm512_setzero_ps();
      c30 = c31 = c32 = c33 = _mm512_setzero_ps();
    }

    for (size_t k = 0; k < 32; ++k) {
      const __m512 b0 = _mm512_load_ps(&k_transposed[k][0]);
      const __m512 b1 = _mm512_load_ps(&k_transposed[k][16]);
      const __m512 b2 = _mm512_load_ps(&k_transposed[k][32]);
      const __m512 b3 = _mm512_load_ps(&k_transposed[k][48]);

      const __m512 a0 = _mm512_set1_ps(q_tile[0][k]);
      c00 = _mm512_fmadd_ps(a0, b0, c00);
      c01 = _mm512_fmadd_ps(a0, b1, c01);
      c02 = _mm512_fmadd_ps(a0, b2, c02);
      c03 = _mm512_fmadd_ps(a0, b3, c03);

      const __m512 a1 = _mm512_set1_ps(q_tile[1][k]);
      c10 = _mm512_fmadd_ps(a1, b0, c10);
      c11 = _mm512_fmadd_ps(a1, b1, c11);
      c12 = _mm512_fmadd_ps(a1, b2, c12);
      c13 = _mm512_fmadd_ps(a1, b3, c13);

      const __m512 a2 = _mm512_set1_ps(q_tile[2][k]);
      c20 = _mm512_fmadd_ps(a2, b0, c20);
      c21 = _mm512_fmadd_ps(a2, b1, c21);
      c22 = _mm512_fmadd_ps(a2, b2, c22);
      c23 = _mm512_fmadd_ps(a2, b3, c23);

      const __m512 a3 = _mm512_set1_ps(q_tile[3][k]);
      c30 = _mm512_fmadd_ps(a3, b0, c30);
      c31 = _mm512_fmadd_ps(a3, b1, c31);
      c32 = _mm512_fmadd_ps(a3, b2, c32);
      c33 = _mm512_fmadd_ps(a3, b3, c33);
    }

    auto softmax_row = [](__m512 v0, __m512 v1, __m512 v2, __m512 v3,
                          float* dst) {
      const __m512 max_v =
          _mm512_max_ps(_mm512_max_ps(v0, v1), _mm512_max_ps(v2, v3));
      const __m512 max_s = _mm512_set1_ps(_mm512_reduce_max_ps(max_v));
      v0 = ExpPsAvx512(_mm512_sub_ps(v0, max_s));
      v1 = ExpPsAvx512(_mm512_sub_ps(v1, max_s));
      v2 = ExpPsAvx512(_mm512_sub_ps(v2, max_s));
      v3 = ExpPsAvx512(_mm512_sub_ps(v3, max_s));
      const float sum = _mm512_reduce_add_ps(
          _mm512_add_ps(_mm512_add_ps(v0, v1), _mm512_add_ps(v2, v3)));
      const __m512 inv_sum = _mm512_set1_ps(1.0f / sum);
      _mm512_store_ps(dst + 0, _mm512_mul_ps(v0, inv_sum));
      _mm512_store_ps(dst + 16, _mm512_mul_ps(v1, inv_sum));
      _mm512_store_ps(dst + 32, _mm512_mul_ps(v2, inv_sum));
      _mm512_store_ps(dst + 48, _mm512_mul_ps(v3, inv_sum));
    };
    softmax_row(c00, c01, c02, c03, &prob_tile[0][0]);
    softmax_row(c10, c11, c12, c13, &prob_tile[1][0]);
    softmax_row(c20, c21, c22, c23, &prob_tile[2][0]);
    softmax_row(c30, c31, c32, c33, &prob_tile[3][0]);

    __m512 o00_e = _mm512_setzero_ps(), o01_e = _mm512_setzero_ps();
    __m512 o10_e = _mm512_setzero_ps(), o11_e = _mm512_setzero_ps();
    __m512 o20_e = _mm512_setzero_ps(), o21_e = _mm512_setzero_ps();
    __m512 o30_e = _mm512_setzero_ps(), o31_e = _mm512_setzero_ps();
    __m512 o00_o = _mm512_setzero_ps(), o01_o = _mm512_setzero_ps();
    __m512 o10_o = _mm512_setzero_ps(), o11_o = _mm512_setzero_ps();
    __m512 o20_o = _mm512_setzero_ps(), o21_o = _mm512_setzero_ps();
    __m512 o30_o = _mm512_setzero_ps(), o31_o = _mm512_setzero_ps();

    for (size_t k = 0; k < 64; k += 2) {
      const __m512 v0_e = _mm512_load_ps(&v_packed[k + 0][0]);
      const __m512 v1_e = _mm512_load_ps(&v_packed[k + 0][16]);
      const __m512 p0_e = _mm512_set1_ps(prob_tile[0][k + 0]);
      const __m512 p1_e = _mm512_set1_ps(prob_tile[1][k + 0]);
      const __m512 p2_e = _mm512_set1_ps(prob_tile[2][k + 0]);
      const __m512 p3_e = _mm512_set1_ps(prob_tile[3][k + 0]);
      o00_e = _mm512_fmadd_ps(p0_e, v0_e, o00_e);
      o01_e = _mm512_fmadd_ps(p0_e, v1_e, o01_e);
      o10_e = _mm512_fmadd_ps(p1_e, v0_e, o10_e);
      o11_e = _mm512_fmadd_ps(p1_e, v1_e, o11_e);
      o20_e = _mm512_fmadd_ps(p2_e, v0_e, o20_e);
      o21_e = _mm512_fmadd_ps(p2_e, v1_e, o21_e);
      o30_e = _mm512_fmadd_ps(p3_e, v0_e, o30_e);
      o31_e = _mm512_fmadd_ps(p3_e, v1_e, o31_e);

      const __m512 v0_o = _mm512_load_ps(&v_packed[k + 1][0]);
      const __m512 v1_o = _mm512_load_ps(&v_packed[k + 1][16]);
      const __m512 p0_o = _mm512_set1_ps(prob_tile[0][k + 1]);
      const __m512 p1_o = _mm512_set1_ps(prob_tile[1][k + 1]);
      const __m512 p2_o = _mm512_set1_ps(prob_tile[2][k + 1]);
      const __m512 p3_o = _mm512_set1_ps(prob_tile[3][k + 1]);
      o00_o = _mm512_fmadd_ps(p0_o, v0_o, o00_o);
      o01_o = _mm512_fmadd_ps(p0_o, v1_o, o01_o);
      o10_o = _mm512_fmadd_ps(p1_o, v0_o, o10_o);
      o11_o = _mm512_fmadd_ps(p1_o, v1_o, o11_o);
      o20_o = _mm512_fmadd_ps(p2_o, v0_o, o20_o);
      o21_o = _mm512_fmadd_ps(p2_o, v1_o, o21_o);
      o30_o = _mm512_fmadd_ps(p3_o, v0_o, o30_o);
      o31_o = _mm512_fmadd_ps(p3_o, v1_o, o31_o);
    }

    float* dst0 = attn_board + (row + 0) * d_model + head_offset;
    float* dst1 = attn_board + (row + 1) * d_model + head_offset;
    float* dst2 = attn_board + (row + 2) * d_model + head_offset;
    float* dst3 = attn_board + (row + 3) * d_model + head_offset;
    _mm512_storeu_ps(dst0 + 0, _mm512_add_ps(o00_e, o00_o));
    _mm512_storeu_ps(dst0 + 16, _mm512_add_ps(o01_e, o01_o));
    _mm512_storeu_ps(dst1 + 0, _mm512_add_ps(o10_e, o10_o));
    _mm512_storeu_ps(dst1 + 16, _mm512_add_ps(o11_e, o11_o));
    _mm512_storeu_ps(dst2 + 0, _mm512_add_ps(o20_e, o20_o));
    _mm512_storeu_ps(dst2 + 16, _mm512_add_ps(o21_e, o21_o));
    _mm512_storeu_ps(dst3 + 0, _mm512_add_ps(o30_e, o30_o));
    _mm512_storeu_ps(dst3 + 16, _mm512_add_ps(o31_e, o31_o));
  }
}

void LayerNorm2DWithSkipAvx512(size_t rows, size_t channels, float* data,
                               float alpha, const float* skip,
                               const float* gammas, const float* betas,
                               float epsilon) {
  if (rows == 0 || channels == 0) return;
  const __m512 alpha_vec = _mm512_set1_ps(alpha);
  const float inv_channels = 1.0f / static_cast<float>(channels);

  if (channels == 256) {
    // 256 floats fit in 16 ZMM registers -> single memory pass.
    for (size_t row_idx = 0; row_idx < rows; ++row_idx) {
      float* row = data + row_idx * 256;
      __m512 regs[16];
      __m512 s0 = _mm512_setzero_ps();
      __m512 s1 = _mm512_setzero_ps();
      __m512 s2 = _mm512_setzero_ps();
      __m512 s3 = _mm512_setzero_ps();

      if (skip != nullptr) {
        const float* skip_row = skip + row_idx * 256;
        for (size_t k = 0; k < 16; k += 4) {
          regs[k + 0] =
              _mm512_fmadd_ps(_mm512_loadu_ps(row + (k + 0) * 16), alpha_vec,
                              _mm512_loadu_ps(skip_row + (k + 0) * 16));
          regs[k + 1] =
              _mm512_fmadd_ps(_mm512_loadu_ps(row + (k + 1) * 16), alpha_vec,
                              _mm512_loadu_ps(skip_row + (k + 1) * 16));
          regs[k + 2] =
              _mm512_fmadd_ps(_mm512_loadu_ps(row + (k + 2) * 16), alpha_vec,
                              _mm512_loadu_ps(skip_row + (k + 2) * 16));
          regs[k + 3] =
              _mm512_fmadd_ps(_mm512_loadu_ps(row + (k + 3) * 16), alpha_vec,
                              _mm512_loadu_ps(skip_row + (k + 3) * 16));
          s0 = _mm512_add_ps(s0, regs[k + 0]);
          s1 = _mm512_add_ps(s1, regs[k + 1]);
          s2 = _mm512_add_ps(s2, regs[k + 2]);
          s3 = _mm512_add_ps(s3, regs[k + 3]);
        }
      } else {
        for (size_t k = 0; k < 16; k += 4) {
          regs[k + 0] =
              _mm512_mul_ps(_mm512_loadu_ps(row + (k + 0) * 16), alpha_vec);
          regs[k + 1] =
              _mm512_mul_ps(_mm512_loadu_ps(row + (k + 1) * 16), alpha_vec);
          regs[k + 2] =
              _mm512_mul_ps(_mm512_loadu_ps(row + (k + 2) * 16), alpha_vec);
          regs[k + 3] =
              _mm512_mul_ps(_mm512_loadu_ps(row + (k + 3) * 16), alpha_vec);
          s0 = _mm512_add_ps(s0, regs[k + 0]);
          s1 = _mm512_add_ps(s1, regs[k + 1]);
          s2 = _mm512_add_ps(s2, regs[k + 2]);
          s3 = _mm512_add_ps(s3, regs[k + 3]);
        }
      }

      const float mean = _mm512_reduce_add_ps(_mm512_add_ps(
                             _mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3))) *
                         inv_channels;
      const __m512 mean_vec = _mm512_set1_ps(mean);

      __m512 var0 = _mm512_setzero_ps();
      __m512 var1 = _mm512_setzero_ps();
      __m512 var2 = _mm512_setzero_ps();
      __m512 var3 = _mm512_setzero_ps();
      for (size_t k = 0; k < 16; k += 4) {
        regs[k + 0] = _mm512_sub_ps(regs[k + 0], mean_vec);
        regs[k + 1] = _mm512_sub_ps(regs[k + 1], mean_vec);
        regs[k + 2] = _mm512_sub_ps(regs[k + 2], mean_vec);
        regs[k + 3] = _mm512_sub_ps(regs[k + 3], mean_vec);
        var0 = _mm512_fmadd_ps(regs[k + 0], regs[k + 0], var0);
        var1 = _mm512_fmadd_ps(regs[k + 1], regs[k + 1], var1);
        var2 = _mm512_fmadd_ps(regs[k + 2], regs[k + 2], var2);
        var3 = _mm512_fmadd_ps(regs[k + 3], regs[k + 3], var3);
      }

      const float variance =
          _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(var0, var1),
                                             _mm512_add_ps(var2, var3))) *
          inv_channels;
      const float inv_std = _mm_cvtss_f32(_mm_div_ss(
          _mm_set_ss(1.0f), _mm_sqrt_ss(_mm_set_ss(variance + epsilon))));
      const __m512 inv_std_vec = _mm512_set1_ps(inv_std);

      for (size_t k = 0; k < 16; ++k) {
        const size_t offset = k * 16;
        __m512 norm = _mm512_mul_ps(regs[k], inv_std_vec);
        __m512 out = _mm512_fmadd_ps(norm, _mm512_loadu_ps(gammas + offset),
                                     _mm512_loadu_ps(betas + offset));
        _mm512_storeu_ps(row + offset, out);
      }
    }
    return;
  }

  const size_t rem_channels = channels & 15;
  const __mmask16 rem_mask =
      rem_channels ? static_cast<__mmask16>((1u << rem_channels) - 1u) : 0u;

  for (size_t row_idx = 0; row_idx < rows; ++row_idx) {
    float* row = data + row_idx * channels;
    __m512 sum0 = _mm512_setzero_ps();
    __m512 sum1 = _mm512_setzero_ps();
    if (skip != nullptr) {
      const float* skip_row = skip + row_idx * channels;
      size_t channel = 0;
      for (; channel + 32 <= channels; channel += 32) {
        __m512 a = _mm512_fmadd_ps(_mm512_loadu_ps(row + channel), alpha_vec,
                                   _mm512_loadu_ps(skip_row + channel));
        __m512 b =
            _mm512_fmadd_ps(_mm512_loadu_ps(row + channel + 16), alpha_vec,
                            _mm512_loadu_ps(skip_row + channel + 16));
        _mm512_storeu_ps(row + channel, a);
        _mm512_storeu_ps(row + channel + 16, b);
        sum0 = _mm512_add_ps(sum0, a);
        sum1 = _mm512_add_ps(sum1, b);
      }
      for (; channel + 16 <= channels; channel += 16) {
        __m512 a = _mm512_fmadd_ps(_mm512_loadu_ps(row + channel), alpha_vec,
                                   _mm512_loadu_ps(skip_row + channel));
        _mm512_storeu_ps(row + channel, a);
        sum0 = _mm512_add_ps(sum0, a);
      }
      if (rem_channels) {
        __m512 a = _mm512_fmadd_ps(
            _mm512_maskz_loadu_ps(rem_mask, row + channel), alpha_vec,
            _mm512_maskz_loadu_ps(rem_mask, skip_row + channel));
        _mm512_mask_storeu_ps(row + channel, rem_mask, a);
        sum0 = _mm512_mask_add_ps(sum0, rem_mask, sum0, a);
      }
    } else {
      size_t channel = 0;
      for (; channel + 32 <= channels; channel += 32) {
        __m512 a = _mm512_mul_ps(_mm512_loadu_ps(row + channel), alpha_vec);
        __m512 b =
            _mm512_mul_ps(_mm512_loadu_ps(row + channel + 16), alpha_vec);
        _mm512_storeu_ps(row + channel, a);
        _mm512_storeu_ps(row + channel + 16, b);
        sum0 = _mm512_add_ps(sum0, a);
        sum1 = _mm512_add_ps(sum1, b);
      }
      for (; channel + 16 <= channels; channel += 16) {
        __m512 a = _mm512_mul_ps(_mm512_loadu_ps(row + channel), alpha_vec);
        _mm512_storeu_ps(row + channel, a);
        sum0 = _mm512_add_ps(sum0, a);
      }
      if (rem_channels) {
        __m512 a = _mm512_mul_ps(
            _mm512_maskz_loadu_ps(rem_mask, row + channel), alpha_vec);
        _mm512_mask_storeu_ps(row + channel, rem_mask, a);
        sum0 = _mm512_mask_add_ps(sum0, rem_mask, sum0, a);
      }
    }

    const float mean =
        _mm512_reduce_add_ps(_mm512_add_ps(sum0, sum1)) * inv_channels;
    const __m512 mean_vec = _mm512_set1_ps(mean);

    __m512 var0 = _mm512_setzero_ps();
    __m512 var1 = _mm512_setzero_ps();
    size_t channel = 0;
    for (; channel + 32 <= channels; channel += 32) {
      __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(row + channel), mean_vec);
      __m512 d1 = _mm512_sub_ps(_mm512_loadu_ps(row + channel + 16), mean_vec);
      var0 = _mm512_fmadd_ps(d0, d0, var0);
      var1 = _mm512_fmadd_ps(d1, d1, var1);
    }
    for (; channel + 16 <= channels; channel += 16) {
      __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(row + channel), mean_vec);
      var0 = _mm512_fmadd_ps(d0, d0, var0);
    }
    if (rem_channels) {
      __m512 d0 = _mm512_sub_ps(
          _mm512_maskz_loadu_ps(rem_mask, row + channel), mean_vec);
      var0 = _mm512_mask3_fmadd_ps(d0, d0, var0, rem_mask);
    }

    const float variance =
        _mm512_reduce_add_ps(_mm512_add_ps(var0, var1)) * inv_channels;
    const float inv_std = _mm_cvtss_f32(_mm_div_ss(
        _mm_set_ss(1.0f), _mm_sqrt_ss(_mm_set_ss(variance + epsilon))));
    const __m512 inv_std_vec = _mm512_set1_ps(inv_std);

    channel = 0;
    for (; channel + 16 <= channels; channel += 16) {
      __m512 d = _mm512_sub_ps(_mm512_loadu_ps(row + channel), mean_vec);
      __m512 out = _mm512_fmadd_ps(_mm512_mul_ps(d, inv_std_vec),
                                   _mm512_loadu_ps(gammas + channel),
                                   _mm512_loadu_ps(betas + channel));
      _mm512_storeu_ps(row + channel, out);
    }
    if (rem_channels) {
      __m512 d = _mm512_sub_ps(_mm512_maskz_loadu_ps(rem_mask, row + channel),
                               mean_vec);
      __m512 out =
          _mm512_fmadd_ps(_mm512_mul_ps(d, inv_std_vec),
                          _mm512_maskz_loadu_ps(rem_mask, gammas + channel),
                          _mm512_maskz_loadu_ps(rem_mask, betas + channel));
      _mm512_mask_storeu_ps(row + channel, rem_mask, out);
    }
  }
}

}  // namespace blas_backend
}  // namespace lczero
