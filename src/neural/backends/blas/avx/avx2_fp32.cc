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

// Compiled with AVX2/FMA flags; includes only POD headers (no STL) so no
// shared COMDAT functions can acquire VEX instructions.

#include <immintrin.h>

#include <cstring>

#include "neural/backends/blas/avx/avx_kernels.h"

namespace lczero {
namespace blas_backend {
namespace {

constexpr size_t kSquares = 64;

alignas(32) constexpr int32_t kMask8[9][8] = {
    {0, 0, 0, 0, 0, 0, 0, 0},         {-1, 0, 0, 0, 0, 0, 0, 0},
    {-1, -1, 0, 0, 0, 0, 0, 0},       {-1, -1, -1, 0, 0, 0, 0, 0},
    {-1, -1, -1, -1, 0, 0, 0, 0},     {-1, -1, -1, -1, -1, 0, 0, 0},
    {-1, -1, -1, -1, -1, -1, 0, 0},   {-1, -1, -1, -1, -1, -1, -1, 0},
    {-1, -1, -1, -1, -1, -1, -1, -1},
};

inline size_t MinSize(size_t a, size_t b) { return a < b ? a : b; }

inline __m256 LoadPartialPsAvx2(const float* ptr, size_t count) {
  const __m256i mask =
      _mm256_load_si256(reinterpret_cast<const __m256i*>(kMask8[count]));
  return _mm256_maskload_ps(ptr, mask);
}

inline void StorePartialPsAvx2(float* ptr, __m256 values, size_t count) {
  const __m256i mask =
      _mm256_load_si256(reinterpret_cast<const __m256i*>(kMask8[count]));
  _mm256_maskstore_ps(ptr, mask, values);
}

inline void LoadPartial16F32(const float* ptr, size_t remaining, __m256& v0,
                             __m256& v1) {
  const size_t n0 = MinSize(8, remaining);
  v0 = LoadPartialPsAvx2(ptr, n0);
  if (remaining > 8) {
    v1 = LoadPartialPsAvx2(ptr + 8, MinSize(8, remaining - 8));
  } else {
    v1 = _mm256_setzero_ps();
  }
}

inline void StorePartial16F32(float* dst, size_t remaining, __m256 v0,
                              __m256 v1) {
  if (remaining >= 8) {
    _mm256_storeu_ps(dst, v0);
    if (remaining > 8) StorePartialPsAvx2(dst + 8, v1, remaining - 8);
  } else {
    StorePartialPsAvx2(dst, v0, remaining);
  }
}

inline float HsumPsAvx2(__m256 v) {
  __m128 lo = _mm256_castps256_ps128(v);
  __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 sum = _mm_add_ps(lo, hi);
  sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
  sum = _mm_add_ss(sum, _mm_shuffle_ps(sum, sum, 1));
  return _mm_cvtss_f32(sum);
}

inline float HmaxPsAvx2(__m256 v) {
  __m128 lo = _mm256_castps256_ps128(v);
  __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 mx = _mm_max_ps(lo, hi);
  mx = _mm_max_ps(mx, _mm_movehl_ps(mx, mx));
  mx = _mm_max_ss(mx, _mm_shuffle_ps(mx, mx, 1));
  return _mm_cvtss_f32(mx);
}

inline __m256 RcpNrPsAvx2(__m256 d) {
  const __m256 two = _mm256_set1_ps(2.0f);
  const __m256 r0 = _mm256_rcp_ps(d);
  return _mm256_mul_ps(r0, _mm256_fnmadd_ps(d, r0, two));
}

// Fast overflow-safe AVX2 exp(x), accurate to ~1-2 ULP across [-87, 88].
inline __m256 ExpPsAvx2(__m256 x) {
  const __m256 min_x = _mm256_set1_ps(-87.3f);
  const __m256 max_x = _mm256_set1_ps(88.0f);
  x = _mm256_max_ps(min_x, _mm256_min_ps(max_x, x));

  const __m256 log2_e = _mm256_set1_ps(1.44269504088896341f);
  const __m256 ln2_hi = _mm256_set1_ps(0.693359375f);
  const __m256 ln2_lo = _mm256_set1_ps(-2.12194440e-4f);

  const __m256 k = _mm256_round_ps(
      _mm256_mul_ps(x, log2_e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m256 r = _mm256_fnmadd_ps(k, ln2_hi, x);
  r = _mm256_fnmadd_ps(k, ln2_lo, r);

  __m256 poly = _mm256_set1_ps(1.38888889e-3f);
  poly = _mm256_fmadd_ps(poly, r, _mm256_set1_ps(8.33333333e-3f));
  poly = _mm256_fmadd_ps(poly, r, _mm256_set1_ps(4.16666667e-2f));
  poly = _mm256_fmadd_ps(poly, r, _mm256_set1_ps(1.66666667e-1f));
  poly = _mm256_fmadd_ps(poly, r, _mm256_set1_ps(0.5f));
  poly = _mm256_fmadd_ps(poly, r, _mm256_set1_ps(1.0f));
  poly = _mm256_fmadd_ps(poly, r, _mm256_set1_ps(1.0f));

  const __m256i exp_bits = _mm256_slli_epi32(
      _mm256_add_epi32(_mm256_cvtps_epi32(k), _mm256_set1_epi32(127)), 23);
  return _mm256_mul_ps(poly, _mm256_castsi256_ps(exp_bits));
}

inline __m256 MishPsAvx2(__m256 x) {
  const __m256 cap = _mm256_set1_ps(20.0f);
  const __m256 two = _mm256_set1_ps(2.0f);
  const __m256 threshold = _mm256_set1_ps(-0.125f);
  const __m256 large_mask = _mm256_cmp_ps(x, cap, _CMP_GT_OQ);
  const __m256 clamped = _mm256_min_ps(cap, x);
  const __m256 exp_val = ExpPsAvx2(clamped);
  const __m256 num =
      _mm256_fmadd_ps(exp_val, exp_val, _mm256_add_ps(exp_val, exp_val));
  const __m256 denom =
      _mm256_mul_ps(clamped, RcpNrPsAvx2(_mm256_add_ps(num, two)));
  const __m256 neg_mask = _mm256_cmp_ps(clamped, threshold, _CMP_LE_OQ);
  const __m256 pos_branch = _mm256_fnmadd_ps(two, denom, clamped);
  const __m256 neg_branch = _mm256_mul_ps(num, denom);
  const __m256 result = _mm256_blendv_ps(pos_branch, neg_branch, neg_mask);
  return _mm256_blendv_ps(result, x, large_mask);
}

inline void Mish2xPsAvx2(__m256& v0, __m256& v1) {
  const __m256 min_x = _mm256_set1_ps(-87.3f);
  const __m256 cap = _mm256_set1_ps(20.0f);
  const __m256 log2_e = _mm256_set1_ps(1.44269504088896341f);
  const __m256 ln2_hi = _mm256_set1_ps(0.693359375f);
  const __m256 ln2_lo = _mm256_set1_ps(-2.12194440e-4f);
  const __m256 two = _mm256_set1_ps(2.0f);
  const __m256 threshold = _mm256_set1_ps(-0.125f);
  const __m256i bias127 = _mm256_set1_epi32(127);

  const __m256 large_mask0 = _mm256_cmp_ps(v0, cap, _CMP_GT_OQ);
  const __m256 large_mask1 = _mm256_cmp_ps(v1, cap, _CMP_GT_OQ);

  const __m256 c0 = _mm256_max_ps(min_x, _mm256_min_ps(cap, v0));
  const __m256 c1 = _mm256_max_ps(min_x, _mm256_min_ps(cap, v1));

  const __m256 k0 = _mm256_round_ps(
      _mm256_mul_ps(c0, log2_e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  const __m256 k1 = _mm256_round_ps(
      _mm256_mul_ps(c1, log2_e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);

  __m256 r0 = _mm256_fnmadd_ps(k0, ln2_hi, c0);
  __m256 r1 = _mm256_fnmadd_ps(k1, ln2_hi, c1);
  r0 = _mm256_fnmadd_ps(k0, ln2_lo, r0);
  r1 = _mm256_fnmadd_ps(k1, ln2_lo, r1);

  __m256 p0 = _mm256_set1_ps(1.38888889e-3f);
  __m256 p1 = p0;
  const __m256 poly_c5 = _mm256_set1_ps(8.33333333e-3f);
  p0 = _mm256_fmadd_ps(p0, r0, poly_c5);
  p1 = _mm256_fmadd_ps(p1, r1, poly_c5);
  const __m256 poly_c4 = _mm256_set1_ps(4.16666667e-2f);
  p0 = _mm256_fmadd_ps(p0, r0, poly_c4);
  p1 = _mm256_fmadd_ps(p1, r1, poly_c4);
  const __m256 poly_c3 = _mm256_set1_ps(1.66666667e-1f);
  p0 = _mm256_fmadd_ps(p0, r0, poly_c3);
  p1 = _mm256_fmadd_ps(p1, r1, poly_c3);
  const __m256 poly_c2 = _mm256_set1_ps(0.5f);
  p0 = _mm256_fmadd_ps(p0, r0, poly_c2);
  p1 = _mm256_fmadd_ps(p1, r1, poly_c2);
  const __m256 poly_c1 = _mm256_set1_ps(1.0f);
  p0 = _mm256_fmadd_ps(p0, r0, poly_c1);
  p1 = _mm256_fmadd_ps(p1, r1, poly_c1);
  p0 = _mm256_fmadd_ps(p0, r0, poly_c1);
  p1 = _mm256_fmadd_ps(p1, r1, poly_c1);

  const __m256i exp_bits0 =
      _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(k0), bias127), 23);
  const __m256i exp_bits1 =
      _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(k1), bias127), 23);
  const __m256 e0 = _mm256_mul_ps(p0, _mm256_castsi256_ps(exp_bits0));
  const __m256 e1 = _mm256_mul_ps(p1, _mm256_castsi256_ps(exp_bits1));

  const __m256 num0 = _mm256_fmadd_ps(e0, e0, _mm256_add_ps(e0, e0));
  const __m256 num1 = _mm256_fmadd_ps(e1, e1, _mm256_add_ps(e1, e1));

  const __m256 denom0 = _mm256_add_ps(num0, two);
  const __m256 denom1 = _mm256_add_ps(num1, two);
  const __m256 rcp0 = _mm256_rcp_ps(denom0);
  const __m256 rcp1 = _mm256_rcp_ps(denom1);
  const __m256 d0 = _mm256_mul_ps(
      c0, _mm256_mul_ps(rcp0, _mm256_fnmadd_ps(denom0, rcp0, two)));
  const __m256 d1 = _mm256_mul_ps(
      c1, _mm256_mul_ps(rcp1, _mm256_fnmadd_ps(denom1, rcp1, two)));

  const __m256 neg_mask0 = _mm256_cmp_ps(c0, threshold, _CMP_LE_OQ);
  const __m256 neg_mask1 = _mm256_cmp_ps(c1, threshold, _CMP_LE_OQ);
  const __m256 res0 = _mm256_blendv_ps(_mm256_fnmadd_ps(two, d0, c0),
                                       _mm256_mul_ps(num0, d0), neg_mask0);
  const __m256 res1 = _mm256_blendv_ps(_mm256_fnmadd_ps(two, d1, c1),
                                       _mm256_mul_ps(num1, d1), neg_mask1);

  v0 = _mm256_blendv_ps(res0, v0, large_mask0);
  v1 = _mm256_blendv_ps(res1, v1, large_mask1);
}

inline __m256 SwishPsAvx2(__m256 x) {
  const __m256 one = _mm256_set1_ps(1.0f);
  const __m256 neg_x = _mm256_sub_ps(_mm256_setzero_ps(), x);
  return _mm256_mul_ps(x, RcpNrPsAvx2(_mm256_add_ps(one, ExpPsAvx2(neg_x))));
}

inline __m256 SeluPsAvx2(__m256 x) {
  const __m256 scale = _mm256_set1_ps(1.05070098f);
  const __m256 alpha_scale = _mm256_set1_ps(1.67326324f * 1.05070098f);
  const __m256 one = _mm256_set1_ps(1.0f);
  const __m256 pos_mask = _mm256_cmp_ps(x, _mm256_setzero_ps(), _CMP_GT_OQ);
  const __m256 pos = _mm256_mul_ps(scale, x);
  const __m256 neg =
      _mm256_mul_ps(alpha_scale, _mm256_sub_ps(ExpPsAvx2(x), one));
  return _mm256_blendv_ps(neg, pos, pos_mask);
}

inline __m256 ApplyActivationVecAvx2(__m256 values,
                                     ActivationFunction activation) {
  switch (activation) {
    case ACTIVATION_NONE:
      return values;
    case ACTIVATION_RELU:
      return _mm256_max_ps(values, _mm256_setzero_ps());
    case ACTIVATION_RELU_2: {
      __m256 relu = _mm256_max_ps(values, _mm256_setzero_ps());
      return _mm256_mul_ps(relu, relu);
    }
    case ACTIVATION_MISH:
      return MishPsAvx2(values);
    case ACTIVATION_SELU:
      return SeluPsAvx2(values);
    case ACTIVATION_SWISH:
      return SwishPsAvx2(values);
    default: {
      alignas(32) float tmp[8];
      _mm256_store_ps(tmp, values);
      for (int i = 0; i < 8; ++i) tmp[i] = Activate(tmp[i], activation);
      return _mm256_load_ps(tmp);
    }
  }
}

template <ActivationFunction Act>
inline __m256 ApplyActivationStaticAvx2(__m256 values,
                                        ActivationFunction runtime_activation) {
  if constexpr (Act == ACTIVATION_NONE) {
    (void)runtime_activation;
    return values;
  } else if constexpr (Act == ACTIVATION_RELU) {
    (void)runtime_activation;
    return _mm256_max_ps(values, _mm256_setzero_ps());
  } else if constexpr (Act == ACTIVATION_RELU_2) {
    (void)runtime_activation;
    __m256 relu = _mm256_max_ps(values, _mm256_setzero_ps());
    return _mm256_mul_ps(relu, relu);
  } else if constexpr (Act == ACTIVATION_MISH) {
    (void)runtime_activation;
    return MishPsAvx2(values);
  } else if constexpr (Act == ACTIVATION_SELU) {
    (void)runtime_activation;
    return SeluPsAvx2(values);
  } else if constexpr (Act == ACTIVATION_SWISH) {
    (void)runtime_activation;
    return SwishPsAvx2(values);
  } else {
    return ApplyActivationVecAvx2(values, runtime_activation);
  }
}

template <ActivationFunction Act>
inline void ApplyActivationPairAvx2(__m256& v0, __m256& v1,
                                    ActivationFunction runtime_activation) {
  if constexpr (Act == ACTIVATION_MISH) {
    (void)runtime_activation;
    Mish2xPsAvx2(v0, v1);
  } else {
    v0 = ApplyActivationStaticAvx2<Act>(v0, runtime_activation);
    v1 = ApplyActivationStaticAvx2<Act>(v1, runtime_activation);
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

inline float DotProductAvx2(const float* a, const float* b, size_t count) {
  __m256 acc0 = _mm256_setzero_ps();
  __m256 acc1 = _mm256_setzero_ps();
  size_t k = 0;
  for (; k + 16 <= count; k += 16) {
    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k), _mm256_loadu_ps(b + k),
                           acc0);
    acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k + 8),
                           _mm256_loadu_ps(b + k + 8), acc1);
  }
  for (; k + 8 <= count; k += 8) {
    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k), _mm256_loadu_ps(b + k),
                           acc0);
  }
  float sum = HsumPsAvx2(_mm256_add_ps(acc0, acc1));
  for (; k < count; ++k) sum += a[k] * b[k];
  return sum;
}

constexpr size_t kGemmKcAvx2 = 256;  // 256 * 16 * 4 = 16 KB (L1d resident)
constexpr size_t kGemmMcAvx2 =
    512;  // Outer row-block size (no A-packing; keeps C rows warm in L2).

inline void PackBPanel16Avx2(const float* weights_transposed, size_t outputs,
                             size_t k_begin, size_t k_len, size_t col,
                             size_t col_rem, float b_panel[kGemmKcAvx2][16]) {
  if (col_rem == 16) {
    for (size_t k = 0; k < k_len; ++k) {
      const float* src = weights_transposed + (k_begin + k) * outputs + col;
      _mm256_store_ps(&b_panel[k][0], _mm256_loadu_ps(src));
      _mm256_store_ps(&b_panel[k][8], _mm256_loadu_ps(src + 8));
    }
  } else {
    for (size_t k = 0; k < k_len; ++k) {
      __m256 v0, v1;
      LoadPartial16F32(weights_transposed + (k_begin + k) * outputs + col,
                       col_rem, v0, v1);
      _mm256_store_ps(&b_panel[k][0], v0);
      _mm256_store_ps(&b_panel[k][8], v1);
    }
  }
}

template <ActivationFunction Act>
inline void GemmFp32Rows4PackedAvx2(
    size_t row, size_t col, size_t col_rem, size_t outputs, size_t inputs,
    size_t k_begin, size_t k_len, bool first_k, bool last_k, const float* input,
    const float b_panel[kGemmKcAvx2][16], const float* biases,
    ActivationFunction runtime_activation, float* output) {
  const bool full_tile = (col_rem == 16);
  const float* a0 = input + (row + 0) * inputs + k_begin;
  const float* a1 = input + (row + 1) * inputs + k_begin;
  const float* a2 = input + (row + 2) * inputs + k_begin;
  const float* a3 = input + (row + 3) * inputs + k_begin;

  __m256 c00, c01, c10, c11, c20, c21, c30, c31;
  if (first_k) {
    c00 = c01 = c10 = c11 = _mm256_setzero_ps();
    c20 = c21 = c30 = c31 = _mm256_setzero_ps();
  } else if (full_tile) {
    c00 = _mm256_loadu_ps(output + (row + 0) * outputs + col);
    c01 = _mm256_loadu_ps(output + (row + 0) * outputs + col + 8);
    c10 = _mm256_loadu_ps(output + (row + 1) * outputs + col);
    c11 = _mm256_loadu_ps(output + (row + 1) * outputs + col + 8);
    c20 = _mm256_loadu_ps(output + (row + 2) * outputs + col);
    c21 = _mm256_loadu_ps(output + (row + 2) * outputs + col + 8);
    c30 = _mm256_loadu_ps(output + (row + 3) * outputs + col);
    c31 = _mm256_loadu_ps(output + (row + 3) * outputs + col + 8);
  } else {
    LoadPartial16F32(output + (row + 0) * outputs + col, col_rem, c00, c01);
    LoadPartial16F32(output + (row + 1) * outputs + col, col_rem, c10, c11);
    LoadPartial16F32(output + (row + 2) * outputs + col, col_rem, c20, c21);
    LoadPartial16F32(output + (row + 3) * outputs + col, col_rem, c30, c31);
  }

  size_t k = 0;
  if (col_rem > 8) {
    for (; k + 2 <= k_len; k += 2) {
      const __m256 b00 = _mm256_load_ps(&b_panel[k + 0][0]);
      const __m256 b01 = _mm256_load_ps(&b_panel[k + 0][8]);
      __m256 av;
      av = _mm256_set1_ps(a0[k + 0]);
      c00 = _mm256_fmadd_ps(av, b00, c00);
      c01 = _mm256_fmadd_ps(av, b01, c01);
      av = _mm256_set1_ps(a1[k + 0]);
      c10 = _mm256_fmadd_ps(av, b00, c10);
      c11 = _mm256_fmadd_ps(av, b01, c11);
      av = _mm256_set1_ps(a2[k + 0]);
      c20 = _mm256_fmadd_ps(av, b00, c20);
      c21 = _mm256_fmadd_ps(av, b01, c21);
      av = _mm256_set1_ps(a3[k + 0]);
      c30 = _mm256_fmadd_ps(av, b00, c30);
      c31 = _mm256_fmadd_ps(av, b01, c31);

      const __m256 b10 = _mm256_load_ps(&b_panel[k + 1][0]);
      const __m256 b11 = _mm256_load_ps(&b_panel[k + 1][8]);
      av = _mm256_set1_ps(a0[k + 1]);
      c00 = _mm256_fmadd_ps(av, b10, c00);
      c01 = _mm256_fmadd_ps(av, b11, c01);
      av = _mm256_set1_ps(a1[k + 1]);
      c10 = _mm256_fmadd_ps(av, b10, c10);
      c11 = _mm256_fmadd_ps(av, b11, c11);
      av = _mm256_set1_ps(a2[k + 1]);
      c20 = _mm256_fmadd_ps(av, b10, c20);
      c21 = _mm256_fmadd_ps(av, b11, c21);
      av = _mm256_set1_ps(a3[k + 1]);
      c30 = _mm256_fmadd_ps(av, b10, c30);
      c31 = _mm256_fmadd_ps(av, b11, c31);
    }
    if (k < k_len) {
      const __m256 b0 = _mm256_load_ps(&b_panel[k][0]);
      const __m256 b1 = _mm256_load_ps(&b_panel[k][8]);
      __m256 av;
      av = _mm256_set1_ps(a0[k]);
      c00 = _mm256_fmadd_ps(av, b0, c00);
      c01 = _mm256_fmadd_ps(av, b1, c01);
      av = _mm256_set1_ps(a1[k]);
      c10 = _mm256_fmadd_ps(av, b0, c10);
      c11 = _mm256_fmadd_ps(av, b1, c11);
      av = _mm256_set1_ps(a2[k]);
      c20 = _mm256_fmadd_ps(av, b0, c20);
      c21 = _mm256_fmadd_ps(av, b1, c21);
      av = _mm256_set1_ps(a3[k]);
      c30 = _mm256_fmadd_ps(av, b0, c30);
      c31 = _mm256_fmadd_ps(av, b1, c31);
    }
  } else {
    for (; k < k_len; ++k) {
      const __m256 b0 = _mm256_load_ps(&b_panel[k][0]);
      c00 = _mm256_fmadd_ps(_mm256_set1_ps(a0[k]), b0, c00);
      c10 = _mm256_fmadd_ps(_mm256_set1_ps(a1[k]), b0, c10);
      c20 = _mm256_fmadd_ps(_mm256_set1_ps(a2[k]), b0, c20);
      c30 = _mm256_fmadd_ps(_mm256_set1_ps(a3[k]), b0, c30);
    }
  }

  if (!last_k) {
    if (full_tile) {
      _mm256_storeu_ps(output + (row + 0) * outputs + col, c00);
      _mm256_storeu_ps(output + (row + 0) * outputs + col + 8, c01);
      _mm256_storeu_ps(output + (row + 1) * outputs + col, c10);
      _mm256_storeu_ps(output + (row + 1) * outputs + col + 8, c11);
      _mm256_storeu_ps(output + (row + 2) * outputs + col, c20);
      _mm256_storeu_ps(output + (row + 2) * outputs + col + 8, c21);
      _mm256_storeu_ps(output + (row + 3) * outputs + col, c30);
      _mm256_storeu_ps(output + (row + 3) * outputs + col + 8, c31);
    } else {
      StorePartial16F32(output + (row + 0) * outputs + col, col_rem, c00, c01);
      StorePartial16F32(output + (row + 1) * outputs + col, col_rem, c10, c11);
      StorePartial16F32(output + (row + 2) * outputs + col, col_rem, c20, c21);
      StorePartial16F32(output + (row + 3) * outputs + col, col_rem, c30, c31);
    }
    return;
  }

  __m256 bias0, bias1;
  if (biases) {
    if (full_tile) {
      bias0 = _mm256_loadu_ps(biases + col);
      bias1 = _mm256_loadu_ps(biases + col + 8);
    } else {
      LoadPartial16F32(biases + col, col_rem, bias0, bias1);
    }
  } else {
    bias0 = _mm256_setzero_ps();
    bias1 = _mm256_setzero_ps();
  }

  for (size_t r = 0; r < 4; ++r) {
    __m256 v0 = _mm256_add_ps(
        r == 0 ? c00 : (r == 1 ? c10 : (r == 2 ? c20 : c30)), bias0);
    __m256 v1 = _mm256_add_ps(
        r == 0 ? c01 : (r == 1 ? c11 : (r == 2 ? c21 : c31)), bias1);
    ApplyActivationPairAvx2<Act>(v0, v1, runtime_activation);
    float* dst = output + (row + r) * outputs + col;
    if (full_tile) {
      _mm256_storeu_ps(dst, v0);
      _mm256_storeu_ps(dst + 8, v1);
    } else {
      StorePartial16F32(dst, col_rem, v0, v1);
    }
  }
}

template <ActivationFunction Act>
inline void GemmFp32Rows1PackedAvx2(
    size_t row, size_t col, size_t col_rem, size_t outputs, size_t inputs,
    size_t k_begin, size_t k_len, bool first_k, bool last_k, const float* input,
    const float b_panel[kGemmKcAvx2][16], const float* biases,
    ActivationFunction runtime_activation, float* output) {
  const bool full_tile = (col_rem == 16);
  const float* a0 = input + row * inputs + k_begin;
  __m256 c0, c1;
  if (first_k) {
    c0 = _mm256_setzero_ps();
    c1 = _mm256_setzero_ps();
  } else if (full_tile) {
    c0 = _mm256_loadu_ps(output + row * outputs + col);
    c1 = _mm256_loadu_ps(output + row * outputs + col + 8);
  } else {
    LoadPartial16F32(output + row * outputs + col, col_rem, c0, c1);
  }

  if (col_rem > 8) {
    size_t k = 0;
    for (; k + 2 <= k_len; k += 2) {
      const __m256 av0 = _mm256_set1_ps(a0[k + 0]);
      c0 = _mm256_fmadd_ps(av0, _mm256_load_ps(&b_panel[k + 0][0]), c0);
      c1 = _mm256_fmadd_ps(av0, _mm256_load_ps(&b_panel[k + 0][8]), c1);
      const __m256 av1 = _mm256_set1_ps(a0[k + 1]);
      c0 = _mm256_fmadd_ps(av1, _mm256_load_ps(&b_panel[k + 1][0]), c0);
      c1 = _mm256_fmadd_ps(av1, _mm256_load_ps(&b_panel[k + 1][8]), c1);
    }
    if (k < k_len) {
      const __m256 av0 = _mm256_set1_ps(a0[k]);
      c0 = _mm256_fmadd_ps(av0, _mm256_load_ps(&b_panel[k][0]), c0);
      c1 = _mm256_fmadd_ps(av0, _mm256_load_ps(&b_panel[k][8]), c1);
    }
  } else {
    for (size_t k = 0; k < k_len; ++k) {
      c0 = _mm256_fmadd_ps(_mm256_set1_ps(a0[k]),
                           _mm256_load_ps(&b_panel[k][0]), c0);
    }
  }

  float* dst = output + row * outputs + col;
  if (!last_k) {
    if (full_tile) {
      _mm256_storeu_ps(dst, c0);
      _mm256_storeu_ps(dst + 8, c1);
    } else {
      StorePartial16F32(dst, col_rem, c0, c1);
    }
    return;
  }

  __m256 bias0, bias1;
  if (biases) {
    if (full_tile) {
      bias0 = _mm256_loadu_ps(biases + col);
      bias1 = _mm256_loadu_ps(biases + col + 8);
    } else {
      LoadPartial16F32(biases + col, col_rem, bias0, bias1);
    }
  } else {
    bias0 = _mm256_setzero_ps();
    bias1 = _mm256_setzero_ps();
  }
  c0 = _mm256_add_ps(c0, bias0);
  c1 = _mm256_add_ps(c1, bias1);
  ApplyActivationPairAvx2<Act>(c0, c1, runtime_activation);
  if (full_tile) {
    _mm256_storeu_ps(dst, c0);
    _mm256_storeu_ps(dst + 8, c1);
  } else {
    StorePartial16F32(dst, col_rem, c0, c1);
  }
}

template <ActivationFunction Act>
inline void GemmFp32Rows4Avx2(size_t row, size_t col, size_t col_rem,
                              size_t outputs, size_t inputs, const float* input,
                              const float* weights_transposed,
                              const float* biases,
                              ActivationFunction runtime_activation,
                              float* output) {
  const bool full_tile = (col_rem == 16);
  const float* a0 = input + (row + 0) * inputs;
  const float* a1 = input + (row + 1) * inputs;
  const float* a2 = input + (row + 2) * inputs;
  const float* a3 = input + (row + 3) * inputs;

  __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
  __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
  __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
  __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();

  size_t k = 0;
  if (full_tile) {
    for (; k + 2 <= inputs; k += 2) {
      const float* w0 = weights_transposed + k * outputs + col;
      const __m256 b00 = _mm256_loadu_ps(w0);
      const __m256 b01 = _mm256_loadu_ps(w0 + 8);
      __m256 av;
      av = _mm256_set1_ps(a0[k]);
      c00 = _mm256_fmadd_ps(av, b00, c00);
      c01 = _mm256_fmadd_ps(av, b01, c01);
      av = _mm256_set1_ps(a1[k]);
      c10 = _mm256_fmadd_ps(av, b00, c10);
      c11 = _mm256_fmadd_ps(av, b01, c11);
      av = _mm256_set1_ps(a2[k]);
      c20 = _mm256_fmadd_ps(av, b00, c20);
      c21 = _mm256_fmadd_ps(av, b01, c21);
      av = _mm256_set1_ps(a3[k]);
      c30 = _mm256_fmadd_ps(av, b00, c30);
      c31 = _mm256_fmadd_ps(av, b01, c31);

      const float* w1 = w0 + outputs;
      const __m256 b10 = _mm256_loadu_ps(w1);
      const __m256 b11 = _mm256_loadu_ps(w1 + 8);
      av = _mm256_set1_ps(a0[k + 1]);
      c00 = _mm256_fmadd_ps(av, b10, c00);
      c01 = _mm256_fmadd_ps(av, b11, c01);
      av = _mm256_set1_ps(a1[k + 1]);
      c10 = _mm256_fmadd_ps(av, b10, c10);
      c11 = _mm256_fmadd_ps(av, b11, c11);
      av = _mm256_set1_ps(a2[k + 1]);
      c20 = _mm256_fmadd_ps(av, b10, c20);
      c21 = _mm256_fmadd_ps(av, b11, c21);
      av = _mm256_set1_ps(a3[k + 1]);
      c30 = _mm256_fmadd_ps(av, b10, c30);
      c31 = _mm256_fmadd_ps(av, b11, c31);
    }
    if (k < inputs) {
      const float* w = weights_transposed + k * outputs + col;
      const __m256 b0 = _mm256_loadu_ps(w);
      const __m256 b1 = _mm256_loadu_ps(w + 8);
      __m256 av;
      av = _mm256_set1_ps(a0[k]);
      c00 = _mm256_fmadd_ps(av, b0, c00);
      c01 = _mm256_fmadd_ps(av, b1, c01);
      av = _mm256_set1_ps(a1[k]);
      c10 = _mm256_fmadd_ps(av, b0, c10);
      c11 = _mm256_fmadd_ps(av, b1, c11);
      av = _mm256_set1_ps(a2[k]);
      c20 = _mm256_fmadd_ps(av, b0, c20);
      c21 = _mm256_fmadd_ps(av, b1, c21);
      av = _mm256_set1_ps(a3[k]);
      c30 = _mm256_fmadd_ps(av, b0, c30);
      c31 = _mm256_fmadd_ps(av, b1, c31);
    }
  } else {
    for (; k < inputs; ++k) {
      __m256 b0, b1;
      LoadPartial16F32(weights_transposed + k * outputs + col, col_rem, b0, b1);
      __m256 av;
      av = _mm256_set1_ps(a0[k]);
      c00 = _mm256_fmadd_ps(av, b0, c00);
      c01 = _mm256_fmadd_ps(av, b1, c01);
      av = _mm256_set1_ps(a1[k]);
      c10 = _mm256_fmadd_ps(av, b0, c10);
      c11 = _mm256_fmadd_ps(av, b1, c11);
      av = _mm256_set1_ps(a2[k]);
      c20 = _mm256_fmadd_ps(av, b0, c20);
      c21 = _mm256_fmadd_ps(av, b1, c21);
      av = _mm256_set1_ps(a3[k]);
      c30 = _mm256_fmadd_ps(av, b0, c30);
      c31 = _mm256_fmadd_ps(av, b1, c31);
    }
  }

  __m256 bias0, bias1;
  if (biases) {
    if (full_tile) {
      bias0 = _mm256_loadu_ps(biases + col);
      bias1 = _mm256_loadu_ps(biases + col + 8);
    } else {
      LoadPartial16F32(biases + col, col_rem, bias0, bias1);
    }
  } else {
    bias0 = _mm256_setzero_ps();
    bias1 = _mm256_setzero_ps();
  }

  for (size_t r = 0; r < 4; ++r) {
    __m256 v0 = _mm256_add_ps(
        r == 0 ? c00 : (r == 1 ? c10 : (r == 2 ? c20 : c30)), bias0);
    __m256 v1 = _mm256_add_ps(
        r == 0 ? c01 : (r == 1 ? c11 : (r == 2 ? c21 : c31)), bias1);
    ApplyActivationPairAvx2<Act>(v0, v1, runtime_activation);
    float* dst = output + (row + r) * outputs + col;
    if (full_tile) {
      _mm256_storeu_ps(dst, v0);
      _mm256_storeu_ps(dst + 8, v1);
    } else {
      StorePartial16F32(dst, col_rem, v0, v1);
    }
  }
}

template <ActivationFunction Act>
inline void GemmFp32Rows1Avx2(size_t row, size_t col, size_t col_rem,
                              size_t outputs, size_t inputs, const float* input,
                              const float* weights_transposed,
                              const float* biases,
                              ActivationFunction runtime_activation,
                              float* output) {
  const bool full_tile = (col_rem == 16);
  const float* a0 = input + row * inputs;
  __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps();
  size_t k = 0;
  if (full_tile) {
    for (; k + 2 <= inputs; k += 2) {
      const float* w0 = weights_transposed + k * outputs + col;
      const float* w1 = w0 + outputs;
      const __m256 av0 = _mm256_set1_ps(a0[k]);
      c0 = _mm256_fmadd_ps(av0, _mm256_loadu_ps(w0), c0);
      c1 = _mm256_fmadd_ps(av0, _mm256_loadu_ps(w0 + 8), c1);
      const __m256 av1 = _mm256_set1_ps(a0[k + 1]);
      c0 = _mm256_fmadd_ps(av1, _mm256_loadu_ps(w1), c0);
      c1 = _mm256_fmadd_ps(av1, _mm256_loadu_ps(w1 + 8), c1);
    }
    if (k < inputs) {
      const float* w0 = weights_transposed + k * outputs + col;
      const __m256 av0 = _mm256_set1_ps(a0[k]);
      c0 = _mm256_fmadd_ps(av0, _mm256_loadu_ps(w0), c0);
      c1 = _mm256_fmadd_ps(av0, _mm256_loadu_ps(w0 + 8), c1);
    }
  } else {
    for (; k < inputs; ++k) {
      __m256 b0, b1;
      LoadPartial16F32(weights_transposed + k * outputs + col, col_rem, b0, b1);
      const __m256 av0 = _mm256_set1_ps(a0[k]);
      c0 = _mm256_fmadd_ps(av0, b0, c0);
      c1 = _mm256_fmadd_ps(av0, b1, c1);
    }
  }
  __m256 bias0, bias1;
  if (biases) {
    if (full_tile) {
      bias0 = _mm256_loadu_ps(biases + col);
      bias1 = _mm256_loadu_ps(biases + col + 8);
    } else {
      LoadPartial16F32(biases + col, col_rem, bias0, bias1);
    }
  } else {
    bias0 = _mm256_setzero_ps();
    bias1 = _mm256_setzero_ps();
  }
  c0 = _mm256_add_ps(c0, bias0);
  c1 = _mm256_add_ps(c1, bias1);
  ApplyActivationPairAvx2<Act>(c0, c1, runtime_activation);
  float* dst = output + row * outputs + col;
  if (full_tile) {
    _mm256_storeu_ps(dst, c0);
    _mm256_storeu_ps(dst + 8, c1);
  } else {
    StorePartial16F32(dst, col_rem, c0, c1);
  }
}

template <ActivationFunction Act>
void GemmFp32Avx2Impl(size_t row_begin, size_t row_end, size_t col_begin,
                      size_t col_end, size_t outputs, size_t inputs,
                      const float* input, const float* weights_transposed,
                      const float* biases,
                      ActivationFunction runtime_activation, float* output) {
  if (inputs == 0 || row_end - row_begin <= 4) {
    for (size_t col = col_begin; col < col_end; col += 16) {
      const size_t col_rem = MinSize(16, col_end - col);
      size_t row = row_begin;
      for (; row + 4 <= row_end; row += 4) {
        GemmFp32Rows4Avx2<Act>(row, col, col_rem, outputs, inputs, input,
                               weights_transposed, biases, runtime_activation,
                               output);
      }
      for (; row < row_end; ++row) {
        GemmFp32Rows1Avx2<Act>(row, col, col_rem, outputs, inputs, input,
                               weights_transposed, biases, runtime_activation,
                               output);
      }
    }
    return;
  }

  alignas(32) float b_panel[kGemmKcAvx2][16];
  for (size_t row_block = row_begin; row_block < row_end;
       row_block += kGemmMcAvx2) {
    const size_t mb_end = MinSize(row_block + kGemmMcAvx2, row_end);
    for (size_t k_begin = 0; k_begin < inputs; k_begin += kGemmKcAvx2) {
      const size_t k_len = MinSize(kGemmKcAvx2, inputs - k_begin);
      const bool first_k = (k_begin == 0);
      const bool last_k = (k_begin + k_len == inputs);
      for (size_t col = col_begin; col < col_end; col += 16) {
        const size_t col_rem = MinSize(16, col_end - col);
        PackBPanel16Avx2(weights_transposed, outputs, k_begin, k_len, col,
                         col_rem, b_panel);
        size_t row = row_block;
        for (; row + 4 <= mb_end; row += 4) {
          GemmFp32Rows4PackedAvx2<Act>(row, col, col_rem, outputs, inputs,
                                       k_begin, k_len, first_k, last_k, input,
                                       b_panel, biases, runtime_activation,
                                       output);
        }
        for (; row < mb_end; ++row) {
          GemmFp32Rows1PackedAvx2<Act>(row, col, col_rem, outputs, inputs,
                                       k_begin, k_len, first_k, last_k, input,
                                       b_panel, biases, runtime_activation,
                                       output);
        }
      }
    }
  }
}

}  // namespace

void GemmFp32Avx2(size_t row_begin, size_t row_end, size_t col_begin,
                  size_t col_end, size_t outputs, size_t inputs,
                  const float* input, const float* weights_transposed,
                  const float* biases, ActivationFunction activation,
                  float* output) {
  if (row_begin >= row_end || col_begin >= col_end) return;
  switch (activation) {
    case ACTIVATION_NONE:
      GemmFp32Avx2Impl<ACTIVATION_NONE>(
          row_begin, row_end, col_begin, col_end, outputs, inputs, input,
          weights_transposed, biases, activation, output);
      break;
    case ACTIVATION_RELU:
      GemmFp32Avx2Impl<ACTIVATION_RELU>(
          row_begin, row_end, col_begin, col_end, outputs, inputs, input,
          weights_transposed, biases, activation, output);
      break;
    case ACTIVATION_RELU_2:
      GemmFp32Avx2Impl<ACTIVATION_RELU_2>(
          row_begin, row_end, col_begin, col_end, outputs, inputs, input,
          weights_transposed, biases, activation, output);
      break;
    case ACTIVATION_MISH:
      GemmFp32Avx2Impl<ACTIVATION_MISH>(
          row_begin, row_end, col_begin, col_end, outputs, inputs, input,
          weights_transposed, biases, activation, output);
      break;
    case ACTIVATION_SELU:
      GemmFp32Avx2Impl<ACTIVATION_SELU>(
          row_begin, row_end, col_begin, col_end, outputs, inputs, input,
          weights_transposed, biases, activation, output);
      break;
    case ACTIVATION_SWISH:
      GemmFp32Avx2Impl<ACTIVATION_SWISH>(
          row_begin, row_end, col_begin, col_end, outputs, inputs, input,
          weights_transposed, biases, activation, output);
      break;
    default:
      GemmFp32Avx2Impl<ACTIVATION_DEFAULT>(
          row_begin, row_end, col_begin, col_end, outputs, inputs, input,
          weights_transposed, biases, activation, output);
      break;
  }
}

void NchwToNhwcAvx2(size_t batch_size, size_t channels, const float* input,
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

void NhwcToNchwAvx2(size_t batch_size, size_t channels, const float* input,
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

void PrepAttentionInputPeMapAvx2(size_t batch_size, size_t input_channels,
                                 size_t pe_channels, const float* input_nchw,
                                 const float* pos_encoding,
                                 float* output_nhwc) {
  const size_t embedding_input_size = input_channels + pe_channels;
  const size_t rem_pe = pe_channels & 7;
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
      for (; j + 8 <= pe_channels; j += 8) {
        _mm256_storeu_ps(pe_dst + j, _mm256_loadu_ps(pe_src + j));
      }
      if (rem_pe) {
        StorePartialPsAvx2(pe_dst + j, LoadPartialPsAvx2(pe_src + j, rem_pe),
                           rem_pe);
      }
    }
  }
}

void ApplyInputGatingAvx2(size_t batch_size, size_t embedding_size,
                          float* flow_nhwc, const float* mult_nhwc,
                          const float* add_nhwc) {
  const size_t board_stride = kSquares * embedding_size;
  for (size_t batch = 0; batch < batch_size; ++batch) {
    float* board = flow_nhwc + batch * board_stride;
    size_t idx = 0;
    for (; idx + 8 <= board_stride; idx += 8) {
      const __m256 f = _mm256_loadu_ps(board + idx);
      const __m256 m = _mm256_loadu_ps(mult_nhwc + idx);
      const __m256 a = _mm256_loadu_ps(add_nhwc + idx);
      _mm256_storeu_ps(board + idx, _mm256_fmadd_ps(f, m, a));
    }
    for (; idx < board_stride; ++idx) {
      board[idx] = board[idx] * mult_nhwc[idx] + add_nhwc[idx];
    }
  }
}

void AttentionPolicyPromoAvx2(size_t policy_d_model, const float* k_board,
                              const float* ip4_pol_w, float* logits_board) {
  float promotion_offsets[4][8];
  for (int j = 0; j < 8; ++j) {
    const float* k_row = k_board + (56 + j) * policy_d_model;
    for (int i = 0; i < 4; ++i) {
      promotion_offsets[i][j] =
          DotProductAvx2(k_row, ip4_pol_w + i * policy_d_model, policy_d_model);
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

void PolicyQkMatmulAvx2(size_t policy_d_model, float scaling,
                        const float* q_board, const float* k_board,
                        float* logits_board) {
  if (policy_d_model == 0) {
    std::memset(logits_board, 0, kSquares * kSquares * sizeof(float));
    return;
  }
  constexpr size_t kBlock = 64;
  alignas(32) float k_panel[kBlock][kSquares];
  const __m256 scale_vec = _mm256_set1_ps(scaling);

  for (size_t k_begin = 0; k_begin < policy_d_model; k_begin += kBlock) {
    const size_t k_len = MinSize(kBlock, policy_d_model - k_begin);
    const bool first_k = (k_begin == 0);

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
      for (size_t c = 0; c < kSquares; c += 16) {
        _mm256_store_ps(kp_row + c + 0,
                        _mm256_mul_ps(_mm256_load_ps(kp_row + c + 0),
                                      scale_vec));
        _mm256_store_ps(kp_row + c + 8,
                        _mm256_mul_ps(_mm256_load_ps(kp_row + c + 8),
                                      scale_vec));
      }
    }

    for (size_t row = 0; row < kSquares; row += 4) {
      const float* q0 = q_board + (row + 0) * policy_d_model + k_begin;
      const float* q1 = q_board + (row + 1) * policy_d_model + k_begin;
      const float* q2 = q_board + (row + 2) * policy_d_model + k_begin;
      const float* q3 = q_board + (row + 3) * policy_d_model + k_begin;

      for (size_t col = 0; col < kSquares; col += 16) {
        float* dst = logits_board + row * kSquares + col;
        __m256 c00, c01, c10, c11, c20, c21, c30, c31;
        if (first_k) {
          c00 = c01 = c10 = c11 = _mm256_setzero_ps();
          c20 = c21 = c30 = c31 = _mm256_setzero_ps();
        } else {
          c00 = _mm256_loadu_ps(dst + 0 * 64 + 0);
          c01 = _mm256_loadu_ps(dst + 0 * 64 + 8);
          c10 = _mm256_loadu_ps(dst + 1 * 64 + 0);
          c11 = _mm256_loadu_ps(dst + 1 * 64 + 8);
          c20 = _mm256_loadu_ps(dst + 2 * 64 + 0);
          c21 = _mm256_loadu_ps(dst + 2 * 64 + 8);
          c30 = _mm256_loadu_ps(dst + 3 * 64 + 0);
          c31 = _mm256_loadu_ps(dst + 3 * 64 + 8);
        }

        size_t kp = 0;
        for (; kp + 2 <= k_len; kp += 2) {
          const __m256 b00 = _mm256_load_ps(&k_panel[kp + 0][col + 0]);
          const __m256 b01 = _mm256_load_ps(&k_panel[kp + 0][col + 8]);
          __m256 av;
          av = _mm256_set1_ps(q0[kp + 0]);
          c00 = _mm256_fmadd_ps(av, b00, c00);
          c01 = _mm256_fmadd_ps(av, b01, c01);
          av = _mm256_set1_ps(q1[kp + 0]);
          c10 = _mm256_fmadd_ps(av, b00, c10);
          c11 = _mm256_fmadd_ps(av, b01, c11);
          av = _mm256_set1_ps(q2[kp + 0]);
          c20 = _mm256_fmadd_ps(av, b00, c20);
          c21 = _mm256_fmadd_ps(av, b01, c21);
          av = _mm256_set1_ps(q3[kp + 0]);
          c30 = _mm256_fmadd_ps(av, b00, c30);
          c31 = _mm256_fmadd_ps(av, b01, c31);

          const __m256 b10 = _mm256_load_ps(&k_panel[kp + 1][col + 0]);
          const __m256 b11 = _mm256_load_ps(&k_panel[kp + 1][col + 8]);
          av = _mm256_set1_ps(q0[kp + 1]);
          c00 = _mm256_fmadd_ps(av, b10, c00);
          c01 = _mm256_fmadd_ps(av, b11, c01);
          av = _mm256_set1_ps(q1[kp + 1]);
          c10 = _mm256_fmadd_ps(av, b10, c10);
          c11 = _mm256_fmadd_ps(av, b11, c11);
          av = _mm256_set1_ps(q2[kp + 1]);
          c20 = _mm256_fmadd_ps(av, b10, c20);
          c21 = _mm256_fmadd_ps(av, b11, c21);
          av = _mm256_set1_ps(q3[kp + 1]);
          c30 = _mm256_fmadd_ps(av, b10, c30);
          c31 = _mm256_fmadd_ps(av, b11, c31);
        }
        if (kp < k_len) {
          const __m256 b0 = _mm256_load_ps(&k_panel[kp][col + 0]);
          const __m256 b1 = _mm256_load_ps(&k_panel[kp][col + 8]);
          __m256 av;
          av = _mm256_set1_ps(q0[kp]);
          c00 = _mm256_fmadd_ps(av, b0, c00);
          c01 = _mm256_fmadd_ps(av, b1, c01);
          av = _mm256_set1_ps(q1[kp]);
          c10 = _mm256_fmadd_ps(av, b0, c10);
          c11 = _mm256_fmadd_ps(av, b1, c11);
          av = _mm256_set1_ps(q2[kp]);
          c20 = _mm256_fmadd_ps(av, b0, c20);
          c21 = _mm256_fmadd_ps(av, b1, c21);
          av = _mm256_set1_ps(q3[kp]);
          c30 = _mm256_fmadd_ps(av, b0, c30);
          c31 = _mm256_fmadd_ps(av, b1, c31);
        }

        _mm256_storeu_ps(dst + 0 * 64 + 0, c00);
        _mm256_storeu_ps(dst + 0 * 64 + 8, c01);
        _mm256_storeu_ps(dst + 1 * 64 + 0, c10);
        _mm256_storeu_ps(dst + 1 * 64 + 8, c11);
        _mm256_storeu_ps(dst + 2 * 64 + 0, c20);
        _mm256_storeu_ps(dst + 2 * 64 + 8, c21);
        _mm256_storeu_ps(dst + 3 * 64 + 0, c30);
        _mm256_storeu_ps(dst + 3 * 64 + 8, c31);
      }
    }
  }
}

void Softmax64Avx2(size_t rows, float* data) {
  for (size_t row_idx = 0; row_idx < rows; ++row_idx) {
    float* row = data + row_idx * 64;
    __m256 max0 =
        _mm256_max_ps(_mm256_loadu_ps(row + 0), _mm256_loadu_ps(row + 8));
    __m256 max1 =
        _mm256_max_ps(_mm256_loadu_ps(row + 16), _mm256_loadu_ps(row + 24));
    __m256 max2 =
        _mm256_max_ps(_mm256_loadu_ps(row + 32), _mm256_loadu_ps(row + 40));
    __m256 max3 =
        _mm256_max_ps(_mm256_loadu_ps(row + 48), _mm256_loadu_ps(row + 56));
    const __m256 max_v =
        _mm256_max_ps(_mm256_max_ps(max0, max1), _mm256_max_ps(max2, max3));
    const __m256 max_s = _mm256_set1_ps(HmaxPsAvx2(max_v));

    __m256 sum_v = _mm256_setzero_ps();
    for (size_t c = 0; c < 64; c += 16) {
      const __m256 e0 =
          ExpPsAvx2(_mm256_sub_ps(_mm256_loadu_ps(row + c), max_s));
      const __m256 e1 =
          ExpPsAvx2(_mm256_sub_ps(_mm256_loadu_ps(row + c + 8), max_s));
      _mm256_storeu_ps(row + c, e0);
      _mm256_storeu_ps(row + c + 8, e1);
      sum_v = _mm256_add_ps(sum_v, _mm256_add_ps(e0, e1));
    }
    const __m256 inv_sum = _mm256_set1_ps(1.0f / HsumPsAvx2(sum_v));
    for (size_t c = 0; c < 64; c += 16) {
      _mm256_storeu_ps(row + c,
                       _mm256_mul_ps(_mm256_loadu_ps(row + c), inv_sum));
      _mm256_storeu_ps(row + c + 8,
                       _mm256_mul_ps(_mm256_loadu_ps(row + c + 8), inv_sum));
    }
  }
}

void MhaAttentionHead32Avx2(size_t d_model, float scaling, const float* q_board,
                            const float* k_board, const float* v_board,
                            const float* smolgen_bias, size_t head_index,
                            float* attn_board) {
  const size_t head_offset = head_index * 32;
  alignas(32) float k_transposed[32][64];
  alignas(32) float v_packed[64][32];

  // Transpose K_h[64][32] -> k_transposed[32][64] and pre-scale by scaling.
  for (size_t channel = 0; channel < 32; channel += 8) {
    for (size_t square = 0; square < 64; square += 8) {
      Transpose8x8(k_board + square * d_model + head_offset + channel, d_model,
                   &k_transposed[channel][square], 64);
    }
  }
  const __m256 scale_vec = _mm256_set1_ps(scaling);
  float* k_transposed_flat = &k_transposed[0][0];
  for (size_t i = 0; i < 32 * 64; i += 32) {
    _mm256_store_ps(
        k_transposed_flat + i + 0,
        _mm256_mul_ps(_mm256_load_ps(k_transposed_flat + i + 0), scale_vec));
    _mm256_store_ps(
        k_transposed_flat + i + 8,
        _mm256_mul_ps(_mm256_load_ps(k_transposed_flat + i + 8), scale_vec));
    _mm256_store_ps(
        k_transposed_flat + i + 16,
        _mm256_mul_ps(_mm256_load_ps(k_transposed_flat + i + 16), scale_vec));
    _mm256_store_ps(
        k_transposed_flat + i + 24,
        _mm256_mul_ps(_mm256_load_ps(k_transposed_flat + i + 24), scale_vec));
  }

  for (size_t square = 0; square < 64; ++square) {
    const float* v_src = v_board + square * d_model + head_offset;
    _mm256_store_ps(&v_packed[square][0], _mm256_loadu_ps(v_src + 0));
    _mm256_store_ps(&v_packed[square][8], _mm256_loadu_ps(v_src + 8));
    _mm256_store_ps(&v_packed[square][16], _mm256_loadu_ps(v_src + 16));
    _mm256_store_ps(&v_packed[square][24], _mm256_loadu_ps(v_src + 24));
  }

  alignas(32) float q_tile[4][32];
  alignas(32) float prob_tile[4][64];

  for (size_t row = 0; row < 64; row += 4) {
    for (size_t i = 0; i < 4; ++i) {
      const float* q_src = q_board + (row + i) * d_model + head_offset;
      _mm256_store_ps(&q_tile[i][0], _mm256_loadu_ps(q_src + 0));
      _mm256_store_ps(&q_tile[i][8], _mm256_loadu_ps(q_src + 8));
      _mm256_store_ps(&q_tile[i][16], _mm256_loadu_ps(q_src + 16));
      _mm256_store_ps(&q_tile[i][24], _mm256_loadu_ps(q_src + 24));
    }

    // Q*K^T [+ smolgen] computed in 4 chunks of 4x16 (11 YMMs per chunk).
    for (size_t col = 0; col < 64; col += 16) {
      __m256 c00, c01, c10, c11, c20, c21, c30, c31;
      if (smolgen_bias != nullptr) {
        const float* smolgen_bias_row = smolgen_bias + row * 64 + col;
        c00 = _mm256_loadu_ps(smolgen_bias_row + 0 * 64 + 0);
        c01 = _mm256_loadu_ps(smolgen_bias_row + 0 * 64 + 8);
        c10 = _mm256_loadu_ps(smolgen_bias_row + 1 * 64 + 0);
        c11 = _mm256_loadu_ps(smolgen_bias_row + 1 * 64 + 8);
        c20 = _mm256_loadu_ps(smolgen_bias_row + 2 * 64 + 0);
        c21 = _mm256_loadu_ps(smolgen_bias_row + 2 * 64 + 8);
        c30 = _mm256_loadu_ps(smolgen_bias_row + 3 * 64 + 0);
        c31 = _mm256_loadu_ps(smolgen_bias_row + 3 * 64 + 8);
      } else {
        c00 = c01 = c10 = c11 = c20 = c21 = c30 = c31 = _mm256_setzero_ps();
      }
      for (size_t k = 0; k < 32; k += 2) {
        const __m256 b00 = _mm256_load_ps(&k_transposed[k + 0][col + 0]);
        const __m256 b01 = _mm256_load_ps(&k_transposed[k + 0][col + 8]);
        __m256 av;
        av = _mm256_set1_ps(q_tile[0][k + 0]);
        c00 = _mm256_fmadd_ps(av, b00, c00);
        c01 = _mm256_fmadd_ps(av, b01, c01);
        av = _mm256_set1_ps(q_tile[1][k + 0]);
        c10 = _mm256_fmadd_ps(av, b00, c10);
        c11 = _mm256_fmadd_ps(av, b01, c11);
        av = _mm256_set1_ps(q_tile[2][k + 0]);
        c20 = _mm256_fmadd_ps(av, b00, c20);
        c21 = _mm256_fmadd_ps(av, b01, c21);
        av = _mm256_set1_ps(q_tile[3][k + 0]);
        c30 = _mm256_fmadd_ps(av, b00, c30);
        c31 = _mm256_fmadd_ps(av, b01, c31);

        const __m256 b10 = _mm256_load_ps(&k_transposed[k + 1][col + 0]);
        const __m256 b11 = _mm256_load_ps(&k_transposed[k + 1][col + 8]);
        av = _mm256_set1_ps(q_tile[0][k + 1]);
        c00 = _mm256_fmadd_ps(av, b10, c00);
        c01 = _mm256_fmadd_ps(av, b11, c01);
        av = _mm256_set1_ps(q_tile[1][k + 1]);
        c10 = _mm256_fmadd_ps(av, b10, c10);
        c11 = _mm256_fmadd_ps(av, b11, c11);
        av = _mm256_set1_ps(q_tile[2][k + 1]);
        c20 = _mm256_fmadd_ps(av, b10, c20);
        c21 = _mm256_fmadd_ps(av, b11, c21);
        av = _mm256_set1_ps(q_tile[3][k + 1]);
        c30 = _mm256_fmadd_ps(av, b10, c30);
        c31 = _mm256_fmadd_ps(av, b11, c31);
      }
      _mm256_store_ps(&prob_tile[0][col + 0], c00);
      _mm256_store_ps(&prob_tile[0][col + 8], c01);
      _mm256_store_ps(&prob_tile[1][col + 0], c10);
      _mm256_store_ps(&prob_tile[1][col + 8], c11);
      _mm256_store_ps(&prob_tile[2][col + 0], c20);
      _mm256_store_ps(&prob_tile[2][col + 8], c21);
      _mm256_store_ps(&prob_tile[3][col + 0], c30);
      _mm256_store_ps(&prob_tile[3][col + 8], c31);
    }

    Softmax64Avx2(4, &prob_tile[0][0]);

    // Attn*V computed in 2 chunks of 4x16 (11 YMMs per chunk).
    for (size_t col = 0; col < 32; col += 16) {
      __m256 o00 = _mm256_setzero_ps(), o01 = _mm256_setzero_ps();
      __m256 o10 = _mm256_setzero_ps(), o11 = _mm256_setzero_ps();
      __m256 o20 = _mm256_setzero_ps(), o21 = _mm256_setzero_ps();
      __m256 o30 = _mm256_setzero_ps(), o31 = _mm256_setzero_ps();
      for (size_t k = 0; k < 64; k += 2) {
        const __m256 v00 = _mm256_load_ps(&v_packed[k + 0][col + 0]);
        const __m256 v01 = _mm256_load_ps(&v_packed[k + 0][col + 8]);
        __m256 pv;
        pv = _mm256_set1_ps(prob_tile[0][k + 0]);
        o00 = _mm256_fmadd_ps(pv, v00, o00);
        o01 = _mm256_fmadd_ps(pv, v01, o01);
        pv = _mm256_set1_ps(prob_tile[1][k + 0]);
        o10 = _mm256_fmadd_ps(pv, v00, o10);
        o11 = _mm256_fmadd_ps(pv, v01, o11);
        pv = _mm256_set1_ps(prob_tile[2][k + 0]);
        o20 = _mm256_fmadd_ps(pv, v00, o20);
        o21 = _mm256_fmadd_ps(pv, v01, o21);
        pv = _mm256_set1_ps(prob_tile[3][k + 0]);
        o30 = _mm256_fmadd_ps(pv, v00, o30);
        o31 = _mm256_fmadd_ps(pv, v01, o31);

        const __m256 v10 = _mm256_load_ps(&v_packed[k + 1][col + 0]);
        const __m256 v11 = _mm256_load_ps(&v_packed[k + 1][col + 8]);
        pv = _mm256_set1_ps(prob_tile[0][k + 1]);
        o00 = _mm256_fmadd_ps(pv, v10, o00);
        o01 = _mm256_fmadd_ps(pv, v11, o01);
        pv = _mm256_set1_ps(prob_tile[1][k + 1]);
        o10 = _mm256_fmadd_ps(pv, v10, o10);
        o11 = _mm256_fmadd_ps(pv, v11, o11);
        pv = _mm256_set1_ps(prob_tile[2][k + 1]);
        o20 = _mm256_fmadd_ps(pv, v10, o20);
        o21 = _mm256_fmadd_ps(pv, v11, o21);
        pv = _mm256_set1_ps(prob_tile[3][k + 1]);
        o30 = _mm256_fmadd_ps(pv, v10, o30);
        o31 = _mm256_fmadd_ps(pv, v11, o31);
      }
      float* dst0 = attn_board + (row + 0) * d_model + head_offset + col;
      float* dst1 = attn_board + (row + 1) * d_model + head_offset + col;
      float* dst2 = attn_board + (row + 2) * d_model + head_offset + col;
      float* dst3 = attn_board + (row + 3) * d_model + head_offset + col;
      _mm256_storeu_ps(dst0 + 0, o00);
      _mm256_storeu_ps(dst0 + 8, o01);
      _mm256_storeu_ps(dst1 + 0, o10);
      _mm256_storeu_ps(dst1 + 8, o11);
      _mm256_storeu_ps(dst2 + 0, o20);
      _mm256_storeu_ps(dst2 + 8, o21);
      _mm256_storeu_ps(dst3 + 0, o30);
      _mm256_storeu_ps(dst3 + 8, o31);
    }
  }
}

void LayerNorm2DWithSkipAvx2(size_t rows, size_t channels, float* data,
                             float alpha, const float* skip,
                             const float* gammas, const float* betas,
                             float epsilon) {
  if (rows == 0 || channels == 0) return;
  const __m256 alpha_vec = _mm256_set1_ps(alpha);
  const float inv_channels = 1.0f / static_cast<float>(channels);
  const size_t rem_channels = channels & 7;
  const __m256 rem_mask_ps = _mm256_castsi256_ps(
      _mm256_load_si256(reinterpret_cast<const __m256i*>(kMask8[rem_channels])));

  for (size_t row_idx = 0; row_idx < rows; ++row_idx) {
    float* row = data + row_idx * channels;
    __m256 sum0 = _mm256_setzero_ps();
    __m256 sum1 = _mm256_setzero_ps();
    if (skip != nullptr) {
      const float* skip_row = skip + row_idx * channels;
      size_t channel = 0;
      for (; channel + 16 <= channels; channel += 16) {
        __m256 a = _mm256_fmadd_ps(_mm256_loadu_ps(row + channel), alpha_vec,
                                   _mm256_loadu_ps(skip_row + channel));
        __m256 b =
            _mm256_fmadd_ps(_mm256_loadu_ps(row + channel + 8), alpha_vec,
                            _mm256_loadu_ps(skip_row + channel + 8));
        _mm256_storeu_ps(row + channel, a);
        _mm256_storeu_ps(row + channel + 8, b);
        sum0 = _mm256_add_ps(sum0, a);
        sum1 = _mm256_add_ps(sum1, b);
      }
      for (; channel + 8 <= channels; channel += 8) {
        __m256 a = _mm256_fmadd_ps(_mm256_loadu_ps(row + channel), alpha_vec,
                                   _mm256_loadu_ps(skip_row + channel));
        _mm256_storeu_ps(row + channel, a);
        sum0 = _mm256_add_ps(sum0, a);
      }
      if (rem_channels) {
        __m256 a =
            _mm256_fmadd_ps(LoadPartialPsAvx2(row + channel, rem_channels),
                            alpha_vec,
                            LoadPartialPsAvx2(skip_row + channel, rem_channels));
        StorePartialPsAvx2(row + channel, a, rem_channels);
        sum0 = _mm256_add_ps(sum0, a);
      }
    } else {
      size_t channel = 0;
      for (; channel + 16 <= channels; channel += 16) {
        __m256 a = _mm256_mul_ps(_mm256_loadu_ps(row + channel), alpha_vec);
        __m256 b = _mm256_mul_ps(_mm256_loadu_ps(row + channel + 8), alpha_vec);
        _mm256_storeu_ps(row + channel, a);
        _mm256_storeu_ps(row + channel + 8, b);
        sum0 = _mm256_add_ps(sum0, a);
        sum1 = _mm256_add_ps(sum1, b);
      }
      for (; channel + 8 <= channels; channel += 8) {
        __m256 a = _mm256_mul_ps(_mm256_loadu_ps(row + channel), alpha_vec);
        _mm256_storeu_ps(row + channel, a);
        sum0 = _mm256_add_ps(sum0, a);
      }
      if (rem_channels) {
        __m256 a = _mm256_mul_ps(LoadPartialPsAvx2(row + channel, rem_channels),
                                 alpha_vec);
        StorePartialPsAvx2(row + channel, a, rem_channels);
        sum0 = _mm256_add_ps(sum0, a);
      }
    }

    const float mean = HsumPsAvx2(_mm256_add_ps(sum0, sum1)) * inv_channels;
    const __m256 mean_vec = _mm256_set1_ps(mean);

    __m256 var0 = _mm256_setzero_ps();
    __m256 var1 = _mm256_setzero_ps();
    size_t channel = 0;
    for (; channel + 16 <= channels; channel += 16) {
      __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(row + channel), mean_vec);
      __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(row + channel + 8), mean_vec);
      var0 = _mm256_fmadd_ps(d0, d0, var0);
      var1 = _mm256_fmadd_ps(d1, d1, var1);
    }
    for (; channel + 8 <= channels; channel += 8) {
      __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(row + channel), mean_vec);
      var0 = _mm256_fmadd_ps(d0, d0, var0);
    }
    if (rem_channels) {
      __m256 d0 =
          _mm256_sub_ps(LoadPartialPsAvx2(row + channel, rem_channels), mean_vec);
      d0 = _mm256_blendv_ps(_mm256_setzero_ps(), d0, rem_mask_ps);
      var0 = _mm256_fmadd_ps(d0, d0, var0);
    }

    const float variance = HsumPsAvx2(_mm256_add_ps(var0, var1)) * inv_channels;
    const float inv_std = _mm_cvtss_f32(_mm_div_ss(
        _mm_set_ss(1.0f), _mm_sqrt_ss(_mm_set_ss(variance + epsilon))));
    const __m256 inv_std_vec = _mm256_set1_ps(inv_std);

    channel = 0;
    for (; channel + 8 <= channels; channel += 8) {
      __m256 d = _mm256_sub_ps(_mm256_loadu_ps(row + channel), mean_vec);
      __m256 out = _mm256_fmadd_ps(_mm256_mul_ps(d, inv_std_vec),
                                   _mm256_loadu_ps(gammas + channel),
                                   _mm256_loadu_ps(betas + channel));
      _mm256_storeu_ps(row + channel, out);
    }
    if (rem_channels) {
      __m256 d =
          _mm256_sub_ps(LoadPartialPsAvx2(row + channel, rem_channels), mean_vec);
      __m256 out =
          _mm256_fmadd_ps(_mm256_mul_ps(d, inv_std_vec),
                          LoadPartialPsAvx2(gammas + channel, rem_channels),
                          LoadPartialPsAvx2(betas + channel, rem_channels));
      StorePartialPsAvx2(row + channel, out, rem_channels);
    }
  }
}

}  // namespace blas_backend
}  // namespace lczero
