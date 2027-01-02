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

// Compiled with AVX-512 VNNI flags; includes only POD headers (no STL) so no
// shared COMDAT functions can acquire EVEX/VEX instructions.

#include <immintrin.h>

#include <cstring>

#include "neural/backends/blas/int8/int8_vnni_kernels.h"

namespace lczero {
namespace blas_backend {
namespace {

constexpr size_t kSquares = 64;
constexpr size_t kBoardSize = 8;
constexpr size_t kPadSize = 10;
constexpr size_t kNr = 32;

inline size_t MinSize(size_t a, size_t b) { return a < b ? a : b; }

inline int32_t LoadU32(const uint8_t* ptr) {
  int32_t value;
  std::memcpy(&value, ptr, sizeof(value));
  return value;
}

inline int32_t LoadTailU32(const uint8_t* ptr, size_t remaining) {
  uint32_t value = 0;
  for (size_t i = 0; i < remaining; ++i) {
    value |= static_cast<uint32_t>(ptr[i]) << (8 * i);
  }
  return static_cast<int32_t>(value);
}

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

// Evaluates 3 independent Mish vectors interleaved to hide Exp+Rcp latency.
inline void Mish3xPsAvx512(__m512& v0, __m512& v1, __m512& v2) {
  const __m512 min_x = _mm512_set1_ps(-87.3f);
  const __m512 cap = _mm512_set1_ps(20.0f);
  const __m512 log2_e = _mm512_set1_ps(1.44269504088896341f);
  const __m512 ln2_hi = _mm512_set1_ps(0.693359375f);
  const __m512 ln2_lo = _mm512_set1_ps(-2.12194440e-4f);
  const __m512 two = _mm512_set1_ps(2.0f);
  const __m512 threshold = _mm512_set1_ps(-0.125f);
  const __m512i bias127 = _mm512_set1_epi32(127);

  const __mmask16 large_mask0 = _mm512_cmp_ps_mask(v0, cap, _CMP_GT_OQ);
  const __mmask16 large_mask1 = _mm512_cmp_ps_mask(v1, cap, _CMP_GT_OQ);
  const __mmask16 large_mask2 = _mm512_cmp_ps_mask(v2, cap, _CMP_GT_OQ);

  const __m512 c0 = _mm512_max_ps(min_x, _mm512_min_ps(cap, v0));
  const __m512 c1 = _mm512_max_ps(min_x, _mm512_min_ps(cap, v1));
  const __m512 c2 = _mm512_max_ps(min_x, _mm512_min_ps(cap, v2));

  const __m512 k0 = _mm512_roundscale_ps(_mm512_mul_ps(c0, log2_e),
                                         _MM_FROUND_TO_NEAREST_INT);
  const __m512 k1 = _mm512_roundscale_ps(_mm512_mul_ps(c1, log2_e),
                                         _MM_FROUND_TO_NEAREST_INT);
  const __m512 k2 = _mm512_roundscale_ps(_mm512_mul_ps(c2, log2_e),
                                         _MM_FROUND_TO_NEAREST_INT);

  __m512 r0 = _mm512_fnmadd_ps(k0, ln2_hi, c0);
  __m512 r1 = _mm512_fnmadd_ps(k1, ln2_hi, c1);
  __m512 r2 = _mm512_fnmadd_ps(k2, ln2_hi, c2);
  r0 = _mm512_fnmadd_ps(k0, ln2_lo, r0);
  r1 = _mm512_fnmadd_ps(k1, ln2_lo, r1);
  r2 = _mm512_fnmadd_ps(k2, ln2_lo, r2);

  __m512 p0 = _mm512_set1_ps(1.38888889e-3f);
  __m512 p1 = p0, p2 = p0;
  const __m512 poly_c5 = _mm512_set1_ps(8.33333333e-3f);
  p0 = _mm512_fmadd_ps(p0, r0, poly_c5);
  p1 = _mm512_fmadd_ps(p1, r1, poly_c5);
  p2 = _mm512_fmadd_ps(p2, r2, poly_c5);
  const __m512 poly_c4 = _mm512_set1_ps(4.16666667e-2f);
  p0 = _mm512_fmadd_ps(p0, r0, poly_c4);
  p1 = _mm512_fmadd_ps(p1, r1, poly_c4);
  p2 = _mm512_fmadd_ps(p2, r2, poly_c4);
  const __m512 poly_c3 = _mm512_set1_ps(1.66666667e-1f);
  p0 = _mm512_fmadd_ps(p0, r0, poly_c3);
  p1 = _mm512_fmadd_ps(p1, r1, poly_c3);
  p2 = _mm512_fmadd_ps(p2, r2, poly_c3);
  const __m512 poly_c2 = _mm512_set1_ps(0.5f);
  p0 = _mm512_fmadd_ps(p0, r0, poly_c2);
  p1 = _mm512_fmadd_ps(p1, r1, poly_c2);
  p2 = _mm512_fmadd_ps(p2, r2, poly_c2);
  const __m512 poly_c1 = _mm512_set1_ps(1.0f);
  p0 = _mm512_fmadd_ps(p0, r0, poly_c1);
  p1 = _mm512_fmadd_ps(p1, r1, poly_c1);
  p2 = _mm512_fmadd_ps(p2, r2, poly_c1);
  p0 = _mm512_fmadd_ps(p0, r0, poly_c1);
  p1 = _mm512_fmadd_ps(p1, r1, poly_c1);
  p2 = _mm512_fmadd_ps(p2, r2, poly_c1);

  const __m512i exp_bits0 =
      _mm512_slli_epi32(_mm512_add_epi32(_mm512_cvtps_epi32(k0), bias127), 23);
  const __m512i exp_bits1 =
      _mm512_slli_epi32(_mm512_add_epi32(_mm512_cvtps_epi32(k1), bias127), 23);
  const __m512i exp_bits2 =
      _mm512_slli_epi32(_mm512_add_epi32(_mm512_cvtps_epi32(k2), bias127), 23);
  const __m512 e0 = _mm512_mul_ps(p0, _mm512_castsi512_ps(exp_bits0));
  const __m512 e1 = _mm512_mul_ps(p1, _mm512_castsi512_ps(exp_bits1));
  const __m512 e2 = _mm512_mul_ps(p2, _mm512_castsi512_ps(exp_bits2));

  const __m512 num0 = _mm512_fmadd_ps(e0, e0, _mm512_add_ps(e0, e0));
  const __m512 num1 = _mm512_fmadd_ps(e1, e1, _mm512_add_ps(e1, e1));
  const __m512 num2 = _mm512_fmadd_ps(e2, e2, _mm512_add_ps(e2, e2));

  const __m512 den0 = _mm512_add_ps(num0, two);
  const __m512 den1 = _mm512_add_ps(num1, two);
  const __m512 den2 = _mm512_add_ps(num2, two);
  const __m512 rc0 = _mm512_rcp14_ps(den0);
  const __m512 rc1 = _mm512_rcp14_ps(den1);
  const __m512 rc2 = _mm512_rcp14_ps(den2);
  const __m512 d0 =
      _mm512_mul_ps(c0, _mm512_mul_ps(rc0, _mm512_fnmadd_ps(den0, rc0, two)));
  const __m512 d1 =
      _mm512_mul_ps(c1, _mm512_mul_ps(rc1, _mm512_fnmadd_ps(den1, rc1, two)));
  const __m512 d2 =
      _mm512_mul_ps(c2, _mm512_mul_ps(rc2, _mm512_fnmadd_ps(den2, rc2, two)));

  const __mmask16 nm0 = _mm512_cmp_ps_mask(c0, threshold, _CMP_LE_OQ);
  const __mmask16 nm1 = _mm512_cmp_ps_mask(c1, threshold, _CMP_LE_OQ);
  const __mmask16 nm2 = _mm512_cmp_ps_mask(c2, threshold, _CMP_LE_OQ);
  const __m512 res0 = _mm512_mask_blend_ps(nm0, _mm512_fnmadd_ps(two, d0, c0),
                                           _mm512_mul_ps(num0, d0));
  const __m512 res1 = _mm512_mask_blend_ps(nm1, _mm512_fnmadd_ps(two, d1, c1),
                                           _mm512_mul_ps(num1, d1));
  const __m512 res2 = _mm512_mask_blend_ps(nm2, _mm512_fnmadd_ps(two, d2, c2),
                                           _mm512_mul_ps(num2, d2));

  v0 = _mm512_mask_blend_ps(large_mask0, res0, v0);
  v1 = _mm512_mask_blend_ps(large_mask1, res1, v1);
  v2 = _mm512_mask_blend_ps(large_mask2, res2, v2);
}

inline __m512 SwishPsAvx512(__m512 x) {
  const __m512 one = _mm512_set1_ps(1.0f);
  const __m512 neg_x = _mm512_sub_ps(_mm512_setzero_ps(), x);
  return _mm512_mul_ps(x,
                       RcpNrPsAvx512(_mm512_add_ps(one, ExpPsAvx512(neg_x))));
}

inline __m512 SigmoidPsAvx512(__m512 x) {
  const __m512 one = _mm512_set1_ps(1.0f);
  const __m512 neg_x = _mm512_sub_ps(_mm512_setzero_ps(), x);
  return RcpNrPsAvx512(_mm512_add_ps(one, ExpPsAvx512(neg_x)));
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

// Static Int8Site quantization clamps uint8 to [1, 255] so q_u8 - 128 spans
// signed [-127, 127] per proto/net.proto Int8Site.
inline void QuantizeStore16Static(uint8_t* destination, __m512 values,
                                  __m512 inverse_scale, __m512 zero_point) {
  const __m512 min_val = _mm512_set1_ps(1.0f);
  const __m512 max_val = _mm512_set1_ps(255.0f);
  __m512 scaled = _mm512_fmadd_ps(values, inverse_scale, zero_point);
  scaled = _mm512_min_ps(_mm512_max_ps(scaled, min_val), max_val);
  __m512i quantized = _mm512_cvt_roundps_epi32(
      scaled, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  _mm512_mask_cvtusepi32_storeu_epi8(destination, 0xFFFF, quantized);
}

inline void QuantizeStoreMaskedStatic(uint8_t* destination, __mmask16 mask,
                                      __m512 values, __m512 inverse_scale,
                                      __m512 zero_point) {
  const __m512 min_val = _mm512_set1_ps(1.0f);
  const __m512 max_val = _mm512_set1_ps(255.0f);
  __m512 scaled = _mm512_fmadd_ps(values, inverse_scale, zero_point);
  scaled = _mm512_min_ps(_mm512_max_ps(scaled, min_val), max_val);
  __m512i quantized = _mm512_cvt_roundps_epi32(
      scaled, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  _mm512_mask_cvtusepi32_storeu_epi8(destination, mask, quantized);
}

inline void QuantizeStore16(uint8_t* destination, __m512 values,
                            __m512 inverse_scale, __m512 zero_point) {
  const __m512 zero = _mm512_setzero_ps();
  const __m512 max_val = _mm512_set1_ps(255.0f);
  __m512 scaled = _mm512_fmadd_ps(values, inverse_scale, zero_point);
  scaled = _mm512_min_ps(_mm512_max_ps(scaled, zero), max_val);
  __m512i quantized = _mm512_cvt_roundps_epi32(
      scaled, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  // Store immediately via masked memory-form intrinsic to avoid an MSVC 19.51
  // /O2 /arch:AVX512 codegen bug where multiple live _mm512_cvtusepi32_epi8
  // temporaries alias the same zmm register when fused into vpmovusdb stores.
  _mm512_mask_cvtusepi32_storeu_epi8(destination, 0xFFFF, quantized);
}

inline void QuantizeStoreMasked(uint8_t* destination, __mmask16 mask,
                                __m512 values, __m512 inverse_scale,
                                __m512 zero_point) {
  const __m512 zero = _mm512_setzero_ps();
  const __m512 max_val = _mm512_set1_ps(255.0f);
  __m512 scaled = _mm512_fmadd_ps(values, inverse_scale, zero_point);
  scaled = _mm512_min_ps(_mm512_max_ps(scaled, zero), max_val);
  __m512i quantized = _mm512_cvt_roundps_epi32(
      scaled, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  _mm512_mask_cvtusepi32_storeu_epi8(destination, mask, quantized);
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

inline void NchwToNhwcSingleBoard(size_t channels, const float* source,
                                  float* destination) {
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

#if defined(_MSC_VER)
#define LC0_FORCEINLINE __forceinline
#elif defined(__GNUC__) || defined(__clang__)
#define LC0_FORCEINLINE __attribute__((always_inline)) inline
#else
#define LC0_FORCEINLINE inline
#endif

// Accumulates 8 contiguous rows (with row stride `row_stride`) x 32 packed
// columns over `k_full` 4-byte groups plus optional `k_rem` tail bytes.
LC0_FORCEINLINE void Microkernel8x32Accum(const uint8_t* input_base,
                                          size_t row_stride,
                                          const int8_t* weights_ptr,
                                          size_t k_full, size_t k_rem,
                                          __m512i acc[8][2]) {
  const uint8_t* a0 = input_base + 0 * row_stride;
  const uint8_t* a1 = input_base + 1 * row_stride;
  const uint8_t* a2 = input_base + 2 * row_stride;
  const uint8_t* a3 = input_base + 3 * row_stride;
  const uint8_t* a4 = input_base + 4 * row_stride;
  const uint8_t* a5 = input_base + 5 * row_stride;
  const uint8_t* a6 = input_base + 6 * row_stride;
  const uint8_t* a7 = input_base + 7 * row_stride;

  __m512i c00 = acc[0][0], c01 = acc[0][1];
  __m512i c10 = acc[1][0], c11 = acc[1][1];
  __m512i c20 = acc[2][0], c21 = acc[2][1];
  __m512i c30 = acc[3][0], c31 = acc[3][1];
  __m512i c40 = acc[4][0], c41 = acc[4][1];
  __m512i c50 = acc[5][0], c51 = acc[5][1];
  __m512i c60 = acc[6][0], c61 = acc[6][1];
  __m512i c70 = acc[7][0], c71 = acc[7][1];

  size_t k_group = 0;
  for (; k_group + 1 < k_full; k_group += 2) {
    _mm_prefetch(reinterpret_cast<const char*>(weights_ptr + 512), _MM_HINT_T0);
    {
      const __m512i b0 = _mm512_load_si512(weights_ptr);
      const __m512i b1 = _mm512_load_si512(weights_ptr + 64);
      const size_t offset = k_group * 4;
      __m512i av;
      av = _mm512_set1_epi32(LoadU32(a0 + offset));
      c00 = _mm512_dpbusd_epi32(c00, av, b0);
      c01 = _mm512_dpbusd_epi32(c01, av, b1);
      av = _mm512_set1_epi32(LoadU32(a1 + offset));
      c10 = _mm512_dpbusd_epi32(c10, av, b0);
      c11 = _mm512_dpbusd_epi32(c11, av, b1);
      av = _mm512_set1_epi32(LoadU32(a2 + offset));
      c20 = _mm512_dpbusd_epi32(c20, av, b0);
      c21 = _mm512_dpbusd_epi32(c21, av, b1);
      av = _mm512_set1_epi32(LoadU32(a3 + offset));
      c30 = _mm512_dpbusd_epi32(c30, av, b0);
      c31 = _mm512_dpbusd_epi32(c31, av, b1);
      av = _mm512_set1_epi32(LoadU32(a4 + offset));
      c40 = _mm512_dpbusd_epi32(c40, av, b0);
      c41 = _mm512_dpbusd_epi32(c41, av, b1);
      av = _mm512_set1_epi32(LoadU32(a5 + offset));
      c50 = _mm512_dpbusd_epi32(c50, av, b0);
      c51 = _mm512_dpbusd_epi32(c51, av, b1);
      av = _mm512_set1_epi32(LoadU32(a6 + offset));
      c60 = _mm512_dpbusd_epi32(c60, av, b0);
      c61 = _mm512_dpbusd_epi32(c61, av, b1);
      av = _mm512_set1_epi32(LoadU32(a7 + offset));
      c70 = _mm512_dpbusd_epi32(c70, av, b0);
      c71 = _mm512_dpbusd_epi32(c71, av, b1);
    }
    {
      const __m512i b0 = _mm512_load_si512(weights_ptr + 128);
      const __m512i b1 = _mm512_load_si512(weights_ptr + 192);
      const size_t offset = (k_group + 1) * 4;
      __m512i av;
      av = _mm512_set1_epi32(LoadU32(a0 + offset));
      c00 = _mm512_dpbusd_epi32(c00, av, b0);
      c01 = _mm512_dpbusd_epi32(c01, av, b1);
      av = _mm512_set1_epi32(LoadU32(a1 + offset));
      c10 = _mm512_dpbusd_epi32(c10, av, b0);
      c11 = _mm512_dpbusd_epi32(c11, av, b1);
      av = _mm512_set1_epi32(LoadU32(a2 + offset));
      c20 = _mm512_dpbusd_epi32(c20, av, b0);
      c21 = _mm512_dpbusd_epi32(c21, av, b1);
      av = _mm512_set1_epi32(LoadU32(a3 + offset));
      c30 = _mm512_dpbusd_epi32(c30, av, b0);
      c31 = _mm512_dpbusd_epi32(c31, av, b1);
      av = _mm512_set1_epi32(LoadU32(a4 + offset));
      c40 = _mm512_dpbusd_epi32(c40, av, b0);
      c41 = _mm512_dpbusd_epi32(c41, av, b1);
      av = _mm512_set1_epi32(LoadU32(a5 + offset));
      c50 = _mm512_dpbusd_epi32(c50, av, b0);
      c51 = _mm512_dpbusd_epi32(c51, av, b1);
      av = _mm512_set1_epi32(LoadU32(a6 + offset));
      c60 = _mm512_dpbusd_epi32(c60, av, b0);
      c61 = _mm512_dpbusd_epi32(c61, av, b1);
      av = _mm512_set1_epi32(LoadU32(a7 + offset));
      c70 = _mm512_dpbusd_epi32(c70, av, b0);
      c71 = _mm512_dpbusd_epi32(c71, av, b1);
    }
    weights_ptr += 256;
  }
  for (; k_group < k_full; ++k_group) {
    const __m512i b0 = _mm512_load_si512(weights_ptr);
    const __m512i b1 = _mm512_load_si512(weights_ptr + 64);
    const size_t offset = k_group * 4;
    __m512i av;
    av = _mm512_set1_epi32(LoadU32(a0 + offset));
    c00 = _mm512_dpbusd_epi32(c00, av, b0);
    c01 = _mm512_dpbusd_epi32(c01, av, b1);
    av = _mm512_set1_epi32(LoadU32(a1 + offset));
    c10 = _mm512_dpbusd_epi32(c10, av, b0);
    c11 = _mm512_dpbusd_epi32(c11, av, b1);
    av = _mm512_set1_epi32(LoadU32(a2 + offset));
    c20 = _mm512_dpbusd_epi32(c20, av, b0);
    c21 = _mm512_dpbusd_epi32(c21, av, b1);
    av = _mm512_set1_epi32(LoadU32(a3 + offset));
    c30 = _mm512_dpbusd_epi32(c30, av, b0);
    c31 = _mm512_dpbusd_epi32(c31, av, b1);
    av = _mm512_set1_epi32(LoadU32(a4 + offset));
    c40 = _mm512_dpbusd_epi32(c40, av, b0);
    c41 = _mm512_dpbusd_epi32(c41, av, b1);
    av = _mm512_set1_epi32(LoadU32(a5 + offset));
    c50 = _mm512_dpbusd_epi32(c50, av, b0);
    c51 = _mm512_dpbusd_epi32(c51, av, b1);
    av = _mm512_set1_epi32(LoadU32(a6 + offset));
    c60 = _mm512_dpbusd_epi32(c60, av, b0);
    c61 = _mm512_dpbusd_epi32(c61, av, b1);
    av = _mm512_set1_epi32(LoadU32(a7 + offset));
    c70 = _mm512_dpbusd_epi32(c70, av, b0);
    c71 = _mm512_dpbusd_epi32(c71, av, b1);
    weights_ptr += 128;
  }
  if (k_rem > 0) {
    const __m512i b0 = _mm512_load_si512(weights_ptr);
    const __m512i b1 = _mm512_load_si512(weights_ptr + 64);
    const size_t offset = k_full * 4;
    __m512i av;
    av = _mm512_set1_epi32(LoadTailU32(a0 + offset, k_rem));
    c00 = _mm512_dpbusd_epi32(c00, av, b0);
    c01 = _mm512_dpbusd_epi32(c01, av, b1);
    av = _mm512_set1_epi32(LoadTailU32(a1 + offset, k_rem));
    c10 = _mm512_dpbusd_epi32(c10, av, b0);
    c11 = _mm512_dpbusd_epi32(c11, av, b1);
    av = _mm512_set1_epi32(LoadTailU32(a2 + offset, k_rem));
    c20 = _mm512_dpbusd_epi32(c20, av, b0);
    c21 = _mm512_dpbusd_epi32(c21, av, b1);
    av = _mm512_set1_epi32(LoadTailU32(a3 + offset, k_rem));
    c30 = _mm512_dpbusd_epi32(c30, av, b0);
    c31 = _mm512_dpbusd_epi32(c31, av, b1);
    av = _mm512_set1_epi32(LoadTailU32(a4 + offset, k_rem));
    c40 = _mm512_dpbusd_epi32(c40, av, b0);
    c41 = _mm512_dpbusd_epi32(c41, av, b1);
    av = _mm512_set1_epi32(LoadTailU32(a5 + offset, k_rem));
    c50 = _mm512_dpbusd_epi32(c50, av, b0);
    c51 = _mm512_dpbusd_epi32(c51, av, b1);
    av = _mm512_set1_epi32(LoadTailU32(a6 + offset, k_rem));
    c60 = _mm512_dpbusd_epi32(c60, av, b0);
    c61 = _mm512_dpbusd_epi32(c61, av, b1);
    av = _mm512_set1_epi32(LoadTailU32(a7 + offset, k_rem));
    c70 = _mm512_dpbusd_epi32(c70, av, b0);
    c71 = _mm512_dpbusd_epi32(c71, av, b1);
  }

  acc[0][0] = c00;
  acc[0][1] = c01;
  acc[1][0] = c10;
  acc[1][1] = c11;
  acc[2][0] = c20;
  acc[2][1] = c21;
  acc[3][0] = c30;
  acc[3][1] = c31;
  acc[4][0] = c40;
  acc[4][1] = c41;
  acc[5][0] = c50;
  acc[5][1] = c51;
  acc[6][0] = c60;
  acc[6][1] = c61;
  acc[7][0] = c70;
  acc[7][1] = c71;
}

// Runs all 9 taps of a 3x3 convolution for one 8-square rank x 32 output
// channels, keeping all 16 accumulator ZMMs in registers across all 9 taps.
void Microkernel8x32Conv3x3(const uint8_t* pad_rank_y, size_t padded_channels,
                            const int8_t* weights_block, size_t channel_groups,
                            __m512i acc[8][2]) {
  __m512i c00 = _mm512_setzero_si512(), c01 = _mm512_setzero_si512();
  __m512i c10 = _mm512_setzero_si512(), c11 = _mm512_setzero_si512();
  __m512i c20 = _mm512_setzero_si512(), c21 = _mm512_setzero_si512();
  __m512i c30 = _mm512_setzero_si512(), c31 = _mm512_setzero_si512();
  __m512i c40 = _mm512_setzero_si512(), c41 = _mm512_setzero_si512();
  __m512i c50 = _mm512_setzero_si512(), c51 = _mm512_setzero_si512();
  __m512i c60 = _mm512_setzero_si512(), c61 = _mm512_setzero_si512();
  __m512i c70 = _mm512_setzero_si512(), c71 = _mm512_setzero_si512();

  const int8_t* weights_ptr = weights_block;
  for (size_t dy = 0; dy < 3; ++dy) {
    const uint8_t* row_dy = pad_rank_y + dy * kPadSize * padded_channels;
    for (size_t dx = 0; dx < 3; ++dx) {
      const uint8_t* a0 = row_dy + (dx + 0) * padded_channels;
      const uint8_t* a1 = row_dy + (dx + 1) * padded_channels;
      const uint8_t* a2 = row_dy + (dx + 2) * padded_channels;
      const uint8_t* a3 = row_dy + (dx + 3) * padded_channels;
      const uint8_t* a4 = row_dy + (dx + 4) * padded_channels;
      const uint8_t* a5 = row_dy + (dx + 5) * padded_channels;
      const uint8_t* a6 = row_dy + (dx + 6) * padded_channels;
      const uint8_t* a7 = row_dy + (dx + 7) * padded_channels;

      size_t k_group = 0;
      for (; k_group + 1 < channel_groups; k_group += 2) {
        _mm_prefetch(reinterpret_cast<const char*>(weights_ptr + 512),
                     _MM_HINT_T0);
        {
          const __m512i b0 = _mm512_load_si512(weights_ptr);
          const __m512i b1 = _mm512_load_si512(weights_ptr + 64);
          const size_t offset = k_group * 4;
          __m512i av;
          av = _mm512_set1_epi32(LoadU32(a0 + offset));
          c00 = _mm512_dpbusd_epi32(c00, av, b0);
          c01 = _mm512_dpbusd_epi32(c01, av, b1);
          av = _mm512_set1_epi32(LoadU32(a1 + offset));
          c10 = _mm512_dpbusd_epi32(c10, av, b0);
          c11 = _mm512_dpbusd_epi32(c11, av, b1);
          av = _mm512_set1_epi32(LoadU32(a2 + offset));
          c20 = _mm512_dpbusd_epi32(c20, av, b0);
          c21 = _mm512_dpbusd_epi32(c21, av, b1);
          av = _mm512_set1_epi32(LoadU32(a3 + offset));
          c30 = _mm512_dpbusd_epi32(c30, av, b0);
          c31 = _mm512_dpbusd_epi32(c31, av, b1);
          av = _mm512_set1_epi32(LoadU32(a4 + offset));
          c40 = _mm512_dpbusd_epi32(c40, av, b0);
          c41 = _mm512_dpbusd_epi32(c41, av, b1);
          av = _mm512_set1_epi32(LoadU32(a5 + offset));
          c50 = _mm512_dpbusd_epi32(c50, av, b0);
          c51 = _mm512_dpbusd_epi32(c51, av, b1);
          av = _mm512_set1_epi32(LoadU32(a6 + offset));
          c60 = _mm512_dpbusd_epi32(c60, av, b0);
          c61 = _mm512_dpbusd_epi32(c61, av, b1);
          av = _mm512_set1_epi32(LoadU32(a7 + offset));
          c70 = _mm512_dpbusd_epi32(c70, av, b0);
          c71 = _mm512_dpbusd_epi32(c71, av, b1);
        }
        {
          const __m512i b0 = _mm512_load_si512(weights_ptr + 128);
          const __m512i b1 = _mm512_load_si512(weights_ptr + 192);
          const size_t offset = (k_group + 1) * 4;
          __m512i av;
          av = _mm512_set1_epi32(LoadU32(a0 + offset));
          c00 = _mm512_dpbusd_epi32(c00, av, b0);
          c01 = _mm512_dpbusd_epi32(c01, av, b1);
          av = _mm512_set1_epi32(LoadU32(a1 + offset));
          c10 = _mm512_dpbusd_epi32(c10, av, b0);
          c11 = _mm512_dpbusd_epi32(c11, av, b1);
          av = _mm512_set1_epi32(LoadU32(a2 + offset));
          c20 = _mm512_dpbusd_epi32(c20, av, b0);
          c21 = _mm512_dpbusd_epi32(c21, av, b1);
          av = _mm512_set1_epi32(LoadU32(a3 + offset));
          c30 = _mm512_dpbusd_epi32(c30, av, b0);
          c31 = _mm512_dpbusd_epi32(c31, av, b1);
          av = _mm512_set1_epi32(LoadU32(a4 + offset));
          c40 = _mm512_dpbusd_epi32(c40, av, b0);
          c41 = _mm512_dpbusd_epi32(c41, av, b1);
          av = _mm512_set1_epi32(LoadU32(a5 + offset));
          c50 = _mm512_dpbusd_epi32(c50, av, b0);
          c51 = _mm512_dpbusd_epi32(c51, av, b1);
          av = _mm512_set1_epi32(LoadU32(a6 + offset));
          c60 = _mm512_dpbusd_epi32(c60, av, b0);
          c61 = _mm512_dpbusd_epi32(c61, av, b1);
          av = _mm512_set1_epi32(LoadU32(a7 + offset));
          c70 = _mm512_dpbusd_epi32(c70, av, b0);
          c71 = _mm512_dpbusd_epi32(c71, av, b1);
        }
        weights_ptr += 256;
      }
      for (; k_group < channel_groups; ++k_group) {
        const __m512i b0 = _mm512_load_si512(weights_ptr);
        const __m512i b1 = _mm512_load_si512(weights_ptr + 64);
        const size_t offset = k_group * 4;
        __m512i av;
        av = _mm512_set1_epi32(LoadU32(a0 + offset));
        c00 = _mm512_dpbusd_epi32(c00, av, b0);
        c01 = _mm512_dpbusd_epi32(c01, av, b1);
        av = _mm512_set1_epi32(LoadU32(a1 + offset));
        c10 = _mm512_dpbusd_epi32(c10, av, b0);
        c11 = _mm512_dpbusd_epi32(c11, av, b1);
        av = _mm512_set1_epi32(LoadU32(a2 + offset));
        c20 = _mm512_dpbusd_epi32(c20, av, b0);
        c21 = _mm512_dpbusd_epi32(c21, av, b1);
        av = _mm512_set1_epi32(LoadU32(a3 + offset));
        c30 = _mm512_dpbusd_epi32(c30, av, b0);
        c31 = _mm512_dpbusd_epi32(c31, av, b1);
        av = _mm512_set1_epi32(LoadU32(a4 + offset));
        c40 = _mm512_dpbusd_epi32(c40, av, b0);
        c41 = _mm512_dpbusd_epi32(c41, av, b1);
        av = _mm512_set1_epi32(LoadU32(a5 + offset));
        c50 = _mm512_dpbusd_epi32(c50, av, b0);
        c51 = _mm512_dpbusd_epi32(c51, av, b1);
        av = _mm512_set1_epi32(LoadU32(a6 + offset));
        c60 = _mm512_dpbusd_epi32(c60, av, b0);
        c61 = _mm512_dpbusd_epi32(c61, av, b1);
        av = _mm512_set1_epi32(LoadU32(a7 + offset));
        c70 = _mm512_dpbusd_epi32(c70, av, b0);
        c71 = _mm512_dpbusd_epi32(c71, av, b1);
        weights_ptr += 128;
      }
    }
  }

  acc[0][0] = c00;
  acc[0][1] = c01;
  acc[1][0] = c10;
  acc[1][1] = c11;
  acc[2][0] = c20;
  acc[2][1] = c21;
  acc[3][0] = c30;
  acc[3][1] = c31;
  acc[4][0] = c40;
  acc[4][1] = c41;
  acc[5][0] = c50;
  acc[5][1] = c51;
  acc[6][0] = c60;
  acc[6][1] = c61;
  acc[7][0] = c70;
  acc[7][1] = c71;
}

// Runs all 9 taps of a 3x3 convolution for one 8-square rank x 48 output
// channels (24 ZMM accumulators + 3 weight ZMMs + 1 broadcast ZMM = 28/32
// registers, zero per-tap spills or calls).
void Microkernel8x48Conv3x3(const uint8_t* pad_rank_y, size_t padded_channels,
                            const int8_t* weights_block, size_t channel_groups,
                            __m512i acc[8][3]) {
  __m512i c00 = _mm512_setzero_si512(), c01 = _mm512_setzero_si512(),
          c02 = _mm512_setzero_si512();
  __m512i c10 = _mm512_setzero_si512(), c11 = _mm512_setzero_si512(),
          c12 = _mm512_setzero_si512();
  __m512i c20 = _mm512_setzero_si512(), c21 = _mm512_setzero_si512(),
          c22 = _mm512_setzero_si512();
  __m512i c30 = _mm512_setzero_si512(), c31 = _mm512_setzero_si512(),
          c32 = _mm512_setzero_si512();
  __m512i c40 = _mm512_setzero_si512(), c41 = _mm512_setzero_si512(),
          c42 = _mm512_setzero_si512();
  __m512i c50 = _mm512_setzero_si512(), c51 = _mm512_setzero_si512(),
          c52 = _mm512_setzero_si512();
  __m512i c60 = _mm512_setzero_si512(), c61 = _mm512_setzero_si512(),
          c62 = _mm512_setzero_si512();
  __m512i c70 = _mm512_setzero_si512(), c71 = _mm512_setzero_si512(),
          c72 = _mm512_setzero_si512();

  const int8_t* weights_ptr = weights_block;
  for (size_t dy = 0; dy < 3; ++dy) {
    const uint8_t* row_dy = pad_rank_y + dy * kPadSize * padded_channels;
    for (size_t dx = 0; dx < 3; ++dx) {
      const uint8_t* a0 = row_dy + (dx + 0) * padded_channels;
      const uint8_t* a1 = row_dy + (dx + 1) * padded_channels;
      const uint8_t* a2 = row_dy + (dx + 2) * padded_channels;
      const uint8_t* a3 = row_dy + (dx + 3) * padded_channels;
      const uint8_t* a4 = row_dy + (dx + 4) * padded_channels;
      const uint8_t* a5 = row_dy + (dx + 5) * padded_channels;
      const uint8_t* a6 = row_dy + (dx + 6) * padded_channels;
      const uint8_t* a7 = row_dy + (dx + 7) * padded_channels;

      for (size_t k_group = 0; k_group < channel_groups; ++k_group) {
        _mm_prefetch(reinterpret_cast<const char*>(weights_ptr + 576),
                     _MM_HINT_T0);
        const __m512i b0 = _mm512_load_si512(weights_ptr);
        const __m512i b1 = _mm512_load_si512(weights_ptr + 64);
        const __m512i b2 = _mm512_load_si512(weights_ptr + 128);
        const size_t offset = k_group * 4;
        __m512i av;
        av = _mm512_set1_epi32(LoadU32(a0 + offset));
        c00 = _mm512_dpbusd_epi32(c00, av, b0);
        c01 = _mm512_dpbusd_epi32(c01, av, b1);
        c02 = _mm512_dpbusd_epi32(c02, av, b2);
        av = _mm512_set1_epi32(LoadU32(a1 + offset));
        c10 = _mm512_dpbusd_epi32(c10, av, b0);
        c11 = _mm512_dpbusd_epi32(c11, av, b1);
        c12 = _mm512_dpbusd_epi32(c12, av, b2);
        av = _mm512_set1_epi32(LoadU32(a2 + offset));
        c20 = _mm512_dpbusd_epi32(c20, av, b0);
        c21 = _mm512_dpbusd_epi32(c21, av, b1);
        c22 = _mm512_dpbusd_epi32(c22, av, b2);
        av = _mm512_set1_epi32(LoadU32(a3 + offset));
        c30 = _mm512_dpbusd_epi32(c30, av, b0);
        c31 = _mm512_dpbusd_epi32(c31, av, b1);
        c32 = _mm512_dpbusd_epi32(c32, av, b2);
        av = _mm512_set1_epi32(LoadU32(a4 + offset));
        c40 = _mm512_dpbusd_epi32(c40, av, b0);
        c41 = _mm512_dpbusd_epi32(c41, av, b1);
        c42 = _mm512_dpbusd_epi32(c42, av, b2);
        av = _mm512_set1_epi32(LoadU32(a5 + offset));
        c50 = _mm512_dpbusd_epi32(c50, av, b0);
        c51 = _mm512_dpbusd_epi32(c51, av, b1);
        c52 = _mm512_dpbusd_epi32(c52, av, b2);
        av = _mm512_set1_epi32(LoadU32(a6 + offset));
        c60 = _mm512_dpbusd_epi32(c60, av, b0);
        c61 = _mm512_dpbusd_epi32(c61, av, b1);
        c62 = _mm512_dpbusd_epi32(c62, av, b2);
        av = _mm512_set1_epi32(LoadU32(a7 + offset));
        c70 = _mm512_dpbusd_epi32(c70, av, b0);
        c71 = _mm512_dpbusd_epi32(c71, av, b1);
        c72 = _mm512_dpbusd_epi32(c72, av, b2);
        weights_ptr += 192;
      }
    }
  }

  acc[0][0] = c00;
  acc[0][1] = c01;
  acc[0][2] = c02;
  acc[1][0] = c10;
  acc[1][1] = c11;
  acc[1][2] = c12;
  acc[2][0] = c20;
  acc[2][1] = c21;
  acc[2][2] = c22;
  acc[3][0] = c30;
  acc[3][1] = c31;
  acc[3][2] = c32;
  acc[4][0] = c40;
  acc[4][1] = c41;
  acc[4][2] = c42;
  acc[5][0] = c50;
  acc[5][1] = c51;
  acc[5][2] = c52;
  acc[6][0] = c60;
  acc[6][1] = c61;
  acc[6][2] = c62;
  acc[7][0] = c70;
  acc[7][1] = c71;
  acc[7][2] = c72;
}

inline void FillPadBorder(uint8_t* pad, size_t padded_channels,
                          uint8_t zero_point) {
  std::memset(pad, zero_point, kPadSize * padded_channels);
  std::memset(pad + (kPadSize - 1) * kPadSize * padded_channels, zero_point,
              kPadSize * padded_channels);
  for (size_t y = 1; y <= kBoardSize; ++y) {
    uint8_t* row = pad + y * kPadSize * padded_channels;
    std::memset(row, zero_point, padded_channels);
    std::memset(row + (kPadSize - 1) * padded_channels, zero_point,
                padded_channels);
  }
}

inline void QuantizeToUint8FullRangeAvx512(size_t count, const float* input,
                                           float inverse_scale,
                                           float zero_point, uint8_t* output) {
  const __m512 inverse_scale_vec = _mm512_set1_ps(inverse_scale);
  const __m512 zero_point_vec = _mm512_set1_ps(zero_point);
  size_t i = 0;
  for (; i + 16 <= count; i += 16) {
    QuantizeStore16(output + i, _mm512_loadu_ps(input + i), inverse_scale_vec,
                    zero_point_vec);
  }
  if (i < count) {
    const size_t remaining = count - i;
    const __mmask16 mask = static_cast<__mmask16>((1u << remaining) - 1u);
    QuantizeStoreMasked(output + i, mask,
                        _mm512_maskz_loadu_ps(mask, input + i),
                        inverse_scale_vec, zero_point_vec);
  }
}

inline void QuantizeBoardToPad(size_t channels, size_t padded_channels,
                               const float* input_nhwc, float inverse_scale,
                               uint8_t zero_point, uint8_t* pad,
                               bool clamp_min_one = true) {
  FillPadBorder(pad, padded_channels, zero_point);
  const float zero_point_f = static_cast<float>(zero_point);
  auto quant_fn = clamp_min_one ? &QuantizeToUint8Avx512
                                : &QuantizeToUint8FullRangeAvx512;
  if (padded_channels == channels) {
    for (size_t y = 0; y < kBoardSize; ++y) {
      quant_fn(kBoardSize * channels, input_nhwc + y * kBoardSize * channels,
               inverse_scale, zero_point_f,
               pad + ((y + 1) * kPadSize + 1) * padded_channels);
    }
  } else {
    for (size_t y = 0; y < kBoardSize; ++y) {
      for (size_t x = 0; x < kBoardSize; ++x) {
        uint8_t* destination =
            pad + ((y + 1) * kPadSize + (x + 1)) * padded_channels;
        quant_fn(channels, input_nhwc + (y * kBoardSize + x) * channels,
                 inverse_scale, zero_point_f, destination);
        std::memset(destination + channels, 0, padded_channels - channels);
      }
    }
  }
}

inline float DotProductAvx512(const float* a, const float* b, size_t count) {
  __m512 sum0 = _mm512_setzero_ps();
  __m512 sum1 = _mm512_setzero_ps();
  size_t i = 0;
  for (; i + 32 <= count; i += 32) {
    sum0 =
        _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), sum0);
    sum1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16),
                           _mm512_loadu_ps(b + i + 16), sum1);
  }
  for (; i + 16 <= count; i += 16) {
    sum0 =
        _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), sum0);
  }
  if (i < count) {
    const __mmask16 mask = static_cast<__mmask16>((1u << (count - i)) - 1u);
    sum0 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(mask, a + i),
                           _mm512_maskz_loadu_ps(mask, b + i), sum0);
  }
  return _mm512_reduce_add_ps(_mm512_add_ps(sum0, sum1));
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

template <ActivationFunction Act, bool kQuantizeOut>
void GemmEpilogueAvx512Impl(
    size_t row_begin, size_t row_end, size_t outputs, size_t inputs,
    const uint8_t* quantized_input, const int8_t* packed_weights,
    const float* output_scales, const int32_t* zero_point_corrections,
    const float* biases, ActivationFunction runtime_activation, float* output,
    float out_inverse_scale, float out_zero_point, uint8_t* quantized_output) {
  const size_t k_full = inputs / 4;
  const size_t k_rem = inputs & 3;
  const size_t k_groups = (inputs + 3) / 4;
  const size_t n_blocks = (outputs + kNr - 1) / kNr;
  const size_t weights_block_stride = k_groups * 128;
  const __m512 out_inv_vec = _mm512_set1_ps(out_inverse_scale);
  const __m512 out_zp_vec = _mm512_set1_ps(out_zero_point);

  constexpr size_t kMc = 64;
  constexpr size_t kNBlockChunk = 4;

  for (size_t block_base = 0; block_base < n_blocks;
       block_base += kNBlockChunk) {
    const size_t block_end = MinSize(n_blocks, block_base + kNBlockChunk);
    for (size_t row_tile = row_begin; row_tile < row_end; row_tile += kMc) {
      const size_t row_tile_end = MinSize(row_end, row_tile + kMc);
      for (size_t row = row_tile; row < row_tile_end; row += 8) {
        const size_t row_count = MinSize(8, row_tile_end - row);
        for (size_t n_block = block_base; n_block < block_end; ++n_block) {
          const size_t n_offset = n_block * kNr;
          const size_t n_remaining = outputs - n_offset;
          const bool full_n = (n_remaining >= kNr);
          const __mmask16 mask0 =
              full_n ? 0xFFFF
                     : static_cast<__mmask16>(n_remaining >= 16
                                                  ? 0xFFFF
                                                  : ((1u << n_remaining) - 1u));
          const __mmask16 mask1 =
              full_n ? 0xFFFF
                     : static_cast<__mmask16>(
                           n_remaining > 16 ? ((1u << (n_remaining - 16)) - 1u)
                                            : 0u);

          const __m512i zp_corr0 =
              full_n ? _mm512_loadu_si512(zero_point_corrections + n_offset)
                     : _mm512_maskz_loadu_epi32(
                           mask0, zero_point_corrections + n_offset);
          const __m512i zp_corr1 =
              full_n
                  ? _mm512_loadu_si512(zero_point_corrections + n_offset + 16)
                  : _mm512_maskz_loadu_epi32(
                        mask1, zero_point_corrections + n_offset + 16);
          const __m512 scale0 =
              full_n ? _mm512_loadu_ps(output_scales + n_offset)
                     : _mm512_maskz_loadu_ps(mask0, output_scales + n_offset);
          const __m512 scale1 =
              full_n
                  ? _mm512_loadu_ps(output_scales + n_offset + 16)
                  : _mm512_maskz_loadu_ps(mask1, output_scales + n_offset + 16);
          const __m512 bias0 =
              biases
                  ? (full_n ? _mm512_loadu_ps(biases + n_offset)
                            : _mm512_maskz_loadu_ps(mask0, biases + n_offset))
                  : _mm512_setzero_ps();
          const __m512 bias1 =
              biases
                  ? (full_n
                         ? _mm512_loadu_ps(biases + n_offset + 16)
                         : _mm512_maskz_loadu_ps(mask1, biases + n_offset + 16))
                  : _mm512_setzero_ps();

          const int8_t* weights_ptr =
              packed_weights + n_block * weights_block_stride;
          __m512i acc[8][2];
          for (size_t r = 0; r < row_count; ++r) {
            acc[r][0] = _mm512_setzero_si512();
            acc[r][1] = _mm512_setzero_si512();
          }

          if (row_count == 8) {
            Microkernel8x32Accum(quantized_input + row * inputs, inputs,
                                 weights_ptr, k_full, k_rem, acc);
          } else {
            for (size_t k_group = 0; k_group < k_full; ++k_group) {
              const __m512i b0 = _mm512_load_si512(weights_ptr);
              const __m512i b1 = _mm512_load_si512(weights_ptr + 64);
              const size_t offset = k_group * 4;
              for (size_t r = 0; r < row_count; ++r) {
                const __m512i av = _mm512_set1_epi32(
                    LoadU32(quantized_input + (row + r) * inputs + offset));
                acc[r][0] = _mm512_dpbusd_epi32(acc[r][0], av, b0);
                acc[r][1] = _mm512_dpbusd_epi32(acc[r][1], av, b1);
              }
              weights_ptr += 128;
            }
            if (k_rem > 0) {
              const __m512i b0 = _mm512_load_si512(weights_ptr);
              const __m512i b1 = _mm512_load_si512(weights_ptr + 64);
              const size_t offset = k_full * 4;
              for (size_t r = 0; r < row_count; ++r) {
                const __m512i av = _mm512_set1_epi32(LoadTailU32(
                    quantized_input + (row + r) * inputs + offset, k_rem));
                acc[r][0] = _mm512_dpbusd_epi32(acc[r][0], av, b0);
                acc[r][1] = _mm512_dpbusd_epi32(acc[r][1], av, b1);
              }
            }
          }

          if (full_n) {
            for (size_t r = 0; r < row_count; ++r) {
              __m512 v0 = _mm512_fmadd_ps(
                  _mm512_cvtepi32_ps(_mm512_sub_epi32(acc[r][0], zp_corr0)),
                  scale0, bias0);
              __m512 v1 = _mm512_fmadd_ps(
                  _mm512_cvtepi32_ps(_mm512_sub_epi32(acc[r][1], zp_corr1)),
                  scale1, bias1);
              v0 = ApplyActivationStatic<Act>(v0, runtime_activation);
              v1 = ApplyActivationStatic<Act>(v1, runtime_activation);
              if constexpr (kQuantizeOut) {
                uint8_t* destination =
                    quantized_output + (row + r) * outputs + n_offset;
                QuantizeStore16Static(destination, v0, out_inv_vec, out_zp_vec);
                QuantizeStore16Static(destination + 16, v1, out_inv_vec,
                                      out_zp_vec);
              } else {
                float* destination = output + (row + r) * outputs + n_offset;
                _mm512_storeu_ps(destination, v0);
                _mm512_storeu_ps(destination + 16, v1);
              }
            }
          } else {
            for (size_t r = 0; r < row_count; ++r) {
              __m512 v0 = _mm512_fmadd_ps(
                  _mm512_cvtepi32_ps(_mm512_sub_epi32(acc[r][0], zp_corr0)),
                  scale0, bias0);
              __m512 v1 = _mm512_fmadd_ps(
                  _mm512_cvtepi32_ps(_mm512_sub_epi32(acc[r][1], zp_corr1)),
                  scale1, bias1);
              v0 = ApplyActivationStatic<Act>(v0, runtime_activation);
              v1 = ApplyActivationStatic<Act>(v1, runtime_activation);
              if constexpr (kQuantizeOut) {
                uint8_t* destination =
                    quantized_output + (row + r) * outputs + n_offset;
                QuantizeStoreMaskedStatic(destination, mask0, v0, out_inv_vec,
                                          out_zp_vec);
                if (mask1) {
                  QuantizeStoreMaskedStatic(destination + 16, mask1, v1,
                                            out_inv_vec, out_zp_vec);
                }
              } else {
                float* destination = output + (row + r) * outputs + n_offset;
                _mm512_mask_storeu_ps(destination, mask0, v0);
                if (mask1) _mm512_mask_storeu_ps(destination + 16, mask1, v1);
              }
            }
          }
        }
      }
    }
  }
}

// Computes SE FC1 (channels -> se_fc_outputs) + activation + FC2
// (se_fc_outputs -> 2*channels) + Sigmoid on first half (gamma).
template <ActivationFunction Act>
inline void ComputeSeFcAvx512(size_t channels, const ResidualSeParams& se,
                              ActivationFunction runtime_activation,
                              const Conv3x3ScratchView& scratch) {
  float* fc1 = scratch.se_fc1;
  float* fc2 = scratch.se_fc2;
  const float* avg_pool = scratch.avg_pool;

  if (se.w1_transposed != nullptr && se.w2_transposed != nullptr &&
      se.se_fc_outputs == 32 && (channels & 15) == 0) {
    __m512 a0 = _mm512_loadu_ps(se.b1);
    __m512 a1 = _mm512_loadu_ps(se.b1 + 16);
    const float* w1_row = se.w1_transposed;
    for (size_t k = 0; k < channels; k += 2) {
      const __m512 x0 = _mm512_set1_ps(avg_pool[k]);
      a0 = _mm512_fmadd_ps(x0, _mm512_loadu_ps(w1_row + 0), a0);
      a1 = _mm512_fmadd_ps(x0, _mm512_loadu_ps(w1_row + 16), a1);
      const __m512 x1 = _mm512_set1_ps(avg_pool[k + 1]);
      a0 = _mm512_fmadd_ps(x1, _mm512_loadu_ps(w1_row + 32), a0);
      a1 = _mm512_fmadd_ps(x1, _mm512_loadu_ps(w1_row + 48), a1);
      w1_row += 64;
    }
    _mm512_storeu_ps(fc1, ApplyActivationStatic<Act>(a0, runtime_activation));
    _mm512_storeu_ps(fc1 + 16,
                     ApplyActivationStatic<Act>(a1, runtime_activation));

    const size_t two_channels = 2 * channels;
    auto run_fc2_strip = [&](size_t col_start, size_t col_end,
                             bool apply_sigmoid) {
      size_t channel = col_start;
      for (; channel + 48 <= col_end; channel += 48) {
        __m512 o0 = _mm512_loadu_ps(se.b2 + channel + 0);
        __m512 o1 = _mm512_loadu_ps(se.b2 + channel + 16);
        __m512 o2 = _mm512_loadu_ps(se.b2 + channel + 32);
        const float* w2 = se.w2_transposed + channel;
        for (size_t k = 0; k < 32; ++k) {
          const __m512 xv = _mm512_set1_ps(fc1[k]);
          o0 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(w2 + 0), o0);
          o1 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(w2 + 16), o1);
          o2 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(w2 + 32), o2);
          w2 += two_channels;
        }
        if (apply_sigmoid) {
          o0 = SigmoidPsAvx512(o0);
          o1 = SigmoidPsAvx512(o1);
          o2 = SigmoidPsAvx512(o2);
        }
        _mm512_storeu_ps(fc2 + channel + 0, o0);
        _mm512_storeu_ps(fc2 + channel + 16, o1);
        _mm512_storeu_ps(fc2 + channel + 32, o2);
      }
      for (; channel < col_end; channel += 16) {
        __m512 o0 = _mm512_loadu_ps(se.b2 + channel);
        const float* w2 = se.w2_transposed + channel;
        for (size_t k = 0; k < 32; ++k) {
          o0 = _mm512_fmadd_ps(_mm512_set1_ps(fc1[k]), _mm512_loadu_ps(w2), o0);
          w2 += two_channels;
        }
        if (apply_sigmoid) o0 = SigmoidPsAvx512(o0);
        _mm512_storeu_ps(fc2 + channel, o0);
      }
    };
    run_fc2_strip(0, channels, true);
    run_fc2_strip(channels, two_channels, false);
    return;
  }

  for (size_t o = 0; o < se.se_fc_outputs; ++o) {
    const float value =
        DotProductAvx512(se.w1 + o * channels, avg_pool, channels) + se.b1[o];
    fc1[o] = Activate(value, runtime_activation);
  }
  for (size_t o = 0; o < 2 * channels; ++o) {
    fc2[o] =
        DotProductAvx512(se.w2 + o * se.se_fc_outputs, fc1, se.se_fc_outputs) +
        se.b2[o];
  }
  for (size_t channel = 0; channel < channels; channel += 16) {
    const size_t remaining = channels - channel;
    if (remaining >= 16) {
      _mm512_storeu_ps(fc2 + channel,
                       SigmoidPsAvx512(_mm512_loadu_ps(fc2 + channel)));
    } else {
      const __mmask16 mask = static_cast<__mmask16>((1u << remaining) - 1u);
      _mm512_mask_storeu_ps(
          fc2 + channel, mask,
          SigmoidPsAvx512(_mm512_maskz_loadu_ps(mask, fc2 + channel)));
    }
  }
}

// Processes `num_boards` boards in NHWC layout using zero-spill y-outer 8x32
// VNNI accumulation (all 16 accumulator ZMMs stay in registers across all 9
// filter taps).
template <ActivationFunction Act>
void ResidualBlockBoardsAvx512Impl(
    size_t num_boards, size_t channels, float* boards_io,
    const int8_t* conv1_packed_weights, const float* conv1_output_scales,
    const int32_t* conv1_zero_point_corrections, const float* conv1_biases,
    float conv1_inverse_scale, uint8_t conv1_zero_point,
    const int8_t* conv2_packed_weights, const float* conv2_output_scales,
    const int32_t* conv2_zero_point_corrections, const float* conv2_biases,
    float conv2_inverse_scale, uint8_t conv2_zero_point,
    ActivationFunction runtime_activation, const ResidualSeParams& se,
    const Conv3x3ScratchView& scratch) {
  const size_t channel_groups = (channels + 3) / 4;
  const size_t padded_channels = channel_groups * 4;
  const size_t n_blocks = (channels + kNr - 1) / kNr;
  const size_t tap_stride = channel_groups * 128;
  const size_t io_board_stride = kSquares * channels;

  uint8_t* pad1 = scratch.pad1;
  uint8_t* pad2 = scratch.pad2;
  const __m512 conv2_inv_vec = _mm512_set1_ps(conv2_inverse_scale);
  const __m512 conv2_zp_vec =
      _mm512_set1_ps(static_cast<float>(conv2_zero_point));

  for (size_t board = 0; board < num_boards; ++board) {
    float* board_io = boards_io + board * io_board_stride;

    QuantizeBoardToPad(channels, padded_channels, board_io, conv1_inverse_scale,
                       conv1_zero_point, pad1);

    FillPadBorder(pad2, padded_channels, conv2_zero_point);
    if (padded_channels != channels) {
      for (size_t y = 1; y <= kBoardSize; ++y) {
        for (size_t x = 1; x <= kBoardSize; ++x) {
          std::memset(pad2 + (y * kPadSize + x) * padded_channels + channels, 0,
                      padded_channels - channels);
        }
      }
    }

    // Conv1 with fused bias, activation, and requantization into pad2.
    for (size_t n_block = 0; n_block < n_blocks; ++n_block) {
      const size_t n_offset = n_block * kNr;
      const size_t n_remaining = channels - n_offset;
      const bool full_n = (n_remaining >= kNr);
      const __mmask16 mask0 =
          full_n ? 0xFFFF
                 : static_cast<__mmask16>(
                       n_remaining >= 16 ? 0xFFFF : ((1u << n_remaining) - 1u));
      const __mmask16 mask1 =
          full_n
              ? 0xFFFF
              : static_cast<__mmask16>(
                    n_remaining > 16 ? ((1u << (n_remaining - 16)) - 1u) : 0u);

      const __m512i zp_corr0 =
          full_n ? _mm512_loadu_si512(conv1_zero_point_corrections + n_offset)
                 : _mm512_maskz_loadu_epi32(
                       mask0, conv1_zero_point_corrections + n_offset);
      const __m512i zp_corr1 =
          full_n
              ? _mm512_loadu_si512(conv1_zero_point_corrections + n_offset + 16)
              : _mm512_maskz_loadu_epi32(
                    mask1, conv1_zero_point_corrections + n_offset + 16);
      const __m512 scale0 =
          full_n ? _mm512_loadu_ps(conv1_output_scales + n_offset)
                 : _mm512_maskz_loadu_ps(mask0, conv1_output_scales + n_offset);
      const __m512 scale1 =
          full_n ? _mm512_loadu_ps(conv1_output_scales + n_offset + 16)
                 : _mm512_maskz_loadu_ps(mask1,
                                         conv1_output_scales + n_offset + 16);
      const __m512 bias0 =
          full_n ? _mm512_loadu_ps(conv1_biases + n_offset)
                 : _mm512_maskz_loadu_ps(mask0, conv1_biases + n_offset);
      const __m512 bias1 =
          full_n ? _mm512_loadu_ps(conv1_biases + n_offset + 16)
                 : _mm512_maskz_loadu_ps(mask1, conv1_biases + n_offset + 16);

      const int8_t* weights_block =
          conv1_packed_weights + n_block * 9 * tap_stride;

      for (size_t y = 0; y < kBoardSize; ++y) {
        __m512i acc[8][2];
        Microkernel8x32Conv3x3(pad1 + y * kPadSize * padded_channels,
                               padded_channels, weights_block, channel_groups,
                               acc);

        uint8_t* destination_row =
            pad2 + ((y + 1) * kPadSize + 1) * padded_channels + n_offset;
        if (full_n) {
          for (size_t x = 0; x < kBoardSize; ++x) {
            __m512 v0 = _mm512_fmadd_ps(
                _mm512_cvtepi32_ps(_mm512_sub_epi32(acc[x][0], zp_corr0)),
                scale0, bias0);
            __m512 v1 = _mm512_fmadd_ps(
                _mm512_cvtepi32_ps(_mm512_sub_epi32(acc[x][1], zp_corr1)),
                scale1, bias1);
            v0 = ApplyActivationStatic<Act>(v0, runtime_activation);
            v1 = ApplyActivationStatic<Act>(v1, runtime_activation);
            uint8_t* destination = destination_row + x * padded_channels;
            QuantizeStore16Static(destination, v0, conv2_inv_vec, conv2_zp_vec);
            QuantizeStore16Static(destination + 16, v1, conv2_inv_vec,
                                  conv2_zp_vec);
          }
        } else {
          for (size_t x = 0; x < kBoardSize; ++x) {
            __m512 v0 = _mm512_fmadd_ps(
                _mm512_cvtepi32_ps(_mm512_sub_epi32(acc[x][0], zp_corr0)),
                scale0, bias0);
            __m512 v1 = _mm512_fmadd_ps(
                _mm512_cvtepi32_ps(_mm512_sub_epi32(acc[x][1], zp_corr1)),
                scale1, bias1);
            v0 = ApplyActivationStatic<Act>(v0, runtime_activation);
            v1 = ApplyActivationStatic<Act>(v1, runtime_activation);
            uint8_t* destination = destination_row + x * padded_channels;
            QuantizeStoreMaskedStatic(destination, mask0, v0, conv2_inv_vec,
                                      conv2_zp_vec);
            if (mask1) {
              QuantizeStoreMaskedStatic(destination + 16, mask1, v1,
                                        conv2_inv_vec, conv2_zp_vec);
            }
          }
        }
      }
    }

    // Conv2 with optional fused global average pooling and SE unit.
    if (se.has_se) {
      float* conv2_output = scratch.conv2_output;
      float* avg_pool = scratch.avg_pool;
      const __m512 inv64 = _mm512_set1_ps(1.0f / 64.0f);

      for (size_t n_block = 0; n_block < n_blocks; ++n_block) {
        const size_t n_offset = n_block * kNr;
        const size_t n_remaining = channels - n_offset;
        const bool full_n = (n_remaining >= kNr);
        const __mmask16 mask0 =
            full_n
                ? 0xFFFF
                : static_cast<__mmask16>(
                      n_remaining >= 16 ? 0xFFFF : ((1u << n_remaining) - 1u));
        const __mmask16 mask1 =
            full_n
                ? 0xFFFF
                : static_cast<__mmask16>(n_remaining > 16
                                             ? ((1u << (n_remaining - 16)) - 1u)
                                             : 0u);

        const __m512i zp_corr0 =
            full_n ? _mm512_loadu_si512(conv2_zero_point_corrections + n_offset)
                   : _mm512_maskz_loadu_epi32(
                         mask0, conv2_zero_point_corrections + n_offset);
        const __m512i zp_corr1 =
            full_n ? _mm512_loadu_si512(conv2_zero_point_corrections +
                                        n_offset + 16)
                   : _mm512_maskz_loadu_epi32(
                         mask1, conv2_zero_point_corrections + n_offset + 16);
        const __m512 scale0 =
            full_n
                ? _mm512_loadu_ps(conv2_output_scales + n_offset)
                : _mm512_maskz_loadu_ps(mask0, conv2_output_scales + n_offset);
        const __m512 scale1 =
            full_n ? _mm512_loadu_ps(conv2_output_scales + n_offset + 16)
                   : _mm512_maskz_loadu_ps(mask1,
                                           conv2_output_scales + n_offset + 16);
        const __m512 bias0 =
            full_n ? _mm512_loadu_ps(conv2_biases + n_offset)
                   : _mm512_maskz_loadu_ps(mask0, conv2_biases + n_offset);
        const __m512 bias1 =
            full_n ? _mm512_loadu_ps(conv2_biases + n_offset + 16)
                   : _mm512_maskz_loadu_ps(mask1, conv2_biases + n_offset + 16);

        const int8_t* weights_block =
            conv2_packed_weights + n_block * 9 * tap_stride;
        __m512 pool0 = _mm512_setzero_ps();
        __m512 pool1 = _mm512_setzero_ps();

        for (size_t y = 0; y < kBoardSize; ++y) {
          __m512i acc[8][2];
          Microkernel8x32Conv3x3(pad2 + y * kPadSize * padded_channels,
                                 padded_channels, weights_block, channel_groups,
                                 acc);

          if (full_n) {
            for (size_t x = 0; x < kBoardSize; ++x) {
              __m512 v0 = _mm512_fmadd_ps(
                  _mm512_cvtepi32_ps(_mm512_sub_epi32(acc[x][0], zp_corr0)),
                  scale0, bias0);
              __m512 v1 = _mm512_fmadd_ps(
                  _mm512_cvtepi32_ps(_mm512_sub_epi32(acc[x][1], zp_corr1)),
                  scale1, bias1);
              float* destination =
                  conv2_output + (y * kBoardSize + x) * channels + n_offset;
              _mm512_storeu_ps(destination, v0);
              _mm512_storeu_ps(destination + 16, v1);
              pool0 = _mm512_add_ps(pool0, v0);
              pool1 = _mm512_add_ps(pool1, v1);
            }
          } else {
            for (size_t x = 0; x < kBoardSize; ++x) {
              __m512 v0 = _mm512_fmadd_ps(
                  _mm512_cvtepi32_ps(_mm512_sub_epi32(acc[x][0], zp_corr0)),
                  scale0, bias0);
              __m512 v1 = _mm512_fmadd_ps(
                  _mm512_cvtepi32_ps(_mm512_sub_epi32(acc[x][1], zp_corr1)),
                  scale1, bias1);
              float* destination =
                  conv2_output + (y * kBoardSize + x) * channels + n_offset;
              _mm512_mask_storeu_ps(destination, mask0, v0);
              if (mask1) _mm512_mask_storeu_ps(destination + 16, mask1, v1);
              pool0 = _mm512_add_ps(pool0, v0);
              pool1 = _mm512_add_ps(pool1, v1);
            }
          }
        }

        pool0 = _mm512_mul_ps(pool0, inv64);
        pool1 = _mm512_mul_ps(pool1, inv64);
        if (full_n) {
          _mm512_storeu_ps(avg_pool + n_offset, pool0);
          _mm512_storeu_ps(avg_pool + n_offset + 16, pool1);
        } else {
          _mm512_mask_storeu_ps(avg_pool + n_offset, mask0, pool0);
          if (mask1) {
            _mm512_mask_storeu_ps(avg_pool + n_offset + 16, mask1, pool1);
          }
        }
      }

      ComputeSeFcAvx512<Act>(channels, se, runtime_activation, scratch);

      const float* gamma = scratch.se_fc2;
      const float* beta = scratch.se_fc2 + channels;
      for (size_t square = 0; square < kSquares; ++square) {
        const float* in_row = conv2_output + square * channels;
        float* io_row = board_io + square * channels;
        size_t channel = 0;
        for (; channel + 16 <= channels; channel += 16) {
          const __m512 g = _mm512_loadu_ps(gamma + channel);
          const __m512 bt = _mm512_loadu_ps(beta + channel);
          const __m512 in_v = _mm512_loadu_ps(in_row + channel);
          const __m512 skip_v = _mm512_loadu_ps(io_row + channel);
          const __m512 v = _mm512_fmadd_ps(g, in_v, _mm512_add_ps(skip_v, bt));
          _mm512_storeu_ps(io_row + channel,
                           ApplyActivationStatic<Act>(v, runtime_activation));
        }
        if (channel < channels) {
          const __mmask16 mask =
              static_cast<__mmask16>((1u << (channels - channel)) - 1u);
          const __m512 g = _mm512_maskz_loadu_ps(mask, gamma + channel);
          const __m512 bt = _mm512_maskz_loadu_ps(mask, beta + channel);
          const __m512 in_v = _mm512_maskz_loadu_ps(mask, in_row + channel);
          const __m512 skip_v = _mm512_maskz_loadu_ps(mask, io_row + channel);
          const __m512 v = _mm512_fmadd_ps(g, in_v, _mm512_add_ps(skip_v, bt));
          _mm512_mask_storeu_ps(
              io_row + channel, mask,
              ApplyActivationStatic<Act>(v, runtime_activation));
        }
      }
    } else {
      for (size_t n_block = 0; n_block < n_blocks; ++n_block) {
        const size_t n_offset = n_block * kNr;
        const size_t n_remaining = channels - n_offset;
        const bool full_n = (n_remaining >= kNr);
        const __mmask16 mask0 =
            full_n
                ? 0xFFFF
                : static_cast<__mmask16>(
                      n_remaining >= 16 ? 0xFFFF : ((1u << n_remaining) - 1u));
        const __mmask16 mask1 =
            full_n
                ? 0xFFFF
                : static_cast<__mmask16>(n_remaining > 16
                                             ? ((1u << (n_remaining - 16)) - 1u)
                                             : 0u);

        const __m512i zp_corr0 =
            full_n ? _mm512_loadu_si512(conv2_zero_point_corrections + n_offset)
                   : _mm512_maskz_loadu_epi32(
                         mask0, conv2_zero_point_corrections + n_offset);
        const __m512i zp_corr1 =
            full_n ? _mm512_loadu_si512(conv2_zero_point_corrections +
                                        n_offset + 16)
                   : _mm512_maskz_loadu_epi32(
                         mask1, conv2_zero_point_corrections + n_offset + 16);
        const __m512 scale0 =
            full_n
                ? _mm512_loadu_ps(conv2_output_scales + n_offset)
                : _mm512_maskz_loadu_ps(mask0, conv2_output_scales + n_offset);
        const __m512 scale1 =
            full_n ? _mm512_loadu_ps(conv2_output_scales + n_offset + 16)
                   : _mm512_maskz_loadu_ps(mask1,
                                           conv2_output_scales + n_offset + 16);
        const __m512 bias0 =
            full_n ? _mm512_loadu_ps(conv2_biases + n_offset)
                   : _mm512_maskz_loadu_ps(mask0, conv2_biases + n_offset);
        const __m512 bias1 =
            full_n ? _mm512_loadu_ps(conv2_biases + n_offset + 16)
                   : _mm512_maskz_loadu_ps(mask1, conv2_biases + n_offset + 16);

        const int8_t* weights_block =
            conv2_packed_weights + n_block * 9 * tap_stride;

        for (size_t y = 0; y < kBoardSize; ++y) {
          __m512i acc[8][2];
          Microkernel8x32Conv3x3(pad2 + y * kPadSize * padded_channels,
                                 padded_channels, weights_block, channel_groups,
                                 acc);

          if (full_n) {
            for (size_t x = 0; x < kBoardSize; ++x) {
              float* io = board_io + (y * kBoardSize + x) * channels + n_offset;
              __m512 v0 = _mm512_fmadd_ps(
                  _mm512_cvtepi32_ps(_mm512_sub_epi32(acc[x][0], zp_corr0)),
                  scale0, bias0);
              __m512 v1 = _mm512_fmadd_ps(
                  _mm512_cvtepi32_ps(_mm512_sub_epi32(acc[x][1], zp_corr1)),
                  scale1, bias1);
              v0 = _mm512_add_ps(v0, _mm512_loadu_ps(io));
              v1 = _mm512_add_ps(v1, _mm512_loadu_ps(io + 16));
              _mm512_storeu_ps(
                  io, ApplyActivationStatic<Act>(v0, runtime_activation));
              _mm512_storeu_ps(
                  io + 16, ApplyActivationStatic<Act>(v1, runtime_activation));
            }
          } else {
            for (size_t x = 0; x < kBoardSize; ++x) {
              float* io = board_io + (y * kBoardSize + x) * channels + n_offset;
              __m512 v0 = _mm512_fmadd_ps(
                  _mm512_cvtepi32_ps(_mm512_sub_epi32(acc[x][0], zp_corr0)),
                  scale0, bias0);
              __m512 v1 = _mm512_fmadd_ps(
                  _mm512_cvtepi32_ps(_mm512_sub_epi32(acc[x][1], zp_corr1)),
                  scale1, bias1);
              v0 = _mm512_add_ps(v0, _mm512_maskz_loadu_ps(mask0, io));
              v1 = _mm512_add_ps(v1, _mm512_maskz_loadu_ps(mask1, io + 16));
              _mm512_mask_storeu_ps(
                  io, mask0,
                  ApplyActivationStatic<Act>(v0, runtime_activation));
              if (mask1) {
                _mm512_mask_storeu_ps(
                    io + 16, mask1,
                    ApplyActivationStatic<Act>(v1, runtime_activation));
              }
            }
          }
        }
      }
    }
  }
}

}  // namespace

void QuantizeToUint8Avx512(size_t count, const float* input,
                           float inverse_scale, float zero_point,
                           uint8_t* output) {
  const __m512 inverse_scale_vec = _mm512_set1_ps(inverse_scale);
  const __m512 zero_point_vec = _mm512_set1_ps(zero_point);
  size_t i = 0;
  for (; i + 64 <= count; i += 64) {
    QuantizeStore16Static(output + i, _mm512_loadu_ps(input + i),
                          inverse_scale_vec, zero_point_vec);
    QuantizeStore16Static(output + i + 16, _mm512_loadu_ps(input + i + 16),
                          inverse_scale_vec, zero_point_vec);
    QuantizeStore16Static(output + i + 32, _mm512_loadu_ps(input + i + 32),
                          inverse_scale_vec, zero_point_vec);
    QuantizeStore16Static(output + i + 48, _mm512_loadu_ps(input + i + 48),
                          inverse_scale_vec, zero_point_vec);
  }
  for (; i + 16 <= count; i += 16) {
    QuantizeStore16Static(output + i, _mm512_loadu_ps(input + i),
                          inverse_scale_vec, zero_point_vec);
  }
  if (i < count) {
    const size_t remaining = count - i;
    const __mmask16 mask = static_cast<__mmask16>((1u << remaining) - 1u);
    QuantizeStoreMaskedStatic(output + i, mask,
                              _mm512_maskz_loadu_ps(mask, input + i),
                              inverse_scale_vec, zero_point_vec);
  }
}

void GemmEpilogueAvx512(size_t row_begin, size_t row_end, size_t outputs,
                        size_t inputs, const uint8_t* quantized_input,
                        const int8_t* packed_weights,
                        const float* output_scales,
                        const int32_t* zero_point_corrections,
                        const float* biases, ActivationFunction activation,
                        float* output) {
  switch (activation) {
    case ACTIVATION_NONE:
      GemmEpilogueAvx512Impl<ACTIVATION_NONE, false>(
          row_begin, row_end, outputs, inputs, quantized_input, packed_weights,
          output_scales, zero_point_corrections, biases, activation, output,
          0.0f, 0.0f, nullptr);
      break;
    case ACTIVATION_RELU:
      GemmEpilogueAvx512Impl<ACTIVATION_RELU, false>(
          row_begin, row_end, outputs, inputs, quantized_input, packed_weights,
          output_scales, zero_point_corrections, biases, activation, output,
          0.0f, 0.0f, nullptr);
      break;
    case ACTIVATION_RELU_2:
      GemmEpilogueAvx512Impl<ACTIVATION_RELU_2, false>(
          row_begin, row_end, outputs, inputs, quantized_input, packed_weights,
          output_scales, zero_point_corrections, biases, activation, output,
          0.0f, 0.0f, nullptr);
      break;
    case ACTIVATION_MISH:
      GemmEpilogueAvx512Impl<ACTIVATION_MISH, false>(
          row_begin, row_end, outputs, inputs, quantized_input, packed_weights,
          output_scales, zero_point_corrections, biases, activation, output,
          0.0f, 0.0f, nullptr);
      break;
    case ACTIVATION_SELU:
      GemmEpilogueAvx512Impl<ACTIVATION_SELU, false>(
          row_begin, row_end, outputs, inputs, quantized_input, packed_weights,
          output_scales, zero_point_corrections, biases, activation, output,
          0.0f, 0.0f, nullptr);
      break;
    case ACTIVATION_SWISH:
      GemmEpilogueAvx512Impl<ACTIVATION_SWISH, false>(
          row_begin, row_end, outputs, inputs, quantized_input, packed_weights,
          output_scales, zero_point_corrections, biases, activation, output,
          0.0f, 0.0f, nullptr);
      break;
    default:
      GemmEpilogueAvx512Impl<ACTIVATION_DEFAULT, false>(
          row_begin, row_end, outputs, inputs, quantized_input, packed_weights,
          output_scales, zero_point_corrections, biases, activation, output,
          0.0f, 0.0f, nullptr);
      break;
  }
}

void GemmEpilogueQuantizeAvx512(
    size_t row_begin, size_t row_end, size_t outputs, size_t inputs,
    const uint8_t* quantized_input, const int8_t* packed_weights,
    const float* output_scales, const int32_t* zero_point_corrections,
    const float* biases, ActivationFunction activation, float out_inverse_scale,
    float out_zero_point, uint8_t* quantized_output) {
  switch (activation) {
    case ACTIVATION_NONE:
      GemmEpilogueAvx512Impl<ACTIVATION_NONE, true>(
          row_begin, row_end, outputs, inputs, quantized_input, packed_weights,
          output_scales, zero_point_corrections, biases, activation, nullptr,
          out_inverse_scale, out_zero_point, quantized_output);
      break;
    case ACTIVATION_RELU:
      GemmEpilogueAvx512Impl<ACTIVATION_RELU, true>(
          row_begin, row_end, outputs, inputs, quantized_input, packed_weights,
          output_scales, zero_point_corrections, biases, activation, nullptr,
          out_inverse_scale, out_zero_point, quantized_output);
      break;
    case ACTIVATION_RELU_2:
      GemmEpilogueAvx512Impl<ACTIVATION_RELU_2, true>(
          row_begin, row_end, outputs, inputs, quantized_input, packed_weights,
          output_scales, zero_point_corrections, biases, activation, nullptr,
          out_inverse_scale, out_zero_point, quantized_output);
      break;
    case ACTIVATION_MISH:
      GemmEpilogueAvx512Impl<ACTIVATION_MISH, true>(
          row_begin, row_end, outputs, inputs, quantized_input, packed_weights,
          output_scales, zero_point_corrections, biases, activation, nullptr,
          out_inverse_scale, out_zero_point, quantized_output);
      break;
    case ACTIVATION_SELU:
      GemmEpilogueAvx512Impl<ACTIVATION_SELU, true>(
          row_begin, row_end, outputs, inputs, quantized_input, packed_weights,
          output_scales, zero_point_corrections, biases, activation, nullptr,
          out_inverse_scale, out_zero_point, quantized_output);
      break;
    case ACTIVATION_SWISH:
      GemmEpilogueAvx512Impl<ACTIVATION_SWISH, true>(
          row_begin, row_end, outputs, inputs, quantized_input, packed_weights,
          output_scales, zero_point_corrections, biases, activation, nullptr,
          out_inverse_scale, out_zero_point, quantized_output);
      break;
    default:
      GemmEpilogueAvx512Impl<ACTIVATION_DEFAULT, true>(
          row_begin, row_end, outputs, inputs, quantized_input, packed_weights,
          output_scales, zero_point_corrections, biases, activation, nullptr,
          out_inverse_scale, out_zero_point, quantized_output);
      break;
  }
}

void LayerNorm2DWithSkipAndQuantizeAvx512(
    size_t rows, size_t channels, float* data, float alpha, const float* skip,
    const float* gammas, const float* betas, float epsilon,
    uint8_t* quantized_out, float inverse_scale, float zero_point,
    uint8_t* dyn_quantized_out, float* dyn_scales, float* dyn_mins) {
  const __m512 alpha_vec = _mm512_set1_ps(alpha);
  const __m512 inv_scale_vec = _mm512_set1_ps(inverse_scale);
  const __m512 zp_vec = _mm512_set1_ps(zero_point);
  const float inv_channels = 1.0f / static_cast<float>(channels);

  if (channels == 256) {
    // 256 floats fit exactly in 16 ZMM registers -> single memory pass.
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

      if (dyn_quantized_out != nullptr) {
        uint8_t* q_row = quantized_out ? (quantized_out + row_idx * 256) : nullptr;
        uint8_t* dq_row = dyn_quantized_out + row_idx * 256;
        __m512 min_vec = _mm512_set1_ps(1e30f);
        __m512 max_vec = _mm512_set1_ps(-1e30f);
        for (size_t k = 0; k < 16; ++k) {
          const size_t offset = k * 16;
          __m512 norm = _mm512_mul_ps(regs[k], inv_std_vec);
          __m512 out = _mm512_fmadd_ps(norm, _mm512_loadu_ps(gammas + offset),
                                       _mm512_loadu_ps(betas + offset));
          regs[k] = out;
          _mm512_storeu_ps(row + offset, out);
          if (q_row)
            QuantizeStore16Static(q_row + offset, out, inv_scale_vec, zp_vec);
          min_vec = _mm512_min_ps(min_vec, out);
          max_vec = _mm512_max_ps(max_vec, out);
        }
        const float min_val = _mm512_reduce_min_ps(min_vec);
        const float max_val = _mm512_reduce_max_ps(max_vec);
        const float range = max_val - min_val;
        const float dyn_scale =
            (range > 1e-12f) ? (range * (1.0f / 255.0f)) : 0.0f;
        const float dyn_inv = (range > 1e-12f) ? (255.0f / range) : 0.0f;
        dyn_scales[row_idx] = dyn_scale;
        dyn_mins[row_idx] = min_val;
        const __m512 dyn_inv_vec = _mm512_set1_ps(dyn_inv);
        const __m512 dyn_offset_vec = _mm512_set1_ps(-min_val * dyn_inv);
        for (size_t k = 0; k < 16; ++k) {
          QuantizeStore16(dq_row + k * 16, regs[k], dyn_inv_vec,
                          dyn_offset_vec);
        }
      } else if (quantized_out != nullptr) {
        uint8_t* q_row = quantized_out + row_idx * 256;
        for (size_t k = 0; k < 16; ++k) {
          const size_t offset = k * 16;
          __m512 norm = _mm512_mul_ps(regs[k], inv_std_vec);
          __m512 out = _mm512_fmadd_ps(norm, _mm512_loadu_ps(gammas + offset),
                                       _mm512_loadu_ps(betas + offset));
          _mm512_storeu_ps(row + offset, out);
          QuantizeStore16Static(q_row + offset, out, inv_scale_vec, zp_vec);
        }
      } else {
        for (size_t k = 0; k < 16; ++k) {
          const size_t offset = k * 16;
          __m512 norm = _mm512_mul_ps(regs[k], inv_std_vec);
          __m512 out = _mm512_fmadd_ps(norm, _mm512_loadu_ps(gammas + offset),
                                       _mm512_loadu_ps(betas + offset));
          _mm512_storeu_ps(row + offset, out);
        }
      }
    }
    return;
  }

  // General AVX-512 path for arbitrary channel counts.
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

    uint8_t* q_row =
        quantized_out ? (quantized_out + row_idx * channels) : nullptr;
    channel = 0;
    for (; channel + 16 <= channels; channel += 16) {
      __m512 d = _mm512_sub_ps(_mm512_loadu_ps(row + channel), mean_vec);
      __m512 out = _mm512_fmadd_ps(_mm512_mul_ps(d, inv_std_vec),
                                   _mm512_loadu_ps(gammas + channel),
                                   _mm512_loadu_ps(betas + channel));
      _mm512_storeu_ps(row + channel, out);
      if (q_row)
        QuantizeStore16Static(q_row + channel, out, inv_scale_vec, zp_vec);
    }
    if (rem_channels) {
      __m512 d = _mm512_sub_ps(_mm512_maskz_loadu_ps(rem_mask, row + channel),
                               mean_vec);
      __m512 out =
          _mm512_fmadd_ps(_mm512_mul_ps(d, inv_std_vec),
                          _mm512_maskz_loadu_ps(rem_mask, gammas + channel),
                          _mm512_maskz_loadu_ps(rem_mask, betas + channel));
      _mm512_mask_storeu_ps(row + channel, rem_mask, out);
      if (q_row) {
        QuantizeStoreMaskedStatic(q_row + channel, rem_mask, out, inv_scale_vec,
                                  zp_vec);
      }
    }
  }
}

void LayerNormAndDynamicQuantizeAvx512(size_t rows, size_t channels,
                                       size_t quant_group_size,
                                       const float* input, const float* gammas,
                                       const float* betas, float epsilon,
                                       uint8_t* q_out, float* group_scales,
                                       float* group_mins) {
  const float inv_channels = 1.0f / static_cast<float>(channels);

  if (channels == 256 && quant_group_size == 256) {
    // 256 floats fit in 16 ZMM registers -> 1 pass, zero FP32 writeback.
    for (size_t row_idx = 0; row_idx < rows; ++row_idx) {
      const float* row = input + row_idx * 256;
      __m512 regs[16];
      __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
      __m512 s2 = _mm512_setzero_ps(), s3 = _mm512_setzero_ps();
      for (size_t k = 0; k < 16; k += 4) {
        regs[k + 0] = _mm512_loadu_ps(row + (k + 0) * 16);
        regs[k + 1] = _mm512_loadu_ps(row + (k + 1) * 16);
        regs[k + 2] = _mm512_loadu_ps(row + (k + 2) * 16);
        regs[k + 3] = _mm512_loadu_ps(row + (k + 3) * 16);
        s0 = _mm512_add_ps(s0, regs[k + 0]);
        s1 = _mm512_add_ps(s1, regs[k + 1]);
        s2 = _mm512_add_ps(s2, regs[k + 2]);
        s3 = _mm512_add_ps(s3, regs[k + 3]);
      }
      const float mean = _mm512_reduce_add_ps(_mm512_add_ps(
                             _mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3))) *
                         inv_channels;
      const __m512 mean_vec = _mm512_set1_ps(mean);
      __m512 var0 = _mm512_setzero_ps(), var1 = _mm512_setzero_ps();
      __m512 var2 = _mm512_setzero_ps(), var3 = _mm512_setzero_ps();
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

      __m512 min_vec = _mm512_set1_ps(1e30f);
      __m512 max_vec = _mm512_set1_ps(-1e30f);
      for (size_t k = 0; k < 16; ++k) {
        const size_t offset = k * 16;
        regs[k] = _mm512_fmadd_ps(_mm512_mul_ps(regs[k], inv_std_vec),
                                  _mm512_loadu_ps(gammas + offset),
                                  _mm512_loadu_ps(betas + offset));
        min_vec = _mm512_min_ps(min_vec, regs[k]);
        max_vec = _mm512_max_ps(max_vec, regs[k]);
      }
      const float min_val = _mm512_reduce_min_ps(min_vec);
      const float max_val = _mm512_reduce_max_ps(max_vec);
      const float range = max_val - min_val;
      const float scale = (range > 1e-12f) ? (range * (1.0f / 255.0f)) : 0.0f;
      const float inv_scale = (range > 1e-12f) ? (255.0f / range) : 0.0f;
      group_scales[row_idx] = scale;
      group_mins[row_idx] = min_val;
      const __m512 inv_vec = _mm512_set1_ps(inv_scale);
      const __m512 offset_vec = _mm512_set1_ps(-min_val * inv_scale);
      uint8_t* q_row = q_out + row_idx * 256;
      for (size_t k = 0; k < 16; ++k) {
        QuantizeStore16(q_row + k * 16, regs[k], inv_vec, offset_vec);
      }
    }
    return;
  }

  const size_t num_groups = channels / quant_group_size;
  const size_t rem_channels = channels & 15;
  const __mmask16 rem_mask =
      rem_channels ? static_cast<__mmask16>((1u << rem_channels) - 1u) : 0u;
  const size_t rem_g = quant_group_size & 15;
  const __mmask16 rem_g_mask =
      rem_g ? static_cast<__mmask16>((1u << rem_g) - 1u) : 0u;

  for (size_t row_idx = 0; row_idx < rows; ++row_idx) {
    const float* row = input + row_idx * channels;
    __m512 sum0 = _mm512_setzero_ps(), sum1 = _mm512_setzero_ps();
    size_t channel = 0;
    for (; channel + 32 <= channels; channel += 32) {
      sum0 = _mm512_add_ps(sum0, _mm512_loadu_ps(row + channel));
      sum1 = _mm512_add_ps(sum1, _mm512_loadu_ps(row + channel + 16));
    }
    for (; channel + 16 <= channels; channel += 16) {
      sum0 = _mm512_add_ps(sum0, _mm512_loadu_ps(row + channel));
    }
    if (rem_channels) {
      sum0 = _mm512_mask_add_ps(sum0, rem_mask, sum0,
                                _mm512_maskz_loadu_ps(rem_mask, row + channel));
    }
    const float mean =
        _mm512_reduce_add_ps(_mm512_add_ps(sum0, sum1)) * inv_channels;
    const __m512 mean_vec = _mm512_set1_ps(mean);

    __m512 var0 = _mm512_setzero_ps(), var1 = _mm512_setzero_ps();
    channel = 0;
    for (; channel + 32 <= channels; channel += 32) {
      const __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(row + channel), mean_vec);
      const __m512 d1 =
          _mm512_sub_ps(_mm512_loadu_ps(row + channel + 16), mean_vec);
      var0 = _mm512_fmadd_ps(d0, d0, var0);
      var1 = _mm512_fmadd_ps(d1, d1, var1);
    }
    for (; channel + 16 <= channels; channel += 16) {
      const __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(row + channel), mean_vec);
      var0 = _mm512_fmadd_ps(d0, d0, var0);
    }
    if (rem_channels) {
      const __m512 d0 = _mm512_sub_ps(
          _mm512_maskz_loadu_ps(rem_mask, row + channel), mean_vec);
      var0 = _mm512_mask3_fmadd_ps(d0, d0, var0, rem_mask);
    }
    const float variance =
        _mm512_reduce_add_ps(_mm512_add_ps(var0, var1)) * inv_channels;
    const float inv_std = _mm_cvtss_f32(_mm_div_ss(
        _mm_set_ss(1.0f), _mm_sqrt_ss(_mm_set_ss(variance + epsilon))));
    const __m512 inv_std_vec = _mm512_set1_ps(inv_std);

    for (size_t group = 0; group < num_groups; ++group) {
      const size_t base_channel = group * quant_group_size;
      const float* row_group = row + base_channel;
      const float* gamma_group = gammas + base_channel;
      const float* beta_group = betas + base_channel;
      uint8_t* q_group = q_out + (row_idx * num_groups + group) * quant_group_size;

      if (quant_group_size == 256) {
        __m512 regs[16];
        __m512 min_vec = _mm512_set1_ps(1e30f);
        __m512 max_vec = _mm512_set1_ps(-1e30f);
        for (size_t k = 0; k < 16; ++k) {
          const size_t offset = k * 16;
          const __m512 d =
              _mm512_sub_ps(_mm512_loadu_ps(row_group + offset), mean_vec);
          const __m512 out =
              _mm512_fmadd_ps(_mm512_mul_ps(d, inv_std_vec),
                              _mm512_loadu_ps(gamma_group + offset),
                              _mm512_loadu_ps(beta_group + offset));
          regs[k] = out;
          min_vec = _mm512_min_ps(min_vec, out);
          max_vec = _mm512_max_ps(max_vec, out);
        }
        const float min_val = _mm512_reduce_min_ps(min_vec);
        const float max_val = _mm512_reduce_max_ps(max_vec);
        const float range = max_val - min_val;
        const float scale = (range > 1e-12f) ? (range * (1.0f / 255.0f)) : 0.0f;
        const float inv_scale = (range > 1e-12f) ? (255.0f / range) : 0.0f;
        group_scales[row_idx * num_groups + group] = scale;
        group_mins[row_idx * num_groups + group] = min_val;
        const __m512 inv_vec = _mm512_set1_ps(inv_scale);
        const __m512 offset_vec = _mm512_set1_ps(-min_val * inv_scale);
        for (size_t k = 0; k < 16; ++k) {
          QuantizeStore16(q_group + k * 16, regs[k], inv_vec, offset_vec);
        }
      } else {
        __m512 min_vec = _mm512_set1_ps(1e30f);
        __m512 max_vec = _mm512_set1_ps(-1e30f);
        size_t j = 0;
        for (; j + 16 <= quant_group_size; j += 16) {
          const __m512 d =
              _mm512_sub_ps(_mm512_loadu_ps(row_group + j), mean_vec);
          const __m512 out = _mm512_fmadd_ps(_mm512_mul_ps(d, inv_std_vec),
                                             _mm512_loadu_ps(gamma_group + j),
                                             _mm512_loadu_ps(beta_group + j));
          min_vec = _mm512_min_ps(min_vec, out);
          max_vec = _mm512_max_ps(max_vec, out);
        }
        if (rem_g) {
          const __m512 d = _mm512_sub_ps(
              _mm512_maskz_loadu_ps(rem_g_mask, row_group + j), mean_vec);
          const __m512 out = _mm512_fmadd_ps(
              _mm512_mul_ps(d, inv_std_vec),
              _mm512_maskz_loadu_ps(rem_g_mask, gamma_group + j),
              _mm512_maskz_loadu_ps(rem_g_mask, beta_group + j));
          min_vec = _mm512_mask_min_ps(min_vec, rem_g_mask, min_vec, out);
          max_vec = _mm512_mask_max_ps(max_vec, rem_g_mask, max_vec, out);
        }
        const float min_val = _mm512_reduce_min_ps(min_vec);
        const float max_val = _mm512_reduce_max_ps(max_vec);
        const float range = max_val - min_val;
        const float scale = (range > 1e-12f) ? (range * (1.0f / 255.0f)) : 0.0f;
        const float inv_scale = (range > 1e-12f) ? (255.0f / range) : 0.0f;
        group_scales[row_idx * num_groups + group] = scale;
        group_mins[row_idx * num_groups + group] = min_val;
        const __m512 inv_vec = _mm512_set1_ps(inv_scale);
        const __m512 offset_vec = _mm512_set1_ps(-min_val * inv_scale);
        j = 0;
        for (; j + 16 <= quant_group_size; j += 16) {
          const __m512 d =
              _mm512_sub_ps(_mm512_loadu_ps(row_group + j), mean_vec);
          const __m512 out = _mm512_fmadd_ps(_mm512_mul_ps(d, inv_std_vec),
                                             _mm512_loadu_ps(gamma_group + j),
                                             _mm512_loadu_ps(beta_group + j));
          QuantizeStore16(q_group + j, out, inv_vec, offset_vec);
        }
        if (rem_g) {
          const __m512 d = _mm512_sub_ps(
              _mm512_maskz_loadu_ps(rem_g_mask, row_group + j), mean_vec);
          const __m512 out = _mm512_fmadd_ps(
              _mm512_mul_ps(d, inv_std_vec),
              _mm512_maskz_loadu_ps(rem_g_mask, gamma_group + j),
              _mm512_maskz_loadu_ps(rem_g_mask, beta_group + j));
          QuantizeStoreMasked(q_group + j, rem_g_mask, out, inv_vec,
                              offset_vec);
        }
      }
    }
  }
}

void QuantizeDynamicRowsAvx512(size_t rows, size_t inputs, const float* input,
                               uint8_t* q_out, float* row_scales,
                               float* row_mins) {
  if (inputs == 0) return;
  const size_t rem = inputs & 15;
  const __mmask16 rem_mask =
      rem ? static_cast<__mmask16>((1u << rem) - 1u) : 0u;

  for (size_t row_idx = 0; row_idx < rows; ++row_idx) {
    const float* row = input + row_idx * inputs;
    uint8_t* q_row = q_out + row_idx * inputs;

    if (inputs == 256) {
      __m512 regs[16];
      __m512 mn0 = _mm512_loadu_ps(row + 0);
      __m512 mx0 = mn0;
      regs[0] = mn0;
      for (size_t k = 1; k < 16; ++k) {
        regs[k] = _mm512_loadu_ps(row + k * 16);
        mn0 = _mm512_min_ps(mn0, regs[k]);
        mx0 = _mm512_max_ps(mx0, regs[k]);
      }
      const float min_val = _mm512_reduce_min_ps(mn0);
      const float max_val = _mm512_reduce_max_ps(mx0);
      const float range = max_val - min_val;
      const float scale = (range > 1e-12f) ? (range * (1.0f / 255.0f)) : 0.0f;
      const float inv_scale = (range > 1e-12f) ? (255.0f / range) : 0.0f;
      row_scales[row_idx] = scale;
      row_mins[row_idx] = min_val;
      const __m512 inv_vec = _mm512_set1_ps(inv_scale);
      const __m512 offset_vec = _mm512_set1_ps(-min_val * inv_scale);
      for (size_t k = 0; k < 16; ++k) {
        QuantizeStore16(q_row + k * 16, regs[k], inv_vec, offset_vec);
      }
      continue;
    }

    if (inputs == 192) {
      __m512 regs[12];
      __m512 mn0 = _mm512_loadu_ps(row + 0);
      __m512 mx0 = mn0;
      regs[0] = mn0;
      for (size_t k = 1; k < 12; ++k) {
        regs[k] = _mm512_loadu_ps(row + k * 16);
        mn0 = _mm512_min_ps(mn0, regs[k]);
        mx0 = _mm512_max_ps(mx0, regs[k]);
      }
      const float min_val = _mm512_reduce_min_ps(mn0);
      const float max_val = _mm512_reduce_max_ps(mx0);
      const float range = max_val - min_val;
      const float scale = (range > 1e-12f) ? (range * (1.0f / 255.0f)) : 0.0f;
      const float inv_scale = (range > 1e-12f) ? (255.0f / range) : 0.0f;
      row_scales[row_idx] = scale;
      row_mins[row_idx] = min_val;
      const __m512 inv_vec = _mm512_set1_ps(inv_scale);
      const __m512 offset_vec = _mm512_set1_ps(-min_val * inv_scale);
      for (size_t k = 0; k < 12; ++k) {
        QuantizeStore16(q_row + k * 16, regs[k], inv_vec, offset_vec);
      }
      continue;
    }

    __m512 mn0 = _mm512_set1_ps(row[0]);
    __m512 mx0 = mn0;
    size_t col = 0;
    for (; col + 16 <= inputs; col += 16) {
      __m512 v = _mm512_loadu_ps(row + col);
      mn0 = _mm512_min_ps(mn0, v);
      mx0 = _mm512_max_ps(mx0, v);
    }
    if (rem) {
      __m512 v = _mm512_mask_loadu_ps(mn0, rem_mask, row + col);
      mn0 = _mm512_min_ps(mn0, v);
      mx0 = _mm512_max_ps(mx0, v);
    }
    const float min_val = _mm512_reduce_min_ps(mn0);
    const float max_val = _mm512_reduce_max_ps(mx0);
    const float range = max_val - min_val;
    const float scale = (range > 1e-12f) ? (range * (1.0f / 255.0f)) : 0.0f;
    const float inv_scale = (range > 1e-12f) ? (255.0f / range) : 0.0f;
    row_scales[row_idx] = scale;
    row_mins[row_idx] = min_val;

    const __m512 inv_vec = _mm512_set1_ps(inv_scale);
    const __m512 offset_vec = _mm512_set1_ps(-min_val * inv_scale);
    col = 0;
    for (; col + 16 <= inputs; col += 16) {
      QuantizeStore16(q_row + col, _mm512_loadu_ps(row + col), inv_vec,
                      offset_vec);
    }
    if (rem) {
      QuantizeStoreMasked(q_row + col, rem_mask,
                          _mm512_maskz_loadu_ps(rem_mask, row + col), inv_vec,
                          offset_vec);
    }
  }
}

namespace {

template <ActivationFunction Act>
void GemmDynamicEpilogueAvx512Impl(
    size_t row_begin, size_t row_end, size_t n_block_begin, size_t n_block_end,
    size_t outputs, size_t inputs, const uint8_t* quantized_input,
    const float* row_scales, const float* row_mins,
    const int8_t* packed_weights, const float* weight_scales,
    const float* weight_sum_scaled, const float* biases,
    ActivationFunction runtime_activation, float* output) {
  const size_t k_full = inputs / 4;
  const size_t k_rem = inputs & 3;
  const size_t k_groups = (inputs + 3) / 4;
  const size_t weights_block_stride = k_groups * 128;

  constexpr size_t kMc = 64;
  constexpr size_t kNBlockChunk = 4;

  for (size_t block_base = n_block_begin; block_base < n_block_end;
       block_base += kNBlockChunk) {
    const size_t block_end = MinSize(n_block_end, block_base + kNBlockChunk);
    for (size_t row_tile = row_begin; row_tile < row_end; row_tile += kMc) {
      const size_t row_tile_end = MinSize(row_end, row_tile + kMc);
      for (size_t row = row_tile; row < row_tile_end; row += 8) {
        const size_t row_count = MinSize(8, row_tile_end - row);
        for (size_t n_block = block_base; n_block < block_end; ++n_block) {
          const size_t n_offset = n_block * kNr;
          const size_t n_remaining = outputs - n_offset;
          const bool full_n = (n_remaining >= kNr);
          const __mmask16 mask0 =
              full_n ? 0xFFFF
                     : static_cast<__mmask16>(n_remaining >= 16
                                                  ? 0xFFFF
                                                  : ((1u << n_remaining) - 1u));
          const __mmask16 mask1 =
              full_n ? 0xFFFF
                     : static_cast<__mmask16>(
                           n_remaining > 16 ? ((1u << (n_remaining - 16)) - 1u)
                                            : 0u);

          const __m512 weight_scale0 =
              full_n ? _mm512_loadu_ps(weight_scales + n_offset)
                     : _mm512_maskz_loadu_ps(mask0, weight_scales + n_offset);
          const __m512 weight_scale1 =
              full_n
                  ? _mm512_loadu_ps(weight_scales + n_offset + 16)
                  : _mm512_maskz_loadu_ps(mask1, weight_scales + n_offset + 16);
          const __m512 weight_sum0 =
              full_n
                  ? _mm512_loadu_ps(weight_sum_scaled + n_offset)
                  : _mm512_maskz_loadu_ps(mask0, weight_sum_scaled + n_offset);
          const __m512 weight_sum1 =
              full_n ? _mm512_loadu_ps(weight_sum_scaled + n_offset + 16)
                     : _mm512_maskz_loadu_ps(mask1,
                                             weight_sum_scaled + n_offset + 16);
          const __m512 bias0 =
              biases
                  ? (full_n ? _mm512_loadu_ps(biases + n_offset)
                            : _mm512_maskz_loadu_ps(mask0, biases + n_offset))
                  : _mm512_setzero_ps();
          const __m512 bias1 =
              biases
                  ? (full_n
                         ? _mm512_loadu_ps(biases + n_offset + 16)
                         : _mm512_maskz_loadu_ps(mask1, biases + n_offset + 16))
                  : _mm512_setzero_ps();

          const int8_t* weights_ptr =
              packed_weights + n_block * weights_block_stride;
          __m512i acc[8][2];
          for (size_t r = 0; r < row_count; ++r) {
            acc[r][0] = _mm512_setzero_si512();
            acc[r][1] = _mm512_setzero_si512();
          }

          if (row_count == 8) {
            Microkernel8x32Accum(quantized_input + row * inputs, inputs,
                                 weights_ptr, k_full, k_rem, acc);
          } else {
            for (size_t k_group = 0; k_group < k_full; ++k_group) {
              const __m512i b0 = _mm512_load_si512(weights_ptr);
              const __m512i b1 = _mm512_load_si512(weights_ptr + 64);
              const size_t offset = k_group * 4;
              for (size_t r = 0; r < row_count; ++r) {
                const __m512i av = _mm512_set1_epi32(
                    LoadU32(quantized_input + (row + r) * inputs + offset));
                acc[r][0] = _mm512_dpbusd_epi32(acc[r][0], av, b0);
                acc[r][1] = _mm512_dpbusd_epi32(acc[r][1], av, b1);
              }
              weights_ptr += 128;
            }
            if (k_rem > 0) {
              const __m512i b0 = _mm512_load_si512(weights_ptr);
              const __m512i b1 = _mm512_load_si512(weights_ptr + 64);
              const size_t offset = k_full * 4;
              for (size_t r = 0; r < row_count; ++r) {
                const __m512i av = _mm512_set1_epi32(LoadTailU32(
                    quantized_input + (row + r) * inputs + offset, k_rem));
                acc[r][0] = _mm512_dpbusd_epi32(acc[r][0], av, b0);
                acc[r][1] = _mm512_dpbusd_epi32(acc[r][1], av, b1);
              }
            }
          }

          for (size_t r = 0; r < row_count; ++r) {
            const __m512 row_scale_vec = _mm512_set1_ps(row_scales[row + r]);
            const __m512 row_min_vec = _mm512_set1_ps(row_mins[row + r]);
            __m512 v0 =
                _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc[r][0]),
                                _mm512_mul_ps(row_scale_vec, weight_scale0),
                                _mm512_fmadd_ps(row_min_vec, weight_sum0,
                                                bias0));
            __m512 v1 =
                _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc[r][1]),
                                _mm512_mul_ps(row_scale_vec, weight_scale1),
                                _mm512_fmadd_ps(row_min_vec, weight_sum1,
                                                bias1));
            v0 = ApplyActivationStatic<Act>(v0, runtime_activation);
            v1 = ApplyActivationStatic<Act>(v1, runtime_activation);
            float* destination = output + (row + r) * outputs + n_offset;
            if (full_n) {
              _mm512_storeu_ps(destination, v0);
              _mm512_storeu_ps(destination + 16, v1);
            } else {
              _mm512_mask_storeu_ps(destination, mask0, v0);
              if (mask1) _mm512_mask_storeu_ps(destination + 16, mask1, v1);
            }
          }
        }
      }
    }
  }
}

// Specialized zero-spill 8x48 residual block path for `channels % 48 == 0`
// (e.g. T79 C=192).
template <ActivationFunction Act>
void ResidualBlockBoardsAvx512Nr48Impl(
    size_t num_boards, size_t channels, float* boards_io,
    const int8_t* conv1_packed_weights, const float* conv1_output_scales,
    const int32_t* conv1_zero_point_corrections, const float* conv1_biases,
    float conv1_inverse_scale, uint8_t conv1_zero_point,
    const int8_t* conv2_packed_weights, const float* conv2_output_scales,
    const int32_t* conv2_zero_point_corrections, const float* conv2_biases,
    float conv2_inverse_scale, uint8_t conv2_zero_point,
    ActivationFunction runtime_activation, const ResidualSeParams& se,
    const Conv3x3ScratchView& scratch) {
  constexpr size_t kNr48 = 48;
  const size_t channel_groups = channels / 4;
  const size_t padded_channels = channels;
  const size_t n_blocks = channels / kNr48;
  const size_t tap_stride = channel_groups * 192;
  const size_t io_board_stride = kSquares * channels;

  uint8_t* pad1 = scratch.pad1;
  uint8_t* pad2 = scratch.pad2;
  const __m512 conv2_inv_vec = _mm512_set1_ps(conv2_inverse_scale);
  const __m512 conv2_zp_vec =
      _mm512_set1_ps(static_cast<float>(conv2_zero_point));

  for (size_t board = 0; board < num_boards; ++board) {
    float* board_io = boards_io + board * io_board_stride;

    QuantizeBoardToPad(channels, padded_channels, board_io, conv1_inverse_scale,
                       conv1_zero_point, pad1);
    FillPadBorder(pad2, padded_channels, conv2_zero_point);

    // Conv1 with fused bias, activation, and requantization into pad2.
    for (size_t n_block = 0; n_block < n_blocks; ++n_block) {
      const size_t n_offset = n_block * kNr48;
      const __m512i zp0 =
          _mm512_loadu_si512(conv1_zero_point_corrections + n_offset);
      const __m512i zp1 =
          _mm512_loadu_si512(conv1_zero_point_corrections + n_offset + 16);
      const __m512i zp2 =
          _mm512_loadu_si512(conv1_zero_point_corrections + n_offset + 32);
      const __m512 s0 = _mm512_loadu_ps(conv1_output_scales + n_offset);
      const __m512 s1 = _mm512_loadu_ps(conv1_output_scales + n_offset + 16);
      const __m512 s2 = _mm512_loadu_ps(conv1_output_scales + n_offset + 32);
      const __m512 b0 = _mm512_loadu_ps(conv1_biases + n_offset);
      const __m512 b1 = _mm512_loadu_ps(conv1_biases + n_offset + 16);
      const __m512 b2 = _mm512_loadu_ps(conv1_biases + n_offset + 32);

      const int8_t* weights_block =
          conv1_packed_weights + n_block * 9 * tap_stride;

      for (size_t y = 0; y < kBoardSize; ++y) {
        __m512i acc[8][3];
        Microkernel8x48Conv3x3(pad1 + y * kPadSize * padded_channels,
                               padded_channels, weights_block, channel_groups,
                               acc);

        uint8_t* destination_row =
            pad2 + ((y + 1) * kPadSize + 1) * padded_channels + n_offset;
        for (size_t x = 0; x < kBoardSize; ++x) {
          __m512 v0 = _mm512_fmadd_ps(
              _mm512_cvtepi32_ps(_mm512_sub_epi32(acc[x][0], zp0)), s0, b0);
          __m512 v1 = _mm512_fmadd_ps(
              _mm512_cvtepi32_ps(_mm512_sub_epi32(acc[x][1], zp1)), s1, b1);
          __m512 v2 = _mm512_fmadd_ps(
              _mm512_cvtepi32_ps(_mm512_sub_epi32(acc[x][2], zp2)), s2, b2);
          if constexpr (Act == ACTIVATION_MISH) {
            Mish3xPsAvx512(v0, v1, v2);
          } else {
            v0 = ApplyActivationStatic<Act>(v0, runtime_activation);
            v1 = ApplyActivationStatic<Act>(v1, runtime_activation);
            v2 = ApplyActivationStatic<Act>(v2, runtime_activation);
          }
          uint8_t* destination = destination_row + x * padded_channels;
          QuantizeStore16Static(destination, v0, conv2_inv_vec, conv2_zp_vec);
          QuantizeStore16Static(destination + 16, v1, conv2_inv_vec,
                                conv2_zp_vec);
          QuantizeStore16Static(destination + 32, v2, conv2_inv_vec,
                                conv2_zp_vec);
        }
      }
    }

    // Conv2 with optional fused global average pooling and SE unit.
    if (se.has_se) {
      float* conv2_output = scratch.conv2_output;
      float* avg_pool = scratch.avg_pool;
      const __m512 inv64 = _mm512_set1_ps(1.0f / 64.0f);

      for (size_t n_block = 0; n_block < n_blocks; ++n_block) {
        const size_t n_offset = n_block * kNr48;
        const __m512i zp0 =
            _mm512_loadu_si512(conv2_zero_point_corrections + n_offset);
        const __m512i zp1 =
            _mm512_loadu_si512(conv2_zero_point_corrections + n_offset + 16);
        const __m512i zp2 =
            _mm512_loadu_si512(conv2_zero_point_corrections + n_offset + 32);
        const __m512 s0 = _mm512_loadu_ps(conv2_output_scales + n_offset);
        const __m512 s1 = _mm512_loadu_ps(conv2_output_scales + n_offset + 16);
        const __m512 s2 = _mm512_loadu_ps(conv2_output_scales + n_offset + 32);
        const __m512 b0 = _mm512_loadu_ps(conv2_biases + n_offset);
        const __m512 b1 = _mm512_loadu_ps(conv2_biases + n_offset + 16);
        const __m512 b2 = _mm512_loadu_ps(conv2_biases + n_offset + 32);

        const int8_t* weights_block =
            conv2_packed_weights + n_block * 9 * tap_stride;
        __m512 pool0 = _mm512_setzero_ps();
        __m512 pool1 = _mm512_setzero_ps();
        __m512 pool2 = _mm512_setzero_ps();

        for (size_t y = 0; y < kBoardSize; ++y) {
          __m512i acc[8][3];
          Microkernel8x48Conv3x3(pad2 + y * kPadSize * padded_channels,
                                 padded_channels, weights_block, channel_groups,
                                 acc);

          for (size_t x = 0; x < kBoardSize; ++x) {
            __m512 v0 = _mm512_fmadd_ps(
                _mm512_cvtepi32_ps(_mm512_sub_epi32(acc[x][0], zp0)), s0, b0);
            __m512 v1 = _mm512_fmadd_ps(
                _mm512_cvtepi32_ps(_mm512_sub_epi32(acc[x][1], zp1)), s1, b1);
            __m512 v2 = _mm512_fmadd_ps(
                _mm512_cvtepi32_ps(_mm512_sub_epi32(acc[x][2], zp2)), s2, b2);
            float* destination =
                conv2_output + (y * kBoardSize + x) * channels + n_offset;
            _mm512_storeu_ps(destination, v0);
            _mm512_storeu_ps(destination + 16, v1);
            _mm512_storeu_ps(destination + 32, v2);
            pool0 = _mm512_add_ps(pool0, v0);
            pool1 = _mm512_add_ps(pool1, v1);
            pool2 = _mm512_add_ps(pool2, v2);
          }
        }

        _mm512_storeu_ps(avg_pool + n_offset, _mm512_mul_ps(pool0, inv64));
        _mm512_storeu_ps(avg_pool + n_offset + 16, _mm512_mul_ps(pool1, inv64));
        _mm512_storeu_ps(avg_pool + n_offset + 32, _mm512_mul_ps(pool2, inv64));
      }

      ComputeSeFcAvx512<Act>(channels, se, runtime_activation, scratch);

      const float* gamma = scratch.se_fc2;
      const float* beta = scratch.se_fc2 + channels;
      for (size_t square = 0; square < kSquares; ++square) {
        const float* in_row = conv2_output + square * channels;
        float* io_row = board_io + square * channels;
        for (size_t channel = 0; channel < channels; channel += 48) {
          __m512 v0 = _mm512_fmadd_ps(
              _mm512_loadu_ps(gamma + channel + 0),
              _mm512_loadu_ps(in_row + channel + 0),
              _mm512_add_ps(_mm512_loadu_ps(io_row + channel + 0),
                            _mm512_loadu_ps(beta + channel + 0)));
          __m512 v1 = _mm512_fmadd_ps(
              _mm512_loadu_ps(gamma + channel + 16),
              _mm512_loadu_ps(in_row + channel + 16),
              _mm512_add_ps(_mm512_loadu_ps(io_row + channel + 16),
                            _mm512_loadu_ps(beta + channel + 16)));
          __m512 v2 = _mm512_fmadd_ps(
              _mm512_loadu_ps(gamma + channel + 32),
              _mm512_loadu_ps(in_row + channel + 32),
              _mm512_add_ps(_mm512_loadu_ps(io_row + channel + 32),
                            _mm512_loadu_ps(beta + channel + 32)));
          if constexpr (Act == ACTIVATION_MISH) {
            Mish3xPsAvx512(v0, v1, v2);
          } else {
            v0 = ApplyActivationStatic<Act>(v0, runtime_activation);
            v1 = ApplyActivationStatic<Act>(v1, runtime_activation);
            v2 = ApplyActivationStatic<Act>(v2, runtime_activation);
          }
          _mm512_storeu_ps(io_row + channel + 0, v0);
          _mm512_storeu_ps(io_row + channel + 16, v1);
          _mm512_storeu_ps(io_row + channel + 32, v2);
        }
      }
    } else {
      for (size_t n_block = 0; n_block < n_blocks; ++n_block) {
        const size_t n_offset = n_block * kNr48;
        const __m512i zp0 =
            _mm512_loadu_si512(conv2_zero_point_corrections + n_offset);
        const __m512i zp1 =
            _mm512_loadu_si512(conv2_zero_point_corrections + n_offset + 16);
        const __m512i zp2 =
            _mm512_loadu_si512(conv2_zero_point_corrections + n_offset + 32);
        const __m512 s0 = _mm512_loadu_ps(conv2_output_scales + n_offset);
        const __m512 s1 = _mm512_loadu_ps(conv2_output_scales + n_offset + 16);
        const __m512 s2 = _mm512_loadu_ps(conv2_output_scales + n_offset + 32);
        const __m512 b0 = _mm512_loadu_ps(conv2_biases + n_offset);
        const __m512 b1 = _mm512_loadu_ps(conv2_biases + n_offset + 16);
        const __m512 b2 = _mm512_loadu_ps(conv2_biases + n_offset + 32);

        const int8_t* weights_block =
            conv2_packed_weights + n_block * 9 * tap_stride;

        for (size_t y = 0; y < kBoardSize; ++y) {
          __m512i acc[8][3];
          Microkernel8x48Conv3x3(pad2 + y * kPadSize * padded_channels,
                                 padded_channels, weights_block, channel_groups,
                                 acc);

          for (size_t x = 0; x < kBoardSize; ++x) {
            float* io = board_io + (y * kBoardSize + x) * channels + n_offset;
            __m512 v0 = _mm512_fmadd_ps(
                _mm512_cvtepi32_ps(_mm512_sub_epi32(acc[x][0], zp0)), s0, b0);
            __m512 v1 = _mm512_fmadd_ps(
                _mm512_cvtepi32_ps(_mm512_sub_epi32(acc[x][1], zp1)), s1, b1);
            __m512 v2 = _mm512_fmadd_ps(
                _mm512_cvtepi32_ps(_mm512_sub_epi32(acc[x][2], zp2)), s2, b2);
            v0 = _mm512_add_ps(v0, _mm512_loadu_ps(io));
            v1 = _mm512_add_ps(v1, _mm512_loadu_ps(io + 16));
            v2 = _mm512_add_ps(v2, _mm512_loadu_ps(io + 32));
            _mm512_storeu_ps(
                io, ApplyActivationStatic<Act>(v0, runtime_activation));
            _mm512_storeu_ps(
                io + 16, ApplyActivationStatic<Act>(v1, runtime_activation));
            _mm512_storeu_ps(
                io + 32, ApplyActivationStatic<Act>(v2, runtime_activation));
          }
        }
      }
    }
  }
}

}  // namespace

void GemmDynamicEpilogueAvx512(
    size_t row_begin, size_t row_end, size_t n_block_begin, size_t n_block_end,
    size_t outputs, size_t inputs, const uint8_t* quantized_input,
    const float* row_scales, const float* row_mins,
    const int8_t* packed_weights, const float* weight_scales,
    const float* weight_sum_scaled, const float* biases,
    ActivationFunction activation, float* output) {
  switch (activation) {
    case ACTIVATION_NONE:
      GemmDynamicEpilogueAvx512Impl<ACTIVATION_NONE>(
          row_begin, row_end, n_block_begin, n_block_end, outputs, inputs,
          quantized_input, row_scales, row_mins, packed_weights, weight_scales,
          weight_sum_scaled, biases, activation, output);
      break;
    case ACTIVATION_RELU:
      GemmDynamicEpilogueAvx512Impl<ACTIVATION_RELU>(
          row_begin, row_end, n_block_begin, n_block_end, outputs, inputs,
          quantized_input, row_scales, row_mins, packed_weights, weight_scales,
          weight_sum_scaled, biases, activation, output);
      break;
    case ACTIVATION_RELU_2:
      GemmDynamicEpilogueAvx512Impl<ACTIVATION_RELU_2>(
          row_begin, row_end, n_block_begin, n_block_end, outputs, inputs,
          quantized_input, row_scales, row_mins, packed_weights, weight_scales,
          weight_sum_scaled, biases, activation, output);
      break;
    case ACTIVATION_MISH:
      GemmDynamicEpilogueAvx512Impl<ACTIVATION_MISH>(
          row_begin, row_end, n_block_begin, n_block_end, outputs, inputs,
          quantized_input, row_scales, row_mins, packed_weights, weight_scales,
          weight_sum_scaled, biases, activation, output);
      break;
    case ACTIVATION_SELU:
      GemmDynamicEpilogueAvx512Impl<ACTIVATION_SELU>(
          row_begin, row_end, n_block_begin, n_block_end, outputs, inputs,
          quantized_input, row_scales, row_mins, packed_weights, weight_scales,
          weight_sum_scaled, biases, activation, output);
      break;
    case ACTIVATION_SWISH:
      GemmDynamicEpilogueAvx512Impl<ACTIVATION_SWISH>(
          row_begin, row_end, n_block_begin, n_block_end, outputs, inputs,
          quantized_input, row_scales, row_mins, packed_weights, weight_scales,
          weight_sum_scaled, biases, activation, output);
      break;
    default:
      GemmDynamicEpilogueAvx512Impl<ACTIVATION_DEFAULT>(
          row_begin, row_end, n_block_begin, n_block_end, outputs, inputs,
          quantized_input, row_scales, row_mins, packed_weights, weight_scales,
          weight_sum_scaled, biases, activation, output);
      break;
  }
}

void ResidualBlockBoardsAvx512(
    size_t num_boards, size_t channels, float* boards_io,
    const int8_t* conv1_packed_weights, const float* conv1_output_scales,
    const int32_t* conv1_zero_point_corrections, const float* conv1_biases,
    float conv1_inverse_scale, uint8_t conv1_zero_point,
    const int8_t* conv2_packed_weights, const float* conv2_output_scales,
    const int32_t* conv2_zero_point_corrections, const float* conv2_biases,
    float conv2_inverse_scale, uint8_t conv2_zero_point,
    ActivationFunction activation, const ResidualSeParams& se,
    const Conv3x3ScratchView& scratch, size_t conv_nr) {
  if (conv_nr == 48 && (channels % 48) == 0) {
    switch (activation) {
      case ACTIVATION_RELU:
        ResidualBlockBoardsAvx512Nr48Impl<ACTIVATION_RELU>(
            num_boards, channels, boards_io, conv1_packed_weights,
            conv1_output_scales, conv1_zero_point_corrections, conv1_biases,
            conv1_inverse_scale, conv1_zero_point, conv2_packed_weights,
            conv2_output_scales, conv2_zero_point_corrections, conv2_biases,
            conv2_inverse_scale, conv2_zero_point, activation, se, scratch);
        return;
      case ACTIVATION_MISH:
        ResidualBlockBoardsAvx512Nr48Impl<ACTIVATION_MISH>(
            num_boards, channels, boards_io, conv1_packed_weights,
            conv1_output_scales, conv1_zero_point_corrections, conv1_biases,
            conv1_inverse_scale, conv1_zero_point, conv2_packed_weights,
            conv2_output_scales, conv2_zero_point_corrections, conv2_biases,
            conv2_inverse_scale, conv2_zero_point, activation, se, scratch);
        return;
      case ACTIVATION_NONE:
        ResidualBlockBoardsAvx512Nr48Impl<ACTIVATION_NONE>(
            num_boards, channels, boards_io, conv1_packed_weights,
            conv1_output_scales, conv1_zero_point_corrections, conv1_biases,
            conv1_inverse_scale, conv1_zero_point, conv2_packed_weights,
            conv2_output_scales, conv2_zero_point_corrections, conv2_biases,
            conv2_inverse_scale, conv2_zero_point, activation, se, scratch);
        return;
      default:
        ResidualBlockBoardsAvx512Nr48Impl<ACTIVATION_DEFAULT>(
            num_boards, channels, boards_io, conv1_packed_weights,
            conv1_output_scales, conv1_zero_point_corrections, conv1_biases,
            conv1_inverse_scale, conv1_zero_point, conv2_packed_weights,
            conv2_output_scales, conv2_zero_point_corrections, conv2_biases,
            conv2_inverse_scale, conv2_zero_point, activation, se, scratch);
        return;
    }
  }
  switch (activation) {
    case ACTIVATION_RELU:
      ResidualBlockBoardsAvx512Impl<ACTIVATION_RELU>(
          num_boards, channels, boards_io, conv1_packed_weights,
          conv1_output_scales, conv1_zero_point_corrections, conv1_biases,
          conv1_inverse_scale, conv1_zero_point, conv2_packed_weights,
          conv2_output_scales, conv2_zero_point_corrections, conv2_biases,
          conv2_inverse_scale, conv2_zero_point, activation, se, scratch);
      break;
    case ACTIVATION_MISH:
      ResidualBlockBoardsAvx512Impl<ACTIVATION_MISH>(
          num_boards, channels, boards_io, conv1_packed_weights,
          conv1_output_scales, conv1_zero_point_corrections, conv1_biases,
          conv1_inverse_scale, conv1_zero_point, conv2_packed_weights,
          conv2_output_scales, conv2_zero_point_corrections, conv2_biases,
          conv2_inverse_scale, conv2_zero_point, activation, se, scratch);
      break;
    case ACTIVATION_NONE:
      ResidualBlockBoardsAvx512Impl<ACTIVATION_NONE>(
          num_boards, channels, boards_io, conv1_packed_weights,
          conv1_output_scales, conv1_zero_point_corrections, conv1_biases,
          conv1_inverse_scale, conv1_zero_point, conv2_packed_weights,
          conv2_output_scales, conv2_zero_point_corrections, conv2_biases,
          conv2_inverse_scale, conv2_zero_point, activation, se, scratch);
      break;
    default:
      ResidualBlockBoardsAvx512Impl<ACTIVATION_DEFAULT>(
          num_boards, channels, boards_io, conv1_packed_weights,
          conv1_output_scales, conv1_zero_point_corrections, conv1_biases,
          conv1_inverse_scale, conv1_zero_point, conv2_packed_weights,
          conv2_output_scales, conv2_zero_point_corrections, conv2_biases,
          conv2_inverse_scale, conv2_zero_point, activation, se, scratch);
      break;
  }
}

void Conv3x3NhwcBoardAvx512(
    size_t input_channels, size_t output_channels, const float* input_nhwc,
    const int8_t* packed_weights, const float* output_scales,
    const int32_t* zero_point_corrections, float inverse_scale,
    uint8_t zero_point, float* output_nhwc, const Conv3x3ScratchView& scratch,
    const float* biases, ActivationFunction activation, size_t conv_nr,
    bool input_is_nchw, float plane109_scale) {
  const float* nhwc_in = input_nhwc;
  if (input_is_nchw && scratch.nhwc_board != nullptr) {
    NchwToNhwcSingleBoard(input_channels, input_nhwc, scratch.nhwc_board);
    if (plane109_scale != 1.0f && input_channels > 109) {
      for (size_t square = 0; square < kSquares; ++square) {
        scratch.nhwc_board[square * input_channels + 109] *= plane109_scale;
      }
    }
    nhwc_in = scratch.nhwc_board;
  }

  const size_t channel_groups = (input_channels + 3) / 4;
  const size_t padded_channels = channel_groups * 4;
  uint8_t* pad1 = scratch.pad1;
  // Input conv uses zero_point == 0 with [0, 1] -> [0, 255]; calibrated
  // Int8Site convs have zero_point in [1, 255] and clamp to [1, 255]
  // (equivalent to signed [-127, 127]).
  QuantizeBoardToPad(input_channels, padded_channels, nhwc_in, inverse_scale,
                     zero_point, pad1, /*clamp_min_one=*/zero_point > 0);

  if (conv_nr == 48 && (output_channels % 48) == 0) {
    const size_t n_blocks48 = output_channels / 48;
    const size_t tap_stride48 = channel_groups * 192;
    for (size_t n_block = 0; n_block < n_blocks48; ++n_block) {
      const size_t n_offset = n_block * 48;
      const __m512i zp_corr0 =
          _mm512_loadu_si512(zero_point_corrections + n_offset);
      const __m512i zp_corr1 =
          _mm512_loadu_si512(zero_point_corrections + n_offset + 16);
      const __m512i zp_corr2 =
          _mm512_loadu_si512(zero_point_corrections + n_offset + 32);
      const __m512 scale0 = _mm512_loadu_ps(output_scales + n_offset);
      const __m512 scale1 = _mm512_loadu_ps(output_scales + n_offset + 16);
      const __m512 scale2 = _mm512_loadu_ps(output_scales + n_offset + 32);
      const __m512 bias0 =
          biases ? _mm512_loadu_ps(biases + n_offset) : _mm512_setzero_ps();
      const __m512 bias1 = biases ? _mm512_loadu_ps(biases + n_offset + 16)
                                  : _mm512_setzero_ps();
      const __m512 bias2 = biases ? _mm512_loadu_ps(biases + n_offset + 32)
                                  : _mm512_setzero_ps();

      const int8_t* weights_block = packed_weights + n_block * 9 * tap_stride48;
      for (size_t y = 0; y < kBoardSize; ++y) {
        __m512i acc[8][3];
        Microkernel8x48Conv3x3(pad1 + y * kPadSize * padded_channels,
                               padded_channels, weights_block, channel_groups,
                               acc);
        for (size_t x = 0; x < kBoardSize; ++x) {
          __m512 v0 = _mm512_fmadd_ps(
              _mm512_cvtepi32_ps(_mm512_sub_epi32(acc[x][0], zp_corr0)), scale0,
              bias0);
          __m512 v1 = _mm512_fmadd_ps(
              _mm512_cvtepi32_ps(_mm512_sub_epi32(acc[x][1], zp_corr1)), scale1,
              bias1);
          __m512 v2 = _mm512_fmadd_ps(
              _mm512_cvtepi32_ps(_mm512_sub_epi32(acc[x][2], zp_corr2)), scale2,
              bias2);
          if (activation == ACTIVATION_MISH) {
            Mish3xPsAvx512(v0, v1, v2);
          } else if (activation != ACTIVATION_NONE) {
            v0 = ApplyActivationVec(v0, activation);
            v1 = ApplyActivationVec(v1, activation);
            v2 = ApplyActivationVec(v2, activation);
          }
          float* destination =
              output_nhwc + (y * kBoardSize + x) * output_channels + n_offset;
          _mm512_storeu_ps(destination, v0);
          _mm512_storeu_ps(destination + 16, v1);
          _mm512_storeu_ps(destination + 32, v2);
        }
      }
    }
    return;
  }

  const size_t n_blocks = (output_channels + kNr - 1) / kNr;
  const size_t tap_stride = channel_groups * 128;

  for (size_t n_block = 0; n_block < n_blocks; ++n_block) {
    const size_t n_offset = n_block * kNr;
    const size_t n_remaining = output_channels - n_offset;
    const bool full_n = (n_remaining >= kNr);
    const __mmask16 mask0 =
        full_n ? 0xFFFF
               : static_cast<__mmask16>(
                     n_remaining >= 16 ? 0xFFFF : ((1u << n_remaining) - 1u));
    const __mmask16 mask1 =
        full_n ? 0xFFFF
               : static_cast<__mmask16>(
                     n_remaining > 16 ? ((1u << (n_remaining - 16)) - 1u) : 0u);

    const __m512i zp_corr0 =
        full_n ? _mm512_loadu_si512(zero_point_corrections + n_offset)
               : _mm512_maskz_loadu_epi32(mask0,
                                          zero_point_corrections + n_offset);
    const __m512i zp_corr1 =
        full_n ? _mm512_loadu_si512(zero_point_corrections + n_offset + 16)
               : _mm512_maskz_loadu_epi32(
                     mask1, zero_point_corrections + n_offset + 16);
    const __m512 scale0 =
        full_n ? _mm512_loadu_ps(output_scales + n_offset)
               : _mm512_maskz_loadu_ps(mask0, output_scales + n_offset);
    const __m512 scale1 =
        full_n ? _mm512_loadu_ps(output_scales + n_offset + 16)
               : _mm512_maskz_loadu_ps(mask1, output_scales + n_offset + 16);
    const __m512 bias0 =
        biases ? (full_n ? _mm512_loadu_ps(biases + n_offset)
                         : _mm512_maskz_loadu_ps(mask0, biases + n_offset))
               : _mm512_setzero_ps();
    const __m512 bias1 =
        biases ? (full_n ? _mm512_loadu_ps(biases + n_offset + 16)
                         : _mm512_maskz_loadu_ps(mask1, biases + n_offset + 16))
               : _mm512_setzero_ps();

    const int8_t* weights_block = packed_weights + n_block * 9 * tap_stride;

    for (size_t y = 0; y < kBoardSize; ++y) {
      __m512i acc[8][2];
      Microkernel8x32Conv3x3(pad1 + y * kPadSize * padded_channels,
                             padded_channels, weights_block, channel_groups,
                             acc);

      for (size_t x = 0; x < kBoardSize; ++x) {
        __m512 v0 = _mm512_fmadd_ps(
            _mm512_cvtepi32_ps(_mm512_sub_epi32(acc[x][0], zp_corr0)), scale0,
            bias0);
        __m512 v1 = _mm512_fmadd_ps(
            _mm512_cvtepi32_ps(_mm512_sub_epi32(acc[x][1], zp_corr1)), scale1,
            bias1);
        if (activation != ACTIVATION_NONE) {
          v0 = ApplyActivationVec(v0, activation);
          v1 = ApplyActivationVec(v1, activation);
        }
        float* destination =
            output_nhwc + (y * kBoardSize + x) * output_channels + n_offset;
        if (full_n) {
          _mm512_storeu_ps(destination, v0);
          _mm512_storeu_ps(destination + 16, v1);
        } else {
          _mm512_mask_storeu_ps(destination, mask0, v0);
          if (mask1) _mm512_mask_storeu_ps(destination + 16, mask1, v1);
        }
      }
    }
  }
}

}  // namespace blas_backend
}  // namespace lczero
