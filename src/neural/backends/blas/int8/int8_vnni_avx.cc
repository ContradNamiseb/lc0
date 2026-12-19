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

// Compiled with AVX2/AVX-VNNI flags; includes only POD headers (no STL) so no
// shared COMDAT functions can acquire VEX instructions.

#include <immintrin.h>

#include <cstring>

#include "neural/backends/blas/int8/int8_vnni_kernels.h"

namespace lczero {
namespace blas_backend {
namespace {

constexpr size_t kSquares = 64;
constexpr size_t kBoardSize = 8;
constexpr size_t kPadSize = 10;
constexpr size_t kNr = 16;

inline size_t MinSize(size_t a, size_t b) { return a < b ? a : b; }

inline float ClampFloat(float value, float low, float high) {
  if (value < low) return low;
  if (value > high) return high;
  return value;
}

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

// VEX AVX-VNNI vpdpbusd (safe on non-AVX512 CPUs such as Alder/Raptor Lake).
inline __m256i DpbusdAvx(__m256i acc, __m256i a_u8, __m256i b_s8) {
#if defined(_MSC_VER) || defined(__clang__) || defined(__GNUC__)
  return _mm256_dpbusd_avx_epi32(acc, a_u8, b_s8);
#else
  return _mm256_dpbusd_epi32(acc, a_u8, b_s8);
#endif
}

// Fast AVX2 exp(x), accurate to ~1-2 ULP across [-87, 88].
inline __m256 ExpPsAvx(__m256 x) {
  const __m256 min_x = _mm256_set1_ps(-87.33654475f);
  const __m256 max_x = _mm256_set1_ps(88.37626266f);
  x = _mm256_max_ps(_mm256_min_ps(x, max_x), min_x);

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

  const __m256i ki = _mm256_cvtps_epi32(k);
  const __m256i exp_bits =
      _mm256_slli_epi32(_mm256_add_epi32(ki, _mm256_set1_epi32(127)), 23);
  return _mm256_mul_ps(poly, _mm256_castsi256_ps(exp_bits));
}

inline __m256 MishPsAvx(__m256 x) {
  const __m256 cap = _mm256_set1_ps(20.0f);
  const __m256 two = _mm256_set1_ps(2.0f);
  const __m256 threshold = _mm256_set1_ps(-0.125f);
  const __m256 large_mask = _mm256_cmp_ps(x, cap, _CMP_GT_OQ);
  const __m256 clamped = _mm256_min_ps(x, cap);
  const __m256 exp_val = ExpPsAvx(clamped);
  const __m256 num =
      _mm256_fmadd_ps(exp_val, exp_val, _mm256_add_ps(exp_val, exp_val));
  const __m256 denom = _mm256_div_ps(clamped, _mm256_add_ps(num, two));
  const __m256 neg_mask = _mm256_cmp_ps(clamped, threshold, _CMP_LE_OQ);
  const __m256 pos_branch = _mm256_fnmadd_ps(two, denom, clamped);
  const __m256 neg_branch = _mm256_mul_ps(num, denom);
  const __m256 result = _mm256_blendv_ps(pos_branch, neg_branch, neg_mask);
  return _mm256_blendv_ps(result, x, large_mask);
}

inline __m256 SigmoidPsAvx(__m256 x) {
  const __m256 one = _mm256_set1_ps(1.0f);
  const __m256 neg_x = _mm256_sub_ps(_mm256_setzero_ps(), x);
  return _mm256_div_ps(one, _mm256_add_ps(one, ExpPsAvx(neg_x)));
}

inline __m256 ApplyActivationAvx(__m256 values, ActivationFunction activation) {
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
      return MishPsAvx(values);
    case ACTIVATION_SWISH: {
      const __m256 one = _mm256_set1_ps(1.0f);
      return _mm256_div_ps(
          values, _mm256_add_ps(one, ExpPsAvx(_mm256_sub_ps(_mm256_setzero_ps(),
                                                            values))));
    }
    default: {
      alignas(32) float tmp[8];
      _mm256_store_ps(tmp, values);
      for (int i = 0; i < 8; ++i) tmp[i] = Activate(tmp[i], activation);
      return _mm256_load_ps(tmp);
    }
  }
}

inline void StoreQuantized16(__m256 v0, __m256 v1, __m256 inverse_scale,
                             __m256 zero_point, uint8_t* destination) {
  const __m256 zero = _mm256_setzero_ps();
  const __m256 max_val = _mm256_set1_ps(255.0f);
  v0 = _mm256_min_ps(
      _mm256_max_ps(_mm256_fmadd_ps(v0, inverse_scale, zero_point), zero),
      max_val);
  v1 = _mm256_min_ps(
      _mm256_max_ps(_mm256_fmadd_ps(v1, inverse_scale, zero_point), zero),
      max_val);
  const __m256i i0 = _mm256_cvtps_epi32(
      _mm256_round_ps(v0, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
  const __m256i i1 = _mm256_cvtps_epi32(
      _mm256_round_ps(v1, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
  const __m256i packed16 =
      _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
  const __m128i lo = _mm256_castsi256_si128(packed16);
  const __m128i hi = _mm256_extracti128_si256(packed16, 1);
  _mm_storeu_si128(reinterpret_cast<__m128i*>(destination),
                   _mm_packus_epi16(lo, hi));
}

inline void Microkernel4x16Accum(const uint8_t* input_base, size_t row_stride,
                                 const int8_t* weights_ptr, size_t k_full,
                                 size_t k_rem, __m256i acc[4][2]) {
  const uint8_t* a0 = input_base + 0 * row_stride;
  const uint8_t* a1 = input_base + 1 * row_stride;
  const uint8_t* a2 = input_base + 2 * row_stride;
  const uint8_t* a3 = input_base + 3 * row_stride;

  __m256i c00 = acc[0][0], c01 = acc[0][1];
  __m256i c10 = acc[1][0], c11 = acc[1][1];
  __m256i c20 = acc[2][0], c21 = acc[2][1];
  __m256i c30 = acc[3][0], c31 = acc[3][1];

  for (size_t k_group = 0; k_group < k_full; ++k_group) {
    const __m256i b0 =
        _mm256_load_si256(reinterpret_cast<const __m256i*>(weights_ptr));
    const __m256i b1 =
        _mm256_load_si256(reinterpret_cast<const __m256i*>(weights_ptr + 32));
    const size_t offset = k_group * 4;
    __m256i av;
    av = _mm256_set1_epi32(LoadU32(a0 + offset));
    c00 = DpbusdAvx(c00, av, b0);
    c01 = DpbusdAvx(c01, av, b1);
    av = _mm256_set1_epi32(LoadU32(a1 + offset));
    c10 = DpbusdAvx(c10, av, b0);
    c11 = DpbusdAvx(c11, av, b1);
    av = _mm256_set1_epi32(LoadU32(a2 + offset));
    c20 = DpbusdAvx(c20, av, b0);
    c21 = DpbusdAvx(c21, av, b1);
    av = _mm256_set1_epi32(LoadU32(a3 + offset));
    c30 = DpbusdAvx(c30, av, b0);
    c31 = DpbusdAvx(c31, av, b1);
    weights_ptr += 64;
  }
  if (k_rem > 0) {
    const __m256i b0 =
        _mm256_load_si256(reinterpret_cast<const __m256i*>(weights_ptr));
    const __m256i b1 =
        _mm256_load_si256(reinterpret_cast<const __m256i*>(weights_ptr + 32));
    const size_t offset = k_full * 4;
    __m256i av;
    av = _mm256_set1_epi32(LoadTailU32(a0 + offset, k_rem));
    c00 = DpbusdAvx(c00, av, b0);
    c01 = DpbusdAvx(c01, av, b1);
    av = _mm256_set1_epi32(LoadTailU32(a1 + offset, k_rem));
    c10 = DpbusdAvx(c10, av, b0);
    c11 = DpbusdAvx(c11, av, b1);
    av = _mm256_set1_epi32(LoadTailU32(a2 + offset, k_rem));
    c20 = DpbusdAvx(c20, av, b0);
    c21 = DpbusdAvx(c21, av, b1);
    av = _mm256_set1_epi32(LoadTailU32(a3 + offset, k_rem));
    c30 = DpbusdAvx(c30, av, b0);
    c31 = DpbusdAvx(c31, av, b1);
  }

  acc[0][0] = c00;
  acc[0][1] = c01;
  acc[1][0] = c10;
  acc[1][1] = c11;
  acc[2][0] = c20;
  acc[2][1] = c21;
  acc[3][0] = c30;
  acc[3][1] = c31;
}

inline void FillPadBorderAvx(uint8_t* pad, size_t padded_channels,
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

inline void QuantizeBoardToPadAvx(size_t channels, size_t padded_channels,
                                  const float* input_nhwc, float inverse_scale,
                                  uint8_t zero_point, uint8_t* pad) {
  FillPadBorderAvx(pad, padded_channels, zero_point);
  const float zero_point_f = static_cast<float>(zero_point);
  if (padded_channels == channels) {
    for (size_t y = 0; y < kBoardSize; ++y) {
      QuantizeToUint8Avx(kBoardSize * channels,
                         input_nhwc + y * kBoardSize * channels, inverse_scale,
                         zero_point_f,
                         pad + ((y + 1) * kPadSize + 1) * padded_channels);
    }
  } else {
    for (size_t y = 0; y < kBoardSize; ++y) {
      for (size_t x = 0; x < kBoardSize; ++x) {
        uint8_t* destination =
            pad + ((y + 1) * kPadSize + (x + 1)) * padded_channels;
        QuantizeToUint8Avx(channels,
                           input_nhwc + (y * kBoardSize + x) * channels,
                           inverse_scale, zero_point_f, destination);
        std::memset(destination + channels, 0, padded_channels - channels);
      }
    }
  }
}

inline float DotProductAvx(const float* a, const float* b, size_t count) {
  __m256 sum = _mm256_setzero_ps();
  size_t i = 0;
  for (; i + 8 <= count; i += 8) {
    sum = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), sum);
  }
  alignas(32) float tmp[8];
  _mm256_store_ps(tmp, sum);
  float result =
      tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
  for (; i < count; ++i) result += a[i] * b[i];
  return result;
}

inline void LoadPartial16I32(const int32_t* ptr, size_t remaining, __m256i& v0,
                             __m256i& v1) {
  alignas(32) int32_t tmp[16] = {};
  std::memcpy(tmp, ptr, MinSize(16, remaining) * sizeof(int32_t));
  v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(tmp));
  v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(tmp + 8));
}

inline void LoadPartial16F32(const float* ptr, size_t remaining, __m256& v0,
                             __m256& v1) {
  alignas(32) float tmp[16] = {};
  std::memcpy(tmp, ptr, MinSize(16, remaining) * sizeof(float));
  v0 = _mm256_load_ps(tmp);
  v1 = _mm256_load_ps(tmp + 8);
}

inline void StorePartial16F32(float* destination, size_t remaining, __m256 v0,
                              __m256 v1) {
  alignas(32) float tmp[16];
  _mm256_store_ps(tmp, v0);
  _mm256_store_ps(tmp + 8, v1);
  std::memcpy(destination, tmp, MinSize(16, remaining) * sizeof(float));
}

inline void StoreQuantized8(__m256 v, __m256 inverse_scale, __m256 zero_point,
                            uint8_t* destination) {
  const __m256 zero = _mm256_setzero_ps();
  const __m256 max_val = _mm256_set1_ps(255.0f);
  v = _mm256_min_ps(
      _mm256_max_ps(_mm256_fmadd_ps(v, inverse_scale, zero_point), zero),
      max_val);
  const __m256i i = _mm256_cvtps_epi32(
      _mm256_round_ps(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
  const __m128i lo = _mm256_castsi256_si128(i);
  const __m128i hi = _mm256_extracti128_si256(i, 1);
  const __m128i u16 = _mm_packus_epi32(lo, hi);
  const __m128i u8 = _mm_packus_epi16(u16, u16);
  _mm_storel_epi64(reinterpret_cast<__m128i*>(destination), u8);
}

inline uint8_t QuantizeScalarU8(float value, float inverse_scale,
                                float zero_point) {
  const float scaled =
      ClampFloat(value * inverse_scale + zero_point, 0.0f, 255.0f);
  const __m128 rounded =
      _mm_round_ss(_mm_setzero_ps(), _mm_set_ss(scaled),
                   _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  return static_cast<uint8_t>(_mm_cvtss_si32(rounded));
}

inline float HsumPsAvx(__m256 v) {
  __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  s = _mm_add_ps(s, _mm_shuffle_ps(s, s, _MM_SHUFFLE(1, 0, 3, 2)));
  s = _mm_add_ss(s, _mm_shuffle_ps(s, s, _MM_SHUFFLE(2, 3, 0, 1)));
  return _mm_cvtss_f32(s);
}

inline float HminPsAvx(__m256 v) {
  __m128 s = _mm_min_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  s = _mm_min_ps(s, _mm_shuffle_ps(s, s, _MM_SHUFFLE(1, 0, 3, 2)));
  s = _mm_min_ss(s, _mm_shuffle_ps(s, s, _MM_SHUFFLE(2, 3, 0, 1)));
  return _mm_cvtss_f32(s);
}

inline float HmaxPsAvx(__m256 v) {
  __m128 s = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  s = _mm_max_ps(s, _mm_shuffle_ps(s, s, _MM_SHUFFLE(1, 0, 3, 2)));
  s = _mm_max_ss(s, _mm_shuffle_ps(s, s, _MM_SHUFFLE(2, 3, 0, 1)));
  return _mm_cvtss_f32(s);
}

inline __m256 LoadPartialPsAvx(const float* ptr, size_t count) {
  alignas(32) float tmp[8] = {};
  std::memcpy(tmp, ptr, MinSize(8, count) * sizeof(float));
  return _mm256_load_ps(tmp);
}

inline void StorePartialPsAvx(float* ptr, __m256 v, size_t count) {
  alignas(32) float tmp[8];
  _mm256_store_ps(tmp, v);
  std::memcpy(ptr, tmp, MinSize(8, count) * sizeof(float));
}

inline void WinoTransformLanes8Avx(const __m256 dd[4][4], __m256 v_out[16]) {
  __m256 ee[4][4];
  for (int y = 0; y < 4; ++y) {
    ee[y][0] = _mm256_sub_ps(dd[y][0], dd[y][2]);
    ee[y][1] = _mm256_add_ps(dd[y][1], dd[y][2]);
    ee[y][2] = _mm256_sub_ps(dd[y][2], dd[y][1]);
    ee[y][3] = _mm256_sub_ps(dd[y][1], dd[y][3]);
  }
  for (int b = 0; b < 4; ++b) {
    const __m256 eb0 = ee[0][b], eb1 = ee[1][b];
    const __m256 eb2 = ee[2][b], eb3 = ee[3][b];
    v_out[0 * 4 + b] = _mm256_sub_ps(eb0, eb2);
    v_out[1 * 4 + b] = _mm256_add_ps(eb1, eb2);
    v_out[2 * 4 + b] = _mm256_sub_ps(eb2, eb1);
    v_out[3 * 4 + b] = _mm256_sub_ps(eb1, eb3);
  }
}

inline void WinoTransformScalarAvx(const float* board, int ti, int tj,
                                   float v_out[16]) {
  float dd[4][4];
  for (int y = 0; y < 4; ++y) {
    const int py = 2 * ti + y - 1;
    for (int x = 0; x < 4; ++x) {
      const int px = 2 * tj + x - 1;
      dd[y][x] =
          (py >= 0 && py < 8 && px >= 0 && px < 8) ? board[py * 8 + px] : 0.0f;
    }
  }
  float ee[4][4];
  for (int y = 0; y < 4; ++y) {
    ee[y][0] = dd[y][0] - dd[y][2];
    ee[y][1] = dd[y][1] + dd[y][2];
    ee[y][2] = dd[y][2] - dd[y][1];
    ee[y][3] = dd[y][1] - dd[y][3];
  }
  for (int b = 0; b < 4; ++b) {
    const float eb0 = ee[0][b], eb1 = ee[1][b];
    const float eb2 = ee[2][b], eb3 = ee[3][b];
    v_out[0 * 4 + b] = eb0 - eb2;
    v_out[1 * 4 + b] = eb1 + eb2;
    v_out[2 * 4 + b] = eb2 - eb1;
    v_out[3 * 4 + b] = eb1 - eb3;
  }
}

inline int RoundHalfEvenAvx(float v) {
  const __m128 rounded =
      _mm_round_ss(_mm_setzero_ps(), _mm_set_ss(v),
                   _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  return _mm_cvtss_si32(rounded);
}

}  // namespace

void QuantizeToUint8Avx(size_t count, const float* input, float inverse_scale,
                        float zero_point, uint8_t* output) {
  const __m256 inverse_scale_vec = _mm256_set1_ps(inverse_scale);
  const __m256 zero_point_vec = _mm256_set1_ps(zero_point);
  size_t i = 0;
  for (; i + 16 <= count; i += 16) {
    StoreQuantized16(_mm256_loadu_ps(input + i), _mm256_loadu_ps(input + i + 8),
                     inverse_scale_vec, zero_point_vec, output + i);
  }
  for (; i < count; ++i) {
    const float value =
        ClampFloat(input[i] * inverse_scale + zero_point, 0.0f, 255.0f);
    const __m128 rounded =
        _mm_round_ss(_mm_setzero_ps(), _mm_set_ss(value),
                     _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    output[i] = static_cast<uint8_t>(_mm_cvtss_si32(rounded));
  }
}

void GemmEpilogueAvx(size_t row_begin, size_t row_end, size_t outputs,
                     size_t inputs, const uint8_t* quantized_input,
                     const int8_t* packed_weights, const float* output_scales,
                     const int32_t* zero_point_corrections, const float* biases,
                     ActivationFunction activation, float* output) {
  const size_t k_full = inputs / 4;
  const size_t k_rem = inputs & 3;
  const size_t k_groups = (inputs + 3) / 4;
  const size_t n_blocks = (outputs + kNr - 1) / kNr;
  const size_t weights_block_stride = k_groups * 64;

  constexpr size_t kMc = 64;
  constexpr size_t kNBlockChunk = 8;

  for (size_t block_base = 0; block_base < n_blocks;
       block_base += kNBlockChunk) {
    const size_t block_end = MinSize(n_blocks, block_base + kNBlockChunk);
    for (size_t row_tile = row_begin; row_tile < row_end; row_tile += kMc) {
      const size_t row_tile_end = MinSize(row_end, row_tile + kMc);
      for (size_t row = row_tile; row < row_tile_end; row += 4) {
        const size_t row_count = MinSize(4, row_tile_end - row);
        for (size_t n_block = block_base; n_block < block_end; ++n_block) {
          const size_t n_offset = n_block * kNr;
          const size_t n_remaining = outputs - n_offset;
          const bool full_n = (n_remaining >= kNr);

          __m256i zp_corr0, zp_corr1;
          __m256 scale0, scale1, bias0, bias1;
          if (full_n) {
            zp_corr0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(
                zero_point_corrections + n_offset));
            zp_corr1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(
                zero_point_corrections + n_offset + 8));
            scale0 = _mm256_loadu_ps(output_scales + n_offset);
            scale1 = _mm256_loadu_ps(output_scales + n_offset + 8);
            bias0 = biases ? _mm256_loadu_ps(biases + n_offset)
                           : _mm256_setzero_ps();
            bias1 = biases ? _mm256_loadu_ps(biases + n_offset + 8)
                           : _mm256_setzero_ps();
          } else {
            LoadPartial16I32(zero_point_corrections + n_offset, n_remaining,
                             zp_corr0, zp_corr1);
            LoadPartial16F32(output_scales + n_offset, n_remaining, scale0,
                             scale1);
            if (biases) {
              LoadPartial16F32(biases + n_offset, n_remaining, bias0, bias1);
            } else {
              bias0 = _mm256_setzero_ps();
              bias1 = _mm256_setzero_ps();
            }
          }

          const int8_t* weights_ptr =
              packed_weights + n_block * weights_block_stride;
          __m256i acc[4][2];
          for (size_t r = 0; r < row_count; ++r) {
            acc[r][0] = _mm256_setzero_si256();
            acc[r][1] = _mm256_setzero_si256();
          }

          if (row_count == 4) {
            Microkernel4x16Accum(quantized_input + row * inputs, inputs,
                                 weights_ptr, k_full, k_rem, acc);
          } else {
            for (size_t k_group = 0; k_group < k_full; ++k_group) {
              const __m256i b0 = _mm256_load_si256(
                  reinterpret_cast<const __m256i*>(weights_ptr));
              const __m256i b1 = _mm256_load_si256(
                  reinterpret_cast<const __m256i*>(weights_ptr + 32));
              const size_t offset = k_group * 4;
              for (size_t r = 0; r < row_count; ++r) {
                const __m256i av = _mm256_set1_epi32(
                    LoadU32(quantized_input + (row + r) * inputs + offset));
                acc[r][0] = DpbusdAvx(acc[r][0], av, b0);
                acc[r][1] = DpbusdAvx(acc[r][1], av, b1);
              }
              weights_ptr += 64;
            }
            if (k_rem > 0) {
              const __m256i b0 = _mm256_load_si256(
                  reinterpret_cast<const __m256i*>(weights_ptr));
              const __m256i b1 = _mm256_load_si256(
                  reinterpret_cast<const __m256i*>(weights_ptr + 32));
              const size_t offset = k_full * 4;
              for (size_t r = 0; r < row_count; ++r) {
                const __m256i av = _mm256_set1_epi32(LoadTailU32(
                    quantized_input + (row + r) * inputs + offset, k_rem));
                acc[r][0] = DpbusdAvx(acc[r][0], av, b0);
                acc[r][1] = DpbusdAvx(acc[r][1], av, b1);
              }
            }
          }

          for (size_t r = 0; r < row_count; ++r) {
            __m256 v0 = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_sub_epi32(acc[r][0], zp_corr0)),
                scale0, bias0);
            __m256 v1 = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_sub_epi32(acc[r][1], zp_corr1)),
                scale1, bias1);
            v0 = ApplyActivationAvx(v0, activation);
            v1 = ApplyActivationAvx(v1, activation);
            float* destination = output + (row + r) * outputs + n_offset;
            if (full_n) {
              _mm256_storeu_ps(destination, v0);
              _mm256_storeu_ps(destination + 8, v1);
            } else {
              StorePartial16F32(destination, n_remaining, v0, v1);
            }
          }
        }
      }
    }
  }
}

void ResidualBlockBoardAvx(
    size_t channels, float* board_io, const int8_t* conv1_packed_weights,
    const float* conv1_output_scales,
    const int32_t* conv1_zero_point_corrections, const float* conv1_biases,
    float conv1_inverse_scale, uint8_t conv1_zero_point,
    const int8_t* conv2_packed_weights, const float* conv2_output_scales,
    const int32_t* conv2_zero_point_corrections, const float* conv2_biases,
    float conv2_inverse_scale, uint8_t conv2_zero_point,
    ActivationFunction activation, const ResidualSeParams& se,
    const Conv3x3ScratchView& scratch) {
  const size_t channel_groups = (channels + 3) / 4;
  const size_t padded_channels = channel_groups * 4;
  const size_t n_blocks = (channels + kNr - 1) / kNr;
  const size_t tap_stride = channel_groups * 64;

  uint8_t* pad1 = scratch.pad1;
  uint8_t* pad2 = scratch.pad2;

  QuantizeBoardToPadAvx(channels, padded_channels, board_io,
                        conv1_inverse_scale, conv1_zero_point, pad1);
  FillPadBorderAvx(pad2, padded_channels, conv2_zero_point);
  if (padded_channels != channels) {
    for (size_t y = 1; y <= kBoardSize; ++y) {
      for (size_t x = 1; x <= kBoardSize; ++x) {
        std::memset(pad2 + (y * kPadSize + x) * padded_channels + channels, 0,
                    padded_channels - channels);
      }
    }
  }

  const __m256 conv2_inv_vec = _mm256_set1_ps(conv2_inverse_scale);
  const __m256 conv2_zp_vec =
      _mm256_set1_ps(static_cast<float>(conv2_zero_point));

  for (size_t n_block = 0; n_block < n_blocks; ++n_block) {
    const size_t n_offset = n_block * kNr;
    const size_t n_remaining = channels - n_offset;
    const bool full_n = (n_remaining >= kNr);
    __m256i zp_corr0, zp_corr1;
    __m256 scale0, scale1, bias0, bias1;
    if (full_n) {
      zp_corr0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(
          conv1_zero_point_corrections + n_offset));
      zp_corr1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(
          conv1_zero_point_corrections + n_offset + 8));
      scale0 = _mm256_loadu_ps(conv1_output_scales + n_offset);
      scale1 = _mm256_loadu_ps(conv1_output_scales + n_offset + 8);
      bias0 = _mm256_loadu_ps(conv1_biases + n_offset);
      bias1 = _mm256_loadu_ps(conv1_biases + n_offset + 8);
    } else {
      LoadPartial16I32(conv1_zero_point_corrections + n_offset, n_remaining,
                       zp_corr0, zp_corr1);
      LoadPartial16F32(conv1_output_scales + n_offset, n_remaining, scale0,
                       scale1);
      LoadPartial16F32(conv1_biases + n_offset, n_remaining, bias0, bias1);
    }
    const int8_t* weights_block =
        conv1_packed_weights + n_block * 9 * tap_stride;

    for (size_t y = 0; y < kBoardSize; ++y) {
      for (size_t x0 = 0; x0 < kBoardSize; x0 += 4) {
        __m256i acc[4][2];
        for (int r = 0; r < 4; ++r) {
          acc[r][0] = _mm256_setzero_si256();
          acc[r][1] = _mm256_setzero_si256();
        }
        for (size_t dy = 0; dy < 3; ++dy) {
          for (size_t dx = 0; dx < 3; ++dx) {
            const size_t tap = dy * 3 + dx;
            const uint8_t* input_row =
                pad1 + ((y + dy) * kPadSize + dx + x0) * padded_channels;
            Microkernel4x16Accum(input_row, padded_channels,
                                 weights_block + tap * tap_stride,
                                 channel_groups, 0, acc);
          }
        }
        for (size_t r = 0; r < 4; ++r) {
          __m256 v0 = _mm256_fmadd_ps(
              _mm256_cvtepi32_ps(_mm256_sub_epi32(acc[r][0], zp_corr0)), scale0,
              bias0);
          __m256 v1 = _mm256_fmadd_ps(
              _mm256_cvtepi32_ps(_mm256_sub_epi32(acc[r][1], zp_corr1)), scale1,
              bias1);
          v0 = ApplyActivationAvx(v0, activation);
          v1 = ApplyActivationAvx(v1, activation);
          uint8_t* destination =
              pad2 + ((y + 1) * kPadSize + (x0 + r + 1)) * padded_channels +
              n_offset;
          if (full_n) {
            StoreQuantized16(v0, v1, conv2_inv_vec, conv2_zp_vec, destination);
          } else {
            alignas(16) uint8_t tmp[16];
            StoreQuantized16(v0, v1, conv2_inv_vec, conv2_zp_vec, tmp);
            std::memcpy(destination, tmp, n_remaining);
          }
        }
      }
    }
  }

  if (se.has_se) {
    float* conv2_output = scratch.conv2_output;
    float* avg_pool = scratch.avg_pool;
    const __m256 inv64 = _mm256_set1_ps(1.0f / 64.0f);

    for (size_t n_block = 0; n_block < n_blocks; ++n_block) {
      const size_t n_offset = n_block * kNr;
      const size_t n_remaining = channels - n_offset;
      const bool full_n = (n_remaining >= kNr);
      __m256i zp_corr0, zp_corr1;
      __m256 scale0, scale1, bias0, bias1;
      if (full_n) {
        zp_corr0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(
            conv2_zero_point_corrections + n_offset));
        zp_corr1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(
            conv2_zero_point_corrections + n_offset + 8));
        scale0 = _mm256_loadu_ps(conv2_output_scales + n_offset);
        scale1 = _mm256_loadu_ps(conv2_output_scales + n_offset + 8);
        bias0 = _mm256_loadu_ps(conv2_biases + n_offset);
        bias1 = _mm256_loadu_ps(conv2_biases + n_offset + 8);
      } else {
        LoadPartial16I32(conv2_zero_point_corrections + n_offset, n_remaining,
                         zp_corr0, zp_corr1);
        LoadPartial16F32(conv2_output_scales + n_offset, n_remaining, scale0,
                         scale1);
        LoadPartial16F32(conv2_biases + n_offset, n_remaining, bias0, bias1);
      }
      const int8_t* weights_block =
          conv2_packed_weights + n_block * 9 * tap_stride;
      __m256 pool0 = _mm256_setzero_ps();
      __m256 pool1 = _mm256_setzero_ps();

      for (size_t y = 0; y < kBoardSize; ++y) {
        for (size_t x0 = 0; x0 < kBoardSize; x0 += 4) {
          __m256i acc[4][2];
          for (int r = 0; r < 4; ++r) {
            acc[r][0] = _mm256_setzero_si256();
            acc[r][1] = _mm256_setzero_si256();
          }
          for (size_t dy = 0; dy < 3; ++dy) {
            for (size_t dx = 0; dx < 3; ++dx) {
              const size_t tap = dy * 3 + dx;
              const uint8_t* input_row =
                  pad2 + ((y + dy) * kPadSize + dx + x0) * padded_channels;
              Microkernel4x16Accum(input_row, padded_channels,
                                   weights_block + tap * tap_stride,
                                   channel_groups, 0, acc);
            }
          }
          for (size_t r = 0; r < 4; ++r) {
            __m256 v0 = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_sub_epi32(acc[r][0], zp_corr0)),
                scale0, bias0);
            __m256 v1 = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_sub_epi32(acc[r][1], zp_corr1)),
                scale1, bias1);
            float* destination =
                conv2_output + (y * kBoardSize + x0 + r) * channels + n_offset;
            if (full_n) {
              _mm256_storeu_ps(destination, v0);
              _mm256_storeu_ps(destination + 8, v1);
            } else {
              StorePartial16F32(destination, n_remaining, v0, v1);
            }
            pool0 = _mm256_add_ps(pool0, v0);
            pool1 = _mm256_add_ps(pool1, v1);
          }
        }
      }
      pool0 = _mm256_mul_ps(pool0, inv64);
      pool1 = _mm256_mul_ps(pool1, inv64);
      if (full_n) {
        _mm256_storeu_ps(avg_pool + n_offset, pool0);
        _mm256_storeu_ps(avg_pool + n_offset + 8, pool1);
      } else {
        StorePartial16F32(avg_pool + n_offset, n_remaining, pool0, pool1);
      }
    }

    float* fc1 = scratch.se_fc1;
    for (size_t o = 0; o < se.se_fc_outputs; ++o) {
      fc1[o] = Activate(
          DotProductAvx(se.w1 + o * channels, avg_pool, channels) + se.b1[o],
          activation);
    }
    float* fc2 = scratch.se_fc2;
    for (size_t o = 0; o < 2 * channels; ++o) {
      fc2[o] =
          DotProductAvx(se.w2 + o * se.se_fc_outputs, fc1, se.se_fc_outputs) +
          se.b2[o];
    }
    size_t c_sig = 0;
    for (; c_sig + 8 <= channels; c_sig += 8) {
      _mm256_storeu_ps(fc2 + c_sig, SigmoidPsAvx(_mm256_loadu_ps(fc2 + c_sig)));
    }
    if (c_sig < channels) {
      alignas(32) float tmp[8] = {};
      const size_t remaining = channels - c_sig;
      std::memcpy(tmp, fc2 + c_sig, remaining * sizeof(float));
      _mm256_store_ps(tmp, SigmoidPsAvx(_mm256_load_ps(tmp)));
      std::memcpy(fc2 + c_sig, tmp, remaining * sizeof(float));
    }

    const float* gamma = fc2;
    const float* beta = fc2 + channels;
    for (size_t square = 0; square < kSquares; ++square) {
      const float* in_row = conv2_output + square * channels;
      float* io_row = board_io + square * channels;
      size_t c = 0;
      for (; c + 8 <= channels; c += 8) {
        const __m256 v = _mm256_fmadd_ps(
            _mm256_loadu_ps(gamma + c), _mm256_loadu_ps(in_row + c),
            _mm256_add_ps(_mm256_loadu_ps(io_row + c),
                          _mm256_loadu_ps(beta + c)));
        _mm256_storeu_ps(io_row + c, ApplyActivationAvx(v, activation));
      }
      for (; c < channels; ++c) {
        io_row[c] =
            Activate(gamma[c] * in_row[c] + io_row[c] + beta[c], activation);
      }
    }
  } else {
    for (size_t n_block = 0; n_block < n_blocks; ++n_block) {
      const size_t n_offset = n_block * kNr;
      const size_t n_remaining = channels - n_offset;
      const bool full_n = (n_remaining >= kNr);
      __m256i zp_corr0, zp_corr1;
      __m256 scale0, scale1, bias0, bias1;
      if (full_n) {
        zp_corr0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(
            conv2_zero_point_corrections + n_offset));
        zp_corr1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(
            conv2_zero_point_corrections + n_offset + 8));
        scale0 = _mm256_loadu_ps(conv2_output_scales + n_offset);
        scale1 = _mm256_loadu_ps(conv2_output_scales + n_offset + 8);
        bias0 = _mm256_loadu_ps(conv2_biases + n_offset);
        bias1 = _mm256_loadu_ps(conv2_biases + n_offset + 8);
      } else {
        LoadPartial16I32(conv2_zero_point_corrections + n_offset, n_remaining,
                         zp_corr0, zp_corr1);
        LoadPartial16F32(conv2_output_scales + n_offset, n_remaining, scale0,
                         scale1);
        LoadPartial16F32(conv2_biases + n_offset, n_remaining, bias0, bias1);
      }
      const int8_t* weights_block =
          conv2_packed_weights + n_block * 9 * tap_stride;

      for (size_t y = 0; y < kBoardSize; ++y) {
        for (size_t x0 = 0; x0 < kBoardSize; x0 += 4) {
          __m256i acc[4][2];
          for (int r = 0; r < 4; ++r) {
            acc[r][0] = _mm256_setzero_si256();
            acc[r][1] = _mm256_setzero_si256();
          }
          for (size_t dy = 0; dy < 3; ++dy) {
            for (size_t dx = 0; dx < 3; ++dx) {
              const size_t tap = dy * 3 + dx;
              const uint8_t* input_row =
                  pad2 + ((y + dy) * kPadSize + dx + x0) * padded_channels;
              Microkernel4x16Accum(input_row, padded_channels,
                                   weights_block + tap * tap_stride,
                                   channel_groups, 0, acc);
            }
          }
          for (size_t r = 0; r < 4; ++r) {
            float* io =
                board_io + (y * kBoardSize + x0 + r) * channels + n_offset;
            __m256 skip0, skip1;
            if (full_n) {
              skip0 = _mm256_loadu_ps(io);
              skip1 = _mm256_loadu_ps(io + 8);
            } else {
              LoadPartial16F32(io, n_remaining, skip0, skip1);
            }
            __m256 v0 = _mm256_add_ps(
                _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_sub_epi32(acc[r][0], zp_corr0)),
                    scale0, bias0),
                skip0);
            __m256 v1 = _mm256_add_ps(
                _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_sub_epi32(acc[r][1], zp_corr1)),
                    scale1, bias1),
                skip1);
            v0 = ApplyActivationAvx(v0, activation);
            v1 = ApplyActivationAvx(v1, activation);
            if (full_n) {
              _mm256_storeu_ps(io, v0);
              _mm256_storeu_ps(io + 8, v1);
            } else {
              StorePartial16F32(io, n_remaining, v0, v1);
            }
          }
        }
      }
    }
  }
}

void Conv3x3NhwcBoardAvx(size_t input_channels, size_t output_channels,
                         const float* input_nhwc, const int8_t* packed_weights,
                         const float* output_scales,
                         const int32_t* zero_point_corrections,
                         float inverse_scale, uint8_t zero_point,
                         float* output_nhwc,
                         const Conv3x3ScratchView& scratch,
                         const float* biases, ActivationFunction activation) {
  const size_t channel_groups = (input_channels + 3) / 4;
  const size_t padded_channels = channel_groups * 4;
  const size_t n_blocks = (output_channels + kNr - 1) / kNr;
  const size_t tap_stride = channel_groups * 64;

  uint8_t* pad1 = scratch.pad1;
  QuantizeBoardToPadAvx(input_channels, padded_channels, input_nhwc,
                        inverse_scale, zero_point, pad1);

  for (size_t n_block = 0; n_block < n_blocks; ++n_block) {
    const size_t n_offset = n_block * kNr;
    const size_t n_remaining = output_channels - n_offset;
    const bool full_n = (n_remaining >= kNr);
    __m256i zp_corr0, zp_corr1;
    __m256 scale0, scale1, bias0, bias1;
    if (full_n) {
      zp_corr0 = _mm256_loadu_si256(
          reinterpret_cast<const __m256i*>(zero_point_corrections + n_offset));
      zp_corr1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(
          zero_point_corrections + n_offset + 8));
      scale0 = _mm256_loadu_ps(output_scales + n_offset);
      scale1 = _mm256_loadu_ps(output_scales + n_offset + 8);
      if (biases != nullptr) {
        bias0 = _mm256_loadu_ps(biases + n_offset);
        bias1 = _mm256_loadu_ps(biases + n_offset + 8);
      } else {
        bias0 = _mm256_setzero_ps();
        bias1 = _mm256_setzero_ps();
      }
    } else {
      LoadPartial16I32(zero_point_corrections + n_offset, n_remaining, zp_corr0,
                       zp_corr1);
      LoadPartial16F32(output_scales + n_offset, n_remaining, scale0, scale1);
      if (biases != nullptr) {
        LoadPartial16F32(biases + n_offset, n_remaining, bias0, bias1);
      } else {
        bias0 = _mm256_setzero_ps();
        bias1 = _mm256_setzero_ps();
      }
    }
    const int8_t* weights_block = packed_weights + n_block * 9 * tap_stride;

    for (size_t y = 0; y < kBoardSize; ++y) {
      for (size_t x0 = 0; x0 < kBoardSize; x0 += 4) {
        __m256i acc[4][2];
        for (int r = 0; r < 4; ++r) {
          acc[r][0] = _mm256_setzero_si256();
          acc[r][1] = _mm256_setzero_si256();
        }
        for (size_t dy = 0; dy < 3; ++dy) {
          for (size_t dx = 0; dx < 3; ++dx) {
            const size_t tap = dy * 3 + dx;
            const uint8_t* input_row =
                pad1 + ((y + dy) * kPadSize + dx + x0) * padded_channels;
            Microkernel4x16Accum(input_row, padded_channels,
                                 weights_block + tap * tap_stride,
                                 channel_groups, 0, acc);
          }
        }
        for (size_t r = 0; r < 4; ++r) {
          __m256 v0 = _mm256_fmadd_ps(
              _mm256_cvtepi32_ps(_mm256_sub_epi32(acc[r][0], zp_corr0)),
              scale0,
              bias0);
          __m256 v1 = _mm256_fmadd_ps(
              _mm256_cvtepi32_ps(_mm256_sub_epi32(acc[r][1], zp_corr1)),
              scale1,
              bias1);
          if (activation != ACTIVATION_NONE) {
            v0 = ApplyActivationAvx(v0, activation);
            v1 = ApplyActivationAvx(v1, activation);
          }
          float* destination = output_nhwc +
                               (y * kBoardSize + x0 + r) * output_channels +
                               n_offset;
          if (full_n) {
            _mm256_storeu_ps(destination, v0);
            _mm256_storeu_ps(destination + 8, v1);
          } else {
            StorePartial16F32(destination, n_remaining, v0, v1);
          }
        }
      }
    }
  }
}

namespace {

template <ActivationFunction Act>
void GemmDynamicEpilogueAvxImpl(
    size_t row_begin, size_t row_end, size_t outputs, size_t inputs,
    const uint8_t* quantized_input, const float* row_scales,
    const float* row_mins, const int8_t* packed_weights,
    const float* weight_scales, const float* weight_sum_scaled,
    const float* biases, ActivationFunction activation, float* output) {
  const size_t k_full = inputs / 4;
  const size_t k_rem = inputs & 3;
  const size_t k_groups = (inputs + 3) / 4;
  const size_t n_blocks = (outputs + 15) / 16;
  const size_t weights_block_stride = k_groups * 64;

  for (size_t row = row_begin; row < row_end; row += 4) {
    const size_t row_count = MinSize(4, row_end - row);
    for (size_t n_block = 0; n_block < n_blocks; ++n_block) {
      const size_t n_offset = n_block * 16;
      const size_t n_remaining = outputs - n_offset;
      const bool full_n = (n_remaining >= 16);
      __m256 ws0, ws1, wsum0, wsum1, bias0, bias1;
      if (full_n) {
        ws0 = _mm256_loadu_ps(weight_scales + n_offset);
        ws1 = _mm256_loadu_ps(weight_scales + n_offset + 8);
        wsum0 = _mm256_loadu_ps(weight_sum_scaled + n_offset);
        wsum1 = _mm256_loadu_ps(weight_sum_scaled + n_offset + 8);
        if (biases != nullptr) {
          bias0 = _mm256_loadu_ps(biases + n_offset);
          bias1 = _mm256_loadu_ps(biases + n_offset + 8);
        } else {
          bias0 = _mm256_setzero_ps();
          bias1 = _mm256_setzero_ps();
        }
      } else {
        LoadPartial16F32(weight_scales + n_offset, n_remaining, ws0, ws1);
        LoadPartial16F32(weight_sum_scaled + n_offset, n_remaining, wsum0,
                         wsum1);
        if (biases != nullptr) {
          LoadPartial16F32(biases + n_offset, n_remaining, bias0, bias1);
        } else {
          bias0 = _mm256_setzero_ps();
          bias1 = _mm256_setzero_ps();
        }
      }

      const int8_t* weights_ptr =
          packed_weights + n_block * weights_block_stride;
      __m256i acc[4][2];
      for (size_t r = 0; r < row_count; ++r) {
        acc[r][0] = _mm256_setzero_si256();
        acc[r][1] = _mm256_setzero_si256();
      }
      if (row_count == 4) {
        Microkernel4x16Accum(quantized_input + row * inputs, inputs,
                             weights_ptr, k_full, k_rem, acc);
      } else {
        for (size_t k_group = 0; k_group < k_full; ++k_group) {
          const __m256i b0 =
              _mm256_load_si256(reinterpret_cast<const __m256i*>(weights_ptr));
          const __m256i b1 = _mm256_load_si256(
              reinterpret_cast<const __m256i*>(weights_ptr + 32));
          const size_t offset = k_group * 4;
          for (size_t r = 0; r < row_count; ++r) {
            const __m256i av = _mm256_set1_epi32(
                LoadU32(quantized_input + (row + r) * inputs + offset));
            acc[r][0] = DpbusdAvx(acc[r][0], av, b0);
            acc[r][1] = DpbusdAvx(acc[r][1], av, b1);
          }
          weights_ptr += 64;
        }
        if (k_rem > 0) {
          const __m256i b0 =
              _mm256_load_si256(reinterpret_cast<const __m256i*>(weights_ptr));
          const __m256i b1 = _mm256_load_si256(
              reinterpret_cast<const __m256i*>(weights_ptr + 32));
          const size_t offset = k_full * 4;
          for (size_t r = 0; r < row_count; ++r) {
            const __m256i av = _mm256_set1_epi32(LoadTailU32(
                quantized_input + (row + r) * inputs + offset, k_rem));
            acc[r][0] = DpbusdAvx(acc[r][0], av, b0);
            acc[r][1] = DpbusdAvx(acc[r][1], av, b1);
          }
        }
      }

      for (size_t r = 0; r < row_count; ++r) {
        const __m256 rs = _mm256_set1_ps(row_scales[row + r]);
        const __m256 rm = _mm256_set1_ps(row_mins[row + r]);
        __m256 v0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc[r][0]),
                                    _mm256_mul_ps(rs, ws0),
                                    _mm256_fmadd_ps(rm, wsum0, bias0));
        __m256 v1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc[r][1]),
                                    _mm256_mul_ps(rs, ws1),
                                    _mm256_fmadd_ps(rm, wsum1, bias1));
        if constexpr (Act != ACTIVATION_NONE) {
          const ActivationFunction act =
              Act == ACTIVATION_DEFAULT ? activation : Act;
          v0 = ApplyActivationAvx(v0, act);
          v1 = ApplyActivationAvx(v1, act);
        } else {
          (void)activation;
        }
        float* destination = output + (row + r) * outputs + n_offset;
        if (full_n) {
          _mm256_storeu_ps(destination, v0);
          _mm256_storeu_ps(destination + 8, v1);
        } else {
          StorePartial16F32(destination, n_remaining, v0, v1);
        }
      }
    }
  }
}

template <ActivationFunction Act>
void GemmEpilogueQuantizeAvxImpl(
    size_t row_begin, size_t row_end, size_t outputs, size_t inputs,
    const uint8_t* quantized_input, const int8_t* packed_weights,
    const float* output_scales, const int32_t* zero_point_corrections,
    const float* biases, ActivationFunction activation, float out_inverse_scale,
    float out_zero_point, uint8_t* quantized_output) {
  const size_t k_full = inputs / 4;
  const size_t k_rem = inputs & 3;
  const size_t k_groups = (inputs + 3) / 4;
  const size_t n_blocks = (outputs + 15) / 16;
  const size_t weights_block_stride = k_groups * 64;
  const __m256 out_inv_vec = _mm256_set1_ps(out_inverse_scale);
  const __m256 out_zp_vec = _mm256_set1_ps(out_zero_point);

  for (size_t row = row_begin; row < row_end; row += 4) {
    const size_t row_count = MinSize(4, row_end - row);
    for (size_t n_block = 0; n_block < n_blocks; ++n_block) {
      const size_t n_offset = n_block * 16;
      const size_t n_remaining = outputs - n_offset;
      const bool full_n = (n_remaining >= 16);
      __m256i zp_corr0, zp_corr1;
      __m256 scale0, scale1, bias0, bias1;
      if (full_n) {
        zp_corr0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(
            zero_point_corrections + n_offset));
        zp_corr1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(
            zero_point_corrections + n_offset + 8));
        scale0 = _mm256_loadu_ps(output_scales + n_offset);
        scale1 = _mm256_loadu_ps(output_scales + n_offset + 8);
        if (biases != nullptr) {
          bias0 = _mm256_loadu_ps(biases + n_offset);
          bias1 = _mm256_loadu_ps(biases + n_offset + 8);
        } else {
          bias0 = _mm256_setzero_ps();
          bias1 = _mm256_setzero_ps();
        }
      } else {
        LoadPartial16I32(zero_point_corrections + n_offset, n_remaining,
                         zp_corr0, zp_corr1);
        LoadPartial16F32(output_scales + n_offset, n_remaining, scale0, scale1);
        if (biases != nullptr) {
          LoadPartial16F32(biases + n_offset, n_remaining, bias0, bias1);
        } else {
          bias0 = _mm256_setzero_ps();
          bias1 = _mm256_setzero_ps();
        }
      }

      const int8_t* weights_ptr =
          packed_weights + n_block * weights_block_stride;
      __m256i acc[4][2];
      for (size_t r = 0; r < row_count; ++r) {
        acc[r][0] = _mm256_setzero_si256();
        acc[r][1] = _mm256_setzero_si256();
      }
      if (row_count == 4) {
        Microkernel4x16Accum(quantized_input + row * inputs, inputs,
                             weights_ptr, k_full, k_rem, acc);
      } else {
        for (size_t k_group = 0; k_group < k_full; ++k_group) {
          const __m256i b0 =
              _mm256_load_si256(reinterpret_cast<const __m256i*>(weights_ptr));
          const __m256i b1 = _mm256_load_si256(
              reinterpret_cast<const __m256i*>(weights_ptr + 32));
          const size_t offset = k_group * 4;
          for (size_t r = 0; r < row_count; ++r) {
            const __m256i av = _mm256_set1_epi32(
                LoadU32(quantized_input + (row + r) * inputs + offset));
            acc[r][0] = DpbusdAvx(acc[r][0], av, b0);
            acc[r][1] = DpbusdAvx(acc[r][1], av, b1);
          }
          weights_ptr += 64;
        }
        if (k_rem > 0) {
          const __m256i b0 =
              _mm256_load_si256(reinterpret_cast<const __m256i*>(weights_ptr));
          const __m256i b1 = _mm256_load_si256(
              reinterpret_cast<const __m256i*>(weights_ptr + 32));
          const size_t offset = k_full * 4;
          for (size_t r = 0; r < row_count; ++r) {
            const __m256i av = _mm256_set1_epi32(LoadTailU32(
                quantized_input + (row + r) * inputs + offset, k_rem));
            acc[r][0] = DpbusdAvx(acc[r][0], av, b0);
            acc[r][1] = DpbusdAvx(acc[r][1], av, b1);
          }
        }
      }

      for (size_t r = 0; r < row_count; ++r) {
        __m256 v0 = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(_mm256_sub_epi32(acc[r][0], zp_corr0)), scale0,
            bias0);
        __m256 v1 = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(_mm256_sub_epi32(acc[r][1], zp_corr1)), scale1,
            bias1);
        if constexpr (Act != ACTIVATION_NONE) {
          const ActivationFunction act =
              Act == ACTIVATION_DEFAULT ? activation : Act;
          v0 = ApplyActivationAvx(v0, act);
          v1 = ApplyActivationAvx(v1, act);
        } else {
          (void)activation;
        }
        uint8_t* destination =
            quantized_output + (row + r) * outputs + n_offset;
        if (full_n) {
          StoreQuantized16(v0, v1, out_inv_vec, out_zp_vec, destination);
        } else {
          alignas(32) uint8_t tmp[16];
          StoreQuantized16(v0, v1, out_inv_vec, out_zp_vec, tmp);
          std::memcpy(destination, tmp, n_remaining);
        }
      }
    }
  }
}

}  // namespace

void GemmDynamicEpilogueAvx(size_t row_begin, size_t row_end, size_t outputs,
                            size_t inputs, const uint8_t* quantized_input,
                            const float* row_scales, const float* row_mins,
                            const int8_t* packed_weights,
                            const float* weight_scales,
                            const float* weight_sum_scaled, const float* biases,
                            ActivationFunction activation, float* output) {
#define LC0_VNNI_DYNAMIC_CASE(ENUM, NAME)                                   \
  case ENUM:                                                                \
    GemmDynamicEpilogueAvxImpl<ENUM>(                                       \
        row_begin, row_end, outputs, inputs, quantized_input, row_scales,   \
        row_mins, packed_weights, weight_scales, weight_sum_scaled, biases, \
        activation, output);                                                \
    break;
  switch (activation) {
    LC0_VNNI_DYNAMIC_CASE(ACTIVATION_NONE, NONE)
    LC0_VNNI_DYNAMIC_CASE(ACTIVATION_RELU, RELU)
    LC0_VNNI_DYNAMIC_CASE(ACTIVATION_RELU_2, RELU_2)
    LC0_VNNI_DYNAMIC_CASE(ACTIVATION_MISH, MISH)
    LC0_VNNI_DYNAMIC_CASE(ACTIVATION_SELU, SELU)
    LC0_VNNI_DYNAMIC_CASE(ACTIVATION_SWISH, SWISH)
    default:
      LC0_VNNI_DYNAMIC_CASE(ACTIVATION_DEFAULT, DEFAULT)
  }
#undef LC0_VNNI_DYNAMIC_CASE
}

void GemmEpilogueQuantizeAvx(size_t row_begin, size_t row_end, size_t outputs,
                             size_t inputs, const uint8_t* quantized_input,
                             const int8_t* packed_weights,
                             const float* output_scales,
                             const int32_t* zero_point_corrections,
                             const float* biases, ActivationFunction activation,
                             float out_inverse_scale, float out_zero_point,
                             uint8_t* quantized_output) {
#define LC0_VNNI_QUANT_CASE(ENUM)                                             \
  case ENUM:                                                                  \
    GemmEpilogueQuantizeAvxImpl<ENUM>(                                        \
        row_begin, row_end, outputs, inputs, quantized_input, packed_weights, \
        output_scales, zero_point_corrections, biases, activation,            \
        out_inverse_scale, out_zero_point, quantized_output);                 \
    break;
  switch (activation) {
    LC0_VNNI_QUANT_CASE(ACTIVATION_NONE)
    LC0_VNNI_QUANT_CASE(ACTIVATION_RELU)
    LC0_VNNI_QUANT_CASE(ACTIVATION_RELU_2)
    LC0_VNNI_QUANT_CASE(ACTIVATION_MISH)
    LC0_VNNI_QUANT_CASE(ACTIVATION_SELU)
    LC0_VNNI_QUANT_CASE(ACTIVATION_SWISH)
    default:
      LC0_VNNI_QUANT_CASE(ACTIVATION_DEFAULT)
  }
#undef LC0_VNNI_QUANT_CASE
}

void QuantizeDynamicRowsAvx(size_t rows, size_t inputs, const float* input,
                            uint8_t* q_out, float* row_scales,
                            float* row_mins) {
  for (size_t r = 0; r < rows; ++r) {
    if (inputs == 0) {
      row_scales[r] = 0.0f;
      row_mins[r] = 0.0f;
      continue;
    }
    const float* row = input + r * inputs;
    uint8_t* qrow = q_out + r * inputs;
    __m256 mn0 = _mm256_set1_ps(row[0]);
    __m256 mx0 = mn0;
    __m256 mn1 = mn0;
    __m256 mx1 = mx0;
    size_t c = 0;
    for (; c + 16 <= inputs; c += 16) {
      const __m256 v0 = _mm256_loadu_ps(row + c);
      const __m256 v1 = _mm256_loadu_ps(row + c + 8);
      mn0 = _mm256_min_ps(mn0, v0);
      mx0 = _mm256_max_ps(mx0, v0);
      mn1 = _mm256_min_ps(mn1, v1);
      mx1 = _mm256_max_ps(mx1, v1);
    }
    for (; c + 8 <= inputs; c += 8) {
      const __m256 v0 = _mm256_loadu_ps(row + c);
      mn0 = _mm256_min_ps(mn0, v0);
      mx0 = _mm256_max_ps(mx0, v0);
    }
    float mn = HminPsAvx(_mm256_min_ps(mn0, mn1));
    float mx = HmaxPsAvx(_mm256_max_ps(mx0, mx1));
    for (; c < inputs; ++c) {
      if (row[c] < mn) mn = row[c];
      if (row[c] > mx) mx = row[c];
    }
    const float range = mx - mn;
    const float scale = (range > 1e-12f) ? (range * (1.0f / 255.0f)) : 0.0f;
    const float inv_scale = (range > 1e-12f) ? (255.0f / range) : 0.0f;
    row_scales[r] = scale;
    row_mins[r] = mn;
    QuantizeToUint8Avx(inputs, row, inv_scale, -mn * inv_scale, qrow);
  }
}

void LayerNorm2DWithSkipAndQuantizeAvx(
    size_t rows, size_t channels, float* data, float alpha, const float* skip,
    const float* gammas, const float* betas, float epsilon,
    uint8_t* quantized_out, float inverse_scale, float zero_point,
    uint8_t* dyn_quantized_out, float* dyn_scales, float* dyn_mins) {
  const __m256 alpha_vec = _mm256_set1_ps(alpha);
  const __m256 inv_scale_vec = _mm256_set1_ps(inverse_scale);
  const __m256 zp_vec = _mm256_set1_ps(zero_point);
  const float inv_c = 1.0f / static_cast<float>(channels);

  for (size_t r = 0; r < rows; ++r) {
    float* row = data + r * channels;
    __m256 sum0 = _mm256_setzero_ps();
    __m256 sum1 = _mm256_setzero_ps();
    size_t c = 0;
    if (skip != nullptr) {
      const float* srow = skip + r * channels;
      for (; c + 16 <= channels; c += 16) {
        const __m256 a = _mm256_fmadd_ps(_mm256_loadu_ps(row + c), alpha_vec,
                                         _mm256_loadu_ps(srow + c));
        const __m256 b =
            _mm256_fmadd_ps(_mm256_loadu_ps(row + c + 8), alpha_vec,
                            _mm256_loadu_ps(srow + c + 8));
        _mm256_storeu_ps(row + c, a);
        _mm256_storeu_ps(row + c + 8, b);
        sum0 = _mm256_add_ps(sum0, a);
        sum1 = _mm256_add_ps(sum1, b);
      }
      for (; c + 8 <= channels; c += 8) {
        const __m256 a = _mm256_fmadd_ps(_mm256_loadu_ps(row + c), alpha_vec,
                                         _mm256_loadu_ps(srow + c));
        _mm256_storeu_ps(row + c, a);
        sum0 = _mm256_add_ps(sum0, a);
      }
      if (c < channels) {
        const size_t rem = channels - c;
        const __m256 a =
            _mm256_fmadd_ps(LoadPartialPsAvx(row + c, rem), alpha_vec,
                            LoadPartialPsAvx(srow + c, rem));
        StorePartialPsAvx(row + c, a, rem);
        sum0 = _mm256_add_ps(sum0, a);
      }
    } else {
      for (; c + 16 <= channels; c += 16) {
        const __m256 a = _mm256_mul_ps(_mm256_loadu_ps(row + c), alpha_vec);
        const __m256 b = _mm256_mul_ps(_mm256_loadu_ps(row + c + 8), alpha_vec);
        _mm256_storeu_ps(row + c, a);
        _mm256_storeu_ps(row + c + 8, b);
        sum0 = _mm256_add_ps(sum0, a);
        sum1 = _mm256_add_ps(sum1, b);
      }
      for (; c + 8 <= channels; c += 8) {
        const __m256 a = _mm256_mul_ps(_mm256_loadu_ps(row + c), alpha_vec);
        _mm256_storeu_ps(row + c, a);
        sum0 = _mm256_add_ps(sum0, a);
      }
      if (c < channels) {
        const size_t rem = channels - c;
        const __m256 a =
            _mm256_mul_ps(LoadPartialPsAvx(row + c, rem), alpha_vec);
        StorePartialPsAvx(row + c, a, rem);
        sum0 = _mm256_add_ps(sum0, a);
      }
    }

    const float mean = HsumPsAvx(_mm256_add_ps(sum0, sum1)) * inv_c;
    const __m256 mean_vec = _mm256_set1_ps(mean);
    __m256 var0 = _mm256_setzero_ps();
    __m256 var1 = _mm256_setzero_ps();
    c = 0;
    for (; c + 16 <= channels; c += 16) {
      const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(row + c), mean_vec);
      const __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(row + c + 8), mean_vec);
      var0 = _mm256_fmadd_ps(d0, d0, var0);
      var1 = _mm256_fmadd_ps(d1, d1, var1);
    }
    for (; c + 8 <= channels; c += 8) {
      const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(row + c), mean_vec);
      var0 = _mm256_fmadd_ps(d0, d0, var0);
    }
    float tail_var = 0.0f;
    for (; c < channels; ++c) {
      const float d = row[c] - mean;
      tail_var += d * d;
    }
    const float var = (HsumPsAvx(_mm256_add_ps(var0, var1)) + tail_var) * inv_c;
    const float inv_std = _mm_cvtss_f32(
        _mm_div_ss(_mm_set_ss(1.0f), _mm_sqrt_ss(_mm_set_ss(var + epsilon))));
    const __m256 inv_std_vec = _mm256_set1_ps(inv_std);
    uint8_t* qrow = quantized_out ? (quantized_out + r * channels) : nullptr;

    if (dyn_quantized_out != nullptr) {
      __m256 mn_v = _mm256_set1_ps(1e30f);
      __m256 mx_v = _mm256_set1_ps(-1e30f);
      float tail_mn = 1e30f;
      float tail_mx = -1e30f;
      c = 0;
      for (; c + 16 <= channels; c += 16) {
        const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(row + c), mean_vec);
        const __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(row + c + 8), mean_vec);
        const __m256 out0 = _mm256_fmadd_ps(_mm256_mul_ps(d0, inv_std_vec),
                                            _mm256_loadu_ps(gammas + c),
                                            _mm256_loadu_ps(betas + c));
        const __m256 out1 = _mm256_fmadd_ps(_mm256_mul_ps(d1, inv_std_vec),
                                            _mm256_loadu_ps(gammas + c + 8),
                                            _mm256_loadu_ps(betas + c + 8));
        _mm256_storeu_ps(row + c, out0);
        _mm256_storeu_ps(row + c + 8, out1);
        if (qrow) StoreQuantized16(out0, out1, inv_scale_vec, zp_vec, qrow + c);
        mn_v = _mm256_min_ps(mn_v, _mm256_min_ps(out0, out1));
        mx_v = _mm256_max_ps(mx_v, _mm256_max_ps(out0, out1));
      }
      for (; c + 8 <= channels; c += 8) {
        const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(row + c), mean_vec);
        const __m256 out0 = _mm256_fmadd_ps(_mm256_mul_ps(d0, inv_std_vec),
                                            _mm256_loadu_ps(gammas + c),
                                            _mm256_loadu_ps(betas + c));
        _mm256_storeu_ps(row + c, out0);
        if (qrow) StoreQuantized8(out0, inv_scale_vec, zp_vec, qrow + c);
        mn_v = _mm256_min_ps(mn_v, out0);
        mx_v = _mm256_max_ps(mx_v, out0);
      }
      for (; c < channels; ++c) {
        const float val = (row[c] - mean) * inv_std * gammas[c] + betas[c];
        row[c] = val;
        if (qrow) qrow[c] = QuantizeScalarU8(val, inverse_scale, zero_point);
        if (val < tail_mn) tail_mn = val;
        if (val > tail_mx) tail_mx = val;
      }
      const float vec_mn = HminPsAvx(mn_v);
      const float vec_mx = HmaxPsAvx(mx_v);
      const float mn = vec_mn < tail_mn ? vec_mn : tail_mn;
      const float mx = vec_mx > tail_mx ? vec_mx : tail_mx;
      const float range = mx - mn;
      const float d_scale = (range > 1e-12f) ? (range * (1.0f / 255.0f)) : 0.0f;
      const float d_inv = (range > 1e-12f) ? (255.0f / range) : 0.0f;
      dyn_scales[r] = d_scale;
      dyn_mins[r] = mn;
      QuantizeToUint8Avx(channels, row, d_inv, -mn * d_inv,
                         dyn_quantized_out + r * channels);
    } else {
      c = 0;
      for (; c + 16 <= channels; c += 16) {
        const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(row + c), mean_vec);
        const __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(row + c + 8), mean_vec);
        const __m256 out0 = _mm256_fmadd_ps(_mm256_mul_ps(d0, inv_std_vec),
                                            _mm256_loadu_ps(gammas + c),
                                            _mm256_loadu_ps(betas + c));
        const __m256 out1 = _mm256_fmadd_ps(_mm256_mul_ps(d1, inv_std_vec),
                                            _mm256_loadu_ps(gammas + c + 8),
                                            _mm256_loadu_ps(betas + c + 8));
        _mm256_storeu_ps(row + c, out0);
        _mm256_storeu_ps(row + c + 8, out1);
        if (qrow) StoreQuantized16(out0, out1, inv_scale_vec, zp_vec, qrow + c);
      }
      for (; c + 8 <= channels; c += 8) {
        const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(row + c), mean_vec);
        const __m256 out0 = _mm256_fmadd_ps(_mm256_mul_ps(d0, inv_std_vec),
                                            _mm256_loadu_ps(gammas + c),
                                            _mm256_loadu_ps(betas + c));
        _mm256_storeu_ps(row + c, out0);
        if (qrow) StoreQuantized8(out0, inv_scale_vec, zp_vec, qrow + c);
      }
      for (; c < channels; ++c) {
        const float val = (row[c] - mean) * inv_std * gammas[c] + betas[c];
        row[c] = val;
        if (qrow) qrow[c] = QuantizeScalarU8(val, inverse_scale, zero_point);
      }
    }
  }
}

void LayerNormAndDynamicQuantizeAvx(size_t rows, size_t channels,
                                    size_t quant_group_size, const float* input,
                                    const float* gammas, const float* betas,
                                    float epsilon, uint8_t* q_out,
                                    float* group_scales, float* group_mins) {
  const float inv_c = 1.0f / static_cast<float>(channels);
  const size_t num_groups = channels / quant_group_size;

  for (size_t r = 0; r < rows; ++r) {
    const float* row = input + r * channels;
    __m256 sum0 = _mm256_setzero_ps();
    __m256 sum1 = _mm256_setzero_ps();
    size_t c = 0;
    for (; c + 16 <= channels; c += 16) {
      sum0 = _mm256_add_ps(sum0, _mm256_loadu_ps(row + c));
      sum1 = _mm256_add_ps(sum1, _mm256_loadu_ps(row + c + 8));
    }
    for (; c + 8 <= channels; c += 8) {
      sum0 = _mm256_add_ps(sum0, _mm256_loadu_ps(row + c));
    }
    float tail_sum = 0.0f;
    for (; c < channels; ++c) tail_sum += row[c];
    const float mean =
        (HsumPsAvx(_mm256_add_ps(sum0, sum1)) + tail_sum) * inv_c;
    const __m256 mean_vec = _mm256_set1_ps(mean);

    __m256 var0 = _mm256_setzero_ps();
    __m256 var1 = _mm256_setzero_ps();
    c = 0;
    for (; c + 16 <= channels; c += 16) {
      const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(row + c), mean_vec);
      const __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(row + c + 8), mean_vec);
      var0 = _mm256_fmadd_ps(d0, d0, var0);
      var1 = _mm256_fmadd_ps(d1, d1, var1);
    }
    for (; c + 8 <= channels; c += 8) {
      const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(row + c), mean_vec);
      var0 = _mm256_fmadd_ps(d0, d0, var0);
    }
    float tail_var = 0.0f;
    for (; c < channels; ++c) {
      const float d = row[c] - mean;
      tail_var += d * d;
    }
    const float var = (HsumPsAvx(_mm256_add_ps(var0, var1)) + tail_var) * inv_c;
    const float inv_std = _mm_cvtss_f32(
        _mm_div_ss(_mm_set_ss(1.0f), _mm_sqrt_ss(_mm_set_ss(var + epsilon))));
    const __m256 inv_std_vec = _mm256_set1_ps(inv_std);

    for (size_t g = 0; g < num_groups; ++g) {
      const size_t base_c = g * quant_group_size;
      const float* r_g = row + base_c;
      const float* gam_g = gammas + base_c;
      const float* bet_g = betas + base_c;
      uint8_t* q_g = q_out + (r * num_groups + g) * quant_group_size;
      if (quant_group_size <= 256) {
        alignas(32) float norm_buf[256];
        __m256 mn_v = _mm256_set1_ps(1e30f);
        __m256 mx_v = _mm256_set1_ps(-1e30f);
        size_t j = 0;
        for (; j + 8 <= quant_group_size; j += 8) {
          const __m256 d = _mm256_sub_ps(_mm256_loadu_ps(r_g + j), mean_vec);
          const __m256 out = _mm256_fmadd_ps(_mm256_mul_ps(d, inv_std_vec),
                                             _mm256_loadu_ps(gam_g + j),
                                             _mm256_loadu_ps(bet_g + j));
          _mm256_store_ps(norm_buf + j, out);
          mn_v = _mm256_min_ps(mn_v, out);
          mx_v = _mm256_max_ps(mx_v, out);
        }
        float mn = HminPsAvx(mn_v);
        float mx = HmaxPsAvx(mx_v);
        for (; j < quant_group_size; ++j) {
          const float val = (r_g[j] - mean) * inv_std * gam_g[j] + bet_g[j];
          norm_buf[j] = val;
          if (val < mn) mn = val;
          if (val > mx) mx = val;
        }
        const float range = mx - mn;
        const float scale = (range > 1e-12f) ? (range * (1.0f / 255.0f)) : 0.0f;
        const float inv_scale = (range > 1e-12f) ? (255.0f / range) : 0.0f;
        group_scales[r * num_groups + g] = scale;
        group_mins[r * num_groups + g] = mn;
        QuantizeToUint8Avx(quant_group_size, norm_buf, inv_scale,
                           -mn * inv_scale, q_g);
      } else {
        __m256 mn_v = _mm256_set1_ps(1e30f);
        __m256 mx_v = _mm256_set1_ps(-1e30f);
        float tail_mn = 1e30f;
        float tail_mx = -1e30f;
        size_t j = 0;
        for (; j + 8 <= quant_group_size; j += 8) {
          const __m256 d = _mm256_sub_ps(_mm256_loadu_ps(r_g + j), mean_vec);
          const __m256 out = _mm256_fmadd_ps(_mm256_mul_ps(d, inv_std_vec),
                                             _mm256_loadu_ps(gam_g + j),
                                             _mm256_loadu_ps(bet_g + j));
          mn_v = _mm256_min_ps(mn_v, out);
          mx_v = _mm256_max_ps(mx_v, out);
        }
        for (; j < quant_group_size; ++j) {
          const float val = (r_g[j] - mean) * inv_std * gam_g[j] + bet_g[j];
          if (val < tail_mn) tail_mn = val;
          if (val > tail_mx) tail_mx = val;
        }
        const float vec_mn = HminPsAvx(mn_v);
        const float vec_mx = HmaxPsAvx(mx_v);
        const float mn = vec_mn < tail_mn ? vec_mn : tail_mn;
        const float mx = vec_mx > tail_mx ? vec_mx : tail_mx;
        const float range = mx - mn;
        const float scale = (range > 1e-12f) ? (range * (1.0f / 255.0f)) : 0.0f;
        const float inv_scale = (range > 1e-12f) ? (255.0f / range) : 0.0f;
        group_scales[r * num_groups + g] = scale;
        group_mins[r * num_groups + g] = mn;
        const __m256 inv_vec = _mm256_set1_ps(inv_scale);
        const __m256 offset_vec = _mm256_set1_ps(-mn * inv_scale);
        j = 0;
        for (; j + 16 <= quant_group_size; j += 16) {
          const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(r_g + j), mean_vec);
          const __m256 d1 =
              _mm256_sub_ps(_mm256_loadu_ps(r_g + j + 8), mean_vec);
          const __m256 out0 = _mm256_fmadd_ps(_mm256_mul_ps(d0, inv_std_vec),
                                              _mm256_loadu_ps(gam_g + j),
                                              _mm256_loadu_ps(bet_g + j));
          const __m256 out1 = _mm256_fmadd_ps(_mm256_mul_ps(d1, inv_std_vec),
                                              _mm256_loadu_ps(gam_g + j + 8),
                                              _mm256_loadu_ps(bet_g + j + 8));
          StoreQuantized16(out0, out1, inv_vec, offset_vec, q_g + j);
        }
        for (; j + 8 <= quant_group_size; j += 8) {
          const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(r_g + j), mean_vec);
          const __m256 out0 = _mm256_fmadd_ps(_mm256_mul_ps(d0, inv_std_vec),
                                              _mm256_loadu_ps(gam_g + j),
                                              _mm256_loadu_ps(bet_g + j));
          StoreQuantized8(out0, inv_vec, offset_vec, q_g + j);
        }
        for (; j < quant_group_size; ++j) {
          const float val = (r_g[j] - mean) * inv_std * gam_g[j] + bet_g[j];
          q_g[j] = QuantizeScalarU8(val, inv_scale, -mn * inv_scale);
        }
      }
    }
  }
}

void WinoTransformQuantizeAvx(size_t row_begin, size_t row_end, size_t rows,
                              size_t channels, const float* input_nchw,
                              uint8_t* vq_out, float* row_scales,
                              float* row_mins) {
  constexpr size_t kTiles = 16;
  constexpr size_t kPoints = 16;
  const __m256i lane_base = _mm256_set_epi32(7 * 64, 6 * 64, 5 * 64, 4 * 64,
                                             3 * 64, 2 * 64, 1 * 64, 0 * 64);
  const __m256 sign_bit = _mm256_set1_ps(-0.0f);
  const __m256i q_min = _mm256_set1_epi32(-127);
  const __m256i q_max = _mm256_set1_epi32(127);
  const __m256i q_bias = _mm256_set1_epi32(128);
  for (size_t r = row_begin; r < row_end; ++r) {
    const size_t n = r / kTiles;
    const int t = static_cast<int>(r % kTiles);
    const int ti = t / 4, tj = t % 4;
    int off[16];
    for (int y = 0; y < 4; ++y) {
      for (int x = 0; x < 4; ++x) {
        const int py = 2 * ti + y - 1;
        const int px = 2 * tj + x - 1;
        off[y * 4 + x] =
            (py >= 0 && py < 8 && px >= 0 && px < 8) ? py * 8 + px : -1;
      }
    }
    const float* board_base = input_nchw + n * channels * kSquares;
    const size_t full_blocks = channels / 8;
    __m256 amax_v[kPoints];
    for (size_t p = 0; p < kPoints; ++p) amax_v[p] = _mm256_setzero_ps();
    for (size_t b = 0; b < full_blocks; ++b) {
      const float* block_base = board_base + b * 8 * kSquares;
      __m256 dd[4][4];
      for (int y = 0; y < 4; ++y) {
        for (int x = 0; x < 4; ++x) {
          if (off[y * 4 + x] < 0) {
            dd[y][x] = _mm256_setzero_ps();
          } else {
            dd[y][x] = _mm256_i32gather_ps(
                block_base,
                _mm256_add_epi32(lane_base, _mm256_set1_epi32(off[y * 4 + x])),
                4);
          }
        }
      }
      __m256 vv[kPoints];
      WinoTransformLanes8Avx(dd, vv);
      for (size_t p = 0; p < kPoints; ++p) {
        amax_v[p] = _mm256_max_ps(amax_v[p], _mm256_andnot_ps(sign_bit, vv[p]));
      }
    }
    float amax[kPoints];
    for (size_t p = 0; p < kPoints; ++p) {
      amax[p] = HmaxPsAvx(amax_v[p]);
    }
    for (size_t c = full_blocks * 8; c < channels; ++c) {
      float vv[kPoints];
      WinoTransformScalarAvx(board_base + c * kSquares, ti, tj, vv);
      for (size_t p = 0; p < kPoints; ++p) {
        const float a = vv[p] >= 0.0f ? vv[p] : -vv[p];
        if (a > amax[p]) amax[p] = a;
      }
    }
    float inv[kPoints];
    for (size_t p = 0; p < kPoints; ++p) {
      float scale = amax[p] / 127.0f;
      if (!(scale >= 1e-6f)) scale = 1e-6f;
      row_scales[p * rows + r] = scale;
      row_mins[p * rows + r] = -128.0f * scale;
      inv[p] = 1.0f / scale;
    }
    for (size_t b = 0; b < full_blocks; ++b) {
      const float* block_base = board_base + b * 8 * kSquares;
      __m256 dd[4][4];
      for (int y = 0; y < 4; ++y) {
        for (int x = 0; x < 4; ++x) {
          if (off[y * 4 + x] < 0) {
            dd[y][x] = _mm256_setzero_ps();
          } else {
            dd[y][x] = _mm256_i32gather_ps(
                block_base,
                _mm256_add_epi32(lane_base, _mm256_set1_epi32(off[y * 4 + x])),
                4);
          }
        }
      }
      __m256 vv[kPoints];
      WinoTransformLanes8Avx(dd, vv);
      for (size_t p = 0; p < kPoints; ++p) {
        const __m256 qf = _mm256_mul_ps(vv[p], _mm256_set1_ps(inv[p]));
        __m256i qi = _mm256_cvtps_epi32(
            _mm256_round_ps(qf, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        qi = _mm256_max_epi32(_mm256_min_epi32(qi, q_max), q_min);
        qi = _mm256_add_epi32(qi, q_bias);
        const __m128i lo = _mm256_castsi256_si128(qi);
        const __m128i hi = _mm256_extracti128_si256(qi, 1);
        const __m128i u16 = _mm_packus_epi32(lo, hi);
        const __m128i u8 = _mm_packus_epi16(u16, u16);
        _mm_storel_epi64(reinterpret_cast<__m128i*>(
                             vq_out + (p * rows + r) * channels + b * 8),
                         u8);
      }
    }
    for (size_t c = full_blocks * 8; c < channels; ++c) {
      float vv[kPoints];
      WinoTransformScalarAvx(board_base + c * kSquares, ti, tj, vv);
      for (size_t p = 0; p < kPoints; ++p) {
        int qi = RoundHalfEvenAvx(vv[p] * inv[p]);
        if (qi > 127) qi = 127;
        if (qi < -127) qi = -127;
        vq_out[(p * rows + r) * channels + c] = static_cast<uint8_t>(qi + 128);
      }
    }
  }
}

}  // namespace blas_backend
}  // namespace lczero
