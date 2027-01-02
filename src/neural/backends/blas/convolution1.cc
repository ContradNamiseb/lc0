/*
 This file is part of Leela Chess Zero.
 Copyright (C) 2018 The LCZero Authors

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

#include "neural/backends/blas/convolution1.h"
#include "neural/backends/blas/blas.h"

namespace lczero {
template <typename T>
using EigenMatrixMap =
    Eigen::Map<Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>>;
template <typename T>
using ConstEigenMatrixMap =
    Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>>;

#if defined(USE_BLAS) || defined(USE_BLAS_AVX)
template <>
void Convolution1<false>::Forward(
    const size_t batch_size, const size_t input_channels,
    const size_t output_channels, const float* input, const float* weights,
    float* output, blas_backend::BlasThreadPool* pool,
    blas_backend::SimdIsa simd_isa) {
#ifdef USE_BLAS
  if (simd_isa != blas_backend::SimdIsa::kNone)
#endif
  {
    // Zero-copy layout identity:
    //   weights[output_channels][input_channels] * batch_input[input_channels][64]
    //   = batch_output[output_channels][64].
    auto run_batches = [&](size_t batch_begin, size_t batch_end,
                           size_t /*tid*/) {
      blas_backend::BlasThreadPool* inner_pool =
          (batch_end - batch_begin == batch_size && batch_size == 1) ? pool
                                                                     : nullptr;
      for (size_t i = batch_begin; i < batch_end; ++i) {
        const float* batch_input = input + i * kSquares * input_channels;
        float* batch_output = output + i * kSquares * output_channels;
        blas_backend::RunGemmFp32(output_channels, kSquares, input_channels,
                                  weights, batch_input, nullptr,
                                  ACTIVATION_NONE, batch_output, inner_pool,
                                  simd_isa);
      }
    };
    if (pool && pool->num_threads() > 1 && batch_size >= 2) {
      pool->ParallelFor(batch_size, 1, run_batches);
    } else {
      run_batches(0, batch_size, 0);
    }
    return;
  }

#ifdef USE_BLAS
  for (size_t i = 0; i < batch_size; i++) {
    const float* batch_input = input + i * kSquares * input_channels;
    float* batch_output = output + i * kSquares * output_channels;
    cblas_sgemm(CblasRowMajor,         // Row major format
                CblasNoTrans,          // A not transposed
                CblasNoTrans,          // B not transposed
                (int)output_channels,  // M
                kSquares,              // N
                (int)input_channels,   // K
                1.0f,                  // Alpha
                weights,               // A
                (int)input_channels,   // lda, leading rank of A
                batch_input,           // B
                kSquares,              // ldb, leading rank of B
                0.0f,                  // beta
                batch_output,          // C
                kSquares);             // ldc, leading rank of C
  }
#endif
}
#endif

template <>
void Convolution1<true>::Forward(const size_t batch_size,
                                 const size_t input_channels,
                                 const size_t output_channels,
                                 const float* input, const float* weights,
                                 float* output,
                                 blas_backend::BlasThreadPool* /*pool*/,
                                 blas_backend::SimdIsa /*simd_isa*/) {
  for (size_t i = 0; i < batch_size; i++) {
    const float* batch_input = input + i * kSquares * input_channels;
    float* batch_output = output + i * kSquares * output_channels;
    auto C_mat = EigenMatrixMap<float>(batch_output, kSquares, output_channels);
    C_mat.noalias() =
        ConstEigenMatrixMap<float>(batch_input, kSquares, input_channels) *
        ConstEigenMatrixMap<float>(weights, input_channels, output_channels);
  }
}

}  // namespace lczero
