/*
 This file is part of Leela Chess Zero.
 Copyright (C) 2018-2019 The LCZero Authors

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
#include <cstring>

// clang-format off
// math.h include is workaround for Eigen trying to use math functions from global
// namespaces. math.h must be included before Eigen/Core.
#include <math.h>
#include <Eigen/Core>
// clang-format on

// Select the BLAS vendor based on defines

#ifdef USE_MKL
#include <mkl.h>
#define USE_BLAS_BATCHED_GEMM
#ifdef USE_MKL_STRIDED_BATCHED_GEMM
#define USE_BLAS_STRIDED_BATCHED_GEMM
#endif
namespace lczero {
using BlasInt = MKL_INT;
}  // namespace lczero
#else

#ifdef USE_OPENBLAS
#include <cblas.h>
#ifdef USE_OPENBLAS_BATCHED_GEMM
#define USE_BLAS_BATCHED_GEMM
#endif
#ifdef USE_OPENBLAS_STRIDED_BATCHED_GEMM
#define USE_BLAS_STRIDED_BATCHED_GEMM
#endif
namespace lczero {
using BlasInt = blasint;
}  // namespace lczero

// Specific openblas routines.
extern "C" {
int openblas_get_num_procs(void);
void openblas_set_num_threads(int num_threads);
char* openblas_get_corename(void);
char* openblas_get_config(void);
}

#else

#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#define USE_ACCELERATE
namespace lczero {
using BlasInt = int;
}  // namespace lczero

#else

#ifdef USE_DNNL
#include <dnnl.h>
namespace lczero {
using BlasInt = dnnl_dim_t;
}  // namespace lczero

// Implement the cblas subset needed using dnnl_sgemm().
extern "C" {
#define CblasRowMajor 0
#define CblasColMajor 1
#define CblasNoTrans 'N'
#define CblasTrans 'T'
static inline void cblas_sgemm(char order, char transa, char transb,
                               dnnl_dim_t M, dnnl_dim_t N, dnnl_dim_t K,
                               float alpha, const float *A, dnnl_dim_t lda,
                               const float *B, dnnl_dim_t ldb, float beta,
                               float *C, dnnl_dim_t ldc) {
  // DNNL only has row major sgemm.
  if (order == CblasRowMajor) {
    dnnl_sgemm(transa, transb, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
  } else {
    dnnl_sgemm(transb, transa, N, M, K, alpha, B, ldb, A, lda, beta, C, ldc);
  }
}

static inline void cblas_sgemv(char order, char transa, dnnl_dim_t M,
                               dnnl_dim_t N, float alpha, const float *A,
                               dnnl_dim_t lda, const float *x, dnnl_dim_t incx,
                               float beta, float *y, dnnl_dim_t incy) {
  cblas_sgemm(order, transa, 'N', M, 1, N, alpha, A, lda, x, incx, beta, y,
              incy);
}

static inline float cblas_sdot(dnnl_dim_t N, const float *x, dnnl_dim_t incx,
                               const float *y, dnnl_dim_t incy) {
  float r = 0;
  dnnl_sgemm('T', 'N', 1, 1, N, 1.0, x, incx, y, incy, 0.0, &r, 1);
  return r;
}
}

#endif

#endif  // __APPLE__

#endif  // USE_OPENBLAS

#endif  // USE_MKL

namespace lczero {

// OpenBLAS 0.3.28-0.3.34 (still unfixed upstream as of 0.3.34) has a bug in
// interface/gemm_batch.c and interface/gemm_batch_strided.c when built with
// DYNAMIC_ARCH=1: for small matrices (M * N * K <= 100^3 = 1,000,000), it casts
// the raw gotoblas struct offset in gemm_small_kernel[_b0] directly to a
// function pointer instead of resolving SMALL_KERNEL_ADDR(gotoblas + offset),
// causing a segfault. Because no fixed upstream release exists yet, no upper
// version bound is assumed here. Skip batched GEMM for M * N * K <= 1,000,000
// on DYNAMIC_ARCH OpenBLAS builds; MKL and native (non-DYNAMIC_ARCH) OpenBLAS
// builds support all matrix sizes.
inline bool OpenBlasHasDynamicArchSmallBatchBug() {
#ifdef USE_OPENBLAS
  static const bool kIsDynamicArch = []() {
    const char* config = openblas_get_config();
    return config != nullptr && std::strstr(config, "DYNAMIC_ARCH") != nullptr;
  }();
  return kIsDynamicArch;
#else
  return false;
#endif
}

inline bool CanUseBatchedGemmForDims(size_t m, size_t n, size_t k) {
  if (OpenBlasHasDynamicArchSmallBatchBug()) {
    return static_cast<double>(m) * static_cast<double>(n) *
               static_cast<double>(k) >
           100.0 * 100.0 * 100.0;
  }
  return true;
}

}  // namespace lczero
