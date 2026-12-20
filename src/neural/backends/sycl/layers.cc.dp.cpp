/*
  This file is part of Leela Chess Zero.
  Copyright (C) 2018-2024 The LCZero Authors
  Copyright (C) 2023 Intel Corporation

  This program is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.

  This program is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with this program.  If not, see <https://www.gnu.org/licenses/>.

  SPDX-License-Identifier:GNU General Public License v3.0 or later
*/
#include "layers.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstring>
#include <initializer_list>
#include <sycl/sycl.hpp>
#include <vector>

#ifdef USE_HIPBLAS 
#include "cuBlasContext.h"
#include "hipblas/hipblas.h"
#elif defined(USE_CUBLAS)
#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include <sycl/backend/cuda.hpp>
#include "cuBlasContext.h"
#else
#include "oneapi/mkl.hpp"
#include "oneapi/mkl/blas.hpp"
#endif

#ifdef USE_SYCL_DNNL
#include <oneapi/dnnl/dnnl.hpp>
#include <oneapi/dnnl/dnnl_sycl.hpp>
#include <unordered_map>
#endif

#include "kernels.h"
#include "sycl_common.h"
#ifdef USE_SYCL_DNNL
#include "esimd_dp4a_kernels.h"
#endif
#include <cmath>
#include "neural/network.h"
#include "neural/tables/attention_policy_map.h"
#include "utils/fp16_utils.h"
#include "utils/logging.h"


#ifdef USE_HIPBLAS
#if hipblasVersionMajor < 3
#define HIPBLAS_COMPUTE_16F HIPBLAS_R_16F
#define HIPBLAS_COMPUTE_32F HIPBLAS_R_32F
#endif
#define transpose_type hipblasOperation_t 
#define transpose_type_transpose HIPBLAS_OP_T  
#define transpose_type_notranspose HIPBLAS_OP_N 
#elif defined(USE_CUBLAS)
#define transpose_type cublasOperation_t 
#define transpose_type_transpose CUBLAS_OP_T  
#define transpose_type_notranspose CUBLAS_OP_N 
#else
#define transpose_type oneapi::mkl::transpose 
#define transpose_type_transpose oneapi::mkl::transpose::trans
#define transpose_type_notranspose oneapi::mkl::transpose::nontrans
#endif


namespace lczero {
namespace sycldnn_backend {

// Use Single kernel for entire SE operation.
// Right now supported only for fp16 with nhwc and it's quite a bit faster
// than using multiple passes. The flag can be set to false for debugging.
static constexpr bool kUseFusedSELayer = true;

#if !defined(USE_CUBLAS) && !defined(USE_HIPBLAS)
namespace {
// Uploads one W8A8 dense INT8 weight set + allocates persistent staging
// (100% GPU, no per-Eval malloc). Returns false (leaving the layer on the
// FP32 path) when the calibrated vectors are missing or misshapen.
bool UploadInt8Dense(const std::vector<int8_t>& w_i8,
                     const std::vector<float>& w_scales, float act_scale,
                     uint8_t act_zp, int num_inputs, int num_outputs,
                     int rows_per_n, int max_batch, sycl::queue& queue,
                     int8_t** w_s8, float** w_sc, float** comb_sc,
                     float* inv_act, uint8_t* zp, uint8_t** u8buf,
                     int32_t** s32buf, int32_t** zero, float** row_scales) {
  if (w_i8.empty() || w_scales.empty()) return false;
  if (w_i8.size() != static_cast<size_t>(num_inputs) * num_outputs)
    return false;
  if (w_scales.size() != static_cast<size_t>(num_outputs)) return false;
  *w_s8 = sycl::malloc_device<int8_t>(w_i8.size(), queue);
  queue.memcpy(*w_s8, w_i8.data(), w_i8.size()).wait();
  *w_sc = sycl::malloc_device<float>(w_scales.size(), queue);
  queue.memcpy(*w_sc, w_scales.data(), w_scales.size() * sizeof(float))
      .wait();
  std::vector<float> comb(w_scales.size());
  for (size_t i = 0; i < comb.size(); ++i) comb[i] = w_scales[i] * act_scale;
  *comb_sc = sycl::malloc_device<float>(comb.size(), queue);
  queue.memcpy(*comb_sc, comb.data(), comb.size() * sizeof(float)).wait();
  *inv_act = act_scale > 0.0f ? 1.0f / act_scale : 0.0f;
  *zp = act_zp;
  const size_t rows = static_cast<size_t>(max_batch) * rows_per_n;
  *u8buf =
      sycl::malloc_device<uint8_t>(rows * static_cast<size_t>(num_inputs),
                                   queue);
  *s32buf =
      sycl::malloc_device<int32_t>(rows * static_cast<size_t>(num_outputs),
                                   queue);
  *zero = sycl::malloc_device<int32_t>(1, queue);
  queue.memset(*zero, 0, sizeof(int32_t)).wait();
  *row_scales = sycl::malloc_device<float>(rows, queue);
  return true;
}

// Shared W8A8 dense GEMM (Wave-3 head wiring): static quantizeToU8 +
// gemm_bias + dequantS32ToDataType, or dynamic per-row symmetric quantize +
// gemm_bias + dequantRowScaled. Same oneMKL USM INT8 pattern as the T79
// attention-policy path. 100% GPU, no CPU offload.
template <typename DataType>
void Int8DenseGemm(DataType* out, const DataType* in, int rows, int num_inputs,
                   int num_outputs, const int8_t* w_s8, const float* w_scales,
                   const float* comb_scales, float inv_act_scale, int act_zp,
                   bool dynamic_act, uint8_t* int8_buf, int32_t* s32_buf,
                   const int32_t* zero_co, float* row_scales,
                   sycl::queue& sycl_queue, bool skip_static_quant = false) {
  if (dynamic_act) {
    quantizeSymmetricS8PerRow(int8_buf, row_scales, in, rows, num_inputs,
                              sycl_queue);
    oneapi::mkl::blas::column_major::gemm_bias(
        sycl_queue, transpose_type_transpose, transpose_type_notranspose,
        oneapi::mkl::offset::fix, num_outputs, rows, num_inputs, 1.0f, w_s8,
        num_inputs, int8_t(0), int8_buf, num_inputs, int8_t(128), 0.0f,
        s32_buf, num_outputs, zero_co);
    dequantRowScaled(out, s32_buf, row_scales, w_scales, (DataType*)nullptr,
                     rows, num_outputs, sycl_queue);
  } else {
    // Phase-3 Front A: fused callers (e.g. SQ109 ip_emb) may have already
    // filled int8_buf; then only the GEMM + dequant run here.
    if (!skip_static_quant) {
      quantizeToU8<DataType>(int8_buf, in, rows * num_inputs, inv_act_scale,
                             act_zp, sycl_queue);
    }
    oneapi::mkl::blas::column_major::gemm_bias(
        sycl_queue, transpose_type_transpose, transpose_type_notranspose,
        oneapi::mkl::offset::fix, num_outputs, rows, num_inputs, 1.0f, w_s8,
        num_inputs, int8_t(0), int8_buf, num_inputs,
        static_cast<int8_t>(act_zp), 0.0f, s32_buf, num_outputs, zero_co);
    dequantS32ToDataType<DataType>(out, s32_buf, comb_scales, rows, num_outputs,
                                   sycl_queue);
  }
}
}  // namespace
#endif

template <typename DataType>
BaseLayer<DataType>::BaseLayer(int c, int h, int w, BaseLayer* ip, bool nhwc,
                               sycl::queue& sycl_queue)
    : input_(ip), C(c), H(h), W(w), nhwc_(nhwc), sycl_queue_(sycl_queue) {}

template <typename DataType>
BaseLayer<DataType>::BaseLayer(int c, int h, int w, BaseLayer* ip, sycl::queue& sycl_queue)
    : input_(ip),
      C(c),
      H(h),
      W(w),
      nhwc_(ip ? ip->nhwc_ : false),
      sycl_queue_(sycl_queue) {}

template <typename DataType>
SELayer<DataType>::SELayer(BaseLayer<DataType>* ip, int fc1Outputs,
                           bool addPrevLayerBias, ActivationFunction activation, sycl::queue &sycl_queue)
    : BaseLayer<DataType>(ip->GetC(), ip->GetH(), ip->GetW(), ip, sycl_queue),
      numFc1Out_(fc1Outputs),
      addPrevLayerBias_(addPrevLayerBias),
      act_(activation) {
  w1_ = (DataType*)sycl::malloc_device(C * numFc1Out_ * sizeof(DataType),
                                       sycl_queue_);
  w2_ = (DataType*)sycl::malloc_device(2 * C * numFc1Out_ * sizeof(DataType),
                                       sycl_queue_);

  if (kUseFusedSELayer && nhwc_) {
    w1_t_ = (DataType*)sycl::malloc_device(C * numFc1Out_ * sizeof(DataType),
                                           sycl_queue_);
    w2_t_ = (DataType*)sycl::malloc_device(2 * C * numFc1Out_ * sizeof(DataType),
                                           sycl_queue_);
  }

  b1_ = (DataType*)sycl::malloc_device(numFc1Out_ * sizeof(DataType),
                                       sycl_queue_);
  b2_ = (DataType*)sycl::malloc_device(2 * C * sizeof(DataType), sycl_queue_);

  bPrev_ = (DataType*)sycl::malloc_device(C * sizeof(DataType), sycl_queue_);
}

template <typename DataType>
SELayer<DataType>::~SELayer() {
  sycl::free(w1_, sycl_queue_);
  sycl::free(w2_, sycl_queue_);
  sycl::free(b1_, sycl_queue_);
  sycl::free(b2_, sycl_queue_);
  sycl::free(bPrev_, sycl_queue_);
}

template <>
void SELayer<float>::LoadWeights(float* w1, float* b1, float* w2, float* b2,
                                 float* prevLayerBias, void* /*scratch*/) {
  const size_t num_weights1 = C * numFc1Out_;
  const size_t weight_size1 = sizeof(float) * num_weights1;

  const size_t weight_size2 = 2 * weight_size1;

  // Weight for the first FC layer.
  sycl_queue_.memcpy(w1_, w1, weight_size1);

  // Weight for the second FC layer.
  sycl_queue_.memcpy(w2_, w2, weight_size2);

  // Bias for the first FC layer.
  sycl_queue_.memcpy(b1_, b1, numFc1Out_ * sizeof(float));

  // Bias for the second FC layer.
  sycl_queue_.memcpy(b2_, b2, 2 * C * sizeof(float));

  // Bias for previous layer (Convolution).
  if (prevLayerBias) {
    sycl_queue_.memcpy(bPrev_, prevLayerBias, C * sizeof(float));
  }

  sycl_queue_.wait();
}

void cpuTranspose(float* op, float* ip, int rows, int cols) {
  for (int i = 0; i < rows; i++)
    for (int j = 0; j < cols; j++) op[j * rows + i] = ip[i * cols + j];
}

template <>
void SELayer<sycl::half>::LoadWeights(float* w1, float* b1, float* w2, float* b2,
                                float* prevLayerBias, void* scratch) {
  const size_t num_weights1 = C * numFc1Out_;
  size_t weight_size1 = sizeof(float) * num_weights1;

  const size_t num_weights2 = 2 * num_weights1;
  size_t weight_size2 = 2 * weight_size1;

  // Transpose the weight matrices for the fused path.
  std::vector<float> temp(weight_size2);

  // Weight for the first FC layer.
 
  sycl_queue_.memcpy(scratch, w1, weight_size1).wait();
  
  copyTypeConverted((sycl::half*)w1_, (float*)scratch, (int)num_weights1, sycl_queue_);

  if (kUseFusedSELayer && nhwc_) {
    // transposed copy for fused SE kernel
    cpuTranspose(temp.data(), w1, numFc1Out_, C);
    
    sycl_queue_.memcpy(scratch, temp.data(), weight_size1).wait();    
    
    copyTypeConverted((sycl::half*)w1_t_, (float*)scratch, (int)num_weights1, sycl_queue_);
  }

  // Weight for the second FC layer.
  sycl_queue_.memcpy(scratch, w2, weight_size2).wait();
  
  copyTypeConverted((sycl::half*)w2_, (float*)scratch, (int)num_weights2, sycl_queue_);
  if (kUseFusedSELayer && nhwc_) {
    cpuTranspose(temp.data(), w2, 2 * C, numFc1Out_);
    
    sycl_queue_.memcpy(scratch, temp.data(), weight_size2).wait();
    copyTypeConverted((sycl::half*)w2_t_, (float*)scratch, (int)num_weights2, sycl_queue_);
  }

  // Bias for the first FC layer.
    
  sycl_queue_.memcpy(scratch, b1, numFc1Out_ * sizeof(float)).wait();
  
  copyTypeConverted((sycl::half*)b1_, (float*)scratch, numFc1Out_, sycl_queue_);

  // Bias for the second FC layer.
  sycl_queue_.memcpy(scratch, b2, 2 * C * sizeof(float)).wait();

  copyTypeConverted((sycl::half*)b2_, (float*)scratch, 2 * C, sycl_queue_);

  // Bias for previous layer (Convolution).
  if (prevLayerBias) {
    
    sycl_queue_.memcpy(scratch, prevLayerBias, C * sizeof(float)).wait();
    copyTypeConverted((sycl::half*)bPrev_, (float*)scratch, C, sycl_queue_);
  }

} 

template <>
void SELayer<float>::Eval(int N, float* output, const float* input,
                          const float* /*input2*/, void* scratch,
                          size_t scratch_size, sycl::queue &sycl_queue, float***) {
  // CERR << "SELayer<float>::Eval. ";
  //  Ping-pong between 'op1' and 'op2' (parts of scratch memory).
  float* op1 = (float*)scratch;
  float* op2 = (float*)scratch + scratch_size / sizeof(float) / 2;

  // 1. Global avg pooling (also adds previous layer bias before computing
  // averages).
  globalAvgPool(N, C, op2, input, bPrev_, false, sycl_queue);

  // 2. First fully connected layer.
  float alpha = 1.0f, beta = 0.0f;

  #ifdef USE_CUBLAS
  cublasHandle_t handle = cuBlasContextManager::getcuBlasHandle_t();

  sycl_queue.submit([&](sycl::handler &cgh) {
    // auto d_A = b_A.get_access<sycl::access::mode::read_write>(cgh);
        
        cgh.ext_codeplay_enqueue_native_command([=](sycl::interop_handle ih) {

        auto cudaStreamHandle = ih.get_native_queue<sycl::backend::ext_oneapi_cuda>();
        cublasSetStream(handle, cudaStreamHandle);  

        ReportCUBLASErrors(cublasSgemm(handle, transpose_type_transpose, transpose_type_notranspose, numFc1Out_,
                                 N, C, &alpha, w1_, C, op2, C, &beta, op1,
                                 numFc1Out_));

        });
  });
  #elif defined(USE_HIPBLAS)
  hipblasHandle_t handle = hipBlasContextManager::gethipBlasHandle_t();

  sycl_queue.submit([&](sycl::handler &cgh) {
    // auto d_A = b_A.get_access<sycl::access::mode::read_write>(cgh);
        
        cgh.ext_codeplay_enqueue_native_command([=](sycl::interop_handle ih) {
        auto hipStreamHandle = ih.get_native_queue<sycl::backend::ext_oneapi_hip>();

        hipblasSetStream(handle, hipStreamHandle);  

        hipblasSgemm(handle, transpose_type_transpose, transpose_type_notranspose, numFc1Out_,
                                 N, C, &alpha, w1_, C, op2, C, &beta, op1,
                                 numFc1Out_);
        });
  });  
  #else
  
  oneapi::mkl::blas::column_major::gemm(sycl_queue, transpose_type_transpose,
        transpose_type_notranspose, numFc1Out_, N, C, alpha, w1_, C, op2,
        C, beta, op1, numFc1Out_);

  #endif

  addVectors(op1, b1_, op1, numFc1Out_ * N, numFc1Out_, numFc1Out_ * N, act_, sycl_queue);

  // 3. Second fully connected layer.

  #ifdef USE_CUBLAS
  sycl_queue.submit([&](sycl::handler &cgh) {
        
        
        cgh.ext_codeplay_enqueue_native_command([=](sycl::interop_handle ih) {

        auto cudaStreamHandle = ih.get_native_queue<sycl::backend::ext_oneapi_cuda>();
        cublasSetStream(handle, cudaStreamHandle);  

        ReportCUBLASErrors(cublasSgemm(handle, transpose_type_transpose, transpose_type_notranspose, 2 * C, N,
                                 numFc1Out_, &alpha, w2_, numFc1Out_, op1,
                                 numFc1Out_, &beta, op2, 2 * C));

        });
  });

  #elif defined(USE_HIPBLAS)
  sycl_queue.submit([&](sycl::handler &cgh) {
        
        cgh.ext_codeplay_enqueue_native_command([=](sycl::interop_handle ih) {
        auto hipStreamHandle = ih.get_native_queue<sycl::backend::ext_oneapi_hip>();

        hipblasSetStream(handle, hipStreamHandle);  

        hipblasSgemm(handle, transpose_type_transpose, transpose_type_notranspose, 2 * C, N,
                                 numFc1Out_, &alpha, w2_, numFc1Out_, op1,
                                 numFc1Out_, &beta, op2, 2 * C);

        
        });
  });
  #else
    oneapi::mkl::blas::column_major::gemm(sycl_queue, transpose_type_transpose,
        transpose_type_notranspose, 2 * C, N, numFc1Out_, alpha, w2_,
        numFc1Out_, op1, numFc1Out_, beta, op2, 2 * C);
  #endif

  addVectors(op2, b2_, op2, 2 * C * N, 2 * C, 2 * C * N, ACTIVATION_NONE, sycl_queue);

  // 4. (Optional prev layer bias add), Global scale, residual add, relu and
  // bias.
  globalScale(N, C, output, input, op2, bPrev_, false, act_, sycl_queue);

}

template <>
void SELayer<sycl::half>::Eval(int N, sycl::half* output, const sycl::half* input,
                         const sycl::half* input2, void* scratch, size_t scratch_size, sycl::queue &sycl_queue, sycl::half***) {
  // CERR << "SELayer<sycl::half>::Eval. ";

  bool se_done = false;
  if (kUseFusedSELayer && nhwc_) {
    se_done = Se_Fp16_NHWC(N, C, numFc1Out_, output, input2, input, w1_t_, b1_,
                           w2_t_, b2_, bPrev_, act_, sycl_queue);
  }
  if (!se_done) {
    assert(output == input2);
    // Ping-pong between 'op1' and 'op2' (parts of scratch memory).
    sycl::half* op1 = (sycl::half*)scratch;
    sycl::half* op2 = (sycl::half*)scratch + scratch_size / sizeof(sycl::half) / 2;

    // 1. Global avg pooling (also adds previous layer bias before computing
    // averages).
    globalAvgPool(N, C, op2, input, bPrev_, nhwc_, sycl_queue);

    // 2. First fully connected layer.
    // half_raw one_h{0x3C00};
    // half_raw zero_h{0};

    #ifdef USE_CUBLAS
    __half_raw one_h{0x3C00};
    __half_raw zero_h{0};
    half alpha = one_h;
    half beta = zero_h;

    #elif defined(USE_HIPBLAS)
    hipblasHalf alpha{1};
    hipblasHalf beta{0};

    #else
    sycl::half alpha = 1;
    sycl::half beta = 0;
    #endif

    #ifdef USE_CUBLAS
  
    cublasHandle_t handle = cuBlasContextManager::getcuBlasHandle_t();

    sycl_queue.submit([&](sycl::handler &cgh) {
       
        cgh.ext_codeplay_enqueue_native_command([=](sycl::interop_handle ih) {

        auto cudaStreamHandle = ih.get_native_queue<sycl::backend::ext_oneapi_cuda>();
        cublasSetStream(handle, cudaStreamHandle);  
    
        ReportCUBLASErrors(cublasHgemm(handle, transpose_type_transpose, transpose_type_notranspose, numFc1Out_,
                                   N, C, &alpha, ((const half *)w1_), C, ((const half *)op2), C, &beta, ((half *)op1),
                                   numFc1Out_));
    
        });
    });

#elif defined(USE_HIPBLAS)
    hipblasHandle_t handle = hipBlasContextManager::gethipBlasHandle_t();

    sycl_queue.submit([&](sycl::handler &cgh) {
      cgh.ext_codeplay_enqueue_native_command([=](sycl::interop_handle ih) {
        auto hipStreamHandle = ih.get_native_queue<sycl::backend::ext_oneapi_hip>();

        hipblasSetStream(handle, hipStreamHandle);

        hipblasHgemm(handle, transpose_type_transpose,
                     transpose_type_notranspose,numFc1Out_, N, C, &alpha,
                     ((const hipblasHalf *)w1_), C, ((const hipblasHalf *)op2), C,
                     &beta, ((hipblasHalf *)op1), numFc1Out_);

      });
    });
#else
    oneapi::mkl::blas::column_major::gemm(
        sycl_queue, transpose_type_transpose, transpose_type_notranspose,
        numFc1Out_, N, C, alpha, ((const sycl::half *)w1_), C,
        ((const sycl::half *)op2),C, beta, ((sycl::half *)op1), numFc1Out_);
#endif

    addVectors(op1, b1_, op1, numFc1Out_ * N, numFc1Out_, numFc1Out_ * N, act_, sycl_queue);

    #ifdef USE_CUBLAS

    sycl_queue_.submit([&](sycl::handler &cgh) {
        
        cgh.ext_codeplay_enqueue_native_command([=](sycl::interop_handle ih) {

        auto cudaStreamHandle = ih.get_native_queue<sycl::backend::ext_oneapi_cuda>();
        cublasSetStream(handle, cudaStreamHandle);   
    
        // 3. Second fully connected layer.
        ReportCUBLASErrors(cublasHgemm(handle, transpose_type_transpose, transpose_type_notranspose, 2 * C, N,
                                   numFc1Out_, &alpha, ((const half *)w2_), numFc1Out_, ((const half *)op1),
                                   numFc1Out_, &beta, ((half *)op2), 2 * C));
  
        });
    });  
    
#elif defined(USE_HIPBLAS)
    sycl_queue.submit([&](sycl::handler &cgh) {
      cgh.ext_codeplay_enqueue_native_command([=](sycl::interop_handle ih) {
        auto hipStreamHandle = ih.get_native_queue<sycl::backend::ext_oneapi_hip>();
        hipblasSetStream(handle, hipStreamHandle);

        hipblasHgemm(
            handle, transpose_type_transpose, transpose_type_notranspose, 2 * C,
            N, numFc1Out_, &alpha,((const hipblasHalf *)w2_), numFc1Out_,
            ((const hipblasHalf *)op1), numFc1Out_, &beta, ((hipblasHalf *)op2),
            2 * C);

      });
    });
#else
    oneapi::mkl::blas::column_major::gemm(
        sycl_queue, transpose_type_transpose, transpose_type_notranspose, 2 * C,
        N, numFc1Out_, alpha, ((const sycl::half *)w2_), numFc1Out_,
        ((const sycl::half *)op1), numFc1Out_, beta, ((sycl::half *)op2),
        2 * C);
#endif
    
    addVectors(op2, b2_, op2, 2 * C * N, 2 * C, 2 * C * N, ACTIVATION_NONE, sycl_queue);

    // 4. (Optional prev layer bias add), Global scale, residual add, relu and
    // bias.
    globalScale(N, C, output, input, op2, bPrev_, nhwc_, act_, sycl_queue);
  }
} 

template <typename DataType>
FCLayer<DataType>::FCLayer(BaseLayer<DataType>* ip, int C, int H, int W,
                           bool bias, ActivationFunction activation, sycl::queue &sycl_queue)
    : BaseLayer<DataType>(C, H, W, ip, sycl_queue), use_bias_(bias), act_(activation)  {
  // Device buffers are allocated lazily in LoadWeights so INT8-enabled layers
  // can skip the unused FP weight upload.
}

template <>
void FCLayer<sycl::half>::LoadWeights(float* cpuWeight, float* cpuBias,
                                void* scratch) {
  const size_t num_weights =
      C * H * W * input_->GetC() * input_->GetH() * input_->GetW();
  const size_t weight_size = sizeof(float) * num_weights;
  const size_t num_biases = C * H * W;
  const size_t bias_size = sizeof(float) * num_biases;

  // also need to convert from fp32 to fp16
  assert(scratch);

  if (!use_int8_) {
    weights_ = (sycl::half*)sycl::malloc_device(weight_size, sycl_queue_);
  
  sycl_queue_.memcpy(scratch, cpuWeight, weight_size).wait();

  if (nhwc_) {
    convertNCHWtoNHWC((sycl::half*)weights_, (float*)scratch, (int)num_biases,
                      input_->GetC(), (int)num_biases, input_->GetC(),
                      input_->GetH(), input_->GetW(), sycl_queue_);
  } else {
    copyTypeConverted((sycl::half*)weights_, (float*)scratch, (int)num_weights, sycl_queue_);
  }
  }

  if (cpuBias) {
    biases_ = (sycl::half*)sycl::malloc_device(bias_size, sycl_queue_);
    sycl_queue_.memcpy(scratch, cpuBias, bias_size).wait();
    copyTypeConverted((sycl::half*)biases_, (float*)scratch, (int)num_biases, sycl_queue_);
  } 
} 

template <>
void FCLayer<float>::LoadWeights(float* cpuWeight, float* cpuBias,
                                 void* /*scratch*/) {
  const size_t num_weights =
      C * H * W * input_->GetC() * input_->GetH() * input_->GetW();
  const size_t weight_size = sizeof(float) * num_weights;
  const size_t num_biases = C * H * W;
  const size_t bias_size = sizeof(float) * num_biases;

  if (!use_int8_) {
    weights_ = (float*)sycl::malloc_device(weight_size, sycl_queue_);

  
  sycl_queue_.memcpy(weights_, cpuWeight, weight_size);
  }
  
  if (use_bias_ && cpuBias) {
    biases_ = (float*)sycl::malloc_device(bias_size, sycl_queue_);
    sycl_queue_.memcpy(biases_, cpuBias, bias_size);
  }

  // sycl_queue_.wait();
}

template <typename DataType>
void FCLayer<DataType>::EnableInt8(const std::vector<int8_t>& w_i8,
                                   const std::vector<float>& w_scales,
                                   float act_scale, uint8_t act_zp,
                                   bool dynamic_act, int max_batch) {
  const int num_inputs = this->input_->GetC() * this->input_->GetH() * this->input_->GetW();
  const int num_outputs = this->C * this->H * this->W;
#if !defined(USE_CUBLAS) && !defined(USE_HIPBLAS)
  use_int8_ = UploadInt8Dense(w_i8, w_scales, act_scale, act_zp, num_inputs,
                              num_outputs, 1, max_batch, sycl_queue_, &w_s8_,
                              &w_scales_, &comb_scales_, &inv_act_scale_,
                              &act_zp_, &int8_buf_, &s32_buf_, &zero_co_,
                              &row_scales_);
  dynamic_act_ = dynamic_act;
  if (use_int8_ && weights_ != nullptr) {
    sycl::free(weights_, sycl_queue_);
    weights_ = nullptr;
  }
  if (use_int8_) {
    CERR << "Using SYCL W8A8 INT8 FCLayer (" << num_inputs << "x"
         << num_outputs << (dynamic_act ? ", dynamic_act" : ", static")
         << ").";
  }
#else
  (void)w_i8;
  (void)w_scales;
  (void)act_scale;
  (void)act_zp;
  (void)max_batch;
  (void)num_inputs;
  (void)num_outputs;
  (void)dynamic_act;
#endif
}

template <>
 void FCLayer<sycl::half>::Eval(int N, sycl::half* output_tensor, const sycl::half* input_tensor,
                          const sycl::half* /*input2*/, void* /*scratch*/,
                          size_t /*scratch_size*/, sycl::queue &sycl_queue, sycl::half***) {
  // CERR << "FCLayer<sycl::half>::Eval. ";

   const int num_outputs = C * H * W;
   const int num_inputs = input_->GetC() * input_->GetH() * input_->GetW();

  // sycl::half alpha = float2half_rn(1.0f),
  // beta = float2half_rn(0.0f);
   
   #ifdef USE_CUBLAS
    __half_raw one_h{0x3C00};
    __half_raw zero_h{0};
    half alpha = one_h;
    half beta = zero_h;

    #elif defined(USE_HIPBLAS)
    hipblasHalf alpha{1};
    hipblasHalf beta{0};

    #else
    sycl::half alpha = 1;
    sycl::half beta = 0;
    #endif

   #ifdef USE_CUBLAS
    cublasHandle_t handle = cuBlasContextManager::getcuBlasHandle_t();

    sycl_queue.submit([&](sycl::handler &cgh) {
        
         cgh.ext_codeplay_enqueue_native_command([=](sycl::interop_handle ih) {

         auto cudaStreamHandle = ih.get_native_queue<sycl::backend::ext_oneapi_cuda>();
         cublasSetStream(handle, cudaStreamHandle);    
  
         ReportCUBLASErrors(cublasHgemm(handle, transpose_type_transpose, transpose_type_notranspose, num_outputs,
                                  N, num_inputs, &alpha, ((const half *)weights_), num_inputs,
                                  ((const half *)input_tensor), num_inputs, &beta, ((half *)output_tensor),
                                  num_outputs));

       });
   });  
#elif defined(USE_HIPBLAS)
  hipblasHandle_t handle = hipBlasContextManager::gethipBlasHandle_t();
  sycl_queue.submit([&](sycl::handler &cgh) {
    cgh.ext_codeplay_enqueue_native_command([=](sycl::interop_handle ih) {
      auto hipStreamHandle = ih.get_native_queue<sycl::backend::ext_oneapi_hip>();
      hipblasSetStream(handle, hipStreamHandle);

      hipblasHgemm(
          handle, transpose_type_transpose, transpose_type_notranspose,
          num_outputs, N, num_inputs, &alpha, ((const hipblasHalf *)weights_),
          num_inputs, ((const hipblasHalf *)input_tensor), num_inputs, &beta,
          ((hipblasHalf *)output_tensor), num_outputs);

      });
  });
#else
  if (use_int8_) {
    Int8DenseGemm(output_tensor, input_tensor, N, num_inputs, num_outputs,
                  w_s8_, w_scales_, comb_scales_, inv_act_scale_, act_zp_,
                  dynamic_act_, int8_buf_, s32_buf_, zero_co_, row_scales_,
                  sycl_queue);
  } else {
    oneapi::mkl::blas::column_major::gemm(
        sycl_queue, transpose_type_transpose, transpose_type_notranspose,
        num_outputs, N, num_inputs, alpha, ((const sycl::half *)weights_),
        num_inputs, ((const sycl::half *)input_tensor), num_inputs, beta,
        ((sycl::half *)output_tensor), num_outputs);
  }
#endif

   if (use_bias_ || (act_ != ACTIVATION_NONE)) {
     addVectors(output_tensor, biases_, output_tensor, num_outputs * N,
                num_outputs, num_outputs * N, act_, sycl_queue);
   }
 } 

template <>
void FCLayer<float>::Eval(int N, float* output_tensor,
                          const float* input_tensor, const float* /*input2*/,
                          void* /*scratch*/, size_t /*scratch_size*/, sycl::queue &sycl_queue, float***) {
  // CERR << "FCLayer<float>::Eval. ";

  const int num_outputs = C * H * W;
  const int num_inputs = input_->GetC() * input_->GetH() * input_->GetW();

  float alpha = 1.0f, beta = 0.0f;
  // CERR << "FCLayer<float>::Eval - 1. " << num_inputs << " " << num_outputs;

  #ifdef USE_CUBLAS
  cublasHandle_t handle = cuBlasContextManager::getcuBlasHandle_t();

  sycl_queue.submit([&](sycl::handler &cgh) {
        
        cgh.ext_codeplay_enqueue_native_command([=](sycl::interop_handle ih) {

        auto cudaStreamHandle = ih.get_native_queue<sycl::backend::ext_oneapi_cuda>();
        cublasSetStream(handle, cudaStreamHandle);    


        ReportCUBLASErrors(cublasSgemm(handle, transpose_type_transpose, transpose_type_notranspose, num_outputs,
                                 N, num_inputs, &alpha, weights_, num_inputs,
                                 input_tensor, num_inputs, &beta, output_tensor,
                                 num_outputs));

      });
  });  
  #elif defined(USE_HIPBLAS)
  hipblasHandle_t handle = hipBlasContextManager::gethipBlasHandle_t();
  sycl_queue.submit([&](sycl::handler &cgh) {
      cgh.ext_codeplay_enqueue_native_command([=](sycl::interop_handle ih) {
        auto hipStreamHandle = ih.get_native_queue<sycl::backend::ext_oneapi_hip>();

        hipblasSetStream(handle, hipStreamHandle);    


        hipblasSgemm(handle, transpose_type_transpose, transpose_type_notranspose, num_outputs,
                                 N, num_inputs, &alpha, weights_, num_inputs,
                                 input_tensor, num_inputs, &beta, output_tensor,
                                 num_outputs);

        
      });
  });
  #else
  // printf("3\n");
   if (use_int8_) {
     Int8DenseGemm(output_tensor, input_tensor, N, num_inputs, num_outputs,
                   w_s8_, w_scales_, comb_scales_, inv_act_scale_, act_zp_,
                   dynamic_act_, int8_buf_, s32_buf_, zero_co_, row_scales_,
                   sycl_queue);
   } else {
     oneapi::mkl::blas::column_major::gemm(sycl_queue, transpose_type_transpose,
          transpose_type_notranspose, num_outputs, N, num_inputs, alpha,
          weights_, num_inputs, input_tensor, num_inputs, beta, output_tensor,
          num_outputs);
   }

  // event.wait();
  #endif


  if (use_bias_ || (act_ != ACTIVATION_NONE)) {
    addVectors(output_tensor, biases_, output_tensor, num_outputs * N,
               num_outputs, num_outputs * N, act_, sycl_queue);
  }
}

template <typename DataType>
FCLayer<DataType>::~FCLayer() {
  sycl::free(weights_, sycl_queue_);
  sycl::free(biases_, sycl_queue_);
  sycl::free(w_s8_, sycl_queue_);
  sycl::free(w_scales_, sycl_queue_);
  sycl::free(comb_scales_, sycl_queue_);
  sycl::free(int8_buf_, sycl_queue_);
  sycl::free(s32_buf_, sycl_queue_);
  sycl::free(zero_co_, sycl_queue_);
  sycl::free(row_scales_, sycl_queue_);
}

template <typename DataType>
PolicyMapLayer<DataType>::PolicyMapLayer(BaseLayer<DataType>* ip, int C, int H,
                                         int W, int usedSize, bool attention, sycl::queue& sycl_queue)
    : BaseLayer<DataType>(C, H, W, ip, sycl_queue),
      used_size_(usedSize),
      attention_map_(attention) {

  size_t weight_size = sizeof(short) * this->input_->GetC() * 64;

  if (attention) weight_size = sizeof(short) * usedSize;
  
  weights_ = (short *)sycl::malloc_device(weight_size, sycl_queue_);
}

template <typename DataType>
void PolicyMapLayer<DataType>::LoadWeights(const short* cpuWeight,
                                           void* /*scratch*/) {

  size_t weight_size = sizeof(short) * used_size_;

  if (nhwc_ && !attention_map_) {
    // convert CHW to HWC
    int C = used_size_ / 64;
    int Cin = this->input_->GetC();

    // C is the no. of channels actually used (typically 73).
    // Cin the the no. of channels in previous layer (padded up to 80).
    // Weights of this layer is a mapping to select which output index of the
    // policy vector (1858 elements) maps to every element of input
    // tensor (assuming NCHW layout). Note that there are 73x64 valid inputs
    // (80x64 taking padding), and only 1858 outputs so the mapping isn't
    // one to one. Only few of the indices point to valid index in policy
    // vector. Invalid entries are set to -1.

    // In fp16 mode, the tensor layout is NHWC so the weights need to be
    // adjusted to make them work as intended.

    // This is how the original weights looks like (CHW layout):
    /*
               HW (64)
       ----|-------------|
           |             |
           |             |
    C (73) |             |
           |             |
           |             |
       ------------------|   Cin (80)
           |  padding    |
           |-------------|
    */
    // The padding is not part of the weights provided (used_size_ is 73 x 64).
    //
    // The weights converted to HWC looks like this
    /*
                 C (73)
            |-------------|---|
            |             | P |
            |             | a |
    HW (64) |             | d |
            |             |   |
            |             |   |
            |-----------------|
                     Cin (80)
    */
    // In HWC, because the padding is now part of each row
    // we need to increase the size of weights to account
    // for it.
    // The pad elements point to -1 (invalid output index) and the
    // same kernel works for both HWC and CHW layouts after used_size_
    // is updated to include padding (80x64).

    used_size_ = Cin * 64;
    std::vector<short> convertedWeights(used_size_);

    for (int hw = 0; hw < 64; hw++)
      for (int c = 0; c < Cin; c++) {
        if (c < C)
          convertedWeights[hw * Cin + c] = cpuWeight[c * 64 + hw];
        else
          convertedWeights[hw * Cin + c] = -1;
      }
    sycl_queue_.memcpy(weights_, convertedWeights.data(),
                       used_size_ * sizeof(short)).wait();
  } else {
    sycl_queue_.memcpy(weights_, cpuWeight, weight_size).wait();
  }
}

template <typename DataType>
void PolicyMapLayer<DataType>::Eval(
    int N, DataType* output_tensor, const DataType* input_tensor,
    const DataType* /*input2*/, void* /*scratch*/, size_t /*scratch_size*/, sycl::queue &sycl_queue, DataType***) {
  // CERR << "PolicyMapLayer<DataType>::Eval. ";

  int inputSize =
      this->input_->GetC() * this->input_->GetH() * this->input_->GetW();
  if (attention_map_) inputSize = used_size_;
  int outputSize = this->C * this->H * this->W;

  PolicyMap(N, output_tensor, input_tensor, weights_, inputSize, used_size_, outputSize, sycl_queue);
}

template <typename DataType> PolicyMapLayer<DataType>::~PolicyMapLayer() {
  free(weights_, sycl_queue_);
}

template <typename DataType>
FusedWinogradConvSELayer<DataType>::FusedWinogradConvSELayer(
    BaseLayer<DataType>* ip, int C, int H, int W, int Cin,
    ActivationFunction activation, bool bias, bool skip_add, bool se, int se_k,
    sycl::queue &sycl_queue, bool op_nhcw)
    : BaseLayer<DataType>(C, H, W, ip, false, sycl_queue),
      c_input_(Cin),
      act_(activation),
      use_bias_(bias),
      skip_add_(skip_add),
      has_se_(se),
      se_k_(se_k),
      op_nhcw_(op_nhcw){

  if (act_ != ACTIVATION_RELU && act_ != ACTIVATION_MISH && act_ != ACTIVATION_NONE) {
    throw Exception("Unsupported activation for fused winograd conv SE layer.");
  }

  // Allocate memory for weights (filter tensor) and biases.
  const size_t weight_size = sizeof(DataType) * c_input_ * C * 3 * 3;

  if (use_bias_) {
    const size_t bias_size = sizeof(DataType) * C;
    biases_ = (DataType *)sycl::malloc_device(bias_size, sycl_queue_);
  }

  // 6x6 transformed filter size, for 3x3 convolution
  transformed_weights_ = (DataType *)sycl::malloc_device(weight_size * 4, sycl_queue_);

  if (has_se_) {
    const size_t num_weights1 = C * se_k_;
    const size_t num_weights2 = num_weights1 * 2;
    const size_t num_biases1 = se_k_;
    const size_t num_biases2 = 2 * C;

    const size_t weight_size1 = sizeof(DataType) * num_weights1;
    const size_t weight_size2 = sizeof(DataType) * num_weights2;
    const size_t biases_size1 = sizeof(DataType) * num_biases1;
    const size_t biases_size2 = sizeof(DataType) * num_biases2;

    w1_ = (DataType *)sycl::malloc_device(weight_size1 * 4, sycl_queue_);
    w2_ = (DataType *)sycl::malloc_device(weight_size2 * 4, sycl_queue_);
    b1_ = (DataType *)sycl::malloc_device(biases_size1 * 4, sycl_queue_);
    b2_ = (DataType *)sycl::malloc_device(biases_size2 * 4, sycl_queue_);
  }
}

template <typename DataType> void FusedWinogradConvSELayer<DataType>::LoadWeights(float* pfilter,
                                                     float* pBias,
                                                     void* scratch) {
  const size_t weight_size = sizeof(float) * c_input_ * C * 3 * 3;
  const size_t bias_size = sizeof(float) * C;

  // Store untransformed weights in scratch.
  const DataType* weights = (DataType*)scratch + weight_size + bias_size;

  // first copy from CPU memory to scratch space in GPU memory
  // and then do the type conversion using a kernel
  assert(scratch);
  // sycl_queue_.memcpy(scratch, pfilter, weight_size).wait_and_throw();
  sycl_queue_.memcpy(scratch, pfilter, weight_size).wait();
  copyTypeConverted((DataType*)weights, (float*)scratch, C * c_input_ * 3 * 3, sycl_queue_);

  if (pBias) {
    // sycl_queue_.memcpy(scratch, pBias, bias_size).wait();
    sycl_queue_.memcpy(scratch, pBias, bias_size);  

    float total = 0;
    for(int i = 0; i < C; i++)
      total = pBias[i] + total;

    copyTypeConverted((DataType*)biases_, (float*)scratch, C, sycl_queue_);
  }

  // run winograd transform kernel for the filter
  FilterTransform(C, c_input_, transformed_weights_, weights, sycl_queue_);
}

// TODO: Do this on the GPU to improve network load time!
static inline void CpuTranspose(float* op, float* ip, size_t rows,
                                size_t cols) {
  for (size_t i = 0; i < rows; i++)
    for (size_t j = 0; j < cols; j++) op[j * rows + i] = ip[i * cols + j];
}

template <typename DataType>
void FusedWinogradConvSELayer<DataType>::LoadSEWeights(float* w1, float* b1,
                                                       float* w2, float* b2,
                                                       void* scratch) {
  const size_t num_weights1 = C * se_k_;
  const size_t num_weights2 = num_weights1 * 2;
  const size_t num_biases1 = se_k_;
  const size_t num_biases2 = 2 * C;

  // The shader uses transposed weight matrices.
  std::vector<float> temp_transposed(num_weights2);

  CpuTranspose(temp_transposed.data(), w1, se_k_, C);
  // sycl_queue_.memcpy(scratch, temp_transposed.data(), num_weights1 *
  // sizeof(float)).wait();
  sycl_queue_.memcpy(scratch, temp_transposed.data(), num_weights1 * sizeof(float)).wait();
  
  copyTypeConverted((DataType*)w1_, (float*)scratch, (int)num_weights1, sycl_queue_);

  CpuTranspose(temp_transposed.data(), w2, 2 * C, se_k_);

  // sycl_queue_.memcpy(scratch, temp_transposed.data(), num_weights2 *
  // sizeof(float)).wait();
  sycl_queue_.memcpy(scratch, temp_transposed.data(), num_weights2 * sizeof(float)).wait();
  copyTypeConverted((DataType*)w2_, (float*)scratch, (int)num_weights2, sycl_queue_);

  // sycl_queue_.memcpy(scratch, b1, num_biases1 * sizeof(float)).wait();
  sycl_queue_.memcpy(scratch, b1, num_biases1 * sizeof(float)).wait();
  copyTypeConverted((DataType*)b1_, (float*)scratch, (int)num_biases1, sycl_queue_);

  // sycl_queue_.memcpy(scratch, b2, num_biases2 * sizeof(float)).wait();
  sycl_queue_.memcpy(scratch, b2, num_biases2 * sizeof(float)).wait();
  copyTypeConverted((DataType*)b2_, (float*)scratch, (int)num_biases2, sycl_queue_);

}

template <>
 void BaseLayer<sycl::half>::cublasRowMajorMatrixMul(const sycl::half* A, const sycl::half* B,
                                               sycl::half* Out, int M, int N, int K,
                                               int batchSize, sycl::queue &sycl_queue) {
   // Need to initialize 1.0 and 0.0 as hexadecimal for fp16 because typecasting
   // float to sycl::half type doesn't work before CUDA 10.0
   #ifdef USE_CUBLAS
    __half_raw one_h{0x3C00};
    __half_raw zero_h{0};
    half alpha = one_h;
    half beta = zero_h;

    #else
    sycl::half alpha = 1;
    sycl::half beta = 0;
    #endif

   // dimensions of matrix A = M x K
   // dimensions of matrix B = K x N
   // dimensions of output   = M x N

   // cublas supports only col major output
   // to multiply row major matrices, use the trick below
  
  #ifdef USE_CUBLAS
   cublasHandle_t handle = cuBlasContextManager::getcuBlasHandle_t();
  
   sycl_queue.submit([&](sycl::handler &cgh) {
    // auto d_A = b_A.get_access<sycl::access::mode::read_write>(cgh);
         cgh.ext_codeplay_enqueue_native_command([=](sycl::interop_handle ih) {
  
          auto cudaStreamHandle = ih.get_native_queue<sycl::backend::ext_oneapi_cuda>();
          cublasSetStream(handle, cudaStreamHandle);

          ReportCUBLASErrors(cublasGemmStridedBatchedEx(
             handle, transpose_type_notranspose, transpose_type_notranspose, N, M, K, &one_h, B, CUDA_R_16F, N,
             N * K, A, CUDA_R_16F, K, K * M, &zero_h, Out, CUDA_R_16F, N, N * M,
             batchSize, CUDA_R_16F, CUBLAS_GEMM_DEFAULT));

          
         });   
   });
  
#elif defined(USE_HIPBLAS)
  hipblasHandle_t handle = hipBlasContextManager::gethipBlasHandle_t();

  sycl_queue.submit([&](sycl::handler &cgh) {
    cgh.ext_codeplay_enqueue_native_command([=](sycl::interop_handle ih) {
      auto hipStreamHandle = ih.get_native_queue<sycl::backend::ext_oneapi_hip>();
      hipblasSetStream(handle, hipStreamHandle);

      hipblasGemmStridedBatchedEx(
          handle, transpose_type_notranspose, transpose_type_notranspose, N, M,
          K, &alpha, B, HIPBLAS_R_16F, N, N * K, A, HIPBLAS_R_16F, K, K * M,
          &beta, Out, HIPBLAS_R_16F, N, N * M, batchSize, HIPBLAS_COMPUTE_16F,
          HIPBLAS_GEMM_DEFAULT);

    });
  });
#else
  int64_t M_ = M;
  int64_t N_ = N;
  int64_t K_ = K;
  oneapi::mkl::blas::column_major::gemm_batch(
      sycl_queue, transpose_type_notranspose, transpose_type_notranspose, N_,
      M_, K_, alpha, B, N_, N_ * K_, A, K_, K_ * M_, beta, Out, N_, N_ * M_,
      batchSize);
#endif
 }

template <> void BaseLayer<float>::cublasRowMajorMatrixMul(const float* A, const float* B,
                                               float* Out, int M, int N, int K,
                                               int batchSize, sycl::queue &sycl_queue) {
  float floatOne = 1.0f;
  float floatZero = 0.0f;

  int64_t M_ = M;
  int64_t N_ = N;
  int64_t K_ = K;

  #ifdef USE_CUBLAS
  // static cublasHandle_t handle;
  // ReportCUBLASErrors(cublasCreate(&handle));
  cublasHandle_t handle = cuBlasContextManager::getcuBlasHandle_t();
  #endif

  #ifdef USE_HIPBLAS
  hipblasHandle_t handle = hipBlasContextManager::gethipBlasHandle_t();
  #endif

  {
    #ifdef USE_CUBLAS
    sycl_queue.submit([&](sycl::handler &cgh) {
      // auto d_A = b_A.get_access<sycl::access::mode::read_write>(cgh);
        cgh.ext_codeplay_enqueue_native_command([=](sycl::interop_handle ih) {
            auto cudaStreamHandle = ih.get_native_queue<sycl::backend::ext_oneapi_cuda>();
            cublasSetStream(handle, cudaStreamHandle);   

          ReportCUBLASErrors(cublasGemmStridedBatchedEx(
            handle, transpose_type_notranspose, transpose_type_notranspose, N, M, K, &floatOne, B, CUDA_R_32F, N,
            N * K, A, CUDA_R_32F, K, K * M, &floatZero, Out, CUDA_R_32F, N, N * M,
          batchSize, CUDA_R_32F, CUBLAS_GEMM_DEFAULT));

          
        });
    });
    #elif defined(USE_HIPBLAS)
    sycl_queue.submit([&](sycl::handler &cgh) {
      // auto d_A = b_A.get_access<sycl::access::mode::read_write>(cgh);
        cgh.ext_codeplay_enqueue_native_command([=](sycl::interop_handle ih) {
            auto hipStreamHandle = ih.get_native_queue<sycl::backend::ext_oneapi_hip>();
            hipblasSetStream(handle, hipStreamHandle);   

          hipblasGemmStridedBatchedEx(
            handle, transpose_type_notranspose, transpose_type_notranspose, N, M, K, &floatOne, B, HIPBLAS_R_32F, N,
            N * K, A, HIPBLAS_R_32F, K, K * M, &floatZero, Out, HIPBLAS_R_32F, N, N * M,
          batchSize, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);

          
        });
    });  
    #else
      oneapi::mkl::blas::column_major::gemm_batch(sycl_queue, transpose_type_notranspose,
            transpose_type_notranspose, N_, M_, K_, floatOne, B, N_, N_ * K_, A, K_, K_ * M_, floatZero, Out, N_, N_ * M_, batchSize);
    #endif
  }
}

template <typename DataType>
void FusedWinogradConvSELayer<DataType>::Eval(
    int N, DataType* output, const DataType* input, const DataType* input2,
    void* scratch, size_t scratch_size, sycl::queue &sycl_queue, DataType***) {
  // Split the scratch space into two parts - use first part for holding
  // transformed input and second part for transformed output.

  // CERR << "FusedWinogradConvSELayer<DataType>::Eval. ";

  DataType* transformed_input = (DataType*)scratch;
  DataType* transformed_output =
      transformed_input + scratch_size / (2 * sizeof(DataType));

  InputTransform<DataType, false>(N, c_input_, transformed_input, input, sycl_queue);
  BaseLayer<DataType>::cublasRowMajorMatrixMul(
      transformed_input, transformed_weights_, transformed_output, N * 4, C, c_input_, 36, sycl_queue);

  if (act_ == ACTIVATION_NONE) {
    if (!has_se_ && use_bias_ && !skip_add_)
      OutputTransform<DataType, false, ACTIVATION_NONE, true, false, false, false>(
          N, C, 0, output, transformed_output, nullptr, biases_, nullptr, nullptr, nullptr, nullptr, sycl_queue);
    else
      throw Exception("unsupported network type!");
  } else if (act_ == ACTIVATION_RELU) {
    if (has_se_ && use_bias_ && skip_add_)
      OutputTransform<DataType, true, ACTIVATION_RELU, true, true, false, false>(
          N, C, se_k_, output, transformed_output, input2, biases_, w1_, b1_,
          w2_, b2_, sycl_queue);
    else if (!has_se_ && use_bias_ && !skip_add_) {
      if (op_nhcw_)
        OutputTransform<DataType, false, ACTIVATION_RELU, true, false, false, true>(
            N, C, 0, output, transformed_output, nullptr, biases_, nullptr,
            nullptr, nullptr, nullptr, sycl_queue);
      else
        OutputTransform<DataType, false, ACTIVATION_RELU, true, false, false, false>(
            N, C, 0, output, transformed_output, nullptr, biases_, nullptr,
            nullptr, nullptr, nullptr, sycl_queue);
    } else if (!has_se_ && use_bias_ && skip_add_)
      OutputTransform<DataType, false, ACTIVATION_RELU, true, true, false, false>(
          N, C, 0, output, transformed_output, input2, biases_, nullptr,
          nullptr, nullptr, nullptr, sycl_queue);
    else
      throw Exception("unsupported network type!");
  } else if (act_ == ACTIVATION_MISH) {
    if (has_se_ && use_bias_ && skip_add_)
      OutputTransform<DataType, true, ACTIVATION_MISH, true, true, false, false>(
          N, C, se_k_, output, transformed_output, input2, biases_, w1_, b1_,
          w2_, b2_, sycl_queue);
    else if (!has_se_ && use_bias_ && !skip_add_) {
      if (op_nhcw_)
        OutputTransform<DataType, false, ACTIVATION_MISH, true, false, false, true>(
            N, C, 0, output, transformed_output, nullptr, biases_, nullptr,
            nullptr, nullptr, nullptr, sycl_queue);
      else
        OutputTransform<DataType, false, ACTIVATION_MISH, true, false, false, false>(
            N, C, 0, output, transformed_output, nullptr, biases_, nullptr,
            nullptr, nullptr, nullptr, sycl_queue);
    } else if (!has_se_ && use_bias_ && skip_add_)
      OutputTransform<DataType, false, ACTIVATION_MISH, true, true, false, false>(
          N, C, 0, output, transformed_output, input2, biases_, nullptr,
          nullptr, nullptr, nullptr, sycl_queue);
    else
      throw Exception("unsupported network type!");
  } else
    throw Exception("unsupported network type!");
}

template <typename DataType>
FusedWinogradConvSELayer<DataType>::~FusedWinogradConvSELayer() {
  sycl::free(transformed_weights_, sycl_queue_);
  if (use_bias_) sycl::free(biases_, sycl_queue_);
  if (has_se_) {
    sycl::free(w1_, sycl_queue_);
    sycl::free(w2_, sycl_queue_);
    sycl::free(b1_, sycl_queue_);
    sycl::free(b2_, sycl_queue_);
  }
}

template <typename DataType>
Conv1Layer<DataType>::Conv1Layer(BaseLayer<DataType>* ip, int C, int H, int W,
                                 int Cin, ActivationFunction activation,
                                 bool bias, sycl::queue& sycl_queue)
    : BaseLayer<DataType>(C, H, W, ip, false, sycl_queue),
      c_input_(Cin),
      act_(activation),
      use_bias_(bias) {

  // Allocate memory for weights (filter tensor) and biases.
  const size_t weight_size = sizeof(DataType) * c_input_ * C * 1 * 1;
  weights_ = (DataType *)sycl::malloc_device(weight_size, sycl_queue_);

  if (use_bias_) {
    const size_t bias_size = sizeof(DataType) * C;
    // CERR << "Conv1Layer using bias " << bias_size;
    biases_ = (DataType *)sycl::malloc_device(bias_size, sycl_queue_);
  }
}

template <typename DataType> void Conv1Layer<DataType>::LoadWeights(float* pfilter, float* pBias, void* scratch) {
  const size_t weight_size = sizeof(float) * c_input_ * C * 1 * 1;
  const size_t bias_size = sizeof(float) * C;

  assert(scratch);

  sycl_queue_.memcpy(scratch, pfilter, weight_size).wait();
  copyTypeConverted((DataType*)weights_, (float*)scratch, C * c_input_ * 1 * 1, sycl_queue_);

  if (pBias) {
    sycl_queue_.memcpy(scratch, pBias, bias_size).wait();
    copyTypeConverted((DataType*)biases_, (float*)scratch, C, sycl_queue_);
  }
}


template <>
  void Conv1Layer<sycl::half>::cublasSpecialMatrixMul(const sycl::half* A, const sycl::half* B,
                                               sycl::half* Out, int M, int N, int K,
                                               int batchSize, sycl::queue &sycl_queue) {

   // Need to initialize 1.0 and 0.0 as hexadecimal for fp16 because typecasting
  // float to sycl::half type doesn't work before CUDA 10.0

  #ifdef USE_CUBLAS
   cublasHandle_t handle = cuBlasContextManager::getcuBlasHandle_t();
  #endif

  #ifdef USE_HIPBLAS
   hipblasHandle_t handle = hipBlasContextManager::gethipBlasHandle_t();
  #endif


   #ifdef USE_CUBLAS
    __half_raw one_h{0x3C00};
    __half_raw zero_h{0};
    half alpha = one_h;
    half beta = zero_h;

    #else
    sycl::half alpha = 1;
    sycl::half beta = 0;
    #endif

#ifdef USE_CUBLAS
    sycl_queue.submit([&](sycl::handler &cgh) {
         
         cgh.ext_codeplay_enqueue_native_command([=](sycl::interop_handle ih) {
  
          auto cudaStreamHandle = ih.get_native_queue<sycl::backend::ext_oneapi_cuda>();
          cublasSetStream(handle, cudaStreamHandle);


         ReportCUBLASErrors(cublasGemmStridedBatchedEx(
         handle, transpose_type_notranspose, transpose_type_notranspose, N, M, K, &one_h, B, CUDA_R_16F, N,
         N * K, A, CUDA_R_16F, K, 0, &zero_h, Out, CUDA_R_16F, N, N * M,
         batchSize, CUDA_R_16F, CUBLAS_GEMM_DEFAULT));

         });   
   });
#elif defined(USE_HIPBLAS)
    sycl_queue.submit([&](sycl::handler &cgh) {
      cgh.ext_codeplay_enqueue_native_command([=](sycl::interop_handle ih) {
         auto hipStreamHandle = ih.get_native_queue<sycl::backend::ext_oneapi_hip>();
         hipblasSetStream(handle, hipStreamHandle);
         hipblasGemmStridedBatchedEx(
              handle, transpose_type_notranspose, transpose_type_notranspose,
              N, M, K, &alpha, B, HIPBLAS_R_16F, N, N * K, A, HIPBLAS_R_16F, K,
              0, &beta, Out, HIPBLAS_R_16F, N, N * M, batchSize, HIPBLAS_COMPUTE_16F,
              HIPBLAS_GEMM_DEFAULT);
      });
    });
#else
    int64_t M_ = M;
    int64_t N_ = N;
    int64_t K_ = K;
    oneapi::mkl::blas::column_major::gemm_batch(
        sycl_queue, transpose_type_notranspose, transpose_type_notranspose, N_,
        M_, K_, alpha, B, N_, N_ * K_, A, K_, 0, beta, Out, N_, N_ * M_,
        batchSize);
#endif
}

template <>
void Conv1Layer<float>::cublasSpecialMatrixMul(const float* A, const float* B,
                                               float* Out, int M, int N, int K,
                                               int batchSize, sycl::queue &sycl_queue) {
  float floatOne = 1.0f;
  float floatZero = 0.0f;


  int64_t M_ = M;
  int64_t N_ = N;
  int64_t K_ = K;

  #ifdef USE_CUBLAS
   cublasHandle_t handle = cuBlasContextManager::getcuBlasHandle_t();
  #endif

  #ifdef USE_HIPBLAS
   hipblasHandle_t handle = hipBlasContextManager::gethipBlasHandle_t();
  #endif

  // NOTE strideB set to 0 below!
  {
    #ifdef USE_CUBLAS
    sycl_queue.submit([&](sycl::handler &cgh) {
        
        cgh.ext_codeplay_enqueue_native_command([=](sycl::interop_handle ih) {
  
         auto cudaStreamHandle = ih.get_native_queue<sycl::backend::ext_oneapi_cuda>();
         cublasSetStream(handle, cudaStreamHandle);


        ReportCUBLASErrors(cublasGemmStridedBatchedEx(
          handle, transpose_type_notranspose, transpose_type_notranspose, N, M, K, &floatOne, B, CUDA_R_32F, N,
          N * K, A, CUDA_R_32F, K, 0, &floatZero, Out, CUDA_R_32F, N, N * M,
          batchSize, CUDA_R_32F, CUBLAS_GEMM_DEFAULT));

        });   
    });
    #elif defined(USE_HIPBLAS)
    sycl_queue.submit([&](sycl::handler &cgh) {
        
        cgh.ext_codeplay_enqueue_native_command([=](sycl::interop_handle ih) {
         auto hipStreamHandle = ih.get_native_queue<sycl::backend::ext_oneapi_hip>();
  
         hipblasSetStream(handle, hipStreamHandle);


        hipblasGemmStridedBatchedEx(
          handle, transpose_type_notranspose, transpose_type_notranspose, N, M, K, &floatOne, B, HIPBLAS_R_32F, N,
          N * K, A, HIPBLAS_R_32F, K, 0, &floatZero, Out, HIPBLAS_R_32F, N, N * M,
          batchSize, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);

        });   
    });
    #else
      oneapi::mkl::blas::column_major::gemm_batch(
        sycl_queue, transpose_type_notranspose,
        transpose_type_notranspose, N_, M_, K_, floatOne, B, N_, N_ * K_, A, K_,
        0, floatZero, Out, N_, N_ * M_, batchSize); 
    #endif
  }
}

template <typename DataType>
void Conv1Layer<DataType>::Eval(int N, DataType* output, const DataType* input,
                                const DataType* /*input2*/, void* /*scratch*/,
                                size_t /*scratch_size*/,
                                sycl::queue &sycl_queue, DataType***) {
  // CERR << "Conv1Layer<DataType>::Eval. ";

  cublasSpecialMatrixMul(weights_, input, output, C, H * W, c_input_, N, sycl_queue);
 // CERR << "cublasSpecialMatrixMul. ";

  if (use_bias_){
  // CERR << "addBias. " << N << " " << C << " " << H << " " << W;
    addBias_NCHW(output, output, biases_, N, C, H, W, act_, sycl_queue);
  } else if (act_ != ACTIVATION_NONE) {
    addVectors(output, output, (DataType*)nullptr, N * C * H * W, N * C * H * W, 0, act_, sycl_queue);
  //  CERR << "addVectors. ";
  }
}

template <typename DataType>
Conv1Layer<DataType>::~Conv1Layer() {
 
  free(weights_, sycl_queue_);
  if (use_bias_) 
    free(biases_, sycl_queue_);
}

template <typename DataType>
ResidualBlock<DataType>::ResidualBlock(BaseLayer<DataType>* ip, int C, bool se,
                                       int se_k, bool first,
                                       bool last, ActivationFunction activation,
                                       int shared_mem_size, sycl::queue& sycl_queue)
    : BaseLayer<DataType>(C, 8, 8, ip, ip->isNHWC(), sycl_queue),
      has_se_(se),
      se_k_(se_k),
      c_input_(C),
      first_block_(first),
      last_block_(last),
      shared_mem_size_(shared_mem_size),
      act_(activation) {

  if (act_ != ACTIVATION_RELU && act_ != ACTIVATION_MISH) {
    throw Exception("Unsupported activation for residual block.");
  }

  // Allocate memory for weights (filter tensor) and biases.
  const size_t weight_size = sizeof(DataType) * C * C * 3 * 3;

  const size_t bias_size = sizeof(DataType) * C;
  biases0_ = (DataType *)sycl::malloc_device(bias_size, sycl_queue_);
  biases1_ = (DataType *)sycl::malloc_device(bias_size, sycl_queue_);

  // 6x6 transformed filter size, for 3x3 convolution
  transformed_weights0_ = (DataType *)sycl::malloc_device(weight_size * 4, sycl_queue_);
  transformed_weights1_ = (DataType *)sycl::malloc_device(weight_size * 4, sycl_queue_);  


  if (has_se_) {
    const size_t num_weights1 = C * se_k_;
    const size_t num_weights2 = num_weights1 * 2;
    const size_t num_biases1 = se_k_;
    const size_t num_biases2 = 2 * C;

    const size_t weight_size1 = sizeof(DataType) * num_weights1;
    const size_t weight_size2 = sizeof(DataType) * num_weights2;
    const size_t biases_size1 = sizeof(DataType) * num_biases1;
    const size_t biases_size2 = sizeof(DataType) * num_biases2;


    w1_ = (DataType *)sycl::malloc_device(weight_size1, sycl_queue_);
    w2_ = (DataType *)sycl::malloc_device(weight_size2, sycl_queue_);
    b1_ = (DataType *)sycl::malloc_device(biases_size1, sycl_queue_);
    b2_ = (DataType *)sycl::malloc_device(biases_size2, sycl_queue_);

  }
}

template <typename DataType>
void ResidualBlock<DataType>::LoadWeights0(float* pfilter, float* pBias,
                                           void* scratch) {

  const size_t weight_size = sizeof(float) * c_input_ * C * 3 * 3;
  const size_t bias_size = sizeof(float) * C;

  // Store untransformed weights in scratch.
  const DataType* weights = (DataType*)scratch + weight_size;

  // first copy from CPU memory to scratch space in GPU memory
  // and then do the type conversion using a kernel
  assert(scratch);
  sycl_queue_.memcpy(scratch, pfilter, weight_size).wait();

  copyTypeConverted((DataType*)weights, (float*)scratch, C * c_input_ * 3 * 3, sycl_queue_);

  if (pBias) {
    sycl_queue_.memcpy(scratch, pBias, bias_size).wait();
    copyTypeConverted((DataType*)biases0_, (float*)scratch, C, sycl_queue_);
  }

  // run winograd transform kernel for the filter
  FilterTransform(C, c_input_, transformed_weights0_, weights, sycl_queue_);
}

template <typename DataType> void ResidualBlock<DataType>::LoadWeights1(float* pfilter, float* pBias, void* scratch) {
  
  const size_t weight_size = sizeof(float) * C * C * 3 * 3;
  const size_t bias_size = sizeof(float) * C;

  // Store untransformed weights in scratch.
  const DataType* weights = (DataType*)scratch + weight_size;

  // first copy from CPU memory to scratch space in GPU memory
  // and then do the type conversion using a kernel
  assert(scratch);
  sycl_queue_.memcpy(scratch, pfilter, weight_size).wait();

  copyTypeConverted((DataType*)weights, (float*)scratch, C * C * 3 * 3, sycl_queue_);

  if (pBias) {
    sycl_queue_.memcpy(scratch, pBias, bias_size);
    copyTypeConverted((DataType*)biases1_, (float*)scratch, C, sycl_queue_);
  }

  // run winograd transform kernel for the filter
  FilterTransform(C, C, transformed_weights1_, weights, sycl_queue_);
}

template <typename DataType> void ResidualBlock<DataType>::LoadSEWeights(float* w1, float* b1, float* w2, float* b2, void* scratch) {

  const size_t num_weights1 = C * se_k_;
  const size_t num_weights2 = num_weights1 * 2;
  const size_t num_biases1 = se_k_;
  const size_t num_biases2 = 2 * C;

  // The shader uses transposed weight matrices.
  std::vector<float> temp_transposed(num_weights2);

  CpuTranspose(temp_transposed.data(), w1, se_k_, C);
  
  sycl_queue_.memcpy(scratch, temp_transposed.data(), num_weights1 * sizeof(float)).wait();
  copyTypeConverted((DataType*)w1_, (float*)scratch, (int)num_weights1, sycl_queue_);

  CpuTranspose(temp_transposed.data(), w2, 2 * C, se_k_);
  
  sycl_queue_.memcpy(scratch, temp_transposed.data(), num_weights2 * sizeof(float)).wait(); 
  copyTypeConverted((DataType*)w2_, (float*)scratch, (int)num_weights2, sycl_queue_);

  
  sycl_queue_.memcpy(scratch, b1, num_biases1 * sizeof(float)).wait();
  copyTypeConverted((DataType*)b1_, (float*)scratch, (int)num_biases1, sycl_queue_);

  
  sycl_queue_.memcpy(scratch, b2, num_biases2 * sizeof(float)).wait();
  copyTypeConverted((DataType*)b2_, (float*)scratch, (int)num_biases2, sycl_queue_);
}

template <typename DataType>
void ResidualBlock<DataType>::Eval(int N, DataType* output,
                                   const DataType* input,
                                   const DataType* /*input2*/, void* scratch,
                                   size_t scratch_size, sycl::queue &sycl_queue, DataType***) {
  // CERR << "ResidualBlock<DataType>::Eval. ";
  //  normally:
  //  - "output" initially contains the transformed input,
  //     and after this layer, it contains the transformed input for next layer
  //  - "input" contains the original/untransformed input
  //  special cases:
  //    - for first_block_, input is real input (untransformed)
  //    - for last_block_, output is the final output of this block
  //    (untransformed)

  // Split the scratch space into two parts - use first part for holding
  // transformed input and second part for transformed output.
  DataType* transformed_input;
  DataType* transformed_output;
  if (!scratch) {
    // Caller wants us to sub-allocate all memory we need from "output" tensor.
    transformed_input = output;  // This is true in normal cases too!
    transformed_output = transformed_input + (N * C * 8 * 8 * 36 / 16);
  } else {
    transformed_input = (DataType*)scratch;
    transformed_output =
        transformed_input + scratch_size / (2 * sizeof(DataType));
  }

  if (first_block_) {
    InputTransform<DataType, true>(N, c_input_, transformed_input, input, sycl_queue_);
    BaseLayer<DataType>::cublasRowMajorMatrixMul(
        transformed_input, transformed_weights0_, transformed_output, N * 4, C,
        c_input_, 36, sycl_queue);
  } else {
    BaseLayer<DataType>::cublasRowMajorMatrixMul(output, transformed_weights0_,
                                                 transformed_output, N * 4, C,
                                                 c_input_, 36, sycl_queue);
  }

  if (act_ == ACTIVATION_RELU) {
    OutputInputTransform<DataType, false, ACTIVATION_RELU, true, false>(
        N, C, 0, transformed_input, transformed_output, nullptr, biases0_,
        nullptr, nullptr, nullptr, nullptr, sycl_queue);
  } else if (act_ == ACTIVATION_MISH) {
    OutputInputTransform<DataType, false, ACTIVATION_MISH, true, false>(
        N, C, 0, transformed_input, transformed_output, nullptr, biases0_,
        nullptr, nullptr, nullptr, nullptr, sycl_queue);
  }
  // "transformed_input" tensor now contains transformed input for the next
  // convolution

  BaseLayer<DataType>::cublasRowMajorMatrixMul(
      transformed_input, transformed_weights1_, transformed_output, N * 4, C, C,
      36, sycl_queue);

  const bool fp16 = std::is_same<sycl::half, DataType>::value;
  bool allowFusing =
      (C <= kMaxResBlockFusingChannels) ||
      (fp16 && (shared_mem_size_ >= kMaxResBlockFusingSeFp16AmpereSmem) &&
       (C <= kMaxResBlockFusingSeKFp16Ampere));

  if (act_ == ACTIVATION_RELU) {
    if (last_block_) {
      if (has_se_)
        OutputTransform<DataType, true, ACTIVATION_RELU, true, true, true,
                        false>(N, C, se_k_, output, transformed_output, input,
                               biases1_, w1_, b1_, w2_, b2_, sycl_queue);
      else
        OutputTransform<DataType, false, ACTIVATION_RELU, true, true, true,
                        false>(N, C, se_k_, output, transformed_output, input,
                               biases1_, w1_, b1_, w2_, b2_, sycl_queue);
    } else {
      if (has_se_) {
        if (allowFusing) {
          OutputInputTransform<DataType, true, ACTIVATION_RELU, true, true>(
              N, C, se_k_, output, transformed_output, input, biases1_, w1_,
              b1_, w2_, b2_, sycl_queue);
        } else {
          OutputTransform<DataType, true, ACTIVATION_RELU, true, true, true,
                          true>(N, C, se_k_, (DataType*)input,
                                transformed_output, input, biases1_, w1_, b1_,
                                w2_, b2_, sycl_queue);
          InputTransform<DataType, true>(N, C, output, (DataType*)input,
                                         sycl_queue);
        }
      } else
        OutputInputTransform<DataType, false, ACTIVATION_RELU, true, true>(
            N, C, se_k_, output, transformed_output, input, biases1_, w1_, b1_,
            w2_, b2_, sycl_queue);
    }
  } else if (act_ == ACTIVATION_MISH) {
    if (last_block_) {
      if (has_se_)
        OutputTransform<DataType, true, ACTIVATION_MISH, true, true, true,
                        false>(N, C, se_k_, output, transformed_output, input,
                               biases1_, w1_, b1_, w2_, b2_, sycl_queue);
      else
        OutputTransform<DataType, false, ACTIVATION_MISH, true, true, true,
                        false>(N, C, se_k_, output, transformed_output, input,
                               biases1_, w1_, b1_, w2_, b2_, sycl_queue);
    } else {
      if (has_se_) {
        if (allowFusing) {
          OutputInputTransform<DataType, true, ACTIVATION_MISH, true, true>(
              N, C, se_k_, output, transformed_output, input, biases1_, w1_,
              b1_, w2_, b2_, sycl_queue);
        } else {
          OutputTransform<DataType, true, ACTIVATION_MISH, true, true, true,
                          true>(N, C, se_k_, (DataType*)input,
                                transformed_output, input, biases1_, w1_, b1_,
                                w2_, b2_, sycl_queue);
          InputTransform<DataType, true>(N, C, output, (DataType*)input,
                                         sycl_queue);
        }
      } else
        OutputInputTransform<DataType, false, ACTIVATION_MISH, true, true>(
            N, C, se_k_, output, transformed_output, input, biases1_, w1_, b1_,
            w2_, b2_, sycl_queue);
    }
  }
  // "output" tensor now contains transformed input for the next
  // convolution
}

template <typename DataType>
ResidualBlock<DataType>::~ResidualBlock() {

  free(transformed_weights0_, sycl_queue_);
  free(biases0_, sycl_queue_);
  free(transformed_weights1_, sycl_queue_);
  free(biases1_, sycl_queue_);
  if (has_se_) {
    free(w1_, sycl_queue_);
    free(w2_, sycl_queue_);
    free(b1_, sycl_queue_);
    free(b2_, sycl_queue_);
  }
}

template <typename DataType>
void allocAndUpload(DataType** gpu_dest, const std::vector<float>& cpu_src,
                    void* scratch, sycl::queue &sycl_queue) {
  size_t size = cpu_src.size() * sizeof(DataType);
  if (size == 0) {
    *gpu_dest = nullptr;
    return;
  }


  *gpu_dest = (DataType*)sycl::malloc_device(size, sycl_queue);

   sycl_queue.memcpy(scratch, const_cast<float*>(cpu_src.data()), cpu_src.size() * sizeof(float)).wait();

   copyTypeConverted((DataType*)(*gpu_dest), (float*)scratch, (int)cpu_src.size(), sycl_queue);
}

// Uploads concatenated CPU float weight segments directly into one device
// buffer, avoiding separate dead duplicate GPU allocations.
template <typename DataType>
void allocAndUploadSegments(
    DataType** gpu_dest, void* scratch, sycl::queue& sycl_queue,
    std::initializer_list<const std::vector<float>*> segments) {
  size_t total = 0;
  for (const auto* src : segments) {
    if (src != nullptr) total += src->size();
  }
  if (total == 0) {
    *gpu_dest = nullptr;
    return;
  }
  *gpu_dest =
      (DataType*)sycl::malloc_device(total * sizeof(DataType), sycl_queue);
  size_t offset = 0;
  for (const auto* src : segments) {
    if (src == nullptr || src->empty()) continue;
    sycl_queue
        .memcpy(scratch, const_cast<float*>(src->data()),
                src->size() * sizeof(float))
        .wait();
    copyTypeConverted(*gpu_dest + offset, (float*)scratch, (int)src->size(),
                      sycl_queue);
    offset += src->size();
  }
}

template <typename DataType>
AttentionPolicyHead<DataType>::AttentionPolicyHead(
    BaseLayer<DataType>* ip, const MultiHeadWeights::PolicyHead& weights,
    void* scratch, bool attention_body, ActivationFunction act,
    int max_batch_size, sycl::queue &sycl_queue)
    : BaseLayer<DataType>(64 * 64 + 24 * 8, 1, 1, ip, sycl_queue),
      attention_body_(attention_body),
      // Old networks without attention body (e.g. T79) use hardcoded SELU
      // activations.
      act_(attention_body ? act : ACTIVATION_SELU),
      max_batch_size_(max_batch_size) {
  embedding_op_size_ = weights.ip_pol_b.size();
  wq_op_size_ = weights.ip2_pol_b.size();
  wk_op_size_ = weights.ip3_pol_b.size();

  encoder_heads_ = weights.pol_encoder_head_count;
  policy_d_model_ = wq_op_size_;
  ip_pol_w_ = nullptr;
  ip2_pol_w_ = nullptr;
  ip2_pol_b_ = nullptr;
  ip3_pol_w_ = nullptr;
  ip3_pol_b_ = nullptr;
  wqk_w_ = nullptr;
  wqk_b_ = nullptr;
  ip4_pol_w_ = nullptr;
  allocAndUpload<DataType>(&ip_pol_b_, weights.ip_pol_b, scratch, sycl_queue_);

  // big allocation to hold wq and wk biases one after the other
  allocAndUploadSegments<DataType>(&wqk_b_, scratch, sycl_queue_,
                                   {& weights.ip2_pol_b,& weights.ip3_pol_b
  });

  // QCALv2 attention-policy INT8 (kinds 14/15). Trigger on has_attn_pol_int8.
  // Consume calibrated w_i8/w_scales/FBC biases directly; 100% GPU.
#if !defined(USE_CUBLAS) && !defined(USE_HIPBLAS)
  if (weights.has_attn_pol_int8) {
    use_attn_pol_int8_ = true;
    auto upload_s8 = [&](const std::vector<int8_t>& src) -> int8_t* {
      int8_t* ptr = sycl::malloc_device<int8_t>(src.size(), sycl_queue_);
      sycl_queue_.memcpy(ptr, src.data(), src.size()).wait();
      return ptr;
    };
    auto upload_f = [&](const std::vector<float>& src) -> float* {
      float* ptr = sycl::malloc_device<float>(src.size(), sycl_queue_);
      sycl_queue_.memcpy(ptr, src.data(), src.size() * sizeof(float)).wait();
      return ptr;
    };
    auto upload_comb = [&](const std::vector<float>& w_sc,
                            float act_sc) -> float* {
      std::vector<float> comb(w_sc.size());
      for (size_t i = 0; i < w_sc.size(); ++i) comb[i] = w_sc[i] * act_sc;
      float* ptr = sycl::malloc_device<float>(comb.size(), sycl_queue_);
      sycl_queue_.memcpy(ptr, comb.data(), comb.size() * sizeof(float)).wait();
      return ptr;
    };
    ip_pol_s8_ = upload_s8(weights.ip_pol_w_i8);
    ip_pol_w_scales_ = upload_f(weights.ip_pol_w_scales);
    ip_pol_comb_scales_ =
        upload_comb(weights.ip_pol_w_scales, weights.attn_pol_act_scale);
    ip_pol_inv_act_scale_ = weights.attn_pol_act_scale > 0.0f
                                ? 1.0f / weights.attn_pol_act_scale
                                : 0.0f;
    ip_pol_act_zp_ = weights.attn_pol_act_zp;
    ip_pol_dynamic_ = weights.attn_pol_dynamic_act;
    // Fuse ip2+ip3 (wq+wk) like FP wqk.
    {
      std::vector<int8_t> wqk_i8;
      wqk_i8.reserve(weights.ip2_pol_w_i8.size() +
                     weights.ip3_pol_w_i8.size());
      wqk_i8.insert(wqk_i8.end(), weights.ip2_pol_w_i8.begin(),
                    weights.ip2_pol_w_i8.end());
      wqk_i8.insert(wqk_i8.end(), weights.ip3_pol_w_i8.begin(),
                    weights.ip3_pol_w_i8.end());
      wqk_s8_ = upload_s8(wqk_i8);
      std::vector<float> wqk_sc;
      wqk_sc.reserve(weights.ip2_pol_w_scales.size() +
                     weights.ip3_pol_w_scales.size());
      wqk_sc.insert(wqk_sc.end(), weights.ip2_pol_w_scales.begin(),
                    weights.ip2_pol_w_scales.end());
      wqk_sc.insert(wqk_sc.end(), weights.ip3_pol_w_scales.begin(),
                    weights.ip3_pol_w_scales.end());
      wqk_w_scales_ = upload_f(wqk_sc);
      wqk_comb_scales_ =
          upload_comb(wqk_sc, weights.attn_pol_act_scale);
      wqk_inv_act_scale_ = ip_pol_inv_act_scale_;
      wqk_act_zp_ = weights.attn_pol_act_zp;
      wqk_dynamic_ = weights.attn_pol_dynamic_act;
    }
    attn_pol_row_scales_ = sycl::malloc_device<float>(
        static_cast<size_t>(max_batch_size) * 64, sycl_queue_);
    CERR << "Using SYCL W8A8 INT8 attention policy (ip_pol,wqk"
         << (weights.attn_pol_dynamic_act ? ", dynamic_act" : ", static")
         << ").";
    // Persistent INT8 scratch for policy GEMMs (100% GPU, no per-Eval malloc).
    {
      const size_t input_c = ip != nullptr ? static_cast<size_t>(ip->GetC()) : 0;
      const size_t max_act_cols =
          std::max(input_c, static_cast<size_t>(embedding_op_size_));
      const size_t max_s32_cols = std::max(
          static_cast<size_t>(embedding_op_size_),
          static_cast<size_t>(policy_d_model_) * 2);
      const size_t max_act =
          static_cast<size_t>(max_batch_size) * 64 * max_act_cols;
      const size_t max_s32 =
          static_cast<size_t>(max_batch_size) * 64 * max_s32_cols;
      attn_int8_buf_ = sycl::malloc_device<uint8_t>(max_act, sycl_queue_);
      attn_s32_buf_ = sycl::malloc_device<int32_t>(max_s32, sycl_queue_);
      attn_zero_ = sycl::malloc_device<int32_t>(1, sycl_queue_);
      if (attn_int8_buf_ == nullptr || attn_s32_buf_ == nullptr ||
          attn_zero_ == nullptr) {
        if (attn_int8_buf_ != nullptr) {
          sycl::free(attn_int8_buf_, sycl_queue_);
          attn_int8_buf_ = nullptr;
        }
        if (attn_s32_buf_ != nullptr) {
          sycl::free(attn_s32_buf_, sycl_queue_);
          attn_s32_buf_ = nullptr;
        }
        if (attn_zero_ != nullptr) {
          sycl::free(attn_zero_, sycl_queue_);
          attn_zero_ = nullptr;
        }
        throw Exception(
            "Failed to allocate SYCL INT8 attention policy scratch buffers.");
      }
      sycl_queue_.memset(attn_zero_, 0, sizeof(int32_t)).wait();
    }
  }
#endif

  // Wave-3 P3d promo (kind 15 sub 3, weight-only 256x4, dynamic-row): INT8
  // GEMM over the gathered K-slice rows. Trigger on has_ip4_pol_int8 with
  // well-formed vectors; otherwise the FP32 ComputePromotionLogits path stays.
#if !defined(USE_CUBLAS) && !defined(USE_HIPBLAS)
  if (weights.has_ip4_pol_int8 && !weights.ip4_pol_w_i8.empty() &&
      weights.ip4_pol_w_scales.size() == 4 &&
      weights.ip4_pol_w_i8.size() ==
          weights.ip4_pol_w_scales.size() *
              static_cast<size_t>(policy_d_model_)) {
    use_ip4_pol_int8_ = UploadInt8Dense(
        weights.ip4_pol_w_i8, weights.ip4_pol_w_scales,
        weights.ip4_pol_act_scale, weights.ip4_pol_act_zp, policy_d_model_, 4,
        8, max_batch_size_, sycl_queue_, &ip4_s8_, &ip4_w_scales_,
        &ip4_comb_scales_, &ip4_inv_act_scale_, &ip4_act_zp_, &promo_u8_,
        &promo_s32_, &promo_zero_, &promo_row_scales_);
    ip4_dynamic_ = weights.ip4_pol_dynamic_act;
    if (use_ip4_pol_int8_) {
      promo_out_ = (DataType*)sycl::malloc_device(
          sizeof(DataType) * static_cast<size_t>(max_batch_size_) * 8 * 4,
          sycl_queue_);
      CERR << "Using SYCL W8A8 INT8 promotion logits"
           << (ip4_dynamic_ ? " (dynamic_act)." : " (static).");
    }
  }
#endif

  if (!use_attn_pol_int8_) {
    allocAndUpload<DataType>(&ip_pol_w_, weights.ip_pol_w, scratch,
                             sycl_queue_);
    allocAndUploadSegments<DataType>(&wqk_w_, scratch, sycl_queue_,
                                     {&weights.ip2_pol_w, &weights.ip3_pol_w});
  }
  if (!use_ip4_pol_int8_) {
    allocAndUpload<DataType>(&ip4_pol_w_, weights.ip4_pol_w, scratch,
                             sycl_queue_);
  }

  for (const auto& enc : weights.pol_encoder) {
    EncoderBlock<DataType>* pW = new EncoderBlock<DataType>(
        enc, scratch, encoder_heads_, embedding_op_size_,
        1.0f,  // using alpha = 1 for now (TODO: may change?)
        nullptr, 0,  // smolgen weights not implemented in
                     // policy encoder heads yet.
        max_batch_size, ACTIVATION_SWISH, act_,
        1e-6, sycl_queue_);  // attentionbody nets don't have policy encoders, so
                       // using old epsilon for backward compatibility with T78.
    encoder_weights_.emplace_back(pW);
  }
}

template <typename DataType>
EncoderBlock<DataType>::EncoderBlock(
    const MultiHeadWeights::EncoderLayer& cpu_weights, void* scratch, int heads,
    int size, float alpha, DataType* smolgen_global_scratch,
    int smolgen_global_size, int max_batch_size, ActivationFunction smolgen_act,
    ActivationFunction ffn_act, float default_eps, sycl::queue &sycl_queue,
    bool use_int8, const BaseWeights* base_weights,
    const SmolgenSharedInt8* shared_smolgen_int8)
    : embedding_op_size_(size),
      encoder_heads_(heads),
      alpha_(alpha),
      has_smolgen_(cpu_weights.mha.has_smolgen),
      smolgen_activation_(smolgen_act),
      ffn_activation_(ffn_act),
      max_batch_size_(max_batch_size),
      default_eps_(default_eps),
      sycl_queue_(sycl_queue) {
  mha_q_size_ = cpu_weights.mha.q_b.size();
  mha_k_size_ = cpu_weights.mha.k_b.size();
  mha_v_size_ = cpu_weights.mha.v_b.size();
  mha_dense_size_ = cpu_weights.mha.dense_b.size();
  ffn_dense1_size_ = cpu_weights.ffn.dense1_b.size();
  ffn_dense2_size_ = cpu_weights.ffn.dense2_b.size();

#if !defined(USE_CUBLAS) && !defined(USE_HIPBLAS)
  const bool use_trunk_int8 =
      use_int8 && cpu_weights.mha.has_int8 && cpu_weights.ffn.has_int8;
  const bool use_smolgen_stack_int8 =
      use_int8 && cpu_weights.mha.smolgen.has_compress_int8 &&
      cpu_weights.mha.smolgen.has_dense1_int8 &&
      cpu_weights.mha.smolgen.has_dense2_int8;
#else
  constexpr bool use_trunk_int8 = false;
  constexpr bool use_smolgen_stack_int8 = false;
#endif
  use_int8_ = use_trunk_int8;
  use_smolgen_int8_ = use_smolgen_stack_int8;

  // Packed QKV biases are consumed by both FP and INT8 dequant paths.
  // Upload the packed buffers directly instead of per-projection duplicates.
  allocAndUploadSegments<DataType>(&mha_qkv_b, scratch, sycl_queue_,
      {&cpu_weights.mha.q_b, &cpu_weights.mha.k_b, &cpu_weights.mha.v_b});
  mha_q_b = nullptr;
  mha_k_b = nullptr;
  mha_v_b = nullptr;
  mha_q_w = nullptr;
  mha_k_w = nullptr;
  mha_v_w = nullptr;

  // big allocation to hold qkv weights one after the other
  if (!use_trunk_int8) {
    allocAndUploadSegments<DataType>(
        &mha_qkv_w, scratch, sycl_queue_,
        {& cpu_weights.mha.q_w,& cpu_weights.mha.k_w,& cpu_weights.mha.v_w});
  } else {
    mha_qkv_w = nullptr;
  }

  if (!use_trunk_int8) {

  allocAndUpload<DataType>(&mha_dense_w, cpu_weights.mha.dense_w, scratch, sycl_queue_);
  } else {
    mha_dense_w = nullptr;
  }
  allocAndUpload<DataType>(&mha_dense_b, cpu_weights.mha.dense_b, scratch, sycl_queue_);

  allocAndUpload<DataType>(&ln1_gammas, cpu_weights.ln1_gammas, scratch, sycl_queue_);
  allocAndUpload<DataType>(&ln1_betas, cpu_weights.ln1_betas, scratch, sycl_queue_);

  if (!use_trunk_int8) {

  allocAndUpload<DataType>(&ffn_dense1_w, cpu_weights.ffn.dense1_w, scratch, sycl_queue_);
  } else {
    ffn_dense1_w = nullptr;
  }
  allocAndUpload<DataType>(&ffn_dense1_b, cpu_weights.ffn.dense1_b, scratch, sycl_queue_);

  if (!use_trunk_int8) {

  allocAndUpload<DataType>(&ffn_dense2_w, cpu_weights.ffn.dense2_w, scratch, sycl_queue_);
  } else {
    ffn_dense2_w = nullptr;
  }
  allocAndUpload<DataType>(&ffn_dense2_b, cpu_weights.ffn.dense2_b, scratch, sycl_queue_);

  allocAndUpload<DataType>(&ln2_gammas, cpu_weights.ln2_gammas, scratch, sycl_queue_);
  allocAndUpload<DataType>(&ln2_betas, cpu_weights.ln2_betas, scratch, sycl_queue_);

  // Smolgen weights.
  if (has_smolgen_) {
    smol_compress_size_ = cpu_weights.mha.smolgen.compress.size() / mha_q_size_;
    smol_dense_1_size_ = cpu_weights.mha.smolgen.dense1_b.size();
    smol_dense_2_size_ = cpu_weights.mha.smolgen.dense2_b.size();
    smol_global_size_ = smolgen_global_size;

    if (!use_smolgen_stack_int8) {

    allocAndUpload<DataType>(&smol_compress, cpu_weights.mha.smolgen.compress,
                             scratch, sycl_queue_);
    allocAndUpload<DataType>(&smol_dense1_w, cpu_weights.mha.smolgen.dense1_w,
                             scratch, sycl_queue_);
    } else {
      smol_compress = nullptr;
      smol_dense1_w = nullptr;
    }
    allocAndUpload<DataType>(&smol_dense1_b, cpu_weights.mha.smolgen.dense1_b,
                             scratch, sycl_queue_);
    if (!use_smolgen_stack_int8) {
    allocAndUpload<DataType>(&smol_dense2_w, cpu_weights.mha.smolgen.dense2_w,
                             scratch, sycl_queue_);
    } else {
      smol_dense2_w = nullptr;
    }
    allocAndUpload<DataType>(&smol_dense2_b, cpu_weights.mha.smolgen.dense2_b,
                             scratch, sycl_queue_);

    allocAndUpload<DataType>(&smol_ln1_gammas,
                             cpu_weights.mha.smolgen.ln1_gammas, scratch, sycl_queue_);
    allocAndUpload<DataType>(&smol_ln1_betas, cpu_weights.mha.smolgen.ln1_betas,
                             scratch, sycl_queue_);
    allocAndUpload<DataType>(&smol_ln2_gammas,
                             cpu_weights.mha.smolgen.ln2_gammas, scratch, sycl_queue_);
    allocAndUpload<DataType>(&smol_ln2_betas, cpu_weights.mha.smolgen.ln2_betas,
                             scratch, sycl_queue_);

    // GPU memory already allocated in AttentionBody.
    smol_global = smolgen_global_scratch;
  }

#if !defined(USE_CUBLAS) && !defined(USE_HIPBLAS)
  if (use_trunk_int8) {
    auto upload_s8 = [&](const std::vector<int8_t>& src) -> int8_t* {
      int8_t* ptr = sycl::malloc_device<int8_t>(src.size(), sycl_queue_);
      sycl_queue_.memcpy(ptr, src.data(), src.size()).wait();
      return ptr;
    };
    auto upload_comb_scales = [&](const std::vector<float>& w_sc,
                                  float act_sc) -> float* {
      std::vector<float> comb(w_sc.size());
      for (size_t i = 0; i < w_sc.size(); ++i) comb[i] = w_sc[i] * act_sc;
      float* ptr = sycl::malloc_device<float>(comb.size(), sycl_queue_);
      sycl_queue_.memcpy(ptr, comb.data(), comb.size() * sizeof(float)).wait();
      return ptr;
    };
    auto upload_f = [&](const std::vector<float>& src) -> float* {
      float* ptr = sycl::malloc_device<float>(src.size(), sycl_queue_);
      sycl_queue_.memcpy(ptr, src.data(), src.size() * sizeof(float)).wait();
      return ptr;
    };

    // Fused QKV INT8 weights [3 * d_model, embedding_op_size]
    const size_t q_elems = cpu_weights.mha.q_w_i8.size();
    std::vector<int8_t> qkv_i8(q_elems * 3);
    std::memcpy(qkv_i8.data(), cpu_weights.mha.q_w_i8.data(), q_elems);
    std::memcpy(qkv_i8.data() + q_elems, cpu_weights.mha.k_w_i8.data(), q_elems);
    std::memcpy(qkv_i8.data() + q_elems * 2, cpu_weights.mha.v_w_i8.data(), q_elems);
    mha_qkv_w_s8_ = upload_s8(qkv_i8);

    std::vector<float> qkv_sc;
    qkv_sc.reserve(cpu_weights.mha.q_w_scales.size() * 3);
    qkv_sc.insert(qkv_sc.end(), cpu_weights.mha.q_w_scales.begin(),
                  cpu_weights.mha.q_w_scales.end());
    qkv_sc.insert(qkv_sc.end(), cpu_weights.mha.k_w_scales.begin(),
                  cpu_weights.mha.k_w_scales.end());
    qkv_sc.insert(qkv_sc.end(), cpu_weights.mha.v_w_scales.begin(),
                  cpu_weights.mha.v_w_scales.end());
    mha_qkv_comb_scales_ =
        upload_comb_scales(qkv_sc, cpu_weights.mha.qkv_act_scale);
    qkv_inv_act_scale_ = cpu_weights.mha.qkv_act_scale > 0.0f
                             ? 1.0f / cpu_weights.mha.qkv_act_scale
                             : 0.0f;
    qkv_act_zp_ = cpu_weights.mha.qkv_act_zp;
    qkv_dynamic_ = cpu_weights.mha.qkv_dynamic_act;
    mha_qkv_w_scales_ = upload_f(qkv_sc);

    mha_dense_w_s8_ = upload_s8(cpu_weights.mha.dense_w_i8);
    mha_dense_comb_scales_ = upload_comb_scales(cpu_weights.mha.dense_w_scales,
                                                cpu_weights.mha.dense_act_scale);
    dense_inv_act_scale_ = cpu_weights.mha.dense_act_scale > 0.0f
                               ? 1.0f / cpu_weights.mha.dense_act_scale
                               : 0.0f;
    dense_act_zp_ = cpu_weights.mha.dense_act_zp;
    dense_dynamic_ = cpu_weights.mha.dense_dynamic_act;
    mha_dense_w_scales_ = upload_f(cpu_weights.mha.dense_w_scales);

    ffn_dense1_w_s8_ = upload_s8(cpu_weights.ffn.dense1_w_i8);
    ffn_dense1_comb_scales_ = upload_comb_scales(
        cpu_weights.ffn.dense1_w_scales, cpu_weights.ffn.dense1_act_scale);
    ffn_dense1_inv_act_scale_ = cpu_weights.ffn.dense1_act_scale > 0.0f
                                    ? 1.0f / cpu_weights.ffn.dense1_act_scale
                                    : 0.0f;
    ffn_dense1_act_zp_ = cpu_weights.ffn.dense1_act_zp;
    ffn_dense1_dynamic_ = cpu_weights.ffn.dense1_dynamic_act;
    ffn_dense1_w_scales_ = upload_f(cpu_weights.ffn.dense1_w_scales);

    ffn_dense2_w_s8_ = upload_s8(cpu_weights.ffn.dense2_w_i8);
    ffn_dense2_comb_scales_ = upload_comb_scales(
        cpu_weights.ffn.dense2_w_scales, cpu_weights.ffn.dense2_act_scale);
    ffn_dense2_inv_act_scale_ = cpu_weights.ffn.dense2_act_scale > 0.0f
                                    ? 1.0f / cpu_weights.ffn.dense2_act_scale
                                    : 0.0f;
    ffn_dense2_act_zp_ = cpu_weights.ffn.dense2_act_zp;
    ffn_dense2_dynamic_ = cpu_weights.ffn.dense2_dynamic_act;
    ffn_dense2_w_scales_ = upload_f(cpu_weights.ffn.dense2_w_scales);
  }
  // Smolgen W8A8 INT8 (QCALv2 kinds 8/9/10). Trigger on per-layer has_*_int8.
  // Consume QCALv2-calibrated w_i8/w_scales/LN gammas/betas/FBC biases
  // directly.
  if (use_smolgen_stack_int8) {
    auto upload_s8 = [&](const std::vector<int8_t>& src) -> int8_t* {
      int8_t* ptr = sycl::malloc_device<int8_t>(src.size(), sycl_queue_);
      sycl_queue_.memcpy(ptr, src.data(), src.size()).wait();
      return ptr;
    };
    auto upload_f = [&](const std::vector<float>& src) -> float* {
      float* ptr = sycl::malloc_device<float>(src.size(), sycl_queue_);
      sycl_queue_.memcpy(ptr, src.data(), src.size() * sizeof(float)).wait();
      return ptr;
    };
    auto upload_comb = [&](const std::vector<float>& w_sc,
                            float act_sc) -> float* {
      std::vector<float> comb(w_sc.size());
      for (size_t i = 0; i < w_sc.size(); ++i) comb[i] = w_sc[i] * act_sc;
      float* ptr = sycl::malloc_device<float>(comb.size(), sycl_queue_);
      sycl_queue_.memcpy(ptr, comb.data(), comb.size() * sizeof(float)).wait();
      return ptr;
    };
    const auto& sg = cpu_weights.mha.smolgen;
    smol_compress_s8_ = upload_s8(sg.compress_i8);
    smol_compress_w_scales_ = upload_f(sg.compress_scales);
    smol_compress_comb_scales_ =
        upload_comb(sg.compress_scales, sg.compress_act_scale);
    smol_compress_inv_act_scale_ =
        sg.compress_act_scale > 0.0f ? 1.0f / sg.compress_act_scale : 0.0f;
    smol_compress_act_zp_ = sg.compress_act_zp;
    smol_compress_dynamic_ = sg.compress_dynamic_act;
    smol_dense1_s8_ = upload_s8(sg.dense1_w_i8);
    smol_dense1_w_scales_ = upload_f(sg.dense1_w_scales);
    smol_dense1_comb_scales_ =
        upload_comb(sg.dense1_w_scales, sg.dense1_act_scale);
    smol_dense1_inv_act_scale_ =
        sg.dense1_act_scale > 0.0f ? 1.0f / sg.dense1_act_scale : 0.0f;
    smol_dense1_act_zp_ = sg.dense1_act_zp;
    smol_dense1_dynamic_ = sg.dense1_dynamic_act;
    smol_dense2_s8_ = upload_s8(sg.dense2_w_i8);
    smol_dense2_w_scales_ = upload_f(sg.dense2_w_scales);
    smol_dense2_comb_scales_ =
        upload_comb(sg.dense2_w_scales, sg.dense2_act_scale);
    smol_dense2_inv_act_scale_ =
        sg.dense2_act_scale > 0.0f ? 1.0f / sg.dense2_act_scale : 0.0f;
    smol_dense2_act_zp_ = sg.dense2_act_zp;
    smol_dense2_dynamic_ = sg.dense2_dynamic_act;
    CERR << "Using SYCL W8A8 INT8 smolgen (compress/dense1/dense2"
         << (sg.compress_dynamic_act || sg.dense1_dynamic_act ||
                     sg.dense2_dynamic_act
                 ? ", dynamic_act"
                 : ", static")
         << ").";
  }
  // Shared global smolgen_w INT8 (QCALv2 kind 11). 100% GPU, no re-quant.
  if (shared_smolgen_int8 != nullptr) {
    use_smol_global_int8_ = shared_smolgen_int8->enabled;
    smol_global_s8_ = shared_smolgen_int8->w_s8;
    smol_global_w_scales_ = shared_smolgen_int8->w_scales;
    smol_global_comb_scales_ = shared_smolgen_int8->comb_scales;
    smol_global_inv_act_scale_ = shared_smolgen_int8->inv_act_scale;
    smol_global_act_zp_ = shared_smolgen_int8->act_zp;
    smol_global_dynamic_ = shared_smolgen_int8->dynamic;
    owns_smol_global_int8_ = false;
  } else if (use_int8 && base_weights != nullptr && base_weights->has_smolgen_w_int8) {
    use_smol_global_int8_ = true;
    owns_smol_global_int8_ = true;
    auto upload_s8g = [&](const std::vector<int8_t>& src) -> int8_t* {
      int8_t* ptr = sycl::malloc_device<int8_t>(src.size(), sycl_queue_);
      sycl_queue_.memcpy(ptr, src.data(), src.size()).wait();
      return ptr;
    };
    auto upload_fg = [&](const std::vector<float>& src) -> float* {
      float* ptr = sycl::malloc_device<float>(src.size(), sycl_queue_);
      sycl_queue_.memcpy(ptr, src.data(), src.size() * sizeof(float)).wait();
      return ptr;
    };
    smol_global_s8_ = upload_s8g(base_weights->smolgen_w_i8);
    smol_global_w_scales_ = upload_fg(base_weights->smolgen_w_scales);
    {
      std::vector<float> comb(base_weights->smolgen_w_scales.size());
      for (size_t i = 0; i < comb.size(); ++i)
        comb[i] = base_weights->smolgen_w_scales[i] *
                  base_weights->smolgen_w_act_scale;
      smol_global_comb_scales_ = upload_fg(comb);
    }
    smol_global_inv_act_scale_ =
        base_weights->smolgen_w_act_scale > 0.0f
            ? 1.0f / base_weights->smolgen_w_act_scale
            : 0.0f;
    smol_global_act_zp_ = base_weights->smolgen_w_act_zp;
    smol_global_dynamic_ = base_weights->smolgen_w_dynamic_act;
    CERR << "Using SYCL W8A8 INT8 smolgen global ("
         << (smol_global_dynamic_ ? "dynamic_act" : "static") << ").";
  }
  // Shared-smolgen callers (AttentionBody) hoist these buffers once across
  // all blocks; standalone (policy encoder) blocks keep per-block fallback.
  if (shared_smolgen_int8 == nullptr) {
  // Per-row scales scratch shared by all dynamic INT8 GEMMs in this block
  // (Smolgen + trunk QKV/Dense/FFN reuse it sequentially, 100% GPU).
  if (NeedsSmolRowScales() && smol_row_scales_ == nullptr) {
    smol_row_scales_ = sycl::malloc_device<float>(
        static_cast<size_t>(max_batch_size_) * 64, sycl_queue_);
  }
  // Dedicated Smolgen u8 staging (must not clobber LN-fusion int8_act_buf).
  if (has_smolgen_ && (use_smolgen_int8_ || use_smol_global_int8_)) {
    const size_t need = SmolInt8NeedBytes();
    if (need > smol_int8_cap_) {
      if (smol_int8_buf_ != nullptr) sycl::free(smol_int8_buf_, sycl_queue_);
      smol_int8_buf_ = sycl::malloc_device<uint8_t>(need, sycl_queue_);
      smol_int8_cap_ = need;
      }
    }
  }
#endif
}

template <typename DataType>
static void cublasXgemm(transpose_type transa,
                        transpose_type transb, int m, int n, int k,
                        float alpha, const DataType* A, int lda,
                        const DataType* B, int ldb, float beta, DataType* C,
                        int ldc, sycl::queue &sycl_queue) {



  const bool fp16 = std::is_same<sycl::half, DataType>::value;
  
  #ifdef USE_CUBLAS
  cublasHandle_t handle = cuBlasContextManager::getcuBlasHandle_t();
  if (fp16) {
    unsigned short alpha_h = FP32toFP16(alpha);
    unsigned short beta_h = FP32toFP16(beta);
    sycl_queue.submit([&](sycl::handler &cgh) {
        cgh.ext_codeplay_enqueue_native_command([=](sycl::interop_handle ih) {
        auto cudaStreamHandle = ih.get_native_queue<sycl::backend::ext_oneapi_cuda>();
        cublasSetStream(handle, cudaStreamHandle);    
        ReportCUBLASErrors(cublasHgemm(
          handle, transa, transb, m, n, k, (const half*)&alpha_h, ((const half *)A),
          lda, ((const half *)B), ldb, (const half*)&beta_h, ((half *)C), ldc));
      });
    });
  } else { 
    sycl_queue.submit([&](sycl::handler &cgh) {
        cgh.ext_codeplay_enqueue_native_command([=](sycl::interop_handle ih) {  
        auto cudaStreamHandle = ih.get_native_queue<sycl::backend::ext_oneapi_cuda>();
        cublasSetStream(handle, cudaStreamHandle);  
        ReportCUBLASErrors(cublasSgemm(handle, transa, transb, m, n, k, &alpha,
                                   (const float*)A, lda, (const float*)B, ldb,
                                   &beta, (float*)C, ldc));

        });
      });
  }
  #elif defined(USE_HIPBLAS)
  hipblasHandle_t handle = hipBlasContextManager::gethipBlasHandle_t();
  if (fp16) {
    unsigned short alpha_h = FP32toFP16(alpha);
    unsigned short beta_h = FP32toFP16(beta);
    sycl_queue.submit([&](sycl::handler &cgh) {
      cgh.ext_codeplay_enqueue_native_command([=](sycl::interop_handle ih) {
        auto hipStreamHandle = ih.get_native_queue<sycl::backend::ext_oneapi_hip>();
        hipblasSetStream(handle, hipStreamHandle);
        hipblasHgemm(handle, transa, transb, m, n, k, &alpha_h, (const hipblasHalf*)A,
          lda, (const hipblasHalf*)B, ldb, &beta_h, (hipblasHalf*)C, ldc);
        });
      });
  } else {
    sycl_queue.submit([&](sycl::handler &cgh) {
      cgh.ext_codeplay_enqueue_native_command([=](sycl::interop_handle ih) {  
        auto hipStreamHandle = ih.get_native_queue<sycl::backend::ext_oneapi_hip>();
        hipblasSetStream(handle, hipStreamHandle);  
        hipblasSgemm(handle, transa, transb, m, n, k, &alpha, (const float*)A, lda, (const float*)B, ldb, &beta, (float*)C, ldc);
        });
      });
  }
  #else
    oneapi::mkl::blas::column_major::gemm(sycl_queue, transa, transb, m, n, k, alpha, (const DataType *)A, lda,
        (const DataType *)B, ldb, beta, (DataType *)C, ldc);
  #endif

}

template <typename DataType>
static void cublasXGemmStridedBatched(transpose_type transa, transpose_type transb,
    int m, int n, int k, float alpha, const void* A, int lda,
    long long int strideA, const void* B, int ldb, long long int strideB,
    float beta, void* C, int ldc, long long int strideC, int batchCount, sycl::queue &sycl_queue) {

  const bool fp16 = std::is_same<sycl::half, DataType>::value;
  
  #ifdef USE_CUBLAS
  cublasHandle_t handle = cuBlasContextManager::getcuBlasHandle_t();
  if (fp16) {
    unsigned short alpha_h = FP32toFP16(alpha);
    unsigned short beta_h = FP32toFP16(beta);
    
    sycl_queue.submit([&](sycl::handler &cgh) {
        cgh.ext_codeplay_enqueue_native_command([=](sycl::interop_handle ih) {
        auto cudaStreamHandle = ih.get_native_queue<sycl::backend::ext_oneapi_cuda>();
        cublasSetStream(handle, cudaStreamHandle);    

        ReportCUBLASErrors(cublasGemmStridedBatchedEx(
          handle, transa, transb, m, n, k, &alpha_h, A, CUDA_R_16F, lda, strideA,
          B, CUDA_R_16F, ldb, strideB, &beta_h, C, CUDA_R_16F, ldc, strideC,
          batchCount, CUDA_R_16F, CUBLAS_GEMM_DEFAULT));
        

      });

    });
  
  } else { 
    
    sycl_queue.submit([&](sycl::handler &cgh) {
        
        cgh.ext_codeplay_enqueue_native_command([=](sycl::interop_handle ih) {
    
        auto cudaStreamHandle = ih.get_native_queue<sycl::backend::ext_oneapi_cuda>();
        cublasSetStream(handle, cudaStreamHandle);    
    
        ReportCUBLASErrors(cublasGemmStridedBatchedEx(
        handle, transa, transb, m, n, k, &alpha, A, CUDA_R_32F, lda, strideA, B,
        CUDA_R_32F, ldb, strideB, &beta, C, CUDA_R_32F, ldc, strideC,
        batchCount, CUDA_R_32F, CUBLAS_GEMM_DEFAULT));
  
  
      });
    });
  }
  #elif defined(USE_HIPBLAS)
  hipblasHandle_t handle = hipBlasContextManager::gethipBlasHandle_t();
  if (fp16) {
    unsigned short alpha_h = FP32toFP16(alpha);
    unsigned short beta_h = FP32toFP16(beta);

    sycl_queue.submit([&](sycl::handler &cgh) {

      cgh.ext_codeplay_enqueue_native_command([=](sycl::interop_handle ih) {
        auto hipStreamHandle = ih.get_native_queue<sycl::backend::ext_oneapi_hip>();

        hipblasSetStream(handle, hipStreamHandle);

        hipblasGemmStridedBatchedEx(
        handle, transa, transb, m, n, k, &alpha_h, A, HIPBLAS_R_16F, lda, strideA, B,
        HIPBLAS_R_16F, ldb, strideB, &beta_h, C, HIPBLAS_R_16F, ldc, strideC,
        batchCount, HIPBLAS_COMPUTE_16F, HIPBLAS_GEMM_DEFAULT);


      });
    });
  } else {
    sycl_queue.submit([&](sycl::handler &cgh) {

      cgh.ext_codeplay_enqueue_native_command([=](sycl::interop_handle ih) {
        auto hipStreamHandle = ih.get_native_queue<sycl::backend::ext_oneapi_hip>();
    
        hipblasSetStream(handle, hipStreamHandle);    
    
        hipblasGemmStridedBatchedEx(
        handle, transa, transb, m, n, k, &alpha, A, HIPBLAS_R_32F, lda, strideA, B,
        HIPBLAS_R_32F, ldb, strideB, &beta, C, HIPBLAS_R_32F, ldc, strideC,
        batchCount, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
  
  
      });
    });
  }
  #else
  oneapi::mkl::blas::column_major::gemm_batch(sycl_queue, transa, transb, m, n, k,  alpha, (const DataType *)A, lda, strideA, (const DataType *)B, ldb, strideB, beta, (DataType *)C, ldc, strideC, batchCount);
  #endif
}

template <typename DataType>
static void cublasXGemmBatched(transpose_type transa,
                               transpose_type transb, int m, int n,
                               int k, float alpha, DataType** A, int lda,
                               DataType** B, int ldb, float beta, DataType** C,
                               int ldc, int batchCount, sycl::queue &sycl_queue) {

  const bool fp16 = std::is_same<sycl::half, DataType>::value;

  #ifdef USE_CUBLAS
  cublasHandle_t handle = cuBlasContextManager::getcuBlasHandle_t();
  
  if (fp16) {
    unsigned short alpha_h = FP32toFP16(alpha);
    unsigned short beta_h = FP32toFP16(beta);


    sycl_queue.submit([&](sycl::handler &cgh) {
        cgh.ext_codeplay_enqueue_native_command([=](sycl::interop_handle ih) {
        auto cudaStreamHandle = ih.get_native_queue<sycl::backend::ext_oneapi_cuda>();
        cublasSetStream(handle, cudaStreamHandle);    

        ReportCUBLASErrors(cublasHgemmBatched(
        handle, transa, transb, m, n, k, (const half*)&alpha_h, (half**)A, lda,
        (half**)B, ldb, (const half*)&beta_h, (half**)C, ldc, batchCount));
        
      });

    });

  } else {
    
    sycl_queue.submit([&](sycl::handler &cgh) {
        cgh.ext_codeplay_enqueue_native_command([=](sycl::interop_handle ih) {
        auto cudaStreamHandle = ih.get_native_queue<sycl::backend::ext_oneapi_cuda>();
        cublasSetStream(handle, cudaStreamHandle);    

        ReportCUBLASErrors(cublasSgemmBatched(
        handle, transa, transb, m, n, k, &alpha, (float**)A, lda, (float**)B,
        ldb, &beta, (float**)C, ldc, batchCount));
        
      });

    });
  }

  #elif defined(USE_HIPBLAS)

   hipblasHandle_t handle = hipBlasContextManager::gethipBlasHandle_t();
  
  if (fp16) {
    unsigned short alpha_h = FP32toFP16(alpha);
    unsigned short beta_h = FP32toFP16(beta);


    sycl_queue.submit([&](sycl::handler &cgh) {
        cgh.ext_codeplay_enqueue_native_command([=](sycl::interop_handle ih) {
        auto hipStreamHandle = ih.get_native_queue<sycl::backend::ext_oneapi_hip>();

        hipblasSetStream(handle, hipStreamHandle);       

        hipblasHgemmBatched(
        handle, transa, transb, m, n, k, (const hipblasHalf*)&alpha_h, (hipblasHalf**)A, lda,
        (hipblasHalf**)B, ldb, (const hipblasHalf*)&beta_h, (hipblasHalf**)C, ldc, batchCount);
        
      });

    });

  } else {
    
    sycl_queue.submit([&](sycl::handler &cgh) {
        cgh.ext_codeplay_enqueue_native_command([=](sycl::interop_handle ih) {
        auto hipStreamHandle = ih.get_native_queue<sycl::backend::ext_oneapi_hip>();

        hipblasSetStream(handle, hipStreamHandle);        

        hipblasSgemmBatched(
        handle, transa, transb, m, n, k, &alpha, (float**)A, lda, (float**)B,
        ldb, &beta, (float**)C, ldc, batchCount);
        

      });

    });
  }

  #else
  if (fp16) {
    unsigned short alpha_h = FP32toFP16(alpha);
    unsigned short beta_h = FP32toFP16(beta);

    oneapi::mkl::blas::column_major::gemm_batch(
        sycl_queue, &transa, &transb, &m, &n, &k,  (const sycl::half*)&alpha_h,
        (const sycl::half **)A, &lda, (const sycl::half **)B, &ldb,
        (const sycl::half*)&beta_h, (sycl::half **)C, &ldc, 1, &batchCount);
  } else {
    oneapi::mkl::blas::column_major::gemm_batch(
        sycl_queue, &transa, &transb, &m, &n, &k,  &alpha, (const float **)A,
        &lda, (const float **)B, &ldb, &beta, (float **)C, &ldc, 1,
        &batchCount);
  }

  #endif
}

// Front-A T1 profiling (Phase 3): LC0_SYCL_T1_PROFILE=1 prints per-stage GPU
// ms (env-gated chrono + queue.wait() between stages, same pattern as
// LC0_SYCL_WINO_PROFILE). Zero overhead when the env var is unset; no
// mutexes (thread-local use is confined to explicit profile runs).
namespace {
inline bool T1ProfileOn() {
  static const bool on = (std::getenv("LC0_SYCL_T1_PROFILE") != nullptr);
  return on;
}
// Debug escape hatch for the Phase-3 Front A fusions (mirrors DirectML's
// LC0_DML_NO_LNQUANT=1): with LC0_SYCL_NO_T1FUSION=1 the original unfused
// dispatch pairs run instead. Used for accuracy/ABBA A/B comparisons.
inline bool T1FusionOff() {
  static const bool off = (std::getenv("LC0_SYCL_NO_T1FUSION") != nullptr);
  return off;
}
inline std::chrono::steady_clock::time_point T1Now() {
  return std::chrono::steady_clock::now();
}
inline double T1Ms(const std::chrono::steady_clock::time_point& a,
                   const std::chrono::steady_clock::time_point& b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}
}  // namespace

// input/output tensor is in_out_tensor, others are used as scratch.
template <typename DataType>
void EncoderBlock<DataType>::Eval(int N, DataType* in_out_tensor,
                                  DataType* scratch, DataType* buffer1,
                                  DataType* buffer2, sycl::queue &sycl_queue,
                                  DataType*** offset_pointers,
                                  uint8_t* int8_act_buf,
                                  int32_t* int32_gemm_buf,
                                  const int32_t* int32_zero_co,
                                  bool qkv_already_quantized,
                                  uint8_t* ln2_quantized_out,
                                  float next_qkv_inv_scale, int next_qkv_zp,
                                  bool use_int8_ln_fusion,
                                  bool use_int8_flash_attn, uint8_t* shared_smol_int8_buf,
    float* shared_smol_row_scales) {
  // CERR << "EncoderBlock<DataType>::Eval. ";
  uint8_t* smol_int8_buf = shared_smol_int8_buf != nullptr
                               ? shared_smol_int8_buf
                               : this->smol_int8_buf_;
  float* smol_row_scales = shared_smol_row_scales != nullptr
                               ? shared_smol_row_scales
                               : this->smol_row_scales_;

  const int d_model = mha_q_size_;
  const int depth = d_model / encoder_heads_;
  // Front-A T1 profiling (Phase 3): per-stage GPU ms when
  // LC0_SYCL_T1_PROFILE=1. Zero overhead when unset.
  const bool do_t1_profile = T1ProfileOn();
  if (do_t1_profile) sycl_queue.wait();
  auto t1_tp = T1Now();
  double t1_smolgen = 0.0, t1_qkv = 0.0, t1_qk = 0.0, t1_softmax = 0.0;
  double t1_av = 0.0, t1_dense = 0.0, t1_ln1 = 0.0, t1_ffn = 0.0;
#if !defined(USE_CUBLAS) && !defined(USE_HIPBLAS)
  const bool run_int8 = use_int8_ && int8_act_buf != nullptr &&
                        int32_gemm_buf != nullptr && int32_zero_co != nullptr;
  // Static-only LN fusion: dynamic per-row scales cannot ride the fused path.
  const bool use_fusion =
      use_int8_ln_fusion && !qkv_dynamic_ && !dense_dynamic_ &&
      !ffn_dense1_dynamic_ && !ffn_dense2_dynamic_ &&
      next_qkv_inv_scale != 0.0f;
#else
  constexpr bool run_int8 = false;
#endif

  // Calculate smolgen weights. Do this first so we can make use of
  // scratch, buffer1 and buffer2.
  if (has_smolgen_) {
#if !defined(USE_CUBLAS) && !defined(USE_HIPBLAS)
    const bool run_smol_int8 =
        use_smolgen_int8_ && smol_int8_buf != nullptr &&
                               int32_gemm_buf != nullptr &&
                               int32_zero_co != nullptr;
    const bool run_smol_global_int8 =
        use_smol_global_int8_ && smol_int8_buf != nullptr &&
        int32_gemm_buf != nullptr && int32_zero_co != nullptr;
#else
    constexpr bool run_smol_int8 = false;
    constexpr bool run_smol_global_int8 = false;
#endif
    {
      // Compress.
      // input shape: N, 64, d_model
      // output shape: N, 64, hidden_channels
      const int num_inputs = d_model;
      const int num_outputs = smol_compress_size_;
      const int batch = N * 64;
#if !defined(USE_CUBLAS) && !defined(USE_HIPBLAS)
      if (run_smol_int8) {
        if (smol_compress_dynamic_) {
          quantizeSymmetricS8PerRow(smol_int8_buf, smol_row_scales,
                                    in_out_tensor, batch, num_inputs,
                                    sycl_queue);
          oneapi::mkl::blas::column_major::gemm_bias(
              sycl_queue, transpose_type_transpose,
              transpose_type_notranspose, oneapi::mkl::offset::fix,
              num_outputs, batch, num_inputs, 1.0f, smol_compress_s8_,
              num_inputs, int8_t(0), smol_int8_buf, num_inputs, int8_t(128),
              0.0f, int32_gemm_buf, num_outputs, int32_zero_co);
          dequantRowScaled(scratch, int32_gemm_buf, smol_row_scales,
                           smol_compress_w_scales_, (DataType*)nullptr, batch,
                           num_outputs, sycl_queue);
        } else {
          quantizeToU8<DataType>(
              smol_int8_buf, in_out_tensor,
                                 batch * num_inputs,
                                 smol_compress_inv_act_scale_,
                                 smol_compress_act_zp_, sycl_queue);
          oneapi::mkl::blas::column_major::gemm_bias(
              sycl_queue, transpose_type_transpose,
              transpose_type_notranspose, oneapi::mkl::offset::fix,
              num_outputs, batch, num_inputs, 1.0f, smol_compress_s8_,
              num_inputs, int8_t(0), smol_int8_buf, num_inputs,
              static_cast<int8_t>(smol_compress_act_zp_), 0.0f,
              int32_gemm_buf, num_outputs, int32_zero_co);
          dequantS32ToDataType<DataType>(scratch, int32_gemm_buf,
                                         smol_compress_comb_scales_, batch,
                                         num_outputs, sycl_queue);
        }
      } else
#endif
      {
      cublasXgemm<DataType>(transpose_type_transpose,
          transpose_type_notranspose, num_outputs, batch, num_inputs,
          1.0f, (const DataType*)smol_compress, num_inputs, in_out_tensor,
          num_inputs, 0.0f, scratch, num_outputs, sycl_queue);
      }
    }

    // Phase-3 Front A: set when the fused dense1 LN already emitted dense2's
    // dynamic u8 + row scales (same tensor), so dense2 skips its quantize.
    bool smol_dense2_quant_ready = false;
    {
      // Hidden 1 dense.
      // input shape: N, 64 * hidden_channels
      // output shape: N, hidden_sz
      const int num_inputs = 64 * smol_compress_size_;
      const int num_outputs = smol_dense_1_size_;
      const int batch = N;
#if !defined(USE_CUBLAS) && !defined(USE_HIPBLAS)
      if (run_smol_int8) {
        if (smol_dense1_dynamic_) {
          quantizeSymmetricS8PerRow(smol_int8_buf, smol_row_scales, scratch,
                                    batch, num_inputs, sycl_queue);
          oneapi::mkl::blas::column_major::gemm_bias(
              sycl_queue, transpose_type_transpose,
              transpose_type_notranspose, oneapi::mkl::offset::fix,
              num_outputs, batch, num_inputs, 1.0f, smol_dense1_s8_,
              num_inputs, int8_t(0), smol_int8_buf, num_inputs, int8_t(128),
              0.0f, int32_gemm_buf, num_outputs, int32_zero_co);
          dequantRowScaled(buffer1, int32_gemm_buf, smol_row_scales,
                           smol_dense1_w_scales_, (DataType*)nullptr, batch,
                           num_outputs, sycl_queue);
        } else {
          quantizeToU8<DataType>(smol_int8_buf, scratch, batch * num_inputs,
                                 smol_dense1_inv_act_scale_,
                                 smol_dense1_act_zp_, sycl_queue);
          oneapi::mkl::blas::column_major::gemm_bias(
              sycl_queue, transpose_type_transpose,
              transpose_type_notranspose, oneapi::mkl::offset::fix,
              num_outputs, batch, num_inputs, 1.0f, smol_dense1_s8_,
              num_inputs, int8_t(0), smol_int8_buf, num_inputs,
              static_cast<int8_t>(smol_dense1_act_zp_), 0.0f, int32_gemm_buf,
              num_outputs, int32_zero_co);
          dequantS32ToDataType<DataType>(buffer1, int32_gemm_buf,
                                         smol_dense1_comb_scales_, batch,
                                         num_outputs, sycl_queue);
        }
      } else
#endif
      {
      cublasXgemm<DataType>(transpose_type_transpose,
                            transpose_type_notranspose, num_outputs,
                            batch, num_inputs, 1.0f,
                            (const DataType*)smol_dense1_w, num_inputs, scratch,
                            num_inputs, 0.0f, buffer1, num_outputs, sycl_queue);

      LayerNorm<DataType>(batch, num_outputs, scratch, buffer1, smol_dense1_b,
                          (DataType*)nullptr, smol_ln1_gammas, smol_ln1_betas,
                          1e-3, 1.0, smolgen_activation_, sycl_queue);
      }
#if !defined(USE_CUBLAS) && !defined(USE_HIPBLAS)
      if (run_smol_int8) {
        // Dequant is bias-free; LayerNorm applies FBC bias + LN smoothing.
        if (use_int8_ln_fusion && smol_dense2_dynamic_ && !T1FusionOff()) {
          // Phase-3 Front A: fuse this LN with dense2's dynamic row quantize
          // (same tensor), saving one dispatch + one fp16 round-trip.
          LayerNormQuantizeDynRow<DataType>(
              batch, num_outputs, scratch, buffer1, smol_dense1_b,
              (DataType*)nullptr, smol_ln1_gammas, smol_ln1_betas, 1e-3, 1.0,
              smolgen_activation_, smol_int8_buf, smol_row_scales, 1,
              sycl_queue);
          smol_dense2_quant_ready = true;
        } else {
          LayerNorm<DataType>(batch, num_outputs, scratch, buffer1,
                              smol_dense1_b, (DataType*)nullptr,
                              smol_ln1_gammas, smol_ln1_betas, 1e-3, 1.0,
                              smolgen_activation_, sycl_queue);
        }
      }
#endif
    }

    {
      // Hidden 2 dense (gen_from)
      // input shape: N, hidden_sz
      // output shape: N, heads * gen_sz
      const int num_inputs = smol_dense_1_size_;
      const int num_outputs = smol_dense_2_size_;
      const int batch = N;
#if !defined(USE_CUBLAS) && !defined(USE_HIPBLAS)
      if (run_smol_int8) {
        if (smol_dense2_dynamic_) {
          if (!smol_dense2_quant_ready) {
            quantizeSymmetricS8PerRow(smol_int8_buf, smol_row_scales, scratch,
                                      batch, num_inputs, sycl_queue);
          }
          oneapi::mkl::blas::column_major::gemm_bias(
              sycl_queue, transpose_type_transpose,
              transpose_type_notranspose, oneapi::mkl::offset::fix,
              num_outputs, batch, num_inputs, 1.0f, smol_dense2_s8_,
              num_inputs, int8_t(0), smol_int8_buf, num_inputs, int8_t(128),
              0.0f, int32_gemm_buf, num_outputs, int32_zero_co);
          dequantRowScaled(buffer1, int32_gemm_buf, smol_row_scales,
                           smol_dense2_w_scales_, (DataType*)nullptr, batch,
                           num_outputs, sycl_queue);
        } else {
          quantizeToU8<DataType>(smol_int8_buf, scratch, batch * num_inputs,
                                 smol_dense2_inv_act_scale_,
                                 smol_dense2_act_zp_, sycl_queue);
          oneapi::mkl::blas::column_major::gemm_bias(
              sycl_queue, transpose_type_transpose,
              transpose_type_notranspose, oneapi::mkl::offset::fix,
              num_outputs, batch, num_inputs, 1.0f, smol_dense2_s8_,
              num_inputs, int8_t(0), smol_int8_buf, num_inputs,
              static_cast<int8_t>(smol_dense2_act_zp_), 0.0f, int32_gemm_buf,
              num_outputs, int32_zero_co);
          dequantS32ToDataType<DataType>(buffer1, int32_gemm_buf,
                                         smol_dense2_comb_scales_, batch,
                                         num_outputs, sycl_queue);
        }
      } else
#endif
      {
      cublasXgemm<DataType>(transpose_type_transpose,
                            transpose_type_notranspose, num_outputs,
                            batch, num_inputs, 1.0f,
                            (const DataType*)smol_dense2_w, num_inputs, scratch,
                            num_inputs, 0.0f, buffer1, num_outputs, sycl_queue);

      LayerNorm<DataType>(batch, num_outputs, scratch, buffer1, smol_dense2_b,
                          (DataType*)nullptr, smol_ln2_gammas, smol_ln2_betas,
                          1e-3, 1.0, smolgen_activation_, sycl_queue);
      }
#if !defined(USE_CUBLAS) && !defined(USE_HIPBLAS)
      if (run_smol_int8) {
        // Dequant is bias-free; LayerNorm applies FBC bias + LN smoothing.
        // NOTE (measured, Phase-3 Front A): a fused LN + sub-row dynamic
        // quantize was tried here and reverted. The duplicated LN math drifts
        // by 1 ulp on rare elements under icx fast-math (context-dependent
        // contraction), which crosses quantize boundaries (9/300 FENs,
        // max |dV| 0.0216). The whole-row F1 fusion above is unaffected
        // (bit-exact, 300/300).
        LayerNorm<DataType>(batch, num_outputs, scratch, buffer1,
                            smol_dense2_b, (DataType*)nullptr,
                            smol_ln2_gammas, smol_ln2_betas, 1e-3, 1.0,
                            smolgen_activation_, sycl_queue);
      }
#endif
    }

    {
      // Final smolgen weights generation.
      /*
        gen_from = tf.reshape(gen_from, [-1, heads, gen_sz])
        out = self.smol_weight_gen_dense(gen_from)
      */
      const int num_inputs =
          smol_dense_2_size_ / encoder_heads_; /* num_inputs == gen_sz == 256 */
      const int num_outputs = smol_global_size_; /* hwhw: 64 * 64 */
      const int batch = N * encoder_heads_;

#if !defined(USE_CUBLAS) && !defined(USE_HIPBLAS)
      if (run_smol_global_int8) {
        if (smol_global_dynamic_) {
          quantizeSymmetricS8PerRow(smol_int8_buf, smol_row_scales, scratch,
                                    batch, num_inputs, sycl_queue);
          oneapi::mkl::blas::column_major::gemm_bias(
              sycl_queue, transpose_type_transpose,
              transpose_type_notranspose, oneapi::mkl::offset::fix,
              num_outputs, batch, num_inputs, 1.0f, smol_global_s8_,
              num_inputs, int8_t(0), smol_int8_buf, num_inputs, int8_t(128),
              0.0f, int32_gemm_buf, num_outputs, int32_zero_co);
          dequantRowScaled(buffer2, int32_gemm_buf, smol_row_scales,
                           smol_global_w_scales_, (DataType*)nullptr, batch,
                           num_outputs, sycl_queue);
        } else {
          quantizeToU8<DataType>(smol_int8_buf, scratch, batch * num_inputs,
                                 smol_global_inv_act_scale_,
                                 smol_global_act_zp_, sycl_queue);
          oneapi::mkl::blas::column_major::gemm_bias(
              sycl_queue, transpose_type_transpose,
              transpose_type_notranspose, oneapi::mkl::offset::fix,
              num_outputs, batch, num_inputs, 1.0f, smol_global_s8_,
              num_inputs, int8_t(0), smol_int8_buf, num_inputs,
              static_cast<int8_t>(smol_global_act_zp_), 0.0f, int32_gemm_buf,
              num_outputs, int32_zero_co);
          dequantS32ToDataType<DataType>(buffer2, int32_gemm_buf,
                                         smol_global_comb_scales_, batch,
                                         num_outputs, sycl_queue);
        }
      } else
#endif
      {
      cublasXgemm<DataType>(transpose_type_transpose,
                            transpose_type_notranspose, num_outputs,
                            batch, num_inputs, 1.0f,
                            (const DataType*)smol_global, num_inputs, scratch,
                            num_inputs, 0.0f, buffer2, num_outputs, sycl_queue);
      }
    }
  }

  if (do_t1_profile) {
    sycl_queue.wait();
    t1_smolgen = T1Ms(t1_tp, T1Now());
    t1_tp = T1Now();
  }

  DataType* mha_q;
  DataType* mha_k;
  DataType* mha_v;

  {
    const int num_inputs = embedding_op_size_;
    const int num_outputs = d_model;
    const int batch = N * 64;
    const int max_batch = max_batch_size_ * 64;

    mha_q = scratch;
    mha_k = mha_q + num_outputs * max_batch;
    mha_v = mha_k + num_outputs * max_batch;

#if !defined(USE_CUBLAS) && !defined(USE_HIPBLAS)
    if (run_int8) {
      if (qkv_dynamic_) {
        // QCALv2 dynamic_act: per-row symmetric quantize, row-scaled unpack.
        quantizeSymmetricS8PerRow(int8_act_buf, smol_row_scales,
                                  in_out_tensor, batch, num_inputs,
                                  sycl_queue);
        oneapi::mkl::blas::column_major::gemm_bias(
            sycl_queue, transpose_type_transpose, transpose_type_notranspose,
            oneapi::mkl::offset::fix, 3 * num_outputs, batch, num_inputs, 1.0f,
            mha_qkv_w_s8_, num_inputs, int8_t(0),
            int8_act_buf, num_inputs, int8_t(128),
            0.0f, int32_gemm_buf, 3 * num_outputs, int32_zero_co);
        dequantRowScaledUnpackQKV<DataType>(
            mha_q, mha_k, mha_v, int32_gemm_buf, smol_row_scales,
            mha_qkv_w_scales_, mha_qkv_b, batch, num_outputs, sycl_queue);
      } else {
        if (!qkv_already_quantized) {
          quantizeToU8<DataType>(int8_act_buf, in_out_tensor,
                                 batch * num_inputs, qkv_inv_act_scale_,
                                 qkv_act_zp_, sycl_queue);
        }
        oneapi::mkl::blas::column_major::gemm_bias(
            sycl_queue, transpose_type_transpose, transpose_type_notranspose,
            oneapi::mkl::offset::fix, 3 * num_outputs, batch, num_inputs, 1.0f,
            mha_qkv_w_s8_, num_inputs, int8_t(0),
            int8_act_buf, num_inputs, qkv_act_zp_,
            0.0f, int32_gemm_buf, 3 * num_outputs, int32_zero_co);
        dequantBiasUnpackQKV<DataType>(mha_q, mha_k, mha_v, int32_gemm_buf,
                                       mha_qkv_comb_scales_, mha_qkv_b,
                                       batch, num_outputs, sycl_queue);
      }
    } else
#endif
    {
      cublasXGemmStridedBatched<DataType>(transpose_type_transpose, transpose_type_notranspose,
          num_outputs, batch, num_inputs, 1.0f, mha_qkv_w, num_inputs,
          num_inputs * num_outputs, in_out_tensor, num_inputs, 0, 0.0f, mha_q,
          num_outputs, num_outputs * max_batch, 3, sycl_queue);
      addBiasBatched<DataType>(mha_q, mha_q, mha_qkv_b, 3, batch, num_outputs,
                               max_batch, ACTIVATION_NONE, sycl_queue);
    }
  }

  if (do_t1_profile) {
    sycl_queue.wait();
    t1_qkv = T1Ms(t1_tp, T1Now());
    t1_tp = T1Now();
  }

  // Apply split_heads() to q, k and v
  // which basically transposes (batch_size, 64, num_heads, depth)
  // to (batch_size, num_heads, 64, depth)
  // Do we really need to transpose here?
  // (Maybe not, we can play with strides of the gemm and do independent gemms
  // for each encoder head)

  // Apply scaled dot product attention:
  /*
      matmul_qk = tf.matmul(q, k, transpose_b=True)
      dk = tf.cast(tf.shape(k)[-1], self.model_dtype)
      scaled_attention_logits = matmul_qk / tf.math.sqrt(dk)
      attention_weights = tf.nn.softmax(scaled_attention_logits, axis=-1)
      output = tf.matmul(attention_weights, v)
  */

  // shape(k)[-1] = depth
  float factor = 1.0f / sqrt((float)depth);
#if defined(__INTEL_LLVM_COMPILER) && !defined(USE_CUBLAS) && \
    !defined(USE_HIPBLAS)
  const bool use_int8_flash = use_int8_flash_attn && depth == 32;
#else
  constexpr bool use_int8_flash = false;
  (void)use_int8_flash_attn;
#endif
  bool dense_already_quantized = false;
  DataType* mha_dense_in = buffer2;
  DataType* mha_dense_out = buffer1;
#if defined(__INTEL_LLVM_COMPILER) && !defined(USE_CUBLAS) && \
    !defined(USE_HIPBLAS)
  if (use_int8_flash) {
    if (run_int8 && !dense_dynamic_) {
      Int8FlashAttnD32<DataType>(N, encoder_heads_, mha_q, mha_k, mha_v,
                                 has_smolgen_ ? buffer2 : nullptr, nullptr,
                                 int8_act_buf, dense_inv_act_scale_,
                                 static_cast<float>(dense_act_zp_), factor,
                                 sycl_queue);
      dense_already_quantized = true;
    } else
    {
      Int8FlashAttnD32<DataType>(N, encoder_heads_, mha_q, mha_k, mha_v,
                                 has_smolgen_ ? buffer2 : nullptr, buffer1,
                                 nullptr, 0.0f, 0.0f, factor, sycl_queue);
      mha_dense_in = buffer1;
      // Route the dense output to the other scratch half so the subsequent
      // FP GEMM never aliases its input (buffer2 is free after attention).
      mha_dense_out = buffer2;
    }
    if (do_t1_profile) {
      sycl_queue.wait();
      t1_qk = T1Ms(t1_tp, T1Now());
      t1_tp = T1Now();
    }
  } else
#endif
  {
  // matmul_qk = tf.matmul(q, k, transpose_b=True)
  {
    if (*offset_pointers == nullptr) {
      
      *offset_pointers = sycl::malloc_device<DataType*>(
                               encoder_heads_ * max_batch_size_ * 5,
                               sycl_queue_);
      genOffsetPointers(*offset_pointers, encoder_heads_, max_batch_size_,
                        depth, d_model, mha_k, mha_q, buffer1,
                        mha_v, buffer2, sycl_queue_);
    }

    cublasXGemmBatched<DataType>(transpose_type_transpose, transpose_type_notranspose,
        64 /*M*/, 64 /*N*/, depth /*K*/,  // A/B, and M/N are swapped for
                                          // row-major to col-major transform
        factor,            // to handle "/ tf.math.sqrt(dk)"
        *offset_pointers,  // mha_k + offset /*A*/,
        d_model /*LDA*/,   // (d_model = depth * encoder_heads_) to skip over
                           // other "depth" slices / heads
        // 64 * d_model,     /*strideA*/
        *offset_pointers +
            encoder_heads_ * max_batch_size_,  // mha_q + offset /*B*/,
        d_model /*LDB*/,  // to skip over other other "depth" slices / heads
        // 64 * d_model,     /*strideB*/
        0.0f,
        *offset_pointers + encoder_heads_ * max_batch_size_ *
                               2,  // buffer1 + outOffset /*C*/,  // output
                                   // (matmul_qk) goes to buffer1
        64 /*LDC*/,
        // 64 * 64 /*strideC*/,
        N * encoder_heads_, sycl_queue_);
  }

  if (do_t1_profile) {
    sycl_queue.wait();
    t1_qk = T1Ms(t1_tp, T1Now());
    t1_tp = T1Now();
  }

  // attention_weights = tf.nn.softmax(scaled_attention_logits, axis = -1)
  // attention_weights -> buffer1
  if (has_smolgen_) {
    // Add smolgen weights to the scaled matmul_qk attention logits before
    // softmax.
    Softmax(encoder_heads_ * N * 64, 64, buffer1, buffer1, buffer2, sycl_queue_);
  } else {
    Softmax(encoder_heads_ * N * 64, 64, buffer1, buffer1,
            (const DataType*)nullptr, sycl_queue_);
  }

  if (do_t1_profile) {
    sycl_queue.wait();
    t1_softmax = T1Ms(t1_tp, T1Now());
    t1_tp = T1Now();
  }

  {
    cublasXGemmBatched<DataType>(transpose_type_notranspose,
        transpose_type_notranspose, depth /*M*/, 64 /*N*/, 64 /*K*/, 1.0f,
        *offset_pointers + encoder_heads_ * max_batch_size_ *
                               3,  // mha_v + offset /*A*/,  // "v" matrix
        d_model /*LDA*/,           // to skip over other "depth" slices / heads
        // 64 * d_model,          /*strideA*/
        *offset_pointers + encoder_heads_ * max_batch_size_ *
                               2,  // buffer1 + weightsOffset /*B*/,
        64 /*LDB*/,                // 64 * 64, /*strideB*/
        0.0f,
        *offset_pointers +
            encoder_heads_ * max_batch_size_ *
                4,  // buffer2 + offset /*C*/,  // output goes to buffer2
        d_model /*LDC*/,
        // 64 * d_model /*strideC*/,
        N * encoder_heads_, sycl_queue_);
  }

  if (do_t1_profile) {
    sycl_queue.wait();
    t1_av = T1Ms(t1_tp, T1Now());
    t1_tp = T1Now();
  }
  }

  // #final dense layer (mha_dense), buffer2 -> buffer1
  {
    const int num_inputs = d_model;
    const int num_outputs = embedding_op_size_;
    const int batch = N * 64;
#if !defined(USE_CUBLAS) && !defined(USE_HIPBLAS)
    if (run_int8) {
      if (dense_dynamic_) {
        quantizeSymmetricS8PerRow(int8_act_buf, smol_row_scales, mha_dense_in,
                                  batch, num_inputs, sycl_queue);
        oneapi::mkl::blas::column_major::gemm_bias(
            sycl_queue, transpose_type_transpose, transpose_type_notranspose,
            oneapi::mkl::offset::fix, num_outputs, batch, num_inputs, 1.0f,
            mha_dense_w_s8_, num_inputs, int8_t(0), int8_act_buf, num_inputs,
            int8_t(128), 0.0f, int32_gemm_buf, num_outputs, int32_zero_co);
        dequantRowScaled(mha_dense_out, int32_gemm_buf, smol_row_scales,
                         mha_dense_w_scales_, (DataType*)nullptr, batch,
                         num_outputs, sycl_queue);
      } else {
        if (!dense_already_quantized) {
        quantizeToU8<DataType>(int8_act_buf, mha_dense_in, batch * num_inputs,
                               dense_inv_act_scale_, dense_act_zp_, sycl_queue);
      }
      oneapi::mkl::blas::column_major::gemm_bias(
          sycl_queue, transpose_type_transpose, transpose_type_notranspose,
          oneapi::mkl::offset::fix, num_outputs, batch, num_inputs, 1.0f,
          mha_dense_w_s8_, num_inputs, int8_t(0),
          int8_act_buf, num_inputs, dense_act_zp_,
          0.0f, int32_gemm_buf, num_outputs, int32_zero_co);
      dequantS32ToDataType<DataType>(mha_dense_out, int32_gemm_buf,
                                     mha_dense_comb_scales_, batch,
                                     num_outputs, sycl_queue);
      }
    } else
#endif
    {
      cublasXgemm(transpose_type_transpose,
                  transpose_type_notranspose, num_outputs, batch,
                  num_inputs, 1.0f, (const DataType*)mha_dense_w, num_inputs, mha_dense_in, num_inputs, 0.0f, mha_dense_out, num_outputs, sycl_queue_);
    }
  }

  if (do_t1_profile) {
    sycl_queue.wait();
    t1_dense = T1Ms(t1_tp, T1Now());
    t1_tp = T1Now();
  }

  // LN1: skip connection and layer normalization (also bias add of prev gemm)
  // buffer1/in_out_tensor -> scratch
  if (run_int8 && use_fusion) {
    // Fuse LN1 with the quantization of the FFN dense1 input.
    LayerNorm<DataType>(N * 64, embedding_op_size_, scratch, mha_dense_out,
                        mha_dense_b, in_out_tensor, ln1_gammas, ln1_betas,
                        default_eps_, alpha_, ACTIVATION_NONE, sycl_queue_,
                        int8_act_buf, ffn_dense1_inv_act_scale_,
                        static_cast<float>(ffn_dense1_act_zp_));
  } else {
    LayerNorm<DataType>(N * 64, embedding_op_size_, scratch, mha_dense_out,
                        mha_dense_b, in_out_tensor, ln1_gammas, ln1_betas,
                        default_eps_, alpha_, ACTIVATION_NONE, sycl_queue_);
  }

  if (do_t1_profile) {
    sycl_queue.wait();
    t1_ln1 = T1Ms(t1_tp, T1Now());
    t1_tp = T1Now();
  }

#if !defined(USE_CUBLAS) && !defined(USE_HIPBLAS)
  if (run_int8) {
      const int batch = N * 64;
    // FFN dense 1: dynamic per-row or static u8 input. Dynamic writes FP
    // (with bias+activation) to in_out_tensor; static leaves s32 in
    // int32_gemm_buf.
    if (ffn_dense1_dynamic_) {
      quantizeSymmetricS8PerRow(int8_act_buf, smol_row_scales, scratch,
                                batch, embedding_op_size_, sycl_queue);
      oneapi::mkl::blas::column_major::gemm_bias(
          sycl_queue, transpose_type_transpose, transpose_type_notranspose,
          oneapi::mkl::offset::fix, ffn_dense1_size_, batch, embedding_op_size_,
          1.0f, ffn_dense1_w_s8_, embedding_op_size_, int8_t(0),
          int8_act_buf, embedding_op_size_, int8_t(128),
          0.0f, int32_gemm_buf, ffn_dense1_size_, int32_zero_co);
      dequantRowScaled(in_out_tensor, int32_gemm_buf, smol_row_scales,
                       ffn_dense1_w_scales_, (DataType*)nullptr, batch,
                       ffn_dense1_size_, sycl_queue);
      addBiasBatched(in_out_tensor, in_out_tensor, ffn_dense1_b, 1, batch,
                     ffn_dense1_size_, ffn_activation_, sycl_queue);
    } else {
      if (!use_fusion) {
        quantizeToU8<DataType>(int8_act_buf, scratch,
                               batch * embedding_op_size_,
                               ffn_dense1_inv_act_scale_, ffn_dense1_act_zp_,
                               sycl_queue);
      }
      oneapi::mkl::blas::column_major::gemm_bias(
          sycl_queue, transpose_type_transpose, transpose_type_notranspose,
          oneapi::mkl::offset::fix, ffn_dense1_size_, batch, embedding_op_size_,
          1.0f, ffn_dense1_w_s8_, embedding_op_size_, int8_t(0),
          int8_act_buf, embedding_op_size_, ffn_dense1_act_zp_,
          0.0f, int32_gemm_buf, ffn_dense1_size_, int32_zero_co);
    }

    // FFN dense 2: dynamic per-row or static u8. The static/static pairing
    // fuses dense1 dequant+bias+activation+quantize into one epilogue.
    if (ffn_dense1_dynamic_) {
      if (ffn_dense2_dynamic_) {
        quantizeSymmetricS8PerRow(int8_act_buf, smol_row_scales, in_out_tensor,
                                  batch, ffn_dense1_size_, sycl_queue);
        oneapi::mkl::blas::column_major::gemm_bias(
            sycl_queue, transpose_type_transpose, transpose_type_notranspose,
            oneapi::mkl::offset::fix, embedding_op_size_, batch,
            ffn_dense1_size_, 1.0f, ffn_dense2_w_s8_, ffn_dense1_size_,
            int8_t(0), int8_act_buf, ffn_dense1_size_, int8_t(128), 0.0f,
            int32_gemm_buf, embedding_op_size_, int32_zero_co);
        dequantRowScaled(buffer1, int32_gemm_buf, smol_row_scales,
                         ffn_dense2_w_scales_, (DataType*)nullptr, batch,
                         embedding_op_size_, sycl_queue);
      } else {
        quantizeToU8<DataType>(
            int8_act_buf, in_out_tensor, batch * ffn_dense1_size_,
            ffn_dense2_inv_act_scale_, ffn_dense2_act_zp_, sycl_queue);
        oneapi::mkl::blas::column_major::gemm_bias(
            sycl_queue, transpose_type_transpose, transpose_type_notranspose,
            oneapi::mkl::offset::fix, embedding_op_size_, batch,
            ffn_dense1_size_, 1.0f, ffn_dense2_w_s8_, ffn_dense1_size_,
            int8_t(0), int8_act_buf, ffn_dense1_size_, ffn_dense2_act_zp_, 0.0f,
            int32_gemm_buf, embedding_op_size_, int32_zero_co);
        dequantS32ToDataType<DataType>(buffer1, int32_gemm_buf,
                                       ffn_dense2_comb_scales_, batch,
                                       embedding_op_size_, sycl_queue);
      }
    } else if (ffn_dense2_dynamic_) {
      dequantS32ToDataType<DataType>(in_out_tensor, int32_gemm_buf,
                                     ffn_dense1_comb_scales_, batch,
                                     ffn_dense1_size_, sycl_queue);
      addBiasBatched(in_out_tensor, in_out_tensor, ffn_dense1_b, 1, batch,
                     ffn_dense1_size_, ffn_activation_, sycl_queue);
      quantizeSymmetricS8PerRow(int8_act_buf, smol_row_scales, in_out_tensor,
                                batch, ffn_dense1_size_, sycl_queue);
      oneapi::mkl::blas::column_major::gemm_bias(
          sycl_queue, transpose_type_transpose, transpose_type_notranspose,
          oneapi::mkl::offset::fix, embedding_op_size_, batch, ffn_dense1_size_,
          1.0f, ffn_dense2_w_s8_, ffn_dense1_size_, int8_t(0), int8_act_buf,
          ffn_dense1_size_, int8_t(128), 0.0f, int32_gemm_buf,
          embedding_op_size_, int32_zero_co);
      dequantRowScaled(buffer1, int32_gemm_buf, smol_row_scales,
                       ffn_dense2_w_scales_, (DataType*)nullptr, batch,
                       embedding_op_size_, sycl_queue);
    } else {
      // Super-fused static W8A8 FFN: dense1 s32 -> [dequant+bias1+act+u8] ->
      // dense2 s32 -> buffer1.
      dequantBiasActQuantizeU8<DataType>(
          int8_act_buf, int32_gemm_buf, ffn_dense1_comb_scales_, ffn_dense1_b,
          batch, ffn_dense1_size_, ffn_activation_,
          ffn_dense2_inv_act_scale_, ffn_dense2_act_zp_, sycl_queue);
      oneapi::mkl::blas::column_major::gemm_bias(
          sycl_queue, transpose_type_transpose, transpose_type_notranspose,
          oneapi::mkl::offset::fix, embedding_op_size_, batch, ffn_dense1_size_,
          1.0f, ffn_dense2_w_s8_, ffn_dense1_size_, int8_t(0),
          int8_act_buf, ffn_dense1_size_, ffn_dense2_act_zp_,
          0.0f, int32_gemm_buf, embedding_op_size_, int32_zero_co);
      dequantS32ToDataType<DataType>(buffer1, int32_gemm_buf,
                                     ffn_dense2_comb_scales_, batch,
                                     embedding_op_size_, sycl_queue);
    }
  } else
#endif
  {
    // #FFN dense 1, scratch -> in_out_tensor
    {
      const int num_inputs = embedding_op_size_;
      const int num_outputs = ffn_dense1_size_;  // encoder_dff
      const int batch = N * 64;
      cublasXgemm(transpose_type_transpose,
                  transpose_type_notranspose, num_outputs, batch,
                  num_inputs, 1.0f, (const DataType*)ffn_dense1_w, num_inputs,
                  scratch, num_inputs, 0.0f, in_out_tensor, num_outputs, sycl_queue_);
      addBiasBatched(in_out_tensor, in_out_tensor, ffn_dense1_b, 1, batch,
                     num_outputs, ffn_activation_, sycl_queue_);
    }

    // #FFN dense 2, in_out_tensor -> buffer1
    {
      const int num_inputs = ffn_dense1_size_;  // encoder_dff
      const int num_outputs = embedding_op_size_;
      const int batch = N * 64;
      cublasXgemm(transpose_type_transpose,
                  transpose_type_notranspose, num_outputs, batch,
                  num_inputs, 1.0f, (const DataType*)ffn_dense2_w, num_inputs,
                  in_out_tensor, num_inputs, 0.0f, buffer1, num_outputs, sycl_queue_);
    }
  }

  if (do_t1_profile) {
    sycl_queue.wait();
    t1_ffn = T1Ms(t1_tp, T1Now());
    t1_tp = T1Now();
  }

  // LN2: skip connection and layer normilization (also bias add of prev gemm)
  // buffer1/scratch -> in_out_tensor. When a next block exists, also emit its
  // QKV input in u8 in the same pass.
  if (run_int8 && use_fusion && ln2_quantized_out != nullptr) {
    LayerNorm<DataType>(N * 64, embedding_op_size_, in_out_tensor, buffer1,
                        ffn_dense2_b, scratch, ln2_gammas, ln2_betas,
                        default_eps_, alpha_, ACTIVATION_NONE, sycl_queue_,
                        ln2_quantized_out, next_qkv_inv_scale,
                        static_cast<float>(next_qkv_zp));
  } else {
    LayerNorm<DataType>(N * 64, embedding_op_size_, in_out_tensor, buffer1,
                        ffn_dense2_b, scratch, ln2_gammas, ln2_betas,
                        default_eps_, alpha_, ACTIVATION_NONE, sycl_queue_);
  }
  if (do_t1_profile) {
    sycl_queue.wait();
    const double t1_ln2 = T1Ms(t1_tp, T1Now());
    CERR << "T1prof block N=" << N << " smolgen=" << t1_smolgen << "ms qkv="
         << t1_qkv << "ms qk=" << t1_qk << "ms softmax=" << t1_softmax
         << "ms av=" << t1_av << "ms dense=" << t1_dense << "ms ln1="
         << t1_ln1 << "ms ffn=" << t1_ffn << "ms ln2=" << t1_ln2 << "ms.";
  }
}

template <typename DataType>
void AttentionPolicyHead<DataType>::Eval(int N, DataType* output, const DataType* input,
            const DataType* input2, void* scratch, size_t scratch_size,
            sycl::queue &sycl_queue, DataType*** offset_pointers) {
  // CERR << "AttentionPolicyHead<DataType>::Eval. ";

  DataType* input2_tensor = (DataType*)input2;
  DataType* buffer1 = output + scratch_size / (2 * sizeof(DataType));
  DataType* buffer2 = input2_tensor + scratch_size / (2 * sizeof(DataType));

  int inputC = this->input_->GetC();
  const bool do_t1_profile = T1ProfileOn();
  if (do_t1_profile) sycl_queue.wait();
  auto t1_tp = T1Now();
  double t1_pemb = 0.0, t1_penc = 0.0, t1_pwqk = 0.0;
  if (!attention_body_)
    convertNCHWtoNHWC((DataType*)scratch, input, N, inputC, N, inputC, 8, 8, sycl_queue);

  // 1. Policy embedding (fully connected layer)
  // Input data in NHWC layout N*(64)*C, output is N*(64)*embedding_op_size_
  DataType* pol_embedding = input2_tensor;
  {
    const int num_outputs = embedding_op_size_;
    const int num_inputs = inputC;
    const int batch = N * 64;
#if !defined(USE_CUBLAS) && !defined(USE_HIPBLAS)
    if (use_attn_pol_int8_) {
      const DataType* in_ptr = attention_body_ ? input : (DataType*)scratch;
      if (ip_pol_dynamic_) {
        quantizeSymmetricS8PerRow(attn_int8_buf_, attn_pol_row_scales_,
                                  in_ptr, batch, num_inputs, sycl_queue);
        oneapi::mkl::blas::column_major::gemm_bias(
            sycl_queue, transpose_type_transpose, transpose_type_notranspose,
            oneapi::mkl::offset::fix, num_outputs, batch, num_inputs, 1.0f,
            ip_pol_s8_, num_inputs, int8_t(0), attn_int8_buf_, num_inputs,
            int8_t(128), 0.0f, attn_s32_buf_, num_outputs, attn_zero_);
        dequantRowScaled(pol_embedding, attn_s32_buf_, attn_pol_row_scales_,
                         ip_pol_w_scales_, (DataType*)nullptr, batch,
                         num_outputs, sycl_queue);
      } else {
        quantizeToU8<DataType>(attn_int8_buf_, in_ptr, batch * num_inputs,
                               ip_pol_inv_act_scale_, ip_pol_act_zp_,
                               sycl_queue);
        oneapi::mkl::blas::column_major::gemm_bias(
            sycl_queue, transpose_type_transpose, transpose_type_notranspose,
            oneapi::mkl::offset::fix, num_outputs, batch, num_inputs, 1.0f,
            ip_pol_s8_, num_inputs, int8_t(0), attn_int8_buf_, num_inputs,
            static_cast<int8_t>(ip_pol_act_zp_), 0.0f, attn_s32_buf_,
            num_outputs, attn_zero_);
        dequantS32ToDataType<DataType>(pol_embedding, attn_s32_buf_,
                                       ip_pol_comb_scales_, batch, num_outputs,
                                       sycl_queue);
      }
      addBiasBatched(pol_embedding, pol_embedding, ip_pol_b_, 1, batch,
                     num_outputs, act_, sycl_queue);
    } else
#endif
    {
    cublasXgemm<DataType>(
        transpose_type_transpose, transpose_type_notranspose,
        num_outputs, batch, num_inputs, 1.0f, (const DataType*)ip_pol_w_,
        num_inputs, attention_body_ ? input : (DataType*)scratch, num_inputs,
        0.0f, pol_embedding, num_outputs, sycl_queue);

    addBiasBatched(pol_embedding, pol_embedding, ip_pol_b_, 1, batch,
                   num_outputs, act_, sycl_queue);
    }
  }

  if (do_t1_profile) {
    sycl_queue.wait();
    t1_pemb = T1Ms(t1_tp, T1Now());
    t1_tp = T1Now();
  }

  // 2. Encoder layers
  for (const auto pEnc : encoder_weights_) {
    pEnc->Eval(N, input2_tensor, (DataType*)scratch, buffer1, buffer2, sycl_queue, offset_pointers);
  }  // End of encoder blocks

  if (do_t1_profile) {
    sycl_queue.wait();
    t1_penc = T1Ms(t1_tp, T1Now());
    t1_tp = T1Now();
  }

  DataType* wq;
  DataType* wk;
  {
    const int num_inputs = embedding_op_size_;
    const int num_outputs = policy_d_model_;
    const int batch = N * 64;
    wq = (DataType*)scratch;
    wk = wq + num_outputs * batch;

#if !defined(USE_CUBLAS) && !defined(USE_HIPBLAS)
    if (use_attn_pol_int8_) {
      // Two GEMMs (ip2 -> wq, ip3 -> wk) sharing one quantization.
      // Split layout matches the FP strided-batched path ([wq block, wk
      // block]).
      const int8_t* ip2_s8 = wqk_s8_;
      const int8_t* ip3_s8 = wqk_s8_ + static_cast<size_t>(num_inputs) * num_outputs;
      if (wqk_dynamic_) {
        quantizeSymmetricS8PerRow(attn_int8_buf_, attn_pol_row_scales_,
                                  input2_tensor, batch, num_inputs,
                                  sycl_queue);
        oneapi::mkl::blas::column_major::gemm_bias(
            sycl_queue, transpose_type_transpose, transpose_type_notranspose,
            oneapi::mkl::offset::fix, num_outputs, batch, num_inputs, 1.0f,
            ip2_s8, num_inputs, int8_t(0), attn_int8_buf_, num_inputs,
            int8_t(128), 0.0f, attn_s32_buf_, num_outputs, attn_zero_);
        dequantRowScaled(wq, attn_s32_buf_, attn_pol_row_scales_,
                         wqk_w_scales_, (DataType*)nullptr, batch,
                         num_outputs, sycl_queue);
        oneapi::mkl::blas::column_major::gemm_bias(
            sycl_queue, transpose_type_transpose, transpose_type_notranspose,
            oneapi::mkl::offset::fix, num_outputs, batch, num_inputs, 1.0f,
            ip3_s8, num_inputs, int8_t(0), attn_int8_buf_, num_inputs,
            int8_t(128), 0.0f, attn_s32_buf_, num_outputs, attn_zero_);
        dequantRowScaled(wk, attn_s32_buf_, attn_pol_row_scales_,
                         wqk_w_scales_ + num_outputs, (DataType*)nullptr,
                         batch, num_outputs, sycl_queue);
      } else {
        quantizeToU8<DataType>(attn_int8_buf_, input2_tensor,
                               batch * num_inputs, wqk_inv_act_scale_,
                               wqk_act_zp_, sycl_queue);
        oneapi::mkl::blas::column_major::gemm_bias(
            sycl_queue, transpose_type_transpose, transpose_type_notranspose,
            oneapi::mkl::offset::fix, num_outputs, batch, num_inputs, 1.0f,
            ip2_s8, num_inputs, int8_t(0), attn_int8_buf_, num_inputs,
            static_cast<int8_t>(wqk_act_zp_), 0.0f, attn_s32_buf_,
            num_outputs, attn_zero_);
        dequantS32ToDataType<DataType>(wq, attn_s32_buf_, wqk_comb_scales_,
                                       batch, num_outputs, sycl_queue);
        oneapi::mkl::blas::column_major::gemm_bias(
            sycl_queue, transpose_type_transpose, transpose_type_notranspose,
            oneapi::mkl::offset::fix, num_outputs, batch, num_inputs, 1.0f,
            ip3_s8, num_inputs, int8_t(0), attn_int8_buf_, num_inputs,
            static_cast<int8_t>(wqk_act_zp_), 0.0f, attn_s32_buf_,
            num_outputs, attn_zero_);
        dequantS32ToDataType<DataType>(
            wk, attn_s32_buf_, wqk_comb_scales_ + num_outputs, batch,
            num_outputs, sycl_queue);
      }
      addBiasBatched<DataType>(wq, wq, wqk_b_, 2, batch, num_outputs,
                               ACTIVATION_NONE, sycl_queue);
    } else
#endif
    {
    cublasXGemmStridedBatched<DataType>(
        transpose_type_transpose, transpose_type_notranspose,
        num_outputs, batch, num_inputs, 1.0f, wqk_w_, num_inputs,
        num_inputs * num_outputs, input2_tensor, num_inputs, 0, 0.0f, wq,
        num_outputs, num_outputs * batch, 2, sycl_queue);

    addBiasBatched<DataType>(wq, wq, wqk_b_, 2, batch, num_outputs,
                             ACTIVATION_NONE, sycl_queue);
    }
  }

  if (do_t1_profile) {
    sycl_queue.wait();
    t1_pwqk = T1Ms(t1_tp, T1Now());
    t1_tp = T1Now();
  }

  // dk = tf.math.sqrt(tf.cast(tf.shape(keys)[-1], self.model_dtype))
  // policy matmul_qk = tf.matmul(queries, keys, transpose_b=True)
  // policy_attn_logits = matmul_qk / dk
  {
    // shape(keys)[-1] = policy_d_model_
    float factor = 1.0f / sqrt((float)policy_d_model_);

    // A/B, and M/N are swapped for row-major to col-major transform
    // leave 8*24 after each batch to interleave promotion_logits (computed
    // later below)
    cublasXGemmStridedBatched<DataType>(
        transpose_type_transpose, transpose_type_notranspose,
        64 /*M*/, 64 /*N*/, policy_d_model_ /*K*/,
        factor,  // to handle "/ tf.math.sqrt(dk)"
        wk /*A*/, policy_d_model_ /*LDA*/, 64 * policy_d_model_, /*strideA*/
        wq /*B*/, policy_d_model_ /*LDB*/, 64 * policy_d_model_, /*strideB*/
        0.0f, output /*C*/,  // output (policy_attn_logits)
        64 /*LDC*/, 64 * 64 + 8 * 24 /*strideC*/, N, sycl_queue);
  }

  // Compute promotion_logits in a single kernel (and put the result just after
  // policy_attn_logits interleaved to get concat for free)
  DataType* promotion_logits = output + 64 * 64;

#if !defined(USE_CUBLAS) && !defined(USE_HIPBLAS)
  if (use_ip4_pol_int8_) {
    // Wave-3 P3d promo: INT8 GEMM over the gathered K-slice rows, then fold +
    // add + interleave. 100% GPU, same oneMKL USM INT8 pattern as ip_pol/wqk.
    const int num_inputs = policy_d_model_;
    const int num_outputs = 4;
    const int batch = N * 8;
    QuantizePromoK8Slice<DataType>(promo_u8_, promo_row_scales_, wk, N,
                                   num_inputs, ip4_inv_act_scale_, ip4_act_zp_,
                                   ip4_dynamic_, sycl_queue);
    oneapi::mkl::blas::column_major::gemm_bias(
        sycl_queue, transpose_type_transpose, transpose_type_notranspose,
        oneapi::mkl::offset::fix, num_outputs, batch, num_inputs, 1.0f, ip4_s8_,
        num_inputs, int8_t(0), promo_u8_, num_inputs,
        ip4_dynamic_ ? int8_t(128) : static_cast<int8_t>(ip4_act_zp_), 0.0f,
        promo_s32_, num_outputs, promo_zero_);
    if (ip4_dynamic_) {
      dequantRowScaled(promo_out_, promo_s32_, promo_row_scales_,
                       ip4_w_scales_, (DataType*)nullptr, batch, num_outputs,
                       sycl_queue);
    } else {
      dequantS32ToDataType<DataType>(promo_out_, promo_s32_, ip4_comb_scales_,
                                     batch, num_outputs, sycl_queue);
    }
    PromoOffsetsEpilogue<DataType>(promotion_logits, promo_out_, output, N,
                                   sycl_queue);
  } else
#endif
  {
  ComputePromotionLogits<DataType>(N, policy_d_model_, promotion_logits, wk,
                                   ip4_pol_w_, output, sycl_queue);
  }
  if (do_t1_profile) {
    sycl_queue.wait();
    const double t1_pattn = T1Ms(t1_tp, T1Now());
    CERR << "T1prof polhead N=" << N << " pemb=" << t1_pemb << "ms penc="
         << t1_penc << "ms wqk=" << t1_pwqk << "ms attn=" << t1_pattn
         << "ms.";
  }
}

template <typename DataType>
AttentionPolicyHead<DataType>::~AttentionPolicyHead() {
      sycl::free(ip_pol_w_, sycl_queue_);
      sycl::free(ip_pol_b_, sycl_queue_);
      sycl::free(ip2_pol_w_, sycl_queue_);
      sycl::free(ip2_pol_b_, sycl_queue_);
      sycl::free(ip3_pol_w_, sycl_queue_);
      sycl::free(ip3_pol_b_, sycl_queue_);
      sycl::free(ip4_pol_w_, sycl_queue_);
      sycl::free(wqk_w_, sycl_queue_);
  if (use_attn_pol_int8_) {
      sycl::free(ip_pol_s8_, sycl_queue_);
      sycl::free(ip_pol_w_scales_, sycl_queue_);
      sycl::free(ip_pol_comb_scales_, sycl_queue_);
      sycl::free(wqk_s8_, sycl_queue_);
      sycl::free(wqk_w_scales_, sycl_queue_);
      sycl::free(wqk_comb_scales_, sycl_queue_);
      sycl::free(attn_pol_row_scales_, sycl_queue_);
      sycl::free(attn_int8_buf_, sycl_queue_);
      sycl::free(attn_s32_buf_, sycl_queue_);
      sycl::free(attn_zero_, sycl_queue_);
  }
  if (use_ip4_pol_int8_) {
      sycl::free(ip4_s8_, sycl_queue_);
      sycl::free(ip4_w_scales_, sycl_queue_);
      sycl::free(ip4_comb_scales_, sycl_queue_);
      sycl::free(promo_u8_, sycl_queue_);
      sycl::free(promo_s32_, sycl_queue_);
      sycl::free(promo_zero_, sycl_queue_);
      sycl::free(promo_row_scales_, sycl_queue_);
      sycl::free(promo_out_, sycl_queue_);
  }
      sycl::free(wqk_b_, sycl_queue_);
  for (const auto pEnc : encoder_weights_) delete pEnc;
}

template <typename DataType>
EncoderBlock<DataType>::~EncoderBlock() {
      sycl::free(mha_q_w, sycl_queue_);
      sycl::free(mha_q_b, sycl_queue_);
      sycl::free(mha_k_w, sycl_queue_);
      sycl::free(mha_k_b, sycl_queue_);
      sycl::free(mha_v_w, sycl_queue_);
      sycl::free(mha_v_b, sycl_queue_);
      sycl::free(mha_qkv_w, sycl_queue_);
      sycl::free(mha_qkv_b, sycl_queue_);
      sycl::free(mha_dense_w, sycl_queue_);
      sycl::free(mha_dense_b, sycl_queue_);
      sycl::free(ln1_gammas, sycl_queue_);
      sycl::free(ln1_betas, sycl_queue_);
      sycl::free(ffn_dense1_w, sycl_queue_);
      sycl::free(ffn_dense1_b, sycl_queue_);
      sycl::free(ffn_dense2_w, sycl_queue_);
      sycl::free(ffn_dense2_b, sycl_queue_);
      sycl::free(ln2_gammas, sycl_queue_);
      sycl::free(ln2_betas, sycl_queue_);
  if (has_smolgen_) {
      sycl::free(smol_compress, sycl_queue_);
      sycl::free(smol_dense1_w, sycl_queue_);
      sycl::free(smol_dense1_b, sycl_queue_);
      sycl::free(smol_dense2_w, sycl_queue_);
      sycl::free(smol_dense2_b, sycl_queue_);
      sycl::free(smol_ln1_gammas, sycl_queue_);
      sycl::free(smol_ln1_betas, sycl_queue_);
      sycl::free(smol_ln2_gammas, sycl_queue_);
      sycl::free(smol_ln2_betas, sycl_queue_);
  }
  if (use_int8_) {
      sycl::free(mha_qkv_w_s8_, sycl_queue_);
      sycl::free(mha_qkv_comb_scales_, sycl_queue_);
      sycl::free(mha_qkv_w_scales_, sycl_queue_);
      sycl::free(mha_dense_w_s8_, sycl_queue_);
      sycl::free(mha_dense_comb_scales_, sycl_queue_);
      sycl::free(mha_dense_w_scales_, sycl_queue_);
      sycl::free(ffn_dense1_w_s8_, sycl_queue_);
      sycl::free(ffn_dense1_comb_scales_, sycl_queue_);
      sycl::free(ffn_dense1_w_scales_, sycl_queue_);
      sycl::free(ffn_dense2_w_s8_, sycl_queue_);
      sycl::free(ffn_dense2_comb_scales_, sycl_queue_);
      sycl::free(ffn_dense2_w_scales_, sycl_queue_);
  }
  if (use_smolgen_int8_) {
      sycl::free(smol_compress_s8_, sycl_queue_);
      sycl::free(smol_compress_w_scales_, sycl_queue_);
      sycl::free(smol_compress_comb_scales_, sycl_queue_);
      sycl::free(smol_dense1_s8_, sycl_queue_);
      sycl::free(smol_dense1_w_scales_, sycl_queue_);
      sycl::free(smol_dense1_comb_scales_, sycl_queue_);
      sycl::free(smol_dense2_s8_, sycl_queue_);
      sycl::free(smol_dense2_w_scales_, sycl_queue_);
      sycl::free(smol_dense2_comb_scales_, sycl_queue_);
  }
  if (smol_row_scales_ != nullptr) {
      sycl::free(smol_row_scales_, sycl_queue_);
  }
  if (smol_int8_buf_ != nullptr) {
      sycl::free(smol_int8_buf_, sycl_queue_);
  }
  if (owns_smol_global_int8_) {
      sycl::free(smol_global_s8_, sycl_queue_);
      sycl::free(smol_global_w_scales_, sycl_queue_);
      sycl::free(smol_global_comb_scales_, sycl_queue_);
  }
}

template <typename DataType>
EmbeddingLayer<DataType>::EmbeddingLayer(BaseLayer<DataType>* ip,
                                         const std::vector<float>& biases,
                                         void* scratch, ActivationFunction act,
                                         sycl::queue &sycl_queue)
    : BaseLayer<DataType>(biases.size(), 8, 8, ip, sycl_queue), act_(act) {
  weights_ = nullptr;
  allocAndUpload<DataType>(&biases_, biases, scratch, sycl_queue_);
}

template <typename DataType>
void EmbeddingLayer<DataType>::LoadWeights(const std::vector<float>& weights,
                                           void* scratch) {
  if (use_int8_ || weights.empty()) {
    weights_ = nullptr;
    return;
  }
  allocAndUpload<DataType>(&weights_, weights, scratch, sycl_queue_);
}

template <typename DataType>
EmbeddingLayer<DataType>::~EmbeddingLayer() {
    sycl::free(weights_, sycl_queue_);
    sycl::free(biases_, sycl_queue_);
    sycl::free(w_s8_, sycl_queue_);
    sycl::free(w_scales_, sycl_queue_);
    sycl::free(comb_scales_, sycl_queue_);
    sycl::free(int8_buf_, sycl_queue_);
    sycl::free(s32_buf_, sycl_queue_);
    sycl::free(zero_co_, sycl_queue_);
    sycl::free(row_scales_, sycl_queue_);
}

template <typename DataType>
void EmbeddingLayer<DataType>::EnableInt8(const std::vector<int8_t>& w_i8,
                                          const std::vector<float>& w_scales,
                                          float act_scale, uint8_t act_zp,
                                          bool dynamic_act, int max_batch) {
  const int num_inputs = this->input_->GetC();
  const int num_outputs = this->GetC();
#if !defined(USE_CUBLAS) && !defined(USE_HIPBLAS)
  use_int8_ = UploadInt8Dense(w_i8, w_scales, act_scale, act_zp, num_inputs,
                              num_outputs, 64, max_batch, sycl_queue_, &w_s8_,
                              &w_scales_, &comb_scales_, &inv_act_scale_,
                              &act_zp_, &int8_buf_, &s32_buf_, &zero_co_,
                              &row_scales_);
  dynamic_act_ = dynamic_act;
  if (use_int8_ && weights_ != nullptr) {
    sycl::free(weights_, sycl_queue_);
    weights_ = nullptr;
  }
  if (use_int8_) {
    CERR << "Using SYCL W8A8 INT8 EmbeddingLayer (" << num_inputs << "x"
         << num_outputs << (dynamic_act ? ", dynamic_act" : ", static")
         << ").";
  }
#else
  (void)w_i8;
  (void)w_scales;
  (void)act_scale;
  (void)act_zp;
  (void)max_batch;
  (void)num_inputs;
  (void)num_outputs;
  (void)dynamic_act;
#endif
}

template <typename DataType>
void EmbeddingLayer<DataType>::Eval(
    int N, DataType* output, const DataType* input, const DataType* /*input2*/,
    void* /*scratch*/, size_t /*scratch_size*/, sycl::queue &sycl_queue, DataType***) {
  // CERR << "EmbeddingLayer<DataType>::Eval. ";

  const int num_outputs = this->GetC();
  const int num_inputs = this->input_->GetC();
  const int batch = N * 64;
#if !defined(USE_CUBLAS) && !defined(USE_HIPBLAS)
  if (use_int8_) {
    Int8DenseGemm(output, input, batch, num_inputs, num_outputs, w_s8_,
                  w_scales_, comb_scales_, inv_act_scale_, act_zp_,
                  dynamic_act_, int8_buf_, s32_buf_, zero_co_, row_scales_,
                  sycl_queue);
  } else
#endif
  {
  cublasXgemm<DataType>(transpose_type_transpose, transpose_type_notranspose, num_outputs, batch,
                        num_inputs, 1.0f, weights_, num_inputs, input,
                        num_inputs, 0.0f, output, num_outputs, sycl_queue);
  }
  addBiasBatched(output, output, biases_, 1, batch, num_outputs, act_, sycl_queue);
}

template <typename DataType>
AttentionBody<DataType>::AttentionBody(const MultiHeadWeights& weights,
                                       void* scratch, Activations activations,
                                       int num_res_blocks, int input_c,
                                       int max_batch_size,
                                       bool is_pe_dense_embedding,
                                       sycl::queue &sycl_queue,
                                       bool use_int8,
                                       bool use_int8_ln_fusion,
                                       bool use_int8_flash_attn)
    : BaseLayer<DataType>(weights.ip_emb_b.size(), 8, 8, nullptr, sycl_queue),
      embedding_op_size_(weights.ip_emb_b.size()),
      encoder_head_count_(weights.encoder_head_count),
      activations_(activations),
      num_resi_blocks_(num_res_blocks),
      input_c_(input_c),
      has_gating_(weights.ip_mult_gate.size() > 0 &&
                  weights.ip_add_gate.size() > 0),
      has_smolgen_(weights.has_smolgen),
      is_pe_dense_embedding_(is_pe_dense_embedding),
      use_int8_ln_fusion_(use_int8_ln_fusion),
      use_int8_flash_attn_(use_int8_flash_attn) {
  ip_emb_w_ = nullptr;
  allocAndUpload<DataType>(&ip_emb_b_, weights.ip_emb_b, scratch, sycl_queue_);

  if (is_pe_dense_embedding_) {
    allocAndUpload<DataType>(&ip_emb_pre_w_, weights.ip_emb_preproc_w, scratch,
                             sycl_queue_);
    allocAndUpload<DataType>(&ip_emb_pre_b_, weights.ip_emb_preproc_b, scratch,
                             sycl_queue_);

    allocAndUpload<DataType>(&ip_emb_ln_g_, weights.ip_emb_ln_gammas, scratch,
                             sycl_queue_);
    allocAndUpload<DataType>(&ip_emb_ln_b_, weights.ip_emb_ln_betas, scratch,
                             sycl_queue_);

    allocAndUpload<DataType>(&ip_emb_ffn_d1_w_, weights.ip_emb_ffn.dense1_w,
                             scratch, sycl_queue_);
    allocAndUpload<DataType>(&ip_emb_ffn_d1_b_, weights.ip_emb_ffn.dense1_b,
                             scratch, sycl_queue_);

    allocAndUpload<DataType>(&ip_emb_ffn_d2_w_, weights.ip_emb_ffn.dense2_w,
                             scratch, sycl_queue_);
    allocAndUpload<DataType>(&ip_emb_ffn_d2_b_, weights.ip_emb_ffn.dense2_b,
                             scratch, sycl_queue_);

    allocAndUpload<DataType>(&ip_emb_ffn_ln_g_, weights.ip_emb_ffn_ln_gammas,
                             scratch, sycl_queue_);
    allocAndUpload<DataType>(&ip_emb_ffn_ln_b_, weights.ip_emb_ffn_ln_betas,
                             scratch, sycl_queue_);

    // 12 is the number of input channels used for the input encoding.
    embedding_dense_size_ = weights.ip_emb_preproc_b.size() / 64;
    embedding_ffn_size_ = weights.ip_emb_ffn.dense2_b.size();
    embedding_ffn_dff_ = weights.ip_emb_ffn.dense1_b.size();
  } else {
    constexpr int kNumElements = 64 * kNumPosEncodingChannels;
    pos_encoding_ = (DataType *)sycl::malloc_device(
        kNumElements * sizeof(DataType), sycl_queue_);
    sycl_queue_.memcpy(scratch, kPosEncoding, kNumElements * sizeof(float));
    copyTypeConverted(pos_encoding_, (float*)scratch, kNumElements, sycl_queue_);
  }

#if !defined(USE_CUBLAS) && !defined(USE_HIPBLAS)
  // Wave-3 P3c ip_emb W8A8 INT8 (kind 16, static, SQ109 plane 109).
  if (weights.has_ip_emb_int8) {
    const int emb_in_ch =
        input_c_ + (is_pe_dense_embedding_ ? embedding_dense_size_
                                           : kNumPosEncodingChannels);
    use_ip_emb_int8_ = UploadInt8Dense(
        weights.ip_emb_w_i8, weights.ip_emb_w_scales,
        weights.ip_emb_act_scale, weights.ip_emb_act_zp, emb_in_ch,
        embedding_op_size_, 64, max_batch_size, sycl_queue_, &ip_emb_s8_,
        &ip_emb_w_scales_, &ip_emb_comb_scales_, &ip_emb_inv_act_scale_,
        &ip_emb_act_zp_, &ip_emb_u8_, &ip_emb_s32_, &ip_emb_zero_,
        &ip_emb_row_scales_);
    ip_emb_dynamic_act_ = weights.ip_emb_dynamic_act;
    ip_emb_sq109_ = weights.ip_emb_sq109;
    ip_emb_in_ch_ = emb_in_ch;
    if (use_ip_emb_int8_) {
      CERR << "Using SYCL W8A8 INT8 ip_emb (" << emb_in_ch << "x"
           << embedding_op_size_ << (ip_emb_dynamic_act_ ? ", dynamic_act"
                                                         : ", static")
           << (ip_emb_sq109_ ? ", SQ109" : "") << ").";
    }
  }
#endif

  // FP16 embedding weights are only needed when INT8 ip_emb is not active or
  // its input-channel gate cannot match the runtime layout.
  int expected_emb_in_channels = input_c_;
  if (num_resi_blocks_ == 0) {
    expected_emb_in_channels += is_pe_dense_embedding_
                                    ? embedding_dense_size_
                                    : kNumPosEncodingChannels;
  }
  if (!use_ip_emb_int8_ || ip_emb_in_ch_ != expected_emb_in_channels) {
    allocAndUpload<DataType>(&ip_emb_w_, weights.ip_emb_w, scratch,
                             sycl_queue_);
  } else {
    ip_emb_w_ = nullptr;
  }

  if (has_gating_) {
    allocAndUpload<DataType>(&ip_mult_gate_, weights.ip_mult_gate, scratch, sycl_queue_);
    allocAndUpload<DataType>(&ip_add_gate_, weights.ip_add_gate, scratch, sycl_queue_);
  }

  if (has_smolgen_) {
#if !defined(USE_CUBLAS) && !defined(USE_HIPBLAS)
    if (use_int8 && weights.has_smolgen_w_int8) {
      smolgen_global_ = nullptr;
    } else
#endif
    {
      allocAndUpload<DataType>(&smolgen_global_, weights.smolgen_w, scratch,
                               sycl_queue_);
    }
    smolgen_global_size_ = 64 * 64;
  }

  int num_encoders = weights.encoder.size();
  float alpha = (float)pow(2.0 * num_encoders, -0.25);
#if !defined(USE_CUBLAS) && !defined(USE_HIPBLAS)
  if (use_int8 && weights.has_smolgen_w_int8) {
    auto upload_s8g = [&](const std::vector<int8_t>& src) -> int8_t* {
      int8_t* ptr = sycl::malloc_device<int8_t>(src.size(), sycl_queue_);
      sycl_queue_.memcpy(ptr, src.data(), src.size()).wait();
      return ptr;
    };
    auto upload_fg = [&](const std::vector<float>& src) -> float* {
      float* ptr = sycl::malloc_device<float>(src.size(), sycl_queue_);
      sycl_queue_.memcpy(ptr, src.data(), src.size() * sizeof(float)).wait();
      return ptr;
    };
    shared_smolgen_int8_.enabled = true;
    smol_global_s8_ = upload_s8g(weights.smolgen_w_i8);
    smol_global_w_scales_ = upload_fg(weights.smolgen_w_scales);
    {
      std::vector<float> comb(weights.smolgen_w_scales.size());
      for (size_t i = 0; i < comb.size(); ++i)
        comb[i] = weights.smolgen_w_scales[i] * weights.smolgen_w_act_scale;
      smol_global_comb_scales_ = upload_fg(comb);
    }
    shared_smolgen_int8_.w_s8 = smol_global_s8_;
    shared_smolgen_int8_.w_scales = smol_global_w_scales_;
    shared_smolgen_int8_.comb_scales = smol_global_comb_scales_;
    shared_smolgen_int8_.inv_act_scale =
        weights.smolgen_w_act_scale > 0.0f ? 1.0f / weights.smolgen_w_act_scale
                                           : 0.0f;
    shared_smolgen_int8_.act_zp = weights.smolgen_w_act_zp;
    shared_smolgen_int8_.dynamic = weights.smolgen_w_dynamic_act;
    CERR << "Using SYCL W8A8 INT8 smolgen global ("
         << (shared_smolgen_int8_.dynamic ? "dynamic_act" : "static") << ").";
  }
#endif
  bool needs_shared_row_scales = false;
  size_t max_smol_int8_bytes = 0;
  for (const auto& enc : weights.encoder) {
    EncoderBlock<DataType>* pW = new EncoderBlock<DataType>(
        enc, scratch, encoder_head_count_, embedding_op_size_, alpha,
        smolgen_global_, smolgen_global_size_, max_batch_size,
        activations_.smolgen_activation, activations_.ffn_activation,
        is_pe_dense_embedding_ ? 1e-3 : 1e-6, sycl_queue_, use_int8,
        &weights,
        &shared_smolgen_int8_);
    needs_shared_row_scales |= pW->NeedsSmolRowScales();
    max_smol_int8_bytes =
        std::max(max_smol_int8_bytes, pW->SmolInt8NeedBytes());

    if (pW->uses_int8()) {
      has_int8_encoders_ = true;
      size_t act_cols = static_cast<size_t>(
          std::max({embedding_op_size_, pW->d_model(), pW->d_ff()}));
      size_t s32_cols = static_cast<size_t>(std::max(
          {3 * pW->d_model(), pW->d_ff(), embedding_op_size_}));
      // Smolgen GEMMs share the same scratch (per-row symmetric dynamic or
      // static u8). Rows(N)/N * cols per position must fit 64 * cols below.
      // compress [N*64, d_model], dense1 [N, 64*hidden], dense2 [N, hs],
      // global [N*heads, 256] act / [N*heads, 4096] s32.
      if (has_smolgen_) {
        const size_t d_model =
            static_cast<size_t>(std::max(enc.mha.q_b.size(), size_t{1}));
        const size_t hidden =
            enc.mha.smolgen.compress.size() / std::max(d_model, size_t{1});
        const size_t hs = enc.mha.smolgen.dense2_b.size();
        const size_t heads =
            static_cast<size_t>(std::max(encoder_head_count_, 1));
        const size_t gen_sz = 256;
        act_cols = std::max(
            {act_cols, hidden, (hs + 63) / 64, (heads * gen_sz + 63) / 64});
        s32_cols = std::max({s32_cols, hidden, (hs + 63) / 64,
                             (heads * gen_sz + 63) / 64, heads * size_t{64}});
      }
      int8_act_per_pos_ = std::max(int8_act_per_pos_, size_t{64} * act_cols);
      int32_gemm_per_pos_ = std::max(int32_gemm_per_pos_, size_t{64} * s32_cols);
    }
    encoder_weights_.emplace_back(pW);
  }
  if (needs_shared_row_scales) {
    smol_row_scales_ = sycl::malloc_device<float>(
        static_cast<size_t>(max_batch_size) * 64, sycl_queue_);
  }
  if (max_smol_int8_bytes > 0) {
    smol_int8_buf_ =
        sycl::malloc_device<uint8_t>(max_smol_int8_bytes, sycl_queue_);
  }
  if (has_int8_encoders_) {
    int32_zero_co_ = sycl::malloc_device<int32_t>(1, sycl_queue_);
    sycl_queue_.memset(int32_zero_co_, 0, sizeof(int32_t)).wait();
    ensureInt8Scratch(std::min(max_batch_size, 64), sycl_queue_);
  }
}

template <typename DataType>
void AttentionBody<DataType>::ensureInt8Scratch(int N, sycl::queue& sycl_queue) {
  if (!has_int8_encoders_ || N <= int8_scratch_cap_batch_) return;
  if (int8_act_buf_ != nullptr || int32_gemm_buf_ != nullptr) {
    sycl_queue.wait();
    if (int8_act_buf_) sycl::free(int8_act_buf_, sycl_queue_);
    if (int32_gemm_buf_) sycl::free(int32_gemm_buf_, sycl_queue_);
  }
  int8_act_buf_ = sycl::malloc_device<uint8_t>(
      static_cast<size_t>(N) * int8_act_per_pos_, sycl_queue_);
  int32_gemm_buf_ = sycl::malloc_device<int32_t>(
      static_cast<size_t>(N) * int32_gemm_per_pos_, sycl_queue_);
  int8_scratch_cap_batch_ = N;
}

template <typename DataType>
AttentionBody<DataType>::~AttentionBody() {
  if (int8_act_buf_) sycl::free(int8_act_buf_, sycl_queue_);
  if (int32_gemm_buf_) sycl::free(int32_gemm_buf_, sycl_queue_);
  if (int32_zero_co_) sycl::free(int32_zero_co_, sycl_queue_);
  if (smol_int8_buf_) sycl::free(smol_int8_buf_, sycl_queue_);
  if (smol_row_scales_) sycl::free(smol_row_scales_, sycl_queue_);
  if (smol_global_s8_) sycl::free(smol_global_s8_, sycl_queue_);
  if (smol_global_w_scales_) sycl::free(smol_global_w_scales_, sycl_queue_);
  if (smol_global_comb_scales_)
    sycl::free(smol_global_comb_scales_, sycl_queue_);
  sycl::free(ip_emb_w_, sycl_queue_);
  sycl::free(ip_emb_b_, sycl_queue_);
  sycl::free(ip_emb_s8_, sycl_queue_);
  sycl::free(ip_emb_w_scales_, sycl_queue_);
  sycl::free(ip_emb_comb_scales_, sycl_queue_);
  sycl::free(ip_emb_u8_, sycl_queue_);
  sycl::free(ip_emb_s32_, sycl_queue_);
  sycl::free(ip_emb_zero_, sycl_queue_);
  sycl::free(ip_emb_row_scales_, sycl_queue_);
  if (is_pe_dense_embedding_) {
    sycl::free(ip_emb_pre_w_, sycl_queue_);
    sycl::free(ip_emb_pre_b_, sycl_queue_);
    sycl::free(ip_emb_ln_g_, sycl_queue_);
    sycl::free(ip_emb_ln_b_, sycl_queue_);
    sycl::free(ip_emb_ffn_d1_w_, sycl_queue_);
    sycl::free(ip_emb_ffn_d1_b_, sycl_queue_);
    sycl::free(ip_emb_ffn_d2_w_, sycl_queue_);
    sycl::free(ip_emb_ffn_d2_b_, sycl_queue_);
    sycl::free(ip_emb_ffn_ln_g_, sycl_queue_);
    sycl::free(ip_emb_ffn_ln_b_, sycl_queue_);
  } else {
    sycl::free(pos_encoding_, sycl_queue_);
  }

  if (has_gating_) {
    sycl::free(ip_mult_gate_, sycl_queue_);
    sycl::free(ip_add_gate_, sycl_queue_);
  }
  if (has_smolgen_) {
    sycl::free(smolgen_global_, sycl_queue_);
  }
  for (const auto pEnc : encoder_weights_) delete pEnc;
}

template <typename DataType>
void AttentionBody<DataType>::Eval(int N, DataType* output,
                                   const DataType* input,
                                   const DataType* input2, void* scratch,
                                   size_t scratch_size, 
                                   sycl::queue &sycl_queue,
                                   DataType*** offset_pointers) {
  // CERR << "AttentionBody<DataType>::Eval. ";

  DataType* output_tensor = (DataType*)output;
  DataType* buffer1 = (DataType*)input2;
  DataType* buffer2 = buffer1 + scratch_size / (2 * sizeof(DataType));
  const bool do_t1_profile = T1ProfileOn();
  if (do_t1_profile) sycl_queue.wait();
  auto t1_tp = T1Now();
  double t1_embed = 0.0;

  int inputC = input_c_;
  if (num_resi_blocks_ == 0) {
    assert(inputC == kInputPlanes);
    /*
      # if there are no residual blocks (pure transformer), do some input
      processing
    */
    if (is_pe_dense_embedding_) {
      // New encoding is made of dense layer fed with input from a 12-channel
      // slice of the input tensor.
      // pos_info = flow[..., :12]
      // pos_info_flat = tf.reshape(pos_info, [-1, 64 * 12])
      // pos_info_processed = tf.keras.layers.Dense(64*self.embedding_dense_sz,
      //                                            name=name+"embedding/preprocess")(pos_info_flat)
      const int num_outputs = 64 * embedding_dense_size_;
      const int num_inputs = 64 * 12;
      const int batch = N;

      convertNCHWtoNHWC((DataType*)scratch, input, N, inputC, N, 12, 8, 8, sycl_queue);
      cublasXgemm<DataType>(
          transpose_type_transpose, transpose_type_notranspose, num_outputs, batch, num_inputs,
          1.0f, (const DataType*)ip_emb_pre_w_, num_inputs,
          (const DataType*)scratch, num_inputs, 0.0f, buffer1, num_outputs, sycl_queue);

      // addBiasBatched(buffer1, buffer1, ip_emb_pre_b_, batch, N, num_outputs,
      //               ACTIVATION_NONE, sycl_queue);
      const int size = num_outputs * N;
      // @todo addBiasBatched has a 4096 channel limit, needs refactoring.
      addVectors(buffer1, buffer1, ip_emb_pre_b_, size, size, num_outputs,
                 ACTIVATION_NONE, sycl_queue);
      inputPreprocessForAttentionBody((DataType*)scratch, input, buffer1, N,
                                      kInputPlanes, embedding_dense_size_, true,
                                      sycl_queue);
      inputC += embedding_dense_size_;
    } else {
      /*
      flow = tf.transpose(inputs, perm=[0, 2, 3, 1])
      flow = tf.reshape(flow, [-1, 64, tf.shape(inputs)[1]])
      # add positional encoding for each square to the input
      positional_encoding = tf.broadcast_to(tf.convert_to_tensor(self.POS_ENC,
      dtype=self.model_dtype), [tf.shape(flow)[0], 64,
      tf.shape(self.POS_ENC)[2]]) flow = tf.concat([flow, positional_encoding],
      axis=2)
      */
      inputPreprocessForAttentionBody((DataType*)scratch, input, pos_encoding_,
                                      N, kInputPlanes, kNumPosEncodingChannels,
                                      false, sycl_queue);
      inputC += kNumPosEncodingChannels;
    }
  } else {
    // #redirect flow through encoder blocks
    // flow = tf.transpose(flow, perm = [ 0, 2, 3, 1 ])
    // flow = tf.reshape(flow, [ -1, 64, self.RESIDUAL_FILTERS ])
    convertNCHWtoNHWC((DataType*)scratch, input, N, inputC, N, inputC, 8, 8, sycl_queue);
  }

  if (is_pe_dense_embedding_) {
    // 1. square embedding (fully connected layer)
    // Input data in NHWC layout N*(64)*C, output is N*(64)*embedding_op_size_
    DataType* embedding = output_tensor;
    DataType* temp = (DataType*)scratch;
    {
      const int num_outputs = embedding_op_size_;
      const int num_inputs = inputC;
      const int batch = N * 64;
#if !defined(USE_CUBLAS) && !defined(USE_HIPBLAS)
      if (use_ip_emb_int8_ && num_inputs == ip_emb_in_ch_) {
        // SQ109: stored INT8 weights carry x100 in the plane-109 column, so
        // divide input plane 109 by 100 before quantize. In-place on temp,
        // which LayerNorm below fully overwrites (dead after this GEMM).
        // Phase-3 Front A: static path fuses the scale + quantize; the
        // pre-quantized u8 then feeds the GEMM directly.
        if (ip_emb_sq109_ && !ip_emb_dynamic_act_ && !T1FusionOff()) {
          ScalePlane109QuantizeU8<DataType>(
              ip_emb_u8_, temp, batch, num_inputs, ip_emb_inv_act_scale_,
              ip_emb_act_zp_, sycl_queue);
          Int8DenseGemm(embedding, temp, batch, num_inputs, num_outputs,
                        ip_emb_s8_, ip_emb_w_scales_, ip_emb_comb_scales_,
                        ip_emb_inv_act_scale_, ip_emb_act_zp_,
                        ip_emb_dynamic_act_, ip_emb_u8_, ip_emb_s32_,
                        ip_emb_zero_, ip_emb_row_scales_, sycl_queue,
                        /*skip_static_quant=*/true);
        } else {
          if (ip_emb_sq109_) {
            ScalePlane109<DataType>(temp, batch, num_inputs, sycl_queue);
          }
          Int8DenseGemm(embedding, temp, batch, num_inputs, num_outputs,
                        ip_emb_s8_, ip_emb_w_scales_, ip_emb_comb_scales_,
                        ip_emb_inv_act_scale_, ip_emb_act_zp_,
                        ip_emb_dynamic_act_, ip_emb_u8_, ip_emb_s32_,
                        ip_emb_zero_, ip_emb_row_scales_, sycl_queue);
        }
      } else
#endif
      {
      cublasXgemm<DataType>(transpose_type_transpose, transpose_type_notranspose, num_outputs,
                            batch, num_inputs, 1.0f, (const DataType*)ip_emb_w_,
                            num_inputs, temp, num_inputs, 0.0f, embedding,
                            num_outputs, sycl_queue);
      }
      // embedding layer norm with fused in bias add of previous gemm.
      LayerNorm<DataType>(N * 64, embedding_op_size_, temp, embedding,
                          ip_emb_b_, (DataType*)nullptr, ip_emb_ln_g_,
                          ip_emb_ln_b_, 1e-3, 1.0,
                          activations_.default_activation, sycl_queue);
    }

    // Input gating
    if (has_gating_) {
      applyInputGating<DataType>(temp, temp, ip_mult_gate_, ip_add_gate_, N, 64,
                                 embedding_op_size_, sycl_queue);
    }

    // embedding FFN dense 1
    {
      const int num_inputs = embedding_ffn_size_;
      const int num_outputs = embedding_ffn_dff_;  // encoder_dff
      const int batch = N * 64;
      cublasXgemm(transpose_type_transpose, transpose_type_notranspose, num_outputs, batch,
                  num_inputs, 1.0f, (const DataType*)ip_emb_ffn_d1_w_,
                  num_inputs, temp, num_inputs, 0.0f, buffer1, num_outputs, sycl_queue);
      addBiasBatched(buffer1, buffer1, ip_emb_ffn_d1_b_, 1, batch, num_outputs,
                     activations_.ffn_activation, sycl_queue);
    }

    // embedding FFN dense 2
    {
      const int num_inputs = embedding_ffn_dff_;  // encoder_dff
      const int num_outputs = embedding_ffn_size_;
      const int batch = N * 64;
      cublasXgemm(transpose_type_transpose, transpose_type_notranspose, num_outputs, batch,
                  num_inputs, 1.0f, (const DataType*)ip_emb_ffn_d2_w_,
                  num_inputs, buffer1, num_inputs, 0.0f, buffer2, num_outputs, sycl_queue);
      // Embedding LN: skip connection and layer normilization (also bias add of
      // prev gemm) buffer2 -> embedding
      float alpha = (float)pow(2. * encoder_weights_.size(), -0.25);
      LayerNorm<DataType>(N * 64, embedding_ffn_size_, embedding, buffer2,
                          ip_emb_ffn_d2_b_, temp, ip_emb_ffn_ln_g_,
                          ip_emb_ffn_ln_b_, 1e-3, alpha, ACTIVATION_NONE,
                          sycl_queue);
    }

  } else {
    // 1. square embedding (fully connected layer)
    // Input data in NHWC layout N*(64)*C, output is N*(64)*embedding_op_size_
    DataType* embedding = output_tensor;
    {
      const int num_outputs = embedding_op_size_;
      const int num_inputs = inputC;
      const int batch = N * 64;
#if !defined(USE_CUBLAS) && !defined(USE_HIPBLAS)
      if (use_ip_emb_int8_ && num_inputs == ip_emb_in_ch_) {
        // SQ109: see dense-PE branch above. In-place on scratch, which is
        // dead after this GEMM (encoders reuse it as staging).
        // Phase-3 Front A: static path fuses the scale + quantize; the
        // pre-quantized u8 then feeds the GEMM directly.
        if (ip_emb_sq109_ && !ip_emb_dynamic_act_ && !T1FusionOff()) {
          ScalePlane109QuantizeU8<DataType>(
              ip_emb_u8_, (DataType*)scratch, batch, num_inputs,
              ip_emb_inv_act_scale_, ip_emb_act_zp_, sycl_queue);
          Int8DenseGemm(embedding, (DataType*)scratch, batch, num_inputs,
                        num_outputs, ip_emb_s8_, ip_emb_w_scales_,
                        ip_emb_comb_scales_, ip_emb_inv_act_scale_,
                        ip_emb_act_zp_, ip_emb_dynamic_act_, ip_emb_u8_,
                        ip_emb_s32_, ip_emb_zero_, ip_emb_row_scales_,
                        sycl_queue, /*skip_static_quant=*/true);
        } else {
          if (ip_emb_sq109_) {
            ScalePlane109<DataType>((DataType*)scratch, batch, num_inputs,
                                    sycl_queue);
          }
          Int8DenseGemm(embedding, (DataType*)scratch, batch, num_inputs,
                        num_outputs, ip_emb_s8_, ip_emb_w_scales_,
                        ip_emb_comb_scales_, ip_emb_inv_act_scale_,
                        ip_emb_act_zp_, ip_emb_dynamic_act_, ip_emb_u8_,
                        ip_emb_s32_, ip_emb_zero_, ip_emb_row_scales_,
                        sycl_queue);
        }
      } else
#endif
      {
      cublasXgemm<DataType>(transpose_type_transpose, transpose_type_notranspose, num_outputs,
                            batch, num_inputs, 1.0f, (const DataType*)ip_emb_w_,
                            num_inputs, (DataType*)scratch, num_inputs, 0.0f,
                            embedding, num_outputs, sycl_queue);
      }
      addBiasBatched(embedding, embedding, ip_emb_b_, 1, batch, num_outputs,
                     activations_.default_activation, sycl_queue);
    }
    // Input gating
    if (has_gating_) {
      applyInputGating<DataType>(embedding, embedding, ip_mult_gate_,
                                 ip_add_gate_, N, 64, embedding_op_size_,
                                 sycl_queue);
    }
  }

  if (do_t1_profile) {
    sycl_queue.wait();
    t1_embed = T1Ms(t1_tp, T1Now());
    t1_tp = T1Now();
  }

  // 2. Encoder blocks
  if (has_int8_encoders_) {
    ensureInt8Scratch(N, sycl_queue);
  }
  bool prev_qkv_quantized = false;
  for (size_t i = 0; i < encoder_weights_.size(); ++i) {
    auto* pEnc = encoder_weights_[i];
    const bool has_next = (i + 1 < encoder_weights_.size());
    EncoderBlock<DataType>* next = has_next ? encoder_weights_[i + 1] : nullptr;
    const bool fuse_next =
        use_int8_ln_fusion_ && has_next && pEnc->uses_int8() &&
        next->uses_int8() && int8_act_buf_ != nullptr &&
        int32_gemm_buf_ != nullptr && int32_zero_co_ != nullptr &&
        next->qkv_inv_scale() > 0.0f;
    pEnc->Eval(N, output_tensor, (DataType*)scratch, buffer1, buffer2,
               sycl_queue, offset_pointers, int8_act_buf_, int32_gemm_buf_,
               int32_zero_co_, prev_qkv_quantized,
               fuse_next ? int8_act_buf_ : nullptr,
               fuse_next ? next->qkv_inv_scale() : 0.0f,
               fuse_next ? next->qkv_zp() : 0, use_int8_ln_fusion_,
               use_int8_flash_attn_, smol_int8_buf_, smol_row_scales_);
    prev_qkv_quantized = fuse_next;
  }  // End of encoder blocks
  if (do_t1_profile) {
    sycl_queue.wait();
    const double t1_enc = T1Ms(t1_tp, T1Now());
    CERR << "T1prof trunk N=" << N << " embed=" << t1_embed << "ms encoders="
         << t1_enc << "ms.";
  }
}

template <typename DataType>
ValueHead<DataType>::ValueHead(BaseLayer<DataType>* ip,
                               const MultiHeadWeights::ValueHead& weights,
                               void* scratch, bool attention_body, bool wdl,
                               ActivationFunction act, int max_batch_size,
                               sycl::queue &sycl_queue)
    : BaseLayer<DataType>(weights.ip_val_b.size(), 8, 8, ip, sycl_queue),
      attention_body_(attention_body),
      embedding_size_(attention_body ? weights.ip_val_b.size()
                                     : weights.value.biases.size()),
      value_hidden_size_(weights.ip1_val_b.size()),
      act_(act),
      wdl_(wdl) {
  ip_val_w_ = nullptr;
  ip1_val_w_ = nullptr;
  ip2_val_w_ = nullptr;
  if (attention_body_) {
    allocAndUpload<DataType>(&ip_val_b_, weights.ip_val_b, scratch, sycl_queue);
  } else {
    conv_ = std::make_unique<Conv1Layer<DataType>>(
        ip, weights.value.biases.size(), 8, 8, ip->GetC(), act, true,
        sycl_queue);
    conv_->LoadWeights((float*)&weights.value.weights[0],
                       (float*)&weights.value.biases[0], scratch);
  }

  allocAndUpload<DataType>(&ip1_val_b_, weights.ip1_val_b, scratch, sycl_queue);
  allocAndUpload<DataType>(&ip2_val_b_, weights.ip2_val_b, scratch, sycl_queue);
  max_batch_size_ = max_batch_size;
#if !defined(USE_CUBLAS) && !defined(USE_HIPBLAS)
  // Wave-3 P3a (ip_val, ip1_val static) + P3d (ip2_val dynamic-row) W8A8 INT8
  // (kind 19, subs 0/1/2 per-layer). Trigger per layer on its has_* flag with
  // well-formed vectors; missed layers stay FP32.
  if (attention_body_ && weights.has_ip_val_int8) {
    use_ip_val_int8_ = UploadInt8Dense(
        weights.ip_val_w_i8, weights.ip_val_w_scales,
        weights.ip_val_act_scale, weights.ip_val_act_zp, this->input_->GetC(),
        embedding_size_, 64, max_batch_size, sycl_queue_, &ip_val_s8_,
        &ip_val_w_scales_, &ip_val_comb_scales_, &ip_val_inv_act_scale_,
        &ip_val_act_zp_, &ip_val_u8_, &ip_val_s32_, &ip_val_zero_,
        &ip_val_row_scales_);
    ip_val_dynamic_ = weights.ip_val_dynamic_act;
  }
  if (weights.has_ip1_val_int8) {
    use_ip1_val_int8_ = UploadInt8Dense(
        weights.ip1_val_w_i8, weights.ip1_val_w_scales,
        weights.ip1_val_act_scale, weights.ip1_val_act_zp,
        embedding_size_ * 64, value_hidden_size_, 1, max_batch_size,
        sycl_queue_, &ip1_val_s8_, &ip1_val_w_scales_, &ip1_val_comb_scales_,
        &ip1_val_inv_act_scale_, &ip1_val_act_zp_, &ip1_val_u8_, &ip1_val_s32_,
        &ip1_val_zero_, &ip1_val_row_scales_);
    ip1_val_dynamic_ = weights.ip1_val_dynamic_act;
  }
  if (weights.has_ip2_val_int8) {
    use_ip2_val_int8_ = UploadInt8Dense(
        weights.ip2_val_w_i8, weights.ip2_val_w_scales,
        weights.ip2_val_act_scale, weights.ip2_val_act_zp, value_hidden_size_,
        wdl_ ? 3 : 1, 1, max_batch_size, sycl_queue_, &ip2_val_s8_,
        &ip2_val_w_scales_, &ip2_val_comb_scales_, &ip2_val_inv_act_scale_,
        &ip2_val_act_zp_, &ip2_val_u8_, &ip2_val_s32_, &ip2_val_zero_,
        &ip2_val_row_scales_);
    ip2_val_dynamic_ = weights.ip2_val_dynamic_act;
  }
  if (use_ip_val_int8_ || use_ip1_val_int8_ || use_ip2_val_int8_) {
    CERR << "Using SYCL W8A8 INT8 value head"
         << (use_ip2_val_int8_ && ip2_val_dynamic_ ? " (+dynamic P3d)." : ".");
  }
#endif
  if (attention_body_ && !use_ip_val_int8_) {
    allocAndUpload<DataType>(&ip_val_w_, weights.ip_val_w, scratch, sycl_queue);
  }
  if (!use_ip1_val_int8_) {
    allocAndUpload<DataType>(&ip1_val_w_, weights.ip1_val_w, scratch,
                             sycl_queue);
  }
  if (!use_ip2_val_int8_) {
    allocAndUpload<DataType>(&ip2_val_w_, weights.ip2_val_w, scratch,
                             sycl_queue);
  }
}

template <typename DataType>
ValueHead<DataType>::~ValueHead() {
  if (attention_body_) {
    sycl::free(ip_val_w_, sycl_queue_);
    sycl::free(ip_val_b_, sycl_queue_);
  }
  sycl::free(ip1_val_w_, sycl_queue_);
  sycl::free(ip1_val_b_, sycl_queue_);
  sycl::free(ip2_val_w_, sycl_queue_);
  sycl::free(ip2_val_b_, sycl_queue_);
  sycl::free(ip_val_s8_, sycl_queue_);
  sycl::free(ip_val_w_scales_, sycl_queue_);
  sycl::free(ip_val_comb_scales_, sycl_queue_);
  sycl::free(ip_val_u8_, sycl_queue_);
  sycl::free(ip_val_s32_, sycl_queue_);
  sycl::free(ip_val_zero_, sycl_queue_);
  sycl::free(ip_val_row_scales_, sycl_queue_);
  sycl::free(ip1_val_s8_, sycl_queue_);
  sycl::free(ip1_val_w_scales_, sycl_queue_);
  sycl::free(ip1_val_comb_scales_, sycl_queue_);
  sycl::free(ip1_val_u8_, sycl_queue_);
  sycl::free(ip1_val_s32_, sycl_queue_);
  sycl::free(ip1_val_zero_, sycl_queue_);
  sycl::free(ip1_val_row_scales_, sycl_queue_);
  sycl::free(ip2_val_s8_, sycl_queue_);
  sycl::free(ip2_val_w_scales_, sycl_queue_);
  sycl::free(ip2_val_comb_scales_, sycl_queue_);
  sycl::free(ip2_val_u8_, sycl_queue_);
  sycl::free(ip2_val_s32_, sycl_queue_);
  sycl::free(ip2_val_zero_, sycl_queue_);
  sycl::free(ip2_val_row_scales_, sycl_queue_);
}

template <typename DataType>
void ValueHead<DataType>::Eval(int N, DataType* output, const DataType* input,
                               const DataType* input2, void* scratch,
                               size_t scratch_size, sycl::queue &sycl_queue,
                               DataType***) {
  DataType* buffer = (DataType*)input2;
  const bool do_t1_profile = T1ProfileOn();
  if (do_t1_profile) sycl_queue.wait();
  auto t1_tp = T1Now();
  double t1_vip = 0.0, t1_vd1 = 0.0;
  {
    const int num_inputs = this->input_->GetC();
    const int num_outputs = embedding_size_;
    const int batch = N * 64;
    if (attention_body_) {
#if !defined(USE_CUBLAS) && !defined(USE_HIPBLAS)
      if (use_ip_val_int8_) {
        Int8DenseGemm(buffer, input, batch, num_inputs, num_outputs,
                      ip_val_s8_, ip_val_w_scales_, ip_val_comb_scales_,
                      ip_val_inv_act_scale_, ip_val_act_zp_, ip_val_dynamic_,
                      ip_val_u8_, ip_val_s32_, ip_val_zero_,
                      ip_val_row_scales_, sycl_queue);
      } else
#endif
      {
      cublasXgemm<DataType>(transpose_type_transpose, transpose_type_notranspose, num_outputs,
                            batch, num_inputs, 1.0f, (const DataType*)ip_val_w_,
                            num_inputs, input, num_inputs, 0.0f, buffer,
                            num_outputs, sycl_queue);
      }
      addBiasBatched<DataType>(buffer, buffer, ip_val_b_, 1, batch, num_outputs,
                               act_, sycl_queue);

    } else {
      conv_->Eval(N, buffer, input, nullptr, scratch, scratch_size, sycl_queue);
    }
  }

  if (do_t1_profile) {
    sycl_queue.wait();
    t1_vip = T1Ms(t1_tp, T1Now());
    t1_tp = T1Now();
  }

  {
    // Value dense 1
    const int num_inputs = embedding_size_ * 64;
    const int num_outputs = value_hidden_size_;
    const int batch = N;
    DataType* layer_out = (DataType*)scratch;
#if !defined(USE_CUBLAS) && !defined(USE_HIPBLAS)
    if (use_ip1_val_int8_) {
      Int8DenseGemm(layer_out, buffer, batch, num_inputs, num_outputs,
                    ip1_val_s8_, ip1_val_w_scales_, ip1_val_comb_scales_,
                    ip1_val_inv_act_scale_, ip1_val_act_zp_, ip1_val_dynamic_,
                    ip1_val_u8_, ip1_val_s32_, ip1_val_zero_,
                    ip1_val_row_scales_, sycl_queue);
    } else
#endif
    {
    cublasXgemm<DataType>(transpose_type_transpose, transpose_type_notranspose, num_outputs, batch,
                          num_inputs, 1.0f, (const DataType*)ip1_val_w_,
                          num_inputs, buffer, num_inputs, 0.0f, layer_out,
                          num_outputs, sycl_queue);
    }
    addBiasBatched<DataType>(layer_out, layer_out, ip1_val_b_, 1, batch,
                             num_outputs, act_, sycl_queue);
  }

  if (do_t1_profile) {
    sycl_queue.wait();
    t1_vd1 = T1Ms(t1_tp, T1Now());
    t1_tp = T1Now();
  }

  {
    // Value dense 2
    const int num_inputs = value_hidden_size_;
    const int num_outputs = wdl_ ? 3 : 1;
    const int batch = N;
    DataType* layer_out = (DataType*)output;
#if !defined(USE_CUBLAS) && !defined(USE_HIPBLAS)
    if (use_ip2_val_int8_) {
      Int8DenseGemm(layer_out, (DataType*)scratch, batch, num_inputs,
                    num_outputs, ip2_val_s8_, ip2_val_w_scales_,
                    ip2_val_comb_scales_, ip2_val_inv_act_scale_,
                    ip2_val_act_zp_, ip2_val_dynamic_, ip2_val_u8_,
                    ip2_val_s32_, ip2_val_zero_, ip2_val_row_scales_,
                    sycl_queue);
    } else
#endif
    {
    cublasXgemm<DataType>(transpose_type_transpose, transpose_type_notranspose, num_outputs, batch,
                          num_inputs, 1.0f, (const DataType*)ip2_val_w_,
                          num_inputs, (DataType*)scratch, num_inputs, 0.0f,
                          layer_out, num_outputs, sycl_queue);
    }
    addVectors(layer_out, layer_out, ip2_val_b_, num_outputs * batch,
               num_outputs * batch, num_outputs,
               wdl_ ? ACTIVATION_NONE : ACTIVATION_TANH, sycl_queue);
  }
  if (do_t1_profile) {
    sycl_queue.wait();
    const double t1_vd2 = T1Ms(t1_tp, T1Now());
    CERR << "T1prof valhead N=" << N << " ip=" << t1_vip << "ms d1="
         << t1_vd1 << "ms d2=" << t1_vd2 << "ms.";
  }
}

// Template instantiation.
template class FCLayer<sycl::half>;
template class FCLayer<float>;

template class SELayer<sycl::half>;
template class SELayer<float>;

template class PolicyMapLayer<sycl::half>;
template class PolicyMapLayer<float>;

template class FusedWinogradConvSELayer<sycl::half>;
template class FusedWinogradConvSELayer<float>;

template class Conv1Layer<sycl::half>;
template class Conv1Layer<float>;

template class ResidualBlock<sycl::half>;
template class ResidualBlock<float>;

template class AttentionPolicyHead<sycl::half>;
template class AttentionPolicyHead<float>;

template class EncoderBlock<sycl::half>;
template class EncoderBlock<float>;

template class AttentionBody<sycl::half>;
template class AttentionBody<float>;

template class EmbeddingLayer<sycl::half>;
template class EmbeddingLayer<float>;

template class ValueHead<sycl::half>;
template class ValueHead<float>;

#ifdef USE_SYCL_DNNL
namespace {
constexpr size_t Align256(size_t n) { return (n + 255) & ~size_t(255); }
}  // namespace

template <typename DataType>
struct Int8ResidualTower<DataType>::Impl {
  static constexpr dnnl::memory::data_type kIoType =
      std::is_same<DataType, sycl::half>::value ? dnnl::memory::data_type::f16
                                                : dnnl::memory::data_type::f32;

  struct Block {
    dnnl::memory w1_mem;
    dnnl::memory w2_mem;
    float* b1 = nullptr;
    float* b2 = nullptr;
    float* ws1 = nullptr;
    float* ws2 = nullptr;
    float* a1_sc = nullptr;
    float* a2_sc = nullptr;
    int32_t* a1_zp = nullptr;
    int32_t* a2_zp = nullptr;
    dnnl::memory m_b1;
    dnnl::memory m_b2;
    dnnl::memory m_ws1;
    dnnl::memory m_ws2;
    dnnl::memory m_a1_sc;
    dnnl::memory m_a2_sc;
    dnnl::memory m_a1_zp;
    dnnl::memory m_a2_zp;

    bool has_se = false;
    int se_k = 0;
    float* se_w1_t = nullptr;
    float* se_b1 = nullptr;
    float* se_w2_t = nullptr;
    float* se_b2 = nullptr;

    // ESIMD B16xOC32 DP4A weights & folded scale/bias (populated when
    // use_esimd_).
    int32_t* e_w1 = nullptr;
    int32_t* e_w2 = nullptr;
    float* e_sc1 = nullptr;
    float* e_bi1 = nullptr;
    float* e_sc2 = nullptr;
    float* e_bi2 = nullptr;
    float inv_a1 = 0.0f;
    float inv_a2 = 0.0f;
    int zp1 = 0;
    int zp2 = 0;
    int32_t pad1 = 0;
    int32_t pad2 = 0;
  };

  struct BatchPlan {
    dnnl::memory::desc nhwc_io_md;
    dnnl::memory::desc u1_md;
    dnnl::memory::desc u2_md;
    size_t u1_bytes = 0;
    size_t u2_bytes = 0;
    dnnl::reorder reord_in;
    dnnl::convolution_forward conv1;
    dnnl::convolution_forward conv2;
    // SQ109 input convolution: u8 NHWC -> blocked u8 -> f16 NHWC.
    dnnl::convolution_forward in_conv;
    dnnl::reorder in_reord;
    dnnl::memory m_in_u8_nhwc;
    dnnl::memory m_in_u8_blk;
    size_t in_u8_bytes = 0;
    size_t in_src_bytes = 0;
    bool in_reord_needed = false;
    dnnl::memory m_buf_a;
    dnnl::memory m_buf_b;
    dnnl::memory m_u1;
    dnnl::memory m_u2;
    std::unordered_map<int, dnnl::memory> args_r;
    std::unordered_map<int, dnnl::memory> args_c1;
    std::unordered_map<int, dnnl::memory> args_c2;
    std::unordered_map<int, dnnl::memory> args_in;
    std::unordered_map<int, dnnl::memory> args_ir;
  };

  sycl::queue cached_q_;
  dnnl::engine eng_;
  dnnl::stream strm_;
  int C_;
  ActivationFunction act_;
  dnnl::algorithm act_alg_;
  bool use_zp_ = false;
  bool has_input_conv_ = false;
  int input_channels_ = 0;
  float plane109_scale_ = 1.0f;
  dnnl::memory::desc input_w_md_;
  dnnl::memory input_w_mem_;
  dnnl::primitive_attr input_attr_;
  float* input_b_ = nullptr;
  float* input_ws_ = nullptr;
  float* input_src_sc_ = nullptr;
  dnnl::memory m_input_b_;
  dnnl::memory m_input_ws_;
  dnnl::memory m_input_src_sc_;
  dnnl::memory::desc w1_md_;
  dnnl::memory::desc w2_md_;
  dnnl::memory::desc bia_md_;
  dnnl::primitive_attr r_attr_;
  dnnl::primitive_attr a1_attr_;
  dnnl::primitive_attr a2_attr_;
  std::vector<Block> blocks_;
  std::unordered_map<int, BatchPlan> plans_;
  void* extra_scratch_ = nullptr;
  size_t extra_scratch_size_ = 0;
  bool use_esimd_ = false;
  int esimd_min_b_ = 64;

  Impl(const std::vector<MultiHeadWeights::Residual>& residuals,
       int num_filters, ActivationFunction act, sycl::queue& q,
       const BaseWeights::ConvBlock* input_conv, float plane109_scale,
       bool use_esimd_dp4a)
      : cached_q_(q),
        eng_(dnnl::sycl_interop::make_engine(q.get_device(), q.get_context())),
        strm_(dnnl::sycl_interop::make_stream(eng_, q)),
        C_(num_filters),
        act_(act),
        plane109_scale_(plane109_scale),
        use_esimd_(use_esimd_dp4a && (num_filters == 128 || num_filters == 192) &&
                   (act == ACTIVATION_RELU || act == ACTIVATION_MISH)) {
    if (const char* env_min_b = std::getenv("LC0_SYCL_ESIMD_MIN_B")) {
      const int v = std::atoi(env_min_b);
      if (v > 0) esimd_min_b_ = v;
    }
    switch (act_) {
      case ACTIVATION_RELU:
        act_alg_ = dnnl::algorithm::eltwise_relu;
        break;
      case ACTIVATION_MISH:
        act_alg_ = dnnl::algorithm::eltwise_mish;
        break;
      default:
        throw Exception("Unsupported activation for SYCL INT8 residual tower.");
    }

    // Auto-detect whether any block needs asymmetric non-zero zero-point (e.g.
    // Mish).
    use_zp_ = false;
    for (const auto& res : residuals) {
      if (!res.conv1.has_int8 || !res.conv2.has_int8) {
        throw Exception("Int8ResidualTower requires INT8 weights on all residual blocks.");
      }
      if (res.conv1.act_zp != 0 || res.conv2.act_zp != 0) {
        use_zp_ = true;
      }
    }

    // Configure shared primitive attributes.
    r_attr_.set_scales_mask(DNNL_ARG_DST, 0);
    if (use_zp_) r_attr_.set_zero_points_mask(DNNL_ARG_DST, 0);

    a1_attr_.set_scales_mask(DNNL_ARG_SRC, 0);
    a1_attr_.set_scales_mask(DNNL_ARG_WEIGHTS, 1 << 0);
    a1_attr_.set_scales_mask(DNNL_ARG_DST, 0);
    if (use_zp_) {
      a1_attr_.set_zero_points_mask(DNNL_ARG_SRC, 0);
      a1_attr_.set_zero_points_mask(DNNL_ARG_DST, 0);
    }
    dnnl::post_ops ops1;
    ops1.append_eltwise(act_alg_, 0.0f, 0.0f);
    a1_attr_.set_post_ops(ops1);

    a2_attr_.set_scales_mask(DNNL_ARG_SRC, 0);
    a2_attr_.set_scales_mask(DNNL_ARG_WEIGHTS, 1 << 0);
    if (use_zp_) a2_attr_.set_zero_points_mask(DNNL_ARG_SRC, 0);

    bia_md_ = dnnl::memory::desc({C_}, dnnl::memory::data_type::f32,
                                 dnnl::memory::format_tag::a);

    // Query optimal blocked weight layouts once (proven identical across
    // B=1..64 on Xe).
    const int kRefB = 32;
    auto wei_any = dnnl::memory::desc({C_, C_, 3, 3}, dnnl::memory::data_type::s8,
                                      dnnl::memory::format_tag::any);
    auto pd1_ref = dnnl::convolution_forward::primitive_desc(
        eng_, dnnl::prop_kind::forward_inference,
        dnnl::algorithm::convolution_direct,
        dnnl::memory::desc({kRefB, C_, 8, 8}, dnnl::memory::data_type::u8,
                           dnnl::memory::format_tag::any),
        wei_any, bia_md_,
        dnnl::memory::desc({kRefB, C_, 8, 8}, dnnl::memory::data_type::u8,
                           dnnl::memory::format_tag::any),
        {1, 1}, {1, 1}, {1, 1}, a1_attr_);
    auto pd2_ref = dnnl::convolution_forward::primitive_desc(
        eng_, dnnl::prop_kind::forward_inference,
        dnnl::algorithm::convolution_direct,
        pd1_ref.dst_desc(), wei_any, bia_md_,
        dnnl::memory::desc({kRefB, C_, 8, 8}, kIoType,
                           dnnl::memory::format_tag::nhwc),
        {1, 1}, {1, 1}, {1, 1}, a2_attr_);
    w1_md_ = pd1_ref.weights_desc();
    w2_md_ = pd2_ref.weights_desc();

    // Helper lambdas for device upload and weight packing.
    auto wei_oihw_md = dnnl::memory::desc({C_, C_, 3, 3},
                                          dnnl::memory::data_type::s8,
                                          dnnl::memory::format_tag::oihw);
    auto* tmp_w_dev = sycl::malloc_device<int8_t>(static_cast<size_t>(C_) * C_ * 9, q);
    auto pack_weights = [&](const std::vector<int8_t>& w_i8,
                            const dnnl::memory::desc& dst_md) -> dnnl::memory {
      if (w_i8.size() != static_cast<size_t>(C_) * C_ * 9) {
        throw Exception("Unexpected INT8 conv weight size in Int8ResidualTower.");
      }
      q.memcpy(tmp_w_dev, w_i8.data(), w_i8.size()).wait();
      auto m_src = dnnl::sycl_interop::make_memory(
          wei_oihw_md, eng_, dnnl::sycl_interop::memory_kind::usm, tmp_w_dev);
      dnnl::memory m_dst(dst_md, eng_);
      dnnl::reorder(m_src, m_dst).execute(strm_, m_src, m_dst);
      strm_.wait();
      return m_dst;
    };

    auto alloc_f32 = [&](const float* data, size_t n,
                         dnnl::memory* out_mem) -> float* {
      float* p = sycl::malloc_device<float>(n, q);
      q.memcpy(p, data, n * sizeof(float)).wait();
      if (out_mem) {
        *out_mem = dnnl::sycl_interop::make_memory(
            dnnl::memory::desc({static_cast<dnnl::memory::dim>(n)},
                               dnnl::memory::data_type::f32,
                               dnnl::memory::format_tag::a),
            eng_, dnnl::sycl_interop::memory_kind::usm, p);
      }
      return p;
    };
    auto alloc_i32_scalar = [&](int32_t val, dnnl::memory* out_mem) -> int32_t* {
      int32_t* p = sycl::malloc_device<int32_t>(1, q);
      q.memcpy(p, &val, sizeof(int32_t)).wait();
      *out_mem = dnnl::sycl_interop::make_memory(
          dnnl::memory::desc({1}, dnnl::memory::data_type::s32,
                             dnnl::memory::format_tag::a),
          eng_, dnnl::sycl_interop::memory_kind::usm, p);
      return p;
    };

    blocks_.reserve(residuals.size());
    for (const auto& res : residuals) {
      Block blk;
      blk.w1_mem = pack_weights(res.conv1.weights_i8, w1_md_);
      blk.w2_mem = pack_weights(res.conv2.weights_i8, w2_md_);
      blk.b1 = alloc_f32(res.conv1.biases.data(), C_, &blk.m_b1);
      blk.b2 = alloc_f32(res.conv2.biases.data(), C_, &blk.m_b2);
      blk.ws1 = alloc_f32(res.conv1.w_scales.data(), C_, &blk.m_ws1);
      blk.ws2 = alloc_f32(res.conv2.w_scales.data(), C_, &blk.m_ws2);
      float s1 = res.conv1.act_scale;
      float s2 = res.conv2.act_scale;
      blk.a1_sc = alloc_f32(&s1, 1, &blk.m_a1_sc);
      blk.a2_sc = alloc_f32(&s2, 1, &blk.m_a2_sc);
      blk.a1_zp = alloc_i32_scalar(static_cast<int32_t>(res.conv1.act_zp), &blk.m_a1_zp);
      blk.a2_zp = alloc_i32_scalar(static_cast<int32_t>(res.conv2.act_zp), &blk.m_a2_zp);

      if (use_esimd_) {
        auto pack_esimd_conv = [&](const BaseWeights::ConvBlock& cv,
                                   int32_t** out_w, float** out_sc,
                                   float** out_bi, float* out_inv_a,
                                   int* out_zp, int32_t* out_pad) {
          auto wp = esimd_dp4a::packWeightsB16OC32(cv.weights_i8, C_);
          *out_w = sycl::malloc_device<int32_t>(wp.size(), q);
          q.memcpy(*out_w, wp.data(), wp.size() * sizeof(int32_t)).wait();

          const int zp = static_cast<int>(cv.act_zp);
          std::vector<float> comb_sc(C_), eff_bi(C_);
          for (int co = 0; co < C_; ++co) {
            const int8_t* row =
                cv.weights_i8.data() + static_cast<size_t>(co) * C_ * 9;
            int64_t sum_w = 0;
            for (int k = 0; k < C_ * 9; ++k) sum_w += static_cast<int64_t>(row[k]);
            comb_sc[co] = cv.act_scale * cv.w_scales[co];
            eff_bi[co] =
                cv.biases[co] +
                static_cast<float>(static_cast<int64_t>(128 - zp) * sum_w) *
                    comb_sc[co];
          }
          *out_sc = alloc_f32(comb_sc.data(), C_, nullptr);
          *out_bi = alloc_f32(eff_bi.data(), C_, nullptr);
          *out_inv_a = 1.0f / cv.act_scale;
          *out_zp = zp;
          const uint32_t pad_byte = static_cast<uint32_t>(zp ^ 0x80);
          *out_pad = static_cast<int32_t>(pad_byte * 0x01010101u);
        };
        pack_esimd_conv(res.conv1, &blk.e_w1, &blk.e_sc1, &blk.e_bi1,
                        &blk.inv_a1, &blk.zp1, &blk.pad1);
        pack_esimd_conv(res.conv2, &blk.e_w2, &blk.e_sc2, &blk.e_bi2,
                        &blk.inv_a2, &blk.zp2, &blk.pad2);
      }

      blk.has_se = res.has_se;
      if (blk.has_se) {
        const int se_k = static_cast<int>(res.se.b1.size());
        blk.se_k = se_k;
        std::vector<float> w1_t(static_cast<size_t>(C_) * se_k);
        for (int k = 0; k < se_k; ++k) {
          for (int c = 0; c < C_; ++c) {
            w1_t[c * se_k + k] = res.se.w1[k * C_ + c];
          }
        }
        std::vector<float> w2_t(static_cast<size_t>(se_k) * 2 * C_);
        for (int o = 0; o < 2 * C_; ++o) {
          for (int k = 0; k < se_k; ++k) {
            w2_t[k * (2 * C_) + o] = res.se.w2[o * se_k + k];
          }
        }
        blk.se_w1_t = alloc_f32(w1_t.data(), w1_t.size(), nullptr);
        blk.se_b1 = alloc_f32(res.se.b1.data(), se_k, nullptr);
        blk.se_w2_t = alloc_f32(w2_t.data(), w2_t.size(), nullptr);
        blk.se_b2 = alloc_f32(res.se.b2.data(), 2 * C_, nullptr);
      }
      blocks_.push_back(std::move(blk));
    }
    sycl::free(tmp_w_dev, q);

    if (input_conv != nullptr) {
      has_input_conv_ = true;
      if (input_conv->weights.size() % (C_ * 9) != 0) {
        throw Exception("Invalid INT8 input convolution weight dimensions.");
      }
      input_channels_ =
          static_cast<int>(input_conv->weights.size() / (C_ * 9));
      if (input_channels_ != kInputPlanes || input_channels_ <= 109 ||
          input_conv->biases.size() != static_cast<size_t>(C_)) {
        throw Exception("Invalid INT8 input convolution weights.");
      }

      input_attr_.set_scales_mask(DNNL_ARG_SRC, 0);
      input_attr_.set_scales_mask(DNNL_ARG_WEIGHTS, 1 << 0);
      dnnl::post_ops ops;
      ops.append_eltwise(act_alg_, 0.0f, 0.0f);
      input_attr_.set_post_ops(ops);

      // SQ109: plane 109 (rule50) spans 0..100 on classical input, which
      // crushes the binary planes if a single 1/255 activation scale is used.
      // Move that range into the weights (x100) and scale the plane by 0.01
      // at inference, so every binary plane maps exactly 0 -> 0, 1 -> 255.
      const float inv_p109 = 1.0f / plane109_scale_;
      std::vector<int8_t> wq(static_cast<size_t>(C_) * input_channels_ * 9);
      std::vector<float> ws(C_, 0.0f);
      for (int o = 0; o < C_; ++o) {
        const float* src =
            input_conv->weights.data() + static_cast<size_t>(o) * input_channels_ * 9;
        float max_abs = 0.0f;
        for (int c = 0; c < input_channels_; ++c) {
          const float mul = (c == 109) ? inv_p109 : 1.0f;
          for (int t = 0; t < 9; ++t) {
            max_abs = std::max(max_abs, std::fabs(src[c * 9 + t] * mul));
          }
        }
        if (max_abs == 0.0f) continue;
        const float scale = max_abs / 127.0f;
        const float inv_scale = 127.0f / max_abs;
        ws[o] = scale;
        int8_t* dst =
            wq.data() + static_cast<size_t>(o) * input_channels_ * 9;
        for (int c = 0; c < input_channels_; ++c) {
          const float mul = (c == 109) ? inv_p109 : 1.0f;
          for (int t = 0; t < 9; ++t) {
            const float qf =
                std::clamp(src[c * 9 + t] * mul * inv_scale, -127.0f, 127.0f);
            dst[c * 9 + t] = static_cast<int8_t>(std::lround(qf));
          }
        }
      }

      auto in_wei_any = dnnl::memory::desc(
          {C_, input_channels_, 3, 3}, dnnl::memory::data_type::s8,
          dnnl::memory::format_tag::any);
      auto in_pd_ref = dnnl::convolution_forward::primitive_desc(
          eng_, dnnl::prop_kind::forward_inference,
          dnnl::algorithm::convolution_direct,
          dnnl::memory::desc({32, input_channels_, 8, 8},
                             dnnl::memory::data_type::u8,
                             dnnl::memory::format_tag::any),
          in_wei_any, bia_md_,
          dnnl::memory::desc({32, C_, 8, 8}, kIoType,
                             dnnl::memory::format_tag::nhwc),
          {1, 1}, {1, 1}, {1, 1}, input_attr_);
      input_w_md_ = in_pd_ref.weights_desc();

      auto* tmp_in = sycl::malloc_device<int8_t>(wq.size(), q);
      q.memcpy(tmp_in, wq.data(), wq.size()).wait();
      auto in_src_md = dnnl::memory::desc(
          {C_, input_channels_, 3, 3}, dnnl::memory::data_type::s8,
          dnnl::memory::format_tag::oihw);
      auto in_src_mem = dnnl::sycl_interop::make_memory(
          in_src_md, eng_, dnnl::sycl_interop::memory_kind::usm, tmp_in);
      input_w_mem_ = dnnl::memory(input_w_md_, eng_);
      dnnl::reorder(in_src_mem, input_w_mem_)
          .execute(strm_, in_src_mem, input_w_mem_);
      strm_.wait();
      sycl::free(tmp_in, q);

      input_b_ = alloc_f32(input_conv->biases.data(), C_, &m_input_b_);
      input_ws_ = alloc_f32(ws.data(), C_, &m_input_ws_);
      const float src_scale = 1.0f / 255.0f;
      input_src_sc_ = alloc_f32(&src_scale, 1, &m_input_src_sc_);
    }

    // Pre-build plans through the default SYCL minibatch (2*80 = 160) to
    // prevent MCTS JIT stalls.
    for (int b : {1, 4, 8, 16, 32, 64, 96, 128, 160}) {
      getOrCreatePlan(b);
    }
    if (use_esimd_) {
      for (int b : {80, 112, 144}) {
        getOrCreatePlan(b);
      }
    }
  }

  ~Impl() {
    cached_q_.wait();
    for (auto& blk : blocks_) {
      auto freep = [&](auto* p) {
        if (p) sycl::free(p, cached_q_);
      };
      freep(blk.b1);
      freep(blk.b2);
      freep(blk.ws1);
      freep(blk.ws2);
      freep(blk.a1_sc);
      freep(blk.a2_sc);
      freep(blk.a1_zp);
      freep(blk.a2_zp);
      freep(blk.se_w1_t);
      freep(blk.se_b1);
      freep(blk.se_w2_t);
      freep(blk.se_b2);
      freep(blk.e_w1);
      freep(blk.e_w2);
      freep(blk.e_sc1);
      freep(blk.e_bi1);
      freep(blk.e_sc2);
      freep(blk.e_bi2);
    }
    if (input_b_) sycl::free(input_b_, cached_q_);
    if (input_ws_) sycl::free(input_ws_, cached_q_);
    if (input_src_sc_) sycl::free(input_src_sc_, cached_q_);
    if (extra_scratch_) sycl::free(extra_scratch_, cached_q_);
  }

  BatchPlan& getOrCreatePlan(int B) {
    auto it = plans_.find(B);
    if (it != plans_.end()) return it->second;

    BatchPlan plan;
    plan.nhwc_io_md = dnnl::memory::desc({B, C_, 8, 8}, kIoType,
                                         dnnl::memory::format_tag::nhwc);
    if (has_input_conv_) {
      auto in_nhwc_md = dnnl::memory::desc(
          {B, input_channels_, 8, 8}, dnnl::memory::data_type::u8,
          dnnl::memory::format_tag::nhwc);
      auto in_pd = dnnl::convolution_forward::primitive_desc(
          eng_, dnnl::prop_kind::forward_inference,
          dnnl::algorithm::convolution_direct,
          dnnl::memory::desc({B, input_channels_, 8, 8},
                             dnnl::memory::data_type::u8,
                             dnnl::memory::format_tag::any),
          input_w_md_, bia_md_, plan.nhwc_io_md, {1, 1}, {1, 1}, {1, 1},
          input_attr_);
      plan.in_conv = dnnl::convolution_forward(in_pd);
      plan.in_u8_bytes =
          static_cast<size_t>(B) * 64 * static_cast<size_t>(input_channels_);
      plan.in_reord_needed = !(in_pd.src_desc() == in_nhwc_md);
      plan.in_src_bytes =
          plan.in_reord_needed ? in_pd.src_desc().get_size() : 0;
      plan.m_in_u8_nhwc = dnnl::sycl_interop::make_memory(
          in_nhwc_md, eng_, dnnl::sycl_interop::memory_kind::usm,
          DNNL_MEMORY_NONE);
      if (plan.in_reord_needed) {
        plan.m_in_u8_blk = dnnl::sycl_interop::make_memory(
            in_pd.src_desc(), eng_, dnnl::sycl_interop::memory_kind::usm,
            DNNL_MEMORY_NONE);
        plan.in_reord = dnnl::reorder(dnnl::reorder::primitive_desc(
            eng_, in_nhwc_md, eng_, in_pd.src_desc()));
        plan.args_ir[DNNL_ARG_FROM] = plan.m_in_u8_nhwc;
        plan.args_ir[DNNL_ARG_TO] = plan.m_in_u8_blk;
      }
    }
    auto pd1 = dnnl::convolution_forward::primitive_desc(
        eng_, dnnl::prop_kind::forward_inference,
        dnnl::algorithm::convolution_direct,
        dnnl::memory::desc({B, C_, 8, 8}, dnnl::memory::data_type::u8,
                           dnnl::memory::format_tag::any),
        w1_md_, bia_md_,
        dnnl::memory::desc({B, C_, 8, 8}, dnnl::memory::data_type::u8,
                           dnnl::memory::format_tag::any),
        {1, 1}, {1, 1}, {1, 1}, a1_attr_);
    auto pd2 = dnnl::convolution_forward::primitive_desc(
        eng_, dnnl::prop_kind::forward_inference,
        dnnl::algorithm::convolution_direct,
        pd1.dst_desc(), w2_md_, bia_md_, plan.nhwc_io_md,
        {1, 1}, {1, 1}, {1, 1}, a2_attr_);
    auto rpd = dnnl::reorder::primitive_desc(eng_, plan.nhwc_io_md, eng_,
                                             pd1.src_desc(), r_attr_);

    plan.u1_md = pd1.src_desc();
    plan.u2_md = pd1.dst_desc();
    plan.u1_bytes = plan.u1_md.get_size();
    plan.u2_bytes = plan.u2_md.get_size();
    plan.reord_in = dnnl::reorder(rpd);
    plan.conv1 = dnnl::convolution_forward(pd1);
    plan.conv2 = dnnl::convolution_forward(pd2);

    plan.m_buf_a = dnnl::sycl_interop::make_memory(
        plan.nhwc_io_md, eng_, dnnl::sycl_interop::memory_kind::usm,
        DNNL_MEMORY_NONE);
    plan.m_buf_b = dnnl::sycl_interop::make_memory(
        plan.nhwc_io_md, eng_, dnnl::sycl_interop::memory_kind::usm,
        DNNL_MEMORY_NONE);
    if (has_input_conv_) {
      plan.args_in[DNNL_ARG_SRC] =
          plan.in_reord_needed ? plan.m_in_u8_blk : plan.m_in_u8_nhwc;
      plan.args_in[DNNL_ARG_DST] = plan.m_buf_a;
      plan.args_in[DNNL_ARG_WEIGHTS] = input_w_mem_;
      plan.args_in[DNNL_ARG_BIAS] = m_input_b_;
      plan.args_in[DNNL_ARG_ATTR_SCALES | DNNL_ARG_SRC] = m_input_src_sc_;
      plan.args_in[DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS] = m_input_ws_;
    }
    plan.m_u1 = dnnl::sycl_interop::make_memory(
        plan.u1_md, eng_, dnnl::sycl_interop::memory_kind::usm,
        DNNL_MEMORY_NONE);
    plan.m_u2 = dnnl::sycl_interop::make_memory(
        plan.u2_md, eng_, dnnl::sycl_interop::memory_kind::usm,
        DNNL_MEMORY_NONE);

    // Pre-populate constant keys in retained argument maps (zero per-eval map
    // allocations).
    plan.args_r.reserve(4);
    plan.args_r[DNNL_ARG_FROM] = plan.m_buf_a;
    plan.args_r[DNNL_ARG_TO] = plan.m_u1;

    plan.args_c1.reserve(10);
    plan.args_c1[DNNL_ARG_SRC] = plan.m_u1;
    plan.args_c1[DNNL_ARG_DST] = plan.m_u2;

    plan.args_c2.reserve(8);
    plan.args_c2[DNNL_ARG_SRC] = plan.m_u2;
    plan.args_c2[DNNL_ARG_DST] = plan.m_buf_b;

    auto [ins_it, _] = plans_.emplace(B, std::move(plan));
    return ins_it->second;
  }

  static int bucketBatch(int N) {
    if (N <= 1) return 1;
    if (N <= 4) return 4;
    if (N <= 8) return 8;
    if (N <= 16) return 16;
    // Align >=17 to multiples of 32 (matches oneDNN ABcd32a32b tile and hits
    // exact B=160).
    return ((N + 31) / 32) * 32;
  }

  void eval(int N, DataType* output, const DataType* input,
            void* scratch, size_t scratch_size, sycl::queue& sycl_queue) {
    if (sycl_queue != cached_q_) {
      strm_ = dnnl::sycl_interop::make_stream(eng_, sycl_queue);
      cached_q_ = sycl_queue;
    }

    // Hybrid dispatch: route odd 16-multiples above esimd_min_b_ (65..80,
    // 97..112, 129..144, ...) to ESIMD B16xOC32 where oneDNN would pad up to
    // the next multiple of 32, keeping oneDNN on <=64 and exact 32-multiples.
    const bool run_esimd =
        use_esimd_ && (N > esimd_min_b_) && (((N - 1) & 31) < 16);
    const int B16 = (N + 15) / 16;
    const int B_pad = run_esimd ? (B16 * 16) : bucketBatch(N);
    BatchPlan& plan = getOrCreatePlan(B_pad);
    const size_t io_bytes = Align256(static_cast<size_t>(B_pad) * C_ * 64 * sizeof(DataType));
    const size_t esimd_u_bytes =
        run_esimd
            ? Align256(static_cast<size_t>(B16) * 100 * (C_ / 4) * 16 * sizeof(int32_t))
            : 0;
    const size_t u1_bytes = std::max(Align256(plan.u1_bytes), esimd_u_bytes);
    const size_t u2_bytes = std::max(Align256(plan.u2_bytes), esimd_u_bytes);
    const size_t in_u8_bytes = Align256(plan.in_u8_bytes);
    const size_t in_src_bytes = Align256(plan.in_src_bytes);
    const size_t total_needed =
        2 * io_bytes + u1_bytes + u2_bytes + in_u8_bytes + in_src_bytes;

    uint8_t* base_ptr = static_cast<uint8_t*>(scratch);
    if (total_needed > scratch_size) {
      if (total_needed > extra_scratch_size_) {
        if (extra_scratch_) {
          sycl_queue.wait();
          sycl::free(extra_scratch_, sycl_queue);
        }
        extra_scratch_ = sycl::malloc_device(total_needed, sycl_queue);
        extra_scratch_size_ = total_needed;
      }
      base_ptr = static_cast<uint8_t*>(extra_scratch_);
    }

    auto* buf_a = reinterpret_cast<DataType*>(base_ptr);
    auto* buf_b = reinterpret_cast<DataType*>(base_ptr + io_bytes);
    uint8_t* u1_ptr = base_ptr + 2 * io_bytes;
    uint8_t* u2_ptr = u1_ptr + u1_bytes;
    uint8_t* in_u8_ptr = u2_ptr + u2_bytes;
    uint8_t* in_src_ptr = in_u8_ptr + in_u8_bytes;

    plan.m_buf_a.set_data_handle(buf_a);
    plan.m_buf_b.set_data_handle(buf_b);
    plan.m_u1.set_data_handle(u1_ptr);
    plan.m_u2.set_data_handle(u2_ptr);

    if (has_input_conv_) {
      plan.m_in_u8_nhwc.set_data_handle(in_u8_ptr);
      if (plan.in_reord_needed) {
        plan.m_in_u8_blk.set_data_handle(in_src_ptr);
      }
      const int cin = input_channels_;
      const float p109 = plane109_scale_;
      sycl_queue.parallel_for(
          sycl::range<1>(static_cast<size_t>(B_pad) * 64 * cin),
          [=](sycl::id<1> idx) {
            const size_t i = idx[0];
            const size_t b = i / (64 * cin);
            const size_t rem = i % (64 * cin);
            const size_t sq = rem / cin;
            const size_t c = rem % cin;
            float v = 0.0f;
            if (b < static_cast<size_t>(N)) {
              v = static_cast<float>(input[b * 64 * cin + c * 64 + sq]);
              if (c == 109) v *= p109;
              int q = static_cast<int>(sycl::round(v * 255.0f));
              q = sycl::clamp(q, 0, 255);
              in_u8_ptr[i] = static_cast<uint8_t>(q);
            } else {
              in_u8_ptr[i] = 0;
            }
          });
      if (plan.in_reord_needed) {
        plan.args_ir[DNNL_ARG_FROM] = plan.m_in_u8_nhwc;
        plan.args_ir[DNNL_ARG_TO] = plan.m_in_u8_blk;
        plan.in_reord.execute(strm_, plan.args_ir);
        plan.args_in[DNNL_ARG_SRC] = plan.m_in_u8_blk;
      } else {
        plan.args_in[DNNL_ARG_SRC] = plan.m_in_u8_nhwc;
      }
      plan.args_in[DNNL_ARG_DST] = plan.m_buf_a;
      plan.in_conv.execute(strm_, plan.args_in);
    } else {
      // 1. Convert InputConv output NCHW -> NHWC once at tower entry
      // (zero-pad N..B_pad).
      transposeNCHWtoNHWC_Int8Tower(buf_a, input, N, B_pad, C_, sycl_queue);
    }

    // 2. Execute all INT8 residual blocks in NHWC.
    if (run_esimd) {
      auto* esimd_u1 = reinterpret_cast<int32_t*>(u1_ptr);
      auto* esimd_u2 = reinterpret_cast<int32_t*>(u2_ptr);
      if (!blocks_.empty()) {
        esimd_dp4a::launchQuantizeNhwcToB16<DataType>(
            esimd_u1, buf_a, N, C_, blocks_[0].inv_a1, blocks_[0].zp1,
            blocks_[0].pad1, sycl_queue);
      }
      for (size_t bi = 0; bi < blocks_.size(); ++bi) {
        const auto& blk = blocks_[bi];
        if (C_ == 128) {
          if (act_ == ACTIVATION_RELU) {
            esimd_dp4a::launchConv1RequantB16<128, ACTIVATION_RELU>(
                sycl_queue, B16, esimd_u1, blk.e_w1, blk.e_sc1, blk.e_bi1,
                blk.inv_a2, blk.zp2, blk.pad2, esimd_u2);
          } else {
            esimd_dp4a::launchConv1RequantB16<128, ACTIVATION_MISH>(
                sycl_queue, B16, esimd_u1, blk.e_w1, blk.e_sc1, blk.e_bi1,
                blk.inv_a2, blk.zp2, blk.pad2, esimd_u2);
          }
          esimd_dp4a::launchConv2NhwcB16<128, DataType>(
              sycl_queue, N, B16, esimd_u2, blk.e_w2, blk.e_sc2, blk.e_bi2,
              buf_b);
        } else {
          if (act_ == ACTIVATION_RELU) {
            esimd_dp4a::launchConv1RequantB16<192, ACTIVATION_RELU>(
                sycl_queue, B16, esimd_u1, blk.e_w1, blk.e_sc1, blk.e_bi1,
                blk.inv_a2, blk.zp2, blk.pad2, esimd_u2);
          } else {
            esimd_dp4a::launchConv1RequantB16<192, ACTIVATION_MISH>(
                sycl_queue, B16, esimd_u1, blk.e_w1, blk.e_sc1, blk.e_bi1,
                blk.inv_a2, blk.zp2, blk.pad2, esimd_u2);
          }
          esimd_dp4a::launchConv2NhwcB16<192, DataType>(
              sycl_queue, N, B16, esimd_u2, blk.e_w2, blk.e_sc2, blk.e_bi2,
              buf_b);
        }

        const bool has_next = (bi + 1 < blocks_.size());
        const Block* next_blk = has_next ? &blocks_[bi + 1] : nullptr;
        if (blk.has_se) {
          fusedSE_SkipAct_NHWC(
              buf_a, buf_a, buf_b, blk.se_w1_t, blk.se_b1, blk.se_w2_t,
              blk.se_b2, N, C_, blk.se_k, act_, sycl_queue);
        } else {
          addSkipAct_NHWC(buf_a, buf_a, buf_b, N * 64 * C_, act_, sycl_queue);
        }
        if (has_next) {
          esimd_dp4a::launchQuantizeNhwcToB16<DataType>(
              esimd_u1, buf_a, N, C_, next_blk->inv_a1, next_blk->zp1,
              next_blk->pad1, sycl_queue);
        }
      }
      transposeNHWCtoNCHW_Int8Tower(output, buf_a, N, C_, sycl_queue);
      return;
    }

    for (const auto& blk : blocks_) {
      plan.args_r[DNNL_ARG_ATTR_SCALES | DNNL_ARG_DST] = blk.m_a1_sc;
      if (use_zp_) {
        plan.args_r[DNNL_ARG_ATTR_ZERO_POINTS | DNNL_ARG_DST] = blk.m_a1_zp;
      }
      plan.reord_in.execute(strm_, plan.args_r);

      plan.args_c1[DNNL_ARG_WEIGHTS] = blk.w1_mem;
      plan.args_c1[DNNL_ARG_BIAS] = blk.m_b1;
      plan.args_c1[DNNL_ARG_ATTR_SCALES | DNNL_ARG_SRC] = blk.m_a1_sc;
      plan.args_c1[DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS] = blk.m_ws1;
      plan.args_c1[DNNL_ARG_ATTR_SCALES | DNNL_ARG_DST] = blk.m_a2_sc;
      if (use_zp_) {
        plan.args_c1[DNNL_ARG_ATTR_ZERO_POINTS | DNNL_ARG_SRC] = blk.m_a1_zp;
        plan.args_c1[DNNL_ARG_ATTR_ZERO_POINTS | DNNL_ARG_DST] = blk.m_a2_zp;
      }
      plan.conv1.execute(strm_, plan.args_c1);

      plan.args_c2[DNNL_ARG_WEIGHTS] = blk.w2_mem;
      plan.args_c2[DNNL_ARG_BIAS] = blk.m_b2;
      plan.args_c2[DNNL_ARG_ATTR_SCALES | DNNL_ARG_SRC] = blk.m_a2_sc;
      plan.args_c2[DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS] = blk.m_ws2;
      if (use_zp_) {
        plan.args_c2[DNNL_ARG_ATTR_ZERO_POINTS | DNNL_ARG_SRC] = blk.m_a2_zp;
      }
      plan.conv2.execute(strm_, plan.args_c2);

      if (blk.has_se) {
        fusedSE_SkipAct_NHWC(buf_a, buf_a, buf_b, blk.se_w1_t, blk.se_b1,
                             blk.se_w2_t, blk.se_b2, N, C_, blk.se_k, act_,
                             sycl_queue);
      } else {
        addSkipAct_NHWC(buf_a, buf_a, buf_b, N * 64 * C_, act_, sycl_queue);
      }
    }

    // 3. Convert tower output NHWC -> NCHW once for Policy/Value/MLH heads.
    transposeNHWCtoNCHW_Int8Tower(output, buf_a, N, C_, sycl_queue);
  }
};

template <typename DataType>
Int8ResidualTower<DataType>::Int8ResidualTower(
    BaseLayer<DataType>* ip,
    const std::vector<MultiHeadWeights::Residual>& residuals, int num_filters,
    ActivationFunction act, sycl::queue& sycl_queue,
    const BaseWeights::ConvBlock* input_conv, float plane109_scale,
    bool use_esimd_dp4a)
    : BaseLayer<DataType>(num_filters, 8, 8, ip, false, sycl_queue),
      impl_(std::make_unique<Impl>(residuals, num_filters, act, sycl_queue,
                                   input_conv, plane109_scale,
                                   use_esimd_dp4a)) {}

template <typename DataType>
Int8ResidualTower<DataType>::~Int8ResidualTower() = default;

template <typename DataType>
void Int8ResidualTower<DataType>::Eval(int N, DataType* output,
                                       const DataType* input,
                                       const DataType* /*input2*/,
                                       void* scratch, size_t scratch_size,
                                       sycl::queue& sycl_queue,
                                       DataType***) {
  impl_->eval(N, output, input, scratch, scratch_size, sycl_queue);
}

template class Int8ResidualTower<sycl::half>;
template class Int8ResidualTower<float>;

// Stage 6B-2: F(2x2,3x3) dynamic INT8 Winograd residual tower.
template <typename DataType>
struct Int8WinogradF2Tower<DataType>::Impl {
  struct Block {
    int8_t* U1 = nullptr;
    int8_t* U2 = nullptr;
    float* ws1 = nullptr;
    float* ws2 = nullptr;
    float* b1 = nullptr;
    float* b2 = nullptr;
    bool has_se = false;
    int se_k = 0;
    DataType* se_w1 = nullptr;
    DataType* se_b1 = nullptr;
    DataType* se_w2 = nullptr;
    DataType* se_b2 = nullptr;
  };

  sycl::queue cached_q_;
  int C_;
  ActivationFunction act_;
  std::vector<Block> blocks_;
  void* extra_ = nullptr;
  size_t extra_size_ = 0;

  Impl(const std::vector<MultiHeadWeights::Residual>& residuals,
       int num_filters, ActivationFunction act, sycl::queue& q)
      : cached_q_(q), C_(num_filters), act_(act) {
    if (act_ != ACTIVATION_RELU && act_ != ACTIVATION_MISH) {
      throw Exception("Unsupported activation for Winograd F2 INT8 tower.");
    }
    blocks_.reserve(residuals.size());
    for (const auto& res : residuals) {
      if (!res.conv1.winograd_f2 || !res.conv2.winograd_f2 ||
          !res.conv1.has_int8 || !res.conv2.has_int8) {
        throw Exception(
            "Int8WinogradF2Tower requires winograd_f2 INT8 on all blocks.");
      }
      const size_t u_elems = static_cast<size_t>(16) * C_ * C_;
      const size_t ws_elems = static_cast<size_t>(16) * C_;
      if (res.conv1.weights_i8.size() != u_elems ||
          res.conv2.weights_i8.size() != u_elems ||
          res.conv1.w_scales.size() != ws_elems ||
          res.conv2.w_scales.size() != ws_elems ||
          res.conv1.biases.size() != static_cast<size_t>(C_) ||
          res.conv2.biases.size() != static_cast<size_t>(C_)) {
        throw Exception("Invalid Winograd F2 INT8 weight dimensions.");
      }
      Block blk;
      auto upload_s8 = [&](const std::vector<int8_t>& src) {
        int8_t* p = sycl::malloc_device<int8_t>(src.size(), q);
        q.memcpy(p, src.data(), src.size()).wait();
        return p;
      };
      auto upload_f = [&](const std::vector<float>& src) {
        float* p = sycl::malloc_device<float>(src.size(), q);
        q.memcpy(p, src.data(), src.size() * sizeof(float)).wait();
        return p;
      };
      blk.U1 = upload_s8(res.conv1.weights_i8);
      blk.U2 = upload_s8(res.conv2.weights_i8);
      blk.ws1 = upload_f(res.conv1.w_scales);
      blk.ws2 = upload_f(res.conv2.w_scales);
      blk.b1 = upload_f(res.conv1.biases);
      blk.b2 = upload_f(res.conv2.biases);
      blk.has_se = res.has_se;
      if (blk.has_se) {
        blk.se_k = static_cast<int>(res.se.b1.size());
        auto upload_dt = [&](const std::vector<float>& src) {
          DataType* p =
              sycl::malloc_device<DataType>(src.size(), q);
          // Convert via scratch-less kernel (copyTypeConverted needs queue).
          // Upload as float staging then convert on device.
          float* tmp = sycl::malloc_device<float>(src.size(), q);
          q.memcpy(tmp, src.data(), src.size() * sizeof(float)).wait();
          copyTypeConverted(p, tmp, static_cast<int>(src.size()), q);
          q.wait();
          sycl::free(tmp, q);
          return p;
        };
        blk.se_w1 = upload_dt(res.se.w1);
        blk.se_b1 = upload_dt(res.se.b1);
        blk.se_w2 = upload_dt(res.se.w2);
        blk.se_b2 = upload_dt(res.se.b2);
      }
      blocks_.push_back(blk);
    }
    // Keep the FP32 fallback valid message for parity with DirectML staging.
    CERR << "Using SYCL W8A8 Winograd F(2x2,3x3) dynamic INT8 residual tower ("
         << blocks_.size() << " blocks, "
         << (act_ == ACTIVATION_MISH ? "Mish" : "ReLU") << ").";
  }

  ~Impl() {
    cached_q_.wait();
    for (auto& blk : blocks_) {
      if (blk.U1) sycl::free(blk.U1, cached_q_);
      if (blk.U2) sycl::free(blk.U2, cached_q_);
      if (blk.ws1) sycl::free(blk.ws1, cached_q_);
      if (blk.ws2) sycl::free(blk.ws2, cached_q_);
      if (blk.b1) sycl::free(blk.b1, cached_q_);
      if (blk.b2) sycl::free(blk.b2, cached_q_);
      if (blk.se_w1) sycl::free(blk.se_w1, cached_q_);
      if (blk.se_b1) sycl::free(blk.se_b1, cached_q_);
      if (blk.se_w2) sycl::free(blk.se_w2, cached_q_);
      if (blk.se_b2) sycl::free(blk.se_b2, cached_q_);
    }
    if (extra_) sycl::free(extra_, cached_q_);
  }

  void eval(int N, DataType* output, const DataType* input, void* scratch,
            size_t scratch_size, sycl::queue& sycl_queue) {
    if (N <= 0) return;
    if (sycl_queue != cached_q_) cached_q_ = sycl_queue;
    const int C = C_;
    const int rows = N * 16;
    const size_t dt_sz = sizeof(DataType);
    const size_t tmp_elems = static_cast<size_t>(N) * C * 64;
    const size_t tmp_bytes = tmp_elems * dt_sz;
    const size_t vq_bytes = static_cast<size_t>(16) * rows * C;
    const size_t sc_bytes = static_cast<size_t>(rows) * 16 * sizeof(float);
    const size_t m_bytes =
        static_cast<size_t>(16) * rows * C * sizeof(int32_t);
    const size_t need =
        2 * tmp_bytes + vq_bytes + sc_bytes + m_bytes;
    uint8_t* base = static_cast<uint8_t*>(scratch);
    if (need > scratch_size) {
      if (need > extra_size_) {
        if (extra_) {
          sycl_queue.wait();
          sycl::free(extra_, sycl_queue);
        }
        extra_ = sycl::malloc_device(need, sycl_queue);
        extra_size_ = need;
      }
      base = static_cast<uint8_t*>(extra_);
    }
    auto* tmp1 = reinterpret_cast<DataType*>(base);
    auto* tmp2 = reinterpret_cast<DataType*>(base + tmp_bytes);
    auto* vq = reinterpret_cast<int8_t*>(base + 2 * tmp_bytes);
    auto* rsc = reinterpret_cast<float*>(base + 2 * tmp_bytes + vq_bytes);
    auto* mm = reinterpret_cast<int32_t*>(base + 2 * tmp_bytes + vq_bytes +
                                          sc_bytes);
    // Stage 6C profiling: LC0_SYCL_WINO_PROFILE=1 prints per-pass ms.
    const bool do_profile = (std::getenv("LC0_SYCL_WINO_PROFILE") != nullptr);
    double t1_ms = 0.0, t2_ms = 0.0, t3_ms = 0.0;
    auto now = []() {
      return std::chrono::steady_clock::now();
    };
    // In-place tower: cur starts at input (== output buffer on entry).
    // Each block reads cur (skip) and writes back into cur via tail.
    // tmp1/tmp2 hold conv intermediates; vq/rsc/mm are reused per conv.
    const DataType* cur_in = input;
    DataType* cur_out = output;
    // If input != output (should not happen for tower, but handle), copy.
    // The network calls the tower in-place (output==input==tensor_mem[2]),
    // so cur_in == cur_out initially.
    for (size_t bi = 0; bi < blocks_.size(); ++bi) {
      const Block& blk = blocks_[bi];
      const DataType* block_in =
          (bi == 0) ? cur_in : static_cast<const DataType*>(cur_out);
      // Conv1: block_in -> tmp1 (with act).
      // Stage 6C: coalesced Pass 1 (single 4x4 load, 16 reductions).
      // Pass 2 stays oneMKL gemm_batch (fused single-dispatch GEMM tested
      // 2.9x slower at N=1, see report); Pass 3 unchanged.
      if (do_profile) sycl_queue.wait();
      auto s0 = now();
      WinogradF2TransformQuantize(vq, rsc, block_in, N, C, sycl_queue);
      if (do_profile) {
        sycl_queue.wait();
        t1_ms += std::chrono::duration<double, std::milli>(now() - s0).count();
        s0 = now();
      }
      {
        const int64_t m = C, n = rows, k = C;
        oneapi::mkl::blas::column_major::gemm_batch(
            sycl_queue, oneapi::mkl::transpose::trans,
            oneapi::mkl::transpose::nontrans, m, n, k, 1.0f, blk.U1, k,
            k * m, vq, k, k * n, 0.0f, mm, m, m * n, 16);
      }
      if (do_profile) {
        sycl_queue.wait();
        t2_ms += std::chrono::duration<double, std::milli>(now() - s0).count();
        s0 = now();
      }
      WinogradF2InverseDequant(N, C, tmp1, mm, rsc, blk.ws1, blk.b1, act_,
                               sycl_queue);
      if (do_profile) {
        sycl_queue.wait();
        t3_ms += std::chrono::duration<double, std::milli>(now() - s0).count();
      }
      // Conv2: tmp1 -> tmp2 (bias-only, tail handles act/skip/SE).
      if (do_profile) sycl_queue.wait();
      s0 = now();
      WinogradF2TransformQuantize(vq, rsc, tmp1, N, C, sycl_queue);
      if (do_profile) {
        sycl_queue.wait();
        t1_ms += std::chrono::duration<double, std::milli>(now() - s0).count();
        s0 = now();
      }
      {
        const int64_t m = C, n = rows, k = C;
        oneapi::mkl::blas::column_major::gemm_batch(
            sycl_queue, oneapi::mkl::transpose::trans,
            oneapi::mkl::transpose::nontrans, m, n, k, 1.0f, blk.U2, k,
            k * m, vq, k, k * n, 0.0f, mm, m, m * n, 16);
      }
      if (do_profile) {
        sycl_queue.wait();
        t2_ms += std::chrono::duration<double, std::milli>(now() - s0).count();
        s0 = now();
      }
      WinogradF2InverseDequant(N, C, tmp2, mm, rsc, blk.ws2, blk.b2,
                               ACTIVATION_NONE, sycl_queue);
      if (do_profile) {
        sycl_queue.wait();
        t3_ms += std::chrono::duration<double, std::milli>(now() - s0).count();
      }
      // Tail: tmp2 (conv2 bias-only) + skip (block_in) -> cur_out (+SE+act).
      if (blk.has_se) {
        // SE tail in NCHW via existing FP32 kernels + small GEMMs.
        // avg [N,C] -> fc1 [N,se_k] (act) -> fc2 [N,2*C] -> globalScale.
        const int se_k = blk.se_k;
        // Reuse tmp1 as avg/fc scratch? Need N*C + N*se_k + N*2*C floats.
        // Carve from vq/mm region (large enough) as DataType scratch.
        // Simplest: use tmp1 (N*C*64) as scratch for SE vectors (needs at
        // most N*(C+se_k+2*C) <= N*C*64 for C>=3). Safe.
        DataType* se_scratch = tmp1;
        // avg: [N,C]
        DataType* avg = se_scratch;
        globalAvgPool(N, C, avg, tmp2, (DataType*)nullptr, false, sycl_queue);
        // fc1: [N,C] * [C,se_k] -> [N,se_k]
        DataType* fc1 = avg + static_cast<size_t>(N) * C;
        {
          const float alpha = 1.0f, beta = 0.0f;
          oneapi::mkl::blas::column_major::gemm(
              sycl_queue, oneapi::mkl::transpose::trans,
              oneapi::mkl::transpose::nontrans, se_k, N, C, alpha, blk.se_w1,
              C, avg, C, beta, fc1, se_k);
        }
        addVectors(fc1, blk.se_b1, fc1, N * se_k, se_k, N * se_k, act_,
                   sycl_queue);
        DataType* fc2 = fc1 + static_cast<size_t>(N) * se_k;
        {
          const float alpha = 1.0f, beta = 0.0f;
          oneapi::mkl::blas::column_major::gemm(
              sycl_queue, oneapi::mkl::transpose::trans,
              oneapi::mkl::transpose::nontrans, 2 * C, N, se_k, alpha,
              blk.se_w2, se_k, fc1, se_k, beta, fc2, 2 * C);
        }
        addVectors(fc2, blk.se_b2, fc2, N * 2 * C, 2 * C, N * 2 * C,
                   ACTIVATION_NONE, sycl_queue);
        // globalScale expects output initially holding skip.
        // Copy skip (block_in) into cur_out first (if different).
        if (cur_out != block_in) {
          sycl_queue.memcpy(cur_out, block_in, tmp_bytes).wait();
        } else if (bi != 0 || cur_out != input) {
          // In-place: cur_out already holds skip (block_in == cur_out).
        } else {
          // First block in-place: cur_out == block_in already.
        }
        globalScale(N, C, cur_out, tmp2, fc2, (DataType*)nullptr, false, act_,
                    sycl_queue);
      } else {
        // No SE: out = tmp2 + skip + act.
        addVectors(cur_out, tmp2, const_cast<DataType*>(block_in),
                   static_cast<int>(tmp_elems), static_cast<int>(tmp_elems),
                   static_cast<int>(tmp_elems), act_, sycl_queue);
      }
      // Next block reads cur_out.
      cur_in = cur_out;
    }
    if (do_profile) {
      sycl_queue.wait();
      const size_t nconv = blocks_.size() * 2u;
      CERR << "WinoF2 profile N=" << N << " C=" << C << " blocks="
           << blocks_.size() << " Pass1=" << t1_ms << "ms ("
           << (nconv ? t1_ms / nconv : 0.0) << "ms/conv) Pass2=" << t2_ms
           << "ms (" << (nconv ? t2_ms / nconv : 0.0)
           << "ms/conv) Pass3=" << t3_ms << "ms ("
           << (nconv ? t3_ms / nconv : 0.0) << "ms/conv).";
    }
  }
};

template <typename DataType>
Int8WinogradF2Tower<DataType>::Int8WinogradF2Tower(
    BaseLayer<DataType>* ip,
    const std::vector<MultiHeadWeights::Residual>& residuals, int num_filters,
    ActivationFunction act, sycl::queue& sycl_queue)
    : BaseLayer<DataType>(num_filters, 8, 8, ip, false, sycl_queue),
      impl_(std::make_unique<Impl>(residuals, num_filters, act, sycl_queue)) {}

template <typename DataType>
Int8WinogradF2Tower<DataType>::~Int8WinogradF2Tower() = default;

template <typename DataType>
void Int8WinogradF2Tower<DataType>::Eval(int N, DataType* output,
                                        const DataType* input,
                                        const DataType* /*input2*/,
                                        void* scratch, size_t scratch_size,
                                        sycl::queue& sycl_queue,
                                        DataType***) {
  impl_->eval(N, output, input, scratch, scratch_size, sycl_queue);
}

template class Int8WinogradF2Tower<sycl::half>;
template class Int8WinogradF2Tower<float>;
#endif

#ifdef USE_CUBLAS
// Misc error handling stuff.
const char* CublasGetErrorString(int status) {
  switch (status) {
    case 0:
      return "CUBLAS_STATUS_SUCCESS";
    case 1:
      return "CUBLAS_STATUS_NOT_INITIALIZED";
    case 3:
      return "CUBLAS_STATUS_ALLOC_FAILED";
    case 7:
      return "CUBLAS_STATUS_INVALID_VALUE";
    case 8:
      return "CUBLAS_STATUS_ARCH_MISMATCH";
    case 11:
      return "CUBLAS_STATUS_MAPPING_ERROR";
    case 13:
      return "CUBLAS_STATUS_EXECUTION_FAILED";
    case 14:
      return "CUBLAS_STATUS_INTERNAL_ERROR";
    case 15:
      return "CUBLAS_STATUS_NOT_SUPPORTED";
    case 16:
      return "CUBLAS_STATUS_LICENSE_ERROR";
  }
  return "unknown cublas error";
}

void CublasError(int status, const char* file, const int& line) {
  if (status != 0) {
    char message[128];
    sprintf(message, "CUBLAS error: %s (%s:%d) ", CublasGetErrorString(status),
            file, line);
    throw Exception(message);
  }
}
#endif


#ifdef USE_SYCL_DNNL
template <typename DataType>
Int8ConvPolicy<DataType>::Int8ConvPolicy(
    BaseLayer<DataType>* ip, const BaseWeights::ConvBlock& block,
    ActivationFunction act, int max_batch_size, sycl::queue& sycl_queue,
    void* scratch)
    : BaseLayer<DataType>(static_cast<int>(block.w_scales.size()), 8, 8,
                         ip, sycl_queue),
      act_(act),
      max_batch_(max_batch_size) {
  // K from per-output weight scales (biasless convs have empty biases).
  const int K = static_cast<int>(block.w_scales.size());
  const int C = static_cast<int>(block.weights_i8.size() / K / 9);
  auto upload_s8 = [&](const std::vector<int8_t>& src) -> int8_t* {
    int8_t* ptr = sycl::malloc_device<int8_t>(src.size(), sycl_queue_);
    sycl_queue_.memcpy(ptr, src.data(), src.size()).wait();
    return ptr;
  };
  auto upload_f = [&](const std::vector<float>& src) -> float* {
    float* ptr = sycl::malloc_device<float>(src.size(), sycl_queue_);
    sycl_queue_.memcpy(ptr, src.data(), src.size() * sizeof(float)).wait();
    return ptr;
  };
  w_s8_ = upload_s8(block.weights_i8);
  w_scales_ = upload_f(block.w_scales);
  {
    std::vector<float> comb(block.w_scales.size());
    for (size_t i = 0; i < comb.size(); ++i)
      comb[i] = block.w_scales[i] * block.act_scale;
    comb_scales_ = upload_f(comb);
  }
  inv_act_scale_ = block.act_scale > 0.0f ? 1.0f / block.act_scale : 0.0f;
  act_zp_ = block.act_zp;
  dynamic_act_ = block.dynamic_act;
  if (block.biases.empty()) {
    std::vector<float> zero_b(static_cast<size_t>(K), 0.0f);
    allocAndUpload<DataType>(&bias_, zero_b, scratch, sycl_queue_);
  } else {
    allocAndUpload<DataType>(&bias_, block.biases, scratch, sycl_queue_);
  }
  const size_t rows = static_cast<size_t>(max_batch_) * 64;
  const size_t cols = static_cast<size_t>(C) * 9;
  col_buf_ = sycl::malloc_device<uint8_t>(rows * cols, sycl_queue_);
  s32_buf_ = sycl::malloc_device<int32_t>(rows * static_cast<size_t>(K), sycl_queue_);
  zero_ = sycl::malloc_device<int32_t>(1, sycl_queue_);
  sycl_queue_.memset(zero_, 0, sizeof(int32_t)).wait();
  row_scales_ = sycl::malloc_device<float>(rows, sycl_queue_);
  row_zps_ = sycl::malloc_device<float>(rows, sycl_queue_);
  // Per-output zp-correction factor w_scale*w_sum for the asymmetric path.
  {
    std::vector<float> wsum(static_cast<size_t>(K), 0.0f);
    for (int k = 0; k < K; ++k) {
      int64_t acc = 0;
      const int8_t* wrow =
          block.weights_i8.data() + static_cast<size_t>(k) * cols;
      for (size_t j = 0; j < cols; ++j) acc += wrow[j];
      wsum[static_cast<size_t>(k)] =
          block.w_scales[static_cast<size_t>(k)] * static_cast<float>(acc);
    }
    wsum_scaled_ = upload_f(wsum);
  }
}

template <typename DataType>
Int8ConvPolicy<DataType>::~Int8ConvPolicy() {
  sycl::free(w_s8_, sycl_queue_);
  sycl::free(w_scales_, sycl_queue_);
  sycl::free(comb_scales_, sycl_queue_);
  sycl::free(bias_, sycl_queue_);
  sycl::free(col_buf_, sycl_queue_);
  sycl::free(s32_buf_, sycl_queue_);
  sycl::free(zero_, sycl_queue_);
  sycl::free(row_scales_, sycl_queue_);
  sycl::free(row_zps_, sycl_queue_);
  sycl::free(wsum_scaled_, sycl_queue_);
}

template <typename DataType>
void Int8ConvPolicy<DataType>::Eval(
    int N, DataType* output, const DataType* input, const DataType*,
    void*, size_t, sycl::queue& sycl_queue, DataType***) {
  const int K = this->C;
  // Derive C from im2col cols (K known, weights layout [K, C*9]).
  // w_s8_ size = K*C*9; C = size/K/9. We stored C via row cols? Recompute:
  // col_buf rows=N*64, cols=C*9. Use output dims: K=this->C, input C from ip.
  const int inC = this->input_->GetC();
  const int rows = N * 64;
  const int kCols = inC * 9;
  im2colNCHW3x3(col_buf_, row_scales_, row_zps_, input, N, inC,
                dynamic_act_ ? 128 : static_cast<int>(act_zp_),
                dynamic_act_ ? 0.0f : inv_act_scale_, dynamic_act_,
                sycl_queue);
  const int num_outputs = K;
  if (dynamic_act_) {
    // Asymmetric activations stored raw 0..255; zp correction folds into
    // dequant: out=acc*row_scale*w_scale-row_zp*wsum_scaled+bias.
    oneapi::mkl::blas::column_major::gemm_bias(
        sycl_queue, transpose_type_transpose, transpose_type_notranspose,
        oneapi::mkl::offset::fix, num_outputs, rows, kCols, 1.0f, w_s8_,
        kCols, int8_t(0), col_buf_, kCols, int8_t(0), 0.0f, s32_buf_,
        num_outputs, zero_);
    // Dequant to NCHW [N,K,8,8] via row-major [rows,K] then transpose? Our
    // dequant writes row-major [rows,K] which matches NCHW flattened [N,K,8,8]
    // with rows=N*64 (HW-major)? NCHW flatten is [N,K,8,8] = rows N*K? Hmm.
    // For policy convs, output layout expected NCHW [N,K,8,8] by downstream
    // policymap (which handles layout). Our GEMM output [rows=K?]. To keep
    // 100% GPU and correct, dequant to temp then transpose? Simplify: dequant
    // row-major [rows,K] where rows=N*64, then reinterpret as [N,K,8,8] via
    // existing convert? For 8x8, row r=n*64+hw, col=k -> out[n,k,h,w].
    // dequantRowScaled writes [rows,K] row-major, which is [N*64,K]. Transpose
    // to [N,K,8,8] NCHW: out[n*K*64 + k*64 + hw] = tmp[(n*64+hw)*K + k].
    // Do fused dequant+transpose here via custom kernel? For now, dequant to
    // temp NCHW via dequantRowScaled into output as [rows,K] then rely on
    // downstream policymap layout handling? PolicyMap expects specific layout.
    // To avoid layout bugs, dequant directly to output as NCHW using index
    // math: out[n,k,h,w] = acc*row_scale[n*64+hw]*w_scale[k]+bias[k]. Implement
    // inline here (100% GPU).
    {
      auto* s32_p = s32_buf_;
      auto* rscales_p = row_scales_;
      auto* rzps_p = row_zps_;
      auto* wsc_p = w_scales_;
      auto* wsum_p = wsum_scaled_;
      auto* out_p = output;
      sycl_queue.parallel_for(
          sycl::range<1>(static_cast<size_t>(rows) * num_outputs),
          [=](sycl::id<1> idx) {
            const int tid = static_cast<int>(idx[0]);
            const int r = tid / num_outputs;
            const int k = tid - r * num_outputs;
            const int n = r / 64;
            const int hw = r - n * 64;
            const int h = hw / 8;
            const int w = hw - h * 8;
            float v = rscales_p[r] * (static_cast<float>(s32_p[tid]) *
                                          wsc_p[k] -
                                      rzps_p[r] * wsum_p[k]);
            // bias added via addBias below (to reuse act handling).
            out_p[static_cast<size_t>(n) * num_outputs * 64 +
                  static_cast<size_t>(k) * 64 + h * 8 + w] =
                static_cast<DataType>(v);
          });
    }
  } else {
    oneapi::mkl::blas::column_major::gemm_bias(
        sycl_queue, transpose_type_transpose, transpose_type_notranspose,
        oneapi::mkl::offset::fix, num_outputs, rows, kCols, 1.0f, w_s8_,
        kCols, int8_t(0), col_buf_, kCols, static_cast<int8_t>(act_zp_), 0.0f,
        s32_buf_, num_outputs, zero_);
    {
      auto* s32_p = s32_buf_;
      auto* csc_p = comb_scales_;
      auto* out_p = output;
      sycl_queue.parallel_for(
          sycl::range<1>(static_cast<size_t>(rows) * num_outputs),
          [=](sycl::id<1> idx) {
            const int tid = static_cast<int>(idx[0]);
            const int r = tid / num_outputs;
            const int k = tid - r * num_outputs;
            const int n = r / 64;
            const int hw = r - n * 64;
            const int h = hw / 8;
            const int w = hw - h * 8;
            float v = static_cast<float>(s32_p[tid]) * csc_p[k];
            out_p[static_cast<size_t>(n) * num_outputs * 64 +
                  static_cast<size_t>(k) * 64 + h * 8 + w] =
                static_cast<DataType>(v);
          });
    }
  }
  // Bias + activation (existing FP kernel, 100% GPU).
  addBias_NCHW(output, output, bias_, N, num_outputs, 8, 8, act_, sycl_queue);
}

template class Int8ConvPolicy<sycl::half>;
template class Int8ConvPolicy<float>;
#endif

}  // namespace sycldnn_backend
}  // namespace lczero
