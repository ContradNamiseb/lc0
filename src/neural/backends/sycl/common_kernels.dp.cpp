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
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <limits>

#include <sycl/sycl.hpp>
#include "neural/backends/shared/activation.h"
#include "neural/tables/attention_policy_map.h"
#include "sycl_common.h"
#include "winograd_helper.h"
#if defined(__INTEL_LLVM_COMPILER) && !defined(USE_CUBLAS) && \
    !defined(USE_HIPBLAS)
#include "esimd_sage_attn.h"
#endif
#include <cmath>

namespace lczero {
namespace sycldnn_backend {
namespace {
constexpr int kInputPlanes = 112;
}  // namespace

/////////////////////////////////////////////////////////////////////////////
//          Simple CUDA kernels used by certain layers                     //
/////////////////////////////////////////////////////////////////////////////

template <typename T>
void addVectors_kernel(T* c, T* a, T* b, int size, int asize,
                                  int bsize, ActivationFunction activation,
                                  const sycl::nd_item<3> &item_ct1) {
  int i = item_ct1.get_local_id(2) +
          item_ct1.get_local_range(2) * item_ct1.get_group(2);
  if (i < size) {
    float aVal = 0;
    float bVal = 0;
    if (a) aVal = (float)(a[i % asize]);
    if (b) bVal = (float)(b[i % bsize]);

    float cVal = aVal + bVal;

    cVal = activate(cVal, activation);

    c[i] = (T)cVal;
  }
}

// Adds two vectors (possibly of different sizes), also do optional relu
// activation.
template <typename T>
void addVectors(T* c, T* a, T* b, int size, int asize, int bsize,
                ActivationFunction activation, sycl::queue &sycl_queue) {
  const int kBlockSize = 256;
  int blocks = DivUp(size, kBlockSize);

  sycl_queue.parallel_for(
      sycl::nd_range<3>(
          sycl::range<3>(1, 1, blocks) * sycl::range<3>(1, 1, kBlockSize),
          sycl::range<3>(1, 1, kBlockSize)),
      [=](sycl::nd_item<3> item_ct1) {
        addVectors_kernel(c, a, b, size, asize, bsize, activation, item_ct1);
      });
}

template <typename T>
void addVectorsHNC_NHC_kernel(T* a, T* b, int N, int H, int C,
                              const sycl::nd_item<3> &item_ct1) {
  int i = item_ct1.get_local_id(2) +
          item_ct1.get_local_range(2) * item_ct1.get_group(2);
  if (i < N * H * C) {
    int orig_i = i;
    int c = i % C;
    i /= C;
    int n = i % N;
    i /= N;
    int h = i;
    float aVal = (float)a[orig_i];
    float bVal = (float)b[n * H * C + h * C + c];

    float cVal = aVal + bVal;

    a[orig_i] = (T)cVal;
  }
}

template <typename T>
void addVectorsHNC_NHC(T* a, T* b, int N, int H, int C,
                       sycl::queue &sycl_queue) {
  const int kBlockSize = 256;
  int blocks = DivUp(N * H * C, kBlockSize);
  sycl_queue.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, blocks) *
                                             sycl::range<3>(1, 1, kBlockSize),
                                         sycl::range<3>(1, 1, kBlockSize)),
                       [=](sycl::nd_item<3> item_ct1) {
                         addVectorsHNC_NHC_kernel(a, b, N, H, C, item_ct1);
                       });
}

template <typename T, ActivationFunction act>
void addBiasBatched_kernel(T* output, const T* input, const T* bias,
                                      int N, int C,
                                      const sycl::nd_item<3> &item_ct1) {
  int batch = item_ct1.get_group(1);
  int n = item_ct1.get_group(2) * item_ct1.get_local_range(1) +
          item_ct1.get_local_id(1);
  if (n >= N) return;
  int c = item_ct1.get_local_id(2) * 4;

  int biasIndex = batch * C + c;
  int tensorIndex = batch * N * C + n * C + c;

  float val[4];
  float b[4];

  // Load from memory
  const bool fp16 = std::is_same<sycl::half, T>::value;
  if (fp16) {
    sycl::half inp[4];
    copyAs<sycl::uint2>(&inp[0], &input[tensorIndex]);
#pragma unroll
    for (int i = 0; i < 4; i++) val[i] = (float)inp[i];

    copyAs<sycl::uint2>(&inp[0], &bias[biasIndex]);
#pragma unroll
    for (int i = 0; i < 4; i++) b[i] = (float)inp[i];
  } else {
    copyAs<sycl::uint4>(&val[0], &input[tensorIndex]);
    copyAs<sycl::uint4>(&b[0], &bias[biasIndex]);
  }

  // Perform bias add and activation
#pragma unroll
  for (int i = 0; i < 4; i++) {
    float x = val[i] + b[i];
    x = activate(x, act);
    val[i] = x;
  }

  // write to memory
  if (fp16) {
    sycl::half op[4];
#pragma unroll
    for (int i = 0; i < 4; i++) op[i] = (sycl::half)val[i];
    copyAs<sycl::uint2>(&output[tensorIndex], &op[0]);
  } else {
    copyAs<sycl::uint4>(&output[tensorIndex], &val[0]);
  }
}

// Input/output tensors are Batch * N * C
// bias tensor is N * C (i.e, different bias for each Batch dimension)
template <typename T>
void addBiasBatched(T* output, const T* input, const T* bias, int Batch, int N,
                    int C, ActivationFunction activation, sycl::queue &sycl_queue) {
  // process 4 elements per thread to achieve close to peak memory bandwidth
  if (C % 4 != 0) throw Exception("unsupported filter size");
  if (C > 2048) throw Exception("unsupported filter size");

  sycl::range<3> blockDim(1, 1, 1), gridDim(1, 1, 1);
  blockDim[2] = C / 4;
  unsigned int tmp = (512 / blockDim[2]);
  blockDim[1] = sycl::min(sycl::max(tmp, 1u), (unsigned int)N);
  blockDim[0] = 1;
  gridDim[2] = DivUp(N, blockDim[1]);
  gridDim[1] = Batch;
  gridDim[0] = 1;

  switch (activation) {
    case ACTIVATION_NONE:
      // addBiasBatched_kernel<T, ACTIVATION_NONE>
      //   <<<gridDim, blockDim, 0, stream>>>(output, input, bias, N, C);
        sycl_queue.parallel_for(sycl::nd_range<3>(gridDim * blockDim, blockDim),
                           [=](sycl::nd_item<3> item_ct1) {
                             addBiasBatched_kernel<T, ACTIVATION_NONE>(output, input, bias,
                                                            N, C, item_ct1);
                           });
      break;
    case ACTIVATION_SELU:
      // addBiasBatched_kernel<T, ACTIVATION_SELU>
      //   <<<gridDim, blockDim, 0, stream>>>(output, input, bias, N, C);

        sycl_queue.parallel_for(sycl::nd_range<3>(gridDim * blockDim, blockDim),
                           [=](sycl::nd_item<3> item_ct1) {
                             addBiasBatched_kernel<T, ACTIVATION_SELU>(output, input, bias,
                                                            N, C, item_ct1);
                           });

      break;
    case ACTIVATION_MISH:
      // addBiasBatched_kernel<T, ACTIVATION_MISH>
      //   <<<gridDim, blockDim, 0, stream>>>(output, input, bias, N, C);

      sycl_queue.parallel_for(sycl::nd_range<3>(gridDim * blockDim, blockDim),
                           [=](sycl::nd_item<3> item_ct1) {
                             addBiasBatched_kernel<T, ACTIVATION_MISH>(output, input, bias,
                                                            N, C, item_ct1);
                           });
      break;
    case ACTIVATION_RELU:
      // addBiasBatched_kernel<T, ACTIVATION_RELU>
      //   <<<gridDim, blockDim, 0, stream>>>(output, input, bias, N, C);
      sycl_queue.parallel_for(sycl::nd_range<3>(gridDim * blockDim, blockDim),
                           [=](sycl::nd_item<3> item_ct1) {
                             addBiasBatched_kernel<T, ACTIVATION_RELU>(output, input, bias,
                                                            N, C, item_ct1);
                           });
      break;
    case ACTIVATION_SWISH:
      // addBiasBatched_kernel<T, ACTIVATION_SWISH>
      //   <<<gridDim, blockDim, 0, stream>>>(output, input, bias, N, C);
      
      sycl_queue.parallel_for(sycl::nd_range<3>(gridDim * blockDim, blockDim),
                           [=](sycl::nd_item<3> item_ct1) {
                             addBiasBatched_kernel<T, ACTIVATION_SWISH>(output, input, bias,
                                                            N, C, item_ct1);
                           });
      break;
    case ACTIVATION_RELU_2:  // square relu
      // addBiasBatched_kernel<T, ACTIVATION_RELU_2>
      //   <<<gridDim, blockDim, 0, stream>>>(output, input, bias, N, C);
      
      sycl_queue.parallel_for(sycl::nd_range<3>(gridDim * blockDim, blockDim),
                           [=](sycl::nd_item<3> item_ct1) {
                             addBiasBatched_kernel<T, ACTIVATION_RELU_2>(output, input, bias,
                                                            N, C, item_ct1);
                           });

      break;
    default:
      throw Exception(
          "unsupported activation in addBiasBatched. Add in switch-case here");
  }
}

template <typename T, ActivationFunction act>
void addBiasBatched_kernel(T* output, const T* input, const T* bias,
                                      int N, int C, int Nstride,
                                      const sycl::nd_item<3> &item_ct1) {
  int batch = item_ct1.get_group(1);
  int n = item_ct1.get_group(2) * item_ct1.get_local_range(1) +
          item_ct1.get_local_id(1);
  if (n >= N) return;
  int c = item_ct1.get_local_id(2) * 4;

  int biasIndex = batch * C + c;
  int tensorIndex = batch * Nstride * C + n * C + c;

  float val[4];
  float b[4];

  // Load from memory
  const bool fp16 = std::is_same<sycl::half, T>::value;
  if (fp16) {
    sycl::half inp[4];
    copyAs<sycl::uint2>(&inp[0], &input[tensorIndex]);
#pragma unroll
    for (int i = 0; i < 4; i++) val[i] = (float)inp[i];

    copyAs<sycl::uint2>(&inp[0], &bias[biasIndex]);
#pragma unroll
    for (int i = 0; i < 4; i++) b[i] = (float)inp[i];
  } else {
    copyAs<sycl::uint4>(&val[0], &input[tensorIndex]);
    copyAs<sycl::uint4>(&b[0], &bias[biasIndex]);
  }

  // Perform bias add and activation
#pragma unroll
  for (int i = 0; i < 4; i++) {
    float x = val[i] + b[i];
    x = activate(x, act);
    val[i] = x;
  }

  // write to memory
  if (fp16) {
    sycl::half op[4];
#pragma unroll
    for (int i = 0; i < 4; i++) op[i] = (sycl::half)val[i];
    copyAs<sycl::uint2>(&output[tensorIndex], &op[0]);
  } else {
    copyAs<sycl::uint4>(&output[tensorIndex], &val[0]);
  }
}

// Input/output tensors are Batch * N * C
// bias tensor is N * C (i.e, different bias for each Batch dimension)
template <typename T>
void addBiasBatched(T* output, const T* input, const T* bias, int Batch, int N,
                    int C, int Nstride, ActivationFunction activation, sycl::queue &sycl_queue) {
  // process 4 elements per thread to achieve close to peak memory bandwidth
  if (C % 4 != 0) throw Exception("unsupported filter size");
  if (C > 4096) throw Exception("unsupported filter size");

  sycl::range<3> blockDim(1, 1, 1), gridDim(1, 1, 1);
  blockDim[2] = C / 4;
  unsigned int tmp = (512 / blockDim[2]);
  blockDim[1] = sycl::min(sycl::max(tmp, 1u), (unsigned int)N);
  blockDim[0] = 1;
  gridDim[2] = DivUp(N, blockDim[1]);
  gridDim[1] = Batch;
  gridDim[0] = 1;

  switch (activation) {
    case ACTIVATION_NONE:
      // addBiasBatched_kernel<T, ACTIVATION_NONE>
      //     <<<gridDim, blockDim, 0, stream>>>(output, input, bias, N, C,
      //                                       Nstride);
       sycl_queue.parallel_for(sycl::nd_range<3>(gridDim * blockDim, blockDim),
                           [=](sycl::nd_item<3> item_ct1) {
                             addBiasBatched_kernel<T, ACTIVATION_NONE>(output, input, bias,
                                                            N, C, Nstride, item_ct1);
                           });
      break;
    case ACTIVATION_SELU:
     // addBiasBatched_kernel<T, ACTIVATION_SELU>
       //   <<<gridDim, blockDim, 0, stream>>>(output, input, bias, N, C,
         //                                    Nstride);
          sycl_queue.parallel_for(sycl::nd_range<3>(gridDim * blockDim, blockDim),
                           [=](sycl::nd_item<3> item_ct1) {
                             addBiasBatched_kernel<T, ACTIVATION_SELU>(output, input, bias,
                                                            N, C, Nstride, item_ct1);
                            });
      break;
    case ACTIVATION_MISH:
      // addBiasBatched_kernel<T, ACTIVATION_MISH>
      //     <<<gridDim, blockDim, 0, stream>>>(output, input, bias, N, C,
      //                                       Nstride);
      sycl_queue.parallel_for(sycl::nd_range<3>(gridDim * blockDim, blockDim),
                           [=](sycl::nd_item<3> item_ct1) {
                             addBiasBatched_kernel<T, ACTIVATION_MISH>(output, input, bias,
                                                            N, C, Nstride, item_ct1);
                           });

      break;
    case ACTIVATION_RELU:
      // addBiasBatched_kernel<T, ACTIVATION_RELU>
      //   <<<gridDim, blockDim, 0, stream>>>(output, input, bias, N, C,
      //                                    Nstride);

      sycl_queue.parallel_for(sycl::nd_range<3>(gridDim * blockDim, blockDim),
                           [=](sycl::nd_item<3> item_ct1) {
                             addBiasBatched_kernel<T, ACTIVATION_RELU>(output, input, bias,
                                                            N, C, Nstride, item_ct1);
                            });
      break;
    case ACTIVATION_SWISH:
      // addBiasBatched_kernel<T, ACTIVATION_SWISH>
      //     <<<gridDim, blockDim, 0, stream>>>(output, input, bias, N, C,
      //                                        Nstride);

       sycl_queue.parallel_for(sycl::nd_range<3>(gridDim * blockDim, blockDim),
                           [=](sycl::nd_item<3> item_ct1) {
                             addBiasBatched_kernel<T, ACTIVATION_SWISH>(output, input, bias,
                                                            N, C, Nstride, item_ct1);
                          });
      break;
    case ACTIVATION_RELU_2:  // square relu
     // addBiasBatched_kernel<T, ACTIVATION_RELU_2>
                             //     <<<gridDim, blockDim, 0, stream>>>(output,
                             //     input, bias, N, C,
      //                                       Nstride);
      sycl_queue.parallel_for(sycl::nd_range<3>(gridDim * blockDim, blockDim),
                           [=](sycl::nd_item<3> item_ct1) {
                             addBiasBatched_kernel<T, ACTIVATION_RELU_2>(output, input, bias,
                                                            N, C, Nstride, item_ct1);
                            });

      break;
    default:
      throw Exception(
          "unsupported activation in addBiasBatched. Add in switch-case here");
  }
}

template <typename T>
void addBias_NCHW_kernel(T* c, T* a, T* b, int N, int C, int H,
                                    int W, ActivationFunction activation,
                                    const sycl::nd_item<3> &item_ct1) {
  int i = item_ct1.get_local_id(2) +
          item_ct1.get_local_range(2) * item_ct1.get_group(2);
  int size = N * C * H * W;

  if (i < size) {
    float aVal = (float)a[i];

    // All this math can be optimized, but the kernel is memory bound anyway.
    int biasIndex = (i / (H * W)) % C;
    float bVal = (float)b[biasIndex];
    

    float cVal = aVal + bVal;

    cVal = activate(cVal, activation);

    c[i] = (T)cVal;
  }
}

// Add bias to convolution's output.
template <typename T>
void addBias_NCHW(T* c, T* a, T* b, int N, int C, int H, int W,
                  ActivationFunction activation, sycl::queue &sycl_queue) {
  int size = N * C * H * W;
  const int kBlockSize = 256;
  int blocks = DivUp(size, kBlockSize);

  sycl_queue.parallel_for(
      sycl::nd_range<3>(
          sycl::range<3>(1, 1, blocks) * sycl::range<3>(1, 1, kBlockSize),
          sycl::range<3>(1, 1, kBlockSize)),
      [=](sycl::nd_item<3> item_ct1) {
        addBias_NCHW_kernel(c, a, b, N, C, H, W, activation, item_ct1);
      });
}

template <typename dT, typename sT>
dT readNCHW(const sT* input_tensor, int n, int c, int h, int w,
                       int Nin, int Cin, int H, int W) {
  if (n >= Nin || c >= Cin) return 0;

  int index;
  index = n;
  index *= Cin;
  index += c;
  index *= H;
  index += h;
  index *= W;
  index += w;

  return (dT)(input_tensor[index]);
}

template <typename dT, typename sT>
void NCHWtoNHWC_kernel(dT* output_tensor, const sT* input_tensor,
                                  int Nin, int Cin, int Nout, int Cout, int H,
                                  int W, const sycl::nd_item<3> &item_ct1) {
  int tid = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
            item_ct1.get_local_id(2);

  if (tid >= Nout * Cout * H * W) return;

  int index = tid;

  int c = (index % Cout);
  index /= Cout;
  int w = index % W;
  index /= W;
  int h = index % H;
  index /= H;
  int n = index;

  output_tensor[tid] =
      readNCHW<dT, sT>(input_tensor, n, c, h, w, Nin, Cin, H, W);
}

template <typename DstType, typename SrcType>
void convertNCHWtoNHWC(DstType* output_tensor, const SrcType* input_tensor,
                       int Nin, int Cin, int Nout, int Cout, int H, int W, sycl::queue &sycl_queue) {
  size_t numElements = Nout * Cout * H * W;
  const int blockSize = 256;
  int blocks = DivUp(numElements, blockSize);
  sycl_queue.parallel_for(
      sycl::nd_range<3>(
          sycl::range<3>(1, 1, blocks) * sycl::range<3>(1, 1, blockSize),
          sycl::range<3>(1, 1, blockSize)),
      [=](sycl::nd_item<3> item_ct1) {
        NCHWtoNHWC_kernel(output_tensor, input_tensor, Nin, Cin, Nout, Cout, H,
                          W, item_ct1);
      });
}

template <typename DstType, typename SrcType>
void copyTypeConverted_kernel(DstType* op, SrcType* ip, int N,
                              const sycl::nd_item<3> &item_ct1) {
  int tid = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
            item_ct1.get_local_id(2);

  if (tid >= N) return;

  DstType el = (DstType)ip[tid];
  op[tid] = el;
}

template <typename DstType, typename SrcType>
void copyTypeConverted(DstType* op, SrcType* ip, int N, sycl::queue &sycl_queue) {
  const int kBlockSize = 256;
  int blocks = DivUp(N, kBlockSize);
  sycl_queue.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, blocks) *
                                             sycl::range<3>(1, 1, kBlockSize),
                                         sycl::range<3>(1, 1, kBlockSize)),
                       [=](sycl::nd_item<3> item_ct1) {
                         copyTypeConverted_kernel(op, ip, N, item_ct1);
                       });
}

template <typename T>
void batchNorm_kernel(T* output, const T* input, const T* skipInput,
                                 int N, int C, int H, int W, const float* means,
                                 const float* varMultipliers,
                                 ActivationFunction activation,
                                 const sycl::nd_item<3> &item_ct1) {
  int index = item_ct1.get_local_id(2) +
              item_ct1.get_local_range(2) * item_ct1.get_group(2);

  int wIndex = 0;
  if (sizeof(T) == sizeof(float))
    wIndex = (index / (H * W)) % C;  // NCHW for fp32.
  else
    wIndex = index % C;  // NHWC for fp16.

  float el = input[index];
  float mean = means[wIndex];
  float varMulti = varMultipliers[wIndex];

  el -= mean;
  el *= varMulti;

  if (skipInput) el += (float)skipInput[index];

  el = activate(el, activation);

  output[index] = (T)el;
}

// Every thread processes single element.
template <typename T>
void batchNorm(T* output, const T* input, const T* skipInput, int N, int C,
               int H, int W, float* means, float* var_multipliers,
               ActivationFunction activation, sycl::queue &sycl_queue) {
  const int total_elements = N * C * H * W;
  const int kBlockSize = 256;
  int blocks = DivUp(total_elements, kBlockSize);

  sycl_queue.parallel_for(
      sycl::nd_range<3>(
          sycl::range<3>(1, 1, blocks) * sycl::range<3>(1, 1, kBlockSize),
          sycl::range<3>(1, 1, kBlockSize)),
      [=](sycl::nd_item<3> item_ct1) {
        batchNorm_kernel(output, input, skipInput, N, C, H, W, means,
                         var_multipliers, activation, item_ct1);
      });
}

void expandPlanes_kernel_Fp32_NCHW(float* output,
                                              const uint64_t* masks,
                                              const float* values, int n,
                                              const sycl::nd_item<3> &item_ct1,
                                              uint64_t *shMasks, float *shVals) {
  // Block size of 256, same mask/val for 64 consecutive threads.
  constexpr int kNumShmemElements = 256 / 64;

  int index = item_ct1.get_local_id(2) +
              item_ct1.get_local_range(2) * item_ct1.get_group(2);

  int planeIndex = index >> 6;

  if (planeIndex >= n) return;

  // Load inputs to shared memory.
  if (item_ct1.get_local_id(2) < kNumShmemElements) {
    shMasks[item_ct1.get_local_id(2)] =
        masks[planeIndex + item_ct1.get_local_id(2)];
    shVals[item_ct1.get_local_id(2)] =
        values[planeIndex + item_ct1.get_local_id(2)];
  }
  /*
  DPCT1113:53: Consider replacing
  sycl::nd_item::barrier(sycl::access::fence_space::local_space) with
  sycl::nd_item::barrier() if function "expandPlanes_kernel_Fp32_NCHW" is called
  in a multidimensional kernel.
  */
  item_ct1.barrier(sycl::access::fence_space::local_space);

  uint64_t mask = shMasks[item_ct1.get_local_id(2) >> 6];

  int sqIndex = index & 0x3F;
  float op = 0;

  bool set = !!(mask & (1ull << sqIndex));
  if (set) {
    op = shVals[item_ct1.get_local_id(2) >> 6];
  }
  output[index] = op;
}

void expandPlanes_Fp32_NCHW(float* output, const uint64_t* masks,
                            const float* values, int n, sycl::queue &sycl_queue) {
  int threads = n * 8 * 8;  // Each thread writes a single element.
  const int blockSize = 256;
  int blocks = DivUp(threads, blockSize);
  
  sycl_queue.submit([&](sycl::handler& cgh) {
    /*
    DPCT1101:115: 'kNumShmemElements' expression was replaced with a value.
    Modify the code to use the original expression, provided in comments, if
    it is correct.
    */
    sycl::local_accessor<uint64_t, 1> shMasks_acc_ct1(
        sycl::range<1>(4 /*kNumShmemElements*/), cgh);
    /*
    DPCT1101:116: 'kNumShmemElements' expression was replaced with a value.
    Modify the code to use the original expression, provided in comments, if
    it is correct.
    */
    sycl::local_accessor<float, 1> shVals_acc_ct1(
        sycl::range<1>(4 /*kNumShmemElements*/), cgh);

    cgh.parallel_for(
        sycl::nd_range<3>(
            sycl::range<3>(1, 1, blocks) * sycl::range<3>(1, 1, blockSize),
            sycl::range<3>(1, 1, blockSize)),
        [=](sycl::nd_item<3> item_ct1) {
          expandPlanes_kernel_Fp32_NCHW(
              output, masks, values, n, item_ct1,
              shMasks_acc_ct1.get_multi_ptr<sycl::access::decorated::no>()
                  .get(),
              shVals_acc_ct1.get_multi_ptr<sycl::access::decorated::no>()
                  .get());
        });
  });
}

// TODO: Can optimize using shared memory if this becomes a bottleneck.
void expandPlanes_kernel_Fp16_NHWC(sycl::half* output, const uint64_t* masks,
                                   const float* values, int n,
                                   const sycl::nd_item<3>& item_ct1) {
  const int index = item_ct1.get_local_id(2) +
                    item_ct1.get_local_range(2) * item_ct1.get_group(2);
  if (index >= n * 8 * 8) return;

  const int planeIndex = index % kInputPlanes;
  const int boardIndex = index / (kInputPlanes * 8 * 8);
  const int sqIndex = (index / kInputPlanes) & 0x3F;

  uint64_t mask = masks[boardIndex * kInputPlanes + planeIndex];

  sycl::half op = 0;
  bool set = !!(mask & (1ull << sqIndex));
  if (set) {
    float val = values[boardIndex * kInputPlanes + planeIndex];
    op = (sycl::half)val;
  }
  output[index] = op;
}

void expandPlanes_Fp16_NHWC(sycl::half* output, const uint64_t* masks,
                            const float* values, int n, sycl::queue &sycl_queue) {
  int threads = n * 8 * 8;  // Each thread writes a single element.
  const int kBlockSize = 256;
  int blocks = DivUp(threads, kBlockSize);
  {
    
    sycl_queue.parallel_for(
        sycl::nd_range<3>(
            sycl::range<3>(1, 1, blocks) * sycl::range<3>(1, 1, kBlockSize),
            sycl::range<3>(1, 1, kBlockSize)),
        [=](sycl::nd_item<3> item_ct1) {
          expandPlanes_kernel_Fp16_NHWC(output, masks, values, n, item_ct1);
        });
  }
}

void expandPlanes_kernel_Fp16_NCHW(sycl::half* output, const uint64_t* masks,
                                   const float* values, int n,
                                   const sycl::nd_item<3>& item_ct1,
                                   uint64_t* shMasks, sycl::half* shVals) {
  // block size of 256, same mask/val for 64 consecutive threads
  constexpr int kNumShmemElements = 256 / 64;

  int index = item_ct1.get_local_id(2) +
              item_ct1.get_local_range(2) * item_ct1.get_group(2);

  int planeIndex = index >> 6;

  if (planeIndex >= n) return;

  // load inputs to shared memory
  if (item_ct1.get_local_id(2) < kNumShmemElements) {
    shMasks[item_ct1.get_local_id(2)] =
        masks[planeIndex + item_ct1.get_local_id(2)];
    shVals[item_ct1.get_local_id(2)] =
        values[planeIndex + item_ct1.get_local_id(2)];
  }
  /*
  DPCT1113:56: Consider replacing
  sycl::nd_item::barrier(sycl::access::fence_space::local_space) with
  sycl::nd_item::barrier() if function "expandPlanes_kernel_Fp16_NCHW" is called
  in a multidimensional kernel.
  */
  item_ct1.barrier(sycl::access::fence_space::local_space);

  uint64_t mask = shMasks[item_ct1.get_local_id(2) >> 6];

  int sqIndex = index & 0x3F;
  sycl::half op = 0;

  bool set = !!(mask & (1ull << sqIndex));
  if (set) {
    op = (sycl::half)shVals[item_ct1.get_local_id(2) >> 6];
  }
  output[index] = op;
}

void expandPlanes_Fp16_NCHW(sycl::half* output, const uint64_t* masks,
                            const float* values, int n, sycl::queue &sycl_queue) {
  int threads = n * 8 * 8;  // each thread writes a single element
  const int blockSize = 256;
  int blocks = DivUp(threads, blockSize);
  {
    
    sycl_queue.submit([&](sycl::handler& cgh) {
      /*
      DPCT1101:117: 'kNumShmemElements' expression was replaced with a value.
      Modify the code to use the original expression, provided in comments, if
      it is correct.
      */
      sycl::local_accessor<uint64_t, 1> shMasks_acc_ct1(
          sycl::range<1>(4 /*kNumShmemElements*/), cgh);
      /*
      DPCT1101:118: 'kNumShmemElements' expression was replaced with a value.
      Modify the code to use the original expression, provided in comments, if
      it is correct.
      */
      sycl::local_accessor<sycl::half, 1> shVals_acc_ct1(
          sycl::range<1>(4 /*kNumShmemElements*/), cgh);

      cgh.parallel_for(
          sycl::nd_range<3>(
              sycl::range<3>(1, 1, blocks) * sycl::range<3>(1, 1, blockSize),
              sycl::range<3>(1, 1, blockSize)),
          [=](sycl::nd_item<3> item_ct1) {
            expandPlanes_kernel_Fp16_NCHW(
                output, masks, values, n, item_ct1,
                shMasks_acc_ct1.get_multi_ptr<sycl::access::decorated::no>()
                    .get(),
                shVals_acc_ct1.get_multi_ptr<sycl::access::decorated::no>()
                    .get());
          });
    });
  }
}

template <typename T>
void globalScale_kernel(T* output, const T* input,
                                   const T* scaleBias, const T* prevLayerBias,
                                   int inputSize, int C,
                                   ActivationFunction activation,
                                   const sycl::nd_item<3> &item_ct1) {
  const int kPlaneSize = 64;

  int tid = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
            item_ct1.get_local_id(2);

  if (tid > inputSize) return;

  int nc = tid / kPlaneSize;
  int n = nc / C;
  int c = nc % C;

  float val1 = input[tid];   // Output of residual block to be scaled.
  float val2 = output[tid];  // Skip connection to be added directly.

  if (prevLayerBias) {
    val1 += (float)(prevLayerBias[c]);
  }

  int startIdx = n * 2 * C;  // Scale and bias interleaved.

  float s = scaleBias[startIdx + c];
  s = 1.0f / (1.0f + sycl::exp(-s));  // Sigmoid on scale.

  float b = scaleBias[startIdx + c + C];

  float op = val1 * s + val2 + b;
  op = activate(op, activation);
  output[tid] = (T)op;
}

void globalScale_kernel_fp16_nhwc(sycl::half* output, const sycl::half* input,
                                  const sycl::half* scaleBias,
                                  const sycl::half* prevLayerBias,
                                  int inputSize, int C, int HWC,
                                  ActivationFunction activation,
                                  const sycl::nd_item<3>& item_ct1) {
  int tid = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
            item_ct1.get_local_id(2);

  if (tid > inputSize) return;

  int c = tid % C;
  int n = tid / (HWC);

  float val1 = (float)input[tid];   // Output of residual block to be scaled.
  float val2 = (float)output[tid];  // Skip connection to be added directly.
  if (prevLayerBias) {
    val1 += (float)prevLayerBias[c];
  }

  int startIdx = n * 2 * C;  // Scale and bias interleaved.

  float s = scaleBias[startIdx + c];
  s = 1.0f / (1.0f + sycl::exp(-s));  // Sigmoid on scale.

  float b = scaleBias[startIdx + c + C];

  float op = val1 * s + val2 + b;
  op = activate(op, activation);

  output[tid] = (sycl::half)op;
}

// N blocks.
// C threads per block.
// 'HWC' input data processed by thread block.
// Each thread writes a single output.
void globalAvgPool_kernel_NHWC_fp16(sycl::half* output, const sycl::half* input,
                                    const sycl::half* prevLayerBias,
                                    int inputSize, int outputSize,
                                    const sycl::nd_item<3>& item_ct1) {
  const int elementsPerThread = 64;  // 8x8 board.

  int blockStart = item_ct1.get_group(2) * item_ct1.get_local_range(2);

  float S = 0;

#pragma unroll
  for (int i = 0; i < elementsPerThread; i++) {
    int localIndex = i * item_ct1.get_local_range(2) + item_ct1.get_local_id(2);
    int inputIndex = blockStart * elementsPerThread + localIndex;
    if (inputIndex < inputSize) S += (float)(input[inputIndex]);
  }

  float avg = S / elementsPerThread;

  // Add bias from previous layer.
  if (prevLayerBias) avg += (float)(prevLayerBias[item_ct1.get_local_id(2)]);

  int opIndex = blockStart + item_ct1.get_local_id(2);
  if (opIndex < outputSize) output[opIndex] = (sycl::half)avg;
}

// Each thread reads 2 inputs (8x8/32), and each warp writes a single output.
template <typename T>
void globalAvgPool_kernel(T* output, const T* input,
                                     const T* prevLayerBias, int inputSize,
                                     int outputSize, int C,
                                     const sycl::nd_item<3> &item_ct1) {
  const int elementsPerWarp = 64;
  const int elementsPerThread = 2;

  int tid = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
            item_ct1.get_local_id(2);

  int laneId = item_ct1.get_local_id(2) & 0x1F;
  int laneStartIndex = (tid - laneId) * elementsPerThread;

  // Compute per-thread sum for elementsPerThread elements.
  float S = 0;

#pragma unroll
  for (int i = 0; i < elementsPerWarp; i += 32) {
    int index = laneStartIndex + laneId + i;
    if (index < inputSize) S += (float)(input[index]);
  }

// Compute warp wide sum (for entire plane - elementsPerWarp elements).
#pragma unroll
  for (int offset = 1; offset < 32; offset *= 2) {
    /*
    DPCT1023:10: The SYCL sub-group does not support mask options for
    dpct::shift_sub_group_left. You can specify
    "--use-experimental-features=masked-sub-group-operation" to use the
    experimental helper function to migrate __shfl_down_sync.
    */
    S += sycl::shift_group_left(item_ct1.get_sub_group(), S, offset);
  }

  float avg = S / elementsPerWarp;
  int opIndex = tid >> 5;

  // First thread in warp has the sum, write it in output.
  if (laneId == 0) {
    if (opIndex < outputSize) {
      if (prevLayerBias) avg += (float)prevLayerBias[opIndex % C];
      output[opIndex] = (T)avg;
    }
  }
}

template <typename T>
void globalAvgPool(int N, int C, T* output, const T* input,
                   const T* prevLayerBias, bool nhwc, sycl::queue &sycl_queue) {
  const int kPlaneSize = 64;

  const bool fp16 = std::is_same<sycl::half, T>::value;
  if (nhwc) {
    assert(fp16);
    // For NHWC fp16, simply launch N blocks, each with C threads.
    /*
    DPCT1049:11: The work-group size passed to the SYCL kernel may exceed the
    limit. To get the device limit, query info::device::max_work_group_size.
    Adjust the work-group size if needed.
    */
    {
      
      sycl_queue.parallel_for(
          sycl::nd_range<3>(sycl::range<3>(1, 1, N) * sycl::range<3>(1, 1, C),
                            sycl::range<3>(1, 1, C)),
          [=](sycl::nd_item<3> item_ct1) {
            globalAvgPool_kernel_NHWC_fp16((sycl::half*)output,
                                           (sycl::half*)input,
                                           (sycl::half*)prevLayerBias,
                                           N * C * kPlaneSize, N * C, item_ct1);
          });
    }
  } else {
    // For NCHW layout (used with fp32),
    // each warp processes a full plane (64 elements), and writes a single
    // average N*C warps are launched.

    const int kTotalWarps = N * C;
    const int kWarpsPerBlock = 8;
    const int kBlockSize = kWarpsPerBlock * 32;

    int blocks = DivUp(kTotalWarps, kWarpsPerBlock);
    sycl_queue.parallel_for(
        sycl::nd_range<3>(
            sycl::range<3>(1, 1, blocks) * sycl::range<3>(1, 1, kBlockSize),
            sycl::range<3>(1, 1, kBlockSize)),
        [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(
            SYCL_SUB_GROUP_SIZE)]] {
          globalAvgPool_kernel(output, input, prevLayerBias, N * C * kPlaneSize,
                               N * C, C, item_ct1);
        });
  }
}

template <typename T>
void globalScale(int N, int C, T* output, const T* input, const T* scaleBias,
                 const T* prevLayerBias, bool nhwc,
                 ActivationFunction activation, sycl::queue &sycl_queue) {
  const bool fp16 = std::is_same<sycl::half, T>::value;

  // Each thread writes one output.
  const int kBlockSize = 256;
  const int kBlocks = DivUp(N * 8 * 8 * C, kBlockSize);

  if (nhwc) {
    assert(fp16);
    sycl_queue.parallel_for(
        sycl::nd_range<3>(
            sycl::range<3>(1, 1, kBlocks) * sycl::range<3>(1, 1, kBlockSize),
            sycl::range<3>(1, 1, kBlockSize)),
        [=](sycl::nd_item<3> item_ct1) {
          globalScale_kernel_fp16_nhwc(
              (sycl::half*)output, (sycl::half*)input, (sycl::half*)scaleBias,
              (sycl::half*)prevLayerBias, N * C * 8 * 8, C, 8 * 8 * C,
              activation, item_ct1);
        });
  } else {
    sycl_queue.parallel_for(
        sycl::nd_range<3>(
            sycl::range<3>(1, 1, kBlocks) * sycl::range<3>(1, 1, kBlockSize),
            sycl::range<3>(1, 1, kBlockSize)),
        [=](sycl::nd_item<3> item_ct1) {
          globalScale_kernel(output, input, scaleBias, prevLayerBias,
                             N * C * 8 * 8, C, activation, item_ct1);
        });
  }
}

template <typename T>
void policyMap_kernel(T* output, const T* input,
                                 const short* indices, int N, int inputSize,
                                 int usedSize, int outputSize,
                                 const sycl::nd_item<3> &item_ct1) {
  int tid = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
            item_ct1.get_local_id(2);

  int n = tid / usedSize;
  int i = tid % usedSize;

  if (n >= N) return;

  int j = indices[i];

  if (j >= 0) {
    output[n * outputSize + j] = input[n * inputSize + i];
  }
}

template <typename T>
void PolicyMap(int N, T* output, const T* input, const short* indices,
               int inputSize, int usedSize, int outputSize, sycl::queue &sycl_queue) {
  // Each thread processes one input element
  // Only some of the threads (with valid mapping) write output
  const int kBlockSize = 256;
  const int kBlocks = DivUp(N * usedSize, kBlockSize);

  sycl_queue.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, kBlocks) *
                                             sycl::range<3>(1, 1, kBlockSize),
                                         sycl::range<3>(1, 1, kBlockSize)),
                       [=](sycl::nd_item<3> item_ct1) {
                         policyMap_kernel<T>((T*)output, (T*)input,
                                             (short*)indices, N, inputSize,
                                             usedSize, outputSize, item_ct1);
                       });
}

template <typename T = float, bool use_se, ActivationFunction activation,
          bool use_bias, bool use_skip>
void OutputInputTransform(int N, int C, int se_K, T* output, const T* input,
                          const T* skip, const T* bias, const T* w1,
                          const T* b1, const T* w2, const T* b2, sycl::queue &sycl_queue) {
  // Each thread processes entire chess board
  if (use_se == false) {
    sycl::range<3> grid_dim(1, N, DivUp(C, kOpInpTransformBlockSize));
    {
      
      sycl_queue.parallel_for(
          sycl::nd_range<3>(
              grid_dim * sycl::range<3>(1, 1, kOpInpTransformBlockSize),
              sycl::range<3>(1, 1, kOpInpTransformBlockSize)),
          [=](sycl::nd_item<3> item_ct1) {
            OutputTransform_relu_InputTransform_kernel<float, activation,
                                                       use_bias, use_skip>(
                N, C, output, input, (float*)skip, bias, item_ct1);
          });
    }
  } else if (C > kMaxResBlockFusingChannels) {
    throw Exception(
        "res block fusing opt not supported for the given data type and no "
        "of filters\n");
  } else {
    /*
    DPCT1049:12: The work-group size passed to the SYCL kernel may exceed the
    limit. To get the device limit, query info::device::max_work_group_size.
    Adjust the work-group size if needed.
    */
    
    sycl_queue.submit([&](sycl::handler& cgh) {
      /*
      DPCT1101:119: 'kMaxResBlockFusingChannels' expression was replaced
      with a value. Modify the code to use the original expression, provided
      in comments, if it is correct.
      */
      sycl::local_accessor<float, 1> shared_data_acc_ct1(
          sycl::range<1>(384 /*kMaxResBlockFusingChannels*/), cgh);
      /*
      DPCT1101:120: 'kMaxResBlockFusingChannels / 32' expression was
      replaced with a value. Modify the code to use the original expression,
      provided in comments, if it is correct.
      */
      /*
      DPCT1101:121: 'kMaxResBlockFusingSeK' expression was replaced with a
      value. Modify the code to use the original expression, provided in
      comments, if it is correct.
      */
      sycl::local_accessor<float, 2> shared_sums_acc_ct1(
          sycl::range<2>(12 /*kMaxResBlockFusingChannels / 32*/,
                         128 /*kMaxResBlockFusingSeK*/),
          cgh);

      cgh.parallel_for(
          sycl::nd_range<3>(sycl::range<3>(1, 1, N) * sycl::range<3>(1, 1, C),
                            sycl::range<3>(1, 1, C)),
          [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(
              SYCL_SUB_GROUP_SIZE)]] {
            OutputTransform_SE_relu_InputTransform_kernel<float, activation,
                                                          use_bias, use_skip>(
                N, C, se_K, output, input, (float*)skip, bias, w1, b1, w2, b2,
                item_ct1,
                shared_data_acc_ct1.get_multi_ptr<sycl::access::decorated::no>()
                    .get(),
                shared_sums_acc_ct1);
          });
    });
  }
}

// softmax along C dimension which is assumed to be 64
// each thread processes two elements. Each warp computes a sum (over 64
// elements)
template <typename T>
void softmax_opt_64_kernel(T* output, const T* input,
                                      const T* input2, int N,
                                      const sycl::nd_item<3> &item_ct1) {
  int index = item_ct1.get_local_range(2) * item_ct1.get_group(2) +
              item_ct1.get_local_id(2);
  if (index >= N) return;

  float x[4];
  float ex[2];

  // Load from memory
  const bool fp16 = std::is_same<sycl::half, T>::value;
  if (fp16) {
    sycl::half inp[2];
    copyAs<int>(&inp[0], &input[index * 2]);
    x[0] = (float)inp[0];
    x[1] = (float)inp[1];
    if (input2 != nullptr) {
      copyAs<int>(&inp[0], &input2[index * 2]);
      x[2] = (float)inp[0];
      x[3] = (float)inp[1];
    }
  } else {
    copyAs<sycl::uint2>(&x[0], &input[index * 2]);
    if (input2 != nullptr) {
      copyAs<sycl::uint2>(&x[2], &input2[index * 2]);
    }
  }

  if (input2 != nullptr) {
    x[0] += x[2];
    x[1] += x[3];
  }
  float threadMax = sycl::max(x[0], x[1]);
  float maxval = warpMax(threadMax, item_ct1);
  /*
  DPCT1023:13: The SYCL sub-group does not support mask options for
  dpct::select_from_sub_group. You can specify
  "--use-experimental-features=masked-sub-group-operation" to use the
  experimental helper function to migrate __shfl_sync.
  */
  maxval = sycl::select_from_group(item_ct1.get_sub_group(), maxval, 0);

  ex[0] = sycl::exp(x[0] - maxval);
  ex[1] = sycl::exp(x[1] - maxval);

  float threadSum = ex[0] + ex[1];
  float Sum = warpReduce(threadSum, item_ct1);
  /*
  DPCT1023:14: The SYCL sub-group does not support mask options for
  dpct::select_from_sub_group. You can specify
  "--use-experimental-features=masked-sub-group-operation" to use the
  experimental helper function to migrate __shfl_sync.
  */
  Sum = sycl::select_from_group(item_ct1.get_sub_group(), Sum, 0);

  ex[0] = ex[0] / Sum;
  ex[1] = ex[1] / Sum;

  // Store to memory
  if (fp16) {
    sycl::half op[2];
    op[0] = (sycl::half)ex[0];
    op[1] = (sycl::half)ex[1];
    copyAs<int>(&output[index * 2], &op[0]);
  } else {
    copyAs<sycl::uint2>(&output[index * 2], &ex[0]);
  }
}

// N * C Tensors
// performs softmax along the C dimension
// Each thread processes one element
// Sums are computed in shared memory
// C threads per block, N blocks
template <typename T>
void softmax_kernel(T* output, const T* input, const T* input2,
                    const sycl::nd_item<3> &item_ct1, float &localsum,
                    float &localmax) {
  int n = item_ct1.get_group(2);
  int c = item_ct1.get_local_id(2);
  int C = item_ct1.get_local_range(2);
  int index = n * C + c;
  sycl::atomic_ref<float, sycl::memory_order::relaxed,
                   sycl::memory_scope::work_group> maxval(localmax);
  sycl::atomic_ref<float, sycl::memory_order::relaxed,
                   sycl::memory_scope::work_group> sum(localsum);

  // softmax = tf.exp(logits) / tf.reduce_sum(tf.exp(logits), axis)

  float x = (float)input[index];
  if (input2 != nullptr) x += (float)input2[index];

  if (c == 0) {
    sum = 0;
    maxval = x;
  }

  
  item_ct1.barrier(sycl::access::fence_space::local_space);

  // Get max across warp first, and then update across C dimension
  float warpmax = warpMax(x, item_ct1);
  if ((c & 0x1F) == 0) maxval.fetch_max(warpmax);

  
  item_ct1.barrier(sycl::access::fence_space::local_space);

  float ex = sycl::exp(x - maxval);

  // compute warp wide sums first
  float val = warpReduce(ex, item_ct1);

  // update shared memory sum across C dimension
  if ((c & 0x1F) == 0)
      sum.fetch_add(val);

  
  item_ct1.barrier(sycl::access::fence_space::local_space);

  float op = ex / sum;

  output[index] = (T)op;
}

template <typename T>
void Softmax(int N, int C, T* output, const T* input, const T* input2, sycl::queue &sycl_queue) {
  if (C == 64) {
    int size = N * 32;  // Total no of threads needed
    const int kBlockSize = 256;
    int blocks = DivUp(size, kBlockSize);
    {
      
      sycl_queue.parallel_for(
          sycl::nd_range<3>(
              sycl::range<3>(1, 1, blocks) * sycl::range<3>(1, 1, kBlockSize),
              sycl::range<3>(1, 1, kBlockSize)),
          [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(
              SYCL_SUB_GROUP_SIZE)]] {
            softmax_opt_64_kernel<T>(output, input, input2, size, item_ct1);
          });
    }
  } else {
    /*
    DPCT1049:15: The work-group size passed to the SYCL kernel may exceed the
    limit. To get the device limit, query info::device::max_work_group_size.
    Adjust the work-group size if needed.
    */
    sycl_queue.submit([&](sycl::handler& cgh) {
      sycl::local_accessor<float, 0> sum_acc_ct1(cgh);
      sycl::local_accessor<float, 0> maxval_acc_ct1(cgh);

      cgh.parallel_for(
          sycl::nd_range<3>(sycl::range<3>(1, 1, N) * sycl::range<3>(1, 1, C),
                            sycl::range<3>(1, 1, C)),
          [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(
              SYCL_SUB_GROUP_SIZE)]] {
            softmax_kernel<T>(output, input, input2, item_ct1, sum_acc_ct1,
                              maxval_acc_ct1);
          });
    });
  }
}

[[gnu::always_inline]]
inline float shared_sum_for_layer_norm(
    float x, const sycl::nd_item<3>& item_ct1,
    sycl::local_accessor<float, 2> sum) {
  // compute warp-wide sum
  float s = warpReduce(x, item_ct1);

  // warp-wide sums
  // Max product of the two dimension for the below array is 16 (512/32), but
  // we make each dimension 16 for simplicity. if shared memory capacity is the
  // bottleneck (it's not), we can convert these to single dim array and
  // dynamically index

  // compute sum across C dimension using the warp wide partial sums
  if (item_ct1.get_local_id(2) == 0)
      sum[item_ct1.get_local_id(0)][item_ct1.get_local_id(1)] = s;
  
  item_ct1.barrier(sycl::access::fence_space::local_space);

  if (item_ct1.get_local_id(2) == 0 && item_ct1.get_local_id(1) == 0) {
    float cSum = 0;
    for (int j = 0; j < item_ct1.get_local_range(1); j++) cSum +=
        sum[item_ct1.get_local_id(0)][j];
    sum[item_ct1.get_local_id(0)][0] = cSum;
  }
  
  item_ct1.barrier(sycl::access::fence_space::local_space);

  // s now contains the sum across C dimension
  return sum[item_ct1.get_local_id(0)][0];
}

// Each thread processes 4 elements
// 1. Perform Bias add, and skip add
// 2. Perform layer norm (normalize across C dimension)
template <typename T>
void layer_norm_kernel(int N, int C, T* output, const T* input, const T* bias,
                       const T* skip, const T* gammas, const T* betas, float ep,
                       float alpha, ActivationFunction act,
                       uint8_t* quantized_out, float inv_scale,
                       float zero_point, const sycl::nd_item<3>& item_ct1,
                       sycl::local_accessor<float, 2> sum) {
  int n = item_ct1.get_group(2) * item_ct1.get_local_range(0) +
          item_ct1.get_local_id(0);
  if (n >= N) return;
  int c = (item_ct1.get_local_id(1) * 32 + item_ct1.get_local_id(2)) * 16;
  bool oobThread = c >= C;

  int biasIndex = c;
  int tensorIndex = n * C + c;

  float val[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  float oth[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};

  const bool fp16 = std::is_same<sycl::half, T>::value;
  if (!oobThread) {
    // Load from memory (16 elements a time)
    if (fp16) {
      sycl::half inp[8];
      copyAs<sycl::uint4>(&inp[0], &input[tensorIndex]);
      for (int i = 0; i < 8; i++) val[i] = (float)inp[i];
      copyAs<sycl::uint4>(&inp[0], &input[tensorIndex + 8]);
      for (int i = 0; i < 8; i++) val[i + 8] = (float)inp[i];
      copyAs<sycl::uint4>(&inp[0], &bias[biasIndex]);
      for (int i = 0; i < 8; i++) oth[i] = (float)inp[i];
      copyAs<sycl::uint4>(&inp[0], &bias[biasIndex + 8]);
      for (int i = 0; i < 8; i++) oth[i + 8] = (float)inp[i];
      for (int i = 0; i < 16; i++) val[i] += oth[i];
    } else {
      copyAs<sycl::uint4>(&val[0], &input[tensorIndex]);
      copyAs<sycl::uint4>(&val[4], &input[tensorIndex + 4]);
      copyAs<sycl::uint4>(&val[8], &input[tensorIndex + 8]);
      copyAs<sycl::uint4>(&val[12], &input[tensorIndex + 12]);
      copyAs<sycl::uint4>(&oth[0], &bias[biasIndex]);
      copyAs<sycl::uint4>(&oth[4], &bias[biasIndex + 4]);
      copyAs<sycl::uint4>(&oth[8], &bias[biasIndex + 8]);
      copyAs<sycl::uint4>(&oth[12], &bias[biasIndex + 12]);
      for (int i = 0; i < 16; i++) val[i] += oth[i];
    }
  }

  if (!oobThread) {
    if (skip != nullptr) {
      // Load from memory (16 elements a time)
      if (fp16) {
        sycl::half inp[8];
        copyAs<sycl::uint4>(&inp[0], &skip[tensorIndex]);
        for (int i = 0; i < 8; i++) oth[i] = (float)inp[i];
        copyAs<sycl::uint4>(&inp[0], &skip[tensorIndex + 8]);
        for (int i = 0; i < 8; i++) oth[i + 8] = (float)inp[i];
      } else {
        copyAs<sycl::uint4>(&oth[0], &skip[tensorIndex]);
        copyAs<sycl::uint4>(&oth[4], &skip[tensorIndex + 4]);
        copyAs<sycl::uint4>(&oth[8], &skip[tensorIndex + 8]);
        copyAs<sycl::uint4>(&oth[12], &skip[tensorIndex + 12]);
      }
    }
  }

  // 1. Compute mean
  float s = 0;
  if (!oobThread)
    if (skip != nullptr) {
      for (int i = 0; i < 16; i++) {
        val[i] = activate(val[i], act) * alpha + oth[i];
        s += val[i];
      }
    } else {
      for (int i = 0; i < 16; i++) {
        val[i] = activate(val[i], act) * alpha;
        s += val[i];
      }
    }

  s = shared_sum_for_layer_norm(s, item_ct1, sum);
  float mean = s / C;

  // 2. Compute varience
  s = 0;
  if (!oobThread)
    for (int i = 0; i < 16; i++) {
      float d = val[i] - mean;
      float d_sq = d * d;
      s += d_sq;
    }
  s = shared_sum_for_layer_norm(s, item_ct1, sum);
  float var = s / C;

  if (!oobThread) {
    // Load from memory (16 elements a time)
    if (fp16) {
      sycl::half inp[8];
      copyAs<sycl::uint4>(&inp[0], &gammas[biasIndex]);
      for (int i = 0; i < 8; i++) oth[i] = (float)inp[i];
      copyAs<sycl::uint4>(&inp[0], &gammas[biasIndex + 8]);
      for (int i = 0; i < 8; i++) oth[i + 8] = (float)inp[i];
    } else {
      copyAs<sycl::uint4>(&oth[0], &gammas[biasIndex]);
      copyAs<sycl::uint4>(&oth[4], &gammas[biasIndex + 4]);
      copyAs<sycl::uint4>(&oth[8], &gammas[biasIndex + 8]);
      copyAs<sycl::uint4>(&oth[12], &gammas[biasIndex + 12]);
    }
  }

  // 3. Normalize
  for (int i = 0; i < 16; i++) {
    float d = val[i] - mean;
    float norm = d / sycl::sqrt(var + ep);
    float op = norm * oth[i];
    val[i] = op;
  }

  if (!oobThread) {
    // Load from memory (16 elements a time)
    if (fp16) {
      sycl::half inp[8];
      copyAs<sycl::uint4>(&inp[0], &betas[biasIndex]);
      for (int i = 0; i < 8; i++) oth[i] = (float)inp[i];
      copyAs<sycl::uint4>(&inp[0], &betas[biasIndex + 8]);
      for (int i = 0; i < 8; i++) oth[i + 8] = (float)inp[i];
    } else {
      copyAs<sycl::uint4>(&oth[0], &betas[biasIndex]);
      copyAs<sycl::uint4>(&oth[4], &betas[biasIndex + 4]);
      copyAs<sycl::uint4>(&oth[8], &betas[biasIndex + 8]);
      copyAs<sycl::uint4>(&oth[12], &betas[biasIndex + 12]);
    }
  }

  for (int i = 0; i < 16; i++) {
    val[i] += oth[i];
  }

  if (!oobThread) {
    // Write to memory
    if (fp16) {
      sycl::half op[8];
      for (int i = 0; i < 8; i++) op[i] = (sycl::half)val[i];
      copyAs<sycl::uint4>(&output[tensorIndex], &op[0]);
      for (int i = 0; i < 8; i++) op[i] = (sycl::half)val[i + 8];
      copyAs<sycl::uint4>(&output[tensorIndex + 8], &op[0]);
    } else {
      copyAs<sycl::uint4>(&output[tensorIndex], &val[0]);
      copyAs<sycl::uint4>(&output[tensorIndex + 4], &val[4]);
      copyAs<sycl::uint4>(&output[tensorIndex + 8], &val[8]);
      copyAs<sycl::uint4>(&output[tensorIndex + 12], &val[12]);
    }
    if (quantized_out != nullptr) {
      for (int i = 0; i < 16; i += 4) {
        sycl::uchar4 q;
        for (int j = 0; j < 4; ++j) {
          const float qf = sycl::clamp(
              sycl::rint(val[i + j] * inv_scale + zero_point), 0.0f, 255.0f);
          q[j] = static_cast<uint8_t>(qf);
        }
        *reinterpret_cast<sycl::uchar4*>(
            quantized_out + tensorIndex + i) = q;
      }
    }
  }
}

// add (optional) skip connection to input, and then perform Layer normalization
// normalization is done across C dimension (i.e, sums and std deviations taken
// over elements in C dim)
template <typename T>
void LayerNorm(int N, int C, T* output, const T* input, const T* bias,
               const T* skip, const T* gammas, const T* betas, float ep,
               float alpha, ActivationFunction act, sycl::queue &sycl_queue,
               uint8_t* quantized_out, float inv_scale, float zero_point) {
  // process 4 elements per thread to achieve close to peak memory bandwidth
  if (C % 16 != 0) throw Exception("unsupported filter size");
  if (C > 8192) throw Exception("unsupported filter size");

  sycl::range<3> blockDim(1, 1, 1), gridDim(1, 1, 1);
  blockDim[2] = 32;
  blockDim[1] = DivUp(C / 16, 32);
  blockDim[0] = 1;
  gridDim[2] = N;
  gridDim[1] = 1;
  gridDim[0] = 1;

  /*
  DPCT1049:17: The work-group size passed to the SYCL kernel may exceed the
  limit. To get the device limit, query info::device::max_work_group_size.
  Adjust the work-group size if needed.
  */
  {
    
    sycl_queue.submit([&](sycl::handler& cgh) {
      sycl::local_accessor<float, 2> sum_acc_ct1(sycl::range<2>(16, 16), cgh);

      cgh.parallel_for(
          sycl::nd_range<3>(gridDim * blockDim, blockDim),
          [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(
              SYCL_SUB_GROUP_SIZE)]] {
            layer_norm_kernel<T>(N, C, output, input, bias, skip, gammas, betas,
                                 ep, alpha, act, quantized_out, inv_scale,
                                 zero_point, item_ct1, sum_acc_ct1);
          });
    });
  }
}

// Phase-3 Front A: fused LayerNorm + dynamic per-row INT8 quantize. The LN
// math below is a verbatim copy of layer_norm_kernel (do not diverge it);
// only the epilogue differs (rounded-value absmax/scales + u8 writes).
// Bit-exact vs the unfused pair: absmax and q operate on the rounded T
// outputs with the quantizeSymmetricS8PerRow contract (scale =
// max(absmax,1e-6)/127, q = clamp(rint(x/scale),-127,127) as u8 q+128;
// max is order-independent, so the different reduction shape is exact).
// quant_subrows splits each LN row into contiguous sub-rows for the
// absmax/scales (1 = whole row).
template <typename T>
void layer_norm_quantize_dyn_row_kernel(
    int N, int C, T* output, const T* input, const T* bias, const T* skip,
    const T* gammas, const T* betas, float ep, float alpha,
    ActivationFunction act, uint8_t* quantized_out, float* row_scales,
    int quant_subrows, const sycl::nd_item<3>& item_ct1,
    sycl::local_accessor<float, 2> sum, sycl::local_accessor<float, 1> maxred) {
  int n = item_ct1.get_group(2) * item_ct1.get_local_range(0) +
          item_ct1.get_local_id(0);
  if (n >= N) return;
  int c = (item_ct1.get_local_id(1) * 32 + item_ct1.get_local_id(2)) * 16;
  bool oobThread = c >= C;

  int biasIndex = c;
  int tensorIndex = n * C + c;

  float val[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  float oth[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};

  const bool fp16 = std::is_same<sycl::half, T>::value;
  if (!oobThread) {
    // Load from memory (16 elements a time)
    if (fp16) {
      sycl::half inp[8];
      copyAs<sycl::uint4>(&inp[0], &input[tensorIndex]);
      for (int i = 0; i < 8; i++) val[i] = (float)inp[i];
      copyAs<sycl::uint4>(&inp[0], &input[tensorIndex + 8]);
      for (int i = 0; i < 8; i++) val[i + 8] = (float)inp[i];
      copyAs<sycl::uint4>(&inp[0], &bias[biasIndex]);
      for (int i = 0; i < 8; i++) oth[i] = (float)inp[i];
      copyAs<sycl::uint4>(&inp[0], &bias[biasIndex + 8]);
      for (int i = 0; i < 8; i++) oth[i + 8] = (float)inp[i];
      for (int i = 0; i < 16; i++) val[i] += oth[i];
    } else {
      copyAs<sycl::uint4>(&val[0], &input[tensorIndex]);
      copyAs<sycl::uint4>(&val[4], &input[tensorIndex + 4]);
      copyAs<sycl::uint4>(&val[8], &input[tensorIndex + 8]);
      copyAs<sycl::uint4>(&val[12], &input[tensorIndex + 12]);
      copyAs<sycl::uint4>(&oth[0], &bias[biasIndex]);
      copyAs<sycl::uint4>(&oth[4], &bias[biasIndex + 4]);
      copyAs<sycl::uint4>(&oth[8], &bias[biasIndex + 8]);
      copyAs<sycl::uint4>(&oth[12], &bias[biasIndex + 12]);
      for (int i = 0; i < 16; i++) val[i] += oth[i];
    }
  }

  if (!oobThread) {
    if (skip != nullptr) {
      // Load from memory (16 elements a time)
      if (fp16) {
        sycl::half inp[8];
        copyAs<sycl::uint4>(&inp[0], &skip[tensorIndex]);
        for (int i = 0; i < 8; i++) oth[i] = (float)inp[i];
        copyAs<sycl::uint4>(&inp[0], &skip[tensorIndex + 8]);
        for (int i = 0; i < 8; i++) oth[i + 8] = (float)inp[i];
      } else {
        copyAs<sycl::uint4>(&oth[0], &skip[tensorIndex]);
        copyAs<sycl::uint4>(&oth[4], &skip[tensorIndex + 4]);
        copyAs<sycl::uint4>(&oth[8], &skip[tensorIndex + 8]);
        copyAs<sycl::uint4>(&oth[12], &skip[tensorIndex + 12]);
      }
    }
  }

  // 1. Compute mean
  float s = 0;
  if (!oobThread)
    if (skip != nullptr) {
      for (int i = 0; i < 16; i++) {
        val[i] = activate(val[i], act) * alpha + oth[i];
        s += val[i];
      }
    } else {
      for (int i = 0; i < 16; i++) {
        val[i] = activate(val[i], act) * alpha;
        s += val[i];
      }
    }

  s = shared_sum_for_layer_norm(s, item_ct1, sum);
  float mean = s / C;

  // 2. Compute varience
  s = 0;
  if (!oobThread)
    for (int i = 0; i < 16; i++) {
      float d = val[i] - mean;
      float d_sq = d * d;
      s += d_sq;
    }
  s = shared_sum_for_layer_norm(s, item_ct1, sum);
  float var = s / C;

  if (!oobThread) {
    // Load from memory (16 elements a time)
    if (fp16) {
      sycl::half inp[8];
      copyAs<sycl::uint4>(&inp[0], &gammas[biasIndex]);
      for (int i = 0; i < 8; i++) oth[i] = (float)inp[i];
      copyAs<sycl::uint4>(&inp[0], &gammas[biasIndex + 8]);
      for (int i = 0; i < 8; i++) oth[i + 8] = (float)inp[i];
    } else {
      copyAs<sycl::uint4>(&oth[0], &gammas[biasIndex]);
      copyAs<sycl::uint4>(&oth[4], &gammas[biasIndex + 4]);
      copyAs<sycl::uint4>(&oth[8], &gammas[biasIndex + 8]);
      copyAs<sycl::uint4>(&oth[12], &gammas[biasIndex + 12]);
    }
  }

  // 3. Normalize
  for (int i = 0; i < 16; i++) {
    float d = val[i] - mean;
    float norm = d / sycl::sqrt(var + ep);
    float op = norm * oth[i];
    val[i] = op;
  }

  if (!oobThread) {
    // Load from memory (16 elements a time)
    if (fp16) {
      sycl::half inp[8];
      copyAs<sycl::uint4>(&inp[0], &betas[biasIndex]);
      for (int i = 0; i < 8; i++) oth[i] = (float)inp[i];
      copyAs<sycl::uint4>(&inp[0], &betas[biasIndex + 8]);
      for (int i = 0; i < 8; i++) oth[i + 8] = (float)inp[i];
    } else {
      copyAs<sycl::uint4>(&oth[0], &betas[biasIndex]);
      copyAs<sycl::uint4>(&oth[4], &betas[biasIndex + 4]);
      copyAs<sycl::uint4>(&oth[8], &betas[biasIndex + 8]);
      copyAs<sycl::uint4>(&oth[12], &betas[biasIndex + 12]);
    }
  }

  for (int i = 0; i < 16; i++) {
    val[i] += oth[i];
  }

  // 4. Fused dynamic per-row quantize over the rounded outputs.
  const int n_sub = quant_subrows < 1 ? 1 : quant_subrows;
  const int sub_cols = C / n_sub;
  const int lid1 = item_ct1.get_local_id(1);
  const int lid2 = item_ct1.get_local_id(2);
  const int flat_lid =
      lid1 * static_cast<int>(item_ct1.get_local_range(2)) + lid2;
  const int flat_lsz =
      static_cast<int>(item_ct1.get_local_range(1)) *
      static_cast<int>(item_ct1.get_local_range(2));
  T rnd[16];
  if (!oobThread) {
    for (int i = 0; i < 16; i++) rnd[i] = static_cast<T>(val[i]);
  }
  for (int st = 0; st < n_sub; ++st) {
    float thr_max = 0.0f;
    if (!oobThread) {
      const int lo = st * sub_cols - c;
      const int hi = (st + 1) * sub_cols - c;
      for (int i = 0; i < 16; i++) {
        if (i >= lo && i < hi) {
          const float a = sycl::fabs(static_cast<float>(rnd[i]));
          if (a > thr_max) thr_max = a;
        }
      }
    }
    maxred[st * flat_lsz + flat_lid] = thr_max;
  }
  item_ct1.barrier(sycl::access::fence_space::local_space);
  if (flat_lid == 0) {
    for (int st = 0; st < n_sub; ++st) {
      float row_max = 0.0f;
      for (int i = 0; i < flat_lsz; ++i) {
        const float v = maxred[st * flat_lsz + i];
        if (v > row_max) row_max = v;
      }
      float scale = row_max / 127.0f;
      if (!(scale >= 1e-6f)) scale = 1e-6f;
      row_scales[n * n_sub + st] = scale;
      maxred[st * flat_lsz] = scale;  // broadcast slot for the quantize below
    }
  }
  item_ct1.barrier(sycl::access::fence_space::local_space);

  if (!oobThread) {
    // fp16/fp32 output write (identical values to layer_norm_kernel).
    if (fp16) {
      copyAs<sycl::uint4>(&output[tensorIndex], &rnd[0]);
      copyAs<sycl::uint4>(&output[tensorIndex + 8], &rnd[8]);
    } else {
      copyAs<sycl::uint4>(&output[tensorIndex], &rnd[0]);
      copyAs<sycl::uint4>(&output[tensorIndex + 4], &rnd[4]);
      copyAs<sycl::uint4>(&output[tensorIndex + 8], &rnd[8]);
      copyAs<sycl::uint4>(&output[tensorIndex + 12], &rnd[12]);
    }
    // u8 quantize write (same contract as quantizeSymmetricS8PerRow).
    for (int i = 0; i < 16; i += 4) {
      sycl::uchar4 q;
      for (int j = 0; j < 4; ++j) {
        const int sub =
            (c + i + j) / sub_cols >= n_sub ? n_sub - 1 : (c + i + j) / sub_cols;
        const float inv = 1.0f / maxred[sub * flat_lsz];
        float qf = sycl::rint(static_cast<float>(rnd[i + j]) * inv);
        if (qf > 127.0f) qf = 127.0f;
        if (qf < -127.0f) qf = -127.0f;
        q[j] = static_cast<uint8_t>(static_cast<int>(qf) + 128);
      }
      *reinterpret_cast<sycl::uchar4*>(quantized_out + tensorIndex + i) = q;
    }
  }
}

template <typename T>
void LayerNormQuantizeDynRow(int N, int C, T* output, const T* input,
                             const T* bias, const T* skip, const T* gammas,
                             const T* betas, float ep, float alpha,
                             ActivationFunction act, uint8_t* quantized_out,
                             float* row_scales, int quant_subrows,
                             sycl::queue& sycl_queue) {
  // Same launch geometry as LayerNorm (one work-group per row).
  if (C % 16 != 0) throw Exception("unsupported filter size");
  if (C > 8192) throw Exception("unsupported filter size");

  sycl::range<3> blockDim(1, 1, 1), gridDim(1, 1, 1);
  blockDim[2] = 32;
  blockDim[1] = DivUp(C / 16, 32);
  blockDim[0] = 1;
  gridDim[2] = N;
  gridDim[1] = 1;
  gridDim[0] = 1;

  {
    const int flat_lsz = blockDim[1] * blockDim[2];
    const int n_sub = quant_subrows < 1 ? 1 : quant_subrows;
    sycl_queue.submit([&](sycl::handler& cgh) {
      sycl::local_accessor<float, 2> sum_acc_ct1(sycl::range<2>(16, 16), cgh);
      sycl::local_accessor<float, 1> max_acc_ct1(
          sycl::range<1>(static_cast<size_t>(n_sub) * flat_lsz), cgh);

      cgh.parallel_for(
          sycl::nd_range<3>(gridDim * blockDim, blockDim),
          [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(
              SYCL_SUB_GROUP_SIZE)]] {
            layer_norm_quantize_dyn_row_kernel<T>(
                N, C, output, input, bias, skip, gammas, betas, ep, alpha, act,
                quantized_out, row_scales, n_sub, item_ct1, sum_acc_ct1,
                max_acc_ct1);
          });
    });
  }
}

// Compute promotion logits in a single kernel
// keys matrix is of N * 64 * C (but we use only last 8 from the 'rows'
// dimension, so N * 8 * C)
// ppo matrix is 4 * C (weights for dense layer / matrix multiplication)
// policy_attn_logits matrix is N * 64 * 64, but we use only 8x8 part of it
// from each batch dimension (so, N * 8 * 8)
// output matrix (promotion logits) is of N * 8 * 24 size
template <typename T>
void promotion_logits_kernel(int C, T* output, const T* keys,
                                        const T* ppo,
                                        const T* policy_attn_logits,
                                        const sycl::nd_item<3> &item_ct1,
                                        sycl::local_accessor<float, 2> promotion_offsets) {
  constexpr int output_stride = 64 * 64 + 8 * 24;
  int n = item_ct1.get_group(2);     // [0..N)
  int y = item_ct1.get_local_id(1);  // [0..8)
  int x = item_ct1.get_local_id(2);  // [0..24)     // Can split into 8 * 3

  int threadInGroup = item_ct1.get_local_id(1) * 24 + item_ct1.get_local_id(2);

  // phase 1 : compute promotion_offsets by multiplying keys and ppo matrices
  const T* keys_start =
      keys + n * 64 * C + C * 56;  // we are interested only in last 8 out of 64
                                   // 'rows' of keys matrix

  // only 32 threads out of 192 in the group are active in this phase, and each
  // thread computes one element of the promotion_offsets matrix
  // TODO: opt idea1, can use more threads to reduce the length of the loop for
  // the matrix multiply (do parallel reduction of partial sums later)
  //       opt idea2, the below loop for matrix mul has very poor memory access
  //       pattern, can do the loop over 32, and do parallel reductions
  if (threadInGroup < 32) {
    int x = threadInGroup % 4;
    int y = threadInGroup / 4;

    float S = 0;
    for (int i = 0; i < C;
         i++) {  // TODO: modify to loop over 32 instead of C (doing parallel
                 // reductions for the 32 sums)
      float a = (float)keys_start[y * C + i];
      float b =
          (float)ppo[x * C + i];  // weight matrix is transposed (col major)
      S += a * b;
    }

    // write the product (promotion_offsets) in shared memory
    promotion_offsets[x][y] = S;
  }

  /*
  DPCT1065:69: Consider replacing sycl::nd_item::barrier() with
  sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
  performance if there is no access to global memory.
  */
  item_ct1.barrier(sycl::access::fence_space::local_space);

  // phase 2: add the last "row" to the other 3
  // #knight offset is added to the other three
  // promotion_offsets = promotion_offsets[:, :3, :] + promotion_offsets[:, 3:4,
  // :]
  // Only 24 threads in the group are active in this phase
  if (threadInGroup < 32) {
    int x = threadInGroup % 4;
    int y = threadInGroup / 4;
    if (x < 3) {
      promotion_offsets[x][y] += promotion_offsets[3][y];
    }
  }

  
  item_ct1.barrier(sycl::access::fence_space::local_space);

  // phase 3: add 8x8 chunk of policy_attn_logits matrix to promotion offsets
  //          the output is 3x8x8 (written as 8 * 24)
  // All threads are active in this phase and they compute one element each
  int w = x / 3;
  int c = x % 3;

  // n_promo_logits = matmul_qk[:, -16:-8, -8:]  # default traversals from rank
  // 7 to rank 8
  float n_promo_logit =
      (float)policy_attn_logits[n * output_stride + (48 + y) * 64 + (56 + w)];
  float promo_offset = promotion_offsets[c][w];

  float op = n_promo_logit + promo_offset;

  output[n * output_stride + threadInGroup] = (T)op;
}

template <typename T>
void ComputePromotionLogits(int N, int C, T* output, const T* keys,
                            const T* ppo, const T* policy_attn_logits, sycl::queue &sycl_queue) {
  // N blocks
  // 8 * 24 threads
  // Each thread computes a single output element
  sycl::range<3> blockDim(1, 8, 24);
  sycl_queue.submit([&](sycl::handler& cgh) {
    sycl::local_accessor<float, 2> promotion_offsets_acc_ct1(
        sycl::range<2>(4, 8), cgh);

    cgh.parallel_for(
        sycl::nd_range<3>(sycl::range<3>(1, 1, N) * blockDim, blockDim),
        [=](sycl::nd_item<3> item_ct1) {
          promotion_logits_kernel<T>(C, output, keys, ppo, policy_attn_logits,
                                     item_ct1, promotion_offsets_acc_ct1);
        });
  });
}

template <typename T>
void preprocess_for_attention_body_kernel(
    T* output, const T* input, const T* encoding, int input_size,
    int encoding_size, bool is_pe_dense_embedding,
    const sycl::nd_item<3> &item_ct1) {
  int n = item_ct1.get_group(2);
  int hw = item_ct1.get_group(1);
  int c = item_ct1.get_local_id(2) +
          item_ct1.get_local_range(2) * item_ct1.get_group(0);
  if (c >= input_size + encoding_size) return;

  T op;
  if (c >= input_size) {
    // concatenate from position encoding array
    if (is_pe_dense_embedding) {
      op = (T)(encoding[n * 64 * encoding_size + hw * encoding_size + (c - input_size)]);
    } else {
      op = (T)(encoding[64 * hw + (c - input_size)]);
    }
  } else {
    op = input[n * input_size * 64 + c * 64 + hw];  // nchw
  }

  int outputC = input_size + encoding_size;

  // convert to nhwc
  output[n * 64 * outputC + hw * outputC + c] = op;
}

template <typename T>
void inputPreprocessForAttentionBody(T* output, const T* input,
                                     const T* encoding, int N, int input_size,
                                     int encoding_size,
                                     bool is_pe_dense_embedding,
                                     sycl::queue &sycl_queue) {
  // N * 64 blocks
  // (kInputPlanes + kNumPosEncodingChannels) threads
  // Each thread computes a single output element
  sycl::range<3> gridSize = sycl::range<3>(1, 64, N);
  sycl::range<3> blockSize(1, 1, 1);
  blockSize[2] = sycl::min(input_size + encoding_size, 512);
  blockSize[1] = 1;
  blockSize[0] = 1;
  gridSize[0] = DivUp(input_size + encoding_size, blockSize[2]);

  sycl_queue.parallel_for(
      sycl::nd_range<3>(gridSize * blockSize, blockSize),
      [=](sycl::nd_item<3> item_ct1) {
        preprocess_for_attention_body_kernel<T>(output, input, encoding,
                                                input_size, encoding_size,
                                                is_pe_dense_embedding, item_ct1);
      });
}

template <typename T>
void input_gating_kernel(T* output, const T* input, const T* mult,
                                    const T* add, int HW, int C,
                                    const sycl::nd_item<3> &item_ct1) {
  int n_offset = item_ct1.get_group(0) * HW * C;
  int idx = item_ct1.get_local_id(1) * C +
            item_ct1.get_group(2) * item_ct1.get_local_range(2) +
            item_ct1.get_local_id(2);  // index in input
  int idxT = (item_ct1.get_group(2) * item_ct1.get_local_range(2) +
              item_ct1.get_local_id(2)) *
                 HW +
             item_ct1.get_local_id(
                 1);  // index in transposed weights arrays mult and add.

  if (idx < HW * C) {
    // Combine multiply gating, add gating and weights transpose.
    float op =
        (float)input[n_offset + idx] * (float)mult[idxT] + (float)add[idxT];
    output[n_offset + idx] = (T)op;
  }
}

template <typename T>
void applyInputGating(T* output, const T* input, const T* mult, const T* add,
                      int N, int HW, int C, sycl::queue &sycl_queue) {
  // Multiple blocks to fit into each input area / volume
  // Block x position indicates horizontal section of area
  // Block y position indicates batch
  // Each thread computes a single output element
  sycl::range<3> blockSize(1, 1, 1), gridSize(1, 1, 1);
  blockSize[2] = DivUp(512, HW);
  blockSize[1] = HW;
  blockSize[0] = 1;
  gridSize[2] = DivUp(C, blockSize[2]);
  gridSize[1] = 1;
  gridSize[0] = N;
  
  sycl_queue.parallel_for(sycl::nd_range<3>(gridSize * blockSize, blockSize),
                       [=](sycl::nd_item<3> item_ct1) {
                         input_gating_kernel<T>(output, input, mult, add, HW, C,
                                                item_ct1);
                       });
}

template<typename T, int kWorkPerThread>
static void genOffsetPointers_kernel(T** offsets, int heads, int block_size,
                                     int depth, int d_model, T* k, T* q, T* b1,
                                     T* v, T* b2,
                                     const sycl::nd_item<1>& item_ct) {
  const int i = item_ct.get_global_id(0) * kWorkPerThread;
  if (i >= block_size) return;
  const int h = i % heads;
  const int n = i / heads;
  int w;
  T* res[kWorkPerThread];
  for (w = 0; w < kWorkPerThread; w++) {
    res[w] = k + h * depth + 64 * d_model * n + w * depth;
    offsets[i + w] = res[w];
  }

  for (w = 0; w < kWorkPerThread; w++) {
    res[w] = q + h * depth + 64 * d_model * n + w * depth;
    offsets[i + w + block_size] = res[w];
  }

  for (w = 0; w < kWorkPerThread; w++) {
    res[w] = b1 + i * 64 * 64 + w * 64 * 64;
    offsets[i + w + 2 * block_size] = res[w];
  }

  for (w = 0; w < kWorkPerThread; w++) {
    res[w] = v + h * depth + 64 * d_model * n + w * depth;
    offsets[i + w + 3 * block_size] = res[w];
  }

  for (w = 0; w < kWorkPerThread; w++) {
    res[w] =  b2 + h * depth + 64 * d_model * n + w * depth;
    offsets[i + w + 4 * block_size] = res[w];
  }
}

template <typename T>
void genOffsetPointers(T** offsets, int heads, int max_batch, int depth,
                       int d_model, T* k, T* q, T* b1,
                       T* v, T* b2, sycl::queue& sycl_queue) {
  const int block_size = heads * max_batch;
  // Process two elements per thread to use 128 bit store instructions.
  constexpr int kWorkPerThread = 2;
  constexpr int kWorkGroupSize = 128;
  if (block_size % kWorkPerThread != 0) {
    // Handle odd block sizes.
    sycl::range<1> global(DivUp(block_size, kWorkGroupSize));
    sycl::range<1> local(kWorkGroupSize);
    sycl_queue.parallel_for(sycl::nd_range<1>(global*local, local),
        [=](sycl::nd_item<1> item_ct) {
        genOffsetPointers_kernel<T, 1>(offsets, heads, block_size,
                                       depth, d_model, k, q, b1,
                                       v, b2, item_ct);
        });
  } else {
    // Handle even block size
    sycl::range<1> global(DivUp(block_size, kWorkGroupSize*kWorkPerThread));
    sycl::range<1> local(kWorkGroupSize);
    sycl_queue.parallel_for(sycl::nd_range<1>(global*local, local),
        [=](sycl::nd_item<1> item_ct) {
        genOffsetPointers_kernel<T, kWorkPerThread>(offsets, heads, block_size,
                                                    depth, d_model, k, q, b1,
                                                    v, b2, item_ct);
        });
  }
}

// Template instantiation.
template void copyTypeConverted<sycl::half, float>(sycl::half* op, float* ip, int N, sycl::queue &sycl_queue);
template void copyTypeConverted<float, sycl::half>(float* op, sycl::half* ip, int N, sycl::queue &sycl_queue);
template void copyTypeConverted<float, float>(float* op, float* ip, int N, sycl::queue &sycl_queue);
template void copyTypeConverted<sycl::half, sycl::half>(sycl::half* op, sycl::half* ip, int N, sycl::queue &sycl_queue);

template void batchNorm<float>(float* output, const float* input,
                               const float* skipInput, int N, int C, int H,
                               int W, float* means, float* var_multipliers,
                               ActivationFunction activation, sycl::queue &sycl_queue);

template void batchNorm<sycl::half>(sycl::half* output, const sycl::half* input,
                              const sycl::half* skipInput, int N, int C, int H, int W,
                              float* means, float* var_multipliers,
                              ActivationFunction activation, sycl::queue &sycl_queue);

template void addVectors<float>(float* c, float* a, float* b, int size,
                                int asize, int bsize, ActivationFunction act, sycl::queue &sycl_queue);

template void addVectors<sycl::half>(sycl::half* c, sycl::half* a, sycl::half* b, int size, int asize,
                               int bsize, ActivationFunction act, sycl::queue &sycl_queue);

template void addVectorsHNC_NHC<float>(float* a, float* b, int N, int H, int C, sycl::queue &sycl_queue);
template void addVectorsHNC_NHC<sycl::half>(sycl::half* a, sycl::half* b, int N, int H, int C, sycl::queue &sycl_queue);

template void addBiasBatched<float>(float* output, const float* input,
                                    const float* bias, int Batch, int N, int C,
                                    ActivationFunction activation, sycl::queue &sycl_queue);

template void addBiasBatched<sycl::half>(sycl::half* output, const sycl::half* input,
                                   const sycl::half* bias, int Batch, int N, int C,
                                   ActivationFunction activation, sycl::queue &sycl_queue);

template void addBiasBatched<float>(float* output, const float* input,
                                    const float* bias, int Batch, int N, int C,
                                    int Nstride, ActivationFunction activation, sycl::queue &sycl_queue);

template void addBiasBatched<sycl::half>(sycl::half* output, const sycl::half* input,
                                   const sycl::half* bias, int Batch, int N, int C,
                                   int Nstride, ActivationFunction activation, sycl::queue &sycl_queue);

template void addBias_NCHW<float>(float* c, float* a, float* b, int N, int C,
                                  int H, int W, ActivationFunction activation, sycl::queue &sycl_queue);

template void addBias_NCHW<sycl::half>(sycl::half* c, sycl::half* a, sycl::half* b, int N, int C, int H,
                                 int W, ActivationFunction activation, sycl::queue &sycl_queue);

template void globalAvgPool<float>(int N, int C, float* output,
                                   const float* input,
                                   const float* prevLayerBias, bool nhwc, sycl::queue &sycl_queue);

template void globalAvgPool<sycl::half>(int N, int C, sycl::half* output, const sycl::half* input,
                                  const sycl::half* prevLayerBias, bool nhwc, sycl::queue &sycl_queue);

template void globalScale<float>(int N, int C, float* output,
                                 const float* input, const float* scaleBias,
                                 const float* prevLayerBias, bool nhwc,
                                 ActivationFunction activation, sycl::queue &sycl_queue);

template void globalScale<sycl::half>(int N, int C, sycl::half* output, const sycl::half* input,
                                const sycl::half* scaleBias,
                                const sycl::half* prevLayerBias, bool nhwc,
                                ActivationFunction activation, sycl::queue &sycl_queue);

template void PolicyMap<float>(int N, float* output, const float* input,
                               const short* indices, int inputSize,
                               int usedSize, int outputSize, sycl::queue &sycl_queue);

template void PolicyMap<sycl::half>(int N, sycl::half* output, const sycl::half* input,
                              const short* indices, int inputSize, int usedSize,
                              int outputSize, sycl::queue &sycl_queue);

template void FilterTransform<float>(int N, int C, float* transformedFilter,
                                     const float* filter, sycl::queue &sycl_queue);

template void InputTransform<float, true>(int N, int C,
                                          float* transformed_input,
                                          const float* input, sycl::queue &sycl_queue);

template void InputTransform<float, false>(int N, int C,
                                           float* transformed_input,
                                           const float* input, sycl::queue &sycl_queue);

template void OutputTransform<float, true, ACTIVATION_RELU, true, true, false,
                              false>(int N, int C, int se_K, float* output,
                                     const float* input, const float* skip,
                                     const float* bias, const float* w1,
                                     const float* b1, const float* w2,
                                     const float* b2, sycl::queue &sycl_queue);

template void
OutputTransform<float, false, ACTIVATION_RELU, true, true, false, false>(

    int N, int C, int se_K, float* output, const float* input,
    const float* skip, const float* bias, const float* w1, const float* b1,
    const float* w2, const float* b2, sycl::queue &sycl_queue);

template void OutputTransform<float, true, ACTIVATION_RELU, true, true, true,
                              false>(int N, int C, int se_K, float* output,
                                     const float* input, const float* skip,
                                     const float* bias, const float* w1,
                                     const float* b1, const float* w2,
                                     const float* b2, sycl::queue &sycl_queue);

template void OutputTransform<float, false, ACTIVATION_RELU, true, true, true,
                              false>(int N, int C, int se_K, float* output,
                                     const float* input, const float* skip,
                                     const float* bias, const float* w1,
                                     const float* b1, const float* w2,
                                     const float* b2, sycl::queue &sycl_queue);

template void OutputTransform<float, false, ACTIVATION_RELU, true, false, false,
                              false>(int N, int C, int se_K, float* output,
                                     const float* input, const float* skip,
                                     const float* bias, const float* w1,
                                     const float* b1, const float* w2,
                                     const float* b2, sycl::queue &sycl_queue);

template void OutputTransform<float, false, ACTIVATION_RELU, true, false, false,
                              true>(int N, int C, int se_K, float* output,
                                    const float* input, const float* skip,
                                    const float* bias, const float* w1,
                                    const float* b1, const float* w2,
                                    const float* b2, sycl::queue &sycl_queue);

template void OutputTransform<float, true, ACTIVATION_RELU, true, true, true,
                              true>(int N, int C, int se_K, float* output,
                                    const float* input, const float* skip,
                                    const float* bias, const float* w1,
                                    const float* b1, const float* w2,
                                    const float* b2, sycl::queue &sycl_queue);

template void OutputTransform<float, true, ACTIVATION_MISH, true, true, false,
                              false>(int N, int C, int se_K, float* output,
                                     const float* input, const float* skip,
                                     const float* bias, const float* w1,
                                     const float* b1, const float* w2,
                                     const float* b2, sycl::queue &sycl_queue);

template void OutputTransform<float, false, ACTIVATION_MISH, true, true, false,
                              false>(int N, int C, int se_K, float* output,
                                     const float* input, const float* skip,
                                     const float* bias, const float* w1,
                                     const float* b1, const float* w2,
                                     const float* b2, sycl::queue &sycl_queue);

template void OutputTransform<float, true, ACTIVATION_MISH, true, true, true,
                              false>(int N, int C, int se_K, float* output,
                                     const float* input, const float* skip,
                                     const float* bias, const float* w1,
                                     const float* b1, const float* w2,
                                     const float* b2, sycl::queue &sycl_queue);

template void OutputTransform<float, false, ACTIVATION_MISH, true, true, true,
                              false>(int N, int C, int se_K, float* output,
                                     const float* input, const float* skip,
                                     const float* bias, const float* w1,
                                     const float* b1, const float* w2,
                                     const float* b2, sycl::queue &sycl_queue);

template void OutputTransform<float, false, ACTIVATION_MISH, true, false, false,
                              false>(int N, int C, int se_K, float* output,
                                     const float* input, const float* skip,
                                     const float* bias, const float* w1,
                                     const float* b1, const float* w2,
                                     const float* b2, sycl::queue &sycl_queue);

template void OutputTransform<float, false, ACTIVATION_MISH, true, false, false,
                              true>(int N, int C, int se_K, float* output,
                                    const float* input, const float* skip,
                                    const float* bias, const float* w1,
                                    const float* b1, const float* w2,
                                    const float* b2, sycl::queue &sycl_queue);

template void OutputTransform<float, true, ACTIVATION_MISH, true, true, true,
                              true>(int N, int C, int se_K, float* output,
                                    const float* input, const float* skip,
                                    const float* bias, const float* w1,
                                    const float* b1, const float* w2,
                                    const float* b2, sycl::queue &sycl_queue);

template void OutputTransform<float, false, ACTIVATION_NONE, true, false, false,
                              false>(int N, int C, int se_K, float* output,
                                     const float* input, const float* skip,
                                     const float* bias, const float* w1,
                                     const float* b1, const float* w2,
                                     const float* b2, sycl::queue &sycl_queue);

template void OutputInputTransform<float, true, ACTIVATION_RELU, true, true>(
    int N, int C, int se_K, float* output, const float* input,
    const float* skip, const float* bias, const float* w1, const float* b1,
    const float* w2, const float* b2, sycl::queue &sycl_queue);

template void OutputInputTransform<float, false, ACTIVATION_RELU, true, true>(
    int N, int C, int se_K, float* output, const float* input,
    const float* skip, const float* bias, const float* w1, const float* b1,
    const float* w2, const float* b2, sycl::queue &sycl_queue);

template void OutputInputTransform<float, false, ACTIVATION_RELU, true, false>(
    int N, int C, int se_K, float* output, const float* input,
    const float* skip, const float* bias, const float* w1, const float* b1,
    const float* w2, const float* b2, sycl::queue &sycl_queue);

template void OutputInputTransform<float, true, ACTIVATION_MISH, true, true>(
    int N, int C, int se_K, float* output, const float* input,
    const float* skip, const float* bias, const float* w1, const float* b1,
    const float* w2, const float* b2, sycl::queue &sycl_queue);

template void OutputInputTransform<float, false, ACTIVATION_MISH, true, true>(
    int N, int C, int se_K, float* output, const float* input,
    const float* skip, const float* bias, const float* w1, const float* b1,
    const float* w2, const float* b2, sycl::queue &sycl_queue);

template void OutputInputTransform<float, false, ACTIVATION_MISH, true, false>(
    int N, int C, int se_K, float* output, const float* input,
    const float* skip, const float* bias, const float* w1, const float* b1,
    const float* w2, const float* b2, sycl::queue &sycl_queue);

template void Softmax<sycl::half>(int N, int C, sycl::half* output, const sycl::half* input,
                            const sycl::half* input2, sycl::queue &sycl_queue);

template void Softmax<float>(int N, int C, float* output, const float* input,
                             const float* input2, sycl::queue &sycl_queue);

template void LayerNorm<sycl::half>(int N, int C, sycl::half* output, const sycl::half* input,
                              const sycl::half* bias, const sycl::half* skip,
                              const sycl::half* gammas, const sycl::half* betas, float ep,
                              float alpha, ActivationFunction act, sycl::queue &sycl_queue,
                              uint8_t* quantized_out, float inv_scale,
                              float zero_point);

template void LayerNorm<float>(int N, int C, float* output, const float* input,
                               const float* bias, const float* skip,
                               const float* gammas, const float* betas,
                               float ep, float alpha, ActivationFunction act, sycl::queue &sycl_queue,
                               uint8_t* quantized_out, float inv_scale,
                               float zero_point);

template void LayerNormQuantizeDynRow<sycl::half>(
    int N, int C, sycl::half* output, const sycl::half* input,
    const sycl::half* bias, const sycl::half* skip, const sycl::half* gammas,
    const sycl::half* betas, float ep, float alpha, ActivationFunction act,
    uint8_t* quantized_out, float* row_scales, int quant_subrows,
    sycl::queue& sycl_queue);

template void LayerNormQuantizeDynRow<float>(
    int N, int C, float* output, const float* input, const float* bias,
    const float* skip, const float* gammas, const float* betas, float ep,
    float alpha, ActivationFunction act, uint8_t* quantized_out,
    float* row_scales, int quant_subrows, sycl::queue& sycl_queue);

template void ComputePromotionLogits<sycl::half>(int N, int C, sycl::half* output,
                                           const sycl::half* keys, const sycl::half* ppo,
                                           const sycl::half* policy_attn_logits, sycl::queue &sycl_queue);

template void ComputePromotionLogits<float>(int N, int C, float* output,
                                            const float* keys, const float* ppo,
                                            const float* policy_attn_logits, sycl::queue &sycl_queue);

template <typename T>
void ScalePlane109(T* data, int rows, int cols, sycl::queue& sycl_queue) {
  // Wave-3 P3c SQ109: INT8 ip_emb weights carry x100 in the plane-109 column,
  // so the runtime divides input plane 109 by 100 before static uint8
  // quantize. In-place on the ip_emb GEMM input buffer, which is dead after
  // the GEMM (see AttentionBody::Eval); 100% GPU.
  if (rows <= 0 || cols <= 109) return;
  constexpr int kPlane = 109;
  constexpr float kInv100 = 0.01f;
  sycl_queue.parallel_for(
      sycl::range<1>(static_cast<size_t>(rows)), [=](sycl::id<1> idx) {
        const size_t r = idx[0];
        T* row = data + r * static_cast<size_t>(cols);
        row[kPlane] =
            static_cast<T>(static_cast<float>(row[kPlane]) * kInv100);
      });
}

template void ScalePlane109<sycl::half>(sycl::half* data, int rows, int cols,
                                        sycl::queue& sycl_queue);
template void ScalePlane109<float>(float* data, int rows, int cols,
                                   sycl::queue& sycl_queue);

template <typename T>
void ScalePlane109QuantizeU8(uint8_t* dst_u8, const T* src, int rows, int cols,
                             float inv_scale, int zp,
                             sycl::queue& sycl_queue) {
  // Phase-3 Front A: fused SQ109 scale + static uint8 quantize for ip_emb.
  // Bit-exact vs the unfused pair (ScalePlane109 + quantizeToU8): the plane
  // uses the same (T)((float)x*0.01f) rounding, then q = clamp(
  // rint(x*inv_scale)+zp, 0, 255). 100% GPU.
  if (rows <= 0 || cols <= 109) return;
  constexpr int kPlane = 109;
  constexpr float kScale = 0.01f;
  const float fzp = static_cast<float>(zp);
  const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(cols);
  const int kBlockSize = 256;
  const int blocks = DivUp(static_cast<int>(total), kBlockSize);
  sycl_queue.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(blocks) *
                                       kBlockSize),
                        sycl::range<1>(kBlockSize)),
      [=](sycl::nd_item<1> item) {
        const size_t tid = item.get_global_linear_id();
        if (tid >= total) return;
        float v = static_cast<float>(src[tid]);
        if (static_cast<int>(tid % static_cast<size_t>(cols)) == kPlane) {
          v = static_cast<float>(static_cast<T>(v * kScale));
        }
        const float qf = sycl::clamp(sycl::rint(v * inv_scale + fzp), 0.0f,
                                     255.0f);
        dst_u8[tid] = static_cast<uint8_t>(qf);
      });
}

template void ScalePlane109QuantizeU8<sycl::half>(
    uint8_t* dst_u8, const sycl::half* src, int rows, int cols,
    float inv_scale, int zp, sycl::queue& sycl_queue);
template void ScalePlane109QuantizeU8<float>(uint8_t* dst_u8, const float* src,
                                             int rows, int cols,
                                             float inv_scale, int zp,
                                             sycl::queue& sycl_queue);

template <typename SrcType>
void QuantizePromoK8Slice(uint8_t* dst_u8, float* row_scales, const SrcType* wk,
                          int N, int C, float inv_scale, int zp, bool dynamic_act,
                          sycl::queue& sycl_queue) {
  // Wave-3 P3d promo: gather K-slice rows [56,64) of wk [N,64,C] + quantize to
  // [N*8,C]. Dynamic: symmetric s8 per-row (scale=max(absmax,1e-6)/127,
  // q=clamp(rint(x/scale),-127,127) stored +128); static: u8
  // q=clamp(rint(x*inv_scale)+zp). 100% GPU.
  if (N <= 0 || C <= 0) return;
  const int rows = N * 8;
  const float fzp = static_cast<float>(zp);
  if (dynamic_act) {
    // One 256-wide work-group per row (same occupancy rationale as
    // quantizeSymmetricS8PerRow).
    constexpr int kWG = 256;
    sycl_queue.submit([&](sycl::handler& cgh) {
      sycl::local_accessor<float, 1> red(sycl::range<1>(kWG), cgh);
      cgh.parallel_for(
          sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(rows) * kWG),
                            sycl::range<1>(kWG)),
          [=](sycl::nd_item<1> item) {
            const int r = static_cast<int>(item.get_group(0));
            const int lid = static_cast<int>(item.get_local_id(0));
            const int n = r / 8;
            const int w = r - n * 8;
            const SrcType* row_in =
                wk + (static_cast<size_t>(n) * 64 + 56 + w) * C;
            float partial = 0.0f;
            for (int c = lid; c < C; c += kWG) {
              const float a = sycl::fabs(static_cast<float>(row_in[c]));
              if (a > partial) partial = a;
            }
            red[lid] = partial;
            item.barrier(sycl::access::fence_space::local_space);
            for (int stride = kWG >> 1; stride > 0; stride >>= 1) {
              if (lid < stride) {
                const float other = red[lid + stride];
                if (other > red[lid]) red[lid] = other;
              }
              item.barrier(sycl::access::fence_space::local_space);
            }
            const float absmax = red[0];
            float scale = absmax / 127.0f;
            if (!(scale >= 1e-6f)) scale = 1e-6f;
            if (lid == 0) row_scales[r] = scale;
            const float inv = 1.0f / scale;
            uint8_t* row_out = dst_u8 + static_cast<size_t>(r) * C;
            for (int c = lid; c < C; c += kWG) {
              float qf = sycl::rint(static_cast<float>(row_in[c]) * inv);
              if (qf > 127.0f) qf = 127.0f;
              if (qf < -127.0f) qf = -127.0f;
              row_out[c] =
                  static_cast<uint8_t>(static_cast<int>(qf) + 128);
            }
          });
    });
    return;
  }
  const int total = rows * C;
  const int kBlockSize = 256;
  const int blocks = DivUp(total, kBlockSize);
  sycl_queue.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(blocks * kBlockSize),
                        sycl::range<1>(kBlockSize)),
      [=](sycl::nd_item<1> item) {
        const int tid = static_cast<int>(item.get_global_linear_id());
        if (tid >= total) return;
        const int r = tid / C;
        const int c = tid - r * C;
        const int n = r / 8;
        const int w = r - n * 8;
        const float x = static_cast<float>(
            wk[(static_cast<size_t>(n) * 64 + 56 + w) * C + c]);
        const float qf =
            sycl::clamp(sycl::rint(x * inv_scale + fzp), 0.0f, 255.0f);
        dst_u8[tid] = static_cast<uint8_t>(qf);
      });
}

template void QuantizePromoK8Slice<float>(uint8_t* dst_u8, float* row_scales,
                                          const float* wk, int N, int C,
                                          float inv_scale, int zp,
                                          bool dynamic_act,
                                          sycl::queue& sycl_queue);
template void QuantizePromoK8Slice<sycl::half>(
    uint8_t* dst_u8, float* row_scales, const sycl::half* wk, int N, int C,
    float inv_scale, int zp, bool dynamic_act, sycl::queue& sycl_queue);

template <typename T>
void PromoOffsetsEpilogue(T* output, const T* offsets,
                          const T* policy_attn_logits, int N,
                          sycl::queue& sycl_queue) {
  // Wave-3 P3d promo epilogue over the INT8-GEMM offsets [N,8,4]: knight-row
  // fold (offsets[w,c] += offsets[w,3]), add the policy slice, interleave
  // into the policy output tail. Mirrors phases 2-3 of
  // promotion_logits_kernel; 100% GPU.
  if (N <= 0) return;
  constexpr int kStride = 64 * 64 + 8 * 24;
  sycl::range<3> blockDim(1, 8, 24);
  sycl_queue.parallel_for(
      sycl::nd_range<3>(sycl::range<3>(1, 1, static_cast<size_t>(N)) * blockDim,
                        blockDim),
      [=](sycl::nd_item<3> item) {
        const int n = static_cast<int>(item.get_group(2));
        const int y = static_cast<int>(item.get_local_id(1));
        const int x = static_cast<int>(item.get_local_id(2));
        const int threadInGroup = y * 24 + x;
        const int w = x / 3;
        const int c = x % 3;
        const T* off = offsets + static_cast<size_t>(n) * 8 * 4;
        const float promo = static_cast<float>(off[w * 4 + c]) +
                            static_cast<float>(off[w * 4 + 3]);
        const float logit = static_cast<float>(
            policy_attn_logits[static_cast<size_t>(n) * kStride +
                               (48 + y) * 64 + (56 + w)]);
        output[static_cast<size_t>(n) * kStride + threadInGroup] =
            static_cast<T>(promo + logit);
      });
}

template void PromoOffsetsEpilogue<sycl::half>(sycl::half* output,
                                               const sycl::half* offsets,
                                               const sycl::half* policy_attn_logits,
                                               int N, sycl::queue& sycl_queue);
template void PromoOffsetsEpilogue<float>(float* output, const float* offsets,
                                         const float* policy_attn_logits, int N,
                                         sycl::queue& sycl_queue);

template void convertNCHWtoNHWC<sycl::half, float>(sycl::half* output_tensor,
                                             const float* input_tensor, int Nin,
                                             int Cin, int Nout, int Cout, int H,
                                             int W, sycl::queue &sycl_queue);

template void convertNCHWtoNHWC<float, float>(float* output_tensor,
                                              const float* input_tensor,
                                              int Nin, int Cin, int Nout,
                                              int Cout, int H, int W, sycl::queue &sycl_queue);

template void convertNCHWtoNHWC<sycl::half, sycl::half>(sycl::half* output_tensor,
                                            const sycl::half* input_tensor, int Nin,
                                            int Cin, int Nout, int Cout, int H,
                                            int W, sycl::queue &sycl_queue);

template void inputPreprocessForAttentionBody<sycl::half>(
    sycl::half* output, const sycl::half* input, const sycl::half* encoding, int N,
    int input_size, int encoding_size, bool is_pe_dense_embedding,
    sycl::queue &sycl_queue);

template void inputPreprocessForAttentionBody<float>(
    float* output, const float* input, const float* encoding, int N,
    int input_size, int encoding_size, bool is_pe_dense_embedding,
    sycl::queue &sycl_queue);

template void applyInputGating<sycl::half>(sycl::half* output, const sycl::half* input,
                                     const sycl::half* mult, const sycl::half* add, int N,
                                     int C, int output_size, sycl::queue &sycl_queue);

template void applyInputGating<float>(float* output, const float* input,
                                      const float* mult, const float* add,
                                      int N, int C, int output_size, sycl::queue &sycl_queue);

template void genOffsetPointers<float>(float** offsets, int heads, int max_batch, int depth,
                       int d_model, float* k, float* q, float* b1,
                       float* v, float* b2, sycl::queue& sycl_queue);

template void genOffsetPointers<sycl::half>(sycl::half** offsets, int heads, int max_batch, int depth,
                       int d_model, sycl::half* k, sycl::half* q, sycl::half* b1,
                       sycl::half* v, sycl::half* b2, sycl::queue& sycl_queue);

namespace {
inline float activateScalarInt8Epilogue(float val, ActivationFunction act) {
  switch (act) {
    case ACTIVATION_RELU_2:
      return val > 0.0f ? val * val : 0.0f;
    case ACTIVATION_RELU:
      return val > 0.0f ? val : 0.0f;
    case ACTIVATION_MISH: {
      if (val > 20.0f) return val;
      float e = sycl::exp(val);
      float n = e * e + 2.0f * e;
      float d = val / (n + 2.0f);
      return val <= -0.6f ? n * d : val - 2.0f * d;
    }
    case ACTIVATION_SWISH:
      return val / (1.0f + sycl::exp(-val));
    case ACTIVATION_SELU:
      return val > 0.0f ? 1.05070098f * val
                        : 1.75809934f * (sycl::exp(val) - 1.0f);
    case ACTIVATION_TANH:
      return sycl::tanh(val);
    case ACTIVATION_SIGMOID:
      return 1.0f / (1.0f + sycl::exp(-val));
    case ACTIVATION_NONE:
    default:
      return val;
  }
}

inline sycl::float4 activateFloat4(sycl::float4 val, ActivationFunction act) {
  switch (act) {
    case ACTIVATION_RELU_2: {
      const sycl::float4 r = sycl::fmax(val, sycl::float4(0.0f));
      return r * r;
    }
    case ACTIVATION_RELU:
      return sycl::fmax(val, sycl::float4(0.0f));
    case ACTIVATION_MISH: {
      const sycl::float4 c = sycl::fmin(val, sycl::float4(20.0f));
      const sycl::float4 e = sycl::exp(c);
      const sycl::float4 n = e * e + 2.0f * e;
      const sycl::float4 d = c / (n + 2.0f);
      const sycl::float4 m =
          sycl::select(c - 2.0f * d, n * d, sycl::islessequal(c, sycl::float4(-0.6f)));
      return sycl::select(m, val, sycl::isgreater(val, sycl::float4(20.0f)));
    }
    case ACTIVATION_SWISH:
      return val / (1.0f + sycl::exp(-val));
    case ACTIVATION_SELU:
      return sycl::select(1.75809934f * (sycl::exp(val) - 1.0f),
                          1.05070098f * val,
                          sycl::isgreater(val, sycl::float4(0.0f)));
    case ACTIVATION_TANH:
      return sycl::tanh(val);
    case ACTIVATION_SIGMOID:
      return 1.0f / (1.0f + sycl::exp(-val));
    case ACTIVATION_NONE:
    default:
      return val;
  }
}

template <ActivationFunction kAct>
inline float activateCompileTime(float val) {
  if constexpr (kAct == ACTIVATION_RELU) {
    return val > 0.0f ? val : 0.0f;
  } else if constexpr (kAct == ACTIVATION_MISH) {
    if (val > 20.0f) return val;
    float e = sycl::exp(val);
    float n = e * e + 2.0f * e;
    float d = val / (n + 2.0f);
    return val <= -0.6f ? n * d : val - 2.0f * d;
  } else {
    return activateScalarInt8Epilogue(val, kAct);
  }
}

template <ActivationFunction kAct>
inline sycl::float4 activateFloat4CompileTime(sycl::float4 val) {
  if constexpr (kAct == ACTIVATION_RELU) {
    return sycl::fmax(val, sycl::float4(0.0f));
  } else if constexpr (kAct == ACTIVATION_MISH) {
    const sycl::float4 c = sycl::fmin(val, sycl::float4(20.0f));
    const sycl::float4 e = sycl::exp(c);
    const sycl::float4 n = e * e + 2.0f * e;
    const sycl::float4 d = c / (n + 2.0f);
    const sycl::float4 m =
        sycl::select(c - 2.0f * d, n * d, sycl::islessequal(c, sycl::float4(-0.6f)));
    return sycl::select(m, val, sycl::isgreater(val, sycl::float4(20.0f)));
  } else {
    return activateFloat4(val, kAct);
  }
}

template <ActivationFunction kAct>
void fusedSE_SkipAct_Fp16_NHWC_Fast(sycl::half* output, const sycl::half* skip,
                                    const sycl::half* conv2_out,
                                    const float* w1_t, const float* b1,
                                    const float* w2_t, const float* b2, int N,
                                    int C, int se_k, sycl::queue& sycl_queue) {
  const int c4 = C >> 2;
  sycl_queue.submit([&](sycl::handler& cgh) {
    sycl::local_accessor<float, 1> smem(sycl::range<1>(4 * C + se_k), cgh);
    cgh.parallel_for(
        sycl::nd_range<2>(sycl::range<2>(N, C), sycl::range<2>(1, C)),
        [=](sycl::nd_item<2> item) {
          const int n = static_cast<int>(item.get_global_id(0));
          const int tid = static_cast<int>(item.get_local_id(1));
          const int chunk = tid / c4;       // 0..3 (16 squares per chunk)
          const int vc = tid - chunk * c4;  // 0..c4-1 (half4 channel group)
          const int hw0 = chunk * 16;

          const auto* in4 =
              reinterpret_cast<const sycl::half4*>(conv2_out) + (n * 64 * c4);

          // 1. Single-read register-cached global avg pool (half4 vectorized).
          sycl::half4 loc[16];
          sycl::float4 sum(0.0f);
          for (int j = 0; j < 16; ++j) {
            const sycl::half4 v = in4[(hw0 + j) * c4 + vc];
            loc[j] = v;
            sum += v.convert<float>();
          }
          float* dst = &smem[chunk * C + (vc << 2)];
          dst[0] = sum.x();
          dst[1] = sum.y();
          dst[2] = sum.z();
          dst[3] = sum.w();
          item.barrier(sycl::access::fence_space::local_space);

          smem[tid] = (smem[tid] + smem[C + tid] + smem[2 * C + tid] +
                       smem[3 * C + tid]) *
                      (1.0f / 64.0f);
          item.barrier(sycl::access::fence_space::local_space);

          // 2. SE FC1: [C] -> [se_k] + bias + activation.
          if (tid < se_k) {
            float acc = b1[tid];
            for (int i = 0; i < C; ++i) {
              acc += smem[i] * w1_t[i * se_k + tid];
            }
            smem[4 * C + tid] = activateCompileTime<kAct>(acc);
          }
          item.barrier(sycl::access::fence_space::local_space);

          // 3. SE FC2: [se_k] -> [2*C] + sigmoid(scale).
          const int two_c = 2 * C;
          float sc = b2[tid];
          float sh = b2[tid + C];
          for (int k = 0; k < se_k; ++k) {
            const float v = smem[4 * C + k];
            sc += v * w2_t[k * two_c + tid];
            sh += v * w2_t[k * two_c + C + tid];
          }
          smem[tid] = 1.0f / (1.0f + sycl::exp(-sc));
          smem[C + tid] = sh;
          item.barrier(sycl::access::fence_space::local_space);

          // 4. Scale + skip + activation using register-cached conv2_out
          // (half4).
          const int c0 = vc << 2;
          const sycl::float4 vsc(smem[c0], smem[c0 + 1], smem[c0 + 2],
                                 smem[c0 + 3]);
          const sycl::float4 vsh(smem[C + c0], smem[C + c0 + 1],
                                 smem[C + c0 + 2], smem[C + c0 + 3]);
          const auto* sk4 =
              reinterpret_cast<const sycl::half4*>(skip) + (n * 64 * c4);
          auto* out4 = reinterpret_cast<sycl::half4*>(output) + (n * 64 * c4);
          for (int j = 0; j < 16; ++j) {
            const int hw = hw0 + j;
            const int idx = hw * c4 + vc;
            const sycl::float4 y =
                sk4[idx].convert<float>() + loc[j].convert<float>() * vsc + vsh;
            const sycl::float4 act_y = activateFloat4CompileTime<kAct>(y);
            out4[idx] = act_y.convert<sycl::half>();
          }
        });
  });
}
}  // namespace

template <typename SrcType>
void quantizeToU8(uint8_t* dst, const SrcType* src, int total_elems,
                  float inv_scale, int zp, sycl::queue& sycl_queue) {
  const int kBlockSize = 256;
  const float fzp = static_cast<float>(zp);
  if ((total_elems & 3) == 0) {
    const int n4 = total_elems >> 2;
    const int blocks = DivUp(n4, kBlockSize);
    auto* dst4 = reinterpret_cast<sycl::uchar4*>(dst);
    const auto* src4 = reinterpret_cast<const sycl::vec<SrcType, 4>*>(src);
    sycl_queue.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(blocks * kBlockSize),
                          sycl::range<1>(kBlockSize)),
        [=](sycl::nd_item<1> item) {
          const int tid = static_cast<int>(item.get_global_linear_id());
          if (tid >= n4) return;
          const sycl::float4 qf = sycl::clamp(
              sycl::rint(src4[tid].template convert<float>() * inv_scale + fzp),
              sycl::float4(0.0f), sycl::float4(255.0f));
          dst4[tid] = qf.convert<uint8_t>();
        });
    return;
  }
  const int blocks = DivUp(total_elems, kBlockSize);
  sycl_queue.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(blocks * kBlockSize),
                        sycl::range<1>(kBlockSize)),
      [=](sycl::nd_item<1> item) {
        const int tid = static_cast<int>(item.get_global_linear_id());
        if (tid >= total_elems) return;
        const float qf = sycl::clamp(
            sycl::rint(static_cast<float>(src[tid]) * inv_scale + fzp), 0.0f,
            255.0f);
        dst[tid] = static_cast<uint8_t>(qf);
      });
}

template <typename DstType>
void dequantBiasUnpackQKV(DstType* q_out, DstType* k_out, DstType* v_out,
                          const int32_t* s32_in, const float* comb_scales_3d,
                          const DstType* biases_3d, int batch_tokens,
                          int d_model, sycl::queue& sycl_queue) {
  if ((d_model & 3) == 0) {
    const int vec_d = d_model >> 2;
    const int vec_3d = 3 * vec_d;
    const int kBlockSize = 256;
    const auto* in4 = reinterpret_cast<const sycl::int4*>(s32_in);
    const auto* sc4 = reinterpret_cast<const sycl::float4*>(comb_scales_3d);
    const auto* b4 = reinterpret_cast<const sycl::vec<DstType, 4>*>(biases_3d);
    auto* q4 = reinterpret_cast<sycl::vec<DstType, 4>*>(q_out);
    auto* k4 = reinterpret_cast<sycl::vec<DstType, 4>*>(k_out);
    auto* v4 = reinterpret_cast<sycl::vec<DstType, 4>*>(v_out);
    sycl_queue.parallel_for(
        sycl::nd_range<2>(sycl::range<2>(batch_tokens,
                                         DivUp(vec_3d, kBlockSize) * kBlockSize),
                          sycl::range<2>(1, kBlockSize)),
        [=](sycl::nd_item<2> item) {
          const int tok = static_cast<int>(item.get_global_id(0));
          const int vc = static_cast<int>(item.get_global_id(1));
          if (vc >= vec_3d) return;
          const int idx = tok * vec_3d + vc;
          const sycl::float4 out_f =
              in4[idx].convert<float>() * sc4[vc] + b4[vc].template convert<float>();
          const auto out = out_f.convert<DstType>();
          if (vc < vec_d) {
            q4[tok * vec_d + vc] = out;
          } else if (vc < 2 * vec_d) {
            k4[tok * vec_d + (vc - vec_d)] = out;
          } else {
            v4[tok * vec_d + (vc - 2 * vec_d)] = out;
          }
        });
    return;
  }
  const int stride3 = 3 * d_model;
  const int total_elems = batch_tokens * stride3;
  const int kBlockSize = 256;
  const int blocks = DivUp(total_elems, kBlockSize);
  sycl_queue.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(blocks * kBlockSize),
                        sycl::range<1>(kBlockSize)),
      [=](sycl::nd_item<1> item) {
        const int tid = static_cast<int>(item.get_global_linear_id());
        if (tid >= total_elems) return;
        const int tok = tid / stride3;
        const int rem = tid - tok * stride3;
        const int which = rem / d_model;
        const int ch = rem - which * d_model;
        float val = static_cast<float>(s32_in[tid]) * comb_scales_3d[rem] +
                    static_cast<float>(biases_3d[rem]);
        DstType* dst = (which == 0) ? q_out : ((which == 1) ? k_out : v_out);
        dst[tok * d_model + ch] = static_cast<DstType>(val);
      });
}

template <typename DstType>
void dequantS32ToDataType(DstType* dst, const int32_t* s32_in,
                          const float* comb_scales, int batch_tokens,
                          int num_outputs, sycl::queue& sycl_queue) {
  if ((num_outputs & 3) == 0) {
    const int vec_c = num_outputs >> 2;
    const int kBlockSize = std::min(vec_c, 256);
    const auto* in4 = reinterpret_cast<const sycl::int4*>(s32_in);
    const auto* sc4 = reinterpret_cast<const sycl::float4*>(comb_scales);
    auto* out4 = reinterpret_cast<sycl::vec<DstType, 4>*>(dst);
    sycl_queue.parallel_for(
        sycl::nd_range<2>(
            sycl::range<2>(batch_tokens,
                           DivUp(vec_c, kBlockSize) * kBlockSize),
            sycl::range<2>(1, kBlockSize)),
        [=](sycl::nd_item<2> item) {
          const int tok = static_cast<int>(item.get_global_id(0));
          const int vc = static_cast<int>(item.get_global_id(1));
          if (vc >= vec_c) return;
          const int idx = tok * vec_c + vc;
          out4[idx] = (in4[idx].convert<float>() * sc4[vc]).convert<DstType>();
        });
    return;
  }
  const int total_elems = batch_tokens * num_outputs;
  const int kBlockSize = 256;
  const int blocks = DivUp(total_elems, kBlockSize);
  sycl_queue.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(blocks * kBlockSize),
                        sycl::range<1>(kBlockSize)),
      [=](sycl::nd_item<1> item) {
        const int tid = static_cast<int>(item.get_global_linear_id());
        if (tid >= total_elems) return;
        const int ch = tid % num_outputs;
        dst[tid] = static_cast<DstType>(static_cast<float>(s32_in[tid]) *
                                        comb_scales[ch]);
      });
}

template <typename BiasType>
void dequantBiasActQuantizeU8(uint8_t* dst_u8, const int32_t* s32_in,
                              const float* comb_scales, const BiasType* bias,
                              int batch_tokens, int num_outputs,
                              ActivationFunction act, float next_inv_scale,
                              int next_zp, sycl::queue& sycl_queue) {
  const float fzp = static_cast<float>(next_zp);
  if ((num_outputs & 3) == 0) {
    const int vec_c = num_outputs >> 2;
    const int kBlockSize = std::min(vec_c, 256);
    const auto* in4 = reinterpret_cast<const sycl::int4*>(s32_in);
    const auto* sc4 = reinterpret_cast<const sycl::float4*>(comb_scales);
    const auto* b4 = reinterpret_cast<const sycl::vec<BiasType, 4>*>(bias);
    auto* out4 = reinterpret_cast<sycl::uchar4*>(dst_u8);
    sycl_queue.parallel_for(
        sycl::nd_range<2>(
            sycl::range<2>(batch_tokens,
                           DivUp(vec_c, kBlockSize) * kBlockSize),
            sycl::range<2>(1, kBlockSize)),
        [=](sycl::nd_item<2> item) {
          const int tok = static_cast<int>(item.get_global_id(0));
          const int vc = static_cast<int>(item.get_global_id(1));
          if (vc >= vec_c) return;
          const int idx = tok * vec_c + vc;
          sycl::float4 v =
              in4[idx].convert<float>() * sc4[vc] + b4[vc].template convert<float>();
          v = activateFloat4(v, act);
          const sycl::float4 qf = sycl::clamp(
              sycl::rint(v * next_inv_scale + fzp), sycl::float4(0.0f),
              sycl::float4(255.0f));
          out4[idx] = qf.convert<uint8_t>();
        });
    return;
  }
  const int total_elems = batch_tokens * num_outputs;
  const int kBlockSize = 256;
  const int blocks = DivUp(total_elems, kBlockSize);
  sycl_queue.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(blocks * kBlockSize),
                        sycl::range<1>(kBlockSize)),
      [=](sycl::nd_item<1> item) {
        const int tid = static_cast<int>(item.get_global_linear_id());
        if (tid >= total_elems) return;
        const int ch = tid % num_outputs;
        float val = static_cast<float>(s32_in[tid]) * comb_scales[ch] +
                    static_cast<float>(bias[ch]);
        val = activateScalarInt8Epilogue(val, act);
        const float qf = sycl::clamp(
            sycl::rint(val * next_inv_scale + fzp), 0.0f, 255.0f);
        dst_u8[tid] = static_cast<uint8_t>(qf);
      });
}

template <typename DataType>
void transposeNCHWtoNHWC_Int8Tower(DataType* dst_nhwc, const DataType* src_nchw,
                                   int N_real, int N_pad, int C,
                                   sycl::queue& sycl_queue) {
  const int wg = C <= 256 ? C : 256;
  const int g1 = DivUp(C, wg) * wg;
  sycl_queue.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(N_pad * 64, g1), sycl::range<2>(1, wg)),
      [=](sycl::nd_item<2> item) {
        const int tok = static_cast<int>(item.get_global_id(0));
        const int c = static_cast<int>(item.get_global_id(1));
        if (c >= C) return;
        const int n = tok >> 6;
        if (n >= N_real) {
          dst_nhwc[tok * C + c] = DataType(0);
          return;
        }
        const int hw = tok & 63;
        dst_nhwc[tok * C + c] = src_nchw[(n * C + c) * 64 + hw];
      });
}

template <typename DataType>
void transposeNHWCtoNCHW_Int8Tower(DataType* dst_nchw, const DataType* src_nhwc,
                                   int N, int C, sycl::queue& sycl_queue) {
  sycl_queue.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(N * C, 64), sycl::range<2>(1, 64)),
      [=](sycl::nd_item<2> item) {
        const int nc = static_cast<int>(item.get_global_id(0));
        const int hw = static_cast<int>(item.get_global_id(1));
        const int n = nc / C;
        const int c = nc - n * C;
        dst_nchw[nc * 64 + hw] = src_nhwc[(n * 64 + hw) * C + c];
      });
}

template <typename DataType>
void fusedSE_SkipAct_NHWC(DataType* output, const DataType* skip,
                          const DataType* conv2_out, const float* w1_t,
                          const float* b1, const float* w2_t, const float* b2,
                          int N, int C, int se_k, ActivationFunction act,
                          sycl::queue& sycl_queue) {
  if constexpr (std::is_same<DataType, sycl::half>::value) {
    if ((C & 3) == 0 && C <= 256 && se_k <= C) {
      if (act == ACTIVATION_RELU) {
        fusedSE_SkipAct_Fp16_NHWC_Fast<ACTIVATION_RELU>(
            output, skip, conv2_out, w1_t, b1, w2_t, b2, N, C, se_k,
            sycl_queue);
        return;
      }
      if (act == ACTIVATION_MISH) {
        fusedSE_SkipAct_Fp16_NHWC_Fast<ACTIVATION_MISH>(
            output, skip, conv2_out, w1_t, b1, w2_t, b2, N, C, se_k,
            sycl_queue);
        return;
      }
    }
  }
  const int wg = C <= 256 ? C : 256;
  sycl_queue.submit([&](sycl::handler& cgh) {
    sycl::local_accessor<float, 1> smem(sycl::range<1>(C + se_k), cgh);
    cgh.parallel_for(
        sycl::nd_range<2>(sycl::range<2>(N, wg), sycl::range<2>(1, wg)),
        [=](sycl::nd_item<2> item) {
          const int n = static_cast<int>(item.get_global_id(0));
          const int tid = static_cast<int>(item.get_local_id(1));
          const int base = n * 64 * C;

          for (int c = tid; c < C; c += wg) {
            float sum = 0.0f;
            for (int hw = 0; hw < 64; ++hw) {
              sum += static_cast<float>(conv2_out[base + hw * C + c]);
            }
            smem[c] = sum * (1.0f / 64.0f);
          }
          item.barrier(sycl::access::fence_space::local_space);

          for (int k = tid; k < se_k; k += wg) {
            float acc = b1[k];
            for (int i = 0; i < C; ++i) {
              acc += smem[i] * w1_t[i * se_k + k];
            }
            smem[C + k] = activateScalarInt8Epilogue(acc, act);
          }
          item.barrier(sycl::access::fence_space::local_space);

          const int two_c = 2 * C;
          for (int c = tid; c < C; c += wg) {
            float sc = b2[c];
            float sh = b2[c + C];
            for (int k = 0; k < se_k; ++k) {
              const float v = smem[C + k];
              sc += v * w2_t[k * two_c + c];
              sh += v * w2_t[k * two_c + C + c];
            }
            sc = 1.0f / (1.0f + sycl::exp(-sc));
            for (int hw = 0; hw < 64; ++hw) {
              const int idx = base + hw * C + c;
              float y = static_cast<float>(skip[idx]) +
                        static_cast<float>(conv2_out[idx]) * sc + sh;
              y = activateScalarInt8Epilogue(y, act);
              output[idx] = static_cast<DataType>(y);
            }
          }
        });
  });
}

template <typename DataType>
void addSkipAct_NHWC(DataType* output, const DataType* skip,
                     const DataType* conv2_out, int total_elems,
                     ActivationFunction act, sycl::queue& sycl_queue) {
  const int kBlockSize = 256;
  const int blocks = DivUp(total_elems, kBlockSize);
  sycl_queue.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(blocks * kBlockSize),
                        sycl::range<1>(kBlockSize)),
      [=](sycl::nd_item<1> item) {
        const int tid = static_cast<int>(item.get_global_linear_id());
        if (tid >= total_elems) return;
        float y = static_cast<float>(skip[tid]) +
                  static_cast<float>(conv2_out[tid]);
        output[tid] = static_cast<DataType>(activateScalarInt8Epilogue(y, act));
      });
}

template void quantizeToU8<float>(uint8_t* dst, const float* src,
                                  int total_elems, float inv_scale, int zp,
                                  sycl::queue& sycl_queue);
template void quantizeToU8<sycl::half>(uint8_t* dst, const sycl::half* src,
                                       int total_elems, float inv_scale, int zp,
                                       sycl::queue& sycl_queue);

template void dequantBiasUnpackQKV<float>(float* q_out, float* k_out,
                                          float* v_out, const int32_t* s32_in,
                                          const float* comb_scales_3d,
                                          const float* biases_3d,
                                          int batch_tokens, int d_model,
                                          sycl::queue& sycl_queue);
template void dequantBiasUnpackQKV<sycl::half>(
    sycl::half* q_out, sycl::half* k_out, sycl::half* v_out,
    const int32_t* s32_in, const float* comb_scales_3d,
    const sycl::half* biases_3d, int batch_tokens, int d_model,
    sycl::queue& sycl_queue);

template <typename DstType>
void dequantRowScaledUnpackQKV(DstType* q_out, DstType* k_out, DstType* v_out,
                              const int32_t* s32_in, const float* row_scales,
                              const float* w_scales_3d,
                              const DstType* biases_3d, int batch_tokens,
                              int d_model, sycl::queue& sycl_queue) {
  // Same split layout as dequantBiasUnpackQKV, row-scaled (100% GPU).
  if ((d_model & 3) == 0) {
    const int vec_d = d_model >> 2;
    const int vec_3d = 3 * vec_d;
    const int kBlockSize = 256;
    const auto* in4 = reinterpret_cast<const sycl::int4*>(s32_in);
    const auto* sc4 =
        reinterpret_cast<const sycl::float4*>(w_scales_3d);
    const auto* b4 =
        reinterpret_cast<const sycl::vec<DstType, 4>*>(biases_3d);
    auto* q4 = reinterpret_cast<sycl::vec<DstType, 4>*>(q_out);
    auto* k4 = reinterpret_cast<sycl::vec<DstType, 4>*>(k_out);
    auto* v4 = reinterpret_cast<sycl::vec<DstType, 4>*>(v_out);
    sycl_queue.parallel_for(
        sycl::nd_range<2>(
            sycl::range<2>(batch_tokens,
                           DivUp(vec_3d, kBlockSize) * kBlockSize),
            sycl::range<2>(1, kBlockSize)),
        [=](sycl::nd_item<2> item) {
          const int tok = static_cast<int>(item.get_global_id(0));
          const int vc = static_cast<int>(item.get_global_id(1));
          if (vc >= vec_3d) return;
          const int idx = tok * vec_3d + vc;
          const sycl::float4 out_f =
              in4[idx].convert<float>() * row_scales[tok] * sc4[vc] +
              b4[vc].template convert<float>();
          const auto out = out_f.convert<DstType>();
          if (vc < vec_d) {
            q4[tok * vec_d + vc] = out;
          } else if (vc < 2 * vec_d) {
            k4[tok * vec_d + (vc - vec_d)] = out;
          } else {
            v4[tok * vec_d + (vc - 2 * vec_d)] = out;
          }
        });
    return;
  }
  const int stride3 = 3 * d_model;
  const int total_elems = batch_tokens * stride3;
  const int kBlockSize = 256;
  const int blocks = DivUp(total_elems, kBlockSize);
  sycl_queue.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(blocks * kBlockSize),
                        sycl::range<1>(kBlockSize)),
      [=](sycl::nd_item<1> item) {
        const int tid = static_cast<int>(item.get_global_linear_id());
        if (tid >= total_elems) return;
        const int tok = tid / stride3;
        const int rem = tid - tok * stride3;
        const int which = rem / d_model;
        const int ch = rem - which * d_model;
        float val = static_cast<float>(s32_in[tid]) * row_scales[tok] *
                        w_scales_3d[rem] +
                    static_cast<float>(biases_3d[rem]);
        DstType* dst =
            (which == 0) ? q_out : ((which == 1) ? k_out : v_out);
        dst[tok * d_model + ch] = static_cast<DstType>(val);
      });
}

template void dequantRowScaledUnpackQKV<float>(
    float* q_out, float* k_out, float* v_out, const int32_t* s32_in,
    const float* row_scales, const float* w_scales_3d, const float* biases_3d,
    int batch_tokens, int d_model, sycl::queue& sycl_queue);
template void dequantRowScaledUnpackQKV<sycl::half>(
    sycl::half* q_out, sycl::half* k_out, sycl::half* v_out,
    const int32_t* s32_in, const float* row_scales, const float* w_scales_3d,
    const sycl::half* biases_3d, int batch_tokens, int d_model,
    sycl::queue& sycl_queue);

template void dequantS32ToDataType<float>(float* dst, const int32_t* s32_in,
                                          const float* comb_scales,
                                          int batch_tokens, int num_outputs,
                                          sycl::queue& sycl_queue);
template void dequantS32ToDataType<sycl::half>(
    sycl::half* dst, const int32_t* s32_in, const float* comb_scales,
    int batch_tokens, int num_outputs, sycl::queue& sycl_queue);

template void dequantBiasActQuantizeU8<float>(
    uint8_t* dst_u8, const int32_t* s32_in, const float* comb_scales,
    const float* bias, int batch_tokens, int num_outputs,
    ActivationFunction act, float next_inv_scale, int next_zp,
    sycl::queue& sycl_queue);
template void dequantBiasActQuantizeU8<sycl::half>(
    uint8_t* dst_u8, const int32_t* s32_in, const float* comb_scales,
    const sycl::half* bias, int batch_tokens, int num_outputs,
    ActivationFunction act, float next_inv_scale, int next_zp,
    sycl::queue& sycl_queue);

template <typename SrcType>
void quantizeSymmetricS8PerRow(uint8_t* dst_u8, float* row_scales,
                               const SrcType* src, int rows, int cols,
                               sycl::queue& sycl_queue) {
  // One 256-wide work-group per row: parallel absmax reduction, then parallel
  // quantize. Same numerics as the serial form (scale=max(row_absmax,1e-6)/127,
  // q=clamp(rint(x/scale),-127,127) stored as u8 q+128), but full occupancy at
  // game batch sizes where one-work-item-per-row serializes long rows.
  // 100% GPU.
  if (rows <= 0 || cols <= 0) return;
  constexpr int kWG = 256;
  sycl_queue.submit([&](sycl::handler& cgh) {
    sycl::local_accessor<float, 1> red(sycl::range<1>(kWG), cgh);
    cgh.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(rows) * kWG),
                          sycl::range<1>(kWG)),
        [=](sycl::nd_item<1> item) {
          const int r = static_cast<int>(item.get_group(0));
          const int lid = static_cast<int>(item.get_local_id(0));
          const SrcType* row_in = src + static_cast<size_t>(r) * cols;
          float partial = 0.0f;
          for (int c = lid; c < cols; c += kWG) {
            const float a = sycl::fabs(static_cast<float>(row_in[c]));
            if (a > partial) partial = a;
          }
          red[lid] = partial;
          item.barrier(sycl::access::fence_space::local_space);
          for (int stride = kWG >> 1; stride > 0; stride >>= 1) {
            if (lid < stride) {
              const float other = red[lid + stride];
              if (other > red[lid]) red[lid] = other;
            }
            item.barrier(sycl::access::fence_space::local_space);
          }
          const float absmax = red[0];
          float scale = absmax / 127.0f;
          if (!(scale >= 1e-6f)) scale = 1e-6f;
          if (lid == 0) row_scales[r] = scale;
          const float inv = 1.0f / scale;
          uint8_t* row_out = dst_u8 + static_cast<size_t>(r) * cols;
          for (int c = lid; c < cols; c += kWG) {
            const float v = static_cast<float>(row_in[c]);
            float qf = sycl::rint(v * inv);
            if (qf > 127.0f) qf = 127.0f;
            if (qf < -127.0f) qf = -127.0f;
            row_out[c] =
                static_cast<uint8_t>(static_cast<int>(qf) + 128);
          }
        });
  });
}

template <typename DstType>
void dequantRowScaled(DstType* dst, const int32_t* s32_in,
                      const float* row_scales, const float* w_scales,
                      const DstType* bias, int rows, int cols,
                      sycl::queue& sycl_queue) {
  // out[r,c] = acc*row_scale[r]*w_scale[c]+bias[c]. 100% GPU.
  const int kBlockSize = 256;
  const int total = rows * cols;
  const int blocks = DivUp(total, kBlockSize);
  sycl_queue.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(blocks * kBlockSize),
                        sycl::range<1>(kBlockSize)),
      [=](sycl::nd_item<1> item) {
        const int tid = static_cast<int>(item.get_global_linear_id());
        if (tid >= total) return;
        const int r = tid / cols;
        const int c = tid - r * cols;
        float val = static_cast<float>(s32_in[tid]) * row_scales[r] *
                    w_scales[c];
        if (bias != nullptr) val += static_cast<float>(bias[c]);
        dst[tid] = static_cast<DstType>(val);
      });
}

template void quantizeSymmetricS8PerRow<float>(uint8_t* dst_u8,
                                               float* row_scales,
                                               const float* src, int rows,
                                               int cols,
                                               sycl::queue& sycl_queue);
template void quantizeSymmetricS8PerRow<sycl::half>(
    uint8_t* dst_u8, float* row_scales, const sycl::half* src, int rows,
    int cols, sycl::queue& sycl_queue);

template void dequantRowScaled<float>(float* dst, const int32_t* s32_in,
                                     const float* row_scales,
                                     const float* w_scales, const float* bias,
                                     int rows, int cols,
                                     sycl::queue& sycl_queue);
template void dequantRowScaled<sycl::half>(sycl::half* dst,
                                          const int32_t* s32_in,
                                          const float* row_scales,
                                          const float* w_scales,
                                          const sycl::half* bias, int rows,
                                          int cols, sycl::queue& sycl_queue);

template <typename SrcType>
void im2colNCHW3x3(uint8_t* dst_u8, float* row_scales, float* row_zps,
                   const SrcType* src, int N, int C, int zp, float inv_scale,
                   bool dynamic_act, sycl::queue& sycl_queue) {
  // Input [N,C,8,8] NCHW, output col [N*64, C*9] + per-position scales.
  // Per-position asymmetric quantize when dynamic_act, else static u8.
  // 100% GPU, no CPU offload.
  const int rows = N * 64;
  const int cols = C * 9;
  if (dynamic_act) {
    // Work-group-per-row im2col + asymmetric quantize. Post-activation
    // inputs are one-sided, so symmetric wastes half its range; asymmetric
    // min/max uses the full [0,255]. Same occupancy rationale as the
    // symmetric row quantizer (full occupancy at game batch sizes).
    // Numerics: span=max-min, scale=max(span,1e-6)/255, zp=-min/scale,
    // q=clamp(rint(x/scale+zp),0,255); pairs with row-zp-aware dequant
    // out=acc*row_scale*w_scale-row_zp*wsum_scaled+bias.
    if (rows <= 0 || cols <= 0 || row_zps == nullptr) return;
    constexpr int kWG = 256;
    constexpr float kInf = std::numeric_limits<float>::infinity();
    sycl_queue.submit([&](sycl::handler& cgh) {
      sycl::local_accessor<float, 1> red(sycl::range<1>(2 * kWG), cgh);
      cgh.parallel_for(
          sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(rows) * kWG),
                            sycl::range<1>(kWG)),
          [=](sycl::nd_item<1> item) {
            const int r = static_cast<int>(item.get_group(0));
            const int lid = static_cast<int>(item.get_local_id(0));
            const int n = r / 64;
            const int hw = r - n * 64;
            const int h = hw / 8;
            const int w = hw - h * 8;
            const SrcType* src_n = src + static_cast<size_t>(n) * C * 64;
            uint8_t* dst_r = dst_u8 + static_cast<size_t>(r) * cols;
            // Phase 1: strided min/max over the gathered 3x3 patch.
            float pmax = -kInf;
            float pmin = kInf;
            for (int o = lid; o < cols; o += kWG) {
              const int c = o / 9;
              const int rem = o - c * 9;
              const int ih = h + rem / 3 - 1;
              const int iw = w + rem % 3 - 1;
              float v = 0.0f;
              if (ih >= 0 && ih < 8 && iw >= 0 && iw < 8) {
                v = static_cast<float>(
                    src_n[static_cast<size_t>(c) * 64 + ih * 8 + iw]);
              }
              if (v > pmax) pmax = v;
              if (v < pmin) pmin = v;
            }
            red[lid] = pmax;
            red[kWG + lid] = pmin;
            item.barrier(sycl::access::fence_space::local_space);
            for (int stride = kWG >> 1; stride > 0; stride >>= 1) {
              if (lid < stride) {
                const float omax = red[lid + stride];
                if (omax > red[lid]) red[lid] = omax;
                const float omin = red[kWG + lid + stride];
                if (omin < red[kWG + lid]) red[kWG + lid] = omin;
              }
              item.barrier(sycl::access::fence_space::local_space);
            }
            const float span = red[0] - red[kWG];
            float scale = span / 255.0f;
            if (!(scale >= 1e-6f)) scale = 1e-6f;
            const float zpf = -red[kWG] / scale;
            if (lid == 0) {
              row_scales[r] = scale;
              row_zps[r] = zpf;
            }
            const float inv = 1.0f / scale;
            // Phase 2: strided gather + quantize.
            for (int o = lid; o < cols; o += kWG) {
              const int c = o / 9;
              const int rem = o - c * 9;
              const int ih = h + rem / 3 - 1;
              const int iw = w + rem % 3 - 1;
              float v = 0.0f;
              if (ih >= 0 && ih < 8 && iw >= 0 && iw < 8) {
                v = static_cast<float>(
                    src_n[static_cast<size_t>(c) * 64 + ih * 8 + iw]);
              }
              float qf = sycl::rint(v * inv + zpf);
              if (qf > 255.0f) qf = 255.0f;
              if (qf < 0.0f) qf = 0.0f;
              dst_r[o] = static_cast<uint8_t>(static_cast<int>(qf));
            }
          });
    });
    return;
  }
  // Static path (unchanged): q = clamp(rint(x*inv_scale)+zp).
  sycl_queue.parallel_for(
      sycl::range<1>(static_cast<size_t>(rows)), [=](sycl::id<1> idx) {
        const int r = static_cast<int>(idx[0]);
        const int n = r / 64;
        const int hw = r - n * 64;
        const int h = hw / 8;
        const int w = hw - h * 8;
        const SrcType* src_n = src + static_cast<size_t>(n) * C * 64;
        uint8_t* dst_r = dst_u8 + static_cast<size_t>(r) * cols;
        float fzp = static_cast<float>(zp);
        int o = 0;
        // Row scale for static = act_scale (1/inv_scale); store for
        // row-scaled dequant compatibility (dequant uses row*w_scale).
        row_scales[r] = 1.0f / inv_scale;
        for (int c = 0; c < C; ++c) {
          for (int kh = 0; kh < 3; ++kh) {
            const int ih = h + kh - 1;
            for (int kw = 0; kw < 3; ++kw, ++o) {
              const int iw = w + kw - 1;
              float v = 0.0f;
              if (ih >= 0 && ih < 8 && iw >= 0 && iw < 8) {
                v = static_cast<float>(
                    src_n[static_cast<size_t>(c) * 64 + ih * 8 + iw]);
              }
              float qf = sycl::clamp(sycl::rint(v * inv_scale + fzp), 0.0f,
                                     255.0f);
              dst_r[o] = static_cast<uint8_t>(qf);
            }
          }
        }
      });
}

template void im2colNCHW3x3<float>(uint8_t* dst_u8, float* row_scales,
                                   float* row_zps, const float* src, int N,
                                   int C, int zp, float inv_scale,
                                   bool dynamic_act,
                                   sycl::queue& sycl_queue);
template void im2colNCHW3x3<sycl::half>(uint8_t* dst_u8, float* row_scales,
                                        float* row_zps, const sycl::half* src,
                                        int N, int C, int zp, float inv_scale,
                                        bool dynamic_act,
                                        sycl::queue& sycl_queue);

template void transposeNCHWtoNHWC_Int8Tower<float>(
    float* dst_nhwc, const float* src_nchw, int N_real, int N_pad, int C,
    sycl::queue& sycl_queue);
template void transposeNCHWtoNHWC_Int8Tower<sycl::half>(
    sycl::half* dst_nhwc, const sycl::half* src_nchw, int N_real, int N_pad,
    int C, sycl::queue& sycl_queue);

template void transposeNHWCtoNCHW_Int8Tower<float>(
    float* dst_nchw, const float* src_nhwc, int N, int C,
    sycl::queue& sycl_queue);
template void transposeNHWCtoNCHW_Int8Tower<sycl::half>(
    sycl::half* dst_nchw, const sycl::half* src_nhwc, int N, int C,
    sycl::queue& sycl_queue);

template void fusedSE_SkipAct_NHWC<float>(
    float* output, const float* skip, const float* conv2_out, const float* w1_t,
    const float* b1, const float* w2_t, const float* b2, int N, int C, int se_k,
    ActivationFunction act, sycl::queue& sycl_queue);
template void fusedSE_SkipAct_NHWC<sycl::half>(
    sycl::half* output, const sycl::half* skip, const sycl::half* conv2_out,
    const float* w1_t, const float* b1, const float* w2_t, const float* b2,
    int N, int C, int se_k, ActivationFunction act, sycl::queue& sycl_queue);

template void addSkipAct_NHWC<float>(float* output, const float* skip,
                                     const float* conv2_out, int total_elems,
                                     ActivationFunction act,
                                     sycl::queue& sycl_queue);
template void addSkipAct_NHWC<sycl::half>(sycl::half* output,
                                          const sycl::half* skip,
                                          const sycl::half* conv2_out,
                                          int total_elems,
                                          ActivationFunction act,
                                          sycl::queue& sycl_queue);

// Stage 6B-2: fused F(2x2,3x3) dynamic INT8 Winograd Pass 1.
// Input NCHW [N,C,8,8] -> Vq int8 [16,rows=N*16,C] + row_scales [rows,16].
// Stage 6C coalesced: one work-group per (n,tile) with C threads.
// Each thread loads its 4x4 d patch ONCE, builds the shared 4x4 eb table,
// evaluates all 16 V(a,b) values, participates in 16 group reductions
// (one per point), then quantizes+writes all 16 points. Saves 16x d loads
// vs the 6B-2 per-point groups. Same numerics (same Bt fractions, same
// rint/clamp, same amax/127 scale). Zero FP32 V write. 100% GPU.
template <typename SrcType>
void WinogradF2TransformQuantize(int8_t* Vq, float* row_scales,
                                 const SrcType* src, int N, int C,
                                 sycl::queue& sycl_queue) {
  if (N <= 0 || C <= 0 || Vq == nullptr || row_scales == nullptr ||
      src == nullptr) {
    return;
  }
  const int kTiles = 16;
  const int rows = N * kTiles;
  const size_t num_groups = static_cast<size_t>(N) * kTiles;
  constexpr int kMaxWorkGroupSize = 128;
  constexpr int kMaxStoredChannels = 4;
  const int wg_size = std::min(C, kMaxWorkGroupSize);
  const int channels_per_thread = (C + wg_size - 1) / wg_size;
  const bool store_channels = channels_per_thread <= kMaxStoredChannels;
  sycl_queue.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(num_groups * static_cast<size_t>(wg_size)),
                        sycl::range<1>(static_cast<size_t>(wg_size))),
      [=](sycl::nd_item<1> item) {
        const sycl::group<1> grp = item.get_group();
        const size_t gid = grp.get_group_linear_id();
        const int tile = static_cast<int>(gid % 16u);
        const int n = static_cast<int>(gid / 16u);
        const int tid = static_cast<int>(item.get_local_linear_id());
        if (n >= N) return;
        const int ti = tile / 4;
        const int tj = tile % 4;
        float local_amax[16] = {};
        float local_vv[kMaxStoredChannels][16] = {};
        int ch_index = 0;
        for (int c = tid; c < C; c += wg_size, ++ch_index) {
        const SrcType* board =
            src + (static_cast<size_t>(n) * C + c) * 64u;
        float dd[4][4];
        for (int y = 0; y < 4; ++y) {
          const int py = 2 * ti + y - 1;
          for (int x = 0; x < 4; ++x) {
            const int px = 2 * tj + x - 1;
            float v = 0.0f;
            if (py >= 0 && py < 8 && px >= 0 && px < 8) {
              v = static_cast<float>(board[py * 8 + px]);
            }
            dd[y][x] = v;
          }
        }
        float eb[4][4];
        for (int y = 0; y < 4; ++y) {
          eb[y][0] = dd[y][0] - dd[y][2];
          eb[y][1] = dd[y][1] + dd[y][2];
          eb[y][2] = dd[y][2] - dd[y][1];
          eb[y][3] = dd[y][1] - dd[y][3];
        }
        float vv[16];
        for (int a = 0; a < 4; ++a) {
          for (int b = 0; b < 4; ++b) {
            const float e0 = eb[0][b], e1 = eb[1][b], e2 = eb[2][b],
                        e3 = eb[3][b];
              const float value = (a == 0)   ? (e0 - e2)
                       : (a == 1) ? (e1 + e2)
                       : (a == 2) ? (e2 - e1)
                                  : (e1 - e3);
              vv[a * 4 + b] = value;
              const float am = sycl::fabs(value);
              if (am > local_amax[a * 4 + b]) local_amax[a * 4 + b] = am;
              if (store_channels) local_vv[ch_index][a * 4 + b] = value;
            }
          }
        }
        float scales[16];
        for (int p = 0; p < 16; ++p) {
          const float amax =
              sycl::reduce_over_group(grp, local_amax[p], sycl::maximum<float>());
          float scale = amax / 127.0f;
          if (!(scale >= 1e-6f)) scale = 1e-6f;
          scales[p] = scale;
        }
        const int r = n * 16 + tile;
        if (tid == 0) {
          for (int p = 0; p < 16; ++p) {
            row_scales[static_cast<size_t>(r) * 16u + p] = scales[p];
          }
        }
        ch_index = 0;
        for (int c = tid; c < C; c += wg_size, ++ch_index) {
          if (store_channels) {
        for (int p = 0; p < 16; ++p) {
          const float inv = 1.0f / scales[p];
          float qf = sycl::rint(local_vv[ch_index][p] * inv);
          if (qf > 127.0f) qf = 127.0f;
          if (qf < -127.0f) qf = -127.0f;
          Vq[(static_cast<size_t>(p) * rows + r) * C + c] =
              static_cast<int8_t>(static_cast<int>(qf));
            }
            continue;
          }
          // Rare fallback for very large C: recompute the transform so no
          // per-thread storage scales with C.
          const SrcType* board = src + (static_cast<size_t>(n) * C + c) * 64u;
          float dd[4][4];
          for (int y = 0; y < 4; ++y) {
            const int py = 2 * ti + y - 1;
            for (int x = 0; x < 4; ++x) {
              const int px = 2 * tj + x - 1;
              float v = 0.0f;
              if (py >= 0 && py < 8 && px >= 0 && px < 8) {
                v = static_cast<float>(board[py * 8 + px]);
              }
              dd[y][x] = v;
            }
          }
          float eb[4][4];
          for (int y = 0; y < 4; ++y) {
            eb[y][0] = dd[y][0] - dd[y][2];
            eb[y][1] = dd[y][1] + dd[y][2];
            eb[y][2] = dd[y][2] - dd[y][1];
            eb[y][3] = dd[y][1] - dd[y][3];
          }
          for (int a = 0; a < 4; ++a) {
            for (int b = 0; b < 4; ++b) {
              const float e0 = eb[0][b], e1 = eb[1][b], e2 = eb[2][b],
                          e3 = eb[3][b];
              const float value = (a == 0)   ? (e0 - e2)
                                  : (a == 1) ? (e1 + e2)
                                  : (a == 2) ? (e2 - e1)
                                             : (e1 - e3);
              const int p = a * 4 + b;
              const float inv = 1.0f / scales[p];
              float qf = sycl::rint(value * inv);
              if (qf > 127.0f) qf = 127.0f;
              if (qf < -127.0f) qf = -127.0f;
              Vq[(static_cast<size_t>(p) * rows + r) * C + c] =
                  static_cast<int8_t>(static_cast<int>(qf));
            }
          }
        }
      });
}

template void WinogradF2TransformQuantize<float>(int8_t* Vq, float* row_scales,
                                                 const float* src, int N,
                                                 int C,
                                                 sycl::queue& sycl_queue);
template void WinogradF2TransformQuantize<sycl::half>(
    int8_t* Vq, float* row_scales, const sycl::half* src, int N, int C,
    sycl::queue& sycl_queue);

// Stage 6B-2: fused F(2x2,3x3) dynamic INT8 Winograd Pass 3.
// M int32 [16,rows,Cout] + row_scales [rows,16] + w_scales [16*Cout] +
// bias [Cout] -> Y=A^T M A + bias (+act) NCHW [N,Cout,8,8].
// One thread per (n,tile,co); 16 gathers + 64-mul inverse (pure add/sub
// via At rows [1,1,1,0]/[0,1,-1,-1]). 100% GPU.
template <typename DstType>
void WinogradF2InverseDequant(int N, int Cout, DstType* output,
                              const int32_t* M, const float* row_scales,
                              const float* w_scales, const float* bias,
                              ActivationFunction act,
                              sycl::queue& sycl_queue) {
  if (N <= 0 || Cout <= 0 || output == nullptr || M == nullptr ||
      row_scales == nullptr || w_scales == nullptr || bias == nullptr) {
    return;
  }
  const int kTiles = 16;
  const int rows = N * kTiles;
  const size_t total = static_cast<size_t>(N) * kTiles * Cout;
  sycl_queue.parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx) {
    const size_t flat = idx[0];
    const int co = static_cast<int>(flat % static_cast<size_t>(Cout));
    const int nt = static_cast<int>(flat / static_cast<size_t>(Cout));
    const int n = nt / 16;
    const int tile = nt % 16;
    const int ti = tile / 4;
    const int tj = tile % 4;
    float m[4][4];
    for (int p = 0; p < 16; ++p) {
      const int a = p / 4;
      const int bb = p % 4;
      const int32_t acc =
          M[(static_cast<size_t>(p) * rows + nt) * Cout + co];
      const float rs = row_scales[static_cast<size_t>(nt) * 16u + p];
      const float ws = w_scales[static_cast<size_t>(p) * Cout + co];
      m[a][bb] = static_cast<float>(acc) * rs * ws;
    }
    // Y[x][y] = sum_ab At[x][a] m[a][b] At[y][b].
    const float At[2][4] = {{1.0f, 1.0f, 1.0f, 0.0f},
                            {0.0f, 1.0f, -1.0f, -1.0f}};
    const float b0 = bias[co];
    for (int x = 0; x < 2; ++x) {
      for (int y = 0; y < 2; ++y) {
        float s = 0.0f;
        for (int a = 0; a < 4; ++a) {
          const float atx = At[x][a];
          if (atx == 0.0f) continue;
          for (int bb = 0; bb < 4; ++bb) {
            const float aty = At[y][bb];
            if (aty == 0.0f) continue;
            s += atx * m[a][bb] * aty;
          }
        }
        float v = s + b0;
        if (act == ACTIVATION_RELU) {
          v = v > 0.0f ? v : 0.0f;
        } else if (act == ACTIVATION_MISH) {
          const float sp = (v > 0.0f ? v : 0.0f) +
                           sycl::log(1.0f + sycl::exp(-sycl::fabs(v)));
          v = v * sycl::tanh(sp);
        }
        const int oy = 2 * ti + x;
        const int ox = 2 * tj + y;
        output[(static_cast<size_t>(n) * Cout + co) * 64u + oy * 8u + ox] =
            static_cast<DstType>(v);
      }
    }
  });
}

template void WinogradF2InverseDequant<float>(int N, int Cout, float* output,
                                              const int32_t* M,
                                              const float* row_scales,
                                              const float* w_scales,
                                              const float* bias,
                                              ActivationFunction act,
                                              sycl::queue& sycl_queue);
template void WinogradF2InverseDequant<sycl::half>(
    int N, int Cout, sycl::half* output, const int32_t* M,
    const float* row_scales, const float* w_scales, const float* bias,
    ActivationFunction act, sycl::queue& sycl_queue);

template <typename T>
void SageAttnD32(int N, int H, const T* q_ptr, const T* k_ptr, const T* v_ptr,
                 const T* bias_ptr, T* out_fp, uint8_t* out_u8,
                 float out_inv_scale, float out_zp, float scale,
                 sycl::queue& sycl_queue) {
#if defined(__INTEL_LLVM_COMPILER) && !defined(USE_CUBLAS) && \
    !defined(USE_HIPBLAS)
  esimd_sage::launchSageAttnD32<T>(N, H, q_ptr, k_ptr, v_ptr, bias_ptr, out_fp,
                                   out_u8, out_inv_scale, out_zp, scale,
                                   sycl_queue);
#else
  (void)N;
  (void)H;
  (void)q_ptr;
  (void)k_ptr;
  (void)v_ptr;
  (void)bias_ptr;
  (void)out_fp;
  (void)out_u8;
  (void)out_inv_scale;
  (void)out_zp;
  (void)scale;
  (void)sycl_queue;
#endif
}

template void SageAttnD32<float>(int N, int H, const float* q, const float* k,
                                 const float* v, const float* bias,
                                 float* out_fp, uint8_t* out_u8,
                                 float out_inv_scale, float out_zp, float scale,
                                 sycl::queue& sycl_queue);
template void SageAttnD32<sycl::half>(int N, int H, const sycl::half* q,
                                      const sycl::half* k, const sycl::half* v,
                                      const sycl::half* bias,
                                      sycl::half* out_fp, uint8_t* out_u8,
                                      float out_inv_scale, float out_zp,
                                      float scale, sycl::queue& sycl_queue);
}  // namespace sycldnn_backend
}  // namespace lczero
