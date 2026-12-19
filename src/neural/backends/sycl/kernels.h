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

#include <sycl/sycl.hpp>
#include "sycl_common.h"
#include "neural/backends/shared/activation.h"

namespace lczero {
namespace sycldnn_backend {

// Adds two vectors (possibly of different sizes), also do optional
// activation (relu, tanh or sigmoid).
template <typename T>
void addVectors(T* c, T* a, T* b, int size, int asize, int bsize,
                ActivationFunction activation, sycl::queue &sycl_queue);

// Adds two vectors of equal size overwriting the first with the sum.
// This specialisation performs a transposition of the first 2 indexes
// of the second while performing the addition.
template <typename T>
void addVectorsHNC_NHC(T* a, T* b, int N, int H, int C, sycl::queue &sycl_queue);

// Optimized kernel to add bias to innermost dimension
// and perform optional activation (to be used with GEMMs/fully connected)
template <typename T>
void addBiasBatched(T* output, const T* input, const T* bias, int Batch, int N,
                    int C, ActivationFunction activation, sycl::queue &sycl_queue);

// Optimized kernel to add bias to innermost dimension
// and perform optional activation (to be used with GEMMs/fully connected)
template <typename T>
void addBiasBatched(T* output, const T* input, const T* bias, int Batch, int N,
                    int C, int Nstride, ActivationFunction activation, sycl::queue &sycl_queue);

// Add bias to convolution's output.
template <typename T>
void addBias_NCHW(T* c, T* a, T* b, int N, int C, int H, int W,
                  ActivationFunction activation, sycl::queue &sycl_queue);

// Conversion from NCHW to NHWC, can also change datatype depending on template
// params, also pad/un-pad elements from Batch or Channel dimensions
template <typename DstType, typename SrcType>
void convertNCHWtoNHWC(DstType* output_tensor, const SrcType* input_tensor,
                       int Nin, int Cin, int Nout, int Cout, int H, int W, sycl::queue &sycl_queue);

// Plain data-type conversion (no layout conversion).
template <typename DstType, typename SrcType>
void copyTypeConverted(DstType* op, SrcType* ip, int N, sycl::queue &sycl_queue);

// Perform batch normilization.
template <typename T>
void batchNorm(T* output, const T* input, const T* skipInput, int N, int C,
               int H, int W, float* means, float* var_multipliers,
               ActivationFunction activation, sycl::queue &sycl_queue);

// Unpack planes (input to network).
void expandPlanes_Fp32_NCHW(float* output, const uint64_t* masks,
                            const float* values, int n, sycl::queue &sycl_queue);

void expandPlanes_Fp16_NHWC(sycl::half* output, const uint64_t* masks,
                            const float* values, int n, sycl::queue &sycl_queue);

void expandPlanes_Fp16_NCHW(sycl::half* output, const uint64_t* masks,
                            const float* values, int n, sycl::queue &sycl_queue);

// Perform global avg pool.
template <typename T>
void globalAvgPool(int N, int C, T* output, const T* input,
                   const T* prevLayerBias, bool nhwc, sycl::queue &sycl_queue);

// Perform global scale.
template <typename T>
void globalScale(int N, int C, T* output, const T* input, const T* scaleBias,
                 const T* prevLayerBias, bool nhwc,
                 ActivationFunction activation, sycl::queue &sycl_queue);

// Perform Squeeze-and-Excitation (SE) in a single fused kernel.
// Returns false if the fused kernel can't handle the sizes.
bool Se_Fp16_NHWC(int N, int C, int numFc1Out, sycl::half* output,
                  const sycl::half* skip, const sycl::half* input,
                  const sycl::half* w1, const sycl::half* b1,
                  const sycl::half* w2, const sycl::half* b2,
                  const sycl::half* bPrev, ActivationFunction activation, sycl::queue &sycl_queue);

template <typename T>
void PolicyMap(int N, T* output, const T* input, const short* indices,
               int inputSize, int usedSize, int outputSize, sycl::queue &sycl_queue);

// Custom winograd helper functions
template <typename T>
void FilterTransform(int N, int C, T* transformedFilter, const T* filter, sycl::queue &sycl_queue);

template <typename T, bool nhcw>
void InputTransform(int N, int C, T* transformedInput, const T* input, sycl::queue &sycl_queue);

template <typename T, bool use_se, ActivationFunction activation, bool use_bias,
          bool use_skip, bool skipInput_nhcw, bool output_nhcw>
void OutputTransform(int N, int C, int se_K, T* output, const T* input,
                     const T* skip, const T* bias, const T* w1, const T* b1,
                     const T* w2, const T* b2, sycl::queue &sycl_queue);

template <typename T, bool use_se, ActivationFunction activation, bool use_bias,
          bool use_skip>
void OutputInputTransform(int N, int C, int se_K, T* output, const T* input,
                          const T* skip, const T* bias, const T* w1,
                          const T* b1, const T* w2, const T* b2, sycl::queue &sycl_queue);

template <typename T>
void Softmax(int N, int C, T* output, const T* input, const T* input2, sycl::queue &sycl_queue);

template <typename T>
void LayerNorm(int N, int C, T* output, const T* input, const T* bias,
               const T* skip, const T* gammas, const T* betas, float ep,
               float alpha, ActivationFunction act, sycl::queue &sycl_queue,
               uint8_t* quantized_out = nullptr, float inv_scale = 0.0f,
               float zero_point = 0.0f);

// Phase-3 Front A: fused LayerNorm + dynamic per-row INT8 quantize.
// Matches the unfused pair (LayerNorm fp16 output + quantizeSymmetricS8PerRow
// over the stored values) by operating on the rounded T values with the same
// scale=max(absmax,1e-6)/127, q=clamp(rint(x/scale),-127,127) stored as
// u8 q+128 contract. The LN output feeds the next dynamic GEMM input,
// saving one dispatch + one fp16 round-trip per site. quant_subrows splits
// each LN row into that many contiguous sub-rows for absmax/scales.
// NOTE (measured): whole-row fusion (subrows=1, smolgen dense1->dense2) is
// bit-exact (300/300 FENs); the sub-row path was reverted at its call site
// after showing rare 1-ulp LN drift under icx fast-math (see layers).
template <typename T>
void LayerNormQuantizeDynRow(int N, int C, T* output, const T* input,
                             const T* bias, const T* skip, const T* gammas,
                             const T* betas, float ep, float alpha,
                             ActivationFunction act, uint8_t* quantized_out,
                             float* row_scales, int quant_subrows,
                             sycl::queue &sycl_queue);

template <typename T>
void ComputePromotionLogits(int N, int C, T* output, const T* keys,
                            const T* ppo, const T* policy_attn_logits, sycl::queue &sycl_queue);

// Wave-3 P3c SQ109: divide input plane 109 by 100 in-place before INT8
// quantize (INT8 ip_emb weights carry x100 in the plane-109 column).
template <typename T>
void ScalePlane109(T* data, int rows, int cols, sycl::queue& sycl_queue);

// Phase-3 Front A: fused SQ109 scale + static uint8 quantize for ip_emb.
// Bit-exact vs the unfused pair (ScalePlane109 + quantizeToU8): the /100
// uses the same (T)((float)x*0.01f) rounding, then q=clamp(
// rint(x*inv_scale)+zp,0,255). Saves one dispatch + one fp16 round-trip.
template <typename T>
void ScalePlane109QuantizeU8(uint8_t* dst_u8, const T* src, int rows, int cols,
                             float inv_scale, int zp,
                             sycl::queue& sycl_queue);

// Wave-3 P3d promo: gather K rows [56,64) of wk [N,64,C] + quantize to
// [N*8,C]. Dynamic: symmetric s8 per-row (same numerics as
// quantizeSymmetricS8PerRow); static: u8 with inv_scale/zp. 100% GPU.
template <typename SrcType>
void QuantizePromoK8Slice(uint8_t* dst_u8, float* row_scales, const SrcType* wk,
                          int N, int C, float inv_scale, int zp, bool dynamic_act,
                          sycl::queue& sycl_queue);

// Wave-3 P3d promo epilogue: knight-row fold + policy-slice add + interleave
// into policy output. Mirrors phases 2-3 of promotion_logits_kernel.
template <typename T>
void PromoOffsetsEpilogue(T* output, const T* offsets,
                          const T* policy_attn_logits, int N,
                          sycl::queue& sycl_queue);

template <typename T>
void inputPreprocessForAttentionBody(T* output, const T* input,
                                     const T* encoding, int N, int input_size,
                                     int encoding_size,
                                     bool is_pe_dense_embedding,
                                     sycl::queue &sycl_queue);

template <typename T>
void applyInputGating(T* output, const T* input, const T* mult, const T* add,
                      int N, int HW, int C, sycl::queue &sycl_queue);

template <typename T>
void genOffsetPointers(T** offsets, int heads, int max_batch, int depth,
                       int d_model, T* k, T* q, T* b1, T* v, T* b2, sycl::queue &sycl_queue);

// DP4A INT8 FlashAttention for D=32 MHA blocks (seq=64): fuses QK^T + SmolgenBias +
// single-pass sub-group Softmax + P*V, with optional fused static uint8 output
// quantization for the following INT8 mha_dense GEMM.
template <typename T>
void Int8FlashAttnD32(int N, int H, const T* q, const T* k, const T* v,
                      const T* bias, T* out_fp, uint8_t* out_u8,
                      float out_inv_scale, float out_zp, float scale,
                      sycl::queue& sycl_queue);

// W8A8 INT8 quantization/dequantization kernels for Transformer EncoderBlock.
template <typename SrcType>
void quantizeToU8(uint8_t* dst, const SrcType* src, int total_elems,
                  float inv_scale, int zp, sycl::queue& sycl_queue);

template <typename DstType>
void dequantBiasUnpackQKV(DstType* q_out, DstType* k_out, DstType* v_out,
                          const int32_t* s32_in, const float* comb_scales_3d,
                          const DstType* biases_3d, int batch_tokens,
                          int d_model, sycl::queue& sycl_queue);

// Dynamic row-scaled QKV unpack: out = acc*row_scale[r]*w_scale[c]+bias.
template <typename DstType>
void dequantRowScaledUnpackQKV(DstType* q_out, DstType* k_out, DstType* v_out,
                              const int32_t* s32_in, const float* row_scales,
                              const float* w_scales_3d,
                              const DstType* biases_3d, int batch_tokens,
                              int d_model, sycl::queue& sycl_queue);

template <typename DstType>
void dequantS32ToDataType(DstType* dst, const int32_t* s32_in,
                          const float* comb_scales, int batch_tokens,
                          int num_outputs, sycl::queue& sycl_queue);

template <typename BiasType>
void dequantBiasActQuantizeU8(uint8_t* dst_u8, const int32_t* s32_in,
                              const float* comb_scales, const BiasType* bias,
                              int batch_tokens, int num_outputs,
                              ActivationFunction act, float next_inv_scale,
                              int next_zp, sycl::queue& sycl_queue);

// Dynamic per-row symmetric INT8 quantization for QCALv2 dynamic_act sites.
// Contract: scale[r] = max(row_absmax[r], 1e-6)/127,
//   q = clamp(nearbyint(x/scale), -127, 127), stored as u8 q+128 for
//   oneMKL gemm_bias (bo=128). 100% GPU, no CPU offload.
template <typename SrcType>
void quantizeSymmetricS8PerRow(uint8_t* dst_u8, float* row_scales,
                               const SrcType* src, int rows, int cols,
                               sycl::queue& sycl_queue);

// Dynamic row-scaled dequant epilogue: out = acc*row_scale[r]*w_scale[c]+bias[c].
template <typename DstType>
void dequantRowScaled(DstType* dst, const int32_t* s32_in,
                      const float* row_scales, const float* w_scales,
                      const DstType* bias, int rows, int cols,
                      sycl::queue& sycl_queue);

// im2col for 3x3 stride-1 pad-1 policy convs (NCHW 8x8, 100% GPU).
// Input [N,C,8,8] -> col [N*64, C*9] row-major.
// Static: q=clamp(rint(x*inv_scale)+zp). Dynamic (post-activation inputs are
// one-sided, so symmetric wastes half its range): asymmetric per-row
// min/max, scale=(max-min)/255, zp=-min/scale (float, unclamped),
// q=clamp(rint(x/scale+zp),0,255); pairs with row-zp-aware dequant.
template <typename SrcType>
void im2colNCHW3x3(uint8_t* dst_u8, float* row_scales, float* row_zps,
                   const SrcType* src, int N, int C, int zp, float inv_scale,
                   bool dynamic_act, sycl::queue& sycl_queue);

// NCHW <-> NHWC helpers and fused FP32-accumulated NHWC SE + Skip + Act
// for Int8ResidualTower (oneDNN SYCL DP4A conv1+conv2 bridge).
template <typename DataType>
void transposeNCHWtoNHWC_Int8Tower(DataType* dst_nhwc, const DataType* src_nchw,
                                   int N_real, int N_pad, int C,
                                   sycl::queue& sycl_queue);

template <typename DataType>
void transposeNHWCtoNCHW_Int8Tower(DataType* dst_nchw, const DataType* src_nhwc,
                                   int N, int C, sycl::queue& sycl_queue);

template <typename DataType>
void fusedSE_SkipAct_NHWC(DataType* output, const DataType* skip,
                          const DataType* conv2_out, const float* w1_t,
                          const float* b1, const float* w2_t, const float* b2,
                          int N, int C, int se_k, ActivationFunction act,
                          sycl::queue& sycl_queue);

template <typename DataType>
void addSkipAct_NHWC(DataType* output, const DataType* skip,
                     const DataType* conv2_out, int total_elems,
                     ActivationFunction act, sycl::queue& sycl_queue);

// Stage 6B-2: fused F(2x2,3x3) dynamic INT8 Winograd kernels (SYCL, oneMKL).
// Pass 1: fused input-transform V=B^T d B + per-point-per-tile dynamic
// symmetric quantize. Input NCHW [N,C,8,8] -> Vq int8 [16,rows=N*16,C]
// row-major (stride rows*C per point) + row_scales [rows,16] float
// (r*16+p). ONE kernel, zero FP32 V write. 100% GPU.
// Stage 6C: coalesced version computes all 16 points per (n,tile) in one
// work-group (single 4x4 d load, shared eb table, 16 reductions).
template <typename SrcType>
void WinogradF2TransformQuantize(int8_t* Vq, float* row_scales,
                                 const SrcType* src, int N, int C,
                                 sycl::queue& sycl_queue);

// Pass 3: fused dequant + inverse Y=A^T M A + bias + activation.
// M int32 [16,rows=N*16,Cout] row-major [rows,Cout] per point
// (stride rows*Cout), row_scales [rows,16], w_scales [16*Cout] per
// (point,Cout), bias [Cout] float -> output NCHW [N,Cout,8,8].
// ONE kernel. 100% GPU. The conv2 bias-only variant uses
// ACTIVATION_NONE and the existing SE/skip tail handles the handoff.
template <typename DstType>
void WinogradF2InverseDequant(int N, int Cout, DstType* output,
                              const int32_t* M, const float* row_scales,
                              const float* w_scales, const float* bias,
                              ActivationFunction act,
                              sycl::queue& sycl_queue);
}  // namespace sycldnn_backend
}  // namespace lczero
