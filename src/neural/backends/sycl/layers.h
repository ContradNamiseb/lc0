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

#pragma once

#include <cstddef>
#include <cstdint>
#include <sycl/sycl.hpp>

#include <vector>
#include "neural/backends/shared/activation.h"
#include "neural/network_legacy.h"
#include "sycl_common.h"

namespace lczero {
namespace sycldnn_backend {

// The Layer objects only hold memory for weights, biases, etc
// memory for input and output tensors is provided by caller of Eval.

template <typename DataType>
class BaseLayer {
 public:
  int GetC() const { return C; }
  int GetH() const { return H; }
  int GetW() const { return W; }
  sycl::queue GetSycl_Queue() { return sycl_queue_;}

  bool isNHWC() const { return nhwc_; }

  BaseLayer(int c, int h, int w, BaseLayer* ip, sycl::queue& sycl_queue);
  BaseLayer(int c, int h, int w, BaseLayer* ip, bool nhwc, sycl::queue& sycl_queue);
  virtual ~BaseLayer() = default;
  size_t GetOutputSize(int N) const { return sizeof(DataType) * N * C * H * W; }

  // Input2 is optional (skip connection).
  // virtual void Eval(int N, DataType* output, const DataType* input,
  //                  const DataType* input2, void* scratch, size_t
  //                  scratch_size, cudnnHandle_t cudnn, dpct::queue_ptr cublas,
  //                  dpct::queue_ptr stream, DataType*** = nullptr) = 0;

  virtual void Eval(int N, DataType* output, const DataType* input,
                    const DataType* input2, void* scratch, size_t scratch_size,
                    sycl::queue &sycl_queue, DataType*** = nullptr) = 0;

 protected:
  BaseLayer* input_;
  sycl::queue& sycl_queue_;

  int C;  // Output tensor dimensions.
  int H;
  int W;

  bool nhwc_;  // tensor layout

  void cublasRowMajorMatrixMul(const DataType* A, const DataType* B,
                               DataType* Out, int M, int N, int K,
                               int batchSize, sycl::queue &sycl_queue);
};

template <typename DataType>
class FCLayer : public BaseLayer<DataType> {
  using BaseLayer<DataType>::nhwc_;
  using BaseLayer<DataType>::sycl_queue_;

 public:
  FCLayer(BaseLayer<DataType>* ip, int C, int H, int W, bool bias,
          ActivationFunction activation, sycl::queue &sycl_queue);
  ~FCLayer();

  void LoadWeights(float* cpuWeight, float* cpuBias, void* scratch);
  // Optional W8A8 INT8 dense GEMM (Wave-3 P3b/P3d MLH heads). Default off;
  // call after LoadWeights when the QCAL sidecar carries INT8 for this layer.
  void EnableInt8(const std::vector<int8_t>& w_i8,
                  const std::vector<float>& w_scales, float act_scale,
                  uint8_t act_zp, bool dynamic_act, int max_batch);
  // void Eval(int N, DataType* output, const DataType* input,
  //           const DataType* input2, void* scratch, size_t scratch_size,
  //           cudnnHandle_t cudnn, dpct::queue_ptr cublas, dpct::queue_ptr
  //           stream, DataType*** = nullptr) override;

  void Eval(int N, DataType* output, const DataType* input,
            const DataType* input2, void* scratch, size_t scratch_size,
            sycl::queue &sycl_queue, DataType*** = nullptr) override;

 private:
  const bool use_bias_;
  const ActivationFunction act_;
  DataType* weights_ = nullptr;
  DataType* biases_ = nullptr;
  // W8A8 INT8 staging (allocated by EnableInt8, 100% GPU, no per-Eval malloc).
  bool use_int8_ = false;
  int8_t* w_s8_ = nullptr;
  float* w_scales_ = nullptr;
  float* comb_scales_ = nullptr;
  float inv_act_scale_ = 0.0f;
  uint8_t act_zp_ = 0;
  bool dynamic_act_ = false;
  uint8_t* int8_buf_ = nullptr;
  int32_t* s32_buf_ = nullptr;
  int32_t* zero_co_ = nullptr;
  float* row_scales_ = nullptr;
};

template <typename DataType>
class PolicyMapLayer : public BaseLayer<DataType> {
  using BaseLayer<DataType>::nhwc_;
  using BaseLayer<DataType>::sycl_queue_;

 public:
  PolicyMapLayer(BaseLayer<DataType>* ip, int C, int H, int W, int usedSize,
                 bool attention, sycl::queue &sycl_queue);
  ~PolicyMapLayer();

  void LoadWeights(const short* cpuWeight, void* scratch);

  void Eval(int N, DataType* output, const DataType* input,
            const DataType* input2, void* scratch, size_t scratch_size, sycl::queue &sycl_queue,
            DataType*** = nullptr) override;

 private:
  int used_size_;  // Size of the input without padding (typically 73x64).
                   // This is over-written to contain size with padding
                   // (typically 80x64) after CHW->HWC conversion for fp16.
  const bool attention_map_;
  short* weights_ = nullptr;
};

// Fused SE layer:
// (optional bias add +) global avg -> FC1 -> FC2 -> global scale -> add skip
// connection -> RELU.
template <typename DataType>
class SELayer : public BaseLayer<DataType> {
  using BaseLayer<DataType>::C;
  using BaseLayer<DataType>::nhwc_;
  using BaseLayer<DataType>::sycl_queue_;

 public:
  SELayer(BaseLayer<DataType>* ip, int numFc1Out, bool addPrevLayerBias,
          ActivationFunction activation, sycl::queue &sycl_queue);
  ~SELayer();

  void LoadWeights(float* w1, float* b1, float* w2, float* b2,
                   float* prevLayerBias, void* scratch);

  void Eval(int N, DataType* output, const DataType* input,
            const DataType* input2, void* scratch, size_t scratch_size,
            sycl::queue &sycl_queue, DataType*** = nullptr) override;

 private:
  DataType* w1_ = nullptr;
  DataType* w1_t_ = nullptr;  // transposed copy used by fused SE kernel
  DataType* b1_ = nullptr;
  DataType* w2_ = nullptr;
  DataType* w2_t_ = nullptr;
  DataType* b2_ = nullptr;
  DataType* bPrev_ = nullptr;
  int numFc1Out_;
  bool addPrevLayerBias_;
  const ActivationFunction act_;
};

// Multi-pass Winograd Conv fused with (optional) SE
template <typename DataType>
class FusedWinogradConvSELayer : public BaseLayer<DataType> {
  using BaseLayer<DataType>::C;
  using BaseLayer<DataType>::H;
  using BaseLayer<DataType>::W;
  using BaseLayer<DataType>::GetC;
  using BaseLayer<DataType>::GetH;
  using BaseLayer<DataType>::GetW;
  using BaseLayer<DataType>::nhwc_;
  using BaseLayer<DataType>::sycl_queue_;

 public:
  FusedWinogradConvSELayer(BaseLayer<DataType>* ip, int C, int H, int W,
                           int Cin, ActivationFunction activation, bool bias,
                           bool skipAdd, bool se, int se_k, 
                           sycl::queue &sycl_queue, bool op_nhcw = false);

  ~FusedWinogradConvSELayer();
  void LoadWeights(float* pfilter, float* pBias, void* scratch);
  void LoadSEWeights(float* w1, float* b1, float* w2, float* b2, void* scratch);
  void Eval(int N, DataType* output, const DataType* input,
            const DataType* input2, void* scratch, size_t scratch_size,
            sycl::queue &sycl_queue, DataType*** = nullptr) override;

 private:
  const int c_input_;
  const ActivationFunction act_;
  const bool use_bias_;
  const bool skip_add_;
  const bool has_se_;
  const int se_k_;
  const bool op_nhcw_;

  DataType* biases_ = nullptr;
  DataType* transformed_weights_ = nullptr;  // After winograd transform.

  // Weights and Biases for (optional) SE.
  DataType* w1_;
  DataType* w2_;
  DataType* b1_;
  DataType* b2_;
};

template <typename DataType>
class Conv1Layer : public BaseLayer<DataType> {
  using BaseLayer<DataType>::C;
  using BaseLayer<DataType>::H;
  using BaseLayer<DataType>::W;
  using BaseLayer<DataType>::GetC;
  using BaseLayer<DataType>::GetH;
  using BaseLayer<DataType>::GetW;
  using BaseLayer<DataType>::nhwc_;
  using BaseLayer<DataType>::sycl_queue_;

 public:
  Conv1Layer(BaseLayer<DataType>* ip, int C, int H, int W, int Cin,
             ActivationFunction activation, bool bias, sycl::queue &sycl_queue);

  ~Conv1Layer();
  void LoadWeights(float* pfilter, float* pBias, void* scratch);
  void Eval(int N, DataType* output, const DataType* input,
            const DataType* input2, void* scratch, size_t scratch_size,
            sycl::queue &sycl_queue, DataType*** = nullptr) override;

 private:
  const int c_input_;
  const ActivationFunction act_;
  const bool use_bias_;

  DataType* biases_ = nullptr;
  DataType* weights_ = nullptr;

  // uses stride of 0 to read a vector as a matrix
   void cublasSpecialMatrixMul(const DataType* A, const DataType* B,
                              DataType* Out, int M, int N, int K, int batchSize, sycl::queue &sycl_queue);
};

// Multi-pass Winograd Conv fused with (optional) SE
template <typename DataType>
class ResidualBlock : public BaseLayer<DataType> {
  using BaseLayer<DataType>::C;
  using BaseLayer<DataType>::H;
  using BaseLayer<DataType>::W;
  using BaseLayer<DataType>::GetC;
  using BaseLayer<DataType>::GetH;
  using BaseLayer<DataType>::GetW;
  using BaseLayer<DataType>::sycl_queue_;

 public:
  ResidualBlock(BaseLayer<DataType>* ip, int C, bool se, int se_k,
                bool first, bool last,
                ActivationFunction activation, int shared_mem_size, sycl::queue &sycl_queue);

  ~ResidualBlock();
  void LoadWeights0(float* pfilter, float* pBias, void* scratch);
  void LoadWeights1(float* pfilter, float* pBias, void* scratch);
  void LoadSEWeights(float* w1, float* b1, float* w2, float* b2, void* scratch);

  void Eval(int N, DataType* output, const DataType* input,
            const DataType* input2, void* scratch, size_t scratch_size,
            sycl::queue &sycl_queue, DataType*** = nullptr) override;

 private:
  const bool has_se_;
  const int se_k_;
  const int c_input_;
  const bool first_block_;
  const bool last_block_;
  const int shared_mem_size_;
  const ActivationFunction act_;

  DataType* biases0_ = nullptr;
  DataType* biases1_ = nullptr;
  DataType* transformed_weights0_ = nullptr;  // After winograd transform.
  DataType* transformed_weights1_ = nullptr;  // After winograd transform.

  // Weights and Biases for (optional) SE.
  DataType* w1_;
  DataType* w2_;
  DataType* b1_;
  DataType* b2_;
};

// Shared INT8 global Smolgen weights lifted to AttentionBody so all encoder
// blocks reuse one device allocation instead of duplicating it per block.
struct SmolgenSharedInt8 {
  bool enabled = false;
  bool dynamic = false;
  int8_t* w_s8 = nullptr;
  float* w_scales = nullptr;
  float* comb_scales = nullptr;
  float inv_act_scale = 0.0f;
  uint8_t act_zp = 0;
};

template <typename DataType>
class EncoderBlock {
 public:
  EncoderBlock(const MultiHeadWeights::EncoderLayer& cpu_weights, void* scratch,
               int heads, int size, float alpha,
               DataType* smolgen_global_scratch, int smolgen_global_size,
               int max_batch_size, ActivationFunction smolgen_act,
               ActivationFunction ffn_act, float default_eps, sycl::queue &sycl_queue,
               bool use_int8 = false,
               const BaseWeights* base_weights = nullptr,
               const SmolgenSharedInt8* shared_smolgen_int8 = nullptr);
  ~EncoderBlock();

  void Eval(int N, DataType* inpop, DataType* scratch0, DataType* scratch1,
            DataType* scratch2, sycl::queue &sycl_queue,
            DataType*** offset_pointers,
            uint8_t* int8_act_buf = nullptr,
            int32_t* int32_gemm_buf = nullptr,
            const int32_t* int32_zero_co = nullptr,
            bool qkv_already_quantized = false,
            uint8_t* ln2_quantized_out = nullptr,
            float next_qkv_inv_scale = 0.0f, int next_qkv_zp = 0,
            bool use_int8_ln_fusion = true, bool use_int8_flash_attn = false,
            uint8_t* shared_smol_int8_buf = nullptr,
            float* shared_smol_row_scales = nullptr);

  bool uses_int8() const { return use_int8_ || use_smolgen_int8_ || use_smol_global_int8_;
  }
  bool NeedsSmolRowScales() const {
    return (use_int8_ && use_int8_dynamic()) || use_smolgen_int8_ ||
           (use_smol_global_int8_ && smol_global_dynamic_);
  }
  size_t SmolInt8NeedBytes() const {
    if (!has_smolgen_ || !(use_smolgen_int8_ || use_smol_global_int8_)) {
      return 0;
    }
    const size_t mb = static_cast<size_t>(max_batch_size_);
    const size_t heads = static_cast<size_t>(std::max(encoder_heads_, 1));
    const size_t d_model = static_cast<size_t>(std::max(mha_q_size_, 1));
    const size_t hidden = static_cast<size_t>(std::max(smol_compress_size_, 1));
    const size_t d1 = static_cast<size_t>(std::max(smol_dense_1_size_, 1));
    const size_t gen_sz = (heads > 0 && smol_dense_2_size_ > 0)
                              ? static_cast<size_t>(smol_dense_2_size_) / heads
                              : static_cast<size_t>(256);
    size_t need = mb * 64 * d_model;
    need = std::max(need, mb * 64 * hidden);
    need = std::max(need, mb * d1);
    need = std::max(need, mb * heads * gen_sz);
    return need; }
  int d_model() const { return mha_q_size_; }
  int d_ff() const { return ffn_dense1_size_; }
  float qkv_inv_scale() const { return qkv_inv_act_scale_; }
  int qkv_zp() const { return qkv_act_zp_; }

  // all GPU side pointers
  DataType *mha_q_w, *mha_q_b;
  DataType *mha_k_w, *mha_k_b;
  DataType *mha_v_w, *mha_v_b;
  DataType *mha_qkv_w, *mha_qkv_b;
  DataType *mha_dense_w, *mha_dense_b;

  DataType *ln1_gammas, *ln1_betas;

  DataType *ffn_dense1_w, *ffn_dense1_b;
  DataType *ffn_dense2_w, *ffn_dense2_b;

  DataType *ln2_gammas, *ln2_betas;

  DataType *smol_compress;
  DataType *smol_dense1_w, *smol_dense1_b;
  DataType *smol_dense2_w, *smol_dense2_b;
  DataType *smol_ln1_gammas, *smol_ln1_betas;
  DataType *smol_ln2_gammas, *smol_ln2_betas;
  DataType *smol_global;

  // Optional W8A8 INT8 weights & pre-multiplied combined dequant scales
  bool use_int8_ = false;
  int8_t* mha_qkv_w_s8_ = nullptr;
  float* mha_qkv_comb_scales_ = nullptr;
  float qkv_inv_act_scale_ = 0.0f;
  uint8_t qkv_act_zp_ = 0;
  // QCALv2 dynamic_act trunk support: per-output w scales + dynamic flag.
  // Row scales reuse smol_row_scales_ (per-block scratch, sequential use).
  float* mha_qkv_w_scales_ = nullptr;
  bool qkv_dynamic_ = false;

  int8_t* mha_dense_w_s8_ = nullptr;
  float* mha_dense_comb_scales_ = nullptr;
  float dense_inv_act_scale_ = 0.0f;
  uint8_t dense_act_zp_ = 0;
  float* mha_dense_w_scales_ = nullptr;
  bool dense_dynamic_ = false;

  int8_t* ffn_dense1_w_s8_ = nullptr;
  float* ffn_dense1_comb_scales_ = nullptr;
  float ffn_dense1_inv_act_scale_ = 0.0f;
  uint8_t ffn_dense1_act_zp_ = 0;
  float* ffn_dense1_w_scales_ = nullptr;
  bool ffn_dense1_dynamic_ = false;

  int8_t* ffn_dense2_w_s8_ = nullptr;
  float* ffn_dense2_comb_scales_ = nullptr;
  float ffn_dense2_inv_act_scale_ = 0.0f;
  uint8_t ffn_dense2_act_zp_ = 0;
  float* ffn_dense2_w_scales_ = nullptr;
  bool ffn_dense2_dynamic_ = false;

  bool use_int8_dynamic() const {
    return qkv_dynamic_ || dense_dynamic_ || ffn_dense1_dynamic_ ||
           ffn_dense2_dynamic_;
  }

  // Smolgen W8A8 INT8 (QCALv2 kinds 8/9/10, static or dynamic_act).
  // Consume QCALv2 FP32-calibrated w_i8/w_scales/LN gammas/betas/FBC biases
  // directly; no runtime weight re-quantization. 100% GPU.
  bool use_smolgen_int8_ = false;
  int8_t* smol_compress_s8_ = nullptr;
  float* smol_compress_w_scales_ = nullptr;
  float* smol_compress_comb_scales_ = nullptr;
  float smol_compress_inv_act_scale_ = 0.0f;
  uint8_t smol_compress_act_zp_ = 0;
  bool smol_compress_dynamic_ = false;
  int8_t* smol_dense1_s8_ = nullptr;
  float* smol_dense1_w_scales_ = nullptr;
  float* smol_dense1_comb_scales_ = nullptr;
  float smol_dense1_inv_act_scale_ = 0.0f;
  uint8_t smol_dense1_act_zp_ = 0;
  bool smol_dense1_dynamic_ = false;
  int8_t* smol_dense2_s8_ = nullptr;
  float* smol_dense2_w_scales_ = nullptr;
  float* smol_dense2_comb_scales_ = nullptr;
  float smol_dense2_inv_act_scale_ = 0.0f;
  uint8_t smol_dense2_act_zp_ = 0;
  bool smol_dense2_dynamic_ = false;
  // Per-row scales for dynamic_act GEMMs (max rows = max_batch*64).
  float* smol_row_scales_ = nullptr;
  // Dedicated Smolgen activation staging: Smolgen runs before MHA QKV in Eval
  // and must not clobber the shared LN-fusion u8 input staged for next QKV.
  uint8_t* smol_int8_buf_ = nullptr;
  size_t smol_int8_cap_ = 0;
  // Shared global smolgen_w INT8 (QCALv2 kind 11, static or dynamic).
  bool use_smol_global_int8_ = false;
  bool owns_smol_global_int8_ = false;
  int8_t* smol_global_s8_ = nullptr;
  float* smol_global_w_scales_ = nullptr;
  float* smol_global_comb_scales_ = nullptr;
  float smol_global_inv_act_scale_ = 0.0f;
  uint8_t smol_global_act_zp_ = 0;
  bool smol_global_dynamic_ = false;

  int mha_q_size_;
  int mha_k_size_;
  int mha_v_size_;
  int mha_dense_size_;

  int ffn_dense1_size_;
  int ffn_dense2_size_;

  int embedding_op_size_;
  int encoder_heads_;

  float alpha_;  // scale to apply to skip connection add
  float default_eps_;  // value of epsilon where it wasn't specified in training

  const bool has_smolgen_;
  const ActivationFunction smolgen_activation_;
  const ActivationFunction ffn_activation_;

  // Output sizes for smolgen layers.
  int smol_compress_size_;
  int smol_dense_1_size_;
  int smol_dense_2_size_;
  int smol_global_size_;

  const int max_batch_size_;

  sycl::queue sycl_queue_;
};

// The Attention policy head implementation
// Responsible for loading weights into GPU memory, and evaluating the entire
// policy head
template <typename DataType>
class AttentionPolicyHead : public BaseLayer<DataType> {
  using BaseLayer<DataType>::C;
  using BaseLayer<DataType>::H;
  using BaseLayer<DataType>::W;
  using BaseLayer<DataType>::GetC;
  using BaseLayer<DataType>::GetH;
  using BaseLayer<DataType>::GetW;
  using BaseLayer<DataType>::sycl_queue_;

 public:
  AttentionPolicyHead(BaseLayer<DataType>* ip,
                      const MultiHeadWeights::PolicyHead& weights,
                      void* scratch, bool attention_body,
                      ActivationFunction act, int max_batch_size, sycl::queue &sycl_queue);

  ~AttentionPolicyHead();
  void Eval(int N, DataType* output, const DataType* input,
            const DataType* input2, void* scratch, size_t scratch_size,
            sycl::queue &sycl_queue, DataType*** = nullptr) override;

 private:
  // GPU allocations to hold various weights used by the attention policy head
  DataType *ip_pol_w_, *ip_pol_b_;    // "embedding" in policy attention
  DataType *ip2_pol_w_, *ip2_pol_b_;  // "wq" in policy attention
  DataType *ip3_pol_w_, *ip3_pol_b_;  // "wk" in policy attention
  DataType *ip4_pol_w_;               // "ppo" in policy attention

  DataType *wqk_w_, *wqk_b_;  // allocation containing both "wq" and "wq"

  // QCALv2 attention-policy INT8 (kinds 14/15, static or dynamic_act).
  // Consume calibrated w_i8/w_scales/FBC biases directly; 100% GPU.
  bool use_attn_pol_int8_ = false;
  int8_t *ip_pol_s8_ = nullptr;
  float *ip_pol_w_scales_ = nullptr;
  float *ip_pol_comb_scales_ = nullptr;
  float ip_pol_inv_act_scale_ = 0.0f;
  uint8_t ip_pol_act_zp_ = 0;
  bool ip_pol_dynamic_ = false;
  int8_t *wqk_s8_ = nullptr;
  float *wqk_w_scales_ = nullptr;
  float *wqk_comb_scales_ = nullptr;
  float wqk_inv_act_scale_ = 0.0f;
  uint8_t wqk_act_zp_ = 0;
  bool wqk_dynamic_ = false;
  float *attn_pol_row_scales_ = nullptr;
  uint8_t *attn_int8_buf_ = nullptr;
  int32_t *attn_s32_buf_ = nullptr;
  int32_t *attn_zero_ = nullptr;
  // Wave-3 P3d promo (kind 15 sub 3, weight-only, dynamic-row): INT8 GEMM over
  // the gathered K-slice rows + PromoOffsetsEpilogue. 100% GPU.
  bool use_ip4_pol_int8_ = false;
  int8_t *ip4_s8_ = nullptr;
  float *ip4_w_scales_ = nullptr;
  float *ip4_comb_scales_ = nullptr;
  float ip4_inv_act_scale_ = 0.0f;
  uint8_t ip4_act_zp_ = 0;
  bool ip4_dynamic_ = false;
  uint8_t *promo_u8_ = nullptr;
  int32_t *promo_s32_ = nullptr;
  int32_t *promo_zero_ = nullptr;
  float *promo_row_scales_ = nullptr;
  DataType *promo_out_ = nullptr;
  int max_batch_size_ = 0;

  int embedding_op_size_;
  int wq_op_size_;
  int wk_op_size_;

  int encoder_heads_;
  int policy_d_model_;
  bool attention_body_;
  ActivationFunction act_;

  std::vector<EncoderBlock<DataType>*> encoder_weights_;
};

template <typename DataType>
class EmbeddingLayer : public BaseLayer<DataType> {
  using BaseLayer<DataType>::C;
  using BaseLayer<DataType>::H;
  using BaseLayer<DataType>::W;
  using BaseLayer<DataType>::sycl_queue_;

 public:
  EmbeddingLayer(BaseLayer<DataType>* ip,
                 const std::vector<float>& biases, void* scratch,
                 ActivationFunction activation, sycl::queue &sycl_queue);
  ~EmbeddingLayer();
  // Uploads the FP weights unless EnableInt8 already succeeded.
  void LoadWeights(const std::vector<float>& weights, void* scratch);
  // Optional W8A8 INT8 dense GEMM (Wave-3 P3b MLH ip_mov). Default off.
  void EnableInt8(const std::vector<int8_t>& w_i8,
                  const std::vector<float>& w_scales, float act_scale,
                  uint8_t act_zp, bool dynamic_act, int max_batch);

  // void Eval(int N, DataType* output, const DataType* input,
  //           const DataType* input2, void* scratch, size_t scratch_size,
  //           cudnnHandle_t cudnn, dpct::queue_ptr cublas, dpct::queue_ptr
  //           stream, DataType*** = nullptr) override;

  void Eval(int N, DataType* output, const DataType* input,
            const DataType* input2, void* scratch, size_t scratch_size,
            sycl::queue &sycl_queue, DataType*** = nullptr) override;

 private:
  DataType *weights_, *biases_;
  ActivationFunction act_;
  // W8A8 INT8 staging (allocated by EnableInt8, 100% GPU, no per-Eval malloc).
  bool use_int8_ = false;
  int8_t* w_s8_ = nullptr;
  float* w_scales_ = nullptr;
  float* comb_scales_ = nullptr;
  float inv_act_scale_ = 0.0f;
  uint8_t act_zp_ = 0;
  bool dynamic_act_ = false;
  uint8_t* int8_buf_ = nullptr;
  int32_t* s32_buf_ = nullptr;
  int32_t* zero_co_ = nullptr;
  float* row_scales_ = nullptr;
};

// The Attention body implementation
// Responsible for loading weights into GPU memory, and evaluating the entire
// attention network part of the body including the stack of encoder layers
template <typename DataType>
class AttentionBody : public BaseLayer<DataType> {
  using BaseLayer<DataType>::C;
  using BaseLayer<DataType>::H;
  using BaseLayer<DataType>::W;
  using BaseLayer<DataType>::GetC;
  using BaseLayer<DataType>::GetH;
  using BaseLayer<DataType>::GetW;
  using BaseLayer<DataType>::sycl_queue_;

 public:
  AttentionBody(const MultiHeadWeights& weights, void* scratch,
                Activations activations, int num_res_blocks, int input_c,
                int max_batch_size, bool is_pe_dense_embedding,
                sycl::queue &sycl_queue, bool use_int8 = false,
                bool use_int8_ln_fusion = true, bool use_int8_flash_attn = false);
  ~AttentionBody();
  // void Eval(int N, DataType* output, const DataType* input,
  //           const DataType* input2, void* scratch, size_t scratch_size,
  //           cudnnHandle_t cudnn, dpct::queue_ptr cublas, dpct::queue_ptr
  //           stream, DataType*** = nullptr) override;

  void Eval(int N, DataType* output, const DataType* input,
            const DataType* input2, void* scratch, size_t scratch_size,
            sycl::queue &sycl_queue, DataType*** = nullptr) override;

 private:
  // GPU allocations to hold various weights used by the attention net body.
  DataType *ip_emb_pre_w_, *ip_emb_pre_b_;  // input position preprocessing weights.
  DataType *ip_emb_w_, *ip_emb_b_;          // "embedding" layer in net body
  // Wave-3 P3c ip_emb W8A8 INT8 (kind 16, static, SQ109 plane 109).
  // Consumes calibrated w_i8/w_scales; input plane 109 is divided by 100
  // before quantize (see ScalePlane109). 100% GPU.
  bool use_ip_emb_int8_ = false;
  int8_t* ip_emb_s8_ = nullptr;
  float* ip_emb_w_scales_ = nullptr;
  float* ip_emb_comb_scales_ = nullptr;
  float ip_emb_inv_act_scale_ = 0.0f;
  uint8_t ip_emb_act_zp_ = 0;
  bool ip_emb_dynamic_act_ = false;
  bool ip_emb_sq109_ = false;
  int ip_emb_in_ch_ = 0;
  uint8_t* ip_emb_u8_ = nullptr;
  int32_t* ip_emb_s32_ = nullptr;
  int32_t* ip_emb_zero_ = nullptr;
  float* ip_emb_row_scales_ = nullptr;
  DataType *ip_emb_ln_g_, *ip_emb_ln_b_;  // input embedding layernorm gamma and beta
  DataType *ip_mult_gate_, *ip_add_gate_;   // input gating
  DataType *ip_emb_ffn_d1_w_, *ip_emb_ffn_d1_b_;  // input embedding FFN dense1 weights
  DataType *ip_emb_ffn_d2_w_, *ip_emb_ffn_d2_b_;  // input embedding FFN dense2 weights
  DataType *ip_emb_ffn_ln_g_, *ip_emb_ffn_ln_b_;  // input embedding FFN layernorm gamma and beta
  DataType *smolgen_global_;  // global smolgen weights for all encoder layers
  bool is_pe_dense_embedding_;  // flag for dense position encoding
  DataType *pos_encoding_;
  int embedding_dense_size_;
  int embedding_op_size_;
  int embedding_ffn_size_;
  int embedding_ffn_dff_;
  int encoder_head_count_;
  std::vector<EncoderBlock<DataType>*> encoder_weights_;
  Activations activations_;
  int num_resi_blocks_;
  int input_c_;
  int smolgen_global_size_;
  const bool has_gating_;
  const bool has_smolgen_;

  // Shared Smolgen INT8 allocations hoisted from all encoder blocks.
  SmolgenSharedInt8 shared_smolgen_int8_;
  int8_t* smol_global_s8_ = nullptr;
  float* smol_global_w_scales_ = nullptr;
  float* smol_global_comb_scales_ = nullptr;
  float* smol_row_scales_ = nullptr;
  uint8_t* smol_int8_buf_ = nullptr;

  // Dedicated W8A8 INT8 staging buffers (allocated only when INT8 encoders are
  // active).
  void ensureInt8Scratch(int N, sycl::queue& sycl_queue);
  bool has_int8_encoders_ = false;
  const bool use_int8_ln_fusion_ = true;
  const bool use_int8_flash_attn_ = false;
  int int8_scratch_cap_batch_ = 0;
  size_t int8_act_per_pos_ = 0;
  size_t int32_gemm_per_pos_ = 0;
  uint8_t* int8_act_buf_ = nullptr;
  int32_t* int32_gemm_buf_ = nullptr;
  int32_t* int32_zero_co_ = nullptr;
};

// The value head implementation
// Responsible for loading weights into GPU memory, and evaluating the value
// head and value error head
template <typename DataType>
class ValueHead : public BaseLayer<DataType> {
  using BaseLayer<DataType>::C;
  using BaseLayer<DataType>::H;
  using BaseLayer<DataType>::W;
  using BaseLayer<DataType>::GetC;
  using BaseLayer<DataType>::GetH;
  using BaseLayer<DataType>::GetW;
  using BaseLayer<DataType>::sycl_queue_;

 public:
  ValueHead(BaseLayer<DataType>* ip, const MultiHeadWeights::ValueHead& weights,
            void* scratch, bool attention_body, bool wdl, ActivationFunction act,
            int max_batch_size, sycl::queue &sycl_queue);
  ~ValueHead();
  void Eval(int N, DataType* output, const DataType* input,
            const DataType* input2, void* scratch, size_t scratch_size,
            sycl::queue &sycl_queue, DataType*** = nullptr) override;

 private:
  // "convolution" in value head (legacy)
  std::unique_ptr<Conv1Layer<DataType>> conv_;

  // GPU allocations to hold various weights used by the attention policy head
  DataType *ip_val_w_, *ip_val_b_;          // "embedding" in value head
  DataType *ip1_val_w_, *ip1_val_b_;        // "FC1" in value head
  DataType *ip2_val_w_, *ip2_val_b_;        // "FC2" in value head
  DataType *ip_val_err_w_, *ip_val_err_b_;  // value error "FC" weights
  // Wave-3 P3a (ip_val, ip1_val static) + P3d (ip2_val dynamic-row) W8A8 INT8
  // (kind 19, subs 0/1/2 per-layer). Consume calibrated w_i8/w_scales;
  // 100% GPU, no per-Eval malloc.
  int max_batch_size_ = 0;
  bool use_ip_val_int8_ = false;
  int8_t* ip_val_s8_ = nullptr;
  float* ip_val_w_scales_ = nullptr;
  float* ip_val_comb_scales_ = nullptr;
  float ip_val_inv_act_scale_ = 0.0f;
  uint8_t ip_val_act_zp_ = 0;
  bool ip_val_dynamic_ = false;
  uint8_t* ip_val_u8_ = nullptr;
  int32_t* ip_val_s32_ = nullptr;
  int32_t* ip_val_zero_ = nullptr;
  float* ip_val_row_scales_ = nullptr;
  bool use_ip1_val_int8_ = false;
  int8_t* ip1_val_s8_ = nullptr;
  float* ip1_val_w_scales_ = nullptr;
  float* ip1_val_comb_scales_ = nullptr;
  float ip1_val_inv_act_scale_ = 0.0f;
  uint8_t ip1_val_act_zp_ = 0;
  bool ip1_val_dynamic_ = false;
  uint8_t* ip1_val_u8_ = nullptr;
  int32_t* ip1_val_s32_ = nullptr;
  int32_t* ip1_val_zero_ = nullptr;
  float* ip1_val_row_scales_ = nullptr;
  bool use_ip2_val_int8_ = false;
  int8_t* ip2_val_s8_ = nullptr;
  float* ip2_val_w_scales_ = nullptr;
  float* ip2_val_comb_scales_ = nullptr;
  float ip2_val_inv_act_scale_ = 0.0f;
  uint8_t ip2_val_act_zp_ = 0;
  bool ip2_val_dynamic_ = false;
  uint8_t* ip2_val_u8_ = nullptr;
  int32_t* ip2_val_s32_ = nullptr;
  int32_t* ip2_val_zero_ = nullptr;
  float* ip2_val_row_scales_ = nullptr;

  int embedding_size_;
  int value_hidden_size_;
  bool wdl_;
  bool attention_body_;
  ActivationFunction act_;
};

#ifdef USE_SYCL_DNNL
// T74 policy-head W8A8 INT8 3x3 conv (policy1/policy, QCALv2 kinds 12/13).
// im2col (per-position symmetric int8 quantize) + oneMKL INT8 GEMM
// (s8*s8->s32) + row-scaled dequant epilogue. 100% GPU, no CPU offload.
// Consumes QCALv2-calibrated w_i8/w_scales/FBC biases directly.
template <typename DataType>
class Int8ConvPolicy : public BaseLayer<DataType> {
  using BaseLayer<DataType>::C;
  using BaseLayer<DataType>::H;
  using BaseLayer<DataType>::W;
  using BaseLayer<DataType>::GetC;
  using BaseLayer<DataType>::GetH;
  using BaseLayer<DataType>::GetW;
  using BaseLayer<DataType>::sycl_queue_;

 public:
  Int8ConvPolicy(BaseLayer<DataType>* ip, const BaseWeights::ConvBlock& block,
                 ActivationFunction act, int max_batch_size,
                 sycl::queue& sycl_queue, void* scratch);
  ~Int8ConvPolicy();

  void Eval(int N, DataType* output, const DataType* input,
            const DataType* input2, void* scratch, size_t scratch_size,
            sycl::queue& sycl_queue, DataType*** = nullptr) override;

 private:
  int8_t* w_s8_ = nullptr;
  float* w_scales_ = nullptr;
  float* comb_scales_ = nullptr;
  float inv_act_scale_ = 0.0f;
  uint8_t act_zp_ = 0;
  bool dynamic_act_ = false;
  DataType* bias_ = nullptr;
  ActivationFunction act_ = ACTIVATION_NONE;
  uint8_t* col_buf_ = nullptr;
  int32_t* s32_buf_ = nullptr;
  int32_t* zero_ = nullptr;
  float* row_scales_ = nullptr;
  // Asymmetric dynamic path: per-row float zp (-min/scale, unclamped) and
  // per-output w_scale*w_sum for the zp correction term.
  float* row_zps_ = nullptr;
  float* wsum_scaled_ = nullptr;
  int max_batch_ = 0;
};

// W8A8 static INT8 residual tower backed by oneDNN SYCL direct INT8
// convolutions (Variant C: fused NHWC f16->blocked u8 reorder, conv1+act,
// conv2->NHWC f16) bridged directly into FP32-accumulated NHWC SE + skip +
// activation.
template <typename DataType>
class Int8ResidualTower : public BaseLayer<DataType> {
  using BaseLayer<DataType>::C;
  using BaseLayer<DataType>::H;
  using BaseLayer<DataType>::W;
  using BaseLayer<DataType>::GetC;
  using BaseLayer<DataType>::GetH;
  using BaseLayer<DataType>::GetW;
  using BaseLayer<DataType>::sycl_queue_;

 public:
  Int8ResidualTower(BaseLayer<DataType>* ip,
                    const std::vector<MultiHeadWeights::Residual>& residuals,
                    int num_filters, ActivationFunction act,
                    sycl::queue& sycl_queue,
                    const BaseWeights::ConvBlock* input_conv = nullptr,
                    float plane109_scale = 1.0f, bool use_esimd_dp4a = false);
  ~Int8ResidualTower();

  void Eval(int N, DataType* output, const DataType* input,
            const DataType* input2, void* scratch, size_t scratch_size,
            sycl::queue& sycl_queue, DataType*** = nullptr) override;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Stage 6B-2: F(2x2,3x3) dynamic INT8 Winograd residual tower (SYCL, oneMKL).
// Consumes QCALv2 winograd_f2 U_q [16,C,C] + w_scales [16*C] + FBC biases
// directly (no runtime weight re-quant). 3-pass per conv:
//   Pass 1 fused input-transform V=B^T d B + per-point-per-tile dynamic
//     quantize (ONE kernel, zero FP32 V write),
//   Pass 2 ONE strided batched oneMKL s8*s8->s32 gemm_batch (batch=16),
//   Pass 3 fused dequant + inverse Y=A^T M A + bias + activation
//     (+ skip/SE handoff via the existing FP32 tail).
template <typename DataType>
class Int8WinogradF2Tower : public BaseLayer<DataType> {
  using BaseLayer<DataType>::C;
  using BaseLayer<DataType>::H;
  using BaseLayer<DataType>::W;
  using BaseLayer<DataType>::GetC;
  using BaseLayer<DataType>::GetH;
  using BaseLayer<DataType>::GetW;
  using BaseLayer<DataType>::sycl_queue_;

 public:
  Int8WinogradF2Tower(BaseLayer<DataType>* ip,
                      const std::vector<MultiHeadWeights::Residual>& residuals,
                      int num_filters, ActivationFunction act,
                      sycl::queue& sycl_queue);
  ~Int8WinogradF2Tower();

  void Eval(int N, DataType* output, const DataType* input,
            const DataType* input2, void* scratch, size_t scratch_size,
            sycl::queue& sycl_queue, DataType*** = nullptr) override;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
#endif


}  // namespace sycldnn_backend
}  // namespace lczero
