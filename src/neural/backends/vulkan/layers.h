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

#pragma once

#include <cstdint>
#include <optional>

#include "kernels.h"
#include "neural/network_legacy.h"
#include "neural/tables/activation_function.h"
#include "vulkan_buffer.h"
#include "vulkan_commands.h"
#include "vulkan_weights.h"

namespace lczero {
namespace vulkan_backend {

struct LayerArenas {
  const Arena& weights;
  const Arena& activations;
  const Arena& io;
};

uint32_t ActivationId(ActivationFunction activation);

class ExpandPlanesLayer {
 public:
  static constexpr uint32_t kDispatchCount = 1;
  void Eval(CommandRecorder& recorder, const LayerArenas& arenas, int n,
            Tensor masks, Tensor values, Tensor output,
            uint32_t layout = 1) const;
};

template <typename DataType>
class Conv3x3Layer {
 public:
  Conv3x3Layer(Tensor weights, Tensor bias, int input_channels,
               int output_channels, ActivationFunction activation);
  static constexpr uint32_t kDispatchCount = 1;
  void Eval(CommandRecorder& recorder, const LayerArenas& arenas, int n,
            Tensor input, Tensor output, uint32_t subgroup_size) const;

 private:
  Tensor weights_;
  Tensor bias_;
  int input_channels_ = 0;
  int output_channels_ = 0;
  uint32_t activation_ = 0;
};

template <typename DataType>
class SeUnitLayer {
 public:
  SeUnitLayer(Tensor w1, Tensor b1, Tensor w2, Tensor b2, int channels,
              int se_hidden, ActivationFunction activation,
              bool transposed_weights = false);
  static constexpr uint32_t kDispatchCount = 1;
  void Eval(CommandRecorder& recorder, const LayerArenas& arenas, int n,
            Tensor input, Tensor skip, Tensor output) const;

 private:
  Tensor w1_;
  Tensor b1_;
  Tensor w2_;
  Tensor b2_;
  int channels_ = 0;
  int se_hidden_ = 0;
  uint32_t activation_ = 0;
  bool transposed_weights_ = false;
};

template <typename DataType>
class GemmLayer {
 public:
  GemmLayer(Tensor weights, Tensor bias, int k_dim, int n_dim,
            ActivationFunction activation, int output_pitch = 0,
            int dst_col_offset = 0, bool has_bias = true, bool use_slm = false,
            bool output_f32 = false);
  static constexpr uint32_t kDispatchCount = 1;
  void Eval(CommandRecorder& recorder, const LayerArenas& arenas, int m,
            Tensor input, Tensor output, uint32_t subgroup_size,
            bool emit_barrier = true) const;

 private:
  Tensor weights_;
  Tensor bias_;
  int k_dim_ = 0;
  int n_dim_ = 0;
  int output_pitch_ = 0;
  int dst_col_offset_ = 0;
  uint32_t activation_ = 0;
  bool has_bias_ = true;
  bool use_slm_ = false;
  bool output_f32_ = false;
};

template <typename DataType>
class InputPreprocessAttnLayer {
 public:
  explicit InputPreprocessAttnLayer(int channels = 176, uint32_t mode = 0);
  static constexpr uint32_t kDispatchCount = 1;
  void Eval(CommandRecorder& recorder, const LayerArenas& arenas, int n,
            Tensor planes, Tensor pos_encoding, Tensor output) const;

 private:
  int channels_ = 0;
  uint32_t mode_ = 0;
};

template <typename DataType>
class InputGatingLayer {
 public:
  explicit InputGatingLayer(int channels);
  static constexpr uint32_t kDispatchCount = 1;
  void Eval(CommandRecorder& recorder, const LayerArenas& arenas, int n,
            Tensor input, Tensor mult, Tensor add, Tensor output) const;

 private:
  int channels_ = 0;
};

template <typename DataType>
class LayernormLayer {
 public:
  LayernormLayer(Tensor bias, Tensor gamma, Tensor beta, int channels,
                 ActivationFunction activation, bool has_skip, bool has_bias,
                 float eps, float alpha, bool use_fast = false);
  static constexpr uint32_t kDispatchCount = 1;
  void Eval(CommandRecorder& recorder, const LayerArenas& arenas, int rows,
            Tensor input, Tensor skip, Tensor output,
            uint32_t subgroup_size) const;

 private:
  Tensor bias_;
  Tensor gamma_;
  Tensor beta_;
  int channels_ = 0;
  uint32_t activation_ = 0;
  bool has_skip_ = false;
  bool has_bias_ = true;
  float eps_ = 0.0f;
  float alpha_ = 1.0f;
  bool use_fast_ = false;
};

template <typename DataType>
class AttnQkSoftmaxLayer {
 public:
  AttnQkSoftmaxLayer(int heads, int depth, int channels, bool has_bias = true);
  static constexpr uint32_t kDispatchCount = 1;
  void Eval(CommandRecorder& recorder, const LayerArenas& arenas, int n,
            Tensor qkv, Tensor bias, Tensor output,
            uint32_t subgroup_size) const;

 private:
  int heads_ = 0;
  int depth_ = 0;
  int channels_ = 0;
  bool has_bias_ = true;
};

template <typename DataType>
class AttnAvLayer {
 public:
  AttnAvLayer(int heads, int depth, int channels);
  static constexpr uint32_t kDispatchCount = 1;
  void Eval(CommandRecorder& recorder, const LayerArenas& arenas, int n,
            Tensor prob, Tensor qkv, Tensor output) const;

 private:
  int heads_ = 0;
  int depth_ = 0;
  int channels_ = 0;
};

class Softmax64Layer {
 public:
  static constexpr uint32_t kDispatchCount = 1;
  void Eval(CommandRecorder& recorder, const LayerArenas& arenas, int rows,
            Tensor input, Tensor output, uint32_t subgroup_size) const;
};

template <typename DataType>
class EncoderBlockLayer {
 public:
  EncoderBlockLayer(const EncoderWeightTensors& weights,
                    Tensor smolgen_global_w, int channels, int heads, int depth,
                    int d_model, int dff, int smolgen_compress,
                    int smolgen_hidden, int smolgen_outputs,
                    ActivationFunction smolgen_activation,
                    ActivationFunction ffn_activation, float ln_eps,
                    float alpha, bool use_slm = false,
                    bool use_fused_attn = false);
  static constexpr uint32_t kDispatchCount = 14;
  void Eval(CommandRecorder& recorder, const LayerArenas& arenas, int n,
            Tensor state, Tensor residual, Tensor scratch, Tensor scratch2,
            Tensor qkv, Tensor probs, Tensor smolgen_bias, Tensor smolgen_a,
            Tensor smolgen_b, uint32_t subgroup_size) const;

 private:
  GemmLayer<DataType> smol_compress_;
  GemmLayer<DataType> smol_dense1_;
  LayernormLayer<DataType> smol_ln1_;
  GemmLayer<DataType> smol_dense2_;
  LayernormLayer<DataType> smol_ln2_;
  GemmLayer<DataType> smol_global_;
  GemmLayer<DataType> qkv_;
  AttnQkSoftmaxLayer<DataType> attn_qk_;
  AttnAvLayer<DataType> attn_av_;
  GemmLayer<DataType> dense_;
  LayernormLayer<DataType> ln1_;
  GemmLayer<DataType> ffn1_;
  GemmLayer<DataType> ffn2_;
  LayernormLayer<DataType> ln2_;
  int channels_ = 0;
  int heads_ = 0;
  int depth_ = 0;
  int d_model_ = 0;
  int dff_ = 0;
  int smolgen_compress_ = 0;
  int smolgen_hidden_ = 0;
  int smolgen_outputs_ = 0;
  bool use_fused_attn_ = false;
};

class PolicyMapLayer {
 public:
  PolicyMapLayer(Tensor index, int used_size, bool input_f32 = false);
  static constexpr uint32_t kDispatchCount = 1;
  void Eval(CommandRecorder& recorder, const LayerArenas& arenas, int n,
            Tensor input, Tensor output, bool emit_barrier = true) const;

 private:
  Tensor index_;
  int used_size_ = 0;
  bool input_f32_ = false;
};

template <typename DataType>
class PolicyAttnQkLayer {
 public:
  explicit PolicyAttnQkLayer(int d_model, bool use_fast = false);
  static constexpr uint32_t kDispatchCount = 1;
  void Eval(CommandRecorder& recorder, const LayerArenas& arenas, int n,
            Tensor qk, Tensor logits, float scale) const;

 private:
  int d_model_ = 0;
  bool use_fast_ = false;
};

template <typename DataType>
class PromotionLogitsLayer {
 public:
  explicit PromotionLogitsLayer(int d_model);
  static constexpr uint32_t kDispatchCount = 1;
  void Eval(CommandRecorder& recorder, const LayerArenas& arenas, int n,
            Tensor qk, Tensor promo_w, Tensor logits) const;

 private:
  int d_model_ = 0;
};

template <typename DataType>
class PolicyEncoderBlockLayer {
 public:
  PolicyEncoderBlockLayer(const PolicyEncoderWeightTensors& weights,
                          int embedding, int heads, int depth, int d_model,
                          int dff, ActivationFunction ffn_activation,
                          float ln_eps, float alpha, bool use_slm = false);
  static constexpr uint32_t kDispatchCount = 8;
  void Eval(CommandRecorder& recorder, const LayerArenas& arenas, int n,
            Tensor state, Tensor residual, Tensor scratch, Tensor scratch2,
            Tensor qkv, Tensor probs, uint32_t subgroup_size) const;

 private:
  GemmLayer<DataType> qkv_;
  AttnQkSoftmaxLayer<DataType> attn_qk_;
  AttnAvLayer<DataType> attn_av_;
  GemmLayer<DataType> dense_;
  LayernormLayer<DataType> ln1_;
  GemmLayer<DataType> ffn1_;
  GemmLayer<DataType> ffn2_;
  LayernormLayer<DataType> ln2_;
  int embedding_ = 0;
  int heads_ = 0;
  int depth_ = 0;
  int d_model_ = 0;
  int dff_ = 0;
};

template <typename DataType>
class PolicyAttentionHeadLayer {
 public:
  PolicyAttentionHeadLayer(GemmLayer<DataType> embed, GemmLayer<DataType> q,
                           GemmLayer<DataType> k, Tensor promo_w,
                           PolicyMapLayer map, int d_model,
                           bool use_fast_qk = false, bool fused_qk = false);
  static constexpr uint32_t kDispatchCount = 6;
  void Eval(CommandRecorder& recorder, const LayerArenas& arenas, int n,
            Tensor input, Tensor embed, Tensor qk, Tensor logits, Tensor output,
            uint32_t subgroup_size, bool emit_barrier = true) const;
  void EvalEmbed(CommandRecorder& recorder, const LayerArenas& arenas, int n,
                 Tensor input, Tensor embed, uint32_t subgroup_size) const;
  void EvalAttention(CommandRecorder& recorder, const LayerArenas& arenas,
                     int n, Tensor embed, Tensor qk, Tensor logits,
                     Tensor output, uint32_t subgroup_size,
                     bool emit_barrier = true) const;

 private:
  GemmLayer<DataType> embed_;
  GemmLayer<DataType> q_;
  GemmLayer<DataType> k_;
  Tensor promo_w_;
  PolicyMapLayer map_;
  PolicyAttnQkLayer<DataType> qk_layer_;
  PromotionLogitsLayer<DataType> promo_layer_;
  int d_model_ = 0;
  bool fused_qk_ = false;
};

template <typename DataType>
class HeadsLayer {
 public:
  HeadsLayer(Tensor value_w, Tensor value_b, Tensor moves_w, Tensor moves_b,
             int hidden_value, int hidden_moves, bool wdl = true);
  static constexpr uint32_t kDispatchCount = 1;
  void Eval(CommandRecorder& recorder, const LayerArenas& arenas, int n,
            Tensor value_hidden, Tensor moves_hidden, Tensor wdl, Tensor mlh,
            uint32_t subgroup_size, bool emit_barrier = true) const;

 private:
  Tensor value_w_;
  Tensor value_b_;
  Tensor moves_w_;
  Tensor moves_b_;
  int hidden_value_ = 0;
  int hidden_moves_ = 0;
  bool wdl_ = true;
};

template <typename DataType>
class ResidualBlockLayer {
 public:
  ResidualBlockLayer(Conv3x3Layer<DataType> conv1, Conv3x3Layer<DataType> conv2,
                     SeUnitLayer<DataType> se);
  ResidualBlockLayer(Conv3x3Layer<DataType> conv1, Conv3x3Layer<DataType> conv2,
                     int channels, ActivationFunction activation);
  static constexpr uint32_t kDispatchCount = 3;
  // conv1(residual) -> conv_hidden, conv2(conv_hidden) -> conv_out,
  // se(conv_out, skip=residual) or residual_act(conv_out + residual)
  // -> conv_hidden. Output ends up in conv_hidden.
  void Eval(CommandRecorder& recorder, const LayerArenas& arenas, int n,
            Tensor residual, Tensor conv_hidden, Tensor conv_out,
            uint32_t subgroup_size) const;

 private:
  Conv3x3Layer<DataType> conv1_;
  Conv3x3Layer<DataType> conv2_;
  std::optional<SeUnitLayer<DataType>> se_;
  int channels_ = 0;
  uint32_t activation_ = 0;
};

template <typename DataType>
class PolicyHeadLayer {
 public:
  PolicyHeadLayer(Conv3x3Layer<DataType> conv1, Conv3x3Layer<DataType> conv2,
                  PolicyMapLayer map);
  static constexpr uint32_t kDispatchCount = 3;
  void Eval(CommandRecorder& recorder, const LayerArenas& arenas, int n,
            Tensor input, Tensor scratch1, Tensor scratch2, Tensor output,
            uint32_t subgroup_size) const;

 private:
  Conv3x3Layer<DataType> conv1_;
  Conv3x3Layer<DataType> conv2_;
  PolicyMapLayer map_;
};

// Classical dense FC policy head: 1x1 conv (C -> P, act) -> FC (P*64 -> 1864
// fp32) -> policy_map (1864 -> 1858).
template <typename DataType>
class DensePolicyHeadLayer {
 public:
  DensePolicyHeadLayer(GemmLayer<DataType> conv, GemmLayer<DataType> fc,
                       PolicyMapLayer map);
  static constexpr uint32_t kDispatchCount = 3;
  void Eval(CommandRecorder& recorder, const LayerArenas& arenas, int n,
            Tensor input, Tensor scratch, Tensor logits_f32, Tensor output,
            uint32_t subgroup_size, bool emit_barrier = true) const;

 private:
  GemmLayer<DataType> conv_;
  GemmLayer<DataType> fc_;
  PolicyMapLayer map_;
};

// Winograd F(4x4, 3x3) input convolution:
//   wino_in(x -> v) -> batched_gemm36(v -> m) -> wino_out_in(m -> y & v_next)
template <typename DataType>
class WinogradInputConvLayer {
 public:
  WinogradInputConvLayer(Tensor weights, Tensor bias, int input_channels,
                         int output_channels, ActivationFunction activation);
  static constexpr uint32_t kDispatchCount = 3;
  void Eval(CommandRecorder& recorder, const LayerArenas& arenas, int n,
            Tensor x_nhwc, Tensor v_buf, Tensor m_buf, Tensor y_out) const;

 private:
  Tensor weights_;
  Tensor bias_;
  int input_channels_ = 0;
  int output_channels_ = 0;
  uint32_t activation_ = 0;
};

// Fused Winograd F(4x4, 3x3) residual + SE block (4-6 dispatches total):
//   1) batched_gemm36(conv1_w, v_buf -> m_buf)
//   2) winograd_out_in(conv1_b, act, m_buf -> v_buf)
//   3) batched_gemm36(conv2_w, v_buf -> m_buf)
//   4) fused SE (FP16 C<=192, SE K<=64) or pipelined out_gap + se_fc +
//      apply_wino_in
template <typename DataType>
class WinogradResidualBlockLayer {
 public:
  WinogradResidualBlockLayer(const ResidualWeightTensors& weights, int channels,
                             int se_hidden, ActivationFunction activation,
                             bool write_v_next);
  static constexpr uint32_t kDispatchCount = 6;
  void Eval(CommandRecorder& recorder, const LayerArenas& arenas, int n,
            Tensor skip, Tensor y_out, Tensor v_buf, Tensor m_buf,
            Tensor se_gap = {}, Tensor se_sb = {}, Tensor y_tmp = {}) const;

 private:
  Tensor conv1_w_;
  Tensor conv1_b_;
  Tensor conv2_w_;
  Tensor conv2_b_;
  Tensor se_w1_;
  Tensor se_b1_;
  Tensor se_b1b2_;
  Tensor se_w2_;
  Tensor se_b2_;
  int channels_ = 0;
  int se_hidden_ = 0;
  uint32_t activation_ = 0;
  bool has_se_ = true;
  bool write_v_next_ = false;
  bool fused_se_ = false;
  std::optional<SeUnitLayer<DataType>> se_unit_;
};

// Winograd F(4x4, 3x3) convolution policy head (5 dispatches total;
// expects v_buf already filled by the final residual block):
//   1) batched_gemm36(policy1_w, v_buf -> m_buf)
//   2) winograd_out_in(policy1_b, act, m_buf -> v_buf)
//   3) batched_gemm36(policy2_w, v_buf -> m_buf)
//   4) winograd_out_in(policy2_b, NONE, flags=1 [NHWC only], m_buf -> scratch)
//   5) policy_map(scratch -> output)
template <typename DataType>
class WinogradPolicyHeadLayer {
 public:
  WinogradPolicyHeadLayer(Tensor policy1_w, Tensor policy1_b, Tensor policy2_w,
                          Tensor policy2_b, int channels, int policy_channels,
                          ActivationFunction activation, PolicyMapLayer map);
  static constexpr uint32_t kDispatchCount = 5;
  void Eval(CommandRecorder& recorder, const LayerArenas& arenas, int n,
            Tensor v_buf, Tensor m_buf, Tensor nhwc_scratch,
            Tensor output) const;

 private:
  Tensor policy1_w_;
  Tensor policy1_b_;
  Tensor policy2_w_;
  Tensor policy2_b_;
  int channels_ = 0;
  int policy_channels_ = 0;
  uint32_t activation_ = 0;
  PolicyMapLayer map_;
};

// Value/moves-left hidden heads: 1x1 conv (m=n*64, K=C, n=channels) with
// bias+activation, then FC (m=n, K=channels*64, n=hidden) with bias+activation.
template <typename DataType>
class FcHeadLayer {
 public:
  FcHeadLayer(GemmLayer<DataType> conv, GemmLayer<DataType> fc);
  static constexpr uint32_t kDispatchCount = 2;
  void Eval(CommandRecorder& recorder, const LayerArenas& arenas, int n,
            Tensor input, Tensor scratch, Tensor output,
            uint32_t subgroup_size) const;

 private:
  GemmLayer<DataType> conv_;
  GemmLayer<DataType> fc_;
};

}  // namespace vulkan_backend
}  // namespace lczero
