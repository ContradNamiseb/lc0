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

class SeUnitLayer {
 public:
  SeUnitLayer(Tensor w1, Tensor b1, Tensor w2, Tensor b2, int channels,
              int se_hidden, ActivationFunction activation);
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
};

class GemmLayer {
 public:
  GemmLayer(Tensor weights, Tensor bias, int k_dim, int n_dim,
            ActivationFunction activation, int output_pitch = 0,
            int dst_col_offset = 0, bool has_bias = true);
  static constexpr uint32_t kDispatchCount = 1;
  void Eval(CommandRecorder& recorder, const LayerArenas& arenas, int m,
            Tensor input, Tensor output, uint32_t subgroup_size) const;

 private:
  Tensor weights_;
  Tensor bias_;
  int k_dim_ = 0;
  int n_dim_ = 0;
  int output_pitch_ = 0;
  int dst_col_offset_ = 0;
  uint32_t activation_ = 0;
  bool has_bias_ = true;
};

class InputPreprocessAttnLayer {
 public:
  explicit InputPreprocessAttnLayer(int channels = 176);
  static constexpr uint32_t kDispatchCount = 1;
  void Eval(CommandRecorder& recorder, const LayerArenas& arenas, int n,
            Tensor planes, Tensor pos_encoding, Tensor output) const;

 private:
  int channels_ = 0;
};

class InputGatingLayer {
 public:
  explicit InputGatingLayer(int channels);
  static constexpr uint32_t kDispatchCount = 1;
  void Eval(CommandRecorder& recorder, const LayerArenas& arenas, int n,
            Tensor input, Tensor mult, Tensor add, Tensor output) const;

 private:
  int channels_ = 0;
};

class LayernormLayer {
 public:
  LayernormLayer(Tensor bias, Tensor gamma, Tensor beta, int channels,
                 ActivationFunction activation, bool has_skip, bool has_bias,
                 float eps, float alpha);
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
};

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

class EncoderBlockLayer {
 public:
  EncoderBlockLayer(const EncoderWeightTensors& weights,
                    Tensor smolgen_global_w, int channels, int heads, int depth,
                    int dff, int smolgen_compress, int smolgen_hidden,
                    int smolgen_outputs, ActivationFunction smolgen_activation,
                    ActivationFunction ffn_activation, float ln_eps,
                    float alpha);
  static constexpr uint32_t kDispatchCount = 14;
  void Eval(CommandRecorder& recorder, const LayerArenas& arenas, int n,
            Tensor x, Tensor x1, Tensor work, Tensor work2, Tensor qkv,
            Tensor prob, Tensor smolgen_bias, Tensor smolgen_a,
            Tensor smolgen_b, uint32_t subgroup_size) const;

 private:
  GemmLayer smol_compress_;
  GemmLayer smol_dense1_;
  LayernormLayer smol_ln1_;
  GemmLayer smol_dense2_;
  LayernormLayer smol_ln2_;
  GemmLayer smol_global_;
  GemmLayer qkv_;
  AttnQkSoftmaxLayer attn_qk_;
  AttnAvLayer attn_av_;
  GemmLayer dense_;
  LayernormLayer ln1_;
  GemmLayer ffn1_;
  GemmLayer ffn2_;
  LayernormLayer ln2_;
  int channels_ = 0;
  int heads_ = 0;
  int depth_ = 0;
  int dff_ = 0;
  int smolgen_compress_ = 0;
  int smolgen_hidden_ = 0;
  int smolgen_outputs_ = 0;
};

class PolicyMapLayer {
 public:
  PolicyMapLayer(Tensor index, int used_size, bool input_f32 = false);
  static constexpr uint32_t kDispatchCount = 1;
  void Eval(CommandRecorder& recorder, const LayerArenas& arenas, int n,
            Tensor input, Tensor output) const;

 private:
  Tensor index_;
  int used_size_ = 0;
  bool input_f32_ = false;
};

class PolicyAttnQkLayer {
 public:
  explicit PolicyAttnQkLayer(int dm);
  static constexpr uint32_t kDispatchCount = 1;
  void Eval(CommandRecorder& recorder, const LayerArenas& arenas, int n,
            Tensor qk, Tensor logits, float scale) const;

 private:
  int dm_ = 0;
};

class PromotionLogitsLayer {
 public:
  explicit PromotionLogitsLayer(int dm);
  static constexpr uint32_t kDispatchCount = 1;
  void Eval(CommandRecorder& recorder, const LayerArenas& arenas, int n,
            Tensor qk, Tensor ppo, Tensor logits) const;

 private:
  int dm_ = 0;
};

class PolicyAttentionHeadLayer {
 public:
  PolicyAttentionHeadLayer(GemmLayer embed, GemmLayer q, GemmLayer k,
                           Tensor ppo, PolicyMapLayer map, int dm);
  static constexpr uint32_t kDispatchCount = 6;
  void Eval(CommandRecorder& recorder, const LayerArenas& arenas, int n,
            Tensor input, Tensor embed, Tensor qk, Tensor logits, Tensor output,
            uint32_t subgroup_size) const;

 private:
  GemmLayer embed_;
  GemmLayer q_;
  GemmLayer k_;
  Tensor ppo_;
  PolicyMapLayer map_;
  PolicyAttnQkLayer qk_layer_;
  PromotionLogitsLayer promo_layer_;
  int dm_ = 0;
};

class HeadsLayer {
 public:
  HeadsLayer(Tensor wv, Tensor bv, Tensor wm, Tensor bm, int hidden_size);
  static constexpr uint32_t kDispatchCount = 1;
  void Eval(CommandRecorder& recorder, const LayerArenas& arenas, int n,
            Tensor hv, Tensor hm, Tensor wdl, Tensor mlh,
            uint32_t subgroup_size) const;

 private:
  Tensor wv_;
  Tensor bv_;
  Tensor wm_;
  Tensor bm_;
  int hidden_size_ = 0;
};

class ResidualBlockLayer {
 public:
  ResidualBlockLayer(Conv3x3Layer conv1, Conv3x3Layer conv2, SeUnitLayer se);
  static constexpr uint32_t kDispatchCount = 3;
  // conv1(input) -> scratch, conv2(scratch) -> scratch2, se(scratch2, skip
  // input) -> scratch. Output ends up in `scratch`.
  void Eval(CommandRecorder& recorder, const LayerArenas& arenas, int n,
            Tensor input, Tensor scratch, Tensor scratch2,
            uint32_t subgroup_size) const;

 private:
  Conv3x3Layer conv1_;
  Conv3x3Layer conv2_;
  SeUnitLayer se_;
};

class PolicyHeadLayer {
 public:
  PolicyHeadLayer(Conv3x3Layer conv1, Conv3x3Layer conv2, PolicyMapLayer map);
  static constexpr uint32_t kDispatchCount = 3;
  void Eval(CommandRecorder& recorder, const LayerArenas& arenas, int n,
            Tensor input, Tensor scratch1, Tensor scratch2, Tensor output,
            uint32_t subgroup_size) const;

 private:
  Conv3x3Layer conv1_;
  Conv3x3Layer conv2_;
  PolicyMapLayer map_;
};

// Value/moves-left hidden heads: 1x1 conv (m=n*64, K=128, n=channels) with
// bias+activation, then FC (m=n, K=channels*64, n=hidden) with bias+activation.
class FcHeadLayer {
 public:
  FcHeadLayer(GemmLayer conv, GemmLayer fc);
  static constexpr uint32_t kDispatchCount = 2;
  void Eval(CommandRecorder& recorder, const LayerArenas& arenas, int n,
            Tensor input, Tensor scratch, Tensor output,
            uint32_t subgroup_size) const;

 private:
  GemmLayer conv_;
  GemmLayer fc_;
};

}  // namespace vulkan_backend
}  // namespace lczero
