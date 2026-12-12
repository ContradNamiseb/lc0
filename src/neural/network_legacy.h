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

#include <unordered_map>
#include <vector>

#include "proto/net.pb.h"

namespace lczero {

struct BaseWeights {
  explicit BaseWeights(const pblczero::Weights& weights);

  using Vec = std::vector<float>;
  struct ConvBlock {
    explicit ConvBlock(const pblczero::Weights::ConvBlock& block,
                       const pblczero::Weights::Int8Site* site = nullptr,
                       const char* name = "conv");

    Vec weights;
    Vec biases;
    Vec bn_gammas;
    Vec bn_betas;
    Vec bn_means;
    Vec bn_stddivs;

    // Optional W8A8 static INT8 payloads, populated when the weight scales
    // and the activation calibration site are present and valid.
    bool has_int8 = false;
    std::vector<int8_t> weights_i8;
    Vec w_scales;
    float act_scale = 0.0f;
    uint8_t act_zp = 0;
    bool dynamic_act = false;
    // Stage 6B: per-point Winograd F(2x2,3x3) dynamic INT8. weights_i8 holds
    // U_q row-major [16, C_out, C_in], w_scales holds 16*C_out scales, and
    // weights stays valid FP32 spatial for graceful fallback.
    bool winograd_f2 = false;
  };

  struct SEunit {
    explicit SEunit(const pblczero::Weights::SEunit& se);
    Vec w1;
    Vec b1;
    Vec w2;
    Vec b2;
  };

  struct Residual {
    explicit Residual(const pblczero::Weights::Residual& residual,
                      const pblczero::Weights::Int8Site* conv1_site = nullptr,
                      const pblczero::Weights::Int8Site* conv2_site = nullptr,
                      int block_idx = -1);
    ConvBlock conv1;
    ConvBlock conv2;
    SEunit se;
    bool has_se;
  };

  struct Smolgen {
    explicit Smolgen(const pblczero::Weights::Smolgen& smolgen,
                     const pblczero::Weights::Int8Site* compress_site = nullptr,
                     const pblczero::Weights::Int8Site* dense1_site = nullptr,
                     const pblczero::Weights::Int8Site* dense2_site = nullptr,
                     const char* name = "smolgen");
    Vec compress;
    Vec dense1_w;
    Vec dense1_b;
    Vec ln1_gammas;
    Vec ln1_betas;
    Vec dense2_w;
    Vec dense2_b;
    Vec ln2_gammas;
    Vec ln2_betas;
    bool has_compress_int8 = false;
    bool has_dense1_int8 = false;
    bool has_dense2_int8 = false;
    // All three projections carry INT8 (static or dynamic).
    bool has_int8 = false;
    std::vector<int8_t> compress_i8;
    std::vector<int8_t> dense1_w_i8;
    std::vector<int8_t> dense2_w_i8;
    Vec compress_scales;
    Vec dense1_w_scales;
    Vec dense2_w_scales;
    bool compress_dynamic_act = false;
    bool dense1_dynamic_act = false;
    bool dense2_dynamic_act = false;
    float compress_act_scale = 0.0f;
    uint8_t compress_act_zp = 0;
    float dense1_act_scale = 0.0f;
    uint8_t dense1_act_zp = 0;
    float dense2_act_scale = 0.0f;
    uint8_t dense2_act_zp = 0;
  };

  struct MHA {
    explicit MHA(const pblczero::Weights::MHA& mha,
                 const pblczero::Weights::Int8Site* attn_in_site = nullptr,
                 const pblczero::Weights::Int8Site* attn_out_site = nullptr,
                 const pblczero::Weights::Int8Site* smolgen_compress_site = nullptr,
                 const pblczero::Weights::Int8Site* smolgen_dense1_site = nullptr,
                 const pblczero::Weights::Int8Site* smolgen_dense2_site = nullptr,
                 const char* name = "mha");
    Vec q_w;
    Vec q_b;
    Vec k_w;
    Vec k_b;
    Vec v_w;
    Vec v_b;
    Vec dense_w;
    Vec dense_b;
    Smolgen smolgen;
    bool has_smolgen;

    // Optional W8A8 static INT8 payloads for Q/K/V and output dense projection.
    // has_int8 covers the static-quantized case (both projections); the
    // per-projection flags also cover dynamic-activation sites.
    bool has_int8 = false;
    bool has_qkv_int8 = false;
    bool has_dense_int8 = false;
    std::vector<int8_t> q_w_i8;
    std::vector<int8_t> k_w_i8;
    std::vector<int8_t> v_w_i8;
    std::vector<int8_t> dense_w_i8;
    Vec q_w_scales;
    Vec k_w_scales;
    Vec v_w_scales;
    Vec dense_w_scales;
    float qkv_act_scale = 0.0f;
    uint8_t qkv_act_zp = 0;
    float dense_act_scale = 0.0f;
    uint8_t dense_act_zp = 0;
    bool qkv_dynamic_act = false;
    bool dense_dynamic_act = false;
  };

  struct FFN {
    explicit FFN(const pblczero::Weights::FFN& ffn,
                 const pblczero::Weights::Int8Site* ffn_in_site = nullptr,
                 const pblczero::Weights::Int8Site* ffn_mid_site = nullptr,
                 const char* name = "ffn");
    Vec dense1_w;
    Vec dense1_b;
    Vec dense2_w;
    Vec dense2_b;

    // Optional W8A8 static INT8 payloads for FFN dense1 and dense2 projections.
    // has_int8 covers the static-quantized case (both projections); the
    // per-projection flags also cover dynamic-activation sites.
    bool has_int8 = false;
    bool has_dense1_int8 = false;
    bool has_dense2_int8 = false;
    std::vector<int8_t> dense1_w_i8;
    std::vector<int8_t> dense2_w_i8;
    Vec dense1_w_scales;
    Vec dense2_w_scales;
    float dense1_act_scale = 0.0f;
    uint8_t dense1_act_zp = 0;
    float dense2_act_scale = 0.0f;
    uint8_t dense2_act_zp = 0;
    bool dense1_dynamic_act = false;
    bool dense2_dynamic_act = false;
  };

  struct KDA {
    explicit KDA(const pblczero::Weights::KDA& kda);
    Vec q_w;
    Vec q_b;
    Vec k_w;
    Vec k_b;
    Vec v_w;
    Vec v_b;
    Vec decay_a_w;
    Vec decay_a_b;
    Vec decay_b_w;
    Vec decay_b_b;
    Vec beta_w;
    Vec beta_b;
    Vec a_log;
    Vec dt_bias;
    Vec gate_a_w;
    Vec gate_a_b;
    Vec gate_b_w;
    Vec gate_b_b;
    Vec out_norm_gammas;
    Vec dense_w;
    Vec dense_b;
    Vec local_conv_w;
    Vec local_conv_b;
    int key_dim;
    int value_dim;
    int gate_rank;
    float rms_norm_epsilon;
    bool output_gate;
    bool output_rms_norm;
    bool local_conv;
    bool qkv_silu;
  };

  struct EncoderLayer {
    explicit EncoderLayer(
        const pblczero::Weights::EncoderLayer& encoder,
        const pblczero::Weights::Int8Site* attn_in_site = nullptr,
        const pblczero::Weights::Int8Site* attn_out_site = nullptr,
        const pblczero::Weights::Int8Site* ffn_in_site = nullptr,
        const pblczero::Weights::Int8Site* ffn_mid_site = nullptr,
        const pblczero::Weights::Int8Site* smolgen_compress_site = nullptr,
        const pblczero::Weights::Int8Site* smolgen_dense1_site = nullptr,
        const pblczero::Weights::Int8Site* smolgen_dense2_site = nullptr,
        int block_idx = -1);
    MHA mha;
    KDA kda;
    bool is_kda;
    Vec ln1_gammas;
    Vec ln1_betas;
    FFN ffn;
    Vec ln2_gammas;
    Vec ln2_betas;
  };

  // Input convnet.
  ConvBlock input;

  // Embedding preprocess layer.
  Vec ip_emb_preproc_w;
  Vec ip_emb_preproc_b;

  // Embedding layer
  Vec ip_emb_w;
  Vec ip_emb_b;
  // Optional W8A8 INT8 for ip_emb (kind 16, SQ109 plane 109).
  // RUNTIME INVARIANT (Wave 3 Task 1): when ip_emb_sq109 is true, the stored
  // INT8 weights carry x100 in the plane-109 column. The FP32 fallback
  // ip_emb_w below is divided back by 100 (original scale) so rule50>=10
  // positions never see a 100x blowup; a future INT8 backend must divide
  // input plane 109 by 100.0f before static uint8 quantize.
  bool has_ip_emb_int8 = false;
  std::vector<int8_t> ip_emb_w_i8;
  Vec ip_emb_w_scales;
  float ip_emb_act_scale = 0.0f;
  uint8_t ip_emb_act_zp = 0;
  bool ip_emb_dynamic_act = false;
  bool ip_emb_sq109 = false;

  // Embedding layernorm
  // @todo can this be folded into weights?
  Vec ip_emb_ln_gammas;
  Vec ip_emb_ln_betas;

  // Input gating
  Vec ip_mult_gate;
  Vec ip_add_gate;

  // Embedding feedforward network
  FFN ip_emb_ffn;
  Vec ip_emb_ffn_ln_gammas;
  Vec ip_emb_ffn_ln_betas;

  // Encoder stack.
  std::vector<EncoderLayer> encoder;
  int encoder_head_count;

  // Residual tower.
  std::vector<Residual> residual;

  // Moves left head
  ConvBlock moves_left;
  Vec ip_mov_w;
  Vec ip_mov_b;
  Vec ip1_mov_w;
  Vec ip1_mov_b;
  Vec ip2_mov_w;
  Vec ip2_mov_b;
  // Optional W8A8 INT8 for MLH head (kind 20, subs 0/1/2 per-layer).
  bool has_ip_mov_int8 = false;
  bool has_ip1_mov_int8 = false;
  bool has_ip2_mov_int8 = false;
  std::vector<int8_t> ip_mov_w_i8;
  std::vector<int8_t> ip1_mov_w_i8;
  std::vector<int8_t> ip2_mov_w_i8;
  Vec ip_mov_w_scales;
  Vec ip1_mov_w_scales;
  Vec ip2_mov_w_scales;
  float ip_mov_act_scale = 0.0f;
  uint8_t ip_mov_act_zp = 0;
  float ip1_mov_act_scale = 0.0f;
  uint8_t ip1_mov_act_zp = 0;
  float ip2_mov_act_scale = 0.0f;
  uint8_t ip2_mov_act_zp = 0;
  bool ip_mov_dynamic_act = false;
  bool ip1_mov_dynamic_act = false;
  bool ip2_mov_dynamic_act = false;

  // Smolgen global weights
  Vec smolgen_w;
  bool has_smolgen;
  bool has_smolgen_w_int8 = false;
  std::vector<int8_t> smolgen_w_i8;
  Vec smolgen_w_scales;
  bool smolgen_w_dynamic_act = false;
  float smolgen_w_act_scale = 0.0f;
  uint8_t smolgen_w_act_zp = 0;
};

struct LegacyWeights : public BaseWeights {
  explicit LegacyWeights(const pblczero::Weights& weights);

  // Policy head
  // Extra convolution for AZ-style policy head
  ConvBlock policy1;
  ConvBlock policy;
  Vec ip_pol_w;
  Vec ip_pol_b;
  // Extra params for attention policy head
  Vec ip2_pol_w;
  Vec ip2_pol_b;
  Vec ip3_pol_w;
  Vec ip3_pol_b;
  Vec ip4_pol_w;
  bool has_attn_pol_int8 = false;
  std::vector<int8_t> ip_pol_w_i8;
  std::vector<int8_t> ip2_pol_w_i8;
  std::vector<int8_t> ip3_pol_w_i8;
  std::vector<int8_t> ip4_pol_w_i8;
  Vec ip_pol_w_scales;
  Vec ip2_pol_w_scales;
  Vec ip3_pol_w_scales;
  Vec ip4_pol_w_scales;
  bool attn_pol_dynamic_act = false;
  float attn_pol_act_scale = 0.0f;
  uint8_t attn_pol_act_zp = 0;
  // Dedicated per-layer flag for promotion (kind 15 sub 3, weight-only).
  // Shares the ATTN_POL_QK site/activation with Q/K when dynamic (as in the
  // Task-1 reference); static promo with a differing ACT is rejected in the
  // loader to avoid silent loss. Mirrors the shared dynamic/act when present.
  bool has_ip4_pol_int8 = false;
  bool ip4_pol_dynamic_act = false;
  float ip4_pol_act_scale = 0.0f;
  uint8_t ip4_pol_act_zp = 0;
  int pol_encoder_head_count;
  std::vector<EncoderLayer> pol_encoder;

  // Value head
  ConvBlock value;
  Vec ip_val_w;
  Vec ip_val_b;
  Vec ip1_val_w;
  Vec ip1_val_b;
  Vec ip2_val_w;
  Vec ip2_val_b;
  // Optional W8A8 INT8 for value head (kind 19, subs 0/1/2 per-layer).
  bool has_ip_val_int8 = false;
  bool has_ip1_val_int8 = false;
  bool has_ip2_val_int8 = false;
  std::vector<int8_t> ip_val_w_i8;
  std::vector<int8_t> ip1_val_w_i8;
  std::vector<int8_t> ip2_val_w_i8;
  Vec ip_val_w_scales;
  Vec ip1_val_w_scales;
  Vec ip2_val_w_scales;
  float ip_val_act_scale = 0.0f;
  uint8_t ip_val_act_zp = 0;
  float ip1_val_act_scale = 0.0f;
  uint8_t ip1_val_act_zp = 0;
  float ip2_val_act_scale = 0.0f;
  uint8_t ip2_val_act_zp = 0;
  bool ip_val_dynamic_act = false;
  bool ip1_val_dynamic_act = false;
  bool ip2_val_dynamic_act = false;
};

// Rejects a net whose attention-body embedding normalisation tensors are
// absent or mis-sized, when the network format says that path is used.
// Declared here so every consumer calls the same check; see the definition
// for why absence is rejected rather than defaulted.
void ValidateEmbeddingNormWeights(const BaseWeights& weights,
                                  bool consumes_pe_dense_embedding);

struct MultiHeadWeights : public BaseWeights {
  explicit MultiHeadWeights(const pblczero::Weights& weights);

  struct PolicyHead {
    explicit PolicyHead(const pblczero::Weights::PolicyHead& policyhead, Vec& w,
                        Vec& b);
    // Policy head
   private:
    // Storage in case _ip_pol_w/b are not shared among heads.
    Vec _ip_pol_w;
    Vec _ip_pol_b;

   public:
    // Reference to possibly shared value (to avoid unnecessary copies).
    Vec& ip_pol_w;
    Vec& ip_pol_b;
    // Extra convolution for AZ-style policy head
    ConvBlock policy1;
    ConvBlock policy;
    // Extra params for attention policy head
    Vec ip2_pol_w;
    Vec ip2_pol_b;
    Vec ip3_pol_w;
    Vec ip3_pol_b;
    Vec ip4_pol_w;
    bool has_attn_pol_int8 = false;
    std::vector<int8_t> ip_pol_w_i8;
    std::vector<int8_t> ip2_pol_w_i8;
    std::vector<int8_t> ip3_pol_w_i8;
    std::vector<int8_t> ip4_pol_w_i8;
    Vec ip_pol_w_scales;
    Vec ip2_pol_w_scales;
    Vec ip3_pol_w_scales;
    Vec ip4_pol_w_scales;
    bool attn_pol_dynamic_act = false;
    float attn_pol_act_scale = 0.0f;
    uint8_t attn_pol_act_zp = 0;
    bool has_ip4_pol_int8 = false;
    bool ip4_pol_dynamic_act = false;
    float ip4_pol_act_scale = 0.0f;
    uint8_t ip4_pol_act_zp = 0;
    int pol_encoder_head_count;
    std::vector<EncoderLayer> pol_encoder;
  };

  struct ValueHead {
    explicit ValueHead(const pblczero::Weights::ValueHead& valuehead);
    // Value head
    ConvBlock value;
    Vec ip_val_w;
    Vec ip_val_b;
    Vec ip1_val_w;
    Vec ip1_val_b;
    Vec ip2_val_w;
    Vec ip2_val_b;
    Vec ip_val_err_w;
    Vec ip_val_err_b;
    bool has_ip_val_int8 = false;
    bool has_ip1_val_int8 = false;
    bool has_ip2_val_int8 = false;
    std::vector<int8_t> ip_val_w_i8;
    std::vector<int8_t> ip1_val_w_i8;
    std::vector<int8_t> ip2_val_w_i8;
    Vec ip_val_w_scales;
    Vec ip1_val_w_scales;
    Vec ip2_val_w_scales;
    float ip_val_act_scale = 0.0f;
    uint8_t ip_val_act_zp = 0;
    float ip1_val_act_scale = 0.0f;
    uint8_t ip1_val_act_zp = 0;
    float ip2_val_act_scale = 0.0f;
    uint8_t ip2_val_act_zp = 0;
    bool ip_val_dynamic_act = false;
    bool ip1_val_dynamic_act = false;
    bool ip2_val_dynamic_act = false;
  };

 private:
  Vec ip_pol_w;
  Vec ip_pol_b;

 public:
  // Policy and value multiheads
  std::unordered_map<std::string, ValueHead> value_heads;
  std::unordered_map<std::string, PolicyHead> policy_heads;
};

enum InputEmbedding {
  INPUT_EMBEDDING_NONE = 0,
  INPUT_EMBEDDING_PE_MAP = 1,
  INPUT_EMBEDDING_PE_DENSE = 2,
};

// Fast protobuf-only checks (no weight decoding) for W8A8 INT8 layers.
bool WeightsHaveInt8Residual(const pblczero::Weights& weights);
bool WeightsHaveInt8Encoders(const pblczero::Weights& weights);
bool WeightsHaveInt8(const pblczero::Weights& weights);

}  // namespace lczero
