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
#include <vector>

#include "neural/network_legacy.h"
#include "vulkan_buffer.h"

namespace lczero {
namespace vulkan_backend {

// Shader/host shared limits for generalized network shapes.
inline constexpr uint32_t kMaxSeChannels = 1024;
inline constexpr uint32_t kMaxSeHidden = 128;
inline constexpr uint32_t kMaxWinogradFusedSeHidden = 64;
inline constexpr uint32_t kMaxAttentionDepth = 1024;

struct WeightFormatFlags {
  bool wdl = true;
  bool moves_left = true;
  bool conv_policy = true;  // false selects POLICY_CLASSICAL (dense FC)
  bool require_se = true;   // false permits residual blocks without SE units
};

struct AttentionBodyFormatFlags {
  bool pe_dense = false;
  bool multihead = false;
  bool wdl = true;
  bool moves_left = true;
  std::string policy_head = "vanilla";
  std::string value_head = "winner";
};

// Strict A3/A4 weight validation on the raw protobuf message, before any
// MultiHeadWeights folding or GPU allocation. Rejects INT8 (raw encoding 5),
// unknown encodings, malformed dims/sizes, NaN/Inf weights/biases/scales,
// zero/negative BN stddivs, and shapes incompatible with the requested network
// family. Throws lczero::Exception with a specific message.
void ValidateConvWeights(const pblczero::Weights& weights,
                         const WeightFormatFlags& flags = {});
template <typename DataType = fp16>
void ValidateFoldedConvWeights(const MultiHeadWeights& weights,
                               const WeightFormatFlags& flags = {});
void ValidateConvAttentionWeights(const pblczero::Weights& weights,
                                  const WeightFormatFlags& flags = {});
template <typename DataType = fp16>
void ValidateFoldedConvAttentionWeights(const MultiHeadWeights& weights,
                                        const WeightFormatFlags& flags = {});
void ValidateAttentionBodyWeights(const pblczero::Weights& weights,
                                  const AttentionBodyFormatFlags& flags = {});
template <typename DataType = fp16>
void ValidateFoldedAttentionBodyWeights(
    const MultiHeadWeights& weights,
    const AttentionBodyFormatFlags& flags = {});
void ValidateExpectedElements(const std::string& name, int64_t got,
                              int64_t expected);

struct ResidualWeightTensors {
  Tensor conv1_w;
  Tensor conv1_b;
  Tensor conv2_w;
  Tensor conv2_b;
  Tensor se_w1;
  Tensor se_b1;
  Tensor se_w2;
  Tensor se_b2;
  Tensor se_b1b2;
  bool has_se = true;
};

struct ConvWeightTensors {
  Tensor input_w;
  Tensor input_b;
  std::vector<ResidualWeightTensors> residual;
  Tensor policy1_w;
  Tensor policy1_b;
  Tensor policy_w;
  Tensor policy_b;
  Tensor policy_dense_w;
  Tensor policy_dense_b;
  Tensor policy_idx;
  Tensor value_w;
  Tensor value_b;
  Tensor ip1_val_w;
  Tensor ip1_val_b;
  Tensor ip2_val_w;
  Tensor ip2_val_b;
  Tensor moves_w;
  Tensor moves_b;
  Tensor ip1_mov_w;
  Tensor ip1_mov_b;
  Tensor ip2_mov_w;
  Tensor ip2_mov_b;
};

struct ConvWeightBlob {
  ConvWeightTensors tensors;
  std::vector<std::byte> bytes;
  std::vector<std::vector<std::byte>> extra_chunks;
  uint64_t bytes_used = 0;
  uint32_t policy_channels = 0;
  uint32_t policy_dense_outputs = 0;
  uint32_t residual_channels = 0;
  uint32_t value_channels = 0;
  uint32_t moves_channels = 0;
  uint32_t hidden_value_channels = 0;
  uint32_t hidden_moves_channels = 0;
  uint32_t se_hidden = 0;
};

struct PolicyEncoderWeightTensors {
  Tensor qkv_w;
  Tensor qkv_b;
  Tensor dense_w;
  Tensor dense_b;
  Tensor ln1_gamma;
  Tensor ln1_beta;
  Tensor ffn1_w;
  Tensor ffn1_b;
  Tensor ffn2_w;
  Tensor ffn2_b;
  Tensor ln2_gamma;
  Tensor ln2_beta;
};

struct ConvAttentionWeightTensors {
  Tensor input_w;
  Tensor input_b;
  std::vector<ResidualWeightTensors> residual;
  Tensor policy_embed_w;
  Tensor policy_embed_b;
  Tensor policy_q_w;
  Tensor policy_q_b;
  Tensor policy_k_w;
  Tensor policy_k_b;
  Tensor policy_qk_w;
  Tensor policy_qk_b;
  Tensor policy_ppo_w;
  Tensor policy_idx;
  std::vector<PolicyEncoderWeightTensors> policy_encoder;
  Tensor value_w;
  Tensor value_b;
  Tensor ip1_val_w;
  Tensor ip1_val_b;
  Tensor ip2_val_w;
  Tensor ip2_val_b;
  Tensor moves_w;
  Tensor moves_b;
  Tensor ip1_mov_w;
  Tensor ip1_mov_b;
  Tensor ip2_mov_w;
  Tensor ip2_mov_b;
};

struct ConvAttentionWeightBlob {
  ConvAttentionWeightTensors tensors;
  std::vector<std::byte> bytes;
  std::vector<std::vector<std::byte>> extra_chunks;
  uint64_t bytes_used = 0;
  uint32_t residual_channels = 0;
  uint32_t policy_embedding_channels = 0;
  uint32_t policy_d_model = 0;
  uint32_t policy_encoder_heads = 0;
  uint32_t policy_encoder_depth = 0;
  uint32_t policy_encoder_d_model = 0;
  uint32_t policy_encoder_dff = 0;
  uint32_t value_channels = 0;
  uint32_t moves_channels = 0;
  uint32_t hidden_value_channels = 0;
  uint32_t hidden_moves_channels = 0;
  uint32_t se_hidden = 0;
};

struct SmolgenWeightTensors {
  Tensor compress_w;
  Tensor dense1_w;
  Tensor dense1_b;
  Tensor ln1_gamma;
  Tensor ln1_beta;
  Tensor dense2_w;
  Tensor dense2_b;
  Tensor ln2_gamma;
  Tensor ln2_beta;
};

struct EncoderWeightTensors {
  Tensor qkv_w;
  Tensor qkv_b;
  Tensor dense_w;
  Tensor dense_b;
  Tensor ln1_gamma;
  Tensor ln1_beta;
  Tensor ffn1_w;
  Tensor ffn1_b;
  Tensor ffn2_w;
  Tensor ffn2_b;
  Tensor ln2_gamma;
  Tensor ln2_beta;
  SmolgenWeightTensors smolgen;
};

struct AttentionBodyWeightTensors {
  Tensor ip_emb_preproc_w;
  Tensor ip_emb_preproc_b;
  Tensor ip_emb_w;
  Tensor ip_emb_b;
  Tensor ip_emb_ln_gamma;
  Tensor ip_emb_ln_beta;
  Tensor gate_mult;
  Tensor gate_add;
  Tensor ip_emb_ffn1_w;
  Tensor ip_emb_ffn1_b;
  Tensor ip_emb_ffn2_w;
  Tensor ip_emb_ffn2_b;
  Tensor ip_emb_ffn_ln_gamma;
  Tensor ip_emb_ffn_ln_beta;
  Tensor pos_encoding;
  std::vector<EncoderWeightTensors> encoder;
  Tensor smolgen_global_w;
  Tensor policy_embed_w;
  Tensor policy_embed_b;
  Tensor policy_q_w;
  Tensor policy_q_b;
  Tensor policy_k_w;
  Tensor policy_k_b;
  Tensor policy_qk_w;
  Tensor policy_qk_b;
  Tensor policy_ppo_w;
  Tensor policy_idx;
  std::vector<PolicyEncoderWeightTensors> policy_encoder;
  Tensor value_w;
  Tensor value_b;
  Tensor ip1_val_w;
  Tensor ip1_val_b;
  Tensor ip2_val_w;
  Tensor ip2_val_b;
  Tensor moves_w;
  Tensor moves_b;
  Tensor ip1_mov_w;
  Tensor ip1_mov_b;
  Tensor ip2_mov_w;
  Tensor ip2_mov_b;
};

struct AttentionBodyWeightBlob {
  AttentionBodyWeightTensors tensors;
  std::vector<std::byte> bytes;
  std::vector<std::vector<std::byte>> extra_chunks;
  uint64_t bytes_used = 0;
  uint32_t preproc_channels = 64;
  uint32_t embedding_channels = 0;
  uint32_t emb_ffn_dff = 0;
  bool has_input_gating = true;
  uint32_t encoder_heads = 0;
  uint32_t encoder_depth = 0;
  uint32_t encoder_d_model = 0;
  uint32_t encoder_dff = 0;
  uint32_t smolgen_compress = 0;
  uint32_t smolgen_hidden = 0;
  uint32_t smolgen_outputs = 0;
  uint32_t policy_embedding_channels = 0;
  uint32_t policy_d_model = 0;
  uint32_t policy_encoder_heads = 0;
  uint32_t policy_encoder_depth = 0;
  uint32_t policy_encoder_d_model = 0;
  uint32_t policy_encoder_dff = 0;
  uint32_t value_channels = 0;
  uint32_t moves_channels = 0;
  uint32_t hidden_value_channels = 0;
  uint32_t hidden_moves_channels = 0;
};

// Repacks/repairs convolutional ResNet weights into DataType storage (fp16
// packed words or native float) and fp32 biases, assigning aligned offsets
// across one or more chunks each capped at max_range (strictly < 1 GiB).
// Single-chunk blobs leave extra_chunks empty with bytes.size() == bytes_used.
template <typename DataType = fp16>
ConvWeightBlob PrepareConvWeights(const MultiHeadWeights& weights,
                                  uint64_t max_range, uint64_t alignment = 64,
                                  bool transpose_gemm = false,
                                  bool use_winograd = false,
                                  const WeightFormatFlags& flags = {});
template <typename DataType = fp16>
ConvAttentionWeightBlob PrepareConvAttentionWeights(
    const MultiHeadWeights& weights, uint64_t max_range,
    uint64_t alignment = 64, bool transpose_gemm = false,
    bool use_winograd = false, const WeightFormatFlags& flags = {});
template <typename DataType = fp16>
AttentionBodyWeightBlob PrepareAttentionBodyWeights(
    const MultiHeadWeights& weights, uint64_t max_range,
    uint64_t alignment = 64, bool transpose_gemm = false,
    const AttentionBodyFormatFlags& flags = {});

}  // namespace vulkan_backend
}  // namespace lczero
