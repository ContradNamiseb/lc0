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

#include "network_vulkan.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>

#include "neural/factory.h"
#include "neural/network_legacy.h"
#include "utils/logging.h"
#include "vulkan_weights.h"

namespace lczero {
namespace vulkan_backend {

namespace {

int DefaultOptBatch(int max_batch, int min_batch) {
  const int ideal = 128;
  return std::clamp(ideal, min_batch, std::max(min_batch, max_batch));
}

}  // namespace

VulkanNetwork::VulkanNetwork(const WeightsFile& file,
                             const OptionsDict& options)
    : capabilities_{file.format().network_format().input(),
                    file.format().network_format().output(),
                    file.format().network_format().moves_left()} {
  const auto network_format = file.format().network_format();
  attn_policy_ =
      network_format.policy() == pblczero::NetworkFormat::POLICY_ATTENTION;
  attention_body_ =
      network_format.network() ==
      pblczero::NetworkFormat::NETWORK_ATTENTIONBODY_WITH_HEADFORMAT;
  // Read every option unconditionally with its exact type before any GPU work.
  const int gpu_id = options.GetOrDefault<int>("gpu", 0);
  if (gpu_id < 0) {
    throw Exception("Invalid GPU Id: " + std::to_string(gpu_id));
  }
  const int max_batch = options.GetOrDefault<int>("max_batch", 256);
  if (max_batch <= 0) {
    throw Exception("max_batch must be positive.");
  }
  const int min_batch =
      options.GetOrDefault<int>("min_batch", std::min(4, max_batch));
  if (min_batch <= 0) {
    throw Exception("min_batch must be positive.");
  }
  if (max_batch < min_batch) {
    throw Exception("Max batch must not be less than min_batch setting.");
  }
  const int opt_batch = options.GetOrDefault<int>(
      "opt_batch", DefaultOptBatch(max_batch, min_batch));
  if (opt_batch <= 0) {
    throw Exception("opt_batch must be positive.");
  }
  const bool multi_stream = options.GetOrDefault<bool>("multi_stream", false);
  if (multi_stream) {
    throw Exception(
        "multi_stream=true is not supported by the Vulkan backend yet.");
  }
  const bool validation = options.GetOrDefault<bool>("validation", false);
  const bool verbose = options.GetOrDefault<bool>("verbose", false);
  const bool subgroup_size_explicit = options.Exists<int>("subgroup_size");
  const int subgroup_size = options.GetOrDefault<int>("subgroup_size", 8);
  if (subgroup_size < 0 ||
      (subgroup_size != 0 &&
       !IsSupportedSubgroupSize(static_cast<uint32_t>(subgroup_size)))) {
    throw Exception("Device cannot provide a subgroup size of " +
                    std::to_string(subgroup_size) + ".");
  }
  const int gpu_timeout_ms = options.GetOrDefault<int>("gpu_timeout_ms", 2000);
  if (gpu_timeout_ms <= 0) {
    throw Exception("gpu_timeout_ms must be positive.");
  }
  const uint64_t timeout_ns =
      CheckedMul(static_cast<uint64_t>(gpu_timeout_ms), 1000000ULL);
  const bool debug_checks = options.GetOrDefault<bool>("debug_checks", false);
  // res_block_fusing is accepted as strictly bool or string (CUDA
  // compatibility) and ignored by the direct-conv v1 path.
  if (options.Exists<bool>("res_block_fusing")) {
    const bool value = options.Get<bool>("res_block_fusing");
    (void)value;
  } else if (options.Exists<std::string>("res_block_fusing")) {
    const std::string value = options.Get<std::string>("res_block_fusing");
    (void)value;
  } else if (options.Exists<int>("res_block_fusing") ||
             options.Exists<float>("res_block_fusing")) {
    throw Exception("res_block_fusing option must be a boolean or a string.");
  }
  const std::string policy_head =
      options.GetOrDefault<std::string>("policy_head", "vanilla");
  const std::string value_head =
      options.GetOrDefault<std::string>("value_head", "winner");
  const bool mlh_option = options.GetOrDefault<bool>("mlh", true);
  const std::string pipeline_cache =
      options.GetOrDefault<std::string>("pipeline_cache", "");
  const bool replay_cache = options.GetOrDefault<bool>("replay_cache", true);
  (void)replay_cache;
  const bool debug_dump = options.GetOrDefault<bool>("debug_dump", false);
  (void)debug_dump;

  max_batch_size_ = max_batch;
  min_batch_size_ = min_batch;
  opt_batch_size_ = std::clamp(opt_batch, min_batch_size_, max_batch_size_);
  timeout_ns_ = timeout_ns;
  debug_checks_ = debug_checks;
  pipeline_cache_path_ = pipeline_cache;
  wdl_ = file.format().network_format().value() ==
         pblczero::NetworkFormat::VALUE_WDL;
  moves_left_ = file.format().network_format().moves_left() ==
                    pblczero::NetworkFormat::MOVES_LEFT_V1 &&
                mlh_option;
  if (!moves_left_) {
    capabilities_.moves_left = pblczero::NetworkFormat::MOVES_LEFT_NONE;
  }

  // Fold and validate CPU weights before creating any GPU objects/context.
  MultiHeadWeights weights(file.weights());
  if (!weights.policy_heads.contains(policy_head)) {
    throw Exception("The policy head you specified '" + policy_head +
                    "' does not exist in this net.");
  }
  if (policy_head != "vanilla") {
    throw Exception("Policy head '" + policy_head +
                    "' is not supported by the Vulkan backend yet.");
  }
  if (!weights.value_heads.contains(value_head)) {
    throw Exception("The value head you specified '" + value_head +
                    "' does not exist in this net.");
  }
  if (value_head != "winner") {
    throw Exception("Value head '" + value_head +
                    "' is not supported by the Vulkan backend yet.");
  }
  if (attention_body_) {
    ValidateFoldedT1Weights(weights);
  } else if (attn_policy_) {
    ValidateFoldedT79Weights(weights);
  } else {
    ValidateFoldedT74Weights(weights);
  }

  context_ = &VulkanContext::Get(gpu_id, validation, verbose);
  context_->LoadPipelineCache(pipeline_cache);
  if (subgroup_size_explicit) {
    subgroup_size_ = subgroup_size == 0 ? context_->SubgroupSize()
                                        : static_cast<uint32_t>(subgroup_size);
    if (!IsSupportedSubgroupSize(subgroup_size_)) {
      throw Exception(
          "Device cannot provide a supported default subgroup "
          "size.");
    }
    required_subgroup_size_ =
        context_->ResolveSubgroupSize(static_cast<uint32_t>(subgroup_size));
  } else {
    // Auto default: T1 attention-body nets measure a clear win at SG=16
    // across B=1..256; T74/T79 strongly prefer SG=8. Prefer the measured
    // default first, then fall back through the supported sizes subject to
    // candidate * maxComputeWorkgroupSubgroups >= 128 (VUID-02756).
    const std::array<uint32_t, 3> candidates =
        attention_body_ ? std::array<uint32_t, 3>{16u, 8u, 32u}
                        : std::array<uint32_t, 3>{8u, 16u, 32u};
    bool resolved = false;
    const uint32_t max_subgroups =
        context_->DeviceInfo().MaxComputeWorkgroupSubgroups();
    for (uint32_t candidate : candidates) {
      if (max_subgroups != 0 &&
          static_cast<uint64_t>(candidate) * max_subgroups < 128u) {
        continue;
      }
      try {
        required_subgroup_size_ = context_->ResolveSubgroupSize(candidate);
        subgroup_size_ = candidate;
        resolved = true;
        break;
      } catch (const Exception&) {
      }
    }
    if (!resolved || !IsSupportedSubgroupSize(subgroup_size_)) {
      throw Exception("Device cannot provide a supported subgroup size.");
    }
  }

  // Preflight every kernel used by the net before allocating buffers.
  std::vector<KernelId> kernels;
  if (attention_body_) {
    kernels = {KernelId::kExpandPlanes,    KernelId::kInputPreprocessAttn,
               KernelId::kGemmF16Tiled,    KernelId::kInputGating,
               KernelId::kLayernorm,       KernelId::kAttnQkSoftmax,
               KernelId::kAttnAv,          KernelId::kPolicyAttnQk,
               KernelId::kPromotionLogits, KernelId::kPolicyMap,
               KernelId::kHeadsWdlMlh};
  } else {
    kernels = {KernelId::kExpandPlanes, KernelId::kConv3x3Direct,
               KernelId::kSeUnit,       KernelId::kGemmF16Tiled,
               KernelId::kPolicyMap,    KernelId::kHeadsWdlMlh};
    if (attn_policy_) {
      kernels.push_back(KernelId::kPolicyAttnQk);
      kernels.push_back(KernelId::kPromotionLogits);
    }
  }
  for (KernelId kernel : kernels) {
    context_->ValidateKernel(kernel, required_subgroup_size_);
  }

  const uint64_t max_range = context_->MaxArenaRange();
  const auto mish_net = file.format().network_format().default_activation() ==
                        pblczero::NetworkFormat::DEFAULT_ACTIVATION_MISH;
  const ActivationFunction default_activation =
      mish_net ? ACTIVATION_MISH : ACTIVATION_RELU;

  T74WeightBlob blob;
  T79WeightBlob t79_blob;
  T1WeightBlob t1_blob;
  uint64_t weight_bytes = 0;
  const std::vector<std::byte>* weight_data = nullptr;
  int channels = 0;
  int value_channels = 0;
  int moves_channels = 0;
  int hidden = 0;
  uint32_t se_hidden = 0;
  int policy_channels = 0;
  int encoder_heads = 0;
  int encoder_depth = 0;
  int encoder_dff = 0;
  int smolgen_compress = 0;
  int smolgen_hidden = 0;
  int smolgen_outputs = 0;
  if (attention_body_) {
    t1_blob = PrepareT1Weights(weights, max_range, context_->ArenaAlignment());
    t1_weights_ = t1_blob.tensors;
    weight_bytes = t1_blob.bytes_used;
    weight_data = &t1_blob.bytes;
    channels = static_cast<int>(t1_blob.embedding_channels);
    value_channels = static_cast<int>(t1_blob.value_channels);
    moves_channels = static_cast<int>(t1_blob.moves_channels);
    hidden = static_cast<int>(t1_blob.hidden_channels);
    encoder_heads = static_cast<int>(t1_blob.encoder_heads);
    encoder_depth = static_cast<int>(t1_blob.encoder_depth);
    encoder_dff = static_cast<int>(t1_blob.encoder_dff);
    smolgen_compress = static_cast<int>(t1_blob.smolgen_compress);
    smolgen_hidden = static_cast<int>(t1_blob.smolgen_hidden);
    smolgen_outputs = static_cast<int>(t1_blob.smolgen_outputs);
    if (channels != 256 || hidden != 128 || value_channels != 32 ||
        moves_channels != 8 || encoder_heads != 8 || encoder_depth != 32 ||
        encoder_dff != 1024 || smolgen_compress != 32 ||
        smolgen_hidden != 256 || smolgen_outputs != 2048 ||
        t1_weights_.encoder.empty()) {
      throw Exception("Unsupported Vulkan T1 network dimensions.");
    }
  } else if (attn_policy_) {
    t79_blob =
        PrepareT79Weights(weights, max_range, context_->ArenaAlignment());
    t79_weights_ = t79_blob.tensors;
    weight_bytes = t79_blob.bytes_used;
    weight_data = &t79_blob.bytes;
    channels = static_cast<int>(t79_blob.residual_channels);
    value_channels = static_cast<int>(t79_blob.value_channels);
    moves_channels = static_cast<int>(t79_blob.moves_channels);
    hidden = static_cast<int>(t79_blob.hidden_channels);
    se_hidden = t79_blob.se_hidden;
    if (channels != 192 || hidden != 128 || value_channels != 32 ||
        moves_channels != 8 || se_hidden != 32) {
      throw Exception("Unsupported Vulkan T79 network dimensions.");
    }
  } else {
    blob = PrepareT74Weights(weights, max_range, context_->ArenaAlignment());
    weights_ = blob.tensors;
    weight_bytes = blob.bytes_used;
    weight_data = &blob.bytes;
    channels = static_cast<int>(blob.residual_channels);
    value_channels = static_cast<int>(blob.value_channels);
    moves_channels = static_cast<int>(blob.moves_channels);
    hidden = static_cast<int>(blob.hidden_channels);
    se_hidden = blob.se_hidden;
    policy_channels = static_cast<int>(blob.policy_channels);
    if (channels != 128 || hidden != 128) {
      throw Exception("Unsupported Vulkan T74 network dimensions.");
    }
  }
  weights_bytes_ = weight_bytes;
  weights_arena_ = std::make_unique<Arena>(
      *context_, weight_bytes,
      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
      Arena::Kind::kDeviceLocal);
  bool submitted = false;
  try {
    weights_arena_->Upload(weight_data->data(), weight_bytes, timeout_ns_,
                           &submitted);
  } catch (...) {
    if (submitted) {
      timed_out_->store(true);
      weights_arena_.release();
    }
    throw;
  }

  const uint64_t batch = static_cast<uint64_t>(max_batch_size_);
  const uint64_t tokens = CheckedMul(batch, 64);
  BumpAllocator planner(max_range, context_->ArenaAlignment(), max_range);
  std::vector<Tensor> planned_tensors;
  const auto plan = [&planner, &planned_tensors](uint64_t bytes) {
    const BumpAllocator::Slice slice = planner.Allocate(bytes);
    if (slice.offset > std::numeric_limits<uint32_t>::max() ||
        slice.size > std::numeric_limits<uint32_t>::max()) {
      throw Exception("Vulkan activation tensor exceeds 32-bit offsets.");
    }
    const Tensor tensor{static_cast<uint32_t>(slice.offset),
                        static_cast<uint32_t>(slice.size)};
    planned_tensors.push_back(tensor);
    return tensor;
  };
  const auto row_bytes = [&tokens](uint64_t rows_per_board, uint64_t channels) {
    return CheckedMul(CheckedMul(CheckedMul(tokens, rows_per_board), channels),
                      sizeof(uint16_t));
  };
  if (attention_body_) {
    const uint64_t prob_bytes =
        CheckedMul(CheckedMul(CheckedMul(batch, encoder_heads), 64),
                   CheckedMul(64, sizeof(uint16_t)));
    const uint64_t smolgen_bytes =
        CheckedMul(CheckedMul(batch, static_cast<uint64_t>(smolgen_outputs)),
                   sizeof(uint16_t));
    t1_planes_ = plan(CheckedMul(tokens, CheckedMul(112, sizeof(float))));
    t1_pre_ = plan(row_bytes(1, 176));
    t1_x_ = plan(row_bytes(1, static_cast<uint64_t>(channels)));
    t1_x1_ = plan(row_bytes(1, static_cast<uint64_t>(channels)));
    t1_work_ = plan(row_bytes(1, static_cast<uint64_t>(encoder_dff)));
    t1_work2_ = plan(row_bytes(1, static_cast<uint64_t>(channels)));
    t1_qkv_ =
        plan(row_bytes(1, CheckedMul(3, static_cast<uint64_t>(channels))));
    t1_prob_ = plan(prob_bytes);
    t1_smol_bias_ = plan(prob_bytes);
    t1_smol_a_ = plan(smolgen_bytes);
    t1_smol_b_ = plan(smolgen_bytes);
    t1_value_hidden_ = plan(CheckedMul(
        CheckedMul(batch, static_cast<uint64_t>(hidden)), sizeof(uint16_t)));
    t1_moves_hidden_ = plan(CheckedMul(
        CheckedMul(batch, static_cast<uint64_t>(hidden)), sizeof(uint16_t)));
    policy_embed_ = plan(row_bytes(1, static_cast<uint64_t>(channels)));
    policy_qk_ =
        plan(row_bytes(1, CheckedMul(2, static_cast<uint64_t>(channels))));
    policy_logits_ =
        plan(CheckedMul(CheckedMul(batch, 64 * 64 + 8 * 24), sizeof(float)));
  } else {
    const uint64_t x_bytes = row_bytes(1, 112);
    const uint64_t c_bytes = row_bytes(1, static_cast<uint64_t>(channels));
    x_ = plan(x_bytes);
    act_a_ = plan(c_bytes);
    act_b_ = plan(c_bytes);
    act_c_ = plan(c_bytes);
    if (attn_policy_) {
      const uint64_t dm = static_cast<uint64_t>(t79_blob.policy_d_model);
      policy_embed_ = plan(row_bytes(1, dm));
      policy_qk_ = plan(row_bytes(1, CheckedMul(2, dm)));
      policy_logits_ =
          plan(CheckedMul(CheckedMul(batch, 64 * 64 + 8 * 24), sizeof(float)));
    }
  }
  const uint64_t activation_capacity = planner.Used();
  activation_capacity_ = activation_capacity;
  activations_arena_ = std::make_unique<Arena>(
      *context_, activation_capacity,
      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
      Arena::Kind::kDeviceLocal);
  for (const Tensor& tensor : planned_tensors) {
    activations_arena_->Slice(tensor);
  }

  expand_ = std::make_unique<ExpandPlanesLayer>();
  if (attention_body_) {
    const float alpha = static_cast<float>(
        std::pow(2.0 * static_cast<double>(t1_weights_.encoder.size()), -0.25));
    t1_preprocess_ = std::make_unique<InputPreprocessAttnLayer>(176);
    t1_embed_ =
        std::make_unique<GemmLayer>(t1_weights_.ip_emb_w, t1_weights_.ip_emb_b,
                                    176, channels, default_activation);
    t1_gating_ = std::make_unique<InputGatingLayer>(channels);
    t1_encoders_.reserve(t1_weights_.encoder.size());
    for (const EncoderWeightTensors& encoder_weights : t1_weights_.encoder) {
      t1_encoders_.push_back(std::make_unique<EncoderBlockLayer>(
          encoder_weights, t1_weights_.smolgen_global_w, channels,
          encoder_heads, encoder_depth, encoder_dff, smolgen_compress,
          smolgen_hidden, smolgen_outputs, ACTIVATION_SWISH, ACTIVATION_RELU_2,
          1e-6f, alpha));
    }
  } else {
    input_conv_ = std::make_unique<Conv3x3Layer>(
        attn_policy_ ? t79_weights_.input_w : weights_.input_w,
        attn_policy_ ? t79_weights_.input_b : weights_.input_b, 112, channels,
        default_activation);

    const auto& residual_weights =
        attn_policy_ ? t79_weights_.residual : weights_.residual;
    blocks_.reserve(residual_weights.size());
    for (const auto& rw : residual_weights) {
      Conv3x3Layer conv1(rw.conv1_w, rw.conv1_b, channels, channels,
                         default_activation);
      Conv3x3Layer conv2(rw.conv2_w, rw.conv2_b, channels, channels,
                         ACTIVATION_NONE);
      SeUnitLayer se(rw.se_w1, rw.se_b1, rw.se_w2, rw.se_b2, channels,
                     static_cast<int>(se_hidden), default_activation);
      blocks_.push_back(std::make_unique<ResidualBlockLayer>(
          std::move(conv1), std::move(conv2), std::move(se)));
    }
  }

  if (attn_policy_) {
    const int dm = attention_body_
                       ? static_cast<int>(t1_blob.embedding_channels)
                       : static_cast<int>(t79_blob.policy_d_model);
    const Tensor& policy_embed_w = attention_body_
                                       ? t1_weights_.policy_embed_w
                                       : t79_weights_.policy_embed_w;
    const Tensor& policy_embed_b = attention_body_
                                       ? t1_weights_.policy_embed_b
                                       : t79_weights_.policy_embed_b;
    const Tensor& policy_q_w =
        attention_body_ ? t1_weights_.policy_q_w : t79_weights_.policy_q_w;
    const Tensor& policy_q_b =
        attention_body_ ? t1_weights_.policy_q_b : t79_weights_.policy_q_b;
    const Tensor& policy_k_w =
        attention_body_ ? t1_weights_.policy_k_w : t79_weights_.policy_k_w;
    const Tensor& policy_k_b =
        attention_body_ ? t1_weights_.policy_k_b : t79_weights_.policy_k_b;
    const Tensor& policy_ppo_w =
        attention_body_ ? t1_weights_.policy_ppo_w : t79_weights_.policy_ppo_w;
    const Tensor& policy_idx =
        attention_body_ ? t1_weights_.policy_idx : t79_weights_.policy_idx;
    GemmLayer embed(policy_embed_w, policy_embed_b, dm, dm,
                    attention_body_ ? ACTIVATION_MISH : ACTIVATION_SELU);
    GemmLayer q(policy_q_w, policy_q_b, dm, dm, ACTIVATION_NONE, 2 * dm, 0);
    GemmLayer k(policy_k_w, policy_k_b, dm, dm, ACTIVATION_NONE, 2 * dm, dm);
    PolicyMapLayer map(policy_idx, 64 * 64 + 8 * 24, true);
    attn_policy_head_ = std::make_unique<PolicyAttentionHeadLayer>(
        std::move(embed), std::move(q), std::move(k), policy_ppo_w,
        std::move(map), dm);
  } else {
    Conv3x3Layer policy1(weights_.policy1_w, weights_.policy1_b, channels,
                         channels, default_activation);
    Conv3x3Layer policy2(weights_.policy_w, weights_.policy_b, channels,
                         policy_channels, ACTIVATION_NONE);
    PolicyMapLayer policy_map(weights_.policy_idx, policy_channels * 64);
    policy_head_ = std::make_unique<PolicyHeadLayer>(
        std::move(policy1), std::move(policy2), std::move(policy_map));
  }

  const auto pick_head_tensor = [this](const Tensor& t74, const Tensor& t79,
                                       const Tensor& t1) -> const Tensor& {
    if (attention_body_) return t1;
    if (attn_policy_) return t79;
    return t74;
  };
  const Tensor& value_w = pick_head_tensor(
      weights_.value_w, t79_weights_.value_w, t1_weights_.value_w);
  const Tensor& value_b = pick_head_tensor(
      weights_.value_b, t79_weights_.value_b, t1_weights_.value_b);
  const Tensor& ip1_val_w = pick_head_tensor(
      weights_.ip1_val_w, t79_weights_.ip1_val_w, t1_weights_.ip1_val_w);
  const Tensor& ip1_val_b = pick_head_tensor(
      weights_.ip1_val_b, t79_weights_.ip1_val_b, t1_weights_.ip1_val_b);
  const Tensor& ip2_val_w = pick_head_tensor(
      weights_.ip2_val_w, t79_weights_.ip2_val_w, t1_weights_.ip2_val_w);
  const Tensor& ip2_val_b = pick_head_tensor(
      weights_.ip2_val_b, t79_weights_.ip2_val_b, t1_weights_.ip2_val_b);
  const Tensor& moves_w = pick_head_tensor(
      weights_.moves_w, t79_weights_.moves_w, t1_weights_.moves_w);
  const Tensor& moves_b = pick_head_tensor(
      weights_.moves_b, t79_weights_.moves_b, t1_weights_.moves_b);
  const Tensor& ip1_mov_w = pick_head_tensor(
      weights_.ip1_mov_w, t79_weights_.ip1_mov_w, t1_weights_.ip1_mov_w);
  const Tensor& ip1_mov_b = pick_head_tensor(
      weights_.ip1_mov_b, t79_weights_.ip1_mov_b, t1_weights_.ip1_mov_b);
  const Tensor& ip2_mov_w = pick_head_tensor(
      weights_.ip2_mov_w, t79_weights_.ip2_mov_w, t1_weights_.ip2_mov_w);
  const Tensor& ip2_mov_b = pick_head_tensor(
      weights_.ip2_mov_b, t79_weights_.ip2_mov_b, t1_weights_.ip2_mov_b);

  GemmLayer value_conv(value_w, value_b, channels, value_channels,
                       default_activation);
  GemmLayer value_fc(ip1_val_w, ip1_val_b, value_channels * 64, hidden,
                     default_activation);
  value_head_ =
      std::make_unique<FcHeadLayer>(std::move(value_conv), std::move(value_fc));

  GemmLayer moves_conv(moves_w, moves_b, channels, moves_channels,
                       default_activation);
  GemmLayer moves_fc(ip1_mov_w, ip1_mov_b, moves_channels * 64, hidden,
                     default_activation);
  moves_head_ =
      std::make_unique<FcHeadLayer>(std::move(moves_conv), std::move(moves_fc));

  heads_ = std::make_unique<HeadsLayer>(ip2_val_w, ip2_val_b, ip2_mov_w,
                                        ip2_mov_b, hidden);

  if (attention_body_) {
    dispatch_count_ =
        ExpandPlanesLayer::kDispatchCount +
        InputPreprocessAttnLayer::kDispatchCount + GemmLayer::kDispatchCount +
        InputGatingLayer::kDispatchCount +
        static_cast<uint32_t>(t1_encoders_.size()) *
            EncoderBlockLayer::kDispatchCount +
        PolicyAttentionHeadLayer::kDispatchCount +
        2 * FcHeadLayer::kDispatchCount + HeadsLayer::kDispatchCount;
  } else {
    dispatch_count_ =
        ExpandPlanesLayer::kDispatchCount + Conv3x3Layer::kDispatchCount +
        static_cast<uint32_t>(blocks_.size()) *
            ResidualBlockLayer::kDispatchCount +
        (attn_policy_ ? PolicyAttentionHeadLayer::kDispatchCount
                      : PolicyHeadLayer::kDispatchCount) +
        2 * FcHeadLayer::kDispatchCount + HeadsLayer::kDispatchCount;
  }

  for (KernelId kernel : kernels) {
    context_->GetPipeline(kernel, required_subgroup_size_);
  }
}

VulkanNetwork::~VulkanNetwork() {
  {
    std::lock_guard<std::mutex> lock(inputs_outputs_lock_);
    free_inputs_outputs_.clear();
  }
  if (context_ != nullptr && !pipeline_cache_path_.empty()) {
    context_->SavePipelineCache(pipeline_cache_path_);
  }
  if (timed_out_ != nullptr && timed_out_->load()) {
    activations_arena_.release();
    weights_arena_.release();
  }
}

VulkanMemoryBudget VulkanNetwork::GetMemoryBudget() const {
  const IoArenaPlan io_plan =
      PlanIoArena(max_batch_size_, wdl_, context_->MaxArenaRange(),
                  context_->ArenaAlignment());
  VulkanMemoryBudget budget;
  budget.weights_bytes = weights_bytes_;
  budget.activations_bytes = activation_capacity_;
  budget.io_bytes = io_plan.capacity;
  return budget;
}

int VulkanNetwork::GetPreferredBatchStep() const {
  if (opt_batch_size_ < 7) return 1;
  int preferred_split = 7;
  while (opt_batch_size_ % preferred_split != 0) preferred_split++;
  return preferred_split;
}

std::unique_lock<std::mutex> VulkanNetwork::LockEval() {
  return std::unique_lock<std::mutex>{lock_};
}

std::unique_ptr<InputsOutputs> VulkanNetwork::GetInputsOutputs() {
  context_->EnsureNotPoisoned();
  std::lock_guard<std::mutex> lock(inputs_outputs_lock_);
  if (!free_inputs_outputs_.empty()) {
    std::unique_ptr<InputsOutputs> resource =
        std::move(free_inputs_outputs_.front());
    free_inputs_outputs_.pop_front();
    if (resource->InFlight()) {
      throw Exception("Vulkan I/O slot is still in flight.");
    }
    return resource;
  }
  return std::make_unique<InputsOutputs>(*context_, max_batch_size_, wdl_,
                                         dispatch_count_, timeout_ns_,
                                         timed_out_);
}

void VulkanNetwork::ReleaseInputsOutputs(
    std::unique_ptr<InputsOutputs> resource) {
  if (resource == nullptr) return;
  if (resource->InFlight()) {
    // Let ~InputsOutputs wait/leak instead of pooling an in-flight slot.
    resource.reset();
    return;
  }
  std::lock_guard<std::mutex> lock(inputs_outputs_lock_);
  free_inputs_outputs_.push_back(std::move(resource));
}

std::unique_ptr<NetworkComputation> VulkanNetwork::NewComputation() {
  context_->EnsureNotPoisoned();
  return std::make_unique<VulkanNetworkComputation>(this, wdl_, moves_left_);
}

void VulkanNetwork::ForwardEval(CommandRecorder& recorder, InputsOutputs* io,
                                int batch) {
  const LayerArenas arenas{*weights_arena_, *activations_arena_, io->Io()};
  if (attention_body_) {
    expand_->Eval(recorder, arenas, batch, io->Masks(), io->InputValues(),
                  t1_planes_, 0);
    t1_preprocess_->Eval(recorder, arenas, batch, t1_planes_,
                         t1_weights_.pos_encoding, t1_pre_);
    const int tokens =
        static_cast<int>(CheckedMul(static_cast<uint64_t>(batch), 64));
    t1_embed_->Eval(recorder, arenas, tokens, t1_pre_, t1_x_, subgroup_size_);
    t1_gating_->Eval(recorder, arenas, batch, t1_x_, t1_weights_.gate_mult,
                     t1_weights_.gate_add, t1_x1_);
    // Each encoder block reads x and leaves the new x in place; run it with
    // x = t1_x1_ (gated embedding) and scratch x1 = t1_x_. The output of every
    // block stays in t1_x1_.
    for (const auto& block : t1_encoders_) {
      block->Eval(recorder, arenas, batch, t1_x1_, t1_x_, t1_work_, t1_work2_,
                  t1_qkv_, t1_prob_, t1_smol_bias_, t1_smol_a_, t1_smol_b_,
                  subgroup_size_);
    }
    attn_policy_head_->Eval(recorder, arenas, batch, t1_x1_, policy_embed_,
                            policy_qk_, policy_logits_, io->Policy(),
                            subgroup_size_);
    value_head_->Eval(recorder, arenas, batch, t1_x1_, t1_work2_,
                      t1_value_hidden_, subgroup_size_);
    moves_head_->Eval(recorder, arenas, batch, t1_x1_, t1_work2_,
                      t1_moves_hidden_, subgroup_size_);
    heads_->Eval(recorder, arenas, batch, t1_value_hidden_, t1_moves_hidden_,
                 io->Value(), io->Moves(), subgroup_size_);
    return;
  }
  Tensor cur = act_a_;
  Tensor alt = act_b_;
  const Tensor third = act_c_;
  expand_->Eval(recorder, arenas, batch, io->Masks(), io->InputValues(), x_);
  input_conv_->Eval(recorder, arenas, batch, x_, cur, subgroup_size_);
  for (const auto& block : blocks_) {
    block->Eval(recorder, arenas, batch, cur, alt, third, subgroup_size_);
    std::swap(cur, alt);
  }
  if (attn_policy_) {
    attn_policy_head_->Eval(recorder, arenas, batch, cur, policy_embed_,
                            policy_qk_, policy_logits_, io->Policy(),
                            subgroup_size_);
  } else {
    policy_head_->Eval(recorder, arenas, batch, cur, alt, third, io->Policy(),
                       subgroup_size_);
  }
  value_head_->Eval(recorder, arenas, batch, cur, alt, third, subgroup_size_);
  // Moves head: conv(cur -> alt), fc(alt -> cur). cur is no longer read by any
  // later dispatch except as HM input to heads.
  moves_head_->Eval(recorder, arenas, batch, cur, alt, cur, subgroup_size_);
  heads_->Eval(recorder, arenas, batch, third, cur, io->Value(), io->Moves(),
               subgroup_size_);
}

void VulkanNetwork::FinishEval(InputsOutputs* io, int batch) {
  if (!io->InFlight()) {
    throw Exception("Vulkan slot is not in flight in FinishEval.");
  }
  try {
    context_->WaitFence(io->GetFence(), timeout_ns_);
  } catch (...) {
    context_->MarkPoisoned();
    timed_out_->store(true);
    throw;
  }
  io->SetInFlight(false);
  io->InvalidateOutputs(batch);
  const float* values = io->ValueData();
  float* wdl = io->WdlSoftmaxData();
  if (wdl_) {
    for (int i = 0; i < batch; ++i) {
      const float w0 = values[3 * i + 0];
      const float d0 = values[3 * i + 1];
      const float l0 = values[3 * i + 2];
      const float m = std::max({w0, d0, l0});
      float w = std::exp(w0 - m);
      float d = std::exp(d0 - m);
      float l = std::exp(l0 - m);
      const float sum = w + d + l;
      w /= sum;
      l /= sum;
      d /= sum;
      wdl[2 * i + 0] = w - l;
      wdl[2 * i + 1] = d;
    }
  }
  if (debug_checks_) {
    const float* policy = io->PolicyData();
    for (int i = 0; i < batch; ++i) {
      for (int j = 0; j < kNumOutputPolicy; ++j) {
        if (!std::isfinite(policy[i * kNumOutputPolicy + j])) {
          throw Exception(
              "Vulkan backend produced non-finite policy logit at sample " +
              std::to_string(i) + ", move " + std::to_string(j) + ".");
        }
      }
      for (int j = 0; j < (wdl_ ? 3 : 1); ++j) {
        if (!std::isfinite(values[i * (wdl_ ? 3 : 1) + j])) {
          throw Exception(
              "Vulkan backend produced non-finite value output at sample " +
              std::to_string(i) + ", index " + std::to_string(j) + ".");
        }
      }
      if (!std::isfinite(io->MovesData()[i])) {
        throw Exception(
            "Vulkan backend produced non-finite moves-left output at sample " +
            std::to_string(i) + ".");
      }
    }
    for (int i = 0; i < batch * 2; ++i) {
      if (!std::isfinite(wdl[i])) {
        throw Exception(
            "Vulkan backend produced non-finite WDL softmax at index " +
            std::to_string(i) + ".");
      }
    }
  }
}

VulkanNetworkComputation::VulkanNetworkComputation(VulkanNetwork* network,
                                                   bool wdl, bool moves_left)
    : wdl_(wdl), moves_left_(moves_left), network_(network) {
  io_ = network_->GetInputsOutputs();
}

VulkanNetworkComputation::~VulkanNetworkComputation() {
  if (network_ != nullptr && io_ != nullptr) {
    if (io_->InFlight()) {
      // ~InputsOutputs waits and leaks on timeout instead of pooling it.
      io_.reset();
    } else {
      network_->ReleaseInputsOutputs(std::move(io_));
    }
  }
}

void VulkanNetworkComputation::AddInput(InputPlanes&& input) {
  if (input.size() != static_cast<size_t>(kInputPlanes)) {
    throw Exception("Vulkan backend input must have " +
                    std::to_string(kInputPlanes) + " planes, got " +
                    std::to_string(input.size()) + ".");
  }
  if (batch_size_ >= io_->MaxBatchSize() ||
      batch_size_ >= network_->max_batch_size_) {
    throw Exception("Vulkan backend batch size exceeds max_batch (" +
                    std::to_string(network_->max_batch_size_) + ").");
  }
  io_->WriteInput(batch_size_, input);
  batch_size_++;
}

void VulkanNetworkComputation::ComputeBlocking() {
  if (GetBatchSize() == 0) return;
  InputsOutputs* io = io_.get();
  if (io->InFlight()) {
    throw Exception("Vulkan backend slot is already in flight.");
  }
  const int batch = std::max(batch_size_, network_->min_batch_size_);
  std::unique_lock<std::mutex> lock = network_->LockEval();
  VulkanContext& context = *network_->context_;
  context.EnsureNotPoisoned();
  io->FenceHandle().Reset();
  io->CmdPool().Reset();
  io->DescPool().Reset();
  io->Cmd().Begin(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT);
  io->FlushInputs(batch_size_);
  CommandRecorder recorder(context, io->Cmd().Get(), io->DescPool().Get(),
                           network_->required_subgroup_size_);
  network_->ForwardEval(recorder, io, batch);
  io->Cmd().End();
  VkCommandBuffer command_buffer = io->Cmd().Get();
  VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  submit.commandBufferCount = 1;
  submit.pCommandBuffers = &command_buffer;
  bool submitted = false;
  try {
    std::lock_guard<std::mutex> queue_lock(context.QueueMutex());
    context.SubmitLocked(&submit, io->GetFence(), &submitted);
  } catch (...) {
    if (submitted) {
      io->SetInFlight(true);
      network_->timed_out_->store(true);
    }
    throw;
  }
  io->SetInFlight(true);
  // v1 !multi_stream: hold the eval lock through the fence wait so at most one
  // batch is in flight on the shared activation arena.
  network_->FinishEval(io, batch_size_);
}

float VulkanNetworkComputation::GetQVal(int sample) const {
  if (sample < 0 || sample >= batch_size_) {
    throw Exception("Vulkan GetQVal sample index out of range.");
  }
  if (wdl_) return io_->WdlSoftmaxData()[2 * sample];
  return io_->ValueData()[sample];
}

float VulkanNetworkComputation::GetDVal(int sample) const {
  if (sample < 0 || sample >= batch_size_) {
    throw Exception("Vulkan GetDVal sample index out of range.");
  }
  if (wdl_) return io_->WdlSoftmaxData()[2 * sample + 1];
  return 0.0f;
}

float VulkanNetworkComputation::GetPVal(int sample, int move_id) const {
  if (sample < 0 || sample >= batch_size_) {
    throw Exception("Vulkan GetPVal sample index out of range.");
  }
  if (move_id < 0 || move_id >= kNumOutputPolicy) {
    throw Exception("Vulkan GetPVal move index out of range.");
  }
  return io_->PolicyData()[sample * kNumOutputPolicy + move_id];
}

float VulkanNetworkComputation::GetMVal(int sample) const {
  if (sample < 0 || sample >= batch_size_) {
    throw Exception("Vulkan GetMVal sample index out of range.");
  }
  if (!moves_left_) return 0.0f;
  return io_->MovesData()[sample];
}

std::unique_ptr<Network> MakeVulkanNetworkFp16(
    const std::optional<WeightsFile>& weights, const OptionsDict& options) {
  if (!weights) {
    throw Exception("The vulkan-fp16 backend requires a network file.");
  }
  const WeightsFile& file = *weights;
  const auto nf = file.format().network_format();
  using NF = pblczero::NetworkFormat;
  if (nf.input() != NF::INPUT_CLASSICAL_112_PLANE) {
    throw Exception("Input format " + NF::InputFormat_Name(nf.input()) +
                    " is not supported by the vulkan backend.");
  }
  if (nf.output() != NF::OUTPUT_WDL) {
    throw Exception("Output format " + NF::OutputFormat_Name(nf.output()) +
                    " is not supported by the vulkan backend.");
  }
  const bool attention_body =
      nf.network() == NF::NETWORK_ATTENTIONBODY_WITH_HEADFORMAT;
  if (nf.network() != NF::NETWORK_SE_WITH_HEADFORMAT && !attention_body) {
    throw Exception("Network format " +
                    NF::NetworkStructure_Name(nf.network()) +
                    " is not supported by the vulkan backend yet.");
  }
  if (nf.policy() != NF::POLICY_CONVOLUTION &&
      nf.policy() != NF::POLICY_ATTENTION) {
    throw Exception("Policy format " + NF::PolicyFormat_Name(nf.policy()) +
                    " is not supported by the vulkan backend yet.");
  }
  if (attention_body && nf.policy() != NF::POLICY_ATTENTION) {
    throw Exception("Attention-body networks require POLICY_ATTENTION.");
  }
  if (nf.value() == NF::VALUE_CLASSICAL) {
    throw Exception(
        "Value format VALUE_CLASSICAL is not supported by the vulkan backend "
        "yet.");
  }
  if (nf.value() != NF::VALUE_WDL) {
    throw Exception("Value format " + NF::ValueFormat_Name(nf.value()) +
                    " is not supported by the vulkan backend.");
  }
  if (nf.moves_left() == NF::MOVES_LEFT_NONE) {
    throw Exception(
        "Moves left head format MOVES_LEFT_NONE is not supported by the "
        "vulkan backend yet.");
  }
  if (nf.moves_left() != NF::MOVES_LEFT_V1) {
    throw Exception("Moves left head format " +
                    NF::MovesLeftFormat_Name(nf.moves_left()) +
                    " is not supported by the vulkan backend.");
  }
  if (nf.default_activation() != NF::DEFAULT_ACTIVATION_RELU &&
      nf.default_activation() != NF::DEFAULT_ACTIVATION_MISH) {
    throw Exception("Default activation " +
                    NF::DefaultActivation_Name(nf.default_activation()) +
                    " is not supported by the vulkan backend.");
  }
  if (nf.policy() == NF::POLICY_ATTENTION &&
      nf.default_activation() != NF::DEFAULT_ACTIVATION_MISH) {
    throw Exception(
        "Attention-policy networks require DEFAULT_ACTIVATION_MISH.");
  }
  if (nf.input_embedding() != NF::INPUT_EMBEDDING_NONE &&
      nf.input_embedding() != NF::INPUT_EMBEDDING_PE_MAP &&
      nf.input_embedding() != NF::INPUT_EMBEDDING_PE_DENSE) {
    throw Exception("Input embedding " +
                    NF::InputEmbeddingFormat_Name(nf.input_embedding()) +
                    " is not supported by the vulkan backend.");
  }
  if (attention_body) {
    if (nf.input_embedding() != NF::INPUT_EMBEDDING_PE_MAP) {
      throw Exception(
          "Attention-body networks require INPUT_EMBEDDING_PE_MAP.");
    }
    if (nf.ffn_activation() != NF::ACTIVATION_RELU_2) {
      throw Exception("Attention-body networks require ACTIVATION_RELU_2 FFN.");
    }
    if (nf.smolgen_activation() != NF::ACTIVATION_SWISH) {
      throw Exception(
          "Attention-body networks require ACTIVATION_SWISH smolgen.");
    }
  } else if (nf.input_embedding() != NF::INPUT_EMBEDDING_NONE) {
    throw Exception(
        "Input embedding is not supported by the vulkan backend yet.");
  }
  if (file.format().weights_encoding() != pblczero::Format::LINEAR16) {
    throw Exception(
        "Weight encoding is not supported by the vulkan backend yet (LINEAR16 "
        "networks only).");
  }
  if (attention_body) {
    ValidateT1Weights(file.weights());
  } else if (nf.policy() == NF::POLICY_ATTENTION) {
    ValidateT79Weights(file.weights());
  } else {
    ValidateT74Weights(file.weights());
  }
  return std::make_unique<VulkanNetwork>(file, options);
}

std::unique_ptr<Network> MakeVulkanNetworkAuto(
    const std::optional<WeightsFile>& weights, const OptionsDict& options) {
  CERR << "Switching to [vulkan-fp16]...";
  return MakeVulkanNetworkFp16(weights, options);
}

std::unique_ptr<Network> MakeVulkanInt8Reject(
    const std::optional<WeightsFile>& weights, const OptionsDict& options) {
  (void)weights;
  (void)options;
  throw Exception(
      "The vulkan-int8 backend is not supported yet; use vulkan-fp16 for "
      "LINEAR16 networks.");
}

}  // namespace vulkan_backend

using namespace vulkan_backend;

REGISTER_NETWORK("vulkan-auto", MakeVulkanNetworkAuto, 100)
REGISTER_NETWORK("vulkan-fp16", MakeVulkanNetworkFp16, 99)
REGISTER_NETWORK("vulkan-int8", MakeVulkanInt8Reject, 98)

}  // namespace lczero
