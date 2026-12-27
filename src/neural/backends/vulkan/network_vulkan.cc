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
#include <cstdlib>
#include <iomanip>
#include <limits>
#include <sstream>
#include <utility>

#include "neural/factory.h"
#include "neural/network_legacy.h"
#include "utils/logging.h"
#include "vulkan_weights.h"

namespace lczero {
namespace vulkan_backend {

namespace {

int DefaultOptBatch(int max_batch, int min_batch) {
  constexpr int ideal_batch = 80;
  return std::clamp(ideal_batch, min_batch, std::max(min_batch, max_batch));
}

bool ReadBoolEnv(const char* name) {
#if defined(_MSC_VER)
  char* raw = nullptr;
  size_t len = 0;
  if (_dupenv_s(&raw, &len, name) != 0 || raw == nullptr) return false;
  const bool enabled = raw[0] != '\0' && raw[0] != '0';
  std::free(raw);
  return enabled;
#else
  const char* raw = std::getenv(name);
  return raw != nullptr && raw[0] != '\0' && raw[0] != '0';
#endif
}

ActivationFunction ResolveProtoActivation(
    pblczero::NetworkFormat::ActivationFunction proto_act,
    ActivationFunction default_act) {
  using NF = pblczero::NetworkFormat;
  switch (proto_act) {
    case NF::ACTIVATION_DEFAULT:
      return default_act;
    case NF::ACTIVATION_MISH:
      return ACTIVATION_MISH;
    case NF::ACTIVATION_RELU:
      return ACTIVATION_RELU;
    case NF::ACTIVATION_NONE:
      return ACTIVATION_NONE;
    case NF::ACTIVATION_TANH:
      return ACTIVATION_TANH;
    case NF::ACTIVATION_SIGMOID:
      return ACTIVATION_SIGMOID;
    case NF::ACTIVATION_SELU:
      return ACTIVATION_SELU;
    case NF::ACTIVATION_SWISH:
      return ACTIVATION_SWISH;
    case NF::ACTIVATION_RELU_2:
      return ACTIVATION_RELU_2;
    default:
      throw Exception("Activation " + NF::ActivationFunction_Name(proto_act) +
                      " is not supported by the vulkan backend.");
  }
}

}  // namespace

VulkanNetwork::VulkanNetwork(const WeightsFile& file,
                             const OptionsDict& options,
                             VulkanPrecision precision)
    : capabilities_{file.format().network_format().input(),
                    file.format().network_format().output(),
                    file.format().network_format().moves_left()},
      fp32_(precision == VulkanPrecision::kFp32) {
  const auto& network_format = file.format().network_format();
  attn_policy_ =
      network_format.policy() == pblczero::NetworkFormat::POLICY_ATTENTION;
  conv_policy_ =
      network_format.policy() == pblczero::NetworkFormat::POLICY_CONVOLUTION;
  dense_policy_ =
      network_format.policy() == pblczero::NetworkFormat::POLICY_CLASSICAL;
  attention_body_ =
      network_format.network() ==
          pblczero::NetworkFormat::NETWORK_ATTENTIONBODY_WITH_HEADFORMAT ||
      network_format.network() ==
          pblczero::NetworkFormat::NETWORK_ATTENTIONBODY_WITH_MULTIHEADFORMAT;
  pe_dense_ =
      network_format.input_embedding() ==
      pblczero::NetworkFormat::INPUT_EMBEDDING_PE_DENSE;
  // Read every option unconditionally with its exact type before any GPU work.
  const int gpu_id = options.GetOrDefault<int>("gpu", 0);
  if (gpu_id < 0) {
    throw Exception("Invalid GPU Id: " + std::to_string(gpu_id));
  }
  const int max_batch = options.GetOrDefault<int>("max_batch", 256);
  if (max_batch <= 0) {
    throw Exception("max_batch must be positive.");
  }
  const int min_batch = options.GetOrDefault<int>("min_batch", 1);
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
    static_cast<void>(options.Get<bool>("res_block_fusing"));
  } else if (options.Exists<std::string>("res_block_fusing")) {
    static_cast<void>(options.Get<std::string>("res_block_fusing"));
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
  static_cast<void>(options.GetOrDefault<bool>("debug_dump", false));

  max_batch_size_ = max_batch;
  min_batch_size_ = min_batch;
  opt_batch_size_ = std::clamp(opt_batch, min_batch_size_, max_batch_size_);
  timeout_ns_ = timeout_ns;
  debug_checks_ = debug_checks;
  replay_cache_ = replay_cache;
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
  if (!attention_body_ && policy_head != "vanilla") {
    throw Exception("Policy head '" + policy_head +
                    "' is not supported by the Vulkan backend yet.");
  }
  if (!weights.value_heads.contains(value_head)) {
    throw Exception("The value head you specified '" + value_head +
                    "' does not exist in this net.");
  }
  if (!attention_body_ && value_head != "winner") {
    throw Exception("Value head '" + value_head +
                    "' is not supported by the Vulkan backend yet.");
  }
  const bool has_moves_left_weights =
      file.format().network_format().moves_left() ==
      pblczero::NetworkFormat::MOVES_LEFT_V1;
  const bool require_se =
      network_format.network() ==
      pblczero::NetworkFormat::NETWORK_SE_WITH_HEADFORMAT;
  const bool multihead =
      network_format.network() ==
      pblczero::NetworkFormat::NETWORK_ATTENTIONBODY_WITH_MULTIHEADFORMAT;
  const WeightFormatFlags validate_flags{wdl_, has_moves_left_weights,
                                         conv_policy_, require_se, fp32_};
  const WeightFormatFlags prepare_flags{wdl_, moves_left_, conv_policy_,
                                        require_se, fp32_};
  const AttentionBodyFormatFlags attn_body_validate_flags{
      pe_dense_, multihead, wdl_, has_moves_left_weights,
      policy_head, value_head, fp32_};
  const AttentionBodyFormatFlags attn_body_prepare_flags{
      pe_dense_, multihead, wdl_, moves_left_, policy_head, value_head, fp32_};
  if (attention_body_) {
    ValidateFoldedAttentionBodyWeights(weights, attn_body_validate_flags);
  } else if (attn_policy_) {
    ValidateFoldedConvAttentionWeights(weights, validate_flags);
  } else {
    ValidateFoldedConvWeights(weights, validate_flags);
  }

  const auto mish_net = file.format().network_format().default_activation() ==
                        pblczero::NetworkFormat::DEFAULT_ACTIVATION_MISH;
  const ActivationFunction default_activation =
      mish_net ? ACTIVATION_MISH : ACTIVATION_RELU;
  const ActivationFunction ffn_activation =
      attention_body_
          ? ResolveProtoActivation(network_format.ffn_activation(),
                                   default_activation)
          : ACTIVATION_RELU_2;
  const ActivationFunction smolgen_activation =
      attention_body_
          ? ResolveProtoActivation(network_format.smolgen_activation(),
                                   default_activation)
          : ACTIVATION_SWISH;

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
    // Auto default: native FP16 fast paths (SLM/subgroup GEMM, Winograd
    // F(4x4,3x3), attention body) prefer SG=16 (or SG=32) for subgroup-shuffle
    // register blocking; fallback direct-conv / FP32 prefers SG=8.
    const bool prefer_sg16 =
        !fp32_ && (attention_body_ || context_->HasNativeFp16());
    const std::array<uint32_t, 3> candidates =
        prefer_sg16 ? std::array<uint32_t, 3>{16u, 32u, 8u}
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
  const bool use_slm_gemm = !fp32_ && context_->HasNativeFp16();
  use_winograd_ = !fp32_ && !attention_body_ && use_slm_gemm;
  const uint64_t max_range = context_->MaxArenaRange();

  ConvWeightBlob blob;
  ConvAttentionWeightBlob conv_attn_blob;
  AttentionBodyWeightBlob attn_body_blob;
  uint64_t weight_bytes = 0;
  const std::vector<std::byte>* weight_data = nullptr;
  int channels = 0;
  int value_channels = 0;
  int moves_channels = 0;
  int hidden_value = 0;
  int hidden_moves = 0;
  uint32_t se_hidden = 0;
  int policy_channels = 0;
  int policy_dense_outputs = 0;
  int policy_embedding = 0;
  int policy_d_model = 0;
  int policy_encoder_heads = 0;
  int policy_encoder_depth = 0;
  int policy_encoder_d_model = 0;
  int policy_encoder_dff = 0;
  int preproc_channels = 64;
  int emb_ffn_dff = 0;
  bool has_input_gating = true;
  int encoder_heads = 0;
  int encoder_depth = 0;
  int encoder_d_model = 0;
  int encoder_dff = 0;
  int smolgen_compress = 0;
  int smolgen_hidden = 0;
  int smolgen_outputs = 0;
  if (attention_body_) {
    attn_body_blob = PrepareAttentionBodyWeights(weights, max_range, context_->ArenaAlignment(),
                               use_slm_gemm, attn_body_prepare_flags);
    attn_body_weights_ = attn_body_blob.tensors;
    weight_bytes = attn_body_blob.bytes_used;
    weight_data = &attn_body_blob.bytes;
    preproc_channels = static_cast<int>(attn_body_blob.preproc_channels);
    emb_ffn_dff = static_cast<int>(attn_body_blob.emb_ffn_dff);
    has_input_gating = attn_body_blob.has_input_gating;
    channels = static_cast<int>(attn_body_blob.embedding_channels);
    value_channels = static_cast<int>(attn_body_blob.value_channels);
    moves_channels = static_cast<int>(attn_body_blob.moves_channels);
    hidden_value = static_cast<int>(attn_body_blob.hidden_value_channels);
    hidden_moves = static_cast<int>(attn_body_blob.hidden_moves_channels);
    policy_embedding = static_cast<int>(attn_body_blob.policy_embedding_channels);
    policy_d_model = static_cast<int>(attn_body_blob.policy_d_model);
    encoder_heads = static_cast<int>(attn_body_blob.encoder_heads);
    encoder_depth = static_cast<int>(attn_body_blob.encoder_depth);
    encoder_d_model = static_cast<int>(attn_body_blob.encoder_d_model);
    encoder_dff = static_cast<int>(attn_body_blob.encoder_dff);
    smolgen_compress = static_cast<int>(attn_body_blob.smolgen_compress);
    smolgen_hidden = static_cast<int>(attn_body_blob.smolgen_hidden);
    smolgen_outputs = static_cast<int>(attn_body_blob.smolgen_outputs);
    if (channels <= 0 || encoder_heads <= 0 || encoder_depth <= 0 ||
        encoder_d_model <= 0 || encoder_dff <= 0 || value_channels <= 0 ||
        hidden_value <= 0 || policy_embedding <= 0 || policy_d_model <= 0 ||
        smolgen_compress <= 0 || smolgen_hidden <= 0 || smolgen_outputs <= 0 ||
        (moves_left_ && (moves_channels <= 0 || hidden_moves <= 0)) ||
        (pe_dense_ && (preproc_channels <= 0 || emb_ffn_dff <= 0)) ||
        attn_body_weights_.encoder.empty()) {
      throw Exception("Unsupported Vulkan attention-body dimensions.");
    }
  } else if (attn_policy_) {
    conv_attn_blob = PrepareConvAttentionWeights(weights, max_range, context_->ArenaAlignment(),
                                 use_slm_gemm, use_winograd_, prepare_flags);
    conv_attn_weights_ = conv_attn_blob.tensors;
    weight_bytes = conv_attn_blob.bytes_used;
    weight_data = &conv_attn_blob.bytes;
    channels = static_cast<int>(conv_attn_blob.residual_channels);
    policy_embedding = static_cast<int>(conv_attn_blob.policy_embedding_channels);
    policy_d_model = static_cast<int>(conv_attn_blob.policy_d_model);
    policy_encoder_heads = static_cast<int>(conv_attn_blob.policy_encoder_heads);
    policy_encoder_depth = static_cast<int>(conv_attn_blob.policy_encoder_depth);
    policy_encoder_d_model = static_cast<int>(conv_attn_blob.policy_encoder_d_model);
    policy_encoder_dff = static_cast<int>(conv_attn_blob.policy_encoder_dff);
    value_channels = static_cast<int>(conv_attn_blob.value_channels);
    moves_channels = static_cast<int>(conv_attn_blob.moves_channels);
    hidden_value = static_cast<int>(conv_attn_blob.hidden_value_channels);
    hidden_moves = static_cast<int>(conv_attn_blob.hidden_moves_channels);
    se_hidden = conv_attn_blob.se_hidden;
    if (channels <= 0 || policy_embedding <= 0 || policy_d_model <= 0 ||
        value_channels <= 0 || hidden_value <= 0 ||
        (moves_left_ && (moves_channels <= 0 || hidden_moves <= 0))) {
      throw Exception("Unsupported Vulkan attention-policy dimensions.");
    }
    if (!conv_attn_weights_.policy_encoder.empty() &&
        (policy_encoder_heads <= 0 || policy_encoder_depth <= 0 ||
         policy_encoder_d_model <= 0 || policy_encoder_dff <= 0)) {
      throw Exception("Unsupported Vulkan policy encoder dimensions.");
    }
  } else {
    blob = PrepareConvWeights(weights, max_range, context_->ArenaAlignment(),
                             use_slm_gemm, use_winograd_, prepare_flags);
    conv_weights_ = blob.tensors;
    weight_bytes = blob.bytes_used;
    weight_data = &blob.bytes;
    channels = static_cast<int>(blob.residual_channels);
    value_channels = static_cast<int>(blob.value_channels);
    moves_channels = static_cast<int>(blob.moves_channels);
    hidden_value = static_cast<int>(blob.hidden_value_channels);
    hidden_moves = static_cast<int>(blob.hidden_moves_channels);
    se_hidden = blob.se_hidden;
    policy_channels = static_cast<int>(blob.policy_channels);
    policy_dense_outputs = static_cast<int>(blob.policy_dense_outputs);
    if (channels <= 0 || policy_channels <= 0 || value_channels <= 0 ||
        hidden_value <= 0 || (dense_policy_ && policy_dense_outputs <= 0) ||
        (moves_left_ && (moves_channels <= 0 || hidden_moves <= 0))) {
      throw Exception("Unsupported Vulkan convolution/classical dimensions.");
    }
  }
  const bool use_fused_attn = !fp32_ && attention_body_ && use_slm_gemm &&
                              subgroup_size_ == 16u && encoder_depth == 32;
  bool any_se_blocks = false;
  bool any_non_se_blocks = false;
  if (!attention_body_) {
    const auto& residual_weights =
        attn_policy_ ? conv_attn_weights_.residual : conv_weights_.residual;
    for (const auto& rw : residual_weights) {
      if (rw.has_se) {
        any_se_blocks = true;
      } else {
        any_non_se_blocks = true;
      }
    }
  }

  // Preflight every kernel used by the net before allocating buffers.
  std::vector<KernelId> kernels;
  if (fp32_) {
    if (attention_body_) {
      kernels = {KernelId::kExpandPlanes,
                 KernelId::kInputPreprocessAttnF32,
                 KernelId::kInputGatingF32,
                 KernelId::kLayernormF32,
                 KernelId::kPolicyAttnQkF32,
                 KernelId::kPromotionLogitsF32,
                 KernelId::kPolicyMap,
                 KernelId::kHeadsWdlMlhF32,
                 KernelId::kAttnQkSoftmaxF32,
                 KernelId::kAttnAvF32,
                 KernelId::kGemmF32Tiled};
    } else {
      kernels = {KernelId::kExpandPlanes, KernelId::kConv3x3DirectF32,
                 KernelId::kPolicyMap, KernelId::kHeadsWdlMlhF32,
                 KernelId::kGemmF32Tiled};
      if (any_se_blocks) kernels.push_back(KernelId::kSeUnitF32);
      if (any_non_se_blocks) kernels.push_back(KernelId::kResidualActF32);
      if (attn_policy_) {
        kernels.push_back(KernelId::kPolicyAttnQkF32);
        kernels.push_back(KernelId::kPromotionLogitsF32);
        if (!conv_attn_weights_.policy_encoder.empty()) {
          kernels.push_back(KernelId::kLayernormF32);
          kernels.push_back(KernelId::kAttnQkSoftmaxF32);
          kernels.push_back(KernelId::kAttnAvF32);
        }
      }
    }
  } else if (attention_body_) {
    kernels = {
        KernelId::kExpandPlanes,
        KernelId::kInputPreprocessAttn,
        KernelId::kInputGating,
        use_slm_gemm ? KernelId::kLayernormF16 : KernelId::kLayernorm,
        use_slm_gemm ? KernelId::kPolicyAttnQkF16 : KernelId::kPolicyAttnQk,
        KernelId::kPromotionLogits,
        KernelId::kPolicyMap,
        KernelId::kHeadsWdlMlh};
    if (use_fused_attn) {
      kernels.push_back(KernelId::kAttnFused);
    } else {
      kernels.push_back(KernelId::kAttnQkSoftmax);
      kernels.push_back(KernelId::kAttnAv);
    }
  } else if (use_winograd_) {
    kernels = {KernelId::kExpandPlanes, KernelId::kWinogradInput,
               KernelId::kWinogradOutIn, KernelId::kPolicyMap,
               KernelId::kHeadsWdlMlh};
    if (any_se_blocks) {
      const bool fused_se_128 =
          channels == 128 && se_hidden > 0 &&
          se_hidden <= static_cast<uint32_t>(kMaxWinogradFusedSeHidden);
      const bool fused_se_192 =
          channels == 192 && se_hidden > 0 &&
          se_hidden <= static_cast<uint32_t>(kMaxWinogradFusedSeHidden);
      if (fused_se_128) {
        kernels.push_back(KernelId::kWinogradOutSe128);
      } else if (fused_se_192) {
        kernels.push_back(KernelId::kWinogradOutSe192);
      } else {
        kernels.push_back(KernelId::kWinogradOutGap);
        kernels.push_back(KernelId::kSeFc);
        kernels.push_back(KernelId::kSeApplyWinoIn);
      }
    }
    if (attn_policy_) {
      kernels.push_back(use_slm_gemm ? KernelId::kPolicyAttnQkF16
                                     : KernelId::kPolicyAttnQk);
      kernels.push_back(KernelId::kPromotionLogits);
      if (!conv_attn_weights_.policy_encoder.empty()) {
        kernels.push_back(use_slm_gemm ? KernelId::kLayernormF16
                                       : KernelId::kLayernorm);
        kernels.push_back(KernelId::kAttnQkSoftmax);
        kernels.push_back(KernelId::kAttnAv);
      }
    }
  } else {
    kernels = {KernelId::kExpandPlanes, KernelId::kConv3x3Direct,
               KernelId::kPolicyMap, KernelId::kHeadsWdlMlh};
    if (any_se_blocks) kernels.push_back(KernelId::kSeUnit);
    if (any_non_se_blocks) kernels.push_back(KernelId::kResidualAct);
    if (attn_policy_) {
      kernels.push_back(KernelId::kPolicyAttnQk);
      kernels.push_back(KernelId::kPromotionLogits);
      if (!conv_attn_weights_.policy_encoder.empty()) {
        kernels.push_back(KernelId::kLayernorm);
        kernels.push_back(KernelId::kAttnQkSoftmax);
        kernels.push_back(KernelId::kAttnAv);
      }
    }
  }
  if (!fp32_) {
    if (use_slm_gemm) {
      kernels.push_back(KernelId::kGemmF16Slm);
      if (use_winograd_) kernels.push_back(KernelId::kGemmF16SlmWino);
      kernels.push_back(KernelId::kGemmF16SlmSmall);
      kernels.push_back(KernelId::kGemmF16TinyM);
    } else {
      kernels.push_back(KernelId::kGemmF16Tiled);
    }
  }
  for (KernelId kernel : kernels) {
    context_->ValidateKernel(kernel, required_subgroup_size_);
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
  const uint64_t elem_bytes = fp32_ ? sizeof(float) : sizeof(uint16_t);
  const auto row_bytes = [&tokens, elem_bytes](uint64_t rows_per_board,
                                               uint64_t channels) {
    return CheckedMul(CheckedMul(CheckedMul(tokens, rows_per_board), channels),
                      elem_bytes);
  };
  if (attention_body_) {
    const uint64_t prob_bytes =
        CheckedMul(CheckedMul(CheckedMul(batch, encoder_heads), 64),
                   CheckedMul(64, elem_bytes));
    const uint64_t smolgen_bytes =
        CheckedMul(CheckedMul(batch, static_cast<uint64_t>(smolgen_outputs)),
                   elem_bytes);
    const uint64_t smol_compress_bytes =
        CheckedMul(CheckedMul(tokens, static_cast<uint64_t>(smolgen_compress)),
                   elem_bytes);
    const uint64_t smol_hidden_bytes =
        CheckedMul(CheckedMul(batch, static_cast<uint64_t>(smolgen_hidden)),
                   elem_bytes);
    transformer_planes_ = plan(CheckedMul(tokens, CheckedMul(112, sizeof(float))));
    if (pe_dense_) {
      pos_encoding_dense_ =
          plan(row_bytes(1, static_cast<uint64_t>(preproc_channels)));
    }
    embed_input_ = plan(
        row_bytes(1, static_cast<uint64_t>(112 + preproc_channels)));
    encoder_state_ = plan(row_bytes(1, static_cast<uint64_t>(channels)));
    encoder_residual_ = plan(row_bytes(1, static_cast<uint64_t>(channels)));
    encoder_scratch_ = plan(row_bytes(
        1, static_cast<uint64_t>(
               std::max({encoder_dff, emb_ffn_dff, channels}))));
    const int max_work2_channels =
        std::max({channels, encoder_d_model, value_channels, moves_channels});
    encoder_scratch2_ = plan(row_bytes(1, static_cast<uint64_t>(max_work2_channels)));
    encoder_qkv_ = plan(
        row_bytes(1, CheckedMul(3, static_cast<uint64_t>(encoder_d_model))));
    if (!use_fused_attn) {
      encoder_probs_ = plan(prob_bytes);
    }
    smolgen_bias_ = plan(prob_bytes);
    smolgen_scratch_a_ =
        plan(std::max({smol_compress_bytes, smol_hidden_bytes, smolgen_bytes}));
    smolgen_scratch_b_ = plan(std::max(smol_hidden_bytes, smolgen_bytes));
    value_hidden_ =
        plan(CheckedMul(CheckedMul(batch, static_cast<uint64_t>(hidden_value)),
                        elem_bytes));
    if (moves_left_) {
      moves_hidden_ = plan(
          CheckedMul(CheckedMul(batch, static_cast<uint64_t>(hidden_moves)),
                     elem_bytes));
    }
    policy_embed_ = plan(row_bytes(1, static_cast<uint64_t>(policy_embedding)));
    policy_qk_ = plan(
        row_bytes(1, CheckedMul(2, static_cast<uint64_t>(policy_d_model))));
    policy_logits_ =
        plan(CheckedMul(CheckedMul(batch, 64 * 64 + 8 * 24), sizeof(float)));
  } else {
    const uint64_t scratch_channels =
        std::max({channels, value_channels, moves_channels,
                  attn_policy_ ? 0 : policy_channels});
    const uint64_t state_bytes =
        row_bytes(1, static_cast<uint64_t>(scratch_channels));
    const uint64_t hidden_bytes = CheckedMul(
        CheckedMul(batch,
                   static_cast<uint64_t>(std::max(hidden_value, hidden_moves))),
        elem_bytes);
    const uint64_t buf_bytes = std::max(state_bytes, hidden_bytes);
    input_planes_ = plan(row_bytes(1, 112));
    res_ping_ = plan(buf_bytes);
    res_pong_ = plan(buf_bytes);
    res_scratch_ = plan(buf_bytes);
    if (use_winograd_) {
      // Winograd buffers must fit the input convolution's 112-channel input
      // transform as well as the widest residual/policy convolution output
      // (policy_channels can exceed the residual width).
      const uint64_t wino_channels =
          std::max({uint64_t{112}, static_cast<uint64_t>(channels),
                    static_cast<uint64_t>(conv_policy_ ? policy_channels : 0)});
      const uint64_t wino_bytes =
          CheckedMul(CheckedMul(36u, CheckedMul(batch, 4u)),
                     CheckedMul(wino_channels, sizeof(uint16_t)));
      wino_v_ = plan(wino_bytes);
      wino_m_ = plan(wino_bytes);
      const bool fused_se_block =
          (channels == 128 || channels == 192) && se_hidden > 0 &&
          se_hidden <= static_cast<uint32_t>(kMaxWinogradFusedSeHidden);
      if (any_se_blocks && !fused_se_block) {
        se_global_avg_ = plan(CheckedMul(
            CheckedMul(batch, static_cast<uint64_t>(channels)), sizeof(float)));
        se_scale_bias_ = plan(CheckedMul(
            CheckedMul(batch, CheckedMul(2u, static_cast<uint64_t>(channels))),
            sizeof(float)));
      }
    }
    if (dense_policy_) {
      policy_logits_ = plan(CheckedMul(
          CheckedMul(batch, static_cast<uint64_t>(policy_dense_outputs)),
          sizeof(float)));
    }
    if (attn_policy_) {
      policy_embed_ =
          plan(row_bytes(1, static_cast<uint64_t>(policy_embedding)));
      policy_qk_ = plan(
          row_bytes(1, CheckedMul(2, static_cast<uint64_t>(policy_d_model))));
      policy_logits_ =
          plan(CheckedMul(CheckedMul(batch, 64 * 64 + 8 * 24), sizeof(float)));
      if (!conv_attn_weights_.policy_encoder.empty()) {
        policy_encoder_residual_ =
            plan(row_bytes(1, static_cast<uint64_t>(policy_embedding)));
        const uint64_t work_channels = static_cast<uint64_t>(
            std::max(policy_embedding, policy_encoder_dff));
        policy_encoder_scratch_ = plan(row_bytes(1, work_channels));
        const uint64_t work2_channels = static_cast<uint64_t>(
            std::max(policy_embedding, policy_encoder_d_model));
        policy_encoder_scratch2_ = plan(row_bytes(1, work2_channels));
        policy_encoder_qkv_ = plan(row_bytes(
            1, CheckedMul(3, static_cast<uint64_t>(policy_encoder_d_model))));
        policy_encoder_probs_ = plan(CheckedMul(
            CheckedMul(batch, static_cast<uint64_t>(policy_encoder_heads)),
            CheckedMul(64 * 64, elem_bytes)));
      }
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
        std::pow(2.0 * static_cast<double>(attn_body_weights_.encoder.size()), -0.25));
    const float encoder_ln_eps = pe_dense_ ? 1e-3f : 1e-6f;
    if (pe_dense_) {
      pe_dense_extract_ =
          std::make_unique<InputPreprocessAttnLayer>(12, 1u, fp32_);
      pe_dense_gemm_ = std::make_unique<GemmLayer>(
          attn_body_weights_.ip_emb_preproc_w, attn_body_weights_.ip_emb_preproc_b, 64 * 12,
          64 * preproc_channels, ACTIVATION_NONE, 0, 0, true, use_slm_gemm,
          false, fp32_);
      input_preprocess_ = std::make_unique<InputPreprocessAttnLayer>(
          112 + preproc_channels, 2u, fp32_);
      input_embed_ = std::make_unique<GemmLayer>(
          attn_body_weights_.ip_emb_w, attn_body_weights_.ip_emb_b, 112 + preproc_channels,
          channels, default_activation, 0, 0, true, use_slm_gemm, false, fp32_);
      input_embed_ln_ = std::make_unique<LayernormLayer>(
          Tensor{}, attn_body_weights_.ip_emb_ln_gamma, attn_body_weights_.ip_emb_ln_beta,
          channels, ACTIVATION_NONE, /*has_skip=*/false, /*has_bias=*/false,
          1e-3f, 1.0f, use_slm_gemm, fp32_);
      if (has_input_gating) {
        input_gating_ = std::make_unique<InputGatingLayer>(channels, fp32_);
      }
      input_embed_ffn1_ = std::make_unique<GemmLayer>(
          attn_body_weights_.ip_emb_ffn1_w, attn_body_weights_.ip_emb_ffn1_b, channels,
          emb_ffn_dff, ffn_activation, 0, 0, true, use_slm_gemm, false, fp32_);
      input_embed_ffn2_ = std::make_unique<GemmLayer>(
          attn_body_weights_.ip_emb_ffn2_w, Tensor{}, emb_ffn_dff, channels,
          ACTIVATION_NONE, 0, 0, false, use_slm_gemm, false, fp32_);
      input_embed_ffn_ln_ = std::make_unique<LayernormLayer>(
          attn_body_weights_.ip_emb_ffn2_b, attn_body_weights_.ip_emb_ffn_ln_gamma,
          attn_body_weights_.ip_emb_ffn_ln_beta, channels, ACTIVATION_NONE,
          /*has_skip=*/true, /*has_bias=*/true, 1e-3f, alpha, use_slm_gemm,
          fp32_);
    } else {
      input_preprocess_ = std::make_unique<InputPreprocessAttnLayer>(176, 0u, fp32_);
      input_embed_ = std::make_unique<GemmLayer>(
          attn_body_weights_.ip_emb_w, attn_body_weights_.ip_emb_b, 176, channels,
          default_activation, 0, 0, true, use_slm_gemm, false, fp32_);
      input_gating_ = std::make_unique<InputGatingLayer>(channels, fp32_);
    }
    encoder_blocks_.reserve(attn_body_weights_.encoder.size());
    for (const EncoderWeightTensors& encoder_weights : attn_body_weights_.encoder) {
      encoder_blocks_.push_back(std::make_unique<EncoderBlockLayer>(
          encoder_weights, attn_body_weights_.smolgen_global_w, channels,
          encoder_heads, encoder_depth, encoder_d_model, encoder_dff,
          smolgen_compress, smolgen_hidden, smolgen_outputs,
          smolgen_activation, ffn_activation, encoder_ln_eps, alpha,
          use_slm_gemm, use_fused_attn, fp32_));
    }
  } else if (use_winograd_) {
    wino_input_conv_ = std::make_unique<WinogradInputConvLayer>(
        attn_policy_ ? conv_attn_weights_.input_w : conv_weights_.input_w,
        attn_policy_ ? conv_attn_weights_.input_b : conv_weights_.input_b, 112, channels,
        default_activation);
    const auto& residual_weights =
        attn_policy_ ? conv_attn_weights_.residual : conv_weights_.residual;
    wino_blocks_.reserve(residual_weights.size());
    for (size_t i = 0; i < residual_weights.size(); ++i) {
      const bool is_last = (i + 1 == residual_weights.size());
      // Conv policy1 consumes V_next from the last block; attention and dense
      // policy heads read NHWC directly and do not need V_next.
      const bool write_v_next = !is_last || conv_policy_;
      wino_blocks_.emplace_back(residual_weights[i], channels,
                                static_cast<int>(se_hidden), default_activation,
                                write_v_next);
    }
  } else {
    input_conv_ = std::make_unique<Conv3x3Layer>(
        attn_policy_ ? conv_attn_weights_.input_w : conv_weights_.input_w,
        attn_policy_ ? conv_attn_weights_.input_b : conv_weights_.input_b, 112, channels,
        default_activation, fp32_);

    const auto& residual_weights =
        attn_policy_ ? conv_attn_weights_.residual : conv_weights_.residual;
    blocks_.reserve(residual_weights.size());
    for (const auto& rw : residual_weights) {
      Conv3x3Layer conv1(rw.conv1_w, rw.conv1_b, channels, channels,
                         default_activation, fp32_);
      Conv3x3Layer conv2(rw.conv2_w, rw.conv2_b, channels, channels,
                         ACTIVATION_NONE, fp32_);
      if (rw.has_se) {
        SeUnitLayer se(rw.se_w1, rw.se_b1, rw.se_w2, rw.se_b2, channels,
                       static_cast<int>(se_hidden), default_activation, false,
                       fp32_);
        blocks_.push_back(
            std::make_unique<ResidualBlockLayer>(conv1, conv2, se));
      } else {
        blocks_.push_back(std::make_unique<ResidualBlockLayer>(
            conv1, conv2, channels, default_activation, fp32_));
      }
    }
  }

  if (attn_policy_) {
    const int dm = policy_d_model;
    const Tensor& policy_embed_w = attention_body_
                                       ? attn_body_weights_.policy_embed_w
                                       : conv_attn_weights_.policy_embed_w;
    const Tensor& policy_embed_b = attention_body_
                                       ? attn_body_weights_.policy_embed_b
                                       : conv_attn_weights_.policy_embed_b;
    const Tensor& policy_q_w =
        attention_body_ ? attn_body_weights_.policy_q_w : conv_attn_weights_.policy_q_w;
    const Tensor& policy_q_b =
        attention_body_ ? attn_body_weights_.policy_q_b : conv_attn_weights_.policy_q_b;
    const Tensor& policy_k_w =
        attention_body_ ? attn_body_weights_.policy_k_w : conv_attn_weights_.policy_k_w;
    const Tensor& policy_k_b =
        attention_body_ ? attn_body_weights_.policy_k_b : conv_attn_weights_.policy_k_b;
    const Tensor& policy_ppo_w =
        attention_body_ ? attn_body_weights_.policy_ppo_w : conv_attn_weights_.policy_ppo_w;
    const Tensor& policy_idx =
        attention_body_ ? attn_body_weights_.policy_idx : conv_attn_weights_.policy_idx;
    GemmLayer embed(policy_embed_w, policy_embed_b, channels, policy_embedding,
                    attention_body_ ? default_activation : ACTIVATION_SELU, 0,
                    0, true, use_slm_gemm, false, fp32_);
    const Tensor& policy_qk_w =
        attention_body_ ? attn_body_weights_.policy_qk_w : conv_attn_weights_.policy_qk_w;
    const Tensor& policy_qk_b =
        attention_body_ ? attn_body_weights_.policy_qk_b : conv_attn_weights_.policy_qk_b;
    const bool fused_qk = !fp32_ && use_slm_gemm && policy_qk_w.bytes != 0;
    PolicyMapLayer map(policy_idx, 64 * 64 + 8 * 24, true);
    if (fused_qk) {
      GemmLayer qk_gemm(policy_qk_w, policy_qk_b, policy_embedding, 2 * dm,
                        ACTIVATION_NONE, 2 * dm, 0, true, use_slm_gemm, false,
                        fp32_);
      attn_policy_head_ = std::make_unique<PolicyAttentionHeadLayer>(
          embed, qk_gemm, qk_gemm, policy_ppo_w, map, dm, use_slm_gemm, true,
          fp32_);
    } else {
      GemmLayer q(policy_q_w, policy_q_b, policy_embedding, dm, ACTIVATION_NONE,
                  2 * dm, 0, true, use_slm_gemm, false, fp32_);
      GemmLayer k(policy_k_w, policy_k_b, policy_embedding, dm, ACTIVATION_NONE,
                  2 * dm, dm, true, use_slm_gemm, false, fp32_);
      attn_policy_head_ = std::make_unique<PolicyAttentionHeadLayer>(
          embed, q, k, policy_ppo_w, map, dm, use_slm_gemm, false, fp32_);
    }
    if (!conv_attn_weights_.policy_encoder.empty()) {
      policy_encoders_.reserve(conv_attn_weights_.policy_encoder.size());
      for (const PolicyEncoderWeightTensors& enc :
           conv_attn_weights_.policy_encoder) {
        policy_encoders_.push_back(std::make_unique<PolicyEncoderBlockLayer>(
            enc, policy_embedding, policy_encoder_heads, policy_encoder_depth,
            policy_encoder_d_model, policy_encoder_dff, ACTIVATION_SELU, 1e-6f,
            1.0f, use_slm_gemm, fp32_));
      }
    }
  } else if (dense_policy_) {
    GemmLayer pol_conv(conv_weights_.policy_w, conv_weights_.policy_b, channels,
                       policy_channels, default_activation, 0, 0, true,
                       use_slm_gemm, false, fp32_);
    GemmLayer pol_fc(conv_weights_.policy_dense_w, conv_weights_.policy_dense_b,
                     policy_channels * 64, policy_dense_outputs,
                     ACTIVATION_NONE, 0, 0, true, use_slm_gemm,
                     /*output_f32=*/true, fp32_);
    PolicyMapLayer policy_map(conv_weights_.policy_idx, policy_dense_outputs,
                              /*input_f32=*/true);
    dense_policy_head_ = std::make_unique<DensePolicyHeadLayer>(
        pol_conv, pol_fc, policy_map);
  } else if (use_winograd_) {
    PolicyMapLayer policy_map(conv_weights_.policy_idx, policy_channels * 64);
    wino_policy_head_ = std::make_unique<WinogradPolicyHeadLayer>(
        conv_weights_.policy1_w, conv_weights_.policy1_b, conv_weights_.policy_w,
        conv_weights_.policy_b, channels, policy_channels, default_activation,
        policy_map);
  } else {
    Conv3x3Layer policy1(conv_weights_.policy1_w, conv_weights_.policy1_b, channels,
                         channels, default_activation, fp32_);
    Conv3x3Layer policy2(conv_weights_.policy_w, conv_weights_.policy_b, channels,
                         policy_channels, ACTIVATION_NONE, fp32_);
    PolicyMapLayer policy_map(conv_weights_.policy_idx, policy_channels * 64,
                              /*input_f32=*/fp32_);
    policy_head_ =
        std::make_unique<PolicyHeadLayer>(policy1, policy2, policy_map);
  }

  const auto pick_head_tensor = [this](Tensor conv, Tensor conv_attn,
                                       Tensor attn_body) -> Tensor {
    if (attention_body_) return attn_body;
    if (attn_policy_) return conv_attn;
    return conv;
  };
  const Tensor value_w = pick_head_tensor(
      conv_weights_.value_w, conv_attn_weights_.value_w, attn_body_weights_.value_w);
  const Tensor value_b = pick_head_tensor(
      conv_weights_.value_b, conv_attn_weights_.value_b, attn_body_weights_.value_b);
  const Tensor ip1_val_w = pick_head_tensor(
      conv_weights_.ip1_val_w, conv_attn_weights_.ip1_val_w, attn_body_weights_.ip1_val_w);
  const Tensor ip1_val_b = pick_head_tensor(
      conv_weights_.ip1_val_b, conv_attn_weights_.ip1_val_b, attn_body_weights_.ip1_val_b);
  const Tensor ip2_val_w = pick_head_tensor(
      conv_weights_.ip2_val_w, conv_attn_weights_.ip2_val_w, attn_body_weights_.ip2_val_w);
  const Tensor ip2_val_b = pick_head_tensor(
      conv_weights_.ip2_val_b, conv_attn_weights_.ip2_val_b, attn_body_weights_.ip2_val_b);
  const Tensor moves_w = pick_head_tensor(
      conv_weights_.moves_w, conv_attn_weights_.moves_w, attn_body_weights_.moves_w);
  const Tensor moves_b = pick_head_tensor(
      conv_weights_.moves_b, conv_attn_weights_.moves_b, attn_body_weights_.moves_b);
  const Tensor ip1_mov_w = pick_head_tensor(
      conv_weights_.ip1_mov_w, conv_attn_weights_.ip1_mov_w, attn_body_weights_.ip1_mov_w);
  const Tensor ip1_mov_b = pick_head_tensor(
      conv_weights_.ip1_mov_b, conv_attn_weights_.ip1_mov_b, attn_body_weights_.ip1_mov_b);
  const Tensor ip2_mov_w = pick_head_tensor(
      conv_weights_.ip2_mov_w, conv_attn_weights_.ip2_mov_w, attn_body_weights_.ip2_mov_w);
  const Tensor ip2_mov_b = pick_head_tensor(
      conv_weights_.ip2_mov_b, conv_attn_weights_.ip2_mov_b, attn_body_weights_.ip2_mov_b);

  GemmLayer value_conv(value_w, value_b, channels, value_channels,
                       default_activation, 0, 0, true, use_slm_gemm, false,
                       fp32_);
  GemmLayer value_fc(ip1_val_w, ip1_val_b, value_channels * 64, hidden_value,
                     default_activation, 0, 0, true, use_slm_gemm, false,
                     fp32_);
  value_head_ = std::make_unique<FcHeadLayer>(value_conv, value_fc);

  if (moves_left_) {
    GemmLayer moves_conv(moves_w, moves_b, channels, moves_channels,
                         default_activation, 0, 0, true, use_slm_gemm, false,
                         fp32_);
    GemmLayer moves_fc(ip1_mov_w, ip1_mov_b, moves_channels * 64, hidden_moves,
                       default_activation, 0, 0, true, use_slm_gemm, false,
                       fp32_);
    moves_head_ = std::make_unique<FcHeadLayer>(moves_conv, moves_fc);
  }

  heads_ = std::make_unique<HeadsLayer>(ip2_val_w, ip2_val_b, ip2_mov_w,
                                        ip2_mov_b, hidden_value,
                                        moves_left_ ? hidden_moves : 0, wdl_,
                                        fp32_);

  const uint32_t fc_head_dispatches =
      (moves_left_ ? 2u : 1u) * FcHeadLayer::kDispatchCount;
  const uint32_t policy_dispatches =
      attn_policy_
          ? PolicyAttentionHeadLayer::kDispatchCount
          : (dense_policy_
                 ? DensePolicyHeadLayer::kDispatchCount
                 : (use_winograd_ ? WinogradPolicyHeadLayer::kDispatchCount
                                  : PolicyHeadLayer::kDispatchCount));
  if (attention_body_) {
    const uint32_t emb_dispatches =
        pe_dense_
            ? (InputPreprocessAttnLayer::kDispatchCount +
               GemmLayer::kDispatchCount +
               InputPreprocessAttnLayer::kDispatchCount +
               GemmLayer::kDispatchCount + LayernormLayer::kDispatchCount +
               (input_gating_ ? InputGatingLayer::kDispatchCount : 0u) +
               2u * GemmLayer::kDispatchCount + LayernormLayer::kDispatchCount)
            : (InputPreprocessAttnLayer::kDispatchCount +
               GemmLayer::kDispatchCount + InputGatingLayer::kDispatchCount);
    dispatch_count_ =
        ExpandPlanesLayer::kDispatchCount + emb_dispatches +
        static_cast<uint32_t>(encoder_blocks_.size()) *
            EncoderBlockLayer::kDispatchCount +
        PolicyAttentionHeadLayer::kDispatchCount + fc_head_dispatches +
        HeadsLayer::kDispatchCount;
  } else if (use_winograd_) {
    dispatch_count_ = ExpandPlanesLayer::kDispatchCount +
                      WinogradInputConvLayer::kDispatchCount +
                      static_cast<uint32_t>(wino_blocks_.size()) *
                          WinogradResidualBlockLayer::kDispatchCount +
                      policy_dispatches +
                      static_cast<uint32_t>(policy_encoders_.size()) *
                          PolicyEncoderBlockLayer::kDispatchCount +
                      fc_head_dispatches + HeadsLayer::kDispatchCount;
  } else {
    dispatch_count_ =
        ExpandPlanesLayer::kDispatchCount + Conv3x3Layer::kDispatchCount +
        static_cast<uint32_t>(blocks_.size()) *
            ResidualBlockLayer::kDispatchCount +
        policy_dispatches +
        static_cast<uint32_t>(policy_encoders_.size()) *
            PolicyEncoderBlockLayer::kDispatchCount +
        fc_head_dispatches + HeadsLayer::kDispatchCount;
  }

  for (uint32_t bindings = 1; bindings <= kMaxDescriptorBindings; ++bindings) {
    pipeline_table_.set_layouts[bindings] =
        context_->GetDescriptorSetLayout(bindings);
    pipeline_table_.layouts[bindings] = context_->GetPipelineLayout(bindings);
  }
  for (KernelId kernel : kernels) {
    pipeline_table_.pipelines[static_cast<size_t>(kernel)] =
        context_->GetPipeline(kernel, required_subgroup_size_);
  }
  if (ReadBoolEnv("LC0_VULKAN_PROFILE") && context_->TimestampValidBits() > 0 &&
      context_->TimestampPeriod() > 0.0f) {
    profile_enabled_ = true;
    profile_pool_ = std::make_unique<QueryPool>(context_->DeviceInfo(),
                                                VK_QUERY_TYPE_TIMESTAMP,
                                                dispatch_count_ * 2 + 16);
  }
}

VulkanNetwork::~VulkanNetwork() {
  if (profile_enabled_ && profile_batches_ > 0) {
    double total_us = 0.0;
    for (double us : profile_us_) total_us += us;
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2);
    oss << "\n=== LC0_VULKAN_PROFILE (" << profile_batches_ << " batches, "
        << profile_positions_ << " pos, GPU sum=" << (total_us / 1000.0)
        << " ms, " << (total_us / static_cast<double>(profile_batches_))
        << " us/batch) ===\n";
    for (size_t i = 0; i < static_cast<size_t>(KernelId::kCount); ++i) {
      if (profile_calls_[i] == 0) continue;
      const double pct =
          total_us > 0.0 ? (100.0 * profile_us_[i] / total_us) : 0.0;
      const double us_per_batch =
          profile_us_[i] / static_cast<double>(profile_batches_);
      const uint64_t calls_per_batch = profile_calls_[i] / profile_batches_;
      oss << "  " << std::left << std::setw(24)
          << GetShaderInfo(static_cast<KernelId>(i)).name << std::right
          << std::setw(5) << calls_per_batch << "x  " << std::setw(9)
          << us_per_batch << " us/batch  (" << std::setw(5) << pct << "%)\n";
    }
    CERR << oss.str();
  }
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
        std::move(free_inputs_outputs_.back());
    free_inputs_outputs_.pop_back();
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
                  transformer_planes_, 0);
    const int tokens =
        static_cast<int>(CheckedMul(static_cast<uint64_t>(batch), 64));
    Tensor enc_cur = encoder_residual_;
    Tensor enc_tmp = encoder_state_;
    if (pe_dense_) {
      pe_dense_extract_->Eval(recorder, arenas, batch, transformer_planes_, transformer_planes_,
                                encoder_scratch_);
      pe_dense_gemm_->Eval(recorder, arenas, batch, encoder_scratch_, pos_encoding_dense_,
                             subgroup_size_);
      input_preprocess_->Eval(recorder, arenas, batch, transformer_planes_, pos_encoding_dense_,
                           embed_input_);
      input_embed_->Eval(recorder, arenas, tokens, embed_input_, encoder_state_, subgroup_size_);
      input_embed_ln_->Eval(recorder, arenas, tokens, encoder_state_, encoder_state_, encoder_residual_,
                       subgroup_size_);
      Tensor emb_in = encoder_residual_;
      Tensor emb_out = encoder_state_;
      if (input_gating_ != nullptr) {
        input_gating_->Eval(recorder, arenas, batch, encoder_residual_, attn_body_weights_.gate_mult,
                         attn_body_weights_.gate_add, encoder_state_);
        emb_in = encoder_state_;
        emb_out = encoder_residual_;
      }
      input_embed_ffn1_->Eval(recorder, arenas, tokens, emb_in, encoder_scratch_,
                         subgroup_size_);
      input_embed_ffn2_->Eval(recorder, arenas, tokens, encoder_scratch_, encoder_scratch2_,
                         subgroup_size_);
      input_embed_ffn_ln_->Eval(recorder, arenas, tokens, encoder_scratch2_, emb_in, emb_out,
                           subgroup_size_);
      enc_cur = emb_out;
      enc_tmp = emb_in;
    } else {
      input_preprocess_->Eval(recorder, arenas, batch, transformer_planes_,
                           attn_body_weights_.pos_encoding, embed_input_);
      input_embed_->Eval(recorder, arenas, tokens, embed_input_, encoder_state_, subgroup_size_);
      input_gating_->Eval(recorder, arenas, batch, encoder_state_, attn_body_weights_.gate_mult,
                       attn_body_weights_.gate_add, encoder_residual_);
    }
    // Each encoder block reads enc_cur and leaves the new output in enc_cur.
    for (const auto& block : encoder_blocks_) {
      block->Eval(recorder, arenas, batch, enc_cur, enc_tmp, encoder_scratch_,
                  encoder_scratch2_, encoder_qkv_, encoder_probs_, smolgen_bias_, smolgen_scratch_a_,
                  smolgen_scratch_b_, subgroup_size_);
    }
    attn_policy_head_->Eval(recorder, arenas, batch, enc_cur, policy_embed_,
                            policy_qk_, policy_logits_, io->Policy(),
                            subgroup_size_, /*emit_barrier=*/false);
    value_head_->Eval(recorder, arenas, batch, enc_cur, encoder_scratch2_,
                      value_hidden_, subgroup_size_);
    if (moves_left_) {
      moves_head_->Eval(recorder, arenas, batch, enc_cur, encoder_scratch2_,
                        moves_hidden_, subgroup_size_);
    }
    heads_->Eval(recorder, arenas, batch, value_hidden_,
                 moves_left_ ? moves_hidden_ : value_hidden_,
                 io->Value(), io->Moves(), subgroup_size_,
                 /*emit_barrier=*/false);
    return;
  }
  Tensor cur = res_ping_;
  Tensor alt = res_pong_;
  const Tensor third = res_scratch_;
  const auto eval_policy_attention = [&](Tensor residual_input) {
    if (policy_encoders_.empty()) {
      attn_policy_head_->Eval(recorder, arenas, batch, residual_input,
                              policy_embed_, policy_qk_, policy_logits_,
                              io->Policy(), subgroup_size_,
                              /*emit_barrier=*/false);
      return;
    }
    attn_policy_head_->EvalEmbed(recorder, arenas, batch, residual_input,
                                 policy_embed_, subgroup_size_);
    for (const auto& encoder : policy_encoders_) {
      encoder->Eval(recorder, arenas, batch, policy_embed_, policy_encoder_residual_,
                    policy_encoder_scratch_, policy_encoder_scratch2_,
                    policy_encoder_qkv_, policy_encoder_probs_, subgroup_size_);
    }
    attn_policy_head_->EvalAttention(recorder, arenas, batch, policy_embed_,
                                     policy_qk_, policy_logits_, io->Policy(),
                                     subgroup_size_, /*emit_barrier=*/false);
  };
  expand_->Eval(recorder, arenas, batch, io->Masks(), io->InputValues(), input_planes_,
                fp32_ ? 2u : 1u);
  if (use_winograd_) {
    wino_input_conv_->Eval(recorder, arenas, batch, input_planes_, wino_v_, wino_m_, cur);
    for (const auto& block : wino_blocks_) {
      block.Eval(recorder, arenas, batch, cur, alt, wino_v_, wino_m_, se_global_avg_,
                 se_scale_bias_, third);
      std::swap(cur, alt);
    }
    if (attn_policy_) {
      eval_policy_attention(cur);
    } else if (dense_policy_) {
      dense_policy_head_->Eval(recorder, arenas, batch, cur, alt,
                               policy_logits_, io->Policy(), subgroup_size_,
                               /*emit_barrier=*/false);
    } else {
      wino_policy_head_->Eval(recorder, arenas, batch, wino_v_, wino_m_, alt,
                              io->Policy());
    }
  } else {
    input_conv_->Eval(recorder, arenas, batch, input_planes_, cur, subgroup_size_);
    for (const auto& block : blocks_) {
      block->Eval(recorder, arenas, batch, cur, alt, third, subgroup_size_);
      std::swap(cur, alt);
    }
    if (attn_policy_) {
      eval_policy_attention(cur);
    } else if (dense_policy_) {
      dense_policy_head_->Eval(recorder, arenas, batch, cur, alt,
                               policy_logits_, io->Policy(), subgroup_size_,
                               /*emit_barrier=*/false);
    } else {
      policy_head_->Eval(recorder, arenas, batch, cur, alt, third, io->Policy(),
                         subgroup_size_);
    }
  }
  value_head_->Eval(recorder, arenas, batch, cur, alt, third, subgroup_size_);
  // Moves head: conv(cur -> alt), fc(alt -> cur). cur is no longer read by any
  // later dispatch except as HM input to heads.
  if (moves_left_) {
    moves_head_->Eval(recorder, arenas, batch, cur, alt, cur, subgroup_size_);
  }
  heads_->Eval(recorder, arenas, batch, third, moves_left_ ? cur : third,
               io->Value(), io->Moves(), subgroup_size_,
               /*emit_barrier=*/false);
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
  if (batch > batch_size_) {
    io->ZeroPadInputs(batch_size_, batch);
  }
  io->FlushInputs(batch);

  VulkanContext& context = *network_->context_;
  context.EnsureNotPoisoned();
  const bool profiling =
      network_->profile_enabled_ && network_->profile_pool_ != nullptr;

  // Profiling shares one query pool across batches so it runs serialized under
  // lock_. Normal inference records/replays per-slot command buffers lock-free
  // and only serializes queue submission via context.QueueMutex(), enabling
  // true 2-slot CPU/GPU pipelining while the leading ComputeBarrier() keeps
  // shared activations_arena_ strictly ordered on the single compute queue.
  std::unique_lock<std::mutex> profile_lock;
  if (profiling) {
    profile_lock = network_->LockEval();
  }
  io->FenceHandle().Reset();

  VkCommandBuffer command_buffer = VK_NULL_HANDLE;
  uint32_t ts_count = 0;
  if (!profiling && network_->replay_cache_) {
    command_buffer = io->FindCachedCommand(batch);
    if (command_buffer == VK_NULL_HANDLE) {
      InputsOutputs::CachedCommand& cached = io->PrepareCachedCommand();
      cached.cmd.Begin(0);
      CommandRecorder recorder(
          context, cached.cmd.Get(), cached.desc_pool.Get(),
          network_->required_subgroup_size_, &network_->pipeline_table_);
      recorder.ComputeBarrier();
      network_->ForwardEval(recorder, io, batch);
      cached.cmd.End();
      io->CommitCachedCommand(cached, batch);
      command_buffer = cached.cmd.Get();
    }
  } else {
    io->CmdPool().Reset();
    io->DescPool().Reset();
    io->Cmd().Begin(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT);
    CommandRecorder recorder(context, io->Cmd().Get(), io->DescPool().Get(),
                             network_->required_subgroup_size_,
                             &network_->pipeline_table_);
    if (profiling) {
      context.Dispatch().vkCmdResetQueryPool(io->Cmd().Get(),
                                             network_->profile_pool_->Get(), 0,
                                             network_->profile_pool_->Count());
      recorder.EnableTimestamps(network_->profile_pool_->Get(),
                                network_->profile_pool_->Count(),
                                &network_->profile_kernels_);
    }
    recorder.ComputeBarrier();
    network_->ForwardEval(recorder, io, batch);
    io->Cmd().End();
    ts_count = recorder.TimestampCount();
    command_buffer = io->Cmd().Get();
  }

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
  network_->FinishEval(io, batch_size_);
  if (profiling && ts_count > 0) {
    std::vector<uint64_t> timestamps(ts_count, 0);
    const VkResult res = context.Dispatch().vkGetQueryPoolResults(
        context.DeviceHandle(), network_->profile_pool_->Get(), 0, ts_count,
        timestamps.size() * sizeof(uint64_t), timestamps.data(),
        sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    if (res == VK_SUCCESS) {
      const uint32_t bits = context.TimestampValidBits();
      const uint64_t mask =
          (bits >= 64) ? ~uint64_t{0} : ((uint64_t{1} << bits) - 1);
      const double ns_per_tick = static_cast<double>(context.TimestampPeriod());
      for (size_t i = 0; i < network_->profile_kernels_.size(); ++i) {
        const uint64_t t0 = timestamps[2 * i] & mask;
        const uint64_t t1 = timestamps[2 * i + 1] & mask;
        const uint64_t delta = (t1 - t0) & mask;
        const double us = static_cast<double>(delta) * ns_per_tick * 1e-3;
        const size_t idx = static_cast<size_t>(network_->profile_kernels_[i]);
        network_->profile_us_[idx] += us;
        network_->profile_calls_[idx] += 1;
      }
      network_->profile_batches_ += 1;
      network_->profile_positions_ += static_cast<uint64_t>(batch);
    }
  }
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

namespace {

std::unique_ptr<Network> MakeVulkanNetwork(
    const std::optional<WeightsFile>& weights, const OptionsDict& options,
    VulkanPrecision precision) {
  const char* backend_name =
      (precision == VulkanPrecision::kFp32) ? "vulkan-fp32" : "vulkan-fp16";
  if (!weights) {
    throw Exception(std::string("The ") + backend_name +
                    " backend requires a network file.");
  }
  const WeightsFile& file = *weights;
  const auto& nf = file.format().network_format();
  using NetworkFormat = pblczero::NetworkFormat;
  switch (nf.input()) {
    case NetworkFormat::INPUT_CLASSICAL_112_PLANE:
    case NetworkFormat::INPUT_112_WITH_CASTLING_PLANE:
    case NetworkFormat::INPUT_112_WITH_CANONICALIZATION:
    case NetworkFormat::INPUT_112_WITH_CANONICALIZATION_HECTOPLIES:
    case NetworkFormat::INPUT_112_WITH_CANONICALIZATION_HECTOPLIES_ARMAGEDDON:
    case NetworkFormat::INPUT_112_WITH_CANONICALIZATION_V2:
    case NetworkFormat::INPUT_112_WITH_CANONICALIZATION_V2_ARMAGEDDON:
      break;
    default:
      throw Exception("Input format " +
                      NetworkFormat::InputFormat_Name(nf.input()) +
                      " is not supported by the vulkan backend.");
  }
  if (nf.output() != NetworkFormat::OUTPUT_WDL &&
      nf.output() != NetworkFormat::OUTPUT_CLASSICAL) {
    throw Exception("Output format " +
                    NetworkFormat::OutputFormat_Name(nf.output()) +
                    " is not supported by the vulkan backend.");
  }
  const bool attention_body =
      nf.network() == NetworkFormat::NETWORK_ATTENTIONBODY_WITH_HEADFORMAT ||
      nf.network() ==
          NetworkFormat::NETWORK_ATTENTIONBODY_WITH_MULTIHEADFORMAT;
  if (nf.network() != NetworkFormat::NETWORK_SE_WITH_HEADFORMAT &&
      nf.network() != NetworkFormat::NETWORK_CLASSICAL_WITH_HEADFORMAT &&
      !attention_body) {
    throw Exception("Network format " +
                    NetworkFormat::NetworkStructure_Name(nf.network()) +
                    " is not supported by the vulkan backend yet.");
  }
  if (nf.policy() != NetworkFormat::POLICY_CONVOLUTION &&
      nf.policy() != NetworkFormat::POLICY_CLASSICAL &&
      nf.policy() != NetworkFormat::POLICY_ATTENTION) {
    throw Exception("Policy format " +
                    NetworkFormat::PolicyFormat_Name(nf.policy()) +
                    " is not supported by the vulkan backend yet.");
  }
  if (attention_body && nf.policy() != NetworkFormat::POLICY_ATTENTION) {
    throw Exception("Attention-body networks require POLICY_ATTENTION.");
  }
  if (nf.value() != NetworkFormat::VALUE_WDL &&
      nf.value() != NetworkFormat::VALUE_CLASSICAL) {
    throw Exception("Value format " +
                    NetworkFormat::ValueFormat_Name(nf.value()) +
                    " is not supported by the vulkan backend.");
  }
  if (nf.moves_left() != NetworkFormat::MOVES_LEFT_V1 &&
      nf.moves_left() != NetworkFormat::MOVES_LEFT_NONE) {
    throw Exception("Moves left head format " +
                    NetworkFormat::MovesLeftFormat_Name(nf.moves_left()) +
                    " is not supported by the vulkan backend.");
  }
  if (nf.default_activation() != NetworkFormat::DEFAULT_ACTIVATION_RELU &&
      nf.default_activation() != NetworkFormat::DEFAULT_ACTIVATION_MISH) {
    throw Exception(
        "Default activation " +
        NetworkFormat::DefaultActivation_Name(nf.default_activation()) +
        " is not supported by the vulkan backend.");
  }
  if (nf.policy() == NetworkFormat::POLICY_ATTENTION &&
      nf.default_activation() != NetworkFormat::DEFAULT_ACTIVATION_MISH) {
    throw Exception(
        "Attention-policy networks require DEFAULT_ACTIVATION_MISH.");
  }
  if (nf.input_embedding() != NetworkFormat::INPUT_EMBEDDING_NONE &&
      nf.input_embedding() != NetworkFormat::INPUT_EMBEDDING_PE_MAP &&
      nf.input_embedding() != NetworkFormat::INPUT_EMBEDDING_PE_DENSE) {
    throw Exception(
        "Input embedding " +
        NetworkFormat::InputEmbeddingFormat_Name(nf.input_embedding()) +
        " is not supported by the vulkan backend.");
  }
  if (attention_body) {
    if (nf.input_embedding() != NetworkFormat::INPUT_EMBEDDING_PE_MAP &&
        nf.input_embedding() != NetworkFormat::INPUT_EMBEDDING_PE_DENSE) {
      throw Exception(
          "Attention-body networks require INPUT_EMBEDDING_PE_MAP or "
          "INPUT_EMBEDDING_PE_DENSE.");
    }
    const ActivationFunction default_act =
        nf.default_activation() == NetworkFormat::DEFAULT_ACTIVATION_MISH
            ? ACTIVATION_MISH
            : ACTIVATION_RELU;
    static_cast<void>(
        ResolveProtoActivation(nf.ffn_activation(), default_act));
    static_cast<void>(
        ResolveProtoActivation(nf.smolgen_activation(), default_act));
  } else if (nf.input_embedding() != NetworkFormat::INPUT_EMBEDDING_NONE) {
    throw Exception(
        "Input embedding is not supported by the vulkan backend yet.");
  }
  if (file.format().weights_encoding() != pblczero::Format::LINEAR16) {
    throw Exception(
        "Weight encoding is not supported by the vulkan backend yet (LINEAR16 "
        "networks only).");
  }
  const bool fp32 = (precision == VulkanPrecision::kFp32);
  const WeightFormatFlags flags{
      nf.value() == NetworkFormat::VALUE_WDL,
      nf.moves_left() == NetworkFormat::MOVES_LEFT_V1,
      nf.policy() == NetworkFormat::POLICY_CONVOLUTION,
      nf.network() == NetworkFormat::NETWORK_SE_WITH_HEADFORMAT,
      fp32};
  if (attention_body) {
    const AttentionBodyFormatFlags attn_body_flags{
        nf.input_embedding() == NetworkFormat::INPUT_EMBEDDING_PE_DENSE,
        nf.network() ==
            NetworkFormat::NETWORK_ATTENTIONBODY_WITH_MULTIHEADFORMAT,
        nf.value() == NetworkFormat::VALUE_WDL,
        nf.moves_left() == NetworkFormat::MOVES_LEFT_V1,
        options.GetOrDefault<std::string>("policy_head", "vanilla"),
        options.GetOrDefault<std::string>("value_head", "winner"),
        fp32};
    ValidateAttentionBodyWeights(file.weights(), attn_body_flags);
  } else if (nf.policy() == NetworkFormat::POLICY_ATTENTION) {
    ValidateConvAttentionWeights(file.weights(), flags);
  } else {
    ValidateConvWeights(file.weights(), flags);
  }
  return std::make_unique<VulkanNetwork>(file, options, precision);
}

}  // namespace

std::unique_ptr<Network> MakeVulkanNetworkFp16(
    const std::optional<WeightsFile>& weights, const OptionsDict& options) {
  return MakeVulkanNetwork(weights, options, VulkanPrecision::kFp16);
}

std::unique_ptr<Network> MakeVulkanNetworkFp32(
    const std::optional<WeightsFile>& weights, const OptionsDict& options) {
  return MakeVulkanNetwork(weights, options, VulkanPrecision::kFp32);
}

std::unique_ptr<Network> MakeVulkanNetworkAuto(
    const std::optional<WeightsFile>& weights, const OptionsDict& options) {
  if (!weights) {
    throw Exception("The vulkan-auto backend requires a network file.");
  }
  const int gpu_id = options.GetOrDefault<int>("gpu", 0);
  if (gpu_id < 0) {
    throw Exception("Invalid GPU Id: " + std::to_string(gpu_id));
  }
  const bool validation = options.GetOrDefault<bool>("validation", false);
  const bool verbose = options.GetOrDefault<bool>("verbose", false);
  if (VulkanContext::Get(gpu_id, validation, verbose).HasNativeFp16()) {
    CERR << "Switching to [vulkan-fp16]...";
    return MakeVulkanNetworkFp16(weights, options);
  }
  CERR << "Switching to [vulkan-fp32]...";
  return MakeVulkanNetworkFp32(weights, options);
}

}  // namespace vulkan_backend

REGISTER_NETWORK("vulkan-auto", vulkan_backend::MakeVulkanNetworkAuto, 100)
REGISTER_NETWORK("vulkan-fp16", vulkan_backend::MakeVulkanNetworkFp16, 99)
REGISTER_NETWORK("vulkan-fp32", vulkan_backend::MakeVulkanNetworkFp32, 98)

}  // namespace lczero
