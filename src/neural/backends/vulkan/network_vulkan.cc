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

template <typename DataType>
VulkanNetwork<DataType>::VulkanNetwork(const WeightsFile& file,
                                       const OptionsDict& options)
    : capabilities_{file.format().network_format().input(),
                    file.format().network_format().output(),
                    file.format().network_format().moves_left()} {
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
  pe_dense_ = network_format.input_embedding() ==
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
  const bool opt_batch_explicit = options.Exists<int>("opt_batch");
  const int opt_batch = options.GetOrDefault<int>(
      "opt_batch", DefaultOptBatch(max_batch, min_batch));
  if (opt_batch <= 0) {
    throw Exception("opt_batch must be positive.");
  }
  const int sub_batch_opt = options.GetOrDefault<int>("sub_batch", 0);
  if (sub_batch_opt < 0) {
    throw Exception("sub_batch must not be negative.");
  }
  if (sub_batch_opt > 0 && sub_batch_opt < min_batch) {
    throw Exception("sub_batch must not be less than min_batch setting.");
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
  enum class WinogradMode { kAuto, kOn, kOff };
  WinogradMode winograd_mode = WinogradMode::kAuto;
  if (options.Exists<bool>("winograd")) {
    winograd_mode =
        options.Get<bool>("winograd") ? WinogradMode::kOn : WinogradMode::kOff;
  } else if (options.Exists<std::string>("winograd")) {
    const std::string mode = options.Get<std::string>("winograd");
    if (mode == "auto") {
      winograd_mode = WinogradMode::kAuto;
    } else if (mode == "true") {
      winograd_mode = WinogradMode::kOn;
    } else if (mode == "false") {
      winograd_mode = WinogradMode::kOff;
    } else {
      throw Exception("winograd option must be auto, true, or false.");
    }
  } else if (options.Exists<int>("winograd") ||
             options.Exists<float>("winograd")) {
    throw Exception("winograd option must be auto, true, or false.");
  }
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
  const bool require_se = network_format.network() ==
                          pblczero::NetworkFormat::NETWORK_SE_WITH_HEADFORMAT;
  const bool multihead =
      network_format.network() ==
      pblczero::NetworkFormat::NETWORK_ATTENTIONBODY_WITH_MULTIHEADFORMAT;
  const WeightFormatFlags validate_flags{wdl_, has_moves_left_weights,
                                         conv_policy_, require_se};
  const WeightFormatFlags prepare_flags{wdl_, moves_left_, conv_policy_,
                                        require_se};
  const AttentionBodyFormatFlags attn_body_validate_flags{
      pe_dense_,   multihead, wdl_, has_moves_left_weights,
      policy_head, value_head};
  const AttentionBodyFormatFlags attn_body_prepare_flags{
      pe_dense_, multihead, wdl_, moves_left_, policy_head, value_head};
  if (attention_body_) {
    ValidateFoldedAttentionBodyWeights<DataType>(weights,
                                                 attn_body_validate_flags);
  } else if (attn_policy_) {
    ValidateFoldedConvAttentionWeights<DataType>(weights, validate_flags);
  } else {
    ValidateFoldedConvWeights<DataType>(weights, validate_flags);
  }

  const auto mish_net = file.format().network_format().default_activation() ==
                        pblczero::NetworkFormat::DEFAULT_ACTIVATION_MISH;
  const ActivationFunction default_activation =
      mish_net ? ACTIVATION_MISH : ACTIVATION_RELU;
  const ActivationFunction ffn_activation =
      attention_body_ ? ResolveProtoActivation(network_format.ffn_activation(),
                                               default_activation)
                      : ACTIVATION_RELU_2;
  const ActivationFunction smolgen_activation =
      attention_body_
          ? ResolveProtoActivation(network_format.smolgen_activation(),
                                   default_activation)
          : ACTIVATION_SWISH;

  context_ = &VulkanContext::Get(gpu_id, validation, verbose);
  context_->LoadPipelineCache(pipeline_cache);
  if (!context_->HasSubgroupArithmetic()) {
    if (subgroup_size_explicit && subgroup_size != 0) {
      throw Exception(
          "Device does not support subgroup arithmetic; explicit "
          "subgroup_size is unsupported.");
    }
    // Emulated shared-memory reduction kernels (*_nosg) use a fixed 16-lane
    // virtual subgroup (8 groups per 128-thread workgroup).
    subgroup_size_ = 16u;
    required_subgroup_size_ = 0u;
  } else if (subgroup_size_explicit) {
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
    // Auto default: SLM GEMM, Winograd F(4x4,3x3), and attention-body fast
    // paths (both native FP16 and native FP32) prefer SG=16 (then 32, 8);
    // non-native-FP16 baseline fallback prefers SG=8.
    const bool prefer_sg16 =
        kIsFp32<DataType> || attention_body_ || context_->HasNativeFp16();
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
  const bool use_slm_gemm = kIsFp32<DataType> || context_->HasNativeFp16();
  const uint64_t max_range = context_->MaxArenaRange();
  use_winograd_ = false;
  if (!attention_body_) {
    const uint64_t residual_channels = weights.input.biases.size();
    if (winograd_mode == WinogradMode::kOn) {
      if (!use_slm_gemm) {
        throw Exception(
            "winograd=true requires native FP16 or vulkan-fp32 support on the "
            "selected Vulkan device.");
      }
      const uint64_t single_layer_bytes = CheckedMul(
          36u, CheckedMul(CheckedMul(residual_channels, residual_channels),
                          sizeof(DataType)));
      if (single_layer_bytes >= max_range) {
        throw Exception(
            "winograd=true cannot be used because a single 36-tile Winograd "
            "layer exceeds the device maxArenaRange.");
      }
      use_winograd_ = true;
    } else if (winograd_mode == WinogradMode::kAuto && use_slm_gemm) {
      // Enable Winograd F(4x4,3x3) whenever a single 36-tile weight tensor fits
      // within max_range and the total weight footprint fits comfortably within
      // the device's largest device-local memory heap (using multiple
      // <max_range Arena chunks automatically when total Winograd weights
      // exceed max_range, e.g. 512x20 ResNets in native FP32).
      const uint64_t single_layer_bytes = CheckedMul(
          36u, CheckedMul(CheckedMul(residual_channels, residual_channels),
                          sizeof(DataType)));
      const uint64_t conv_layers =
          1u + 2u * static_cast<uint64_t>(weights.residual.size()) +
          (conv_policy_ ? 2u : 0u);
      const uint64_t est_wino_weight_bytes =
          CheckedMul(conv_layers, single_layer_bytes);
      uint64_t max_device_heap = 0;
      const auto& mem_props = context_->DeviceInfo().MemoryProperties();
      for (uint32_t i = 0; i < mem_props.memoryHeapCount; ++i) {
        if ((mem_props.memoryHeaps[i].flags &
             VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0) {
          max_device_heap = std::max<uint64_t>(max_device_heap,
                                               mem_props.memoryHeaps[i].size);
        }
      }
      const uint64_t heap_budget =
          max_device_heap > 0 ? (max_device_heap * 3u) / 4u : max_range;
      use_winograd_ = (single_layer_bytes < max_range) &&
                      (est_wino_weight_bytes <= heap_budget);
    }
    if constexpr (kIsFp32<DataType>) {
      // When an oversized FP32 ResNet falls back to direct 3x3 conv, keep
      // the default opt_batch modest so each submission stays well under the
      // 2 s Windows WDDM TDR window.
      if (!use_winograd_ && !opt_batch_explicit && residual_channels >= 256u) {
        opt_batch_size_ = std::clamp(16, min_batch_size_, max_batch_size_);
      }
    }
  }

  ConvWeightBlob blob;
  ConvAttentionWeightBlob conv_attn_blob;
  AttentionBodyWeightBlob attn_body_blob;
  uint64_t weight_bytes = 0;
  const std::vector<std::byte>* weight_data = nullptr;
  const std::vector<std::vector<std::byte>>* weight_extra_chunks = nullptr;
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
    attn_body_blob = PrepareAttentionBodyWeights<DataType>(
        weights, max_range, context_->ArenaAlignment(), use_slm_gemm,
        attn_body_prepare_flags);
    attn_body_weights_ = attn_body_blob.tensors;
    weight_bytes = attn_body_blob.bytes_used;
    weight_data = &attn_body_blob.bytes;
    weight_extra_chunks = &attn_body_blob.extra_chunks;
    preproc_channels = static_cast<int>(attn_body_blob.preproc_channels);
    emb_ffn_dff = static_cast<int>(attn_body_blob.emb_ffn_dff);
    has_input_gating = attn_body_blob.has_input_gating;
    channels = static_cast<int>(attn_body_blob.embedding_channels);
    value_channels = static_cast<int>(attn_body_blob.value_channels);
    moves_channels = static_cast<int>(attn_body_blob.moves_channels);
    hidden_value = static_cast<int>(attn_body_blob.hidden_value_channels);
    hidden_moves = static_cast<int>(attn_body_blob.hidden_moves_channels);
    policy_embedding =
        static_cast<int>(attn_body_blob.policy_embedding_channels);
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
    conv_attn_blob = PrepareConvAttentionWeights<DataType>(
        weights, max_range, context_->ArenaAlignment(), use_slm_gemm,
        use_winograd_, prepare_flags);
    conv_attn_weights_ = conv_attn_blob.tensors;
    weight_bytes = conv_attn_blob.bytes_used;
    weight_data = &conv_attn_blob.bytes;
    weight_extra_chunks = &conv_attn_blob.extra_chunks;
    channels = static_cast<int>(conv_attn_blob.residual_channels);
    policy_embedding =
        static_cast<int>(conv_attn_blob.policy_embedding_channels);
    policy_d_model = static_cast<int>(conv_attn_blob.policy_d_model);
    policy_encoder_heads =
        static_cast<int>(conv_attn_blob.policy_encoder_heads);
    policy_encoder_depth =
        static_cast<int>(conv_attn_blob.policy_encoder_depth);
    policy_encoder_d_model =
        static_cast<int>(conv_attn_blob.policy_encoder_d_model);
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
    blob = PrepareConvWeights<DataType>(
        weights, max_range, context_->ArenaAlignment(), use_slm_gemm,
        use_winograd_, prepare_flags);
    conv_weights_ = blob.tensors;
    weight_bytes = blob.bytes_used;
    weight_data = &blob.bytes;
    weight_extra_chunks = &blob.extra_chunks;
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
  constexpr KernelId kFusedAttnKernel =
      kIsFp32<DataType> ? KernelId::kAttnFusedF32 : KernelId::kAttnFused;
  const bool use_fused_attn =
      attention_body_ && use_slm_gemm && context_->HasSubgroupArithmetic() &&
      subgroup_size_ == 16u && encoder_depth == 32 &&
      context_->LimitsInfo().properties.maxComputeSharedMemorySize >=
          GetShaderInfo(kFusedAttnKernel).shared_bytes;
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
  constexpr KernelId kInputPreprocess = kIsFp32<DataType>
                                            ? KernelId::kInputPreprocessAttnF32
                                            : KernelId::kInputPreprocessAttn;
  constexpr KernelId kInputGating =
      kIsFp32<DataType> ? KernelId::kInputGatingF32 : KernelId::kInputGating;
  constexpr KernelId kLayernormBase =
      kIsFp32<DataType> ? KernelId::kLayernormF32 : KernelId::kLayernorm;
  constexpr KernelId kLayernormFast =
      kIsFp32<DataType> ? KernelId::kLayernormF32Fast : KernelId::kLayernormF16;
  constexpr KernelId kPolicyAttnBase =
      kIsFp32<DataType> ? KernelId::kPolicyAttnQkF32 : KernelId::kPolicyAttnQk;
  constexpr KernelId kPolicyAttnFast = kIsFp32<DataType>
                                           ? KernelId::kPolicyAttnQkF32Fast
                                           : KernelId::kPolicyAttnQkF16;
  constexpr KernelId kPromoLogits = kIsFp32<DataType>
                                        ? KernelId::kPromotionLogitsF32
                                        : KernelId::kPromotionLogits;
  constexpr KernelId kHeads =
      kIsFp32<DataType> ? KernelId::kHeadsWdlMlhF32 : KernelId::kHeadsWdlMlh;
  constexpr KernelId kAttnQk = kIsFp32<DataType> ? KernelId::kAttnQkSoftmaxF32
                                                 : KernelId::kAttnQkSoftmax;
  constexpr KernelId kAttnAv =
      kIsFp32<DataType> ? KernelId::kAttnAvF32 : KernelId::kAttnAv;
  constexpr KernelId kConv3x3 = kIsFp32<DataType> ? KernelId::kConv3x3DirectF32
                                                  : KernelId::kConv3x3Direct;
  constexpr KernelId kSeUnit =
      kIsFp32<DataType> ? KernelId::kSeUnitF32 : KernelId::kSeUnit;
  constexpr KernelId kResAct =
      kIsFp32<DataType> ? KernelId::kResidualActF32 : KernelId::kResidualAct;
  constexpr KernelId kWinoIn = kIsFp32<DataType> ? KernelId::kWinogradInputF32
                                                 : KernelId::kWinogradInput;
  constexpr KernelId kWinoOutIn = kIsFp32<DataType>
                                      ? KernelId::kWinogradOutInF32
                                      : KernelId::kWinogradOutIn;
  constexpr KernelId kWinoOutGap = kIsFp32<DataType>
                                       ? KernelId::kWinogradOutGapF32
                                       : KernelId::kWinogradOutGap;
  constexpr KernelId kSeFc =
      kIsFp32<DataType> ? KernelId::kSeFcF32 : KernelId::kSeFc;
  constexpr KernelId kSeApplyWino = kIsFp32<DataType>
                                        ? KernelId::kSeApplyWinoInF32
                                        : KernelId::kSeApplyWinoIn;

  const bool fused_winograd_se =
      kIsFp16<DataType> && channels > 0 && channels <= 192 &&
      (channels % 8) == 0 && se_hidden > 0 && (se_hidden % 8) == 0 &&
      se_hidden <= static_cast<uint32_t>(kMaxWinogradFusedSeHidden);

  std::vector<KernelId> kernels;
  if (attention_body_) {
    kernels = {KernelId::kExpandPlanes,
               kInputPreprocess,
               kInputGating,
               use_slm_gemm ? kLayernormFast : kLayernormBase,
               use_slm_gemm ? kPolicyAttnFast : kPolicyAttnBase,
               kPromoLogits,
               KernelId::kPolicyMap,
               kHeads};
    if (use_fused_attn) {
      kernels.push_back(kFusedAttnKernel);
    } else {
      kernels.push_back(kAttnQk);
      kernels.push_back(kAttnAv);
    }
  } else if (use_winograd_) {
    kernels = {KernelId::kExpandPlanes, kWinoIn, kWinoOutIn,
               KernelId::kPolicyMap, kHeads};
    if (any_se_blocks) {
      if (fused_winograd_se) {
        if (channels <= 32) {
          kernels.push_back(KernelId::kWinogradOutSe32);
        } else if (channels <= 128) {
          kernels.push_back(KernelId::kWinogradOutSe128);
        } else {
          kernels.push_back(KernelId::kWinogradOutSe192);
        }
      } else {
        kernels.push_back(kWinoOutGap);
        kernels.push_back(kSeFc);
        kernels.push_back(kSeApplyWino);
      }
    }
    if (attn_policy_) {
      kernels.push_back(use_slm_gemm ? kPolicyAttnFast : kPolicyAttnBase);
      kernels.push_back(kPromoLogits);
      if (!conv_attn_weights_.policy_encoder.empty()) {
        kernels.push_back(use_slm_gemm ? kLayernormFast : kLayernormBase);
        kernels.push_back(kAttnQk);
        kernels.push_back(kAttnAv);
      }
    }
  } else {
    kernels = {KernelId::kExpandPlanes, kConv3x3, KernelId::kPolicyMap, kHeads};
    if (any_se_blocks) kernels.push_back(kSeUnit);
    if (any_non_se_blocks) kernels.push_back(kResAct);
    if (attn_policy_) {
      kernels.push_back(use_slm_gemm ? kPolicyAttnFast : kPolicyAttnBase);
      kernels.push_back(kPromoLogits);
      if (!conv_attn_weights_.policy_encoder.empty()) {
        kernels.push_back(use_slm_gemm ? kLayernormFast : kLayernormBase);
        kernels.push_back(kAttnQk);
        kernels.push_back(kAttnAv);
      }
    }
  }
  if (use_slm_gemm) {
    if constexpr (kIsFp32<DataType>) {
      kernels.push_back(KernelId::kGemmF32Slm);
      kernels.push_back(KernelId::kGemmF32SlmSmall);
      kernels.push_back(KernelId::kGemmF32TinyM);
    } else {
      kernels.push_back(KernelId::kGemmF16Slm);
      if (use_winograd_) {
        kernels.push_back(KernelId::kGemmF16SlmWinoC16);
      }
      kernels.push_back(KernelId::kGemmF16SlmSmall);
      kernels.push_back(KernelId::kGemmF16TinyM);
    }
  } else {
    kernels.push_back(kIsFp32<DataType> ? KernelId::kGemmF32Tiled
                                        : KernelId::kGemmF16Tiled);
  }
  for (KernelId& kernel : kernels) {
    kernel = context_->ResolveKernel(kernel);
    context_->ValidateKernel(kernel, required_subgroup_size_);
  }

  weights_bytes_ = weight_bytes;
  const VkBufferUsageFlags weight_usage =
      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  weights_arena_ = std::make_unique<Arena>(
      *context_, weight_data->size(), weight_usage, Arena::Kind::kDeviceLocal);
  if (weight_extra_chunks != nullptr) {
    for (const auto& chunk : *weight_extra_chunks) {
      weights_arena_->AddChunk(chunk.size(), weight_usage,
                               Arena::Kind::kDeviceLocal);
    }
  }
  bool submitted = false;
  try {
    weights_arena_->UploadChunk(0, weight_data->data(), weight_data->size(),
                                timeout_ns_, &submitted);
    if (weight_extra_chunks != nullptr) {
      for (size_t i = 0; i < weight_extra_chunks->size(); ++i) {
        const auto& chunk = (*weight_extra_chunks)[i];
        weights_arena_->UploadChunk(static_cast<uint32_t>(i + 1), chunk.data(),
                                    chunk.size(), timeout_ns_, &submitted);
      }
    }
  } catch (...) {
    if (submitted) {
      timed_out_->store(true);
      weights_arena_.release();
    }
    throw;
  }

  // Choose the per-submission sub-batch limit so oversized batches on very
  // large networks (e.g. 512x15/512x20 in FP32 on integrated GPUs) split into
  // multiple command buffers instead of exceeding the Windows 2 s TDR window.
  // Activation and I/O arenas are sized for sub_batch_size_, saving VRAM too.
  uint64_t body_work = 0;
  if (attention_body_) {
    const uint64_t channel_count = static_cast<uint64_t>(channels);
    const uint64_t d_model = static_cast<uint64_t>(encoder_d_model);
    const uint64_t dff = static_cast<uint64_t>(encoder_dff);
    const uint64_t per_tok =
        CheckedAdd(CheckedMul(4u, CheckedMul(channel_count, d_model)),
                   CheckedAdd(CheckedMul(2u, CheckedMul(channel_count, dff)),
                              CheckedMul(128u, d_model)));
    body_work = CheckedMul(
        CheckedMul(static_cast<uint64_t>(attn_body_weights_.encoder.size()),
                   64u),
        per_tok);
  } else {
    const uint64_t num_blocks = static_cast<uint64_t>(weights.residual.size());
    const uint64_t factor = use_winograd_ ? 8u : 18u;
    const uint64_t channel_count = static_cast<uint64_t>(channels);
    body_work =
        CheckedMul(CheckedMul(num_blocks, factor),
                   CheckedMul(CheckedMul(channel_count, channel_count), 64u));
  }
  const uint64_t weighted_work =
      CheckedMul(body_work, kIsFp32<DataType> ? 2u : 1u);
  const bool is_discrete_gpu =
      context_->Properties().deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
  if (sub_batch_opt > 0) {
    sub_batch_size_ =
        std::clamp(sub_batch_opt, min_batch_size_, max_batch_size_);
  } else {
    sub_batch_size_ = max_batch_size_;
    if (is_discrete_gpu) {
      if (weighted_work >= 3'500'000'000ULL) {
        sub_batch_size_ = std::min(sub_batch_size_, 128);
      }
    } else {
      if (weighted_work >= 3'500'000'000ULL) {
        sub_batch_size_ = std::min(sub_batch_size_, 48);
      } else if (weighted_work >= 1'800'000'000ULL) {
        sub_batch_size_ = std::min(sub_batch_size_, 96);
      }
    }
    sub_batch_size_ = std::max(sub_batch_size_, min_batch_size_);
  }
  std::vector<Tensor> planned_tensors;
  uint64_t activation_capacity = 0;
  const auto plan_activations = [&](int candidate_batch) {
    planned_tensors.clear();
    const uint64_t batch = static_cast<uint64_t>(candidate_batch);
    const uint64_t tokens = CheckedMul(batch, 64);
    BumpAllocator planner(max_range, context_->ArenaAlignment(), max_range);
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
    constexpr uint64_t elem_bytes = sizeof(DataType);
    const auto row_bytes = [&tokens](uint64_t rows_per_board,
                                     uint64_t row_channels) {
      return CheckedMul(
          CheckedMul(CheckedMul(tokens, rows_per_board), row_channels),
          sizeof(DataType));
    };
    if (attention_body_) {
      const uint64_t prob_bytes =
          CheckedMul(CheckedMul(CheckedMul(batch, encoder_heads), 64),
                     CheckedMul(64, elem_bytes));
      const uint64_t smolgen_bytes = CheckedMul(
          CheckedMul(batch, static_cast<uint64_t>(smolgen_outputs)),
          elem_bytes);
      const uint64_t smol_compress_bytes =
          CheckedMul(CheckedMul(tokens, static_cast<uint64_t>(smolgen_compress)),
                     elem_bytes);
      const uint64_t smol_hidden_bytes = CheckedMul(
          CheckedMul(batch, static_cast<uint64_t>(smolgen_hidden)), elem_bytes);
      transformer_planes_ =
          plan(CheckedMul(tokens, CheckedMul(112, sizeof(float))));
      if (pe_dense_) {
        pos_encoding_dense_ =
            plan(row_bytes(1, static_cast<uint64_t>(preproc_channels)));
      }
      embed_input_ =
          plan(row_bytes(1, static_cast<uint64_t>(112 + preproc_channels)));
      encoder_state_ = plan(row_bytes(1, static_cast<uint64_t>(channels)));
      encoder_residual_ = plan(row_bytes(1, static_cast<uint64_t>(channels)));
      encoder_scratch_ = plan(row_bytes(
          1, static_cast<uint64_t>(
                 std::max({encoder_dff, emb_ffn_dff, channels}))));
      const int max_work2_channels =
          std::max({channels, encoder_d_model, value_channels, moves_channels});
      encoder_scratch2_ =
          plan(row_bytes(1, static_cast<uint64_t>(max_work2_channels)));
      encoder_qkv_ = plan(
          row_bytes(1, CheckedMul(3, static_cast<uint64_t>(encoder_d_model))));
      if (!use_fused_attn) {
        encoder_probs_ = plan(prob_bytes);
      }
      smolgen_bias_ = plan(prob_bytes);
      smolgen_scratch_a_ = plan(
          std::max({smol_compress_bytes, smol_hidden_bytes, smolgen_bytes}));
      smolgen_scratch_b_ = plan(std::max(smol_hidden_bytes, smolgen_bytes));
      value_hidden_ = plan(CheckedMul(
          CheckedMul(batch, static_cast<uint64_t>(hidden_value)), elem_bytes));
      if (moves_left_) {
        moves_hidden_ = plan(CheckedMul(
            CheckedMul(batch, static_cast<uint64_t>(hidden_moves)),
            elem_bytes));
      }
      policy_embed_ =
          plan(row_bytes(1, static_cast<uint64_t>(policy_embedding)));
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
          CheckedMul(batch, static_cast<uint64_t>(
                                std::max(hidden_value, hidden_moves))),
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
        const uint64_t wino_channels = std::max(
            {uint64_t{112}, static_cast<uint64_t>(channels),
             static_cast<uint64_t>(conv_policy_ ? policy_channels : 0)});
        const uint64_t wino_bytes =
            CheckedMul(CheckedMul(36u, CheckedMul(batch, 4u)),
                       CheckedMul(wino_channels, sizeof(DataType)));
        wino_v_ = plan(wino_bytes);
        wino_m_ = plan(wino_bytes);
        if (any_se_blocks && !fused_winograd_se) {
          se_global_avg_ = plan(CheckedMul(
              CheckedMul(batch, static_cast<uint64_t>(channels)),
              sizeof(float)));
          se_scale_bias_ = plan(CheckedMul(
              CheckedMul(batch,
                         CheckedMul(2u, static_cast<uint64_t>(channels))),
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
        policy_logits_ = plan(
            CheckedMul(CheckedMul(batch, 64 * 64 + 8 * 24), sizeof(float)));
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
    activation_capacity = planner.Used();
  };
  if (sub_batch_opt == 0) {
    // Shrink auto sub_batch_size_ when the activation arena would exceed the
    // device's maxArenaRange (e.g. 256 MiB on older Vulkan 1.1 mobile GPUs).
    while (sub_batch_size_ > min_batch_size_) {
      try {
        plan_activations(sub_batch_size_);
        break;
      } catch (const Exception&) {
        sub_batch_size_ = std::max(min_batch_size_, sub_batch_size_ / 2);
      }
    }
  }
  plan_activations(sub_batch_size_);
  if (!opt_batch_explicit) {
    opt_batch_size_ = std::min(opt_batch_size_, sub_batch_size_);
  }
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
    const float alpha = static_cast<float>(std::pow(
        2.0 * static_cast<double>(attn_body_weights_.encoder.size()), -0.25));
    const float encoder_ln_eps = pe_dense_ ? 1e-3f : 1e-6f;
    if (pe_dense_) {
      pe_dense_extract_ =
          std::make_unique<InputPreprocessAttnLayer<DataType>>(12, 1u);
      pe_dense_gemm_ = std::make_unique<GemmLayer<DataType>>(
          attn_body_weights_.ip_emb_preproc_w,
          attn_body_weights_.ip_emb_preproc_b, 64 * 12, 64 * preproc_channels,
          ACTIVATION_NONE, 0, 0, true, use_slm_gemm, false);
      input_preprocess_ = std::make_unique<InputPreprocessAttnLayer<DataType>>(
          112 + preproc_channels, 2u);
      input_embed_ = std::make_unique<GemmLayer<DataType>>(
          attn_body_weights_.ip_emb_w, attn_body_weights_.ip_emb_b,
          112 + preproc_channels, channels, default_activation, 0, 0, true,
          use_slm_gemm, false);
      input_embed_ln_ = std::make_unique<LayernormLayer<DataType>>(
          Tensor{}, attn_body_weights_.ip_emb_ln_gamma,
          attn_body_weights_.ip_emb_ln_beta, channels, ACTIVATION_NONE,
          /*has_skip=*/false, /*has_bias=*/false, 1e-3f, 1.0f, use_slm_gemm);
      if (has_input_gating) {
        input_gating_ = std::make_unique<InputGatingLayer<DataType>>(channels);
      }
      input_embed_ffn1_ = std::make_unique<GemmLayer<DataType>>(
          attn_body_weights_.ip_emb_ffn1_w, attn_body_weights_.ip_emb_ffn1_b,
          channels, emb_ffn_dff, ffn_activation, 0, 0, true, use_slm_gemm,
          false);
      input_embed_ffn2_ = std::make_unique<GemmLayer<DataType>>(
          attn_body_weights_.ip_emb_ffn2_w, Tensor{}, emb_ffn_dff, channels,
          ACTIVATION_NONE, 0, 0, false, use_slm_gemm, false);
      input_embed_ffn_ln_ = std::make_unique<LayernormLayer<DataType>>(
          attn_body_weights_.ip_emb_ffn2_b,
          attn_body_weights_.ip_emb_ffn_ln_gamma,
          attn_body_weights_.ip_emb_ffn_ln_beta, channels, ACTIVATION_NONE,
          /*has_skip=*/true, /*has_bias=*/true, 1e-3f, alpha, use_slm_gemm);
    } else {
      input_preprocess_ =
          std::make_unique<InputPreprocessAttnLayer<DataType>>(176, 0u);
      input_embed_ = std::make_unique<GemmLayer<DataType>>(
          attn_body_weights_.ip_emb_w, attn_body_weights_.ip_emb_b, 176,
          channels, default_activation, 0, 0, true, use_slm_gemm, false);
      input_gating_ = std::make_unique<InputGatingLayer<DataType>>(channels);
    }
    encoder_blocks_.reserve(attn_body_weights_.encoder.size());
    for (const EncoderWeightTensors& encoder_weights :
         attn_body_weights_.encoder) {
      encoder_blocks_.push_back(std::make_unique<EncoderBlockLayer<DataType>>(
          encoder_weights, attn_body_weights_.smolgen_global_w, channels,
          encoder_heads, encoder_depth, encoder_d_model, encoder_dff,
          smolgen_compress, smolgen_hidden, smolgen_outputs, smolgen_activation,
          ffn_activation, encoder_ln_eps, alpha, use_slm_gemm, use_fused_attn));
    }
  } else if (use_winograd_) {
    wino_input_conv_ = std::make_unique<WinogradInputConvLayer<DataType>>(
        attn_policy_ ? conv_attn_weights_.input_w : conv_weights_.input_w,
        attn_policy_ ? conv_attn_weights_.input_b : conv_weights_.input_b, 112,
        channels, default_activation);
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
    input_conv_ = std::make_unique<Conv3x3Layer<DataType>>(
        attn_policy_ ? conv_attn_weights_.input_w : conv_weights_.input_w,
        attn_policy_ ? conv_attn_weights_.input_b : conv_weights_.input_b, 112,
        channels, default_activation);

    const auto& residual_weights =
        attn_policy_ ? conv_attn_weights_.residual : conv_weights_.residual;
    blocks_.reserve(residual_weights.size());
    for (const auto& rw : residual_weights) {
      Conv3x3Layer<DataType> conv1(rw.conv1_w, rw.conv1_b, channels, channels,
                                   default_activation);
      Conv3x3Layer<DataType> conv2(rw.conv2_w, rw.conv2_b, channels, channels,
                                   ACTIVATION_NONE);
      if (rw.has_se) {
        SeUnitLayer<DataType> se(rw.se_w1, rw.se_b1, rw.se_w2, rw.se_b2,
                                 channels, static_cast<int>(se_hidden),
                                 default_activation, false);
        blocks_.push_back(
            std::make_unique<ResidualBlockLayer<DataType>>(conv1, conv2, se));
      } else {
        blocks_.push_back(std::make_unique<ResidualBlockLayer<DataType>>(
            conv1, conv2, channels, default_activation));
      }
    }
  }

  if (attn_policy_) {
    const Tensor& policy_embed_w = attention_body_
                                       ? attn_body_weights_.policy_embed_w
                                       : conv_attn_weights_.policy_embed_w;
    const Tensor& policy_embed_b = attention_body_
                                       ? attn_body_weights_.policy_embed_b
                                       : conv_attn_weights_.policy_embed_b;
    const Tensor& policy_q_w = attention_body_ ? attn_body_weights_.policy_q_w
                                               : conv_attn_weights_.policy_q_w;
    const Tensor& policy_q_b = attention_body_ ? attn_body_weights_.policy_q_b
                                               : conv_attn_weights_.policy_q_b;
    const Tensor& policy_k_w = attention_body_ ? attn_body_weights_.policy_k_w
                                               : conv_attn_weights_.policy_k_w;
    const Tensor& policy_k_b = attention_body_ ? attn_body_weights_.policy_k_b
                                               : conv_attn_weights_.policy_k_b;
    const Tensor& policy_ppo_w = attention_body_
                                     ? attn_body_weights_.policy_ppo_w
                                     : conv_attn_weights_.policy_ppo_w;
    const Tensor& policy_idx = attention_body_ ? attn_body_weights_.policy_idx
                                               : conv_attn_weights_.policy_idx;
    GemmLayer<DataType> embed(
        policy_embed_w, policy_embed_b, channels, policy_embedding,
        attention_body_ ? default_activation : ACTIVATION_SELU, 0, 0, true,
        use_slm_gemm, false);
    const Tensor& policy_qk_w = attention_body_
                                    ? attn_body_weights_.policy_qk_w
                                    : conv_attn_weights_.policy_qk_w;
    const Tensor& policy_qk_b = attention_body_
                                    ? attn_body_weights_.policy_qk_b
                                    : conv_attn_weights_.policy_qk_b;
    const bool fused_qk = use_slm_gemm && policy_qk_w.bytes != 0;
    PolicyMapLayer map(policy_idx, 64 * 64 + 8 * 24, true);
    if (fused_qk) {
      GemmLayer<DataType> qk_gemm(
          policy_qk_w, policy_qk_b, policy_embedding, 2 * policy_d_model,
          ACTIVATION_NONE, 2 * policy_d_model, 0, true, use_slm_gemm, false);
      attn_policy_head_ = std::make_unique<PolicyAttentionHeadLayer<DataType>>(
          embed, qk_gemm, qk_gemm, policy_ppo_w, map, policy_d_model,
          use_slm_gemm, true);
    } else {
      GemmLayer<DataType> q(policy_q_w, policy_q_b, policy_embedding,
                            policy_d_model, ACTIVATION_NONE, 2 * policy_d_model,
                            0, true, use_slm_gemm, false);
      GemmLayer<DataType> k(policy_k_w, policy_k_b, policy_embedding,
                            policy_d_model, ACTIVATION_NONE, 2 * policy_d_model,
                            policy_d_model, true, use_slm_gemm, false);
      attn_policy_head_ = std::make_unique<PolicyAttentionHeadLayer<DataType>>(
          embed, q, k, policy_ppo_w, map, policy_d_model, use_slm_gemm, false);
    }
    if (!conv_attn_weights_.policy_encoder.empty()) {
      policy_encoders_.reserve(conv_attn_weights_.policy_encoder.size());
      for (const PolicyEncoderWeightTensors& enc :
           conv_attn_weights_.policy_encoder) {
        policy_encoders_.push_back(
            std::make_unique<PolicyEncoderBlockLayer<DataType>>(
                enc, policy_embedding, policy_encoder_heads,
                policy_encoder_depth, policy_encoder_d_model,
                policy_encoder_dff, ACTIVATION_SELU, 1e-6f, 1.0f,
                use_slm_gemm));
      }
    }
  } else if (dense_policy_) {
    GemmLayer<DataType> pol_conv(conv_weights_.policy_w, conv_weights_.policy_b,
                                 channels, policy_channels, default_activation,
                                 0, 0, true, use_slm_gemm, false);
    GemmLayer<DataType> pol_fc(conv_weights_.policy_dense_w,
                               conv_weights_.policy_dense_b,
                               policy_channels * 64, policy_dense_outputs,
                               ACTIVATION_NONE, 0, 0, true, use_slm_gemm,
                               /*output_f32=*/true);
    PolicyMapLayer policy_map(conv_weights_.policy_idx, policy_dense_outputs,
                              /*input_f32=*/true);
    dense_policy_head_ = std::make_unique<DensePolicyHeadLayer<DataType>>(
        pol_conv, pol_fc, policy_map);
  } else if (use_winograd_) {
    PolicyMapLayer policy_map(conv_weights_.policy_idx, policy_channels * 64,
                              /*input_f32=*/kIsFp32<DataType>);
    wino_policy_head_ = std::make_unique<WinogradPolicyHeadLayer<DataType>>(
        conv_weights_.policy1_w, conv_weights_.policy1_b,
        conv_weights_.policy_w, conv_weights_.policy_b, channels,
        policy_channels, default_activation, policy_map);
  } else {
    Conv3x3Layer<DataType> policy1(conv_weights_.policy1_w,
                                   conv_weights_.policy1_b, channels, channels,
                                   default_activation);
    Conv3x3Layer<DataType> policy2(conv_weights_.policy_w,
                                   conv_weights_.policy_b, channels,
                                   policy_channels, ACTIVATION_NONE);
    PolicyMapLayer policy_map(conv_weights_.policy_idx, policy_channels * 64,
                              /*input_f32=*/kIsFp32<DataType>);
    policy_head_ = std::make_unique<PolicyHeadLayer<DataType>>(policy1, policy2,
                                                               policy_map);
  }

  const auto pick_head_tensor = [this](Tensor conv, Tensor conv_attn,
                                       Tensor attn_body) -> Tensor {
    if (attention_body_) return attn_body;
    if (attn_policy_) return conv_attn;
    return conv;
  };
  const Tensor value_w =
      pick_head_tensor(conv_weights_.value_w, conv_attn_weights_.value_w,
                       attn_body_weights_.value_w);
  const Tensor value_b =
      pick_head_tensor(conv_weights_.value_b, conv_attn_weights_.value_b,
                       attn_body_weights_.value_b);
  const Tensor ip1_val_w =
      pick_head_tensor(conv_weights_.ip1_val_w, conv_attn_weights_.ip1_val_w,
                       attn_body_weights_.ip1_val_w);
  const Tensor ip1_val_b =
      pick_head_tensor(conv_weights_.ip1_val_b, conv_attn_weights_.ip1_val_b,
                       attn_body_weights_.ip1_val_b);
  const Tensor ip2_val_w =
      pick_head_tensor(conv_weights_.ip2_val_w, conv_attn_weights_.ip2_val_w,
                       attn_body_weights_.ip2_val_w);
  const Tensor ip2_val_b =
      pick_head_tensor(conv_weights_.ip2_val_b, conv_attn_weights_.ip2_val_b,
                       attn_body_weights_.ip2_val_b);
  const Tensor moves_w =
      pick_head_tensor(conv_weights_.moves_w, conv_attn_weights_.moves_w,
                       attn_body_weights_.moves_w);
  const Tensor moves_b =
      pick_head_tensor(conv_weights_.moves_b, conv_attn_weights_.moves_b,
                       attn_body_weights_.moves_b);
  const Tensor ip1_mov_w =
      pick_head_tensor(conv_weights_.ip1_mov_w, conv_attn_weights_.ip1_mov_w,
                       attn_body_weights_.ip1_mov_w);
  const Tensor ip1_mov_b =
      pick_head_tensor(conv_weights_.ip1_mov_b, conv_attn_weights_.ip1_mov_b,
                       attn_body_weights_.ip1_mov_b);
  const Tensor ip2_mov_w =
      pick_head_tensor(conv_weights_.ip2_mov_w, conv_attn_weights_.ip2_mov_w,
                       attn_body_weights_.ip2_mov_w);
  const Tensor ip2_mov_b =
      pick_head_tensor(conv_weights_.ip2_mov_b, conv_attn_weights_.ip2_mov_b,
                       attn_body_weights_.ip2_mov_b);

  GemmLayer<DataType> value_conv(value_w, value_b, channels, value_channels,
                                 default_activation, 0, 0, true, use_slm_gemm,
                                 false);
  GemmLayer<DataType> value_fc(ip1_val_w, ip1_val_b, value_channels * 64,
                               hidden_value, default_activation, 0, 0, true,
                               use_slm_gemm, false);
  value_head_ = std::make_unique<FcHeadLayer<DataType>>(value_conv, value_fc);

  if (moves_left_) {
    GemmLayer<DataType> moves_conv(moves_w, moves_b, channels, moves_channels,
                                   default_activation, 0, 0, true, use_slm_gemm,
                                   false);
    GemmLayer<DataType> moves_fc(ip1_mov_w, ip1_mov_b, moves_channels * 64,
                                 hidden_moves, default_activation, 0, 0, true,
                                 use_slm_gemm, false);
    moves_head_ = std::make_unique<FcHeadLayer<DataType>>(moves_conv, moves_fc);
  }

  heads_ = std::make_unique<HeadsLayer<DataType>>(
      ip2_val_w, ip2_val_b, ip2_mov_w, ip2_mov_b, hidden_value,
      moves_left_ ? hidden_moves : 0, wdl_);

  const uint32_t fc_head_dispatches =
      (moves_left_ ? 2u : 1u) * FcHeadLayer<DataType>::kDispatchCount;
  const uint32_t policy_dispatches =
      attn_policy_
          ? PolicyAttentionHeadLayer<DataType>::kDispatchCount
          : (dense_policy_
                 ? DensePolicyHeadLayer<DataType>::kDispatchCount
                 : (use_winograd_
                        ? WinogradPolicyHeadLayer<DataType>::kDispatchCount
                        : PolicyHeadLayer<DataType>::kDispatchCount));
  if (attention_body_) {
    const uint32_t emb_dispatches =
        pe_dense_ ? (InputPreprocessAttnLayer<DataType>::kDispatchCount +
                     GemmLayer<DataType>::kDispatchCount +
                     InputPreprocessAttnLayer<DataType>::kDispatchCount +
                     GemmLayer<DataType>::kDispatchCount +
                     LayernormLayer<DataType>::kDispatchCount +
                     (input_gating_ ? InputGatingLayer<DataType>::kDispatchCount
                                    : 0u) +
                     2u * GemmLayer<DataType>::kDispatchCount +
                     LayernormLayer<DataType>::kDispatchCount)
                  : (InputPreprocessAttnLayer<DataType>::kDispatchCount +
                     GemmLayer<DataType>::kDispatchCount +
                     InputGatingLayer<DataType>::kDispatchCount);
    dispatch_count_ = ExpandPlanesLayer::kDispatchCount + emb_dispatches +
                      static_cast<uint32_t>(encoder_blocks_.size()) *
                          EncoderBlockLayer<DataType>::kDispatchCount +
                      PolicyAttentionHeadLayer<DataType>::kDispatchCount +
                      fc_head_dispatches + HeadsLayer<DataType>::kDispatchCount;
  } else if (use_winograd_) {
    dispatch_count_ = ExpandPlanesLayer::kDispatchCount +
                      WinogradInputConvLayer<DataType>::kDispatchCount +
                      static_cast<uint32_t>(wino_blocks_.size()) *
                          WinogradResidualBlockLayer<DataType>::kDispatchCount +
                      policy_dispatches +
                      static_cast<uint32_t>(policy_encoders_.size()) *
                          PolicyEncoderBlockLayer<DataType>::kDispatchCount +
                      fc_head_dispatches + HeadsLayer<DataType>::kDispatchCount;
  } else {
    dispatch_count_ = ExpandPlanesLayer::kDispatchCount +
                      Conv3x3Layer<DataType>::kDispatchCount +
                      static_cast<uint32_t>(blocks_.size()) *
                          ResidualBlockLayer<DataType>::kDispatchCount +
                      policy_dispatches +
                      static_cast<uint32_t>(policy_encoders_.size()) *
                          PolicyEncoderBlockLayer<DataType>::kDispatchCount +
                      fc_head_dispatches + HeadsLayer<DataType>::kDispatchCount;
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

template <typename DataType>
VulkanNetwork<DataType>::~VulkanNetwork() {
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

// Diagnostic/test-only helper used by vk_attention_body_test.cc
// (MemoryBudgetAtBatch256) to verify VRAM footprint.
template <typename DataType>
VulkanMemoryBudget VulkanNetwork<DataType>::GetMemoryBudget() const {
  const IoArenaPlan io_plan =
      PlanIoArena(sub_batch_size_, wdl_, context_->MaxArenaRange(),
                  context_->ArenaAlignment());
  VulkanMemoryBudget budget;
  budget.weights_bytes = weights_bytes_;
  budget.activations_bytes = activation_capacity_;
  budget.io_bytes = io_plan.capacity;
  return budget;
}

// lczero::Network interface override (matching CUDA/ONNX/XLA); currently
// exercised by vk_conv_test.cc, vk_conv_attn_test.cc, and
// vk_attention_body_test.cc.
template <typename DataType>
int VulkanNetwork<DataType>::GetPreferredBatchStep() const {
  if (opt_batch_size_ < 7) return 1;
  int preferred_split = 7;
  while (opt_batch_size_ % preferred_split != 0) preferred_split++;
  return preferred_split;
}

template <typename DataType>
std::unique_lock<std::mutex> VulkanNetwork<DataType>::LockEval() {
  return std::unique_lock<std::mutex>{lock_};
}

template <typename DataType>
std::unique_ptr<InputsOutputs> VulkanNetwork<DataType>::GetInputsOutputs() {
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
  return std::make_unique<InputsOutputs>(*context_, sub_batch_size_, wdl_,
                                         dispatch_count_, timeout_ns_,
                                         timed_out_);
}

template <typename DataType>
void VulkanNetwork<DataType>::ReleaseInputsOutputs(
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

template <typename DataType>
std::unique_ptr<NetworkComputation> VulkanNetwork<DataType>::NewComputation() {
  context_->EnsureNotPoisoned();
  return std::make_unique<VulkanNetworkComputation<DataType>>(this, wdl_,
                                                              moves_left_);
}

template <typename DataType>
void VulkanNetwork<DataType>::ForwardEval(CommandRecorder& recorder,
                                          InputsOutputs* io, int batch) {
  const LayerArenas arenas{*weights_arena_, *activations_arena_, io->Io()};
  if (attention_body_) {
    expand_->Eval(recorder, arenas, batch, io->Masks(), io->InputValues(),
                  transformer_planes_, 0);
    const int tokens =
        static_cast<int>(CheckedMul(static_cast<uint64_t>(batch), 64));
    Tensor enc_cur = encoder_residual_;
    Tensor enc_tmp = encoder_state_;
    if (pe_dense_) {
      pe_dense_extract_->Eval(recorder, arenas, batch, transformer_planes_,
                              transformer_planes_, encoder_scratch_);
      pe_dense_gemm_->Eval(recorder, arenas, batch, encoder_scratch_,
                           pos_encoding_dense_, subgroup_size_);
      input_preprocess_->Eval(recorder, arenas, batch, transformer_planes_,
                              pos_encoding_dense_, embed_input_);
      input_embed_->Eval(recorder, arenas, tokens, embed_input_, encoder_state_,
                         subgroup_size_);
      input_embed_ln_->Eval(recorder, arenas, tokens, encoder_state_,
                            encoder_state_, encoder_residual_, subgroup_size_);
      Tensor emb_in = encoder_residual_;
      Tensor emb_out = encoder_state_;
      if (input_gating_ != nullptr) {
        input_gating_->Eval(recorder, arenas, batch, encoder_residual_,
                            attn_body_weights_.gate_mult,
                            attn_body_weights_.gate_add, encoder_state_);
        emb_in = encoder_state_;
        emb_out = encoder_residual_;
      }
      input_embed_ffn1_->Eval(recorder, arenas, tokens, emb_in,
                              encoder_scratch_, subgroup_size_);
      input_embed_ffn2_->Eval(recorder, arenas, tokens, encoder_scratch_,
                              encoder_scratch2_, subgroup_size_);
      input_embed_ffn_ln_->Eval(recorder, arenas, tokens, encoder_scratch2_,
                                emb_in, emb_out, subgroup_size_);
      enc_cur = emb_out;
      enc_tmp = emb_in;
    } else {
      input_preprocess_->Eval(recorder, arenas, batch, transformer_planes_,
                              attn_body_weights_.pos_encoding, embed_input_);
      input_embed_->Eval(recorder, arenas, tokens, embed_input_, encoder_state_,
                         subgroup_size_);
      input_gating_->Eval(recorder, arenas, batch, encoder_state_,
                          attn_body_weights_.gate_mult,
                          attn_body_weights_.gate_add, encoder_residual_);
    }
    // Each encoder block reads enc_cur and leaves the new output in enc_cur.
    for (const auto& block : encoder_blocks_) {
      block->Eval(recorder, arenas, batch, enc_cur, enc_tmp, encoder_scratch_,
                  encoder_scratch2_, encoder_qkv_, encoder_probs_,
                  smolgen_bias_, smolgen_scratch_a_, smolgen_scratch_b_,
                  subgroup_size_);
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
                 moves_left_ ? moves_hidden_ : value_hidden_, io->Value(),
                 io->Moves(), subgroup_size_,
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
      encoder->Eval(recorder, arenas, batch, policy_embed_,
                    policy_encoder_residual_, policy_encoder_scratch_,
                    policy_encoder_scratch2_, policy_encoder_qkv_,
                    policy_encoder_probs_, subgroup_size_);
    }
    attn_policy_head_->EvalAttention(recorder, arenas, batch, policy_embed_,
                                     policy_qk_, policy_logits_, io->Policy(),
                                     subgroup_size_, /*emit_barrier=*/false);
  };
  expand_->Eval(recorder, arenas, batch, io->Masks(), io->InputValues(),
                input_planes_, kIsFp32<DataType> ? 2u : 1u);
  if (use_winograd_) {
    wino_input_conv_->Eval(recorder, arenas, batch, input_planes_, wino_v_,
                           wino_m_, cur);
    for (const auto& block : wino_blocks_) {
      block.Eval(recorder, arenas, batch, cur, alt, wino_v_, wino_m_,
                 se_global_avg_, se_scale_bias_, third);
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
    input_conv_->Eval(recorder, arenas, batch, input_planes_, cur,
                      subgroup_size_);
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

template <typename DataType>
void VulkanNetwork<DataType>::FinishEval(InputsOutputs* io, int batch) {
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

template <typename DataType>
VulkanNetworkComputation<DataType>::VulkanNetworkComputation(
    VulkanNetwork<DataType>* network, bool wdl, bool moves_left)
    : wdl_(wdl), moves_left_(moves_left), network_(network) {
  io_ = network_->GetInputsOutputs();
}

template <typename DataType>
VulkanNetworkComputation<DataType>::~VulkanNetworkComputation() {
  if (network_ != nullptr && io_ != nullptr) {
    if (io_->InFlight()) {
      // ~InputsOutputs waits and leaks on timeout instead of pooling it.
      io_.reset();
    } else {
      network_->ReleaseInputsOutputs(std::move(io_));
    }
  }
}

template <typename DataType>
void VulkanNetworkComputation<DataType>::AddInput(InputPlanes&& input) {
  if (input.size() != static_cast<size_t>(kInputPlanes)) {
    throw Exception("Vulkan backend input must have " +
                    std::to_string(kInputPlanes) + " planes, got " +
                    std::to_string(input.size()) + ".");
  }
  if (batch_size_ >= network_->max_batch_size_) {
    throw Exception("Vulkan backend batch size exceeds max_batch (" +
                    std::to_string(network_->max_batch_size_) + ").");
  }
  if (batch_size_ < io_->MaxBatchSize()) {
    io_->WriteInput(batch_size_, input);
  } else {
    const size_t base = overflow_masks_.size();
    overflow_masks_.resize(base + kInputPlanes);
    overflow_values_.resize(base + kInputPlanes);
    for (int i = 0; i < kInputPlanes; ++i) {
      overflow_masks_[base + i] = input[i].mask;
      overflow_values_[base + i] = input[i].value;
    }
  }
  batch_size_++;
}

template <typename DataType>
void VulkanNetworkComputation<DataType>::ComputeSubBatch(int valid_count) {
  InputsOutputs* io = io_.get();
  if (io->InFlight()) {
    throw Exception("Vulkan backend slot is already in flight.");
  }
  const int batch = std::max(valid_count, network_->min_batch_size_);
  if (batch > valid_count) {
    io->ZeroPadInputs(valid_count, batch);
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
  network_->FinishEval(io, valid_count);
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

template <typename DataType>
void VulkanNetworkComputation<DataType>::ComputeBlocking() {
  if (GetBatchSize() == 0) return;
  const int chunk_cap = io_->MaxBatchSize();
  if (batch_size_ <= chunk_cap) {
    used_staged_outputs_ = false;
    ComputeSubBatch(batch_size_);
    return;
  }

  // Split oversized batches into sequential GPU submissions of <= chunk_cap so
  // no single command buffer risks exceeding the Windows 2 s TDR timeout.
  used_staged_outputs_ = true;
  const int val_stride = wdl_ ? 3 : 1;
  staged_policy_.resize(static_cast<size_t>(batch_size_) * kNumOutputPolicy);
  staged_value_.resize(static_cast<size_t>(batch_size_) * val_stride);
  if (wdl_) staged_wdl_.resize(static_cast<size_t>(batch_size_) * 2);
  if (moves_left_) staged_moves_.resize(static_cast<size_t>(batch_size_));

  const auto copy_outputs = [&](int dst_offset, int count) {
    std::memcpy(staged_policy_.data() +
                    static_cast<size_t>(dst_offset) * kNumOutputPolicy,
                io_->PolicyData(),
                static_cast<size_t>(count) * kNumOutputPolicy * sizeof(float));
    std::memcpy(
        staged_value_.data() + static_cast<size_t>(dst_offset) * val_stride,
        io_->ValueData(),
        static_cast<size_t>(count) * val_stride * sizeof(float));
    if (wdl_) {
      std::memcpy(staged_wdl_.data() + static_cast<size_t>(dst_offset) * 2,
                  io_->WdlSoftmaxData(),
                  static_cast<size_t>(count) * 2 * sizeof(float));
    }
    if (moves_left_) {
      std::memcpy(staged_moves_.data() + static_cast<size_t>(dst_offset),
                  io_->MovesData(), static_cast<size_t>(count) * sizeof(float));
    }
  };

  // Chunk 0 is already written into io_ by AddInput().
  ComputeSubBatch(chunk_cap);
  copy_outputs(0, chunk_cap);

  for (int offset = chunk_cap; offset < batch_size_; offset += chunk_cap) {
    const int count = std::min(chunk_cap, batch_size_ - offset);
    const size_t overflow_base =
        static_cast<size_t>(offset - chunk_cap) * kInputPlanes;
    std::memcpy(io_->MasksData(), overflow_masks_.data() + overflow_base,
                static_cast<size_t>(count) * kInputPlanes * sizeof(uint64_t));
    std::memcpy(io_->ValuesData(), overflow_values_.data() + overflow_base,
                static_cast<size_t>(count) * kInputPlanes * sizeof(float));
    ComputeSubBatch(count);
    copy_outputs(offset, count);
  }
}

template <typename DataType>
float VulkanNetworkComputation<DataType>::GetQVal(int sample) const {
  if (sample < 0 || sample >= batch_size_) {
    throw Exception("Vulkan GetQVal sample index out of range.");
  }
  if (used_staged_outputs_) {
    return wdl_ ? staged_wdl_[2 * sample] : staged_value_[sample];
  }
  if (wdl_) return io_->WdlSoftmaxData()[2 * sample];
  return io_->ValueData()[sample];
}

template <typename DataType>
float VulkanNetworkComputation<DataType>::GetDVal(int sample) const {
  if (sample < 0 || sample >= batch_size_) {
    throw Exception("Vulkan GetDVal sample index out of range.");
  }
  if (!wdl_) return 0.0f;
  if (used_staged_outputs_) return staged_wdl_[2 * sample + 1];
  return io_->WdlSoftmaxData()[2 * sample + 1];
}

template <typename DataType>
float VulkanNetworkComputation<DataType>::GetPVal(int sample,
                                                  int move_id) const {
  if (sample < 0 || sample >= batch_size_) {
    throw Exception("Vulkan GetPVal sample index out of range.");
  }
  if (move_id < 0 || move_id >= kNumOutputPolicy) {
    throw Exception("Vulkan GetPVal move index out of range.");
  }
  if (used_staged_outputs_) {
    return staged_policy_[static_cast<size_t>(sample) * kNumOutputPolicy +
                          move_id];
  }
  return io_->PolicyData()[sample * kNumOutputPolicy + move_id];
}

template <typename DataType>
float VulkanNetworkComputation<DataType>::GetMVal(int sample) const {
  if (sample < 0 || sample >= batch_size_) {
    throw Exception("Vulkan GetMVal sample index out of range.");
  }
  if (!moves_left_) return 0.0f;
  if (used_staged_outputs_) return staged_moves_[sample];
  return io_->MovesData()[sample];
}

template <typename DataType>
std::unique_ptr<Network> MakeVulkanNetwork(
    const std::optional<WeightsFile>& weights, const OptionsDict& options) {
  constexpr const char* backend_name =
      kIsFp32<DataType> ? "vulkan-fp32" : "vulkan-fp16";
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
      nf.network() == NetworkFormat::NETWORK_ATTENTIONBODY_WITH_MULTIHEADFORMAT;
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
    static_cast<void>(ResolveProtoActivation(nf.ffn_activation(), default_act));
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
  const WeightFormatFlags flags{
      nf.value() == NetworkFormat::VALUE_WDL,
      nf.moves_left() == NetworkFormat::MOVES_LEFT_V1,
      nf.policy() == NetworkFormat::POLICY_CONVOLUTION,
      nf.network() == NetworkFormat::NETWORK_SE_WITH_HEADFORMAT};
  if (attention_body) {
    const AttentionBodyFormatFlags attn_body_flags{
        nf.input_embedding() == NetworkFormat::INPUT_EMBEDDING_PE_DENSE,
        nf.network() ==
            NetworkFormat::NETWORK_ATTENTIONBODY_WITH_MULTIHEADFORMAT,
        nf.value() == NetworkFormat::VALUE_WDL,
        nf.moves_left() == NetworkFormat::MOVES_LEFT_V1,
        options.GetOrDefault<std::string>("policy_head", "vanilla"),
        options.GetOrDefault<std::string>("value_head", "winner")};
    ValidateAttentionBodyWeights(file.weights(), attn_body_flags);
  } else if (nf.policy() == NetworkFormat::POLICY_ATTENTION) {
    ValidateConvAttentionWeights(file.weights(), flags);
  } else {
    ValidateConvWeights(file.weights(), flags);
  }
  return std::make_unique<VulkanNetwork<DataType>>(file, options);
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
    return MakeVulkanNetwork<fp16>(weights, options);
  }
  CERR << "Switching to [vulkan-fp32]...";
  return MakeVulkanNetwork<float>(weights, options);
}

template class VulkanNetwork<fp16>;
template class VulkanNetwork<float>;
template class VulkanNetworkComputation<fp16>;
template class VulkanNetworkComputation<float>;
template std::unique_ptr<Network> MakeVulkanNetwork<fp16>(
    const std::optional<WeightsFile>&, const OptionsDict&);
template std::unique_ptr<Network> MakeVulkanNetwork<float>(
    const std::optional<WeightsFile>&, const OptionsDict&);

}  // namespace vulkan_backend

REGISTER_NETWORK("vulkan-auto", vulkan_backend::MakeVulkanNetworkAuto, 100)
REGISTER_NETWORK("vulkan-fp16",
                 vulkan_backend::MakeVulkanNetwork<vulkan_backend::fp16>, 99)
REGISTER_NETWORK("vulkan-fp32", vulkan_backend::MakeVulkanNetwork<float>, 98)

}  // namespace lczero
