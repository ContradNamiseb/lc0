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
  attn_policy_ = (file.format().network_format().policy() ==
                  pblczero::NetworkFormat::POLICY_ATTENTION);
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
  if (attn_policy_) {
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
    // Auto default: prefer the smallest supported pin-able subgroup size
    // (required SG=8 is dramatically faster than SG=32 on Iris Xe). Fixed
    // subgroup-size devices succeed on their fixed size and return 0.
    bool resolved = false;
    for (uint32_t candidate : {8u, 16u, 32u}) {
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
  std::vector<KernelId> kernels = {
      KernelId::kExpandPlanes, KernelId::kConv3x3Direct,
      KernelId::kSeUnit,       KernelId::kGemmF16Tiled,
      KernelId::kPolicyMap,    KernelId::kHeadsWdlMlh};
  if (attn_policy_) {
    kernels.push_back(KernelId::kPolicyAttnQk);
    kernels.push_back(KernelId::kPromotionLogits);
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
  uint64_t weight_bytes = 0;
  const std::vector<std::byte>* weight_data = nullptr;
  int channels = 0;
  int value_channels = 0;
  int moves_channels = 0;
  int hidden = 0;
  uint32_t se_hidden = 0;
  int policy_channels = 0;
  if (attn_policy_) {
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
  const uint64_t x_bytes =
      CheckedMul(CheckedMul(CheckedMul(batch, 64), 112), sizeof(uint16_t));
  const uint64_t c_bytes = CheckedMul(
      CheckedMul(CheckedMul(batch, 64), static_cast<uint64_t>(channels)),
      sizeof(uint16_t));
  BumpAllocator planner(max_range, context_->ArenaAlignment(), max_range);
  const auto plan = [&planner](uint64_t bytes) {
    const BumpAllocator::Slice slice = planner.Allocate(bytes);
    if (slice.offset > std::numeric_limits<uint32_t>::max() ||
        slice.size > std::numeric_limits<uint32_t>::max()) {
      throw Exception("Vulkan activation tensor exceeds 32-bit offsets.");
    }
    return Tensor{static_cast<uint32_t>(slice.offset),
                  static_cast<uint32_t>(slice.size)};
  };
  x_ = plan(x_bytes);
  act_a_ = plan(c_bytes);
  act_b_ = plan(c_bytes);
  act_c_ = plan(c_bytes);
  if (attn_policy_) {
    const uint64_t dm = static_cast<uint64_t>(t79_blob.policy_d_model);
    const uint64_t embed_bytes =
        CheckedMul(CheckedMul(CheckedMul(batch, 64), dm), sizeof(uint16_t));
    const uint64_t qk_bytes = CheckedMul(
        CheckedMul(CheckedMul(CheckedMul(batch, 64), 2), dm), sizeof(uint16_t));
    const uint64_t logits_bytes =
        CheckedMul(CheckedMul(batch, 64 * 64 + 8 * 24), sizeof(float));
    policy_embed_ = plan(embed_bytes);
    policy_qk_ = plan(qk_bytes);
    policy_logits_ = plan(logits_bytes);
  }
  const uint64_t activation_capacity = planner.Used();
  activations_arena_ = std::make_unique<Arena>(
      *context_, activation_capacity,
      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
      Arena::Kind::kDeviceLocal);
  activations_arena_->Slice(x_);
  activations_arena_->Slice(act_a_);
  activations_arena_->Slice(act_b_);
  activations_arena_->Slice(act_c_);
  if (attn_policy_) {
    activations_arena_->Slice(policy_embed_);
    activations_arena_->Slice(policy_qk_);
    activations_arena_->Slice(policy_logits_);
  }

  expand_ = std::make_unique<ExpandPlanesLayer>();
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

  if (attn_policy_) {
    const int dm = static_cast<int>(t79_blob.policy_d_model);
    GemmLayer embed(t79_weights_.policy_embed_w, t79_weights_.policy_embed_b,
                    dm, dm, ACTIVATION_SELU);
    GemmLayer q(t79_weights_.policy_q_w, t79_weights_.policy_q_b, dm, dm,
                ACTIVATION_NONE, 2 * dm, 0);
    GemmLayer k(t79_weights_.policy_k_w, t79_weights_.policy_k_b, dm, dm,
                ACTIVATION_NONE, 2 * dm, dm);
    PolicyMapLayer map(t79_weights_.policy_idx, 64 * 64 + 8 * 24, true);
    attn_policy_head_ = std::make_unique<PolicyAttentionHeadLayer>(
        std::move(embed), std::move(q), std::move(k), t79_weights_.policy_ppo_w,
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

  const Tensor& value_w =
      attn_policy_ ? t79_weights_.value_w : weights_.value_w;
  const Tensor& value_b =
      attn_policy_ ? t79_weights_.value_b : weights_.value_b;
  const Tensor& ip1_val_w =
      attn_policy_ ? t79_weights_.ip1_val_w : weights_.ip1_val_w;
  const Tensor& ip1_val_b =
      attn_policy_ ? t79_weights_.ip1_val_b : weights_.ip1_val_b;
  const Tensor& ip2_val_w =
      attn_policy_ ? t79_weights_.ip2_val_w : weights_.ip2_val_w;
  const Tensor& ip2_val_b =
      attn_policy_ ? t79_weights_.ip2_val_b : weights_.ip2_val_b;
  const Tensor& moves_w =
      attn_policy_ ? t79_weights_.moves_w : weights_.moves_w;
  const Tensor& moves_b =
      attn_policy_ ? t79_weights_.moves_b : weights_.moves_b;
  const Tensor& ip1_mov_w =
      attn_policy_ ? t79_weights_.ip1_mov_w : weights_.ip1_mov_w;
  const Tensor& ip1_mov_b =
      attn_policy_ ? t79_weights_.ip1_mov_b : weights_.ip1_mov_b;
  const Tensor& ip2_mov_w =
      attn_policy_ ? t79_weights_.ip2_mov_w : weights_.ip2_mov_w;
  const Tensor& ip2_mov_b =
      attn_policy_ ? t79_weights_.ip2_mov_b : weights_.ip2_mov_b;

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

  dispatch_count_ =
      ExpandPlanesLayer::kDispatchCount + Conv3x3Layer::kDispatchCount +
      static_cast<uint32_t>(blocks_.size()) *
          ResidualBlockLayer::kDispatchCount +
      (attn_policy_ ? PolicyAttentionHeadLayer::kDispatchCount
                    : PolicyHeadLayer::kDispatchCount) +
      2 * FcHeadLayer::kDispatchCount + HeadsLayer::kDispatchCount;

  for (KernelId kernel : kernels) {
    context_->GetPipeline(kernel, required_subgroup_size_);
  }
}

VulkanNetwork::~VulkanNetwork() {
  {
    std::lock_guard<std::mutex> lock(inputs_outputs_lock_);
    free_inputs_outputs_.clear();
  }
  if (timed_out_ != nullptr && timed_out_->load()) {
    activations_arena_.release();
    weights_arena_.release();
  }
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
  if (nf.network() != NF::NETWORK_SE_WITH_HEADFORMAT) {
    throw Exception("Network format " +
                    NF::NetworkStructure_Name(nf.network()) +
                    " is not supported by the vulkan backend yet.");
  }
  if (nf.policy() != NF::POLICY_CONVOLUTION &&
      nf.policy() != NF::POLICY_ATTENTION) {
    throw Exception("Policy format " + NF::PolicyFormat_Name(nf.policy()) +
                    " is not supported by the vulkan backend yet.");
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
  if (nf.input_embedding() != NF::INPUT_EMBEDDING_NONE) {
    throw Exception(
        "Input embedding is not supported by the vulkan backend yet.");
  }
  if (file.format().weights_encoding() != pblczero::Format::LINEAR16) {
    throw Exception(
        "Weight encoding is not supported by the vulkan backend yet (LINEAR16 "
        "networks only).");
  }
  if (nf.policy() == NF::POLICY_ATTENTION) {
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
