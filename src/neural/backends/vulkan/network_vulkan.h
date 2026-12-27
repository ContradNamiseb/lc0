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

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "inputs_outputs.h"
#include "layers.h"
#include "neural/loader.h"
#include "neural/network.h"

namespace lczero {
namespace vulkan_backend {

class VulkanNetworkComputation;

struct VulkanMemoryBudget {
  uint64_t weights_bytes = 0;
  uint64_t activations_bytes = 0;
  uint64_t io_bytes = 0;
  uint64_t Total() const {
    return weights_bytes + activations_bytes + io_bytes;
  }
};

enum class VulkanPrecision {
  kFp16,
  kFp32,
};

class VulkanNetwork final : public Network {
 public:
  VulkanNetwork(const WeightsFile& file, const OptionsDict& options,
                VulkanPrecision precision = VulkanPrecision::kFp16);
  ~VulkanNetwork() override;
  VulkanNetwork(const VulkanNetwork&) = delete;
  VulkanNetwork& operator=(const VulkanNetwork&) = delete;
  VulkanNetwork(VulkanNetwork&&) = delete;
  VulkanNetwork& operator=(VulkanNetwork&&) = delete;

  const NetworkCapabilities& GetCapabilities() const override {
    return capabilities_;
  }
  VulkanMemoryBudget GetMemoryBudget() const;
  std::unique_ptr<NetworkComputation> NewComputation() override;
  bool IsCpu() const override { return false; }
  int GetMiniBatchSize() const override { return opt_batch_size_; }
  int GetThreads() const override { return 2; }
  int GetPreferredBatchStep() const override;
  uint32_t SubgroupSize() const { return subgroup_size_; }

 private:
  friend class VulkanNetworkComputation;

  std::unique_lock<std::mutex> LockEval();
  std::unique_ptr<InputsOutputs> GetInputsOutputs();
  void ReleaseInputsOutputs(std::unique_ptr<InputsOutputs> resource);
  void ForwardEval(CommandRecorder& recorder, InputsOutputs* io, int batch);
  void FinishEval(InputsOutputs* io, int batch);

  NetworkCapabilities capabilities_;
  std::shared_ptr<std::atomic<bool>> timed_out_ =
      std::make_shared<std::atomic<bool>>(false);
  VulkanContext* context_ = nullptr;
  std::unique_ptr<Arena> weights_arena_;
  std::unique_ptr<Arena> activations_arena_;
  ConvWeightTensors conv_weights_;
  ConvAttentionWeightTensors conv_attn_weights_;
  AttentionBodyWeightTensors attn_body_weights_;
  Tensor input_planes_;
  Tensor res_ping_;
  Tensor res_pong_;
  Tensor res_scratch_;
  Tensor wino_v_;
  Tensor wino_m_;
  Tensor se_global_avg_;
  Tensor se_scale_bias_;
  Tensor policy_embed_;
  Tensor policy_qk_;
  Tensor policy_logits_;
  Tensor policy_encoder_residual_;
  Tensor policy_encoder_scratch_;
  Tensor policy_encoder_scratch2_;
  Tensor policy_encoder_qkv_;
  Tensor policy_encoder_probs_;
  Tensor transformer_planes_;
  Tensor pos_encoding_dense_;
  Tensor embed_input_;
  Tensor encoder_state_;
  Tensor encoder_residual_;
  Tensor encoder_scratch_;
  Tensor encoder_scratch2_;
  Tensor encoder_qkv_;
  Tensor encoder_probs_;
  Tensor smolgen_bias_;
  Tensor smolgen_scratch_a_;
  Tensor smolgen_scratch_b_;
  Tensor value_hidden_;
  Tensor moves_hidden_;
  bool attn_policy_ = false;
  bool conv_policy_ = false;
  bool dense_policy_ = false;
  bool attention_body_ = false;
  bool pe_dense_ = false;
  bool fp32_ = false;
  bool use_winograd_ = false;
  std::unique_ptr<ExpandPlanesLayer> expand_;
  std::unique_ptr<Conv3x3Layer> input_conv_;
  std::vector<std::unique_ptr<ResidualBlockLayer>> blocks_;
  std::unique_ptr<WinogradInputConvLayer> wino_input_conv_;
  std::vector<WinogradResidualBlockLayer> wino_blocks_;
  std::unique_ptr<WinogradPolicyHeadLayer> wino_policy_head_;
  std::unique_ptr<InputPreprocessAttnLayer> pe_dense_extract_;
  std::unique_ptr<GemmLayer> pe_dense_gemm_;
  std::unique_ptr<InputPreprocessAttnLayer> input_preprocess_;
  std::unique_ptr<GemmLayer> input_embed_;
  std::unique_ptr<LayernormLayer> input_embed_ln_;
  std::unique_ptr<InputGatingLayer> input_gating_;
  std::unique_ptr<GemmLayer> input_embed_ffn1_;
  std::unique_ptr<GemmLayer> input_embed_ffn2_;
  std::unique_ptr<LayernormLayer> input_embed_ffn_ln_;
  std::vector<std::unique_ptr<EncoderBlockLayer>> encoder_blocks_;
  std::unique_ptr<PolicyHeadLayer> policy_head_;
  std::unique_ptr<DensePolicyHeadLayer> dense_policy_head_;
  std::unique_ptr<PolicyAttentionHeadLayer> attn_policy_head_;
  std::vector<std::unique_ptr<PolicyEncoderBlockLayer>> policy_encoders_;
  std::unique_ptr<FcHeadLayer> value_head_;
  std::unique_ptr<FcHeadLayer> moves_head_;
  std::unique_ptr<HeadsLayer> heads_;
  uint64_t weights_bytes_ = 0;
  uint64_t activation_capacity_ = 0;
  int max_batch_size_ = 0;
  int min_batch_size_ = 0;
  int opt_batch_size_ = 0;
  bool wdl_ = false;
  bool moves_left_ = false;
  std::string pipeline_cache_path_;
  uint32_t subgroup_size_ = 32;
  uint32_t required_subgroup_size_ = 0;
  uint32_t dispatch_count_ = 0;
  uint64_t timeout_ns_ = kDefaultWaitTimeoutNs;
  bool debug_checks_ = false;
  bool replay_cache_ = true;
  bool profile_enabled_ = false;
  PipelineTable pipeline_table_;
  std::unique_ptr<QueryPool> profile_pool_;
  std::vector<KernelId> profile_kernels_;
  std::array<double, static_cast<size_t>(KernelId::kCount)> profile_us_{};
  std::array<uint64_t, static_cast<size_t>(KernelId::kCount)> profile_calls_{};
  uint64_t profile_batches_ = 0;
  uint64_t profile_positions_ = 0;
  mutable std::mutex lock_;
  mutable std::mutex inputs_outputs_lock_;
  std::vector<std::unique_ptr<InputsOutputs>> free_inputs_outputs_;
};

class VulkanNetworkComputation final : public NetworkComputation {
 public:
  VulkanNetworkComputation(VulkanNetwork* network, bool wdl, bool moves_left);
  ~VulkanNetworkComputation() override;
  VulkanNetworkComputation(const VulkanNetworkComputation&) = delete;
  VulkanNetworkComputation& operator=(const VulkanNetworkComputation&) = delete;
  VulkanNetworkComputation(VulkanNetworkComputation&&) = delete;
  VulkanNetworkComputation& operator=(VulkanNetworkComputation&&) = delete;

  void AddInput(InputPlanes&& input) override;
  void ComputeBlocking() override;
  int GetBatchSize() const override { return batch_size_; }
  float GetQVal(int sample) const override;
  float GetDVal(int sample) const override;
  float GetPVal(int sample, int move_id) const override;
  float GetMVal(int sample) const override;

 private:
  std::unique_ptr<InputsOutputs> io_;
  int batch_size_ = 0;
  bool wdl_ = false;
  bool moves_left_ = false;
  VulkanNetwork* network_ = nullptr;
};

std::unique_ptr<Network> MakeVulkanNetworkFp16(
    const std::optional<WeightsFile>& weights, const OptionsDict& options);
std::unique_ptr<Network> MakeVulkanNetworkFp32(
    const std::optional<WeightsFile>& weights, const OptionsDict& options);
std::unique_ptr<Network> MakeVulkanNetworkAuto(
    const std::optional<WeightsFile>& weights, const OptionsDict& options);

}  // namespace vulkan_backend
}  // namespace lczero
