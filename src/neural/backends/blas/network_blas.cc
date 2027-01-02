/*
 This file is part of Leela Chess Zero.
 Copyright (C) 2018-2026 The LCZero Authors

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

#include <algorithm>
#include <cassert>
#include <memory>
#include <mutex>
#include <utility>

#include "neural/backends/blas/avx/avx_helpers.h"
#include "neural/backends/blas/blas.h"
#include "neural/backends/blas/layers.h"
#include "neural/backends/shared/activation.h"
#include "neural/backends/shared/winograd_filter.h"
#include "neural/factory.h"
#include "neural/network.h"
#include "neural/network_legacy.h"
#include "neural/tables/attention_policy_map.h"
#include "neural/tables/policy_map.h"
#include "utils/numa.h"

#ifdef USE_DNNL
#include <omp.h>
#endif

namespace lczero {
namespace blas_backend {
namespace {

template <bool use_eigen>
class BlasNetwork;

template <bool use_eigen>
class BlasComputation : public NetworkComputation {
 public:
  BlasComputation(BlasNetwork<use_eigen>* network, int threads);

  // Adds a sample to the batch.
  void AddInput(InputPlanes&& input) override {
    planes_.emplace_back(std::move(input));
  }

  // Do the computation.
  void ComputeBlocking() override;

  // Returns how many times AddInput() was called.
  int GetBatchSize() const override { return static_cast<int>(planes_.size()); }

  // Returns Q value of @sample.
  float GetQVal(int sample) const override {
    if (wdl_) {
      return values_[3 * sample + 0] - values_[3 * sample + 2];
    } else {
      return values_[sample];
    }
  }

  float GetDVal(int sample) const override {
    return wdl_ ? values_[3 * sample + 1] : 0.0f;
  }

  float GetEVal(int sample) const override {
    return wdl_err_ ? error_values_[sample] : 0.0f;
  }

  float GetMVal(int sample) const override {
    return moves_left_ ? moves_left_values_[sample] : 0.0f;
  }

  // Returns P value @move_id of @sample.
  float GetPVal(int sample, int move_id) const override {
    return policies_[sample * kNumOutputPolicy + move_id];
  }

 private:
  BlasNetwork<use_eigen>* network_;
  const bool wdl_;
  const bool wdl_err_;
  const bool moves_left_;
  std::vector<InputPlanes> planes_;
  std::vector<float> policies_;
  std::vector<float> values_;
  std::vector<float> error_values_;
  std::vector<float> moves_left_values_;
};

template <bool use_eigen>
class BlasNetwork : public Network {
 public:
  BlasNetwork(const WeightsFile& weights, const OptionsDict& options);

  std::unique_ptr<NetworkComputation> NewComputation() override {
    return std::make_unique<BlasComputation<use_eigen>>(this, threads_);
  }

  const NetworkCapabilities& GetCapabilities() const override {
    return capabilities_;
  }

  int GetMiniBatchSize() const override { return 7; }

  bool IsCpu() const override { return true; }

  void InitThread(int id) override { Numa::BindThread(id); }

  bool wdl() const { return wdl_; }
  bool wdl_err() const { return wdl_err_; }
  bool moves_left() const { return moves_left_; }

  // Runs the network on `batch_size` samples whose planes are already encoded
  // into the first of the workspace's tensors.
  void Forward(size_t batch_size, float* policies, float* values,
               float* error_values, float* moves_left_values,
               Workspace<use_eigen>& workspace) const;

  std::unique_ptr<Workspace<use_eigen>> GetWorkspace();
  void ReleaseWorkspace(std::unique_ptr<Workspace<use_eigen>> workspace);

  // Largest batch evaluated in one pass; bigger batches are split.
  size_t max_batch_size() const { return max_batch_size_; }

  // Floats each of the three tensors holds per sample.
  size_t tensor_size() const { return tensor_size_; }

 private:
  // A cap on the max batch size since it consumes a lot of memory
  static constexpr auto kHardMaxBatchSize = 2048;

  BaseLayer<use_eigen>* AddLayer(std::unique_ptr<BaseLayer<use_eigen>> layer) {
    network_.emplace_back(std::move(layer));
    return network_.back().get();
  }

  NetworkCapabilities capabilities_;
  MultiHeadWeights weights_;
  size_t max_batch_size_;
  int threads_;
  SimdIsa simd_isa_ = SimdIsa::kNone;
  bool wdl_;
  bool wdl_err_;
  bool moves_left_;
  bool conv_policy_;
  bool attn_policy_;
  bool attn_body_;
  size_t num_residual_blocks_;
  size_t max_convolution_input_channels_ = 0;
  size_t max_convolution_output_channels_ = 0;
  size_t tensor_size_ = 0;
  // Thread pool outlives all workspaces that hold a non-owning pointer to it.
  std::unique_ptr<BlasThreadPool> thread_pool_;
  // The layers, in the order Forward() runs them. Declared after weights_,
  // since the layers hold references into it.
  std::vector<std::unique_ptr<BaseLayer<use_eigen>>> network_;
  std::mutex workspaces_lock_;
  std::vector<std::unique_ptr<Workspace<use_eigen>>> free_workspaces_;
};

template <bool use_eigen>
BlasComputation<use_eigen>::BlasComputation(BlasNetwork<use_eigen>* network,
                                            [[maybe_unused]] int threads)
    : network_(network),
      wdl_(network->wdl()),
      wdl_err_(network->wdl_err()),
      moves_left_(network->moves_left()) {
#ifdef USE_DNNL
  if constexpr (!use_eigen) {
    omp_set_num_threads(threads);
  }
#endif
}

template <bool use_eigen>
void BlasComputation<use_eigen>::ComputeBlocking() {
  const size_t total_batches = planes_.size();
  const size_t largest_batch_size =
      std::min(network_->max_batch_size(), total_batches);

  policies_.resize(total_batches * kNumOutputPolicy);
  values_.resize(total_batches * (wdl_ ? 3 : 1));
  if (wdl_err_) error_values_.resize(total_batches);
  if (moves_left_) moves_left_values_.resize(total_batches);

  auto workspace = network_->GetWorkspace();
  for (auto& tensor : workspace->tensors) {
    GrowBuffer(tensor, largest_batch_size * network_->tensor_size());
  }

  for (size_t start = 0; start < total_batches; start += largest_batch_size) {
    const size_t batch_size =
        std::min(total_batches - start, largest_batch_size);
    float* planes = workspace->tensors[0].data();
    for (size_t sample = 0; sample < batch_size; sample++) {
      for (const InputPlane& plane : planes_[start + sample]) {
        const float value = plane.value;
        for (int square = 0; square < kSquares; square++) {
          *(planes++) =
              (plane.mask & (uint64_t{1} << square)) != 0 ? value : 0;
        }
      }
    }
    network_->Forward(batch_size, &policies_[start * kNumOutputPolicy],
                      &values_[start * (wdl_ ? 3 : 1)],
                      wdl_err_ ? &error_values_[start] : nullptr,
                      moves_left_ ? &moves_left_values_[start] : nullptr,
                      *workspace);
  }
  network_->ReleaseWorkspace(std::move(workspace));
}

template <bool use_eigen>
void BlasNetwork<use_eigen>::Forward(size_t batch_size, float* policies,
                                     float* values, float* error_values,
                                     float* moves_left_values,
                                     Workspace<use_eigen>& workspace) const {
  float* tensors[3] = {workspace.tensors[0].data(), workspace.tensors[1].data(),
                       workspace.tensors[2].data()};
  size_t layer = 0;

  // The planes are in tensors[0]; `flow` is the body's output.
  int flow = 0;
  if (num_residual_blocks_ > 0) {
    network_[layer++]->Eval(batch_size, tensors[1], tensors[0],
                            workspace);  // input conv
    for (size_t block = 0; block < num_residual_blocks_; block++) {
      network_[layer++]->Eval(batch_size, tensors[1], tensors[1],
                              workspace);  // residual block, in place
    }
    flow = 1;
  }
  if (attn_body_) {
    network_[layer++]->Eval(batch_size, tensors[2], tensors[flow],
                            workspace);  // entire attention body
    flow = 2;
  }
  float* body = tensors[flow];
  float* spare1 = tensors[(flow + 1) % 3];
  float* spare2 = tensors[(flow + 2) % 3];

  // Policy head.
  if (attn_policy_) {
    network_[layer++]->Eval(batch_size, spare1, body,
                            workspace);  // attention policy head
    network_[layer++]->Eval(batch_size, policies, spare1,
                            workspace);  // policy map
  } else if (conv_policy_) {
    network_[layer++]->Eval(batch_size, spare1, body,
                            workspace);  // policy conv1
    network_[layer++]->Eval(batch_size, spare2, spare1,
                            workspace);  // policy conv2
    network_[layer++]->Eval(batch_size, policies, spare2,
                            workspace);  // policy map
  } else {
    network_[layer++]->Eval(batch_size, spare1, body,
                            workspace);  // policy conv
    network_[layer++]->Eval(batch_size, policies, spare1,
                            workspace);  // policy dense
  }

  // Value head.
  network_[layer++]->Eval(batch_size, values, body, workspace);

  // Error head.
  if (wdl_err_) {
    network_[layer++]->Eval(batch_size, error_values, body, workspace);
  }

  // Moves left head.
  if (moves_left_) {
    network_[layer++]->Eval(batch_size, spare1, body,
                            workspace);  // moves left conv or embedding
    network_[layer++]->Eval(batch_size, spare2, spare1,
                            workspace);  // moves left dense 1
    network_[layer++]->Eval(batch_size, moves_left_values, spare2,
                            workspace);  // moves left dense 2
  }
  assert(layer == network_.size());
}

template <bool use_eigen>
std::unique_ptr<Workspace<use_eigen>> BlasNetwork<use_eigen>::GetWorkspace() {
  std::lock_guard<std::mutex> lock(workspaces_lock_);
  if (free_workspaces_.empty()) {
    auto workspace = std::make_unique<Workspace<use_eigen>>(
        max_convolution_input_channels_, max_convolution_output_channels_);
    workspace->pool = thread_pool_.get();
    workspace->simd_isa = simd_isa_;
    return workspace;
  }
  auto workspace = std::move(free_workspaces_.back());
  free_workspaces_.pop_back();
  return workspace;
}

template <bool use_eigen>
void BlasNetwork<use_eigen>::ReleaseWorkspace(
    std::unique_ptr<Workspace<use_eigen>> workspace) {
  std::lock_guard<std::mutex> lock(workspaces_lock_);
  free_workspaces_.push_back(std::move(workspace));
}

template <bool use_eigen>
BlasNetwork<use_eigen>::BlasNetwork(const WeightsFile& file,
                                    const OptionsDict& options)
    : capabilities_{file.format().network_format().input(),
                    file.format().network_format().output(),
                    file.format().network_format().moves_left()},
      weights_(file.weights()) {
  Numa::Init();

  const int requested_batch_size = options.GetOrDefault<int>("batch_size", 256);
  if (requested_batch_size < 1) {
    throw Exception("batch_size must be at least 1.");
  }
  max_batch_size_ = std::min<size_t>(static_cast<size_t>(requested_batch_size),
                                     kHardMaxBatchSize);
  threads_ = std::max(1, options.GetOrDefault<int>("threads", 1));
  // Keep Eigen purely reference (SimdIsa::kNone) for --backend=check parity.
  const std::string requested_simd_option =
      options.GetOrDefault<std::string>("simd", use_eigen ? "none" : "auto");
  SimdSelectionResult simd_selection;
  if (!use_eigen) {
    simd_selection = SelectSimdIsaWithFallback(requested_simd_option);
    if (!simd_selection.warning.empty()) {
      CERR << simd_selection.warning;
    }
  }
  simd_isa_ = simd_selection.selected_isa;
  if (!use_eigen && threads_ > 1) {
    thread_pool_ = std::make_unique<BlasThreadPool>(threads_);
  }

  auto nf = file.format().network_format();
  using NF = pblczero::NetworkFormat;
  wdl_ = nf.value() == NF::VALUE_WDL;

  const std::string error_head =
      options.GetOrDefault<std::string>("error_head", "st");
  wdl_err_ = weights_.value_heads.contains(error_head) &&
             !weights_.value_heads.at(error_head).ip_val_err_b.empty();
  capabilities_.has_err = wdl_err_;

  moves_left_ = (nf.moves_left() == NF::MOVES_LEFT_V1) &&
                options.GetOrDefault<bool>("mlh", true);

  conv_policy_ = nf.policy() == NF::POLICY_CONVOLUTION;

  attn_policy_ = nf.policy() == NF::POLICY_ATTENTION;

  attn_body_ = nf.network() == NF::NETWORK_ATTENTIONBODY_WITH_HEADFORMAT ||
               nf.network() == NF::NETWORK_ATTENTIONBODY_WITH_MULTIHEADFORMAT;

  const ActivationFunction default_activation =
      nf.default_activation() == NF::DEFAULT_ACTIVATION_MISH ? ACTIVATION_MISH
                                                             : ACTIVATION_RELU;

  const bool is_pe_dense_embedding =
      static_cast<InputEmbedding>(nf.input_embedding()) ==
      InputEmbedding::INPUT_EMBEDDING_PE_DENSE;

  ActivationFunction smolgen_activation = ACTIVATION_NONE;
  ActivationFunction ffn_activation = ACTIVATION_NONE;
  if (attn_body_) {
    const auto smolgen_setting = nf.smolgen_activation();
    smolgen_activation = smolgen_setting == NF::ACTIVATION_DEFAULT
                             ? default_activation
                             : static_cast<ActivationFunction>(smolgen_setting);
    const auto ffn_setting = nf.ffn_activation();
    ffn_activation = ffn_setting == NF::ACTIVATION_DEFAULT
                         ? default_activation
                         : static_cast<ActivationFunction>(ffn_setting);
  }

  const std::string policy_head =
      options.GetOrDefault<std::string>("policy_head", "vanilla");
  // Check that selected policy head exists.
  if (!weights_.policy_heads.contains(policy_head)) {
    throw Exception("The policy head you specified '" + policy_head +
                    "' does not exist in this net.");
  }

  const std::string value_head =
      options.GetOrDefault<std::string>("value_head", "winner");
  // Check that selected value head exists.
  if (!weights_.value_heads.contains(value_head)) {
    throw Exception("The value head you specified '" + value_head +
                    "' does not exist in this net.");
  }

  // 1. Transform the 3x3 convolution filters for Winograd, in place.
  const size_t channels = weights_.input.biases.size();
  num_residual_blocks_ = weights_.residual.size();
  if (num_residual_blocks_ > 0) {
    weights_.input.weights = WinogradFilterTransformF(weights_.input.weights,
                                                      channels, kInputPlanes);
    for (auto& residual : weights_.residual) {
      residual.conv1.weights =
          WinogradFilterTransformF(residual.conv1.weights, channels, channels);
      residual.conv2.weights =
          WinogradFilterTransformF(residual.conv2.weights, channels, channels);
    }
    max_convolution_input_channels_ = std::max<size_t>(kInputPlanes, channels);
    max_convolution_output_channels_ = channels;
  }
  auto& policy_weights = weights_.policy_heads.at(policy_head);
  if (conv_policy_) {
    policy_weights.policy1.weights = WinogradFilterTransformF(
        policy_weights.policy1.weights, channels, channels);
    const size_t policy_channels = policy_weights.policy.biases.size();
    policy_weights.policy.weights = WinogradFilterTransformF(
        policy_weights.policy.weights, policy_channels, channels);
    max_convolution_output_channels_ =
        std::max(max_convolution_output_channels_, policy_channels);
  }

  // 2. Build the network.
  if (num_residual_blocks_ > 0) {
    AddLayer(std::make_unique<ConvLayer<use_eigen>>(
        weights_.input, kInputPlanes, 3, default_activation, simd_isa_));
    for (const auto& residual : weights_.residual) {
      AddLayer(std::make_unique<ResidualBlock<use_eigen>>(
          residual, channels, default_activation, simd_isa_));
    }
  }

  size_t body_channels = channels;
  if (attn_body_) {
    AddLayer(std::make_unique<AttentionBody<use_eigen>>(
        weights_, num_residual_blocks_ > 0 ? channels : kInputPlanes,
        num_residual_blocks_ > 0, is_pe_dense_embedding, default_activation,
        smolgen_activation, ffn_activation, simd_isa_));
    body_channels = weights_.ip_emb_b.size();
  }

  // Policy head.
  if (attn_policy_) {
    AddLayer(std::make_unique<AttentionPolicyHead<use_eigen>>(
        policy_weights, weights_.smolgen_w, body_channels, attn_body_,
        default_activation, smolgen_activation, ffn_activation, simd_isa_));
    AddLayer(std::make_unique<PolicyMapLayer<use_eigen>>(
        kAttnPolicyMap, kAttentionPolicyOutputs, kAttentionPolicyOutputs));
  } else if (conv_policy_) {
    if (attn_body_) {
      throw Exception(
          "Convolutional policy head is not supported with an attention body.");
    }
    AddLayer(std::make_unique<ConvLayer<use_eigen>>(
        policy_weights.policy1, channels, 3, default_activation, simd_isa_));
    const auto* policy_conv = AddLayer(std::make_unique<ConvLayer<use_eigen>>(
        policy_weights.policy, channels, 3, ACTIVATION_NONE, simd_isa_));
    // Number of used planes with convolutional policy. The real number of
    // planes is higher because of padding.
    constexpr size_t kPolicyUsedPlanes = 73;
    AddLayer(std::make_unique<PolicyMapLayer<use_eigen>>(
        kConvPolicyMap, kPolicyUsedPlanes * kSquares,
        policy_conv->GetOutputSize()));
  } else {
    if (attn_body_) {
      throw Exception(
          "Classical policy head is not supported with an attention body.");
    }
    const auto* policy_conv = AddLayer(std::make_unique<ConvLayer<use_eigen>>(
        policy_weights.policy, channels, 1, default_activation, simd_isa_));
    AddLayer(std::make_unique<DenseLayer<use_eigen>>(
        policy_weights.ip_pol_w, policy_weights.ip_pol_b,
        policy_conv->GetOutputSize(), ACTIVATION_NONE, simd_isa_));
  }

  // Value head.
  AddLayer(std::make_unique<ValueHead<use_eigen>>(
      weights_.value_heads.at(value_head), body_channels, attn_body_, wdl_,
      default_activation, /*wdl_err=*/false, simd_isa_));

  // Error head.
  if (wdl_err_) {
    AddLayer(std::make_unique<ValueHead<use_eigen>>(
        weights_.value_heads.at(error_head), body_channels, attn_body_, wdl_,
        default_activation, /*wdl_err=*/true, simd_isa_));
  }

  // Moves left head.
  if (moves_left_) {
    const BaseLayer<use_eigen>* moves_left_input;
    if (attn_body_) {
      moves_left_input = AddLayer(std::make_unique<EmbeddingLayer<use_eigen>>(
          weights_.ip_mov_w, weights_.ip_mov_b, body_channels,
          default_activation, simd_isa_));
    } else {
      moves_left_input = AddLayer(std::make_unique<ConvLayer<use_eigen>>(
          weights_.moves_left, channels, 1, default_activation, simd_isa_));
    }
    const auto* moves_left_hidden =
        AddLayer(std::make_unique<DenseLayer<use_eigen>>(
            weights_.ip1_mov_w, weights_.ip1_mov_b,
            moves_left_input->GetOutputSize(), default_activation, simd_isa_));
    AddLayer(std::make_unique<DenseLayer<use_eigen>>(
        weights_.ip2_mov_w, weights_.ip2_mov_b,
        moves_left_hidden->GetOutputSize(), ACTIVATION_RELU,
        simd_isa_));  // Specifically Relu
  }

  // 3. Size the three tensors: the planes and every layer's output must fit.
  tensor_size_ = kInputPlanes * kSquares;
  for (const auto& layer : network_) {
    tensor_size_ = std::max(tensor_size_, layer->GetOutputSize());
  }

  if (use_eigen) {
    CERR << "Using Eigen version " << EIGEN_WORLD_VERSION << "."
         << EIGEN_MAJOR_VERSION << "." << EIGEN_MINOR_VERSION;
    CERR << "Eigen max batch size is " << max_batch_size_ << ".";
  } else {
    const CpuSimdCaps runtime_cpu_caps = GetCpuSimdCaps();
    const char* compiled_avx_tiers = CompiledAvxFp32TiersName();
    const char* runtime_cpu_simd = RuntimeCpuSimdCapsName(runtime_cpu_caps);
    [[maybe_unused]] const char* blas_vendor = "none";
#ifdef USE_OPENBLAS
    int num_procs = openblas_get_num_procs();
    openblas_set_num_threads(threads_);
    const char* core_name = openblas_get_corename();
    const char* config = openblas_get_config();
    blas_vendor = "OpenBLAS";
    CERR << "BLAS vendor: OpenBLAS.";
    CERR << "OpenBLAS [" << config << "].";
    CERR << "OpenBLAS found " << num_procs << " " << core_name << " core(s).";
#elif defined(USE_MKL)
    mkl_set_num_threads(threads_);
    blas_vendor = "MKL";
    CERR << "BLAS vendor: MKL.";
    constexpr int len = 256;
    char versionbuf[len];
    mkl_get_version_string(versionbuf, len);
    CERR << "MKL " << versionbuf << ".";
    MKLVersion version;
    mkl_get_version(&version);
    CERR << "MKL platform: " << version.Platform
         << ", processor: " << version.Processor << ".";
#elif defined(USE_DNNL)
    blas_vendor = "DNNL";
    const dnnl_version_t* ver = dnnl_version();
    CERR << "BLAS functions from DNNL version " << ver->major << "."
         << ver->minor << "." << ver->patch;
#elif defined(USE_ACCELERATE)
    blas_vendor = "Apple vecLib";
    CERR << "BLAS vendor: Apple vecLib.";
#elif defined(USE_BLAS_AVX)
    CERR << "BLAS vendor: Standalone AVX FP32 (handwritten kernels).";
#endif
    CERR << "BLAS standalone AVX FP32 compiled tiers: " << compiled_avx_tiers
         << ".";
    CERR << "BLAS runtime CPU SIMD support: " << runtime_cpu_simd << ".";
    std::string selected_execution_path;
    if (simd_isa_ != SimdIsa::kNone) {
      selected_execution_path = std::string("standalone ") +
                                SimdIsaName(simd_isa_) +
                                " FP32 kernels (requested simd=" +
                                requested_simd_option + ")";
    } else {
#ifdef USE_BLAS
      selected_execution_path = std::string("standard BLAS (") + blas_vendor +
                                ", requested simd=" + requested_simd_option +
                                ")";
#else
      selected_execution_path = "scalar FP32 fallback (requested simd=" +
                                requested_simd_option + ")";
#endif
    }
    CERR << "BLAS selected execution path: " << selected_execution_path << ".";
#if defined(USE_OPENBLAS) || defined(USE_MKL) || defined(USE_DNNL) || \
    defined(USE_BLAS_AVX)
    CERR << "BLAS computation threads: " << threads_ << ".";
#endif
    CERR << "BLAS max batch size is " << max_batch_size_ << ".";
  }
}

template <bool use_eigen>
std::unique_ptr<Network> MakeBlasNetwork(const std::optional<WeightsFile>& w,
                                         const OptionsDict& options) {
  if (!w) {
    throw Exception("The " + std::string(use_eigen ? "eigen" : "blas") +
                    " backend requires a network file.");
  }
  const WeightsFile& weights = *w;
  auto nf = weights.format().network_format();
  using NF = pblczero::NetworkFormat;
  switch (nf.network()) {
    case NF::NETWORK_CLASSICAL_WITH_HEADFORMAT:
    case NF::NETWORK_SE_WITH_HEADFORMAT:
    case NF::NETWORK_ATTENTIONBODY_WITH_HEADFORMAT:
    case NF::NETWORK_ATTENTIONBODY_WITH_MULTIHEADFORMAT:
      break;
    default:
      throw Exception("Network format " +
                      NF::NetworkStructure_Name(nf.network()) +
                      " is not supported by the BLAS backend.");
  }
  switch (nf.policy()) {
    case NF::POLICY_CLASSICAL:
    case NF::POLICY_CONVOLUTION:
    case NF::POLICY_ATTENTION:
      break;
    default:
      throw Exception("Policy format " + NF::PolicyFormat_Name(nf.policy()) +
                      " is not supported by the BLAS backend.");
  }
  switch (nf.value()) {
    case NF::VALUE_CLASSICAL:
    case NF::VALUE_WDL:
      break;
    default:
      throw Exception("Value format " + NF::ValueFormat_Name(nf.value()) +
                      " is not supported by the BLAS backend.");
  }
  switch (nf.moves_left()) {
    case NF::MOVES_LEFT_NONE:
    case NF::MOVES_LEFT_V1:
      break;
    default:
      throw Exception("Moves left head format " +
                      NF::MovesLeftFormat_Name(nf.moves_left()) +
                      " is not supported by the BLAS backend.");
  }
  switch (nf.default_activation()) {
    case NF::DEFAULT_ACTIVATION_RELU:
    case NF::DEFAULT_ACTIVATION_MISH:
      break;
    default:
      throw Exception("Default activation " +
                      NF::DefaultActivation_Name(nf.default_activation()) +
                      " is not supported by the BLAS backend.");
  }
  switch (nf.input_embedding()) {
    case NF::INPUT_EMBEDDING_NONE:
    case NF::INPUT_EMBEDDING_PE_MAP:
    case NF::INPUT_EMBEDDING_PE_DENSE:
      break;
    default:
      throw Exception("Input embedding " +
                      NF::InputEmbeddingFormat_Name(nf.input_embedding()) +
                      " is not supported by the BLAS backend.");
  }
  return std::make_unique<BlasNetwork<use_eigen>>(weights, options);
}

#if defined(USE_BLAS) || defined(USE_BLAS_AVX)
REGISTER_NETWORK("blas", MakeBlasNetwork<false>, 50)
#endif
REGISTER_NETWORK("eigen", MakeBlasNetwork<true>, 49)

}  // namespace
}  // namespace blas_backend
}  // namespace lczero
