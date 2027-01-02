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
#include <optional>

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

namespace lczero {
namespace blas_backend {
namespace {

enum class BlasPrecision { kFp32, kInt8 };

constexpr bool kAvx512VnniCompiled =
#ifdef USE_AVX512_VNNI
    true;
#else
    false;
#endif

constexpr bool kIspcCompiled =
#ifdef USE_ISPC
    true;
#else
    false;
#endif

const char* BlasVendorName(bool use_eigen) {
  if (use_eigen) return "Eigen-only";
#ifdef USE_MKL
  return "MKL";
#elif defined(USE_OPENBLAS)
  return "OpenBLAS";
#elif defined(USE_DNNL)
  return "DNNL";
#elif defined(USE_ACCELERATE)
  return "Apple Accelerate (vecLib)";
#else
  return "Eigen-only";
#endif
}

const char* DescribeAvx512VnniUnavailableReason() {
  if (!kAvx512VnniCompiled) {
    return "AVX-512 VNNI was not compiled in (-Dblas_avx512_vnni=false or "
           "unsupported compiler)";
  }
  if (!CpuHasAvx512Vnni()) {
    return "CPU does not support AVX-512 VNNI";
  }
  return "AVX-512 VNNI is unavailable";
}

// Number of layers stored with calibrated INT8 weights.
size_t CountInt8Layers(const Int8Weights& weights) {
  size_t layers = 0;
  for (const auto& residual : weights.residual) {
    layers += residual.conv1.has_int8 + residual.conv2.has_int8;
  }
  for (const auto& encoder : weights.encoder) {
    layers += 3 * encoder.mha.has_qkv_int8 + encoder.mha.has_dense_int8 +
              encoder.ffn.has_dense1_int8 + encoder.ffn.has_dense2_int8;
  }
  return layers;
}

bool IsInt8Layer(const pblczero::Weights::Layer& layer) {
  return layer.encoding() == pblczero::Weights::Layer::INT8;
}

// Returns true iff every INT8-encoded weight tensor that MultiHeadWeights
// would skip has valid calibrated INT8 weights in `int8_weights` (so no layer
// can ever fall back to FP32 with an empty weights vector).
bool CanSkipInt8Dequantize(const pblczero::Weights& proto_weights,
                           const Int8Weights& int8_weights) {
  if (int8_weights.residual.size() !=
          static_cast<size_t>(proto_weights.residual_size()) ||
      int8_weights.encoder.size() !=
          static_cast<size_t>(proto_weights.encoder_size())) {
    return false;
  }
  for (int i = 0; i < proto_weights.residual_size(); ++i) {
    const auto& res = proto_weights.residual(i);
    const auto& res_i8 = int8_weights.residual[i];
    if (IsInt8Layer(res.conv1().weights()) && !res_i8.conv1.has_int8) {
      return false;
    }
    if (IsInt8Layer(res.conv2().weights()) && !res_i8.conv2.has_int8) {
      return false;
    }
  }
  for (int i = 0; i < proto_weights.encoder_size(); ++i) {
    const auto& enc = proto_weights.encoder(i);
    const auto& enc_i8 = int8_weights.encoder[i];
    const auto& mha = enc.mha();
    const bool any_qkv_int8 = IsInt8Layer(mha.q_w()) ||
                              IsInt8Layer(mha.k_w()) || IsInt8Layer(mha.v_w());
    if (any_qkv_int8 && !enc_i8.mha.has_qkv_int8) {
      return false;
    }
    if (IsInt8Layer(mha.dense_w()) && !enc_i8.mha.has_dense_int8) {
      return false;
    }
    const auto& ffn = enc.ffn();
    if (IsInt8Layer(ffn.dense1_w()) && !enc_i8.ffn.has_dense1_int8) {
      return false;
    }
    if (IsInt8Layer(ffn.dense2_w()) && !enc_i8.ffn.has_dense2_int8) {
      return false;
    }
  }
  return true;
}

std::optional<Int8Weights> LoadInt8WeightsIfEnabled(
    const WeightsFile& file, const OptionsDict& options,
    BlasPrecision precision) {
  const bool int8_enabled = options.GetOrDefault<bool>("int8", true);
  if (precision != BlasPrecision::kInt8 || !int8_enabled) {
    return std::nullopt;
  }
  if (!CpuSupportsAvx512Vnni() || !WeightsHaveInt8(file.weights())) {
    return std::nullopt;
  }
  return Int8Weights(file.weights());
}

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
  BlasNetwork(const WeightsFile& weights, const OptionsDict& options,
              BlasPrecision precision);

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
  // Declared before `weights_` so Int8Weights is loaded first and
  // `skip_int8_dequantize` can safely skip redundant FP32 decoding.
  std::optional<Int8Weights> int8_weights_;
  MultiHeadWeights weights_;
  size_t max_batch_size_;
  int threads_;
  bool wdl_;
  bool wdl_err_;
  bool moves_left_;
  bool conv_policy_;
  bool attn_policy_;
  bool attn_body_;
  size_t num_residual_blocks_;
  size_t residual_channels_ = 0;
  bool use_nhwc_residual_tower_ = false;
  bool use_int8_input_conv_ = false;
  bool use_int8_conv_policy_ = false;
  bool use_int8_vnni_ = false;
  size_t max_convolution_input_channels_ = 0;
  size_t max_convolution_output_channels_ = 0;
  size_t tensor_size_ = 0;
  // Thread pool outlives all workspaces that hold a non-owning pointer to it.
  std::unique_ptr<BlasThreadPool> thread_pool_;
  // The layers, in the order Forward() runs them. Declared after weights_,
  // since the layers hold references into it. int8_weights_ is reset once the
  // layers have packed their own copies.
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
  // Pin MKL / DNNL (OpenMP) to 1 thread during AVX-512 VNNI INT8 passes so
  // remaining small SGEMM calls do not contend with BlasThreadPool workers.
  // Pure FP32 passes keep the BLAS global thread count untouched.
  BlasLocalSingleThreadGuard blas_guard(use_int8_vnni_ &&
                                        thread_pool_ != nullptr);

  float* tensors[3] = {workspace.tensors[0].data(), workspace.tensors[1].data(),
                       workspace.tensors[2].data()};
  size_t layer = 0;

  // The planes are in tensors[0]; `flow` is the body's output.
  int flow = 0;
  bool deferred_nhwc_to_nchw = false;
  if (num_residual_blocks_ > 0) {
    if (use_int8_input_conv_) {
      // SmoothQuant-109 INT8 input conv writes NHWC directly into tensors[2].
      network_[layer++]->Eval(batch_size, tensors[2], tensors[0], workspace);
      for (size_t block = 0; block < num_residual_blocks_; block++) {
        network_[layer++]->Eval(batch_size, tensors[2], tensors[2],
                                workspace);  // residual block, in place NHWC
      }
      deferred_nhwc_to_nchw =
          !attn_body_ && (attn_policy_ || use_int8_conv_policy_);
      if (!deferred_nhwc_to_nchw) {
        NhwcToNchwLayout(batch_size, residual_channels_, tensors[2], tensors[1],
                         workspace.pool);
      }
    } else if (use_nhwc_residual_tower_) {
      network_[layer++]->Eval(batch_size, tensors[1], tensors[0],
                              workspace);  // input conv
      NchwToNhwcLayout(batch_size, residual_channels_, tensors[1], tensors[2],
                       workspace.pool);
      for (size_t block = 0; block < num_residual_blocks_; block++) {
        network_[layer++]->Eval(batch_size, tensors[2], tensors[2],
                                workspace);  // residual block, in place NHWC
      }
      deferred_nhwc_to_nchw =
          !attn_body_ && (attn_policy_ || use_int8_conv_policy_);
      if (!deferred_nhwc_to_nchw) {
        NhwcToNchwLayout(batch_size, residual_channels_, tensors[2], tensors[1],
                         workspace.pool);
      }
    } else {
      network_[layer++]->Eval(batch_size, tensors[1], tensors[0],
                              workspace);  // input conv
      for (size_t block = 0; block < num_residual_blocks_; block++) {
        network_[layer++]->Eval(batch_size, tensors[1], tensors[1],
                                workspace);  // residual block, in place
      }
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
    // When deferred_nhwc_to_nchw is true, `spare1` (`tensors[2]`) holds the
    // NHWC tower output; write raw logits into `spare2` (`tensors[0]`).
    const float* policy_input = deferred_nhwc_to_nchw ? spare1 : body;
    float* policy_output = deferred_nhwc_to_nchw ? spare2 : spare1;
    network_[layer++]->Eval(batch_size, policy_output, policy_input,
                            workspace);  // attention policy head
    network_[layer++]->Eval(batch_size, policies, policy_output,
                            workspace);  // policy map
  } else if (conv_policy_) {
    if (use_int8_conv_policy_) {
      // `spare1` (`tensors[2]`) holds the NHWC residual tower output.
      // policy1: NHWC spare1 -> NHWC spare2; policy2: NHWC spare2 -> NCHW body,
      // then PolicyMapLayer writes `policies` before we restore `body` from
      // `spare1` for value/error/moves-left heads.
      network_[layer++]->Eval(batch_size, spare2, spare1,
                              workspace);  // policy conv1 (NHWC -> NHWC)
      network_[layer++]->Eval(batch_size, body, spare2,
                              workspace);  // policy conv2 (NHWC -> NCHW)
      network_[layer++]->Eval(batch_size, policies, body,
                              workspace);  // policy map
    } else {
      network_[layer++]->Eval(batch_size, spare1, body,
                              workspace);  // policy conv1
      network_[layer++]->Eval(batch_size, spare2, spare1,
                              workspace);  // policy conv2
      network_[layer++]->Eval(batch_size, policies, spare2,
                              workspace);  // policy map
    }
  } else {
    network_[layer++]->Eval(batch_size, spare1, body,
                            workspace);  // policy conv
    network_[layer++]->Eval(batch_size, policies, spare1,
                            workspace);  // policy dense
  }

  // Convert the saved NHWC residual tower output back to NCHW once for the
  // stock FP32 value, error, and moves-left heads.
  if (deferred_nhwc_to_nchw) {
    NhwcToNchwLayout(batch_size, residual_channels_, spare1, body,
                     workspace.pool);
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
    workspace->int8.pool = thread_pool_.get();
    return workspace;
  }
  auto workspace = std::move(free_workspaces_.back());
  free_workspaces_.pop_back();
  workspace->pool = thread_pool_.get();
  workspace->int8.pool = thread_pool_.get();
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
                                    const OptionsDict& options,
                                    BlasPrecision precision)
    : capabilities_{file.format().network_format().input(),
                    file.format().network_format().output(),
                    file.format().network_format().moves_left()},
      int8_weights_(LoadInt8WeightsIfEnabled(file, options, precision)),
      weights_(file.weights(),
               int8_weights_.has_value() &&
                   CanSkipInt8Dequantize(file.weights(), *int8_weights_)) {
  Numa::Init();

  const int requested_batch_size = options.GetOrDefault<int>("batch_size", 256);
  if (requested_batch_size < 1) {
    throw Exception("batch_size must be at least 1.");
  }
  max_batch_size_ = std::min<size_t>(static_cast<size_t>(requested_batch_size),
                                     kHardMaxBatchSize);
  threads_ = std::max(1, options.GetOrDefault<int>("threads", 1));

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

  auto& policy_weights = weights_.policy_heads.at(policy_head);
  const bool proto_has_int8 = WeightsHaveInt8(file.weights());
  const bool int8_opt = options.GetOrDefault<bool>("int8", true);
  const BlasPrecision effective_precision =
      int8_opt ? precision : BlasPrecision::kFp32;
  const size_t int8_layers =
      int8_weights_ ? CountInt8Layers(*int8_weights_) : 0;

  bool use_int8 = false;
  if (effective_precision == BlasPrecision::kInt8) {
    if (!CpuSupportsAvx512Vnni()) {
      CERR << "WARNING: " << (use_eigen ? "eigen-int8" : "blas-int8")
           << " requested, but " << DescribeAvx512VnniUnavailableReason()
           << "; falling back to FP32.";
    } else if (int8_layers == 0) {
      CERR << "WARNING: " << (use_eigen ? "eigen-int8" : "blas-int8")
           << " requested, but the net has no INT8 layers; falling back to "
              "FP32.";
    } else {
      use_int8 = true;
    }
  }
  use_int8_vnni_ = use_int8 && int8_layers > 0;
  if (threads_ > 1 && use_int8_vnni_) {
    thread_pool_ = std::make_unique<BlasThreadPool>(threads_);
  }

  // 1. Transform the 3x3 convolution filters for Winograd, in place.
  const size_t channels = weights_.input.biases.size();
  residual_channels_ = channels;
  num_residual_blocks_ = weights_.residual.size();
  if (num_residual_blocks_ > 0) {
    bool all_res_int8 = use_int8_vnni_ && int8_weights_.has_value() &&
                        int8_weights_->residual.size() == num_residual_blocks_;
    if (all_res_int8) {
      for (const auto& residual_i8 : int8_weights_->residual) {
        if (!residual_i8.conv1.has_int8 || !residual_i8.conv2.has_int8) {
          all_res_int8 = false;
          break;
        }
      }
    }
    use_nhwc_residual_tower_ = all_res_int8;
#ifdef USE_AVX512_VNNI
    use_int8_input_conv_ =
        use_nhwc_residual_tower_ && CpuSupportsAvx512Vnni();
#endif

    if (!use_int8_input_conv_) {
      weights_.input.weights = WinogradFilterTransformF(weights_.input.weights,
                                                        channels, kInputPlanes);
    }
    for (size_t i = 0; i < num_residual_blocks_; ++i) {
      auto& residual = weights_.residual[i];
      const bool conv1_int8 =
          use_int8_vnni_ && int8_weights_.has_value() &&
          i < int8_weights_->residual.size() &&
          int8_weights_->residual[i].conv1.has_int8;
      const bool conv2_int8 =
          use_int8_vnni_ && int8_weights_.has_value() &&
          i < int8_weights_->residual.size() &&
          int8_weights_->residual[i].conv2.has_int8;
      if (!conv1_int8) {
        residual.conv1.weights = WinogradFilterTransformF(
            residual.conv1.weights, channels, channels);
      }
      if (!conv2_int8) {
        residual.conv2.weights = WinogradFilterTransformF(
            residual.conv2.weights, channels, channels);
      }
    }
    max_convolution_input_channels_ = std::max<size_t>(kInputPlanes, channels);
    max_convolution_output_channels_ = channels;
  }
  if (conv_policy_) {
#ifdef USE_AVX512_VNNI
    use_int8_conv_policy_ =
        use_nhwc_residual_tower_ && !attn_body_ && CpuSupportsAvx512Vnni();
#endif
    const size_t policy_channels = policy_weights.policy.biases.size();
    if (!use_int8_conv_policy_) {
      policy_weights.policy1.weights = WinogradFilterTransformF(
          policy_weights.policy1.weights, channels, channels);
      policy_weights.policy.weights = WinogradFilterTransformF(
          policy_weights.policy.weights, policy_channels, channels);
    }
    max_convolution_output_channels_ =
        std::max(max_convolution_output_channels_, policy_channels);
  }

  // 2. Build the network.
  if (num_residual_blocks_ > 0) {
    if (use_int8_input_conv_) {
      const bool hectoplies =
          nf.input() >= NF::INPUT_112_WITH_CANONICALIZATION_HECTOPLIES;
      AddLayer(std::make_unique<ConvLayer<use_eigen>>(
          weights_.input, kInputPlanes, 3, default_activation,
          &weights_.input.weights, hectoplies ? 1.0f : 0.01f));
    } else {
      AddLayer(std::make_unique<ConvLayer<use_eigen>>(
          weights_.input, kInputPlanes, 3, default_activation));
    }
    for (size_t i = 0; i < num_residual_blocks_; ++i) {
      const Int8Weights::Residual* res_i8 =
          (int8_weights_.has_value() && i < int8_weights_->residual.size())
              ? &int8_weights_->residual[i]
              : nullptr;
      AddLayer(std::make_unique<ResidualBlock<use_eigen>>(
          weights_.residual[i], channels, default_activation, use_int8_vnni_,
          use_nhwc_residual_tower_, res_i8));
    }
  }

  size_t body_channels = channels;
  if (attn_body_) {
    AddLayer(std::make_unique<AttentionBody<use_eigen>>(
        weights_, num_residual_blocks_ > 0 ? channels : kInputPlanes,
        num_residual_blocks_ > 0, is_pe_dense_embedding, default_activation,
        smolgen_activation, ffn_activation, use_int8_vnni_,
        int8_weights_ ? &(*int8_weights_) : nullptr));
    body_channels = weights_.ip_emb_b.size();
  }

  // Policy head.
  if (attn_policy_) {
    AddLayer(std::make_unique<AttentionPolicyHead<use_eigen>>(
        policy_weights, weights_.smolgen_w, body_channels, attn_body_,
        default_activation, smolgen_activation, ffn_activation, use_int8_vnni_,
        use_nhwc_residual_tower_ && !attn_body_));
    AddLayer(std::make_unique<PolicyMapLayer<use_eigen>>(
        kAttnPolicyMap, kAttentionPolicyOutputs, kAttentionPolicyOutputs));
  } else if (conv_policy_) {
    if (attn_body_) {
      throw Exception(
          "Convolutional policy head is not supported with an attention body.");
    }
    // Number of used planes with convolutional policy. The real number of
    // planes is higher because of padding.
    constexpr size_t kPolicyUsedPlanes = 73;
    if (use_int8_conv_policy_) {
      AddLayer(std::make_unique<ConvLayer<use_eigen>>(
          policy_weights.policy1, channels, 3, default_activation,
          &policy_weights.policy1.weights, 1.0f, /*dynamic_int8_nhwc=*/true,
          /*convert_output_to_nchw=*/false));
      const auto* policy_conv = AddLayer(std::make_unique<ConvLayer<use_eigen>>(
          policy_weights.policy, channels, 3, ACTIVATION_NONE,
          &policy_weights.policy.weights, 1.0f, /*dynamic_int8_nhwc=*/true,
          /*convert_output_to_nchw=*/true));
      AddLayer(std::make_unique<PolicyMapLayer<use_eigen>>(
          kConvPolicyMap, kPolicyUsedPlanes * kSquares,
          policy_conv->GetOutputSize()));
    } else {
      AddLayer(std::make_unique<ConvLayer<use_eigen>>(
          policy_weights.policy1, channels, 3, default_activation));
      const auto* policy_conv = AddLayer(std::make_unique<ConvLayer<use_eigen>>(
          policy_weights.policy, channels, 3, ACTIVATION_NONE));
      AddLayer(std::make_unique<PolicyMapLayer<use_eigen>>(
          kConvPolicyMap, kPolicyUsedPlanes * kSquares,
          policy_conv->GetOutputSize()));
    }
  } else {
    if (attn_body_) {
      throw Exception(
          "Classical policy head is not supported with an attention body.");
    }
    const auto* policy_conv = AddLayer(std::make_unique<ConvLayer<use_eigen>>(
        policy_weights.policy, channels, 1, default_activation));
    AddLayer(std::make_unique<DenseLayer<use_eigen>>(
        policy_weights.ip_pol_w, policy_weights.ip_pol_b,
        policy_conv->GetOutputSize(), ACTIVATION_NONE));
  }

  // Value head.
  AddLayer(std::make_unique<ValueHead<use_eigen>>(
      weights_.value_heads.at(value_head), body_channels, attn_body_, wdl_,
      default_activation));

  // Error head.
  if (wdl_err_) {
    AddLayer(std::make_unique<ValueHead<use_eigen>>(
        weights_.value_heads.at(error_head), body_channels, attn_body_, wdl_,
        default_activation, /*wdl_err=*/true));
  }

  // Moves left head.
  if (moves_left_) {
    const BaseLayer<use_eigen>* moves_left_input;
    if (attn_body_) {
      moves_left_input = AddLayer(std::make_unique<EmbeddingLayer<use_eigen>>(
          weights_.ip_mov_w, weights_.ip_mov_b, body_channels,
          default_activation));
    } else {
      moves_left_input = AddLayer(std::make_unique<ConvLayer<use_eigen>>(
          weights_.moves_left, channels, 1, default_activation));
    }
    const auto* moves_left_hidden =
        AddLayer(std::make_unique<DenseLayer<use_eigen>>(
            weights_.ip1_mov_w, weights_.ip1_mov_b,
            moves_left_input->GetOutputSize(), default_activation));
    AddLayer(std::make_unique<DenseLayer<use_eigen>>(
        weights_.ip2_mov_w, weights_.ip2_mov_b,
        moves_left_hidden->GetOutputSize(),
        ACTIVATION_RELU));  // Specifically Relu
  }

  // All INT8 layers have packed their own copies; release unpacked weights.
  int8_weights_.reset();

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
#ifdef USE_OPENBLAS
    int num_procs = openblas_get_num_procs();
    openblas_set_num_threads((use_int8_vnni_ && threads_ > 1) ? 1 : threads_);
    const char* core_name = openblas_get_corename();
    const char* config = openblas_get_config();
    CERR << "BLAS vendor: OpenBLAS.";
    CERR << "OpenBLAS [" << config << "].";
    CERR << "OpenBLAS found " << num_procs << " " << core_name << " core(s).";
#elif defined(USE_MKL)
    mkl_set_num_threads(threads_);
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
    const dnnl_version_t* ver = dnnl_version();
    CERR << "BLAS functions from DNNL version " << ver->major << "."
         << ver->minor << "." << ver->patch;
#elif defined(USE_ACCELERATE)
    CERR << "BLAS vendor: Apple vecLib.";
#endif
#if defined(USE_OPENBLAS) || defined(USE_MKL) || defined(USE_DNNL)
    CERR << "BLAS computation threads: " << threads_ << ".";
#endif
    CERR << "BLAS max batch size is " << max_batch_size_ << ".";
  }

  const char* ispc_status =
      kIspcCompiled
          ? "enabled (FP32 Winograd/LayerNorm/Activation + INT8 "
            "quantize/dequantize)"
          : "not built";
  CERR << "BLAS acceleration: vendor=" << BlasVendorName(use_eigen)
       << ", ISPC=" << ispc_status << ", AVX-512 VNNI="
       << (kAvx512VnniCompiled ? "compiled" : "disabled at build time")
       << " (CPU support: " << (CpuHasAvx512Vnni() ? "yes" : "no") << ").";

  if (int8_layers > 0 && use_int8_vnni_) {
    CERR << "Execution path: W8A8 INT8 for " << int8_layers
         << " layers (AVX-512 VNNI" << (kIspcCompiled ? " + ISPC" : "") << ").";
  } else if (proto_has_int8 && effective_precision == BlasPrecision::kFp32) {
    CERR << "Execution path: FP32 from dequantized INT8 weights ("
         << (use_eigen ? "eigen" : "blas") << ").";
  } else if (effective_precision == BlasPrecision::kInt8 &&
             !CpuSupportsAvx512Vnni()) {
    CERR << "Execution path: FP32 fallback ("
         << DescribeAvx512VnniUnavailableReason() << ").";
  } else if (effective_precision == BlasPrecision::kInt8 && int8_layers == 0) {
    CERR << "Execution path: FP32 fallback (net has no INT8 layers).";
  } else {
    CERR << "Execution path: FP32 (" << (use_eigen ? "eigen" : "blas")
         << (kIspcCompiled ? ", ISPC enabled" : "") << ").";
  }
}

template <bool use_eigen, BlasPrecision precision>
std::unique_ptr<Network> MakeBlasNetwork(const std::optional<WeightsFile>& w,
                                         const OptionsDict& options) {
  if (!w) {
    throw Exception("The " + std::string(use_eigen ? "eigen" : "blas") +
                    (precision == BlasPrecision::kInt8 ? "-int8" : "") +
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
  return std::make_unique<BlasNetwork<use_eigen>>(weights, options, precision);
}

template <bool use_eigen>
std::unique_ptr<Network> MakeBlasNetworkAuto(
    const std::optional<WeightsFile>& w, const OptionsDict& options) {
  const char* base = use_eigen ? "eigen" : "blas";
  if (!w) {
    throw Exception(std::string("The ") + base +
                    "-auto backend requires a network file.");
  }
  const bool int8_opt = options.GetOrDefault<bool>("int8", true);
  const bool has_int8 = WeightsHaveInt8(w->weights());
  const bool int8_supported = CpuSupportsAvx512Vnni();
  if (int8_opt && has_int8 && int8_supported) {
    CERR << "Switched to [" << base << "-int8]...";
    return MakeBlasNetwork<use_eigen, BlasPrecision::kInt8>(w, options);
  }
  if (!int8_opt) {
    CERR << "Switched to [" << base << "] (int8=false)...";
  } else if (has_int8 && !int8_supported) {
    CERR << DescribeAvx512VnniUnavailableReason() << "; falling back to ["
         << base << "]...";
  } else {
    CERR << "Switched to [" << base << "]...";
  }
  return MakeBlasNetwork<use_eigen, BlasPrecision::kFp32>(w, options);
}

template <bool use_eigen>
std::unique_ptr<Network> MakeBlasInt8Network(
    const std::optional<WeightsFile>& w, const OptionsDict& options) {
  return MakeBlasNetwork<use_eigen, BlasPrecision::kInt8>(w, options);
}

template <bool use_eigen>
std::unique_ptr<Network> MakeBlasFp32Network(
    const std::optional<WeightsFile>& w, const OptionsDict& options) {
  return MakeBlasNetwork<use_eigen, BlasPrecision::kFp32>(w, options);
}

#ifdef USE_BLAS
REGISTER_NETWORK("blas-auto", MakeBlasNetworkAuto<false>, 52)
REGISTER_NETWORK("blas", MakeBlasFp32Network<false>, 51)
REGISTER_NETWORK("blas-int8", MakeBlasInt8Network<false>, 50)
#endif
REGISTER_NETWORK("eigen-auto", MakeBlasNetworkAuto<true>, 49)
REGISTER_NETWORK("eigen", MakeBlasFp32Network<true>, 48)
REGISTER_NETWORK("eigen-int8", MakeBlasInt8Network<true>, 47)

}  // namespace
}  // namespace blas_backend
}  // namespace lczero
