/*
  This file is part of Leela Chess Zero.
  Copyright (C) 2018-2024 The LCZero Authors
  Copyright (C) 2023 Intel Corporation

  This program is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.

  This program is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with this program.  If not, see <https://www.gnu.org/licenses/>.

  SPDX-License-Identifier:GNU General Public License v3.0 or later
*/

#define DPCT_COMPAT_RT_VERSION 12020
#include <sycl/sycl.hpp>
#if defined(__INTEL_LLVM_COMPILER) && !defined(USE_CUBLAS) && \
    !defined(USE_HIPBLAS)
#include <sycl/ext/oneapi/experimental/device_architecture.hpp>
#endif
#include <algorithm>
#include <cassert>
#include <cmath>
#include <functional>
#include <list>
#include <memory>
#include <mutex>

#include "sycl_common.h"
#include "inputs_outputs.h"
#include "kernels.h"
#include "layers.h"
#include "neural/backends/shared/activation.h"
#include "neural/factory.h"
#include "neural/network_legacy.h"
#include "neural/tables/attention_policy_map.h"
#include "neural/tables/policy_map.h"
#include "utils/bititer.h"
#include "utils/exception.h"

namespace lczero {
using namespace sycldnn_backend;

namespace {

bool DeviceSupportsEsimdDp4a(const sycl::device& device, size_t min_local_mem_bytes) {
#if defined(__INTEL_LLVM_COMPILER) && !defined(USE_CUBLAS) && \
    !defined(USE_HIPBLAS)
  if (device.is_cpu() || !device.has(sycl::aspect::ext_intel_esimd)) {
    return false;
  }
  if (device.get_info<sycl::info::device::local_mem_size>() < min_local_mem_bytes) {
    return false;
  }
  try {
    const auto arch = device.get_info<
        sycl::ext::oneapi::experimental::info::device::architecture>();
    using sycl::ext::oneapi::experimental::architecture;
    // Intel Gen12+ (Tiger Lake and newer) GPUs with hardware DP4A support.
    // Use detail::max_intel_gpu_architecture so non-Intel GPU IDs (< x86_64) are excluded.
    // older GPUs (Gen9/Gen11) and non-Intel devices fall outside this range.
    return arch != architecture::unknown &&
           arch >= architecture::intel_gpu_tgllp && arch <= sycl::ext::oneapi::experimental::detail::max_intel_gpu_architecture;
  } catch (...) {
    return false;
  }
#else
  (void)device; (void)min_local_mem_bytes;
  return false;
#endif
}

bool DeviceSupportsEsimdInt8FlashAttn(const sycl::device& device) {
  return DeviceSupportsEsimdDp4a(device, 5632u);
}

bool ParseInt8FlashAttnOption(const OptionsDict& options, bool default_val,
                              bool* explicitly_set = nullptr) {
  auto try_key = [&](const char* key, bool* out) -> bool {
    if (options.Exists<bool>(key)) {
      *out = options.Get<bool>(key);
      return true;
    }
    if (options.Exists<int>(key)) {
      *out = options.Get<int>(key) != 0;
      return true;
    }
    return false;
  };
  bool val = default_val;
  if (try_key("int8_flash_attn", &val) || try_key("sage_attn", &val)) {
    if (explicitly_set != nullptr) *explicitly_set = true;
    return val;
  }
  if (explicitly_set != nullptr) *explicitly_set = false;
  return default_val;
}

}  // namespace

template <typename DataType>
class SyclNetwork;

static size_t getMaxAttentionHeadSize(
    const MultiHeadWeights::PolicyHead& weights, int N) {
  const size_t embedding_op_size = weights.ip_pol_b.size();
  const size_t policy_d_model = weights.ip2_pol_b.size();
  assert(policy_d_model == weights.ip3_pol_b.size());

  size_t encoder_d_model = 0;
  size_t encoder_dff = 0;

  if (weights.pol_encoder.size() > 0) {
    encoder_d_model = weights.pol_encoder[0].mha.q_b.size();
    encoder_dff = weights.pol_encoder[0].ffn.dense1_b.size();

    assert(encoder_d_model == weights.pol_encoder[0].mha.k_b.size());
    assert(encoder_d_model == weights.pol_encoder[0].mha.v_b.size());
    assert(embedding_op_size == weights.pol_encoder[0].ffn.dense2_b.size());
  }

  const size_t encoder_heads = weights.pol_encoder_head_count;

  size_t size =
      N * 64 *
      std::max(std::max(embedding_op_size, encoder_dff), policy_d_model);

  // size of matmul_qk matrix = encoder_heads_ * Batch * 64 * 64
  const size_t matmul_qk_size = encoder_heads * N * 64 * 64;
  const size_t output_size = N * (64 * 64 + 8 * 24);
  size = std::max(size, std::max(matmul_qk_size, output_size));

  size_t qkv_size = N * 64 * encoder_d_model;
  // We store qkv in single allocation, and other intermediate tensors are
  // sometimes stored by splitting an allocation into two halves.
  size = std::max(2 * size, 3 * qkv_size);
  return size;
}

static size_t getMaxAttentionBodySize(const MultiHeadWeights& weights, int N,
                                      bool use_int8_flash_attn = false) {
  const size_t embedding_op_size = weights.ip_emb_b.size();

  size_t encoder_d_model = 0;
  size_t encoder_dff = 0;

  if (weights.encoder.size() > 0) {
    encoder_d_model = weights.encoder[0].mha.q_b.size();
    encoder_dff = weights.encoder[0].ffn.dense1_b.size();

    assert(encoder_d_model == weights.encoder[0].mha.k_b.size());
    assert(encoder_d_model == weights.encoder[0].mha.v_b.size());
    assert(embedding_op_size == weights.encoder[0].ffn.dense2_b.size());
  }

  const size_t encoder_heads = weights.encoder_head_count;

  size_t size =
      N * 64 *
      std::max(std::max(embedding_op_size, encoder_dff), encoder_d_model);

  // size of matmul_qk matrix = encoder_heads_ * Batch * 64 * 64
  const size_t matmul_qk_size =
      (use_int8_flash_attn && !weights.has_smolgen) ? 0
                                                    : encoder_heads * N * 64 * 64;
  const size_t output_size = N * (64 * 64 + 8 * 24);
  size = std::max(size, std::max(matmul_qk_size, output_size));

  size_t qkv_size = N * 64 * encoder_d_model;
  // We store qkv in single allocation, and other intermediate tensors are
  // sometimes stored by splitting an allocation into two halves.
  size = std::max(2 * size, 3 * qkv_size);
  return size;
}

template <typename DataType>
class SyclNetworkComputation : public NetworkComputation {
 public:
  SyclNetworkComputation(SyclNetwork<DataType>* network, bool wdl,
                         bool moves_left);
  ~SyclNetworkComputation();

  void AddInput(InputPlanes&& input) override {
    if (batch_size_ >= network_->GetMaxBatchSize()) {
      throw Exception(
          "Batch size exceeds max_batch_size for SYCL INT8 backend.");
    }
    const auto iter_mask =
        &inputs_outputs_->input_masks_mem_shared_[batch_size_ * kInputPlanes];
    const auto iter_val =
        &inputs_outputs_->input_val_mem_shared_[batch_size_ * kInputPlanes];

    int i = 0;
    for (const auto& plane : input) {
      iter_mask[i] = plane.mask;
      iter_val[i] = plane.value;
      i++;
    }

    batch_size_++;
  }

  void ComputeBlocking() override;

  int GetBatchSize() const override { return batch_size_; }

  float GetQVal(int sample) const override {
    if (wdl_) {
      auto w = inputs_outputs_->op_value_mem_shared_[3 * sample + 0];
      auto l = inputs_outputs_->op_value_mem_shared_[3 * sample + 2];
      return w - l;
    }
    return inputs_outputs_->op_value_mem_shared_[sample];
  }

  float GetDVal(int sample) const override {
    if (wdl_) {
      auto d = inputs_outputs_->op_value_mem_shared_[3 * sample + 1];
      return d;
    }
    return 0.0f;
  }

  float GetPVal(int sample, int move_id) const override {
    return inputs_outputs_->op_policy_mem_[sample * kNumOutputPolicy + move_id];
  }

  float GetMVal(int sample) const override {
    if (moves_left_) {
      return inputs_outputs_->op_moves_left_mem_shared_[sample];
    }
    return 0.0f;
  }

 private:
  // Memory holding inputs, outputs.
  std::unique_ptr<InputsOutputs> inputs_outputs_;
  int batch_size_;
  bool wdl_;
  bool moves_left_;

  SyclNetwork<DataType>* network_;
};

template <typename DataType>
class SyclNetwork : public Network {
  using Traits = SyclPrecisionTraits<DataType>;
  using BufferType = typename Traits::DataType;
  static constexpr bool kEnableInt8 = Traits::kEnableInt8;

 public:
  SyclNetwork(const WeightsFile& file, const OptionsDict& options)
      : capabilities_{file.format().network_format().input(),
                      file.format().network_format().output(),
                      file.format().network_format().moves_left()} {
    MultiHeadWeights weights(file.weights());
    gpu_id_ = options.GetOrDefault<int>("gpu", 0);

    const auto nf = file.format().network_format();
    using NF = pblczero::NetworkFormat;
    conv_policy_ = nf.policy() == NF::POLICY_CONVOLUTION;
    attn_policy_ = nf.policy() == NF::POLICY_ATTENTION;
    attn_body_ = nf.network() == NF::NETWORK_ATTENTIONBODY_WITH_HEADFORMAT ||
                 nf.network() == NF::NETWORK_ATTENTIONBODY_WITH_MULTIHEADFORMAT;

    max_batch_size_ = options.GetOrDefault<int>("max_batch", 1024);

    // Get all available platforms
    auto platforms = sycl::platform::get_platforms();
    
    if (platforms.empty()) {
      throw Exception("No SYCL platform found.");
    }
    showPlatformInfo(platforms);
    
    // A vector to store all sycl devices.
    std::vector<sycl::device> devices;

    for (const auto& platform : platforms) {
       auto platform_devices = platform.get_devices();
       devices.insert(devices.end(), platform_devices.begin(), platform_devices.end());
    }

    if (gpu_id_ >= (int)devices.size() || gpu_id_ < 0)
      throw Exception("Invalid GPU Id: " + std::to_string(gpu_id_));
    
    // Is it a cpu device?
    is_cpu_ = devices[gpu_id_].is_cpu();
    // Get the number of compute units(execution units).
    compute_units_ = devices[gpu_id_].get_info<sycl::info::device::max_compute_units>();
    // Get context.
    sycl::context context{devices[gpu_id_]};
    auto exceptions_handler = [&] (sycl::exception_list exceptions) {
        for (std::exception_ptr const& e : exceptions) {
           try {
               std::rethrow_exception(e);
            } catch(sycl::exception const& e) {
				CERR 
                << "Caught asynchronous SYCL exception during GEMM:\n"
                << e.what() 
                << "\n ";
                std::terminate();
            }
        }
    };
    
    sycl_queue_ = new sycl::queue{context, devices[gpu_id_], 
              exceptions_handler, sycl::property_list{sycl::property::queue::in_order{}} };

    showDeviceInfo(*sycl_queue_);

    l2_cache_size_ =  sycl_queue_->get_device().get_info<sycl::info::device::local_mem_size>();

    allow_cache_opt_ = options.GetOrDefault<bool>("cache_opt", false);

    // Select GPU to run on (for *the current* thread).
    multi_stream_ = options.GetOrDefault<bool>("multi_stream", false);
    // Read both INT8 toggles unconditionally so they are valid backend options
    // for every SYCL net, even when the net does not use that path.
    const bool int8_input_conv_opt =
        options.GetOrDefault<bool>("int8_input_conv", true);
    const bool int8_ln_fusion_opt =
        options.GetOrDefault<bool>("int8_ln_fusion", true);
    bool esimd_dp4a_opt =
        options.GetOrDefault<bool>("esimd_dp4a", false);
    if (esimd_dp4a_opt &&
        !DeviceSupportsEsimdDp4a(sycl_queue_->get_device(), 4096u)) {
      CERR << "WARNING: esimd_dp4a requested, but this device does not support "
              "ESIMD DP4A kernels (requires Intel Gen12+ GPU with >= 4 KiB "
              "local memory); disabling esimd_dp4a.";
      esimd_dp4a_opt = false;
    }

    if constexpr (kEnableInt8) {
      bool has_int8_encoder_weights = false;
      for (const auto& enc : weights.encoder) {
        if (enc.mha.has_int8 && enc.ffn.has_int8) {
          has_int8_encoder_weights = true;
          break;
        }
      }
      bool has_int8_residual_weights = !weights.residual.empty();
      for (const auto& res : weights.residual) {
        if (!res.conv1.has_int8 || !res.conv2.has_int8) {
          has_int8_residual_weights = false;
          break;
        }
      }
      // Stage 6B-2: Winograd F2 dynamic trunk takes precedence over the
      // static oneDNN tower when every residual block carries winograd_f2.
      bool has_wino_f2_weights = !weights.residual.empty();
      for (const auto& res : weights.residual) {
        if (!res.conv1.winograd_f2 || !res.conv2.winograd_f2 ||
            !res.conv1.has_int8 || !res.conv2.has_int8 ||
            !res.conv1.dynamic_act || !res.conv2.dynamic_act) {
          has_wino_f2_weights = false;
          break;
        }
      }
      use_int8_ = has_int8_encoder_weights;
#ifdef USE_SYCL_DNNL
      use_int8_residual_ = has_int8_residual_weights && !has_wino_f2_weights;
      use_wino_f2_ = has_wino_f2_weights;
#endif
      if (!use_int8_ && !use_int8_residual_ && !use_wino_f2_) {
        CERR << "WARNING: sycl-int8 requested, but no usable INT8 layers were "
                "found in this net/build; running in FP16.";
      }
      bool has_any_int8_heads =
          weights.has_ip_emb_int8 || weights.has_ip_mov_int8 ||
          weights.has_ip1_mov_int8 || weights.has_ip2_mov_int8;
      for (const auto& kv : weights.policy_heads) {
        if (kv.second.has_attn_pol_int8 || kv.second.has_ip4_pol_int8 ||
            kv.second.policy1.has_int8 || kv.second.policy.has_int8) {
          has_any_int8_heads = true;
          break;
        }
      }
      for (const auto& kv : weights.value_heads) {
        if (kv.second.has_ip_val_int8 || kv.second.has_ip1_val_int8 ||
            kv.second.has_ip2_val_int8) {
          has_any_int8_heads = true;
          break;
        }
      }
      if ((use_int8_ || use_int8_residual_ || use_wino_f2_ ||
           has_any_int8_heads) &&
          multi_stream_) {
        CERR << "SYCL INT8: disabling multi_stream for shared INT8 scratch "
                "safety.";
        multi_stream_ = false;
      }
    }
    bool int8_flash_attn_explicit = false;
    bool int8_flash_attn_opt =
        ParseInt8FlashAttnOption(options, use_int8_, &int8_flash_attn_explicit);
    if (int8_flash_attn_opt &&
        !DeviceSupportsEsimdInt8FlashAttn(sycl_queue_->get_device())) {
      if (int8_flash_attn_explicit) {
        CERR
            << "WARNING: int8_flash_attn requested, but this device does not support "
               "ESIMD DP4A INT8 FlashAttention (requires Intel Gen12+ GPU with "
               ">= 6 KiB local memory); disabling INT8 FlashAttention.";
      }
      int8_flash_attn_opt = false;
    }

    // layout used by cuda backend is nchw.
    has_tensor_cores_ = false;
    constexpr bool fp16 = std::is_same<sycl::half, BufferType>::value;

    // dpct::device_info deviceProp = {};
    // sycl_queue_->get_device().get_device_info(deviceProp);


    if (fp16) {
      if (!sycl_queue_->get_device().has(sycl::aspect::fp16)) {
        throw Exception("Requested fp16 is not supported by the device");
      }
      CERR << "Using Fp16 "; 
    } else {
      CERR << "Using Fp32 ";
    }

    const int kNumInputPlanes = kInputPlanes;
    const int kNumFilters = (int)weights.input.biases.size();
    numBlocks_ = (int)weights.residual.size();
    numFilters_ = kNumFilters;

    num_encoder_blocks_ = (int)weights.encoder.size();
    if (attn_body_) {
      assert(weights.ip_emb_b.size() > 0);
    }

    // Warn if the memory required for storing transformed weights is
    // going to exceed 40% of total video memory, force custom_winograd off
    // if it's going to exceed 50% of memory.
    size_t residual_single_layer_weight_size =
        3 * 3 * kNumFilters * kNumFilters * sizeof(BufferType);
    size_t residual_weight_size =
        residual_single_layer_weight_size * numBlocks_ * 2;
    size_t transformed_residual_weight_size = residual_weight_size * 4;

    size_t global_mem_size = sycl_queue_->get_device().get_info<sycl::info::device::max_mem_alloc_size>();

    if (transformed_residual_weight_size > 0.4 * global_mem_size) {
      CERR << "WARNING: Low GPU video memory. You may run into OOM errors. Try "
              "using a smaller network.";
    }

    // Disable res block fusing for fp32 for now (not worth it)
    // TODO: make it work for filters not a multiple of 32.
    // Note that when used with SE, the optimization
    // works only when filter count is <= 384 (pre-Ampere), or less than 512
    // (Ampere)
    // It turns dynamically off based on filter count (see
    // ResidualBlock<BufferType>::Eval)
    // TODO: fix res_block_fusing.
    if (kNumFilters % 32 == 0 && std::is_same<sycl::half, BufferType>::value) {
      use_res_block_winograd_fuse_opt_ = false;
    } else {
      use_res_block_winograd_fuse_opt_ = false;
    }
    // Override if set in backend-opts.
#if  0
    if (options.Exists<bool>("res_block_fusing")) {
      use_res_block_winograd_fuse_opt_ = options.Get<bool>("res_block_fusing");
    }
#endif
    /*
    DPCT1005:86: The SYCL device version is different from CUDA Compute
    Compatibility. You may need to rewrite this code.
    */

    // 0. Check for SE.
    has_se_ = false;
    if (numBlocks_ && weights.residual[0].has_se) {
      has_se_ = true;
    }

    // Have some minumum as we also use this for transforming weights.
    size_t max_weight_size = 128 * 1024 * 1024;

    // parts from scratch allocation are suballocated to hold various weights
    // and biases when transforming winograd weights (one layer at a time), 128
    // MB is way more than that what we need but make sure it's at least 3x of
    // single layer's weight size to be safe.
    if (max_weight_size < 3 * residual_single_layer_weight_size)
        max_weight_size = 3 * residual_single_layer_weight_size;

     scratch_size_ = max_weight_size;

    // times size (4x4 block transformed into 6x6).
    if (numBlocks_ > 0) {
      const size_t transformed_tensor_size =
          (size_t)(max_batch_size_ * kNumFilters * 64 * (36.0 / 16.0) *
                   sizeof(BufferType));
      scratch_size_ = std::max(scratch_size_, 2 * transformed_tensor_size);
    }

    std::string policy_head =
        options.GetOrDefault<std::string>("policy_head", "vanilla");
    // Check that selected policy head exists.
    if (weights.policy_heads.count(policy_head) == 0) {
      throw Exception("The policy head you specified '" + policy_head +
                      "' does not exist in this net.");
    }
    std::string value_head =
        options.GetOrDefault<std::string>("value_head", "winner");
    // Check that selected value head exists.
    if (weights.value_heads.count(value_head) == 0) {
      throw Exception("The value head you specified '" + value_head +
                      "' does not exist in this net.");
    }

    // Attention policy head or body may need more memory
    const size_t attentionPolicySize =
        getMaxAttentionHeadSize(weights.policy_heads.at(policy_head),
                                max_batch_size_) *
        sizeof(BufferType);

    bool all_encoders_int8_flash = int8_flash_attn_opt && !weights.encoder.empty() &&
                             weights.encoder_head_count > 0;
    if (all_encoders_int8_flash) {
      for (const auto& enc : weights.encoder) {
        const int d_model = static_cast<int>(enc.mha.q_b.size());
        if (d_model % weights.encoder_head_count != 0 ||
            d_model / weights.encoder_head_count != 32) {
          all_encoders_int8_flash = false;
          break;
        }
      }
    }

    const size_t attentionBodySize =
        getMaxAttentionBodySize(weights, max_batch_size_,
                                all_encoders_int8_flash) *
        sizeof(BufferType);
    scratch_size_ = std::max(scratch_size_,
                             std::max(attentionPolicySize, attentionBodySize));

    scratch_mem_ = (void*)sycl::malloc_device(scratch_size_, *sycl_queue_);

    const bool mish_net = file.format().network_format().default_activation() ==
                          pblczero::NetworkFormat::DEFAULT_ACTIVATION_MISH;

    ActivationFunction act = mish_net ? ACTIVATION_MISH : ACTIVATION_RELU;

    // 2. Build the network, and copy the weights to GPU memory.

    // Input conv only used if there are residual blocks in the network
    if (numBlocks_ > 0) {
      bool embed_int8_input_conv = false;
#ifdef USE_SYCL_DNNL
      if constexpr (kEnableInt8) {
        if (use_int8_residual_) {
          embed_int8_input_conv = int8_input_conv_opt;
          int8_input_conv_embedded_ = embed_int8_input_conv;
        }
      }
#endif
      // Input.
      if (!embed_int8_input_conv) {
        auto inputConv = std::make_unique<FusedWinogradConvSELayer<BufferType>>(
            nullptr, kNumFilters, 8, 8, kNumInputPlanes, act, true, false,
            false, 0,  *sycl_queue_, use_res_block_winograd_fuse_opt_);

        inputConv->LoadWeights(&weights.input.weights[0],
                               &weights.input.biases[0], scratch_mem_);
        network_.emplace_back(std::move(inputConv));
      }

      // Residual block(s).
#ifdef USE_SYCL_DNNL
      if constexpr (kEnableInt8) {
        if (use_wino_f2_) {
          auto tower = std::make_unique<Int8WinogradF2Tower<BufferType>>(
              getLastLayer(), weights.residual, kNumFilters, act,
              *sycl_queue_);
          network_.emplace_back(std::move(tower));
        } else if (use_int8_residual_) {
          const bool hectoplies =
              nf.input() >= pblczero::NetworkFormat::
                                 INPUT_112_WITH_CANONICALIZATION_HECTOPLIES;
          const float plane109_scale = hectoplies ? 1.0f : 0.01f;
          auto tower = std::make_unique<Int8ResidualTower<BufferType>>(
              embed_int8_input_conv ? nullptr : getLastLayer(),
              weights.residual, kNumFilters, act, *sycl_queue_,
              embed_int8_input_conv ? &weights.input : nullptr,
              plane109_scale, esimd_dp4a_opt);
          CERR << "Using SYCL W8A8 INT8 residual tower ("
               << (esimd_dp4a_opt ? "hybrid ESIMD odd-B16 + oneDNN DP4A convs"
                                  : "oneDNN DP4A convs")
               << " + FP32 SE + FP16 input/heads)"
               << (embed_int8_input_conv ? " + SQ109 input conv."
                                         : ".");
          network_.emplace_back(std::move(tower));
        }
      }
      if (!use_int8_residual_ && !use_wino_f2_)
#endif
      for (int block = 0; block < numBlocks_; block++) {
        bool has_se = weights.residual[block].has_se;
        int se_k = (int)weights.residual[block].se.b1.size();

          /*
          if (use_res_block_winograd_fuse_opt_) {
            auto layer = std::make_unique<ResidualBlock<BufferType>>(
                getLastLayer(), kNumFilters, has_se, se_k,
                block == 0, block == (numBlocks_ - 1), act,
                deviceProp.sharedMemPerBlockOptin);
            layer->LoadWeights0(&weights.residual[block].conv1.weights[0],
                                &weights.residual[block].conv1.biases[0],
                                scratch_mem_);
            layer->LoadWeights1(&weights.residual[block].conv2.weights[0],
                                &weights.residual[block].conv2.biases[0],
                                scratch_mem_);
            if (has_se)
              layer->LoadSEWeights(&weights.residual[block].se.w1[0],
                                   &weights.residual[block].se.b1[0],
                                   &weights.residual[block].se.w2[0],
                                   &weights.residual[block].se.b2[0],
                                   scratch_mem_);
            network_.emplace_back(std::move(layer));
          } else { */
          auto conv1 = std::make_unique<FusedWinogradConvSELayer<BufferType>>(
              getLastLayer(), kNumFilters, 8, 8, kNumFilters, act, true, false,
              false, 0, *sycl_queue_);

          conv1->LoadWeights(&weights.residual[block].conv1.weights[0],
                             &weights.residual[block].conv1.biases[0],
                             scratch_mem_);
          network_.emplace_back(std::move(conv1));

          auto conv2 = std::make_unique<FusedWinogradConvSELayer<BufferType>>(
              getLastLayer(), kNumFilters, 8, 8, kNumFilters, act, true, true,
              has_se, se_k, *sycl_queue_);
          conv2->LoadWeights(&weights.residual[block].conv2.weights[0],
                             &weights.residual[block].conv2.biases[0],
                             scratch_mem_);
          if (has_se)
            conv2->LoadSEWeights(&weights.residual[block].se.w1[0],
                                 &weights.residual[block].se.b1[0],
                                 &weights.residual[block].se.w2[0],
                                 &weights.residual[block].se.b2[0],
                                 scratch_mem_);
          network_.emplace_back(std::move(conv2));
        //}
      }
      resi_last_ = getLastLayer();
    }

    if (attn_body_) {
      Activations activations;
      const auto smolgen_activation =
          file.format().network_format().smolgen_activation();
      activations.smolgen_activation =
          smolgen_activation == pblczero::NetworkFormat::ACTIVATION_DEFAULT
              ? act
              : static_cast<ActivationFunction>(smolgen_activation);
      const auto ffn_activation =
          file.format().network_format().ffn_activation();
      activations.ffn_activation =
          ffn_activation == pblczero::NetworkFormat::ACTIVATION_DEFAULT
              ? act
              : static_cast<ActivationFunction>(ffn_activation);
      activations.default_activation = act;

      auto attention_body = std::make_unique<AttentionBody<BufferType>>(
          weights, scratch_mem_, activations, numBlocks_,
          numBlocks_ > 0 ? kNumFilters : kInputPlanes, max_batch_size_,
          static_cast<InputEmbedding>(
              file.format().network_format().input_embedding()) ==
              InputEmbedding::INPUT_EMBEDDING_PE_DENSE,
          *sycl_queue_, use_int8_, int8_ln_fusion_opt, int8_flash_attn_opt);
      if (use_int8_) {
        CERR << "Using SYCL W8A8 INT8 Transformer trunk ("
             << (int8_flash_attn_opt ? "DP4A INT8 FlashAttention on D=32"
                                     : "FP16 attention matmuls")
             << "; smolgen/heads INT8 where calibrated).";
      }
      network_.emplace_back(std::move(attention_body));

      encoder_last_ = getLastLayer();
    }

    // Policy head.
    {
      MultiHeadWeights::PolicyHead& head = weights.policy_heads.at(policy_head);
      if (attn_policy_) {
        auto AttentionPolicy = std::make_unique<AttentionPolicyHead<BufferType>>(
            getLastLayer(), head, scratch_mem_, attn_body_, act,
            max_batch_size_, *sycl_queue_);
        network_.emplace_back(std::move(AttentionPolicy));

        auto policymap = std::make_unique<PolicyMapLayer<BufferType>>(
            getLastLayer(), kNumOutputPolicy, 1, 1, 64 * 64 + 8 * 24, true, *sycl_queue_);
        policymap->LoadWeights(kAttnPolicyMap, scratch_mem_);
        network_.emplace_back(std::move(policymap));

      } else {
        if (conv_policy_) {
          assert(!attn_body_);  // not supported with attention body
          // T74 Conv Policy INT8: policy1 (kind 12) + policy (kind 13) via
          // im2col + oneMKL INT8 GEMM. Stage 4B gate: STATIC sites only.
          // The dynamic (QCALv2) im2col path regresses vs static (-13% ABBA),
          // so it stays wired but gated off here and falls back to FP32
          // Winograd; re-enable by dropping the dynamic_act exclusion once
          // the perf gap closes. Trigger on QCALv1-calibrated static has_int8.
          if (head.policy1.has_int8 && head.policy.has_int8 &&
              !head.policy1.dynamic_act && !head.policy.dynamic_act) {
            CERR << "Using SYCL W8A8 INT8 policy convs (policy1+policy).";
            auto conv1 = std::make_unique<Int8ConvPolicy<BufferType>>(
                resi_last_, head.policy1, act, max_batch_size_,
                *sycl_queue_, scratch_mem_);
            network_.emplace_back(std::move(conv1));
            auto pol_channels = head.policy.biases.size();
            (void)pol_channels;
            auto conv2 = std::make_unique<Int8ConvPolicy<BufferType>>(
                getLastLayer(), head.policy, ACTIVATION_NONE,
                max_batch_size_, *sycl_queue_, scratch_mem_);
            network_.emplace_back(std::move(conv2));
          } else {
          auto conv1 = std::make_unique<FusedWinogradConvSELayer<BufferType>>(
              resi_last_, kNumFilters, 8, 8, kNumFilters, act, true, false,
              false, 0, *sycl_queue_);
          conv1->LoadWeights(&head.policy1.weights[0], &head.policy1.biases[0],
                             scratch_mem_);
          network_.emplace_back(std::move(conv1));

          auto pol_channels = head.policy.biases.size();

          // No relu
          auto conv2 = std::make_unique<FusedWinogradConvSELayer<BufferType>>(
              getLastLayer(), pol_channels, 8, 8, kNumFilters, ACTIVATION_NONE,
              true, false, false, 0, *sycl_queue_);
          conv2->LoadWeights(&head.policy.weights[0], &head.policy.biases[0],
                             scratch_mem_);
          network_.emplace_back(std::move(conv2));
          }

          auto policymap = std::make_unique<PolicyMapLayer<BufferType>>(
              getLastLayer(), kNumOutputPolicy, 1, 1, 73 * 8 * 8, false, *sycl_queue_);
          policymap->LoadWeights(kConvPolicyMap, scratch_mem_);

          network_.emplace_back(std::move(policymap));
        } else {
          assert(!attn_body_);  // not supported with attention body
          auto convPol = std::make_unique<Conv1Layer<BufferType>>(
              resi_last_, head.policy.biases.size(), 8, 8, kNumFilters, act,
              true, *sycl_queue_);
          convPol->LoadWeights(&head.policy.weights[0], &head.policy.biases[0],
                               scratch_mem_);
          network_.emplace_back(std::move(convPol));

          auto FCPol = std::make_unique<FCLayer<BufferType>>(
              getLastLayer(), head.ip_pol_b.size(), 1, 1, true,
              ACTIVATION_NONE, *sycl_queue_);
          FCPol->LoadWeights(&head.ip_pol_w[0], &head.ip_pol_b[0],
                             scratch_mem_);
          network_.emplace_back(std::move(FCPol));
        }
      }
    }

    // Value heads.
    {
      const MultiHeadWeights::ValueHead& head =
          weights.value_heads.at(value_head);
      wdl_ = file.format().network_format().value() ==
             pblczero::NetworkFormat::VALUE_WDL;

      BaseLayer<BufferType>* lastlayer = attn_body_ ? encoder_last_ : resi_last_;
      auto value_main = std::make_unique<ValueHead<BufferType>>(
          lastlayer, head, scratch_mem_, attn_body_, wdl_, act,
          max_batch_size_, *sycl_queue_);
      network_.emplace_back(std::move(value_main));
    }

    // Moves left head
    moves_left_ = (file.format().network_format().moves_left() ==
                   pblczero::NetworkFormat::MOVES_LEFT_V1) &&
                  options.GetOrDefault<bool>("mlh", true);
    if (moves_left_) {
      if (attn_body_) {
        auto embedded_mov = std::make_unique<EmbeddingLayer<BufferType>>(
            encoder_last_, weights.ip_mov_b, scratch_mem_,
            act, *sycl_queue_);
#if !defined(USE_CUBLAS) && !defined(USE_HIPBLAS)
        // Wave-3 P3b ip_mov (kind 20 sub 0, static W8A8).
        if (weights.has_ip_mov_int8) {
          embedded_mov->EnableInt8(weights.ip_mov_w_i8, weights.ip_mov_w_scales,
                                   weights.ip_mov_act_scale,
                                   weights.ip_mov_act_zp,
                                   weights.ip_mov_dynamic_act,
                                   max_batch_size_);
        }
#endif
        embedded_mov->LoadWeights(weights.ip_mov_w, scratch_mem_);
        network_.emplace_back(std::move(embedded_mov));
      } else {
        auto convMov = std::make_unique<Conv1Layer<BufferType>>(
            resi_last_, weights.moves_left.biases.size(), 8, 8, kNumFilters,
            act, true, *sycl_queue_);
        convMov->LoadWeights(&weights.moves_left.weights[0],
                             &weights.moves_left.biases[0], scratch_mem_);
        network_.emplace_back(std::move(convMov));
      }
      auto FCMov1 = std::make_unique<FCLayer<BufferType>>(
          getLastLayer(), weights.ip1_mov_b.size(), 1, 1, true, act, *sycl_queue_);
#if !defined(USE_CUBLAS) && !defined(USE_HIPBLAS)
      // Wave-3 P3b ip1_mov (kind 20 sub 1, static W8A8).
      if (weights.has_ip1_mov_int8) {
        FCMov1->EnableInt8(weights.ip1_mov_w_i8, weights.ip1_mov_w_scales,
                           weights.ip1_mov_act_scale, weights.ip1_mov_act_zp,
                           weights.ip1_mov_dynamic_act, max_batch_size_);
      }
#endif
      FCMov1->LoadWeights(&weights.ip1_mov_w[0], &weights.ip1_mov_b[0],
                          scratch_mem_);
      network_.emplace_back(std::move(FCMov1));

      auto FCMov2 = std::make_unique<FCLayer<BufferType>>(getLastLayer(), 1, 1, 1,
                                                          true, ACTIVATION_RELU, *sycl_queue_);
#if !defined(USE_CUBLAS) && !defined(USE_HIPBLAS)
      // Wave-3 P3d ip2_mov (kind 20 sub 2, dynamic-row W8A8).
      if (weights.has_ip2_mov_int8) {
        FCMov2->EnableInt8(weights.ip2_mov_w_i8, weights.ip2_mov_w_scales,
                           weights.ip2_mov_act_scale, weights.ip2_mov_act_zp,
                           weights.ip2_mov_dynamic_act, max_batch_size_);
      }
#endif
      FCMov2->LoadWeights(&weights.ip2_mov_w[0], &weights.ip2_mov_b[0],
                          scratch_mem_);
      network_.emplace_back(std::move(FCMov2));
    }

    // 3. Allocate GPU memory for running the network:
    //    - three buffers of max size are enough (one to hold input, second to
    //      hold output and third to hold skip connection's input).

    // size of input to the network
    size_t maxSize = max_batch_size_ * kNumInputPlanes * 64 * sizeof(BufferType);

    // take max size of all layers
    for (auto& layer : network_) {
      maxSize = std::max(maxSize, layer->GetOutputSize(max_batch_size_));
    }

    if ((attn_policy_ || use_res_block_winograd_fuse_opt_ || attn_body_) &&
        (scratch_size_ > maxSize)) {
      maxSize = scratch_size_;
    }

    if (!multi_stream_) {
      for (auto& mem : tensor_mem_) {
        // mem = (typename std::remove_reference<decltype(mem)>::type)
            mem = (BufferType *)sycl::malloc_device(maxSize, *sycl_queue_);
            sycl_queue_->memset(mem, 0, maxSize).wait();
      }
    }

    tensor_mem_size_ = multi_stream_ ? maxSize : 0;

    // Pre-allocate one InputsOutputs and retain it in the free pool so the
    // first computation reuses the warm USM allocations.
    std::unique_ptr<InputsOutputs> io = GetInputsOutputs();
    ReleaseInputsOutputs(std::move(io));
  }

  void forwardEval(InputsOutputs* io, int batchSize) {
    
    
    if (!multi_stream_) lock_.lock();

#ifdef DEBUG_RAW_NPS
    auto t_start = std::chrono::high_resolution_clock::now();
#endif

    // Expand packed planes to full planes.
    uint64_t* ipDataMasks = io->input_masks_mem_shared_;
    float* ipDataValues = io->input_val_mem_shared_;
    sycl::queue io_sycl_queue_ = io->q_ct1;

    BufferType* tensor_mem[3];
    void* scratch_mem;
    BufferType*** offset_pointers;
    BufferType*** head_offset_pointers;

    if (multi_stream_) {
      
      // We use tensor and scratch memory from InputOutputs (so that multiple
      // requests can run in parallel)
      for (int i = 0; i < 3; i++) tensor_mem[i] = (BufferType*)io->tensor_mem_[i];
      scratch_mem = io->scratch_mem_;
      offset_pointers = (BufferType***)&io->offset_pointers_;
      head_offset_pointers = (BufferType***)&io->head_offset_pointers_;
      // stream = io->stream_;
      // cublas = io->cublas_;
    } else {
      
      for (int i = 0; i < 3; i++) tensor_mem[i] = tensor_mem_[i];
      scratch_mem = scratch_mem_;
      offset_pointers = (BufferType***)&offset_pointers_;
      head_offset_pointers = (BufferType***)&head_offset_pointers_;
      // stream = &dpct::get_default_queue();  // default stream
      // cublas = cublas_;
    }

    
    bool fp16 = std::is_same<sycl::half, BufferType>::value;
    if (fp16) {
      expandPlanes_Fp16_NCHW((sycl::half*)(tensor_mem[0]), ipDataMasks, ipDataValues,
                             batchSize * kInputPlanes, io_sycl_queue_);
    } else {
      expandPlanes_Fp32_NCHW((float*)(tensor_mem[0]), ipDataMasks, ipDataValues,
                             batchSize * kInputPlanes, io_sycl_queue_);
    }
    

    float* opPol = io->op_policy_mem_gpu_;
    float* opVal = io->op_value_mem_shared_;
    float* opMov = io->op_moves_left_mem_shared_;

    

    // Figure out if the memory requirment for running the res block would fit
    // in the L2 cache.
    bool enableCacheOpt = false;
    BufferType* skip_connection =
        (int8_input_conv_embedded_ || !use_res_block_winograd_fuse_opt_)
            ? tensor_mem[2]
            : tensor_mem[1];

    // #if DPCT_COMPAT_RT_VERSION >= 11000
    const int pre_transform_tensor_size =
        batchSize * numFilters_ * 8 * 8 * sizeof(BufferType);
    const int transformed_tensor_size = pre_transform_tensor_size * 36 / 16;
    const int res_block_mem =
        transformed_tensor_size * 2 + pre_transform_tensor_size;

    // cudaStreamAttrValue stream_attribute = {};
    // stream_attribute.accessPolicyWindow.base_ptr = tensor_mem[2];
    // stream_attribute.accessPolicyWindow.num_bytes = res_block_mem;
    // stream_attribute.accessPolicyWindow.hitRatio = 1.0f;
    // stream_attribute.accessPolicyWindow.hitProp =
    // cudaAccessPropertyPersisting;
    // stream_attribute.accessPolicyWindow.missProp =
    // cudaAccessPropertyStreaming;

    // if (allow_cache_opt_ && use_res_block_winograd_fuse_opt_ &&
    //     (res_block_mem <= scratch_size_) && (res_block_mem <=
    //     l2_cache_size_)) {
    //  we can use a single alloc to hold all the required tensors, and enable
    //  persistent L2 caching on it
    /*
    DPCT1007:87: Migration of cudaStreamSetAttribute is not supported.
    */
    // cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow,
    // &stream_attribute);

     // enableCacheOpt = true;
    //  skip_connection =
    //      tensor_mem[2] + 2 * transformed_tensor_size / sizeof(BufferType);
   // }
    // #endif

    int l = 0;

    BufferType* flow = tensor_mem[0];
    BufferType* spare1 = tensor_mem[1];
    BufferType* spare2 = tensor_mem[2];
    

    if (numBlocks_ > 0) {
      // Input.
      network_[l++]->Eval(batchSize, skip_connection, tensor_mem[0], nullptr,
                          scratch_mem, scratch_size_, io_sycl_queue_, nullptr);  // input conv
      

      // Residual block(s).
      if constexpr (kEnableInt8) {
        if ((use_int8_residual_ || use_wino_f2_) &&
            !int8_input_conv_embedded_) {
          network_[l++]->Eval(batchSize, tensor_mem[2], tensor_mem[2], nullptr,
                              scratch_mem, scratch_size_, io_sycl_queue_, nullptr);
        }
      }
      if (!use_int8_residual_ && !use_wino_f2_) {
        for (int block = 0; block < numBlocks_; block++) {
          if (use_res_block_winograd_fuse_opt_) {
            network_[l++]->Eval(batchSize, tensor_mem[2], skip_connection,
                                nullptr, enableCacheOpt ? nullptr : scratch_mem,
                                scratch_size_, io_sycl_queue_, nullptr);  // block
          } else {
            network_[l++]->Eval(batchSize, tensor_mem[0], tensor_mem[2], nullptr,
                                scratch_mem, scratch_size_, io_sycl_queue_, nullptr);  // conv1

            network_[l++]->Eval(batchSize, tensor_mem[2], tensor_mem[0],
                                tensor_mem[2], scratch_mem, scratch_size_,
                                io_sycl_queue_, nullptr);  // conv2
          }
        }
      }

      flow = tensor_mem[2];
      spare1 = tensor_mem[0];
      spare2 = tensor_mem[1];
    }

    
    if (attn_body_) {
      network_[l++]->Eval(
          batchSize, tensor_mem[1],
          (numBlocks_ > 0) ? tensor_mem[2] : tensor_mem[0],
          (numBlocks_ > 0) ? tensor_mem[0] : tensor_mem[2], scratch_mem,
          scratch_size_, io_sycl_queue_,
          offset_pointers);  // Entire attention body of the network

      flow = tensor_mem[1];
      spare1 = tensor_mem[0];
      spare2 = tensor_mem[2];
    }

    // Policy head.
   
    if (attn_policy_) {
      
      network_[l++]->Eval(
          batchSize, spare1, flow, spare2, scratch_mem, scratch_size_, io_sycl_queue_,
          head_offset_pointers);  // Entire Attention policy head except for the
                                  // policy map
      if (fp16) {
        network_[l++]->Eval(batchSize, spare2, spare1, nullptr, scratch_mem,
                            scratch_size_, io_sycl_queue_, nullptr);  // policy map layer


        copyTypeConverted(opPol, (sycl::half*)spare2,
                          batchSize * kNumOutputPolicy,
                          io_sycl_queue_);  // POLICY output
      } else {
        network_[l++]->Eval(batchSize, (BufferType*)opPol, spare1, nullptr,
                            scratch_mem, scratch_size_, io_sycl_queue_, nullptr);  // policy map layer  // POLICY output
        
      }
 
    } else if (conv_policy_) {

      network_[l++]->Eval(batchSize, spare1, flow, nullptr, scratch_mem,
                          scratch_size_, io_sycl_queue_, nullptr);  // policy conv1

      network_[l++]->Eval(batchSize, spare2, spare1, nullptr, scratch_mem,
                          scratch_size_, io_sycl_queue_, nullptr);  // policy conv2

      if (fp16) {
        network_[l++]->Eval(batchSize, spare1, spare2, nullptr, scratch_mem,
                            scratch_size_, io_sycl_queue_, nullptr);  // policy map layer

        copyTypeConverted(opPol, (sycl::half*)(spare1),
                          batchSize * kNumOutputPolicy,
                          io_sycl_queue_);  // POLICY output


      } else {
        network_[l++]->Eval(batchSize, (BufferType*)opPol, spare2, nullptr,
                            scratch_mem, scratch_size_, io_sycl_queue_, nullptr);  
                            // policy map layer  // POLICY output
      }

    } else {
      
      network_[l++]->Eval(batchSize, spare1, flow, nullptr, scratch_mem,
                          scratch_size_, io_sycl_queue_, nullptr);  // pol conv

      if (fp16) {
        network_[l++]->Eval(batchSize, spare2, spare1, nullptr, scratch_mem,
                            scratch_size_, io_sycl_queue_, nullptr);  // pol FC

        copyTypeConverted(opPol, (sycl::half*)(spare2),
                          batchSize * kNumOutputPolicy,
                          io_sycl_queue_);  // POLICY
      } else {
        network_[l++]->Eval(batchSize, (BufferType*)opPol, spare1, nullptr,
                            scratch_mem, scratch_size_, io_sycl_queue_, nullptr);  // pol FC  // POLICY
      }
    }


    // value head
    if (fp16) {
      network_[l++]->Eval(batchSize, spare1, flow, spare2, scratch_mem,
                          scratch_size_, io_sycl_queue_, nullptr);  // value head

      copyTypeConverted(opVal, (sycl::half*)spare1, wdl_ ? 3 * batchSize : batchSize,
                        io_sycl_queue_);
    } else {
      network_[l++]->Eval(batchSize, (BufferType*)opVal, flow, spare2,
                          scratch_mem, scratch_size_, io_sycl_queue_, nullptr);  // value head
    }

    if (moves_left_) {

      // Moves left head
      network_[l++]->Eval(batchSize, spare1, flow, nullptr, scratch_mem,
                          scratch_size_, io_sycl_queue_, nullptr);  // moves conv or embedding

      network_[l++]->Eval(batchSize, spare2, spare1, nullptr, scratch_mem,
                          scratch_size_, io_sycl_queue_, nullptr);  // moves FC1

      // Moves left FC2
      if (fp16) {
        // TODO: consider fusing the bias-add of FC2 with format conversion.
        
        
        network_[l++]->Eval(batchSize, spare1, spare2, nullptr, scratch_mem,
                            scratch_size_, io_sycl_queue_, nullptr);
        

        copyTypeConverted(opMov, (sycl::half*)(spare1), batchSize, io_sycl_queue_);
      
      } else {

        network_[l++]->Eval(batchSize, (BufferType*)opMov, spare2, nullptr,
                            scratch_mem, scratch_size_, io_sycl_queue_, nullptr);

      }
    }
    
    // Copy policy output from device memory to host memory.
    auto event = io_sycl_queue_.memcpy(io->op_policy_mem_, io->op_policy_mem_gpu_, sizeof(float) * kNumOutputPolicy * batchSize);

    if (!multi_stream_) {
      // ReportCUDAErrors(
      //   DPCT_CHECK_ERROR(dpct::get_current_device().queues_wait_and_throw()));
      // The next thread can start using the GPU now.
      lock_.unlock();
    }

    event.wait();

    if (wdl_) {
      // Value softmax done cpu side.
      for (int i = 0; i < batchSize; i++) {
        float w = io->op_value_mem_shared_[3 * i + 0];
        float d = io->op_value_mem_shared_[3 * i + 1];
        float l = io->op_value_mem_shared_[3 * i + 2];
        float m = std::max({w, d, l});
        w = std::exp(w - m);
        d = std::exp(d - m);
        l = std::exp(l - m);
        float sum = w + d + l;
        w /= sum;
        l /= sum;
        d /= sum;
        io->op_value_mem_shared_[3 * i + 0] = w;
        io->op_value_mem_shared_[3 * i + 1] = d;
        io->op_value_mem_shared_[3 * i + 2] = l;
      }
    }
  }

  ~SyclNetwork() {
    if (scratch_mem_) 
        sycl::free(scratch_mem_, *sycl_queue_);
    if (!multi_stream_) {
      for (auto mem : tensor_mem_) {
        if (mem) 
          sycl::free(mem, *sycl_queue_);
      }
      if (offset_pointers_) 
          sycl::free(offset_pointers_, *sycl_queue_);
      if (head_offset_pointers_)
          sycl::free(head_offset_pointers_, *sycl_queue_);
      // cublas_ = nullptr;
    }
    delete sycl_queue_;
    sycl_queue_ = nullptr;
  }

  const NetworkCapabilities& GetCapabilities() const override {
    return capabilities_;
  }

  int GetMaxBatchSize() const { return max_batch_size_; }

  // Check if device is the cpu for thread handling.
  bool IsCpu() const override { return is_cpu_; }

  int GetThreads() const override { return 1 + multi_stream_; }

  int GetMiniBatchSize() const override {
     if (is_cpu_) return 47;
       // Simple heuristic that seems to work for a wide range of GPUs.
       return 2 * compute_units_;
    }
  
  std::unique_ptr<NetworkComputation> NewComputation() override {
    return std::make_unique<SyclNetworkComputation<DataType>>(
        this, wdl_, moves_left_);
  }

  std::unique_ptr<InputsOutputs> GetInputsOutputs() {
    std::lock_guard<std::mutex> lock(inputs_outputs_lock_);
    if (free_inputs_outputs_.empty()) {
      return std::make_unique<InputsOutputs>(
          max_batch_size_, wdl_, moves_left_, *sycl_queue_, tensor_mem_size_, scratch_size_,
          !has_tensor_cores_ && std::is_same<sycl::half, BufferType>::value);
    } else {
      std::unique_ptr<InputsOutputs> resource =
          std::move(free_inputs_outputs_.front());
      free_inputs_outputs_.pop_front();
      return resource;
    }
  }

  void ReleaseInputsOutputs(std::unique_ptr<InputsOutputs> resource) {
    std::lock_guard<std::mutex> lock(inputs_outputs_lock_);
    free_inputs_outputs_.push_back(std::move(resource));
  }


 private:
  const NetworkCapabilities capabilities_;
  int gpu_id_;
  int l2_cache_size_;
  int max_batch_size_;
  int compute_units_;
  bool wdl_;
  bool moves_left_;
  bool use_res_block_winograd_fuse_opt_;  // fuse operations inside the residual
                                          // tower
  bool multi_stream_;
  bool use_int8_ = false;
  bool int8_input_conv_embedded_ = false;
  bool use_int8_residual_ = false;
  bool use_wino_f2_ = false;
  bool allow_cache_opt_;  // try to fit residual block activations in L2 cache


  // Currently only one NN Eval can happen a time (we can fix this if needed
  // by allocating more memory).
  mutable std::mutex lock_;
  sycl::queue* sycl_queue_;
  bool is_cpu_;


  int numBlocks_;
  int numFilters_;
  bool has_se_;
  bool conv_policy_;
  bool attn_policy_;
  bool attn_body_;
  int num_encoder_blocks_;
  std::vector<std::unique_ptr<BaseLayer<BufferType>>> network_;
  BaseLayer<BufferType>* getLastLayer() { return network_.back().get(); }

  BaseLayer<BufferType>* resi_last_;
  BaseLayer<BufferType>* encoder_last_;

  size_t tensor_mem_size_;
  size_t scratch_size_;

  // this copy is used only for initialization when multi-stream is enabled
  void* scratch_mem_;
  // this is only used when multi-stream is disabled
  void** offset_pointers_ = nullptr;
  void** head_offset_pointers_ = nullptr;

  bool has_tensor_cores_;

  // not used when multi-steam is enabled
  // dpct::queue_ptr cublas_;
  BufferType* tensor_mem_[3];

  mutable std::mutex inputs_outputs_lock_;
  std::list<std::unique_ptr<InputsOutputs>> free_inputs_outputs_;

  void showDeviceInfo(const sycl::queue &mqueue) const {
    CERR << "Device-Info...";
    CERR << "Platform: " 
         << mqueue.get_device().get_platform().get_info<sycl::info::platform::name>() 
         << " selected";
    std::string device_type = mqueue.get_device().is_gpu() ? "GPU" : "CPU";
    CERR << device_type << ": " 
         << mqueue.get_device().get_info<sycl::info::device::name>();
    CERR << device_type << ": " 
         << mqueue.get_device().get_info<sycl::info::device::max_mem_alloc_size>() / (1024 * 1024) 
         << " MB (max allocation)";
    CERR << device_type << " clock frequency: " 
         << mqueue.get_device().get_info<sycl::info::device::max_clock_frequency>() 
         << " MHz";
    CERR << "L2 cache capacity: " 
         << mqueue.get_device().get_info<sycl::info::device::local_mem_size>() / (1024) 
         << " KB";
    CERR << "Global memory size: " 
         << mqueue.get_device().get_info<sycl::info::device::global_mem_size>() / (1024 * 1024) 
         << " MB";         
    CERR << "...Device-Info-End";
    }
    
    void showPlatformInfo(const std::vector<sycl::platform>& platforms) {
       CERR << "Platform-List...";
       for (size_t i = 0; i < platforms.size(); ++i) {
           std::string version = platforms[i].get_info<sycl::info::platform::version>();
           
           for (const auto& device : platforms[i].get_devices()) {
               std::string device_type;
               switch (device.get_info<sycl::info::device::device_type>()) {
                   case sycl::info::device_type::gpu: 
                       device_type = "GPU"; break;
                   case sycl::info::device_type::cpu: 
                       device_type = "CPU"; break;
                   default: 
                       device_type = "Other"; break;
                }
                CERR << "Platform " << i << " (version: " << version << "):" << device_type
                     << " (Name" << ": " 
                     << device.get_platform().get_info<sycl::info::platform::name>() << ")";
            }
        }
        
        CERR << "...Platform-List-End";
    }
};

template <typename DataType>
SyclNetworkComputation<DataType>::SyclNetworkComputation(
    SyclNetwork<DataType>* network, bool wdl, bool moves_left)
    : wdl_(wdl), moves_left_(moves_left), network_(network) {
  batch_size_ = 0;
  inputs_outputs_ = network_->GetInputsOutputs();
}

template <typename DataType>
SyclNetworkComputation<DataType>::~SyclNetworkComputation() {
  network_->ReleaseInputsOutputs(std::move(inputs_outputs_));
}

template <typename DataType>
void SyclNetworkComputation<DataType>::ComputeBlocking() {
  network_->forwardEval(inputs_outputs_.get(), GetBatchSize());
}

template <typename DataType>
std::unique_ptr<Network> MakeSyclNetwork(const std::optional<WeightsFile>& w,
                                         const OptionsDict& options) {
  if (!w) {
    throw Exception(
        std::string("The sycl") + SyclPrecisionTraits<DataType>::kBackendSuffix +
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
                      " is not supported by the SYCL backend.");
  }
  switch (nf.policy()) {
    case NF::POLICY_CLASSICAL:
    case NF::POLICY_CONVOLUTION:
    case NF::POLICY_ATTENTION:
      break;
    default:
      throw Exception("Policy format " + NF::PolicyFormat_Name(nf.policy()) +
                      " is not supported by the SYCL backend.");
  }
  switch (nf.value()) {
    case NF::VALUE_CLASSICAL:
    case NF::VALUE_WDL:
      break;
    default:
      throw Exception("Value format " + NF::ValueFormat_Name(nf.value()) +
                      " is not supported by the SYCL backend.");
  }
  switch (nf.moves_left()) {
    case NF::MOVES_LEFT_NONE:
    case NF::MOVES_LEFT_V1:
      break;
    default:
      throw Exception("Moves left head format " +
                      NF::MovesLeftFormat_Name(nf.moves_left()) +
                      " is not supported by the SYCL backend.");
  }
  switch (nf.default_activation()) {
    case NF::DEFAULT_ACTIVATION_RELU:
    case NF::DEFAULT_ACTIVATION_MISH:
      break;
    default:
      throw Exception("Default activation " +
                      NF::DefaultActivation_Name(nf.default_activation()) +
                      " is not supported by the SYCL backend.");
  }
  switch (nf.input_embedding()) {
    case NF::INPUT_EMBEDDING_NONE:
    case NF::INPUT_EMBEDDING_PE_MAP:
    case NF::INPUT_EMBEDDING_PE_DENSE:
      break;
    default:
      throw Exception("Input embedding " +
                      NF::InputEmbeddingFormat_Name(nf.input_embedding()) +
                      " is not supported by the SYCL backend.");
  }
  return std::make_unique<SyclNetwork<DataType>>(weights, options);
}

std::unique_ptr<Network> MakeSyclNetworkAuto(
    const std::optional<WeightsFile>& weights, const OptionsDict& options) {
  if (!weights) {
    throw Exception("The sycl-auto backend requires a network file.");
  }
  int gpu_id = options.GetOrDefault<int>("gpu", 0);

  // Enumerate devices in the same platform order as SyclNetwork so gpu_id
  // selects the same device under both sycl and sycl-auto.

  auto platforms = sycl::platform::get_platforms();
  if (platforms.empty()) {
    throw Exception("No SYCL platform found.");
  }
  std::vector<sycl::device> devices;
  for (const auto& platform : platforms) {
    auto platform_devices = platform.get_devices();
    devices.insert(devices.end(), platform_devices.begin(),
                   platform_devices.end());
  }
  if (gpu_id < 0 || gpu_id >= static_cast<int>(devices.size())) {
    throw Exception("Invalid GPU ID");
  }
  const bool has_fp16 = devices[gpu_id].has(sycl::aspect::fp16);
  const bool has_int8_enc = WeightsHaveInt8Encoders(weights->weights());
  const bool has_int8_res = WeightsHaveInt8Residual(weights->weights());
#ifdef USE_SYCL_DNNL
  constexpr bool kSyclDnnlAvailable = true;
#else
  constexpr bool kSyclDnnlAvailable = false;
#endif
  if (has_fp16 && (has_int8_enc || (kSyclDnnlAvailable && has_int8_res))) {
    CERR << "Switched to [sycl-int8]...";
    return MakeSyclNetwork<SyclInt8>(weights, options);
  }
  CERR << "Trying to switch to [sycl-fp16]...";
  if (has_fp16) {
    CERR << "Switched to [sycl-fp16]...";
    return MakeSyclNetwork<SyclFp16>(weights, options);
  } else {
    CERR << "Device does not support sycl-fp16";
  }
  CERR << "Switched to [sycl]...";
  return MakeSyclNetwork<SyclFp32>(weights, options);
}

REGISTER_NETWORK("sycl-auto", MakeSyclNetworkAuto, 132)
REGISTER_NETWORK("sycl-int8", MakeSyclNetwork<SyclInt8>, 131)
REGISTER_NETWORK("sycl-fp16", MakeSyclNetwork<SyclFp16>, 130)
REGISTER_NETWORK("sycl", MakeSyclNetwork<SyclFp32>, 129)

}  // namespace lczero
