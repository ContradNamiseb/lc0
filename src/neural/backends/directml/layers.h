/*
  This file is part of Leela Chess Zero.
  Copyright (C) 2026 The LCZero Authors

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
*/
#pragma once

// Layer classes for the DirectML backend, following the CUDA backend's
// architecture (cuda/layers.h) as closely as DirectML's execution model
// allows:
//
//   - namespace lczero::directml_backend, mirroring lczero::cudnn_backend;
//   - a BaseLayer<DataType> contract with one Eval() per layer that takes
//     (N, output, input, input2, scratch, ...) exactly like the CUDA/SYCL
//     Eval signatures -- the pointers are DmlPtrs (resource + offset) into
//     the shared arenas because D3D12 binding needs the resource identity;
//   - layers own only weights and compiled operators; activation memory is
//     provided by the caller, "The Layer objects only hold memory for
//     weights, biases, etc; memory for input and output tensors is provided
//     by caller of Eval" (cuda/layers.h);
//   - the network holds the topology as a flat vector of layers built in
//     execution order and calls Eval sequentially with tensor_mem_[3] style
//     buffer rotation.
//
// What is fundamentally different from CUDA: a DirectML layer's math is not
// hand-written kernels but a dml::Graph built once per (layer, batch size)
// and compiled into an IDMLCompiledOperator -- DirectML has no graph capture,
// so per-N compilation (lazy, cached) replaces CUDA graph replay. The two
// pieces that have no DirectML primitive stay hand-written HLSL compute
// shaders in the CUDA kernel tradition: the KDA recurrence (a sequential
// scan) and the attention policy finalize (an interleave). The
// expand-planes and attention-input-preprocess shuffles also run as HLSL
// here rather than as DML transpose graphs, mirroring the SYCL kernels they
// are ported from.

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <unordered_map>
#include <vector>

#include <d3d12.h>
#include <directml.h>
#include <wrl/client.h>

#include "neural/backends/directml/dml_common.h"
#include "neural/backends/shared/activation.h"
#include "utils/exception.h"
#include "neural/network_legacy.h"

namespace lczero {
namespace directml_backend {

// Compiles an HLSL compute shader to bytecode, memoising the result. FXC
// dominates backend startup -- kda_recurrence.hlsl alone takes ~5.2s because
// it is specialised on key_dim/value_dim and unrolls a 64-step scan -- and a
// net compiles that shader once per KDA encoder, identically each time.
// Declared here rather than kept file-local so the cache's behaviour can be
// asserted directly by tests instead of inferred from timing.
ComPtr<ID3DBlob> CompileHlsl(
    const char* source, size_t source_len, const char* filename,
    const char* entry_point, bool fp16,
    const std::vector<std::pair<std::string, std::string>>& extra_defines = {});

// DXC availability probe (dxcompiler.dll is loaded dynamically). Declared
// here so network construction can gate the SM 6.4 DP4A paths on it.
bool DxcAvailable();

// Observability for the shader cache above. Counters are process-wide and
// monotonic; Size()/Capacity() describe the bound.
namespace shader_cache {
// Builds the cache key from every input D3DCompile receives. Exposed so the
// key can be tested directly: a key that silently drops a field returns a
// wrong blob rather than merely missing it, and fields that are constant
// today (target, flags) still belong in it so a future change cannot alias
// two different compilations onto one blob.
std::string MakeKey(
    const char* source, size_t source_len, const char* filename,
    const char* entry_point, const char* target, uint32_t flags,
    const std::vector<std::pair<std::string, std::string>>& effective_macros);

int Attempts();     // D3DCompile invocations, counted before the call so a
                    // compile that fails is still an attempt. Concurrent
                    // callers of one key share a single attempt, whether it
                    // succeeds or fails.
int Hits();         // calls answered without compiling: from a retained blob,
                    // or by joining an in-flight compile that then succeeded
size_t Size();      // successful blobs currently retained
size_t Capacity();  // maximum retained. Past this a shader still compiles and
                    // is returned, it is just not stored -- but concurrent
                    // callers still share one attempt, because deduplication
                    // of in-flight work is independent of retention.
size_t InFlight();  // compiles currently running; transient, never bounded
size_t Waiting();   // callers blocked on another caller's flight
// Test-only seam: runs in the owning call after its flight is registered and
// before D3DCompile. Lets a test hold a flight open until waiters have
// provably joined, so single-flight assertions are deterministic rather than
// dependent on threads happening to overlap. Pass {} to clear.
void SetFlightHookForTesting(std::function<void()> hook);
void ResetForTesting();  // quiescent-test-only: drops retained blobs and
                         // zeroes counters. It cannot cancel a running
                         // compile, so callers must join their threads first;
                         // it asserts nothing is in flight.
}  // namespace shader_cache


// Debug aid (LC0_DUMP_BODY): AttentionBody records a copy of its embedding
// output and each encoder's output into readback buffers; forwardEval drains
// them once the fence has signalled and writes them as raw floats, so they
// can be diffed against the BLAS reference's dumps of the same stages to see
// which layer first diverges. Empty and inert unless the variable is set.
struct BodyDump {
  std::string stage;
  Microsoft::WRL::ComPtr<ID3D12Resource> readback;
  uint64_t bytes;
};
// #835 stage 7: dumps are collected per network (DmlExecScope::body_dumps),
// no process-global registry — two live networks cannot mix their files.

using Microsoft::WRL::ComPtr;

template <typename DataType>
class EncoderBlock;

// ---------------------------------------------------------------------------
// Minimal host-side fp16: lc0's other backends use cuda_fp16/sycl::half; this
// backend needs the same "storage type with float conversion" and nothing
// more (weights are converted on the host at load, activations live on the
// GPU in DML FLOAT16 tensors).
struct alignas(2) DmlHalf {
  uint16_t bits;
  DmlHalf() = default;
  explicit DmlHalf(float f);
  operator float() const;
};
static_assert(sizeof(DmlHalf) == 2);

template <typename DataType>
constexpr DML_TENSOR_DATA_TYPE DmlTensorType() {
  return std::is_same<DataType, DmlHalf>::value
             ? DML_TENSOR_DATA_TYPE_FLOAT16
             : DML_TENSOR_DATA_TYPE_FLOAT32;
}

// ---------------------------------------------------------------------------
// Collects weight tensors during layer construction and flushes them to the
// GPU in one command-list pass after the whole topology is built -- the
// DirectML equivalent of the CUDA backend's scratch-staged weight uploads
// (fp32 host data converted to DataType at upload time).
class DmlWeightUploader {
 public:
  struct Pending {
    DmlPtr dest;
    // Owned copy of the source bytes. The uploader must own them because the
    // flush happens after the whole topology is built -- borrowing the
    // caller's pointer dangles when the caller passes a temporary (this
    // exact bug shipped garbage gather indices that hung debugging for a
    // day: a ctor-local vector freed before FlushWeights ran).
    std::vector<uint8_t> owned;
    size_t bytes;
    bool is_float;  // convert fp32 -> DataType at flush; else raw bytes
  };

  explicit DmlWeightUploader(DmlArena* arena) : arena_(arena) {}

  DmlPtr Add(const std::vector<float>& floats) {
    DmlPtr p = arena_->Allocate(floats.size() * sizeof(float));
    if (!floats.empty()) {
      Pending entry;
      entry.dest = p;
      const size_t bytes = floats.size() * sizeof(float);
      entry.owned.assign(reinterpret_cast<const uint8_t*>(floats.data()),
                         reinterpret_cast<const uint8_t*>(floats.data()) + bytes);
      entry.bytes = bytes;
      entry.is_float = true;
      pending_.push_back(std::move(entry));
    }
    return p;
  }
  // Raw (already-typed) bytes, e.g. the uint32 policy-map indices.
  DmlPtr AddRaw(const void* data, size_t bytes) {
    DmlPtr p = arena_->Allocate(bytes);
    Pending entry;
    entry.dest = p;
    entry.owned.assign(static_cast<const uint8_t*>(data),
                       static_cast<const uint8_t*>(data) + bytes);
    entry.bytes = bytes;
    entry.is_float = false;
    pending_.push_back(std::move(entry));
    return p;
  }

  const std::vector<Pending>& pending() const { return pending_; }
  size_t entry_count() const { return pending_.size(); }

 private:
  DmlArena* arena_;
  std::vector<Pending> pending_;
};

// ---------------------------------------------------------------------------
// Base class for all layers: the cuda/layers.h BaseLayer contract with the
// sycl::queue replaced by a DmlExecScope (command list + transient arena).

// #835 stage 5: once load-time precompile has run, an Eval that finds no
// graph for its batch is a broken invariant, not a recoverable condition --
// building a dml::Graph between bound dispatches is what poisons later
// CreateOperator calls on this driver (docs/directml-handoff.md section 3),
// so every Eval-time lookup goes through here and fails loudly and by name.
template <typename Map>
DmlCompiledOp& RequireCompiled(Map& map, int N, const char* what) {
  auto it = map.find(N);
  if (it == map.end()) {
    throw Exception(std::string("directml backend: ") + what +
                    " graph for batch " + std::to_string(N) +
                    " was never precompiled; EnsureCompiled must have run at "
                    "load time for every ladder rung (stage-5 invariant)");
  }
  return it->second;
}

template <typename DataType>
class BaseLayer {
 public:
  int GetC() const { return C; }
  int GetH() const { return H; }
  int GetW() const { return W; }
  size_t GetOutputSize(int N) const {
    return sizeof(DataType) * (size_t)N * C * H * W;
  }

  BaseLayer(int c, int h, int w, BaseLayer* ip) : C(c), H(h), W(w), input_(ip) {}
  virtual ~BaseLayer() = default;

  // #835 stage 6: stable name for diagnostics (gate throws, SetName, trace).
  // Literal-charged, never mangled: messages must survive rebuilds and read
  // the same in a log line as in this file.
  virtual const char* DebugName() const { return "layer"; }

  virtual void Eval(int N, DmlPtr output, DmlPtr input, DmlPtr input2,
                    DmlPtr scratch, size_t scratch_size,
                    DmlExecScope& scope) = 0;

  // Compiles this layer's per-batch-size graphs WITHOUT recording GPU work.
  // Called once per ladder rung at load time ONLY: on this driver,
  // interleaving diverse-shape graph builds with bound dispatches poisons
  // later CreateOperator calls (see docs/directml-handoff.md section 3), so
  // all compilation must finish before dispatching begins. #835 stage 5
  // retired the last Eval-time fallback builds: an Eval that finds no
  // compiled graph throws by name (RequireCompiled), and forwardEval checks
  // CompiledForBatch before recording anything.
  virtual void EnsureCompiled(int N, DmlExecScope& scope) {}

  // True iff every graph this layer (and its sub-layers) dispatches for a
  // batch of N already exists. The precompile invariant is stated in terms
  // of this: forwardEval refuses to record against a layer it returns false
  // for. Overrides must mirror exactly what EnsureCompiled populates.
  virtual bool CompiledForBatch(int N) const { return false; }

 protected:
  BaseLayer* input_;
  int C;  // Output tensor dimensions.
  int H;
  int W;
};

// Fully connected layer over a flattened [N, C*H*W] input, exactly the
// cuda/layers.h FCLayer semantics: out = act(x @ W^T + b).
template <typename DataType>
class FCLayer : public BaseLayer<DataType> {
 public:
  FCLayer(BaseLayer<DataType>* ip, int C, int H, int W, bool bias,
          ActivationFunction activation, const std::vector<float>& weights,
          const std::vector<float>& biases, DmlWeightUploader& uploader);
  void Eval(int N, DmlPtr output, DmlPtr input, DmlPtr input2, DmlPtr scratch,
            size_t scratch_size, DmlExecScope& scope) override;
  void EnsureCompiled(int N, DmlExecScope& scope) override;
  const char* DebugName() const override { return "fc"; }
  bool CompiledForBatch(int N) const override { return compiled_.count(N) != 0; }

 private:
  const bool use_bias_;
  const ActivationFunction act_;
  DmlPtr weights_;  // [M, K] row-major
  DmlPtr biases_;   // [M]
  std::unordered_map<int, DmlCompiledOp> compiled_;
};

// Square-embedding layer: GEMM over tokens without flattening H/W --
// [N*64, K] -> [N*64, M], the sycl/layers.h EmbeddingLayer semantics. Used
// as the moves-left embedding for attention-body nets.
template <typename DataType>
class EmbeddingLayer : public BaseLayer<DataType> {
 public:
  EmbeddingLayer(BaseLayer<DataType>* ip, int C, int H, int W, bool bias,
                 ActivationFunction activation,
                 const std::vector<float>& weights,
                 const std::vector<float>& biases,
                 DmlWeightUploader& uploader);
  void Eval(int N, DmlPtr output, DmlPtr input, DmlPtr input2, DmlPtr scratch,
            size_t scratch_size, DmlExecScope& scope) override;
  void EnsureCompiled(int N, DmlExecScope& scope) override;
  const char* DebugName() const override { return "embedding"; }
  bool CompiledForBatch(int N) const override { return compiled_.count(N) != 0; }

 private:
  const bool use_bias_;
  const ActivationFunction act_;
  DmlPtr weights_;
  DmlPtr biases_;
  std::unordered_map<int, DmlCompiledOp> compiled_;
};

// Maps the attention policy rows ([N, 64*64 + 8*24]) or conv policy planes
// to 1858 policy logits via a uint32 gather table (the short map converted
// at load), replacing the CUDA PolicyMapLayer kernel.
template <typename DataType>
class PolicyMapLayer : public BaseLayer<DataType> {
 public:
  PolicyMapLayer(BaseLayer<DataType>* ip, int usedSize, bool attention,
                 const short* cpuWeight, DmlWeightUploader& uploader);
  void Eval(int N, DmlPtr output, DmlPtr input, DmlPtr input2, DmlPtr scratch,
            size_t scratch_size, DmlExecScope& scope) override;
  void EnsureCompiled(int N, DmlExecScope& scope) override;
  const char* DebugName() const override { return "policy-map"; }
  bool CompiledForBatch(int N) const override { return compiled_.count(N) != 0; }

 private:
  int used_size_;
  // Host-owned copy of the inverse gather table. DmlWeightUploader::AddRaw
  // only records the pointer (upload happens later in FlushWeights), so the
  // bytes must outlive layer construction -- a ctor-local vector dangles.
  std::vector<uint32_t> indices_host_;
  DmlPtr indices_;  // uint32 [kNumOutputPolicy]
  std::unordered_map<int, DmlCompiledOp> compiled_;
};

// SM 6.4 DP4A INT8 Winograd F(2x2,3x3) dynamic trunk conv dispatcher
// (shaders/dp4a_winograd_f2.hlsl). Fused three-pass flow per conv:
//   Pass 1: input transform V = B^T d B + per-point-per-tile dynamic
//           symmetric int8 quantize  (FP32 NCHW -> V_q + row_scales);
//   Pass 2: batched 16-point INT8 GEMM, one dispatch with z = point
//           (V_q x U_q -> int32 M);
//   Pass 3a: dequant + inverse Y = A^T M A + bias + act -> FP32 NCHW
//            (conv1); Pass 3b: dequant + inverse + bias -> FP32 NCHW h2
//            (conv2; skip-add/act/SE handled by the existing SeTailLayer).
// U_q is row-major [16, Cout, Cin] int8 straight from the qcal site;
// w_scales [16, Cout] FP32 + bias[Cout] upload as float2 {scale, bias}.
class Dp4aWinogradF2Layer {
 public:
  Dp4aWinogradF2Layer(ID3D12Device* device, uint32_t channels,
                      ActivationFunction activation);

  void RecordTransformQuantize(ID3D12GraphicsCommandList* command_list,
                               uint32_t batch, DmlPtr src_nchw, DmlPtr dst_vq,
                               DmlPtr dst_row_scales);
  void RecordGemm(ID3D12GraphicsCommandList* command_list, uint32_t batch,
                  DmlPtr vq, DmlPtr uq, DmlPtr dst_m);
  void RecordInverseAct(ID3D12GraphicsCommandList* command_list,
                        uint32_t batch, DmlPtr m, DmlPtr row_scales,
                        DmlPtr scale_bias, DmlPtr dst_nchw);
  void RecordInverseBias(ID3D12GraphicsCommandList* command_list,
                         uint32_t batch, DmlPtr m, DmlPtr row_scales,
                         DmlPtr scale_bias, DmlPtr dst_nchw);

 private:
  uint32_t channels_ = 0;  // == cout == cin (square residual convs).
  ComPtr<ID3D12Device> device_;
  ComPtr<ID3D12RootSignature> tq_root_signature_;
  ComPtr<ID3D12PipelineState> tq_pso_;
  ComPtr<ID3D12RootSignature> gemm_root_signature_;
  ComPtr<ID3D12PipelineState> gemm_pso_;
  ComPtr<ID3D12RootSignature> inv_root_signature_;
  ComPtr<ID3D12PipelineState> inv_act_pso_;
  ComPtr<ID3D12PipelineState> inv_bias_pso_;
};

// NCHW 3x3 (pad 1) or 1x1 (pad 0) convolution with bias, the CUDA/SYCL
// ConvLayer equivalent. Input is [N, Cin, 8, 8], output [N, Cout, 8, 8];
// weights are OIHW with BN pre-folded by MultiHeadWeights.
template <typename DataType>
class ConvLayer : public BaseLayer<DataType> {
 public:
  ConvLayer(BaseLayer<DataType>* ip, int C, int H, int W, int kernel_size,
            bool bias, ActivationFunction activation,
            const std::vector<float>& weights, const std::vector<float>& biases,
            DmlWeightUploader& uploader, bool input_nhwc = false,
            bool output_nhwc = false);
  void Eval(int N, DmlPtr output, DmlPtr input, DmlPtr input2, DmlPtr scratch,
            size_t scratch_size, DmlExecScope& scope) override;
  void EnsureCompiled(int N, DmlExecScope& scope) override;
  const char* DebugName() const override { return "conv"; }
  bool CompiledForBatch(int N) const override {
    return compiled_.count(N) != 0;
  }

 private:
  const int kernel_size_;
  const bool use_bias_;
  const ActivationFunction act_;
  // NHWC (InterleavedChannel) layout for the input and/or output of this
  // conv; only the conv tower uses it, behind ctx.conv_nhwc().
  const bool input_nhwc_;
  const bool output_nhwc_;
  DmlPtr weights_;
  DmlPtr biases_;
  std::unordered_map<int, DmlCompiledOp> compiled_;
};

class SeTailLayer;
class Dp4aConv3x3Layer;

// Dynamic per-position INT8 3x3 convolution for the convolution policy head
// (QCALv2 POLICY_CONV sites): FP32 NCHW input -> dynamic per-position
// quantized padded NHWC + dynamic conv -> FP32 NCHW output. One instance per
// policy conv (policy1 with activation, policy without). FP32 only.
template <typename DataType>
class Dp4aPolicyConvLayer : public BaseLayer<DataType> {
 public:
  Dp4aPolicyConvLayer(BaseLayer<DataType>* ip, int cin, int cout,
                      ActivationFunction activation,
                      const BaseWeights::ConvBlock& conv,
                      DmlWeightUploader& uploader, DmlDeviceContext& ctx);
  void Eval(int N, DmlPtr output, DmlPtr input, DmlPtr input2, DmlPtr scratch,
            size_t scratch_size, DmlExecScope& scope) override;
  void EnsureCompiled(int N, DmlExecScope& scope) override {}
  const char* DebugName() const override { return "dp4a-policy-conv"; }
  bool CompiledForBatch(int N) const override { return true; }

 private:
  int cin_;
  int cout_;
  ActivationFunction act_;
  DmlPtr weights_i8_, sb_;
  std::unique_ptr<Dp4aConv3x3Layer> conv_;
};

// One SE-ResNet block: conv1 + act, conv2, optional squeeze-excite, then
// act(h2 + x). Mirrors the SYCL/CUDA ResidualBlock as one fused graph.
template <typename DataType>
class ResidualBlock : public BaseLayer<DataType> {
 public:
  // One residual block's weights. A ResidualBlock layer may own a chain of
  // these when res_chain > 1 or 0 (whole tower).
  struct BlockWeights {
    bool has_se = false;
    int se_k = 0;
    DmlPtr conv1_w, conv1_b, conv2_w, conv2_b;
    DmlPtr se_w1, se_b1, se_w2, se_b2;
    // Optional SM 6.4 DP4A INT8 payload for single-block W8A8 residual convs.
    bool has_dp4a = false;
    DmlPtr conv1_w_i8, conv1_sb, conv2_w_i8, conv2_sb;
    float conv1_inv_scale = 0.0f;
    uint32_t conv1_zp = 0;
    uint32_t conv1_s_pad = 0;
    float conv2_inv_scale = 0.0f;
    uint32_t conv2_zp = 0;
    uint32_t conv2_s_pad = 0;
    // Stage 6B: per-point Winograd F(2x2,3x3) dynamic INT8 payload.
    // U_q [16, C, C] int8 row-major + float2 {w_scale, bias} [16, C].
    bool has_wino = false;
    DmlPtr conv1_w_wino, conv1_sb_wino, conv2_w_wino, conv2_sb_wino;
  };

  ResidualBlock(BaseLayer<DataType>* ip, int C,
                const MultiHeadWeights::Residual& weights, int se_k,
                ActivationFunction activation, DmlWeightUploader& uploader,
                DmlDeviceContext& ctx);
  ResidualBlock(BaseLayer<DataType>* ip, int C,
                const std::vector<MultiHeadWeights::Residual>& residuals,
                size_t begin, size_t count, ActivationFunction activation,
                DmlWeightUploader& uploader, DmlDeviceContext& ctx);
  void Eval(int N, DmlPtr output, DmlPtr input, DmlPtr input2, DmlPtr scratch,
            size_t scratch_size, DmlExecScope& scope) override;
  void EnsureCompiled(int N, DmlExecScope& scope) override;
  const char* DebugName() const override { return "res-block"; }
  bool CompiledForBatch(int N) const override {
    return wino_int8_ || dp4a_int8_ || compiled_.count(N) != 0;
  }

 private:
  void MaybeInitSeTail(int C, ActivationFunction activation,
                       DmlDeviceContext& ctx);
  void MaybeInitDp4a(int C, ActivationFunction activation,
                     DmlDeviceContext& ctx);
  void MaybeInitWino(int C, ActivationFunction activation,
                     DmlDeviceContext& ctx);
  const ActivationFunction act_;
  std::vector<BlockWeights> blocks_;
  std::unordered_map<int, DmlCompiledOp> compiled_;
  bool fused_se_ = false;
  bool wino_int8_ = false;
  int fused_se_min_batch_ = 8;
  bool dp4a_int8_ = false;
  std::unique_ptr<SeTailLayer> se_tail_;
  std::unique_ptr<Dp4aConv3x3Layer> dp4a_;
  std::unique_ptr<Dp4aWinogradF2Layer> wino_;
};

// The attention-body "embedding stage": NHWC conversion + positional-encoding
// concat (HLSL kernel, port of the SYCL preprocess kernel), the square
// embedding GEMM (+LN for dense embeddings), input gating, and for PE_DENSE
// nets the preprocess GEMM + embedding FFN + LN. Contains the encoder stack
// like sycl/layers.h AttentionBody.
template <typename DataType>
class AttentionBody : public BaseLayer<DataType> {
 public:
  AttentionBody(const MultiHeadWeights& weights, DmlWeightUploader& uploader,
                Activations activations, int num_res_blocks, int input_c,
                int max_batch_size, bool is_pe_dense_embedding,
                const std::vector<int>& kda_directions,
                DmlDeviceContext& ctx, bool fp16);
  void Eval(int N, DmlPtr output, DmlPtr input, DmlPtr input2, DmlPtr scratch,
            size_t scratch_size, DmlExecScope& scope) override;
  void EnsureCompiled(int N, DmlExecScope& scope) override;
  // Mirror of AttentionBody::EnsureCompiled: the embedding graph, the
  // PE_DENSE pre-gemm when the body uses that embedding path, and every
  // encoder block's graphs.
  const char* DebugName() const override { return "attention-body"; }
  bool CompiledForBatch(int N) const override {
    if (!compiled_.count(N)) return false;
    if (is_pe_dense_embedding_ && !pre_compiled_.count(N)) return false;
    if (ip_emb_dp4a_ && !emb_tail_compiled_.count(N)) return false;
    for (const auto& enc : encoder_weights_) {
      if (!enc->CompiledForBatch(N)) return false;
    }
    return true;
  }

 private:
  DmlPtr ip_emb_w_, ip_emb_b_;
  DmlPtr ip_emb_pre_w_, ip_emb_pre_b_;
  DmlPtr ip_emb_ln_g_, ip_emb_ln_b_;
  DmlPtr ip_emb_ffn_d1_w_, ip_emb_ffn_d1_b_;
  DmlPtr ip_emb_ffn_d2_w_, ip_emb_ffn_d2_b_;
  DmlPtr ip_emb_ffn_ln_g_, ip_emb_ffn_ln_b_;
  DmlPtr ip_mult_gate_, ip_add_gate_;
  // Host-owned copy of the positional-encoding table for the same lifetime
  // reason as PolicyMapLayer::indices_host_ below.
  std::vector<float> pos_encoding_host_;
  DmlPtr pos_encoding_;
  int embedding_op_size_;
  int embedding_dense_size_;
  int embedding_ffn_size_;
  int embedding_ffn_dff_;
  int input_c_;
  bool is_pe_dense_embedding_;
  bool has_gating_;
  Activations activations_;
  int num_resi_blocks_;
  std::vector<std::unique_ptr<EncoderBlock<DataType>>> encoder_weights_;

  // The preprocess HLSL pipeline state (root signature + PSO), compiled once.
  ComPtr<ID3D12RootSignature> preprocess_root_signature_;
  ComPtr<ID3D12PipelineState> preprocess_pso_;
  std::unordered_map<int, DmlCompiledOp> compiled_;      // embedding graph(s)
  std::unordered_map<int, DmlCompiledOp> pre_compiled_;  // PE_DENSE pre gemm
  // PE_DENSE LN+FFN tail graphs starting from the INT8 embedding output
  // (the INT8 GEMM replaces the first GEMM of `compiled_`).
  std::unordered_map<int, DmlCompiledOp> emb_tail_compiled_;
  // Optional static W8A8 INT8 for the ip_emb GEMM (QCALv2 kind 16, SQ109):
  // preprocess divides plane 109 by 100, weights keep the x100 bake.
  bool ip_emb_dp4a_ = false;
  bool ip_emb_sq109_ = false;
  int ip_emb_pad_extra_ = 0;
  int ip_emb_k_ = 0;
  std::unique_ptr<class Dp4aGemmLayer> dp4a_gemm_;
  DmlPtr ip_emb_w_i8_, ip_emb_sb_;
  float ip_emb_inv_scale_ = 0.0f;
  uint32_t ip_emb_zp_ = 0;
};

// One transformer encoder block: MHA (+optional smolgen) or KDA mixer, LN1,
// FFN, LN2 -- the sycl/layers.h EncoderBlock split into a "projections"
// graph, the hand-written KDA recurrence shader (KDA only), and a
// "normalization tail" graph.
template <typename DataType>
class EncoderBlock {
 public:
  EncoderBlock(const MultiHeadWeights::EncoderLayer& cpu_weights,
               DmlWeightUploader& uploader, int heads, int size, float alpha,
               DmlPtr smolgen_global, int smolgen_global_size,
               int max_batch_size, ActivationFunction smolgen_act,
               ActivationFunction ffn_act, float default_eps,
               const std::vector<int>& kda_directions, DmlDeviceContext& ctx,
               bool fp16, DmlPtr smolgen_global_w_i8 = DmlPtr(),
               DmlPtr smolgen_global_sb = DmlPtr(), int smolgen_global_k = 0);

  // Max per-eval scratch for EvalSmolgenInt8 at batch Bmax (same carve order
  // as the Eval; keep in sync).
  static uint64_t SmolgenInt8ScratchBytes(int Bmax, int H, int E, int Cc,
                                          int D1, int D2);

  // in_out_tensor is updated in place (input on entry, output on exit), like
  // the SYCL EncoderBlock::Eval; scratch/buffer1/buffer2 are scratch.
  void Eval(int N, DmlPtr in_out_tensor, DmlPtr scratch, DmlPtr buffer1,
            DmlPtr buffer2, DmlPtr ln_scratch, DmlExecScope& scope);

  // Two-phase compile support: builds this block's per-N graphs without
  // recording (see BaseLayer::EnsureCompiled).
  void EnsureCompiled(int N, DmlExecScope& scope);
  const char* DebugName() const { return is_kda_ ? "kda-encoder" : "mha-encoder"; }
  // Mirror of EncoderBlock::EnsureCompiled, kind by kind. The smolgen MLP
  // graphs are only built (and only dispatched) for smolgen nets.
  bool CompiledForBatch(int N) const {
    if (is_kda_) {
      return kda_proj_compiled_.count(N) && kda_tail1_compiled_.count(N) &&
             kda_tail2_compiled_.count(N);
    }
    const bool attn_ready = (ctx_.int8_flash_attn() && int8_flash_attn_) ||
                            (ctx_.flash_attn() && flash_attn_) ||
                            mha_attn_compiled_.count(N);
    if (dp4a_int8_) {
      return attn_ready &&
             (!has_smolgen_ || smolgen_dp4a_ ||
              mha_smolgen_compiled_.count(N));
    }
    return mha_qkv_compiled_.count(N) && attn_ready &&
           mha_tail1_compiled_.count(N) && mha_tail2_compiled_.count(N) &&
           (!has_smolgen_ || mha_smolgen_compiled_.count(N));
  }

 private:
  // Idempotent builders for the projection and split LN/FFN tail graphs, shared
  // by EnsureCompiled and the Eval paths so the two cannot diverge.
  void BuildKdaProj(int N, DmlExecScope& scope);
  void BuildKdaTails(int N, DmlExecScope& scope);
  void BuildMhaProj(int N, DmlExecScope& scope);
  void BuildSmolgen(int N, DmlExecScope& scope);
  void BuildMhaAttn(int N, DmlExecScope& scope);
  void BuildMhaTails(int N, DmlExecScope& scope);
  void EvalSmolgenInt8(int N, DmlPtr input, DmlExecScope& scope);

  void EvalKda(int N, DmlPtr in_out_tensor, DmlPtr scratch, DmlPtr buffer1,
               DmlPtr buffer2, DmlPtr ln_scratch, DmlExecScope& scope);
  void EvalMha(int N, DmlPtr in_out_tensor, DmlPtr scratch, DmlPtr buffer1,
               DmlPtr buffer2, DmlPtr ln_scratch, DmlExecScope& scope);

  // MHA weights.
  DmlPtr mha_qkv_w_, mha_qkv_b_;
  DmlPtr mha_dense_w_, mha_dense_b_;
  DmlPtr ln1_gammas_, ln1_betas_;
  DmlPtr ffn_dense1_w_, ffn_dense1_b_, ffn_dense2_w_, ffn_dense2_b_;
  DmlPtr ln2_gammas_, ln2_betas_;

  // KDA weights (mirroring the MultiHeadWeights::KDA fields).
  DmlPtr kda_qkv_w_, kda_qkv_b_;
  DmlPtr kda_q_w_, kda_q_b_, kda_k_w_, kda_k_b_, kda_v_w_, kda_v_b_;
  DmlPtr kda_decay_w_, kda_decay_b_;
  DmlPtr kda_decay_a_w_, kda_decay_a_b_, kda_decay_b_w_, kda_decay_b_b_;
  DmlPtr kda_beta_w_, kda_beta_b_, kda_a_log_, kda_dt_bias_;
  DmlPtr kda_gate_w_, kda_gate_b_;
  DmlPtr kda_gate_a_w_, kda_gate_a_b_, kda_gate_b_w_, kda_gate_b_b_;
  DmlPtr kda_out_norm_gammas_;
  DmlPtr kda_dense_w_, kda_dense_b_;
  DmlPtr kda_local_conv_w_, kda_local_conv_b_;
  DmlPtr kda_direction_order_;

   // Smolgen weights.
   DmlPtr smol_compress_, smol_dense1_w_, smol_dense1_b_;
   DmlPtr smol_dense2_w_, smol_dense2_b_;
   DmlPtr smol_ln1_gammas_, smol_ln1_betas_, smol_ln2_gammas_, smol_ln2_betas_;
   DmlPtr smolgen_global_;
   int smolgen_global_size_ = 0;
   // Optional dynamic-row INT8 smolgen path (QCALv2 smolgen sites): the four
   // MLP GEMMs run on Dp4aGemmLayer with runtime per-row scales.
   bool smolgen_dp4a_ = false;
   DmlPtr smol_compress_w_i8_, smol_compress_sb_;
   DmlPtr smol_dense1_w_i8_, smol_dense1_sb_;
   DmlPtr smol_dense2_w_i8_, smol_dense2_sb_;
   DmlPtr smolgen_global_w_i8_, smolgen_global_sb_;
   int smolgen_global_k_ = 0;

  int embedding_op_size_;
  int encoder_heads_;
  int mha_q_size_, ffn_dense1_size_;
  bool is_kda_;
  int kda_key_dim_, kda_value_dim_, kda_gate_rank_;
  float kda_rms_norm_epsilon_;
  bool kda_output_gate_, kda_output_rms_norm_, kda_local_conv_, kda_qkv_silu_;
  std::array<int, 16> kda_directions_{};
  int kda_direction_count_;
  float alpha_;
  float default_eps_;
  bool has_smolgen_;
  ActivationFunction smolgen_activation_, ffn_activation_;
  int smol_compress_size_, smol_dense_1_size_, smol_dense_2_size_;
  const int max_batch_size_;
  DmlDeviceContext& ctx_;
  bool fp16_;

  // Per-N compiled graphs. MHA: a qkv graph, an attention graph (dense
  // [N*H,1]-batch; the head interleave runs in the transpose shader), and
  // a tail graph per N. KDA: a projections graph and a tail graph per N,
  // with the recurrence shader in between.
  std::unordered_map<int, DmlCompiledOp> mha_qkv_compiled_;
  // One graph for the whole Smolgen MLP plus its generated attention bias:
  // compress, dense1+LN, dense2+LN and the table GEMM, with dense reshapes
  // inside the graph (Brief 0D H1 proved dml::Reinterpret compiles here).
  std::unordered_map<int, DmlCompiledOp> mha_smolgen_compiled_;
  std::unordered_map<int, DmlCompiledOp> mha_attn_compiled_;
  // The LN/FFN tails split at each fused LayerNorm: "1" is the graph up to
  // the first LN, "2" the FFN sandwiched between the two LNs. The LNs
  // themselves are LayerNormLayer dispatches (HLSL cannot live inside a
  // dml::Graph), so an encoder is alternating GEMM graphs and kernels.
  std::unordered_map<int, DmlCompiledOp> mha_tail1_compiled_;
  std::unordered_map<int, DmlCompiledOp> mha_tail2_compiled_;
  std::unordered_map<int, DmlCompiledOp> kda_proj_compiled_;
  std::unordered_map<int, DmlCompiledOp> kda_tail1_compiled_;
  std::unordered_map<int, DmlCompiledOp> kda_tail2_compiled_;

  // The KDA recurrence compute layer (compiled once at construction).
  std::unique_ptr<class KdaRecurrenceLayer> kda_recurrence_;
  // The MHA head-split/merge transpose (compiled once at construction for
  // MHA blocks; see mha_transpose.hlsl for why a shader is needed).
  std::unique_ptr<class MhaTransposeLayer> mha_transpose_;
  // Exact SLM-resident FlashAttention replacing split + attention + merge
  // (see flash_attn.hlsl). Built alongside mha_transpose_; selected at Eval
  // time by the flash_attn backend opt.
  std::unique_ptr<class FlashAttnLayer> flash_attn_;
  // SM 6.4 DP4A INT8 FlashAttention replacing split + attention + merge on D=32
  // blocks (see int8_flash_attn.hlsl). Selected at Eval time by int8_flash_attn.
  std::unique_ptr<class Int8FlashAttnLayer> int8_flash_attn_;
  std::unique_ptr<class KdaLocalConvLayer> kda_local_conv_layer_;
  // Fused LayerNorm, shared by this block's two LN sites.
  std::unique_ptr<class LayerNormLayer> layer_norm_;
  // Fused KDA output RMSNorm + Sigmoid gate.
  std::unique_ptr<class KdaRmsGateLayer> kda_rms_gate_layer_;

  // Optional SM 6.4 DP4A INT8 GEMM path for MHA QKV, MHA dense, and FFN1/2.
  bool dp4a_int8_ = false;
  std::unique_ptr<class Dp4aGemmLayer> dp4a_gemm_;
  DmlPtr dp4a_qkv_w_, dp4a_qkv_sb_;
  DmlPtr dp4a_dense_w_, dp4a_dense_sb_;
  DmlPtr dp4a_ffn1_w_, dp4a_ffn1_sb_;
  DmlPtr dp4a_ffn2_w_, dp4a_ffn2_sb_;
  float dp4a_qkv_inv_scale_ = 0.0f;
  uint32_t dp4a_qkv_zp_ = 0;
  float dp4a_dense_inv_scale_ = 0.0f;
  uint32_t dp4a_dense_zp_ = 0;
  float dp4a_ffn1_inv_scale_ = 0.0f;
  uint32_t dp4a_ffn1_zp_ = 0;
  float dp4a_ffn2_inv_scale_ = 0.0f;
  uint32_t dp4a_ffn2_zp_ = 0;
};

// Attention policy head: ip_pol embedding, optional encoder stack, wq/wk
// gemms, scaled scores, and the policy-finalize HLSL kernel that interleaves
// promotion logits. The final policy map is a separate layer (as in CUDA).
template <typename DataType>
class AttentionPolicyHead : public BaseLayer<DataType> {
 public:
  AttentionPolicyHead(BaseLayer<DataType>* ip,
                      const MultiHeadWeights::PolicyHead& weights,
                      DmlWeightUploader& uploader, bool attention_body,
                      ActivationFunction act, int max_batch_size,
                      DmlDeviceContext& ctx, bool fp16,
                      const std::vector<int>& kda_directions);
  void Eval(int N, DmlPtr output, DmlPtr input, DmlPtr input2, DmlPtr scratch,
            size_t scratch_size, DmlExecScope& scope) override;
  void EnsureCompiled(int N, DmlExecScope& scope) override;
  const char* DebugName() const override { return "attention-policy-head"; }
  bool CompiledForBatch(int N) const override {
    if (attn_pol_dp4a_ || ip4_pol_dp4a_) {
      // Scores graph (-N-1) always; embedding graph (N) only on the FP32 path.
      if (!compiled_.count(-N - 1)) return false;
      if (!attn_pol_dp4a_ && !compiled_.count(N)) return false;
    } else if (!compiled_.count(N)) {
      return false;
    }
    for (const auto& enc : encoder_weights_) {
      if (!enc->CompiledForBatch(N)) return false;
    }
    return true;
  }

  // Output layout is [N, 64*64 + 8*24] (the attention policy map's input).
 private:
  DmlPtr ip_pol_w_, ip_pol_b_;
  DmlPtr ip2_pol_w_, ip2_pol_b_;  // wq
  DmlPtr ip3_pol_w_, ip3_pol_b_;  // wk
  DmlPtr ip4_pol_w_;              // ppo (promotion offsets)
  int embedding_op_size_;
  int policy_d_model_;
  int encoder_heads_;
  bool attention_body_;
  ActivationFunction act_;
  std::vector<std::unique_ptr<EncoderBlock<DataType>>> encoder_weights_;
  // Optional dynamic-row INT8 path for the ip_pol/ip2_pol/ip3_pol GEMMs
  // (QCALv2 attention-policy sites).
  bool attn_pol_dp4a_ = false;
  std::unique_ptr<class Dp4aGemmLayer> dp4a_gemm_;
  DmlPtr ip_pol_w_i8_, ip_pol_sb_;
  DmlPtr ip2_pol_w_i8_, ip2_pol_sb_;
  DmlPtr ip3_pol_w_i8_, ip3_pol_sb_;
  // Optional dynamic-row INT8 for the promotion GEMM (ip4_pol, kind 15 sub 3):
  // keys [T, D] quantize + [T, D]x[D, 4] GEMM, consumed by the finalize
  // kernel's promo-buf path instead of FP32 dots. Served by dp4a_gemm_.
  bool ip4_pol_dp4a_ = false;
  DmlPtr ip4_pol_w_i8_, ip4_pol_sb_;

  ComPtr<ID3D12RootSignature> finalize_root_signature_;
  ComPtr<ID3D12PipelineState> finalize_pso_;
  ComPtr<ID3D12Resource> finalize_const_buffer_;
  void* finalize_const_mapped_ = nullptr;

  std::unordered_map<int, DmlCompiledOp> compiled_;  // gemms + scores
};

// Value head for attention-body nets: ip_val embedding GEMM -> ip1 GEMM ->
// ip2 GEMM (WDL [N,3] logits, softmaxed on the host like the CUDA backend;
// or classical [N,1] tanh).
template <typename DataType>
class ValueHead : public BaseLayer<DataType> {
 public:
  ValueHead(BaseLayer<DataType>* ip, const MultiHeadWeights::ValueHead& weights,
            DmlWeightUploader& uploader, bool attention_body, bool wdl,
            ActivationFunction act, DmlDeviceContext& ctx, bool fp16);
  void Eval(int N, DmlPtr output, DmlPtr input, DmlPtr input2, DmlPtr scratch,
            size_t scratch_size, DmlExecScope& scope) override;
  void EnsureCompiled(int N, DmlExecScope& scope) override;
  const char* DebugName() const override { return "value-head"; }
  bool CompiledForBatch(int N) const override {
    if (val_dp4a_) return true;
    return compiled_.count(N) != 0;
  }

 private:
  DmlPtr ip_val_w_, ip_val_b_, ip1_val_w_, ip1_val_b_, ip2_val_w_, ip2_val_b_;
  DmlPtr conv_w_, conv_b_;
  int embedding_size_;
  int value_hidden_size_;
  bool attention_body_;
  bool wdl_;
  ActivationFunction act_;
  // Optional T1 W8A8 INT8: ip_val/ip1_val static-act, ip2_val dynamic-row.
  bool val_dp4a_ = false;
  std::unique_ptr<class Dp4aGemmLayer> dp4a_gemm_;
  std::unique_ptr<class Dp4aGemmLayer> dyn_gemm_;
  DmlPtr ip_val_w_i8_, ip_val_sb_, ip1_val_w_i8_, ip1_val_sb_;
  DmlPtr ip2_val_w_i8_, ip2_val_sb_;
  float ip_val_inv_scale_ = 0.0f, ip1_val_inv_scale_ = 0.0f;
  uint32_t ip_val_zp_ = 0, ip1_val_zp_ = 0;
  std::unordered_map<int, DmlCompiledOp> compiled_;
};

// ---------------------------------------------------------------------------
// Moves-left head (MLH): embedding GEMM -> hidden GEMM -> output GEMM in ONE
// compiled dml::Graph. As three separate FCLayer/EmbeddingLayer objects this
// chain cost three RecordDispatches plus their UAV barriers each eval --
// batch-1 eval time is dispatch-latency-bound (agora thread 19: ~0.35ms per
// outer dispatch at b1), so the chain's shape, not its FLOPs, was the cost.
// The embedding output [N*64, Cmov] is consumed by the hidden GEMM as
// [N, Cmov*64] through a pure ReinterpretView (row-major identity, no copy).
// ValueHead's fused chain is the in-tree precedent that the driver compiles
// this shape.
// T1 W8A8 INT8 payload for the moves-left head (BaseWeights kind-20 sites,
// subs 0/1/2). Passed by pointer; null means FP32 fallback.
struct MlhInt8 {
  bool has_w0 = false;
  bool has_w1 = false;
  bool has_w2 = false;
  std::vector<int8_t> w0_i8;
  std::vector<int8_t> w1_i8;
  std::vector<int8_t> w2_i8;
  BaseWeights::Vec w0_scales;
  BaseWeights::Vec w1_scales;
  BaseWeights::Vec w2_scales;
  float w0_act_scale = 0.0f;
  uint8_t w0_act_zp = 0;
  float w1_act_scale = 0.0f;
  uint8_t w1_act_zp = 0;
  bool w0_dynamic = false;
  bool w1_dynamic = false;
  bool w2_dynamic = false;
};

template <typename DataType>
class MovesLeftHead : public BaseLayer<DataType> {
 public:
  MovesLeftHead(BaseLayer<DataType>* ip,
                const MultiHeadWeights::ConvBlock& conv, bool attention_body,
                const std::vector<float>& ip_mov_w,
                const std::vector<float>& ip_mov_b,
                const std::vector<float>& ip1_mov_w,
                const std::vector<float>& ip1_mov_b,
                const std::vector<float>& ip2_mov_w,
                const std::vector<float>& ip2_mov_b,
                DmlWeightUploader& uploader, ActivationFunction act,
                DmlDeviceContext& ctx, bool fp16,
                const MlhInt8* int8 = nullptr);
  void Eval(int N, DmlPtr output, DmlPtr input, DmlPtr input2, DmlPtr scratch,
            size_t scratch_size, DmlExecScope& scope) override;
  void EnsureCompiled(int N, DmlExecScope& scope) override;
  const char* DebugName() const override { return "moves-left-head"; }
  bool CompiledForBatch(int N) const override {
    if (mlh_dp4a_) return true;
    return compiled_.count(N) != 0;
  }

 private:
  DmlPtr w0_, b0_, w1_, b1_, w2_, b2_;
  DmlPtr conv_w_, conv_b_;
  int embedding_size_;
  int hidden_size_;
  bool attention_body_;
  ActivationFunction act_;
  // Optional T1 W8A8 INT8: ip_mov/ip1_mov static-act, ip2_mov dynamic-row.
  bool mlh_dp4a_ = false;
  std::unique_ptr<class Dp4aGemmLayer> dp4a_gemm_;
  std::unique_ptr<class Dp4aGemmLayer> dyn_gemm_;
  std::unique_ptr<class Dp4aGemmLayer> relu_gemm_;
  DmlPtr w0_w_i8_, w0_sb_, w1_w_i8_, w1_sb_, w2_w_i8_, w2_sb_;
  float w0_inv_scale_ = 0.0f, w1_inv_scale_ = 0.0f;
  uint32_t w0_zp_ = 0, w1_zp_ = 0;
  std::unordered_map<int, DmlCompiledOp> compiled_;
};

// ---------------------------------------------------------------------------
// MHA head transpose layer: one HLSL kernel (compiled once) run in two
// modes -- split token-major [T,H*D] to batch-major [B=N*H,64,D] before the
// attention GEMMs, merge back after. Record() only appends commands.
class MhaTransposeLayer {
 public:
  struct Params {
    uint32_t batch_size;  // N
    uint32_t heads;       // H
    uint32_t head_dim;    // D
  };

  MhaTransposeLayer(ID3D12Device* device, bool fp16);

  void RecordSplit(ID3D12GraphicsCommandList* command_list, const Params& params,
                   DmlPtr in_qkv, DmlPtr out_q, DmlPtr out_k, DmlPtr out_v);
  void RecordMerge(ID3D12GraphicsCommandList* command_list, const Params& params,
                   DmlPtr in_ctx, DmlPtr out_merged);

 private:
  ComPtr<ID3D12Device> device_;
  ComPtr<ID3D12RootSignature> split_root_signature_;
  ComPtr<ID3D12PipelineState> split_pso_;
  ComPtr<ID3D12PipelineState> split_vec4_pso_;
  ComPtr<ID3D12RootSignature> merge_root_signature_;
  ComPtr<ID3D12PipelineState> merge_pso_;
  ComPtr<ID3D12PipelineState> merge_vec4_pso_;
  bool fp16_;
};

// Exact SLM-resident FlashAttention (shaders/flash_attn.hlsl): QK^T +
// SmolgenBias + Softmax + Attn*V in one shader, reading the fused QKV
// projection directly, so the split/merge transposes are skipped too.
// Same build-once/record-only contract as MhaTransposeLayer; one PSO serves
// every geometry (H/D ride root constants, seq is always 64).
class FlashAttnLayer {
 public:
  struct Params {
    uint32_t batch_size;  // N
    uint32_t heads;       // H
    bool has_bias;        // false for bias-free blocks (policy encoders)
    float scale;          // 1 / sqrt(D)
  };

  // head_dim becomes the FA_D macro (one PSO per geometry, like
  // KdaRecurrenceLayer's key_dim/value_dim specialization) so every D-loop
  // fully unrolls into scalar registers. Must be in [1, 64] (the SLM tiles
  // are 64 wide); out-of-range geometries must fall back to the DML path
  // (leave flash_attn_ null).
  FlashAttnLayer(ID3D12Device* device, bool fp16, uint32_t head_dim);

  // qkv is the [T, 3*H*D] fp32 token-major projection scratch; bias the
  // [N, H, 64, 64] fp32 Smolgen table (any valid address when has_bias is
  // false); merged the [T, H*D] fp32 token-major output.
  void Record(ID3D12GraphicsCommandList* command_list, const Params& params,
              DmlPtr qkv, DmlPtr bias, DmlPtr merged);

 private:
  ComPtr<ID3D12Device> device_;
  ComPtr<ID3D12RootSignature> root_signature_;
  ComPtr<ID3D12PipelineState> pso_;
  bool fp16_;
};

// SM 6.4 DP4A INT8 FlashAttention (shaders/int8_flash_attn.hlsl, D=32, seq=64):
// dynamic INT8 Q and mean(K)-smoothed INT8 K -> DP4A QK^T + SmolgenBias +
// single-pass in-wave FP32 Softmax -> INT8 P*V DP4A -> FP32 token-major out.
class Int8FlashAttnLayer {
 public:
  struct Params {
    uint32_t batch_size;  // N
    uint32_t heads;       // H
    bool has_bias;        // false for bias-free blocks
    float scale;          // 1 / sqrt(32)
  };

  explicit Int8FlashAttnLayer(ID3D12Device* device);

  void Record(ID3D12GraphicsCommandList* command_list, const Params& params,
              DmlPtr qkv, DmlPtr bias, DmlPtr merged);

 private:
  ComPtr<ID3D12Device> device_;
  ComPtr<ID3D12RootSignature> root_signature_;
  ComPtr<ID3D12PipelineState> pso_;
};

// KDA local 3x3 depthwise board conv + residual
// (shaders/kda_local_conv.hlsl) -- see SmolgenBiasLayer for the
// build-once/record-only contract.
class KdaLocalConvLayer {
 public:
  struct Params {
    uint32_t tokens;  // N * 64
    uint32_t emb;     // embedding width
  };

  KdaLocalConvLayer(ID3D12Device* device, bool fp16);

  void Record(ID3D12GraphicsCommandList* command_list, const Params& params,
              DmlPtr input, DmlPtr weights, DmlPtr bias, DmlPtr output);

 private:
  ComPtr<ID3D12Device> device_;
  ComPtr<ID3D12RootSignature> root_signature_;
  ComPtr<ID3D12PipelineState> pso_;
  bool fp16_;
};

// Smolgen generated-bias matmul (shaders/smolgen_bias.hlsl): computes
// bias[n,h,i] = sum_g table[h,i,g] * d2[n,h,g] -- the per-(batch, head)
// attention bias -- as a hand-written kernel, because the equivalent DML
// graph needs a 5-D broadcast GEMM operand this driver rejects. Same
// build-once/record-only contract as MhaTransposeLayer.
class SmolgenBiasLayer {
 public:
  struct Params {
    uint32_t batch;  // N
    uint32_t heads;  // H
    uint32_t gen;    // per-head generated-vector width
  };

  SmolgenBiasLayer(ID3D12Device* device, bool fp16);

  void Record(ID3D12GraphicsCommandList* command_list, const Params& params,
              DmlPtr table, DmlPtr d2, DmlPtr bias_out);

 private:
  ComPtr<ID3D12Device> device_;
  ComPtr<ID3D12RootSignature> root_signature_;
  ComPtr<ID3D12PipelineState> pso_;
  bool fp16_;
};

// Fused squeeze-excitation + residual + activation tail
// (shaders/se_tail.hlsl). One dispatch per residual block replaces the
// Reduce/Gemm/Gemm/Slice/Sigmoid/broadcast-mul-add/activation chain.
class SeTailLayer {
 public:
  SeTailLayer(ID3D12Device* device, uint32_t channels, uint32_t se_filters,
              ActivationFunction activation, bool fp16);

  void Record(ID3D12GraphicsCommandList* command_list, uint32_t batch,
              DmlPtr se_input, DmlPtr skip, DmlPtr w1, DmlPtr b1, DmlPtr w2,
              DmlPtr b2, DmlPtr output);

 private:
  ComPtr<ID3D12Device> device_;
  ComPtr<ID3D12RootSignature> root_signature_;
  ComPtr<ID3D12PipelineState> pso_;
};

// SM 6.4 DP4A INT8 3x3 convolution dispatcher (shaders/dp4a_conv3x3.hlsl).
// Runs quantize (FP32 NCHW -> padded int8 NHWC), conv1 (DP4A + act + requant
// -> padded int8 NHWC), and conv2 (DP4A -> FP32 NCHW).
class Dp4aConv3x3Layer {
 public:
  Dp4aConv3x3Layer(ID3D12Device* device, uint32_t channels,
                   ActivationFunction activation);
  // Generalized (Cin, Cout) form; channels == cin == cout preserves the
  // legacy behavior exactly.
  Dp4aConv3x3Layer(ID3D12Device* device, uint32_t cin, uint32_t cout,
                   ActivationFunction activation);

  void RecordQuantize(ID3D12GraphicsCommandList* command_list, uint32_t batch,
                      DmlPtr src_nchw, DmlPtr dst_nhwc_i8, float inv_scale,
                      uint32_t zp, uint32_t s_pad_u32);
  void RecordConv1Requant(ID3D12GraphicsCommandList* command_list,
                          uint32_t batch, DmlPtr src_nhwc_i8, DmlPtr weights_i8,
                          DmlPtr scale_bias, DmlPtr dst_nhwc_i8,
                          float out_inv_scale, uint32_t out_zp,
                          uint32_t out_s_pad_u32);
  void RecordConv2Float(ID3D12GraphicsCommandList* command_list, uint32_t batch,
                        DmlPtr src_nhwc_i8, DmlPtr weights_i8,
                        DmlPtr scale_bias, DmlPtr dst_nchw);
  // Dynamic per-position path (QCALv2 dynamic sites): NCHW -> padded NHWC
  // int8 + pos_scales[N * 64], then dynamic conv with per-tap scales.
  void RecordQuantizeDynPos(ID3D12GraphicsCommandList* command_list,
                            uint32_t batch, DmlPtr src_nchw,
                            DmlPtr dst_nhwc_i8, DmlPtr pos_scales,
                            uint32_t cin);
  void RecordConvDynPosActFloat(ID3D12GraphicsCommandList* command_list,
                                uint32_t batch, DmlPtr src_nhwc_i8,
                                DmlPtr weights_i8, DmlPtr scale_bias,
                                DmlPtr pos_scales, DmlPtr dst_nchw);
  void RecordConvDynPosFloat(ID3D12GraphicsCommandList* command_list,
                             uint32_t batch, DmlPtr src_nhwc_i8,
                             DmlPtr weights_i8, DmlPtr scale_bias,
                             DmlPtr pos_scales, DmlPtr dst_nchw);

 private:
  uint32_t channels_ = 0;  // == cout: output channels, dispatch width.
  uint32_t cin_ = 0;       // input channels, quantize width.
  ComPtr<ID3D12Device> device_;
  ComPtr<ID3D12RootSignature> quant_root_signature_;
  ComPtr<ID3D12PipelineState> quant_pso_;
  ComPtr<ID3D12RootSignature> conv_root_signature_;
  ComPtr<ID3D12PipelineState> conv1_pso_;
  ComPtr<ID3D12PipelineState> conv2_pso_;
  ComPtr<ID3D12RootSignature> dyn_quant_root_signature_;
  ComPtr<ID3D12PipelineState> dyn_quant_pso_;
  ComPtr<ID3D12RootSignature> dyn_conv_root_signature_;
  ComPtr<ID3D12PipelineState> dyn_conv_act_pso_;
  ComPtr<ID3D12PipelineState> dyn_conv_pso_;
};

// SM 6.4 DP4A INT8 GEMM dispatcher (shaders/dp4a_gemm.hlsl).
// Accelerates Transformer EncoderBlock QKV, MHA out-proj, FFN dense1+act+
// requant, and FFN dense2 projections with hardware dot4add_i8packed.
class Dp4aGemmLayer {
 public:
  Dp4aGemmLayer(ID3D12Device* device, ActivationFunction ffn_activation);

  void RecordQuantize(ID3D12GraphicsCommandList* command_list, uint32_t M,
                      uint32_t K, DmlPtr src_fp32, DmlPtr dst_i8,
                      float inv_scale, uint32_t zp);
  void RecordGemmFp32(ID3D12GraphicsCommandList* command_list, uint32_t M,
                      uint32_t N, uint32_t K, DmlPtr a_i8, DmlPtr w_i8,
                      DmlPtr scale_bias, DmlPtr out_fp32);
  void RecordGemmActRequant(ID3D12GraphicsCommandList* command_list, uint32_t M,
                            uint32_t N, uint32_t K, DmlPtr a_i8, DmlPtr w_i8,
                            DmlPtr scale_bias, DmlPtr out_i8,
                            float out_inv_scale, uint32_t out_zp);
  // Static-activation GEMM with fused activation -> FP32 (Entry 2c). Same
  // A/W/SB contract as RecordGemmFp32; activation is the layer's own.
  // Used by T1 head GEMMs whose sites carry static ACT params.
  void RecordGemmStaticActFp32(ID3D12GraphicsCommandList* command_list,
                               uint32_t M, uint32_t N, uint32_t K,
                               DmlPtr a_i8, DmlPtr w_i8, DmlPtr scale_bias,
                               DmlPtr out_fp32);
  // Dynamic per-row path (QCALv2 dynamic sites): symmetric per-row
  // quantization with runtime row scales; out = acc * row_scale * w_scale
  // (+ bias, + optional activation). Weights carry {w_scale, bias} only.
  void RecordDynRowQuantize(ID3D12GraphicsCommandList* command_list, uint32_t M,
                            uint32_t K, DmlPtr src_fp32, DmlPtr dst_i8,
                            DmlPtr row_scales);
  // NCHW variant: FP32 [N, CIN, 8, 8] -> packed [N*64, CIN/4] + scales[N*64].
  // Same contract as RecordDynRowQuantize; only the source addressing is
  // NCHW-strided (conv-tower attention-policy embedding input).
  void RecordDynRowQuantizeNchw(ID3D12GraphicsCommandList* command_list,
                                uint32_t N, uint32_t CIN, DmlPtr src_nchw,
                                DmlPtr dst_i8, DmlPtr row_scales);
  void RecordGemmDynRowFp32(ID3D12GraphicsCommandList* command_list, uint32_t M,
                            uint32_t N, uint32_t K, DmlPtr a_i8, DmlPtr w_i8,
                            DmlPtr scale_bias, DmlPtr row_scales,
                            DmlPtr out_fp32, bool with_act);

 private:
  ComPtr<ID3D12Device> device_;
  ComPtr<ID3D12RootSignature> quant_root_signature_;
  ComPtr<ID3D12PipelineState> quant_pso_;
  ComPtr<ID3D12RootSignature> gemm_root_signature_;
  ComPtr<ID3D12PipelineState> gemm_fp32_pso_;
  ComPtr<ID3D12PipelineState> gemm_act_requant_pso_;
  ComPtr<ID3D12RootSignature> dyn_quant_root_signature_;
  ComPtr<ID3D12PipelineState> dyn_quant_pso_;
  ComPtr<ID3D12PipelineState> dyn_quant_nchw_pso_;
  ComPtr<ID3D12RootSignature> dyn_gemm_root_signature_;
  ComPtr<ID3D12PipelineState> gemm_dyn_row_pso_;
  ComPtr<ID3D12PipelineState> gemm_dyn_row_pure_pso_;
  ComPtr<ID3D12PipelineState> gemm_static_act_pso_;
};

// Fused layer normalization (shaders/layer_norm.hlsl):
//   y = gamma * (act(input + bias) * alpha + skip - mean) / sqrt(var + eps)
//       + beta
// replacing the ~10-node composed DML expression LayerNormExpr builds. Each
// of those nodes is a separate dispatch streaming the whole [rows, channels]
// tensor, so the composed form costs an order of magnitude more memory
// traffic than the arithmetic warrants; this is one dispatch. Same
// build-once/record-only contract as SmolgenBiasLayer.
//
// Because HLSL cannot live inside a dml::Graph, every call site splits its
// graph here -- an encoder becomes alternating GEMM graphs and kernels,
// which is the shape the SYCL backend already has.
class LayerNormLayer {
 public:
  struct Params {
    uint32_t rows;      // token count, N * 64
    uint32_t channels;  // normalized dimension
    bool has_bias;      // fold the previous gemm's bias in
    bool has_skip;      // residual added after alpha
    ActivationFunction act;
    float alpha;
    float eps;
  };

  LayerNormLayer(ID3D12Device* device, bool fp16);

  // bias/skip may be empty DmlPtrs when the matching Params flag is false;
  // they are then bound to `input` so the root SRV stays valid (a null root
  // SRV removes the device on this driver).
  void Record(ID3D12GraphicsCommandList* command_list, const Params& params,
              DmlPtr input, DmlPtr bias, DmlPtr skip, DmlPtr gammas,
              DmlPtr betas, DmlPtr output);

  // Fused LayerNorm + dynamic per-row symmetric int8 quantize
  // (shaders/ln_quantize.hlsl, LayerNormQuantizeDynRow): bit-identical y to
  // Record above followed by the QuantizeDynRowFp32ToI8 contract (same
  // scale, clamp range and packed layout the Dp4aGemmLayer dynamic GEMMs
  // consume), in one dispatch. subrows splits each normalized row into that
  // many independently-scaled quantized rows (Smolgen ln2: LN over D2=H*gen
  // quantized as [rows*H, gen]); 1 is the same-granularity case. write_fp32
  // also stores y to output (the MHA tail case, where the next LayerNorm
  // still needs ln1 as skip); otherwise output must still bind a valid
  // address but is never written.
  void RecordQuantize(ID3D12GraphicsCommandList* command_list,
                      const Params& params, DmlPtr input, DmlPtr bias,
                      DmlPtr skip, DmlPtr gammas, DmlPtr betas, DmlPtr output,
                      DmlPtr dst_i8, DmlPtr row_scales, bool write_fp32,
                      uint32_t subrows = 1);

 private:
  ComPtr<ID3D12Device> device_;
  ComPtr<ID3D12RootSignature> root_signature_;
  ComPtr<ID3D12PipelineState> pso_;
  ComPtr<ID3D12RootSignature> quant_root_signature_;
  ComPtr<ID3D12PipelineState> quant_pso_;
  bool fp16_;
};

// ---------------------------------------------------------------------------
// Fused KDA output RMS normalization and Sigmoid gating layer.
// ---------------------------------------------------------------------------
class KdaRmsGateLayer {
 public:
  struct Params {
    uint32_t rows;      // token count, N * 64
    uint32_t channels;  // normalized dimension (heads * value_dim)
    bool has_rms_norm;
    bool has_gate;
    float eps;
  };

  KdaRmsGateLayer(ID3D12Device* device, bool fp16);

  void Record(ID3D12GraphicsCommandList* command_list, const Params& params,
              DmlPtr input, DmlPtr gate, DmlPtr gammas, DmlPtr output);

 private:
  ComPtr<ID3D12Device> device_;
  ComPtr<ID3D12RootSignature> root_signature_;
  ComPtr<ID3D12PipelineState> pso_;
  bool fp16_;
};

// ---------------------------------------------------------------------------
// KDA recurrence layer (see test_kda_recurrence.cc). Construction compiles
// the HLSL once, specialised to this net's (key_dim, value_dim); Record()
// only appends commands.
class KdaRecurrenceLayer {
 public:
  struct Params {
    uint32_t batch_size;
    uint32_t heads;
    uint32_t key_dim;
    uint32_t value_dim;
    uint32_t direction_count;
    std::array<int32_t, 16> directions;  // exactly 16 entries
    bool use_fused_qkv;
    uint32_t qkv_stride;
    float log_decay_floor;
    bool fp16;
  };

  // key_dim/value_dim are baked into the shader at PSO creation, so one
  // instance serves exactly one geometry -- Record() rejects any other.
  KdaRecurrenceLayer(ID3D12Device* device, bool fp16, uint32_t key_dim,
                     uint32_t value_dim);

  // direction_order is the 16 x 64 uint32 traversal table from
  // neural/kda_directions.h; see shaders/kda_recurrence.hlsl for why it is
  // uploaded rather than transcribed into the kernel.
  void Record(ID3D12GraphicsCommandList* command_list, const Params& params,
              DmlPtr qkv, DmlPtr q, DmlPtr k, DmlPtr v, DmlPtr raw_decay,
              DmlPtr dt_bias, DmlPtr a_log, DmlPtr beta,
              DmlPtr direction_order, DmlPtr mixed_out);

 private:
  ComPtr<ID3D12Device> device_;
  ComPtr<ID3D12RootSignature> root_signature_;
  ComPtr<ID3D12PipelineState> pso_;
  bool fp16_;
  uint32_t key_dim_;
  uint32_t value_dim_;
};

}  // namespace directml_backend
}  // namespace lczero
