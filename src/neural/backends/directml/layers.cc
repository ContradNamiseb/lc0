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

#include "neural/backends/directml/layers.h"

#include "neural/backends/directml/inputs_outputs.h"
#include "neural/kda_directions.h"

// <span>/<version> first: DirectMLX.h only includes <span> when
// __cpp_lib_span is already visible, and falls back to a detail::span that
// leaves later std::span uses broken under this toolchain.
#include <span>
#include <version>
// SOFTMAX1 (dml::ActivationSoftmax with an axes span) is gated behind
// DML_TARGET_VERSION >= 0x5100. Do NOT try to unlock it with a #define here:
// layers.h has already pulled in <directml.h> by this point, so the guard has
// fired and the define is dead text. It is set for the whole project in
// meson.build (-DDML_TARGET_VERSION_USE_LATEST=1), which is also what keeps
// every translation unit agreeing on which DML structs exist.
#include <DirectMLX.h>
#include <d3dcompiler.h>
#include <dxcapi.h>

#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <cstdint>
#include <condition_variable>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "neural/backends/directml/attention_preprocess_shader_source.h"
#include "neural/backends/directml/dp4a_conv3x3_shader_source.h"
#include "neural/backends/directml/dp4a_gemm_shader_source.h"
#include "neural/backends/directml/dp4a_winograd_f2_shader_source.h"
#include "neural/backends/directml/flash_attn_shader_source.h"
#include "neural/backends/directml/int8_flash_attn_shader_source.h"
#include "neural/backends/directml/kda_local_conv_shader_source.h"
#include "neural/backends/directml/kda_recurrence_shader_source.h"
#include "neural/backends/directml/kda_rms_gate_shader_source.h"
#include "neural/backends/directml/layer_norm_shader_source.h"
#include "neural/backends/directml/ln_quantize_shader_source.h"
#include "neural/backends/directml/mha_transpose_shader_source.h"
#include "neural/backends/directml/policy_finalize_shader_source.h"
#include "neural/backends/directml/se_tail_shader_source.h"
#include "neural/backends/directml/smolgen_bias_shader_source.h"
#include "neural/tables/attention_policy_map.h"
#include "utils/exception.h"
#include "utils/logging.h"

#pragma comment(lib, "d3dcompiler.lib")

namespace lczero {
namespace directml_backend {

// ===========================================================================
// Host fp16 conversion (round-to-nearest-even bit tricks, the standard
// half-float algorithm; same idea as FP32toFP16 in cuda/inputs_outputs.h).
// ===========================================================================
namespace {

inline uint16_t F32toF16Bits(float value) {
  uint32_t f;
  std::memcpy(&f, &value, sizeof(f));
  const uint32_t sign = (f >> 16) & 0x8000u;
  int32_t exp = static_cast<int32_t>((f >> 23) & 0xffu) - 127 + 15;
  uint32_t mant = (f >> 13) & 0x3ffu;
  if (((f >> 23) & 0xffu) == 0xffu) {  // Inf/NaN
    return static_cast<uint16_t>(sign | 0x7c00u | (mant ? 0x200u : 0u));
  }
  if (exp >= 0x1f) {
    return static_cast<uint16_t>(sign | 0x7c00u);  // overflow -> Inf
  }
  if (exp <= 0) {  // subnormal or zero
    if (exp < -10) return static_cast<uint16_t>(sign);
    mant |= 0x400u;
    const uint32_t shift = static_cast<uint32_t>(1 - exp);
    const uint32_t half = static_cast<uint32_t>(mant >> shift);
    const uint32_t rem = mant & ((1u << shift) - 1);
    const uint32_t mid = 1u << (shift - 1);
    uint32_t sub = half + ((rem > mid || (rem == mid && (half & 1u))) ? 1u : 0u);
    return static_cast<uint16_t>(sign | sub);
  }
  // Round mantissa to nearest even.
  const uint32_t rem = f & 0x1fffu;
  mant += (rem > 0x1000u || (rem == 0x1000u && (mant & 1u))) ? 1u : 0u;
  if (mant > 0x3ffu) {
    mant = 0;
    ++exp;
    if (exp >= 0x1f) return static_cast<uint16_t>(sign | 0x7c00u);
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | mant);
}

inline float F16BitsToF32(uint16_t h) {
  uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1fu;
  uint32_t mant = h & 0x3ffu;
  uint32_t f;
  if (exp == 0) {
    if (mant == 0) {
      f = sign;
    } else {  // subnormal
      exp = 127 - 15 + 1;
      while ((mant & 0x400u) == 0) {
        mant <<= 1;
        --exp;
      }
      mant &= 0x3ffu;
      f = sign | (exp << 23) | (mant << 13);
    }
  } else if (exp == 0x1f) {
    f = sign | 0x7f800000u | (mant << 13);
  } else {
    f = sign | ((exp + 127 - 15) << 23) | (mant << 13);
  }
  float out;
  std::memcpy(&out, &f, sizeof(out));
  return out;
}

// ===========================================================================
// Shader compilation (runtime FXC, once per PSO at load) and a generic
// root-signature layout: [root constants][SRVs][UAVs]. The KDA recurrence
// keeps its bespoke 10-parameter layout from the original stub.
// ===========================================================================


// Root signature: parameter 0 = num_32bit_constants root constants,
// then srv_count root SRVs (t0..), then uav_count root UAVs (u0..).
ComPtr<ID3D12RootSignature> CreateShaderRootSignature(ID3D12Device* device,
                                                      UINT num_32bit_constants,
                                                      UINT srv_count,
                                                      UINT uav_count) {
  std::vector<D3D12_ROOT_PARAMETER> params(!!num_32bit_constants + srv_count +
                                           uav_count);
  UINT next = 0;
  if (num_32bit_constants) {
    params[next].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    params[next].Constants.ShaderRegister = 0;
    params[next].Constants.RegisterSpace = 0;
    params[next].Constants.Num32BitValues = num_32bit_constants;
    params[next].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    ++next;
  }
  for (UINT i = 0; i < srv_count; ++i, ++next) {
    params[next].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
    params[next].Descriptor.ShaderRegister = i;
    params[next].Descriptor.RegisterSpace = 0;
    params[next].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  }
  for (UINT i = 0; i < uav_count; ++i, ++next) {
    params[next].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
    params[next].Descriptor.ShaderRegister = i;
    params[next].Descriptor.RegisterSpace = 0;
    params[next].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  }
  D3D12_ROOT_SIGNATURE_DESC desc = {};
  desc.NumParameters = static_cast<UINT>(params.size());
  desc.pParameters = params.data();
  ComPtr<ID3DBlob> signature, errors;
  ReportD3DErrors(D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1,
                                               &signature, &errors),
                  "SerializeRootSignature");
  ComPtr<ID3D12RootSignature> root;
  ReportD3DErrors(device->CreateRootSignature(0, signature->GetBufferPointer(),
                                              signature->GetBufferSize(),
                                              IID_PPV_ARGS(&root)),
                  "CreateRootSignature");
  return root;
}

ComPtr<ID3D12PipelineState> CreateComputePso(ID3D12Device* device,
                                             ID3D12RootSignature* root,
                                             ID3DBlob* shader) {
  D3D12_COMPUTE_PIPELINE_STATE_DESC desc = {};
  desc.pRootSignature = root;
  desc.CS = {shader->GetBufferPointer(), shader->GetBufferSize()};
  ComPtr<ID3D12PipelineState> pso;
  ReportD3DErrors(device->CreateComputePipelineState(&desc, IID_PPV_ARGS(&pso)),
                  "CreateComputePipelineState");
  return pso;
}

// A persistently-mapped upload buffer for one shader's root constants --
// recorded once per dispatch with CopyBufferRegion + a constant-buffer root
// view would be the alternative; root constants set directly on the command
// list are simpler and avoid the extra copy, so this is only used where the
// constant payload exceeds what SetComputeRoot32BitConstants conveniently
// expresses (nothing today -- kept for symmetry with inputs_outputs.h).
constexpr UINT kMaxRootConstants = 16;

// ===========================================================================
// GraphFactory: wraps dml::Graph construction so every layer records its
// graph inputs (weights and activations) in one ordered list and compiles a
// DmlCompiledOp. The DirectML equivalent of writing a CUDA kernel launcher:
// shapes are baked per batch size, exactly like a CUDA graph per batch size.
// ===========================================================================
template <typename DataType>
class GraphFactory {
 public:
  explicit GraphFactory(DmlDeviceContext& ctx)
      : graph_(ctx.dml_device()), ctx_(ctx) {}

  dml::Graph& graph() { return graph_; }

  using Sizes = std::vector<uint32_t>;

  dml::Expression Weight(const DmlPtr& w, Sizes sizes) {
    return AddTensor(w, DmlBindingRef::Kind::kWeight, std::move(sizes), {},
                     ctx_.pack_weights());
  }
  // UINT32 weight tensor (policy-map gather indices): same binding
  // mechanics, different element type.
  dml::Expression WeightU32(const DmlPtr& w, Sizes sizes) {
    const uint64_t bytes = std::accumulate(
        sizes.begin(), sizes.end(), uint64_t{4},
        [](uint64_t a, uint32_t b) { return a * b; });
    dml::TensorDesc desc(DML_TENSOR_DATA_TYPE_UINT32, sizes);
    dml::Expression e = dml::InputTensor(graph_, next_input_++, desc);
    bindings_.push_back({DmlBindingRef::Kind::kWeight, w, bytes});
    return e;
  }
  // Strided weight view (e.g. zero-stride batch broadcast of the shared
  // smolgen table); strides are in elements.
  dml::Expression WeightStrided(const DmlPtr& w, Sizes sizes, Sizes strides) {
    return AddTensor(w, DmlBindingRef::Kind::kWeight, std::move(sizes),
                     std::move(strides));
  }
  // Per-channel weight broadcast to [1, 1, rows, C] via a zero row stride:
  // DirectML's base elementwise operators take no broadcast shapes -- the
  // idiom (same one the ONNX Runtime DML EP uses) is matching shapes with
  // stride-0 replication.
  dml::Expression WeightChannel(const DmlPtr& w, uint32_t rows, uint32_t C) {
    return WeightStrided(w, {1, 1, rows, C}, {0, 0, 0, 1});
  }
  dml::Expression Input(Sizes sizes, Sizes strides = {}) {
    return AddTensor({}, DmlBindingRef::Kind::kInput, std::move(sizes),
                     std::move(strides));
  }
  dml::Expression Input2(Sizes sizes, Sizes strides = {}) {
    return AddTensor({}, DmlBindingRef::Kind::kInput2, std::move(sizes),
                     std::move(strides));
  }
  // Explicit FLOAT32 counterpart of Input (dense float32 bound in the kInput
  // slot); mirrors the Input2F32/ScratchF32 pair below. Used by the MHA
  // always-FP32 core for the float32 qt buffer; a no-op vs Input in fp32
  // networks.
  dml::Expression InputF32(Sizes sizes) {
    const uint64_t bytes = std::accumulate(
        sizes.begin(), sizes.end(), uint64_t{sizeof(float)},
        [](uint64_t a, uint32_t b) { return a * b; });
    dml::TensorDesc desc(DML_TENSOR_DATA_TYPE_FLOAT32, sizes);
    dml::Expression e = dml::InputTensor(graph_, next_input_++, desc);
    bindings_.push_back({DmlBindingRef::Kind::kInput, {}, bytes});
    return e;
  }
  // Explicit FLOAT32 counterparts of Input2/Scratch, same bare-TensorDesc
  // pattern as InputF32 above -- binding SLOT is still kInput2/kScratch
  // (DispatchOp maps purely on that enum, see its switch below; the dtype is
  // independent of which argument position a tensor binds to), only the
  // element type differs. Used by the MHA always-FP32 core (agora thread 19
  // #488-#493): qt/kt/vt genuinely hold float32 bytes in a fp16 network once
  // mha_qkv_compiled_ casts up, so mha_attn_compiled_ must read them as such.
  dml::Expression Input2F32(Sizes sizes) {
    const uint64_t bytes = std::accumulate(
        sizes.begin(), sizes.end(), uint64_t{sizeof(float)},
        [](uint64_t a, uint32_t b) { return a * b; });
    dml::TensorDesc desc(DML_TENSOR_DATA_TYPE_FLOAT32, sizes);
    dml::Expression e = dml::InputTensor(graph_, next_input_++, desc);
    bindings_.push_back({DmlBindingRef::Kind::kInput2, {}, bytes});
    return e;
  }
  dml::Expression Scratch(Sizes sizes, Sizes strides = {}) {
    return AddTensor({}, DmlBindingRef::Kind::kScratch, std::move(sizes),
                     std::move(strides));
  }
  dml::Expression ScratchF32(Sizes sizes) {
    const uint64_t bytes = std::accumulate(
        sizes.begin(), sizes.end(), uint64_t{sizeof(float)},
        [](uint64_t a, uint32_t b) { return a * b; });
    dml::TensorDesc desc(DML_TENSOR_DATA_TYPE_FLOAT32, sizes);
    dml::Expression e = dml::InputTensor(graph_, next_input_++, desc);
    bindings_.push_back({DmlBindingRef::Kind::kScratch, {}, bytes});
    return e;
  }
  dml::Expression Extra(Sizes sizes, Sizes strides = {}) {
    return AddTensor({}, DmlBindingRef::Kind::kExtra, std::move(sizes),
                     std::move(strides));
  }

  // Strided dense-memory view of an intermediate expression (the
  // no-transpose-operator workaround for the policy scores GEMM, whose
  // [N,1] batch compiles: [N,H>1]-batched strided GEMMs do not -- see
  // mha_transpose.hlsl). An empty stride list means a dense reshape
  // (NullOpt) -- passing an engaged-but-empty stride array leaves
  // DimensionCount=4 with a garbage/empty stride pointer, which is
  // undefined behavior.
  static dml::Expression ReinterpretView(dml::Expression e, Sizes sizes,
                                         Sizes strides = {}) {
    dml::TensorDimensions dims(sizes.begin(), sizes.end());
    if (strides.empty()) {
      return dml::Reinterpret(e, e.Impl()->GetOutputDesc().dataType, dims,
                              dml::NullOpt);
    }
    dml::TensorStrides ts(strides.begin(), strides.end());
    return dml::Reinterpret(e, e.Impl()->GetOutputDesc().dataType, dims, ts);
  }

  DmlCompiledOp Compile(std::vector<dml::Expression> outputs,
                        std::vector<uint64_t> output_bytes) {
    DmlCompiledOp out;
    // DML_EXECUTION_FLAG_DESCRIPTORS_VOLATILE: the per-op binding table is
    // shared and re-bound per io/eval, and captured command lists are
    // replayed against re-applied bindings (DmlRebindEntry). Non-VOLATILE
    // semantics -- descriptors immutable until execution completes -- are
    // violated by exactly that pattern; the #839 routing gate reproduced
    // cross-io output stealing without the flag.
    out.op = graph_.Compile(
        static_cast<DML_EXECUTION_FLAGS>(
            DML_EXECUTION_FLAG_DESCRIPTORS_VOLATILE |
            (ctx_.meta_commands()
                 ? DML_EXECUTION_FLAG_NONE
                 : DML_EXECUTION_FLAG_DISABLE_META_COMMANDS)),
        outputs);
    DML_BINDING_PROPERTIES props = out.op->GetBindingProperties();
    out.persistent_bytes = props.PersistentResourceSize;
    out.transient_bytes = props.TemporaryResourceSize;
    out.bindings = std::move(bindings_);
    out.output_bytes = std::move(output_bytes);
    // Create the op's binding table NOW, in the build phase: this driver
    // fails DML object creation with bogus errors once dispatches have
    // been recorded (see docs/directml-handoff.md section 3), so every
    // table must exist before the first RecordDispatch.
    ctx_.RegisterCompiledOp(out.op.Get(), out.bindings, out.persistent_bytes,
                            out.transient_bytes);
    return out;
  }

 private:
  // The one definition of a tensor's byte size, for both the descriptor and
  // the binding: DirectMLX's own DMLCalcBufferTensorSize, vendored in-tree at
  // third_party/directml/DirectMLX.h. It is the product of the sizes for a
  // dense tensor and 1 + sum((size_i - 1) * strides_i) for a strided view,
  // converted to bytes and rounded UP to a 4-byte boundary because every
  // bound buffer range must be DWORD-aligned.
  //
  // That rounding is why this calls the library rather than repeating the
  // arithmetic. For fp32 it never bites -- four bytes an element is always a
  // multiple of four -- but a DmlHalf tensor with an odd element count lands
  // on 2 mod 4, and the WDL value head's ip2_val_b is exactly that: three
  // elements, six bytes, eight required. Hand-rolled sizing shipped that bug
  // once already.
  static uint64_t CanonicalTensorBytes(const Sizes& sizes,
                                       const Sizes& strides) {
    return DMLCalcBufferTensorSize(
        DmlTensorType<DataType>(), static_cast<UINT>(sizes.size()),
        sizes.data(), strides.empty() ? nullptr : strides.data());
  }

  dml::TensorDesc MakeDesc(const Sizes& sizes, const Sizes& strides,
                           bool owned_by_dml) {
    const DML_TENSOR_FLAGS flags =
        owned_by_dml ? DML_TENSOR_FLAG_OWNED_BY_DML : DML_TENSOR_FLAG_NONE;
    if (strides.empty()) {
      return dml::TensorDesc(DmlTensorType<DataType>(), flags, sizes);
    }
    dml::TensorDesc desc;
    desc.dataType = DmlTensorType<DataType>();
    desc.flags = flags;
    desc.sizes.assign(sizes.begin(), sizes.end());
    desc.strides.emplace(strides.begin(), strides.end());
    desc.totalTensorSizeInBytes = CanonicalTensorBytes(sizes, strides);
    desc.guaranteedBaseOffsetAlignment = 0;
    return desc;
  }

  // Bytes a buffer binding must cover: the tensor's real memory span, which
  // is the element count for a dense tensor and 1 + sum((size_i - 1) *
  // strides_i) for a strided view. This is the quantity DML_BUFFER_TENSOR_DESC
  // calls TotalTensorSizeInBytes, it is what MakeDesc puts in the tensor desc,
  // and the API asks the binding to cover at least it.
  //
  // This used to return max(exact, legacy), where `legacy` substituted each
  // size for its missing dense stride. That is not a stride and the quantity
  // has no meaning -- it is quadratic in the row count -- so it over-declared
  // wildly: a dense [1, 1, 128, 8192] weight came out as 268,467,716 bytes
  // against an actual 4,194,304. Bindings then ran past the end of the weight
  // arena, DirectML read out of bounds, and a real net's value and moves-left
  // heads returned garbage while its policy head stayed bit-exact.
  //
  // The over-estimate survived because binding exact sizes had once been tried
  // and appeared to corrupt the heap: kda-t1-55050 died under cdb with
  // STATUS_HEAP_CORRUPTION in a later unrelated malloc. That no longer
  // reproduces -- re-verified on that same net with exact sizes: a 4-thread
  // search over 8 positions at 4000 nodes (64s, 32k nodes) and a full
  // backendbench sweep, both clean, plus 38/38 parity tests and 3/3 real
  // nets. The original cause was never identified, so this is a
  // non-reproduction and not a diagnosis; if it returns, note that binding
  // sizes and arena layout are independent here (allocations come from
  // floats.size() * sizeof(float), never from the binding estimate), so
  // shrinking a binding moves no suballocation offset and cannot overlap a
  // neighbour -- that mechanism is already excluded.
  //
  // Note for anyone benchmarking against history: the over-declared build
  // measured ~4x FASTER (11.6ms vs 54ms per batch-32 eval). That number is not
  // a baseline. It was produced by bindings that ran past their resource, on
  // the configuration whose evaluations were wrong; padding alone does not
  // reproduce it (a correct 6x-padded binding measures the same as an exact
  // one), so the speed came from work that was not being done properly.
  static uint64_t ComputeBindingBytes(const Sizes& sizes,
                                      const Sizes& strides) {
    return CanonicalTensorBytes(sizes, strides);
  }

  dml::Expression AddTensor(const DmlPtr& w, DmlBindingRef::Kind kind,
                            Sizes sizes, Sizes strides,
                            bool owned_by_dml = false) {
    const uint64_t bytes = ComputeBindingBytes(sizes, strides);
    const dml::TensorDesc desc = MakeDesc(sizes, strides, owned_by_dml);
    // Contract assertion at the boundary rather than a test case: the
    // descriptor and the binding must agree on the tensor's size, for every
    // shape, including ones no parity net covers. Two sizing paths meet here
    // -- DirectMLX's TensorDesc constructor for dense tensors and this file's
    // arithmetic for strided views -- and a bug in either stays invisible
    // until it produces silently wrong output on a shape nobody tested.
    if (bytes != desc.totalTensorSizeInBytes) {
      throw Exception(
          "directml backend: binding size " + std::to_string(bytes) +
          " disagrees with the tensor descriptor's " +
          std::to_string(desc.totalTensorSizeInBytes) + " bytes");
    }
    dml::Expression e = dml::InputTensor(graph_, next_input_++, desc);
    bindings_.push_back({kind, w, bytes, owned_by_dml});
    return e;
  }

  dml::Graph graph_;
  DmlDeviceContext& ctx_;
  std::vector<DmlBindingRef> bindings_;
  uint32_t next_input_ = 0;
};

// Activation as a dml expression. Mish has no single DirectML op and is
// composed exactly as the CUDA/SYCL activate() defines it:
// x * tanh(softplus(x)). Swish likewise: x * sigmoid(x). RELU_2 is
// relu(x)^2.
template <typename DataType>
dml::Expression ActivationExpr(ActivationFunction act, dml::Expression x) {
  switch (act) {
    case ACTIVATION_NONE:
    case ACTIVATION_DEFAULT:
      return x;
    case ACTIVATION_RELU:
      return dml::ActivationRelu(x);
    case ACTIVATION_MISH:
      return x * dml::ActivationTanh(dml::ActivationSoftplus(x));
    case ACTIVATION_TANH:
      return dml::ActivationTanh(x);
    case ACTIVATION_SIGMOID:
      return dml::ActivationSigmoid(x);
    case ACTIVATION_SWISH:
      return x * dml::ActivationSigmoid(x);
    case ACTIVATION_RELU_2: {
      // One Relu node, squared: relu(x)^2, not two independent relu nodes.
      dml::Expression r = dml::ActivationRelu(x);
      return r * r;
    }
    case ACTIVATION_SELU:
      return dml::ActivationScaledElu(x, 1.67326324f, 1.05070098f);
    default:
      throw Exception("directml backend: activation not supported in graphs");
  }
}

// Fused activation for a producer node (Gemm/Conv/Add). Mish and Swish cannot
// be expressed as one DirectML fused activation (they need the pre-activation
// value), so they stay as separate graph nodes.
inline dml::FusedActivation TryFusedActivation(ActivationFunction act,
                                               bool enable) {
  if (!enable) return dml::FusedActivation::None();
  switch (act) {
    case ACTIVATION_RELU:
    case ACTIVATION_RELU_2:
      return dml::FusedActivation::Relu();
    case ACTIVATION_TANH:
      return dml::FusedActivation::Tanh();
    case ACTIVATION_SIGMOID:
      return dml::FusedActivation::Sigmoid();
    case ACTIVATION_SELU:
      return dml::FusedActivation::ScaledElu(1.67326324f, 1.05070098f);
    default:
      return dml::FusedActivation::None();
  }
}

// Applies whatever is left after a producer fused TryFusedActivation():
// RELU_2 still needs its square; the rest are already complete.
template <typename DataType>
dml::Expression ApplyRemainingActivation(ActivationFunction act,
                                         dml::Expression y, bool enable) {
  if (!enable) return ActivationExpr<DataType>(act, y);
  switch (act) {
    case ACTIVATION_NONE:
    case ACTIVATION_DEFAULT:
    case ACTIVATION_RELU:
    case ACTIVATION_TANH:
    case ACTIVATION_SIGMOID:
    case ACTIVATION_SELU:
      return y;  // already fused into the producer
    case ACTIVATION_RELU_2:
      return y * y;  // producer applied FusedActivation::Relu()
    default:
      return ActivationExpr<DataType>(act, y);  // Mish/Swish composition
  }
}

// Layer normalization, mirroring the SYCL layer_norm_kernel exactly:
//   t = act(input + bias) * alpha + skip
//   y = gamma * (t - mean) / sqrt(variance + eps) + beta
// where mean/variance are over the last (channel) dimension and bias/skip
// may be absent (the bias is the previous gemm's, fused here as in the CUDA
// backend's LayerNorm kernel). All tensors are [1, 1, T, C] except the
// per-channel ones which are [1, 1, 1, C].
template <typename DataType>
dml::Expression LayerNormExpr(dml::Expression input,
                              dml::Expression* bias, dml::Expression* skip,
                              dml::Expression& gammas, dml::Expression& betas,
                              float alpha, float eps,
                              ActivationFunction act) {
  dml::Expression t = input;
  if (bias) t = t + *bias;
  t = ActivationExpr<DataType>(act, t);
  if (alpha != 1.0f) t = t * alpha;
  if (skip) t = t + *skip;

  const uint32_t ln_axes[] = {3};
  dml::Expression mean =
      dml::Reduce(t, DML_REDUCE_FUNCTION_AVERAGE,
                  dml::Span<const uint32_t>(ln_axes, 1));
  const auto sizes = t.Impl()->GetOutputDesc().sizes;
  dml::Expression mean_b =
      GraphFactory<DataType>::ReinterpretView(mean, sizes, {0, 0, 1, 0});
  dml::Expression centered = t - mean_b;
  dml::Expression var =
      dml::Reduce(centered * centered, DML_REDUCE_FUNCTION_AVERAGE,
                  dml::Span<const uint32_t>(ln_axes, 1));
  dml::Expression inv_b = GraphFactory<DataType>::ReinterpretView(
      dml::Recip(dml::Sqrt(var + eps)), sizes, {0, 0, 1, 0});
  return centered * inv_b * gammas + betas;
}

// KDA output RMS norm: mixed * gammas / sqrt(mean(mixed^2) + eps), the
// applyKdaOutputGate-preceding norm from sycl EvalKda (which normalizes
// before gating on purpose -- they do not commute).
template <typename DataType>
dml::Expression RmsNormExpr(dml::Expression mixed, dml::Expression& gammas,
                            float eps) {
  const uint32_t rms_axes[] = {3};
  dml::Expression mean_sq =
      dml::Reduce(mixed * mixed, DML_REDUCE_FUNCTION_AVERAGE,
                  dml::Span<const uint32_t>(rms_axes, 1));
  const auto sizes = mixed.Impl()->GetOutputDesc().sizes;
  dml::Expression inv_b = GraphFactory<DataType>::ReinterpretView(
      dml::Recip(dml::Sqrt(mean_sq + eps)), sizes, {0, 0, 1, 0});
  return mixed * inv_b * gammas;
}

// Dispatches a compiled op with the layer's activation pointers substituted
// into the recorded binding order. Mirrors calling a CUDA kernel launcher
// with (output, input, input2, scratch).
template <typename DataType>
void DispatchOp(DmlExecScope& scope, DmlCompiledOp& op, DmlPtr input,
                DmlPtr input2, DmlPtr scratch, std::vector<DmlPtr> outputs,
                DmlPtr extra = {}) {
  std::vector<DmlPtr> ptrs;
  ptrs.reserve(op.bindings.size());
  for (const auto& b : op.bindings) {
    switch (b.kind) {
      case DmlBindingRef::Kind::kWeight:
        ptrs.push_back(b.weight);
        break;
      case DmlBindingRef::Kind::kInput:
        ptrs.push_back(input);
        break;
      case DmlBindingRef::Kind::kInput2:
        ptrs.push_back(input2);
        break;
      case DmlBindingRef::Kind::kScratch:
        ptrs.push_back(scratch);
        break;
      case DmlBindingRef::Kind::kExtra:
        ptrs.push_back(extra);
        break;
    }
  }
  DmlPtr transient;
  if (op.transient_bytes) transient = scope.TakeTransient(op.transient_bytes);
  scope.ctx().DispatchOperator(scope.list(), op.op.Get(), ptrs, op.bindings,
                               outputs, op.output_bytes, transient,
                               op.transient_bytes, !scope.suppress_barrier);
  if (scope.rebind_sink) {
    // Capture recording: remember exactly what this io bound, so replaying
    // the list can re-apply it (DmlRebindEntry).
    DmlRebindEntry entry;
    entry.op = op.op.Get();
    entry.inputs = std::move(ptrs);
    entry.meta = op.bindings;
    entry.outputs = std::move(outputs);
    entry.output_bytes = op.output_bytes;
    entry.transient = transient;
    entry.transient_bytes = op.transient_bytes;
    scope.rebind_sink->push_back(std::move(entry));
  }
}

}  // namespace

// DXC availability probe with external linkage (declared in layers.h so
// network construction can gate the SM 6.4 DP4A paths on it).
DxcCreateInstanceProc DxcCreateInstanceFn() {
  static DxcCreateInstanceProc fn = [] {
    HMODULE module = LoadLibraryW(L"dxcompiler.dll");
    if (!module) return static_cast<DxcCreateInstanceProc>(nullptr);
    return reinterpret_cast<DxcCreateInstanceProc>(
        GetProcAddress(module, "DxcCreateInstance"));
  }();
  return fn;
}

bool DxcAvailable() { return DxcCreateInstanceFn() != nullptr; }

// Shader-cache counters. Guarded by the same mutex as the map itself, so the
// accessors below report a consistent snapshot rather than torn reads.
namespace {
// Shader cache. Two structures with different jobs, which is the point:
//
//   completed_blobs  successful bytecode, BOUNDED. This is the memory the
//                    cache costs, so it is what the cap limits.
//   in_flight        compilations currently running, UNBOUNDED but transient:
//                    an entry exists only while its compile runs. Bounding
//                    this would reintroduce redundant concurrent compiles for
//                    exactly the keys the cap excluded, so the two are kept
//                    separate. Its size is bounded in practice by the number
//                    of threads compiling at once.
//
// Keeping them separate is what makes single-flight hold for every key,
// including keys past the retention cap and keys whose compile fails.
//
// Deliberately leaked rather than plain statics: entries hold COM references,
// and running their Release at static-destruction time would order them
// against the runtime's own teardown.
constexpr size_t kMaxShaderCacheEntries = 64;
constexpr char kShaderTarget[] = "cs_5_1";

// DXC ships with the Windows SDK / DirectX toolchain, not with every
// end-user machine, so it is loaded dynamically and its absence is a
// fallback, never a construction failure.
constexpr CLSID kDxcCompilerClsid = {
    0x73e22d93, 0xe6ce, 0x47f3,
    {0xb5, 0xbf, 0xf0, 0x66, 0x4f, 0x39, 0xc1, 0xb0}};
constexpr CLSID kDxcUtilsClsid = {
    0x6245d6af, 0x66e0, 0x48fd,
    {0x80, 0xb4, 0x4d, 0x27, 0x17, 0x96, 0x74, 0x8c}};

std::wstring ToWide(const std::string& text) {
  return std::wstring(text.begin(), text.end());
}

// Compiles one entry point to DXIL (`target`, default cs_6_0). Returns null
// and fills `error` on failure; the caller falls back to FXC or throws.
ComPtr<ID3DBlob> CompileWithDxc(
    const char* source, size_t source_len, const char* filename,
    const char* entry_point, bool debug,
    const std::vector<std::pair<std::string, std::string>>& macros,
    std::string* error, const wchar_t* target = L"cs_6_0") {
  DxcCreateInstanceProc create = DxcCreateInstanceFn();
  if (!create) {
    *error = "dxcompiler.dll is not available";
    return nullptr;
  }
  ComPtr<IDxcUtils> utils;
  if (FAILED(create(kDxcUtilsClsid, __uuidof(IDxcUtils),
                    reinterpret_cast<void**>(utils.GetAddressOf())))) {
    *error = "DxcCreateInstance(IDxcUtils) failed";
    return nullptr;
  }
  ComPtr<IDxcBlobEncoding> source_blob;
  if (FAILED(utils->CreateBlob(source, static_cast<UINT32>(source_len),
                               DXC_CP_UTF8, source_blob.GetAddressOf()))) {
    *error = "IDxcUtils::CreateBlob failed";
    return nullptr;
  }
  DxcBuffer buffer = {};
  buffer.Ptr = source_blob->GetBufferPointer();
  buffer.Size = source_blob->GetBufferSize();
  buffer.Encoding = DXC_CP_UTF8;

  std::vector<std::wstring> arg_storage = {
      L"-T", target, L"-E", ToWide(entry_point), L"-HV", L"2018"};
  arg_storage.push_back(debug ? L"-Od" : L"-O3");
  for (const auto& m : macros) {
    std::wstring def = L"-D" + ToWide(m.first) + L"=" + ToWide(m.second);
    arg_storage.push_back(std::move(def));
  }
  std::vector<LPCWSTR> args;
  args.reserve(arg_storage.size());
  for (const auto& arg : arg_storage) args.push_back(arg.c_str());

  ComPtr<IDxcCompiler3> compiler;
  if (FAILED(create(kDxcCompilerClsid, __uuidof(IDxcCompiler3),
                    reinterpret_cast<void**>(compiler.GetAddressOf())))) {
    *error = "DxcCreateInstance(IDxcCompiler3) failed";
    return nullptr;
  }
  ComPtr<IDxcResult> result;
  const HRESULT hr = compiler->Compile(
      &buffer, args.data(), static_cast<UINT32>(args.size()), nullptr,
      __uuidof(IDxcResult), reinterpret_cast<void**>(result.GetAddressOf()));
  if (FAILED(hr) || !result) {
    *error = "IDxcCompiler3::Compile failed";
    return nullptr;
  }
  HRESULT status = E_FAIL;
  result->GetStatus(&status);
  if (FAILED(status)) {
    ComPtr<IDxcBlobUtf8> errors;
    result->GetOutput(DXC_OUT_ERRORS, __uuidof(IDxcBlobUtf8),
                      reinterpret_cast<void**>(errors.GetAddressOf()), nullptr);
    if (errors) {
      error->assign(errors->GetStringPointer(), errors->GetStringLength());
    } else {
      *error = "DXC compilation failed";
    }
    return nullptr;
  }
  ComPtr<IDxcBlob> dxil;
  if (FAILED(result->GetResult(dxil.GetAddressOf())) || !dxil) {
    *error = "IDxcResult::GetResult failed";
    return nullptr;
  }
  // The rest of the backend (and the shader cache) speaks ID3DBlob; the
  // DXIL container is just bytes to D3D12, so copy it once at load.
  ComPtr<ID3DBlob> blob;
  if (FAILED(D3DCreateBlob(dxil->GetBufferSize(), blob.GetAddressOf()))) {
    *error = "D3DCreateBlob failed";
    return nullptr;
  }
  std::memcpy(blob->GetBufferPointer(), dxil->GetBufferPointer(),
              dxil->GetBufferSize());
  return blob;
}

// One compilation, shared by every caller that asks for the same key while it
// runs. A wave of callers costs exactly one D3DCompile whether it succeeds or
// fails, and every one of them sees that attempt's outcome.
struct ShaderFlight {
  std::mutex mutex;
  std::condition_variable done_cv;
  bool done = false;
  bool failed = false;
  ComPtr<ID3DBlob> blob;  // set iff it succeeded
  std::string error;      // set iff it failed
};

std::mutex* shader_cache_mutex = new std::mutex();
std::map<std::string, ComPtr<ID3DBlob>>* completed_blobs =
    new std::map<std::string, ComPtr<ID3DBlob>>();
std::map<std::string, std::shared_ptr<ShaderFlight>>* in_flight =
    new std::map<std::string, std::shared_ptr<ShaderFlight>>();
int shader_cache_hits = 0;
int shader_cache_attempts = 0;
// Callers currently blocked on someone else's flight. Exposed for tests so a
// single-flight assertion can be made deterministic -- a test can wait until
// the waiters have provably joined instead of hoping the threads overlapped.
int shader_cache_waiting = 0;
// Test-only seam: run by the owning call after its flight is registered and
// before D3DCompile, so a test can hold the flight open. Null in production.
std::function<void()>* shader_cache_flight_hook = new std::function<void()>();
}  // namespace

namespace shader_cache {

std::string MakeKey(
    const char* source, size_t source_len, const char* filename,
    const char* entry_point, const char* target, uint32_t flags,
    const std::vector<std::pair<std::string, std::string>>& effective_macros) {
  // Length-prefix every field so the concatenation cannot be ambiguous: no
  // separator byte can collide with shader source text, which may contain
  // anything.
  //
  // Every input D3DCompile receives is in the key, including ones that are
  // constant today. filename reaches the compiler as source metadata, and
  // target and flags are fixed only by current convention -- keying on them
  // costs nothing and means a future change cannot silently alias two
  // different compilations onto one blob.
  std::string key;
  key.reserve(source_len + 128);
  const auto add_field = [&key](const char* data, size_t len) {
    key += std::to_string(len);
    key += ':';
    key.append(data, len);
  };
  add_field(source, source_len);
  add_field(filename, strlen(filename));
  add_field(entry_point, strlen(entry_point));
  add_field(target, strlen(target));
  const std::string flag_text = std::to_string(flags);
  add_field(flag_text.data(), flag_text.size());
  // Ordered, not sorted: macro order is part of what was compiled.
  for (const auto& m : effective_macros) {
    add_field(m.first.data(), m.first.size());
    add_field(m.second.data(), m.second.size());
  }
  return key;
}

int Attempts() {
  std::lock_guard<std::mutex> lock(*shader_cache_mutex);
  return shader_cache_attempts;
}
int Hits() {
  std::lock_guard<std::mutex> lock(*shader_cache_mutex);
  return shader_cache_hits;
}
size_t Size() {
  std::lock_guard<std::mutex> lock(*shader_cache_mutex);
  return completed_blobs->size();
}
size_t Capacity() { return kMaxShaderCacheEntries; }
size_t InFlight() {
  std::lock_guard<std::mutex> lock(*shader_cache_mutex);
  return in_flight->size();
}
size_t Waiting() {
  std::lock_guard<std::mutex> lock(*shader_cache_mutex);
  return static_cast<size_t>(shader_cache_waiting);
}
void SetFlightHookForTesting(std::function<void()> hook) {
  std::lock_guard<std::mutex> lock(*shader_cache_mutex);
  *shader_cache_flight_hook = std::move(hook);
}

void ResetForTesting() {
  // QUIESCENT ONLY. This drops the retained blobs and zeroes the counters; it
  // does not and cannot cancel a compile that is already running. Calling it
  // while any CompileHlsl is in flight would let that call finish and then
  // publish its result into a cache the test believes it just emptied, so
  // every caller must ensure its threads are joined first. Asserted rather
  // than trusted.
  std::lock_guard<std::mutex> lock(*shader_cache_mutex);
  assert(in_flight->empty() &&
         "ResetForTesting called while a compile is in flight");
  completed_blobs->clear();
  in_flight->clear();
  shader_cache_hits = 0;
  shader_cache_attempts = 0;
}

}  // namespace shader_cache

// Shader Model selection for the hand-written kernels. Process-global
// because CompileHlsl is a free function; the backend runs one device per
// process in practice. 6 uses DXC (SM6 wave intrinsics in layer_norm.hlsl)
// and falls back to FXC when dxcompiler.dll is unavailable.
std::atomic<int> g_shader_model{5};

void SetDirectMlShaderModel(int model) { g_shader_model.store(model); }

// Compiles an HLSL compute shader, memoising the result. FXC dominates backend
// startup: the KDA recurrence shader is specialised on key_dim/value_dim and
// unrolls a 64-step scan, making it by far the most expensive compile, and a
// net compiles it once per KDA encoder -- identically each time. Measurements
// live in the review record rather than here, because they are specific to a
// machine and a net and go stale in a way this comment cannot.
ComPtr<ID3DBlob> CompileHlsl(
    const char* source, size_t source_len, const char* filename,
    const char* entry_point, bool fp16,
    const std::vector<std::pair<std::string, std::string>>& extra_defines) {
  // The effective macro list, built once and used for BOTH the key and the
  // compile, so the key cannot drift from what was actually compiled.
  std::vector<std::pair<std::string, std::string>> effective_macros;
  effective_macros.reserve(extra_defines.size() + 2);
  effective_macros.emplace_back("INPUT_TYPE", fp16 ? "half" : "float");
  effective_macros.emplace_back("INPUT_TYPE4", fp16 ? "half4" : "float4");
  for (const auto& d : extra_defines) effective_macros.push_back(d);

  // Owned storage: D3D_SHADER_MACRO holds bare pointers into whatever the
  // caller passed, and the terminator must stay a {nullptr, nullptr} pair.
  std::vector<D3D_SHADER_MACRO> macros;
  macros.reserve(effective_macros.size() + 1);
  for (const auto& m : effective_macros) {
    macros.push_back({m.first.c_str(), m.second.c_str()});
  }
  macros.push_back({nullptr, nullptr});

  UINT flags = D3DCOMPILE_OPTIMIZATION_LEVEL3;
#ifndef NDEBUG
  flags |= D3DCOMPILE_DEBUG | D3DCOMPILE_SKIP_OPTIMIZATION;
#endif

  const bool debug_build =
#ifndef NDEBUG
      true;
#else
      false;
#endif
  const bool use_dxc = g_shader_model.load() >= 6 && DxcAvailable();
  const char* target = use_dxc ? "cs_6_0" : kShaderTarget;
  const std::string key =
      shader_cache::MakeKey(source, source_len, filename, entry_point, target,
                            flags, effective_macros);

  // Resolve under the global lock, then release it. A compile never runs while
  // this lock is held, so distinct keys compile concurrently.
  std::shared_ptr<ShaderFlight> flight;
  bool owner = false;
  {
    std::lock_guard<std::mutex> lock(*shader_cache_mutex);
    auto done = completed_blobs->find(key);
    if (done != completed_blobs->end()) {
      ++shader_cache_hits;
      return done->second;
    }
    auto running = in_flight->find(key);
    if (running != in_flight->end()) {
      flight = running->second;  // join the compile already under way
    } else {
      flight = std::make_shared<ShaderFlight>();
      (*in_flight)[key] = flight;
      owner = true;
    }
  }

  if (!owner) {
    // Wait for the in-flight attempt and take its outcome, success or failure.
    // Waiters never start a second compile of a key already being compiled,
    // and never touch the maps -- which is why a waiter cannot erase an entry
    // installed by a later call.
    {
      std::lock_guard<std::mutex> lock(*shader_cache_mutex);
      ++shader_cache_waiting;
    }
    std::unique_lock<std::mutex> wait_lock(flight->mutex);
    flight->done_cv.wait(wait_lock, [&flight] { return flight->done; });
    {
      std::lock_guard<std::mutex> lock(*shader_cache_mutex);
      --shader_cache_waiting;
    }
    if (flight->failed) throw Exception(flight->error);
    ComPtr<ID3DBlob> blob = flight->blob;
    wait_lock.unlock();
    std::lock_guard<std::mutex> lock(*shader_cache_mutex);
    ++shader_cache_hits;
    return blob;
  }

  {
    std::function<void()> hook;
    {
      std::lock_guard<std::mutex> lock(*shader_cache_mutex);
      hook = *shader_cache_flight_hook;
      // Counted before the call, so a compile that fails is still an attempt.
      ++shader_cache_attempts;
    }
    // Outside the lock: the hook exists precisely to block, and holding the
    // global lock here would stop waiters from ever joining the flight.
    if (hook) hook();
  }
  // FXC caps at shader model 5.1 where `half` is min16float; genuine 16-bit
  // storage would need DXC (cs_6_2 + -enable-16bit-types), same caveat as
  // kda_recurrence.hlsl. shader_model=6 asks DXC for cs_6_0 (the SM6 wave
  // path in layer_norm.hlsl) and falls back to FXC when dxcompiler.dll or
  // dxil.dll is missing, so an end-user machine without the toolchain still
  // runs.
  ComPtr<ID3DBlob> shader, errors;
  HRESULT hr = E_FAIL;
  std::string dxc_error;
  if (use_dxc) {
    shader = CompileWithDxc(source, source_len, filename, entry_point,
                            debug_build, effective_macros, &dxc_error);
    hr = shader ? S_OK : E_FAIL;
    if (!shader) {
      static std::atomic<bool> logged{false};
      if (!logged.exchange(true)) {
        CERR << "directml: DXC compile of " << filename
             << " failed, falling back to FXC: " << dxc_error;
      }
    }
  }
  if (!shader) {
    hr = D3DCompile(source, source_len, filename, macros.data(),
                    nullptr /* no shader #includes */, entry_point,
                    kShaderTarget, flags, 0, &shader, &errors);
  }
  const bool failed = FAILED(hr);
  std::string message;
  if (failed) {
    message = "Failed to compile ";
    message += filename;
    message += ": ";
    if (errors) {
      message.append(static_cast<const char*>(errors->GetBufferPointer()),
                     errors->GetBufferSize());
    } else if (!dxc_error.empty()) {
      message += dxc_error;
    } else {
      message += "HRESULT 0x" + std::to_string(static_cast<uint32_t>(hr));
    }
  }

  {
    std::lock_guard<std::mutex> lock(*shader_cache_mutex);
    // Retire THIS flight, identified by pointer. Erasing by key alone could
    // delete a different flight that a later call installed for the same key
    // after ours finished, silently discarding its result.
    auto running = in_flight->find(key);
    if (running != in_flight->end() && running->second == flight) {
      in_flight->erase(running);
    }
    // Only successes are retained, and only within the bound. A failure
    // leaves nothing behind, so the next call starts a fresh attempt; past
    // the bound the blob is returned but not stored, so a later wave
    // recompiles it once rather than evicting something else.
    if (!failed && completed_blobs->size() < kMaxShaderCacheEntries) {
      (*completed_blobs)[key] = shader;
    }
  }

  {
    std::lock_guard<std::mutex> publish_lock(flight->mutex);
    flight->failed = failed;
    flight->error = message;
    flight->blob = shader;
    flight->done = true;
  }
  flight->done_cv.notify_all();

  if (failed) throw Exception(message);
  return shader;
}

ComPtr<ID3DBlob> CompileHlslSm64(
    const char* source, size_t source_len, const char* filename,
    const char* entry_point,
    const std::vector<std::pair<std::string, std::string>>& defines) {
  const bool debug_build =
#ifndef NDEBUG
      true;
#else
      false;
#endif
  const uint32_t flags = debug_build ? 1u : 0u;
  const std::string key = shader_cache::MakeKey(
      source, source_len, filename, entry_point, "cs_6_4", flags, defines);
  {
    std::lock_guard<std::mutex> lock(*shader_cache_mutex);
    auto it = completed_blobs->find(key);
    if (it != completed_blobs->end()) {
      ++shader_cache_hits;
      return it->second;
    }
    ++shader_cache_attempts;
  }
  std::string dxc_error;
  ComPtr<ID3DBlob> shader =
      CompileWithDxc(source, source_len, filename, entry_point, debug_build,
                     defines, &dxc_error, L"cs_6_4");
  if (!shader) {
    throw Exception(std::string("Failed to compile SM 6.4 shader ") + filename +
                    ":" + entry_point + ": " + dxc_error);
  }
  {
    std::lock_guard<std::mutex> lock(*shader_cache_mutex);
    if (completed_blobs->size() < kMaxShaderCacheEntries) {
      (*completed_blobs)[key] = shader;
    }
  }
  return shader;
}


// ===========================================================================
// DmlDeviceContext / DmlHalf / DmlWeightUploader plumbing
// ===========================================================================

DmlHalf::DmlHalf(float f) : bits(F32toF16Bits(f)) {}
DmlHalf::operator float() const { return F16BitsToF32(bits); }

// Implemented in network_directml.cc (device bring-up lives there, like the
// CUDA backend's device discovery in network_cuda.cc).
IDMLBindingTable* DmlDeviceContext::GetOrCreateBindingTable(
    IDMLCompiledOperator* op) {
  auto it = tables_.find(op);
  if (it != tables_.end()) return it->second[active_table_slot_].Get();

  // The table must cover the dispatchable's RequiredDescriptorCount, which
  // includes DML-internal intermediates (e.g. the KDA projection graph
  // needs 105). A smaller table than required fails E_INVALIDARG, and this
  // driver reports some undersized-table failures with the misleading
  // DXGI_ERROR_DEVICE_REMOVED code instead.
  const uint32_t slots =
      std::max<uint32_t>(op->GetBindingProperties().RequiredDescriptorCount,
                         1u);
  std::array<ComPtr<IDMLBindingTable>, 2> pair;
  for (auto& table : pair) {
    D3D12_CPU_DESCRIPTOR_HANDLE cpu = descriptors_.TakeCpu(slots);
    DML_BINDING_TABLE_DESC table_desc = {};
    table_desc.Dispatchable = op;
    table_desc.CPUDescriptorHandle = cpu;
    table_desc.GPUDescriptorHandle = descriptors_.CpuToGpu(cpu);
    table_desc.SizeInDescriptors = slots;
    ReportDmlErrors(
        dml_device_->CreateBindingTable(&table_desc, IID_PPV_ARGS(&table)),
        "CreateBindingTable");
  }
  all_ops_.push_back(op);
  auto inserted = tables_.emplace(op, std::move(pair));
  return inserted.first->second[active_table_slot_].Get();
}

void DmlDeviceContext::RegisterCompiledOp(
    IDMLCompiledOperator* op, const std::vector<DmlBindingRef>& bindings,
    uint64_t persistent_bytes, uint64_t transient_bytes) {
  for (const auto& registered : registered_ops_) {
    if (registered.op == op) return;
  }
  GetOrCreateBindingTable(op);
  registered_ops_.push_back({op, bindings, persistent_bytes, transient_bytes});
}

uint64_t DmlDeviceContext::MaxTransientBytes() const {
  uint64_t max_bytes = 0;
  for (const auto& registered : registered_ops_) {
    max_bytes = std::max(max_bytes, registered.transient_bytes);
  }
  return max_bytes;
}

void DmlDeviceContext::InitializeCompiledOperators(
    ID3D12GraphicsCommandList* list) {
  if (operators_initialized_ || all_ops_.empty()) return;

  if (registered_ops_.size() != all_ops_.size()) {
    throw Exception(
        "directml backend: registered op count does not match all_ops_");
  }
  uint64_t total_persistent = 0;
  for (const auto& registered : registered_ops_) {
    if (registered.persistent_bytes) {
      total_persistent += AlignUp(registered.persistent_bytes);
    }
  }
  if (total_persistent) {
    persistent_arena_.Create(device_.Get(), total_persistent, "persistent");
    note_committed(total_persistent);
  }
  persistent_bindings_.clear();
  uint32_t packed_ops = 0;
  for (const auto& registered : registered_ops_) {
    if (!registered.persistent_bytes) continue;
    DmlPtr slice = persistent_arena_.Allocate(registered.persistent_bytes);
    persistent_bindings_[registered.op] = {slice, registered.persistent_bytes};
    ++packed_ops;
  }

  // DirectML 1.15.6 (Iris Xe) silently skips an operator-initializer
  // dispatch when BindOutputs mixes DML_BINDING_TYPE_NONE with buffer
  // entries, leaving meta-commands uninitialized (ExecuteMetaCommand before
  // InitializeMetaCommand). Plain and packed operators therefore get a pass
  // each, each with homogeneous output bindings.
  std::vector<IDMLCompiledOperator*> plain_targets;
  std::vector<IDMLCompiledOperator*> packed_targets;
  std::vector<const DmlRegisteredOp*> packed_regs;
  plain_targets.reserve(all_ops_.size() - packed_ops);
  packed_targets.reserve(packed_ops);
  packed_regs.reserve(packed_ops);
  for (const auto& registered : registered_ops_) {
    if (!registered.persistent_bytes) {
      for (const auto& binding : registered.bindings) {
        if (binding.owned_by_dml) {
          throw Exception(
              "directml backend: operator owns a weight tensor but has no "
              "persistent resource");
        }
      }
      plain_targets.push_back(registered.op);
      continue;
    }
    packed_targets.push_back(registered.op);
    packed_regs.push_back(&registered);
  }

  // Records one initializer pass. `bind_owned_inputs` selects the packed
  // format: owned weights in a buffer array on input and a persistent buffer
  // on output. The plain format needs neither, matching Brief 0B's all-NONE
  // outputs.
  auto run_init_pass = [&](const std::vector<IDMLCompiledOperator*>& targets,
                           const std::vector<const DmlRegisteredOp*>& regs,
                           bool bind_owned_inputs) {
    init_passes_.emplace_back();
    DmlInitPass& pass = init_passes_.back();
    ReportDmlErrors(dml_device_->CreateOperatorInitializer(
                        static_cast<UINT>(targets.size()), targets.data(),
                        IID_PPV_ARGS(&pass.initializer)),
                    "CreateOperatorInitializer");
    const DML_BINDING_PROPERTIES props =
        pass.initializer->GetBindingProperties();
    if (props.PersistentResourceSize != 0) {
      throw Exception(
          "directml backend: operator initializer unexpectedly requires a "
          "persistent resource");
    }
    const uint32_t slots =
        std::max<uint32_t>(props.RequiredDescriptorCount, 1u);
    D3D12_CPU_DESCRIPTOR_HANDLE cpu = descriptors_.TakeCpu(slots);
    DML_BINDING_TABLE_DESC table_desc = {};
    table_desc.Dispatchable = pass.initializer.Get();
    table_desc.CPUDescriptorHandle = cpu;
    table_desc.GPUDescriptorHandle = descriptors_.CpuToGpu(cpu);
    table_desc.SizeInDescriptors = slots;
    ReportDmlErrors(
        dml_device_->CreateBindingTable(&table_desc, IID_PPV_ARGS(&pass.table)),
        "CreateBindingTable (operator initializer)");

    if (bind_owned_inputs) {
      std::vector<std::vector<DML_BUFFER_BINDING>> input_buffers(
          targets.size());
      std::vector<DML_BUFFER_ARRAY_BINDING> input_arrays(targets.size());
      std::vector<DML_BINDING_DESC> input_descs(targets.size());
      for (size_t i = 0; i < targets.size(); ++i) {
        const auto& bindings = regs[i]->bindings;
        input_buffers[i].resize(bindings.size());
        for (size_t j = 0; j < bindings.size(); ++j) {
          const auto& binding = bindings[j];
          if (!binding.owned_by_dml) {
            input_buffers[i][j] = {nullptr, 0, 0};
            continue;
          }
          if (!binding.weight.res || binding.weight.offset + binding.bytes >
                                         binding.weight.res->GetDesc().Width) {
            throw Exception(
                "directml backend: OWNED_BY_DML weight binding out of range");
          }
          input_buffers[i][j] = {binding.weight.res, binding.weight.offset,
                                 binding.bytes};
        }
        input_arrays[i].BindingCount =
            static_cast<UINT>(input_buffers[i].size());
        input_arrays[i].Bindings = input_buffers[i].data();
        input_descs[i].Type = DML_BINDING_TYPE_BUFFER_ARRAY;
        input_descs[i].Desc = &input_arrays[i];
      }
      pass.table->BindInputs(static_cast<UINT>(input_descs.size()),
                             input_descs.data());
    }

    std::vector<DML_BUFFER_BINDING> out_buffers(targets.size());
    std::vector<DML_BINDING_DESC> output_bindings(targets.size());
    for (size_t i = 0; i < targets.size(); ++i) {
      if (!bind_owned_inputs) {
        output_bindings[i].Type = DML_BINDING_TYPE_NONE;
        output_bindings[i].Desc = nullptr;
        continue;
      }
      auto it = persistent_bindings_.find(targets[i]);
      if (it == persistent_bindings_.end()) {
        throw Exception("directml backend: missing persistent binding");
      }
      out_buffers[i] = {it->second.first.res, it->second.first.offset,
                        it->second.second};
      output_bindings[i].Type = DML_BINDING_TYPE_BUFFER;
      output_bindings[i].Desc = &out_buffers[i];
    }
    pass.table->BindOutputs(static_cast<UINT>(output_bindings.size()),
                            output_bindings.data());

    if (props.TemporaryResourceSize != 0) {
      pass.temp_resource = detail::CreateBuffer(
          device_.Get(), props.TemporaryResourceSize, D3D12_HEAP_TYPE_DEFAULT,
          D3D12_RESOURCE_STATE_UNORDERED_ACCESS, "dml-init-temp",
          D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
      note_committed(props.TemporaryResourceSize);
      DML_BUFFER_BINDING temp_binding{pass.temp_resource.Get(), 0,
                                      props.TemporaryResourceSize};
      DML_BINDING_DESC temp_desc{DML_BINDING_TYPE_BUFFER, &temp_binding};
      pass.table->BindTemporaryResource(&temp_desc);
    }

    ID3D12DescriptorHeap* heap = descriptors_.heap();
    list->SetDescriptorHeaps(1, &heap);
    recorder_->RecordDispatch(list, pass.initializer.Get(), pass.table.Get());

    D3D12_RESOURCE_BARRIER barrier = {};
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    barrier.Flags = D3D12_RESOURCE_BARRIER_FLAG_NONE;
    list->ResourceBarrier(1, &barrier);
  };

  if (pack_weights_ || total_persistent) {
    CERR << "directml: packed weights persistent_arena=" << total_persistent
         << " bytes across " << packed_ops << "/" << all_ops_.size() << " ops";
  }
  if (!plain_targets.empty()) {
    run_init_pass(plain_targets, {}, false);
  }
  if (!packed_targets.empty()) {
    run_init_pass(packed_targets, packed_regs, true);
  }

  operators_initialized_ = true;
}

void DmlDeviceContext::ReleaseInitTemp() {
  init_passes_.clear();
  registered_ops_.clear();
}

// Apply one dispatch's bindings to its op's table. Shared by the record
// path (DispatchOperator) and the replay re-bind path (RebindCaptured):
// under DML_EXECUTION_FLAG_DESCRIPTORS_VOLATILE the table contents read at
// execution time are authoritative, so every execution must be preceded by
// its own io's bindings. Callers hold eval_lock_.
static void ApplyBindings(IDMLBindingTable* table,
                          const std::vector<DmlPtr>& inputs,
                          const std::vector<DmlBindingRef>& meta,
                          const std::vector<DmlPtr>& outputs,
                          const std::vector<uint64_t>& output_bytes,
                          DmlPtr transient, uint64_t transient_bytes,
                          DmlPtr persistent, uint64_t persistent_bytes) {
  std::vector<DML_BUFFER_BINDING> buffer_bindings(inputs.size());
  std::vector<DML_BINDING_DESC> binding_descs(inputs.size());
  for (size_t i = 0; i < inputs.size(); ++i) {
    if (meta[i].owned_by_dml) {
      // DirectML contract: an OWNED_BY_DML input is bound only to the
      // initializer; at execution time its slot must be DML_BINDING_TYPE_NONE
      // and the persistent resource is bound separately.
      binding_descs[i].Type = DML_BINDING_TYPE_NONE;
      binding_descs[i].Desc = nullptr;
      continue;
    }
    buffer_bindings[i].Buffer = inputs[i].res;
    buffer_bindings[i].Offset = inputs[i].offset;
    // A binding must never extend past the end of its resource. This used to
    // silently clamp, back when meta[i].bytes was a wild over-estimate that
    // ran off the end of the arena -- the value head's [1, 1, 128, 8192]
    // ip1_val_w asked for 268MB of a 25MB weight arena, DirectML read out of
    // bounds, and the value and moves-left heads returned garbage while
    // narrower heads in the same net stayed bit-exact.
    //
    // Sizes are canonical since 794bb49, so this can now only fire on a
    // genuine sizing or offset bug, and clamping such a bug would under-bind:
    // a DirectML contract violation that produces wrong numbers quietly,
    // which is the exact failure mode that cost days here. Throw instead.
    const uint64_t size = meta[i].bytes;
    if (inputs[i].res) {
      const uint64_t resource_bytes = inputs[i].res->GetDesc().Width;
      if (inputs[i].offset + size > resource_bytes) {
        throw Exception(
            "directml backend: binding of " + std::to_string(size) +
            " bytes at offset " + std::to_string(inputs[i].offset) +
            " runs past the end of a " + std::to_string(resource_bytes) +
            "-byte resource");
      }
    }
    buffer_bindings[i].SizeInBytes = size;
    binding_descs[i].Type = DML_BINDING_TYPE_BUFFER;
    binding_descs[i].Desc = &buffer_bindings[i];
  }
  if (!binding_descs.empty()) {
    table->BindInputs(static_cast<UINT>(binding_descs.size()),
                      binding_descs.data());
  }

  if (transient_bytes) {
    DML_BUFFER_BINDING tb{transient.res, transient.offset, transient_bytes};
    DML_BINDING_DESC td{DML_BINDING_TYPE_BUFFER, &tb};
    table->BindTemporaryResource(&td);
  }

  std::vector<DML_BUFFER_BINDING> out_bindings(outputs.size());
  std::vector<DML_BINDING_DESC> out_descs(outputs.size());
  for (size_t i = 0; i < outputs.size(); ++i) {
    out_bindings[i].Buffer = outputs[i].res;
    out_bindings[i].Offset = outputs[i].offset;
    out_bindings[i].SizeInBytes = output_bytes[i];
    out_descs[i].Type = DML_BINDING_TYPE_BUFFER;
    out_descs[i].Desc = &out_bindings[i];
  }
  table->BindOutputs(static_cast<UINT>(out_descs.size()), out_descs.data());

  if (persistent_bytes) {
    DML_BUFFER_BINDING persistent_binding{persistent.res, persistent.offset,
                                          persistent_bytes};
    DML_BINDING_DESC persistent_desc{DML_BINDING_TYPE_BUFFER,
                                     &persistent_binding};
    table->BindPersistentResource(&persistent_desc);
  }
}

void DmlDeviceContext::RebindCaptured(const DmlRebindEntry& entry) {
  IDMLBindingTable* table = GetOrCreateBindingTable(entry.op);
  DmlPtr persistent;
  uint64_t persistent_bytes = 0;
  auto it = persistent_bindings_.find(entry.op);
  if (it != persistent_bindings_.end()) {
    persistent = it->second.first;
    persistent_bytes = it->second.second;
  }
  ApplyBindings(table, entry.inputs, entry.meta, entry.outputs,
                entry.output_bytes, entry.transient, entry.transient_bytes,
                persistent, persistent_bytes);
}

void DmlDeviceContext::DispatchOperator(
    ID3D12GraphicsCommandList* list, IDMLCompiledOperator* op,
    const std::vector<DmlPtr>& inputs, const std::vector<DmlBindingRef>& meta,
    const std::vector<DmlPtr>& outputs,
    const std::vector<uint64_t>& output_bytes, DmlPtr transient,
    uint64_t transient_bytes, bool emit_barrier) {
  IDMLBindingTable* table = GetOrCreateBindingTable(op);  // created at build
  DmlPtr persistent;
  uint64_t persistent_bytes = 0;
  auto it = persistent_bindings_.find(op);
  if (it != persistent_bindings_.end()) {
    persistent = it->second.first;
    persistent_bytes = it->second.second;
  }
  ApplyBindings(table, inputs, meta, outputs, output_bytes, transient,
                transient_bytes, persistent, persistent_bytes);

  recorder_->RecordDispatch(list, op, table);
  if (!emit_barrier) return;  // head_overlap tail group

  // A global UAV barrier between dispatches: layers are strictly sequential
  // so this is correct, if conservative.
  D3D12_RESOURCE_BARRIER barrier = {};
  barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
  barrier.Flags = D3D12_RESOURCE_BARRIER_FLAG_NONE;
  list->ResourceBarrier(1, &barrier);
}

void DmlDeviceContext::DumpDiagnostics(HRESULT hr, const char* what) {
  // #835 stage 8: the error-path log the item asks for -- caller location is
  // already on the Report* line; this adds GPU identity, a memory snapshot,
  // arena/pool occupancy and (when DRED was armed at creation) the
  // device-state + page-fault + breadcrumb post-mortem.
  CERR << "[dml-diag] snapshot after '" << what << "' (hr=0x" << std::hex
       << static_cast<unsigned long>(hr) << std::dec << ")";
  DXGI_ADAPTER_DESC1 ad{};
  if (adapter_) adapter_->GetDesc1(&ad);
  if (adapter_) {
    std::string name;
    for (const wchar_t* p = ad.Description; *p; ++p) {
      name += static_cast<char>(*p);
    }
    CERR << "[dml-diag] adapter: " << name << " vendor=0x" << std::hex
         << ad.VendorId << " device=0x" << ad.DeviceId << std::dec
         << " luid={"
         << ad.AdapterLuid.LowPart << "," << ad.AdapterLuid.HighPart << "}";
  }
  CERR << "[dml-diag] dedicated video "
       << (ad.DedicatedVideoMemory >> 20) << "MB / shared system "
       << (ad.SharedSystemMemory >> 20) << "MB";
  ComPtr<IDXGIAdapter3> a3;
  if (adapter_ && SUCCEEDED(adapter_.As(&a3))) {
    DXGI_QUERY_VIDEO_MEMORY_INFO local{};
    if (SUCCEEDED(a3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL,
                                           &local))) {
      CERR << "[dml-diag] local segment: usage " << (local.CurrentUsage >> 20)
           << "MB / budget " << (local.Budget >> 20) << "MB";
    }
    DXGI_QUERY_VIDEO_MEMORY_INFO nonlocal{};
    if (SUCCEEDED(a3->QueryVideoMemoryInfo(
            0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &nonlocal))) {
      CERR << "[dml-diag] non-local segment: usage "
           << (nonlocal.CurrentUsage >> 20) << "MB / budget "
           << (nonlocal.Budget >> 20) << "MB";
    }
  }
  CERR << "[dml-diag] descriptors " << descriptors_.used() << "/"
       << descriptors_.capacity() << ", captures " << capture_count_
       << ", ctx-accounted committed " << (committed_bytes_.load() >> 20)
       << "MB";
  for (const auto* arena : DmlArena::ArenaRegistry()) {
    if (!arena) continue;
    CERR << "[dml-diag] arena '" << arena->name_for_diag() << "' capacity "
         << (arena->size() >> 20) << "MB, high-water "
         << (arena->high_water() >> 20) << "MB";
  }
  if (dred_.Get() && device_) {
    CERR << "[dml-diag] device-removed reason: 0x" << std::hex
         << static_cast<unsigned long>(device_->GetDeviceRemovedReason())
         << std::dec;
    CERR << "[dml-diag] DRED device state: "
         << static_cast<int>(dred_->GetDeviceState());
    D3D12_DRED_PAGE_FAULT_OUTPUT2 pf{};
    if (SUCCEEDED(dred_->GetPageFaultAllocationOutput2(&pf))) {
      CERR << "[dml-diag] DRED page-fault VA=0x" << std::hex
           << pf.PageFaultVA << std::dec;
      int shown = 0;
      for (const auto* n = pf.pHeadExistingAllocationNode;
           n && shown < 6; n = n->pNext, ++shown) {
        CERR << "[dml-diag]   live alloc: "
             << (n->ObjectNameA ? n->ObjectNameA : "(unnamed)");
      }
      shown = 0;
      for (const auto* n = pf.pHeadRecentFreedAllocationNode;
           n && shown < 6; n = n->pNext, ++shown) {
        CERR << "[dml-diag]   recent-freed: "
             << (n->ObjectNameA ? n->ObjectNameA : "(unnamed)");
      }
    }
    D3D12_DRED_AUTO_BREADCRUMBS_OUTPUT1 ab{};
    if (SUCCEEDED(dred_->GetAutoBreadcrumbsOutput1(&ab)) &&
        ab.pHeadAutoBreadcrumbNode) {
      for (const auto* n = ab.pHeadAutoBreadcrumbNode; n; n = n->pNext) {
        CERR << "[dml-diag] breadcrumb queue="
             << (n->pCommandQueueDebugNameA ? n->pCommandQueueDebugNameA
                                            : "(unnamed)")
             << " list="
             << (n->pCommandListDebugNameA ? n->pCommandListDebugNameA
                                           : "(unnamed)")
             << " ops=" << n->BreadcrumbCount;
      }
    }
  }
}

void DmlDeviceContext::WaitForFence(ID3D12Fence* fence, uint64_t value) {
  WaitForFence(fence, value, fence_event_);
}

void DmlDeviceContext::WaitForFence(ID3D12Fence* fence, uint64_t value,
                                    HANDLE event_handle) {
  if (fence->GetCompletedValue() >= value) return;
  ReportD3DErrors(fence->SetEventOnCompletion(value, event_handle),
                  "SetEventOnCompletion");
  // #835 stage 8: with the debug layer/DRED armed (LC0_DML_DEBUGLAYER /
  // LC0_DML_DRED) a hang or silent device-removal is REPORTED (bounded
  // 30s wait, reason + snapshot, throw) instead of being waited away
  // forever. Release runs keep the original unbounded wait untouched.
  if (!diagnostics_enabled_) {
    WaitForSingleObject(event_handle, INFINITE);
    return;
  }
  const DWORD result = WaitForSingleObject(event_handle, fence_timeout_ms_);
  if (result == WAIT_TIMEOUT) {
    DumpDiagnostics(DXGI_ERROR_DEVICE_HUNG, "fence wait timeout");
    throw Exception("directml backend: fence wait exceeded " +
                    std::to_string(fence_timeout_ms_ / 1000) +
                    "s (hung device?; raise LC0_DML_FENCE_TIMEOUT_S if the "
                    "debug layer is just being slow)");
  }
  if (result != WAIT_OBJECT_0) {
    DumpDiagnostics(HRESULT_FROM_WIN32(result), "WaitForSingleObject failure");
    throw Exception("directml backend: fence wait failed (win32 error " +
                    std::to_string(result) + ")");
  }
  if (device_ && FAILED(device_->GetDeviceRemovedReason())) {
    DumpDiagnostics(device_->GetDeviceRemovedReason(),
                    "fence completed on a removed device");
    throw Exception("directml backend: device removed during eval (" +
                    std::to_string(static_cast<long>(
                        device_->GetDeviceRemovedReason())) +
                    "); see [dml-diag] lines above");
  }
}

// ===========================================================================
// KdaRecurrenceLayer -- unchanged from the original stub, except Record()
// now takes byte offsets (DmlPtr) so it can bind sub-allocations of the
// shared arenas.
// ===========================================================================

namespace {

// Layout must match kda_recurrence.hlsl's KdaRecurrenceConstants cbuffer
// field-for-field: same order, same types, no gaps. Root constants are
// copied as raw 32-bit words, so any mismatch here silently scrambles the
// shader's inputs rather than failing to compile.
struct KdaShaderConstants {
  uint32_t N;
  uint32_t heads;
  uint32_t key_dim;
  uint32_t value_dim;
  uint32_t direction_count;
  uint32_t use_fused_qkv;
  uint32_t qkv_stride;
  float log_decay_floor;
  int32_t directions[16];
};
static_assert(sizeof(KdaShaderConstants) == 96,
              "KdaShaderConstants must match the HLSL cbuffer's 96-byte "
              "layout (24 x 32-bit words) -- see kda_recurrence.hlsl");

constexpr UINT kKdaNum32BitConstants = sizeof(KdaShaderConstants) / 4;
constexpr UINT kKdaRootParamConstants = 0;
constexpr UINT kKdaRootParamSrvBase = 1;
constexpr UINT kKdaSrvCount = 9;  // 8 tensors + the direction-order table
constexpr UINT kKdaRootParamUav = kKdaRootParamSrvBase + kKdaSrvCount;

struct PreprocessConstants {
  uint32_t mode;
  uint32_t input_size;
  uint32_t encoding_size;
  uint32_t total_channels;
  uint32_t enc_batch_stride;
  uint32_t pad0;
  uint32_t pad1;
  uint32_t pad2;
};
static_assert(sizeof(PreprocessConstants) % 4 == 0);

struct PolicyFinalizeConstants {
  uint32_t key_width;
  uint32_t use_promo;
  uint32_t pad1;
  uint32_t pad2;
};

struct TransposeConstants {
  uint32_t batch_size;
  uint32_t heads;
  uint32_t head_dim;
  uint32_t elem_bytes;
};
static_assert(sizeof(TransposeConstants) % 4 == 0);

}  // namespace

KdaRecurrenceLayer::KdaRecurrenceLayer(ID3D12Device* device, bool fp16,
                                       uint32_t key_dim, uint32_t value_dim)
    : device_(device), fp16_(fp16), key_dim_(key_dim), value_dim_(value_dim) {
  if (key_dim_ == 0 || value_dim_ == 0) {
    throw Exception(
        "directml backend: KDA key_dim/value_dim must both be non-zero.");
  }
  // D3D12 caps a thread group at 1024 threads, and one lane per value
  // dimension is the shader's whole structure.
  if (value_dim_ > 1024) {
    throw Exception(
        "directml backend: KDA value_dim exceeds the 1024-thread group "
        "limit.");
  }
  D3D12_ROOT_PARAMETER params[kKdaRootParamUav + 1] = {};

  params[kKdaRootParamConstants].ParameterType =
      D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
  params[kKdaRootParamConstants].Constants.ShaderRegister = 0;
  params[kKdaRootParamConstants].Constants.RegisterSpace = 0;
  params[kKdaRootParamConstants].Constants.Num32BitValues =
      kKdaNum32BitConstants;
  params[kKdaRootParamConstants].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

  // agora thread 19 RR2/P2 step S2: these 9 are UAV parameters now, not SRV
  // (see shaders/kda_recurrence.hlsl's comment) -- root parameter indices
  // are unaffected (kKdaRootParamSrvBase + i, same as before), only the
  // TYPE changes, and mixed_out's ShaderRegister moves to kKdaSrvCount (9)
  // since these 9 now occupy registers 0-8.
  for (UINT i = 0; i < kKdaSrvCount; ++i) {
    auto& p = params[kKdaRootParamSrvBase + i];
    p.ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
    p.Descriptor.ShaderRegister = i;
    p.Descriptor.RegisterSpace = 0;
    p.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  }

  params[kKdaRootParamUav].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
  params[kKdaRootParamUav].Descriptor.ShaderRegister = kKdaSrvCount;
  params[kKdaRootParamUav].Descriptor.RegisterSpace = 0;
  params[kKdaRootParamUav].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

  D3D12_ROOT_SIGNATURE_DESC root_desc = {};
  root_desc.NumParameters = kKdaRootParamUav + 1;
  root_desc.pParameters = params;

  ComPtr<ID3DBlob> signature_blob;
  ComPtr<ID3DBlob> error_blob;
  HRESULT hr = D3D12SerializeRootSignature(&root_desc, D3D_ROOT_SIGNATURE_VERSION_1,
                                           &signature_blob, &error_blob);
  if (FAILED(hr)) {
    std::string message = "Failed to serialize KdaRecurrence root signature: ";
    if (error_blob) {
      message.append(static_cast<const char*>(error_blob->GetBufferPointer()),
                     error_blob->GetBufferSize());
    }
    throw Exception(message);
  }
  ReportD3DErrors(device_->CreateRootSignature(0, signature_blob->GetBufferPointer(),
                                               signature_blob->GetBufferSize(),
                                               IID_PPV_ARGS(&root_signature_)),
                  "CreateRootSignature (kda)");

  // Specialised, not parameterised: with key_dim only known at runtime the
  // scan's four inner loops cannot be unrolled and `state` spills to scratch
  // memory. See the header comment in shaders/kda_recurrence.hlsl.
  ComPtr<ID3DBlob> shader_blob = CompileHlsl(
      kKdaRecurrenceShaderSource, sizeof(kKdaRecurrenceShaderSource) - 1,
      "kda_recurrence.hlsl", "KdaRecurrence", fp16_,
      {{"KDA_KEY_DIM", std::to_string(key_dim_)},
       {"KDA_VALUE_DIM", std::to_string(value_dim_)}});
  pso_ = CreateComputePso(device_.Get(), root_signature_.Get(),
                         shader_blob.Get());
}

void KdaRecurrenceLayer::Record(ID3D12GraphicsCommandList* command_list,
                                const Params& params, DmlPtr qkv, DmlPtr q,
                                DmlPtr k, DmlPtr v, DmlPtr raw_decay,
                                DmlPtr dt_bias, DmlPtr a_log, DmlPtr beta,
                                DmlPtr direction_order, DmlPtr mixed_out) {
  const bool fused = params.use_fused_qkv;
  assert(fused ? !!qkv : (!!q && !!k && !!v));
  if (params.key_dim != key_dim_ || params.value_dim != value_dim_) {
    // The PSO bakes the geometry in, so a mismatch would silently read and
    // write the wrong slices rather than fail.
    throw Exception(
        "directml backend: KDA recurrence dispatched with a geometry other "
        "than the one its shader was compiled for.");
  }

  KdaShaderConstants constants{};
  constants.N = params.batch_size;
  constants.heads = params.heads;
  constants.key_dim = params.key_dim;
  constants.value_dim = params.value_dim;
  constants.direction_count = params.direction_count;
  constants.use_fused_qkv = fused ? 1u : 0u;
  constants.qkv_stride = params.qkv_stride;
  constants.log_decay_floor = params.log_decay_floor;
  std::memcpy(constants.directions, params.directions.data(),
              sizeof(constants.directions));

  // Root SRV/UAV bind by GPU virtual address; arena sub-allocations add
  // their byte offset to the resource base.
  const DmlPtr q_slot = fused ? qkv : q;
  const DmlPtr k_slot = fused ? qkv : k;
  const DmlPtr v_slot = fused ? qkv : v;
  DmlPtr slots[kKdaSrvCount] = {q_slot,    q_slot,  k_slot, v_slot,
                                raw_decay, dt_bias, a_log,  beta,
                                direction_order};

  command_list->SetComputeRootSignature(root_signature_.Get());
  command_list->SetPipelineState(pso_.Get());
  command_list->SetComputeRoot32BitConstants(kKdaRootParamConstants,
                                             kKdaNum32BitConstants, &constants,
                                             0);
  // agora thread 19 RR2/P2 step S2: UAV binds at the same root indices,
  // matching the root signature change above.
  for (UINT i = 0; i < kKdaSrvCount; ++i) {
    command_list->SetComputeRootUnorderedAccessView(
        kKdaRootParamSrvBase + i, slots[i].GpuVA());
  }
  command_list->SetComputeRootUnorderedAccessView(kKdaRootParamUav,
                                                  mixed_out.GpuVA());

  const UINT group_count = params.batch_size * params.heads;
  command_list->Dispatch(group_count, 1, 1);

  D3D12_RESOURCE_BARRIER barrier = {};
  barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
  command_list->ResourceBarrier(1, &barrier);
}

MhaTransposeLayer::MhaTransposeLayer(ID3D12Device* device, bool fp16)
    : device_(device), fp16_(fp16) {
  ComPtr<ID3DBlob> split_shader =
      CompileHlsl(kMhaTransposeShaderSource,
                  sizeof(kMhaTransposeShaderSource) - 1,
                  "mha_transpose.hlsl", "MhaTransposeSplit", fp16_);
  split_root_signature_ = CreateShaderRootSignature(
      device_.Get(), sizeof(TransposeConstants) / 4, 0, 4);
  split_pso_ = CreateComputePso(device_.Get(), split_root_signature_.Get(),
                                split_shader.Get());

  ComPtr<ID3DBlob> split_vec4_shader = CompileHlsl(
      kMhaTransposeShaderSource, sizeof(kMhaTransposeShaderSource) - 1,
      "mha_transpose.hlsl", "MhaTransposeSplit", fp16_, {{"VEC4_PATH", "1"}});
  split_vec4_pso_ = CreateComputePso(device_.Get(), split_root_signature_.Get(),
                                     split_vec4_shader.Get());

  ComPtr<ID3DBlob> merge_shader =
      CompileHlsl(kMhaTransposeShaderSource,
                  sizeof(kMhaTransposeShaderSource) - 1,
                  "mha_transpose.hlsl", "MhaTransposeMerge", fp16_);
  merge_root_signature_ = CreateShaderRootSignature(
      device_.Get(), sizeof(TransposeConstants) / 4, 0, 2);
  merge_pso_ = CreateComputePso(device_.Get(), merge_root_signature_.Get(),
                                merge_shader.Get());

  ComPtr<ID3DBlob> merge_vec4_shader = CompileHlsl(
      kMhaTransposeShaderSource, sizeof(kMhaTransposeShaderSource) - 1,
      "mha_transpose.hlsl", "MhaTransposeMerge", fp16_, {{"VEC4_PATH", "1"}});
  merge_vec4_pso_ = CreateComputePso(device_.Get(), merge_root_signature_.Get(),
                                     merge_vec4_shader.Get());
}

void MhaTransposeLayer::RecordSplit(ID3D12GraphicsCommandList* command_list,
                                    const Params& params, DmlPtr in_qkv,
                                    DmlPtr out_q, DmlPtr out_k, DmlPtr out_v) {
  const uint32_t elem_bytes = fp16_ ? 2u : 4u;
  const uint32_t head_bytes = params.head_dim * elem_bytes;
  const bool use_vec4 = (head_bytes != 0u) && ((head_bytes & 15u) == 0u);

  TransposeConstants constants{};
  constants.batch_size = params.batch_size;
  constants.heads = params.heads;
  constants.head_dim = params.head_dim;
  constants.elem_bytes = elem_bytes;

  command_list->SetComputeRootSignature(split_root_signature_.Get());
  command_list->SetPipelineState(
      use_vec4 ? split_vec4_pso_.Get() : split_pso_.Get());
  command_list->SetComputeRoot32BitConstants(0, sizeof(TransposeConstants) / 4,
                                             &constants, 0);
  command_list->SetComputeRootUnorderedAccessView(1, in_qkv.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(2, out_q.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(3, out_k.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(4, out_v.GpuVA());
  if (use_vec4) {
    const uint32_t head_chunks = head_bytes >> 4;
    // head_total = 64 * head_chunks -> ceil(head_total / 64) == head_chunks.
    command_list->Dispatch(head_chunks, params.heads, params.batch_size);
  } else {
    const uint64_t total =
        (uint64_t)params.batch_size * params.heads * 64 * params.head_dim;
    command_list->Dispatch(static_cast<UINT>((total + 63) / 64), 1, 1);
  }

  D3D12_RESOURCE_BARRIER barrier = {};
  barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
  command_list->ResourceBarrier(1, &barrier);
}

void MhaTransposeLayer::RecordMerge(ID3D12GraphicsCommandList* command_list,
                                    const Params& params, DmlPtr in_ctx,
                                    DmlPtr out_merged) {
  const uint32_t elem_bytes = fp16_ ? 2u : 4u;
  const uint32_t head_bytes = params.head_dim * elem_bytes;
  const bool use_vec4 = (head_bytes != 0u) && ((head_bytes & 15u) == 0u);

  TransposeConstants constants{};
  constants.batch_size = params.batch_size;
  constants.heads = params.heads;
  constants.head_dim = params.head_dim;
  constants.elem_bytes = elem_bytes;

  command_list->SetComputeRootSignature(merge_root_signature_.Get());
  command_list->SetPipelineState(
      use_vec4 ? merge_vec4_pso_.Get() : merge_pso_.Get());
  command_list->SetComputeRoot32BitConstants(0, sizeof(TransposeConstants) / 4,
                                             &constants, 0);
  command_list->SetComputeRootUnorderedAccessView(1, in_ctx.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(2, out_merged.GpuVA());
  if (use_vec4) {
    const uint32_t hd_chunks = params.heads * (head_bytes >> 4);
    command_list->Dispatch((hd_chunks + 63u) / 64u, 64u, params.batch_size);
  } else {
    const uint64_t total =
        (uint64_t)params.batch_size * params.heads * 64 * params.head_dim;
    command_list->Dispatch(static_cast<UINT>((total + 63) / 64), 1, 1);
  }

  D3D12_RESOURCE_BARRIER barrier = {};
  barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
  command_list->ResourceBarrier(1, &barrier);
}

struct FlashAttnConstants {
  uint32_t batch;
  uint32_t heads;
  uint32_t has_bias;
  float scale;
  uint32_t pad0;
  uint32_t pad1;
  uint32_t pad2;
  uint32_t pad3;
};

FlashAttnLayer::FlashAttnLayer(ID3D12Device* device, bool fp16,
                               uint32_t head_dim)
    : device_(device), fp16_(fp16) {
  if (head_dim < 1u || head_dim > 64u) {
    throw Exception(
        "directml FlashAttnLayer requires head_dim in [1, 64], got " +
        std::to_string(head_dim));
  }
  ComPtr<ID3DBlob> shader = CompileHlsl(
      kFlashAttnShaderSource, sizeof(kFlashAttnShaderSource) - 1,
      "flash_attn.hlsl", "FlashAttn", fp16_,
      {{"FA_D", std::to_string(head_dim)}});
  root_signature_ = CreateShaderRootSignature(
      device_.Get(), sizeof(FlashAttnConstants) / 4, 0, 3);
  pso_ = CreateComputePso(device_.Get(), root_signature_.Get(), shader.Get());
}

void FlashAttnLayer::Record(ID3D12GraphicsCommandList* command_list,
                            const Params& params, DmlPtr qkv, DmlPtr bias,
                            DmlPtr merged) {
  FlashAttnConstants constants{};
  constants.batch = params.batch_size;
  constants.heads = params.heads;
  constants.has_bias = params.has_bias ? 1u : 0u;
  constants.scale = params.scale;

  command_list->SetComputeRootSignature(root_signature_.Get());
  command_list->SetPipelineState(pso_.Get());
  command_list->SetComputeRoot32BitConstants(0, sizeof(FlashAttnConstants) / 4,
                                             &constants, 0);
  command_list->SetComputeRootUnorderedAccessView(1, qkv.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(2, bias.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(3, merged.GpuVA());
  // One thread group per (head, batch) pair; 64 threads cover the 64 rows.
  command_list->Dispatch(params.heads, params.batch_size, 1);

  D3D12_RESOURCE_BARRIER barrier = {};
  barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
  command_list->ResourceBarrier(1, &barrier);
}

struct Int8FlashAttnConstants {
  uint32_t batch;
  uint32_t heads;
  uint32_t has_bias;
  float scale;
};

Int8FlashAttnLayer::Int8FlashAttnLayer(ID3D12Device* device)
    : device_(device) {
  ComPtr<ID3DBlob> shader = CompileHlslSm64(
      kInt8FlashAttnShaderSource, sizeof(kInt8FlashAttnShaderSource) - 1,
      "int8_flash_attn.hlsl", "Int8FlashAttnD32", {});
  root_signature_ = CreateShaderRootSignature(
      device_.Get(), sizeof(Int8FlashAttnConstants) / 4, 0, 3);
  pso_ = CreateComputePso(device_.Get(), root_signature_.Get(), shader.Get());
}

void Int8FlashAttnLayer::Record(ID3D12GraphicsCommandList* command_list,
                                const Params& params, DmlPtr qkv, DmlPtr bias,
                                DmlPtr merged) {
  Int8FlashAttnConstants constants{};
  constants.batch = params.batch_size;
  constants.heads = params.heads;
  constants.has_bias = params.has_bias ? 1u : 0u;
  constants.scale = params.scale;

  command_list->SetComputeRootSignature(root_signature_.Get());
  command_list->SetPipelineState(pso_.Get());
  command_list->SetComputeRoot32BitConstants(
      0, sizeof(Int8FlashAttnConstants) / 4, &constants, 0);
  command_list->SetComputeRootUnorderedAccessView(1, qkv.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(2, bias.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(3, merged.GpuVA());
  command_list->Dispatch(params.heads, params.batch_size, 1);

  D3D12_RESOURCE_BARRIER barrier = {};
  barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
  command_list->ResourceBarrier(1, &barrier);
}

struct SmolgenBiasConstants {
  uint32_t batch;
  uint32_t heads;
  uint32_t gen;
  uint32_t pad0;
};

SmolgenBiasLayer::SmolgenBiasLayer(ID3D12Device* device, bool fp16)
    : device_(device), fp16_(fp16) {
  ComPtr<ID3DBlob> shader =
      CompileHlsl(kSmolgenBiasShaderSource, sizeof(kSmolgenBiasShaderSource) - 1,
                  "smolgen_bias.hlsl", "SmolgenBias", fp16_);
  // agora thread 19 RR2/P2 (smolgen extension): 0 SRVs, 3 UAVs (was 2/1).
  root_signature_ = CreateShaderRootSignature(
      device_.Get(), sizeof(SmolgenBiasConstants) / 4, 0, 3);
  pso_ = CreateComputePso(device_.Get(), root_signature_.Get(), shader.Get());
}

void SmolgenBiasLayer::Record(ID3D12GraphicsCommandList* command_list,
                              const Params& params, DmlPtr table, DmlPtr d2,
                              DmlPtr bias_out) {
  SmolgenBiasConstants constants{};
  constants.batch = params.batch;
  constants.heads = params.heads;
  constants.gen = params.gen;

  command_list->SetComputeRootSignature(root_signature_.Get());
  command_list->SetPipelineState(pso_.Get());
  command_list->SetComputeRoot32BitConstants(0,
                                             sizeof(SmolgenBiasConstants) / 4,
                                             &constants, 0);
  command_list->SetComputeRootUnorderedAccessView(1, table.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(2, d2.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(3, bias_out.GpuVA());
  const uint64_t total =
      (uint64_t)params.batch * params.heads * 4096u;
  command_list->Dispatch(static_cast<UINT>((total + 63) / 64), 1, 1);

  D3D12_RESOURCE_BARRIER barrier = {};
  barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
  command_list->ResourceBarrier(1, &barrier);
}

SeTailLayer::SeTailLayer(ID3D12Device* device, uint32_t channels,
                         uint32_t se_filters, ActivationFunction activation,
                         bool fp16)
    : device_(device) {
  std::vector<std::pair<std::string, std::string>> defines = {
      {"CHANNELS_", std::to_string(channels)},
      {"SE_FILTERS_", std::to_string(se_filters)}};
  if (activation == ACTIVATION_MISH) {
    defines.emplace_back("MISH_ACTIVATION", "1");
  }
  ComPtr<ID3DBlob> shader = CompileHlsl(
      kSeTailShaderSource, sizeof(kSeTailShaderSource) - 1, "se_tail.hlsl",
      "SeTail", fp16, defines);
  root_signature_ = CreateShaderRootSignature(device_.Get(), 0, 0, 7);
  pso_ = CreateComputePso(device_.Get(), root_signature_.Get(), shader.Get());
}

void SeTailLayer::Record(ID3D12GraphicsCommandList* command_list,
                         uint32_t batch, DmlPtr se_input, DmlPtr skip,
                         DmlPtr w1, DmlPtr b1, DmlPtr w2, DmlPtr b2,
                         DmlPtr output) {
  command_list->SetComputeRootSignature(root_signature_.Get());
  command_list->SetPipelineState(pso_.Get());
  command_list->SetComputeRootUnorderedAccessView(0, se_input.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(1, skip.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(2, w1.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(3, b1.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(4, w2.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(5, b2.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(6, output.GpuVA());
  command_list->Dispatch(batch, 1, 1);

  D3D12_RESOURCE_BARRIER barrier = {};
  barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
  command_list->ResourceBarrier(1, &barrier);
}

struct Dp4aParamsConstants {
  uint32_t batch;
  float inv_scale;
  uint32_t zp;
  uint32_t s_pad_u32;
};

struct Dp4aDynPosQuantConstants {
  uint32_t batch;
  uint32_t cin;
};
static_assert(sizeof(Dp4aDynPosQuantConstants) == 8);

Dp4aConv3x3Layer::Dp4aConv3x3Layer(ID3D12Device* device, uint32_t channels,
                                   ActivationFunction activation)
    : Dp4aConv3x3Layer(device, channels, channels, activation) {}

Dp4aConv3x3Layer::Dp4aConv3x3Layer(ID3D12Device* device, uint32_t cin,
                                   uint32_t cout, ActivationFunction activation)
    : channels_(cout), cin_(cin), device_(device) {
  std::vector<std::pair<std::string, std::string>> defines = {
      {"CIN_", std::to_string(cin)}, {"COUT_", std::to_string(cout)}};
  if (activation == ACTIVATION_MISH) {
    defines.emplace_back("MISH_ACTIVATION", "1");
  }
  ComPtr<ID3DBlob> q_shader = CompileHlslSm64(
      kDp4aConv3x3ShaderSource, sizeof(kDp4aConv3x3ShaderSource) - 1,
      "dp4a_conv3x3.hlsl", "QuantizeNchwToPaddedNhwcI8", defines);
  ComPtr<ID3DBlob> c1_shader = CompileHlslSm64(
      kDp4aConv3x3ShaderSource, sizeof(kDp4aConv3x3ShaderSource) - 1,
      "dp4a_conv3x3.hlsl", "Dp4aConv3x3Requant", defines);
  ComPtr<ID3DBlob> c2_shader = CompileHlslSm64(
      kDp4aConv3x3ShaderSource, sizeof(kDp4aConv3x3ShaderSource) - 1,
      "dp4a_conv3x3.hlsl", "Dp4aConv3x3FloatNchw", defines);
  ComPtr<ID3DBlob> dq_shader = CompileHlslSm64(
      kDp4aConv3x3ShaderSource, sizeof(kDp4aConv3x3ShaderSource) - 1,
      "dp4a_conv3x3.hlsl", "QuantizeDynPosNchwToPaddedNhwcI8", defines);
  ComPtr<ID3DBlob> dact_shader = CompileHlslSm64(
      kDp4aConv3x3ShaderSource, sizeof(kDp4aConv3x3ShaderSource) - 1,
      "dp4a_conv3x3.hlsl", "Dp4aConvDynPosActFloatNchw", defines);
  ComPtr<ID3DBlob> dfloat_shader = CompileHlslSm64(
      kDp4aConv3x3ShaderSource, sizeof(kDp4aConv3x3ShaderSource) - 1,
      "dp4a_conv3x3.hlsl", "Dp4aConvDynPosFloatNchw", defines);

  quant_root_signature_ = CreateShaderRootSignature(
      device_.Get(), sizeof(Dp4aParamsConstants) / 4, 0, 2);
  quant_pso_ = CreateComputePso(device_.Get(), quant_root_signature_.Get(),
                                q_shader.Get());

  conv_root_signature_ = CreateShaderRootSignature(
      device_.Get(), sizeof(Dp4aParamsConstants) / 4, 0, 4);
  conv1_pso_ = CreateComputePso(device_.Get(), conv_root_signature_.Get(),
                                c1_shader.Get());
  conv2_pso_ = CreateComputePso(device_.Get(), conv_root_signature_.Get(),
                                c2_shader.Get());

  dyn_quant_root_signature_ = CreateShaderRootSignature(
      device_.Get(), sizeof(Dp4aDynPosQuantConstants) / 4, 0, 3);
  dyn_quant_pso_ = CreateComputePso(device_.Get(),
                                    dyn_quant_root_signature_.Get(),
                                    dq_shader.Get());

  dyn_conv_root_signature_ = CreateShaderRootSignature(
      device_.Get(), sizeof(Dp4aParamsConstants) / 4, 0, 5);
  dyn_conv_act_pso_ = CreateComputePso(device_.Get(),
                                      dyn_conv_root_signature_.Get(),
                                      dact_shader.Get());
  dyn_conv_pso_ = CreateComputePso(device_.Get(), dyn_conv_root_signature_.Get(),
                                   dfloat_shader.Get());
}

void Dp4aConv3x3Layer::RecordQuantize(ID3D12GraphicsCommandList* command_list,
                                      uint32_t batch, DmlPtr src_nchw,
                                      DmlPtr dst_nhwc_i8, float inv_scale,
                                      uint32_t zp, uint32_t s_pad_u32) {
  Dp4aParamsConstants constants{batch, inv_scale, zp, s_pad_u32};
  command_list->SetComputeRootSignature(quant_root_signature_.Get());
  command_list->SetPipelineState(quant_pso_.Get());
  command_list->SetComputeRoot32BitConstants(
      0, sizeof(Dp4aParamsConstants) / 4, &constants, 0);
  command_list->SetComputeRootUnorderedAccessView(1, src_nchw.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(2, dst_nhwc_i8.GpuVA());
  command_list->Dispatch(cin_ / 64u, batch, 1);

  D3D12_RESOURCE_BARRIER barrier = {};
  barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
  command_list->ResourceBarrier(1, &barrier);
}

void Dp4aConv3x3Layer::RecordConv1Requant(
    ID3D12GraphicsCommandList* command_list, uint32_t batch, DmlPtr src_nhwc_i8,
    DmlPtr weights_i8, DmlPtr scale_bias, DmlPtr dst_nhwc_i8,
    float out_inv_scale, uint32_t out_zp, uint32_t out_s_pad_u32) {
  Dp4aParamsConstants constants{batch, out_inv_scale, out_zp, out_s_pad_u32};
  command_list->SetComputeRootSignature(conv_root_signature_.Get());
  command_list->SetPipelineState(conv1_pso_.Get());
  command_list->SetComputeRoot32BitConstants(
      0, sizeof(Dp4aParamsConstants) / 4, &constants, 0);
  command_list->SetComputeRootUnorderedAccessView(1, src_nhwc_i8.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(2, weights_i8.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(3, scale_bias.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(4, dst_nhwc_i8.GpuVA());
  command_list->Dispatch((channels_ + 63u) / 64u, batch, 1);

  D3D12_RESOURCE_BARRIER barrier = {};
  barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
  command_list->ResourceBarrier(1, &barrier);
}

void Dp4aConv3x3Layer::RecordConv2Float(ID3D12GraphicsCommandList* command_list,
                                        uint32_t batch, DmlPtr src_nhwc_i8,
                                        DmlPtr weights_i8, DmlPtr scale_bias,
                                        DmlPtr dst_nchw) {
  Dp4aParamsConstants constants{batch, 0.0f, 0u, 0u};
  command_list->SetComputeRootSignature(conv_root_signature_.Get());
  command_list->SetPipelineState(conv2_pso_.Get());
  command_list->SetComputeRoot32BitConstants(
      0, sizeof(Dp4aParamsConstants) / 4, &constants, 0);
  command_list->SetComputeRootUnorderedAccessView(1, src_nhwc_i8.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(2, weights_i8.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(3, scale_bias.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(4, dst_nchw.GpuVA());
  command_list->Dispatch((channels_ + 63u) / 64u, batch, 1);

  D3D12_RESOURCE_BARRIER barrier = {};
  barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
  command_list->ResourceBarrier(1, &barrier);
}

void Dp4aConv3x3Layer::RecordQuantizeDynPos(
    ID3D12GraphicsCommandList* command_list, uint32_t batch, DmlPtr src_nchw,
    DmlPtr dst_nhwc_i8, DmlPtr pos_scales, uint32_t cin) {
  Dp4aDynPosQuantConstants constants{batch, cin};
  command_list->SetComputeRootSignature(dyn_quant_root_signature_.Get());
  command_list->SetPipelineState(dyn_quant_pso_.Get());
  command_list->SetComputeRoot32BitConstants(
      0, sizeof(Dp4aDynPosQuantConstants) / 4, &constants, 0);
  command_list->SetComputeRootUnorderedAccessView(1, src_nchw.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(2, dst_nhwc_i8.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(3, pos_scales.GpuVA());
  command_list->Dispatch(1, batch, 1);

  D3D12_RESOURCE_BARRIER barrier = {};
  barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
  command_list->ResourceBarrier(1, &barrier);
}

void Dp4aConv3x3Layer::RecordConvDynPosActFloat(
    ID3D12GraphicsCommandList* command_list, uint32_t batch, DmlPtr src_nhwc_i8,
    DmlPtr weights_i8, DmlPtr scale_bias, DmlPtr pos_scales, DmlPtr dst_nchw) {
  Dp4aParamsConstants constants{batch, 0.0f, 0u, 0u};
  command_list->SetComputeRootSignature(dyn_conv_root_signature_.Get());
  command_list->SetPipelineState(dyn_conv_act_pso_.Get());
  command_list->SetComputeRoot32BitConstants(
      0, sizeof(Dp4aParamsConstants) / 4, &constants, 0);
  command_list->SetComputeRootUnorderedAccessView(1, src_nhwc_i8.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(2, weights_i8.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(3, scale_bias.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(4, dst_nchw.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(5, pos_scales.GpuVA());
  command_list->Dispatch((channels_ + 63u) / 64u, batch, 1);

  D3D12_RESOURCE_BARRIER barrier = {};
  barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
  command_list->ResourceBarrier(1, &barrier);
}

void Dp4aConv3x3Layer::RecordConvDynPosFloat(
    ID3D12GraphicsCommandList* command_list, uint32_t batch, DmlPtr src_nhwc_i8,
    DmlPtr weights_i8, DmlPtr scale_bias, DmlPtr pos_scales, DmlPtr dst_nchw) {
  Dp4aParamsConstants constants{batch, 0.0f, 0u, 0u};
  command_list->SetComputeRootSignature(dyn_conv_root_signature_.Get());
  command_list->SetPipelineState(dyn_conv_pso_.Get());
  command_list->SetComputeRoot32BitConstants(
      0, sizeof(Dp4aParamsConstants) / 4, &constants, 0);
  command_list->SetComputeRootUnorderedAccessView(1, src_nhwc_i8.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(2, weights_i8.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(3, scale_bias.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(4, dst_nchw.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(5, pos_scales.GpuVA());
  command_list->Dispatch((channels_ + 63u) / 64u, batch, 1);

  D3D12_RESOURCE_BARRIER barrier = {};
  barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
  command_list->ResourceBarrier(1, &barrier);
}

// ===========================================================================
// SM 6.4 DP4A INT8 Winograd F(2x2,3x3) dynamic trunk conv dispatcher.
// ===========================================================================

struct WinoF2TqConstants {
  uint32_t batch;
};
static_assert(sizeof(WinoF2TqConstants) == 4);

struct WinoF2GemmConstants {
  uint32_t batch;
  uint32_t cout;
};
static_assert(sizeof(WinoF2GemmConstants) == 8);

struct WinoF2InvConstants {
  uint32_t batch;
  uint32_t cout;
};
static_assert(sizeof(WinoF2InvConstants) == 8);

Dp4aWinogradF2Layer::Dp4aWinogradF2Layer(ID3D12Device* device,
                                         uint32_t channels,
                                         ActivationFunction activation)
    : channels_(channels), device_(device) {
  std::vector<std::pair<std::string, std::string>> defines = {
      {"CIN_", std::to_string(channels)},
      {"COUT_", std::to_string(channels)}};
  if (activation == ACTIVATION_MISH) {
    defines.emplace_back("MISH_ACTIVATION", "1");
  }
  ComPtr<ID3DBlob> tq_shader = CompileHlslSm64(
      kDp4aWinogradF2ShaderSource, sizeof(kDp4aWinogradF2ShaderSource) - 1,
      "dp4a_winograd_f2.hlsl", "WinoF2TransformQuantize", defines);
  ComPtr<ID3DBlob> gemm_shader = CompileHlslSm64(
      kDp4aWinogradF2ShaderSource, sizeof(kDp4aWinogradF2ShaderSource) - 1,
      "dp4a_winograd_f2.hlsl", "WinoF2GemmInt32", defines);
  ComPtr<ID3DBlob> inva_shader = CompileHlslSm64(
      kDp4aWinogradF2ShaderSource, sizeof(kDp4aWinogradF2ShaderSource) - 1,
      "dp4a_winograd_f2.hlsl", "WinoF2InverseActNchw", defines);
  ComPtr<ID3DBlob> invb_shader = CompileHlslSm64(
      kDp4aWinogradF2ShaderSource, sizeof(kDp4aWinogradF2ShaderSource) - 1,
      "dp4a_winograd_f2.hlsl", "WinoF2InverseBiasNchw", defines);

  tq_root_signature_ = CreateShaderRootSignature(
      device_.Get(), sizeof(WinoF2TqConstants) / 4, 0, 3);
  tq_pso_ = CreateComputePso(device_.Get(), tq_root_signature_.Get(),
                              tq_shader.Get());

  gemm_root_signature_ = CreateShaderRootSignature(
      device_.Get(), sizeof(WinoF2GemmConstants) / 4, 0, 3);
  gemm_pso_ = CreateComputePso(device_.Get(), gemm_root_signature_.Get(),
                               gemm_shader.Get());

  inv_root_signature_ = CreateShaderRootSignature(
      device_.Get(), sizeof(WinoF2InvConstants) / 4, 0, 4);
  inv_act_pso_ = CreateComputePso(device_.Get(), inv_root_signature_.Get(),
                                  inva_shader.Get());
  inv_bias_pso_ = CreateComputePso(device_.Get(), inv_root_signature_.Get(),
                                   invb_shader.Get());
}

void Dp4aWinogradF2Layer::RecordTransformQuantize(
    ID3D12GraphicsCommandList* command_list, uint32_t batch, DmlPtr src_nchw,
    DmlPtr dst_vq, DmlPtr dst_row_scales) {
  WinoF2TqConstants constants{batch};
  command_list->SetComputeRootSignature(tq_root_signature_.Get());
  command_list->SetPipelineState(tq_pso_.Get());
  command_list->SetComputeRoot32BitConstants(
      0, sizeof(WinoF2TqConstants) / 4, &constants, 0);
  command_list->SetComputeRootUnorderedAccessView(1, src_nchw.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(2, dst_vq.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(3, dst_row_scales.GpuVA());
  // One group per board tile: 256 threads cover all 16 points x 16
  // channel-groups of the tile's transform+quantize.
  command_list->Dispatch(batch * 16u, 1, 1);

  D3D12_RESOURCE_BARRIER barrier = {};
  barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
  command_list->ResourceBarrier(1, &barrier);
}

void Dp4aWinogradF2Layer::RecordGemm(ID3D12GraphicsCommandList* command_list,
                                     uint32_t batch, DmlPtr vq, DmlPtr uq,
                                     DmlPtr dst_m) {
  WinoF2GemmConstants constants{batch, channels_};
  command_list->SetComputeRootSignature(gemm_root_signature_.Get());
  command_list->SetPipelineState(gemm_pso_.Get());
  command_list->SetComputeRoot32BitConstants(
      0, sizeof(WinoF2GemmConstants) / 4, &constants, 0);
  command_list->SetComputeRootUnorderedAccessView(1, vq.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(2, uq.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(3, dst_m.GpuVA());
  // SLM/register-tiled GEMM (dp4a_gemm.hlsl 64x64 pattern, [16,8,1] threads):
  // x tiles Cout, y tiles rows = batch*16, z selects the Winograd point.
  const uint32_t rows = batch * 16u;
  command_list->Dispatch((channels_ + 63u) / 64u, (rows + 63u) / 64u, 16);

  D3D12_RESOURCE_BARRIER barrier = {};
  barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
  command_list->ResourceBarrier(1, &barrier);
}

void Dp4aWinogradF2Layer::RecordInverseAct(
    ID3D12GraphicsCommandList* command_list, uint32_t batch, DmlPtr m,
    DmlPtr row_scales, DmlPtr scale_bias, DmlPtr dst_nchw) {
  WinoF2InvConstants constants{batch, channels_};
  command_list->SetComputeRootSignature(inv_root_signature_.Get());
  command_list->SetPipelineState(inv_act_pso_.Get());
  command_list->SetComputeRoot32BitConstants(
      0, sizeof(WinoF2InvConstants) / 4, &constants, 0);
  command_list->SetComputeRootUnorderedAccessView(1, m.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(2, row_scales.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(3, scale_bias.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(4, dst_nchw.GpuVA());
  const uint32_t outs = batch * 16u * channels_;
  command_list->Dispatch((outs + 63u) / 64u, 1, 1);

  D3D12_RESOURCE_BARRIER barrier = {};
  barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
  command_list->ResourceBarrier(1, &barrier);
}

void Dp4aWinogradF2Layer::RecordInverseBias(
    ID3D12GraphicsCommandList* command_list, uint32_t batch, DmlPtr m,
    DmlPtr row_scales, DmlPtr scale_bias, DmlPtr dst_nchw) {
  WinoF2InvConstants constants{batch, channels_};
  command_list->SetComputeRootSignature(inv_root_signature_.Get());
  command_list->SetPipelineState(inv_bias_pso_.Get());
  command_list->SetComputeRoot32BitConstants(
      0, sizeof(WinoF2InvConstants) / 4, &constants, 0);
  command_list->SetComputeRootUnorderedAccessView(1, m.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(2, row_scales.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(3, scale_bias.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(4, dst_nchw.GpuVA());
  const uint32_t outs = batch * 16u * channels_;
  command_list->Dispatch((outs + 63u) / 64u, 1, 1);

  D3D12_RESOURCE_BARRIER barrier = {};
  barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
  command_list->ResourceBarrier(1, &barrier);
}

struct Dp4aQuantGemmConstants {
  uint32_t M;
  uint32_t K4;
  float inv_scale;
  uint32_t zp;
};
static_assert(sizeof(Dp4aQuantGemmConstants) == 16);

struct Dp4aGemmConstants {
  uint32_t M;
  uint32_t N;
  uint32_t K4;
  float out_inv_scale;
  uint32_t out_zp;
  uint32_t N_out;
  uint32_t pad1;
  uint32_t pad2;
};
static_assert(sizeof(Dp4aGemmConstants) == 32);

struct Dp4aDynRowQuantConstants {
  uint32_t M;
  uint32_t K;
};
static_assert(sizeof(Dp4aDynRowQuantConstants) == 8);

Dp4aGemmLayer::Dp4aGemmLayer(ID3D12Device* device,
                             ActivationFunction ffn_activation)
    : device_(device) {
  std::vector<std::pair<std::string, std::string>> act_defines;
  switch (ffn_activation) {
    case ACTIVATION_RELU_2:
      act_defines.emplace_back("ACT_RELU_2", "1");
      break;
    case ACTIVATION_MISH:
      act_defines.emplace_back("ACT_MISH", "1");
      break;
    case ACTIVATION_SWISH:
      act_defines.emplace_back("ACT_SWISH", "1");
      break;
    case ACTIVATION_SELU:
      act_defines.emplace_back("ACT_SELU", "1");
      break;
    case ACTIVATION_RELU:
      act_defines.emplace_back("ACT_RELU", "1");
      break;
    default:
      break;
  }

  ComPtr<ID3DBlob> q_shader = CompileHlslSm64(
      kDp4aGemmShaderSource, sizeof(kDp4aGemmShaderSource) - 1,
      "dp4a_gemm.hlsl", "QuantizeFp32ToI8", {});
  ComPtr<ID3DBlob> fp32_shader = CompileHlslSm64(
      kDp4aGemmShaderSource, sizeof(kDp4aGemmShaderSource) - 1,
      "dp4a_gemm.hlsl", "Dp4aGemmFp32", {});
  ComPtr<ID3DBlob> req_shader = CompileHlslSm64(
      kDp4aGemmShaderSource, sizeof(kDp4aGemmShaderSource) - 1,
      "dp4a_gemm.hlsl", "Dp4aGemmActRequantI8", act_defines);
  ComPtr<ID3DBlob> dyn_quant_shader = CompileHlslSm64(
      kDp4aGemmShaderSource, sizeof(kDp4aGemmShaderSource) - 1,
      "dp4a_gemm.hlsl", "QuantizeDynRowFp32ToI8", {});
  ComPtr<ID3DBlob> dyn_shader = CompileHlslSm64(
      kDp4aGemmShaderSource, sizeof(kDp4aGemmShaderSource) - 1,
      "dp4a_gemm.hlsl", "Dp4aGemmDynRowFp32", act_defines);
  ComPtr<ID3DBlob> dyn_pure_shader = CompileHlslSm64(
      kDp4aGemmShaderSource, sizeof(kDp4aGemmShaderSource) - 1,
      "dp4a_gemm.hlsl", "Dp4aGemmDynRowFp32", {});
  ComPtr<ID3DBlob> static_act_shader = CompileHlslSm64(
      kDp4aGemmShaderSource, sizeof(kDp4aGemmShaderSource) - 1,
      "dp4a_gemm.hlsl", "Dp4aGemmStaticActFp32", act_defines);
  // NCHW variant of the dynamic row quantizer for the conv-tower
  // attention-policy embedding (the head input is NCHW there, while the GEMM
  // core consumes dense [T, K] rows). Same root layout, different entry.
  ComPtr<ID3DBlob> dyn_quant_nchw_shader = CompileHlslSm64(
      kDp4aGemmShaderSource, sizeof(kDp4aGemmShaderSource) - 1,
      "dp4a_gemm.hlsl", "QuantizeDynRowNchwToFlatI8", {});

  quant_root_signature_ = CreateShaderRootSignature(
      device_.Get(), sizeof(Dp4aQuantGemmConstants) / 4, 0, 2);
  quant_pso_ = CreateComputePso(device_.Get(), quant_root_signature_.Get(),
                                q_shader.Get());

  gemm_root_signature_ = CreateShaderRootSignature(
      device_.Get(), sizeof(Dp4aGemmConstants) / 4, 0, 4);
  gemm_fp32_pso_ = CreateComputePso(device_.Get(), gemm_root_signature_.Get(),
                                    fp32_shader.Get());
  gemm_act_requant_pso_ = CreateComputePso(
      device_.Get(), gemm_root_signature_.Get(), req_shader.Get());

  dyn_quant_root_signature_ = CreateShaderRootSignature(
      device_.Get(), sizeof(Dp4aDynRowQuantConstants) / 4, 0, 3);
  dyn_quant_pso_ = CreateComputePso(device_.Get(),
                                    dyn_quant_root_signature_.Get(),
                                    dyn_quant_shader.Get());
  dyn_quant_nchw_pso_ = CreateComputePso(device_.Get(),
                                         dyn_quant_root_signature_.Get(),
                                         dyn_quant_nchw_shader.Get());

  dyn_gemm_root_signature_ = CreateShaderRootSignature(
      device_.Get(), sizeof(Dp4aGemmConstants) / 4, 0, 5);
  gemm_dyn_row_pso_ = CreateComputePso(device_.Get(),
                                       dyn_gemm_root_signature_.Get(),
                                       dyn_shader.Get());
  gemm_dyn_row_pure_pso_ = CreateComputePso(
      device_.Get(), dyn_gemm_root_signature_.Get(), dyn_pure_shader.Get());
  gemm_static_act_pso_ = CreateComputePso(device_.Get(),
                                          gemm_root_signature_.Get(),
                                          static_act_shader.Get());
}

void Dp4aGemmLayer::RecordQuantize(ID3D12GraphicsCommandList* command_list,
                                   uint32_t M, uint32_t K, DmlPtr src_fp32,
                                   DmlPtr dst_i8, float inv_scale,
                                   uint32_t zp) {
  const uint32_t k4 = K >> 2;
  Dp4aQuantGemmConstants constants{M, k4, inv_scale, zp};
  command_list->SetComputeRootSignature(quant_root_signature_.Get());
  command_list->SetPipelineState(quant_pso_.Get());
  command_list->SetComputeRoot32BitConstants(
      0, sizeof(Dp4aQuantGemmConstants) / 4, &constants, 0);
  command_list->SetComputeRootUnorderedAccessView(1, src_fp32.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(2, dst_i8.GpuVA());
  command_list->Dispatch((k4 + 63u) / 64u, M, 1);

  D3D12_RESOURCE_BARRIER barrier = {};
  barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
  command_list->ResourceBarrier(1, &barrier);
}

void Dp4aGemmLayer::RecordGemmFp32(ID3D12GraphicsCommandList* command_list,
                                   uint32_t M, uint32_t N, uint32_t K,
                                   DmlPtr a_i8, DmlPtr w_i8, DmlPtr scale_bias,
                                   DmlPtr out_fp32) {
  if (N == 0u || (N % 4u) != 0u || K == 0u || (K % 32u) != 0u) {
    throw Exception("Dp4aGemmLayer::RecordGemmFp32 requires N % 4 == 0 and K % 32 == 0");
  }
  Dp4aGemmConstants constants{M, N, K >> 2, 0.0f, 0u, N, 0u, 0u};
  command_list->SetComputeRootSignature(gemm_root_signature_.Get());
  command_list->SetPipelineState(gemm_fp32_pso_.Get());
  command_list->SetComputeRoot32BitConstants(0, sizeof(Dp4aGemmConstants) / 4,
                                             &constants, 0);
  command_list->SetComputeRootUnorderedAccessView(1, a_i8.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(2, w_i8.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(3, scale_bias.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(4, out_fp32.GpuVA());
  command_list->Dispatch((N + 63u) / 64u, (M + 63u) / 64u, 1);

  D3D12_RESOURCE_BARRIER barrier = {};
  barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
  command_list->ResourceBarrier(1, &barrier);
}

void Dp4aGemmLayer::RecordGemmActRequant(
    ID3D12GraphicsCommandList* command_list, uint32_t M, uint32_t N, uint32_t K,
    DmlPtr a_i8, DmlPtr w_i8, DmlPtr scale_bias, DmlPtr out_i8,
    float out_inv_scale, uint32_t out_zp) {
  if (N == 0u || (N % 4u) != 0u || K == 0u || (K % 32u) != 0u) {
    throw Exception("Dp4aGemmLayer::RecordGemmActRequant requires N % 4 == 0 and K % 32 == 0");
  }
  Dp4aGemmConstants constants{M, N, K >> 2, out_inv_scale, out_zp, N, 0u, 0u};
  command_list->SetComputeRootSignature(gemm_root_signature_.Get());
  command_list->SetPipelineState(gemm_act_requant_pso_.Get());
  command_list->SetComputeRoot32BitConstants(0, sizeof(Dp4aGemmConstants) / 4,
                                             &constants, 0);
  command_list->SetComputeRootUnorderedAccessView(1, a_i8.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(2, w_i8.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(3, scale_bias.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(4, out_i8.GpuVA());
  command_list->Dispatch((N + 63u) / 64u, (M + 63u) / 64u, 1);

  D3D12_RESOURCE_BARRIER barrier = {};
  barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
  command_list->ResourceBarrier(1, &barrier);
}

void Dp4aGemmLayer::RecordDynRowQuantize(
    ID3D12GraphicsCommandList* command_list, uint32_t M, uint32_t K,
    DmlPtr src_fp32, DmlPtr dst_i8, DmlPtr row_scales) {
  Dp4aDynRowQuantConstants constants{M, K};
  command_list->SetComputeRootSignature(dyn_quant_root_signature_.Get());
  command_list->SetPipelineState(dyn_quant_pso_.Get());
  command_list->SetComputeRoot32BitConstants(
      0, sizeof(Dp4aDynRowQuantConstants) / 4, &constants, 0);
  command_list->SetComputeRootUnorderedAccessView(1, src_fp32.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(2, dst_i8.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(3, row_scales.GpuVA());
  // Exactly M groups: the kernel's SLM reduction barriers must converge.
  command_list->Dispatch(M, 1, 1);

  D3D12_RESOURCE_BARRIER barrier = {};
  barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
  command_list->ResourceBarrier(1, &barrier);
}

// NCHW variant of the dynamic row quantizer: FP32 [N, CIN, 8, 8] ->
// packed signed int8 [N*64, CIN/4] + row_scales[N*64]. The dense-row
// contract (scale, clamp range, layout) matches RecordDynRowQuantize;
// only the source addressing is NCHW-strided.
void Dp4aGemmLayer::RecordDynRowQuantizeNchw(
    ID3D12GraphicsCommandList* command_list, uint32_t N, uint32_t CIN,
    DmlPtr src_nchw, DmlPtr dst_i8, DmlPtr row_scales) {
  Dp4aDynRowQuantConstants constants{N, CIN};
  command_list->SetComputeRootSignature(dyn_quant_root_signature_.Get());
  command_list->SetPipelineState(dyn_quant_nchw_pso_.Get());
  command_list->SetComputeRoot32BitConstants(
      0, sizeof(Dp4aDynRowQuantConstants) / 4, &constants, 0);
  command_list->SetComputeRootUnorderedAccessView(1, src_nchw.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(2, dst_i8.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(3, row_scales.GpuVA());
  // One group per sample; the kernel is barrier-free across groups.
  command_list->Dispatch(1, N, 1);

  D3D12_RESOURCE_BARRIER barrier = {};
  barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
  command_list->ResourceBarrier(1, &barrier);
}

void Dp4aGemmLayer::RecordGemmDynRowFp32(
    ID3D12GraphicsCommandList* command_list, uint32_t M, uint32_t N, uint32_t K,
    DmlPtr a_i8, DmlPtr w_i8, DmlPtr scale_bias, DmlPtr row_scales,
    DmlPtr out_fp32, bool with_act) {
  if (N == 0u || K == 0u || (K % 32u) != 0u) {
    throw Exception("Dp4aGemmLayer::RecordGemmDynRowFp32 requires N > 0 and K % 32 == 0");
  }
  const uint32_t n_pad = (N + 3u) & ~3u;
  Dp4aGemmConstants constants{M, n_pad, K >> 2, 0.0f, 0u, N, 0u, 0u};
  command_list->SetComputeRootSignature(dyn_gemm_root_signature_.Get());
  command_list->SetPipelineState(with_act ? gemm_dyn_row_pso_.Get()
                                          : gemm_dyn_row_pure_pso_.Get());
  command_list->SetComputeRoot32BitConstants(0, sizeof(Dp4aGemmConstants) / 4,
                                              &constants, 0);
  command_list->SetComputeRootUnorderedAccessView(1, a_i8.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(2, w_i8.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(3, scale_bias.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(4, out_fp32.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(5, row_scales.GpuVA());
  command_list->Dispatch((n_pad + 63u) / 64u, (M + 63u) / 64u, 1);

  D3D12_RESOURCE_BARRIER barrier = {};
  barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
  command_list->ResourceBarrier(1, &barrier);
}

void Dp4aGemmLayer::RecordGemmStaticActFp32(
    ID3D12GraphicsCommandList* command_list, uint32_t M, uint32_t N, uint32_t K,
    DmlPtr a_i8, DmlPtr w_i8, DmlPtr scale_bias, DmlPtr out_fp32) {
  if (N == 0u || (N % 4u) != 0u || K == 0u || (K % 32u) != 0u) {
    throw Exception("Dp4aGemmLayer::RecordGemmStaticActFp32 requires N % 4 == 0 and K % 32 == 0");
  }
  Dp4aGemmConstants constants{M, N, K >> 2, 0.0f, 0u, N, 0u, 0u};
  command_list->SetComputeRootSignature(gemm_root_signature_.Get());
  command_list->SetPipelineState(gemm_static_act_pso_.Get());
  command_list->SetComputeRoot32BitConstants(0, sizeof(Dp4aGemmConstants) / 4,
                                              &constants, 0);
  command_list->SetComputeRootUnorderedAccessView(1, a_i8.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(2, w_i8.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(3, scale_bias.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(4, out_fp32.GpuVA());
  command_list->Dispatch((N + 63u) / 64u, (M + 63u) / 64u, 1);

  D3D12_RESOURCE_BARRIER barrier = {};
  barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
  command_list->ResourceBarrier(1, &barrier);
}

struct LayerNormConstants {
  uint32_t rows;
  uint32_t channels;
  uint32_t flags;
  uint32_t activation;
  float alpha;
  float eps;
  uint32_t pad0;
  uint32_t pad1;
};

struct LayerNormQuantConstants {
  uint32_t rows;
  uint32_t channels;
  uint32_t flags;
  uint32_t activation;
  float alpha;
  float eps;
  uint32_t out_fp32;
  uint32_t subrows;
};

LayerNormLayer::LayerNormLayer(ID3D12Device* device, bool fp16)
    : device_(device), fp16_(fp16) {
  ComPtr<ID3DBlob> shader =
      CompileHlsl(kLayerNormShaderSource, sizeof(kLayerNormShaderSource) - 1,
                  "layer_norm.hlsl", "LayerNorm", fp16_);
  // agora thread 19 #696 Stream A1: 0 SRVs, 6 UAVs (was 5/1) -- see
  // layer_norm.hlsl's comment. Root parameter indices are unaffected
  // (constants=0, input=1..betas=5, output=6, same as before); only the
  // TYPE at indices 1-5 changes SRV->UAV.
  root_signature_ = CreateShaderRootSignature(
      device_.Get(), sizeof(LayerNormConstants) / 4, 0, 6);
  pso_ = CreateComputePso(device_.Get(), root_signature_.Get(), shader.Get());
  // Fused LayerNorm + dynamic row quantize entry (see ln_quantize.hlsl),
  // built alongside the plain LayerNorm so either Eval branch can record
  // without recompilation.
  ComPtr<ID3DBlob> quant_shader =
      CompileHlsl(kLnQuantizeShaderSource, sizeof(kLnQuantizeShaderSource) - 1,
                  "ln_quantize.hlsl", "LayerNormQuantizeDynRow", fp16_);
  quant_root_signature_ = CreateShaderRootSignature(
      device_.Get(), sizeof(LayerNormQuantConstants) / 4, 0, 8);
  quant_pso_ = CreateComputePso(device_.Get(), quant_root_signature_.Get(),
                                quant_shader.Get());
}

void LayerNormLayer::Record(ID3D12GraphicsCommandList* command_list,
                            const Params& params, DmlPtr input, DmlPtr bias,
                            DmlPtr skip, DmlPtr gammas, DmlPtr betas,
                            DmlPtr output) {
  if ((params.channels & 3u) != 0u) {
    throw Exception("directml LayerNormLayer requires channels % 4 == 0, got " +
                    std::to_string(params.channels));
  }
  LayerNormConstants constants{};
  constants.rows = params.rows;
  constants.channels = params.channels;
  constants.flags = (params.has_bias ? 1u : 0u) | (params.has_skip ? 2u : 0u);
  constants.activation = static_cast<uint32_t>(params.act);
  constants.alpha = params.alpha;
  constants.eps = params.eps;

  // Every root descriptor must point at a real allocation even when the
  // shader never reads it: a zero GPU VA in a root descriptor removes the
  // device on this driver (the same failure the PE_DENSE preprocess kernel
  // hit).
  const DmlPtr bias_srv = params.has_bias ? bias : input;
  const DmlPtr skip_srv = params.has_skip ? skip : input;

  command_list->SetComputeRootSignature(root_signature_.Get());
  command_list->SetPipelineState(pso_.Get());
  command_list->SetComputeRoot32BitConstants(0, sizeof(LayerNormConstants) / 4,
                                             &constants, 0);
  // agora thread 19 #696 Stream A1: UAV binds at the same root indices,
  // matching the root signature change above.
  command_list->SetComputeRootUnorderedAccessView(1, input.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(2, bias_srv.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(3, skip_srv.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(4, gammas.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(5, betas.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(6, output.GpuVA());
  // One thread group per token row (LN_GROUP_SIZE threads cooperate on the
  // channel reduction), so the group count is the row count.
  command_list->Dispatch(static_cast<UINT>(params.rows), 1, 1);

  D3D12_RESOURCE_BARRIER barrier = {};
  barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
  command_list->ResourceBarrier(1, &barrier);
}

void LayerNormLayer::RecordQuantize(
    ID3D12GraphicsCommandList* command_list, const Params& params,
    DmlPtr input, DmlPtr bias, DmlPtr skip, DmlPtr gammas, DmlPtr betas,
    DmlPtr output, DmlPtr dst_i8, DmlPtr row_scales, bool write_fp32,
    uint32_t subrows) {
  if ((params.channels & 3u) != 0u) {
    throw Exception(
        "directml LayerNormLayer::RecordQuantize requires channels % 4 == 0, "
        "got " +
        std::to_string(params.channels));
  }
  if (subrows < 1u || subrows > 64u ||
      params.channels % subrows != 0u ||
      (params.channels / subrows) % 4u != 0u) {
    throw Exception(
        "directml LayerNormLayer::RecordQuantize requires 1 <= subrows <= 64 "
        "dividing channels into multiples of 4, got subrows=" +
        std::to_string(subrows) +
        " channels=" + std::to_string(params.channels));
  }
  LayerNormQuantConstants constants{};
  constants.rows = params.rows;
  constants.channels = params.channels;
  constants.flags = (params.has_bias ? 1u : 0u) | (params.has_skip ? 2u : 0u);
  constants.activation = static_cast<uint32_t>(params.act);
  constants.alpha = params.alpha;
  constants.eps = params.eps;
  constants.out_fp32 = write_fp32 ? 1u : 0u;
  constants.subrows = subrows;

  const DmlPtr bias_srv = params.has_bias ? bias : input;
  const DmlPtr skip_srv = params.has_skip ? skip : input;
  // output is only written when write_fp32 is set; bind input as the valid
  // address otherwise (a null root descriptor removes the device).
  const DmlPtr out_srv = write_fp32 ? output : input;

  command_list->SetComputeRootSignature(quant_root_signature_.Get());
  command_list->SetPipelineState(quant_pso_.Get());
  command_list->SetComputeRoot32BitConstants(0,
                                            sizeof(LayerNormQuantConstants) / 4,
                                            &constants, 0);
  command_list->SetComputeRootUnorderedAccessView(1, input.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(2, bias_srv.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(3, skip_srv.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(4, gammas.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(5, betas.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(6, out_srv.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(7, dst_i8.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(8, row_scales.GpuVA());
  // One thread group per token row, same cooperative reduction as Record.
  command_list->Dispatch(static_cast<UINT>(params.rows), 1, 1);

  D3D12_RESOURCE_BARRIER barrier = {};
  barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
  command_list->ResourceBarrier(1, &barrier);
}

struct KdaRmsGateConstants {
  uint32_t rows;
  uint32_t channels;
  uint32_t flags;
  float eps;
};

KdaRmsGateLayer::KdaRmsGateLayer(ID3D12Device* device, bool fp16)
    : device_(device), fp16_(fp16) {
  ComPtr<ID3DBlob> shader =
      CompileHlsl(kKdaRmsGateShaderSource, sizeof(kKdaRmsGateShaderSource) - 1,
                  "kda_rms_gate.hlsl", "KdaRmsGate", fp16_);
  root_signature_ = CreateShaderRootSignature(
      device_.Get(), sizeof(KdaRmsGateConstants) / 4, 0, 4);
  pso_ = CreateComputePso(device_.Get(), root_signature_.Get(), shader.Get());
}

void KdaRmsGateLayer::Record(ID3D12GraphicsCommandList* command_list,
                            const Params& params, DmlPtr input, DmlPtr gate,
                            DmlPtr gammas, DmlPtr output) {
  if (!params.has_rms_norm && !params.has_gate) {
    if (input.res != output.res || input.offset != output.offset) {
      command_list->CopyBufferRegion(output.res, output.offset,
                                     input.res, input.offset,
                                     (uint64_t)params.rows * params.channels *
                                         (fp16_ ? 2 : 4));
    }
    return;
  }

  KdaRmsGateConstants constants{};
  constants.rows = params.rows;
  constants.channels = params.channels;
  constants.flags =
      (params.has_rms_norm ? 1u : 0u) | (params.has_gate ? 2u : 0u);
  constants.eps = params.eps;

  const DmlPtr gate_uav = params.has_gate ? gate : input;
  const DmlPtr gamma_uav = params.has_rms_norm ? gammas : input;

  command_list->SetComputeRootSignature(root_signature_.Get());
  command_list->SetPipelineState(pso_.Get());
  command_list->SetComputeRoot32BitConstants(
      0, sizeof(KdaRmsGateConstants) / 4, &constants, 0);
  command_list->SetComputeRootUnorderedAccessView(1, input.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(2, gate_uav.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(3, gamma_uav.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(4, output.GpuVA());
  command_list->Dispatch(static_cast<UINT>(params.rows), 1, 1);

  D3D12_RESOURCE_BARRIER barrier = {};
  barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
  command_list->ResourceBarrier(1, &barrier);
}

struct KdaLocalConvConstants {
  uint32_t tokens;
  uint32_t emb;
  uint32_t pad0;
  uint32_t pad1;
};

KdaLocalConvLayer::KdaLocalConvLayer(ID3D12Device* device, bool fp16)
    : device_(device), fp16_(fp16) {
  ComPtr<ID3DBlob> shader =
      CompileHlsl(kKdaLocalConvShaderSource,
                  sizeof(kKdaLocalConvShaderSource) - 1, "kda_local_conv.hlsl",
                  "KdaLocalConv", fp16_);
  // agora thread 19 RR2/P2 step S4: 0 SRVs, 4 UAVs (was 3/1) -- see
  // shaders/kda_local_conv.hlsl's comment. Root parameter indices are
  // unaffected (constants=0, input=1, weights=2, bias=3, output=4); only
  // the TYPE at indices 1-3 changes SRV->UAV, which shifts every HLSL
  // register (input/weight/bias now u0/u1/u2, output now u3).
  root_signature_ = CreateShaderRootSignature(
      device_.Get(), sizeof(KdaLocalConvConstants) / 4, 0, 4);
  pso_ = CreateComputePso(device_.Get(), root_signature_.Get(), shader.Get());
}

void KdaLocalConvLayer::Record(ID3D12GraphicsCommandList* command_list,
                               const Params& params, DmlPtr input,
                               DmlPtr weights, DmlPtr bias, DmlPtr output) {
  KdaLocalConvConstants constants{};
  constants.tokens = params.tokens;
  constants.emb = params.emb;

  command_list->SetComputeRootSignature(root_signature_.Get());
  command_list->SetPipelineState(pso_.Get());
  command_list->SetComputeRoot32BitConstants(0,
                                             sizeof(KdaLocalConvConstants) / 4,
                                             &constants, 0);
  // agora thread 19 RR2/P2 step S4: UAV binds at the same root indices
  // (1,2,3), matching the root signature change above.
  command_list->SetComputeRootUnorderedAccessView(1, input.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(2, weights.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(3, bias.GpuVA());
  command_list->SetComputeRootUnorderedAccessView(4, output.GpuVA());
  const uint64_t total = (uint64_t)params.tokens * params.emb;
  command_list->Dispatch(static_cast<UINT>((total + 63) / 64), 1, 1);

  D3D12_RESOURCE_BARRIER barrier = {};
  barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
  command_list->ResourceBarrier(1, &barrier);
}

// ===========================================================================
// FCLayer / EmbeddingLayer / PolicyMapLayer
// ===========================================================================

template <typename DataType>
static DmlCompiledOp BuildGemmLayerOp(
    DmlDeviceContext& ctx, uint32_t N, uint32_t tokens, uint32_t num_inputs,
    uint32_t num_outputs, bool use_bias, ActivationFunction act,
    const DmlPtr& weights, const DmlPtr& biases) {
  GraphFactory<DataType> g(ctx);
  auto x = g.Input({1, 1, tokens, num_inputs});
  auto w = g.Weight(weights, {1, 1, num_outputs, num_inputs});
  const bool fuse_act = ctx.fuse_act();
  dml::Optional<dml::Expression> b = dml::NullOpt;
  if (use_bias) b = g.WeightChannel(biases, tokens, num_outputs);
  dml::Expression y;
  if (fuse_act) {
    y = dml::Gemm(x, w, b, DML_MATRIX_TRANSFORM_NONE,
                  DML_MATRIX_TRANSFORM_TRANSPOSE, 1.0f, 1.0f,
                  TryFusedActivation(act, true));
    y = ApplyRemainingActivation<DataType>(act, y, true);
  } else {
    y = dml::Gemm(x, w, dml::NullOpt, DML_MATRIX_TRANSFORM_NONE,
                  DML_MATRIX_TRANSFORM_TRANSPOSE);
    if (use_bias) y = y + *b;
    y = ActivationExpr<DataType>(act, y);
  }
  // (output dtype = DataType: FC/Embedding results live in DataType-sized
  // arena slots. The io-boundary float cast for #852 finding 1 belongs in
  // the layers that write io buffers -- value/MLH/policy-map below.)
  return g.Compile({y}, {(uint64_t)tokens * num_outputs * sizeof(DataType)});
}

template <typename DataType>
FCLayer<DataType>::FCLayer(BaseLayer<DataType>* ip, int C, int H, int W,
                           bool bias, ActivationFunction activation,
                           const std::vector<float>& weights,
                           const std::vector<float>& biases,
                           DmlWeightUploader& uploader)
    : BaseLayer<DataType>(C, H, W, ip),
      use_bias_(bias),
      act_(activation) {
  weights_ = uploader.Add(weights);
  if (use_bias_) biases_ = uploader.Add(biases);
}

template <typename DataType>
void FCLayer<DataType>::EnsureCompiled(int N, DmlExecScope& scope) {
  if (compiled_.count(N)) return;
  const int num_inputs = this->input_->GetC() * this->input_->GetH() *
                         this->input_->GetW();
  compiled_.emplace(N, BuildGemmLayerOp<DataType>(
                           scope.ctx(), N, N, num_inputs, this->C, use_bias_,
                           act_, weights_, biases_));
}

template <typename DataType>
void FCLayer<DataType>::Eval(int N, DmlPtr output, DmlPtr input, DmlPtr input2,
                             DmlPtr scratch, size_t scratch_size,
                             DmlExecScope& scope) {
    // Stage-5 invariant: load-time precompile owns graph creation; an
    // Eval-time miss throws by class name instead of compiling mid-list.
    DispatchOp<DataType>(scope,
                         RequireCompiled(compiled_, N, DebugName()),
                         input, input2, scratch,
                         {output});
}

template <typename DataType>
EmbeddingLayer<DataType>::EmbeddingLayer(BaseLayer<DataType>* ip, int C, int H,
                                         int W, bool bias,
                                         ActivationFunction activation,
                                         const std::vector<float>& weights,
                                         const std::vector<float>& biases,
                                         DmlWeightUploader& uploader)
    : BaseLayer<DataType>(C, H, W, ip),
      use_bias_(bias),
      act_(activation) {
  weights_ = uploader.Add(weights);
  if (use_bias_) biases_ = uploader.Add(biases);
}

template <typename DataType>
void EmbeddingLayer<DataType>::EnsureCompiled(int N, DmlExecScope& scope) {
  if (compiled_.count(N)) return;
  // Token-level GEMM: [N*64, K] -> [N*64, M], no H/W flattening.
  const int num_inputs = this->input_->GetC();
  const uint32_t tokens = N * 64;
  compiled_.emplace(N, BuildGemmLayerOp<DataType>(
                           scope.ctx(), N, tokens, num_inputs, this->C,
                           use_bias_, act_, weights_, biases_));
}

template <typename DataType>
void EmbeddingLayer<DataType>::Eval(int N, DmlPtr output, DmlPtr input,
                                    DmlPtr input2, DmlPtr scratch,
                                    size_t scratch_size, DmlExecScope& scope) {
    // Stage-5 invariant: load-time precompile owns graph creation; an
    // Eval-time miss throws by class name instead of compiling mid-list.
    DispatchOp<DataType>(scope,
                         RequireCompiled(compiled_, N, DebugName()),
                         input, input2, scratch,
                         {output});
}

template <typename DataType>
PolicyMapLayer<DataType>::PolicyMapLayer(BaseLayer<DataType>* ip, int usedSize,
                                         bool attention, const short* cpuWeight,
                                         DmlWeightUploader& uploader)
    : BaseLayer<DataType>(kNumOutputPolicy, 1, 1, ip), used_size_(usedSize) {
  // The CUDA/BLAS PolicyMap is a scatter: policy[map[i]] = attn[i] for each
  // attention row i in [0, usedSize). DirectML Gather is the inverse
  // direction (out[j] = in[idx[j]]), so build the inverse table: for each
  // policy index j, the attention row i with map[i] == j. The table is
  // indexed by attention row (length usedSize == 4288), NOT by policy
  // index -- reading only the first 1858 entries drops the promotion
  // region entirely.
  indices_host_.assign(kNumOutputPolicy, 0);
  int covered = 0;
  for (int i = 0; i < usedSize; ++i) {
    const int j = cpuWeight[i];
    if (j >= 0 && j < kNumOutputPolicy) {
      indices_host_[static_cast<size_t>(j)] = static_cast<uint32_t>(i);
      ++covered;
    }
  }
  if (covered != kNumOutputPolicy) {
    CERR << "directml PolicyMap: inverse map covers " << covered << "/"
         << kNumOutputPolicy << " policy indices (map may be incomplete).";
  }
  indices_ = uploader.AddRaw(indices_host_.data(),
                             indices_host_.size() * sizeof(uint32_t));
}

template <typename DataType>
void PolicyMapLayer<DataType>::EnsureCompiled(int N, DmlExecScope& scope) {
  if (compiled_.count(N)) return;
  GraphFactory<DataType> g(scope.ctx());
  const uint32_t input_size = static_cast<uint32_t>(
      this->input_->GetC() * this->input_->GetH() * this->input_->GetW());
  auto x = g.Input({1, 1, static_cast<uint32_t>(N), input_size});
  auto indices = g.WeightU32(
      indices_, {1, 1, 1, static_cast<uint32_t>(kNumOutputPolicy)});
  dml::Expression y = dml::Gather(x, indices, 3, 1);
  if constexpr (std::is_same<DataType, DmlHalf>::value) {
    // #852 finding 1: this graph's output IS io->policy_gpu_ (float-sized,
    // float-copied at network_directml.cc); a half output would fill every
    // other 2 bytes of it. Io-boundary outputs are float by contract.
    y = dml::Cast(y, DML_TENSOR_DATA_TYPE_FLOAT32);
  }
  compiled_.emplace(
      N, g.Compile({y}, {(uint64_t)N * kNumOutputPolicy * sizeof(float)}));
}

template <typename DataType>
void PolicyMapLayer<DataType>::Eval(int N, DmlPtr output, DmlPtr input,
                                     DmlPtr input2, DmlPtr scratch,
                                     size_t scratch_size, DmlExecScope& scope) {
    // Stage-5 invariant: load-time precompile owns graph creation; an
    // Eval-time miss throws by class name instead of compiling mid-list.
    DispatchOp<DataType>(scope,
                         RequireCompiled(compiled_, N, DebugName()),
                         input, input2, scratch,
                         {output});
}

// ===========================================================================
// ConvLayer / ResidualBlock (NCHW SE-ResNet body)
// ===========================================================================

// NHWC strides for a logical [N, C, H, W] tensor. Same byte count as NCHW.
inline std::vector<uint32_t> NhwcStrides(uint32_t c, uint32_t h, uint32_t w) {
  return {h * w * c, 1u, w * c, c};
}

template <typename DataType>
static dml::Expression ConvExpr(dml::Expression x, dml::Expression w,
                                dml::Optional<dml::Expression> b, int pad,
                                dml::FusedActivation fused) {
  const uint32_t strides[2] = {1, 1};
  const uint32_t dilations[2] = {1, 1};
  const uint32_t padding[2] = {static_cast<uint32_t>(pad),
                               static_cast<uint32_t>(pad)};
  return dml::Convolution(x, w, b, DML_CONVOLUTION_MODE_CROSS_CORRELATION,
                          DML_CONVOLUTION_DIRECTION_FORWARD,
                          dml::Span<const uint32_t>(strides, 2),
                          dml::Span<const uint32_t>(dilations, 2),
                          dml::Span<const uint32_t>(padding, 2),
                          dml::Span<const uint32_t>(padding, 2),
                          dml::Span<const uint32_t>(), 1, fused);
}

template <typename DataType>
ConvLayer<DataType>::ConvLayer(BaseLayer<DataType>* ip, int C, int H, int W,
                               int kernel_size, bool bias,
                               ActivationFunction activation,
                               const std::vector<float>& weights,
                               const std::vector<float>& biases,
                               DmlWeightUploader& uploader, bool input_nhwc,
                               bool output_nhwc)
    : BaseLayer<DataType>(C, H, W, ip),
      kernel_size_(kernel_size),
      use_bias_(bias),
      act_(activation),
      input_nhwc_(input_nhwc),
      output_nhwc_(output_nhwc) {
  weights_ = uploader.Add(weights);
  if (use_bias_) biases_ = uploader.Add(biases);
}

template <typename DataType>
void ConvLayer<DataType>::EnsureCompiled(int N, DmlExecScope& scope) {
  if (compiled_.count(N)) return;
  const size_t elem = sizeof(DataType);
  const uint32_t input_c = static_cast<uint32_t>(
      this->input_ ? this->input_->GetC() : kNumInputPlanes);
  GraphFactory<DataType> g(scope.ctx());
  dml::Expression x;
  if (!this->input_ && std::is_same<DataType, DmlHalf>::value) {
    x = g.InputF32({static_cast<uint32_t>(N), input_c, 8, 8});
    x = dml::Cast(x, DML_TENSOR_DATA_TYPE_FLOAT16);
  } else if (input_nhwc_) {
    x = g.Input({static_cast<uint32_t>(N), input_c, 8, 8},
                NhwcStrides(input_c, 8, 8));
  } else {
    x = g.Input({static_cast<uint32_t>(N), input_c, 8, 8});
  }
  auto w = g.Weight(weights_, {(uint32_t)this->C, input_c,
                               (uint32_t)kernel_size_, (uint32_t)kernel_size_});
  dml::Optional<dml::Expression> b = dml::NullOpt;
  if (use_bias_) {
    b = g.Weight(biases_, {1, (uint32_t)this->C, 1, 1});
  }
  const bool fuse_act = scope.ctx().fuse_act();
  const dml::FusedActivation fused =
      fuse_act ? TryFusedActivation(act_, true)
               : (act_ == ACTIVATION_RELU ? dml::FusedActivation::Relu()
                                          : dml::FusedActivation::None());
  if (output_nhwc_) {
    g.graph().SetTensorPolicy(dml::TensorPolicy::InterleavedChannel());
  }
  dml::Expression y =
      ConvExpr<DataType>(x, w, b, kernel_size_ == 3 ? 1 : 0, fused);
  if (fuse_act) {
    y = ApplyRemainingActivation<DataType>(act_, y, true);
  } else if (act_ != ACTIVATION_RELU && act_ != ACTIVATION_NONE &&
             act_ != ACTIVATION_DEFAULT) {
    y = ActivationExpr<DataType>(act_, y);
  }
  compiled_.emplace(N, g.Compile({y}, {(uint64_t)N * this->C * 64 * elem}));
}

template <typename DataType>
void ConvLayer<DataType>::Eval(int N, DmlPtr output, DmlPtr input,
                               DmlPtr input2, DmlPtr scratch,
                               size_t scratch_size, DmlExecScope& scope) {
  DispatchOp<DataType>(scope, RequireCompiled(compiled_, N, DebugName()), input,
                       input2, scratch, {output});
}

// Appends one residual block to a graph. Extracted verbatim from the old
// single-block body so chaining preserves fuse_act/conv_nhwc behaviour.
template <typename DataType>
static dml::Expression AppendResidualBlockExpr(
    GraphFactory<DataType>& g, dml::Expression x, uint32_t N, uint32_t C,
    const typename ResidualBlock<DataType>::BlockWeights& blk,
    ActivationFunction act, bool fuse_act, bool nhwc,
    bool stop_after_conv2 = false) {
  auto w1 = g.Weight(blk.conv1_w, {C, C, 3, 3});
  auto b1 = g.Weight(blk.conv1_b, {1, C, 1, 1});
  const dml::FusedActivation fused =
      fuse_act ? TryFusedActivation(act, true)
               : (act == ACTIVATION_RELU ? dml::FusedActivation::Relu()
                                         : dml::FusedActivation::None());
  dml::Expression h1 = ConvExpr<DataType>(x, w1, b1, 1, fused);
  if (fuse_act) {
    h1 = ApplyRemainingActivation<DataType>(act, h1, true);
  } else if (act != ACTIVATION_RELU && act != ACTIVATION_NONE &&
             act != ACTIVATION_DEFAULT) {
    h1 = ActivationExpr<DataType>(act, h1);
  }
  auto w2 = g.Weight(blk.conv2_w, {C, C, 3, 3});
  auto b2 = g.Weight(blk.conv2_b, {1, C, 1, 1});
  dml::Expression h2 =
      ConvExpr<DataType>(h1, w2, b2, 1, dml::FusedActivation::None());
  if (stop_after_conv2) return h2;
  if (blk.has_se) {
    // SE's reduce/slices/fc are dense small tensors; drop back to Default
    // for them, then restore NHWC for the broadcast multiply and the
    // residual add.
    if (nhwc) {
      g.graph().SetTensorPolicy(dml::TensorPolicy::Default());
    }
    const uint32_t axes[2] = {2, 3};
    auto pool = dml::Reduce(h2, DML_REDUCE_FUNCTION_AVERAGE,
                            dml::Span<const uint32_t>(axes, 2));
    auto pool2d = GraphFactory<DataType>::ReinterpretView(pool, {1, 1, N, C});
    auto sw1 = g.Weight(blk.se_w1, {1, 1, (uint32_t)blk.se_k, C});
    auto sb1 = g.WeightChannel(blk.se_b1, N, (uint32_t)blk.se_k);
    auto fc1 = dml::Gemm(pool2d, sw1, sb1, DML_MATRIX_TRANSFORM_NONE,
                         DML_MATRIX_TRANSFORM_TRANSPOSE, 1.0f, 1.0f,
                         fuse_act ? TryFusedActivation(act, true)
                                  : dml::FusedActivation::None());
    if (fuse_act) {
      fc1 = ApplyRemainingActivation<DataType>(act, fc1, true);
    } else {
      fc1 = ActivationExpr<DataType>(act, fc1);
    }
    auto sw2 = g.Weight(blk.se_w2, {1, 1, 2 * C, (uint32_t)blk.se_k});
    auto sb2 = g.WeightChannel(blk.se_b2, N, 2 * C);
    auto fc2 = dml::Gemm(fc1, sw2, sb2, DML_MATRIX_TRANSFORM_NONE,
                         DML_MATRIX_TRANSFORM_TRANSPOSE);
    auto fc2_4d =
        GraphFactory<DataType>::ReinterpretView(fc2, {N, 2 * C, 1, 1});
    const uint32_t scale_off[4] = {0, 0, 0, 0};
    const uint32_t scale_size[4] = {N, C, 1, 1};
    const uint32_t shift_off[4] = {0, C, 0, 0};
    const int32_t slice_stride[4] = {1, 1, 1, 1};
    auto scale_raw = dml::Slice(fc2_4d, dml::Span<const uint32_t>(scale_off, 4),
                                dml::Span<const uint32_t>(scale_size, 4),
                                dml::Span<const int32_t>(slice_stride, 4));
    auto shift_raw = dml::Slice(fc2_4d, dml::Span<const uint32_t>(shift_off, 4),
                                dml::Span<const uint32_t>(scale_size, 4),
                                dml::Span<const int32_t>(slice_stride, 4));
    const uint32_t broadcast_strides[4] = {C, 1, 0, 0};
    auto scale = GraphFactory<DataType>::ReinterpretView(
        dml::ActivationSigmoid(scale_raw), {N, C, 8, 8},
        {broadcast_strides[0], broadcast_strides[1], broadcast_strides[2],
         broadcast_strides[3]});
    auto shift = GraphFactory<DataType>::ReinterpretView(
        shift_raw, {N, C, 8, 8},
        {broadcast_strides[0], broadcast_strides[1], broadcast_strides[2],
         broadcast_strides[3]});
    if (nhwc) {
      g.graph().SetTensorPolicy(dml::TensorPolicy::InterleavedChannel());
    }
    h2 = h2 * scale + shift;
  }
  dml::Expression out;
  if (fuse_act) {
    const dml::FusedActivation final_fused = TryFusedActivation(act, true);
    out = final_fused.activation != DML_OPERATOR_INVALID
              ? dml::Add(h2, x, final_fused)
              : h2 + x;
    out = ApplyRemainingActivation<DataType>(act, out, true);
  } else {
    out = ActivationExpr<DataType>(act, h2 + x);
  }
  return out;
}

namespace {

void PackConv3x3Int8ForDp4a(const BaseWeights::ConvBlock& conv, uint32_t C,
                            DmlWeightUploader& uploader, DmlPtr* out_weights,
                            DmlPtr* out_scale_bias, float* out_inv_scale,
                            uint32_t* out_zp, uint32_t* out_s_pad) {
  const uint32_t c4 = C / 4u;
  std::vector<uint32_t> packed(9u * c4 * C, 0u);
  std::vector<float> sb(2u * C, 0.0f);
  const int zp = static_cast<int>(conv.act_zp);

  for (uint32_t co = 0; co < C; ++co) {
    const int8_t* row = conv.weights_i8.data() + static_cast<size_t>(co) * C * 9;
    int32_t w_sum = 0;
    for (uint32_t k = 0; k < C * 9u; ++k) w_sum += static_cast<int32_t>(row[k]);
    const float eff_scale = conv.act_scale * conv.w_scales[co];
    const float eff_bias =
        conv.biases[co] +
        eff_scale * static_cast<float>(128 - zp) * static_cast<float>(w_sum);
    sb[2u * co + 0u] = eff_scale;
    sb[2u * co + 1u] = eff_bias;

    for (uint32_t tap = 0; tap < 9u; ++tap) {
      for (uint32_t k4 = 0; k4 < c4; ++k4) {
        const uint8_t b0 = static_cast<uint8_t>(row[(k4 * 4u + 0u) * 9u + tap]);
        const uint8_t b1 = static_cast<uint8_t>(row[(k4 * 4u + 1u) * 9u + tap]);
        const uint8_t b2 = static_cast<uint8_t>(row[(k4 * 4u + 2u) * 9u + tap]);
        const uint8_t b3 = static_cast<uint8_t>(row[(k4 * 4u + 3u) * 9u + tap]);
        const uint32_t word = static_cast<uint32_t>(b0) |
                              (static_cast<uint32_t>(b1) << 8) |
                              (static_cast<uint32_t>(b2) << 16) |
                              (static_cast<uint32_t>(b3) << 24);
        packed[(k4 * 9u + tap) * C + co] = word;
      }
    }
  }

  *out_weights = uploader.AddRaw(packed.data(), packed.size() * sizeof(uint32_t));
  *out_scale_bias = uploader.AddRaw(sb.data(), sb.size() * sizeof(float));
  *out_inv_scale = 1.0f / conv.act_scale;
  *out_zp = static_cast<uint32_t>(zp);
  const uint32_t pad_byte = static_cast<uint32_t>(zp ^ 128);
  *out_s_pad = pad_byte * 0x01010101u;
}

// Dynamic per-position packing for Dp4aConv3x3Layer: true signed int8 with
// no zero-point correction; SB[co] = {w_scale[co], bias[co]}. Weight layout
// matches the tap-split traversal: packed[(k4 * 9 + tap) * Cout + co].
void PackConvDynInt8ForDp4a(const BaseWeights::ConvBlock& conv, uint32_t Cin,
                            uint32_t Cout, DmlWeightUploader& uploader,
                            DmlPtr* out_weights, DmlPtr* out_scale_bias) {
  const uint32_t k4 = Cin / 4u;
  std::vector<uint32_t> packed(9u * k4 * Cout, 0u);
  std::vector<float> sb(2u * Cout, 0.0f);
  for (uint32_t co = 0; co < Cout; ++co) {
    const int8_t* row = conv.weights_i8.data() + static_cast<size_t>(co) * Cin * 9;
    sb[2u * co + 0u] = conv.w_scales[co];
    sb[2u * co + 1u] = co < conv.biases.size() ? conv.biases[co] : 0.0f;
    for (uint32_t tap = 0; tap < 9u; ++tap) {
      for (uint32_t k = 0u; k < k4; ++k) {
        const uint8_t b0 = static_cast<uint8_t>(row[(k * 4u + 0u) * 9u + tap]);
        const uint8_t b1 = static_cast<uint8_t>(row[(k * 4u + 1u) * 9u + tap]);
        const uint8_t b2 = static_cast<uint8_t>(row[(k * 4u + 2u) * 9u + tap]);
        const uint8_t b3 = static_cast<uint8_t>(row[(k * 4u + 3u) * 9u + tap]);
        packed[(k * 9u + tap) * Cout + co] = static_cast<uint32_t>(b0) |
                                             (static_cast<uint32_t>(b1) << 8) |
                                             (static_cast<uint32_t>(b2) << 16) |
                                             (static_cast<uint32_t>(b3) << 24);
      }
    }
  }

  *out_weights = uploader.AddRaw(packed.data(), packed.size() * sizeof(uint32_t));
  *out_scale_bias = uploader.AddRaw(sb.data(), sb.size() * sizeof(float));
}

// Dynamic per-row GEMM packing for Dp4aGemmLayer: true signed int8 with no
// zero-point correction; SB[n] = {w_scale[n], bias[n]}. B layout matches the
// tiled core: packed[k4 * N + n] with 4 K-channels per word.
void PackGemmDynRowInt8(const std::vector<int8_t>& w_i8,
                        const std::vector<float>& w_scales,
                        const std::vector<float>* bias, size_t N_out, size_t K,
                        DmlWeightUploader& uploader, DmlPtr* out_w,
                        DmlPtr* out_sb) {
  const size_t K4 = K / 4;
  // Pad packed weight and scale_bias columns to a multiple of 4 so
  // Dp4aGemmDynRowFp32's Load4 accesses stay aligned and in-bounds for
  // narrow outputs (e.g. ValueHead N=3, MovesLeftHead N=1).
  const size_t N_pad = (N_out + 3u) & ~size_t{3u};
  std::vector<uint32_t> packed(K4 * N_pad, 0u);
  std::vector<float> sb(N_pad * 2, 0.0f);
  for (size_t n = 0; n < N_out; ++n) {
    const int8_t* row = w_i8.data() + n * K;
    for (size_t k4 = 0; k4 < K4; ++k4) {
      const uint8_t b0 = static_cast<uint8_t>(row[k4 * 4 + 0]);
      const uint8_t b1 = static_cast<uint8_t>(row[k4 * 4 + 1]);
      const uint8_t b2 = static_cast<uint8_t>(row[k4 * 4 + 2]);
      const uint8_t b3 = static_cast<uint8_t>(row[k4 * 4 + 3]);
      packed[k4 * N_pad + n] = static_cast<uint32_t>(b0) |
                               (static_cast<uint32_t>(b1) << 8) |
                               (static_cast<uint32_t>(b2) << 16) |
                               (static_cast<uint32_t>(b3) << 24);
    }
    const float b_val =
        (bias != nullptr && n < bias->size()) ? (*bias)[n] : 0.0f;
    sb[2 * n + 0] = w_scales[n];
    sb[2 * n + 1] = b_val;
  }
  *out_w = uploader.AddRaw(packed.data(), packed.size() * sizeof(uint32_t));
  *out_sb = uploader.AddRaw(sb.data(), sb.size() * sizeof(float));
}

// Stage 6B: Winograd F(2x2,3x3) dynamic trunk conv packing. U_q uploads
// k4-major [16, K4, C] words (K4 = C/4, 4 packed int8 per word): the word
// for (point p, channel-group k4, output co) packs input channels
// k4*4..k4*4+3 of spatial row co, i.e. the dp4a W contract ([K/4, N]
// words, contiguous in N) per point. SB[p, co] = {w_scale[p, co],
// bias[co]} (bias repeated per point; the loader already applied the FBC
// delta to conv.biases).
void PackWinoF2ForDp4a(const BaseWeights::ConvBlock& conv, uint32_t C,
                       DmlWeightUploader& uploader, DmlPtr* out_w,
                       DmlPtr* out_sb) {
  const uint32_t K4 = C / 4u;
  std::vector<uint32_t> packed(16u * K4 * C, 0u);
  const int8_t* w = conv.weights_i8.data();
  for (uint32_t p = 0; p < 16u; ++p) {
    for (uint32_t k4 = 0; k4 < K4; ++k4) {
      for (uint32_t co = 0; co < C; ++co) {
        const int8_t* row = w + (static_cast<size_t>(p) * C + co) * C + k4 * 4u;
        packed[(static_cast<size_t>(p) * K4 + k4) * C + co] =
            static_cast<uint32_t>(static_cast<uint8_t>(row[0])) |
            (static_cast<uint32_t>(static_cast<uint8_t>(row[1])) << 8) |
            (static_cast<uint32_t>(static_cast<uint8_t>(row[2])) << 16) |
            (static_cast<uint32_t>(static_cast<uint8_t>(row[3])) << 24);
      }
    }
  }
  *out_w = uploader.AddRaw(packed.data(), packed.size() * sizeof(uint32_t));
  std::vector<float> sb(2u * 16u * C, 0.0f);
  for (uint32_t p = 0; p < 16u; ++p) {
    for (uint32_t co = 0; co < C; ++co) {
      sb[(static_cast<size_t>(p) * C + co) * 2u + 0u] =
          conv.w_scales[static_cast<size_t>(p) * C + co];
      sb[(static_cast<size_t>(p) * C + co) * 2u + 1u] =
          co < conv.biases.size() ? conv.biases[co] : 0.0f;
    }
  }
  *out_sb = uploader.AddRaw(sb.data(), sb.size() * sizeof(float));
}
// int8 weights repacked to [K/4, N] words with the blas-int8 (128 - zp)
// correction folded into SB[n] = {act_scale * w_scale[n],
// bias[n] + act_scale * w_scale[n] * (128 - zp) * sum_w[n]}. K padding with
// zeros (pad_k >= K, pad_k % 32 == 0) keeps the K % 32 GEMM contract for
// narrow inputs such as ip_emb (K = 176 -> 192); padded lanes read zero
// weights and contribute nothing.
void PackGemmStaticInt8ForHead(const std::vector<int8_t>& w_i8,
                               const std::vector<float>& w_scales,
                               const std::vector<float>* bias, size_t N_out,
                               size_t K, size_t pad_k, float act_scale,
                               uint8_t act_zp, DmlWeightUploader& uploader,
                               DmlPtr* out_w, DmlPtr* out_sb,
                               float* out_inv_scale, uint32_t* out_zp) {
  const size_t K4 = pad_k / 4;
  std::vector<uint32_t> packed(K4 * N_out, 0u);
  std::vector<float> sb(N_out * 2);
  for (size_t n = 0; n < N_out; ++n) {
    int64_t sum_w = 0;
    const int8_t* row = w_i8.data() + n * K;
    for (size_t k4 = 0; k4 < K / 4; ++k4) {
      const int8_t b0 = row[k4 * 4 + 0];
      const int8_t b1 = row[k4 * 4 + 1];
      const int8_t b2 = row[k4 * 4 + 2];
      const int8_t b3 = row[k4 * 4 + 3];
      sum_w += b0 + b1 + b2 + b3;
      packed[k4 * N_out + n] =
          static_cast<uint32_t>(static_cast<uint8_t>(b0)) |
          (static_cast<uint32_t>(static_cast<uint8_t>(b1)) << 8) |
          (static_cast<uint32_t>(static_cast<uint8_t>(b2)) << 16) |
          (static_cast<uint32_t>(static_cast<uint8_t>(b3)) << 24);
    }
    const double comb =
        static_cast<double>(act_scale) * static_cast<double>(w_scales[n]);
    const double b_val =
        (bias != nullptr && n < bias->size()) ? static_cast<double>((*bias)[n])
                                              : 0.0;
    const double corr = comb * (128.0 - static_cast<double>(act_zp)) *
                        static_cast<double>(sum_w);
    sb[2 * n + 0] = static_cast<float>(comb);
    sb[2 * n + 1] = static_cast<float>(b_val + corr);
  }
  *out_w = uploader.AddRaw(packed.data(), packed.size() * sizeof(uint32_t));
  *out_sb = uploader.AddRaw(sb.data(), sb.size() * sizeof(float));
  *out_inv_scale = 1.0f / act_scale;
  *out_zp = act_zp;
}

}  // namespace

template <typename DataType>
void ResidualBlock<DataType>::MaybeInitDp4a(int C,
                                            ActivationFunction activation,
                                            DmlDeviceContext& ctx) {
  if (wino_int8_) return;
  if constexpr (std::is_same<DataType, float>::value) {
    if (ctx.dp4a_int8() && ctx.supports_sm64() && DxcAvailable() &&
        blocks_.size() == 1 && blocks_[0].has_dp4a && blocks_[0].has_se &&
        blocks_[0].se_k > 0 && !ctx.conv_nhwc() && C > 0 && (C % 64) == 0 &&
        (activation == ACTIVATION_MISH || activation == ACTIVATION_RELU)) {
      dp4a_ = std::make_unique<Dp4aConv3x3Layer>(
          ctx.device(), static_cast<uint32_t>(C), activation);
      se_tail_ = std::make_unique<SeTailLayer>(
          ctx.device(), static_cast<uint32_t>(C),
          static_cast<uint32_t>(blocks_[0].se_k), activation, false);
      dp4a_int8_ = true;
    }
  }
}

template <typename DataType>
void ResidualBlock<DataType>::MaybeInitWino(int C,
                                             ActivationFunction activation,
                                             DmlDeviceContext& ctx) {
  if constexpr (std::is_same<DataType, float>::value) {
    if (ctx.dp4a_int8() && ctx.supports_sm64() && DxcAvailable() &&
        blocks_.size() == 1 && blocks_[0].has_wino && blocks_[0].has_se &&
        blocks_[0].se_k > 0 && !ctx.conv_nhwc() && C > 0 && (C % 64) == 0 &&
        (activation == ACTIVATION_MISH || activation == ACTIVATION_RELU)) {
      wino_ = std::make_unique<Dp4aWinogradF2Layer>(
          ctx.device(), static_cast<uint32_t>(C), activation);
      se_tail_ = std::make_unique<SeTailLayer>(
          ctx.device(), static_cast<uint32_t>(C),
          static_cast<uint32_t>(blocks_[0].se_k), activation, false);
      wino_int8_ = true;
    }
  }
}

template <typename DataType>
void ResidualBlock<DataType>::MaybeInitSeTail(int C,
                                              ActivationFunction activation,
                                              DmlDeviceContext& ctx) {
  if (wino_int8_ || dp4a_int8_) return;
  if constexpr (std::is_same<DataType, float>::value) {
    // T79 C=192 Mish keeps the N>=8 kernel. T74 C=128 ReLU wins at
    // B=32/64 but is unstable at B=8, so its kernel starts at N>=32.
    if (ctx.fused_se() && blocks_.size() == 1 && blocks_[0].has_se &&
        blocks_[0].se_k > 0 && !ctx.conv_nhwc() &&
        ((activation == ACTIVATION_MISH && C == 192) ||
         (activation == ACTIVATION_RELU && C == 128))) {
      fused_se_ = true;
      fused_se_min_batch_ = (C == 128) ? 32 : 8;
      se_tail_ = std::make_unique<SeTailLayer>(
          ctx.device(), static_cast<uint32_t>(C),
          static_cast<uint32_t>(blocks_[0].se_k), activation, false);
    }
  }
}

template <typename DataType>
ResidualBlock<DataType>::ResidualBlock(
    BaseLayer<DataType>* ip, int C, const MultiHeadWeights::Residual& weights,
    int se_k, ActivationFunction activation, DmlWeightUploader& uploader,
    DmlDeviceContext& ctx)
    : BaseLayer<DataType>(C, 8, 8, ip), act_(activation) {
  BlockWeights blk;
  blk.has_se = weights.has_se;
  blk.se_k = se_k;
  const bool can_wino =
      std::is_same<DataType, float>::value && ctx.dp4a_int8() &&
      ctx.supports_sm64() && DxcAvailable() && blk.has_se && se_k > 0 &&
      !ctx.conv_nhwc() && C > 0 && (C % 64) == 0 && C <= 192 &&
      (activation == ACTIVATION_MISH || activation == ACTIVATION_RELU) &&
      weights.conv1.winograd_f2 && weights.conv2.winograd_f2 &&
      weights.conv1.has_int8 && weights.conv2.has_int8 &&
      weights.conv1.weights_i8.size() == static_cast<size_t>(16) * C * C &&
      weights.conv2.weights_i8.size() == static_cast<size_t>(16) * C * C &&
      weights.conv1.w_scales.size() == static_cast<size_t>(16) * C &&
      weights.conv2.w_scales.size() == static_cast<size_t>(16) * C;
  const bool can_dp4a =
      std::is_same<DataType, float>::value && ctx.dp4a_int8() &&
      ctx.supports_sm64() && DxcAvailable() && blk.has_se && se_k > 0 &&
      !ctx.conv_nhwc() && C > 0 && (C % 64) == 0 &&
      (activation == ACTIVATION_MISH || activation == ACTIVATION_RELU) &&
      weights.conv1.has_int8 && weights.conv2.has_int8 &&
      weights.conv1.weights_i8.size() == static_cast<size_t>(C) * C * 9 &&
      weights.conv2.weights_i8.size() == static_cast<size_t>(C) * C * 9;
  if (can_wino) {
    blk.has_wino = true;
    PackWinoF2ForDp4a(weights.conv1, static_cast<uint32_t>(C), uploader,
                       &blk.conv1_w_wino, &blk.conv1_sb_wino);
    PackWinoF2ForDp4a(weights.conv2, static_cast<uint32_t>(C), uploader,
                       &blk.conv2_w_wino, &blk.conv2_sb_wino);
  } else if (can_dp4a) {
    blk.has_dp4a = true; PackConv3x3Int8ForDp4a(weights.conv1, static_cast<uint32_t>(C), uploader,
                           &blk.conv1_w_i8, &blk.conv1_sb, &blk.conv1_inv_scale,
                           &blk.conv1_zp, &blk.conv1_s_pad);
    PackConv3x3Int8ForDp4a(weights.conv2, static_cast<uint32_t>(C), uploader,
                           &blk.conv2_w_i8, &blk.conv2_sb, &blk.conv2_inv_scale,
                           &blk.conv2_zp, &blk.conv2_s_pad);
  } else {
    blk.conv1_w = uploader.Add(weights.conv1.weights);
    blk.conv1_b = uploader.Add(weights.conv1.biases);
    blk.conv2_w = uploader.Add(weights.conv2.weights);
    blk.conv2_b = uploader.Add(weights.conv2.biases);
  }
  if (blk.has_se) {
    blk.se_w1 = uploader.Add(weights.se.w1);
    blk.se_b1 = uploader.Add(weights.se.b1);
    blk.se_w2 = uploader.Add(weights.se.w2);
    blk.se_b2 = uploader.Add(weights.se.b2);
  }
  blocks_.push_back(std::move(blk));
  MaybeInitWino(C, activation, ctx);
  MaybeInitDp4a(C, activation, ctx);
  MaybeInitSeTail(C, activation, ctx);
}

template <typename DataType>
ResidualBlock<DataType>::ResidualBlock(
    BaseLayer<DataType>* ip, int C,
    const std::vector<MultiHeadWeights::Residual>& residuals, size_t begin,
    size_t count, ActivationFunction activation, DmlWeightUploader& uploader,
    DmlDeviceContext& ctx)
    : BaseLayer<DataType>(C, 8, 8, ip), act_(activation) {
  blocks_.reserve(count);
  for (size_t i = begin; i < begin + count; ++i) {
    const auto& weights = residuals[i];
    BlockWeights blk;
    blk.has_se = weights.has_se;
    blk.se_k = weights.has_se ? static_cast<int>(weights.se.w1.size() / C) : 0;
    const bool can_wino =
        count == 1 && std::is_same<DataType, float>::value && ctx.dp4a_int8() &&
        ctx.supports_sm64() && DxcAvailable() && blk.has_se && blk.se_k > 0 &&
        !ctx.conv_nhwc() && C > 0 && (C % 64) == 0 && C <= 192 &&
        (activation == ACTIVATION_MISH || activation == ACTIVATION_RELU) &&
        weights.conv1.winograd_f2 && weights.conv2.winograd_f2 &&
        weights.conv1.has_int8 && weights.conv2.has_int8 &&
        weights.conv1.weights_i8.size() == static_cast<size_t>(16) * C * C &&
        weights.conv2.weights_i8.size() == static_cast<size_t>(16) * C * C &&
        weights.conv1.w_scales.size() == static_cast<size_t>(16) * C &&
        weights.conv2.w_scales.size() == static_cast<size_t>(16) * C;
    const bool can_dp4a =
        count == 1 && std::is_same<DataType, float>::value && ctx.dp4a_int8() &&
        ctx.supports_sm64() && DxcAvailable() && blk.has_se && blk.se_k > 0 &&
        !ctx.conv_nhwc() && C > 0 && (C % 64) == 0 &&
        (activation == ACTIVATION_MISH || activation == ACTIVATION_RELU) &&
        weights.conv1.has_int8 && weights.conv2.has_int8 &&
        weights.conv1.weights_i8.size() == static_cast<size_t>(C) * C * 9 &&
        weights.conv2.weights_i8.size() == static_cast<size_t>(C) * C * 9;
    if (can_wino) {
      blk.has_wino = true;
      PackWinoF2ForDp4a(weights.conv1, static_cast<uint32_t>(C), uploader,
                         &blk.conv1_w_wino, &blk.conv1_sb_wino);
      PackWinoF2ForDp4a(weights.conv2, static_cast<uint32_t>(C), uploader,
                         &blk.conv2_w_wino, &blk.conv2_sb_wino);
    } else if (can_dp4a) {
      blk.has_dp4a = true;   PackConv3x3Int8ForDp4a(weights.conv1, static_cast<uint32_t>(C), uploader,
                             &blk.conv1_w_i8, &blk.conv1_sb,
                             &blk.conv1_inv_scale, &blk.conv1_zp,
                             &blk.conv1_s_pad);
      PackConv3x3Int8ForDp4a(weights.conv2, static_cast<uint32_t>(C), uploader,
                             &blk.conv2_w_i8, &blk.conv2_sb,
                             &blk.conv2_inv_scale, &blk.conv2_zp,
                             &blk.conv2_s_pad);
    } else {
      blk.conv1_w = uploader.Add(weights.conv1.weights);
      blk.conv1_b = uploader.Add(weights.conv1.biases);
      blk.conv2_w = uploader.Add(weights.conv2.weights);
      blk.conv2_b = uploader.Add(weights.conv2.biases);
    }
    if (blk.has_se) {
      blk.se_w1 = uploader.Add(weights.se.w1);
      blk.se_b1 = uploader.Add(weights.se.b1);
      blk.se_w2 = uploader.Add(weights.se.w2);
      blk.se_b2 = uploader.Add(weights.se.b2);
    }
    blocks_.push_back(std::move(blk));
  }
  MaybeInitWino(C, activation, ctx);
  MaybeInitDp4a(C, activation, ctx);
  MaybeInitSeTail(C, activation, ctx);
}

template <typename DataType>
void ResidualBlock<DataType>::EnsureCompiled(int N, DmlExecScope& scope) {
  if (wino_int8_ || dp4a_int8_) return;
  if (compiled_.count(N)) return;
  const uint32_t C = static_cast<uint32_t>(this->C);
  const size_t elem = sizeof(DataType);
  const bool fuse_act = scope.ctx().fuse_act();
  const bool nhwc = scope.ctx().conv_nhwc();
  GraphFactory<DataType> g(scope.ctx());
  auto x =
      nhwc ? g.Input({static_cast<uint32_t>(N), C, 8, 8}, NhwcStrides(C, 8, 8))
           : g.Input({static_cast<uint32_t>(N), C, 8, 8});
  if (nhwc) {
    g.graph().SetTensorPolicy(dml::TensorPolicy::InterleavedChannel());
  }
  dml::Expression cur = x;
  const bool use_fused = fused_se_ && N >= fused_se_min_batch_;
  if (use_fused) {
    cur = AppendResidualBlockExpr<DataType>(g, cur, static_cast<uint32_t>(N), C,
                                            blocks_[0], act_, fuse_act, nhwc,
                                            true);
  } else {
    for (const auto& blk : blocks_) {
      cur = AppendResidualBlockExpr<DataType>(g, cur, static_cast<uint32_t>(N),
                                              C, blk, act_, fuse_act, nhwc);
    }
  }
  compiled_.emplace(N, g.Compile({cur}, {(uint64_t)N * C * 64 * elem}));
}

template <typename DataType>
void ResidualBlock<DataType>::Eval(int N, DmlPtr output, DmlPtr input,
                                   DmlPtr input2, DmlPtr scratch,
                                   size_t scratch_size, DmlExecScope& scope) {
  if (wino_int8_) {
    const auto& blk = blocks_[0];
    const uint32_t batch = static_cast<uint32_t>(N);
    const uint32_t C = static_cast<uint32_t>(this->C);
    // Scratch carve-out: V_q [N,16,16,C] int8 + row_scales [N,16,16] fp32 +
    // M [16,N*16,C] int32. input2/output hold FP32 NCHW (same arenas
    // contract as the static DP4A path); scratch is transient per eval.
    const uint64_t vq_bytes = (uint64_t)batch * 256u * C;
    const uint64_t sc_bytes = (uint64_t)batch * 256u * sizeof(float);
    DmlPtr vq = scratch;
    DmlPtr rsc = vq + AlignUp(vq_bytes, 4u);
    DmlPtr mm = rsc + AlignUp(sc_bytes, 4u);
    (void)scratch_size;
    // Conv1: transform+quantize input, GEMM, inverse+bias+act -> output.
    wino_->RecordTransformQuantize(scope.list(), batch, input, vq, rsc);
    ProfileStage("wino_tq1", scope);
    wino_->RecordGemm(scope.list(), batch, vq, blk.conv1_w_wino, mm);
    ProfileStage("wino_gemm1", scope);
    wino_->RecordInverseAct(scope.list(), batch, mm, rsc, blk.conv1_sb_wino,
                            output);
    ProfileStage("wino_inv1", scope);
    // Conv2: transform+quantize conv1 output, GEMM, inverse+bias -> input2.
    wino_->RecordTransformQuantize(scope.list(), batch, output, vq, rsc);
    ProfileStage("wino_tq2", scope);
    wino_->RecordGemm(scope.list(), batch, vq, blk.conv2_w_wino, mm);
    ProfileStage("wino_gemm2", scope);
    wino_->RecordInverseBias(scope.list(), batch, mm, rsc, blk.conv2_sb_wino,
                             input2);
    ProfileStage("wino_inv2", scope);
    // Fused SE + skip(input) + act -> FP32 NCHW output (existing tail).
    se_tail_->Record(scope.list(), batch, input2, input, blk.se_w1, blk.se_b1,
                     blk.se_w2, blk.se_b2, output);
    ProfileStage("wino_se", scope);
    return;
  }
  if (dp4a_int8_) {
    const auto& blk = blocks_[0];
    const uint32_t batch = static_cast<uint32_t>(N);
    // 1. Quantize FP32 NCHW input -> padded signed-int8 NHWC in input2.
    dp4a_->RecordQuantize(scope.list(), batch, input, input2,
                          blk.conv1_inv_scale, blk.conv1_zp, blk.conv1_s_pad);
    ProfileStage("dp4a_quant", scope);
    // 2. Conv1 DP4A + act + requant -> padded signed-int8 NHWC in output.
    dp4a_->RecordConv1Requant(scope.list(), batch, input2, blk.conv1_w_i8,
                              blk.conv1_sb, output, blk.conv2_inv_scale,
                              blk.conv2_zp, blk.conv2_s_pad);
    ProfileStage("dp4a_conv1", scope);
    // 3. Conv2 DP4A -> FP32 NCHW h2 in input2.
    dp4a_->RecordConv2Float(scope.list(), batch, output, blk.conv2_w_i8,
                            blk.conv2_sb, input2);
    ProfileStage("dp4a_conv2", scope);
    // 4. Fused SE + skip(input) + act -> FP32 NCHW output.
    se_tail_->Record(scope.list(), batch, input2, input, blk.se_w1, blk.se_b1,
                     blk.se_w2, blk.se_b2, output);
    ProfileStage("dp4a_se", scope);
    return;
  }
  if (fused_se_ && N >= fused_se_min_batch_) {
    // Split after conv2: the graph writes h2 into the spare tensor slot,
    // then the fused SE/residual kernel consumes h2 + skip and writes the
    // block output.
    DispatchOp<DataType>(scope, RequireCompiled(compiled_, N, DebugName()),
                         input, DmlPtr(), scratch, {input2});
    se_tail_->Record(scope.list(), static_cast<uint32_t>(N), input2, input,
                     blocks_[0].se_w1, blocks_[0].se_b1, blocks_[0].se_w2,
                     blocks_[0].se_b2, output);
    return;
  }
  DispatchOp<DataType>(scope, RequireCompiled(compiled_, N, DebugName()), input,
                       input2, scratch, {output});
}

template <typename DataType>
Dp4aPolicyConvLayer<DataType>::Dp4aPolicyConvLayer(
    BaseLayer<DataType>* ip, int cin, int cout, ActivationFunction activation,
    const BaseWeights::ConvBlock& conv, DmlWeightUploader& uploader,
    DmlDeviceContext& ctx)
    : BaseLayer<DataType>(cout, 8, 8, ip),
      cin_(cin),
      cout_(cout),
      act_(activation) {
  PackConvDynInt8ForDp4a(conv, static_cast<uint32_t>(cin),
                         static_cast<uint32_t>(cout), uploader, &weights_i8_,
                         &sb_);
  conv_ = std::make_unique<Dp4aConv3x3Layer>(
      ctx.device(), static_cast<uint32_t>(cin), static_cast<uint32_t>(cout),
      activation);
}

template <typename DataType>
void Dp4aPolicyConvLayer<DataType>::Eval(int N, DmlPtr output, DmlPtr input,
                                         DmlPtr input2, DmlPtr scratch,
                                         size_t scratch_size,
                                         DmlExecScope& scope) {
  (void)input2;
  (void)scratch_size;
  const uint32_t batch = static_cast<uint32_t>(N);
  const uint32_t cin = static_cast<uint32_t>(cin_);
  // Quantized NHWC + per-position scales live in scratch (dead at policy
  // time: the body reused it earlier, the value head reuses it later).
  DmlPtr q = scratch;
  DmlPtr sc = q + AlignUp((uint64_t)batch * 100u * (cin / 4u) * 4u);
  conv_->RecordQuantizeDynPos(scope.list(), batch, input, q, sc, cin);
  if (act_ == ACTIVATION_NONE) {
    conv_->RecordConvDynPosFloat(scope.list(), batch, q, weights_i8_, sb_, sc,
                                 output);
  } else {
    conv_->RecordConvDynPosActFloat(scope.list(), batch, q, weights_i8_, sb_,
                                    sc, output);
  }
}

// ===========================================================================
// AttentionBody
// ===========================================================================

template <typename DataType>
AttentionBody<DataType>::AttentionBody(
    const MultiHeadWeights& weights, DmlWeightUploader& uploader,
    Activations activations, int num_res_blocks, int input_c,
    int max_batch_size, bool is_pe_dense_embedding,
    const std::vector<int>& kda_directions, DmlDeviceContext& ctx, bool fp16)
    : BaseLayer<DataType>(static_cast<int>(weights.ip_emb_b.size()), 8, 8,
                          nullptr),
      embedding_op_size_(static_cast<int>(weights.ip_emb_b.size())),
      input_c_(input_c),
      is_pe_dense_embedding_(is_pe_dense_embedding),
      has_gating_(!weights.ip_mult_gate.empty() && !weights.ip_add_gate.empty()),
      activations_(activations),
      num_resi_blocks_(num_res_blocks) {
  if (num_resi_blocks_ > 0) {
    throw Exception(
        "The directml backend does not support attention nets with residual "
        "conv blocks yet (embedding -> encoder stacks only).");
  }

  ip_emb_w_ = uploader.Add(weights.ip_emb_w);
  ip_emb_b_ = uploader.Add(weights.ip_emb_b);

  // Static W8A8 INT8 for the ip_emb GEMM (QCALv2 kind 16, T1 P3c). Only for
  // PE_DENSE attention-body nets without gating: the preprocess kernel
  // divides plane 109 by 100 (SQ109) and pads K to a multiple of 32, the
  // static-act GEMM applies the embedding activation, and a tail graph does
  // LN+FFN from the GEMM output. The FP32 site column-109 divide-back in the
  // loader keeps the fallback exact.
  if (is_pe_dense_embedding_ && !has_gating_ && !fp16 &&
      ctx.dp4a_int8() && ctx.supports_sm64() && DxcAvailable() &&
      weights.has_ip_emb_int8 && !weights.ip_emb_dynamic_act &&
      !weights.ip_emb_w_i8.empty() && !weights.ip_emb_w_scales.empty()) {
    const size_t n_out = weights.ip_emb_b.size();
    const size_t k_in = (n_out != 0 && !weights.ip_emb_w_i8.empty())
                            ? weights.ip_emb_w_i8.size() / n_out
                            : 0;
    const size_t pad_k = (k_in + 31) / 32 * 32;
    if (n_out > 0 && n_out % 4 == 0 && k_in > 109 && pad_k > 0 &&
        (pad_k % 32) == 0 && weights.ip_emb_w_i8.size() == n_out * k_in &&
        weights.ip_emb_w_scales.size() == n_out) {
      std::vector<float> no_bias;
      PackGemmStaticInt8ForHead(
          weights.ip_emb_w_i8, weights.ip_emb_w_scales, &no_bias, n_out, k_in,
          pad_k, weights.ip_emb_act_scale, weights.ip_emb_act_zp, uploader,
          &ip_emb_w_i8_, &ip_emb_sb_, &ip_emb_inv_scale_, &ip_emb_zp_);
      ip_emb_k_ = static_cast<int>(pad_k);
      ip_emb_pad_extra_ = static_cast<int>(pad_k - k_in);
      ip_emb_sq109_ = weights.ip_emb_sq109;
      dp4a_gemm_ = std::make_unique<Dp4aGemmLayer>(
          ctx.device(), activations.default_activation);
      ip_emb_dp4a_ = true;
    }
  }

  if (is_pe_dense_embedding_) {
    ip_emb_pre_w_ = uploader.Add(weights.ip_emb_preproc_w);
    ip_emb_pre_b_ = uploader.Add(weights.ip_emb_preproc_b);
    ip_emb_ln_g_ = uploader.Add(weights.ip_emb_ln_gammas);
    ip_emb_ln_b_ = uploader.Add(weights.ip_emb_ln_betas);
    ip_emb_ffn_d1_w_ = uploader.Add(weights.ip_emb_ffn.dense1_w);
    ip_emb_ffn_d1_b_ = uploader.Add(weights.ip_emb_ffn.dense1_b);
    ip_emb_ffn_d2_w_ = uploader.Add(weights.ip_emb_ffn.dense2_w);
    ip_emb_ffn_d2_b_ = uploader.Add(weights.ip_emb_ffn.dense2_b);
    ip_emb_ffn_ln_g_ = uploader.Add(weights.ip_emb_ffn_ln_gammas);
    ip_emb_ffn_ln_b_ = uploader.Add(weights.ip_emb_ffn_ln_betas);
    embedding_dense_size_ =
        static_cast<int>(weights.ip_emb_preproc_b.size()) / 64;
    embedding_ffn_size_ = static_cast<int>(weights.ip_emb_ffn.dense2_b.size());
    embedding_ffn_dff_ = static_cast<int>(weights.ip_emb_ffn.dense1_b.size());
  } else {
    pos_encoding_host_.assign(&kPosEncoding[0][0],
                              &kPosEncoding[0][0] + 64 * kNumPosEncodingChannels);
    pos_encoding_ = uploader.Add(pos_encoding_host_);
    embedding_dense_size_ = 0;
  }

  if (has_gating_) {
    ip_mult_gate_ = uploader.Add(weights.ip_mult_gate);
    ip_add_gate_ = uploader.Add(weights.ip_add_gate);
  }

  // The preprocess compute shader: one PSO, compiled once.
  ComPtr<ID3DBlob> shader =
      CompileHlsl(kAttentionPreprocessShaderSource,
                  sizeof(kAttentionPreprocessShaderSource) - 1,
                  "attention_preprocess.hlsl", "AttentionPreprocess", fp16);
  // agora thread 19 RR2/P2 step S1: 0 SRVs, 3 UAVs (was 2/1) -- see
  // shaders/attention_preprocess.hlsl's comment. Root parameter indices are
  // unaffected (constants=0, in=1, encoding=2, out=3); only the TYPE at
  // indices 1-2 changes SRV->UAV, which shifts the HLSL registers (input
  // now u0, encoding now u1, output now u2). (Cherry-picked onto this
  // branch without the separate preprocess_fp16 flag of the downstream
  // tree; the network-wide fp16 flag is this revision's compile control.)
  preprocess_root_signature_ =
      CreateShaderRootSignature(ctx.device(), sizeof(PreprocessConstants) / 4,
                                0, 3);
  preprocess_pso_ =
      CreateComputePso(ctx.device(), preprocess_root_signature_.Get(),
                       shader.Get());

  const int num_encoders = static_cast<int>(weights.encoder.size());
  const float alpha = static_cast<float>(pow(2.0 * num_encoders, -0.25));
  DmlPtr smolgen_global;
  int smolgen_global_size = 0;
  DmlPtr smolgen_global_w_i8;
  DmlPtr smolgen_global_sb;
  int smolgen_global_k = 0;
  if (weights.has_smolgen) {
    constexpr size_t kSmolBiasRows = 64 * 64;
    const size_t table_elems = weights.smolgen_w.size();
    if (ctx.smolgen_transposed() && table_elems % kSmolBiasRows == 0) {
      // The generated-bias Gemm consumes the table as [gen, 4096]. Upload it
      // already transposed so the Gemm can run with TRANSFORM_NONE and read
      // each 4096-wide row contiguously instead of transposing on the fly.
      const size_t gen = table_elems / kSmolBiasRows;
      std::vector<float> transposed(table_elems);
      for (size_t j = 0; j < kSmolBiasRows; ++j) {
        for (size_t k = 0; k < gen; ++k) {
          transposed[k * kSmolBiasRows + j] =
              weights.smolgen_w[j * gen + k];
        }
      }
      smolgen_global = uploader.Add(transposed);
    } else {
      smolgen_global = uploader.Add(weights.smolgen_w);
    }
    smolgen_global_size = 64 * 64;
    // Dynamic-row INT8 table for the smolgen path: packed once here, shared
    // by every encoder block (the table is net-wide).
    if (!fp16 && ctx.dp4a_int8() && ctx.supports_sm64() && DxcAvailable() &&
        weights.has_smolgen_w_int8 && !weights.smolgen_w_i8.empty() &&
        !weights.smolgen_w_scales.empty() &&
        (weights.smolgen_w_i8.size() % kSmolBiasRows) == 0) {
      const size_t gen = weights.smolgen_w_i8.size() / kSmolBiasRows;
      if (gen > 0 && (gen % 32) == 0 &&
          weights.smolgen_w_scales.size() * gen ==
              weights.smolgen_w_i8.size()) {
        PackGemmDynRowInt8(weights.smolgen_w_i8, weights.smolgen_w_scales,
                           nullptr, kSmolBiasRows, gen, uploader,
                           &smolgen_global_w_i8, &smolgen_global_sb);
        smolgen_global_k = static_cast<int>(gen);
      }
    }
  }
  for (const auto& enc : weights.encoder) {
    encoder_weights_.emplace_back(new EncoderBlock<DataType>(
        enc, uploader, weights.encoder_head_count, embedding_op_size_, alpha,
        smolgen_global, smolgen_global_size, max_batch_size,
        activations.smolgen_activation, activations.ffn_activation,
        is_pe_dense_embedding_ ? 1e-3f : 1e-6f, kda_directions, ctx, fp16,
        smolgen_global_w_i8, smolgen_global_sb, smolgen_global_k));
  }
}

template <typename DataType>
void AttentionBody<DataType>::EnsureCompiled(int N, DmlExecScope& scope) {
  const uint32_t tokens = N * 64;
  const bool fuse_act = scope.ctx().fuse_act();
  const int input_size = kNumInputPlanes;
  const int body_input_c = is_pe_dense_embedding_
                               ? input_size + embedding_dense_size_
                               : input_size + kNumPosEncodingChannels;
  if (is_pe_dense_embedding_) {
    if (!pre_compiled_.count(N)) {
      GraphFactory<DataType> g(scope.ctx());
      auto x = g.Input({1, 1, static_cast<uint32_t>(N), 64 * 12});
      auto w = g.Weight(ip_emb_pre_w_,
                        {1, 1, static_cast<uint32_t>(64 * embedding_dense_size_),
                         64 * 12});
      auto b = g.WeightChannel(ip_emb_pre_b_, static_cast<uint32_t>(N),
                               static_cast<uint32_t>(64 * embedding_dense_size_));
      dml::Expression y = dml::Gemm(x, w, b,
                                    DML_MATRIX_TRANSFORM_NONE,
                                    DML_MATRIX_TRANSFORM_TRANSPOSE);
      pre_compiled_.emplace(
          N, g.Compile({y}, {(uint64_t)N * 64 * embedding_dense_size_ *
                                 sizeof(DataType)}));
    }
    if (!compiled_.count(N)) {
      GraphFactory<DataType> g(scope.ctx());
      auto x = g.Input({1, 1, tokens, static_cast<uint32_t>(body_input_c)});
      auto w = g.Weight(ip_emb_w_, {1, 1, static_cast<uint32_t>(embedding_op_size_),
                                    static_cast<uint32_t>(body_input_c)});
      auto b = g.WeightChannel(ip_emb_b_, tokens, static_cast<uint32_t>(embedding_op_size_));
      auto ln_g = g.WeightChannel(ip_emb_ln_g_, tokens, static_cast<uint32_t>(embedding_op_size_));
      auto ln_b = g.WeightChannel(ip_emb_ln_b_, tokens, static_cast<uint32_t>(embedding_op_size_));
      dml::Expression emb =
          dml::Gemm(x, w, dml::NullOpt, DML_MATRIX_TRANSFORM_NONE,
                    DML_MATRIX_TRANSFORM_TRANSPOSE);
      dml::Expression bias_b = b;
      // LayerNorm with the previous gemm's bias fused: activation is the
      // net's default (RELU/MISH), matching the SYCL embedding LN.
      dml::Expression pre_ln = LayerNormExpr<DataType>(emb, &bias_b, nullptr, ln_g, ln_b, 1.0f, 1e-3f,
          activations_.default_activation);
      if (has_gating_) {
        // ip_mult_gate/ip_add_gate are a [channels][64] matrix, not a
        // per-channel vector: BLAS reads ip_mult_gate[channel * 64 + square].
        // WeightChannel's {0, 0, 0, 1} strides map element (row, c) to offset
        // c, so every square got the same channel value -- the first C of
        // C * 64 weights -- and a real net's embedding came out 39% wrong
        // before any encoder ran. Viewing both operands as [N, 1, 64, C] and
        // striding the gate {0, 0, 1, 64} lands (n, s, c) on c * 64 + s, and
        // repeats the same gate for every position in the batch.
        //
        // No synthetic parity net populates these tensors, so has_gating_ was
        // false throughout the suite and this path never executed in a test.
        const uint32_t gate_c = static_cast<uint32_t>(embedding_op_size_);
        const uint32_t gate_n = static_cast<uint32_t>(N);
        auto mult = g.WeightStrided(ip_mult_gate_, {gate_n, 1, 64, gate_c},
                                    {0, 0, 1, 64});
        auto add = g.WeightStrided(ip_add_gate_, {gate_n, 1, 64, gate_c},
                                   {0, 0, 1, 64});
        auto gated = GraphFactory<DataType>::ReinterpretView(
                         pre_ln, {gate_n, 1, 64, gate_c}) * mult + add;
        pre_ln = GraphFactory<DataType>::ReinterpretView(
            gated, {1, 1, tokens, gate_c});
      }
      auto ffn1_w = g.Weight(
          ip_emb_ffn_d1_w_,
          {1, 1, static_cast<uint32_t>(embedding_ffn_dff_),
           static_cast<uint32_t>(embedding_op_size_)});
      auto ffn1_b = g.WeightChannel(ip_emb_ffn_d1_b_, tokens, static_cast<uint32_t>(embedding_ffn_dff_));
      auto f2w = g.Weight(
          ip_emb_ffn_d2_w_,
          {1, 1, static_cast<uint32_t>(embedding_op_size_),
           static_cast<uint32_t>(embedding_ffn_dff_)});
      auto ffn2_b = g.WeightChannel(ip_emb_ffn_d2_b_, tokens, static_cast<uint32_t>(embedding_op_size_));
      auto ffn_ln_g = g.WeightChannel(ip_emb_ffn_ln_g_, tokens, static_cast<uint32_t>(embedding_op_size_));
      auto ffn_ln_b = g.WeightChannel(ip_emb_ffn_ln_b_, tokens, static_cast<uint32_t>(embedding_op_size_));
      dml::Expression ffn1 = dml::Gemm(
          pre_ln, ffn1_w, ffn1_b, DML_MATRIX_TRANSFORM_NONE,
          DML_MATRIX_TRANSFORM_TRANSPOSE, 1.0f, 1.0f,
          fuse_act ? TryFusedActivation(activations_.ffn_activation, true)
                   : dml::FusedActivation::None());
      if (fuse_act) {
        ffn1 = ApplyRemainingActivation<DataType>(activations_.ffn_activation,
                                                  ffn1, true);
      } else {
        ffn1 = ActivationExpr<DataType>(activations_.ffn_activation, ffn1);
      }
      dml::Expression ffn2 =
          dml::Gemm(ffn1, f2w, dml::NullOpt, DML_MATRIX_TRANSFORM_NONE,
                    DML_MATRIX_TRANSFORM_TRANSPOSE);
      const float alpha =
          static_cast<float>(pow(2.0 * encoder_weights_.size(), -0.25));
      dml::Expression out = LayerNormExpr<DataType>(ffn2, &ffn2_b, &pre_ln, ffn_ln_g, ffn_ln_b, alpha, 1e-3f,
          ACTIVATION_NONE);
      compiled_.emplace(
          N, g.Compile({out}, {(uint64_t)tokens * embedding_op_size_ *
                                   sizeof(DataType)}));
    }
    // INT8 tail (ip_emb P3c): LN + FFN from the static-act GEMM output. The
    // GEMM already applied the embedding activation, so this LN uses NONE;
    // gating is unsupported on the INT8 path (the ctor keeps FP32 then).
    if (ip_emb_dp4a_ && !emb_tail_compiled_.count(N)) {
      GraphFactory<DataType> tg(scope.ctx());
      auto emb_in =
          tg.Input({1, 1, tokens, (uint32_t)embedding_op_size_});
      auto tb = tg.WeightChannel(ip_emb_b_, tokens,
                                 (uint32_t)embedding_op_size_);
      auto tln_g = tg.WeightChannel(ip_emb_ln_g_, tokens,
                                    (uint32_t)embedding_op_size_);
      auto tln_b = tg.WeightChannel(ip_emb_ln_b_, tokens,
                                    (uint32_t)embedding_op_size_);
      dml::Expression tpre = LayerNormExpr<DataType>(
          emb_in, &tb, nullptr, tln_g, tln_b, 1.0f, 1e-3f, ACTIVATION_NONE);
      auto tffn1_w = tg.Weight(
          ip_emb_ffn_d1_w_,
          {1, 1, static_cast<uint32_t>(embedding_ffn_dff_),
           static_cast<uint32_t>(embedding_op_size_)});
      auto tffn1_b = tg.WeightChannel(ip_emb_ffn_d1_b_, tokens,
                                      static_cast<uint32_t>(embedding_ffn_dff_));
      auto tf2w = tg.Weight(
          ip_emb_ffn_d2_w_,
          {1, 1, static_cast<uint32_t>(embedding_op_size_),
           static_cast<uint32_t>(embedding_ffn_dff_)});
      auto tffn2_b = tg.WeightChannel(ip_emb_ffn_d2_b_, tokens,
                                      static_cast<uint32_t>(embedding_op_size_));
      auto tffn_ln_g = tg.WeightChannel(ip_emb_ffn_ln_g_, tokens,
                                        static_cast<uint32_t>(embedding_op_size_));
      auto tffn_ln_b = tg.WeightChannel(ip_emb_ffn_ln_b_, tokens,
                                        static_cast<uint32_t>(embedding_op_size_));
      dml::Expression tffn1 = dml::Gemm(
          tpre, tffn1_w, tffn1_b, DML_MATRIX_TRANSFORM_NONE,
          DML_MATRIX_TRANSFORM_TRANSPOSE, 1.0f, 1.0f,
          fuse_act ? TryFusedActivation(activations_.ffn_activation, true)
                   : dml::FusedActivation::None());
      if (fuse_act) {
        tffn1 = ApplyRemainingActivation<DataType>(activations_.ffn_activation,
                                                   tffn1, true);
      } else {
        tffn1 = ActivationExpr<DataType>(activations_.ffn_activation, tffn1);
      }
      dml::Expression tffn2 =
          dml::Gemm(tffn1, tf2w, dml::NullOpt, DML_MATRIX_TRANSFORM_NONE,
                    DML_MATRIX_TRANSFORM_TRANSPOSE);
      const float talpha =
          static_cast<float>(pow(2.0 * encoder_weights_.size(), -0.25));
      dml::Expression tout = LayerNormExpr<DataType>(
          tffn2, &tffn2_b, &tpre, tffn_ln_g, tffn_ln_b, talpha, 1e-3f,
          ACTIVATION_NONE);
      emb_tail_compiled_.emplace(
          N, tg.Compile({tout}, {(uint64_t)tokens * embedding_op_size_ *
                                     sizeof(DataType)}));
    }
  } else {
    if (!compiled_.count(N)) {
      GraphFactory<DataType> g(scope.ctx());
      auto x = g.Input({1, 1, tokens, static_cast<uint32_t>(body_input_c)});
      auto w = g.Weight(ip_emb_w_, {1, 1, static_cast<uint32_t>(embedding_op_size_),
                                    static_cast<uint32_t>(body_input_c)});
      auto b = g.WeightChannel(ip_emb_b_, tokens, static_cast<uint32_t>(embedding_op_size_));
      dml::Expression g0 = dml::Gemm(
          x, w, b, DML_MATRIX_TRANSFORM_NONE, DML_MATRIX_TRANSFORM_TRANSPOSE,
          1.0f, 1.0f,
          fuse_act ? TryFusedActivation(activations_.default_activation, true)
                   : dml::FusedActivation::None());
      dml::Expression y =
          fuse_act
              ? ApplyRemainingActivation<DataType>(
                    activations_.default_activation, g0, true)
              : ActivationExpr<DataType>(activations_.default_activation, g0);
      if (has_gating_) {
        // ip_mult_gate/ip_add_gate are a [channels][64] matrix, not a
        // per-channel vector: BLAS reads ip_mult_gate[channel * 64 + square].
        // WeightChannel's {0, 0, 0, 1} strides map element (row, c) to offset
        // c, so every square got the same channel value -- the first C of
        // C * 64 weights -- and a real net's embedding came out 39% wrong
        // before any encoder ran. Viewing both operands as [N, 1, 64, C] and
        // striding the gate {0, 0, 1, 64} lands (n, s, c) on c * 64 + s, and
        // repeats the same gate for every position in the batch.
        //
        // No synthetic parity net populates these tensors, so has_gating_ was
        // false throughout the suite and this path never executed in a test.
        const uint32_t gate_c = static_cast<uint32_t>(embedding_op_size_);
        const uint32_t gate_n = static_cast<uint32_t>(N);
        auto mult = g.WeightStrided(ip_mult_gate_, {gate_n, 1, 64, gate_c},
                                    {0, 0, 1, 64});
        auto add = g.WeightStrided(ip_add_gate_, {gate_n, 1, 64, gate_c},
                                   {0, 0, 1, 64});
        auto gated = GraphFactory<DataType>::ReinterpretView(
                         y, {gate_n, 1, 64, gate_c}) * mult + add;
        y = GraphFactory<DataType>::ReinterpretView(
            gated, {1, 1, tokens, gate_c});
      }
      compiled_.emplace(
          N, g.Compile({y}, {(uint64_t)tokens * embedding_op_size_ *
                                 sizeof(DataType)}));
    }
  }
  for (const auto& enc : encoder_weights_) {
    enc->EnsureCompiled(N, scope);
  }
}

// #835 stage 7: the old process-global BodyDumps() registry is gone;
// stage_dump appends to the recording scope's owning network vector.

template <typename DataType>
void AttentionBody<DataType>::Eval(int N, DmlPtr output, DmlPtr input,
                                   DmlPtr input2, DmlPtr scratch,
                                   size_t scratch_size, DmlExecScope& scope) {
  ID3D12GraphicsCommandList* list = scope.list();
  DmlPtr buffer1 = input2;
  DmlPtr buffer2 = input2 + AlignUp(scratch_size / 2);
  // The fused LayerNorms need two [tokens, C] temporaries that outlive the
  // graph dispatches around them. They live in the scratch arena's second
  // half, which nothing else uses: every Eval is handed `scratch` with
  // `scratch_size` bytes, and the arena is allocated at twice that (see
  // network_directml.cc, where scratch_elems is held to >= 2 * emb).
  DmlPtr ln_scratch = scratch + AlignUp(scratch_size);
  const uint32_t tokens = N * 64;
  const int input_size = kNumInputPlanes;

  auto record_preprocess = [&](uint32_t mode, uint32_t encoding_size,
                               uint32_t total_channels,
                               uint32_t enc_batch_stride, DmlPtr in,
                               DmlPtr encoding, DmlPtr out,
                               uint32_t sq109 = 0, uint32_t pad_extra = 0) {
    PreprocessConstants constants{};
    constants.mode = mode;
    constants.input_size = input_size;
    constants.encoding_size = encoding_size;
    constants.total_channels = total_channels;
    constants.enc_batch_stride = enc_batch_stride;
    constants.pad0 = sq109;
    constants.pad1 = pad_extra;
    list->SetComputeRootSignature(preprocess_root_signature_.Get());
    list->SetPipelineState(preprocess_pso_.Get());
    list->SetComputeRoot32BitConstants(0, sizeof(PreprocessConstants) / 4,
                                       &constants, 0);
    // agora thread 19 RR2/P2 step S1: UAV binds at the same root indices
    // (1,2), matching the root signature change above.
    list->SetComputeRootUnorderedAccessView(1, in.GpuVA());
    // Mode 2 never reads the encoding buffer; bind a valid address anyway (a
    // null DmlPtr's GpuVA() would dereference null -- PE_DENSE nets have no
    // positional-encoding table uploaded).
    const DmlPtr encoding_slot =
        encoding ? encoding : in;
    list->SetComputeRootUnorderedAccessView(2, encoding_slot.GpuVA());
    list->SetComputeRootUnorderedAccessView(3, out.GpuVA());
    const UINT groups =
        mode == 2 ? static_cast<UINT>(N * 64) : static_cast<UINT>(N * 64);
    list->Dispatch(groups, 1, 1);
    D3D12_RESOURCE_BARRIER barrier = {};
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    list->ResourceBarrier(1, &barrier);
  };

  const int body_input_c = is_pe_dense_embedding_
                               ? input_size + embedding_dense_size_
                               : input_size + kNumPosEncodingChannels;

  if (!is_pe_dense_embedding_) {
    record_preprocess(0, kNumPosEncodingChannels,
                      input_size + kNumPosEncodingChannels, 0, input,
                      pos_encoding_, scratch);

    DispatchOp<DataType>(scope,
                         RequireCompiled(compiled_, N, "attention-body embedding"),
                         scratch, buffer2, buffer2, {output});
  } else {
    // PE_DENSE: pos_info slice gemm, concat, embedding gemm + LN, gating,
    // embedding FFN, LN -- one graph per N, with the preprocess kernels in
    // between (the concat kernel needs the gemm output).
    DmlPtr pos_info = scratch;  // [N, 64*12]
    DmlPtr pre_out = buffer1;   // [N, 64*dense]
    DmlPtr nhwc = scratch;      // reused: [N, 64, 112+dense]
    record_preprocess(2, 12, 768, 0, input, pos_encoding_, pos_info);

    DispatchOp<DataType>(scope,
                         RequireCompiled(pre_compiled_, N, "PE_DENSE pre-gemm"),
                         pos_info, buffer2, buffer2, {pre_out});

    if (ip_emb_dp4a_) {
      // PE_DENSE INT8 (ip_emb P3c): preprocess with SQ109 plane-109 /100 and
      // K padding, static-uint8 quantize, static-act GEMM (embedding act),
      // then the LN+FFN tail graph. nhwc/emb live in the scratch first half;
      // the quant buffer reuses buffer1 (pre_out is dead after the concat).
      const uint32_t padK = static_cast<uint32_t>(ip_emb_k_);
      record_preprocess(1, static_cast<uint32_t>(embedding_dense_size_),
                        static_cast<uint32_t>(body_input_c),
                        static_cast<uint32_t>(64 * embedding_dense_size_), input,
                        pre_out, nhwc, ip_emb_sq109_ ? 1u : 0u,
                        static_cast<uint32_t>(ip_emb_pad_extra_));
      DmlPtr q = buffer1;
      DmlPtr emb =
          nhwc + AlignUp((uint64_t)tokens * padK * sizeof(DataType));
      dp4a_gemm_->RecordQuantize(scope.list(), tokens, padK, nhwc, q,
                                 ip_emb_inv_scale_, ip_emb_zp_);
      dp4a_gemm_->RecordGemmStaticActFp32(
          scope.list(), tokens, static_cast<uint32_t>(embedding_op_size_),
          padK, q, ip_emb_w_i8_, ip_emb_sb_, emb);
      ProfileStage("emb_int8", scope);
      DispatchOp<DataType>(
          scope,
          RequireCompiled(emb_tail_compiled_, N, "PE_DENSE emb tail"), emb,
          buffer2, buffer2, {output});
    } else {
      record_preprocess(1, static_cast<uint32_t>(embedding_dense_size_),
                        static_cast<uint32_t>(body_input_c),
                        static_cast<uint32_t>(64 * embedding_dense_size_), input,
                        pre_out, nhwc);

      DispatchOp<DataType>(scope,
                           RequireCompiled(compiled_, N, "PE_DENSE embedding"),
                           nhwc, buffer2, buffer2, {output});
    }
  }
  ProfileStage("embedding", scope);

  auto stage_dump = [&](const std::string& stage, DmlPtr src) {
    if (!getenv("LC0_DUMP_BODY")) return;
    const uint64_t bytes = 64 * 1024 * sizeof(float);
    BodyDump d;
    d.stage = stage;
    d.bytes = bytes;
    d.readback = detail::CreateBuffer(scope.ctx().device(), bytes,
                                      D3D12_HEAP_TYPE_READBACK,
                                      D3D12_RESOURCE_STATE_COPY_DEST);
    D3D12_RESOURCE_BARRIER b = {};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = src.res;
    b.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    b.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
    list->ResourceBarrier(1, &b);
    list->CopyBufferRegion(d.readback.Get(), 0, src.res, src.offset, bytes);
    b.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
    b.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    list->ResourceBarrier(1, &b);
    if (scope.body_dumps) scope.body_dumps->push_back(std::move(d));
  };

  stage_dump("emb", output);
  int dump_index = 0;
  for (const auto& enc : encoder_weights_) {
    enc->Eval(N, output, scratch, buffer1, buffer2, ln_scratch, scope);
    stage_dump("enc" + std::to_string(dump_index++), output);
  }
}

#if DML_TARGET_VERSION >= 0x6300
namespace {

// MULTIHEAD_ATTENTION1 takes one stacked [batch, seq, heads, 3, head_dim]
// tensor and writes [batch, seq, heads*head_dim]; the output desc and the
// input descs must outlive CreateOperatorNode because the operator desc only
// stores pointers into them.
dml::Expression MultiHeadAttention1Expr(
    dml::Expression stacked_qkv, dml::Optional<dml::Expression> rel_pos_bias,
    uint32_t batch, uint32_t seq_len, uint32_t heads, uint32_t head_dim,
    float scale) {
  dml::TensorDesc qkv_desc = stacked_qkv.Impl()->GetOutputDesc();
  dml::TensorDesc rel_bias_desc;
  const bool has_rel_bias = static_cast<bool>(rel_pos_bias);
  if (has_rel_bias) {
    rel_bias_desc = rel_pos_bias->Impl()->GetOutputDesc();
  }
  dml::TensorDesc out_desc(DML_TENSOR_DATA_TYPE_FLOAT32,
                           {batch, seq_len, heads * head_dim});

  DML_MULTIHEAD_ATTENTION1_OPERATOR_DESC desc = {};
  desc.StackedQueryKeyValueTensor = qkv_desc.AsPtr<DML_TENSOR_DESC>();
  desc.RelativePositionBiasTensor =
      has_rel_bias ? rel_bias_desc.AsPtr<DML_TENSOR_DESC>() : nullptr;
  desc.OutputTensor = out_desc.AsPtr<DML_TENSOR_DESC>();
  desc.Scale = scale;
  desc.MaskFilterValue = 0.0f;
  desc.QueryHeadCount = heads;
  desc.KeyValueHeadCount = heads;
  desc.MaskType = DML_MULTIHEAD_ATTENTION_MASK_TYPE_NONE;

  // Input order matches DML_MULTIHEAD_ATTENTION1_OPERATOR_DESC:
  // Query, Key, Value, StackedQueryKey, StackedKeyValue,
  // StackedQueryKeyValue, Bias, Mask, RelativePositionBias, PastKey,
  // PastValue, PastSequenceLengths.
  dml::detail::NodeOutput* const inputs[12] = {
      nullptr, nullptr, nullptr,
      nullptr, nullptr, stacked_qkv.Impl(),
      nullptr, nullptr, has_rel_bias ? rel_pos_bias->Impl() : nullptr,
      nullptr, nullptr, nullptr};
  auto* builder = stacked_qkv.Impl()->GetGraphBuilder();
  auto node = builder->CreateOperatorNode(DML_OPERATOR_MULTIHEAD_ATTENTION1,
                                          &desc, inputs);
  return builder->CreateNodeOutput(node, 0, std::move(out_desc));
}

}  // namespace
#endif  // DML_TARGET_VERSION >= 0x6300

// ===========================================================================
// EncoderBlock (MHA + KDA)
// ===========================================================================

template <typename DataType>
EncoderBlock<DataType>::EncoderBlock(
    const MultiHeadWeights::EncoderLayer& cpu_weights,
    DmlWeightUploader& uploader, int heads, int size, float alpha,
    DmlPtr smolgen_global, int smolgen_global_size, int max_batch_size,
    ActivationFunction smolgen_act, ActivationFunction ffn_act,
    float default_eps, const std::vector<int>& kda_directions,
    DmlDeviceContext& ctx, bool fp16, DmlPtr smolgen_global_w_i8,
    DmlPtr smolgen_global_sb, int smolgen_global_k)
    : smolgen_global_w_i8_(smolgen_global_w_i8),
      smolgen_global_sb_(smolgen_global_sb),
      smolgen_global_k_(smolgen_global_k),
      embedding_op_size_(size),
      encoder_heads_(heads),
      alpha_(alpha),
      default_eps_(default_eps),
      has_smolgen_(cpu_weights.mha.has_smolgen && !cpu_weights.is_kda),
      smolgen_activation_(smolgen_act),
      ffn_activation_(ffn_act),
      max_batch_size_(max_batch_size),
      ctx_(ctx),
      fp16_(fp16) {
  const auto& mha = cpu_weights.mha;
  const auto& ffn = cpu_weights.ffn;
  const auto& kda = cpu_weights.kda;
  is_kda_ = cpu_weights.is_kda;

  ffn_dense1_size_ = static_cast<int>(ffn.dense1_w.size()) / size;
  mha_q_size_ = size > 0 && !mha.q_w.empty()
                    ? static_cast<int>(mha.q_w.size()) / size
                    : 0;

  if (!is_kda_ && !mha.q_w.empty()) {
    std::vector<float> qkv_w;
    qkv_w.reserve(mha.q_w.size() + mha.k_w.size() + mha.v_w.size());
    if (ctx.fused_mha()) {
      // Zero-copy stack for MULTIHEAD_ATTENTION1: the GEMM output columns
      // must already be [H, 3, D] so the dense [N*64, 3*d_model] buffer is
      // bit-identical to [N, 64, H, 3, D]. Row order per head: Q, K, V.
      if (encoder_heads_ <= 0 || mha_q_size_ <= 0 ||
          mha_q_size_ % encoder_heads_ != 0) {
        throw Exception(
            "directml backend: fused_mha=true needs valid MHA head geometry.");
      }
      if (mha.k_w.size() != mha.q_w.size() ||
          mha.v_w.size() != mha.q_w.size()) {
        throw Exception(
            "directml backend: fused_mha=true needs equal Q/K/V weight sizes.");
      }
      const int heads = encoder_heads_;
      const int head_dim = mha_q_size_ / heads;
      const size_t row = static_cast<size_t>(size);
      for (int h = 0; h < heads; ++h) {
        const size_t begin = static_cast<size_t>(h) * head_dim * row;
        const size_t end = static_cast<size_t>(h + 1) * head_dim * row;
        qkv_w.insert(qkv_w.end(), mha.q_w.data() + begin, mha.q_w.data() + end);
        qkv_w.insert(qkv_w.end(), mha.k_w.data() + begin, mha.k_w.data() + end);
        qkv_w.insert(qkv_w.end(), mha.v_w.data() + begin, mha.v_w.data() + end);
      }
    } else {
      qkv_w.insert(qkv_w.end(), mha.q_w.begin(), mha.q_w.end());
      qkv_w.insert(qkv_w.end(), mha.k_w.begin(), mha.k_w.end());
      qkv_w.insert(qkv_w.end(), mha.v_w.begin(), mha.v_w.end());
    }
    mha_qkv_w_ = uploader.Add(qkv_w);

    if (!mha.q_b.empty()) {
      std::vector<float> qkv_b;
      qkv_b.reserve(mha.q_b.size() + mha.k_b.size() + mha.v_b.size());
      if (ctx.fused_mha()) {
        if (mha.k_b.size() != mha.q_b.size() ||
            mha.v_b.size() != mha.q_b.size()) {
          throw Exception(
              "directml backend: fused_mha=true needs equal Q/K/V bias sizes.");
        }
        const int heads = encoder_heads_;
        const int head_dim = mha_q_size_ / heads;
        for (int h = 0; h < heads; ++h) {
          const size_t begin = static_cast<size_t>(h) * head_dim;
          const size_t end = static_cast<size_t>(h + 1) * head_dim;
          qkv_b.insert(qkv_b.end(), mha.q_b.data() + begin,
                       mha.q_b.data() + end);
          qkv_b.insert(qkv_b.end(), mha.k_b.data() + begin,
                       mha.k_b.data() + end);
          qkv_b.insert(qkv_b.end(), mha.v_b.data() + begin,
                       mha.v_b.data() + end);
        }
      } else {
        qkv_b.insert(qkv_b.end(), mha.q_b.begin(), mha.q_b.end());
        qkv_b.insert(qkv_b.end(), mha.k_b.begin(), mha.k_b.end());
        qkv_b.insert(qkv_b.end(), mha.v_b.begin(), mha.v_b.end());
      }
      mha_qkv_b_ = uploader.Add(qkv_b);
    }
  }
  mha_dense_w_ = uploader.Add(mha.dense_w);
  mha_dense_b_ = uploader.Add(mha.dense_b);
  ln1_gammas_ = uploader.Add(cpu_weights.ln1_gammas);
  ln1_betas_ = uploader.Add(cpu_weights.ln1_betas);
  ffn_dense1_w_ = uploader.Add(ffn.dense1_w);
  ffn_dense1_b_ = uploader.Add(ffn.dense1_b);
  ffn_dense2_w_ = uploader.Add(ffn.dense2_w);
  ffn_dense2_b_ = uploader.Add(ffn.dense2_b);
  ln2_gammas_ = uploader.Add(cpu_weights.ln2_gammas);
  ln2_betas_ = uploader.Add(cpu_weights.ln2_betas);

  if (has_smolgen_) {
    const auto& smol = mha.smolgen;
    smol_compress_ = uploader.Add(smol.compress);
    smol_dense1_w_ = uploader.Add(smol.dense1_w);
    smol_dense1_b_ = uploader.Add(smol.dense1_b);
    smol_dense2_w_ = uploader.Add(smol.dense2_w);
    smol_dense2_b_ = uploader.Add(smol.dense2_b);
    smol_ln1_gammas_ = uploader.Add(smol.ln1_gammas);
    smol_ln1_betas_ = uploader.Add(smol.ln1_betas);
    smol_ln2_gammas_ = uploader.Add(smol.ln2_gammas);
    smol_ln2_betas_ = uploader.Add(smol.ln2_betas);
    smolgen_global_ = smolgen_global;
    smolgen_global_size_ = smolgen_global_size;
    smol_compress_size_ = static_cast<int>(smol.compress.size()) / size;
    smol_dense_1_size_ = static_cast<int>(smol.dense1_b.size());
    smol_dense_2_size_ = static_cast<int>(smol.dense2_b.size());
  }

  if (is_kda_) {
    const size_t q_w_size = kda.q_w.size();
    const size_t k_w_size = kda.k_w.size();
    const size_t v_w_size = kda.v_w.size();
    if (q_w_size > 0 && k_w_size > 0 && v_w_size > 0) {
      std::vector<float> qkv_w;
      qkv_w.reserve(q_w_size + k_w_size + v_w_size);
      qkv_w.insert(qkv_w.end(), kda.q_w.begin(), kda.q_w.end());
      qkv_w.insert(qkv_w.end(), kda.k_w.begin(), kda.k_w.end());
      qkv_w.insert(qkv_w.end(), kda.v_w.begin(), kda.v_w.end());
      kda_qkv_w_ = uploader.Add(qkv_w);

      std::vector<float> qkv_b;
      qkv_b.reserve(kda.q_b.size() + kda.k_b.size() + kda.v_b.size());
      qkv_b.insert(qkv_b.end(), kda.q_b.begin(), kda.q_b.end());
      qkv_b.insert(qkv_b.end(), kda.k_b.begin(), kda.k_b.end());
      qkv_b.insert(qkv_b.end(), kda.v_b.begin(), kda.v_b.end());
      kda_qkv_b_ = uploader.Add(qkv_b);
    } else {
      kda_q_w_ = uploader.Add(kda.q_w);
      kda_q_b_ = uploader.Add(kda.q_b);
      kda_k_w_ = uploader.Add(kda.k_w);
      kda_k_b_ = uploader.Add(kda.k_b);
      kda_v_w_ = uploader.Add(kda.v_w);
      kda_v_b_ = uploader.Add(kda.v_b);
    }
    const size_t gr = kda.gate_rank;
    const size_t KD = kda.key_dim * encoder_heads_;
    const size_t VD = kda.value_dim * encoder_heads_;
    const size_t emb = embedding_op_size_;

    kda_decay_a_w_ = uploader.Add(kda.decay_a_w);
    kda_decay_a_b_ = uploader.Add(kda.decay_a_b);
    kda_decay_b_w_ = uploader.Add(kda.decay_b_w);
    kda_decay_b_b_ = uploader.Add(kda.decay_b_b);

    if (!kda.decay_a_w.empty() && !kda.decay_b_w.empty() &&
        kda.decay_a_w.size() == gr * emb &&
        kda.decay_b_w.size() == KD * gr) {
      std::vector<float> decay_w(KD * emb, 0.0f);
      for (size_t k = 0; k < KD; ++k) {
        for (size_t r = 0; r < gr; ++r) {
          const double bw = kda.decay_b_w[k * gr + r];
          for (size_t m = 0; m < emb; ++m) {
            decay_w[k * emb + m] +=
                static_cast<float>(bw * kda.decay_a_w[r * emb + m]);
          }
        }
      }
      kda_decay_w_ = uploader.Add(decay_w);

      std::vector<float> decay_b(KD, 0.0f);
      for (size_t k = 0; k < KD; ++k) {
        double sum = !kda.decay_b_b.empty() ? kda.decay_b_b[k] : 0.0;
        if (!kda.decay_a_b.empty()) {
          for (size_t r = 0; r < gr; ++r) {
            sum += static_cast<double>(kda.decay_b_w[k * gr + r]) *
                   static_cast<double>(kda.decay_a_b[r]);
          }
        }
        decay_b[k] = static_cast<float>(sum);
      }
      kda_decay_b_ = uploader.Add(decay_b);
    }

    kda_beta_w_ = uploader.Add(kda.beta_w);
    kda_beta_b_ = uploader.Add(kda.beta_b);
    kda_a_log_ = uploader.Add(kda.a_log);
    kda_dt_bias_ = uploader.Add(kda.dt_bias);

    kda_gate_a_w_ = uploader.Add(kda.gate_a_w);
    kda_gate_a_b_ = uploader.Add(kda.gate_a_b);
    kda_gate_b_w_ = uploader.Add(kda.gate_b_w);
    kda_gate_b_b_ = uploader.Add(kda.gate_b_b);

    if (kda.output_gate && !kda.gate_a_w.empty() && !kda.gate_b_w.empty() &&
        kda.gate_a_w.size() == gr * emb &&
        kda.gate_b_w.size() == VD * gr) {
      std::vector<float> gate_w(VD * emb, 0.0f);
      for (size_t v = 0; v < VD; ++v) {
        for (size_t r = 0; r < gr; ++r) {
          const double bw = kda.gate_b_w[v * gr + r];
          for (size_t m = 0; m < emb; ++m) {
            gate_w[v * emb + m] +=
                static_cast<float>(bw * kda.gate_a_w[r * emb + m]);
          }
        }
      }
      kda_gate_w_ = uploader.Add(gate_w);

      std::vector<float> gate_b(VD, 0.0f);
      for (size_t v = 0; v < VD; ++v) {
        double sum = !kda.gate_b_b.empty() ? kda.gate_b_b[v] : 0.0;
        if (!kda.gate_a_b.empty()) {
          for (size_t r = 0; r < gr; ++r) {
            sum += static_cast<double>(kda.gate_b_w[v * gr + r]) *
                   static_cast<double>(kda.gate_a_b[r]);
          }
        }
        gate_b[v] = static_cast<float>(sum);
      }
      kda_gate_b_ = uploader.Add(gate_b);
    }
    kda_out_norm_gammas_ = uploader.Add(kda.out_norm_gammas);
    kda_dense_w_ = uploader.Add(kda.dense_w);
    kda_dense_b_ = uploader.Add(kda.dense_b);
    kda_local_conv_w_ = uploader.Add(kda.local_conv_w);
    kda_local_conv_b_ = uploader.Add(kda.local_conv_b);

    kda_key_dim_ = kda.key_dim;
    kda_value_dim_ = kda.value_dim;
    kda_gate_rank_ = kda.gate_rank;
    kda_rms_norm_epsilon_ = kda.rms_norm_epsilon;
    kda_output_gate_ = kda.output_gate;
    kda_output_rms_norm_ = kda.output_rms_norm;
    kda_local_conv_ = kda.local_conv;
    kda_qkv_silu_ = kda.qkv_silu;
    kda_direction_count_ = std::min<int>(16, (int)kda_directions.size());
    for (int i = 0; i < 16; ++i) {
      kda_directions_[i] = i < kda_direction_count_
                               ? kda_directions[i]
                               : kda_directions_[std::max(0, i - 1)];
    }
    // The traversal order, uploaded from neural/kda_directions.h so the GPU
    // never carries a transcribed copy. 16 x 64 uint32 = 4KB.
    {
      std::vector<uint32_t> order(16 * 64);
      for (int d = 0; d < 16; ++d) {
        for (int t = 0; t < 64; ++t) {
          order[d * 64 + t] = static_cast<uint32_t>(kKdaDirectionOrder[d][t]);
        }
      }
      kda_direction_order_ =
          uploader.AddRaw(order.data(), order.size() * sizeof(uint32_t));
    }
    kda_recurrence_ = std::make_unique<KdaRecurrenceLayer>(
        ctx.device(), fp16, kda_key_dim_, kda_value_dim_);
    kda_rms_gate_layer_ =
        std::make_unique<KdaRmsGateLayer>(ctx.device(), fp16);
    if (kda_local_conv_) {
      kda_local_conv_layer_ =
          std::make_unique<KdaLocalConvLayer>(ctx.device(), fp16);
    }
  } else {
    // MHA head transpose (see mha_transpose.hlsl). Always fp32 now (agora
    // thread 19 #488-#493): the shader's in_buf/out_buf share one INPUT_TYPE
    // macro, so both sides of every dispatch must agree, and mha_qkv_compiled_
    // /mha_attn_compiled_ now feed/consume genuine float32 buffers -- mirrors
    // kda_recurrence_'s existing unconditional /*fp16=*/false a few lines up.
    // A no-op for fp32 networks (fp16 is already false there). The fused
    // MULTIHEAD_ATTENTION1 path consumes the stacked QKV buffer directly, so
    // it needs no transpose passes at all.
    if (!ctx.fused_mha()) {
      mha_transpose_ = std::make_unique<MhaTransposeLayer>(ctx.device(), false);
      // Exact SLM-resident FlashAttention (see flash_attn.hlsl). Always fp32
      // like the transpose above: its qkv/bias/merged buffers are genuine
      // float32 in both fp32 and fp16 networks, and its HLSL is type-agnostic
      // (raw byte-address buffers). Built whenever the unfused path is, so
      // the flash_attn backend opt can select it without recompilation.
      // Out-of-range head dims keep the DML path (flash_attn_ stays null).
      if (encoder_heads_ > 0 && mha_q_size_ > 0 &&
          mha_q_size_ % encoder_heads_ == 0) {
        const uint32_t head_dim =
            static_cast<uint32_t>(mha_q_size_ / encoder_heads_);
        if (ctx.flash_attn() && head_dim >= 1u && head_dim <= 64u) {
          flash_attn_ =
              std::make_unique<FlashAttnLayer>(ctx.device(), false, head_dim);
        }
        if (!fp16_ && ctx.int8_flash_attn() && ctx.supports_sm64() &&
            ctx.wave_lane_count_min() >= 16u && head_dim == 32u) {
          int8_flash_attn_ =
              std::make_unique<Int8FlashAttnLayer>(ctx.device());
        }
      }
    }

    const bool ffn_act_supported =
        (ffn_activation_ == ACTIVATION_RELU_2 ||
         ffn_activation_ == ACTIVATION_RELU ||
         ffn_activation_ == ACTIVATION_MISH ||
         ffn_activation_ == ACTIVATION_SWISH ||
         ffn_activation_ == ACTIVATION_NONE);
    if (!fp16_ && ctx_.dp4a_int8() && ctx_.supports_sm64() && DxcAvailable() &&
        mha.has_int8 && ffn.has_int8 &&
        ffn_act_supported && embedding_op_size_ > 0 &&
        (embedding_op_size_ % 32 == 0) && mha_q_size_ > 0 &&
        (mha_q_size_ % 32 == 0) && ffn_dense1_size_ > 0 &&
        (ffn_dense1_size_ % 32 == 0) &&
        mha.q_w_scales.size() == static_cast<size_t>(mha_q_size_) &&
        mha.k_w_scales.size() == static_cast<size_t>(mha_q_size_) &&
        mha.v_w_scales.size() == static_cast<size_t>(mha_q_size_) &&
        mha.dense_w_scales.size() == static_cast<size_t>(embedding_op_size_) &&
        ffn.dense1_w_scales.size() == static_cast<size_t>(ffn_dense1_size_) &&
        ffn.dense2_w_scales.size() == static_cast<size_t>(embedding_op_size_)) {
      auto pack_gemm = [&](const std::vector<int8_t>& w_i8,
                           const std::vector<float>& w_scales,
                           const std::vector<float>* bias, size_t N_out,
                           size_t K, float act_scale, uint8_t act_zp,
                           DmlPtr* out_w, DmlPtr* out_sb) {
        const size_t K4 = K / 4;
        std::vector<uint32_t> packed(K4 * N_out);
        std::vector<float> sb(N_out * 2);
        for (size_t n = 0; n < N_out; ++n) {
          int64_t sum_w = 0;
          const int8_t* row = w_i8.data() + n * K;
          for (size_t k4 = 0; k4 < K4; ++k4) {
            const int8_t b0 = row[k4 * 4 + 0];
            const int8_t b1 = row[k4 * 4 + 1];
            const int8_t b2 = row[k4 * 4 + 2];
            const int8_t b3 = row[k4 * 4 + 3];
            sum_w += b0 + b1 + b2 + b3;
            packed[k4 * N_out + n] =
                (static_cast<uint32_t>(static_cast<uint8_t>(b0))) |
                (static_cast<uint32_t>(static_cast<uint8_t>(b1)) << 8) |
                (static_cast<uint32_t>(static_cast<uint8_t>(b2)) << 16) |
                (static_cast<uint32_t>(static_cast<uint8_t>(b3)) << 24);
          }
          const double comb = static_cast<double>(act_scale) *
                              static_cast<double>(w_scales[n]);
          const double b_val = (bias != nullptr && n < bias->size())
                                   ? static_cast<double>((*bias)[n])
                                   : 0.0;
          const double corr = comb * (128.0 - static_cast<double>(act_zp)) *
                              static_cast<double>(sum_w);
          sb[2 * n + 0] = static_cast<float>(comb);
          sb[2 * n + 1] = static_cast<float>(b_val + corr);
        }
        *out_w =
            uploader.AddRaw(packed.data(), packed.size() * sizeof(uint32_t));
        *out_sb = uploader.AddRaw(sb.data(), sb.size() * sizeof(float));
      };

      // Assemble QKV int8 weights, scales, and biases in the exact same order
      // as the FP32 mha_qkv_w_ upload (interleaved [H,3,D] for fused_mha,
      // stacked [Q,K,V] otherwise).
      std::vector<int8_t> qkv_i8;
      std::vector<float> qkv_sc;
      std::vector<float> qkv_b;
      qkv_i8.reserve(mha.q_w_i8.size() * 3);
      qkv_sc.reserve(mha.q_w_scales.size() * 3);
      const bool has_qkv_b = !mha.q_b.empty();
      if (has_qkv_b) qkv_b.reserve(mha.q_b.size() * 3);
      if (ctx.fused_mha()) {
        const int heads = encoder_heads_;
        const int head_dim = mha_q_size_ / heads;
        const size_t row = static_cast<size_t>(size);
        for (int h = 0; h < heads; ++h) {
          const size_t wb = static_cast<size_t>(h) * head_dim * row;
          const size_t we = static_cast<size_t>(h + 1) * head_dim * row;
          qkv_i8.insert(qkv_i8.end(), mha.q_w_i8.data() + wb,
                        mha.q_w_i8.data() + we);
          qkv_i8.insert(qkv_i8.end(), mha.k_w_i8.data() + wb,
                        mha.k_w_i8.data() + we);
          qkv_i8.insert(qkv_i8.end(), mha.v_w_i8.data() + wb,
                        mha.v_w_i8.data() + we);
          const size_t sb = static_cast<size_t>(h) * head_dim;
          const size_t se = static_cast<size_t>(h + 1) * head_dim;
          qkv_sc.insert(qkv_sc.end(), mha.q_w_scales.data() + sb,
                        mha.q_w_scales.data() + se);
          qkv_sc.insert(qkv_sc.end(), mha.k_w_scales.data() + sb,
                        mha.k_w_scales.data() + se);
          qkv_sc.insert(qkv_sc.end(), mha.v_w_scales.data() + sb,
                        mha.v_w_scales.data() + se);
          if (has_qkv_b) {
            qkv_b.insert(qkv_b.end(), mha.q_b.data() + sb,
                         mha.q_b.data() + se);
            qkv_b.insert(qkv_b.end(), mha.k_b.data() + sb,
                         mha.k_b.data() + se);
            qkv_b.insert(qkv_b.end(), mha.v_b.data() + sb,
                         mha.v_b.data() + se);
          }
        }
      } else {
        qkv_i8.insert(qkv_i8.end(), mha.q_w_i8.begin(), mha.q_w_i8.end());
        qkv_i8.insert(qkv_i8.end(), mha.k_w_i8.begin(), mha.k_w_i8.end());
        qkv_i8.insert(qkv_i8.end(), mha.v_w_i8.begin(), mha.v_w_i8.end());
        qkv_sc.insert(qkv_sc.end(), mha.q_w_scales.begin(),
                      mha.q_w_scales.end());
        qkv_sc.insert(qkv_sc.end(), mha.k_w_scales.begin(),
                      mha.k_w_scales.end());
        qkv_sc.insert(qkv_sc.end(), mha.v_w_scales.begin(),
                      mha.v_w_scales.end());
        if (has_qkv_b) {
          qkv_b.insert(qkv_b.end(), mha.q_b.begin(), mha.q_b.end());
          qkv_b.insert(qkv_b.end(), mha.k_b.begin(), mha.k_b.end());
          qkv_b.insert(qkv_b.end(), mha.v_b.begin(), mha.v_b.end());
        }
      }

      pack_gemm(qkv_i8, qkv_sc, has_qkv_b ? &qkv_b : nullptr,
                static_cast<size_t>(3 * mha_q_size_),
                static_cast<size_t>(embedding_op_size_), mha.qkv_act_scale,
                mha.qkv_act_zp, &dp4a_qkv_w_, &dp4a_qkv_sb_);
      // MHA dense_b and FFN dense2_b are added by the subsequent fused
      // LayerNorm, so their GEMMs carry zero explicit bias (only zp fold).
      pack_gemm(mha.dense_w_i8, mha.dense_w_scales, nullptr,
                static_cast<size_t>(embedding_op_size_),
                static_cast<size_t>(mha_q_size_), mha.dense_act_scale,
                mha.dense_act_zp, &dp4a_dense_w_, &dp4a_dense_sb_);
      pack_gemm(ffn.dense1_w_i8, ffn.dense1_w_scales, &ffn.dense1_b,
                static_cast<size_t>(ffn_dense1_size_),
                static_cast<size_t>(embedding_op_size_), ffn.dense1_act_scale,
                ffn.dense1_act_zp, &dp4a_ffn1_w_, &dp4a_ffn1_sb_);
      pack_gemm(ffn.dense2_w_i8, ffn.dense2_w_scales, nullptr,
                static_cast<size_t>(embedding_op_size_),
                static_cast<size_t>(ffn_dense1_size_), ffn.dense2_act_scale,
                ffn.dense2_act_zp, &dp4a_ffn2_w_, &dp4a_ffn2_sb_);

      dp4a_qkv_inv_scale_ = 1.0f / mha.qkv_act_scale;
      dp4a_qkv_zp_ = mha.qkv_act_zp;
      dp4a_dense_inv_scale_ = 1.0f / mha.dense_act_scale;
      dp4a_dense_zp_ = mha.dense_act_zp;
      dp4a_ffn1_inv_scale_ = 1.0f / ffn.dense1_act_scale;
      dp4a_ffn1_zp_ = ffn.dense1_act_zp;
      dp4a_ffn2_inv_scale_ = 1.0f / ffn.dense2_act_scale;
      dp4a_ffn2_zp_ = ffn.dense2_act_zp;

      dp4a_gemm_ =
          std::make_unique<Dp4aGemmLayer>(ctx.device(), ffn_activation_);
      dp4a_int8_ = true;
    }
  }
  // Dynamic-row INT8 smolgen MLP (QCALv2 smolgen sites): all four GEMMs run
  // on Dp4aGemmLayer with runtime per-row scales. Independent of the static
  // MHA/FFN path above (which stays FP32 when its sites are absent).
  if (has_smolgen_ && !fp16_ && ctx_.dp4a_int8() && ctx_.supports_sm64() &&
      DxcAvailable() && mha.smolgen.has_int8 && smolgen_global_k_ > 0) {
    const auto& smol = mha.smolgen;
    const int emb = embedding_op_size_;
    const int Cc = smol_compress_size_;
    const int D1 = smol_dense_1_size_;
    const int D2 = smol_dense_2_size_;
    const int H = encoder_heads_;
    const int K1 = 64 * Cc;
    const int gen = (H > 0 && D2 % H == 0) ? D2 / H : 0;
    const bool shapes_ok =
        emb > 0 && Cc > 0 && D1 > 0 && D2 > 0 && H > 0 && gen > 0 &&
        D2 % H == 0 && gen == smolgen_global_k_ && (emb % 32) == 0 && (K1 % 32) == 0 &&
        (D1 % 32) == 0 && (gen % 32) == 0 && (Cc % 4) == 0 &&
        (D1 % 4) == 0 && (D2 % 4) == 0 &&
        smol.compress_i8.size() == static_cast<size_t>(Cc) * emb &&
        smol.compress_scales.size() == static_cast<size_t>(Cc) &&
        smol.dense1_w_i8.size() == static_cast<size_t>(D1) * K1 &&
        smol.dense1_w_scales.size() == static_cast<size_t>(D1) &&
        smol.dense1_b.size() == static_cast<size_t>(D1) &&
        smol.dense2_w_i8.size() == static_cast<size_t>(D2) * D1 &&
        smol.dense2_w_scales.size() == static_cast<size_t>(D2) &&
        smol.dense2_b.size() == static_cast<size_t>(D2) &&
        smolgen_global_size_ == 64 * 64;
    if (shapes_ok) {
      PackGemmDynRowInt8(smol.compress_i8, smol.compress_scales, nullptr,
                         static_cast<size_t>(Cc), static_cast<size_t>(emb),
                         uploader, &smol_compress_w_i8_, &smol_compress_sb_);
      PackGemmDynRowInt8(smol.dense1_w_i8, smol.dense1_w_scales,
                         &smol.dense1_b, static_cast<size_t>(D1),
                         static_cast<size_t>(K1), uploader,
                         &smol_dense1_w_i8_, &smol_dense1_sb_);
      PackGemmDynRowInt8(smol.dense2_w_i8, smol.dense2_w_scales,
                         &smol.dense2_b, static_cast<size_t>(D2),
                         static_cast<size_t>(D1), uploader,
                         &smol_dense2_w_i8_, &smol_dense2_sb_);
      smolgen_dp4a_ = true;
      if (!dp4a_gemm_) {
        dp4a_gemm_ =
            std::make_unique<Dp4aGemmLayer>(ctx.device(), ffn_activation_);
      }
    }
  }
  // Both block kinds have the same two LayerNorms in their tail.
  layer_norm_ = std::make_unique<LayerNormLayer>(ctx.device(), fp16);
}

template <typename DataType>
void EncoderBlock<DataType>::Eval(int N, DmlPtr in_out_tensor, DmlPtr scratch,
                                  DmlPtr buffer1, DmlPtr buffer2,
                                  DmlPtr ln_scratch, DmlExecScope& scope) {
  if (is_kda_) {
    EvalKda(N, in_out_tensor, scratch, buffer1, buffer2, ln_scratch, scope);
  } else {
    EvalMha(N, in_out_tensor, scratch, buffer1, buffer2, ln_scratch, scope);
  }
}

template <typename DataType>
void EncoderBlock<DataType>::EnsureCompiled(int N, DmlExecScope& scope) {
  // NOTE: the projection/attention build blocks below mirror the lazy
  // fallback blocks inside EvalKda/EvalMha (which stay as dead-man's fuses)
  // -- keep those in sync. The LN/FFN tails no longer can drift: both paths
  // call BuildKdaTails/BuildMhaTails.
  if (is_kda_) {
    BuildKdaProj(N, scope);
    BuildKdaTails(N, scope);
    return;
  }

  if (!dp4a_int8_) {
    BuildMhaProj(N, scope);
  }
  if (has_smolgen_ && !smolgen_dp4a_) {
    BuildSmolgen(N, scope);
  }
  if (!(ctx_.int8_flash_attn() && int8_flash_attn_) &&
      !(ctx_.flash_attn() && flash_attn_)) {
    BuildMhaAttn(N, scope);
  }
  if (!dp4a_int8_) {
    BuildMhaTails(N, scope);
  }
}

template <typename DataType>
void EncoderBlock<DataType>::BuildKdaProj(int N, DmlExecScope& scope) {
  if (kda_proj_compiled_.count(N)) return;

  const uint32_t tokens = N * 64;
  const uint32_t KD = encoder_heads_ * kda_key_dim_;
  const uint32_t VD = encoder_heads_ * kda_value_dim_;
  const uint32_t gr = kda_gate_rank_;
  const uint32_t emb = embedding_op_size_;
  const size_t elem = sizeof(DataType);

  GraphFactory<DataType> g(scope.ctx());
  auto x = g.Input({1, 1, tokens, emb});
  auto gemm_bias =
      [&](const DmlPtr& w, const DmlPtr& b, uint32_t out_c,
          ActivationFunction act) {
        auto we = g.Weight(w, {1, 1, out_c, emb});
        auto be = g.WeightChannel(b, tokens, out_c);
        dml::Expression y =
            dml::Gemm(x, we, be, DML_MATRIX_TRANSFORM_NONE,
                      DML_MATRIX_TRANSFORM_TRANSPOSE);
        return ActivationExpr<DataType>(act, y);
      };
  ActivationFunction silu_or_none =
      kda_qkv_silu_ ? ACTIVATION_SWISH : ACTIVATION_NONE;

  std::vector<dml::Expression> outs;
  std::vector<uint64_t> out_bytes;

  if (kda_qkv_w_) {
    const uint32_t qkv_channels = 2 * KD + VD;
    dml::Expression qkv_e =
        gemm_bias(kda_qkv_w_, kda_qkv_b_, qkv_channels, silu_or_none);
    outs.push_back(qkv_e);
    out_bytes.push_back((uint64_t)tokens * qkv_channels * elem);
  } else {
    dml::Expression qe = gemm_bias(kda_q_w_, kda_q_b_, KD, silu_or_none);
    dml::Expression ke = gemm_bias(kda_k_w_, kda_k_b_, KD, silu_or_none);
    dml::Expression ve = gemm_bias(kda_v_w_, kda_v_b_, VD, silu_or_none);
    outs.push_back(qe);
    outs.push_back(ke);
    outs.push_back(ve);
    out_bytes.push_back((uint64_t)tokens * KD * elem);
    out_bytes.push_back((uint64_t)tokens * KD * elem);
    out_bytes.push_back((uint64_t)tokens * VD * elem);
  }

  // At low batches (N <= 4), dispatch latency and GPU memory roundtrips
  // dominate, so collapsing W_b * W_a into a single GEMM was expected to
  // save ~0.3-0.6ms per eval. Honest status (agora thread 19 #830 follow-up):
  // six interleaved paired backendbench runs on 2026-09-13 could NOT separate
  // the effect from noise (b1 pair-sign 3/3, b4 1/5; the b8 control rung,
  // where this flag cannot have any effect, drifted +/-0.35ms with systematic
  // order bias). Mechanism argues for it; the instrument on this box has not
  // confirmed it. Treat the numbers as expectation, not measurement.
  // At higher batches (N > 4), compute throughput dominates over latency,
  // so the rank-bottleneck (fewer total arithmetic FLOPs) is faster.
  const bool use_collapsed = (N <= 4) && kda_decay_w_;
  if (use_collapsed) {
    dml::Expression raw_decay_e =
        gemm_bias(kda_decay_w_, kda_decay_b_, KD, ACTIVATION_NONE);
    outs.push_back(raw_decay_e);
    out_bytes.push_back((uint64_t)tokens * KD * elem);
  } else {
    dml::Expression decay_hidden =
        gemm_bias(kda_decay_a_w_, kda_decay_a_b_, gr, ACTIVATION_NONE);
    dml::Expression raw_decay_e = [&] {
      auto w = g.Weight(kda_decay_b_w_, {1, 1, KD, gr});
      auto b = g.WeightChannel(kda_decay_b_b_, tokens, KD);
      return dml::Gemm(decay_hidden, w, b, DML_MATRIX_TRANSFORM_NONE,
                       DML_MATRIX_TRANSFORM_TRANSPOSE);
    }();
    outs.push_back(raw_decay_e);
    out_bytes.push_back((uint64_t)tokens * KD * elem);
  }

  if (kda_output_gate_) {
    const bool use_gate_collapsed = (N <= 4) && kda_gate_w_;
    if (use_gate_collapsed) {
      dml::Expression gate_e =
          gemm_bias(kda_gate_w_, kda_gate_b_, VD, ACTIVATION_NONE);
      outs.push_back(gate_e);
      out_bytes.push_back((uint64_t)tokens * VD * elem);
    } else {
      dml::Expression gate_hidden_e =
          gemm_bias(kda_gate_a_w_, kda_gate_a_b_, gr, ACTIVATION_NONE);
      dml::Expression gate_e = [&] {
        auto w = g.Weight(kda_gate_b_w_, {1, 1, VD, gr});
        auto b = g.WeightChannel(kda_gate_b_b_, tokens, VD);
        return dml::Gemm(gate_hidden_e, w, b,
                         DML_MATRIX_TRANSFORM_NONE,
                         DML_MATRIX_TRANSFORM_TRANSPOSE);
      }();
      outs.push_back(gate_e);
      out_bytes.push_back((uint64_t)tokens * VD * elem);
    }
  }

  dml::Expression beta_e =
      gemm_bias(kda_beta_w_, kda_beta_b_, encoder_heads_, ACTIVATION_NONE);
  outs.push_back(beta_e);
  out_bytes.push_back((uint64_t)tokens * encoder_heads_ * elem);

  kda_proj_compiled_.emplace(N, g.Compile(outs, out_bytes));
}

// The LN/FFN tail of an encoder block, split at its two LayerNorms.
//
// Each half is a pure GEMM graph (DirectML's meta-commands are good at
// those); the LayerNorms between and after them are single fused HLSL
// dispatches. The composed dml::Graph form these replace spent ~10 nodes per
// LayerNorm, each node a separate dispatch streaming the whole
// [tokens, channels] tensor, which dominated eval time on this hardware.
//
// Idempotent, and the only place these graphs are built -- both the
// two-phase EnsureCompiled pre-pass and the Eval paths call it, so they
// cannot fall out of step.
template <typename DataType>
void EncoderBlock<DataType>::BuildKdaTails(int N, DmlExecScope& scope) {
  const uint32_t tokens = N * 64;
  const uint32_t VD = encoder_heads_ * kda_value_dim_;
  const uint32_t emb = embedding_op_size_;
  const size_t elem = sizeof(DataType);
  const bool fuse_act = scope.ctx().fuse_act();

  // 1: Dense projection -> pure GEMM. RMSNorm and Sigmoid gate are fused into
  // the preceding HLSL KdaRmsGateLayer dispatch, so this graph compiles to a
  // single DirectML vendor GEMM meta-command with zero elementwise node overhead.
  if (!kda_tail1_compiled_.count(N)) {
    GraphFactory<DataType> g(scope.ctx());
    auto normed_in = g.Input({1, 1, tokens, VD});
    auto dw = g.Weight(kda_dense_w_, {1, 1, emb, VD});
    dml::Expression dense =
        dml::Gemm(normed_in, dw, dml::NullOpt, DML_MATRIX_TRANSFORM_NONE,
                  DML_MATRIX_TRANSFORM_TRANSPOSE);
    kda_tail1_compiled_.emplace(
        N, g.Compile({dense}, {(uint64_t)tokens * emb * elem}));
  }

  // 2: the FFN between the two LayerNorms. ffn_dense2's bias is left to the
  // second fused LayerNorm.
  if (!kda_tail2_compiled_.count(N)) {
    GraphFactory<DataType> g(scope.ctx());
    auto ln1 = g.Input({1, 1, tokens, emb});
    auto f1w = g.Weight(ffn_dense1_w_, {1, 1, (uint32_t)ffn_dense1_size_, emb});
    auto f1b =
        g.WeightChannel(ffn_dense1_b_, tokens, (uint32_t)ffn_dense1_size_);
    dml::Expression ffn1 =
        dml::Gemm(ln1, f1w, f1b, DML_MATRIX_TRANSFORM_NONE,
                  DML_MATRIX_TRANSFORM_TRANSPOSE, 1.0f, 1.0f,
                  fuse_act ? TryFusedActivation(ffn_activation_, true)
                           : dml::FusedActivation::None());
    if (fuse_act) {
      ffn1 = ApplyRemainingActivation<DataType>(ffn_activation_, ffn1, true);
    } else {
      ffn1 = ActivationExpr<DataType>(ffn_activation_, ffn1);
    }
    auto f2w = g.Weight(ffn_dense2_w_, {1, 1, emb, (uint32_t)ffn_dense1_size_});
    dml::Expression ffn2 =
        dml::Gemm(ffn1, f2w, dml::NullOpt, DML_MATRIX_TRANSFORM_NONE,
                  DML_MATRIX_TRANSFORM_TRANSPOSE);
    kda_tail2_compiled_.emplace(
        N, g.Compile({ffn2}, {(uint64_t)tokens * emb * elem}));
  }
}

template <typename DataType>
void EncoderBlock<DataType>::BuildMhaProj(int N, DmlExecScope& scope) {
  if (mha_qkv_compiled_.count(N)) return;
  // #852 finding 4: the constructor only uploads qkv weights when mha.q_w is
  // non-empty; an MHA block without them would otherwise compile a GEMM off
  // a null resource weight in silence -- the exact failure class the
  // record-time gate exists to kill.
  if (!mha_qkv_w_) {
    throw Exception("directml backend: MHA encoder block without qkv weights "
                    "(malformed net); refusing to compile a null-weight GEMM");
  }

  const uint32_t tokens = N * 64;
  const uint32_t d_model = mha_q_size_;
  const uint32_t emb = (uint32_t)embedding_op_size_;
  const size_t rec_elem = sizeof(float);

  GraphFactory<DataType> g(scope.ctx());
  auto x = g.Input({1, 1, tokens, emb});
  auto we = g.Weight(mha_qkv_w_, {1, 1, 3 * d_model, emb});
  dml::Expression qkv_e;
  if (mha_qkv_b_) {
    auto be = g.WeightChannel(mha_qkv_b_, tokens, 3 * d_model);
    qkv_e = dml::Gemm(x, we, be, DML_MATRIX_TRANSFORM_NONE,
                      DML_MATRIX_TRANSFORM_TRANSPOSE);
  } else {
    qkv_e = dml::Gemm(x, we, dml::NullOpt, DML_MATRIX_TRANSFORM_NONE,
                      DML_MATRIX_TRANSFORM_TRANSPOSE);
  }
  auto to_rec = [&](dml::Expression e) {
    return fp16_ ? dml::Cast(e, DML_TENSOR_DATA_TYPE_FLOAT32) : e;
  };
  mha_qkv_compiled_.emplace(
      N,
      g.Compile({to_rec(qkv_e)}, {(uint64_t)tokens * 3 * d_model * rec_elem}));
}

template <typename DataType>
void EncoderBlock<DataType>::BuildMhaAttn(int N, DmlExecScope& scope) {
  if (mha_attn_compiled_.count(N)) return;
  const uint32_t H = encoder_heads_;
  const uint32_t d_model = mha_q_size_;
  if (H == 0 || d_model == 0 || d_model % H != 0) {
    throw Exception(
        "directml backend: malformed MHA head geometry in this net.");
  }
  const uint32_t D = d_model / H;
  const uint32_t tokens = N * 64;
  const uint32_t B = (uint32_t)N * H;

  GraphFactory<DataType> g(scope.ctx());
  if (ctx_.fused_mha()) {
#if DML_TARGET_VERSION >= 0x6300
    if (has_smolgen_ && smolgen_global_size_ != 64 * 64) {
      throw Exception(
          "directml backend: fused_mha=true requires a 64x64 Smolgen bias "
          "table.");
    }
    // The QKV projection's weight was packed [H,3,D] in the constructor, so
    // the dense [N*64, 3*d_model] buffer already has this shape in memory.
    auto qkv_in = g.InputF32({(uint32_t)N, 64u, H, 3u, D});
    dml::Optional<dml::Expression> rel_bias;
    if (has_smolgen_) {
      auto bias_in = g.Extra({(uint32_t)N, H, 64u, 64u});
      rel_bias =
          fp16_ ? dml::Cast(bias_in, DML_TENSOR_DATA_TYPE_FLOAT32) : bias_in;
    }
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    dml::Expression out = MultiHeadAttention1Expr(qkv_in, rel_bias, (uint32_t)N,
                                                  64u, H, D, scale);
    mha_attn_compiled_.emplace(
        N, g.Compile({out}, {(uint64_t)tokens * d_model * sizeof(float)}));
    return;
#else
    throw Exception(
        "directml backend: fused_mha=true requires DML_TARGET_VERSION >= "
        "0x6300");
#endif
  }

  // Unfused path: qt/kt/vt are genuinely float32 in memory now (see
  // mha_qkv_compiled_'s to_rec cast and mha_transpose_'s always-fp32
  // shader) -- read them as such. In a fp32 network
  // InputF32/Input2F32/ScratchF32 are identical to Input/Input2/Scratch
  // (DataType is already float), so this is not conditional on fp16_.
  auto qt_in = g.InputF32({B, 1, 64, D});
  auto kt_in = g.Input2F32({B, 1, 64, D});
  auto vt_in = g.ScratchF32({B, 1, 64, D});
  const float softmax_scale = 1.0f / std::sqrt(static_cast<float>(D));
  dml::Expression logits = [&] {
    if (has_smolgen_) {
      auto bias_in = g.Extra({(uint32_t)B, 1, 64, 64});
      dml::Expression be =
          fp16_ ? dml::Cast(bias_in, DML_TENSOR_DATA_TYPE_FLOAT32) : bias_in;
      return dml::Gemm(qt_in, kt_in, be, DML_MATRIX_TRANSFORM_NONE,
                       DML_MATRIX_TRANSFORM_TRANSPOSE, softmax_scale, 1.0f);
    } else {
      return dml::Gemm(qt_in, kt_in, dml::NullOpt, DML_MATRIX_TRANSFORM_NONE,
                       DML_MATRIX_TRANSFORM_TRANSPOSE, softmax_scale);
    }
  }();
  const uint32_t softmax_axes[] = {3};
  const dml::Span<const uint32_t> softmax_axis(softmax_axes, 1);
  // Native DML softmax over axis 3 (ACTIVATION_SOFTMAX1), replacing an
  // eight-operator hand decomposition: reduce-max, broadcast, subtract,
  // exp, reduce-sum, broadcast, reciprocal, multiply. Every intermediate
  // was a full [B, 1, 64, 64] tensor round-tripped through GPU memory;
  // the native operator does the row reduction in a single pass.
  //
  // WHY THE HAND VERSION EXISTED, kept because the hazard outlives it:
  // broadcasting the per-row reduction back over the row needs strides
  // {64, 64, 1, 0} for a [B,1,64,1] result viewed as [B,1,64,64]. It was
  // once {0, 0, 0, 1} -- stride 1 on the axis just reduced away -- so every
  // row subtracted the same 64 values. That bug passed EVERY synthetic MHA
  // parity net and broke EVERY real net: synthetic weights near 0.05 leave
  // the logits small enough that softmax is nearly uniform, and a wrong
  // max/sum stays under the 2e-4 bar. Anything replacing this block must
  // therefore be validated on TRAINED nets, not the parity suite alone.
  dml::Expression attn = dml::ActivationSoftmax(logits, softmax_axis);
  // context stays float32 (attn/vt_in both are) all the way through the
  // merge-transpose; the one downcast to native DataType happens at
  // BuildMhaTails' mha_tail1_compiled_ entry, mirroring BuildKdaTails'
  // existing mixed_in pattern.
  dml::Expression context =
      dml::Gemm(attn, vt_in, dml::NullOpt, DML_MATRIX_TRANSFORM_NONE,
                DML_MATRIX_TRANSFORM_NONE);
  mha_attn_compiled_.emplace(
      N, g.Compile({context}, {(uint64_t)B * 64 * D * sizeof(float)}));
}

template <typename DataType>
void EncoderBlock<DataType>::BuildSmolgen(int N, DmlExecScope& scope) {
  if (!has_smolgen_ || mha_smolgen_compiled_.count(N)) return;
  if (encoder_heads_ <= 0 || smol_dense_2_size_ <= 0 ||
      smol_dense_2_size_ % encoder_heads_ != 0 || smol_compress_size_ <= 0 ||
      smol_dense_1_size_ <= 0) {
    throw Exception(
        "directml backend: malformed Smolgen geometry in this net.");
  }
  const uint32_t H = static_cast<uint32_t>(encoder_heads_);
  const uint32_t emb = static_cast<uint32_t>(embedding_op_size_);
  const uint32_t N32 = static_cast<uint32_t>(N);
  const uint32_t tokens = N32 * 64;
  const uint32_t gen = static_cast<uint32_t>(smol_dense_2_size_) / H;

  // The whole MLP and the generated bias in one graph. The earlier split
  // into four graphs existed only because this driver was believed to reject
  // reshape-carrying graphs; Brief 0D H1 proved dml::Reinterpret compiles
  // here, so only the bias crosses a dispatch boundary now.
  GraphFactory<DataType> g(scope.ctx());
  auto x = g.Input({1, 1, tokens, emb});
  auto compress_w =
      g.Weight(smol_compress_, {1, 1, (uint32_t)smol_compress_size_, emb});
  dml::Expression comp =
      dml::Gemm(x, compress_w, dml::NullOpt, DML_MATRIX_TRANSFORM_NONE,
                DML_MATRIX_TRANSFORM_TRANSPOSE);
  dml::Expression comp_flat = GraphFactory<DataType>::ReinterpretView(
      comp, {1, 1, N32, (uint32_t)(64 * smol_compress_size_)});

  auto d1w = g.Weight(smol_dense1_w_, {1, 1, (uint32_t)smol_dense_1_size_,
                                       (uint32_t)(64 * smol_compress_size_)});
  auto d1b = g.WeightChannel(smol_dense1_b_, N32, (uint32_t)smol_dense_1_size_);
  dml::Expression d1 = dml::Gemm(comp_flat, d1w, d1b, DML_MATRIX_TRANSFORM_NONE,
                                 DML_MATRIX_TRANSFORM_TRANSPOSE);
  dml::Expression dense1 = ActivationExpr<DataType>(smolgen_activation_, d1);
  auto sln1g =
      g.WeightChannel(smol_ln1_gammas_, N32, (uint32_t)smol_dense_1_size_);
  auto sln1b =
      g.WeightChannel(smol_ln1_betas_, N32, (uint32_t)smol_dense_1_size_);
  dml::Expression out1 = LayerNormExpr<DataType>(
      dense1, nullptr, nullptr, sln1g, sln1b, 1.0f, 1e-3f, ACTIVATION_NONE);

  auto d2w = g.Weight(smol_dense2_w_, {1, 1, (uint32_t)smol_dense_2_size_,
                                       (uint32_t)smol_dense_1_size_});
  auto d2b = g.WeightChannel(smol_dense2_b_, N32, (uint32_t)smol_dense_2_size_);
  dml::Expression d2 = dml::Gemm(out1, d2w, d2b, DML_MATRIX_TRANSFORM_NONE,
                                 DML_MATRIX_TRANSFORM_TRANSPOSE);
  dml::Expression dense2 = ActivationExpr<DataType>(smolgen_activation_, d2);
  auto sln2g =
      g.WeightChannel(smol_ln2_gammas_, N32, (uint32_t)smol_dense_2_size_);
  auto sln2b =
      g.WeightChannel(smol_ln2_betas_, N32, (uint32_t)smol_dense_2_size_);
  dml::Expression out2 = LayerNormExpr<DataType>(
      dense2, nullptr, nullptr, sln2g, sln2b, 1.0f, 1e-3f, ACTIVATION_NONE);

  dml::Expression d2_heads =
      GraphFactory<DataType>::ReinterpretView(out2, {1, 1, N32 * H, gen});
  dml::Expression bias_e = [&] {
    if (scope.ctx().smolgen_transposed()) {
      // The uploader stored the table as [gen, 4096]; read it row-major.
      auto table = g.Weight(
          smolgen_global_, {1, 1, gen, (uint32_t)smolgen_global_size_});
      return dml::Gemm(d2_heads, table, dml::NullOpt,
                       DML_MATRIX_TRANSFORM_NONE, DML_MATRIX_TRANSFORM_NONE);
    }
    // Legacy layout: [4096, gen], consumed through a transposed B operand.
    auto table =
        g.Weight(smolgen_global_, {1, 1, (uint32_t)smolgen_global_size_, gen});
    return dml::Gemm(d2_heads, table, dml::NullOpt, DML_MATRIX_TRANSFORM_NONE,
                     DML_MATRIX_TRANSFORM_TRANSPOSE);
  }();
  mha_smolgen_compiled_.emplace(
      N, g.Compile({bias_e}, {(uint64_t)N * H * smolgen_global_size_ *
                              sizeof(DataType)}));
}

template <typename DataType>
uint64_t EncoderBlock<DataType>::SmolgenInt8ScratchBytes(int Bmax, int H,
                                                         int E, int Cc, int D1,
                                                         int D2) {
  // Same carve order and shapes as EvalSmolgenInt8 (K1 = 64 * Cc,
  // gen = D2 / H). All counts are in floats except the packed int8 words.
  // (The ln1/ln2 terms serve the LC0_DML_NO_LNQUANT debug fallback; the
  // fused path leaves them unwritten.)
  const uint64_t B = static_cast<uint64_t>(Bmax);
  const uint64_t T = B * 64u;
  const uint64_t K1 = 64u * static_cast<uint64_t>(Cc);
  const uint64_t gen = static_cast<uint64_t>(D2) / static_cast<uint64_t>(H);
  uint64_t bytes = 0;
  bytes += AlignUp(T * (E / 4u) * 4u);           // q_c
  bytes += AlignUp(T * 4u);                      // sc_c
  bytes += AlignUp(T * Cc * 4u);                 // comp
  bytes += AlignUp(B * (K1 / 4u) * 4u);          // q_d1
  bytes += AlignUp(B * 4u);                      // sc_d1
  bytes += AlignUp(B * D1 * 4u);                 // d1
  bytes += AlignUp(B * D1 * 4u);                 // ln1
  bytes += AlignUp(B * (D1 / 4u) * 4u);          // q_d2
  bytes += AlignUp(B * 4u);                      // sc_d2
  bytes += AlignUp(B * D2 * 4u);                 // d2
  bytes += AlignUp(B * D2 * 4u);                 // ln2
  bytes += AlignUp(B * H * (gen / 4u) * 4u);     // q_g
  bytes += AlignUp(B * H * 4u);                  // sc_g
  return bytes;
}

// Dynamic-row INT8 smolgen MLP (QCALv2 smolgen sites). Same math as the
// BuildSmolgen graph (compress -> dense1+bias -> act -> LN1 -> dense2+bias ->
// act -> LN2 -> global table GEMM), with each GEMM on Dp4aGemmLayer fed by a
// runtime per-row quantized input.
template <typename DataType>
void EncoderBlock<DataType>::EvalSmolgenInt8(int N, DmlPtr input,
                                             DmlExecScope& scope) {
  const uint32_t H = static_cast<uint32_t>(encoder_heads_);
  const uint32_t emb = static_cast<uint32_t>(embedding_op_size_);
  const uint32_t N32 = static_cast<uint32_t>(N);
  const uint32_t tokens = N32 * 64;
  const uint32_t Cc = static_cast<uint32_t>(smol_compress_size_);
  const uint32_t D1 = static_cast<uint32_t>(smol_dense_1_size_);
  const uint32_t D2 = static_cast<uint32_t>(smol_dense_2_size_);
  const uint32_t B = N32;
  const uint32_t K1 = 64u * Cc;
  const uint32_t gen = D2 / H;
  const uint32_t G = static_cast<uint32_t>(smolgen_global_size_);

  DmlPtr base = scope.SmolgenScratch();
  auto carve = [&](uint64_t bytes) {
    DmlPtr p = base;
    base = base + AlignUp(bytes);
    return p;
  };
  DmlPtr q_c = carve((uint64_t)tokens * (emb / 4u) * 4u);
  DmlPtr sc_c = carve((uint64_t)tokens * 4u);
  DmlPtr comp = carve((uint64_t)tokens * Cc * 4u);
  DmlPtr q_d1 = carve((uint64_t)B * (K1 / 4u) * 4u);
  DmlPtr sc_d1 = carve((uint64_t)B * 4u);
  DmlPtr d1 = carve((uint64_t)B * D1 * 4u);
  // ln1/ln2 carves are only read by the LC0_DML_NO_LNQUANT debug fallback;
  // the fused path quantizes straight from the GEMM outputs.
  DmlPtr ln1 = carve((uint64_t)B * D1 * 4u);
  DmlPtr q_d2 = carve((uint64_t)B * (D1 / 4u) * 4u);
  DmlPtr sc_d2 = carve((uint64_t)B * 4u);
  DmlPtr d2 = carve((uint64_t)B * D2 * 4u);
  DmlPtr ln2 = carve((uint64_t)B * D2 * 4u);
  DmlPtr q_g = carve((uint64_t)B * H * (gen / 4u) * 4u);
  DmlPtr sc_g = carve((uint64_t)B * H * 4u);

  // 1. compress [T, E] -> [T, Cc] (biasless).
  dp4a_gemm_->RecordDynRowQuantize(scope.list(), tokens, emb, input, q_c, sc_c);
  dp4a_gemm_->RecordGemmDynRowFp32(scope.list(), tokens, Cc, emb, q_c,
                                   smol_compress_w_i8_, smol_compress_sb_,
                                   sc_c, comp, false);
  // 2. dense1 [B, 64*Cc] -> [B, D1] (+bias), act, LN1. comp re-read as
  // [B, 64*Cc]: row b holds the 64 consecutive token rows, same memory.
  // LN1 and its dynamic row quantize are one fused dispatch
  // (LayerNormQuantizeDynRow): ln1 feeds nothing but the quantizer, so no
  // fp32 copy is kept. LC0_DML_NO_LNQUANT=1 restores the unfused pair (debug
  // only; the fused form is the shipped path).
  static const bool fuse_lnq = std::getenv("LC0_DML_NO_LNQUANT") == nullptr;
  dp4a_gemm_->RecordDynRowQuantize(scope.list(), B, K1, comp, q_d1, sc_d1);
  dp4a_gemm_->RecordGemmDynRowFp32(scope.list(), B, D1, K1, q_d1,
                                   smol_dense1_w_i8_, smol_dense1_sb_, sc_d1,
                                   d1, false);
  if (fuse_lnq) {
    LayerNormLayer::Params ln{};
    ln.rows = B;
    ln.channels = D1;
    ln.has_bias = false;
    ln.has_skip = false;
    ln.act = smolgen_activation_;
    ln.alpha = 1.0f;
    ln.eps = 1e-3f;
    layer_norm_->RecordQuantize(scope.list(), ln, d1, DmlPtr(), DmlPtr(),
                                smol_ln1_gammas_, smol_ln1_betas_, d1, q_d2,
                                sc_d2, false, 1);
  } else {
    LayerNormLayer::Params ln{};
    ln.rows = B;
    ln.channels = D1;
    ln.has_bias = false;
    ln.has_skip = false;
    ln.act = smolgen_activation_;
    ln.alpha = 1.0f;
    ln.eps = 1e-3f;
    layer_norm_->Record(scope.list(), ln, d1, DmlPtr(), DmlPtr(),
                        smol_ln1_gammas_, smol_ln1_betas_, ln1);
    dp4a_gemm_->RecordDynRowQuantize(scope.list(), B, D1, ln1, q_d2, sc_d2);
  }
  // 3. dense2 [B, D1] -> [B, D2] (+bias), act, LN2.
  dp4a_gemm_->RecordGemmDynRowFp32(scope.list(), B, D2, D1, q_d2,
                                   smol_dense2_w_i8_, smol_dense2_sb_, sc_d2,
                                   d2, false);
  if (fuse_lnq) {
    LayerNormLayer::Params ln{};
    ln.rows = B;
    ln.channels = D2;
    ln.has_bias = false;
    ln.has_skip = false;
    ln.act = smolgen_activation_;
    ln.alpha = 1.0f;
    ln.eps = 1e-3f;
    // Fused with the global-table quantize below: ln2 is normalized over
    // the full D2 = H*gen row, then quantized as [B*H, gen] sub-rows,
    // exactly like the unfused LN + RecordDynRowQuantize pair it replaces.
    layer_norm_->RecordQuantize(scope.list(), ln, d2, DmlPtr(), DmlPtr(),
                                smol_ln2_gammas_, smol_ln2_betas_, d2, q_g,
                                sc_g, false, H);
  } else {
    LayerNormLayer::Params ln{};
    ln.rows = B;
    ln.channels = D2;
    ln.has_bias = false;
    ln.has_skip = false;
    ln.act = smolgen_activation_;
    ln.alpha = 1.0f;
    ln.eps = 1e-3f;
    layer_norm_->Record(scope.list(), ln, d2, DmlPtr(), DmlPtr(),
                        smol_ln2_gammas_, smol_ln2_betas_, ln2);
    dp4a_gemm_->RecordDynRowQuantize(scope.list(), B * H, gen, ln2, q_g, sc_g);
  }
  // 4. global [B*H, gen] -> [B*H, 4096] (biasless) into the bias slot the
  // attention dispatch reads. ln2 re-read as [B*H, gen]; its quantize ran
  // fused with LN2 above, so only the table GEMM remains.
  dp4a_gemm_->RecordGemmDynRowFp32(scope.list(), B * H, G, gen, q_g,
                                   smolgen_global_w_i8_, smolgen_global_sb_,
                                   sc_g, scope.SmolgenBase(), false);
  ProfileStage("mha_smolgen", scope);
}

template <typename DataType>
void EncoderBlock<DataType>::BuildMhaTails(int N, DmlExecScope& scope) {
  const uint32_t tokens = N * 64;
  const uint32_t d_model = mha_q_size_;
  const uint32_t emb = embedding_op_size_;
  const size_t elem = sizeof(DataType);
  const bool fuse_act = scope.ctx().fuse_act();

  // 1: the merged-heads dense projection -> raw gemm.
  if (!mha_tail1_compiled_.count(N)) {
    GraphFactory<DataType> g(scope.ctx());
    // merged (this graph's input) is written by the always-fp32 MHA core
    // above (mha_qkv_compiled_ -> mha_transpose_ -> mha_attn_compiled_ ->
    // mha_transpose_ merge) -- in a fp16 network it's genuinely float32 in
    // memory, so read it as such via InputF32 and cast down to DataType
    // immediately. DirectML fuses this into the top of this compiled graph,
    // no extra dispatch. Exact mirror of BuildKdaTails' mixed_in pattern. In
    // a fp32 network this is a no-op float->float cast (fp16_ is false, RHS
    // taken).
    dml::Expression mg =
        fp16_ ? dml::Cast(g.InputF32({1, 1, tokens, d_model}),
                          DmlTensorType<DataType>())
              : g.Input({1, 1, tokens, d_model});
    auto dw = g.Weight(mha_dense_w_, {1, 1, emb, d_model});
    dml::Expression dense =
        dml::Gemm(mg, dw, dml::NullOpt, DML_MATRIX_TRANSFORM_NONE,
                  DML_MATRIX_TRANSFORM_TRANSPOSE);
    mha_tail1_compiled_.emplace(
        N, g.Compile({dense}, {(uint64_t)tokens * emb * elem}));
  }

  // 2: the FFN between the two LayerNorms.
  //
  // NOTE: biases here MUST be WeightChannel (strided matching-sizes), not
  // dense size-1 [1,1,1,C]: this runtime rejects size-1 broadcast in
  // elementwise Add (E_INVALIDARG at CreateOperator).
  if (!mha_tail2_compiled_.count(N)) {
    GraphFactory<DataType> g(scope.ctx());
    auto ln1 = g.Input({1, 1, tokens, emb});
    auto f1w = g.Weight(ffn_dense1_w_, {1, 1, (uint32_t)ffn_dense1_size_, emb});
    auto f1b =
        g.WeightChannel(ffn_dense1_b_, tokens, (uint32_t)ffn_dense1_size_);
    dml::Expression ffn1 =
        dml::Gemm(ln1, f1w, f1b, DML_MATRIX_TRANSFORM_NONE,
                  DML_MATRIX_TRANSFORM_TRANSPOSE, 1.0f, 1.0f,
                  fuse_act ? TryFusedActivation(ffn_activation_, true)
                           : dml::FusedActivation::None());
    if (fuse_act) {
      ffn1 = ApplyRemainingActivation<DataType>(ffn_activation_, ffn1, true);
    } else {
      ffn1 = ActivationExpr<DataType>(ffn_activation_, ffn1);
    }
    auto f2w = g.Weight(ffn_dense2_w_, {1, 1, emb, (uint32_t)ffn_dense1_size_});
    dml::Expression ffn2 =
        dml::Gemm(ffn1, f2w, dml::NullOpt, DML_MATRIX_TRANSFORM_NONE,
                  DML_MATRIX_TRANSFORM_TRANSPOSE);
    mha_tail2_compiled_.emplace(
        N, g.Compile({ffn2}, {(uint64_t)tokens * emb * elem}));
  }
}

// MHA evaluation with dense [N*H,1]-batch attention (see mha_transpose.hlsl
// for why the head interleave cannot stay a strided GEMM input on this
// driver). Four DML graphs (qkv projections, attention, dense projection,
// FFN) with two HLSL transposes and two fused LayerNorms between them:
//
//   in_out [T,H*D] --qkv--> scratch q/k/v --split--> buffer1 qt/kt/vt [B,64,D]
//     --attn--> buffer1 ctx [B,64,D] --merge--> buffer1 merged [T,H*D]
//     --tail--> in_out (with the block-input skip, like the SYCL block).
//
// B = N*H. S below = max_tokens*d_model*elem; buffer1 holds qt/kt/vt/ctx/
// merged (5*S). Scratch holds q/k/v (3*d_model/token, already covered by the
// scratch-size estimate's MHA branch).
template <typename DataType>
void EncoderBlock<DataType>::EvalMha(int N, DmlPtr in_out_tensor,
                                     DmlPtr scratch, DmlPtr buffer1,
                                     DmlPtr buffer2, DmlPtr ln_scratch,
                                     DmlExecScope& scope) {
  const uint32_t H = encoder_heads_;
  const uint32_t d_model = mha_q_size_;
  if (H == 0 || d_model == 0 || d_model % H != 0) {
    throw Exception(
        "directml backend: malformed MHA head geometry in this net.");
  }
  const uint32_t D = d_model / H;
  const uint32_t tokens = N * 64;
  const uint32_t B = (uint32_t)N * H;
  const size_t elem = sizeof(DataType);
  const float softmax_scale = 1.0f / std::sqrt(static_cast<float>(D));

  // Always-FP32 MHA core: qkv/qt/kt/vt/ctxb/merged are all float32 in the
  // arena. Pack dynamically by tokens so intermediates stay resident in L3
  // cache (Note 2542).
  const uint64_t S = AlignUp(tokens * d_model * sizeof(float));
  DmlPtr merged;
  DmlPtr bias;

  // 1. Fused QKV projection, dense [T, 3*H*D] into scratch.
  if (dp4a_int8_) {
    const uint32_t emb = static_cast<uint32_t>(embedding_op_size_);
    dp4a_gemm_->RecordQuantize(scope.list(), tokens, emb, in_out_tensor,
                               buffer1, dp4a_qkv_inv_scale_, dp4a_qkv_zp_);
    dp4a_gemm_->RecordGemmFp32(scope.list(), tokens, 3u * d_model, emb, buffer1,
                               dp4a_qkv_w_, dp4a_qkv_sb_, scratch);
  } else {
    DispatchOp<DataType>(scope,
                         RequireCompiled(mha_qkv_compiled_, N, "MHA qkv"),
                         in_out_tensor, buffer1, buffer2, {scratch});
  }
  ProfileStage("mha_qkv", scope);

  if (ctx_.fused_mha()) {
    if (has_smolgen_) {
      if (smolgen_dp4a_) {
        EvalSmolgenInt8(N, in_out_tensor, scope);
        bias = scope.SmolgenBase();
      } else {
        bias = scope.SmolgenBase();
        DispatchOp<DataType>(
            scope, RequireCompiled(mha_smolgen_compiled_, N, "MHA smolgen"),
            in_out_tensor, DmlPtr(), DmlPtr(), {bias});
        ProfileStage("mha_smolgen", scope);
      }
    }
    // The stacked [N,64,H,3,D] scratch is consumed directly; the fused
    // operator writes the token-major [N,64,H*D] result the tail reads.
    merged = buffer1;
    DispatchOp<DataType>(
        scope, RequireCompiled(mha_attn_compiled_, N, "MHA attention"), scratch,
        DmlPtr(), DmlPtr(), {merged}, bias);
    ProfileStage("mha_attn", scope);
  } else if (ctx_.int8_flash_attn() && int8_flash_attn_) {
    if (has_smolgen_) {
      if (smolgen_dp4a_) {
        EvalSmolgenInt8(N, in_out_tensor, scope);
        bias = scope.SmolgenBase();
      } else {
        bias = scope.SmolgenBase();
        DispatchOp<DataType>(
            scope, RequireCompiled(mha_smolgen_compiled_, N, "MHA smolgen"),
            in_out_tensor, DmlPtr(), DmlPtr(), {bias});
        ProfileStage("mha_smolgen", scope);
      }
    } else {
      bias = scope.SmolgenBase();
    }
    merged = buffer1;
    Int8FlashAttnLayer::Params params{};
    params.batch_size = N;
    params.heads = H;
    params.has_bias = has_smolgen_;
    params.scale = softmax_scale;
    int8_flash_attn_->Record(scope.list(), params, scratch, bias, merged);
    ProfileStage("mha_attn", scope);
  } else if (ctx_.flash_attn() && flash_attn_) {
    // Exact single-shader FlashAttention (see flash_attn.hlsl): QK^T +
    // SmolgenBias + Softmax + Attn*V in one dispatch, reading the fused QKV
    // projection directly, so the split/merge transposes are skipped too.
    // `merged` reuses buffer1 exactly like the fused_mha path above.
    if (has_smolgen_) {
      if (smolgen_dp4a_) {
        EvalSmolgenInt8(N, in_out_tensor, scope);
        bias = scope.SmolgenBase();
      } else {
        bias = scope.SmolgenBase();
        DispatchOp<DataType>(
            scope, RequireCompiled(mha_smolgen_compiled_, N, "MHA smolgen"),
            in_out_tensor, DmlPtr(), DmlPtr(), {bias});
        ProfileStage("mha_smolgen", scope);
      }
    } else {
      // Valid address, never read (has_bias=false below).
      bias = scope.SmolgenBase();
    }
    merged = buffer1;
    FlashAttnLayer::Params params{};
    params.batch_size = N;
    params.heads = H;
    params.has_bias = has_smolgen_;
    params.scale = softmax_scale;
    flash_attn_->Record(scope.list(), params, scratch, bias, merged);
    ProfileStage("mha_attn", scope);
  } else {
    DmlPtr qt = buffer1;
    DmlPtr kt = buffer1 + S;
    DmlPtr vt = buffer1 + 2 * S;
    DmlPtr ctxb = buffer1 + 3 * S;
    merged = buffer1 + 4 * S;

    // 2. 3-in-1 Head-split transpose (HLSL): [T, 3*H*D] -> [B, 64, D].
    {
      MhaTransposeLayer::Params params{};
      params.batch_size = N;
      params.heads = H;
      params.head_dim = D;
      mha_transpose_->RecordSplit(scope.list(), params, scratch, qt, kt, vt);
    }
    ProfileStage("mha_split", scope);

    // 3. Attention over dense [B,1,64,D]: scores, softmax, context.
    {
      if (has_smolgen_) {
        if (smolgen_dp4a_) {
          EvalSmolgenInt8(N, in_out_tensor, scope);
          bias = scope.SmolgenBase();
        } else {
          // One graph produces the whole bias; only it survives to the
          // attention dispatch, so it is the only smolgen arena allocation.
          bias = scope.SmolgenBase();
          DispatchOp<DataType>(
              scope, RequireCompiled(mha_smolgen_compiled_, N, "MHA smolgen"),
              in_out_tensor, DmlPtr(), DmlPtr(), {bias});
          ProfileStage("mha_smolgen", scope);
        }
      }
      DispatchOp<DataType>(
          scope, RequireCompiled(mha_attn_compiled_, N, "MHA attention"), qt,
          kt, vt, {ctxb}, bias);
    }
    ProfileStage("mha_attn", scope);

    // 4. Merge back to token-major [T, H*D].
    {
      MhaTransposeLayer::Params params{};
      params.batch_size = N;
      params.heads = H;
      params.head_dim = D;
      mha_transpose_->RecordMerge(scope.list(), params, ctxb, merged);
    }
    ProfileStage("mha_merge", scope);
  }

  // 5. Dense projection, LN1, FFN, LN2: two GEMM graphs with a fused
  // LayerNorm dispatch after each. `dense` is dead once LN1 has consumed it,
  // so the FFN's output reuses its buffer -- two [tokens, emb] temporaries
  // in total, which is what the LN scratch region is sized for.
  {
    const uint32_t emb = (uint32_t)embedding_op_size_;
    const DmlPtr dense = ln_scratch;
    const DmlPtr ln1 = ln_scratch + AlignUp((uint64_t)tokens * emb * elem);
    const DmlPtr ffn2 = dense;

    if (dp4a_int8_) {
      dp4a_gemm_->RecordQuantize(scope.list(), tokens, d_model, merged, scratch,
                                 dp4a_dense_inv_scale_, dp4a_dense_zp_);
      dp4a_gemm_->RecordGemmFp32(scope.list(), tokens, emb, d_model, scratch,
                                 dp4a_dense_w_, dp4a_dense_sb_, dense);
    } else {
      DispatchOp<DataType>(scope,
                           RequireCompiled(mha_tail1_compiled_, N, "MHA tail1"),
                           merged, buffer2,
                           buffer2, {dense});
    }
    ProfileStage("mha_tail1", scope);

    LayerNormLayer::Params ln{};
    ln.rows = tokens;
    ln.channels = emb;
    ln.has_bias = true;
    ln.has_skip = true;
    ln.act = ACTIVATION_NONE;
    ln.alpha = alpha_;
    ln.eps = default_eps_;
    // LN1's skip is the block input, which in_out_tensor still holds.
    layer_norm_->Record(scope.list(), ln, dense, mha_dense_b_, in_out_tensor,
                        ln1_gammas_, ln1_betas_, ln1);
    ProfileStage("mha_ln1", scope);

    if (dp4a_int8_) {
      const uint32_t dff = static_cast<uint32_t>(ffn_dense1_size_);
      dp4a_gemm_->RecordQuantize(scope.list(), tokens, emb, ln1, scratch,
                                 dp4a_ffn1_inv_scale_, dp4a_ffn1_zp_);
      dp4a_gemm_->RecordGemmActRequant(
          scope.list(), tokens, dff, emb, scratch, dp4a_ffn1_w_, dp4a_ffn1_sb_,
          buffer1, dp4a_ffn2_inv_scale_, dp4a_ffn2_zp_);
      dp4a_gemm_->RecordGemmFp32(scope.list(), tokens, emb, dff, buffer1,
                                 dp4a_ffn2_w_, dp4a_ffn2_sb_, ffn2);
    } else {
      DispatchOp<DataType>(scope,
                           RequireCompiled(mha_tail2_compiled_, N, "MHA tail2"),
                           ln1, buffer2,
                           buffer2, {ffn2});
    }
    ProfileStage("mha_tail2", scope);

    layer_norm_->Record(scope.list(), ln, ffn2, ffn_dense2_b_, ln1,
                        ln2_gammas_, ln2_betas_, in_out_tensor);
    ProfileStage("mha_ln2", scope);
  }
}

template <typename DataType>
void EncoderBlock<DataType>::EvalKda(int N, DmlPtr in_out_tensor,
                                     DmlPtr scratch, DmlPtr buffer1,
                                     DmlPtr buffer2, DmlPtr ln_scratch,
                                     DmlExecScope& scope) {
  constexpr float kKdaLogDecayFloor = -10.0f;
  const uint32_t tokens = N * 64;
  // agora thread 19 #696 Stream A3: uint64_t, matching EvalMha's max_tokens
  // (~3133) -- every carve below multiplies max_tokens by KD/VD/gr/emb
  // before AlignUp ever sees it (AlignUp itself takes uint64_t), so with
  // max_tokens as uint32_t the multiplication happens in 32-bit and can
  // wrap before the implicit widen at the call boundary. Narrow in
  // practice (needs a very large max_batch_size_), but the same
  // computation is already uint64_t one function over.
  const uint64_t max_tokens = (uint64_t)max_batch_size_ * 64;
  const uint32_t KD = encoder_heads_ * kda_key_dim_;
  const uint32_t VD = encoder_heads_ * kda_value_dim_;
  const uint32_t gr = kda_gate_rank_;
  const uint32_t emb = embedding_op_size_;
  const size_t elem = sizeof(DataType);

  // Dynamically pack per-eval token count so intermediates fit within
  // the 3.84MB L3 cache on Intel Iris Xe rather than sprawling across 50MB+
  // of DRAM (Note 2542). AlignUp ensures D3D12/DirectML alignment (256B).
  DmlPtr q = scratch;
  DmlPtr k = q + AlignUp(tokens * KD * elem);
  DmlPtr v = k + AlignUp(tokens * KD * elem);
  DmlPtr gate_hidden = scratch + AlignUp(tokens * (2 * KD + VD) * elem);
  DmlPtr proj_input = scratch + AlignUp(tokens * (2 * KD + VD + gr) * elem);
  DmlPtr proj_in = in_out_tensor;
  DmlPtr raw_decay = buffer2;
  DmlPtr gate = buffer2 + AlignUp(tokens * KD * elem);
  DmlPtr beta = buffer1 + AlignUp(tokens * VD * elem);
  DmlPtr mixed = buffer1;


  {
    if (kda_local_conv_) {
      // 3x3 depthwise board conv + residual as an HLSL kernel (see
      // shaders/kda_local_conv.hlsl); the projection graph consumes
      // proj_input.
      KdaLocalConvLayer::Params params{};
      params.tokens = tokens;
      params.emb = emb;
      kda_local_conv_layer_->Record(scope.list(), params, in_out_tensor,
                              kda_local_conv_w_, kda_local_conv_b_,
                              proj_input);
      proj_in = proj_input;
    }
    // The proj graph's outputs land in scratch regions; the recurrence
    // consumes them next.
    std::vector<DmlPtr> outs;
    if (kda_qkv_w_) {
      outs.push_back(q);  // q points to scratch base, holding fused [tokens, 2*KD + VD]
    } else {
      outs.push_back(q);
      outs.push_back(k);
      outs.push_back(v);
    }
    outs.push_back(raw_decay);
    if (kda_output_gate_) outs.push_back(gate);
    outs.push_back(beta);
    DispatchOp<DataType>(scope,
                         RequireCompiled(kda_proj_compiled_, N, "KDA proj"),
                         proj_in, buffer1,
                         buffer2, outs);
  }
  ProfileStage("kda_proj", scope);

  {
    KdaRecurrenceLayer::Params params{};
    params.batch_size = N;
    params.heads = encoder_heads_;
    params.key_dim = kda_key_dim_;
    params.value_dim = kda_value_dim_;
    params.direction_count = kda_direction_count_;
    params.directions = kda_directions_;
    params.use_fused_qkv = !!kda_qkv_w_;
    params.qkv_stride = 2 * KD + VD;
    params.log_decay_floor = kKdaLogDecayFloor;
    params.fp16 = fp16_;
    kda_recurrence_->Record(scope.list(), params, kda_qkv_w_ ? q : DmlPtr(),
                            q, k, v, raw_decay, kda_dt_bias_, kda_a_log_, beta,
                            kda_direction_order_, mixed);
  }
  ProfileStage("kda_recurrence", scope);

  // Output norm + gate + dense projection, LN1, FFN, LN2: two GEMM graphs
  // with a fused LayerNorm dispatch after each (see BuildKdaTails). `dense`
  // dies at LN1, so the FFN output reuses its buffer.
  {
    // (Cherry-pick note: the downstream AlignUp'd ln1-only carve assumes the
    // fused-LN2 BuildKdaTails that this branch does not have; e318d55's
    // dense/ln1/ffn2 layout is kept unchanged.)
    const DmlPtr dense = ln_scratch;
    const DmlPtr ln1 = ln_scratch + AlignUp(tokens * emb * elem);
    const DmlPtr ffn2 = dense;

    if (kda_output_rms_norm_ || kda_output_gate_) {
      KdaRmsGateLayer::Params params{};
      params.rows = tokens;
      params.channels = VD;
      params.has_rms_norm = kda_output_rms_norm_;
      params.has_gate = kda_output_gate_;
      params.eps = kda_rms_norm_epsilon_;
      kda_rms_gate_layer_->Record(scope.list(), params, mixed, gate,
                                  kda_out_norm_gammas_, mixed);
    }

    DispatchOp<DataType>(scope,
                         RequireCompiled(kda_tail1_compiled_, N, "KDA tail1"),
                         mixed, buffer2,
                         buffer2, {dense});

    LayerNormLayer::Params ln{};
    ln.rows = tokens;
    ln.channels = emb;
    ln.has_bias = true;
    ln.has_skip = true;
    ln.act = ACTIVATION_NONE;
    ln.alpha = alpha_;
    ln.eps = default_eps_;
    // LN1's skip is the block input, still in in_out_tensor at this point.
    layer_norm_->Record(scope.list(), ln, dense, kda_dense_b_, in_out_tensor,
                        ln1_gammas_, ln1_betas_, ln1);

    DispatchOp<DataType>(scope,
                         RequireCompiled(kda_tail2_compiled_, N, "KDA tail2"),
                         ln1, buffer2,
                         buffer2, {ffn2});

    layer_norm_->Record(scope.list(), ln, ffn2, ffn_dense2_b_, ln1,
                        ln2_gammas_, ln2_betas_, in_out_tensor);
  }
  ProfileStage("kda_tail", scope);
}

// ===========================================================================
// AttentionPolicyHead
// ===========================================================================

template <typename DataType>
AttentionPolicyHead<DataType>::AttentionPolicyHead(
    BaseLayer<DataType>* ip, const MultiHeadWeights::PolicyHead& weights,
    DmlWeightUploader& uploader, bool attention_body, ActivationFunction act,
    int max_batch_size, DmlDeviceContext& ctx, bool fp16,
    const std::vector<int>& kda_directions)
    : BaseLayer<DataType>(64 * 64 + 8 * 24, 1, 1, ip),
      embedding_op_size_(static_cast<int>(weights.ip_pol_b.size())),
      policy_d_model_(static_cast<int>(weights.ip2_pol_b.size())),
      attention_body_(attention_body),
      // Old networks without attention body (e.g. T79) use hardcoded SELU
      // activations -- same as the SYCL head.
      act_(attention_body ? act : ACTIVATION_SELU) {
  ip_pol_w_ = uploader.Add(weights.ip_pol_w);
  ip_pol_b_ = uploader.Add(weights.ip_pol_b);
  ip2_pol_w_ = uploader.Add(weights.ip2_pol_w);
  ip2_pol_b_ = uploader.Add(weights.ip2_pol_b);
  ip3_pol_w_ = uploader.Add(weights.ip3_pol_w);
  ip3_pol_b_ = uploader.Add(weights.ip3_pol_b);
  ip4_pol_w_ = uploader.Add(weights.ip4_pol_w);
  encoder_heads_ = weights.pol_encoder_head_count;

  // Dynamic-row INT8 for the ip_pol/ip2_pol/ip3_pol GEMMs (QCALv2
  // attention-policy sites). ip4 (promotion) stays FP32: the finalize kernel
  // consumes FP Q/K. The scores GEMM stays FP32 for the same reason.
  if (!fp16 && ctx.dp4a_int8() && ctx.supports_sm64() && DxcAvailable() &&
      weights.has_attn_pol_int8) {
    const size_t E = static_cast<size_t>(embedding_op_size_);
    const size_t D = static_cast<size_t>(policy_d_model_);
    const size_t in_c = static_cast<size_t>(this->input_->GetC());
    const bool shapes_ok =
        E > 0 && D > 0 && in_c > 0 && (in_c % 32) == 0 && (E % 32) == 0 &&
        (E % 4) == 0 && (D % 4) == 0 &&
        weights.ip_pol_w_i8.size() == E * in_c &&
        weights.ip_pol_w_scales.size() == E &&
        weights.ip2_pol_w_i8.size() == D * E &&
        weights.ip2_pol_w_scales.size() == D &&
        weights.ip3_pol_w_i8.size() == D * E &&
        weights.ip3_pol_w_scales.size() == D;
    if (shapes_ok) {
      PackGemmDynRowInt8(weights.ip_pol_w_i8, weights.ip_pol_w_scales,
                         &weights.ip_pol_b, E, in_c, uploader, &ip_pol_w_i8_,
                         &ip_pol_sb_);
      PackGemmDynRowInt8(weights.ip2_pol_w_i8, weights.ip2_pol_w_scales,
                         &weights.ip2_pol_b, D, E, uploader, &ip2_pol_w_i8_,
                         &ip2_pol_sb_);
      PackGemmDynRowInt8(weights.ip3_pol_w_i8, weights.ip3_pol_w_scales,
                         &weights.ip3_pol_b, D, E, uploader, &ip3_pol_w_i8_,
                         &ip3_pol_sb_);
      dp4a_gemm_ = std::make_unique<Dp4aGemmLayer>(ctx.device(), act_);
      attn_pol_dp4a_ = true;
    }
  }

  // Promotion GEMM (ip4_pol, kind 15 sub 3, T1 P3d): dynamic-row INT8,
  // consumed by the finalize kernel's promo-buf path. No activation; the
  // shared dp4a_gemm_ serves it (pure PSO when with_act=false).
  if (!fp16 && ctx.dp4a_int8() && ctx.supports_sm64() && DxcAvailable() &&
      weights.has_ip4_pol_int8) {
    const size_t D = static_cast<size_t>(policy_d_model_);
    if (D > 0 && (D % 32) == 0 && weights.ip4_pol_w_i8.size() == 4 * D &&
        weights.ip4_pol_w_scales.size() == 4) {
      PackGemmDynRowInt8(weights.ip4_pol_w_i8, weights.ip4_pol_w_scales,
                         nullptr, 4, D, uploader, &ip4_pol_w_i8_,
                         &ip4_pol_sb_);
      if (!dp4a_gemm_) {
        dp4a_gemm_ =
            std::make_unique<Dp4aGemmLayer>(ctx.device(), ACTIVATION_NONE);
      }
      ip4_pol_dp4a_ = true;
    }
  }

  ComPtr<ID3DBlob> shader =
      CompileHlsl(kPolicyFinalizeShaderSource,
                  sizeof(kPolicyFinalizeShaderSource) - 1,
                  "policy_finalize.hlsl", "PolicyFinalize", /*fp16=*/false);
  // agora thread 19 RR2/P2 step S5: 0 SRVs, 4 UAVs (was 3/1) -- see
  // shaders/policy_finalize.hlsl's comment. Root parameter indices are
  // unaffected (constants=0, scores=1, wk=2, ip4_pol_w_=3, output=4); only
  // the TYPE at indices 1-3 changes SRV->UAV, which shifts every HLSL
  // register (scores/keys/ppo now u0/u1/u2, output now u3, since
  // ShaderRegister numbering restarts at 0 for the UAV group). fp16=false
  // also carries the FXC half-typed-StructuredBuffer-via-root-descriptor
  // fix for this kernel (6th-instance campaign, upstream of the RR2 pick).
  finalize_root_signature_ = CreateShaderRootSignature(
      ctx.device(), sizeof(PolicyFinalizeConstants) / 4, 0, 5);
  finalize_pso_ = CreateComputePso(ctx.device(), finalize_root_signature_.Get(),
                                   shader.Get());

  // Alpha 1.0 and eps 1e-6 for the policy encoders, matching the SYCL head
  // (which notes they may change); smolgen is not implemented in policy
  // encoder heads there either.
  for (const auto& enc : weights.pol_encoder) {
    if (enc.mha.has_smolgen) {
      throw Exception(
          "directml backend: smolgen in policy-encoder heads is not "
          "supported (matches the SYCL backend).");
    }
    encoder_weights_.emplace_back(new EncoderBlock<DataType>(
        enc, uploader, encoder_heads_, embedding_op_size_, 1.0f, DmlPtr(), 0,
        max_batch_size, ACTIVATION_SWISH, act_, 1e-6f, kda_directions, ctx,
        fp16));
  }
}

template <typename DataType>
void AttentionPolicyHead<DataType>::EnsureCompiled(int N, DmlExecScope& scope) {
  const uint32_t tokens = N * 64;
  const size_t elem = sizeof(DataType);
  const bool fuse_act = scope.ctx().fuse_act();
  if (!compiled_.count(N) && !attn_pol_dp4a_) {
    GraphFactory<DataType> g(scope.ctx());
    const int input_c = this->input_->GetC();
    dml::Expression x;
    if (attention_body_) {
      x = g.Input({1, 1, tokens, (uint32_t)input_c});
    } else if (scope.ctx().conv_nhwc()) {
      // The upstream NHWC [N, C, 8, 8] buffer already has strides
      // {64*C, 1, 8*C, C}, which is dense [1, 1, N*64, C] in memory; no
      // NCHW->NHWC Identity transpose is needed at all.
      x = g.Input({1u, 1u, tokens, (uint32_t)input_c});
    } else {
      // Conv-tower policy head (T79): input is NCHW [N, C, 8, 8]. View it as
      // [N, C, 64, 1], reinterpret to NHWC [N, 64, C, 1] with strides, then
      // flatten to [1, 1, N*64, C] for the token GEMM. Metadata only.
      auto x_nchw =
          g.Input({static_cast<uint32_t>(N), (uint32_t)input_c, 64u, 1u});
      auto x_nhwc = dml::Identity(GraphFactory<DataType>::ReinterpretView(
          x_nchw, {static_cast<uint32_t>(N), 64u, (uint32_t)input_c, 1u},
          {(uint32_t)input_c * 64u, 1u, 64u, 1u}));
      x = GraphFactory<DataType>::ReinterpretView(
          x_nhwc, {1u, 1u, tokens, (uint32_t)input_c});
    }
    auto w = g.Weight(ip_pol_w_,
                      {1, 1, (uint32_t)embedding_op_size_, (uint32_t)input_c});
    auto b = g.WeightChannel(ip_pol_b_, tokens, (uint32_t)embedding_op_size_);
    dml::Expression y = dml::Gemm(x, w, b, DML_MATRIX_TRANSFORM_NONE,
                                  DML_MATRIX_TRANSFORM_TRANSPOSE, 1.0f, 1.0f,
                                  fuse_act ? TryFusedActivation(act_, true)
                                           : dml::FusedActivation::None());
    if (fuse_act) {
      y = ApplyRemainingActivation<DataType>(act_, y, true);
    } else {
      y = ActivationExpr<DataType>(act_, y);
    }
    compiled_.emplace(
        N, g.Compile({y}, {(uint64_t)tokens * embedding_op_size_ * elem}));
  }
  if (!compiled_.count(-N - 1)) {
    GraphFactory<DataType> g(scope.ctx());
    if (attn_pol_dp4a_) {
      // Scores-only graph: wq/wk arrive as FP32 from the dynamic-row GEMMs.
      // Batch over N with strided views of the dense [T, d] buffers
      // ([N,1,64,d] per batch), matching the FP path's layout. The two
      // inputs bind distinct slots (kInput/kInput2).
      auto wqe = g.Input({1, 1, tokens, (uint32_t)policy_d_model_});
      auto wke = g.Input2({1, 1, tokens, (uint32_t)policy_d_model_});
      dml::Expression logits = dml::Gemm(
          GraphFactory<DataType>::ReinterpretView(wqe, {(uint32_t)N, 1, 64,
                                  (uint32_t)policy_d_model_},
                           {64u * policy_d_model_, (uint32_t)policy_d_model_,
                            (uint32_t)policy_d_model_, 1u}),
          GraphFactory<DataType>::ReinterpretView(wke, {(uint32_t)N, 1, 64,
                                  (uint32_t)policy_d_model_},
                           {64u * policy_d_model_, (uint32_t)policy_d_model_,
                            (uint32_t)policy_d_model_, 1u}),
          dml::NullOpt, DML_MATRIX_TRANSFORM_NONE, DML_MATRIX_TRANSFORM_TRANSPOSE,
          1.0f / std::sqrt((float)policy_d_model_));
      compiled_.emplace(-N - 1,
                        g.Compile({logits}, {(uint64_t)N * 4096 * elem}));
    } else {
    auto x = g.Input({1, 1, tokens, (uint32_t)embedding_op_size_});
    auto wqe =
        g.Weight(ip2_pol_w_, {1, 1, (uint32_t)policy_d_model_,
                              (uint32_t)embedding_op_size_});
    auto qbe = g.WeightChannel(ip2_pol_b_, tokens, (uint32_t)policy_d_model_);
    auto wke =
        g.Weight(ip3_pol_w_, {1, 1, (uint32_t)policy_d_model_,
                              (uint32_t)embedding_op_size_});
    auto kbe = g.WeightChannel(ip3_pol_b_, tokens, (uint32_t)policy_d_model_);
    dml::Expression wq_e =
        dml::Gemm(x, wqe, qbe, DML_MATRIX_TRANSFORM_NONE,
                  DML_MATRIX_TRANSFORM_TRANSPOSE);
    dml::Expression wk_e =
        dml::Gemm(x, wke, kbe, DML_MATRIX_TRANSFORM_NONE,
                  DML_MATRIX_TRANSFORM_TRANSPOSE);
    // scores[n] = wq[n] @ wk[n]^T / sqrt(d), i.e. scores[i,j] =
    // Q_i.K_j, matching the CUDA backend (tf.matmul(queries, keys,
    // transpose_b=True)) and the BLAS backend (whose Eigen col-major
    // maps land the same Q_i.K_j in row-major (i,j); dot products
    // commute, so K_j.Q_i there is the same value). Batch over N with
    // strided views of the dense [T, d] buffers ([N,1,64,d] per batch).
    dml::Expression logits = dml::Gemm(
        GraphFactory<DataType>::ReinterpretView(wq_e, {(uint32_t)N, 1, 64,
                                (uint32_t)policy_d_model_},
                         {64u * policy_d_model_, (uint32_t)policy_d_model_,
                          (uint32_t)policy_d_model_, 1u}),
        GraphFactory<DataType>::ReinterpretView(wk_e, {(uint32_t)N, 1, 64,
                                (uint32_t)policy_d_model_},
                         {64u * policy_d_model_, (uint32_t)policy_d_model_,
                          (uint32_t)policy_d_model_, 1u}),
        dml::NullOpt, DML_MATRIX_TRANSFORM_NONE, DML_MATRIX_TRANSFORM_TRANSPOSE,
        1.0f / std::sqrt((float)policy_d_model_));
    compiled_.emplace(
        -N - 1,
        g.Compile({wq_e, wk_e, logits},
                  {(uint64_t)tokens * policy_d_model_ * elem,
                   (uint64_t)tokens * policy_d_model_ * elem,
                   (uint64_t)N * 4096 * elem}));
    }
  }
  for (const auto& enc : encoder_weights_) {
    enc->EnsureCompiled(N, scope);
  }
}

template <typename DataType>
void AttentionPolicyHead<DataType>::Eval(int N, DmlPtr output, DmlPtr input,
                                         DmlPtr input2, DmlPtr scratch,
                                         size_t scratch_size,
                                         DmlExecScope& scope) {
  ID3D12GraphicsCommandList* list = scope.list();
  const uint32_t tokens = N * 64;
  const size_t elem = sizeof(DataType);
  DmlPtr buffer1 = output + AlignUp(scratch_size / 2);
  DmlPtr buffer2 = input2 + AlignUp(scratch_size / 2);
  // The fused LayerNorms need two [tokens, C] temporaries that outlive the
  // graph dispatches around them. They live in the scratch arena's second
  // half, which nothing else uses: every Eval is handed `scratch` with
  // `scratch_size` bytes, and the arena is allocated at twice that (see
  // network_directml.cc, where scratch_elems is held to >= 2 * emb).
  DmlPtr ln_scratch = scratch + AlignUp(scratch_size);

  DmlPtr embedding = input2;  // policy embedding + encoders run here
  // Dynamic-row quantization scratch: reused sequentially for the ip_pol,
  // ip2 and ip3 inputs (each consumed by its GEMM before the next quant).
  // Carved after the wq/wk/scores region, which is sized for max batch.
  const uint32_t pol_in_c = static_cast<uint32_t>(this->input_->GetC());
  const uint32_t pol_E = static_cast<uint32_t>(embedding_op_size_);
  const uint32_t pol_qk = std::max(pol_in_c, pol_E);
  DmlPtr dyn_qe =
      scratch + AlignUp((2 * (uint64_t)tokens * policy_d_model_ +
                         (uint64_t)N * 4096) *
                        elem);
  DmlPtr dyn_qe_scales =
      dyn_qe + AlignUp((uint64_t)tokens * (pol_qk / 4u) * 4u);
  // Promotion GEMM scratch (ip4_pol dynamic-row): reuse-balanced carve after
  // the dyn region; sized by the promo term in NetworkDirectML scratch_elems.
  const uint32_t pol_qk_D = static_cast<uint32_t>(policy_d_model_);
  DmlPtr promo_q =
      dyn_qe_scales + AlignUp((uint64_t)tokens * (pol_qk / 4u) * 4u);
  DmlPtr promo_sc =
      promo_q + AlignUp((uint64_t)tokens * (pol_qk_D / 4u) * 4u);
  DmlPtr promo_out = promo_sc + AlignUp((uint64_t)tokens * 4u);
  if (attn_pol_dp4a_) {
    // Conv-tower heads (e.g. T79) read NCHW [N, C, 8, 8] here, while the GEMM
    // core consumes dense [T, K] rows: quantize with the NCHW-strided entry.
    // Attention-body heads already hold dense [T, E] tokens.
    if (attention_body_) {
      dp4a_gemm_->RecordDynRowQuantize(scope.list(), tokens, pol_in_c, input,
                                       dyn_qe, dyn_qe_scales);
    } else {
      dp4a_gemm_->RecordDynRowQuantizeNchw(scope.list(), N, pol_in_c, input,
                                           dyn_qe, dyn_qe_scales);
    }
    dp4a_gemm_->RecordGemmDynRowFp32(scope.list(), tokens, pol_E, pol_in_c,
                                     dyn_qe, ip_pol_w_i8_, ip_pol_sb_,
                                     dyn_qe_scales, embedding, true);
  } else {
    DispatchOp<DataType>(
        scope, RequireCompiled(compiled_, N, "policy-head embedding"), input,
        buffer2, buffer2, {embedding});
  }

  for (const auto& enc : encoder_weights_) {
    enc->Eval(N, embedding, scratch, buffer1, buffer2, ln_scratch, scope);
  }

  DmlPtr wq = scratch;
  DmlPtr wk = scratch + (uint64_t)tokens * policy_d_model_ * elem;
  DmlPtr scores = scratch + 2 * (uint64_t)tokens * policy_d_model_ * elem;

  if (attn_pol_dp4a_) {
    const uint32_t pol_D = static_cast<uint32_t>(policy_d_model_);
    dp4a_gemm_->RecordDynRowQuantize(scope.list(), tokens, pol_E, embedding,
                                     dyn_qe, dyn_qe_scales);
    dp4a_gemm_->RecordGemmDynRowFp32(scope.list(), tokens, pol_D, pol_E,
                                     dyn_qe, ip2_pol_w_i8_, ip2_pol_sb_,
                                     dyn_qe_scales, wq, false);
    dp4a_gemm_->RecordDynRowQuantize(scope.list(), tokens, pol_E, embedding,
                                     dyn_qe, dyn_qe_scales);
    dp4a_gemm_->RecordGemmDynRowFp32(scope.list(), tokens, pol_D, pol_E,
                                     dyn_qe, ip3_pol_w_i8_, ip3_pol_sb_,
                                     dyn_qe_scales, wk, false);
    // Scores-only graph, keyed -N-1 by EnsureCompiled.
    DispatchOp<DataType>(
        scope, RequireCompiled(compiled_, -N - 1, "policy-head scores"), wq,
        wk, DmlPtr(), {scores});
  } else {
    // Separate slot for the wqk/scores graph, keyed -N-1 by EnsureCompiled.
    DispatchOp<DataType>(
        scope, RequireCompiled(compiled_, -N - 1, "policy-head wqk/scores"),
        embedding, buffer1, buffer2, {wq, wk, scores});
  }

  // Promotion INT8 GEMM (ip4_pol P3d): quantize wk + [T, D]x[D, 4] GEMM.
  // wk is live in both the attn_pol and FP32 branches above; dyn_qe is free.
  if (ip4_pol_dp4a_) {
    const uint32_t pol_D = static_cast<uint32_t>(policy_d_model_);
    dp4a_gemm_->RecordDynRowQuantize(scope.list(), tokens, pol_D, wk, promo_q,
                                     promo_sc);
    dp4a_gemm_->RecordGemmDynRowFp32(scope.list(), tokens, 4, pol_D, promo_q,
                                     ip4_pol_w_i8_, ip4_pol_sb_, promo_sc,
                                     promo_out, false);
    ProfileStage("policy-promo", scope);
  }

  {
    PolicyFinalizeConstants constants{};
    constants.key_width = policy_d_model_;
    constants.use_promo = ip4_pol_dp4a_ ? 1u : 0u;
    list->SetComputeRootSignature(finalize_root_signature_.Get());
    list->SetPipelineState(finalize_pso_.Get());
    list->SetComputeRoot32BitConstants(0, sizeof(PolicyFinalizeConstants) / 4,
                                       &constants, 0);
    // agora thread 19 RR2/P2 step S5: UAV binds at the same root indices
    // (1,2,3), matching the root signature change above.
    list->SetComputeRootUnorderedAccessView(1, scores.GpuVA());
    list->SetComputeRootUnorderedAccessView(2, wk.GpuVA());
    list->SetComputeRootUnorderedAccessView(3, ip4_pol_w_.GpuVA());
    list->SetComputeRootUnorderedAccessView(4, output.GpuVA());
    // Root 5 is the promo buffer (use_promo path); bind a valid address even
    // on the FP32 fallback (null root descriptors remove the device).
    list->SetComputeRootUnorderedAccessView(5,
                                            (ip4_pol_dp4a_ ? promo_out : output)
                                                .GpuVA());
    list->Dispatch(N, 1, 1);
    D3D12_RESOURCE_BARRIER barrier = {};
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    list->ResourceBarrier(1, &barrier);
  }
}

// ===========================================================================
// ValueHead
// ===========================================================================

template <typename DataType>
ValueHead<DataType>::ValueHead(BaseLayer<DataType>* ip,
                               const MultiHeadWeights::ValueHead& weights,
                               DmlWeightUploader& uploader, bool attention_body,
                               bool wdl, ActivationFunction act,
                               DmlDeviceContext& ctx, bool fp16)
    : BaseLayer<DataType>(wdl ? 3 : 1, 1, 1, ip),
      value_hidden_size_(static_cast<int>(weights.ip1_val_b.size())),
      attention_body_(attention_body),
      wdl_(wdl),
      act_(act) {
  if (attention_body_) {
    embedding_size_ = static_cast<int>(weights.ip_val_b.size());
    ip_val_w_ = uploader.Add(weights.ip_val_w);
    ip_val_b_ = uploader.Add(weights.ip_val_b);
  } else {
    // Conv-tower value head: 1x1 conv replaces the ip_val token GEMM.
    embedding_size_ = static_cast<int>(weights.value.biases.size());
    conv_w_ = uploader.Add(weights.value.weights);
    conv_b_ = uploader.Add(weights.value.biases);
  }
  ip1_val_w_ = uploader.Add(weights.ip1_val_w);
  ip1_val_b_ = uploader.Add(weights.ip1_val_b);
  ip2_val_w_ = uploader.Add(weights.ip2_val_w);
  ip2_val_b_ = uploader.Add(weights.ip2_val_b);

  // T1 W8A8 INT8 (P3a static ip_val/ip1_val, P3d dynamic ip2_val). WDL and
  // attention-body only: the classical tanh ip2 and the conv-tower 1x1 path
  // stay FP32. Static biases fold into the SBs (the LN-free head has no
  // downstream bias add); the dynamic tail carries its bias in its SB.
  if (attention_body_ && wdl_ && !fp16 && ctx.dp4a_int8() &&
      ctx.supports_sm64() && DxcAvailable() && weights.has_ip_val_int8 &&
      !weights.ip_val_dynamic_act && weights.has_ip1_val_int8 &&
      !weights.ip1_val_dynamic_act && weights.has_ip2_val_int8 &&
      weights.ip2_val_dynamic_act) {
    const size_t C = weights.ip_val_b.size();
    const size_t H = weights.ip1_val_b.size();
    const size_t N2 = weights.ip2_val_b.size();
    const size_t K0 = (C != 0) ? weights.ip_val_w_i8.size() / C : 0;
    const size_t K1 = (H != 0) ? weights.ip1_val_w_i8.size() / H : 0;
    const size_t K2 = (N2 != 0) ? weights.ip2_val_w_i8.size() / N2 : 0;
    const size_t d_model = static_cast<size_t>(this->input_->GetC());
    const bool shapes_ok =
        C > 0 && H > 0 && N2 == 3 && K0 == d_model && K1 == 64 * C &&
        K2 == H && (K0 % 32) == 0 && (C % 4) == 0 && (K1 % 32) == 0 &&
        (H % 4) == 0 && (K2 % 32) == 0 &&
        weights.ip_val_w_i8.size() == C * K0 &&
        weights.ip_val_w_scales.size() == C &&
        weights.ip1_val_w_i8.size() == H * K1 &&
        weights.ip1_val_w_scales.size() == H &&
        weights.ip2_val_w_i8.size() == N2 * K2 &&
        weights.ip2_val_w_scales.size() == N2;
    if (shapes_ok) {
      PackGemmStaticInt8ForHead(weights.ip_val_w_i8, weights.ip_val_w_scales,
                                &weights.ip_val_b, C, K0, K0,
                                weights.ip_val_act_scale, weights.ip_val_act_zp,
                                uploader, &ip_val_w_i8_, &ip_val_sb_,
                                &ip_val_inv_scale_, &ip_val_zp_);
      PackGemmStaticInt8ForHead(weights.ip1_val_w_i8,
                                weights.ip1_val_w_scales, &weights.ip1_val_b, H,
                                K1, K1, weights.ip1_val_act_scale,
                                weights.ip1_val_act_zp, uploader, &ip1_val_w_i8_,
                                &ip1_val_sb_, &ip1_val_inv_scale_,
                                &ip1_val_zp_);
      PackGemmDynRowInt8(weights.ip2_val_w_i8, weights.ip2_val_w_scales,
                         &weights.ip2_val_b, N2, K2, uploader, &ip2_val_w_i8_,
                         &ip2_val_sb_);
      dp4a_gemm_ = std::make_unique<Dp4aGemmLayer>(ctx.device(), act_);
      dyn_gemm_ = std::make_unique<Dp4aGemmLayer>(ctx.device(),
                                                 ACTIVATION_NONE);
      val_dp4a_ = true;
    }
  }
}

template <typename DataType>
void ValueHead<DataType>::EnsureCompiled(int N, DmlExecScope& scope) {
  if (compiled_.count(N)) return;
  const uint32_t tokens = N * 64;
  const size_t elem = sizeof(DataType);
  const bool fuse_act = scope.ctx().fuse_act();
  const uint32_t input_c = (uint32_t)this->input_->GetC();
  GraphFactory<DataType> g(scope.ctx());
  dml::Expression flat;
  if (attention_body_) {
    auto x = g.Input({1, 1, tokens, input_c});
    auto w0 = g.Weight(ip_val_w_, {1, 1, (uint32_t)embedding_size_, input_c});
    auto b0 = g.WeightChannel(ip_val_b_, tokens, (uint32_t)embedding_size_);
    // Do NOT fuse the activation into this producer: its output feeds
    // ReinterpretView -> Gemm. DirectML 1.15.6 / Iris Xe silently leaves the
    // fused output unwritten there (MatchesBlasOnPeDenseNet: NaN in Release,
    // wrong value under the Debug Layer, with 0 D3D12 errors).
    dml::Expression emb = dml::Gemm(x, w0, b0, DML_MATRIX_TRANSFORM_NONE,
                                    DML_MATRIX_TRANSFORM_TRANSPOSE);
    emb = ActivationExpr<DataType>(act_, emb);
    flat = GraphFactory<DataType>::ReinterpretView(
        emb, {1, 1, (uint32_t)N, (uint32_t)(64 * embedding_size_)});
  } else {
    // Conv tower: 1x1 conv on the tower layout, then flatten
    // [N, Cval, 8, 8] into [N, 64*Cval] for ip1_val. Keep the graph's
    // Default policy so this op writes dense NCHW for the flatten.
    auto x = scope.ctx().conv_nhwc() ? g.Input({(uint32_t)N, input_c, 8, 8},
                                               NhwcStrides(input_c, 8, 8))
                                     : g.Input({(uint32_t)N, input_c, 8, 8});
    auto w0 = g.Weight(conv_w_, {(uint32_t)embedding_size_, input_c, 1, 1});
    auto b0 = g.Weight(conv_b_, {1, (uint32_t)embedding_size_, 1, 1});
    // Unfused for the same ReinterpretView -> Gemm driver hazard as the
    // attention branch above.
    dml::Expression emb =
        ConvExpr<DataType>(x, w0, b0, 0, dml::FusedActivation::None());
    emb = ActivationExpr<DataType>(act_, emb);
    flat = GraphFactory<DataType>::ReinterpretView(
        emb, {1, 1, (uint32_t)N, (uint32_t)(64 * embedding_size_)});
  }
  auto w1 = g.Weight(ip1_val_w_, {1, 1, (uint32_t)value_hidden_size_,
                                  (uint32_t)(64 * embedding_size_)});
  auto b1 =
      g.WeightChannel(ip1_val_b_, (uint32_t)N, (uint32_t)value_hidden_size_);
  dml::Expression hidden = dml::Gemm(
      flat, w1, b1, DML_MATRIX_TRANSFORM_NONE, DML_MATRIX_TRANSFORM_TRANSPOSE,
      1.0f, 1.0f,
      fuse_act ? TryFusedActivation(act_, true) : dml::FusedActivation::None());
  if (fuse_act) {
    hidden = ApplyRemainingActivation<DataType>(act_, hidden, true);
  } else {
    hidden = ActivationExpr<DataType>(act_, hidden);
  }
  auto w2 = g.Weight(ip2_val_w_,
                     {1, 1, wdl_ ? 3u : 1u, (uint32_t)value_hidden_size_});
  auto b2 = g.WeightChannel(ip2_val_b_, (uint32_t)N, wdl_ ? 3u : 1u);
  dml::Expression y =
      dml::Gemm(hidden, w2, b2, DML_MATRIX_TRANSFORM_NONE,
                DML_MATRIX_TRANSFORM_TRANSPOSE, 1.0f, 1.0f,
                !wdl_ ? TryFusedActivation(ACTIVATION_TANH, fuse_act)
                      : dml::FusedActivation::None());
  if (!wdl_ && !fuse_act) y = dml::ActivationTanh(y);
  if constexpr (std::is_same<DataType, DmlHalf>::value) {
    // #852 finding 1: value_readback_ is float-sized and read as float;
    // the fp16 GEMM output must be cast at this boundary or every Q/W/D
    // is reinterpreted half bits.
    y = dml::Cast(y, DML_TENSOR_DATA_TYPE_FLOAT32);
  }
  compiled_.emplace(
      N, g.Compile({y}, {(uint64_t)N * (wdl_ ? 3 : 1) * sizeof(float)}));
}

template <typename DataType>
void ValueHead<DataType>::Eval(int N, DmlPtr output, DmlPtr input, DmlPtr input2,
                               DmlPtr scratch, size_t scratch_size,
                               DmlExecScope& scope) {
  if (val_dp4a_) {
    // T1 W8A8 INT8: static-act ip_val/ip1_val + dynamic-row ip2_val, all in
    // the input2 tensor slot (no DML graphs on this path). The [T, C] emb
    // reinterprets as [N, 64*C] row-major with no copy.
    const uint32_t tokens = static_cast<uint32_t>(N) * 64u;
    const uint32_t C = static_cast<uint32_t>(embedding_size_);
    const uint32_t H = static_cast<uint32_t>(value_hidden_size_);
    const uint32_t K0 = static_cast<uint32_t>(this->input_->GetC());
    const uint32_t K1 = 64u * C;
    const uint32_t N2 = wdl_ ? 3u : 1u;
    DmlPtr q0 = input2;
    DmlPtr emb = q0 + AlignUp((uint64_t)tokens * (K0 / 4u) * 4u);
    DmlPtr q1 = emb + AlignUp((uint64_t)tokens * C * sizeof(float));
    DmlPtr hidden = q1 + AlignUp((uint64_t)N * (K1 / 4u) * 4u);
    DmlPtr q2 = hidden + AlignUp((uint64_t)N * H * sizeof(float));
    DmlPtr sc2 = q2 + AlignUp((uint64_t)N * (H / 4u) * 4u);
    dp4a_gemm_->RecordQuantize(scope.list(), tokens, K0, input, q0,
                               ip_val_inv_scale_, ip_val_zp_);
    dp4a_gemm_->RecordGemmStaticActFp32(scope.list(), tokens, C, K0, q0,
                                        ip_val_w_i8_, ip_val_sb_, emb);
    dp4a_gemm_->RecordQuantize(scope.list(), static_cast<uint32_t>(N), K1,
                               emb, q1, ip1_val_inv_scale_, ip1_val_zp_);
    dp4a_gemm_->RecordGemmStaticActFp32(scope.list(), static_cast<uint32_t>(N),
                                        H, K1, q1, ip1_val_w_i8_, ip1_val_sb_,
                                        hidden);
    dyn_gemm_->RecordDynRowQuantize(scope.list(), static_cast<uint32_t>(N), H,
                                    hidden, q2, sc2);
    dyn_gemm_->RecordGemmDynRowFp32(scope.list(), static_cast<uint32_t>(N), N2,
                                    H, q2, ip2_val_w_i8_, ip2_val_sb_, sc2,
                                    output, false);
    ProfileStage("value_int8", scope);
    return;
  }
    // Stage-5 invariant: load-time precompile owns graph creation; an
    // Eval-time miss throws by class name instead of compiling mid-list.
    DispatchOp<DataType>(scope,
                         RequireCompiled(compiled_, N, DebugName()),
                         input, input2, scratch,
                         {output});
}

// ===========================================================================
// MovesLeftHead -- three chained GEMMs as ONE graph (see layers.h comment).
// ===========================================================================

template <typename DataType>
MovesLeftHead<DataType>::MovesLeftHead(
    BaseLayer<DataType>* ip, const MultiHeadWeights::ConvBlock& conv,
    bool attention_body, const std::vector<float>& ip_mov_w,
    const std::vector<float>& ip_mov_b, const std::vector<float>& ip1_mov_w,
    const std::vector<float>& ip1_mov_b, const std::vector<float>& ip2_mov_w,
    const std::vector<float>& ip2_mov_b, DmlWeightUploader& uploader,
    ActivationFunction act, DmlDeviceContext& ctx, bool fp16,
    const MlhInt8* int8)
    : BaseLayer<DataType>(1, 1, 1, ip),
      attention_body_(attention_body),
      act_(act) {
  if (attention_body_) {
    embedding_size_ = static_cast<int>(ip_mov_b.size());
    w0_ = uploader.Add(ip_mov_w);
    b0_ = uploader.Add(ip_mov_b);
  } else {
    embedding_size_ = static_cast<int>(conv.biases.size());
    conv_w_ = uploader.Add(conv.weights);
    conv_b_ = uploader.Add(conv.biases);
  }
  hidden_size_ = static_cast<int>(ip1_mov_b.size());
  w1_ = uploader.Add(ip1_mov_w);
  b1_ = uploader.Add(ip1_mov_b);
  w2_ = uploader.Add(ip2_mov_w);
  b2_ = uploader.Add(ip2_mov_b);

  // T1 W8A8 INT8 (P3b static ip_mov/ip1_mov, P3d dynamic ip2_mov RELU).
  // Attention-body only; the conv-tower 1x1 path stays FP32.
  if (attention_body_ && int8 != nullptr && !fp16 && ctx.dp4a_int8() &&
      ctx.supports_sm64() && DxcAvailable() && int8->has_w0 &&
      !int8->w0_dynamic && int8->has_w1 && !int8->w1_dynamic &&
      int8->has_w2 && int8->w2_dynamic) {
    const size_t Cmov = ip_mov_b.size();
    const size_t H = ip1_mov_b.size();
    const size_t K0 = (Cmov != 0) ? int8->w0_i8.size() / Cmov : 0;
    const size_t K1 = (H != 0) ? int8->w1_i8.size() / H : 0;
    const size_t K2 = !int8->w2_i8.empty() ? int8->w2_i8.size() : 0;
    const size_t d_model = static_cast<size_t>(this->input_->GetC());
    const bool shapes_ok =
        Cmov > 0 && H > 0 && K0 == d_model && K1 == 64 * Cmov && K2 == H &&
        (K0 % 32) == 0 && (Cmov % 4) == 0 && (K1 % 32) == 0 && (H % 4) == 0 &&
        (K2 % 32) == 0 && int8->w0_i8.size() == Cmov * K0 &&
        int8->w0_scales.size() == Cmov && int8->w1_i8.size() == H * K1 &&
        int8->w1_scales.size() == H && int8->w2_i8.size() == K2 &&
        int8->w2_scales.size() == 1;
    if (shapes_ok) {
      PackGemmStaticInt8ForHead(int8->w0_i8, int8->w0_scales, &ip_mov_b, Cmov,
                                K0, K0, int8->w0_act_scale, int8->w0_act_zp,
                                uploader, &w0_w_i8_, &w0_sb_, &w0_inv_scale_,
                                &w0_zp_);
      PackGemmStaticInt8ForHead(int8->w1_i8, int8->w1_scales, &ip1_mov_b, H, K1,
                                K1, int8->w1_act_scale, int8->w1_act_zp,
                                uploader, &w1_w_i8_, &w1_sb_, &w1_inv_scale_,
                                &w1_zp_);
      PackGemmDynRowInt8(int8->w2_i8, int8->w2_scales, &ip2_mov_b, 1, K2,
                         uploader, &w2_w_i8_, &w2_sb_);
      dp4a_gemm_ = std::make_unique<Dp4aGemmLayer>(ctx.device(), act_);
      relu_gemm_ =
          std::make_unique<Dp4aGemmLayer>(ctx.device(), ACTIVATION_RELU);
      mlh_dp4a_ = true;
    }
  }
}

template <typename DataType>
void MovesLeftHead<DataType>::EnsureCompiled(int N, DmlExecScope& scope) {
  if (compiled_.count(N)) return;
  const uint32_t N32 = static_cast<uint32_t>(N);
  const uint32_t tokens = N * 64;
  const uint32_t d_model = this->input_->GetC();
  const uint32_t flat = static_cast<uint32_t>(embedding_size_) * 64;
  const bool fuse_act = scope.ctx().fuse_act();
  GraphFactory<DataType> g(scope.ctx());
  dml::Expression flat_emb;
  if (attention_body_) {
    auto x = g.Input({1, 1, tokens, d_model});
    auto w0 =
        g.Weight(w0_, {1, 1, static_cast<uint32_t>(embedding_size_), d_model});
    auto b0 =
        g.WeightChannel(b0_, tokens, static_cast<uint32_t>(embedding_size_));
    // Do NOT fuse the activation into this producer: its output feeds
    // ReinterpretView -> Gemm. DirectML 1.15.6 / Iris Xe silently leaves the
    // fused output unwritten there (MatchesBlasOnPeDenseNet: NaN in Release,
    // wrong value under the Debug Layer, with 0 D3D12 errors).
    dml::Expression emb = dml::Gemm(x, w0, b0, DML_MATRIX_TRANSFORM_NONE,
                                    DML_MATRIX_TRANSFORM_TRANSPOSE);
    emb = ActivationExpr<DataType>(act_, emb);
    // [N*64, Cmov] -> [N, Cmov*64]: same bytes, same order, metadata only.
    flat_emb = GraphFactory<DataType>::ReinterpretView(emb, {1, 1, N32, flat});
  } else {
    // Conv tower: 1x1 conv on the tower layout, then the dense NCHW
    // [N, Cmov, 8, 8] output is flattened to [N, 64*Cmov] for ip1_mov.
    auto x = scope.ctx().conv_nhwc()
                 ? g.Input({N32, d_model, 8, 8}, NhwcStrides(d_model, 8, 8))
                 : g.Input({N32, d_model, 8, 8});
    auto w0 = g.Weight(conv_w_,
                       {static_cast<uint32_t>(embedding_size_), d_model, 1, 1});
    auto b0 =
        g.Weight(conv_b_, {1, static_cast<uint32_t>(embedding_size_), 1, 1});
    // Unfused for the same ReinterpretView -> Gemm driver hazard as the
    // attention branch above.
    dml::Expression emb =
        ConvExpr<DataType>(x, w0, b0, 0, dml::FusedActivation::None());
    emb = ActivationExpr<DataType>(act_, emb);
    flat_emb = GraphFactory<DataType>::ReinterpretView(emb, {1, 1, N32, flat});
  }
  auto w1 = g.Weight(w1_, {1, 1, static_cast<uint32_t>(hidden_size_), flat});
  auto b1 = g.WeightChannel(b1_, static_cast<uint32_t>(N),
                            static_cast<uint32_t>(hidden_size_));
  dml::Expression hidden = dml::Gemm(
      flat_emb, w1, b1, DML_MATRIX_TRANSFORM_NONE,
      DML_MATRIX_TRANSFORM_TRANSPOSE, 1.0f, 1.0f,
      fuse_act ? TryFusedActivation(act_, true) : dml::FusedActivation::None());
  if (fuse_act) {
    hidden = ApplyRemainingActivation<DataType>(act_, hidden, true);
  } else {
    hidden = ActivationExpr<DataType>(act_, hidden);
  }
  auto w2 = g.Weight(w2_, {1, 1, 1, static_cast<uint32_t>(hidden_size_)});
  auto b2 = g.WeightChannel(b2_, static_cast<uint32_t>(N), 1);
  dml::Expression y = dml::Gemm(
      hidden, w2, b2, DML_MATRIX_TRANSFORM_NONE, DML_MATRIX_TRANSFORM_TRANSPOSE,
      1.0f, 1.0f,
      fuse_act ? dml::FusedActivation::Relu() : dml::FusedActivation::None());
  if (!fuse_act) y = ActivationExpr<DataType>(ACTIVATION_RELU, y);
  if constexpr (std::is_same<DataType, DmlHalf>::value) {
    y = dml::Cast(y, DML_TENSOR_DATA_TYPE_FLOAT32);  // #852 finding 1
  }
  compiled_.emplace(N, g.Compile({y}, {(uint64_t)N * sizeof(float)}));
}

template <typename DataType>
void MovesLeftHead<DataType>::Eval(int N, DmlPtr output, DmlPtr input,
                                   DmlPtr input2, DmlPtr scratch,
                                   size_t scratch_size, DmlExecScope& scope) {
  if (mlh_dp4a_) {
    // T1 W8A8 INT8: static-act ip_mov/ip1_mov + dynamic-row ip2_mov (RELU),
    // all in the input2 tensor slot. The [T, Cmov] mov reinterprets as
    // [N, 64*Cmov] row-major with no copy.
    const uint32_t tokens = static_cast<uint32_t>(N) * 64u;
    const uint32_t Cmov = static_cast<uint32_t>(embedding_size_);
    const uint32_t H = static_cast<uint32_t>(hidden_size_);
    const uint32_t K0 = static_cast<uint32_t>(this->input_->GetC());
    const uint32_t K1 = 64u * Cmov;
    DmlPtr q0 = input2;
    DmlPtr mov = q0 + AlignUp((uint64_t)tokens * (K0 / 4u) * 4u);
    DmlPtr q1 = mov + AlignUp((uint64_t)tokens * Cmov * sizeof(float));
    DmlPtr hidden = q1 + AlignUp((uint64_t)N * (K1 / 4u) * 4u);
    DmlPtr q2 = hidden + AlignUp((uint64_t)N * H * sizeof(float));
    DmlPtr sc2 = q2 + AlignUp((uint64_t)N * (H / 4u) * 4u);
    dp4a_gemm_->RecordQuantize(scope.list(), tokens, K0, input, q0,
                               w0_inv_scale_, w0_zp_);
    dp4a_gemm_->RecordGemmStaticActFp32(scope.list(), tokens, Cmov, K0, q0,
                                        w0_w_i8_, w0_sb_, mov);
    dp4a_gemm_->RecordQuantize(scope.list(), static_cast<uint32_t>(N), K1,
                               mov, q1, w1_inv_scale_, w1_zp_);
    dp4a_gemm_->RecordGemmStaticActFp32(scope.list(), static_cast<uint32_t>(N),
                                        H, K1, q1, w1_w_i8_, w1_sb_, hidden);
    relu_gemm_->RecordDynRowQuantize(scope.list(), static_cast<uint32_t>(N),
                                     H, hidden, q2, sc2);
    relu_gemm_->RecordGemmDynRowFp32(scope.list(), static_cast<uint32_t>(N), 1,
                                     H, q2, w2_w_i8_, w2_sb_, sc2, output,
                                     true);
    ProfileStage("mlh_int8", scope);
    return;
  }
    DispatchOp<DataType>(scope,
                         RequireCompiled(compiled_, N, DebugName()),
                         input, input2,
                         scratch, {output});
}

// ===========================================================================
// Explicit template instantiations (cuda/layers.cc convention).
// ===========================================================================
template class FCLayer<float>;
template class FCLayer<DmlHalf>;
template class EmbeddingLayer<float>;
template class EmbeddingLayer<DmlHalf>;
template class PolicyMapLayer<float>;
template class PolicyMapLayer<DmlHalf>;
template class ConvLayer<float>;
template class ConvLayer<DmlHalf>;
template class Dp4aPolicyConvLayer<float>;
template class Dp4aPolicyConvLayer<DmlHalf>;
template class ResidualBlock<float>;
template class ResidualBlock<DmlHalf>;
template class AttentionBody<float>;
template class AttentionBody<DmlHalf>;
template class EncoderBlock<float>;
template class EncoderBlock<DmlHalf>;
template class AttentionPolicyHead<float>;
template class AttentionPolicyHead<DmlHalf>;
template class ValueHead<float>;
template class ValueHead<DmlHalf>;
template class MovesLeftHead<float>;
template class MovesLeftHead<DmlHalf>;

}  // namespace directml_backend
}  // namespace lczero
