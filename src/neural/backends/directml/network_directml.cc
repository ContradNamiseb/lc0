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

// DirectML backend orchestration, following network_cuda.cc's structure:
// DirectMlNetwork<DataType> owns the device context, the weight arena, the
// three rotating tensor buffers and the flat layer list; the computation
// wrapper checks an InputsOutputs out of a free list and calls forwardEval,
// which sequences the layer Evals exactly like the SYCL backend's
// forwardEval (attention body -> attention policy head + policy map ->
// value head -> moves-left head).
//
// Supported net shapes (v1): attention-body and KDA-hybrid nets whose
// policy head is POLICY_ATTENTION -- the shapes the training branch this
// backend accompanies produces. Conv towers (classical/SE nets),
// conv/classical policy heads and smolgen in policy encoders throw clear
// errors rather than guessing. fp16 runs through the same template with
// DmlHalf storage (FXC half caveat applies to the HLSL kernels only).
//
// STATUS (2026-09-04): three of five parity nets PASS at the full 2e-4
// tolerance (KDA+MLH, KDA-hybrid, NoEncoder); the two MHA-encoder nets run
// end to end with small residual drift (~1e-2, under investigation -- see
// docs/directml-handoff.md section 6). The smolgen MLP/bias path is
// implemented (dense graphs + SmolgenBiasLayer HLSL kernel) but the real
// trained net's MLP graph currently fails DML CompileGraph on this driver
// -- the one open blocker for real-net benchmarking; see the handoff's
// section 3/5 for the established driver-rule context.
//   - fp16: compiled, untested.
// The parity tests fail loudly rather than pass at a loosened tolerance;
// treat a red kda_parity_test_directml as the to-do list, not breakage.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <list>
#include <memory>
#include <mutex>
#include <sstream>
#include <chrono>
#include <condition_variable>
#include <cwctype>
#include <utility>

#include <span>
#include <version>
#include <DirectMLX.h>

#include "neural/backends/directml/dml_common.h"
#include "neural/backends/directml/inputs_outputs.h"
#include "neural/backends/directml/layers.h"
#include "neural/factory.h"
#include "neural/loader.h"
#include "neural/network.h"
#include "neural/network_legacy.h"
#include "neural/tables/attention_policy_map.h"
#include "neural/tables/policy_map.h"
#include "utils/bititer.h"
#include "utils/exception.h"
#include "utils/logging.h"
#include "utils/trace.h"

namespace lczero {
namespace directml_backend {

template <typename DataType>
class DirectMlNetworkComputation;

template <typename DataType>
class DirectMlNetwork;

namespace {

void ReportInfoQueueSummary(ID3D12Device* device) {
  ComPtr<ID3D12InfoQueue> info_queue;
  if (FAILED(device->QueryInterface(IID_PPV_ARGS(&info_queue)))) return;
  const UINT64 count = info_queue->GetNumStoredMessages();
  UINT64 errors = 0;
  UINT64 corruptions = 0;
  for (UINT64 i = 0; i < count; ++i) {
    SIZE_T bytes = 0;
    if (FAILED(info_queue->GetMessage(i, nullptr, &bytes))) continue;
    std::vector<char> storage(bytes);
    auto* message = reinterpret_cast<D3D12_MESSAGE*>(storage.data());
    if (FAILED(info_queue->GetMessage(i, message, &bytes))) continue;
    if (message->Severity == D3D12_MESSAGE_SEVERITY_ERROR) ++errors;
    if (message->Severity == D3D12_MESSAGE_SEVERITY_CORRUPTION) {
      ++corruptions;
    }
  }
  CERR << "directml: D3D12 info queue: " << count << " messages, " << errors
       << " ERROR, " << corruptions << " CORRUPTION.";
  UINT64 printed = 0;
  for (UINT64 i = 0; i < count && printed < 10; ++i) {
    SIZE_T bytes = 0;
    if (FAILED(info_queue->GetMessage(i, nullptr, &bytes))) continue;
    std::vector<char> storage(bytes);
    auto* message = reinterpret_cast<D3D12_MESSAGE*>(storage.data());
    if (FAILED(info_queue->GetMessage(i, message, &bytes))) continue;
    if (message->Severity != D3D12_MESSAGE_SEVERITY_ERROR &&
        message->Severity != D3D12_MESSAGE_SEVERITY_CORRUPTION) {
      continue;
    }
    CERR << "directml: D3D12 "
         << (message->Severity == D3D12_MESSAGE_SEVERITY_CORRUPTION
                 ? "CORRUPTION"
                 : "ERROR")
         << ": " << (message->pDescription ? message->pDescription : "");
    ++printed;
  }
}

}  // namespace

// ===========================================================================
// Device bring-up (the network_cuda.cc showInfo/showDeviceInfo analogue).
// ===========================================================================
DmlDeviceContext::~DmlDeviceContext() {
  if (debug_layer_enabled_ && device_.Get()) {
    ReportInfoQueueSummary(device_.Get());
  }
  // Stage 8: never leave a dangling registration behind -- the failure
  // snapshot dereferences active(), and it was exactly a stale one that
  // crashed the injected-failure test before this line existed. #852
  // finding 3: fall back to another live context rather than going silent.
  auto& reg = ContextRegistry();
  reg.erase(std::remove(reg.begin(), reg.end(), this), reg.end());
  if (active_.load() == this) active_.store(reg.empty() ? nullptr : reg.back());
  // Safe after a partial Init. fence_event_ is null-initialised in the
  // header and is only ever assigned the result of CreateEvent below, so
  // every earlier throw in Init -- no adapter, D3D12CreateDevice, the DML
  // device, the command recorder -- leaves it null and this is a no-op.
  // CreateEvent failing likewise leaves it null before Init throws.
  if (fence_event_) {
    CloseHandle(fence_event_);
    fence_event_ = nullptr;
  }
}

void DmlDeviceContext::Init(const OptionsDict& options) {
  SetDirectMlShaderModel(options.GetOrDefault<int>("shader_model", 5));
  const int gpu_id = options.GetOrDefault<int>("gpu", 0);
  meta_commands_ = options.GetOrDefault<bool>("meta_commands", true);
  const int pack_int = options.GetOrDefault<int>("pack_weights", -1);
  pack_weights_ = pack_int >= 0
                      ? (pack_int != 0)
                      : options.GetOrDefault<bool>("pack_weights", false);
  const int fused_mha_int = options.GetOrDefault<int>("fused_mha", -1);
  fused_mha_ = fused_mha_int >= 0
                   ? (fused_mha_int != 0)
                   : options.GetOrDefault<bool>("fused_mha", false);
  const int smolgen_transposed_int =
      options.GetOrDefault<int>("smolgen_transposed", -1);
  smolgen_transposed_ =
      smolgen_transposed_int >= 0
          ? (smolgen_transposed_int != 0)
          : options.GetOrDefault<bool>("smolgen_transposed", true);
  const int fuse_act_int = options.GetOrDefault<int>("fuse_act", -1);
  fuse_act_ = fuse_act_int >= 0 ? (fuse_act_int != 0)
                                : options.GetOrDefault<bool>("fuse_act", true);
  const int conv_nhwc_int = options.GetOrDefault<int>("conv_nhwc", -1);
  conv_nhwc_ = conv_nhwc_int >= 0
                   ? (conv_nhwc_int != 0)
                   : options.GetOrDefault<bool>("conv_nhwc", false);
  res_chain_ = options.GetOrDefault<int>("res_chain", 1);
  const int head_overlap_int = options.GetOrDefault<int>("head_overlap", -1);
  head_overlap_ = head_overlap_int >= 0
                      ? (head_overlap_int != 0)
                      : options.GetOrDefault<bool>("head_overlap", true);
  const int pipeline_int = options.GetOrDefault<int>("pipeline", -1);
  pipeline_ = pipeline_int >= 0
                  ? (pipeline_int != 0)
                  : options.GetOrDefault<bool>("pipeline", true);
  const int fused_se_int = options.GetOrDefault<int>("fused_se", -1);
  fused_se_ = fused_se_int >= 0
                  ? (fused_se_int != 0)
                  : options.GetOrDefault<bool>("fused_se", true);
  const int dp4a_int8_int = options.GetOrDefault<int>("dp4a_int8", -1);
  dp4a_int8_ = dp4a_int8_int >= 0
                   ? (dp4a_int8_int != 0)
                   : options.GetOrDefault<bool>("dp4a_int8", false);
  const int flash_attn_int = options.GetOrDefault<int>("flash_attn", -1);
  flash_attn_ = flash_attn_int >= 0
                    ? (flash_attn_int != 0)
                    : options.GetOrDefault<bool>("flash_attn", false);
  const bool int8_flash_attn_default = dp4a_int8_ && !flash_attn_;
  if (options.Exists<bool>("int8_flash_attn")) {
    int8_flash_attn_ = options.Get<bool>("int8_flash_attn");
  } else if (options.Exists<int>("int8_flash_attn")) {
    int8_flash_attn_ = options.Get<int>("int8_flash_attn") != 0;
  } else if (options.Exists<bool>("sage_attn")) {
    int8_flash_attn_ = options.Get<bool>("sage_attn");
  } else if (options.Exists<int>("sage_attn")) {
    int8_flash_attn_ = options.Get<int>("sage_attn") != 0;
  } else {
    int8_flash_attn_ = int8_flash_attn_default;
  }

  ReportD3DErrors(CreateDXGIFactory1(IID_PPV_ARGS(&dxgi_factory_)),
                  "CreateDXGIFactory1");
  UINT adapter_index = 0;
  UINT found = 0;
  for (UINT i = 0;
       dxgi_factory_->EnumAdapters1(i, &adapter_) != DXGI_ERROR_NOT_FOUND;
       ++i) {
    DXGI_ADAPTER_DESC1 desc;
    adapter_->GetDesc1(&desc);
    if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) continue;
    if (found == (UINT)gpu_id) {
      std::wstring name(desc.Description);
      CERR << "directml backend selected GPU: "
           << std::string(name.begin(), name.end());
      break;
    }
    adapter_.Reset();
    ++found;
  }
  if (!adapter_) {
    throw Exception("No hardware Direct3D 12 adapter found (directml "
                    "backend, gpu=" +
                    std::to_string(gpu_id) + ").");
  }

  // #835 stage 8: debug layer + DRED take effect at device CREATION, so they
  // must be requested before D3D12CreateDevice -- and they are off unless the
  // environment asks (zero cost on normal runs). DRED breadcrumbs make a
  // device-removal post-mortem possible at all; the debug layer turns silent
  // GPU abuse into named errors.
  const bool want_debug = std::getenv("LC0_DML_DEBUGLAYER") != nullptr;
  const bool want_dred = std::getenv("LC0_DML_DRED") != nullptr;
  diagnostics_enabled_ = want_debug || want_dred;
  if (const char* s = std::getenv("LC0_DML_FENCE_TIMEOUT_S")) {
    const long secs = std::strtol(s, nullptr, 10);
    fence_timeout_ms_ =
        static_cast<DWORD>(std::clamp(secs, 1L, 3600L)) * 1000u;
  }
  if (want_debug) {
    ComPtr<ID3D12Debug> debug;
    if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&debug)))) {
      debug->EnableDebugLayer();
      debug_layer_enabled_ = true;
      CERR << "directml: D3D12 debug layer enabled (LC0_DML_DEBUGLAYER).";
    } else {
      CERR << "directml: LC0_DML_DEBUGLAYER set but D3D12GetDebugInterface "
              "failed (is the DirectX SDK / 'Graphics Tools' optional feature "
              "installed?) -- continuing without it.";
    }
  }
  if (want_dred) {
    ComPtr<ID3D12DeviceRemovedExtendedDataSettings2> dred_settings;
    if (SUCCEEDED(
            D3D12GetDebugInterface(IID_PPV_ARGS(&dred_settings)))) {
      dred_settings->SetAutoBreadcrumbsEnablement(
          D3D12_DRED_ENABLEMENT_FORCED_ON);
      dred_settings->SetPageFaultEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
      dred_enabled_ = true;
      CERR << "directml: DRED breadcrumb + page-fault collection forced on "
              "(LC0_DML_DRED).";
    } else {
      CERR << "directml: LC0_DML_DRED set but its settings interface is "
              "unavailable on this runtime.";
    }
  }

  ReportD3DErrors(
      D3D12CreateDevice(adapter_.Get(), D3D_FEATURE_LEVEL_11_0,
                        IID_PPV_ARGS(&device_)),
      "D3D12CreateDevice");
  // #835 stage 7: everything a capture tool can name, we name.
  detail::SetDebugName(device_.Get(), "lczero-dml-device");
  {
    D3D12_FEATURE_DATA_SHADER_MODEL sm = {D3D_SHADER_MODEL_6_4};
    if (SUCCEEDED(device_->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm,
                                               sizeof(sm))) &&
        sm.HighestShaderModel >= D3D_SHADER_MODEL_6_4) {
      supports_sm64_ = true;
    }
  }
  {
    D3D12_FEATURE_DATA_D3D12_OPTIONS1 opts1 = {};
    if (SUCCEEDED(device_->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1,
                                               &opts1, sizeof(opts1)))) {
      total_lane_count_ = opts1.TotalLaneCount;
      wave_lane_count_min_ = opts1.WaveLaneCountMin;
      CERR << "directml: TotalLaneCount=" << total_lane_count_
           << " WaveLaneCountMin=" << wave_lane_count_min_
           << " (waves=" << HardwareWaveCount() << ")";
    }
  }
  if (dred_enabled_) {
    // Post-hoc DRED data is read from the DEVICE, but only populated if the
    // settings were forced before creation.
    if (FAILED(device_.As(&dred_))) {
      CERR << "directml: DRED data interface unavailable on this device.";
      dred_enabled_ = false;
    }
  }
  if (debug_layer_enabled_) {
    ComPtr<ID3D12InfoQueue> info_queue;
    if (SUCCEEDED(device_.As(&info_queue))) {
      // Under a debugger, stop right at the first error-level message: the
      // call stack there IS the report. Without a debugger the break would
      // be an unhandled exception, so it stays debugger-only.
      const BOOL debugging = IsDebuggerPresent();
      info_queue->SetBreakOnSeverity(D3D12_MESSAGE_SEVERITY_CORRUPTION,
                                     debugging);
      info_queue->SetBreakOnSeverity(D3D12_MESSAGE_SEVERITY_ERROR, debugging);
    }
  }
  // Stage 8 diagnostics plumbing (see DmlDeviceContext::DumpDiagnostics).
  // #852 finding 3: a second live context LOUDLY takes attribution, and on
  // destruction active_ falls back to another still-live context instead of
  // going silent.
  if (auto* prev = active_.load()) {
    CERR << "directml: a second device context is initializing; failure "
            "snapshots will attribute to THIS one (process-wide singleton).";
  }
  ContextRegistry().push_back(this);
  active_.store(this);
  DmlSnapshotHook() = [](HRESULT hr, const char* what) {
    if (auto* ctx = DmlDeviceContext::active()) ctx->DumpDiagnostics(hr, what);
  };

  D3D12_COMMAND_QUEUE_DESC queue_desc = {};
  queue_desc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
  ReportD3DErrors(device_->CreateCommandQueue(&queue_desc,
                                              IID_PPV_ARGS(&queue_)),
                  "CreateCommandQueue");
  detail::SetDebugName(queue_.Get(), "lczero-dml-queue");

  if (std::getenv("LC0_DML_PROFILE")) {
    D3D12_QUERY_HEAP_DESC query_desc = {};
    query_desc.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
    query_desc.Count = kProfileQuerySlots;
    ReportD3DErrors(
        device_->CreateQueryHeap(&query_desc, IID_PPV_ARGS(&profile_heap_)),
        "CreateQueryHeap (profile)");
    detail::SetDebugName(profile_heap_.Get(), "lczero-dml-profile-heap");
    ReportD3DErrors(queue_->GetTimestampFrequency(&profile_frequency_),
                    "GetTimestampFrequency");
  }

  HRESULT dml_hr = E_FAIL;
  if (debug_layer_enabled_) {
    dml_hr = DMLCreateDevice(device_.Get(), DML_CREATE_DEVICE_FLAG_DEBUG,
                             IID_PPV_ARGS(&dml_device_));
    if (FAILED(dml_hr)) {
      CERR << "directml: DML debug device unavailable (is DirectML.Debug.dll "
              "installed?); falling back to the normal device.";
      dml_device_.Reset();
      dml_hr = DMLCreateDevice(device_.Get(), DML_CREATE_DEVICE_FLAG_NONE,
                               IID_PPV_ARGS(&dml_device_));
    }
  } else {
    dml_hr = DMLCreateDevice(device_.Get(), DML_CREATE_DEVICE_FLAG_NONE,
                             IID_PPV_ARGS(&dml_device_));
  }
  ReportDmlErrors(dml_hr, "DMLCreateDevice");
  if (fused_mha_) {
#if DML_TARGET_VERSION >= 0x6300
    DML_FEATURE_QUERY_FEATURE_LEVELS query = {};
    const DML_FEATURE_LEVEL requested = DML_FEATURE_LEVEL_6_3;
    query.RequestedFeatureLevelCount = 1;
    query.RequestedFeatureLevels = &requested;
    DML_FEATURE_DATA_FEATURE_LEVELS support = {};
    const HRESULT hr = dml_device_->CheckFeatureSupport(
        DML_FEATURE_FEATURE_LEVELS, sizeof(query), &query, sizeof(support),
        &support);
    if (FAILED(hr) ||
        support.MaxSupportedFeatureLevel < DML_FEATURE_LEVEL_6_3) {
      throw Exception(
          "directml backend: fused_mha=true requires "
          "DML_FEATURE_LEVEL_6_3 (DirectML 1.15.6); CheckFeatureSupport "
          "returned hr=" +
          std::to_string(static_cast<long>(hr)) + " max_level=" +
          std::to_string(
              static_cast<unsigned>(support.MaxSupportedFeatureLevel)));
    }
#else
    throw Exception(
        "directml backend: fused_mha=true requires a build with "
        "DML_TARGET_VERSION >= 0x6300");
#endif
  }
  ReportDmlErrors(
      dml_device_->CreateCommandRecorder(IID_PPV_ARGS(&recorder_)),
      "CreateCommandRecorder");

  ReportD3DErrors(device_->CreateFence(0, D3D12_FENCE_FLAG_NONE,
                                       IID_PPV_ARGS(&fence_)),
                  "CreateFence");
  fence_event_ = CreateEvent(nullptr, FALSE, FALSE, nullptr);
  if (!fence_event_) throw Exception("Failed to create fence event");

  // Descriptor slots are permanently reserved per cached binding table
  // (one per compiled operator, one per ladder batch size). A big net --
  // 10 encoders, 6 graphs each, 8 ladder sizes, ~10 descriptors per table
  // -- needs tens of thousands; 64K slots (~4-8MB heap) covers it.
  // Two binding tables per compiled operator (pipeline=true keeps one
  // immutable while the other is rebound), so double the previous 64K.
  descriptors_.Create(device_.Get(), 131072);

  // One-shot command list for weight upload at load.
  ReportD3DErrors(device_->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT,
                                                  IID_PPV_ARGS(&upload_allocator_)),
                  "CreateCommandAllocator (upload)");
  ReportD3DErrors(device_->CreateCommandList(
                      0, D3D12_COMMAND_LIST_TYPE_DIRECT, upload_allocator_.Get(),
                      nullptr, IID_PPV_ARGS(&upload_list_)),
                  "CreateCommandList (upload)");
  upload_list_->Close();
}

// ===========================================================================
// The computation wrapper (cuda's CudaNetworkComputation analogue, laid out
// like it: full class directly above the network class, network-touching
// methods defined out-of-line after DirectMlNetwork is complete).
// ===========================================================================
template <typename DataType>
class DirectMlNetworkComputation : public NetworkComputation {
 public:
  DirectMlNetworkComputation(DirectMlNetwork<DataType>* network, bool wdl,
                             bool moves_left);
  ~DirectMlNetworkComputation() override;

  // The CUDA CudaNetworkComputation pattern: expand each position's packed
  // planes into the io's mapped upload buffer AS IT IS ADDED, not in one
  // burst inside ComputeBlocking. input_mapped_ stays mapped for the io's
  // whole lifetime (per-InputsOutputs, never shared), each computation owns
  // its io, and AddInput runs on the owning search thread -- so this is
  // lock-free by construction, spreads the ~1.5ms expansion cost across the
  // AddInput calls, and removes the intermediate vector<InputPlanes> copy
  // entirely. forwardEval zeroes only the ladder's padding tail.
  void AddInput(InputPlanes&& input) override {
    // Deliberately no assert on input.size(): short input is a tolerated edge
    // (missing channels stay zero from the memset, matching the old
    // forwardEval burst path) -- a debug-only throw here would be a new
    // failure mode, not a guard.
    // The max_batch guard runs BEFORE the write (#835 stage 3): input_mapped_
    // is exactly max_batch rows deep, so without this a 257th AddInput
    // spills past the mapped upload buffer before forwardEval's own check
    // could ever fire.
    if (batch_size_ >= network_->max_batch_size_) {
      throw Exception("directml backend: AddInput beyond max_batch of " +
                      std::to_string(network_->max_batch_size_));
    }
    float* dst = inputs_outputs_->input_mapped_ +
                 (size_t)batch_size_ * kNumInputPlanes * 64;
    std::memset(dst, 0, (size_t)kNumInputPlanes * 64 * sizeof(float));
    size_t c = 0;
    for (const auto& plane : input) {
      if (c >= kNumInputPlanes) break;
      float* channel = dst + c * 64;
      for (int bit : IterateBits(plane.mask)) channel[bit] = plane.value;
      ++c;
    }
    ++batch_size_;
  }
  void ComputeBlocking() override;
  int GetBatchSize() const override { return batch_size_; }
  float GetQVal(int sample) const override {
    return wdl_ ? inputs_outputs_->value_mapped_[3 * sample] -
                      inputs_outputs_->value_mapped_[3 * sample + 2]
                : inputs_outputs_->value_mapped_[sample];
  }
  float GetDVal(int sample) const override {
    return wdl_ ? inputs_outputs_->value_mapped_[3 * sample + 1] : 0.0f;
  }
  float GetPVal(int sample, int move_id) const override {
    return inputs_outputs_
        ->policy_mapped_[sample * kNumOutputPolicy + move_id];
  }
  float GetMVal(int sample) const override {
    return moves_left_ ? inputs_outputs_->moves_left_mapped_[sample] : 0.0f;
  }

 private:
  DirectMlNetwork<DataType>* network_;
  std::unique_ptr<InputsOutputs> inputs_outputs_;
  int batch_size_ = 0;
  bool wdl_;
  bool moves_left_;
};

// ===========================================================================
// The network.
// ===========================================================================
template <typename DataType>
class DirectMlNetwork : public Network {
 public:
  DirectMlNetwork(const WeightsFile& file, const OptionsDict& options);
  ~DirectMlNetwork() override = default;

  const NetworkCapabilities& GetCapabilities() const override {
    return capabilities_;
  }
  // Search adds +1 for non-CPU backends (suggested_num_search_threads + 1),
  // so returning 1 gives 2 default search threads to feed the 2-slot pipeline.
  int GetThreads() const override { return 1; }
  bool IsCpu() const override { return false; }
  int GetMiniBatchSize() const override {
    const int waves = ctx_.HardwareWaveCount();
    const int target = waves > 0 ? waves : 80;
    return std::clamp(target, min_batch_size_, max_batch_size_);
  }
  int GetPreferredBatchStep() const override { return 1; }
  std::unique_ptr<NetworkComputation> NewComputation() override;

 private:
  friend class DirectMlNetworkComputation<DataType>;

  void forwardEval(InputsOutputs* io, int batch);

  // forwardEval's phases, named so the CUDA correspondence reads off the
  // page (CudaNetworkComputation: OnInputFilled -> forwardEval -> finishEval)
  // and each phase's contract -- which lock it needs, which side of the
  // fence it sits on -- is checkable per function instead of per line-range.
  // #835 stage 5: pure extraction, identical order and behaviour.
  int resolveLadderBatch(InputsOutputs* io, int batch);
  ID3D12GraphicsCommandList* recordOrReplay(InputsOutputs* io, int batch);
  // Split submit/wait so pipeline=true can release eval_lock_ between them and
  // let the next eval record/rebind while this one runs on the GPU.
  void submitEval(InputsOutputs* io, ID3D12GraphicsCommandList* list, int batch);
  void waitEval(InputsOutputs* io, int batch);
  void finishEval(InputsOutputs* io, int batch);
  // Only two evals may be in flight (one per binding-table slot). An io owns a
  // fixed slot; a second io sharing it waits here, not on eval_lock_.
  void AcquireTableSlot(int slot);
  void ReleaseTableSlot(int slot);
  // The GPU-side recording for one eval (everything from the transient-cursor
  // reset through Close), split out so it can run once at capture time and be
  // replayed thereafter instead of re-recorded every eval. `list` must be
  // Reset by the caller; capture is legal at any time (no DML object creation
  // -- the D3D12 allocator/list are plain objects, and every binding it bakes
  // is address-stable), under eval_lock_.
  void recordEvalInto(InputsOutputs* io, int batch,
                      ID3D12GraphicsCommandList* list,
                      std::vector<DmlRebindEntry>* rebind_sink = nullptr,
                      std::vector<std::string>* profile_marks = nullptr);
  InputsOutputs::CapturedEval& EnsureCaptured(InputsOutputs* io, int batch);
  // The batch sizes that get compiled graphs. Built once in the constructor
  // (sorted, deduplicated, clamped to [min_batch_size_, max_batch_size_], and
  // always containing GetMiniBatchSize() so the default search batch never
  // pads up). The pre-compile at load and the round-up in forwardEval MUST
  // walk the same list: this driver fails all operator creation once
  // dispatches have been recorded, so rounding a batch up to a rung that was
  // never compiled would try to compile after dispatch and fail.
  const std::vector<int>& BatchLadder() const { return batch_ladder_; }
  void FlushWeights(DmlWeightUploader& uploader);
  BaseLayer<DataType>* getLastLayer() { return network_.back().get(); }

  NetworkCapabilities capabilities_;
  DmlDeviceContext ctx_;
  MultiHeadWeights weights_;

  DmlArena weight_arena_;
  DmlArena tensor_arena_;    // three rotating slots, sub-allocated
  DmlArena scratch_arena_;   // layer scratch (KDA q/k/v, policy wq/wk...)
  // Per-dispatch DirectML internal scratch. The single arena serves the
  // default global-barrier mode; head_overlap replaces it with the ring below,
  // created after the batch ladder so each slot can be sized from the largest
  // compiled operator temporary.
  DmlArena transient_arena_;
  std::vector<std::unique_ptr<DmlArena>> transient_ring_own_;
  std::vector<DmlArena*> transient_ring_;

  std::vector<std::unique_ptr<BaseLayer<DataType>>> network_;
  BaseLayer<DataType>* encoder_last_ = nullptr;

  bool wdl_ = false;
  bool moves_left_ = false;
  bool attn_body_ = false;
  bool conv_policy_ = false;
  bool attn_policy_ = false;
  int num_blocks_ = 0;
  // Number of ResidualBlock layers actually pushed into network_; differs
  // from num_blocks_ when res_chain groups multiple blocks per graph.
  int num_res_layers_ = 0;
  int num_filters_ = 0;
  int max_batch_size_ = 256;
  int min_batch_size_ = 1;
  std::vector<int> batch_ladder_;
  // CUDA-graph analogue: record one command list per (io, batch size) and
  // replay it, instead of re-recording ~24 dispatches + rebinds per eval.
  // Backend option capture=false restores the per-eval recording path.
  bool capture_enabled_ = true;
  DmlArena smolgen_arena_;
  uint64_t scratch_bytes_ = 0;
  uint64_t tensor_slot_bytes_ = 0;
  // INT8 smolgen intermediates live in smolgen_arena_ after the max bias.
  uint64_t smolgen_scratch_bytes_ = 0;
  uint64_t smolgen_bias_bytes_ = 0;

  std::mutex eval_lock_;
  // Microseconds spent in the capture replay's VOLATILE rebind loop on the
  // last eval, reported by LC0_DML_CPU_PROFILE. Guarded by eval_lock_.
  uint64_t last_rebind_us_ = 0;
  // pipeline=true: two evals may be in flight, one per binding-table slot.
  // The slot stays busy until that eval's fence wait completes.
  std::mutex slot_mutex_;
  std::condition_variable slot_cv_;
  bool slot_busy_[2] = {false, false};
  // #835 stage 7: per-network LC0_DUMP_BODY sink (no process-global registry
  // -- two networks cannot mix dumps) and the correlation trace.
  std::vector<BodyDump> body_dumps_;
  static inline std::atomic<int> s_network_count{0};
  const int network_id_ = ++s_network_count;
  bool trace_enabled_ = std::getenv("LC0_DML_TRACE") != nullptr;
  bool cpu_profile_enabled_ =
      std::getenv("LC0_DML_CPU_PROFILE") != nullptr;
  // Correlation log line: "[dml-trace net<N> io<M> tid<T> b<B>] phase".
  // Emitted only when LC0_DML_TRACE is set in the environment (#835 stage 7);
  // silent in normal runs. Thread id + io id + fence value tie a CPU phase
  // to the submitted list and its completion.
  void DmlTrace(InputsOutputs* io, int batch, const std::string& phase) const {
    if (!trace_enabled_) return;
    CERR << "[dml-trace net" << network_id_ << " io"
         << (io ? io->io_id_ : -1) << " tid" << ::GetCurrentThreadId() << " b"
         << batch << "] " << phase;
  }
  std::mutex io_lock_;
  std::list<std::unique_ptr<InputsOutputs>> free_inputs_outputs_;
  int io_counter_ = 0;  // io ids for naming; guarded by io_lock_

  std::unique_ptr<InputsOutputs> GetInputsOutputs();
  void ReleaseInputsOutputs(std::unique_ptr<InputsOutputs> io);
};

template <typename DataType>
DirectMlNetwork<DataType>::DirectMlNetwork(const WeightsFile& file,
                                           const OptionsDict& options)
    : weights_(file.weights()) {
  const auto nf = file.format().network_format();
  using NF = pblczero::NetworkFormat;
  capabilities_ = {nf.input(), nf.output(), nf.moves_left()};

  attn_body_ = nf.network() == NF::NETWORK_ATTENTIONBODY_WITH_HEADFORMAT ||
               nf.network() == NF::NETWORK_ATTENTIONBODY_WITH_MULTIHEADFORMAT ||
               nf.network() == NF::NETWORK_KDA_HYBRID_WITH_MULTIHEADFORMAT;
  const bool conv_body =
      nf.network() == NF::NETWORK_CLASSICAL_WITH_HEADFORMAT ||
      nf.network() == NF::NETWORK_SE_WITH_HEADFORMAT;
  if (!attn_body_ && !conv_body) {
    throw Exception(
        "Network format " + NF::NetworkStructure_Name(nf.network()) +
        " is not supported by the directml backend (attention/KDA bodies and "
        "classical/SE conv towers only).");
  }
  conv_policy_ = nf.policy() == NF::POLICY_CONVOLUTION;
  attn_policy_ = nf.policy() == NF::POLICY_ATTENTION;
  if (!attn_policy_ && !conv_policy_) {
    throw Exception("Policy format " + NF::PolicyFormat_Name(nf.policy()) +
                    " is not supported by the directml backend "
                    "(POLICY_ATTENTION or POLICY_CONVOLUTION only).");
  }
  if (conv_policy_ && attn_body_) {
    throw Exception(
        "directml backend: POLICY_CONVOLUTION on an attention body is not "
        "supported.");
  }
  num_blocks_ = static_cast<int>(weights_.residual.size());
  num_filters_ = static_cast<int>(weights_.input.biases.size());
  if (attn_body_ && num_blocks_ > 0) {
    throw Exception(
        "directml backend: attention bodies with residual conv blocks are not "
        "supported.");
  }
  if (!attn_body_ && num_blocks_ == 0) {
    throw Exception(
        "directml backend: a conv tower without residual blocks is not "
        "supported.");
  }

  max_batch_size_ = std::min(1024, std::max(1, options.GetOrDefault<int>(
                                            "max_batch", 256)));
  min_batch_size_ = std::clamp(
      options.GetOrDefault<int>("min_batch", 1), 1, max_batch_size_);
  // Type-tolerant read (thread 19 step-1.5 follow-up): AddSubdictFromString
  // infers the type from the value, so "-o capture=0" lands as an INTEGER
  // while "-o capture=false" lands as a boolean -- and an unread entry of
  // either type makes CheckAllOptionsRead throw. Read whichever exists.
  const int capture_int = options.GetOrDefault<int>("capture", -1);
  capture_enabled_ =
      capture_int >= 0 ? (capture_int != 0)
                       : options.GetOrDefault<bool>("capture", true);
  if (std::getenv("LC0_DUMP_BODY") != nullptr && capture_enabled_) {
    capture_enabled_ = false;
    CERR << "directml: LC0_DUMP_BODY set; disabling capture/replay so "
            "per-eval dump readbacks remain valid.";
  }
  if (max_batch_size_ < min_batch_size_) {
    throw Exception("Max batch must not be less than min_batch setting.");
  }

  ctx_.Init(options);

  batch_ladder_ = {min_batch_size_, 2,   4,   8,   12,  16,
                   24,              32,  48,  64,  80,  96,
                   128,             192, 256, max_batch_size_,
                   GetMiniBatchSize()};
  batch_ladder_.erase(
      std::remove_if(batch_ladder_.begin(), batch_ladder_.end(),
                     [&](int b) {
                       return b < min_batch_size_ || b > max_batch_size_;
                     }),
      batch_ladder_.end());
  std::sort(batch_ladder_.begin(), batch_ladder_.end());
  batch_ladder_.erase(std::unique(batch_ladder_.begin(), batch_ladder_.end()),
                      batch_ladder_.end());


  constexpr bool fp16 = std::is_same<DataType, DmlHalf>::value;
  if (fp16 && !options.GetOrDefault<bool>("allow_broken_fp16", false)) {
    // The fp16 path compiles and runs but its numbers are garbage, not merely
    // imprecise: on MatchesBlasOnKdaMlhNet it returns policy logits up to
    // 2.67e36 against a reference maximum of 0.032, with q -0.4999 and d
    // 0.5000 -- a degenerate softmax over nonsense. fp16 cannot represent
    // 2.67e36 at all (its maximum is 65504), so this is reinterpreted bits
    // somewhere, not rounding.
    //
    // Registering a selectable backend that silently returns garbage
    // evaluations is the same failure mode that cost days on the fp32 path,
    // so it refuses to load until the numerics are fixed. Set
    // backend-opts=allow_broken_fp16=true to run it anyway while working on
    // it. The buffer-sizing work in 1491280/ebc0dcf made fp16 bindings
    // LEGAL; it did not make them correct.
    throw Exception(
        "The directml-fp16 backend is numerically broken (policy magnitudes "
        "~1e36 against a ~0.03 reference) and refuses to load. Use the fp32 "
        "'directml' backend, or pass "
        "backend-opts=allow_broken_fp16=true to work on the fp16 path.");
  }
  CERR << "Initializing directml backend (" << (fp16 ? "fp16" : "fp32")
       << ")";

  wdl_ = nf.value() == NF::VALUE_WDL;
  moves_left_ = nf.moves_left() == NF::MOVES_LEFT_V1 &&
                options.GetOrDefault<bool>("mlh", true);

  const bool mish_net =
      nf.default_activation() == NF::DEFAULT_ACTIVATION_MISH;
  const ActivationFunction act = mish_net ? ACTIVATION_MISH : ACTIVATION_RELU;
  Activations activations;
  activations.default_activation = act;
  activations.smolgen_activation =
      nf.smolgen_activation() == NF::ACTIVATION_DEFAULT
          ? act
          : static_cast<ActivationFunction>(nf.smolgen_activation());
  activations.ffn_activation =
      nf.ffn_activation() == NF::ACTIVATION_DEFAULT
          ? act
          : static_cast<ActivationFunction>(nf.ffn_activation());

  // Head selection, like the CUDA/SYCL backends.
  const std::string policy_head_name =
      options.GetOrDefault<std::string>("policy_head", "vanilla");
  if (weights_.policy_heads.count(policy_head_name) == 0) {
    throw Exception("The policy head you specified '" + policy_head_name +
                    "' does not exist in this net.");
  }
  const std::string value_head_name =
      options.GetOrDefault<std::string>("value_head", "winner");
  if (weights_.value_heads.count(value_head_name) == 0) {
    throw Exception("The value head you specified '" + value_head_name +
                    "' does not exist in this net.");
  }
  auto& policy_head = weights_.policy_heads.at(policy_head_name);
  auto& value_head = weights_.value_heads.at(value_head_name);

  const size_t elem = sizeof(DataType);
  const uint64_t max_tokens = (uint64_t)max_batch_size_ * 64;
  // Element ratio between the FP32 MHA-recurrence core (the always-FP32
  // fix, 69a9ab5 upstream) and the native DataType: 2 in an fp16 network,
  // 1 (a no-op) in an fp32 one. The MHA arena terms below are sized at
  // FP32 width, so they scale by this like every other FP32-boundary term.
  const uint64_t scale_rec = sizeof(float) / elem;

  // Scratch estimate: the largest of what the body/policy/encoder phases
  // keep alive simultaneously (mirror of the SYCL backend's
  // getMaxAttentionBodySize/getMaxKdaBodySize reasoning).
  const uint64_t emb_size = weights_.ip_emb_b.size();
  uint64_t scratch_elems = 112 + kNumPosEncodingChannels;
  for (const auto& enc : weights_.encoder) {
    uint64_t need;
    if (enc.is_kda) {
      const uint64_t KD =
          (uint64_t)weights_.encoder_head_count * enc.kda.key_dim;
      const uint64_t VD =
          (uint64_t)weights_.encoder_head_count * enc.kda.value_dim;
      need = 2 * KD + VD + enc.kda.gate_rank + emb_size +
             std::max<uint64_t>(2 * KD, VD + 3 * enc.kda.key_dim);
    } else {
      const uint64_t d_model =
          !enc.mha.q_w.empty() ? enc.mha.q_w.size() / emb_size : emb_size;
      // 3*d_model per token for the q/k/v projections in the scratch arena
      // PLUS 5*d_model for the split/merged head-transpose buffers EvalMha
      // keeps in the buffer1 tensor slot (qt/kt/vt/ctx/merged); the tensor
      // slot is sized >= scratch_bytes_, so folding both into this estimate
      // covers both arenas. An underestimate here is not a failed
      // allocation but an out-of-bounds UAV write and a removed device
      // (DXGI_ERROR_DEVICE_REMOVED surfacing at the next DML call).
      //
      // agora thread 19 #488-#493: the always-FP32 MHA core makes q/k/v/qt/
      // kt/vt/ctx/merged all genuine float32 in a fp16 network now (see
      // EvalMha/mha_qkv_compiled_/mha_attn_compiled_ in layers.cc), not
      // native elem -- scale by scale_rec like every other FP32-boundary
      // term above. A no-op in the fp32 network (scale_rec == 1 there).
      const uint64_t ffn_d1 =
          !enc.ffn.dense1_w.empty() ? enc.ffn.dense1_w.size() / emb_size : 0;
      need = std::max<uint64_t>(8 * d_model * scale_rec, ffn_d1);
    }
    scratch_elems = std::max(scratch_elems, need);
  }
  // Stage 6B: Winograd F(2x2,3x3) dynamic trunk scratch, per eval board:
  // V_q [16,16,C] int8 + row_scales [16,16] fp32 + M [16,16,C] int32 =
  // 320*C + 256 fp32 elems per board (+ 64 margin = 320*C + 320 per board).
  // scratch_elems is per token (64 tokens/board), so divide by 64 -> 5*C + 5.
  if (!fp16 && ctx_.dp4a_int8() && ctx_.supports_sm64() && DxcAvailable() &&
      !ctx_.conv_nhwc()) {
    for (const auto& res : weights_.residual) {
      if (res.conv1.winograd_f2 && res.conv2.winograd_f2) {
        const uint64_t wc = res.conv1.w_scales.size() / 16u;
        if (wc > 0 && (wc % 64u) == 0u && wc <= 192u) {
          scratch_elems = std::max(scratch_elems, 5u * wc + 5u);
        }
      }
    }
  }
  // Policy encoders need the same treatment the body loop gives MHA
  // encoders, and did not have it: the terms below size the wq/wk/scores
  // layout and the LayerNorm temporaries, but nothing covered the policy
  // encoder's own q/k/v scratch (3 * d_model) or its buffer1 carve-up
  // (5 * d_model). Unlike the body path, AttentionPolicyHead::Eval starts
  // that carve-up at output + AlignUp(scratch_bytes_ / 2), half a scratch
  // into the slot, so the slot must hold scratch/2 + 5 * d_model. Since the
  // slot is sized >= scratch_bytes_, requiring scratch >= 10 * d_model makes
  // that hold by construction (scratch/2 + 5*d_model <= scratch <= slot) and
  // covers the 3 * d_model of q/k/v as well.
  const uint64_t pol_emb = policy_head.ip_pol_b.size();
  for (const auto& enc : policy_head.pol_encoder) {
    const uint64_t pol_d = (!enc.mha.q_w.empty() && pol_emb != 0)
                               ? enc.mha.q_w.size() / pol_emb
                               : pol_emb;
    // Same always-FP32 MHA core scaling as the body loop's MHA term above --
    // pol_encoder blocks are EncoderBlock<DataType>::EvalMha too.
    scratch_elems = std::max(scratch_elems, 10 * pol_d * scale_rec);
  }
  scratch_elems = std::max(
      {scratch_elems,
       2 * policy_head.ip2_pol_b.size() + 64,
       // Dynamic-row INT8 policy GEMMs (QCALv2 attention-policy sites):
       // per-token packed input (max(in_c, E)/4 words) + row scales.
       (std::max(attn_body_ ? emb_size : (uint64_t)num_filters_,
                 (uint64_t)policy_head.ip_pol_b.size()) /
            4 +
        1),
       // Promotion INT8 GEMM (ip4_pol P3d) plus the wq/wk/scores and dyn
       // regions it follows in scratch: all three are simultaneously live,
       // so this term covers their sum per token (the max above only holds
       // the largest single region).
       (2 * (uint64_t)policy_head.ip2_pol_b.size() + 64 +
        (std::max(attn_body_ ? emb_size : (uint64_t)num_filters_,
                  (uint64_t)policy_head.ip_pol_b.size()) /
             4 +
         1) +
        ((uint64_t)policy_head.ip2_pol_b.size() / 4 + 1 + 4)),
       // Dynamic per-position INT8 policy convs: padded NHWC + pos scales.
       (conv_policy_ && policy_head.policy1.has_int8 &&
                policy_head.policy.has_int8
            // Sized for the widest policy conv input (policy1 reads the
            // tower, policy2 reads policy1's output).
            ? (uint64_t)(100 *
                             (std::max(
                                 {num_filters_,
                                  static_cast<int>(
                                      policy_head.policy1.biases.size()),
                                  static_cast<int>(
                                      policy_head.policy.biases.size())}) /
                              4) +
                         64)
            : (uint64_t)0),
       emb_size + 64 + 64 /* dense concat */,
       // Fused-LayerNorm temporaries. Splitting each encoder tail at its
       // LayerNorms (see LayerNormLayer) leaves two [tokens, C] buffers
       // alive across the split graphs. They are carved out of the scratch
       // arena's second half -- which is `scratch_bytes_` bytes, i.e.
       // max_tokens * scratch_elems elements -- so scratch_elems must cover
       // 2 * C for every C a LayerNorm is applied at. Underestimating here
       // is not a failed allocation but an out-of-bounds UAV write.
       2 * emb_size,
       2 * policy_head.ip_pol_b.size()});
  scratch_bytes_ = max_tokens * scratch_elems * elem;

  // Tensor slots: at least the largest layer output, the raw input, and
  // half the scratch each (buffer1/buffer2 live in the input2 slot, like
  // the SYCL backend's tensor_mem_[3] rotation).
  uint64_t max_layer_bytes =
      (uint64_t)max_batch_size_ * kNumInputPlanes * 64 * sizeof(float);
  // (layer outputs are all <= tokens*max(embed, filters, pol_map); compute
  // exactly. Conv policy conv2 writes pol_ch*64 per sample; body outputs are
  // num_filters_*64 per sample. The attention policy map needs 4288 rows.)
  const uint64_t emb = weights_.ip_emb_b.size();
  const uint64_t pol_ch =
      conv_policy_ ? (uint64_t)policy_head.policy.biases.size() : 0;
  const uint64_t max_channels =
      std::max({emb, (uint64_t)4288, (uint64_t)num_filters_, pol_ch});
  max_layer_bytes = std::max(
      {max_layer_bytes, max_tokens * max_channels * elem, scratch_bytes_});
  tensor_slot_bytes_ = max_layer_bytes;

  // Belt-and-braces on the policy encoder carve-up, in exact bytes.
  //
  // The body path needs no such check: its scratch term is already 8 *
  // d_model (3 for q/k/v, 5 for the buffer1 carve-up) and the slot is sized
  // >= scratch_bytes_, so any 5 * d_model requirement is satisfied by
  // construction. An earlier version of this block asserted that anyway and
  // was therefore a tautology; it also derived a "breaks at d_model >= 858"
  // threshold by holding the slot at 4288 while growing d_model, which is
  // wrong because the slot grows with d_model through exactly that scratch
  // term.
  //
  // The policy path is the one that was uncovered, and the scratch term
  // above now fixes it. This asserts the resulting inequality in the bytes
  // AttentionPolicyHead::Eval actually uses -- AlignUp(scratch_bytes_ / 2),
  // not a truncating scratch_elems / 2 -- so that a future change to either
  // side is caught rather than assumed.
  for (const auto& enc : policy_head.pol_encoder) {
    const uint64_t pol_d = (!enc.mha.q_w.empty() && pol_emb != 0)
                               ? enc.mha.q_w.size() / pol_emb
                               : pol_emb;
    const uint64_t needed =
        AlignUp(scratch_bytes_ / 2) + 5 * max_tokens * pol_d * elem;
    if (needed > tensor_slot_bytes_) {
      throw Exception(
          "directml backend: this net's policy encoder needs " +
          std::to_string(needed) + " bytes of tensor slot but only " +
          std::to_string(tensor_slot_bytes_) + " are sized (policy d_model " +
          std::to_string(pol_d) + ", max_batch " +
          std::to_string(max_batch_size_) + ").");
    }
    const uint64_t qkv_needed = 3 * max_tokens * pol_d * elem;
    if (qkv_needed > scratch_bytes_) {
      throw Exception(
          "directml backend: this net's policy encoder needs " +
          std::to_string(qkv_needed) + " bytes of scratch for q/k/v but only " +
          std::to_string(scratch_bytes_) + " are sized (policy d_model " +
          std::to_string(pol_d) + ").");
    }
  }

  const uint64_t tensor_arena_bytes = 3 * tensor_slot_bytes_;

  // Weight arena: sized from the parsed weights' serialized size -- a
  // tight upper bound on the float data (the hand-written per-field
  // estimate missed real-net arrays: smolgen, the unselected value/policy
  // heads, preprocess layers -- and exhausted the arena on real nets).
  // INT8 nets decode one byte per weight to a float at upload, so their
  // decoded footprint is about 4x the serialized INT8 bytes; the old 2x
  // bound exhausted the arena on the W8A8 T79 net (1327104 bytes over).
  const uint64_t weight_multiplier =
      file.weights().has_int8_calibration() ? 6 : 2;
  const uint64_t weight_arena_bytes =
      (uint64_t)file.weights().OutputAsString().size() * weight_multiplier +
      (16 << 20);
  weight_arena_.Create(ctx_.device(), weight_arena_bytes, "weights",
                       D3D12_RESOURCE_STATE_COPY_DEST);

  // Only the generated [N, H, 64, 64] attention bias crosses a dispatch
  // boundary now; the compress/dense1/dense2 intermediates live inside the
  // single Smolgen graph. Only one encoder's bias is live at a time, so this
  // is a max over encoders, not a sum. The dynamic-row INT8 path keeps its
  // per-eval intermediates in the same arena after the max bias (same
  // one-encoder-live argument).
  uint64_t smolgen_bytes = 0;
  for (const auto& enc : weights_.encoder) {
    if (!enc.mha.has_smolgen || enc.is_kda) continue;
    const uint64_t need = AlignUp((uint64_t)max_batch_size_ *
                                  weights_.encoder_head_count * 64 * 64 * elem);
    smolgen_bytes = std::max(smolgen_bytes, need);
    if (file.weights().has_int8_calibration()) {
      const auto& smol = enc.mha.smolgen;
      const uint64_t E = emb;
      const uint64_t Cc =
          E != 0 ? smol.compress.size() / E : 0;
      const uint64_t D1 = smol.dense1_b.size();
      const uint64_t D2 = smol.dense2_b.size();
      const uint64_t H = weights_.encoder_head_count;
      if (E != 0 && Cc != 0 && D1 != 0 && D2 != 0 && H != 0) {
        smolgen_scratch_bytes_ = std::max(
            smolgen_scratch_bytes_,
            EncoderBlock<DataType>::SmolgenInt8ScratchBytes(
                max_batch_size_, static_cast<int>(H), static_cast<int>(E),
                static_cast<int>(Cc), static_cast<int>(D1),
                static_cast<int>(D2)));
      }
    }
  }
  // A zero-size committed resource is invalid; keep one aligned block so the
  // arena is always bindable even for nets without smolgen.
  smolgen_arena_.Create(
      ctx_.device(),
      std::max<uint64_t>(smolgen_bytes + smolgen_scratch_bytes_, 256),
      "smolgen");
  smolgen_bias_bytes_ = smolgen_bytes;

  tensor_arena_.Create(ctx_.device(), tensor_arena_bytes, "tensors");
  scratch_arena_.Create(ctx_.device(), scratch_bytes_ * 2, "scratch");
  // The transient arena is created after the batch ladder below, sized from
  // the operators actually compiled (head_overlap uses a three-slot ring
  // instead). It used to be a fixed 256MB, sized for the MHA attention
  // graph's [B=N*H,64,64] scores + softmax temporaries (~134MB at max batch
  // with 16 heads).

  DmlWeightUploader uploader(&weight_arena_);

  const bool is_pe_dense =
      nf.input_embedding() == NF::INPUT_EMBEDDING_PE_DENSE;

  // Same check the reference performs. DirectML uploads these tensors by
  // size (layers.cc:1203, 1209), so an absent one yields a zero-byte arena
  // allocation that a WeightChannel then reads across -- a potential invalid
  // read rather than the reference's outright fault, which is a worse way to
  // find out.
  ValidateEmbeddingNormWeights(weights_, is_pe_dense);
  const std::vector<int> kda_directions(nf.kda_directions().begin(),
                                        nf.kda_directions().end());
  // Reject anything the traversal table does not cover. Without this an
  // unknown direction silently fell through to plain rank order, so a net
  // trained with one would load, run, and return quietly wrong evaluations.
  for (const int direction : kda_directions) {
    if (direction < 1 || direction > 16) {
      throw Exception(
          "directml backend: unsupported KDA traversal direction " +
          std::to_string(direction) + " (expected 1-16).");
    }
  }

  // Build the topology, in execution order (network_cuda.cc's "2. Build the
  // network, and copy the weights to GPU memory").
  if (!attn_body_) {
    auto input_conv = std::make_unique<ConvLayer<DataType>>(
        nullptr, num_filters_, 8, 8, 3, true, act, weights_.input.weights,
        weights_.input.biases, uploader, /*input_nhwc=*/false,
        /*output_nhwc=*/ctx_.conv_nhwc());
    network_.emplace_back(std::move(input_conv));
    const size_t total_res = weights_.residual.size();
    const size_t chunk = ctx_.res_chain() <= 0
                             ? total_res
                             : static_cast<size_t>(ctx_.res_chain());
    for (size_t i = 0; i < total_res; i += chunk) {
      const size_t count = std::min(chunk, total_res - i);
      auto block = std::make_unique<ResidualBlock<DataType>>(
          getLastLayer(), num_filters_, weights_.residual, i, count, act,
          uploader, ctx_);
      network_.emplace_back(std::move(block));
      ++num_res_layers_;
    }
    encoder_last_ = getLastLayer();
  } else {
    auto body = std::make_unique<AttentionBody<DataType>>(
        weights_, uploader, activations, 0, kNumInputPlanes, max_batch_size_,
        is_pe_dense, kda_directions, ctx_, fp16);
    network_.emplace_back(std::move(body));
    encoder_last_ = getLastLayer();
  }
  if (attn_policy_) {
    auto head = std::make_unique<AttentionPolicyHead<DataType>>(
        getLastLayer(), policy_head, uploader, attn_body_, act, max_batch_size_,
        ctx_, fp16, kda_directions);
    network_.emplace_back(std::move(head));
    auto policymap = std::make_unique<PolicyMapLayer<DataType>>(
        getLastLayer(), 64 * 64 + 8 * 24, true, kAttnPolicyMap, uploader);
    network_.emplace_back(std::move(policymap));
  } else {
    // Conv-tower policy convs stay on the FP32 path: the dynamic per-position
    // INT8 form (Dp4aPolicyConvLayer, retained in layers.{h,cc} for future
    // nets) shows no ABBA win here (T74 qcalv2 3578 vs qcalv1 3624 NPS,
    // -1.3% within run noise; the extra quantize dispatches cost more than
    // INT8 saves at these shapes), while accuracy is at parity either way
    // (T74 qcalv2 94.7% vs qcalv1 94.3% top1).
    auto policy1 = std::make_unique<ConvLayer<DataType>>(
        getLastLayer(), num_filters_, 8, 8, 3, true, act,
        policy_head.policy1.weights, policy_head.policy1.biases, uploader,
        /*input_nhwc=*/ctx_.conv_nhwc(), /*output_nhwc=*/ctx_.conv_nhwc());
    network_.emplace_back(std::move(policy1));
    const int pol_ch = static_cast<int>(policy_head.policy.biases.size());
    auto policy2 = std::make_unique<ConvLayer<DataType>>(
        getLastLayer(), pol_ch, 8, 8, 3, true, ACTIVATION_NONE,
        policy_head.policy.weights, policy_head.policy.biases, uploader,
        /*input_nhwc=*/ctx_.conv_nhwc(), /*output_nhwc=*/false);
    network_.emplace_back(std::move(policy2));
    auto policymap = std::make_unique<PolicyMapLayer<DataType>>(
      getLastLayer(), 73 * 8 * 8, false, kConvPolicyMap, uploader);
    network_.emplace_back(std::move(policymap));
  }
  {
    auto head = std::make_unique<ValueHead<DataType>>(
        encoder_last_, value_head, uploader, attn_body_, wdl_, act, ctx_,
        fp16);
    network_.emplace_back(std::move(head));
  }
  if (moves_left_) {
    // T1 W8A8 INT8 payload for the MLH head (kind 20); null keeps FP32.
    MlhInt8 mlh_int8;
    mlh_int8.has_w0 = weights_.has_ip_mov_int8;
    mlh_int8.has_w1 = weights_.has_ip1_mov_int8;
    mlh_int8.has_w2 = weights_.has_ip2_mov_int8;
    mlh_int8.w0_i8 = weights_.ip_mov_w_i8;
    mlh_int8.w1_i8 = weights_.ip1_mov_w_i8;
    mlh_int8.w2_i8 = weights_.ip2_mov_w_i8;
    mlh_int8.w0_scales = weights_.ip_mov_w_scales;
    mlh_int8.w1_scales = weights_.ip1_mov_w_scales;
    mlh_int8.w2_scales = weights_.ip2_mov_w_scales;
    mlh_int8.w0_act_scale = weights_.ip_mov_act_scale;
    mlh_int8.w0_act_zp = weights_.ip_mov_act_zp;
    mlh_int8.w1_act_scale = weights_.ip1_mov_act_scale;
    mlh_int8.w1_act_zp = weights_.ip1_mov_act_zp;
    mlh_int8.w0_dynamic = weights_.ip_mov_dynamic_act;
    mlh_int8.w1_dynamic = weights_.ip1_mov_dynamic_act;
    mlh_int8.w2_dynamic = weights_.ip2_mov_dynamic_act;
    // One graph for the whole chain; as three layers it was three dispatches
    // per eval, and batch-1 eval time is dispatch-latency-bound.
    auto mlh = std::make_unique<MovesLeftHead<DataType>>(
        encoder_last_, weights_.moves_left, attn_body_, weights_.ip_mov_w,
        weights_.ip_mov_b, weights_.ip1_mov_w, weights_.ip1_mov_b,
        weights_.ip2_mov_w, weights_.ip2_mov_b, uploader, act, ctx_, fp16,
        &mlh_int8);
    network_.emplace_back(std::move(mlh));
  }

  FlushWeights(uploader);

  // Zero the activation arenas once at load, mirroring the SYCL backend's
  // memset of tensor_mem_[i]: padding rows and any region a graph doesn't
  // fully overwrite then read back as zeros instead of undefined memory.
  {
    ReportD3DErrors(ctx_.upload_allocator()->Reset(), "Reset (clear)");
    ReportD3DErrors(
        ctx_.upload_list()->Reset(ctx_.upload_allocator(), nullptr),
        "Reset (clear list)");
    // One zeroed staging buffer shared by both arenas. It MUST outlive the
    // Execute+Wait below: the recorded CopyBufferRegions read from it on the
    // GPU timeline, so releasing it at the end of a per-arena loop iteration
    // (before execution) hands the GPU freed memory and hangs the device.
    static constexpr uint64_t kChunk = 16 << 20;
    ComPtr<ID3D12Resource> zeros = detail::CreateBuffer(
        ctx_.device(), kChunk, D3D12_HEAP_TYPE_UPLOAD,
        D3D12_RESOURCE_STATE_GENERIC_READ);
    {
      uint8_t* z = nullptr;
      zeros->Map(0, nullptr, reinterpret_cast<void**>(&z));
      std::memset(z, 0, kChunk);
      zeros->Unmap(0, nullptr);
    }
    for (DmlArena* arena : {&tensor_arena_, &scratch_arena_}) {
      // No ClearUnorderedAccessView for buffers in D3D12 -- clear with an
      // upload-heap source copy in kChunk pieces from the shared staging.
      D3D12_RESOURCE_BARRIER to_copy = {};
      to_copy.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
      to_copy.Transition.pResource = arena->resource();
      to_copy.Transition.StateBefore =
          D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
      to_copy.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_DEST;
      ctx_.upload_list()->ResourceBarrier(1, &to_copy);
      for (uint64_t off = 0; off < arena->size(); off += kChunk) {
        const uint64_t bytes = std::min(kChunk, arena->size() - off);
        ctx_.upload_list()->CopyBufferRegion(arena->resource(), off,
                                            zeros.Get(), 0, bytes);
      }
      D3D12_RESOURCE_BARRIER to_uav = to_copy;
      to_uav.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
      to_uav.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
      ctx_.upload_list()->ResourceBarrier(1, &to_uav);
    }
    ReportD3DErrors(ctx_.upload_list()->Close(), "Close (clear)");
    ID3D12CommandList* lists[] = {ctx_.upload_list()};
    ctx_.queue()->ExecuteCommandLists(1, lists);
    const uint64_t fence_value = ctx_.NextUploadFenceValue();
    ReportD3DErrors(ctx_.queue()->Signal(ctx_.fence(), fence_value),
                    "Signal (clear)");
    ctx_.WaitForFence(ctx_.fence(), fence_value);
  }

  // Pre-compile every layer for a ladder of batch sizes NOW, at load: this
  // driver fails all DML operator creation with bogus errors once
  // dispatches have been recorded (docs/directml-handoff.md section 3), so
  // nothing may be compiled after the first batch runs. forwardEval rounds
  // each batch UP to the ladder.
  for (int b : BatchLadder()) {
    if (b < min_batch_size_ || b > max_batch_size_) continue;
    DmlExecScope pre(ctx_, nullptr, &transient_arena_, &smolgen_arena_);
    for (auto& layer : network_) layer->EnsureCompiled(b, pre);
  }

  // Transient sizing must wait for the ladder above: it is the max
  // TemporaryResourceSize over every compiled rung.
  const uint64_t max_transient =
      AlignUp(std::max<uint64_t>(ctx_.MaxTransientBytes(), 256));
  if (ctx_.head_overlap()) {
    // Independent scratch resources for the three dispatches recorded back to
    // back without barriers (policy map, value, moves left).
    static constexpr const char* kSlotNames[3] = {
        "transient-slot-0", "transient-slot-1", "transient-slot-2"};
    for (int i = 0; i < 3; ++i) {
      auto arena = std::make_unique<DmlArena>();
      arena->Create(ctx_.device(), max_transient, kSlotNames[i]);
      ctx_.note_committed(max_transient);
      transient_ring_own_.push_back(std::move(arena));
    }
    for (auto& arena : transient_ring_own_) {
      transient_ring_.push_back(arena.get());
    }
    if (std::getenv("LC0_DML_MEM")) {
      CERR << "directml: transient ring slots=3 slot_bytes=" << max_transient;
    }
  } else {
    transient_arena_.Create(ctx_.device(), max_transient, "transient");
    if (std::getenv("LC0_DML_MEM")) {
      CERR << "directml: transient arena bytes=" << max_transient;
    }
  }

  // Initialize every compiled operator exactly once, now that the batch
  // ladder is complete and nothing further will be compiled. The upload list
  // is closed here, so reset it before recording the initializer dispatch.
  {
    ReportD3DErrors(ctx_.upload_allocator()->Reset(), "Reset (init ops)");
    ReportD3DErrors(ctx_.upload_list()->Reset(ctx_.upload_allocator(), nullptr),
                    "Reset (init ops list)");
    ctx_.InitializeCompiledOperators(ctx_.upload_list());
    ReportD3DErrors(ctx_.upload_list()->Close(), "Close (init ops)");
    ID3D12CommandList* lists[] = {ctx_.upload_list()};
    ctx_.queue()->ExecuteCommandLists(1, lists);
    const uint64_t fence_value = ctx_.NextUploadFenceValue();
    ReportD3DErrors(ctx_.queue()->Signal(ctx_.fence(), fence_value),
                    "Signal (init ops)");
    ctx_.WaitForFence(ctx_.fence(), fence_value);
    ctx_.ReleaseInitTemp();
  }

  // Pre-allocate the primary InputsOutputs and pre-record command lists across
  // the ladder at load time so the search loop sees zero recording latency.
  auto io = GetInputsOutputs();
  if (capture_enabled_) {
    // Every captured list's commands reference this io's binding-table slot.
    ctx_.set_active_table_slot(io->table_slot_);
    for (int b : BatchLadder()) {
      if (b < min_batch_size_ || b > max_batch_size_) continue;
      try {
        EnsureCaptured(io.get(), b);
      } catch (const Exception& e) {
        capture_enabled_ = false;
        CERR << "directml: capture pre-recording failed for batch " << b
             << " (" << e.what()
             << ") -- falling back to per-eval recording.";
        break;
      }
    }
  }
  ReleaseInputsOutputs(std::move(io));
  // #835 stage 8: LC0_DML_MEM=1 prints the arena/pool/committed/budget
  // snapshot once at load (and it rides along on every Report* failure).
  if (std::getenv("LC0_DML_MEM")) {
    ctx_.DumpDiagnostics(S_OK, "post-load telemetry");
  }
}

template <typename DataType>
void DirectMlNetwork<DataType>::FlushWeights(DmlWeightUploader& uploader) {
  constexpr bool fp16 = std::is_same<DataType, DmlHalf>::value;
  // Gather total bytes, fill one mapped staging buffer (converting fp32 ->
  // DataType for float weight entries; raw entries such as the gather
  // indices are copied verbatim), record one command list of copies, then
  // flip the weight arena to UAV.
  uint64_t total = 0;
  for (const auto& p : uploader.pending()) total += AlignUp(p.bytes);
  ComPtr<ID3D12Resource> staging = detail::CreateBuffer(
      ctx_.device(), total ? total : 256, D3D12_HEAP_TYPE_UPLOAD,
      D3D12_RESOURCE_STATE_GENERIC_READ);
  uint8_t* mapped = nullptr;
  staging->Map(0, nullptr, reinterpret_cast<void**>(&mapped));

  ReportD3DErrors(ctx_.upload_allocator()->Reset(), "Reset (upload)");
  ReportD3DErrors(
      ctx_.upload_list()->Reset(ctx_.upload_allocator(), nullptr),
      "Reset (upload list)");

  uint64_t cursor = 0;
  for (const auto& p : uploader.pending()) {
    uint8_t* dst_ptr = mapped + cursor;
    if (fp16 && p.is_float) {
      const float* fsrc = reinterpret_cast<const float*>(p.owned.data());
      DmlHalf* hdst = reinterpret_cast<DmlHalf*>(dst_ptr);
      const size_t n = p.bytes / 4;
      for (size_t i = 0; i < n; ++i) hdst[i] = DmlHalf(fsrc[i]);
    } else {
      std::memcpy(dst_ptr, p.owned.data(), p.bytes);
    }
    ctx_.upload_list()->CopyBufferRegion(weight_arena_.resource(),
                                         p.dest.offset, staging.Get(), cursor,
                                         p.bytes);
    cursor += AlignUp(p.bytes);
  }
  staging->Unmap(0, nullptr);

  if (total) {
    D3D12_RESOURCE_BARRIER barrier = {};
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier.Transition.pResource = weight_arena_.resource();
    barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
    barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    ctx_.upload_list()->ResourceBarrier(1, &barrier);
  }
  ReportD3DErrors(ctx_.upload_list()->Close(), "Close (upload)");
  ID3D12CommandList* lists[] = {ctx_.upload_list()};
  ctx_.queue()->ExecuteCommandLists(1, lists);
  const uint64_t fence_value = ctx_.NextUploadFenceValue();
  ReportD3DErrors(ctx_.queue()->Signal(ctx_.fence(), fence_value),
                  "Signal (upload)");
  ctx_.WaitForFence(ctx_.fence(), fence_value);
}

template <typename DataType>
std::unique_ptr<InputsOutputs> DirectMlNetwork<DataType>::GetInputsOutputs() {
  std::lock_guard<std::mutex> lock(io_lock_);
  if (free_inputs_outputs_.empty()) {
    auto io = std::make_unique<InputsOutputs>(ctx_.device(), max_batch_size_,
                                              wdl_, moves_left_, io_counter_++,
                                              ctx_.profile_heap() != nullptr);
    ctx_.note_committed(io->committed_bytes_);  // stage 8 accounting
    return io;
  }
  auto io = std::move(free_inputs_outputs_.front());
  free_inputs_outputs_.pop_front();
  return io;
}

template <typename DataType>
void DirectMlNetwork<DataType>::ReleaseInputsOutputs(
    std::unique_ptr<InputsOutputs> io) {
  // #835 stage 4: io may only re-enter the free list after its GPU work is
  // complete -- every current path fences before returning here, so this is
  // a self-healing enforcement of that invariant, not a new wait in
  // practice. If it ever fires, the next holder's recording would race the
  // previous one's execution.
  if (io->fence_->GetCompletedValue() < io->fence_value_) {
    CERR << "directml: InputsOutputs returned before GPU completion -- "
            "waiting (release-path violation; report this)";
    ctx_.WaitForFence(io->fence_.Get(), io->fence_value_);
  }
  std::lock_guard<std::mutex> lock(io_lock_);
  free_inputs_outputs_.push_back(std::move(io));
}

// Phase 1 (host side, lock-free): clamp to [min_batch, max_batch], round up
// to the pre-compiled ladder, and zero the padding tail this io's upload
// buffer just gained. Returns the rung actually evaluated.
template <typename DataType>
int DirectMlNetwork<DataType>::resolveLadderBatch(InputsOutputs* io,
                                                   int batch) {
  const int samples = batch;
  batch = std::max(batch, min_batch_size_);
  // A batch above the top rung would fall straight through the loop below
  // with its size unchanged, and the record-time gate would then refuse an
  // eval for a size the load-time pre-compile never saw -- compilation after
  // dispatch, which this driver answers with bogus errors for every
  // subsequent operator. The arenas are sized for max_batch too, so this
  // cannot be served by padding either. Fail loudly instead.
  if (batch > max_batch_size_) {
    throw Exception("directml backend asked to evaluate a batch of " +
                    std::to_string(batch) + ", above the configured max_batch of " +
                    std::to_string(max_batch_size_) +
                    "; raise max_batch so its graphs are compiled at load.");
  }
  // Round UP to the pre-compiled ladder: only these sizes have graphs (see
  // the pre-compile at load -- post-dispatch compilation fails on this
  // driver). The layers are row/batch independent, so extra padding rows
  // are harmless; buffers are sized for max_batch.
  for (int b : BatchLadder()) {
    if (b >= batch) { batch = std::clamp(b, min_batch_size_, max_batch_size_); break; }
  }
  // Plane expansion now happens at AddInput time in the computation class
  // (the CUDA CudaNetworkComputation pattern): each sample's NCHW block is
  // written into this io's mapped upload buffer as it is added, lock-free,
  // with no intermediate vector copy -- a strict superset of the old
  // hoist-out-of-the-lock optimization, which this replaces. Only the
  // ladder's PADDING TAIL (rows the round-up added between the real sample
  // count and the rung) is zeroed here. Rows are batch-independent so pad
  // contents cannot reach real outputs, but a zeroed tail matches the old
  // whole-batch memset and keeps uninitialized upload-heap bytes out of the
  // graph entirely.
  if (batch > samples) {
    std::memset(io->input_mapped_ + (size_t)samples * kNumInputPlanes * 64, 0,
                (size_t)(batch - samples) * kNumInputPlanes * 64 *
                    sizeof(float));
  }
  return batch;
}

template <typename DataType>
void DirectMlNetwork<DataType>::forwardEval(InputsOutputs* io, int batch) {
  DmlTrace(io, batch, "enter");
  batch = resolveLadderBatch(io, batch);
  // The profile query heap and the LC0_DUMP_BODY sink are shared by every
  // eval, so two in-flight evals would interleave their marks/dumps. Keep
  // those debug tools on the serial path.
  const bool pipelined = ctx_.pipeline() && !ctx_.profile_heap() &&
                         std::getenv("LC0_DUMP_BODY") == nullptr;
  const int slot = io->table_slot_;
  struct SlotGuard {
    SlotGuard(DirectMlNetwork* net_in, int slot_in, bool held_in)
        : net(net_in), slot(slot_in), held(held_in) {}
    ~SlotGuard() {
      if (held) net->ReleaseTableSlot(slot);
    }
    DirectMlNetwork* net;
    int slot;
    bool held;
  } slot_guard(this, slot, pipelined);

  std::chrono::steady_clock::time_point t0, t1, t2, t3, t4;
  if (cpu_profile_enabled_) t0 = std::chrono::steady_clock::now();
  if (pipelined) AcquireTableSlot(slot);

  {
    std::lock_guard<std::mutex> guard(eval_lock_);
    DmlTrace(io, batch, "locked");
    ctx_.set_active_table_slot(slot);
    ID3D12GraphicsCommandList* list = recordOrReplay(io, batch);
    if (cpu_profile_enabled_) t1 = std::chrono::steady_clock::now();
    submitEval(io, list, batch);
    if (cpu_profile_enabled_) t2 = std::chrono::steady_clock::now();
    // Non-pipelined keeps the historical fence wait under the lock: the next
    // eval may not rebind the shared tables until this GPU work is done.
    if (!pipelined) waitEval(io, batch);
    if (cpu_profile_enabled_) t3 = std::chrono::steady_clock::now();
  }
  if (pipelined) {
    // Wait outside the lock: the next eval can already be recording/rebinding
    // the other table slot. This waits on the io's own event, never the
    // context's shared upload/init event.
    waitEval(io, batch);
    if (cpu_profile_enabled_) t3 = std::chrono::steady_clock::now();
  }

  // The dump vector is shared by every eval; drain it under the lock so a
  // concurrent recording cannot append into (or lose) this eval's dumps.
  if (const char* prefix = getenv("LC0_DUMP_BODY")) {
    std::lock_guard<std::mutex> guard(eval_lock_);
    for (auto& d : body_dumps_) {
      const float* p = nullptr;
      d.readback->Map(0, nullptr,
                      const_cast<void**>(reinterpret_cast<const void**>(&p)));
      std::ofstream f(std::string(prefix) + ".dml." + d.stage + ".bin",
                      std::ios::binary);
      f.write(reinterpret_cast<const char*>(p), d.bytes);
      d.readback->Unmap(0, nullptr);
    }
    body_dumps_.clear();
  }

  if (pipelined) {
    slot_guard.held = false;
    ReleaseTableSlot(slot);
  }

  // CPU WDL softmax / profile drain run without eval_lock_, so the next
  // search thread can start recording while this one finishes.
  finishEval(io, batch);
  if (cpu_profile_enabled_) {
    t4 = std::chrono::steady_clock::now();
    const auto us = [](auto start, auto end) {
      return std::chrono::duration_cast<std::chrono::microseconds>(end - start)
          .count();
    };
    CERR << "LC0_DML_CPU_PROFILE batch=" << batch
         << " record_or_replay_us=" << us(t0, t1)
         << " rebind_us=" << last_rebind_us_
         << " submit_us=" << us(t1, t2) << " wait_us=" << us(t2, t3)
         << " finish_eval_us=" << us(t3, t4) << " total_us=" << us(t0, t4);
  }
  DmlTrace(io, batch, "done");
}

template <typename DataType>
void DirectMlNetwork<DataType>::AcquireTableSlot(int slot) {
  std::unique_lock<std::mutex> lock(slot_mutex_);
  slot_cv_.wait(lock, [&] { return !slot_busy_[slot]; });
  slot_busy_[slot] = true;
}

template <typename DataType>
void DirectMlNetwork<DataType>::ReleaseTableSlot(int slot) {
  {
    std::lock_guard<std::mutex> lock(slot_mutex_);
    slot_busy_[slot] = false;
  }
  slot_cv_.notify_all();
}

// Phase 2: produce a closed-but-unsubmitted command list for this (io, rung)
// -- replay of the capture if this io has one (after re-applying its own
// bindings; see #839), else the legacy per-eval recording. May be extended
// later to queue-capture across the whole ladder.
template <typename DataType>
ID3D12GraphicsCommandList* DirectMlNetwork<DataType>::recordOrReplay(
    InputsOutputs* io, int batch) {
  // This io's lists are only ever recorded/replayed against its own table
  // pair member; eval_lock_ (or single-threaded load) makes setting it safe.
  ctx_.set_active_table_slot(io->table_slot_);
  // Capture/replay: on the capture path the list for this (io, batch) is
  // recorded once (lazily, first eval at this size) and every later eval is
  // ExecuteCommandLists of the same recording plus the VOLATILE rebind loop
  // -- no re-recording, no bounds work (~1ms/eval saved, the largest share
  // of non-GPU time at small batches; the rebind is microseconds).
  // capture=false keeps the original path.
  ID3D12GraphicsCommandList* list = nullptr;
  if (capture_enabled_) {
    // GRACEFUL DEGRADATION (thread 19, step 1.5 follow-up): on this driver,
    // creating and Resetting a FRESH command list after DML initializer
    // dispatches have executed fails with E_FAIL ("capture reset failed"),
    // which took the whole parity suite down at backend creation. Capture is
    // an optimization, not a requirement: on failure, disable it
    // network-wide and fall back to the proven per-eval recording path.
    try {
      InputsOutputs::CapturedEval& cap = EnsureCaptured(io, batch);
      io->active_profile_marks_ = &cap.profile_marks;
      // VOLATILE descriptors make the table contents AT EXECUTION
      // authoritative, so replay must re-apply this io's own bindings -- the
      // shared per-op tables may have been re-bound by another io's capture
      // or eval since (#839 routing gate: without this, outputs route to the
      // last binder's buffers). eval_lock_ serializes rebind-vs-execute.
      // #852 finding 7, comment honesty: replay skips re-RECORDING and the
      // bounds work (~1ms/eval), but the rebind loop below is host-side work
      // it still pays -- microseconds, not milliseconds, but not zero.
      const auto rebind_start =
          cpu_profile_enabled_ ? std::chrono::steady_clock::now()
                               : std::chrono::steady_clock::time_point();
      for (const auto& rb : cap.rebinds) ctx_.RebindCaptured(rb);
      if (cpu_profile_enabled_) {
        last_rebind_us_ =
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - rebind_start)
                .count();
      }
      list = cap.list.Get();
      DmlTrace(io, batch, "replay");
    } catch (const Exception& e) {
      capture_enabled_ = false;
      CERR << "directml: capture/replay unavailable on this driver ("
           << e.what() << ") -- falling back to per-eval recording.";
      list = nullptr;
    }
  }
  if (!list) {
    ReportD3DErrors(io->command_allocator_->Reset(), "Reset allocator");
    ReportD3DErrors(
        io->command_list_->Reset(io->command_allocator_.Get(), nullptr),
        "Reset command list");
    list = io->command_list_.Get();
    DmlTrace(io, batch, "record");
    last_rebind_us_ = 0;
    io->record_profile_marks_.clear();
    recordEvalInto(io, batch, list, nullptr, &io->record_profile_marks_);
    io->active_profile_marks_ = &io->record_profile_marks_;
  }
  return list;
}

// Phase 3: submit and fence. The eval is not CPU-side finished until the
// readback mappings (io->*_mapped_) hold the results.
template <typename DataType>
void DirectMlNetwork<DataType>::submitEval(
    InputsOutputs* io, ID3D12GraphicsCommandList* list, int batch) {
  ID3D12CommandList* lists[] = {list};
  ctx_.queue()->ExecuteCommandLists(1, lists);
  ++io->fence_value_;
  if (trace_enabled_) {  // #852 finding 10: don't build the string unasked.
    DmlTrace(io, batch, "submit fence=" + std::to_string(io->fence_value_));
  }
  ReportD3DErrors(ctx_.queue()->Signal(io->fence_.Get(), io->fence_value_),
                  "Signal");
}

template <typename DataType>
void DirectMlNetwork<DataType>::waitEval(InputsOutputs* io, int batch) {
  // The io's own event: the context's event is shared with upload/init waits
  // and cannot serve two concurrent eval waits.
  ctx_.WaitForFence(io->fence_.Get(), io->fence_value_, io->fence_event_);
  if (trace_enabled_) {
    DmlTrace(io, batch, "fence-complete " + std::to_string(io->fence_value_));
  }
}

// Phase 4 (host side): finish the outputs -- stage dumps (LC0_DUMP_BODY
// tooling) and the CPU WDL softmax, exactly like CUDA/SYCL finishEval. The
// policy/moves-left readbacks need no work: they were copied into the io's
// mapped readbacks inside the recording.
template <typename DataType>
void DirectMlNetwork<DataType>::finishEval(InputsOutputs* io, int batch) {
  if (wdl_) {
    // Value softmax done CPU-side, exactly like the CUDA/SYCL finishEval.
    float* v = const_cast<float*>(io->value_mapped_);
    for (int i = 0; i < batch; ++i) {
      float w = v[3 * i + 0];
      float d = v[3 * i + 1];
      float l = v[3 * i + 2];
      const float m = std::max({w, d, l});
      w = std::exp(w - m);
      d = std::exp(d - m);
      l = std::exp(l - m);
      const float sum = w + d + l;
      v[3 * i + 0] = w / sum;
      v[3 * i + 1] = d / sum;
      v[3 * i + 2] = l / sum;
    }
  }
  if (ctx_.profile_heap() && io->profile_mapped_ && io->active_profile_marks_ &&
      !io->active_profile_marks_->empty()) {
    if (ctx_.profile_frequency() > 0) {
      const UINT64* stamps = io->profile_mapped_;
      const auto& marks = *io->active_profile_marks_;
      const double freq = static_cast<double>(ctx_.profile_frequency());
      CERR << "LC0_DML_PROFILE batch=" << batch << " (" << marks.size()
           << " stage marks, us since previous mark):";
      std::vector<std::pair<std::string, double>> totals;
      double total_us = 0.0;
      for (size_t i = 0; i < marks.size(); ++i) {
        const double us =
            i == 0
                ? 0.0
                : (static_cast<double>(stamps[i] - stamps[i - 1]) / freq) * 1e6;
        CERR << "  " << marks[i] << ": " << us << " us";
        total_us += us;
        auto it = std::find_if(
            totals.begin(), totals.end(),
            [&](const auto& entry) { return entry.first == marks[i]; });
        if (it == totals.end()) {
          totals.emplace_back(marks[i], us);
        } else {
          it->second += us;
        }
      }
      CERR << "LC0_DML_PROFILE total_gpu_us=" << total_us;
      CERR << "LC0_DML_PROFILE_SUMMARY batch=" << batch;
      for (const auto& [stage, us] : totals) {
        CERR << "  " << stage << ": " << us << " us ("
             << (total_us > 0.0 ? 100.0 * us / total_us : 0.0) << "%)";
      }
    }
    io->active_profile_marks_ = nullptr;
  }
}

// Everything GPU-side for one eval: transient cursor reset through Close.
// Called once per (io, size) by the capture path and every eval by the
// legacy path. `list` must be Reset and open; the recording closes it.
template <typename DataType>
void DirectMlNetwork<DataType>::recordEvalInto(
    InputsOutputs* io, int batch, ID3D12GraphicsCommandList* list,
    std::vector<DmlRebindEntry>* rebind_sink,
    std::vector<std::string>* profile_marks) {
  transient_arena_.ResetCursor();

  DmlPtr tensor_mem[3];
  for (int i = 0; i < 3; ++i) {
    tensor_mem[i] = DmlPtr(tensor_arena_.resource(),
                           (uint64_t)i * tensor_slot_bytes_);
  }
  DmlPtr scratch(scratch_arena_.resource(), 0);

  DmlExecScope scope(ctx_, list, &transient_arena_, &smolgen_arena_,
                     ctx_.head_overlap() ? &transient_ring_ : nullptr);
  scope.rebind_sink = rebind_sink;
  scope.body_dumps = &body_dumps_;
  scope.profile_marks = ctx_.profile_heap() ? profile_marks : nullptr;
  scope.set_smolgen_scratch_bytes(smolgen_bias_bytes_);

  // Stage-5 invariant (#835): graph compilation is a LOAD-TIME act only.
  // The constructor precompiles every ladder rung, and creating dml::Graph
  // objects between bound dispatches poisons later CreateOperator calls on
  // this driver (docs/directml-handoff.md section 3) -- so instead of the
  // old EnsureCompiled pre-pass, recording refuses a layer whose graphs for
  // this batch do not already exist. A hit here means the precompile set and
  // the eval-time ladder have diverged; it is a bug to fix, not a state to
  // compile through.
  for (auto& layer : network_) {
    if (!layer->CompiledForBatch(batch)) {
      throw Exception(
          "directml backend: network graph for batch " +
          std::to_string(batch) + " missing at record time (layer " +
          layer->DebugName() +
          "); load-time precompile must cover every ladder rung");
    }
  }

  // #835 stage 7: command-list stage markers. Zero cost unless LC0_DML_TRACE
  // is set; with it (and a capture tool or the debug layer watching), every
  // recorded list carries its upload/layers-per-DebugName/readback spans, and
  // the list's own name ("dml-io<M>-cap-b<B>" / "dml-io<M>-command-list")
  // already pins network member + rung.
  auto markBegin = [&](const char* name) {
    if (!trace_enabled_) return;
    const std::wstring w(name, name + strlen(name));
    list->BeginEvent(0x00000020u, w.c_str(),
                     (UINT)((w.size() + 1) * sizeof(wchar_t)));
  };
  auto markEnd = [&]() {
    if (trace_enabled_) list->EndEvent();
  };
  auto evalLayer = [&](BaseLayer<DataType>* lay, DmlPtr out, DmlPtr in,
                       DmlPtr in2) {
    markBegin(lay->DebugName());
    lay->Eval(batch, out, in, in2, scratch, scratch_bytes_, scope);
    markEnd();
  };

  DmlPtr flow = tensor_mem[0];
  DmlPtr spare1 = tensor_mem[1];
  DmlPtr spare2 = tensor_mem[2];

  ProfileStage("start", scope);
  if (ctx_.pipeline()) {
    // pipeline=true can submit this list while the previous eval's list is
    // still in flight. Order all of that eval's UAV work before anything
    // here, so the shared scratch ring and activation arenas are never
    // rewritten under a running dispatch.
    D3D12_RESOURCE_BARRIER start_barrier = {};
    start_barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    start_barrier.Flags = D3D12_RESOURCE_BARRIER_FLAG_NONE;
    list->ResourceBarrier(1, &start_barrier);
  }
  markBegin("upload");
  // Upload the expanded host planes into tensor slot 0 (the body's NCHW
  // input) before any layer reads it. tensor_arena_ lives in UAV state;
  // transition to COPY_DEST, copy, transition back.
  {
    const uint64_t input_bytes =
        (uint64_t)batch * kNumInputPlanes * 64 * sizeof(float);
    D3D12_RESOURCE_BARRIER to_copy = {};
    to_copy.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    to_copy.Transition.pResource = tensor_arena_.resource();
    to_copy.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    to_copy.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_DEST;
    list->ResourceBarrier(1, &to_copy);
    list->CopyBufferRegion(tensor_arena_.resource(), 0, io->input_upload_.Get(),
                           0, input_bytes);
    D3D12_RESOURCE_BARRIER to_uav = to_copy;
    to_uav.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
    to_uav.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    list->ResourceBarrier(1, &to_uav);
  }

  markEnd();
  ProfileStage("upload", scope);
  int l = 0;
  if (!attn_body_) {
    // Conv tower: input conv then SE residual blocks, rotating two of the
    // three tensor slots. tensor_mem[0] holds the raw NCHW input.
    evalLayer(network_[l++].get(), tensor_mem[1], tensor_mem[0], tensor_mem[2]);
    ProfileStage("conv_input", scope);
    flow = tensor_mem[1];
    spare1 = tensor_mem[2];
    spare2 = tensor_mem[0];
    for (int b = 0; b < num_res_layers_; ++b) {
      evalLayer(network_[l++].get(), spare1, flow, spare2);
      std::swap(flow, spare1);
      ProfileStage("res_block", scope);
    }
  } else {
    // Attention body: input = tensor_mem[0] (float NCHW planes), output =
    // tensor_mem[1], input2 = tensor_mem[2] (its two halves are buffer1/2).
    evalLayer(network_[l++].get(), tensor_mem[1], tensor_mem[0], tensor_mem[2]);
    flow = tensor_mem[1];
    spare1 = tensor_mem[0];
    spare2 = tensor_mem[2];
  }

  // Policy head. Attention: one head graph writing [N, 4288] into spare1,
  // then the policy map. Conv: policy1 -> spare1, policy2 -> spare2, then the
  // policy map.
  DmlPtr op_pol(io->policy_gpu_.Get(), 0);
  // head_overlap: the policy map, value and moves-left dispatches are
  // mutually independent -- they read the shared body output and write
  // disjoint buffers -- so they share no UAV hazard and may overlap. The
  // policy head itself still needs its per-dispatch barriers (in the conv
  // path policy2 reads what policy1 just wrote), so suppression starts only
  // at the gathered policy map, and one barrier follows the group.
  if (attn_policy_) {
    evalLayer(network_[l++].get(), spare1, flow, spare2);
    ProfileStage("policy_head", scope);
    if (ctx_.head_overlap()) scope.suppress_barrier = true;
    evalLayer(network_[l++].get(), op_pol, spare1, spare2);
    ProfileStage("policy_map", scope);
  } else {
    evalLayer(network_[l++].get(), spare1, flow, spare2);
    evalLayer(network_[l++].get(), spare2, spare1, spare1);
    ProfileStage("policy_head", scope);
    if (ctx_.head_overlap()) scope.suppress_barrier = true;
    evalLayer(network_[l++].get(), op_pol, spare2, spare1);
    ProfileStage("policy_map", scope);
  }

  // Value head via scratch + direct readback copy. The value graph's output
  // silently never lands when bound straight to an io buffer on this driver
  // (Intel Iris Xe, system DirectML). Writing into scratch_arena_ and copying
  // directly from scratch_arena_ to value_readback_ during readback eliminates
  // the redundant intermediate value_gpu buffer and its 4 barrier transitions.
  DmlPtr op_val_scratch(scratch_arena_.resource(), 0);
  evalLayer(network_[l++].get(), op_val_scratch, flow, spare2);
  ProfileStage("value_head", scope);

  // Moves left head: one fused graph (embed -> hidden -> output) writing
  // directly into its output buffer via DML (UAV).
  if (moves_left_) {
    DmlPtr op_mov(io->moves_left_gpu_.Get(), 0);
    evalLayer(network_[l++].get(), op_mov, flow, spare2);
    ProfileStage("movesleft_head", scope);
  }

  if (ctx_.head_overlap()) {
    scope.suppress_barrier = false;
    // One barrier for the whole independent group. The readback below then
    // transitions the three outputs out of UAV, so nothing later can observe
    // a half-written head.
    D3D12_RESOURCE_BARRIER barrier = {};
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    barrier.Flags = D3D12_RESOURCE_BARRIER_FLAG_NONE;
    list->ResourceBarrier(1, &barrier);
  }

  markBegin("readback");
  // Readback: batch transition all output resources (policy_gpu, scratch_arena,
  // and moves_left_gpu) from UAV to COPY_SOURCE in a single barrier, copy into
  // readback staging buffers, and batch transition back to UAV together.
  {
    std::vector<D3D12_RESOURCE_BARRIER> pre;
    pre.reserve(3);
    auto add_pre = [&](ID3D12Resource* res) {
      D3D12_RESOURCE_BARRIER b = {};
      b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
      b.Transition.pResource = res;
      b.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
      b.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
      pre.push_back(b);
    };
    add_pre(io->policy_gpu_.Get());
    add_pre(scratch_arena_.resource());
    if (moves_left_) add_pre(io->moves_left_gpu_.Get());
    list->ResourceBarrier(static_cast<UINT>(pre.size()), pre.data());

    list->CopyBufferRegion(io->policy_readback_.Get(), 0, io->policy_gpu_.Get(),
                           0,
                           (uint64_t)batch * kNumOutputPolicy * sizeof(float));
    list->CopyBufferRegion(io->value_readback_.Get(), 0,
                           scratch_arena_.resource(), 0,
                           (uint64_t)batch * (wdl_ ? 3 : 1) * sizeof(float));
    if (moves_left_) {
      list->CopyBufferRegion(io->moves_left_readback_.Get(), 0,
                             io->moves_left_gpu_.Get(), 0,
                             (uint64_t)batch * sizeof(float));
    }

    std::vector<D3D12_RESOURCE_BARRIER> post;
    post.reserve(pre.size());
    for (const auto& b : pre) {
      D3D12_RESOURCE_BARRIER p = b;
      p.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
      p.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
      post.push_back(p);
    }
    list->ResourceBarrier(static_cast<UINT>(post.size()), post.data());
  }
  ProfileStage("readback", scope);

  markEnd();
  if (scope.profile_marks && !scope.profile_marks->empty() &&
      ctx_.profile_heap() && io->profile_readback_) {
    list->ResolveQueryData(ctx_.profile_heap(), D3D12_QUERY_TYPE_TIMESTAMP, 0,
                           static_cast<UINT>(scope.profile_marks->size()),
                           io->profile_readback_.Get(), 0);
  }
  ReportD3DErrors(list->Close(), "Close");
}

// Record the replay list for (io, batch) on first use; return it thereafter.
// Runs under eval_lock_. Creating the D3D12 allocator/list at eval time is
// fine -- the driver's post-dispatch fragility is DML-object-specific -- but
// recordEvalInto creates no DML objects either: graphs and their binding
// tables were built at load.
template <typename DataType>
InputsOutputs::CapturedEval& DirectMlNetwork<DataType>::EnsureCaptured(
    InputsOutputs* io, int batch) {
  InputsOutputs::CapturedEval& cap = io->captured_[batch];
  if (!cap.list) {
    ReportD3DErrors(
        ctx_.device()->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT,
                                              IID_PPV_ARGS(&cap.alloc)),
        "capture alloc");
    ReportD3DErrors(
        ctx_.device()->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT,
                                         cap.alloc.Get(), nullptr,
                                         IID_PPV_ARGS(&cap.list)),
        "capture list");
    // NO Reset here: CreateCommandList returns the list already in the
    // recording state, and Reset is only valid on a CLOSED list -- resetting
    // an open one returns E_FAIL (0x80004005), deterministically, on every
    // driver. The main eval path's Reset is legal only because it follows a
    // Close() from the previous eval. The fresh list is ready to record now.
    const std::wstring cap_tag =
        L"dml-io" + std::to_wstring(io->io_id_) + L"-cap-b" +
        std::to_wstring(batch);
    detail::SetDebugName(cap.alloc.Get(), cap_tag + L"-alloc");
    detail::SetDebugName(cap.list.Get(), cap_tag);
    ctx_.note_capture();  // stage 8 telemetry
    try {
      recordEvalInto(io, batch, cap.list.Get(), &cap.rebinds,
                     &cap.profile_marks);
    } catch (...) {
      // #852 finding 6: a recording that threw leaves a half-recorded, never
      // Closed list behind. The caller's fallback (legacy per-eval recording)
      // is correct, but the orphan object must go: erase the entry so its
      // list+allocator+rebinds release now instead of idling in captured_.
      io->captured_.erase(batch);
      throw;
    }
  }
  return cap;
}

template <typename DataType>
std::unique_ptr<NetworkComputation> DirectMlNetwork<DataType>::NewComputation() {
  return std::make_unique<DirectMlNetworkComputation<DataType>>(this, wdl_,
                                                                 moves_left_);
}

// Network-touching methods of DirectMlNetworkComputation, defined here where
// DirectMlNetwork is complete (mirrors CudaNetworkComputation's out-of-line
// ComputeBlocking/CaptureGraph).
template <typename DataType>
DirectMlNetworkComputation<DataType>::DirectMlNetworkComputation(
    DirectMlNetwork<DataType>* network, bool wdl, bool moves_left)
    : network_(network), wdl_(wdl), moves_left_(moves_left) {
  inputs_outputs_ = network_->GetInputsOutputs();
}

template <typename DataType>
DirectMlNetworkComputation<DataType>::~DirectMlNetworkComputation() {
  network_->ReleaseInputsOutputs(std::move(inputs_outputs_));
}

template <typename DataType>
void DirectMlNetworkComputation<DataType>::ComputeBlocking() {
  // #835 stage 7: same CPU-side scope the CUDA backend opens (network_cuda
  // ComputeBlocking) so a perfetto/NVTX capture pairs the two backends.
  LCTRACE_FUNCTION_SCOPE;
  if (!batch_size_) return;  // CUDA-shape contract (#835 stage 3): an empty
                             // batch is a no-op, not a min_batch pad-to eval
  network_->forwardEval(inputs_outputs_.get(), batch_size_);
}

// ===========================================================================
// Factory (the MakeCudaNetwork format-validation pattern).
// ===========================================================================
template <typename DataType>
std::unique_ptr<Network> MakeDirectMlNetwork(
    const std::optional<WeightsFile>& w, const OptionsDict& options) {
  if (!w) {
    throw Exception(
        "The directml" +
        std::string(std::is_same<DataType, DmlHalf>::value ? "-fp16" : "") +
        " backend requires a network file.");
  }
  const auto nf = w->format().network_format();
  using NF = pblczero::NetworkFormat;
  switch (nf.network()) {
    case NF::NETWORK_ATTENTIONBODY_WITH_HEADFORMAT:
    case NF::NETWORK_ATTENTIONBODY_WITH_MULTIHEADFORMAT:
    case NF::NETWORK_KDA_HYBRID_WITH_MULTIHEADFORMAT:
    case NF::NETWORK_CLASSICAL_WITH_HEADFORMAT:
    case NF::NETWORK_SE_WITH_HEADFORMAT:
      break;
    default:
      throw Exception("Network format " +
                      NF::NetworkStructure_Name(nf.network()) +
                      " is not supported by the directml backend.");
  }
  switch (nf.value()) {
    case NF::VALUE_CLASSICAL:
    case NF::VALUE_WDL:
      break;
    default:
      throw Exception("Value format " + NF::ValueFormat_Name(nf.value()) +
                      " is not supported by the directml backend.");
  }
  switch (nf.moves_left()) {
    case NF::MOVES_LEFT_NONE:
    case NF::MOVES_LEFT_V1:
      break;
    default:
      throw Exception("Moves left head format " +
                      NF::MovesLeftFormat_Name(nf.moves_left()) +
                      " is not supported by the directml backend.");
  }
  switch (nf.default_activation()) {
    case NF::DEFAULT_ACTIVATION_RELU:
    case NF::DEFAULT_ACTIVATION_MISH:
      break;
    default:
      throw Exception("Default activation " +
                      NF::DefaultActivation_Name(nf.default_activation()) +
                      " is not supported by the directml backend.");
  }
  switch (nf.input_embedding()) {
    case NF::INPUT_EMBEDDING_NONE:
    case NF::INPUT_EMBEDDING_PE_MAP:
    case NF::INPUT_EMBEDDING_PE_DENSE:
      break;
    default:
      throw Exception("Input embedding " +
                      NF::InputEmbeddingFormat_Name(nf.input_embedding()) +
                      " is not supported by the directml backend.");
  }
  return std::make_unique<DirectMlNetwork<DataType>>(*w, options);
}

REGISTER_NETWORK("directml", MakeDirectMlNetwork<float>, 106)
REGISTER_NETWORK("directml-fp16", MakeDirectMlNetwork<DmlHalf>, 105)

}  // namespace directml_backend
}  // namespace lczero
