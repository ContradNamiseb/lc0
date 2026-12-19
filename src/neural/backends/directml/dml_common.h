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

// Shared D3D12/DirectML plumbing for the directml backend -- the analog of
// cuda/cuda_common.h. It follows the CUDA backend's conventions where the two
// APIs allow it: errors go through Report* macros that print and throw,
// device memory is carved out of big committed resources (the D3D12 answer to
// cudaMalloc arenas), and execution runs on one command queue guarded by a
// mutex, like the SYCL backend's in-order queue.

#include <array>
#include <cstdint>
#include <cstdio>
#include <algorithm>
#include <atomic>
#include <functional>
#include <mutex>
#include <string_view>
#include <unordered_map>
#include <string>
#include <vector>

#include <d3d12.h>
#include <d3d12sdklayers.h>  // ID3D12Debug et al. (stage 8 opt-in diagnostics)
#include <directml.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include "utils/exception.h"
#include "utils/logging.h"

namespace lczero {
class OptionsDict;
namespace directml_backend {

// Selects the HLSL compiler for the hand-written kernels: 6 requests DXC
// (cs_6_0, wave intrinsics) and falls back to FXC when dxcompiler.dll is not
// present; anything else uses FXC cs_5_1. Defined in layers.cc.
void SetDirectMlShaderModel(int model);

struct BodyDump;  // defined in layers.h; carried by DmlExecScope (stage 7).

using Microsoft::WRL::ComPtr;

namespace detail {
// #835 stage 4/7: best-effort debug naming for any D3D12 object (ID3D12Object
// is the common base). Lives here so arenas and heaps can be named too, not
// only the io buffers. Empty without the debug layer; priceless with.
inline void SetDebugName(IUnknown* obj, std::wstring_view name) {
  if (!obj) return;
  ComPtr<ID3D12Object> object;
  if (SUCCEEDED(obj->QueryInterface(IID_PPV_ARGS(&object))) && object) {
    const std::wstring wide(name);
    object->SetName(wide.c_str());
  }
}

inline void SetDebugName(IUnknown* obj, const char* name) {
  if (!obj || !name) return;
  const std::string s(name);
  SetDebugName(obj, std::wstring_view(std::wstring(s.begin(), s.end())));
}
}  // namespace detail

constexpr int kNumInputPlanes = 112;
constexpr int kNumOutputPolicy = 1858;
constexpr UINT kProfileQuerySlots = 512;

inline uint32_t DivUp(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

// All sub-allocations out of arenas are 256-byte aligned: DirectML requires
// buffer bindings to be 256-byte aligned (DML_BUFFER_BINDING offsets), and
// root SRV/UAV descriptors for the hand-written kernels want it too.
constexpr uint64_t kDmlAlignment = 256;

inline uint64_t AlignUp(uint64_t v, uint64_t a = kDmlAlignment) {
  return (v + a - 1) / a * a;
}

// Failure-snapshot hook: the active DmlDeviceContext installs a trampoline
// during Init so every reported error also prints GPU identity + memory
// snapshot (stage 8's DONE clause). Null before any device exists.
inline std::function<void(HRESULT, const char*)>& DmlSnapshotHook() {
  static std::function<void(HRESULT, const char*)> hook;
  return hook;
}

// Prints and throws on a failed HRESULT, cuda_common.h's ReportCUDAErrors
// equivalent for the D3D12/DirectML APIs. #835 stage 8: the location is the
// CALLER's, not this helper's -- routed through the macros below, which keep
// every existing call site's spelling. On failure the active device context
// (if one exists) appends a diagnostics snapshot: GPU identity, memory
// budget/usage, arena high-water and descriptor-pool occupancy.
inline void ReportD3DErrorsAt(HRESULT hr, const char* what,
                              const char* file, int line) {
  if (FAILED(hr)) {
    CERR << "D3D12 error: " << what << " failed (hr=0x" << std::hex << hr
         << std::dec << ", " << file << ":" << line << ")";
    if (DmlSnapshotHook()) DmlSnapshotHook()(hr, what);
    throw Exception(std::string("D3D12 error in the directml backend: ") +
                    what + " (at " + file + ":" + std::to_string(line) + ")");
  }
}

inline void ReportDmlErrorsAt(HRESULT hr, const char* what, const char* file,
                              int line) {
  if (FAILED(hr)) {
    CERR << "DirectML error: " << what << " failed (hr=0x" << std::hex << hr
         << std::dec << ", " << file << ":" << line << ")";
    if (DmlSnapshotHook()) DmlSnapshotHook()(hr, what);
    throw Exception(std::string("DirectML error in the directml backend: ") +
                    what + " (at " + file + ":" + std::to_string(line) + ")");
  }
}

// (fully qualified so the macro works from any enclosing namespace)
#define ReportD3DErrors(hr, what) \
  ::lczero::directml_backend::ReportD3DErrorsAt((hr), (what), __FILE__, __LINE__)
#define ReportDmlErrors(hr, what) \
  ::lczero::directml_backend::ReportDmlErrorsAt((hr), (what), __FILE__, __LINE__)

// A (resource, offset) pair -- the D3D12 equivalent of the raw device pointer
// CUDA/SYCL layers exchange. Arithmetic stays inside one resource so that
// every DmlPtr can still be turned into the DML_BUFFER_BINDING or root
// descriptor the APIs actually want. nullptr resource is the backend's null
// pointer.
struct DmlPtr {
  ID3D12Resource* res = nullptr;
  uint64_t offset = 0;

  DmlPtr() = default;
  DmlPtr(ID3D12Resource* r, uint64_t o) : res(r), offset(o) {}

  explicit operator bool() const { return res != nullptr; }

  // Advance by bytes (not elements -- matches the buffer-centric API).
  DmlPtr operator+(uint64_t bytes) const { return {res, offset + bytes}; }
  DmlPtr& operator+=(uint64_t bytes) {
    offset += bytes;
    return *this;
  }
  DmlPtr ByteSub(uint64_t bytes) const { return {res, offset - bytes}; }
  uint64_t ByteOffsetFrom(const DmlPtr& base) const {
    return offset - base.offset;
  }
  D3D12_GPU_VIRTUAL_ADDRESS GpuVA() const {
    return res->GetGPUVirtualAddress() + offset;
  }
};

// One big committed resource on the default heap with ALLOW_UNORDERED_ACCESS,
// carved into 256-byte-aligned ranges. The D3D12 equivalent of the CUDA
// backend's single cudaMalloc'd scratch arena: layers receive DmlPtrs into it
// instead of owning per-layer buffers.
class DmlArena {
 public:
  DmlArena() = default;
  // #835 stage-9 review (#852 finding 2): Create() self-registers for the
  // diagnostics snapshot; without this the registry kept dangling pointers
  // from every destroyed network (60+ create/destroy cycles per test binary)
  // and DumpDiagnostics walked freed memory.
  ~DmlArena() {
    auto& reg = ArenaRegistry();
    reg.erase(std::remove(reg.begin(), reg.end(), this), reg.end());
  }
  DmlArena(const DmlArena&) = delete;
  DmlArena& operator=(const DmlArena&) = delete;

  void Create(ID3D12Device* device, uint64_t size, const char* name,
              D3D12_RESOURCE_STATES initial_state =
                  D3D12_RESOURCE_STATE_UNORDERED_ACCESS) {
    size_ = AlignUp(size);
    D3D12_HEAP_PROPERTIES heap{};
    heap.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Alignment = 0;
    desc.Width = size_;
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.Format = DXGI_FORMAT_UNKNOWN;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    ReportD3DErrors(device->CreateCommittedResource(
                        &heap, D3D12_HEAP_FLAG_NONE, &desc, initial_state,
                        nullptr, IID_PPV_ARGS(&resource_)),
                    name);
    state_ = initial_state;
    name_ = name;
    // #835 stage 7: the arena itself carries its name into the capture tool.
    detail::SetDebugName(resource_.Get(),
                         ("dml-arena-" + std::string(name)).c_str());
    // #835 stage 8: arenas register so the diagnostics snapshot can list
    // them without needing the owning network (created load-time, single
    // threaded; never unmoved afterwards -- networks are heap-allocated).
    ArenaRegistry().push_back(this);
  }

  static std::vector<DmlArena*>& ArenaRegistry() {
    static std::vector<DmlArena*> registry;
    return registry;
  }

  uint64_t high_water() const { return high_water_; }
  const char* name_for_diag() const { return name_; }

  DmlPtr Allocate(uint64_t bytes) {
    uint64_t aligned = AlignUp(bytes);
    if (cursor_ + aligned > size_) {
      throw Exception(std::string("directml backend arena '") + name_ +
                      "' exhausted (" + std::to_string(bytes) +
                      " bytes requested)");
    }
    // #835 stage 8: high-water telemetry for the error-path memory snapshot
    // (arena mutation is already eval_lock_-serialized -- plain counters).
    if (cursor_ + aligned > high_water_) high_water_ = cursor_ + aligned;
    DmlPtr p(resource_.Get(), cursor_);
    cursor_ += aligned;
    return p;
  }

  // Reserves the rest of the arena and returns its base; used for transient
  // DirectML scratch, which is bump-allocated per recorded batch.
  DmlPtr AllocateRest() {
    DmlPtr p(resource_.Get(), cursor_);
    cursor_ = size_;
    return p;
  }

  // Rewinds the bump cursor (per-batch transient reuse).
  void ResetCursor() { cursor_ = 0; }

  uint64_t size() const { return size_; }
  uint64_t used() const { return cursor_; }
  ID3D12Resource* resource() const { return resource_.Get(); }
  D3D12_RESOURCE_STATES state() const { return state_; }
  void set_state(D3D12_RESOURCE_STATES s) { state_ = s; }

 private:
  ComPtr<ID3D12Resource> resource_;
  uint64_t size_ = 0;
  uint64_t cursor_ = 0;
  D3D12_RESOURCE_STATES state_ = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
  const char* name_ = "unnamed";
  uint64_t high_water_ = 0;  // stage 8 telemetry
};

  // Shader-visible CBV/UAV/SRV heap with a bump allocator. Every DirectML
  // binding table grabs a contiguous run of descriptors from it. #835 stage 8
  // comment fix: the pool is NEVER reset -- tables are cached per compiled
  // operator (DmlDeviceContext::tables_), so their slots stay permanently
  // reserved; what resets once per eval is the TRANSIENT ARENA's cursor, not
  // this heap (the earlier wording here contradicted DmlDescriptorPool's own
  // NOTE below).
class DmlDescriptorPool {
 public:
  void Create(ID3D12Device* device, uint32_t capacity) {
    D3D12_DESCRIPTOR_HEAP_DESC desc{};
    desc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    desc.NumDescriptors = capacity;
    desc.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    ReportD3DErrors(
        device->CreateDescriptorHeap(&desc, IID_PPV_ARGS(&heap_)),
        "CreateDescriptorHeap");
    detail::SetDebugName(heap_.Get(), "dml-descriptor-heap");
    cpu_start_ = heap_->GetCPUDescriptorHandleForHeapStart();
    gpu_start_ = heap_->GetGPUDescriptorHandleForHeapStart();
    stride_ = device->GetDescriptorHandleIncrementSize(
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    capacity_ = capacity;
  }

  // Reserves count consecutive slots. 64 slots per binding table is far more
  // than any layer here binds (the biggest, the KDA encoder, is ~15 buffers).
  D3D12_CPU_DESCRIPTOR_HANDLE TakeCpu(uint32_t count) {
    uint32_t first = cursor_;
    cursor_ += count;
    if (cursor_ > capacity_) {
      cursor_ = first;
      throw Exception(
          "directml backend descriptor pool exhausted for this batch");
    }
    D3D12_CPU_DESCRIPTOR_HANDLE h;
    h.ptr = cpu_start_.ptr + static_cast<uint64_t>(first) * stride_;
    return h;
  }

  D3D12_GPU_DESCRIPTOR_HANDLE CpuToGpu(D3D12_CPU_DESCRIPTOR_HANDLE cpu) const {
    D3D12_GPU_DESCRIPTOR_HANDLE h;
    h.ptr = gpu_start_.ptr + (cpu.ptr - cpu_start_.ptr);
    return h;
  }

  uint32_t used() const { return cursor_; }
  uint32_t capacity() const { return capacity_; }

  // NOTE: no Reset() -- binding tables are cached per compiled operator
  // (see DmlDeviceContext::tables_), so their descriptor slots stay
  // permanently reserved.

  ID3D12DescriptorHeap* heap() const { return heap_.Get(); }

 private:
  ComPtr<ID3D12DescriptorHeap> heap_;
  D3D12_CPU_DESCRIPTOR_HANDLE cpu_start_{};
  D3D12_GPU_DESCRIPTOR_HANDLE gpu_start_{};
  uint32_t stride_ = 0;
  uint32_t capacity_ = 0;
  uint32_t cursor_ = 0;
};

// Owns the D3D12 device, the DirectML device/recorder, and the single command
// queue every batch is submitted to. The D3D12 analog of what the SYCL
// backend keeps in its queue + context members; there is no cudaSetDevice to
// reissue per thread, so a std::mutex replaces the CUDA backend's implicit
// stream serialization.
// One compiled dml::Graph plus the ordered list of bindings its inputs
// expect. Graph input order == the order dml::InputTensor was called during
// construction; Eval() walks the same list substituting activation pointers.
// DirectML has no transpose operator (the ONNX Runtime DML EP folds
// transposes into input strides), so layer graphs declare strided views
// over the dense token-major buffers instead of reshuffling memory.
struct DmlBindingRef {
  enum class Kind { kWeight, kInput, kInput2, kScratch, kExtra } kind;
  DmlPtr weight;  // only meaningful for kWeight
  uint64_t bytes = 0;
  bool owned_by_dml = false;
};

struct DmlCompiledOp {
  ComPtr<IDMLCompiledOperator> op;
  std::vector<DmlBindingRef> bindings;
  // Outputs, in graph-output order: filled with byte sizes at compile time
  // and with the actual buffers at Eval time.
  std::vector<uint64_t> output_bytes;
  uint64_t transient_bytes = 0;
  uint64_t persistent_bytes = 0;
};

// One compiled operator's metadata for the batched IDMLOperatorInitializer:
// the ordered bindings are also used to bind OWNED_BY_DML inputs at init.
struct DmlRegisteredOp {
  IDMLCompiledOperator* op = nullptr;
  std::vector<DmlBindingRef> bindings;
  uint64_t persistent_bytes = 0;
  uint64_t transient_bytes = 0;
};

// The binding payload of one recorded DML dispatch -- everything
// DispatchOperator writes into the shared per-op table. Compiled operators
// now carry DML_EXECUTION_FLAG_DESCRIPTORS_VOLATILE, and a CAPTURED command
// list may only be replayed after re-applying its owning io's entry list
// (#839 routing gate: without this, the last-capturing io's output buffers
// steal the replay's dispatch outputs; with VOLATILE, per-execution
// re-binding is the documented contract). Raw pointers only: op lives in the
// layer's compiled_ map, buffers in arenas or the io -- both outlive the
// capture map that references them.
struct DmlRebindEntry {
  IDMLCompiledOperator* op = nullptr;
  std::vector<DmlPtr> inputs;
  std::vector<DmlBindingRef> meta;
  std::vector<DmlPtr> outputs;
  std::vector<uint64_t> output_bytes;
  DmlPtr transient;
  uint64_t transient_bytes = 0;
};

class DmlDeviceContext {
 public:
  DmlDeviceContext() = default;

  // fence_event_ below is a raw HANDLE this class creates, so it has to
  // close it. Without this the event outlives every context: one handle per
  // successful Init, for the life of the process.
  ~DmlDeviceContext();

  // Owning a raw HANDLE makes the implicit copy operations wrong -- they
  // would duplicate the handle value and close it twice. Nothing copies a
  // context today, and deleting the copies states that rather than leaving
  // it to chance. Move support is deliberately NOT added: no call site
  // needs it, and the compiler will say so if that ever changes.
  DmlDeviceContext(const DmlDeviceContext&) = delete;
  DmlDeviceContext& operator=(const DmlDeviceContext&) = delete;

  void Init(const OptionsDict& options);

  ID3D12Device* device() const { return device_.Get(); }

  // Cached binding table for a compiled operator. This driver degrades
  // under CreateBindingTable calls made after dispatches have been recorded
  // (mis-floating DXGI_ERROR_DEVICE_REMOVED / E_INVALIDARG; see
  // docs/directml-handoff.md section 3), so each compiled operator gets two
  // tables, both created at build time, and rebind happens per dispatch.
  // Two tables let one eval's descriptors stay immutable while the next eval
  // rebinds the other slot (pipeline=true). `active_table_slot_` selects the
  // pair member; it is set under eval_lock_ before any rebind/record, so only
  // one thread at a time writes tables.
  IDMLBindingTable* GetOrCreateBindingTable(IDMLCompiledOperator* op);
  void set_active_table_slot(int slot) { active_table_slot_ = slot; }
  int active_table_slot() const { return active_table_slot_; }

  // Re-apply a captured dispatch's bindings to its op's table. Required
  // before executing any captured list under DML_EXECUTION_FLAG_DESCRIPTORS_
  // VOLATILE semantics (see DmlRebindEntry); cheap CPU-side descriptor
  // writes, serialized by eval_lock_ like the record path.
  void RebindCaptured(const DmlRebindEntry& entry);
  IDMLDevice* dml_device() const { return dml_device_.Get(); }

  // DirectML compiles GEMMs and convolutions to vendor meta-commands by
  // default. They are tuned per architecture and are usually the fast path,
  // but not always on integrated Intel parts, so `meta_commands=false`
  // compiles every graph with DML_EXECUTION_FLAG_DISABLE_META_COMMANDS to
  // measure the difference.
  bool meta_commands() const { return meta_commands_; }
  // When true, dense g.Weight tensors are compiled with
  // DML_TENSOR_FLAG_OWNED_BY_DML and pre-packed into persistent_arena_.
  bool pack_weights() const { return pack_weights_; }
  // When true, MHA uses DML_OPERATOR_MULTIHEAD_ATTENTION1 and skips the
  // head-split/merge shader passes (opt-in; requires DML_FEATURE_LEVEL_6_3).
  bool fused_mha() const { return fused_mha_; }
  // When true (default on), the shared Smolgen bias table is uploaded already
  // transposed to [gen, 4096] so the final small-M Gemm runs with
  // TRANSFORM_NONE instead of reading [4096, gen] through TRANSFORM_TRANSPOSE.
  bool smolgen_transposed() const { return smolgen_transposed_; }
  // When true, supported activations are fused into the producing
  // Gemm/Conv/Add node instead of being separate elementwise dispatches.
  bool fuse_act() const { return fuse_act_; }
  // When true, the conv tower runs in NHWC via
  // TensorPolicy::InterleavedChannel() (opt-in layout experiment).
  bool conv_nhwc() const { return conv_nhwc_; }
  // Residual blocks per compiled graph: 1 = current behaviour, k>1 = chunk
  // of up to k, <=0 = chain the whole tower.
  int res_chain() const { return res_chain_; }
  // `head_overlap` (default on) records the three independent tail dispatches
  // (policy map, value, moves left) back to back with no UAV barrier between
  // them and one barrier after, each on its own transient scratch slot.
  // Everything else keeps the global barrier. The tail writes disjoint
  // buffers and only reads the shared body output, so no inter-dispatch
  // hazard exists. head_overlap=false restores the fully serial recording.
  bool head_overlap() const { return head_overlap_; }
  // `pipeline` (default on) lets a second eval record and submit while the
  // previous one is still on the GPU, using the other binding-table slot and
  // waiting on its own fence outside eval_lock_. pipeline=false restores the
  // fully serial submit+wait path.
  bool pipeline() const { return pipeline_; }
  // `fused_se` (default on) replaces the SE/residual/activation DML tail on
  // qualifying residual blocks (C=192 Mish N>=8, C=128 ReLU N>=32) with
  // shaders/se_tail.hlsl.
  bool fused_se() const { return fused_se_; }
  // `dp4a_int8` (opt-in, default off) runs W8A8 residual conv3x3 blocks via
  // custom SM 6.4 HLSL dot4add_i8packed kernels (shaders/dp4a_conv3x3.hlsl).
  bool dp4a_int8() const { return dp4a_int8_; }
  // `flash_attn` (opt-in, default off) replaces the MHA split + attention
  // graph + merge with the exact single-shader FlashAttention
  // (shaders/flash_attn.hlsl), reading the QKV projection directly. Only
  // applies on the unfused path (fused_mha=false); fused_mha keeps its own
  // MULTIHEAD_ATTENTION1 operator.
  bool flash_attn() const { return flash_attn_; }
  // `int8_flash_attn` (default on when `dp4a_int8` is enabled and `flash_attn`
  // is off; override with `int8_flash_attn=false` or opt in on FP32 with
  // `int8_flash_attn=true`; `sage_attn` accepted as a legacy alias) replaces
  // MHA split + attention graph + merge on D=32 blocks with SM 6.4 DP4A INT8
  // FlashAttention (shaders/int8_flash_attn.hlsl).
  bool int8_flash_attn() const { return int8_flash_attn_; }
  bool supports_sm64() const { return supports_sm64_; }
  uint32_t total_lane_count() const { return total_lane_count_; }
  uint32_t wave_lane_count_min() const { return wave_lane_count_min_; }
  // Hardware-queried concurrent wave count (TotalLaneCount / WaveLaneCountMin)
  // from D3D12_FEATURE_D3D12_OPTIONS1. On Intel Iris Xe (1280 / 16 = 80) this
  // equals the exact EU count; on NVIDIA/AMD it scales with total SIMD width.
  // Returns 0 if the driver does not report it.
  int HardwareWaveCount() const {
    return (total_lane_count_ > 0 && wave_lane_count_min_ > 0)
               ? static_cast<int>(total_lane_count_ / wave_lane_count_min_)
               : 0;
  }

  IDMLCommandRecorder* recorder() const { return recorder_.Get(); }
  ID3D12CommandQueue* queue() const { return queue_.Get(); }
  DmlDescriptorPool& descriptors() { return descriptors_; }

  // One-shot upload command list for the weight flush at load.
  ID3D12CommandAllocator* upload_allocator() const {
    return upload_allocator_.Get();
  }
  ID3D12GraphicsCommandList* upload_list() const { return upload_list_.Get(); }
  ID3D12Fence* fence() const { return fence_.Get(); }
  uint64_t NextUploadFenceValue() { return ++upload_fence_value_; }

  // One-place helper for the record/dispatch/binding dance every layer
  // does: takes 64 descriptor slots, creates a binding table, binds inputs
  // (with per-binding byte sizes from the compiled graph metadata),
  // outputs, and transient scratch, then records the dispatch followed by a
  // global UAV barrier (conservative, but the layers here are strictly
  // sequential). `emit_barrier=false` is used only for the head_overlap tail
  // group, whose owning recording emits one barrier after the group. Defined
  // in layers.cc next to the graph builders.
  void DispatchOperator(ID3D12GraphicsCommandList* list,
                        IDMLCompiledOperator* op,
                        const std::vector<DmlPtr>& inputs,
                        const std::vector<DmlBindingRef>& meta,
                        const std::vector<DmlPtr>& outputs,
                        const std::vector<uint64_t>& output_bytes,
                        DmlPtr transient, uint64_t transient_bytes,
                        bool emit_barrier = true);

  ID3D12DescriptorHeap* descriptor_heap() const { return descriptors_.heap(); }
  uint32_t descriptor_used() const { return descriptors_.used(); }
  uint32_t descriptor_capacity() const { return descriptors_.capacity(); }
  IDXGIAdapter1* adapter() const { return adapter_.Get(); }

  // Blocks until value_ on the given fence; used once per batch. With the
  // stage-8 diagnostics armed (LC0_DML_DEBUGLAYER/LC0_DML_DRED) the wait is
  // bounded (30s) and a device-removal is checked and reported right after;
  // the default release path stays an unbounded wait, untouched.
  void WaitForFence(ID3D12Fence* fence, uint64_t value);
  // Same wait on a caller-owned event. Used by pipeline=true: each
  // InputsOutputs has its own event, because SetEventOnCompletion on the
  // shared context event would retarget a concurrent waiter to another fence.
  void WaitForFence(ID3D12Fence* fence, uint64_t value, HANDLE event_handle);

  // One-time initialization of every compiled operator. DirectML requires
  // this before the first real dispatch. Operators are split into plain and
  // packed passes because the driver rejects a BindOutputs call that mixes
  // DML_BINDING_TYPE_NONE and DML_BINDING_TYPE_BUFFER entries. Idempotent;
  // records on `list`, and the caller executes/waits.
  void InitializeCompiledOperators(ID3D12GraphicsCommandList* list);

  // Registers a freshly compiled op (and its ordered bindings) for the
  // batched initializer; also creates/caches its execution binding table.
  void RegisterCompiledOp(IDMLCompiledOperator* op,
                          const std::vector<DmlBindingRef>& bindings,
                          uint64_t persistent_bytes, uint64_t transient_bytes);

  // Largest TemporaryResourceSize over every registered op; used to size the
  // rotating head_overlap transient slots. Valid after every layer compiled
  // its batch ladder.
  uint64_t MaxTransientBytes() const;

  // Drops the one-time initializer's temporary resources after the caller's
  // init fence wait. Keeps operators_initialized_ true.
  void ReleaseInitTemp();

  // Non-null only when LC0_DML_PROFILE was set at Init.
  ID3D12QueryHeap* profile_heap() const { return profile_heap_.Get(); }
  UINT64 profile_frequency() const { return profile_frequency_; }

  // #835 stage 8 diagnostics.
  static DmlDeviceContext* active() { return active_.load(); }
  static std::vector<DmlDeviceContext*>& ContextRegistry() {
    static std::vector<DmlDeviceContext*> registry;
    return registry;
  }
  bool diagnostics_enabled() const { return diagnostics_enabled_; }
  // One-line-per-object GPU/memory snapshot; also installed as the Report*
  // failure hook so any reported error path carries it. Definition in
  // layers.cc next to WaitForFence (only place with all the pieces).
  void DumpDiagnostics(HRESULT hr, const char* what);
  void note_committed(uint64_t bytes) {
    committed_bytes_ += bytes;
  }
  uint64_t committed_bytes() const { return committed_bytes_.load(); }
  void note_capture() { ++capture_count_; }
  uint32_t capture_count() const { return capture_count_; }

  // Set once in Init (before D3D12CreateDevice: debug layer + DRED settings
  // are creation-time switches).
  bool debug_layer_enabled_ = false;
  bool dred_enabled_ = false;
  bool diagnostics_enabled_ = false;
  // #852 finding 5: the diagnostics-mode fence timeout, seconds via
  // LC0_DML_FENCE_TIMEOUT_S (default 30). Validation overhead under the
  // debug layer can legitimately stretch big-batch evals on a slow GPU.
  DWORD fence_timeout_ms_ = 30000;

 private:
  static inline std::atomic<DmlDeviceContext*> active_{nullptr};
  std::atomic<uint64_t> committed_bytes_{0};
  uint32_t capture_count_ = 0;  // (io,rung) captures created (stage 8)
  ComPtr<ID3D12DeviceRemovedExtendedData2> dred_;  // when LC0_DML_DRED is set
  bool meta_commands_ = true;
  bool pack_weights_ = false;
  bool fused_mha_ = false;
  bool smolgen_transposed_ = true;
  bool fuse_act_ = true;
  bool conv_nhwc_ = false;
  bool head_overlap_ = true;
  bool pipeline_ = true;
  bool fused_se_ = true;
  bool dp4a_int8_ = false;
  bool flash_attn_ = false;
  bool int8_flash_attn_ = false;
  bool supports_sm64_ = false;
  uint32_t total_lane_count_ = 0;
  uint32_t wave_lane_count_min_ = 0;
  int res_chain_ = 1;
  ComPtr<IDXGIFactory4> dxgi_factory_;
  ComPtr<IDXGIAdapter1> adapter_;
  ComPtr<ID3D12Device> device_;
  ComPtr<ID3D12CommandQueue> queue_;
  ComPtr<IDMLDevice> dml_device_;
  ComPtr<IDMLCommandRecorder> recorder_;
  ComPtr<ID3D12Fence> fence_;
  HANDLE fence_event_ = nullptr;
  uint64_t upload_fence_value_ = 0;
  ComPtr<ID3D12CommandAllocator> upload_allocator_;
  ComPtr<ID3D12GraphicsCommandList> upload_list_;
  DmlDescriptorPool descriptors_;
  std::unordered_map<IDMLCompiledOperator*,
                     std::array<Microsoft::WRL::ComPtr<IDMLBindingTable>, 2>>
      tables_;
  int active_table_slot_ = 0;
  std::vector<IDMLCompiledOperator*> all_ops_;
  bool operators_initialized_ = false;
  // One initializer dispatch. Plain operators (no persistent resource) and
  // packed operators each get their own pass so every pass binds a
  // homogeneous output type.
  struct DmlInitPass {
    ComPtr<IDMLOperatorInitializer> initializer;
    ComPtr<IDMLBindingTable> table;
    ComPtr<ID3D12Resource> temp_resource;
  };
  std::vector<DmlInitPass> init_passes_;
  std::vector<DmlRegisteredOp> registered_ops_;
  DmlArena persistent_arena_;
  std::unordered_map<IDMLCompiledOperator*, std::pair<DmlPtr, uint64_t>>
      persistent_bindings_;
  ComPtr<ID3D12QueryHeap> profile_heap_;
  UINT64 profile_frequency_ = 0;
  friend class DmlUploadScope;
};

// RAII recorder for a command list plus the per-batch state hanging off it:
// the transient bump allocator cursor reset (the DESCRIPTOR pool itself is
// never reset -- tables are permanent). Mirrors the CUDA backend's
// forwardEval() running under the eval lock.
class DmlExecScope {
 public:
  DmlExecScope(DmlDeviceContext& ctx, ID3D12GraphicsCommandList* list,
               DmlArena* transient_arena, DmlArena* smolgen_arena,
               const std::vector<DmlArena*>* transient_ring = nullptr)
      : ctx_(ctx),
        list_(list),
        transient_arena_(transient_arena),
        smolgen_arena_(smolgen_arena),
        transient_ring_(transient_ring) {
    if (list_) {
      ID3D12DescriptorHeap* heap = ctx_.descriptor_heap();
      list_->SetDescriptorHeaps(1, &heap);
    }
  }

  ID3D12GraphicsCommandList* list() const { return list_; }
  DmlDeviceContext& ctx() const { return ctx_; }

  // During capture recording, DispatchOp appends each dispatch's rebind
  // payload here so the captured list can be replayed after re-binding this
  // io's pointers (see DmlRebindEntry). Null on every non-capture path.
  std::vector<DmlRebindEntry>* rebind_sink = nullptr;
  // #835 stage 7: LC0_DUMP_BODY stage dumps go to the OWNING network's
  // vector, not a process-global -- two live networks can no longer mix
  // their dumps (the old BodyDumps() static was the item's isolation ask).
  std::vector<BodyDump>* body_dumps = nullptr;
  // LC0_DML_PROFILE: stage labels, one per timestamp query recorded on this
  // list. Points at the io's persistent capture/record vector, so replay
  // keeps the labels without re-recording.
  std::vector<std::string>* profile_marks = nullptr;
  // head_overlap=1 suppresses the per-dispatch UAV barrier for the independent
  // tail group; the owning recording emits one barrier after the group.
  bool suppress_barrier = false;

  // Transient (DirectML-internal scratch) for one dispatch. In the default
  // global-barrier mode every dispatch gets the SAME base region: consecutive
  // dispatches are separated by a global UAV barrier (DispatchOperator), so
  // the region may be legally reused, and DirectML graphs' transient
  // requirements here reach ~100MB -- bump-allocating per dispatch exhausts
  // the arena within one batch. With `head_overlap=1` the caller supplies a
  // ring of independent scratch resources and each dispatch takes the next
  // one round-robin, so the three barrier-free tail dispatches share no
  // scratch.
  // Base of the region for the Smolgen-generated attention bias. The bias
  // must survive from the Smolgen graph dispatch to the attention dispatch,
  // so it cannot come from TakeTransient: that hands every caller the same
  // offset-0 region on purpose (DirectML's internal scratch is reusable
  // between barrier-separated dispatches), and the consuming graph's own DML
  // temporary would land on top of it. Only one encoder's bias is live at a
  // time, so a fixed single-tensor region in a dedicated arena is enough.
  DmlPtr SmolgenBase() const { return DmlPtr(smolgen_arena_->resource(), 0); }
  // Base of the per-eval smolgen INT8 scratch region, after the max-bias
  // reservation. Only live during a smolgen dispatch (like the bias, only one
  // encoder's scratch is live at a time).
  void set_smolgen_scratch_bytes(uint64_t bytes) { smolgen_scratch_bytes_ = bytes; }
  DmlPtr SmolgenScratch() const {
    return DmlPtr(smolgen_arena_->resource(), smolgen_scratch_bytes_);
  }

  DmlPtr TakeTransient(uint64_t bytes) {
    DmlArena* arena = transient_arena_;
    if (transient_ring_ && !transient_ring_->empty()) {
      arena = (*transient_ring_)[ring_cursor_++ % transient_ring_->size()];
    }
    if (bytes > arena->size()) {
      throw Exception(
          "directml backend: transient arena smaller (" +
          std::to_string(arena->size()) + " bytes) than a dispatch requires (" +
          std::to_string(bytes) + " bytes)");
    }
    return DmlPtr(arena->resource(), 0);
  }

 private:
  DmlDeviceContext& ctx_;
  ID3D12GraphicsCommandList* list_;
  DmlArena* transient_arena_;
  DmlArena* smolgen_arena_;
  const std::vector<DmlArena*>* transient_ring_ = nullptr;
  size_t ring_cursor_ = 0;
  uint64_t smolgen_scratch_bytes_ = 0;
};

inline void ProfileStage(std::string_view stage, DmlExecScope& scope) {
  if (!scope.profile_marks || !scope.list()) return;
  ID3D12QueryHeap* heap = scope.ctx().profile_heap();
  if (!heap) return;
  const UINT index = static_cast<UINT>(scope.profile_marks->size());
  if (index >= kProfileQuerySlots) return;
  scope.list()->EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, index);
  scope.profile_marks->emplace_back(stage);
}

}  // namespace directml_backend
}  // namespace lczero
