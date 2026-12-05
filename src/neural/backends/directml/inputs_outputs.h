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

#include <d3d12.h>
#include <wrl/client.h>

#include <cstdio>
#include <unordered_map>

#include "neural/network.h"
#include "utils/exception.h"

#include "neural/backends/directml/dml_common.h"

namespace lczero {
namespace directml_backend {

using Microsoft::WRL::ComPtr;

namespace detail {
// SetDebugName moved to dml_common.h in stage 7 (arenas/heaps need it too).

// Same helper the DirectMLX scratch code used, kept here so
// InputsOutputs's constructor stays a straight list of buffer sizes rather
// than repeating CreateCommittedResource's eight arguments nine times.
// #835 stage 4: every failure names itself (label, bytes, heap type, hr),
// and every success is labelled for capture tools. The 5-arg overload keeps
// the pre-existing call sites (flags in 5th position) source-compatible.
inline ComPtr<ID3D12Resource> CreateBuffer(
    ID3D12Device* device, uint64_t size, D3D12_HEAP_TYPE heap_type,
    D3D12_RESOURCE_STATES initial_state, const char* label,
    D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_NONE) {
  D3D12_HEAP_PROPERTIES heap_props = {};
  heap_props.Type = heap_type;

  D3D12_RESOURCE_DESC desc = {};
  desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
  desc.Width = size;
  desc.Height = 1;
  desc.DepthOrArraySize = 1;
  desc.MipLevels = 1;
  desc.SampleDesc.Count = 1;
  desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
  desc.Flags = flags;

  ComPtr<ID3D12Resource> resource;
  const HRESULT hr = device->CreateCommittedResource(
      &heap_props, D3D12_HEAP_FLAG_NONE, &desc, initial_state, nullptr,
      IID_PPV_ARGS(&resource));
  if (FAILED(hr)) {
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "Failed to create D3D12 buffer '%s' (%llu bytes, heap "
                  "type %d): HRESULT 0x%08lx",
                  label, static_cast<unsigned long long>(size),
                  static_cast<int>(heap_type), hr);
    // #852 finding 9: allocation failure (OOM above all) is the most likely
    // real GPU error and must not bypass the stage-8 snapshot path.
    if (DmlSnapshotHook()) DmlSnapshotHook()(hr, label);
    throw Exception(buf);
  }
  SetDebugName(resource.Get(), label);
  return resource;
}

inline ComPtr<ID3D12Resource> CreateBuffer(
    ID3D12Device* device, uint64_t size, D3D12_HEAP_TYPE heap_type,
    D3D12_RESOURCE_STATES initial_state,
    D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_NONE) {
  return CreateBuffer(device, size, heap_type, initial_state, "dml-buffer",
                      flags);
}
}  // namespace detail

// D3D12 analog of sycl/inputs_outputs.h: one InputsOutputs owns every
// upload/default/readback buffer a single in-flight computation touches,
// sized once at construction for the backend's fixed max batch size and
// never resized or reallocated per call. Non-copyable/non-movable for the
// same reason the SYCL and OpenVINO ones are -- a command list can be
// mid-recording against these resources when a computation is destroyed,
// and there is no safe way to duplicate a mapped D3D12 upload/readback
// pointer.
struct InputsOutputs {
  InputsOutputs(const InputsOutputs&) = delete;
  InputsOutputs& operator=(const InputsOutputs&) = delete;
  InputsOutputs(InputsOutputs&&) = delete;
  InputsOutputs& operator=(InputsOutputs&&) = delete;

  // io_id labels this slot's resources for capture/debug tooling (#835
  // stage 4). Every create and map HRESULT is checked BEFORE the result is
  // used, so a mid-construction throw leaves only fully-constructed ComPtr
  // members to unwind -- and because Unmap is gated on the MAPPED POINTER
  // (non-null proves the Map succeeded), a throw can neither strand a
  // mapping nor unmap a never-mapped resource. A destructor never runs on a
  // partially-constructed object; the member invariants above are what make
  // that safe.
  InputsOutputs(ID3D12Device* device, int max_batch_size, bool wdl,
                bool moves_left, int io_id, bool profile_enabled = false)
      : table_slot_(io_id % 2),
        has_wdl_(wdl),
        has_mlh_(moves_left),
        io_id_(io_id) {
    // Function-try-block: a throw mid-construction runs the destructor of
    // NOTHING (no destructor on a partially-constructed object), but this
    // catch does run before members unwind -- so mappings made before the
    // failure are removed before their resources are released, which D3D12
    // forbids doing the other way around. Combined with every create/map
    // being ReportD3DErrors-checked before use, a failing device cannot
    // produce a null dereference, a leaked mapping, or an Unmap of a
    // never-mapped resource.
    try {
    ReportD3DErrors(
        device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT,
                                       IID_PPV_ARGS(&command_allocator_)),
        "io CreateCommandAllocator");
    ReportD3DErrors(
        device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT,
                                  command_allocator_.Get(), nullptr,
                                  IID_PPV_ARGS(&command_list_)),
        "io CreateCommandList");
    ReportD3DErrors(command_list_->Close(), "io initial Close");
    ReportD3DErrors(
        device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence_)),
        "io CreateFence");
    // Per-io wait event. The context's single upload/init event cannot be
    // shared by two concurrent waits: SetEventOnCompletion would retarget it
    // to the other fence and one waiter would return before its own work
    // finished. pipeline=true relies on two evals waiting concurrently.
    fence_event_ = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!fence_event_) {
      throw Exception("directml backend: io CreateEvent failed");
    }
    const std::wstring pfx = L"dml-io" + std::to_wstring(io_id_) + L"-";
    detail::SetDebugName(command_allocator_.Get(), pfx + L"allocator");
    detail::SetDebugName(command_list_.Get(), pfx + L"command-list");
    detail::SetDebugName(fence_.Get(), pfx + L"fence");

    const uint64_t input_bytes =
        static_cast<uint64_t>(max_batch_size) * kInputPlanes * 64 * sizeof(float);
    input_upload_ = detail::CreateBuffer(device, input_bytes,
                                         D3D12_HEAP_TYPE_UPLOAD,
                                         D3D12_RESOURCE_STATE_GENERIC_READ,
                                          Lbl("input-upload").c_str());
    ReportD3DErrors(
        input_upload_->Map(0, nullptr,
                           reinterpret_cast<void**>(&input_mapped_)),
        "io Map input_upload");
    input_gpu_ = detail::CreateBuffer(
        device, input_bytes, D3D12_HEAP_TYPE_DEFAULT,
        D3D12_RESOURCE_STATE_COPY_DEST, Lbl("input-gpu").c_str(),
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);

    constexpr int kPolicySize = 1858;
    const uint64_t policy_bytes =
        static_cast<uint64_t>(max_batch_size) * kPolicySize * sizeof(float);
    policy_gpu_ = detail::CreateBuffer(
        device, policy_bytes, D3D12_HEAP_TYPE_DEFAULT,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS, Lbl("policy-gpu").c_str(),
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    policy_readback_ = detail::CreateBuffer(
        device, policy_bytes, D3D12_HEAP_TYPE_READBACK,
        D3D12_RESOURCE_STATE_COPY_DEST, Lbl("policy-readback").c_str());
    ReportD3DErrors(
        policy_readback_->Map(
            0, nullptr, const_cast<void**>(reinterpret_cast<const void**>(&policy_mapped_))),
        "io Map policy_readback");

    const uint64_t value_bytes =
        static_cast<uint64_t>(max_batch_size) * (has_wdl_ ? 3 : 1) * sizeof(float);
    value_gpu_ = detail::CreateBuffer(
        device, value_bytes, D3D12_HEAP_TYPE_DEFAULT,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS, Lbl("value-gpu").c_str(),
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    value_readback_ = detail::CreateBuffer(
        device, value_bytes, D3D12_HEAP_TYPE_READBACK,
        D3D12_RESOURCE_STATE_COPY_DEST, Lbl("value-readback").c_str());
    ReportD3DErrors(
        value_readback_->Map(
            0, nullptr, const_cast<void**>(reinterpret_cast<const void**>(&value_mapped_))),
        "io Map value_readback");

    if (has_mlh_) {
      const uint64_t mlh_bytes = static_cast<uint64_t>(max_batch_size) * sizeof(float);
      moves_left_gpu_ = detail::CreateBuffer(
          device, mlh_bytes, D3D12_HEAP_TYPE_DEFAULT,
          D3D12_RESOURCE_STATE_UNORDERED_ACCESS, Lbl("movements-gpu").c_str(),
          D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
      moves_left_readback_ = detail::CreateBuffer(
          device, mlh_bytes, D3D12_HEAP_TYPE_READBACK,
          D3D12_RESOURCE_STATE_COPY_DEST, Lbl("movements-readback").c_str());
      ReportD3DErrors(
          moves_left_readback_->Map(
              0, nullptr,
              const_cast<void**>(reinterpret_cast<const void**>(&moves_left_mapped_))),
          "io Map moves_left_readback");
      committed_bytes_ += mlh_bytes * 2;
    }
    if (profile_enabled) {
      const uint64_t profile_bytes =
          static_cast<uint64_t>(kProfileQuerySlots) * sizeof(UINT64);
      profile_readback_ = detail::CreateBuffer(
          device, profile_bytes, D3D12_HEAP_TYPE_READBACK,
          D3D12_RESOURCE_STATE_COPY_DEST, Lbl("profile-readback").c_str());
      ReportD3DErrors(profile_readback_->Map(
                          0, nullptr,
                          const_cast<void**>(reinterpret_cast<const void**>(
                              &profile_mapped_))),
                      "io Map profile_readback");
      committed_bytes_ += profile_bytes;
    }
    // #835 stage 8: this slot's committed-bytes figure for the memory
    // snapshot. Upload+default+readback, everything the ctor allocated.
    committed_bytes_ =
        committed_bytes_ +  // (mlh, added above when present)
        (static_cast<uint64_t>(max_batch_size) * kInputPlanes * 64 +
         static_cast<uint64_t>(max_batch_size) * kPolicySize) *
            2 * sizeof(float) +
        static_cast<uint64_t>(max_batch_size) * (has_wdl_ ? 3 : 1) *
            2 * sizeof(float);
    } catch (...) {
      if (input_mapped_) input_upload_->Unmap(0, nullptr);
      if (policy_mapped_) policy_readback_->Unmap(0, nullptr);
      if (value_mapped_) value_readback_->Unmap(0, nullptr);
      if (moves_left_mapped_) moves_left_readback_->Unmap(0, nullptr);
      if (profile_mapped_) profile_readback_->Unmap(0, nullptr);
      // The destructor never runs on a partially-constructed object; this
      // catch is the only place that can close the wait event.
      if (fence_event_) CloseHandle(fence_event_);
      fence_event_ = nullptr;
      input_mapped_ = nullptr;
      policy_mapped_ = nullptr;
      value_mapped_ = nullptr;
      moves_left_mapped_ = nullptr;
      profile_mapped_ = nullptr;
      throw;
    }
  }

  ~InputsOutputs() {
    // Gated on the MAPPED pointer, not the resource: a null mapped_ is the
    // proof no successful Map happened, so Unmap is exactly never called on
    // an un-mapped resource and always called once on a mapped one.
    if (input_mapped_) input_upload_->Unmap(0, nullptr);
    if (policy_mapped_) policy_readback_->Unmap(0, nullptr);
    if (value_mapped_) value_readback_->Unmap(0, nullptr);
    if (moves_left_mapped_) moves_left_readback_->Unmap(0, nullptr);
    if (profile_mapped_) profile_readback_->Unmap(0, nullptr);
    if (fence_event_) CloseHandle(fence_event_);
  }

  // Per-position command recording: one allocator/list pair per
  // InputsOutputs (not shared) so the free-list in network_directml.cc can
  // hand a fully independent recording context to each in-flight
  // computation, mirroring how sycl's InputsOutputs owns its own queue
  // reference rather than sharing one across concurrent computations.
  ComPtr<ID3D12CommandAllocator> command_allocator_;
  ComPtr<ID3D12GraphicsCommandList> command_list_;
  ComPtr<ID3D12Fence> fence_;
  HANDLE fence_event_ = nullptr;
  uint64_t fence_value_ = 0;
  // Binding-table slot for this io (see DmlDeviceContext::tables_). Fixed for
  // the io's lifetime so every captured list it records/replays uses the same
  // table pair member.
  const int table_slot_;

  // CUDA-graph-style capture/replay (directml backend): one pre-recorded
  // command list per batch size this io has evaluated. Everything a list
  // touches -- these buffers, the network's arenas, the weight arena, and the
  // per-op binding tables -- is address-stable, so a recording replays
  // forever; replay skips the per-eval host record/rebind pass (~1ms, most of
  // the non-GPU time at small batches). Lazily captured per (io, size).
  struct CapturedEval {
    ComPtr<ID3D12CommandAllocator> alloc;
    ComPtr<ID3D12GraphicsCommandList> list;
    // Every DML dispatch bound while recording this list, in order: replay
    // re-applies these bindings (this io's pointers) before Execute under
    // DML_EXECUTION_FLAG_DESCRIPTORS_VOLATILE (see dml_common.h DmlRebindEntry).
    std::vector<DmlRebindEntry> rebinds;
    std::vector<std::string> profile_marks;
  };
  std::unordered_map<int, CapturedEval> captured_;

  // Host-visible input staging (CPU writes here in AddInput()) and its
  // GPU-visible default-heap counterpart (copied into once per
  // ComputeBlocking(), not once per AddInput()).
  ComPtr<ID3D12Resource> input_upload_;
  ComPtr<ID3D12Resource> input_gpu_;
  float* input_mapped_ = nullptr;

  // Output default-heap buffers plus their mapped readback counterparts.
  ComPtr<ID3D12Resource> policy_gpu_;
  ComPtr<ID3D12Resource> policy_readback_;
  const float* policy_mapped_ = nullptr;

  ComPtr<ID3D12Resource> value_gpu_;
  ComPtr<ID3D12Resource> value_readback_;
  const float* value_mapped_ = nullptr;

  ComPtr<ID3D12Resource> moves_left_gpu_;
  ComPtr<ID3D12Resource> moves_left_readback_;
  const float* moves_left_mapped_ = nullptr;

  ComPtr<ID3D12Resource> profile_readback_;
  const UINT64* profile_mapped_ = nullptr;
  std::vector<std::string> record_profile_marks_;
  const std::vector<std::string>* active_profile_marks_ = nullptr;

  const bool has_wdl_;
  const bool has_mlh_;
  // #835 stage 7: every per-io object carries the io id in its debug name,
  // so a capture tool attributes buffers/lists/fences to an io slot at a
  // glance. Used only at construction; the string dies with the call.
  std::string Lbl(const char* what) const {
    return "dml-io" + std::to_string(io_id_) + "-" + what;
  }
  const int io_id_;  // labels this slot's resources (stage 4 naming)
 public:
  uint64_t committed_bytes_ = 0;  // stage 8: ctor-allocated bytes, for the
                                  // per-io figure in the memory snapshot.
 private:
};

}  // namespace directml_backend
}  // namespace lczero
