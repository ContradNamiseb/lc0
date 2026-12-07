#pragma once

// Generated verbatim from shaders/mha_transpose.hlsl by concatenating its
// exact bytes into a raw string literal -- do not hand-edit; edit the .hlsl
// file and regenerate. Compiled at runtime with D3DCompile, the same way
// kda_recurrence_shader_source.h is.

namespace lczero {
namespace directml_backend {

inline constexpr char kMhaTransposeShaderSource[] = R"HLSL(
// Head-split/merge transpose for the DirectML backend's MHA path.
//
// DirectML has no transpose operator, and strided ReinterpretView inputs to
// batched GEMMs with H>1 fail to create on this driver (Intel Iris Xe,
// system DirectML 1.x: m_device->CreateOperator returns E_INVALIDARG for a
// [N,H]-batched GEMM with strided inputs, while the identical [N,1]-batched
// form compiles). So head (de)interleaving runs here as a plain copy kernel,
// and all MHA GEMMs stay dense with batch [N*H, 1] (the shape already proven
// by the policy head's scores GEMM).
//
// mode 0 (split): out[(n*H+h)*64*D + s*D + d] = in[(n*64+s)*3*HD + {0,1,2}*HD + h*D + d]
//   in:  [T, 3*H*D] token-major dense (fused q/k/v projection);
//   out: [B=N*H, 64, D] dense batch-major.
// mode 1 (merge): out[(n*64+s)*HD + h*D + d] = in[(n*H+h)*64*D + s*D + d]
//   in:  [B, 64, D] dense (attention context);
//   out: [T, H*D] token-major dense (dense-projection input).

#ifndef INPUT_TYPE
#define INPUT_TYPE float
#endif

cbuffer TransposeConstants : register(b0) {
  uint batch_size;  // N
  uint heads;       // H
  uint head_dim;    // D (elements)
  uint elem_bytes;  // 4 (fp32) or 2 (fp16)
};

#ifdef VEC4_PATH
// Coalesced 16-byte Load4/Store4 path via raw root UAVs (RWByteAddressBuffer).
// Used whenever (head_dim * elem_bytes) % 16 == 0 (all standard transformer
// nets: D=32/64 in fp32 or fp16). Dispatched as (ceil(hd_chunks/64), 64, N)
// so each threadgroup reads/writes contiguous token rows without 3*HD row
// jumps and with a single integer division.
RWByteAddressBuffer in_buf   : register(u0);
RWByteAddressBuffer out_buf0 : register(u1);
RWByteAddressBuffer out_buf1 : register(u2);
RWByteAddressBuffer out_buf2 : register(u3);

[numthreads(64, 1, 1)]
void MhaTransposeSplit(uint3 tid : SV_GroupThreadID,
                       uint3 gtid : SV_GroupID) {
  // Out-major dispatch: (ceil(64 * head_chunks / 64), heads, batch_size).
  // Every threadgroup writes 1,024 contiguous bytes to out_buf0/1/2 (avoiding
  // 8KB power-of-2 stride L3 set conflicts across heads) while reading 128B+
  // contiguous cacheline bursts from in_buf at non-power-of-2 3*HD stride.
  const uint head_chunks = (head_dim * elem_bytes) >> 4;
  const uint head_total = 64u * head_chunks;
  const uint local_idx = gtid.x * 64u + tid.x;
  if (local_idx >= head_total) return;

  const uint h = gtid.y;
  const uint n = gtid.z;
  const uint s = local_idx / head_chunks;
  const uint c = local_idx - s * head_chunks;

  const uint hd_chunks = heads * head_chunks;
  const uint t = n * 64u + s;
  const uint in_base = ((t * 3u * heads + h) * head_chunks + c) << 4;
  const uint stride_bytes = hd_chunks << 4;
  const uint out_off = ((n * heads + h) * head_total + local_idx) << 4;

  out_buf0.Store4(out_off, in_buf.Load4(in_base));
  out_buf1.Store4(out_off, in_buf.Load4(in_base + stride_bytes));
  out_buf2.Store4(out_off, in_buf.Load4(in_base + 2u * stride_bytes));
}

[numthreads(64, 1, 1)]
void MhaTransposeMerge(uint3 tid : SV_GroupThreadID,
                       uint3 gtid : SV_GroupID) {
  const uint head_chunks = (head_dim * elem_bytes) >> 4;
  const uint hd_chunks = heads * head_chunks;
  const uint hd_idx = gtid.x * 64u + tid.x;
  if (hd_idx >= hd_chunks) return;

  const uint s = gtid.y;
  const uint n = gtid.z;
  const uint h = hd_idx / head_chunks;
  const uint c = hd_idx - h * head_chunks;

  const uint in_off = (((n * heads + h) * 64u + s) * head_chunks + c) << 4;
  const uint out_off = ((n * 64u + s) * hd_chunks + hd_idx) << 4;
  out_buf0.Store4(out_off, in_buf.Load4(in_off));
}
#else
// Scalar fallback when (head_dim * elem_bytes) % 16 != 0.
// All buffers are bound via raw root UAV descriptors to match their
// D3D12_RESOURCE_STATE_UNORDERED_ACCESS state.
RWStructuredBuffer<INPUT_TYPE> in_buf   : register(u0);
RWStructuredBuffer<INPUT_TYPE> out_buf0 : register(u1);
RWStructuredBuffer<INPUT_TYPE> out_buf1 : register(u2);
RWStructuredBuffer<INPUT_TYPE> out_buf2 : register(u3);

[numthreads(64, 1, 1)]
void MhaTransposeSplit(uint3 tid : SV_GroupThreadID,
                       uint3 gtid : SV_GroupID) {
  const uint total = batch_size * heads * 64u * head_dim;
  const uint groups = (total + 63u) / 64u;
  if (gtid.x >= groups) return;
  const uint flat = gtid.x * 64u + tid.x;
  if (flat >= total) return;

  const uint d = flat % head_dim;
  const uint s = (flat / head_dim) % 64u;
  const uint h = (flat / (head_dim * 64u)) % heads;
  const uint n = flat / (head_dim * 64u * heads);

  const uint t = n * 64u + s;
  const uint HD = heads * head_dim;
  const uint base = t * (3u * HD) + h * head_dim + d;

  out_buf0[flat] = in_buf[base];
  out_buf1[flat] = in_buf[base + HD];
  out_buf2[flat] = in_buf[base + 2u * HD];
}

[numthreads(64, 1, 1)]
void MhaTransposeMerge(uint3 tid : SV_GroupThreadID,
                       uint3 gtid : SV_GroupID) {
  const uint total = batch_size * heads * 64u * head_dim;
  const uint groups = (total + 63u) / 64u;
  if (gtid.x >= groups) return;
  const uint flat = gtid.x * 64u + tid.x;
  if (flat >= total) return;

  const uint HD = heads * head_dim;
  const uint hd = flat % HD;
  const uint t = flat / HD;
  const uint h = hd / head_dim;
  const uint d = hd % head_dim;
  const uint n = t / 64u;
  const uint s = t % 64u;
  out_buf0[flat] = in_buf[((n * heads + h) * 64u + s) * head_dim + d];
}
#endif
)HLSL";

}  // namespace directml_backend
}  // namespace lczero
