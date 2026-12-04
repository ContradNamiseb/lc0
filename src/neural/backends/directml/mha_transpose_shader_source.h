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
// mode 0 (split): out[(n*H+h)*64*D + s*D + d] = in[(n*64+s)*HD + h*D + d]
//   in:  [T, H*D] token-major dense (a q/k/v projection);
//   out: [B=N*H, 64, D] dense batch-major.
// mode 1 (merge): out[(n*64+s)*HD + h*D + d] = in[(n*H+h)*64*D + s*D + d]
//   in:  [B, 64, D] dense (attention context);
//   out: [T, H*D] token-major dense (dense-projection input).
//
// One thread per output element; total = N*H*64*D in both modes.

#ifndef INPUT_TYPE
#define INPUT_TYPE float
#endif

cbuffer TransposeConstants : register(b0) {
  uint batch_size;  // N
  uint heads;       // H
  uint head_dim;    // D
  uint pad0;
};

// agora thread 19 RR2/P2 step S3: all buffers are bound via raw root
// UAV descriptors to match their D3D12_RESOURCE_STATE_UNORDERED_ACCESS state.
// Split uses in_buf and out_buf0/1/2 (q, k, v). Merge uses in_buf and out_buf0.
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
)HLSL";

}  // namespace directml_backend
}  // namespace lczero
