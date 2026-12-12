#pragma once

// Generated verbatim from shaders/flash_attn.hlsl -- do not hand-edit;
// edit the .hlsl file and regenerate.

namespace lczero {
namespace directml_backend {

inline constexpr char kFlashAttnShaderSource[] = R"HLSL(
// Exact single-dispatch FlashAttention for the DirectML backend's MHA path.
//
// Replaces three dispatches per encoder -- the head-split transpose, the
// attention DML graph (QK^T + SmolgenBias + Softmax + Attn*V) and the
// merge transpose -- with a single shader that reads the QKV projection
// directly, so mha_transpose is skipped too:
//
//   in:  qkv [T, 3*H*D] fp32 token-major dense (fused q/k/v projection,
//        Q then K then V blocks, the same layout MhaTransposeSplit reads);
//        bias [N, H, 64, 64] fp32 (SmolgenBase arena, [B=N*H, 64, 64]).
//   out: merged [T, H*D] fp32 token-major (the dense-projection input,
//        the same layout MhaTransposeMerge writes).
//
// One thread group per (head, batch) pair ([64,1,1] threads, thread s owns
// query row s). K/V stream once through 16-row groupshared tiles (outer
// loop over the 4 tiles of 64); the 64x64 score tile stays on chip. Per
// group the global traffic is one read each of Q/K/V/bias plus one write
// of the output -- at B=32,H=8 the DML graph's [256,1]-batched GEMMs and 30
// [256,64,64] fp32 score round-trips collapse into 10 dispatches, plus the
// qt/kt/vt/ctxb transpose traffic disappears. SLM budget: K tile + V tile
// + score tile = 4 + 4 + 16.25KB, inside the cs_5_1 32KB limit.
//
// The head dimension rides a compile-time FA_D macro (one PSO per geometry,
// like KdaRecurrenceLayer's key_dim/value_dim specialization), so every
// D-loop fully unrolls into scalar registers: no dynamically-indexed local
// arrays (which FXC spills to global memory) and maximum ILP on the dots.
// The score tile is padded to 65 columns so the 64 threads' same-column
// accesses spread over all 32 banks.
//
// Math is the textbook two-pass softmax attention, in fp32 throughout:
//   pass 1: score(s,j) = dot(q_s, k_j) * scale + bias, kept in SLM;
//           row max and normalizer over j;
//   pass 2: out(s,d) = sum_j softmax(score(s,j)) * v_j(d).
// Dots and the output accumulation run in ascending index order, matching
// the reference GEMM/softmax composition up to ~1e-6 association drift --
// orders of magnitude inside this backend's 2e-4 parity bar against BLAS.
// (Per the warning in BuildMhaAttn: anything replacing the attention block
// must be validated on TRAINED nets, not just the parity suite.)
//
// seq is always 64 (board squares); H rides root constants, so blocks that
// share D share the PSO. has_bias=0 skips the bias read (policy encoders
// have no Smolgen); bias must still bind a valid address (a null root
// descriptor removes the device), it is simply never read.

#ifndef FA_D
#define FA_D 32
#endif

cbuffer FlashAttnConstants : register(b0) {
  uint fa_batch;    // N
  uint fa_heads;    // H
  uint fa_has_bias; // 1 = add bias, 0 = skip
  float fa_scale;   // 1 / sqrt(D)
  uint fa_pad0;
  uint fa_pad1;
  uint fa_pad2;
  uint fa_pad3;
};

RWByteAddressBuffer fa_qkv : register(u0);
RWByteAddressBuffer fa_bias : register(u1);
RWByteAddressBuffer fa_out : register(u2);

// K tile + V tile (16x64 fp32 each) + score tile (64x64, padded to 65
// columns for bank spread) = 24.25KB of the cs_5_1 32KB shared local
// memory. Only the first FA_D columns of the K/V tiles are used.
groupshared float fa_k[16][64];
groupshared float fa_v[16][64];
groupshared float fa_scores[64][65];

[numthreads(64, 1, 1)]
void FlashAttn(uint3 tid : SV_GroupThreadID, uint3 gtid : SV_GroupID) {
  const uint h = gtid.x;
  const uint n = gtid.y;
  if (h >= fa_heads || n >= fa_batch) return;
  const uint s = tid.x; // query row 0..63

  const uint HD = fa_heads * (uint)FA_D;
  const uint t = n * 64u + s;
  const uint b = n * fa_heads + h;

  // Query row into registers (FA_D is compile-time, so this unrolls into
  // scalar registers with no spill).
  float q[FA_D];
  for (uint dq = 0u; dq < (uint)FA_D; ++dq) {
    q[dq] = asfloat(fa_qkv.Load((t * 3u * HD + h * (uint)FA_D + dq) << 2));
  }

  // Pass 1: this row's scores into SLM, one K tile at a time.
  for (uint tile = 0u; tile < 4u; ++tile) {
    const uint j0 = tile * 16u;
    for (uint li = s; li < 16u * (uint)FA_D; li += 64u) {
      const uint lr = li / (uint)FA_D;
      const uint lc = li - lr * (uint)FA_D;
      const uint jt = n * 64u + j0 + lr;
      fa_k[lr][lc] =
          asfloat(fa_qkv.Load((jt * 3u * HD + HD + h * (uint)FA_D + lc) << 2));
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint lr = 0u; lr < 16u; ++lr) {
      const uint jr = j0 + lr;
      float dot = q[0] * fa_k[lr][0];
      for (uint dk = 1u; dk < (uint)FA_D; ++dk) {
        dot += q[dk] * fa_k[lr][dk];
      }
      dot *= fa_scale;
      if (fa_has_bias != 0u) {
        dot += asfloat(fa_bias.Load((b * 4096u + s * 64u + jr) << 2));
      }
      fa_scores[s][jr] = dot;
    }
    GroupMemoryBarrierWithGroupSync();
  }

  // Row max and normalizer over the SLM row.
  float mx = fa_scores[s][0];
  for (uint jn = 1u; jn < 64u; ++jn) {
    mx = max(mx, fa_scores[s][jn]);
  }
  float sum = 0.0f;
  for (uint js = 0u; js < 64u; ++js) {
    sum += exp(fa_scores[s][js] - mx);
  }
  const float inv_sum = 1.0f / sum;

  // Normalize the SLM row once (64 exps), so pass 2 is pure MACs.
  for (uint jq = 0u; jq < 64u; ++jq) {
    fa_scores[s][jq] = exp(fa_scores[s][jq] - mx) * inv_sum;
  }

  // Pass 2: out(s,d) = sum over tiles of p * v. The accumulator unrolls
  // into scalar registers (FA_D compile-time).
  float acc[FA_D];
  for (uint da = 0u; da < (uint)FA_D; ++da) {
    acc[da] = 0.0f;
  }
  for (uint tile2 = 0u; tile2 < 4u; ++tile2) {
    const uint j0 = tile2 * 16u;
    for (uint li = s; li < 16u * (uint)FA_D; li += 64u) {
      const uint lr = li / (uint)FA_D;
      const uint lc = li - lr * (uint)FA_D;
      const uint jt = n * 64u + j0 + lr;
      fa_v[lr][lc] = asfloat(
          fa_qkv.Load((jt * 3u * HD + 2u * HD + h * (uint)FA_D + lc) << 2));
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint lr = 0u; lr < 16u; ++lr) {
      const float p = fa_scores[s][j0 + lr];
      for (uint dv = 0u; dv < (uint)FA_D; ++dv) {
        acc[dv] += p * fa_v[lr][dv];
      }
    }
  }

  // Epilogue: store the merged token-major row.
  const uint o_base = (t * HD + h * (uint)FA_D) << 2;
  for (uint dout = 0u; dout < (uint)FA_D; ++dout) {
    fa_out.Store(o_base + (dout << 2), asuint(acc[dout]));
  }
}
)HLSL";

}  // namespace directml_backend
}  // namespace lczero
