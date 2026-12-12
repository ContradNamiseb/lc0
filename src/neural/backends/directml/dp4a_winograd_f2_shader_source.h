#pragma once

// Generated verbatim from shaders/dp4a_winograd_f2.hlsl -- do not hand-edit;
// edit the .hlsl file and regenerate.

namespace lczero {
namespace directml_backend {

inline constexpr char kDp4aWinogradF2ShaderSource[] = R"HLSL(
// SM 6.4 DP4A INT8 Winograd F(2x2,3x3) dynamic trunk convolutions
// (T74 C=128 ReLU, T79 C=192 Mish residual blocks, 8x8 boards).
//
// Per-point dynamic quantization (Stage 6A winner): activations are
// transformed to V = B^T d B (pure add/sub, zero muls) and quantized
// per (point, tile) with a runtime ceiling scale
// (scale = max(absmax_over_Cin, 1e-6) / 127, q in [-127, 127] signed,
// no zero-point shift, so the GEMM needs no (128 - zp) correction).
// Weights U = G W G^T are pre-quantized per (point, C_out) at load time
// (qcal sidecar TAG_W_SCALES) and stored k4-major [16, K4, C_out] words
// (K4 = C_in/4, 4 packed int8 per word) for the tiled Pass-2 GEMM.
//
// Pass 1 (fused input transform + dynamic quantize, ONE dispatch):
//   FP32 NCHW [N, C, 8, 8] -> V_q int8 [N, 16, 16, C] + row_scales [N,16,16].
//   16 tiles per board (4x4 tiles at stride 2 over pad-1 input); the tile
//   loads follow E2-nest order (inner 3-tap row first) for locality.
// Pass 2 (batched 16-point INT8 GEMM, ONE dispatch, z = point):
//   SLM/register-tiled DP4A (dp4a_gemm.hlsl 64x64 pattern): each thread owns
//   an 8x4 register tile; M[p, row, co] (int32), rows = 16*N, no dequant yet.
//   U_q is k4-major [16, K4, Cout] words at load time (dp4a W contract).
// Pass 3a/3b (fused dequant + inverse + bias [+ act], ONE dispatch each):
//   Y = A^T M A (pure add/sub) * row_scale * w_scale + bias[co] (+ act);
//   conv1 fuses act (ReLU/Mish), conv2 writes bias-only FP32 NCHW h2 and the
//   existing SeTailLayer handles skip-add + act + SE (same arenas contract
//   as the spatial DP4A path).
//
// Accumulators start from a variable zero (never a literal in
// dot4add_i8packed, per #3169). HLSL round() matches the CPU dynamic
// ceiling convention used by the Stage 6A simulator (verified by the
// parity test, not assumed bitwise).
//
// Compile-time defines:
//   CIN_  - input channels (multiple of 16; 128 or 192)
//   COUT_ - output channels (any; guarded stores, e.g. 128 or 192)
//   MISH_ACTIVATION - define for Mish activation; otherwise ReLU (pass 3a).
#ifndef CIN_
#define CIN_ 128
#endif
#ifndef COUT_
#define COUT_ 128
#endif

static const uint kTiles = 16u;
static const uint kPoints = 16u;

// F(2x2,3x3) input transform factored as E = d B^T then V = B^T E.
// Bt rows: [1,0,-1,0] [0,1,1,0] [0,-1,1,0] [0,1,0,-1].
// E[y][b] for one tile row y and all b:
void ERow(float d0, float d1, float d2, float d3,
          out float e0, out float e1, out float e2, out float e3) {
  e0 = d0 - d2;
  e1 = d1 + d2;
  e2 = d2 - d1;
  e3 = d1 - d3;
}

float ActivateW(float x) {
#ifdef MISH_ACTIVATION
  float softplus = (x > 0.0f ? x : 0.0f) + log(1.0f + exp(-abs(x)));
  return x * tanh(softplus);
#else
  return x > 0.0f ? x : 0.0f;
#endif
}

// ===========================================================================
// Pass 1: Fused input transform V = B^T d B + per-point-per-tile dynamic
// symmetric int8 quantize. FP32 NCHW [N, CIN, 8, 8] ->
//   V_q int8 [N, 16, 16, CIN] (byte-packed, 4 channels/uint32 word) +
//   row_scales fp32 [N, 16, 16].
// Dispatch: (N * 16, 1, 1) groups of [256,1,1] (one group per board tile).
// Thread (p, g): point p = tid/16, channel-group g = tid%16, each owning
// CIN/16 consecutive channels (8 for C=128, 12 for C=192; both 4-aligned
// for packed stores). Single NCHW sweep: each channel's 4x4 patch is loaded
// once (one Load4 per patch row on interior tile columns), transformed to V,
// cached in registers for the quantize phase, and absmax-reduced; the scale
// broadcast then quantizes from registers. Requires CIN % 64 == 0.
// ===========================================================================
cbuffer WinoTqParams : register(b0) {
  uint wq_batch;
};

RWByteAddressBuffer wq_src_nchw : register(u0);
RWByteAddressBuffer wq_vq : register(u1);
RWByteAddressBuffer wq_scales : register(u2);

groupshared float wq_absmax[16][16];

[numthreads(256, 1, 1)]
void WinoF2TransformQuantize(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID) {
  const uint n = gid.x / 16u;
  const uint tile = gid.x % 16u;
  if (n >= wq_batch) return;
  const uint p = tid.x / 16u;
  const uint g = tid.x % 16u;
  const uint a = p / 4u;
  const uint b = p % 4u;
  const uint ti = tile / 4u;
  const uint tj = tile % 4u;
  const uint ch_per = CIN_ / 16u;
  const uint c0 = g * ch_per;
  const uint nchw_board = n * CIN_ * 64u;
  // V for every owned channel, cached in registers across the scale
  // broadcast below: the second NCHW sweep and second transform the old
  // code did become a register re-read (bit-identical values). Patch rows
  // are 4 contiguous x, so one Load4 covers a row on interior tile columns;
  // the pad-1 fringe columns fall back to scalar loads.
  float v_cache[12];
  float mx = 0.0f;
  const int wq_px0 = (int)(2u * tj) - 1;
  [unroll]
  for (uint ci = 0u; ci < ch_per; ++ci) {
    const uint c = c0 + ci;
    const uint crow = nchw_board + c * 64u;
    float eb[4];
    [unroll]
    for (uint y = 0u; y < 4u; ++y) {
      const int pyy = (int)(2u * ti + y) - 1;
      float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
      if (pyy >= 0 && pyy < 8) {
        const uint rbase = crow + (uint)pyy * 8u;
        if (wq_px0 >= 0 && wq_px0 + 3 < 8) {
          const float4 rv = asfloat(wq_src_nchw.Load4((rbase + (uint)wq_px0) << 2));
          t0 = rv.x;
          t1 = rv.y;
          t2 = rv.z;
          t3 = rv.w;
        } else {
          if (wq_px0 >= 0 && wq_px0 < 8)
            t0 = asfloat(wq_src_nchw.Load((rbase + (uint)wq_px0) << 2));
          if (wq_px0 + 1 >= 0 && wq_px0 + 1 < 8)
            t1 = asfloat(wq_src_nchw.Load((rbase + (uint)(wq_px0 + 1)) << 2));
          if (wq_px0 + 2 >= 0 && wq_px0 + 2 < 8)
            t2 = asfloat(wq_src_nchw.Load((rbase + (uint)(wq_px0 + 2)) << 2));
          if (wq_px0 + 3 >= 0 && wq_px0 + 3 < 8)
            t3 = asfloat(wq_src_nchw.Load((rbase + (uint)(wq_px0 + 3)) << 2));
        }
      }
      float e0, e1, e2, e3;
      ERow(t0, t1, t2, t3, e0, e1, e2, e3);
      eb[y] = (b == 0u) ? e0 : ((b == 1u) ? e1 : ((b == 2u) ? e2 : e3));
    }
    float v = (a == 0u) ? (eb[0] - eb[2])
              : ((a == 1u) ? (eb[1] + eb[2])
                 : ((a == 2u) ? (eb[2] - eb[1]) : (eb[1] - eb[3])));
    v_cache[ci] = v;
    mx = max(mx, abs(v));
  }
  wq_absmax[p][g] = mx;
  GroupMemoryBarrierWithGroupSync();
  if (g == 0u) {
    float rmax = wq_absmax[p][0];
    for (uint k = 1u; k < 16u; ++k) rmax = max(rmax, wq_absmax[p][k]);
    const float scale = max(rmax, 1e-6f) / 127.0f;
    wq_scales.Store(((n * 16u + tile) * 16u + p) << 2, asuint(scale));
    wq_absmax[p][0] = scale;
  }
  GroupMemoryBarrierWithGroupSync();
  const float inv = 1.0f / wq_absmax[p][0];
  const uint c4n = CIN_ / 4u;
  const uint rows = wq_batch * 16u;
  const uint vq_row = (p * rows + (n * 16u + tile)) * c4n;
  for (uint ci = 0u; ci < ch_per; ci += 4u) {
    const uint c = c0 + ci;
    uint packed = 0u;
    [unroll]
    for (uint k = 0u; k < 4u; ++k) {
      // V was cached in registers above: same value, no second NCHW sweep.
      int q = (int)round(v_cache[ci + k] * inv);
      q = clamp(q, -127, 127);
      packed |= ((uint)(q & 255) << (k * 8u));
    }
    wq_vq.Store((vq_row + (c / 4u)) << 2, packed);
  }
}




// ===========================================================================
// Pass 2: Batched 16-point INT8 GEMM -> int32 M [16, 16*N, COUT_].
// M[p, row, co] = sum_i V_q * U_q, rows = 16*N, no dequant yet (Pass 3
// multiplies by row_scale * w_scale).
//
// SLM/register-tiled DP4A GEMM reusing the dp4a_gemm.hlsl pattern: a 64x64
// output tile per workgroup ([numthreads(16, 8, 1)] = 128 threads,
// BK = 8 words = 32 channels per step); each thread owns an 8x4 register
// tile (8 int4 accumulators, 32 int32 outputs), with 1 Load4 of A and 1
// Load4 of B per thread per K-step, broadcast SLM A reads and
// zero-bank-conflict split SLM B reads.
// Dispatch: (ceil(COUT/64), ceil(rows/64), 16); SV_GroupID.z = point p.
// A (V_q): the per-point slice is dense row-major [rows, CIN], i.e. the
// dp4a A contract ([M, K/4] uint32 words). U_q is repacked at load time to
// k4-major [16, K4, COUT] words, i.e. the dp4a W contract ([K/4, N]
// uint32 words, contiguous in N for vectorized B loads).
// Requires CIN % 32 == 0 (the host gates C % 64 == 0) and COUT % 4 == 0.
// Accumulators start from a variable zero (never a literal in
// dot4add_i8packed, per #3169).
// ===========================================================================
cbuffer WinoGemmParams : register(b0) {
  uint wg_batch;
  uint wg_cout;
};

RWByteAddressBuffer wg_vq : register(u0);
RWByteAddressBuffer wg_uq : register(u1);
RWByteAddressBuffer wg_m : register(u2);

groupshared uint wino_as[8][65];
groupshared uint wino_bs0[8][16];
groupshared uint wino_bs1[8][16];
groupshared uint wino_bs2[8][16];
groupshared uint wino_bs3[8][16];

[numthreads(16, 8, 1)]
void WinoF2GemmInt32(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID) {
  const uint p = gid.z;
  if (p >= 16u) return;
  const uint rows = wg_batch * 16u;
  const uint k4n = CIN_ / 4u;
  const uint tx = tid.x;
  const uint ty = tid.y;
  const uint flat_tid = (ty << 4) + tx;

  const uint m_base = gid.y << 6;
  const uint n_base = gid.x << 6;

  const uint a_row = flat_tid >> 1;
  const uint a_k4_off = (flat_tid & 1u) << 2;
  const uint a_gm = m_base + a_row;

  const uint b_kk = flat_tid >> 4;
  const uint b_ng = flat_tid & 15u;
  const uint b_gn = n_base + (b_ng << 2);

  const uint r0 = ty << 3;

  int z = 0;
  int4 acc0 = int4(z, z, z, z);
  int4 acc1 = int4(z, z, z, z);
  int4 acc2 = int4(z, z, z, z);
  int4 acc3 = int4(z, z, z, z);
  int4 acc4 = int4(z, z, z, z);
  int4 acc5 = int4(z, z, z, z);
  int4 acc6 = int4(z, z, z, z);
  int4 acc7 = int4(z, z, z, z);

  uint w0 = 0u;
  for (uint k4_base = 0u; k4_base < k4n; k4_base += 8u) {
    uint4 a4 = uint4(w0, w0, w0, w0);
    if (a_gm < rows) {
      a4 = wg_vq.Load4(((p * rows + a_gm) * k4n + k4_base + a_k4_off) << 2);
    }
    wino_as[a_k4_off + 0u][a_row] = a4.x;
    wino_as[a_k4_off + 1u][a_row] = a4.y;
    wino_as[a_k4_off + 2u][a_row] = a4.z;
    wino_as[a_k4_off + 3u][a_row] = a4.w;

    uint4 b4 = uint4(w0, w0, w0, w0);
    if (b_gn < wg_cout) {
      b4 = wg_uq.Load4(((p * k4n + k4_base + b_kk) * wg_cout + b_gn) << 2);
    }
    wino_bs0[b_kk][b_ng] = b4.x;
    wino_bs1[b_kk][b_ng] = b4.y;
    wino_bs2[b_kk][b_ng] = b4.z;
    wino_bs3[b_kk][b_ng] = b4.w;

    GroupMemoryBarrierWithGroupSync();

    for (uint kk = 0u; kk < 8u; ++kk) {
      const uint b0 = wino_bs0[kk][tx];
      const uint b1 = wino_bs1[kk][tx];
      const uint b2 = wino_bs2[kk][tx];
      const uint b3 = wino_bs3[kk][tx];

      const uint av0 = wino_as[kk][r0 + 0u];
      acc0.x = dot4add_i8packed(av0, b0, acc0.x);
      acc0.y = dot4add_i8packed(av0, b1, acc0.y);
      acc0.z = dot4add_i8packed(av0, b2, acc0.z);
      acc0.w = dot4add_i8packed(av0, b3, acc0.w);

      const uint av1 = wino_as[kk][r0 + 1u];
      acc1.x = dot4add_i8packed(av1, b0, acc1.x);
      acc1.y = dot4add_i8packed(av1, b1, acc1.y);
      acc1.z = dot4add_i8packed(av1, b2, acc1.z);
      acc1.w = dot4add_i8packed(av1, b3, acc1.w);

      const uint av2 = wino_as[kk][r0 + 2u];
      acc2.x = dot4add_i8packed(av2, b0, acc2.x);
      acc2.y = dot4add_i8packed(av2, b1, acc2.y);
      acc2.z = dot4add_i8packed(av2, b2, acc2.z);
      acc2.w = dot4add_i8packed(av2, b3, acc2.w);

      const uint av3 = wino_as[kk][r0 + 3u];
      acc3.x = dot4add_i8packed(av3, b0, acc3.x);
      acc3.y = dot4add_i8packed(av3, b1, acc3.y);
      acc3.z = dot4add_i8packed(av3, b2, acc3.z);
      acc3.w = dot4add_i8packed(av3, b3, acc3.w);

      const uint av4 = wino_as[kk][r0 + 4u];
      acc4.x = dot4add_i8packed(av4, b0, acc4.x);
      acc4.y = dot4add_i8packed(av4, b1, acc4.y);
      acc4.z = dot4add_i8packed(av4, b2, acc4.z);
      acc4.w = dot4add_i8packed(av4, b3, acc4.w);

      const uint av5 = wino_as[kk][r0 + 5u];
      acc5.x = dot4add_i8packed(av5, b0, acc5.x);
      acc5.y = dot4add_i8packed(av5, b1, acc5.y);
      acc5.z = dot4add_i8packed(av5, b2, acc5.z);
      acc5.w = dot4add_i8packed(av5, b3, acc5.w);

      const uint av6 = wino_as[kk][r0 + 6u];
      acc6.x = dot4add_i8packed(av6, b0, acc6.x);
      acc6.y = dot4add_i8packed(av6, b1, acc6.y);
      acc6.z = dot4add_i8packed(av6, b2, acc6.z);
      acc6.w = dot4add_i8packed(av6, b3, acc6.w);

      const uint av7 = wino_as[kk][r0 + 7u];
      acc7.x = dot4add_i8packed(av7, b0, acc7.x);
      acc7.y = dot4add_i8packed(av7, b1, acc7.y);
      acc7.z = dot4add_i8packed(av7, b2, acc7.z);
      acc7.w = dot4add_i8packed(av7, b3, acc7.w);
    }

    GroupMemoryBarrierWithGroupSync();
  }

  const uint col = n_base + (tx << 2);
  if (col >= wg_cout) return;

  const uint gm0 = m_base + r0;
  if (gm0 + 0u < rows)
    wg_m.Store4(((p * rows + gm0 + 0u) * wg_cout + col) << 2, asuint(acc0));
  if (gm0 + 1u < rows)
    wg_m.Store4(((p * rows + gm0 + 1u) * wg_cout + col) << 2, asuint(acc1));
  if (gm0 + 2u < rows)
    wg_m.Store4(((p * rows + gm0 + 2u) * wg_cout + col) << 2, asuint(acc2));
  if (gm0 + 3u < rows)
    wg_m.Store4(((p * rows + gm0 + 3u) * wg_cout + col) << 2, asuint(acc3));
  if (gm0 + 4u < rows)
    wg_m.Store4(((p * rows + gm0 + 4u) * wg_cout + col) << 2, asuint(acc4));
  if (gm0 + 5u < rows)
    wg_m.Store4(((p * rows + gm0 + 5u) * wg_cout + col) << 2, asuint(acc5));
  if (gm0 + 6u < rows)
    wg_m.Store4(((p * rows + gm0 + 6u) * wg_cout + col) << 2, asuint(acc6));
  if (gm0 + 7u < rows)
    wg_m.Store4(((p * rows + gm0 + 7u) * wg_cout + col) << 2, asuint(acc7));
}

// ===========================================================================
// Pass 3a/3b: Fused dequant + inverse Y = A^T M A + bias[co] (+ act) ->
// FP32 NCHW [N, COUT, 8, 8]. One thread per (n, tile, co); the 2x2 tile
// outputs land at (2*ti .. 2*ti+1, 2*tj .. 2*tj+1).
// A^T rows: [1,1,1,0] [0,1,-1,-1].
// Pass 3a (conv1) fuses the activation; pass 3b (conv2) writes bias-only h2
// (the existing SeTail handles skip-add + act + SE).
// Dispatch: (ceil(N*16*COUT / 64), 1, 1).
// ===========================================================================
cbuffer WinoInvParams : register(b0) {
  uint wi_batch;
  uint wi_cout;
};

RWByteAddressBuffer wi_m : register(u0);
RWByteAddressBuffer wi_row : register(u1);
RWByteAddressBuffer wi_sb : register(u2);
RWByteAddressBuffer wi_out : register(u3);

void WinoF2InverseCommon(uint n, uint tile, uint co, bool do_act,
                         out float y0, out float y1,
                         out float y2, out float y3) {
  const uint ti = tile / 4u;
  const uint tj = tile % 4u;
  const uint rows = wi_batch * 16u;
  const uint nt = n * 16u + tile;
  // Gather + dequant the 16 points for (nt, co).
  float m00, m01, m02, m03, m10, m11, m12, m13;
  float m20, m21, m22, m23, m30, m31, m32, m33;
  for (uint p = 0u; p < 16u; ++p) {
    const int acc = (int)wi_m.Load(((p * rows + nt) * wi_cout + co) << 2);
    const float rs = asfloat(wi_row.Load(((nt * 16u) + p) << 2));
    const float2 sb = asfloat(wi_sb.Load2((p * wi_cout + co) << 3));
    const float v = (float)acc * rs * sb.x;
    if (p == 0u) m00 = v; else if (p == 1u) m01 = v;
    else if (p == 2u) m02 = v; else if (p == 3u) m03 = v;
    else if (p == 4u) m10 = v; else if (p == 5u) m11 = v;
    else if (p == 6u) m12 = v; else if (p == 7u) m13 = v;
    else if (p == 8u) m20 = v; else if (p == 9u) m21 = v;
    else if (p == 10u) m22 = v; else if (p == 11u) m23 = v;
    else if (p == 12u) m30 = v; else if (p == 13u) m31 = v;
    else if (p == 14u) m32 = v; else m33 = v;
  }
  // Y[x][y] = sum_ab At[x][a] M[a][b] At[y][b], At rows [1,1,1,0]/[0,1,-1,-1].
  const float r0c0 = m00 + m01 + m02;
  const float r0c1 = m10 + m11 + m12;
  const float r0c2 = m20 + m21 + m22;
  const float r0c3 = m30 + m31 + m32;
  const float r1c0 = m01 - m02 - m03;
  const float r1c1 = m11 - m12 - m13;
  const float r1c2 = m21 - m22 - m23;
  const float r1c3 = m31 - m32 - m33;
  float o00 = r0c0 + r0c1 + r0c2;
  float o01 = r1c0 + r1c1 + r1c2;
  float o10 = r0c1 - r0c2 - r0c3;
  float o11 = r1c1 - r1c2 - r1c3;
  const float bias = asfloat(wi_sb.Load2((co) << 3)).y;
  if (do_act) {
    y0 = ActivateW(o00 + bias);
    y1 = ActivateW(o01 + bias);
    y2 = ActivateW(o10 + bias);
    y3 = ActivateW(o11 + bias);
  } else {
    y0 = o00 + bias;
    y1 = o01 + bias;
    y2 = o10 + bias;
    y3 = o11 + bias;
  }
}

[numthreads(64, 1, 1)]
void WinoF2InverseActNchw(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID) {
  const uint flat = gid.x * 64u + tid.x;
  const uint nt = flat / wi_cout;
  const uint co = flat % wi_cout;
  if (nt >= wi_batch * 16u || co >= wi_cout) return;
  const uint n = nt / 16u;
  const uint tile = nt % 16u;
  float y0, y1, y2, y3;
  WinoF2InverseCommon(n, tile, co, true, y0, y1, y2, y3);
  const uint ti = tile / 4u;
  const uint tj = tile % 4u;
  const uint base = ((n * wi_cout + co) * 8u + (2u * ti)) * 8u + (2u * tj);
  wi_out.Store((base + 0u) << 2, asuint(y0));
  wi_out.Store((base + 1u) << 2, asuint(y1));
  wi_out.Store((base + 8u) << 2, asuint(y2));
  wi_out.Store((base + 9u) << 2, asuint(y3));
  // UAV barrier handled by the caller Record (one per pass).
}

[numthreads(64, 1, 1)]
void WinoF2InverseBiasNchw(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID) {
  const uint flat = gid.x * 64u + tid.x;
  const uint nt = flat / wi_cout;
  const uint co = flat % wi_cout;
  if (nt >= wi_batch * 16u || co >= wi_cout) return;
  const uint n = nt / 16u;
  const uint tile = nt % 16u;
  float y0, y1, y2, y3;
  WinoF2InverseCommon(n, tile, co, false, y0, y1, y2, y3);
  const uint ti = tile / 4u;
  const uint tj = tile % 4u;
  const uint base = ((n * wi_cout + co) * 8u + (2u * ti)) * 8u + (2u * tj);
  wi_out.Store((base + 0u) << 2, asuint(y0));
  wi_out.Store((base + 1u) << 2, asuint(y1));
  wi_out.Store((base + 8u) << 2, asuint(y2));
  wi_out.Store((base + 9u) << 2, asuint(y3));
})HLSL";

}  // namespace directml_backend
}  // namespace lczero
