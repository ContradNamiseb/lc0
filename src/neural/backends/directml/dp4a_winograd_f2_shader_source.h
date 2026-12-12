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
// (qcal sidecar TAG_W_SCALES) and stored row-major [16, C_out, C_in].
//
// Pass 1 (fused input transform + dynamic quantize, ONE dispatch):
//   FP32 NCHW [N, C, 8, 8] -> V_q int8 [N, 16, 16, C] + row_scales [N,16,16].
//   16 tiles per board (4x4 tiles at stride 2 over pad-1 input); the tile
//   loads follow E2-nest order (inner 3-tap row first) for locality.
// Pass 2 (batched 16-point INT8 GEMM, ONE dispatch, z = point):
//   M[p, row, co] (int32) = sum_i V_q * U_q, rows = 16*N, no dequant yet.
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
// for packed stores). Requires CIN % 64 == 0.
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
  float mx = 0.0f;
  for (uint ci = 0u; ci < ch_per; ++ci) {
    const uint c = c0 + ci;
    const uint crow = nchw_board + c * 64u;
    float dd[4][4];
    for (uint y = 0u; y < 4u; ++y) {
      const int pyy = (int)(2u * ti + y) - 1;
      for (uint x = 0u; x < 4u; ++x) {
        const int pxx = (int)(2u * tj + x) - 1;
        float v = 0.0f;
        if (pyy >= 0 && pyy < 8 && pxx >= 0 && pxx < 8)
          v = asfloat(wq_src_nchw.Load((crow + (uint)pyy * 8u + (uint)pxx) << 2));
        dd[y][x] = v;
      }
    }
    float e0, e1, e2, e3, f0, f1, f2, f3, g0, g1, g2, g3, h0, h1, h2, h3;
    ERow(dd[0][0], dd[0][1], dd[0][2], dd[0][3], e0, e1, e2, e3);
    ERow(dd[1][0], dd[1][1], dd[1][2], dd[1][3], f0, f1, f2, f3);
    ERow(dd[2][0], dd[2][1], dd[2][2], dd[2][3], g0, g1, g2, g3);
    ERow(dd[3][0], dd[3][1], dd[3][2], dd[3][3], h0, h1, h2, h3);
    float eb0 = (b == 0u) ? e0 : ((b == 1u) ? e1 : ((b == 2u) ? e2 : e3));
    float eb1 = (b == 0u) ? f0 : ((b == 1u) ? f1 : ((b == 2u) ? f2 : f3));
    float eb2 = (b == 0u) ? g0 : ((b == 1u) ? g1 : ((b == 2u) ? g2 : g3));
    float eb3 = (b == 0u) ? h0 : ((b == 1u) ? h1 : ((b == 2u) ? h2 : h3));
    float v = (a == 0u) ? (eb0 - eb2)
              : ((a == 1u) ? (eb1 + eb2)
                 : ((a == 2u) ? (eb2 - eb1) : (eb1 - eb3)));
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
    const uint crow = nchw_board + c * 64u;
    uint packed = 0u;
    for (uint k = 0u; k < 4u; ++k) {
      const uint rr = crow + k * 64u;
      float dd[4][4];
      for (uint y = 0u; y < 4u; ++y) {
        const int pyy = (int)(2u * ti + y) - 1;
        for (uint x = 0u; x < 4u; ++x) {
          const int pxx = (int)(2u * tj + x) - 1;
          float v = 0.0f;
          if (pyy >= 0 && pyy < 8 && pxx >= 0 && pxx < 8)
            v = asfloat(wq_src_nchw.Load((rr + (uint)pyy * 8u + (uint)pxx) << 2));
          dd[y][x] = v;
        }
      }
      float e0, e1, e2, e3, f0, f1, f2, f3, g0, g1, g2, g3, h0, h1, h2, h3;
      ERow(dd[0][0], dd[0][1], dd[0][2], dd[0][3], e0, e1, e2, e3);
      ERow(dd[1][0], dd[1][1], dd[1][2], dd[1][3], f0, f1, f2, f3);
      ERow(dd[2][0], dd[2][1], dd[2][2], dd[2][3], g0, g1, g2, g3);
      ERow(dd[3][0], dd[3][1], dd[3][2], dd[3][3], h0, h1, h2, h3);
      float eb0 = (b == 0u) ? e0 : ((b == 1u) ? e1 : ((b == 2u) ? e2 : e3));
      float eb1 = (b == 0u) ? f0 : ((b == 1u) ? f1 : ((b == 2u) ? f2 : f3));
      float eb2 = (b == 0u) ? g0 : ((b == 1u) ? g1 : ((b == 2u) ? g2 : g3));
      float eb3 = (b == 0u) ? h0 : ((b == 1u) ? h1 : ((b == 2u) ? h2 : h3));
      float v = (a == 0u) ? (eb0 - eb2)
                : ((a == 1u) ? (eb1 + eb2)
                   : ((a == 2u) ? (eb2 - eb1) : (eb1 - eb3)));
      int q = (int)round(v * inv);
      q = clamp(q, -127, 127);
      packed |= ((uint)(q & 255) << (k * 8u));
    }
    wq_vq.Store((vq_row + (c / 4u)) << 2, packed);
  }
}




// ===========================================================================
// Pass 2: Batched 16-point INT8 GEMM -> int32 M [16, 16*N, COUT_].
// M[p, row, co] = sum_i V_q[p, row, i] * U_q[p, co, i].
// Dispatch: (ceil(16*N*COUT / 64), 1, 16); SV_GroupID.z = point p.
// Each thread owns one (row, co) output for its point; DP4A loop over Cin.
// Requires CIN % 4 == 0.
// ===========================================================================
cbuffer WinoGemmParams : register(b0) {
  uint wg_batch;
  uint wg_cout;
};

RWByteAddressBuffer wg_vq : register(u0);
RWByteAddressBuffer wg_uq : register(u1);
RWByteAddressBuffer wg_m : register(u2);

[numthreads(64, 1, 1)]
void WinoF2GemmInt32(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID) {
  const uint p = gid.z;
  if (p >= 16u) return;
  const uint rows = wg_batch * 16u;
  const uint flat = gid.x * 64u + tid.x;
  const uint row = flat / wg_cout;
  const uint co = flat % wg_cout;
  if (row >= rows || co >= wg_cout) return;
  // V_q byte address: ((p * rows) + row) * CIN + i.
  const uint vq_base = (p * rows + row) * CIN_;
  // U_q byte address: ((p * COUT_) + co) * CIN + i.
  const uint uq_base = (p * COUT_ + co) * CIN_;
  const uint k4n = CIN_ / 4u;
  int z = 0;
  int4 acc = int4(z, z, z, z);
  // Single scalar accumulator is enough (one output per thread).
  int s = z;
  for (uint k4 = 0u; k4 < k4n; ++k4) {
    const uint av = wg_vq.Load(vq_base + (k4 << 2));
    const uint bv = wg_uq.Load(uq_base + (k4 << 2));
    s = dot4add_i8packed(av, bv, s);
  }
  acc.x = s;
  wg_m.Store(((p * rows + row) * wg_cout + co) << 2, (uint)s);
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
