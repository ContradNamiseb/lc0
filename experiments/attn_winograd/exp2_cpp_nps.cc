// Experiment 2 — Native C++20 Eigen 3.4.0 AVX2 End-to-End NPS Benchmark
// Measures EXACT end-to-end inference throughput (NPS & ms/batch) for the
// Experiment 2 Tiny Chess Transformer (4 blocks, D=128, H=4, d=32, DFF=256,
// attention policy head 64x64 + WDL head) across:
//   - Arm A     : 4x MHA + 4x FFN (standard Eigen SGEMM)
//   - Arm B     : 4x MHA + 4x FFN (strip-mined prepacked Winograd-Strassen d=1)
//   - Arm C-F2  : Hybrid (2x Winograd F(2x2,3x3) + 2x MHA + 4x FFN)
//   - Arm C-F4  : Hybrid (2x Winograd F(4x4,3x3) + 2x MHA + 4x FFN)
//   - Arm C-3F4 : Hybrid (3x Winograd F(4x4,3x3) + 1x MHA + 4x FFN)
//
// Also measures T1-scale (10 blocks, D=256, H=8, d=32, DFF=1024) for Exp 3!

#include <Eigen/Core>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using RowMat =
    Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

static double NowMs() {
  using clk = std::chrono::steady_clock;
  return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch())
      .count();
}

static double Median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  size_t n = v.size();
  return (n & 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static RowMat RandMat(int r, int c, std::mt19937& rng) {
  std::normal_distribution<float> dist(0.0f, 1.0f / std::sqrt(float(c)));
  RowMat m(r, c);
  for (int i = 0; i < r * c; ++i) m.data()[i] = dist(rng);
  return m;
}

static void LayerNormInPlace(RowMat& x, int M) {
  const int D = (int)x.cols();
  for (int i = 0; i < M; ++i) {
    auto row = x.row(i);
    float mu = row.mean();
    float var = (row.array() - mu).square().mean();
    float rstd = 1.0f / std::sqrt(var + 1e-5f);
    row = (row.array() - mu) * rstd;
  }
}

struct PrepackedWS1 {
  int k2, n2;
  RowMat B11, B12, B21, B22, T1, T2, T3, T4;
  explicit PrepackedWS1(const RowMat& w)
      : k2((int)w.rows() / 2), n2((int)w.cols() / 2) {
    B11 = w.topLeftCorner(k2, n2);
    B12 = w.topRightCorner(k2, n2);
    B21 = w.bottomLeftCorner(k2, n2);
    B22 = w.bottomRightCorner(k2, n2);
    T1 = B12 - B11;
    T2 = B22 - T1;
    T3 = B22 - B12;
    T4 = T2 - B21;
  }
};

struct TightWS1 {
  int strip = 256;
  RowMat S1, S2, P;
  void Ensure(int strip_rows, int k2, int n2) {
    strip = strip_rows;
    if (S1.rows() < strip / 2 || S1.cols() < k2) S1.resize(strip / 2, k2);
    if (S2.rows() < strip / 2 || S2.cols() < k2) S2.resize(strip / 2, k2);
    if (P.rows() < strip / 2 || P.cols() < n2) P.resize(strip / 2, n2);
  }
};

static void MatMulWS1(const RowMat& A, int M, const PrepackedWS1& PW,
                      TightWS1& ws, RowMat& C) {
  const int k2 = PW.k2, n2 = PW.n2;
  ws.Ensure(256, k2, n2);
  for (int r = 0; r < M; r += ws.strip) {
    const int s = std::min(ws.strip, M - r);
    const int s2 = s / 2;
    const auto A11 = A.block(r, 0, s2, k2);
    const auto A12 = A.block(r, k2, s2, k2);
    const auto A21 = A.block(r + s2, 0, s2, k2);
    const auto A22 = A.block(r + s2, k2, s2, k2);

    auto C11 = C.block(r, 0, s2, n2);
    auto C12 = C.block(r, n2, s2, n2);
    auto C21 = C.block(r + s2, 0, s2, n2);
    auto C22 = C.block(r + s2, n2, s2, n2);

    auto S1 = ws.S1.topLeftCorner(s2, k2);
    auto S2 = ws.S2.topLeftCorner(s2, k2);
    auto P = ws.P.topLeftCorner(s2, n2);

    S1.noalias() = A21 + A22;
    C22.noalias() = S1 * PW.T1;
    S2.noalias() = S1 - A11;
    C12.noalias() = S2 * PW.T2;
    S1.noalias() = A12 - S2;
    P.noalias() = S1 * PW.B22;
    C11.noalias() = A11 * PW.B11;
    C12.noalias() += C11;
    S1.noalias() = A11 - A21;
    C21.noalias() = S1 * PW.T3;
    C21.noalias() += C12;
    C12.noalias() += C22;
    C12.noalias() += P;
    C22.noalias() += C21;
    P.noalias() = A22 * PW.T4;
    C21.noalias() -= P;
    P.noalias() = A12 * PW.B21;
    C11.noalias() += P;
  }
}

enum class MixKind { kMha, kWinoF2, kWinoF4, kBottleF4 };

struct Block {
  MixKind kind;
  int D, H, d, DFF, bc;
  RowMat W_qkv, W_out, W_ffn1, W_ffn2;
  RowMat W_down, W_up;
  std::unique_ptr<PrepackedWS1> PW_qkv, PW_out, PW_ffn1, PW_ffn2;
  std::vector<RowMat> U;  // 16 for F2, 36 for F4 / BottleF4

  Block(MixKind k, int D_, int H_, int DFF_, std::mt19937& rng)
      : kind(k), D(D_), H(H_), d(D_ / H_), DFF(DFF_), bc(D_ / 2) {
    if (kind == MixKind::kMha) {
      W_qkv = RandMat(D, 3 * D, rng);
      W_out = RandMat(D, D, rng);
      PW_qkv = std::make_unique<PrepackedWS1>(W_qkv);
      PW_out = std::make_unique<PrepackedWS1>(W_out);
    } else if (kind == MixKind::kBottleF4) {
      W_down = RandMat(D, bc, rng);
      W_up = RandMat(bc, D, rng);
      U.resize(36);
      for (int p = 0; p < 36; ++p) U[p] = RandMat(bc, bc, rng);
    } else {
      int P = (kind == MixKind::kWinoF2) ? 16 : 36;
      U.resize(P);
      for (int p = 0; p < P; ++p) U[p] = RandMat(D, D, rng);
    }
    W_ffn1 = RandMat(D, DFF, rng);
    W_ffn2 = RandMat(DFF, D, rng);
    PW_ffn1 = std::make_unique<PrepackedWS1>(W_ffn1);
    PW_ffn2 = std::make_unique<PrepackedWS1>(W_ffn2);
  }
};

struct NetRunner {
  int D, H, d, DFF, max_b;
  bool use_ws1;
  std::vector<Block> blocks;
  RowMat W_emb, W_pol_q, W_pol_k, W_val1, W_val2;
  // Shared workspaces
  RowMat h, hn, qkv, qh, kh, vh, sc, ch, ctx, tmp, f1, bz, by;
  std::vector<RowMat> V36, M36, V36b, M36b;
  TightWS1 ws;

  NetRunner(const std::vector<MixKind>& spec, int D_, int H_, int DFF_,
            int max_b_, bool use_ws1_, std::mt19937& rng)
      : D(D_), H(H_), d(D_ / H_), DFF(DFF_), max_b(max_b_), use_ws1(use_ws1_),
        V36(36), M36(36), V36b(36), M36b(36) {
    for (auto k : spec) blocks.emplace_back(k, D, H, DFF, rng);
    W_emb = RandMat(19, D, rng);
    W_pol_q = RandMat(D, 64, rng);
    W_pol_k = RandMat(D, 64, rng);
    W_val1 = RandMat(D, 64, rng);
    W_val2 = RandMat(64, 3, rng);

    const int M = max_b * 64;
    h.resize(M, D);
    hn.resize(M, D);
    qkv.resize(M, 3 * D);
    qh.resize(64, d); kh.resize(64, d); vh.resize(64, d);
    sc.resize(64, 64); ch.resize(64, d);
    ctx.resize(M, D);
    tmp.resize(M, D);
    f1.resize(M, DFF);
    bz.resize(M, D / 2);
    by.resize(M, D / 2);
    for (int p = 0; p < 36; ++p) {
      V36[p].resize(max_b * 16, D);
      M36[p].resize(max_b * 16, D);
      V36b[p].resize(max_b * 4, D / 2);
      M36b[p].resize(max_b * 4, D / 2);
    }
  }

  void RunWinoF2(const Block& blk, int B) {
    const int rows = B * 16;
    const float* x = hn.data();
    for (int b = 0; b < B; ++b) {
      const float* xb = x + b * 64 * D;
      for (int ti = 0; ti < 4; ++ti)
        for (int tj = 0; tj < 4; ++tj) {
          int r = b * 16 + ti * 4 + tj;
          for (int c = 0; c < D; ++c) {
            float dm[4][4], e[4][4];
            for (int u = 0; u < 4; ++u) {
              int rr = ti * 2 + u - 1;
              for (int v = 0; v < 4; ++v) {
                int cc = tj * 2 + v - 1;
                dm[u][v] = (rr >= 0 && rr < 8 && cc >= 0 && cc < 8)
                               ? xb[(rr * 8 + cc) * D + c] : 0.0f;
              }
              e[u][0] = dm[u][0] - dm[u][2];
              e[u][1] = dm[u][1] + dm[u][2];
              e[u][2] = dm[u][2] - dm[u][1];
              e[u][3] = dm[u][1] - dm[u][3];
            }
            for (int v = 0; v < 4; ++v) {
              V36[0 * 4 + v](r, c) = e[0][v] - e[2][v];
              V36[1 * 4 + v](r, c) = e[1][v] + e[2][v];
              V36[2 * 4 + v](r, c) = e[2][v] - e[1][v];
              V36[3 * 4 + v](r, c) = e[1][v] - e[3][v];
            }
          }
        }
    }
    for (int p = 0; p < 16; ++p)
      M36[p].topRows(rows).noalias() = V36[p].topRows(rows) * blk.U[p];
    float* y = tmp.data();
    for (int b = 0; b < B; ++b) {
      float* yb = y + b * 64 * D;
      for (int ti = 0; ti < 4; ++ti)
        for (int tj = 0; tj < 4; ++tj) {
          int r = b * 16 + ti * 4 + tj;
          for (int c = 0; c < D; ++c) {
            float m[16];
            for (int p = 0; p < 16; ++p) m[p] = M36[p](r, c);
            float r0c0 = m[0] + m[1] + m[2], r0c1 = m[4] + m[5] + m[6];
            float r0c2 = m[8] + m[9] + m[10], r0c3 = m[12] + m[13] + m[14];
            float r1c0 = m[1] - m[2] - m[3], r1c1 = m[5] - m[6] - m[7];
            float r1c2 = m[9] - m[10] - m[11], r1c3 = m[13] - m[14] - m[15];
            int y0 = 2 * ti, x0 = 2 * tj;
            yb[(y0 * 8 + x0) * D + c] = r0c0 + r0c1 + r0c2;
            yb[(y0 * 8 + x0 + 1) * D + c] = r1c0 + r1c1 + r1c2;
            yb[((y0 + 1) * 8 + x0) * D + c] = r0c1 - r0c2 - r0c3;
            yb[((y0 + 1) * 8 + x0 + 1) * D + c] = r1c1 - r1c2 - r1c3;
          }
        }
    }
  }

  void RunWinoF4(const Block& blk, int B) {
    const int rows = B * 4;
    const float* x = hn.data();
    for (int b = 0; b < B; ++b) {
      const float* xb = x + b * 64 * D;
      for (int ti = 0; ti < 2; ++ti)
        for (int tj = 0; tj < 2; ++tj) {
          int r = b * 4 + ti * 2 + tj;
          for (int c = 0; c < D; ++c) {
            float dm[6][6], e[6][6];
            for (int u = 0; u < 6; ++u) {
              int rr = ti * 4 + u - 1;
              for (int v = 0; v < 6; ++v) {
                int cc = tj * 4 + v - 1;
                dm[u][v] = (rr >= 0 && rr < 8 && cc >= 0 && cc < 8)
                               ? xb[(rr * 8 + cc) * D + c] : 0.0f;
              }
              e[u][0] = 4 * dm[u][0] - 5 * dm[u][2] + dm[u][4];
              e[u][1] = -4 * dm[u][1] - 4 * dm[u][2] + dm[u][3] + dm[u][4];
              e[u][2] = 4 * dm[u][1] - 4 * dm[u][2] - dm[u][3] + dm[u][4];
              e[u][3] = -2 * dm[u][1] - dm[u][2] + 2 * dm[u][3] + dm[u][4];
              e[u][4] = 2 * dm[u][1] - dm[u][2] - 2 * dm[u][3] + dm[u][4];
              e[u][5] = 4 * dm[u][1] - 5 * dm[u][3] + dm[u][5];
            }
            for (int v = 0; v < 6; ++v) {
              V36[0 * 6 + v](r, c) = 4 * e[0][v] - 5 * e[2][v] + e[4][v];
              V36[1 * 6 + v](r, c) = -4 * e[1][v] - 4 * e[2][v] + e[3][v] + e[4][v];
              V36[2 * 6 + v](r, c) = 4 * e[1][v] - 4 * e[2][v] - e[3][v] + e[4][v];
              V36[3 * 6 + v](r, c) = -2 * e[1][v] - e[2][v] + 2 * e[3][v] + e[4][v];
              V36[4 * 6 + v](r, c) = 2 * e[1][v] - e[2][v] - 2 * e[3][v] + e[4][v];
              V36[5 * 6 + v](r, c) = 4 * e[1][v] - 5 * e[3][v] + e[5][v];
            }
          }
        }
    }
    for (int p = 0; p < 36; ++p)
      M36[p].topRows(rows).noalias() = V36[p].topRows(rows) * blk.U[p];
    float* y = tmp.data();
    for (int b = 0; b < B; ++b) {
      float* yb = y + b * 64 * D;
      for (int ti = 0; ti < 2; ++ti)
        for (int tj = 0; tj < 2; ++tj) {
          int r = b * 4 + ti * 2 + tj;
          for (int c = 0; c < D; ++c) {
            float t[4][6];
            for (int v = 0; v < 6; ++v) {
              float m0 = M36[0 * 6 + v](r, c), m1 = M36[1 * 6 + v](r, c);
              float m2 = M36[2 * 6 + v](r, c), m3 = M36[3 * 6 + v](r, c);
              float m4 = M36[4 * 6 + v](r, c), m5 = M36[5 * 6 + v](r, c);
              float s12 = m1 + m2, d12 = m1 - m2;
              float s34 = m3 + m4, d34 = m3 - m4;
              t[0][v] = m0 + s12 + s34;
              t[1][v] = d12 + 2.0f * d34;
              t[2][v] = s12 + 4.0f * s34;
              t[3][v] = d12 + 8.0f * d34 + m5;
            }
            for (int u = 0; u < 4; ++u) {
              float s12 = t[u][1] + t[u][2], d12 = t[u][1] - t[u][2];
              float s34 = t[u][3] + t[u][4], d34 = t[u][3] - t[u][4];
              int rr = ti * 4 + u, cc0 = tj * 4;
              yb[(rr * 8 + cc0 + 0) * D + c] = t[u][0] + s12 + s34;
              yb[(rr * 8 + cc0 + 1) * D + c] = d12 + 2.0f * d34;
              yb[(rr * 8 + cc0 + 2) * D + c] = s12 + 4.0f * s34;
              yb[(rr * 8 + cc0 + 3) * D + c] = d12 + 8.0f * d34 + t[u][5];
            }
          }
        }
    }
  }

  void RunBottleF4(const Block& blk, int B) {
    const int M = B * 64;
    const int C = blk.bc;
    const int rows = B * 4;
    bz.topRows(M).noalias() = hn.topRows(M) * blk.W_down;
    const float* x = bz.data();
    for (int b = 0; b < B; ++b) {
      const float* xb = x + b * 64 * C;
      for (int ti = 0; ti < 2; ++ti)
        for (int tj = 0; tj < 2; ++tj) {
          int r = b * 4 + ti * 2 + tj;
          for (int c = 0; c < C; ++c) {
            float dm[6][6], e[6][6];
            for (int u = 0; u < 6; ++u) {
              int rr = ti * 4 + u - 1;
              for (int v = 0; v < 6; ++v) {
                int cc = tj * 4 + v - 1;
                dm[u][v] = (rr >= 0 && rr < 8 && cc >= 0 && cc < 8)
                               ? xb[(rr * 8 + cc) * C + c] : 0.0f;
              }
              e[u][0] = 4 * dm[u][0] - 5 * dm[u][2] + dm[u][4];
              e[u][1] = -4 * dm[u][1] - 4 * dm[u][2] + dm[u][3] + dm[u][4];
              e[u][2] = 4 * dm[u][1] - 4 * dm[u][2] - dm[u][3] + dm[u][4];
              e[u][3] = -2 * dm[u][1] - dm[u][2] + 2 * dm[u][3] + dm[u][4];
              e[u][4] = 2 * dm[u][1] - dm[u][2] - 2 * dm[u][3] + dm[u][4];
              e[u][5] = 4 * dm[u][1] - 5 * dm[u][3] + dm[u][5];
            }
            for (int v = 0; v < 6; ++v) {
              V36b[0 * 6 + v](r, c) = 4 * e[0][v] - 5 * e[2][v] + e[4][v];
              V36b[1 * 6 + v](r, c) = -4 * e[1][v] - 4 * e[2][v] + e[3][v] + e[4][v];
              V36b[2 * 6 + v](r, c) = 4 * e[1][v] - 4 * e[2][v] - e[3][v] + e[4][v];
              V36b[3 * 6 + v](r, c) = -2 * e[1][v] - e[2][v] + 2 * e[3][v] + e[4][v];
              V36b[4 * 6 + v](r, c) = 2 * e[1][v] - e[2][v] - 2 * e[3][v] + e[4][v];
              V36b[5 * 6 + v](r, c) = 4 * e[1][v] - 5 * e[3][v] + e[5][v];
            }
          }
        }
    }
    for (int p = 0; p < 36; ++p)
      M36b[p].topRows(rows).noalias() = V36b[p].topRows(rows) * blk.U[p];
    float* y = by.data();
    for (int b = 0; b < B; ++b) {
      float* yb = y + b * 64 * C;
      for (int ti = 0; ti < 2; ++ti)
        for (int tj = 0; tj < 2; ++tj) {
          int r = b * 4 + ti * 2 + tj;
          for (int c = 0; c < C; ++c) {
            float t[4][6];
            for (int v = 0; v < 6; ++v) {
              float m0 = M36b[0 * 6 + v](r, c), m1 = M36b[1 * 6 + v](r, c);
              float m2 = M36b[2 * 6 + v](r, c), m3 = M36b[3 * 6 + v](r, c);
              float m4 = M36b[4 * 6 + v](r, c), m5 = M36b[5 * 6 + v](r, c);
              float s12 = m1 + m2, d12 = m1 - m2;
              float s34 = m3 + m4, d34 = m3 - m4;
              t[0][v] = m0 + s12 + s34;
              t[1][v] = d12 + 2.0f * d34;
              t[2][v] = s12 + 4.0f * s34;
              t[3][v] = d12 + 8.0f * d34 + m5;
            }
            for (int u = 0; u < 4; ++u) {
              float s12 = t[u][1] + t[u][2], d12 = t[u][1] - t[u][2];
              float s34 = t[u][3] + t[u][4], d34 = t[u][3] - t[u][4];
              int rr = ti * 4 + u, cc0 = tj * 4;
              yb[(rr * 8 + cc0 + 0) * C + c] = t[u][0] + s12 + s34;
              yb[(rr * 8 + cc0 + 1) * C + c] = d12 + 2.0f * d34;
              yb[(rr * 8 + cc0 + 2) * C + c] = s12 + 4.0f * s34;
              yb[(rr * 8 + cc0 + 3) * C + c] = d12 + 8.0f * d34 + t[u][5];
            }
          }
        }
    }
    by.topRows(M) = by.topRows(M).cwiseMax(0.0f).array().square();
    tmp.topRows(M).noalias() = by.topRows(M) * blk.W_up;
  }

  float Forward(const RowMat& X_in, int B) {
    const int M = B * 64;
    h.topRows(M).noalias() = X_in.topRows(M) * W_emb;
    LayerNormInPlace(h, M);
    const float scale = 1.0f / std::sqrt(float(d));
    for (const auto& blk : blocks) {
      hn.topRows(M) = h.topRows(M);
      LayerNormInPlace(hn, M);
      if (blk.kind == MixKind::kMha) {
        if (use_ws1 && M >= 256)
          MatMulWS1(hn, M, *blk.PW_qkv, ws, qkv);
        else
          qkv.topRows(M).noalias() = hn.topRows(M) * blk.W_qkv;
        for (int b = 0; b < B; ++b) {
          int r0 = b * 64;
          for (int hi = 0; hi < H; ++hi) {
            qh.noalias() = qkv.block(r0, hi * d, 64, d);
            kh.noalias() = qkv.block(r0, D + hi * d, 64, d);
            vh.noalias() = qkv.block(r0, 2 * D + hi * d, 64, d);
            sc.noalias() = (qh * kh.transpose()) * scale;
            for (int i = 0; i < 64; ++i) {
              float mx = sc.row(i).maxCoeff();
              sc.row(i) = (sc.row(i).array() - mx).exp();
              sc.row(i) /= sc.row(i).sum();
            }
            ch.noalias() = sc * vh;
            ctx.block(r0, hi * d, 64, d).noalias() = ch;
          }
        }
        if (use_ws1 && M >= 256)
          MatMulWS1(ctx, M, *blk.PW_out, ws, tmp);
        else
          tmp.topRows(M).noalias() = ctx.topRows(M) * blk.W_out;
      } else if (blk.kind == MixKind::kWinoF2) {
        RunWinoF2(blk, B);
      } else if (blk.kind == MixKind::kBottleF4) {
        RunBottleF4(blk, B);
      } else {
        RunWinoF4(blk, B);
      }
      h.topRows(M).noalias() += tmp.topRows(M);

      // FFN (ReLU^2)
      hn.topRows(M) = h.topRows(M);
      LayerNormInPlace(hn, M);
      if (use_ws1 && M >= 256)
        MatMulWS1(hn, M, *blk.PW_ffn1, ws, f1);
      else
        f1.topRows(M).noalias() = hn.topRows(M) * blk.W_ffn1;
      f1.topRows(M) = f1.topRows(M).cwiseMax(0.0f).array().square();
      if (use_ws1 && M >= 256)
        MatMulWS1(f1, M, *blk.PW_ffn2, ws, tmp);
      else
        tmp.topRows(M).noalias() = f1.topRows(M) * blk.W_ffn2;
      h.topRows(M).noalias() += tmp.topRows(M);
    }
    // Policy + WDL head (same across all arms)
    RowMat Qp = h.topRows(M) * W_pol_q;
    RowMat Kp = h.topRows(M) * W_pol_k;
    return Qp(0, 0) + Kp(0, 0);
  }
};

static void BenchSuite(const char* title, int D, int H, int DFF, int n_blocks,
                       std::vector<int> batches) {
  std::mt19937 rng(20261225);
  const int max_b = batches.back();
  RowMat X = RandMat(max_b * 64, 19, rng);

  std::vector<MixKind> sp_mha(n_blocks, MixKind::kMha);
  std::vector<MixKind> sp_iso(n_blocks, MixKind::kMha);
  std::vector<MixKind> sp_3iso(n_blocks, MixKind::kBottleF4);
  for (int i = 0; i < n_blocks; i += 2) sp_iso[i] = MixKind::kBottleF4;
  sp_3iso[n_blocks - 1] = MixKind::kMha;

  NetRunner armA(sp_mha, D, H, DFF, max_b, false, rng);
  NetRunner armIso(sp_iso, D, H, DFF, max_b, false, rng);
  NetRunner arm3Iso(sp_3iso, D, H, DFF, max_b, false, rng);

  std::printf("\n=== %s Bottleneck-Winograd-F4 (L=64, %d blocks, D=%d, bc=%d, DFF=%d) ===\n",
              title, n_blocks, D, D / 2, DFF);
  volatile float sink = 0.0f;
  for (int B : batches) {
    int reps = (B >= 32) ? 10 : 25;
    auto run_one = [&](NetRunner& nr) {
      for (int i = 0; i < 2; ++i) sink += nr.Forward(X, B);
      std::vector<double> ts;
      for (int i = 0; i < reps; ++i) {
        double t0 = NowMs();
        sink += nr.Forward(X, B);
        ts.push_back(NowMs() - t0);
      }
      return Median(ts);
    };
    double tA1 = run_one(armA);
    double tIso = run_one(armIso);
    double t3Iso = run_one(arm3Iso);
    double tA2 = run_one(armA);
    double tA = 0.5 * (tA1 + tA2);
    auto nps = [&](double ms) { return (1000.0 * B) / std::max(ms, 1e-9); };
    std::printf(
        "  B=%2d | ArmA(MHA)=%6.2fms (%5.0f NPS) | ArmC-iso(50%%)=%6.2fms (%5.0f, %4.2fx) | "
        "ArmC-3iso(75-90%%)=%6.2fms (%5.0f, %4.2fx)\n",
        B, tA, nps(tA), tIso, nps(tIso), tA / tIso, t3Iso, nps(t3Iso), tA / t3Iso);
  }
  (void)sink;
}

int main() {
  BenchSuite("Exp 2 Tiny Chess Transformer", 128, 4, 256, 4, {1, 8, 32, 64});
  BenchSuite("Exp 3 T1-Scale Transformer", 256, 8, 1024, 10, {1, 8, 32});
  return 0;
}
