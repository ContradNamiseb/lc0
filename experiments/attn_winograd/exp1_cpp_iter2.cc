// Experiment 1 Iteration 2 (Native C++20 + Eigen 3.4.0 AVX2):
// 1. Cache-resident strip-mined Winograd-Strassen d=1 (minimal 3-buffer
//    Boyer-Dumas-Pernet-Zhou schedule, zero L3 spill!) with prepacked W.
// 2. Real Winograd F(4x4,3x3) (144 pts/board) vs F(2x2,3x3) (256 pts/board)
//    vs full MHA (QKV + QK^T + Softmax + PV + Dense) at D=128 and D=256.

#include <Eigen/Core>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <random>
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
  const size_t n = v.size();
  return (n & 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

struct BenchRes {
  double base_ms = 0, cand_ms = 0, speedup = 0, drift_pct = 0;
};

template <typename FnBase, typename FnCand>
BenchRes BenchInterleaved(FnBase&& fn_base, FnCand&& fn_cand, int warmup,
                          int repeats) {
  for (int i = 0; i < warmup; ++i) {
    fn_base();
    fn_cand();
  }
  std::vector<double> b1, c, b2;
  for (int i = 0; i < repeats; ++i) {
    double t0 = NowMs();
    fn_base();
    b1.push_back(NowMs() - t0);
    t0 = NowMs();
    fn_cand();
    c.push_back(NowMs() - t0);
    t0 = NowMs();
    fn_base();
    b2.push_back(NowMs() - t0);
  }
  std::vector<double> ball = b1;
  ball.insert(ball.end(), b2.begin(), b2.end());
  double bm = Median(ball), cm = Median(c);
  return {bm, cm, bm / std::max(cm, 1e-9),
          100.0 * std::abs(Median(b2) - Median(b1)) / std::max(bm, 1e-9)};
}

struct PrepackedWS1 {
  int K, N, k2, n2;
  RowMat B11, B12, B21, B22, T1, T2, T3, T4;
  explicit PrepackedWS1(const RowMat& w)
      : K((int)w.rows()), N((int)w.cols()), k2(K / 2), n2(N / 2) {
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

// Minimal-memory Boyer-Dumas-Pernet-Zhou 1-level Winograd-Strassen schedule:
// Only needs:
//   X1 [s2, k2], X2 [s2, k2]  (2 input scratch blocks)
//   P  [s2, n2]               (1 product scratch block; other products accumulate
//                              directly into C11, C12, C21, C22!)
// Strip-mined over M in chunks of `strip` rows (strip even) so EVERYTHING
// stays resident in L2/L3 cache!
struct TightWS1 {
  int strip = 512;
  RowMat S1, S2, P;
  void Resize(int strip_rows, int k2, int n2) {
    strip = strip_rows;
    S1.resize(strip / 2, k2);
    S2.resize(strip / 2, k2);
    P.resize(strip / 2, n2);
  }
  size_t Bytes() const {
    return (size_t(S1.size()) + S2.size() + P.size()) * sizeof(float);
  }
};

static void StripMinedWS1(const RowMat& A, const PrepackedWS1& PW, TightWS1& ws,
                          RowMat& C) {
  const int M = (int)A.rows();
  const int k2 = PW.k2, n2 = PW.n2;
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

    auto S1 = ws.S1.topRows(s2);
    auto S2 = ws.S2.topRows(s2);
    auto P = ws.P.topRows(s2);

    // 1. S1 = A21 + A22;  C22 = M5 = S1 * T1
    S1.noalias() = A21 + A22;
    C22.noalias() = S1 * PW.T1;           // C22 = M5
    // 2. S2 = S1 - A11;   C12 = M6 = S2 * T2
    S2.noalias() = S1 - A11;
    C12.noalias() = S2 * PW.T2;           // C12 = M6
    // 3. S1 = A12 - S2 (= S4); P = M3 = S4 * B22
    S1.noalias() = A12 - S2;
    P.noalias() = S1 * PW.B22;            // P = M3
    // 4. C11 = M1 = A11 * B11
    C11.noalias() = A11 * PW.B11;         // C11 = M1
    // 5. U2 = M1 + M6 -> store in C12
    C12.noalias() += C11;                 // C12 = U2
    // 6. C21 = M7 = (A11 - A21) * T3
    S1.noalias() = A11 - A21;             // S3
    C21.noalias() = S1 * PW.T3;           // C21 = M7
    // 7. U3 = U2 + M7 -> store in C21
    C21.noalias() += C12;                 // C21 = U3
    // 8. C12 = U2 + M5 + M3 (final!)
    C12.noalias() += C22;
    C12.noalias() += P;                   // C12 final!
    // 9. C22 = U3 + M5 (final!)
    C22.noalias() += C21;                 // C22 final!
    // 10. P = M4 = A22 * T4; C21 = U3 - M4 (final!)
    P.noalias() = A22 * PW.T4;
    C21.noalias() -= P;                   // C21 final!
    // 11. P = M2 = A12 * B21; C11 = M1 + M2 (final!)
    P.noalias() = A12 * PW.B21;
    C11.noalias() += P;                   // C11 final!
  }
}

// ---------------------------------------------------------------------------
// Winograd F(4x4,3x3) (4 tiles x 36 pts = 144 vs F2's 256!)
// Uses exact lc0 Cook-Toom F(4x4,3x3) B^T and A^T matrices.
// ---------------------------------------------------------------------------
struct WinoF4Conv {
  int C = 0;
  std::vector<RowMat> U, V, M;
  WinoF4Conv(int c, int max_b, std::mt19937& rng) : C(c), U(36), V(36), M(36) {
    std::normal_distribution<float> dist(0.0f, 1.0f / std::sqrt(9.0f * c));
    for (int p = 0; p < 36; ++p) {
      U[p].resize(C, C);
      for (int i = 0; i < C * C; ++i) U[p].data()[i] = dist(rng);
      V[p].resize(max_b * 4, C);
      M[p].resize(max_b * 4, C);
    }
  }

  void Forward(const float* x, int B, float* y) {
    const int rows = B * 4;
    // Pass 1: F(4x4,3x3) input transform (4 tiles per 8x8 board, 6x6 patches)
    for (int b = 0; b < B; ++b) {
      const float* xb = x + b * 64 * C;
      for (int ti = 0; ti < 2; ++ti) {
        for (int tj = 0; tj < 2; ++tj) {
          const int r = b * 4 + ti * 2 + tj;
          for (int c = 0; c < C; ++c) {
            float d[6][6];
            for (int u = 0; u < 6; ++u) {
              const int rr = ti * 4 + u - 1;
              for (int v = 0; v < 6; ++v) {
                const int cc = tj * 4 + v - 1;
                d[u][v] = (rr >= 0 && rr < 8 && cc >= 0 && cc < 8)
                              ? xb[(rr * 8 + cc) * C + c]
                              : 0.0f;
              }
            }
            // Bt rows for F(4,3) (points 0, +-1, +-2, inf):
            // [4,0,-5,0,1,0], [0,-4,-4,1,1,0], [0,4,-4,-1,1,0],
            // [0,-2,-1,2,1,0], [0,2,-1,-2,1,0], [0,4,0,-5,0,1]
            float e[6][6];
            for (int u = 0; u < 6; ++u) {
              e[u][0] = 4.0f * d[u][0] - 5.0f * d[u][2] + d[u][4];
              e[u][1] = -4.0f * d[u][1] - 4.0f * d[u][2] + d[u][3] + d[u][4];
              e[u][2] = 4.0f * d[u][1] - 4.0f * d[u][2] - d[u][3] + d[u][4];
              e[u][3] = -2.0f * d[u][1] - d[u][2] + 2.0f * d[u][3] + d[u][4];
              e[u][4] = 2.0f * d[u][1] - d[u][2] - 2.0f * d[u][3] + d[u][4];
              e[u][5] = 4.0f * d[u][1] - 5.0f * d[u][3] + d[u][5];
            }
            for (int v = 0; v < 6; ++v) {
              V[0 * 6 + v](r, c) = 4.0f * e[0][v] - 5.0f * e[2][v] + e[4][v];
              V[1 * 6 + v](r, c) = -4.0f * e[1][v] - 4.0f * e[2][v] + e[3][v] + e[4][v];
              V[2 * 6 + v](r, c) = 4.0f * e[1][v] - 4.0f * e[2][v] - e[3][v] + e[4][v];
              V[3 * 6 + v](r, c) = -2.0f * e[1][v] - e[2][v] + 2.0f * e[3][v] + e[4][v];
              V[4 * 6 + v](r, c) = 2.0f * e[1][v] - e[2][v] - 2.0f * e[3][v] + e[4][v];
              V[5 * 6 + v](r, c) = 4.0f * e[1][v] - 5.0f * e[3][v] + e[5][v];
            }
          }
        }
      }
    }
    for (int p = 0; p < 36; ++p) {
      M[p].topRows(rows).noalias() = V[p].topRows(rows) * U[p];
    }
    // Pass 3: inverse transform A^T M A
    for (int b = 0; b < B; ++b) {
      float* yb = y + b * 64 * C;
      for (int ti = 0; ti < 2; ++ti) {
        for (int tj = 0; tj < 2; ++tj) {
          const int r = b * 4 + ti * 2 + tj;
          for (int c = 0; c < C; ++c) {
            float t[4][6];
            for (int v = 0; v < 6; ++v) {
              const float m0 = M[0 * 6 + v](r, c);
              const float m1 = M[1 * 6 + v](r, c);
              const float m2 = M[2 * 6 + v](r, c);
              const float m3 = M[3 * 6 + v](r, c);
              const float m4 = M[4 * 6 + v](r, c);
              const float m5 = M[5 * 6 + v](r, c);
              const float s12 = m1 + m2, d12 = m1 - m2;
              const float s34 = m3 + m4, d34 = m3 - m4;
              t[0][v] = m0 + s12 + s34;
              t[1][v] = d12 + 2.0f * d34;
              t[2][v] = s12 + 4.0f * s34;
              t[3][v] = d12 + 8.0f * d34 + m5;
            }
            for (int u = 0; u < 4; ++u) {
              const float s12 = t[u][1] + t[u][2], d12 = t[u][1] - t[u][2];
              const float s34 = t[u][3] + t[u][4], d34 = t[u][3] - t[u][4];
              const int rr = ti * 4 + u;
              const int cc0 = tj * 4;
              yb[(rr * 8 + cc0 + 0) * C + c] = t[u][0] + s12 + s34;
              yb[(rr * 8 + cc0 + 1) * C + c] = d12 + 2.0f * d34;
              yb[(rr * 8 + cc0 + 2) * C + c] = s12 + 4.0f * s34;
              yb[(rr * 8 + cc0 + 3) * C + c] = d12 + 8.0f * d34 + t[u][5];
            }
          }
        }
      }
    }
  }
};

struct MhaBlock {
  int D, H, d;
  RowMat W_qkv, W_dense, qkv, qh, kh, vh, sc, ch, ctx, out;
  MhaBlock(int D_, int H_, int max_b, std::mt19937& rng)
      : D(D_), H(H_), d(D_ / H_) {
    std::normal_distribution<float> dist(0.0f, 1.0f / std::sqrt(float(D)));
    W_qkv.resize(D, 3 * D);
    W_dense.resize(D, D);
    for (int i = 0; i < W_qkv.size(); ++i) W_qkv.data()[i] = dist(rng);
    for (int i = 0; i < W_dense.size(); ++i) W_dense.data()[i] = dist(rng);
    qkv.resize(max_b * 64, 3 * D);
    qh.resize(64, d); kh.resize(64, d); vh.resize(64, d);
    sc.resize(64, 64); ch.resize(64, d);
    ctx.resize(max_b * 64, D); out.resize(max_b * 64, D);
  }
  void Forward(const RowMat& x, int B) {
    const int M = B * 64;
    qkv.topRows(M).noalias() = x.topRows(M) * W_qkv;
    const float scale = 1.0f / std::sqrt(float(d));
    for (int b = 0; b < B; ++b) {
      const int r0 = b * 64;
      for (int h = 0; h < H; ++h) {
        qh.noalias() = qkv.block(r0, h * d, 64, d);
        kh.noalias() = qkv.block(r0, D + h * d, 64, d);
        vh.noalias() = qkv.block(r0, 2 * D + h * d, 64, d);
        sc.noalias() = (qh * kh.transpose()) * scale;
        for (int i = 0; i < 64; ++i) {
          float mx = sc.row(i).maxCoeff();
          sc.row(i) = (sc.row(i).array() - mx).exp();
          sc.row(i) /= sc.row(i).sum();
        }
        ch.noalias() = sc * vh;
        ctx.block(r0, h * d, 64, d).noalias() = ch;
      }
    }
    out.topRows(M).noalias() = ctx.topRows(M) * W_dense;
  }
};

static RowMat RandMat(int r, int c, std::mt19937& rng) {
  std::normal_distribution<float> dist(0.0f, 1.0f / std::sqrt(float(c)));
  RowMat m(r, c);
  for (int i = 0; i < r * c; ++i) m.data()[i] = dist(rng);
  return m;
}

int main() {
  std::mt19937 rng(20261225);
  std::cout << "=== Iter 2: Cache-Resident Strip-Mined Tight WS1 (3-buffer BDPZ) vs Eigen SGEMM ===\n";
  struct Case { const char* name; int M, K, N; };
  std::vector<Case> cases = {
      {"QKV_B32",  2048, 256, 768},
      {"QKV_B64",  4096, 256, 768},
      {"FFN1_B32", 2048, 256, 1024},
      {"FFN1_B64", 4096, 256, 1024},
      {"FFN2_B32", 2048, 1024, 256},
      {"FFN2_B64", 4096, 1024, 256},
      {"Dense_B64",4096, 256, 256},
      {"Sq_512",   512,  512, 512},
      {"Sq_1024",  1024, 1024, 1024},
  };
  for (const auto& tc : cases) {
    RowMat A = RandMat(tc.M, tc.K, rng);
    RowMat W = RandMat(tc.K, tc.N, rng);
    PrepackedWS1 PW(W);
    RowMat C_ref(tc.M, tc.N), C_ws(tc.M, tc.N);
    C_ref.noalias() = A * W;
    for (int strip : {256, 512}) {
      if (strip > tc.M) continue;
      TightWS1 ws;
      ws.Resize(strip, tc.K / 2, tc.N / 2);
      StripMinedWS1(A, PW, ws, C_ws);
      float err = (C_ref - C_ws).cwiseAbs().maxCoeff();
      int reps = (tc.M >= 4096 || tc.N >= 1024) ? 12 : 25;
      auto r = BenchInterleaved(
          [&]() { C_ref.noalias() = A * W; },
          [&]() { StripMinedWS1(A, PW, ws, C_ws); }, 2, reps);
      std::printf("  %-10s strip=%3d | base=%7.3fms ws1=%7.3fms sp=%5.3fx | "
                  "scratch=%5.1fKB err=%.2e drift=%.1f%%\n",
                  tc.name, strip, r.base_ms, r.cand_ms, r.speedup,
                  ws.Bytes() / 1024.0, err, r.drift_pct);
    }
  }

  std::cout << "\n=== Iter 2: Real Winograd F(4x4,3x3) 3x3 Mixing vs MHA ===\n";
  for (auto [D, H] : std::vector<std::pair<int, int>>{{128, 4}, {256, 8}}) {
    const int max_b = 32;
    WinoF4Conv w4(D, max_b, rng);
    MhaBlock mha(D, H, max_b, rng);
    RowMat X = RandMat(max_b * 64, D, rng);
    std::vector<float> Y(max_b * 64 * D);
    for (int B : {1, 8, 32}) {
      int reps = (B >= 32) ? 12 : 25;
      auto r = BenchInterleaved(
          [&]() { mha.Forward(X, B); },
          [&]() { w4.Forward(X.data(), B, Y.data()); }, 2, reps);
      std::printf("  D=%3d H=%d B=%2d | MHA=%7.3fms WinoF4_3x3=%7.3fms "
                  "WinoF4_vs_MHA=%5.2fx\n",
                  D, H, B, r.base_ms, r.cand_ms, r.speedup);
    }
  }
  return 0;
}
