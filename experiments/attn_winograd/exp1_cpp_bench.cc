// Experiment 1 (Native C++20 + Eigen 3.4.0 AVX2):
// Zero-allocation, pre-packed-weight Winograd-Strassen (d=1) vs Eigen SGEMM
// across real lc0 T1/T78 shapes, plus F(2x2,3x3) Winograd 3x3 spatial mixing
// vs MHA (QKV + QK^T + Softmax + PV + Dense).
//
// Compile (from vcvars64):
//   cl /std:c++20 /O2 /arch:AVX2 /EHsc /DNDEBUG
//      /I C:\Users\Contrad\Documents\Code\repos\lc0\vulkan-backend\subprojects\eigen-3.4.0
//      exp1_cpp_bench.cc /Fe:exp1_cpp_bench.exe

#include <Eigen/Core>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using RowMat =
    Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using RowMap = Eigen::Map<RowMat>;
using ConstRowMap = Eigen::Map<const RowMat>;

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
  double base_ms = 0.0;
  double cand_ms = 0.0;
  double speedup = 0.0;
  double drift_pct = 0.0;
};

template <typename FnBase, typename FnCand>
BenchRes BenchInterleaved(FnBase&& fn_base, FnCand&& fn_cand, int warmup,
                          int repeats) {
  for (int i = 0; i < warmup; ++i) {
    fn_base();
    fn_cand();
  }
  std::vector<double> b1, c, b2;
  b1.reserve(repeats);
  c.reserve(repeats);
  b2.reserve(repeats);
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
  const double bm = Median(ball);
  const double cm = Median(c);
  const double drift =
      100.0 * std::abs(Median(b2) - Median(b1)) / std::max(bm, 1e-9);
  return {bm, cm, bm / std::max(cm, 1e-9), drift};
}

// Pre-packed constant weight matrix for 1-level Winograd-Strassen:
// All 4 sub-blocks + T1..T4 are computed ONCE at load time, contiguous in RAM!
struct PrepackedWeightWS1 {
  int K = 0, N = 0, k2 = 0, n2 = 0;
  RowMat W;
  RowMat B11, B12, B21, B22;
  RowMat T1, T2, T3, T4;

  explicit PrepackedWeightWS1(const RowMat& w)
      : K(static_cast<int>(w.rows())),
        N(static_cast<int>(w.cols())),
        k2(K / 2),
        n2(N / 2),
        W(w) {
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

// Zero-allocation workspace for 1-level Winograd-Strassen (memory-tight schedule)
struct WorkspaceWS1 {
  RowMat S1, S2, S3, S4;
  RowMat M1, M2, M3, M4, M5, M6, M7;
  // Also dynamic T buffers for QK^T where B is not constant
  RowMat T1, T2, T3, T4;

  void Resize(int m2, int k2, int n2, bool need_T) {
    S1.resize(m2, k2);
    S2.resize(m2, k2);
    S3.resize(m2, k2);
    S4.resize(m2, k2);
    M1.resize(m2, n2);
    M2.resize(m2, n2);
    M3.resize(m2, n2);
    M4.resize(m2, n2);
    M5.resize(m2, n2);
    M6.resize(m2, n2);
    M7.resize(m2, n2);
    if (need_T) {
      T1.resize(k2, n2);
      T2.resize(k2, n2);
      T3.resize(k2, n2);
      T4.resize(k2, n2);
    }
  }

  size_t Bytes(bool need_T) const {
    size_t elems =
        4ull * S1.size() + 7ull * M1.size() + (need_T ? 4ull * T1.size() : 0);
    return elems * sizeof(float);
  }
};

static void WinogradStrassenPrepacked(const RowMat& A,
                                      const PrepackedWeightWS1& PW,
                                      WorkspaceWS1& ws, RowMat& C) {
  const int m2 = static_cast<int>(A.rows()) / 2;
  const int k2 = PW.k2;
  const int n2 = PW.n2;

  const auto A11 = A.topLeftCorner(m2, k2);
  const auto A12 = A.topRightCorner(m2, k2);
  const auto A21 = A.bottomLeftCorner(m2, k2);
  const auto A22 = A.bottomRightCorner(m2, k2);

  ws.S1.noalias() = A21 + A22;
  ws.S2.noalias() = ws.S1 - A11;
  ws.S3.noalias() = A11 - A21;
  ws.S4.noalias() = A12 - ws.S2;

  ws.M1.noalias() = A11 * PW.B11;
  ws.M2.noalias() = A12 * PW.B21;
  ws.M3.noalias() = ws.S4 * PW.B22;
  ws.M4.noalias() = A22 * PW.T4;
  ws.M5.noalias() = ws.S1 * PW.T1;
  ws.M6.noalias() = ws.S2 * PW.T2;
  ws.M7.noalias() = ws.S3 * PW.T3;

  // Assemble directly into C blocks with zero extra U temporaries:
  // C11 = M1 + M2
  // U2 = M1 + M6  (reuse M1)
  // U3 = U2 + M7  (reuse M7)
  // C12 = U2 + M5 + M3
  // C21 = U3 - M4
  // C22 = U3 + M5
  C.topLeftCorner(m2, n2).noalias() = ws.M1 + ws.M2;
  ws.M1.noalias() += ws.M6;          // U2
  ws.M7.noalias() += ws.M1;          // U3
  C.topRightCorner(m2, n2).noalias() = ws.M1 + ws.M5 + ws.M3;
  C.bottomLeftCorner(m2, n2).noalias() = ws.M7 - ws.M4;
  C.bottomRightCorner(m2, n2).noalias() = ws.M7 + ws.M5;
}

static void WinogradStrassenDynamic(const RowMat& A, const RowMat& B,
                                    WorkspaceWS1& ws, RowMat& C) {
  const int m2 = static_cast<int>(A.rows()) / 2;
  const int k2 = static_cast<int>(A.cols()) / 2;
  const int n2 = static_cast<int>(B.cols()) / 2;

  const auto A11 = A.topLeftCorner(m2, k2);
  const auto A12 = A.topRightCorner(m2, k2);
  const auto A21 = A.bottomLeftCorner(m2, k2);
  const auto A22 = A.bottomRightCorner(m2, k2);

  const auto B11 = B.topLeftCorner(k2, n2);
  const auto B12 = B.topRightCorner(k2, n2);
  const auto B21 = B.bottomLeftCorner(k2, n2);
  const auto B22 = B.bottomRightCorner(k2, n2);

  ws.S1.noalias() = A21 + A22;
  ws.S2.noalias() = ws.S1 - A11;
  ws.S3.noalias() = A11 - A21;
  ws.S4.noalias() = A12 - ws.S2;

  ws.T1.noalias() = B12 - B11;
  ws.T2.noalias() = B22 - ws.T1;
  ws.T3.noalias() = B22 - B12;
  ws.T4.noalias() = ws.T2 - B21;

  ws.M1.noalias() = A11 * B11;
  ws.M2.noalias() = A12 * B21;
  ws.M3.noalias() = ws.S4 * B22;
  ws.M4.noalias() = A22 * ws.T4;
  ws.M5.noalias() = ws.S1 * ws.T1;
  ws.M6.noalias() = ws.S2 * ws.T2;
  ws.M7.noalias() = ws.S3 * ws.T3;

  C.topLeftCorner(m2, n2).noalias() = ws.M1 + ws.M2;
  ws.M1.noalias() += ws.M6;
  ws.M7.noalias() += ws.M1;
  C.topRightCorner(m2, n2).noalias() = ws.M1 + ws.M5 + ws.M3;
  C.bottomLeftCorner(m2, n2).noalias() = ws.M7 - ws.M4;
  C.bottomRightCorner(m2, n2).noalias() = ws.M7 + ws.M5;
}

// ---------------------------------------------------------------------------
// F(2x2,3x3) Winograd 3x3 spatial conv vs full MHA block comparison
// ---------------------------------------------------------------------------
struct WinoF2Conv {
  int C = 0;
  // U[16]: [C, C] transformed filter per frequency point
  std::vector<RowMat> U;
  std::vector<RowMat> V;  // [16]: [B*16, C]
  std::vector<RowMat> M;  // [16]: [B*16, C]

  WinoF2Conv(int c, int max_b, std::mt19937& rng) : C(c), U(16), V(16), M(16) {
    std::normal_distribution<float> dist(0.0f, 1.0f / std::sqrt(9.0f * c));
    for (int p = 0; p < 16; ++p) {
      U[p].resize(C, C);
      for (int i = 0; i < C * C; ++i) U[p].data()[i] = dist(rng);
      V[p].resize(max_b * 16, C);
      M[p].resize(max_b * 16, C);
    }
  }

  // x: [B, 64, C] -> y: [B, 64, C]
  void Forward(const float* x, int B, float* y) {
    const int rows = B * 16;
    // Pass 1: input transform V = B^T d B (NHWC [B][8][8][C])
    for (int b = 0; b < B; ++b) {
      const float* xb = x + b * 64 * C;
      for (int ti = 0; ti < 4; ++ti) {
        for (int tj = 0; tj < 4; ++tj) {
          const int r = b * 16 + ti * 4 + tj;
          float d[4][4];
          // Vectorize across channels C
          for (int c = 0; c < C; ++c) {
            for (int u = 0; u < 4; ++u) {
              const int rr = ti * 2 + u - 1;
              for (int v = 0; v < 4; ++v) {
                const int cc = tj * 2 + v - 1;
                d[u][v] = (rr >= 0 && rr < 8 && cc >= 0 && cc < 8)
                              ? xb[(rr * 8 + cc) * C + c]
                              : 0.0f;
              }
            }
            float e[4][4];
            for (int u = 0; u < 4; ++u) {
              e[u][0] = d[u][0] - d[u][2];
              e[u][1] = d[u][1] + d[u][2];
              e[u][2] = d[u][2] - d[u][1];
              e[u][3] = d[u][1] - d[u][3];
            }
            for (int v = 0; v < 4; ++v) {
              V[0 * 4 + v](r, c) = e[0][v] - e[2][v];
              V[1 * 4 + v](r, c) = e[1][v] + e[2][v];
              V[2 * 4 + v](r, c) = e[2][v] - e[1][v];
              V[3 * 4 + v](r, c) = e[1][v] - e[3][v];
            }
          }
        }
      }
    }
    // Pass 2: 16 batched GEMMs
    for (int p = 0; p < 16; ++p) {
      M[p].topRows(rows).noalias() = V[p].topRows(rows) * U[p];
    }
    // Pass 3: inverse transform Y = A^T M A
    for (int b = 0; b < B; ++b) {
      float* yb = y + b * 64 * C;
      for (int ti = 0; ti < 4; ++ti) {
        for (int tj = 0; tj < 4; ++tj) {
          const int r = b * 16 + ti * 4 + tj;
          for (int c = 0; c < C; ++c) {
            float m[16];
            for (int p = 0; p < 16; ++p) m[p] = M[p](r, c);
            const float r0c0 = m[0] + m[1] + m[2];
            const float r0c1 = m[4] + m[5] + m[6];
            const float r0c2 = m[8] + m[9] + m[10];
            const float r0c3 = m[12] + m[13] + m[14];
            const float r1c0 = m[1] - m[2] - m[3];
            const float r1c1 = m[5] - m[6] - m[7];
            const float r1c2 = m[9] - m[10] - m[11];
            const float r1c3 = m[13] - m[14] - m[15];
            const int y0 = 2 * ti, x0 = 2 * tj;
            yb[(y0 * 8 + x0) * C + c] = r0c0 + r0c1 + r0c2;
            yb[(y0 * 8 + x0 + 1) * C + c] = r1c0 + r1c1 + r1c2;
            yb[((y0 + 1) * 8 + x0) * C + c] = r0c1 - r0c2 - r0c3;
            yb[((y0 + 1) * 8 + x0 + 1) * C + c] = r1c1 - r1c2 - r1c3;
          }
        }
      }
    }
  }
};

struct MhaBlock {
  int D = 0, H = 0, d = 0;
  RowMat W_qkv, W_dense;
  RowMat qkv, q_head, k_head, v_head, scores, ctx_head, ctx, out;

  MhaBlock(int D_, int H_, int max_b, std::mt19937& rng)
      : D(D_), H(H_), d(D_ / H_) {
    std::normal_distribution<float> dist(0.0f, 1.0f / std::sqrt(float(D)));
    W_qkv.resize(D, 3 * D);
    W_dense.resize(D, D);
    for (int i = 0; i < W_qkv.size(); ++i) W_qkv.data()[i] = dist(rng);
    for (int i = 0; i < W_dense.size(); ++i) W_dense.data()[i] = dist(rng);
    qkv.resize(max_b * 64, 3 * D);
    q_head.resize(64, d);
    k_head.resize(64, d);
    v_head.resize(64, d);
    scores.resize(64, 64);
    ctx_head.resize(64, d);
    ctx.resize(max_b * 64, D);
    out.resize(max_b * 64, D);
  }

  void Forward(const RowMat& x, int B) {
    const int M = B * 64;
    qkv.topRows(M).noalias() = x.topRows(M) * W_qkv;
    const float scale = 1.0f / std::sqrt(float(d));
    for (int b = 0; b < B; ++b) {
      const int row0 = b * 64;
      for (int h = 0; h < H; ++h) {
        q_head.noalias() = qkv.block(row0, h * d, 64, d);
        k_head.noalias() = qkv.block(row0, D + h * d, 64, d);
        v_head.noalias() = qkv.block(row0, 2 * D + h * d, 64, d);
        scores.noalias() = (q_head * k_head.transpose()) * scale;
        for (int i = 0; i < 64; ++i) {
          float mx = scores.row(i).maxCoeff();
          scores.row(i) = (scores.row(i).array() - mx).exp();
          scores.row(i) /= scores.row(i).sum();
        }
        ctx_head.noalias() = scores * v_head;
        ctx.block(row0, h * d, 64, d).noalias() = ctx_head;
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
  std::cout << std::fixed << std::setprecision(4);

  std::cout << "=== Native C++20 Eigen 3.4.0 AVX2: Prepacked Zero-Alloc "
               "Winograd-Strassen d=1 vs Eigen SGEMM ===\n";

  // 1. Constant-weight inference projections (QKV, Dense, FFN1, FFN2)
  struct ProjCase {
    const char* name;
    int B, M, K, N;
  };
  const std::vector<ProjCase> proj_cases = {
      {"QKV_B1", 1, 64, 256, 768},      {"QKV_B8", 8, 512, 256, 768},
      {"QKV_B32", 32, 2048, 256, 768},  {"QKV_B64", 64, 4096, 256, 768},
      {"QKV_B128", 128, 8192, 256, 768},
      {"Dense_B32", 32, 2048, 256, 256}, {"Dense_B64", 64, 4096, 256, 256},
      {"FFN1_B8", 8, 512, 256, 1024},   {"FFN1_B32", 32, 2048, 256, 1024},
      {"FFN1_B64", 64, 4096, 256, 1024},{"FFN1_B128", 128, 8192, 256, 1024},
      {"FFN2_B32", 32, 2048, 1024, 256},{"FFN2_B64", 64, 4096, 1024, 256},
  };

  for (const auto& tc : proj_cases) {
    RowMat A = RandMat(tc.M, tc.K, rng);
    RowMat W = RandMat(tc.K, tc.N, rng);
    PrepackedWeightWS1 PW(W);
    WorkspaceWS1 ws;
    ws.Resize(tc.M / 2, tc.K / 2, tc.N / 2, /*need_T=*/false);
    RowMat C_ref(tc.M, tc.N), C_ws(tc.M, tc.N);

    C_ref.noalias() = A * W;
    WinogradStrassenPrepacked(A, PW, ws, C_ws);
    const float max_err = (C_ref - C_ws).cwiseAbs().maxCoeff();

    const int reps = (tc.B >= 64) ? 15 : 30;
    const auto r = BenchInterleaved(
        [&]() { C_ref.noalias() = A * W; },
        [&]() { WinogradStrassenPrepacked(A, PW, ws, C_ws); }, 3, reps);
    std::printf("  %-10s (%4d,%4d)x(%4d,%4d) | base=%7.3fms ws1=%7.3fms "
                "sp=%5.3fx | err=%.2e scratch=%6.1fKB drift=%.1f%%\n",
                tc.name, tc.M, tc.K, tc.K, tc.N, r.base_ms, r.cand_ms,
                r.speedup, max_err, ws.Bytes(false) / 1024.0, r.drift_pct);
  }

  // 2. Dynamic QK^T (batched over B*H)
  std::cout << "\n=== Dynamic QK^T (neither Q nor K constant) ===\n";
  struct DynCase {
    const char* name;
    int bh, M, K, N;
  };
  const std::vector<DynCase> dyn_cases = {
      {"T1_QKT_B1", 8, 64, 32, 64},     {"T1_QKT_B8", 64, 64, 32, 64},
      {"T1_QKT_B32", 256, 64, 32, 64},  {"T1_QKT_B64", 512, 64, 32, 64},
      {"T78_QKT_B8", 16, 64, 256, 64},  {"T78_QKT_B64", 128, 64, 256, 64},
  };
  for (const auto& dc : dyn_cases) {
    std::vector<RowMat> Qs, Ks, Cs_ref, Cs_ws;
    for (int i = 0; i < dc.bh; ++i) {
      Qs.push_back(RandMat(dc.M, dc.K, rng));
      Ks.push_back(RandMat(dc.K, dc.N, rng));
      Cs_ref.emplace_back(dc.M, dc.N);
      Cs_ws.emplace_back(dc.M, dc.N);
    }
    WorkspaceWS1 ws;
    ws.Resize(dc.M / 2, dc.K / 2, dc.N / 2, /*need_T=*/true);
    const int reps = (dc.bh >= 256) ? 15 : 30;
    const auto r = BenchInterleaved(
        [&]() {
          for (int i = 0; i < dc.bh; ++i) Cs_ref[i].noalias() = Qs[i] * Ks[i];
        },
        [&]() {
          for (int i = 0; i < dc.bh; ++i)
            WinogradStrassenDynamic(Qs[i], Ks[i], ws, Cs_ws[i]);
        },
        3, reps);
    const float max_err = (Cs_ref[0] - Cs_ws[0]).cwiseAbs().maxCoeff();
    std::printf("  %-12s %3dx(%2d,%3d,%2d) | base=%7.3fms ws1=%7.3fms "
                "sp=%5.3fx | err=%.2e\n",
                dc.name, dc.bh, dc.M, dc.K, dc.N, r.base_ms, r.cand_ms,
                r.speedup, max_err);
  }

  // 3. Square GEMM Break-even (Prepacked vs Dynamic vs Eigen SGEMM)
  std::cout << "\n=== Square GEMM Break-even (Prepacked WS1 vs Dynamic WS1 vs "
               "Eigen SGEMM) ===\n";
  for (int n : {64, 128, 256, 512, 1024, 1536, 2048}) {
    RowMat A = RandMat(n, n, rng);
    RowMat W = RandMat(n, n, rng);
    PrepackedWeightWS1 PW(W);
    WorkspaceWS1 ws;
    ws.Resize(n / 2, n / 2, n / 2, /*need_T=*/true);
    RowMat C1(n, n), C2(n, n);
    const int reps = (n >= 1024) ? 7 : 20;
    const auto rp = BenchInterleaved(
        [&]() { C1.noalias() = A * W; },
        [&]() { WinogradStrassenPrepacked(A, PW, ws, C2); }, 2, reps);
    const auto rd = BenchInterleaved(
        [&]() { C1.noalias() = A * W; },
        [&]() { WinogradStrassenDynamic(A, W, ws, C2); }, 2, reps);
    std::printf("  n=%4d | base=%7.3fms | prepack_ws1=%7.3fms (%5.3fx) | "
                "dyn_ws1=%7.3fms (%5.3fx)\n",
                n, rp.base_ms, rp.cand_ms, rp.speedup, rd.cand_ms, rd.speedup);
  }

  // 4. Spatial Winograd F(2x2,3x3) 3x3 mixing vs MHA (Arm C vs Arm A preview!)
  std::cout << "\n=== Spatial Winograd F(2x2,3x3) 3x3 Mixing vs MHA (QKV+Attn+Dense) ===\n";
  for (auto [D, H] : std::vector<std::pair<int, int>>{{128, 4}, {256, 8}}) {
    const int max_b = 32;
    WinoF2Conv wino(D, max_b, rng);
    MhaBlock mha(D, H, max_b, rng);
    RowMat X = RandMat(max_b * 64, D, rng);
    std::vector<float> Y(max_b * 64 * D);
    for (int B : {1, 8, 32}) {
      const int reps = (B >= 32) ? 10 : 25;
      const auto r = BenchInterleaved(
          [&]() { mha.Forward(X, B); },
          [&]() { wino.Forward(X.data(), B, Y.data()); }, 2, reps);
      std::printf("  D=%3d H=%d B=%2d | MHA=%7.3fms WinoF2_3x3=%7.3fms "
                  "Wino_vs_MHA=%5.2fx\n",
                  D, H, B, r.base_ms, r.cand_ms, r.speedup);
    }
  }
  return 0;
}
