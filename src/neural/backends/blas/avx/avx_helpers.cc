/*
 This file is part of Leela Chess Zero.
 Copyright (C) 2026 The LCZero Authors

 Leela Chess is free software: you can redistribute it and/or modify
 it under the terms of the GNU General Public License as published by
 the Free Software Foundation, either version 3 of the License, or
 (at your option) any later version.

 Leela Chess is distributed in the hope that it will be useful,
 but WITHOUT ANY WARRANTY; without even the implied warranty of
 MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 GNU General Public License for more details.

 You should have received a copy of the GNU General Public License
 along with Leela Chess.  If not, see <http://www.gnu.org/licenses/>.
 */

#include "neural/backends/blas/avx/avx_helpers.h"

#include <algorithm>
#include <chrono>
#include <utility>

#if defined(_M_X64) || defined(__x86_64__)
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

#include "neural/backends/blas/encoder.h"
#include "utils/exception.h"

namespace lczero {
namespace blas_backend {
namespace {

constexpr size_t kSquares = 64;

inline void CpuPause() {
#if defined(_M_X64) || defined(__x86_64__)
  _mm_pause();
#endif
}

#if defined(_M_X64) || defined(__x86_64__)
struct CpuIdRegs {
  uint32_t eax = 0, ebx = 0, ecx = 0, edx = 0;
};

CpuIdRegs QueryCpuId(uint32_t leaf, uint32_t subleaf = 0) {
  CpuIdRegs regs;
#if defined(_MSC_VER)
  int raw[4] = {};
  __cpuidex(raw, static_cast<int>(leaf), static_cast<int>(subleaf));
  regs.eax = static_cast<uint32_t>(raw[0]);
  regs.ebx = static_cast<uint32_t>(raw[1]);
  regs.ecx = static_cast<uint32_t>(raw[2]);
  regs.edx = static_cast<uint32_t>(raw[3]);
#else
  __cpuid_count(leaf, subleaf, regs.eax, regs.ebx, regs.ecx, regs.edx);
#endif
  return regs;
}

uint64_t ReadXcr0() {
#if defined(_MSC_VER)
  return _xgetbv(0);
#else
  uint32_t lo = 0, hi = 0;
  __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
  return (static_cast<uint64_t>(hi) << 32) | lo;
#endif
}
#endif

#ifdef LC0_HAS_AVX512_FP32
constexpr bool kCompiledAvx512Fp32 = true;
#else
constexpr bool kCompiledAvx512Fp32 = false;
#endif

#ifdef LC0_HAS_AVX2_FP32
constexpr bool kCompiledAvx2Fp32 = true;
#else
constexpr bool kCompiledAvx2Fp32 = false;
#endif

CpuSimdCaps DetectCpuSimdCaps() {
  CpuSimdCaps caps;
#if defined(_M_X64) || defined(__x86_64__)
  const CpuIdRegs leaf0 = QueryCpuId(0, 0);
  if (leaf0.eax < 7) return caps;
  const CpuIdRegs leaf1 = QueryCpuId(1, 0);
  // OSXSAVE (ECX bit 27) and AVX (ECX bit 28) required to read XCR0.
  const bool osxsave = (leaf1.ecx & (1u << 27)) != 0;
  const bool avx = (leaf1.ecx & (1u << 28)) != 0;
  const bool fma = (leaf1.ecx & (1u << 12)) != 0;
  if (!osxsave || !avx) return caps;

  const uint64_t xcr0 = ReadXcr0();
  const bool ymm_os = (xcr0 & 0x6u) == 0x6u;    // XMM + YMM state
  const bool zmm_os = (xcr0 & 0xE6u) == 0xE6u;  // XMM + YMM + opmask + ZMM

  const CpuIdRegs leaf7_0 = QueryCpuId(7, 0);
  const bool avx2 = (leaf7_0.ebx & (1u << 5)) != 0;
  const bool avx512f = (leaf7_0.ebx & (1u << 16)) != 0;
  const bool avx512dq = (leaf7_0.ebx & (1u << 17)) != 0;
  const bool avx512bw = (leaf7_0.ebx & (1u << 30)) != 0;
  const bool avx512vl = (leaf7_0.ebx & (1u << 31)) != 0;

  if (ymm_os && avx2 && fma) {
    caps.avx2_fma = true;
  }
  // Check F/DQ/BW/VL together so MSVC /arch:AVX512 and GCC/Clang flags match.
  if (zmm_os && avx512f && avx512dq && avx512bw && avx512vl && fma) {
    caps.avx512 = true;
  }
#endif
  return caps;
}

std::string DescribeUnavailableReason(bool compiled, bool cpu_supported) {
  if (!compiled && !cpu_supported) {
    return "not compiled into this binary and not supported by this CPU";
  }
  if (!compiled) {
    return "not compiled into this binary";
  }
  return "not supported by this CPU";
}

void NchwToNhwcScalar(size_t batch_size, size_t channels, const float* input,
                      float* output) {
  for (size_t batch = 0; batch < batch_size; ++batch) {
    const float* src = input + batch * channels * kSquares;
    float* dst = output + batch * kSquares * channels;
    for (size_t square = 0; square < kSquares; ++square) {
      for (size_t channel = 0; channel < channels; ++channel) {
        dst[square * channels + channel] = src[channel * kSquares + square];
      }
    }
  }
}

void NhwcToNchwScalar(size_t batch_size, size_t channels, const float* input,
                      float* output) {
  for (size_t batch = 0; batch < batch_size; ++batch) {
    const float* src = input + batch * kSquares * channels;
    float* dst = output + batch * channels * kSquares;
    for (size_t channel = 0; channel < channels; ++channel) {
      for (size_t square = 0; square < kSquares; ++square) {
        dst[channel * kSquares + square] = src[square * channels + channel];
      }
    }
  }
}

void GemmFp32Scalar(size_t row_begin, size_t row_end, size_t col_begin,
                    size_t col_end, size_t outputs, size_t inputs,
                    const float* input, const float* weights_transposed,
                    const float* biases, ActivationFunction activation,
                    float* output) {
  for (size_t row = row_begin; row < row_end; ++row) {
    const float* input_row = input + row * inputs;
    float* output_row = output + row * outputs;
    for (size_t col = col_begin; col < col_end; ++col) {
      output_row[col] = biases ? biases[col] : 0.0f;
    }
    for (size_t k = 0; k < inputs; ++k) {
      const float a_val = input_row[k];
      const float* weight_row = weights_transposed + k * outputs;
      for (size_t col = col_begin; col < col_end; ++col) {
        output_row[col] += a_val * weight_row[col];
      }
    }
    if (activation != ACTIVATION_NONE) {
      for (size_t col = col_begin; col < col_end; ++col) {
        output_row[col] = Activate(output_row[col], activation);
      }
    }
  }
}

void PolicyQkMatmulScalar(size_t policy_d_model, float scaling,
                          const float* q_board, const float* k_board,
                          float* logits_board) {
  if (policy_d_model == 0) {
    std::memset(logits_board, 0, kSquares * kSquares * sizeof(float));
    return;
  }
  for (size_t q_sq = 0; q_sq < kSquares; ++q_sq) {
    const float* q_row = q_board + q_sq * policy_d_model;
    float* out_row = logits_board + q_sq * kSquares;
    for (size_t k_sq = 0; k_sq < kSquares; ++k_sq) {
      const float* k_row = k_board + k_sq * policy_d_model;
      float sum = 0.0f;
      for (size_t dim = 0; dim < policy_d_model; ++dim) {
        sum += q_row[dim] * k_row[dim];
      }
      out_row[k_sq] = sum * scaling;
    }
  }
}

// std::atomic::wait and notify_all need __cpp_lib_atomic_wait (GCC 11 and
// newer). Older standard libraries poll instead: kernel jobs follow each other
// within microseconds during a batch and a sleep can last a whole timer tick,
// so a worker yields for a while before it starts sleeping.
void NotifyWorkers(std::atomic<uint64_t>& generation) {
#ifdef __cpp_lib_atomic_wait
  generation.notify_all();
#else
  static_cast<void>(generation);
#endif
}

void WaitForNewGeneration(const std::atomic<uint64_t>& generation,
                          uint64_t seen_generation) {
#ifdef __cpp_lib_atomic_wait
  generation.wait(seen_generation, std::memory_order_seq_cst);
#else
  const auto sleep_after =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(20);
  while (generation.load(std::memory_order_seq_cst) == seen_generation) {
    if (std::chrono::steady_clock::now() < sleep_after) {
      std::this_thread::yield();
    } else {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }
#endif
}

}  // namespace

const CpuSimdCaps& GetCpuSimdCaps() {
  static const CpuSimdCaps cpu_caps = DetectCpuSimdCaps();
  return cpu_caps;
}

bool CpuSupportsAvx512Fp32() {
#ifdef LC0_HAS_AVX512_FP32
  return GetCpuSimdCaps().avx512;
#else
  return false;
#endif
}

bool CpuSupportsAvx2Fp32() {
#ifdef LC0_HAS_AVX2_FP32
  return GetCpuSimdCaps().avx2_fma;
#else
  return false;
#endif
}

bool CompiledAvx512Fp32() { return kCompiledAvx512Fp32; }

bool CompiledAvx2Fp32() { return kCompiledAvx2Fp32; }

const char* CompiledAvxFp32TiersName() {
  if (kCompiledAvx512Fp32 && kCompiledAvx2Fp32) return "AVX-512 + AVX2";
  if (kCompiledAvx512Fp32) return "AVX-512";
  if (kCompiledAvx2Fp32) return "AVX2";
  return "disabled at build time";
}

const char* RuntimeCpuSimdCapsName(const CpuSimdCaps& cpu_caps) {
  if (cpu_caps.avx512 && cpu_caps.avx2_fma) return "AVX-512 + AVX2+FMA";
  if (cpu_caps.avx512) return "AVX-512";
  if (cpu_caps.avx2_fma) return "AVX2+FMA";
  return "none";
}

SimdIsa SelectSimdIsaForCaps(const std::string& requested,
                             const CpuSimdCaps& cpu_caps, bool compiled_avx512,
                             bool compiled_avx2) {
  const bool can_avx512 = compiled_avx512 && cpu_caps.avx512;
  const bool can_avx2 = compiled_avx2 && cpu_caps.avx2_fma;
  if (requested.empty() || requested == "auto") {
    if (can_avx512) return SimdIsa::kAvx512;
    if (can_avx2) return SimdIsa::kAvx2;
    return SimdIsa::kNone;
  }
  if (requested == "none" || requested == "off" || requested == "false") {
    return SimdIsa::kNone;
  }
  if (requested == "avx512") {
    if (!can_avx512) {
      throw Exception("simd=avx512 requested, but AVX-512 is not available.");
    }
    return SimdIsa::kAvx512;
  }
  if (requested == "avx2") {
    if (!can_avx2) {
      throw Exception("simd=avx2 requested, but AVX2+FMA is not available.");
    }
    return SimdIsa::kAvx2;
  }
  throw Exception("Unknown simd option '" + requested +
                  "' (expected auto, avx512, avx2, or none).");
}

SimdSelectionResult SelectSimdIsaWithFallbackForCaps(
    const std::string& requested, const CpuSimdCaps& cpu_caps,
    bool compiled_avx512, bool compiled_avx2) {
  const bool can_avx512 = compiled_avx512 && cpu_caps.avx512;
  const bool can_avx2 = compiled_avx2 && cpu_caps.avx2_fma;
  if (requested.empty() || requested == "auto") {
    const SimdIsa selected_isa =
        can_avx512 ? SimdIsa::kAvx512
                   : (can_avx2 ? SimdIsa::kAvx2 : SimdIsa::kNone);
    return {selected_isa, ""};
  }
  if (requested == "none" || requested == "off" || requested == "false") {
    return {SimdIsa::kNone, ""};
  }
  if (requested == "avx512") {
    if (can_avx512) return {SimdIsa::kAvx512, ""};
    const SimdIsa fallback_isa = can_avx2 ? SimdIsa::kAvx2 : SimdIsa::kNone;
    const char* fallback_name = fallback_isa == SimdIsa::kNone
                                    ? "standard BLAS/Eigen/scalar fallback"
                                    : SimdIsaName(fallback_isa);
    return {fallback_isa,
            "Warning: simd=avx512 requested, but AVX-512 FP32 kernels are " +
                DescribeUnavailableReason(compiled_avx512, cpu_caps.avx512) +
                "; falling back to " + fallback_name + "."};
  }
  if (requested == "avx2") {
    if (can_avx2) return {SimdIsa::kAvx2, ""};
    return {SimdIsa::kNone,
            "Warning: simd=avx2 requested, but AVX2+FMA FP32 kernels are " +
                DescribeUnavailableReason(compiled_avx2, cpu_caps.avx2_fma) +
                "; falling back to standard BLAS/Eigen/scalar fallback."};
  }
  throw Exception("Unknown simd option '" + requested +
                  "' (expected auto, avx512, avx2, or none).");
}

SimdIsa SelectSimdIsa(const std::string& requested) {
  return SelectSimdIsaForCaps(requested, GetCpuSimdCaps(), kCompiledAvx512Fp32,
                              kCompiledAvx2Fp32);
}

SimdSelectionResult SelectSimdIsaWithFallback(const std::string& requested) {
  return SelectSimdIsaWithFallbackForCaps(
      requested, GetCpuSimdCaps(), kCompiledAvx512Fp32, kCompiledAvx2Fp32);
}

const char* SimdIsaName(SimdIsa isa) {
  switch (isa) {
    case SimdIsa::kAvx512:
      return "AVX-512";
    case SimdIsa::kAvx2:
      return "AVX2";
    case SimdIsa::kNone:
      return "none";
  }
  return "unknown";
}

// BlasThreadPool

BlasThreadPool::BlasThreadPool(int num_threads)
    : num_threads_(std::clamp(num_threads, 1, static_cast<int>(kActiveMask))) {
  if (num_threads_ <= 1) return;
  workers_.reserve(static_cast<size_t>(num_threads_ - 1));
  try {
    for (int i = 1; i < num_threads_; ++i) {
      workers_.emplace_back(&BlasThreadPool::WorkerLoop, this,
                            static_cast<size_t>(i));
    }
  } catch (...) {
    StopWorkers();
    throw;
  }
}

void BlasThreadPool::StopWorkers() noexcept {
  if (workers_.empty()) return;
  stop_.store(true, std::memory_order_release);
  const uint64_t next_epoch =
      (generation_.load(std::memory_order_relaxed) >> kActiveBits) + 1;
  // Publish active=0 on shutdown so waking workers never read job fields.
  generation_.store(next_epoch << kActiveBits, std::memory_order_seq_cst);
  NotifyWorkers(generation_);
  for (auto& worker : workers_) {
    if (worker.joinable()) worker.join();
  }
}

BlasThreadPool::~BlasThreadPool() { StopWorkers(); }

void BlasThreadPool::RunParallel(size_t total_items, size_t active,
                                 ThunkFn thunk, void* ctx) {
  current_thunk_ = thunk;
  current_ctx_ = ctx;
  current_total_ = total_items;
  completed_.store(0, std::memory_order_relaxed);
  has_exception_.store(false, std::memory_order_relaxed);
  worker_exception_ = nullptr;

  const uint64_t next_epoch =
      (generation_.load(std::memory_order_relaxed) >> kActiveBits) + 1;
  const uint64_t next_gen = (next_epoch << kActiveBits) |
                            (static_cast<uint64_t>(active) & kActiveMask);
  // seq_cst pairs with sleeping_workers_.fetch_add(seq_cst) and
  // the seq_cst wait in WorkerLoop for zero lost wakeups.
  generation_.store(next_gen, std::memory_order_seq_cst);
  if (sleeping_workers_.load(std::memory_order_seq_cst) > 0) {
    NotifyWorkers(generation_);
  }

  // Main thread runs slice 0.
  const size_t begin0 = 0;
  const size_t end0 = total_items / active;
  std::exception_ptr main_exception;
  try {
    thunk(ctx, begin0, end0, 0);
  } catch (...) {
    main_exception = std::current_exception();
  }

  // Always wait until all active - 1 worker threads finish touching ctx.
  const size_t target = active - 1;
  while (completed_.load(std::memory_order_acquire) < target) {
    CpuPause();
  }

  std::exception_ptr exc =
      main_exception ? main_exception
                     : std::exchange(worker_exception_, nullptr);
  busy_.store(false, std::memory_order_release);
  if (exc) std::rethrow_exception(exc);
}

void BlasThreadPool::WorkerLoop(size_t tid) {
  uint64_t seen_gen = 0;
  while (true) {
    uint64_t cur_gen = generation_.load(std::memory_order_acquire);
    if (cur_gen == seen_gen) {
      constexpr int kSpinIters = 4000;
      for (int spin = 0; spin < kSpinIters; ++spin) {
        CpuPause();
        cur_gen = generation_.load(std::memory_order_acquire);
        if (cur_gen != seen_gen) break;
      }
      if (cur_gen == seen_gen) {
        sleeping_workers_.fetch_add(1, std::memory_order_seq_cst);
        WaitForNewGeneration(generation_, seen_gen);
        sleeping_workers_.fetch_sub(1, std::memory_order_relaxed);
        cur_gen = generation_.load(std::memory_order_acquire);
      }
    }
    if (stop_.load(std::memory_order_acquire)) return;
    if (cur_gen == seen_gen) continue;
    seen_gen = cur_gen;

    // Decode `active` from atomic `cur_gen` so idle workers (tid >= active)
    // never touch the non-atomic job fields while the main thread advances.
    const size_t active = static_cast<size_t>(cur_gen & kActiveMask);
    if (tid < active) {
      const size_t total = current_total_;
      const size_t begin = (total * tid) / active;
      const size_t end = (total * (tid + 1)) / active;
      try {
        current_thunk_(current_ctx_, begin, end, tid);
      } catch (...) {
        if (!has_exception_.exchange(true, std::memory_order_acq_rel)) {
          worker_exception_ = std::current_exception();
        }
      }
      completed_.fetch_add(1, std::memory_order_release);
    }
  }
}

std::vector<float> TransposeMatrixFp32(const float* source, size_t rows,
                                       size_t cols) {
  std::vector<float> transposed(rows * cols);
  for (size_t row = 0; row < rows; ++row) {
    for (size_t col = 0; col < cols; ++col) {
      transposed[col * rows + row] = source[row * cols + col];
    }
  }
  return transposed;
}

void NchwToNhwcFast(size_t batch_size, size_t channels, const float* input,
                    float* output, BlasThreadPool* pool, SimdIsa simd_isa) {
  SimdIsa active_isa = SimdIsa::kNone;
#ifdef LC0_HAS_AVX512_FP32
  if (simd_isa == SimdIsa::kAvx512 && CpuSupportsAvx512Fp32()) {
    active_isa = SimdIsa::kAvx512;
  }
#endif
#ifdef LC0_HAS_AVX2_FP32
  if (active_isa == SimdIsa::kNone && simd_isa == SimdIsa::kAvx2 &&
      CpuSupportsAvx2Fp32()) {
    active_isa = SimdIsa::kAvx2;
  }
#endif
  (void)simd_isa;

  auto run = [&](size_t b0, size_t b1, size_t) {
    const size_t count = b1 - b0;
    const float* src = input + b0 * channels * kSquares;
    float* dst = output + b0 * kSquares * channels;
#ifdef LC0_HAS_AVX512_FP32
    if (active_isa == SimdIsa::kAvx512) {
      NchwToNhwcAvx512(count, channels, src, dst);
      return;
    }
#endif
#ifdef LC0_HAS_AVX2_FP32
    if (active_isa == SimdIsa::kAvx2) {
      NchwToNhwcAvx2(count, channels, src, dst);
      return;
    }
#endif
    (void)active_isa;
    NchwToNhwcScalar(count, channels, src, dst);
  };
  if (pool && pool->num_threads() > 1 && batch_size >= 4) {
    pool->ParallelFor(batch_size, 2, run);
  } else {
    run(0, batch_size, 0);
  }
}

void NhwcToNchwFast(size_t batch_size, size_t channels, const float* input,
                    float* output, BlasThreadPool* pool, SimdIsa simd_isa) {
  SimdIsa active_isa = SimdIsa::kNone;
#ifdef LC0_HAS_AVX512_FP32
  if (simd_isa == SimdIsa::kAvx512 && CpuSupportsAvx512Fp32()) {
    active_isa = SimdIsa::kAvx512;
  }
#endif
#ifdef LC0_HAS_AVX2_FP32
  if (active_isa == SimdIsa::kNone && simd_isa == SimdIsa::kAvx2 &&
      CpuSupportsAvx2Fp32()) {
    active_isa = SimdIsa::kAvx2;
  }
#endif
  (void)simd_isa;

  auto run = [&](size_t b0, size_t b1, size_t) {
    const size_t count = b1 - b0;
    const float* src = input + b0 * kSquares * channels;
    float* dst = output + b0 * channels * kSquares;
#ifdef LC0_HAS_AVX512_FP32
    if (active_isa == SimdIsa::kAvx512) {
      NhwcToNchwAvx512(count, channels, src, dst);
      return;
    }
#endif
#ifdef LC0_HAS_AVX2_FP32
    if (active_isa == SimdIsa::kAvx2) {
      NhwcToNchwAvx2(count, channels, src, dst);
      return;
    }
#endif
    (void)active_isa;
    NhwcToNchwScalar(count, channels, src, dst);
  };
  if (pool && pool->num_threads() > 1 && batch_size >= 4) {
    pool->ParallelFor(batch_size, 2, run);
  } else {
    run(0, batch_size, 0);
  }
}

void RunGemmFp32(size_t rows, size_t outputs, size_t inputs, const float* input,
                 const float* weights_transposed, const float* biases,
                 ActivationFunction activation, float* output,
                 BlasThreadPool* pool, SimdIsa simd_isa) {
  const size_t work = rows * outputs * inputs;
  auto dispatch = [&](size_t row_begin, size_t row_end, size_t col_begin,
                      size_t col_end) {
#ifdef LC0_HAS_AVX512_FP32
    if (simd_isa == SimdIsa::kAvx512) {
      GemmFp32Avx512(row_begin, row_end, col_begin, col_end, outputs, inputs,
                     input, weights_transposed, biases, activation, output);
      return;
    }
#endif
#ifdef LC0_HAS_AVX2_FP32
    if (simd_isa == SimdIsa::kAvx2) {
      GemmFp32Avx2(row_begin, row_end, col_begin, col_end, outputs, inputs,
                   input, weights_transposed, biases, activation, output);
      return;
    }
#endif
    GemmFp32Scalar(row_begin, row_end, col_begin, col_end, outputs, inputs,
                   input, weights_transposed, biases, activation, output);
  };

  if (rows == 0 || outputs == 0) return;
  if (!pool || pool->num_threads() <= 1 || work < 65536) {
    dispatch(0, rows, 0, outputs);
    return;
  }
  const size_t threads = static_cast<size_t>(pool->num_threads());
  const size_t col_tile = (simd_isa == SimdIsa::kAvx512) ? 32 : 16;
  const size_t row_tile = (simd_isa == SimdIsa::kAvx512) ? 8 : 4;
  if (rows >= threads * row_tile) {
    pool->ParallelFor(rows, row_tile,
                      [&](size_t r0, size_t r1, size_t /*tid*/) {
                        dispatch(r0, r1, 0, outputs);
                      });
  } else if (outputs >= col_tile * 2) {
    const size_t col_blocks = (outputs + col_tile - 1) / col_tile;
    pool->ParallelFor(
        col_blocks, 1,
        [&](size_t col_block_begin, size_t col_block_end, size_t /*tid*/) {
          const size_t c0 = col_block_begin * col_tile;
          const size_t c1 = std::min(outputs, col_block_end * col_tile);
          dispatch(0, rows, c0, c1);
        });
  } else if (rows >= 2) {
    pool->ParallelFor(rows, 1, [&](size_t r0, size_t r1, size_t /*tid*/) {
      dispatch(r0, r1, 0, outputs);
    });
  } else {
    dispatch(0, rows, 0, outputs);
  }
}

void RunPolicyQkMatmul(size_t batch_size, size_t policy_d_model, float scaling,
                       const float* q_all, const float* k_all,
                       float* logits_all, size_t logits_stride,
                       BlasThreadPool* pool, SimdIsa simd_isa) {
  auto run_slice = [&](size_t b0, size_t b1, size_t /*tid*/) {
    for (size_t batch = b0; batch < b1; ++batch) {
      const float* q_board = q_all + batch * kSquares * policy_d_model;
      const float* k_board = k_all + batch * kSquares * policy_d_model;
      float* logits_board = logits_all + batch * logits_stride;
#ifdef LC0_HAS_AVX512_FP32
      if (simd_isa == SimdIsa::kAvx512) {
        PolicyQkMatmulAvx512(policy_d_model, scaling, q_board, k_board,
                             logits_board);
        continue;
      }
#endif
#ifdef LC0_HAS_AVX2_FP32
      if (simd_isa == SimdIsa::kAvx2) {
        PolicyQkMatmulAvx2(policy_d_model, scaling, q_board, k_board,
                           logits_board);
        continue;
      }
#endif
      (void)simd_isa;
      PolicyQkMatmulScalar(policy_d_model, scaling, q_board, k_board,
                           logits_board);
    }
  };

  if (pool && pool->num_threads() > 1 && batch_size >= 2) {
    pool->ParallelFor(batch_size, 1, run_slice);
  } else {
    run_slice(0, batch_size, 0);
  }
}

void RunLayerNorm2DWithSkip(size_t rows, size_t channels, float* data,
                            float alpha, const float* skip, const float* gammas,
                            const float* betas, float epsilon,
                            BlasThreadPool* pool, SimdIsa simd_isa) {
  auto run_slice = [&](size_t r0, size_t r1, size_t /*tid*/) {
    const size_t count = r1 - r0;
    float* data_slice = data + r0 * channels;
    const float* skip_slice = skip ? (skip + r0 * channels) : nullptr;
#ifdef LC0_HAS_AVX512_FP32
    if (simd_isa == SimdIsa::kAvx512) {
      LayerNorm2DWithSkipAvx512(count, channels, data_slice, alpha, skip_slice,
                                gammas, betas, epsilon);
      return;
    }
#endif
#ifdef LC0_HAS_AVX2_FP32
    if (simd_isa == SimdIsa::kAvx2) {
      LayerNorm2DWithSkipAvx2(count, channels, data_slice, alpha, skip_slice,
                              gammas, betas, epsilon);
      return;
    }
#endif
    (void)simd_isa;
    LayerNorm2DWithSkipConnection(count, channels, data_slice, alpha,
                                  skip_slice, gammas, betas, epsilon);
  };

  if (pool && pool->num_threads() > 1 && rows >= 32 &&
      simd_isa != SimdIsa::kNone) {
    pool->ParallelFor(rows, 16, run_slice);
  } else {
    run_slice(0, rows, 0);
  }
}

}  // namespace blas_backend
}  // namespace lczero
