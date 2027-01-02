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

#include "neural/backends/blas/int8/int8_helpers.h"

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

bool DetectAvx512Vnni() {
#if defined(_M_X64) || defined(__x86_64__)
  const CpuIdRegs leaf0 = QueryCpuId(0, 0);
  if (leaf0.eax < 7) return false;
  const CpuIdRegs leaf1 = QueryCpuId(1, 0);
  // OSXSAVE (ECX bit 27) and AVX (ECX bit 28) are required to read XCR0.
  const bool has_osxsave = (leaf1.ecx & (1u << 27)) != 0;
  const bool has_avx = (leaf1.ecx & (1u << 28)) != 0;
  if (!has_osxsave || !has_avx) return false;

  const uint64_t xcr0 = ReadXcr0();
  // XMM + YMM + opmask + ZMM upper halves (bits 1, 2, 5, 6, 7).
  const bool os_supports_zmm = (xcr0 & 0xE6u) == 0xE6u;
  if (!os_supports_zmm) return false;

  const CpuIdRegs leaf7 = QueryCpuId(7, 0);
  const bool has_avx512f = (leaf7.ebx & (1u << 16)) != 0;
  const bool has_avx512dq = (leaf7.ebx & (1u << 17)) != 0;
  const bool has_avx512bw = (leaf7.ebx & (1u << 30)) != 0;
  const bool has_avx512vl = (leaf7.ebx & (1u << 31)) != 0;
  const bool has_avx512vnni = (leaf7.ecx & (1u << 11)) != 0;
  return has_avx512f && has_avx512dq && has_avx512bw && has_avx512vl &&
         has_avx512vnni;
#else
  return false;
#endif
}

// std::atomic::wait and notify_all require __cpp_lib_atomic_wait (GCC 11+).
// Older standard libraries poll instead: kernel jobs follow each other within
// microseconds during a batch and a sleep can last a whole timer tick, so a
// worker yields briefly before sleeping.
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

void NchwToNhwcSlice(size_t batch_count, size_t channels, const float* input,
                     float* output) {
  for (size_t batch = 0; batch < batch_count; ++batch) {
    const float* src = input + batch * channels * kSquares;
    float* dst = output + batch * kSquares * channels;
    for (size_t square = 0; square < kSquares; ++square) {
      for (size_t channel = 0; channel < channels; ++channel) {
        dst[square * channels + channel] = src[channel * kSquares + square];
      }
    }
  }
}

void NhwcToNchwSlice(size_t batch_count, size_t channels, const float* input,
                     float* output) {
  for (size_t batch = 0; batch < batch_count; ++batch) {
    const float* src = input + batch * kSquares * channels;
    float* dst = output + batch * channels * kSquares;
    for (size_t channel = 0; channel < channels; ++channel) {
      for (size_t square = 0; square < kSquares; ++square) {
        dst[channel * kSquares + square] = src[square * channels + channel];
      }
    }
  }
}

}  // namespace

bool CpuHasAvx512Vnni() {
  static const bool supported = DetectAvx512Vnni();
  return supported;
}

bool CpuSupportsAvx512Vnni() {
#ifdef USE_AVX512_VNNI
  return CpuHasAvx512Vnni();
#else
  return false;
#endif
}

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

void NchwToNhwcLayout(size_t batch_size, size_t channels, const float* input,
                      float* output, BlasThreadPool* pool) {
  auto run_slice = [&](size_t batch_begin, size_t batch_end, size_t /*tid*/) {
    NchwToNhwcSlice(batch_end - batch_begin, channels,
                    input + batch_begin * channels * kSquares,
                    output + batch_begin * kSquares * channels);
  };
  if (pool && pool->num_threads() > 1 && batch_size >= 4) {
    pool->ParallelFor(batch_size, 2, run_slice);
  } else {
    run_slice(0, batch_size, 0);
  }
}

void NhwcToNchwLayout(size_t batch_size, size_t channels, const float* input,
                      float* output, BlasThreadPool* pool) {
  auto run_slice = [&](size_t batch_begin, size_t batch_end, size_t /*tid*/) {
    NhwcToNchwSlice(batch_end - batch_begin, channels,
                    input + batch_begin * kSquares * channels,
                    output + batch_begin * channels * kSquares);
  };
  if (pool && pool->num_threads() > 1 && batch_size >= 4) {
    pool->ParallelFor(batch_size, 2, run_slice);
  } else {
    run_slice(0, batch_size, 0);
  }
}

}  // namespace blas_backend
}  // namespace lczero
