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

#pragma once

#include <cstddef>
#include <cstdint>

#include "neural/backends/blas/int8/int8_helpers.h"
#include "neural/backends/blas/int8/int8_vnni_kernels.h"

namespace lczero {
namespace blas_backend {

// Pure helper used by host detection and unit tests.
// Used by int8_vnni_test.cc.
bool IsAvx512VnniSupportedForCaps(bool cpu_has_avx512_vnni,
                                  bool compiled_avx512_vnni);

// Packs row-major int8 weights [outputs][inputs] into VNNI panel layout:
// [ceil(outputs / nr)][ceil(inputs / 4)][nr][4], zero-padded on N and K tails.
void PackGemmWeights(const int8_t* source, size_t outputs, size_t inputs,
                     size_t nr, AlignedBuffer<int8_t>& destination);

// Packs OIHW 3x3 int8 weights [outputs][input_channels][9] into direct-conv
// VNNI layout: [ceil(outputs / nr)][9 taps][ceil(input_channels / 4)][nr][4].
void PackConv3x3Weights(const int8_t* source, size_t outputs,
                        size_t input_channels, size_t nr,
                        AlignedBuffer<int8_t>& destination);

// Per-thread owned scratch buffers for direct 9-tap NHWC convolutions.
struct Conv3x3ThreadScratch {
  AlignedBuffer<uint8_t> pad1;           // 10 * 10 * padded_channels
  AlignedBuffer<float> conv2_output;     // 64 * channels
  AlignedBuffer<uint8_t> pad2;           // 10 * 10 * padded_channels
  AlignedBuffer<float> avg_pool;         // channels
  AlignedBuffer<float> se_fc1;           // se_fc_outputs
  AlignedBuffer<float> se_fc2;           // 2 * channels
  AlignedBuffer<float> nhwc_board;       // 64 * input_channels
  AlignedBuffer<float> board_scales;     // output_channels (dynamic conv)
  AlignedBuffer<int32_t> board_zp_corr;  // output_channels (dynamic conv)
};

}  // namespace blas_backend
}  // namespace lczero
