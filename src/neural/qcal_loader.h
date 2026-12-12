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

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "proto/net.pb.h"

namespace lczero {

class OptionsDict;
using WeightsFile = pblczero::Net;

enum class QcalTag : uint16_t {
  kActParams = 0x0001,
  kWeightScales = 0x0002,
  kBiasDelta = 0x0003,
  kSmoothS = 0x0004,
  kTieFix = 0x0005,
  kWeightRoundBits = 0x0006,
  // Reserved for Tiers 2-4.
  kActLut256 = 0x0010,
  kOutlierIdx = 0x0020,
  kW4Codebook = 0x0030,
  kW4Packed = 0x0031,
  kHeadRefit = 0x0040,
  kLogitCalib = 0x0041,
};

// QCALv2 per-section flags.
constexpr uint16_t kFlagDynamicAct = 0x0001u;
constexpr uint16_t kFlagSq109 = 0x0002u;
constexpr uint16_t kFlagLnSmooth = 0x0004u;
constexpr uint16_t kFlagWinogradF2 = 0x0008u;
// QCALv2 tiers_mask bits.
constexpr uint32_t kTierFullInt8 = 0x10u;
constexpr uint32_t kTierHeadRefit = 0x20u;
constexpr uint32_t kTierOptimalRounding = 0x40u;
constexpr uint32_t kTierWinogradF2 = 0x80u;

struct QcalTieFix {
  uint32_t flat_idx = 0;
  int8_t delta = 0;
};

struct QcalSection {
  uint16_t tag = 0;
  uint8_t site_kind = 0;
  uint8_t sub_op = 0;
  uint16_t block_idx = 0;
  uint16_t flags = 0;
  uint32_t elem_count = 0;
  std::string data;
};

struct QcalSidecar {
  uint32_t format_version = 0;
  std::string source_proto_sha256;
  std::string source_file_sha256;
  std::string arch;
  std::string recipe_id;
  uint32_t tiers_mask = 0;
  uint32_t site_count = 0;
  uint32_t section_count = 0;
  uint32_t payload_bytes = 0;
  uint32_t payload_crc32 = 0;
  std::string calib_summary;
  std::vector<QcalSection> sections;
};

struct QcalApplyStats {
  size_t sites_applied = 0;
  size_t layers_quantized = 0;
  size_t tie_fixes_applied = 0;
  double elapsed_ms = 0.0;
};

// Computes lowercase 64-char SHA-256 hex digest of raw bytes.
std::string ComputeSha256Hex(std::string_view data);

// Computes IEEE 802.3 CRC-32 of raw bytes (matches zlib.crc32).
uint32_t ComputeCrc32(std::string_view data);

// Parses and validates a QCALv1/QCALv2 buffer (header, alignment, payload
// CRC32, TLV framing). Throws Exception on malformed input.
QcalSidecar ParseQcalBuffer(std::string_view buffer);

// Reads and parses a QCALv1/QCALv2 file from disk. Throws Exception on I/O or
// format errors.
QcalSidecar LoadQcalFile(const std::string& path);

// Returns true if any residual or encoder layer in weights is already
// INT8-encoded.
bool WeightsHaveAnyInt8Layer(const pblczero::Weights& weights);

// Validates source_proto_sha256 and applies Tier 1 W8A8 calibration (BN fold,
// SmoothQuant fold, per-channel INT8 weight quantization, FBC bias deltas,
// optional tie-fixes or round-bits, and Int8Calibration sites) atomically to
// `weights`. Supports QCALv1 (format_version=1) and QCALv2 (format_version=2,
// tiers 0x01/0x10/0x20/0x40). Throws Exception on hash mismatch or invalid
// calibration dimensions/values.
QcalApplyStats ApplyQcalToWeights(const QcalSidecar& sidecar,
                                  std::string_view expected_proto_sha256,
                                  WeightsFile* weights);

// Resolves `--backend-opts=qcal=<path|none>` or automatic sibling
// `<weights_path>.qcal` and applies it to `weights` if present.
// - Explicit `qcal=none`: disables auto-discovery and returns false.
// - Explicit `qcal=<path>`: hard-errors (throws Exception) on missing file,
//   malformed format, hash mismatch, or already-INT8 weights.
// - Auto-discovered sibling `<weights_path>.qcal`: warns and returns false
//   (safe fallback) on malformed format, hash mismatch, or already-INT8
//   weights.
bool MaybeApplyQcalSidecar(WeightsFile* weights,
                           const std::string& resolved_weights_path,
                           std::string_view proto_sha256,
                           const OptionsDict* backend_options);

}  // namespace lczero
