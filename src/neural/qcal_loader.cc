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

#include "neural/qcal_loader.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <sstream>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include "utils/exception.h"
#include "utils/filesystem.h"
#include "utils/logging.h"
#include "utils/optionsdict.h"
#include "utils/weights_adapter.h"

namespace lczero {
namespace {

constexpr float kBnEpsilon = 1e-5f;
constexpr double kZeroPointTol = 1e-3;
constexpr uint32_t kTier1Mask = 1u;
constexpr uint32_t kTierFullInt8Mask = 0x10u;
constexpr uint32_t kTierHeadRefitMask = 0x20u;
constexpr uint32_t kTierOptimalRoundingMask = 0x40u;
constexpr uint32_t kTierWinogradF2Mask = 0x80u;
constexpr uint32_t kKnownTiersMask = 0xF1u;
constexpr uint16_t kSharedSmolgenBlock = 0xFFFFu;

struct ScopedRoundNearestEven {
  int prev_mode = FE_TONEAREST;
  ScopedRoundNearestEven() : prev_mode(std::fegetround()) {
    std::fesetround(FE_TONEAREST);
  }
  ~ScopedRoundNearestEven() { std::fesetround(prev_mode); }
};

uint32_t ReadU32LE(const uint8_t* p) {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) |
         (static_cast<uint32_t>(p[3]) << 24);
}

uint16_t ReadU16LE(const uint8_t* p) {
  return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

float ReadF32LE(const uint8_t* p) {
  const uint32_t bits = ReadU32LE(p);
  float val = 0.0f;
  std::memcpy(&val, &bits, sizeof(float));
  return val;
}

std::string ToLowerAscii(std::string_view s) {
  std::string out(s);
  for (char& c : out) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return out;
}

bool IsValidHex(std::string_view s, size_t expected_len) {
  if (s.size() != expected_len) return false;
  for (char c : s) {
    if (!std::isxdigit(static_cast<unsigned char>(c))) return false;
  }
  return true;
}

uint32_t ParseU32Strict(std::string_view s, const char* field_name) {
  if (s.empty()) {
    throw Exception(std::string("QCAL header missing ") + field_name);
  }
  uint64_t val = 0;
  for (char c : s) {
    if (c < '0' || c > '9') {
      throw Exception(std::string("QCAL header invalid integer for ") +
                      field_name + ": " + std::string(s));
    }
    val = val * 10 + static_cast<uint64_t>(c - '0');
    if (val > 0xFFFFFFFFull) {
      throw Exception(std::string("QCAL header overflow for ") + field_name);
    }
  }
  return static_cast<uint32_t>(val);
}

uint32_t ParseHexU32Strict(std::string_view s, const char* field_name) {
  if (!IsValidHex(s, 8)) {
    throw Exception(std::string("QCAL header invalid 8-hex value for ") +
                    field_name + ": " + std::string(s));
  }
  uint32_t val = 0;
  for (char c : s) {
    val <<= 4;
    if (c >= '0' && c <= '9') {
      val |= static_cast<uint32_t>(c - '0');
    } else if (c >= 'a' && c <= 'f') {
      val |= static_cast<uint32_t>(c - 'a' + 10);
    } else {
      val |= static_cast<uint32_t>(c - 'A' + 10);
    }
  }
  return val;
}

std::string ReadWholeFile(const std::string& path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) {
    throw Exception("Cannot open QCAL sidecar file: " + path);
  }
  const std::streamsize sz = in.tellg();
  if (sz < 0) {
    throw Exception("Cannot determine size of QCAL sidecar file: " + path);
  }
  in.seekg(0, std::ios::beg);
  std::string out(static_cast<size_t>(sz), '\0');
  if (sz > 0 && !in.read(out.data(), sz)) {
    throw Exception("Failed reading QCAL sidecar file: " + path);
  }
  return out;
}

void SetLayerFloat32(pblczero::Weights::Layer* layer,
                     const std::vector<float>& vals) {
  layer->Clear();
  layer->set_encoding(pblczero::Weights::Layer::FLOAT32);
  layer->set_params(std::string_view(
      reinterpret_cast<const char*>(vals.data()), vals.size() * sizeof(float)));
}

void SetLayerInt8(pblczero::Weights::Layer* layer,
                  const std::vector<int8_t>& w_i8,
                  const std::vector<float>& scales) {
  layer->Clear();
  layer->set_encoding(pblczero::Weights::Layer::INT8);
  layer->set_params(std::string_view(
      reinterpret_cast<const char*>(w_i8.data()), w_i8.size()));
  *layer->mutable_scales() = scales;
}

struct ActParams {
  float r = 0.0f;
  float m = 0.0f;
  uint8_t act_zp = 0;
};

ActParams DecodeActParams(const QcalSection& sec) {
  if (sec.elem_count != 1 || sec.data.size() != 12) {
    throw Exception("QCAL TAG_ACT_PARAMS must have elem_count=1 and 12 bytes");
  }
  const auto* p = reinterpret_cast<const uint8_t*>(sec.data.data());
  ActParams out;
  out.r = ReadF32LE(p);
  out.m = ReadF32LE(p + 4);
  out.act_zp = p[8];
  if (!std::isfinite(out.r) || out.r <= 0.0f || !std::isfinite(out.m)) {
    throw Exception("QCAL TAG_ACT_PARAMS has invalid r/m values");
  }
  const double zp_check =
      128.0 - static_cast<double>(out.m) * static_cast<double>(out.r);
  if (!std::isfinite(zp_check) ||
      std::fabs(zp_check - static_cast<double>(out.act_zp)) > kZeroPointTol) {
    throw Exception("QCAL TAG_ACT_PARAMS r/m/act_zp consistency check failed");
  }
  return out;
}

std::vector<float> DecodeFloatVector(const QcalSection& sec, const char* name) {
  if (sec.data.size() != static_cast<size_t>(sec.elem_count) * sizeof(float)) {
    throw Exception(std::string("QCAL ") + name + " byte_len mismatch");
  }
  std::vector<float> out(sec.elem_count);
  const auto* p = reinterpret_cast<const uint8_t*>(sec.data.data());
  for (uint32_t i = 0; i < sec.elem_count; ++i) {
    out[i] = ReadF32LE(p + static_cast<size_t>(i) * 4);
    if (!std::isfinite(out[i])) {
      throw Exception(std::string("QCAL ") + name + " contains non-finite float");
    }
  }
  return out;
}

std::vector<QcalTieFix> DecodeTieFixes(const QcalSection& sec) {
  if (sec.data.size() != static_cast<size_t>(sec.elem_count) * 8) {
    throw Exception("QCAL TAG_TIE_FIX byte_len mismatch");
  }
  std::vector<QcalTieFix> out(sec.elem_count);
  const auto* p = reinterpret_cast<const uint8_t*>(sec.data.data());
  for (uint32_t i = 0; i < sec.elem_count; ++i) {
    out[i].flat_idx = ReadU32LE(p + static_cast<size_t>(i) * 8);
    out[i].delta = static_cast<int8_t>(p[static_cast<size_t>(i) * 8 + 4]);
  }
  return out;
}

std::vector<int8_t> QuantizePerRowInt8(const std::vector<float>& w,
                                       const std::vector<float>& scales,
                                       const std::vector<QcalTieFix>* tie_fixes,
                                       size_t* tie_fixes_applied,
                                       const char* layer_name) {
  if (scales.empty()) {
    throw Exception(std::string("QCAL empty w_scales for ") + layer_name);
  }
  const size_t n_out = scales.size();
  if (w.empty() || w.size() % n_out != 0) {
    throw Exception(std::string("QCAL weight/scale size mismatch for ") +
                    layer_name);
  }
  const size_t row_len = w.size() / n_out;
  for (float s : scales) {
    if (!std::isfinite(s) || s <= 0.0f) {
      throw Exception(std::string("QCAL non-positive w_scale for ") +
                      layer_name);
    }
  }

  std::vector<int8_t> out(w.size());
  for (size_t o = 0; o < n_out; ++o) {
    const float sc = scales[o];
    const size_t base = o * row_len;
    for (size_t k = 0; k < row_len; ++k) {
      const float q = std::nearbyint(w[base + k] / sc);
      const float clamped = std::clamp(q, -127.0f, 127.0f);
      out[base + k] = static_cast<int8_t>(clamped);
    }
  }

  if (tie_fixes != nullptr) {
    for (const auto& tf : *tie_fixes) {
      if (tf.flat_idx >= out.size()) {
        throw Exception(std::string("QCAL TAG_TIE_FIX index out of range for ") +
                        layer_name);
      }
      const int v = static_cast<int>(out[tf.flat_idx]) +
                    static_cast<int>(tf.delta);
      out[tf.flat_idx] = static_cast<int8_t>(std::clamp(v, -127, 127));
      ++(*tie_fixes_applied);
    }
  }
  return out;
}

void AddInt8Site(pblczero::Weights::Int8Calibration* cal, uint32_t block,
                 pblczero::Weights::Int8Site::Kind kind, size_t in_channels,
                 const ActParams& act) {
  auto* site = cal->add_site();
  site->set_block(block);
  site->set_kind(kind);
  SetLayerFloat32(site->mutable_r(), std::vector<float>(in_channels, act.r));
  SetLayerFloat32(site->mutable_m(), std::vector<float>(in_channels, act.m));
}

// Reproduces BaseWeights::ConvBlock BN folding verbatim (matches leela2onnx).
void FoldConvBlockBatchNorm(const pblczero::Weights::ConvBlock& block,
                            std::vector<float>* weights_out,
                            std::vector<float>* biases_out) {
  *weights_out = LayerAdapter(block.weights()).as_vector();
  *biases_out = LayerAdapter(block.biases()).as_vector();
  std::vector<float> bn_gammas = LayerAdapter(block.bn_gammas()).as_vector();
  std::vector<float> bn_betas = LayerAdapter(block.bn_betas()).as_vector();
  std::vector<float> bn_means = LayerAdapter(block.bn_means()).as_vector();
  std::vector<float> bn_stddivs = LayerAdapter(block.bn_stddivs()).as_vector();

  if (weights_out->empty()) return;
  if (bn_betas.empty()) {
    bn_betas.assign(bn_means.size(), 0.0f);
    bn_gammas.assign(bn_means.size(), 1.0f);
  }
  if (biases_out->empty()) {
    biases_out->assign(bn_means.size(), 0.0f);
  }
  if (!bn_means.empty()) {
    if (bn_stddivs.size() != bn_means.size() ||
        bn_gammas.size() != bn_means.size() ||
        bn_betas.size() != bn_means.size() ||
        biases_out->size() != bn_means.size()) {
      throw Exception("QCAL ConvBlock BatchNorm channel dimension mismatch");
    }
    for (size_t i = 0; i < bn_stddivs.size(); ++i) {
      bn_gammas[i] *= 1.0f / std::sqrt(bn_stddivs[i] + kBnEpsilon);
      bn_means[i] -= (*biases_out)[i];
    }
    const size_t outputs = biases_out->size();
    const size_t inputs = weights_out->size() / outputs;
    for (size_t o = 0; o < outputs; ++o) {
      for (size_t c = 0; c < inputs; ++c) {
        (*weights_out)[o * inputs + c] *= bn_gammas[o];
      }
      (*biases_out)[o] = -bn_gammas[o] * bn_means[o] + bn_betas[o];
    }
  }
}

using SectionKey = std::tuple<uint16_t, uint8_t, uint8_t, uint16_t>;

struct PreparedConv {
  std::vector<int8_t> w_i8;
  std::vector<float> w_scales;
  std::vector<float> biases;
  size_t in_channels = 0;
  ActParams act;
};

struct PreparedMatrix {
  std::vector<int8_t> w_i8;
  std::vector<float> w_scales;
  std::vector<float> biases;
  size_t in_channels = 0;
};

struct PreparedEncoder {
  PreparedMatrix q;
  PreparedMatrix k;
  PreparedMatrix v;
  PreparedMatrix dense;
  PreparedMatrix ffn1;
  PreparedMatrix ffn2;
  ActParams attn_in_act;
  ActParams attn_out_act;
  ActParams ffn_in_act;
  ActParams ffn_mid_act;
};

}  // namespace

std::string ComputeSha256Hex(std::string_view data) {
  static constexpr std::array<uint32_t, 64> kK = {
      0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu,
      0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u,
      0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u,
      0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
      0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u,
      0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
      0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu,
      0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
      0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u,
      0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u, 0x1e376c08u,
      0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu,
      0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
      0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

  auto rotr = [](uint32_t x, uint32_t n) -> uint32_t {
    return (x >> n) | (x << (32u - n));
  };

  std::array<uint32_t, 8> h = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u,
                               0xa54ff53au, 0x510e527fu, 0x9b05688cu,
                               0x1f83d9abu, 0x5be0cd19u};

  auto process_block = [&](const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
      w[i] = (static_cast<uint32_t>(block[i * 4]) << 24) |
             (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
             (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
             static_cast<uint32_t>(block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
      const uint32_t s0 =
          rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      const uint32_t s1 =
          rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
    uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; ++i) {
      const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      const uint32_t ch = (e & f) ^ ((~e) & g);
      const uint32_t temp1 = hh + S1 + ch + kK[i] + w[i];
      const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      const uint32_t temp2 = S0 + maj;
      hh = g;
      g = f;
      f = e;
      e = d + temp1;
      d = c;
      c = b;
      b = a;
      a = temp1 + temp2;
    }
    h[0] += a;
    h[1] += b;
    h[2] += c;
    h[3] += d;
    h[4] += e;
    h[5] += f;
    h[6] += g;
    h[7] += hh;
  };

  const auto* ptr = reinterpret_cast<const uint8_t*>(data.data());
  const size_t len = data.size();
  size_t offset = 0;
  while (offset + 64 <= len) {
    process_block(ptr + offset);
    offset += 64;
  }

  uint8_t tail[128] = {};
  const size_t rem = len - offset;
  if (rem > 0) std::memcpy(tail, ptr + offset, rem);
  tail[rem] = 0x80u;
  const size_t total_tail = (rem < 56) ? 64 : 128;
  const uint64_t bit_len = static_cast<uint64_t>(len) * 8ull;
  for (int i = 0; i < 8; ++i) {
    tail[total_tail - 1 - i] = static_cast<uint8_t>((bit_len >> (i * 8)) & 0xFF);
  }
  process_block(tail);
  if (total_tail == 128) process_block(tail + 64);

  static constexpr char kHex[] = "0123456789abcdef";
  std::string hex(64, '0');
  for (int i = 0; i < 8; ++i) {
    for (int j = 0; j < 8; ++j) {
      hex[i * 8 + j] = kHex[(h[i] >> ((7 - j) * 4)) & 0xFu];
    }
  }
  return hex;
}

uint32_t ComputeCrc32(std::string_view data) {
  static const std::array<uint32_t, 256> kTable = [] {
    std::array<uint32_t, 256> t{};
    for (uint32_t i = 0; i < 256; ++i) {
      uint32_t c = i;
      for (int k = 0; k < 8; ++k) {
        c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
      }
      t[i] = c;
    }
    return t;
  }();

  uint32_t crc = 0xFFFFFFFFu;
  for (unsigned char b : data) {
    crc = kTable[(crc ^ b) & 0xFFu] ^ (crc >> 8);
  }
  return crc ^ 0xFFFFFFFFu;
}

QcalSidecar ParseQcalBuffer(std::string_view buffer) {
  if (buffer.size() < 12) {
    throw Exception("QCAL sidecar too small");
  }

  QcalSidecar sc;
  size_t pos = 0;
  bool saw_magic = false;
  std::string magic_seen;
  bool saw_separator = false;
  bool has_format_version = false;
  bool has_tiers_mask = false;
  bool has_site_count = false;
  bool has_section_count = false;
  bool has_payload_bytes = false;
  bool has_payload_crc32 = false;

  while (pos < buffer.size()) {
    const size_t nl = buffer.find('\n', pos);
    if (nl == std::string_view::npos) {
      throw Exception("QCAL header missing terminator '---'");
    }
    std::string_view line = buffer.substr(pos, nl - pos);
    pos = nl + 1;
    if (!line.empty() && line.back() == '\r') {
      line.remove_suffix(1);
    }

    if (!saw_magic) {
      if (line != "QCALv1" && line != "QCALv2") {
        throw Exception("QCAL invalid magic banner (expected QCALv1/QCALv2)");
      }
      magic_seen = std::string(line);
      saw_magic = true;
      continue;
    }

    if (line == "---") {
      saw_separator = true;
      break;
    }
    if (line.empty()) continue;

    const size_t eq = line.find('=');
    if (eq == std::string_view::npos) {
      throw Exception("QCAL malformed header line: " + std::string(line));
    }
    const std::string_view key = line.substr(0, eq);
    const std::string_view val = line.substr(eq + 1);

    if (key == "format_version") {
      sc.format_version = ParseU32Strict(val, "format_version");
      has_format_version = true;
    } else if (key == "source_proto_sha256") {
      if (!IsValidHex(val, 64)) {
        throw Exception("QCAL invalid source_proto_sha256");
      }
      sc.source_proto_sha256 = ToLowerAscii(val);
    } else if (key == "source_file_sha256") {
      if (!val.empty() && !IsValidHex(val, 64)) {
        throw Exception("QCAL invalid source_file_sha256");
      }
      sc.source_file_sha256 = ToLowerAscii(val);
    } else if (key == "arch") {
      sc.arch = std::string(val);
    } else if (key == "recipe_id") {
      sc.recipe_id = std::string(val);
    } else if (key == "tiers_mask") {
      sc.tiers_mask = ParseU32Strict(val, "tiers_mask");
      has_tiers_mask = true;
    } else if (key == "site_count") {
      sc.site_count = ParseU32Strict(val, "site_count");
      has_site_count = true;
    } else if (key == "section_count") {
      sc.section_count = ParseU32Strict(val, "section_count");
      has_section_count = true;
    } else if (key == "payload_bytes") {
      sc.payload_bytes = ParseU32Strict(val, "payload_bytes");
      has_payload_bytes = true;
    } else if (key == "payload_crc32") {
      sc.payload_crc32 = ParseHexU32Strict(val, "payload_crc32");
      has_payload_crc32 = true;
    } else if (key == "calib_summary") {
      sc.calib_summary = std::string(val);
    }
    // Unknown header keys are ignored for forward compatibility.
  }

  if (!saw_separator) {
    throw Exception("QCAL header missing '---' separator");
  }
  if (magic_seen == "QCALv1") {
    if (!has_format_version || sc.format_version != 1u) {
      throw Exception("QCAL unsupported format_version (expected 1 for QCALv1)");
    }
  } else if (magic_seen == "QCALv2") {
    if (!has_format_version || sc.format_version != 2u) {
      throw Exception("QCAL unsupported format_version (expected 2 for QCALv2)");
    }
  } else {
    throw Exception("QCAL header missing magic banner");
  }
  if (sc.source_proto_sha256.empty()) {
    throw Exception("QCAL header missing source_proto_sha256");
  }
  if (sc.arch != "resnet" && sc.arch != "transformer") {
    throw Exception("QCAL header invalid arch: " + sc.arch);
  }
  if (!has_tiers_mask || !has_site_count || !has_section_count ||
      !has_payload_bytes || !has_payload_crc32) {
    throw Exception("QCAL header missing required numeric metadata fields");
  }

  const size_t payload_offset = (pos + 7u) & ~size_t{7u};
  if (payload_offset > buffer.size()) {
    throw Exception("QCAL file truncated in header alignment padding");
  }
  for (size_t i = pos; i < payload_offset; ++i) {
    if (buffer[i] != '\0') {
      throw Exception("QCAL non-zero header alignment padding byte");
    }
  }

  const size_t remaining = buffer.size() - payload_offset;
  if (remaining != static_cast<size_t>(sc.payload_bytes)) {
    throw Exception("QCAL payload_bytes mismatch: header=" +
                    std::to_string(sc.payload_bytes) +
                    " actual=" + std::to_string(remaining));
  }

  const std::string_view payload = buffer.substr(payload_offset, remaining);
  const uint32_t actual_crc = ComputeCrc32(payload);
  if (actual_crc != sc.payload_crc32) {
    throw Exception("QCAL payload CRC32 mismatch");
  }

  if (sc.section_count > payload.size() / 16) {
    throw Exception("QCAL section_count (" +
                    std::to_string(sc.section_count) +
                    ") exceeds payload capacity (" +
                    std::to_string(payload.size() / 16) + ")");
  }
  sc.sections.reserve(sc.section_count);
  size_t off = 0;
  for (uint32_t i = 0; i < sc.section_count; ++i) {
    if (off + 16 > payload.size()) {
      throw Exception("QCAL truncated section header at index " +
                      std::to_string(i));
    }
    const auto* h = reinterpret_cast<const uint8_t*>(payload.data() + off);
    QcalSection sec;
    sec.tag = ReadU16LE(h + 0);
    sec.site_kind = h[2];
    sec.sub_op = h[3];
    sec.block_idx = ReadU16LE(h + 4);
    sec.flags = ReadU16LE(h + 6);
    sec.elem_count = ReadU32LE(h + 8);
    const uint32_t byte_len = ReadU32LE(h + 12);
    off += 16;

    if (byte_len > payload.size() - off) {
      throw Exception("QCAL truncated section data at index " +
                      std::to_string(i));
    }
    sec.data.assign(payload.data() + off, byte_len);
    off += byte_len;

    const size_t aligned_off = (off + 7u) & ~size_t{7u};
    if (aligned_off > payload.size()) {
      throw Exception("QCAL truncated section alignment padding at index " +
                      std::to_string(i));
    }
    for (size_t p = off; p < aligned_off; ++p) {
      if (payload[p] != '\0') {
        throw Exception("QCAL non-zero section alignment padding byte");
      }
    }
    off = aligned_off;
    sc.sections.push_back(std::move(sec));
  }

  if (off != payload.size()) {
    throw Exception("QCAL trailing unconsumed bytes in payload");
  }
  return sc;
}

QcalSidecar LoadQcalFile(const std::string& path) {
  return ParseQcalBuffer(ReadWholeFile(path));
}

bool LayerIsInt8(const pblczero::Weights::Layer& l) {
  return l.encoding() == pblczero::Weights::Layer::INT8;
}

bool WeightsHaveAnyInt8Layer(const pblczero::Weights& weights) {
  for (const auto& res : weights.residual()) {
    if (LayerIsInt8(res.conv1().weights()) ||
        LayerIsInt8(res.conv2().weights())) {
      return true;
    }
  }
  if (LayerIsInt8(weights.input().weights()) ||
      LayerIsInt8(weights.policy1().weights()) ||
      LayerIsInt8(weights.policy().weights()) ||
      LayerIsInt8(weights.value().weights()) ||
      LayerIsInt8(weights.moves_left().weights()) ||
      LayerIsInt8(weights.smolgen_w()) || LayerIsInt8(weights.ip_emb_w()) ||
      LayerIsInt8(weights.ip_emb_ffn().dense1_w()) ||
      LayerIsInt8(weights.ip_emb_ffn().dense2_w()) ||
      LayerIsInt8(weights.ip_pol_w()) || LayerIsInt8(weights.ip2_pol_w()) ||
      LayerIsInt8(weights.ip3_pol_w()) || LayerIsInt8(weights.ip4_pol_w()) ||
      LayerIsInt8(weights.ip_val_w()) || LayerIsInt8(weights.ip1_val_w()) ||
      LayerIsInt8(weights.ip2_val_w()) || LayerIsInt8(weights.ip_mov_w()) ||
      LayerIsInt8(weights.ip1_mov_w()) || LayerIsInt8(weights.ip2_mov_w())) {
    return true;
  }
  for (const auto& enc : weights.encoder()) {
    if (LayerIsInt8(enc.mha().q_w()) || LayerIsInt8(enc.mha().k_w()) ||
        LayerIsInt8(enc.mha().v_w()) ||
        LayerIsInt8(enc.mha().dense_w()) ||
        LayerIsInt8(enc.ffn().dense1_w()) ||
        LayerIsInt8(enc.ffn().dense2_w()) ||
        LayerIsInt8(enc.mha().smolgen().compress()) ||
        LayerIsInt8(enc.mha().smolgen().dense1_w()) ||
        LayerIsInt8(enc.mha().smolgen().dense2_w())) {
      return true;
    }
  }
  if (weights.has_policy_heads()) {
    const auto& ph = weights.policy_heads();
    auto head_has = [](const pblczero::Weights::PolicyHead& h) {
      return LayerIsInt8(h.ip_pol_w()) || LayerIsInt8(h.ip2_pol_w()) ||
             LayerIsInt8(h.ip3_pol_w()) || LayerIsInt8(h.ip4_pol_w()) ||
             LayerIsInt8(h.policy1().weights()) ||
             LayerIsInt8(h.policy().weights());
    };
    if (head_has(ph.vanilla())) return true;
    if (ph.has_optimistic_st() && head_has(ph.optimistic_st())) return true;
    if (ph.has_soft() && head_has(ph.soft())) return true;
    if (ph.has_opponent() && head_has(ph.opponent())) return true;
    if (LayerIsInt8(ph.ip_pol_w())) return true;
  }
  if (weights.has_value_heads()) {
    const auto& vh = weights.value_heads();
    auto v_has = [](const pblczero::Weights::ValueHead& v) {
      return LayerIsInt8(v.value().weights()) || LayerIsInt8(v.ip_val_w()) ||
             LayerIsInt8(v.ip1_val_w()) || LayerIsInt8(v.ip2_val_w());
    };
    if (v_has(vh.winner())) return true;
    if (vh.has_q() && v_has(vh.q())) return true;
    if (vh.has_st() && v_has(vh.st())) return true;
  }
  return false;
}

// QCALv2 helpers (inserted before ApplyQcalToWeights).
std::vector<uint8_t> DecodeRoundBits(const QcalSection& sec) {
  const size_t n = sec.elem_count;
  const size_t need_bytes = (n + 7u) / 8u;
  if (sec.data.size() < need_bytes) {
    throw Exception("QCAL TAG_W_ROUND_BITS byte_len too small");
  }
  if (sec.data.size() > need_bytes) {
    // Allow exact packed size only; trailing bytes would indicate corruption.
    // Emitter writes exactly ceil(N/8) bytes.
    throw Exception("QCAL TAG_W_ROUND_BITS byte_len mismatch");
  }
  std::vector<uint8_t> bits(n);
  const auto* p = reinterpret_cast<const uint8_t*>(sec.data.data());
  for (size_t i = 0; i < n; ++i) {
    bits[i] = static_cast<uint8_t>((p[i / 8u] >> (i % 8u)) & 1u);
  }
  return bits;
}
std::vector<int8_t> QuantizeWithRoundBits(const std::vector<float>& w,
                                          const std::vector<float>& scales,
                                          const std::vector<uint8_t>& bits,
                                          const char* layer_name) {
  if (scales.empty()) {
    throw Exception(std::string("QCAL empty w_scales for ") + layer_name);
  }
  const size_t n_out = scales.size();
  if (w.empty() || w.size() % n_out != 0) {
    throw Exception(std::string("QCAL weight/scale size mismatch for ") +
                    layer_name);
  }
  if (bits.size() != w.size()) {
    throw Exception(std::string("QCAL round-bits size mismatch for ") +
                    layer_name);
  }
  for (float s : scales) {
    if (!std::isfinite(s) || s <= 0.0f) {
      throw Exception(std::string("QCAL non-positive w_scale for ") +
                      layer_name);
    }
  }
  const size_t row_len = w.size() / n_out;
  std::vector<int8_t> out(w.size());
  for (size_t o = 0; o < n_out; ++o) {
    const float sc = scales[o];
    const size_t base = o * row_len;
    for (size_t k = 0; k < row_len; ++k) {
      const size_t idx = base + k;
      float z = w[idx] / sc;
      if (z > 127.0f) z = 127.0f;
      if (z < -127.0f) z = -127.0f;
      float f = std::floor(z);
      if (f > 126.0f) f = 126.0f;
      if (f < -127.0f) f = -127.0f;
      int v = static_cast<int>(f) + static_cast<int>(bits[idx]);
      if (v > 127) v = 127;
      if (v < -127) v = -127;
      out[idx] = static_cast<int8_t>(v);
    }
  }
  return out;
}
void ApplySq109Conv(std::vector<float>* w, size_t in_channels,
                    const char* label) {
  if (w->empty()) return;
  if (in_channels <= 109) {
    throw Exception(std::string("QCAL SQ109 in_channels <= 109 for ") + label);
  }
  const size_t n_out = w->size() / (in_channels * 9u);
  if (w->size() != n_out * in_channels * 9u) {
    throw Exception(std::string("QCAL SQ109 conv size mismatch for ") + label);
  }
  const size_t row_len = in_channels * 9u;
  for (size_t o = 0; o < n_out; ++o) {
    float* row = w->data() + o * row_len;
    for (size_t k = 0; k < 9u; ++k) {
      row[109u * 9u + k] *= 100.0f;
      if (!std::isfinite(row[109u * 9u + k])) {
        throw Exception(std::string("QCAL SQ109 produced non-finite for ") +
                        label);
      }
    }
  }
}
void ApplySq109Matmul(std::vector<float>* w, size_t in_channels,
                      const char* label) {
  if (w->empty()) return;
  if (in_channels <= 109) {
    throw Exception(std::string("QCAL SQ109 in_channels <= 109 for ") + label);
  }
  const size_t n_out = w->size() / in_channels;
  if (w->size() != n_out * in_channels) {
    throw Exception(std::string("QCAL SQ109 matmul size mismatch for ") +
                    label);
  }
  for (size_t o = 0; o < n_out; ++o) {
    float& v = (*w)[o * in_channels + 109u];
    v *= 100.0f;
    if (!std::isfinite(v)) {
      throw Exception(std::string("QCAL SQ109 produced non-finite for ") +
                      label);
    }
  }
}
void ApplyFfnSmoothPrecise(std::vector<float>* w1, std::vector<float>* b1,
                           std::vector<float>* w2,
                           const std::vector<float>& s) {
  if (s.empty()) return;
  const size_t dff = s.size();
  if (b1->size() != dff || w1->size() % dff != 0 || w2->empty() ||
      w2->size() % dff != 0) {
    throw Exception("QCAL TAG_SMOOTH_S FFN dimension mismatch");
  }
  const size_t d_in = w1->size() / dff;
  const size_t d_out = w2->size() / dff;
  for (float v : s) {
    if (!std::isfinite(v) || v <= 0.0f) {
      throw Exception("QCAL TAG_SMOOTH_S contains non-positive scale");
    }
  }
  std::vector<float> inv(dff);
  for (size_t c = 0; c < dff; ++c) {
    const double sq = std::sqrt(static_cast<double>(s[c]));
    inv[c] = 1.0f / static_cast<float>(sq);
  }
  for (size_t c = 0; c < dff; ++c) {
    float* row = w1->data() + c * d_in;
    for (size_t k = 0; k < d_in; ++k) row[k] *= inv[c];
    (*b1)[c] *= inv[c];
  }
  for (size_t o = 0; o < d_out; ++o) {
    float* row = w2->data() + o * dff;
    for (size_t c = 0; c < dff; ++c) row[c] *= s[c];
  }
}

void ApplyLnSmooth10(std::vector<float>* gammas, std::vector<float>* betas,
                       std::vector<float>* dense2_w,
                       const std::vector<float>& s) {
  if (s.empty()) return;
  if (gammas->size() != s.size() || betas->size() != s.size()) {
    throw Exception("QCAL LN_SMOOTH kind10 gamma/beta size mismatch");
  }
  if (dense2_w->empty() || dense2_w->size() % s.size() != 0) {
    throw Exception("QCAL LN_SMOOTH kind10 dense2 size mismatch");
  }
  const size_t in_ch = s.size();
  const size_t n_out = dense2_w->size() / in_ch;
  for (size_t j = 0; j < in_ch; ++j) {
    if (!std::isfinite(s[j]) || s[j] <= 0.0f) {
      throw Exception("QCAL LN_SMOOTH contains non-positive scale");
    }
    (*gammas)[j] /= s[j];
    (*betas)[j] /= s[j];
  }
  for (size_t o = 0; o < n_out; ++o) {
    float* row = dense2_w->data() + o * in_ch;
    for (size_t j = 0; j < in_ch; ++j) row[j] *= s[j];
  }
}
void ApplyLnSmooth11Block(std::vector<float>* gammas, std::vector<float>* betas,
                          const std::vector<float>& s256) {
  if (s256.empty()) return;
  if (s256.size() != 256) {
    throw Exception("QCAL LN_SMOOTH kind11 scale must be 256-wide");
  }
  if (gammas->size() != 2048 || betas->size() != 2048) {
    throw Exception("QCAL LN_SMOOTH kind11 gamma/beta must be 2048-wide");
  }
  for (float v : s256) {
    if (!std::isfinite(v) || v <= 0.0f) {
      throw Exception("QCAL LN_SMOOTH contains non-positive scale");
    }
  }
  for (size_t j = 0; j < 2048u; ++j) {
    const float sj = s256[j % 256u];
    (*gammas)[j] /= sj;
    (*betas)[j] /= sj;
  }
}
void ApplyLnSmooth11Shared(std::vector<float>* shared_w,
                           const std::vector<float>& s256) {
  if (s256.empty() || shared_w->empty()) return;
  if (s256.size() != 256) {
    throw Exception("QCAL LN_SMOOTH kind11 scale must be 256-wide");
  }
  if (shared_w->size() % 256 != 0) {
    throw Exception("QCAL LN_SMOOTH shared smolgen_w size mismatch");
  }
  const size_t in_ch = 256u;
  const size_t n_out = shared_w->size() / in_ch;
  for (size_t o = 0; o < n_out; ++o) {
    float* row = shared_w->data() + o * in_ch;
    for (size_t j = 0; j < in_ch; ++j) row[j] *= s256[j];
  }
}
void AddInt8SiteV2(pblczero::Weights::Int8Calibration* cal, uint32_t block,
                   pblczero::Weights::Int8Site::Kind kind, uint32_t flags,
                   size_t in_channels, const ActParams* act,
                   const std::vector<int8_t>* wino_i8 = nullptr,
                   const std::vector<float>* wino_scales = nullptr) {
  auto* site = cal->add_site();
  site->set_block(block);
  site->set_kind(kind);
  if (flags != 0) site->set_flags(flags);
  if (act != nullptr) {
    SetLayerFloat32(site->mutable_r(),
                     std::vector<float>(in_channels, act->r));
    SetLayerFloat32(site->mutable_m(),
                     std::vector<float>(in_channels, act->m));
  }
  if (wino_i8 != nullptr) {
    if (wino_scales == nullptr) {
      throw Exception("QCAL winograd site missing scales");
    }
    SetLayerInt8(site->mutable_winograd_f2_weights(), *wino_i8, *wino_scales);
  }
}

QcalApplyStats ApplyV2Body(const QcalSidecar& sidecar, WeightsFile* weights,
                            const std::map<SectionKey, const QcalSection*>& index,
                            const std::function<const QcalSection*(QcalTag, uint8_t, uint8_t, uint16_t)>& find_sec,
                            const std::function<const QcalSection*(QcalTag, uint8_t, uint8_t, uint16_t, const char*)>& require_sec) {
  QcalApplyStats stats;
  auto* w = weights->mutable_weights();
  const bool is_resnet = (sidecar.arch == "resnet");
  const bool is_transformer = (sidecar.arch == "transformer");
  if (!is_resnet && !is_transformer) {
    throw Exception("QCAL unsupported arch: " + sidecar.arch);
  }
  // Collect SMOOTH_S sections.
  std::map<uint16_t, std::vector<float>> ffn_smooth;
  std::map<uint16_t, std::vector<float>> ln1_smooth;
  std::map<uint16_t, std::vector<float>> ln2_smooth;
  for (const auto& sec : sidecar.sections) {
    if (sec.tag != static_cast<uint16_t>(QcalTag::kSmoothS)) continue;
    if (sec.site_kind == 4 && sec.sub_op == 0) {
      if (sec.flags != 0) {
        throw Exception("QCAL SMOOTH_S kind4 must have flags==0");
      }
      auto v = DecodeFloatVector(sec, "TAG_SMOOTH_S");
      if (ffn_smooth.count(sec.block_idx)) {
        throw Exception("QCAL duplicate SMOOTH_S kind4");
      }
      ffn_smooth[sec.block_idx] = std::move(v);
    } else if (sec.site_kind == 10 && sec.sub_op == 1) {
      if (sec.flags != kFlagLnSmooth) {
        throw Exception("QCAL SMOOTH_S kind10 must have FLAG_LN_SMOOTH");
      }
      auto v = DecodeFloatVector(sec, "TAG_SMOOTH_S");
      if (ln1_smooth.count(sec.block_idx)) {
        throw Exception("QCAL duplicate SMOOTH_S kind10");
      }
      ln1_smooth[sec.block_idx] = std::move(v);
    } else if (sec.site_kind == 11 && sec.sub_op == 2) {
      if (sec.flags != kFlagLnSmooth) {
        throw Exception("QCAL SMOOTH_S kind11 must have FLAG_LN_SMOOTH");
      }
      auto v = DecodeFloatVector(sec, "TAG_SMOOTH_S");
      if (ln2_smooth.count(sec.block_idx)) {
        throw Exception("QCAL duplicate SMOOTH_S kind11");
      }
      ln2_smooth[sec.block_idx] = std::move(v);
    } else {
      throw Exception("QCAL unsupported SMOOTH_S kind/sub/flags");
    }
  }
  // Validate optional HEAD_REFIT / LOGIT_CALIB sections when present.
  for (const auto& sec : sidecar.sections) {
    if (sec.tag == static_cast<uint16_t>(QcalTag::kHeadRefit)) {
      if (sec.site_kind != 0 || sec.block_idx != 0 ||
          (sec.sub_op != 0 && sec.sub_op != 1)) {
        throw Exception("QCAL TAG_HEAD_REFIT must be kind0 sub0/1 block0");
      }
      if (sec.data.size() != static_cast<size_t>(sec.elem_count) * 4u ||
          sec.elem_count == 0) {
        throw Exception("QCAL TAG_HEAD_REFIT byte_len mismatch");
      }
      for (uint32_t i = 0; i < sec.elem_count; ++i) {
        float v = ReadF32LE(
            reinterpret_cast<const uint8_t*>(sec.data.data()) + i * 4u);
        if (!std::isfinite(v)) {
          throw Exception("QCAL TAG_HEAD_REFIT non-finite float");
        }
      }
    } else if (sec.tag == static_cast<uint16_t>(QcalTag::kLogitCalib)) {
      if (sec.site_kind != 0 || sec.sub_op != 0 || sec.block_idx != 0) {
        throw Exception("QCAL TAG_LOGIT_CALIB must be kind0 sub0 block0");
      }
      if (sec.elem_count != 1 || sec.data.size() != 8) {
        throw Exception("QCAL TAG_LOGIT_CALIB must have 8 bytes");
      }
      float a = ReadF32LE(reinterpret_cast<const uint8_t*>(sec.data.data()));
      float b =
          ReadF32LE(reinterpret_cast<const uint8_t*>(sec.data.data()) + 4);
      if (!std::isfinite(a) || !std::isfinite(b)) {
        throw Exception("QCAL TAG_LOGIT_CALIB non-finite float");
      }
    }
  }

  // Helpers for V2 prepare.
  auto decode_w_scales = [&](uint8_t kind, uint8_t sub, uint16_t blk,
                             const char* desc) {
    return DecodeFloatVector(
        *require_sec(QcalTag::kWeightScales, kind, sub, blk, desc),
        "TAG_W_SCALES");
  };
  auto decode_bias_delta_opt = [&](uint8_t kind, uint8_t sub, uint16_t blk,
                                   size_t n) {
    const QcalSection* bd =
        find_sec(QcalTag::kBiasDelta, kind, sub, blk);
    if (bd == nullptr) {
      if (kind == 8 || kind == 11) {
        return std::vector<float>(n, 0.0f);
      }
      throw Exception(std::string("QCAL missing required section TAG_BIAS_DELTA kind=") +
                      std::to_string(kind) + " sub=" + std::to_string(sub) +
                      " block=" + std::to_string(blk));
    }
    auto d = DecodeFloatVector(*bd, "TAG_BIAS_DELTA");
    if (d.size() != n) {
      throw Exception("QCAL bias_delta size mismatch");
    }
    return d;
  };

  // V2 per-site preparation.
  struct V2Prep {
    std::vector<int8_t> w_i8;
    std::vector<float> w_scales;
    std::vector<float> biases;
    size_t in_channels = 0;
    bool dynamic = false;
    ActParams act{};
    uint16_t flags = 0;
    bool has_act = false;
    // Stage 6B: per-point Winograd F(2x2,3x3) dynamic trunk conv. w_i8 holds
    // U_q row-major [16, C_out, C_in] and w_scales holds 16*C_out scales.
    bool winograd_f2 = false;
  };
  std::map<SectionKey, V2Prep> preps;
  std::map<uint16_t, std::vector<float>> ln1_g_new, ln1_b_new, ln2_g_new,
      ln2_b_new;
  std::vector<float> shared_w_prepared;
  std::vector<int8_t> shared_w_i8;
  std::vector<float> shared_w_scales;
  bool shared_w_dynamic = false;
  ActParams shared_w_act{};
  bool shared_w_has_act = false;
  uint16_t shared_w_flags = 0;
  size_t shared_w_in_ch = 0;
  bool has_shared_w = false;

  // TAG_ACT_PARAMS keying audit (Wave 3, Task 1 step 1A):
  //   Q/K (kind 1, sub 1/2/3) share one input tensor, hence one ACT section
  //   with sub_op=0. Attention-policy Q/K (kind 15, sub 1/2) share the policy
  //   encoder output, hence one ACT section with sub_op=0. Promotion
  //   (kind 15, sub 3) reads a different tensor (K slice), hence its own ACT
  //   section with sub_op=3 when static, or FLAG_DYNAMIC_ACT with no ACT when
  //   dynamic. Both paths are handled cleanly below (dynamic omits ACT,
  //   static requires ACT with the mapped sub_op).
  auto get_act_for_site = [&](uint8_t kind, uint8_t sub, uint16_t blk,
                              uint16_t w_flags, size_t in_ch, V2Prep* out) {
    const bool dyn = ((w_flags & kFlagDynamicAct) != 0u);
    out->dynamic = dyn;
    out->flags = w_flags;
    if (dyn) {
      // Dynamic sites must omit ACT.
      uint8_t act_sub = sub;
      if (kind == 1) act_sub = 0;
      if (kind == 15 && (sub == 1 || sub == 2)) act_sub = 0;
      if (find_sec(QcalTag::kActParams, kind, act_sub, blk) != nullptr) {
        throw Exception("QCAL dynamic site must omit TAG_ACT_PARAMS");
      }
      out->has_act = false;
      return;
    }
    uint8_t act_sub = sub;
    if (kind == 1) act_sub = 0;
    if (kind == 15 && (sub == 1 || sub == 2)) act_sub = 0;
    const QcalSection* asec =
        require_sec(QcalTag::kActParams, kind, act_sub, blk, "ACT_PARAMS");
    ActParams ap = DecodeActParams(*asec);
    // Validate in_channels matches scales? in_ch already from scales.
    // Also validate r/m uniform length? DecodeActParams already checks.
    // Derive scale/zp via TryParse logic using in_ch.
    // Reuse TryParseActivationSite-equivalent by constructing temp site?
    // Instead directly use ap.r/m to derive scale/zp with same checks.
    // For V2 we need to ensure zp consistency already checked in Decode.
    // Compute scale/zp for Int8Site creation.
    // Use in_ch to validate? ACT r/m are scalars (elem_count 1), not per-channel.
    // The per-channel check is via w_scales length vs in_ch? Already.
    // Store act.
    (void)in_ch;
    out->act = ap;
    out->has_act = true;
  };

  // Iterate over all W_SCALES sections.
  for (const auto& sec : sidecar.sections) {
    if (sec.tag != static_cast<uint16_t>(QcalTag::kWeightScales)) continue;
    const uint8_t kind = sec.site_kind;
    const uint8_t sub = sec.sub_op;
    const uint16_t blk = sec.block_idx;
    const uint16_t wflags = sec.flags;
    const SectionKey pkey{sec.tag, kind, sub, blk};
    if (preps.count(pkey)) {
      throw Exception("QCAL duplicate W_SCALES section");
    }
    // Decode scales.
    std::vector<float> wscales = DecodeFloatVector(sec, "TAG_W_SCALES");
    if (wscales.empty()) {
      throw Exception("QCAL empty w_scales");
    }
    // Locate source weights/biases (pre-mutation proto).
    // We need arch-aware mapping. Use helper lambdas capturing w.
    // For commit we need mutable pointers; for prepare we need source vectors.
    // Load source FP weights and biases now.
    std::vector<float> fp_w;
    std::vector<float> fp_b;
    bool is_conv = false;
    std::string label = "kind" + std::to_string(kind) + " sub" +
                        std::to_string(sub) + " blk" + std::to_string(blk);
    // Resolve source.
    if (is_transformer) {
      if (kind == 1 && (sub == 1 || sub == 2 || sub == 3)) {
        const auto& enc = w->encoder(blk);
        const auto* lw = (sub == 1 ? &enc.mha().q_w()
                                   : (sub == 2 ? &enc.mha().k_w()
                                              : &enc.mha().v_w()));
        const auto* lb = (sub == 1 ? &enc.mha().q_b()
                                   : (sub == 2 ? &enc.mha().k_b()
                                              : &enc.mha().v_b()));
        fp_w = LayerAdapter(*lw).as_vector();
        fp_b = LayerAdapter(*lb).as_vector();
        is_conv = false;
      } else if (kind == 2 && sub == 0) {
        const auto& enc = w->encoder(blk);
        fp_w = LayerAdapter(enc.mha().dense_w()).as_vector();
        fp_b = LayerAdapter(enc.mha().dense_b()).as_vector();
      } else if (kind == 3 && sub == 0) {
        const auto& enc = w->encoder(blk);
        fp_w = LayerAdapter(enc.ffn().dense1_w()).as_vector();
        fp_b = LayerAdapter(enc.ffn().dense1_b()).as_vector();
        auto it = ffn_smooth.find(blk);
        if (it != ffn_smooth.end()) {
          // Need w2 for joint smooth? For kind3 we need w2 size to validate?
          // Apply only w1/b1 part here; w2 part applied in kind4 prep.
          // To apply correctly we need full smooth: w1*=inv, b1*=inv.
          // Use helper that only touches w1/b1.
          const auto& s = it->second;
          if (fp_b.size() != s.size() ||
              fp_w.size() % s.size() != 0) {
            throw Exception("QCAL FFN smooth dim mismatch kind3");
          }
          const size_t dff = s.size();
          const size_t din = fp_w.size() / dff;
          // NOTE: fp_w layout for FFN dense1 in proto is [out=dff,in=din]?
          // Our generic row-major [out,in] has out=dff rows, each row len din.
          // Smooth scales per out row? Actually FFN smooth scales per dff (out for dense1?).
          // For dense1, out=dff, in=din, s size dff, scaling rows.
          // Validate orientation: fp_w size/dff == din.
          std::vector<float> dummy_w2;
          // Apply w1/b1 scaling only.
          std::vector<float> inv(dff);
          for (size_t c = 0; c < dff; ++c) {
            if (!std::isfinite(s[c]) || s[c] <= 0.0f)
              throw Exception("QCAL bad smooth");
            inv[c] = 1.0f / static_cast<float>(std::sqrt(static_cast<double>(s[c])));
          }
          // fp_w is [dff, din]? Actually for dense1, out=dff, in=din.
          // Our flat is [out,in] row-major: row c len din.
          // Check: fp_w.size()/dff should be din.
          for (size_t c = 0; c < dff; ++c) {
            float* row = fp_w.data() + c * din;
            for (size_t k = 0; k < din; ++k) row[k] *= inv[c];
            fp_b[c] *= inv[c];
          }
        }
      } else if (kind == 4 && sub == 0) {
        const auto& enc = w->encoder(blk);
        fp_w = LayerAdapter(enc.ffn().dense2_w()).as_vector();
        fp_b = LayerAdapter(enc.ffn().dense2_b()).as_vector();
        auto it = ffn_smooth.find(blk);
        if (it != ffn_smooth.end()) {
          const auto& s = it->second;
          if (fp_w.size() % s.size() != 0) {
            throw Exception("QCAL FFN smooth dim mismatch kind4");
          }
          const size_t dff = s.size();
          const size_t dout = fp_w.size() / dff;
          // fp_w [dout,dff] rows dout, cols dff scaled per col.
          for (size_t o = 0; o < dout; ++o) {
            float* row = fp_w.data() + o * dff;
            for (size_t c = 0; c < dff; ++c) row[c] *= s[c];
          }
        }
      } else if (kind == 8 && sub == 0) {
        const auto& enc = w->encoder(blk);
        fp_w = LayerAdapter(enc.mha().smolgen().compress()).as_vector();
        fp_b.clear();
      } else if (kind == 9 && sub == 0) {
        const auto& enc = w->encoder(blk);
        fp_w = LayerAdapter(enc.mha().smolgen().dense1_w()).as_vector();
        fp_b = LayerAdapter(enc.mha().smolgen().dense1_b()).as_vector();
      } else if (kind == 10 && sub == 0) {
        const auto& enc = w->encoder(blk);
        fp_w = LayerAdapter(enc.mha().smolgen().dense2_w()).as_vector();
        fp_b = LayerAdapter(enc.mha().smolgen().dense2_b()).as_vector();
        auto it = ln1_smooth.find(blk);
        if (it != ln1_smooth.end()) {
          const auto& s = it->second;
          if (fp_w.size() % s.size() != 0)
            throw Exception("QCAL LN1 smooth dim mismatch");
          const size_t in_ch = s.size();
          const size_t n_out = fp_w.size() / in_ch;
          for (size_t o = 0; o < n_out; ++o) {
            float* row = fp_w.data() + o * in_ch;
            for (size_t j = 0; j < in_ch; ++j) row[j] *= s[j];
          }
          // Prepare LN updates for commit.
          std::vector<float> g =
              LayerAdapter(enc.mha().smolgen().ln1_gammas()).as_vector();
          std::vector<float> b =
              LayerAdapter(enc.mha().smolgen().ln1_betas()).as_vector();
          if (g.size() != s.size() || b.size() != s.size())
            throw Exception("QCAL LN1 gamma size mismatch");
          for (size_t j = 0; j < s.size(); ++j) {
            g[j] /= s[j];
            b[j] /= s[j];
          }
          ln1_g_new[blk] = std::move(g);
          ln1_b_new[blk] = std::move(b);
        }
      } else if (kind == 11) {
        // Shared smolgen_w. Block must be 0xFFFF (or 0 for compat).
        if (blk != kSharedSmolgenBlock && blk != 0) {
          throw Exception("QCAL kind11 W block must be 0xFFFF");
        }
        fp_w = LayerAdapter(w->smolgen_w()).as_vector();
        fp_b.clear();
        // Apply LN2 global smooth to W once (use first ln2 entry).
        if (!ln2_smooth.empty()) {
          const auto& s = ln2_smooth.begin()->second;
          if (fp_w.size() % s.size() != 0)
            throw Exception("QCAL LN2 shared smooth dim mismatch");
          const size_t in_ch = s.size();
          const size_t n_out = fp_w.size() / in_ch;
          for (size_t o = 0; o < n_out; ++o) {
            float* row = fp_w.data() + o * in_ch;
            for (size_t j = 0; j < in_ch; ++j) row[j] *= s[j];
          }
          // Per-block LN2 updates prepared below after loop.
        }
        // SQ109 never for kind11. No bias.
        // Heads (14/15/16/19/20) load fp_w below in post-fold handling.
      } else if (kind == 14 || kind == 15 || kind == 16 || kind == 19 ||
                 kind == 20) {
        // Defer to post-fold handling below; leave fp_w empty for now.
      } else {
        throw Exception("QCAL unsupported kind/sub for transformer arch");
      }
    } else {
      // resnet
      if (kind == 5 && sub == 0) {
        const auto& res = w->residual(blk);
        FoldConvBlockBatchNorm(res.conv1(), &fp_w, &fp_b);
        is_conv = true;
      } else if (kind == 6 && sub == 0) {
        const auto& res = w->residual(blk);
        FoldConvBlockBatchNorm(res.conv2(), &fp_w, &fp_b);
        is_conv = true;
      } else if (kind == 7 && sub == 0 && blk == 0) {
        FoldConvBlockBatchNorm(w->input(), &fp_w, &fp_b);
        is_conv = true;
        if ((wflags & kFlagSq109) != 0u) {
          size_t in_ch = fp_w.size() / fp_b.size() / 9u;
          ApplySq109Conv(&fp_w, in_ch, label.c_str());
        }
      } else if (kind == 12 && sub == 0 && blk == 0) {
        FoldConvBlockBatchNorm(w->policy1(), &fp_w, &fp_b);
        is_conv = true;
      } else if (kind == 13 && sub == 0 && blk == 0) {
        FoldConvBlockBatchNorm(w->policy(), &fp_w, &fp_b);
        is_conv = true;
      } else if (kind == 14 && sub == 0 && blk == 0) {
        fp_w = LayerAdapter(w->ip_pol_w()).as_vector();
        fp_b = LayerAdapter(w->ip_pol_b()).as_vector();
      } else if (kind == 15 && (sub == 1 || sub == 2) && blk == 0) {
        if (sub == 1) {
          fp_w = LayerAdapter(w->ip2_pol_w()).as_vector();
          fp_b = LayerAdapter(w->ip2_pol_b()).as_vector();
        } else {
          fp_w = LayerAdapter(w->ip3_pol_w()).as_vector();
          fp_b = LayerAdapter(w->ip3_pol_b()).as_vector();
        }
      } else {
        throw Exception("QCAL unsupported kind/sub for resnet arch: kind=" +
                        std::to_string(kind) + " sub=" + std::to_string(sub));
      }
    }

    // Common post-fold handling (SQ109 for kind16, quant, bias, act).
    // SQ109 audit (Wave 3, Task 1 step 1A):
    //   ONNX ip_emb is [in=176, out=256] row-major ([in,out]); the proto flat
    //   is [out=256, in=176] row-major (GetWeghtsConverter {1,0} transpose).
    //   Emitter scales ONNX row 109 (input plane 109, rule50) by x100, which is
    //   the transpose of proto column 109. Scaling proto column 109 here is
    //   therefore bit-exact vs the Python verifier (0 INT8 diffs).
    //   RUNTIME INVARIANT (documented for backend wiring 1B): the stored
    //   INT8 ip_emb weights carry x100 in column 109. The INT8 runtime must
    //   divide input plane 109 by 100.0f before static uint8 quantize, and the
    //   FP32 fallback path must divide the dequantized column 109 back by
    //   100.0f (see BaseWeights ip_emb handling) so rule50>=10 positions never
    //   observe a 100x blowup. Verified explicitly on rule50>=10 FENs.
    // SQ109 for transformer IP_EMB kind16 (not in gate sidecars, but supported).
    if (is_transformer && kind == 16) {
      // fp_w/fp_b were not loaded above for kind16; load here.
      // kind16 sub is 2 in current programs (see manifest), accept any sub.
      fp_w = LayerAdapter(w->ip_emb_w()).as_vector();
      fp_b = LayerAdapter(w->ip_emb_b()).as_vector();
      if ((wflags & kFlagSq109) != 0u) {
        size_t in_ch = fp_w.size() / wscales.size();
        // Proto flat [out=256, in=176]; SQ109 scales input channel 109.
        if (in_ch <= 109) throw Exception("QCAL SQ109 in_ch<=109 kind16");
        const size_t n_out = wscales.size();
        if (fp_w.size() != n_out * in_ch)
          throw Exception("QCAL kind16 size mismatch");
        // Exact transpose of emitter ONNX row-109 scaling.
        for (size_t o = 0; o < n_out; ++o) {
          float& v = fp_w[o * in_ch + 109u];
          v *= 100.0f;
        }
      }
    }
    if (is_transformer && (kind == 14 || kind == 15)) {
      // Heads for transformer (not in gate trunk-only sidecars).
      if (kind == 14) {
        fp_w = LayerAdapter(w->ip_pol_w()).as_vector();
        fp_b = LayerAdapter(w->ip_pol_b()).as_vector();
      } else if (sub == 1) {
        fp_w = LayerAdapter(w->ip2_pol_w()).as_vector();
        fp_b = LayerAdapter(w->ip2_pol_b()).as_vector();
      } else if (sub == 2) {
        fp_w = LayerAdapter(w->ip3_pol_w()).as_vector();
        fp_b = LayerAdapter(w->ip3_pol_b()).as_vector();
      } else if (sub == 3) {
        fp_w = LayerAdapter(w->ip4_pol_w()).as_vector();
        fp_b.assign(wscales.size(), 0.0f);
        // Promo has no bias field; zeros (n_out = wscales.size() = 4).
      } else {
        throw Exception("QCAL bad sub for kind15 transformer");
      }
    }
    if (is_transformer && (kind == 19 || kind == 20)) {
      // Value/MLH heads (not in gate sidecars).
      auto get_head = [&](int head_kind, int s) -> std::pair<std::vector<float>, std::vector<float>> {
        if (head_kind == 19) {
          if (s == 0) return {LayerAdapter(w->ip_val_w()).as_vector(),
                              LayerAdapter(w->ip_val_b()).as_vector()};
          if (s == 1) return {LayerAdapter(w->ip1_val_w()).as_vector(),
                              LayerAdapter(w->ip1_val_b()).as_vector()};
          if (s == 2) return {LayerAdapter(w->ip2_val_w()).as_vector(),
                              LayerAdapter(w->ip2_val_b()).as_vector()};
        } else {
          if (s == 0) return {LayerAdapter(w->ip_mov_w()).as_vector(),
                              LayerAdapter(w->ip_mov_b()).as_vector()};
          if (s == 1) return {LayerAdapter(w->ip1_mov_w()).as_vector(),
                              LayerAdapter(w->ip1_mov_b()).as_vector()};
          if (s == 2) return {LayerAdapter(w->ip2_mov_w()).as_vector(),
                              LayerAdapter(w->ip2_mov_b()).as_vector()};
        }
        throw Exception("QCAL bad sub for value/mlh head");
      };
      auto pr = get_head(kind, sub);
      fp_w = std::move(pr.first);
      fp_b = std::move(pr.second);
    }
    if (is_resnet && (kind == 19 || kind == 20)) {
      if (sub == 0) {
        // Conv heads for resnet.
        if (kind == 19) {
          FoldConvBlockBatchNorm(w->value(), &fp_w, &fp_b);
          is_conv = true;
        } else {
          FoldConvBlockBatchNorm(w->moves_left(), &fp_w, &fp_b);
          is_conv = true;
        }
      } else {
        // Dense heads (ip1_val/mov etc).
        if (kind == 19) {
          fp_w = LayerAdapter(w->ip1_val_w()).as_vector();
          fp_b = LayerAdapter(w->ip1_val_b()).as_vector();
        } else {
          fp_w = LayerAdapter(w->ip1_mov_w()).as_vector();
          fp_b = LayerAdapter(w->ip1_mov_b()).as_vector();
        }
      }
    }
    if (fp_w.empty()) {
      throw Exception("QCAL empty source weights for " + label);
    }
    // Stage 6B: per-point Winograd F(2x2,3x3) dynamic trunk convs.
    // kind 5/6 + FLAG_WINOGRAD_F2 carry 16*C_out scales; U = G W G^T is
    // computed here in double precision from the folded FP32 source weights
    // and quantized per [16*C_out, C_in] row. Spatial weights stay FP32.
    if ((wflags & kFlagWinogradF2) != 0u) {
      if (!is_resnet || (kind != 5 && kind != 6) || sub != 0) {
        throw Exception(
            "QCAL WINOGRAD_F2 only supports resnet kind 5/6 sub 0 for " +
            label);
      }
      if ((wflags & kFlagDynamicAct) == 0u) {
        throw Exception("QCAL WINOGRAD_F2 requires FLAG_DYNAMIC_ACT for " +
                        label);
      }
      if ((sidecar.tiers_mask & kTierWinogradF2) == 0u) {
        throw Exception("QCAL WINOGRAD_F2 site without TIER_WINOGRAD_F2 for " +
                        label);
      }
      if (wscales.empty() || wscales.size() % 16u != 0) {
        throw Exception("QCAL WINOGRAD_F2 w_scales must be 16*C_out for " +
                        label);
      }
      const size_t w_n_out = wscales.size() / 16u;
      if (fp_b.size() != w_n_out) {
        throw Exception("QCAL WINOGRAD_F2 bias/scale count mismatch for " +
                        label);
      }
      if (fp_w.size() != w_n_out * (fp_w.size() / w_n_out) ||
          (fp_w.size() / w_n_out) % 9u != 0) {
        throw Exception("QCAL WINOGRAD_F2 conv size mismatch for " + label);
      }
      const size_t w_in_ch = fp_w.size() / w_n_out / 9u;
      std::vector<float> w_biases = fp_b;
      std::vector<float> w_delta =
          decode_bias_delta_opt(kind, sub, blk, w_n_out);
      for (size_t i = 0; i < w_n_out; ++i) w_biases[i] += w_delta[i];
      // Exact F(2x2,3x3) G (binary-exact fractions, matches Python float64).
      static const double kWinoG[4][3] = {{1.0, 0.0, 0.0},
                                          {0.5, 0.5, 0.5},
                                          {0.5, -0.5, 0.5},
                                          {0.0, 0.0, 1.0}};
      std::vector<double> w_d(fp_w.size());
      for (size_t i = 0; i < fp_w.size(); ++i)
        w_d[i] = static_cast<double>(fp_w[i]);
      std::vector<float> w_u(16u * w_n_out * w_in_ch);
      for (size_t a = 0; a < 4u; ++a) {
        for (size_t b = 0; b < 4u; ++b) {
          const size_t p = a * 4u + b;
          for (size_t o = 0; o < w_n_out; ++o) {
            for (size_t c = 0; c < w_in_ch; ++c) {
              double acc = 0.0;
              for (size_t e = 0; e < 3u; ++e) {
                for (size_t f = 0; f < 3u; ++f) {
                  acc += kWinoG[a][e] *
                         w_d[(o * w_in_ch + c) * 9u + e * 3u + f] *
                         kWinoG[b][f];
                }
              }
              w_u[(p * w_n_out + o) * w_in_ch + c] =
                  static_cast<float>(acc);
            }
          }
        }
      }
      const QcalSection* w_tie_sec =
          find_sec(QcalTag::kTieFix, kind, sub, blk);
      std::vector<QcalTieFix> w_fixes;
      const std::vector<QcalTieFix>* w_fixes_ptr = nullptr;
      if (w_tie_sec != nullptr) {
        w_fixes = DecodeTieFixes(*w_tie_sec);
        w_fixes_ptr = &w_fixes;
      }
      std::vector<int8_t> w_q = QuantizePerRowInt8(
          w_u, wscales, w_fixes_ptr, &stats.tie_fixes_applied, label.c_str());
      V2Prep wprep;
      wprep.w_i8 = std::move(w_q);
      wprep.w_scales = wscales;
      wprep.biases = std::move(w_biases);
      wprep.in_channels = w_in_ch;
      wprep.winograd_f2 = true;
      get_act_for_site(kind, sub, blk, wflags, w_in_ch, &wprep);
      preps[pkey] = std::move(wprep);
      continue;
    }
    if (wscales.size() == 0 || fp_w.size() % wscales.size() != 0) {
      throw Exception("QCAL weight/scale size mismatch for " + label);
    }
    const size_t n_out = wscales.size();
    const size_t row_len = fp_w.size() / n_out;
    size_t in_ch = row_len;
    if (is_conv) {
      if (row_len < 9 || row_len % 9 != 0) {
        throw Exception("QCAL conv row_size not divisible by 9 for " + label);
      }
      in_ch = row_len / 9u;
    }
    // Bias handling.
    std::vector<float> biases = fp_b;
    if (biases.empty() && (kind == 8 || kind == 11 ||
                           (is_transformer && kind == 15 && sub == 3))) {
      biases.assign(n_out, 0.0f);
    }
    if (biases.size() != n_out) {
      throw Exception("QCAL bias/scale count mismatch for " + label);
    }
    std::vector<float> delta = decode_bias_delta_opt(kind, sub, blk, n_out);
    for (size_t i = 0; i < n_out; ++i) biases[i] += delta[i];
    // Quantize.
    const QcalSection* tie_sec =
        find_sec(QcalTag::kTieFix, kind, sub, blk);
    const QcalSection* rb_sec =
        find_sec(QcalTag::kWeightRoundBits, kind, sub, blk);
    std::vector<int8_t> w_i8;
    if (tie_sec != nullptr && rb_sec != nullptr) {
      throw Exception("QCAL both TIE_FIX and W_ROUND_BITS for " + label);
    } else if (rb_sec != nullptr) {
      if ((sidecar.tiers_mask & kTierOptimalRoundingMask) == 0u) {
        throw Exception("QCAL W_ROUND_BITS without OPTIMAL_ROUNDING tier");
      }
      auto bits = DecodeRoundBits(*rb_sec);
      w_i8 = QuantizeWithRoundBits(fp_w, wscales, bits, label.c_str());
      stats.tie_fixes_applied += 0;
    } else {
      std::vector<QcalTieFix> fixes;
      const std::vector<QcalTieFix>* fixes_ptr = nullptr;
      if (tie_sec != nullptr) {
        fixes = DecodeTieFixes(*tie_sec);
        fixes_ptr = &fixes;
      }
      w_i8 = QuantizePerRowInt8(fp_w, wscales, fixes_ptr,
                                &stats.tie_fixes_applied,
                                label.c_str());
    }
    V2Prep prep;
    prep.w_i8 = std::move(w_i8);
    prep.w_scales = wscales;
    prep.biases = std::move(biases);
    prep.in_channels = in_ch;
    get_act_for_site(kind, sub, blk, wflags, in_ch, &prep);
    preps[pkey] = std::move(prep);
    if (kind == 11) {
      has_shared_w = true;
      // Shared W prepared once; store separately for commit convenience.
      const auto& pr = preps[pkey];
      shared_w_i8 = pr.w_i8;
      shared_w_scales = pr.w_scales;
      shared_w_dynamic = pr.dynamic;
      shared_w_act = pr.act;
      shared_w_has_act = pr.has_act;
      shared_w_flags = pr.flags;
      shared_w_in_ch = pr.in_channels;
    }
  }
  // Prepare per-block LN2 updates for transformer (from ln2_smooth).
  if (is_transformer && !ln2_smooth.empty()) {
    for (const auto& kv : ln2_smooth) {
      uint16_t blk = kv.first;
      const auto& s = kv.second;
      if (blk >= w->encoder_size()) {
        throw Exception("QCAL LN2 smooth block out of range");
      }
      const auto& enc = w->encoder(blk);
      std::vector<float> g =
          LayerAdapter(enc.mha().smolgen().ln2_gammas()).as_vector();
      std::vector<float> b =
          LayerAdapter(enc.mha().smolgen().ln2_betas()).as_vector();
      if (g.size() != 2048 || b.size() != 2048 || s.size() != 256) {
        throw Exception("QCAL LN2 smooth size mismatch");
      }
      for (size_t j = 0; j < 2048u; ++j) {
        g[j] /= s[j % 256u];
        b[j] /= s[j % 256u];
      }
      ln2_g_new[blk] = std::move(g);
      ln2_b_new[blk] = std::move(b);
    }
    // Verify all ln2 scales identical (global shared scale).
    if (ln2_smooth.size() > 1) {
      const auto& ref = ln2_smooth.begin()->second;
      for (const auto& kv : ln2_smooth) {
        if (kv.second.size() != ref.size())
          throw Exception("QCAL LN2 smooth size drift");
        float mx = 0.0f;
        for (size_t i = 0; i < ref.size(); ++i)
          mx = std::max(mx, std::fabs(kv.second[i] - ref[i]));
        if (mx > 1e-6f) {
          throw Exception("QCAL LN2 global smooth drift across blocks");
        }
      }
    }
  }

  // Commit atomically.
  auto* cal = w->mutable_int8_calibration();
  cal->Clear();
  cal->set_recipe("qcal:" + sidecar.recipe_id);
  if (!sidecar.source_file_sha256.empty()) {
    cal->set_source(sidecar.source_file_sha256);
  }
  // Helper to write INT8 + bias.
  auto commit_mat = [&](pblczero::Weights::Layer* wl,
                        pblczero::Weights::Layer* bl, const V2Prep& pr) {
    SetLayerInt8(wl, pr.w_i8, pr.w_scales);
    if (bl != nullptr) {
      SetLayerFloat32(bl, pr.biases);
    }
  };
  // Track which (kind,block) sites already added (for shared kinds 1/15/11).
  std::map<std::pair<uint8_t, uint16_t>, bool> site_done;
  auto add_site_once = [&](uint32_t blk,
                           pblczero::Weights::Int8Site::Kind kind,
                           const V2Prep& pr) {
    auto key = std::make_pair(static_cast<uint8_t>(kind),
                              static_cast<uint16_t>(blk));
    if (site_done.count(key)) return;
    site_done[key] = true;
    const ActParams* ap = pr.has_act ? &pr.act : nullptr;
    const std::vector<int8_t>* wi = pr.winograd_f2 ? &pr.w_i8 : nullptr;
    const std::vector<float>* ws = pr.winograd_f2 ? &pr.w_scales : nullptr;
    AddInt8SiteV2(cal, blk, kind, pr.flags, pr.in_channels, ap, wi, ws);
  };

  if (is_transformer) {
    const size_t num_enc = w->encoder_size();
    if (num_enc == 0) {
      throw Exception("QCAL arch=transformer but network has 0 encoders");
    }
    for (size_t b = 0; b < num_enc; ++b) {
      uint16_t blk = static_cast<uint16_t>(b);
      auto* enc = w->mutable_encoder(static_cast<int>(b));
      auto* mha = enc->mutable_mha();
      auto* ffn = enc->mutable_ffn();
      auto* sg = mha->mutable_smolgen();
      // Q/K/V
      for (uint8_t sub = 1; sub <= 3; ++sub) {
        SectionKey k{static_cast<uint16_t>(QcalTag::kWeightScales), 1, sub,
                     blk};
        auto it = preps.find(k);
        if (it == preps.end()) {
          throw Exception("QCAL missing transformer kind1 prep");
        }
        const V2Prep& pr = it->second;
        pblczero::Weights::Layer* wl =
            (sub == 1 ? mha->mutable_q_w()
                      : (sub == 2 ? mha->mutable_k_w() : mha->mutable_v_w()));
        pblczero::Weights::Layer* bl =
            (sub == 1 ? mha->mutable_q_b()
                      : (sub == 2 ? mha->mutable_k_b() : mha->mutable_v_b()));
        commit_mat(wl, bl, pr);
      }
      // Shared ATTN_IN site.
      {
        SectionKey k{static_cast<uint16_t>(QcalTag::kWeightScales), 1, 1, blk};
        add_site_once(
            blk, pblczero::Weights::Int8Site::ATTN_IN, preps[k]);
      }
      // Dense
      {
        SectionKey k{static_cast<uint16_t>(QcalTag::kWeightScales), 2, 0, blk};
        auto it = preps.find(k);
        if (it == preps.end()) throw Exception("QCAL missing kind2 prep");
        commit_mat(mha->mutable_dense_w(), mha->mutable_dense_b(), it->second);
        add_site_once(blk, pblczero::Weights::Int8Site::ATTN_OUT, it->second);
      }
      // FFN
      {
        SectionKey k{static_cast<uint16_t>(QcalTag::kWeightScales), 3, 0, blk};
        auto it = preps.find(k);
        if (it == preps.end()) throw Exception("QCAL missing kind3 prep");
        commit_mat(ffn->mutable_dense1_w(), ffn->mutable_dense1_b(),
                   it->second);
        add_site_once(blk, pblczero::Weights::Int8Site::FFN_IN, it->second);
      }
      {
        SectionKey k{static_cast<uint16_t>(QcalTag::kWeightScales), 4, 0, blk};
        auto it = preps.find(k);
        if (it == preps.end()) throw Exception("QCAL missing kind4 prep");
        commit_mat(ffn->mutable_dense2_w(), ffn->mutable_dense2_b(),
                   it->second);
        add_site_once(blk, pblczero::Weights::Int8Site::FFN_MID, it->second);
      }
      // Smolgen
      {
        SectionKey k{static_cast<uint16_t>(QcalTag::kWeightScales), 8, 0, blk};
        auto it = preps.find(k);
        if (it != preps.end()) {
          SetLayerInt8(sg->mutable_compress(), it->second.w_i8,
                       it->second.w_scales);
          add_site_once(
              blk, pblczero::Weights::Int8Site::SMOLGEN_COMPRESS, it->second);
        }
      }
      {
        SectionKey k{static_cast<uint16_t>(QcalTag::kWeightScales), 9, 0, blk};
        auto it = preps.find(k);
        if (it != preps.end()) {
          commit_mat(sg->mutable_dense1_w(), sg->mutable_dense1_b(),
                     it->second);
          add_site_once(
              blk, pblczero::Weights::Int8Site::SMOLGEN_DENSE1, it->second);
        }
      }
      {
        SectionKey k{static_cast<uint16_t>(QcalTag::kWeightScales), 10, 0, blk};
        auto it = preps.find(k);
        if (it != preps.end()) {
          commit_mat(sg->mutable_dense2_w(), sg->mutable_dense2_b(),
                     it->second);
          add_site_once(
              blk, pblczero::Weights::Int8Site::SMOLGEN_DENSE2, it->second);
        }
      }
      // LN updates.
      auto itg = ln1_g_new.find(blk);
      if (itg != ln1_g_new.end()) {
        SetLayerFloat32(sg->mutable_ln1_gammas(), itg->second);
        SetLayerFloat32(sg->mutable_ln1_betas(), ln1_b_new[blk]);
      }
      auto itg2 = ln2_g_new.find(blk);
      if (itg2 != ln2_g_new.end()) {
        SetLayerFloat32(sg->mutable_ln2_gammas(), itg2->second);
        SetLayerFloat32(sg->mutable_ln2_betas(), ln2_b_new[blk]);
      }
    }
    // Shared smolgen_w once.
    {
      SectionKey k{static_cast<uint16_t>(QcalTag::kWeightScales), 11, 0,
                   kSharedSmolgenBlock};
      auto it = preps.find(k);
      if (it == preps.end()) {
        // Compat: block 0 variant.
        SectionKey k0{static_cast<uint16_t>(QcalTag::kWeightScales), 11, 0, 0};
        it = preps.find(k0);
      }
      if (it != preps.end()) {
        SetLayerInt8(w->mutable_smolgen_w(), it->second.w_i8,
                     it->second.w_scales);
        // Site block 0xFFFF to preserve sharing.
        const ActParams* ap =
            it->second.has_act ? &it->second.act : nullptr;
        // Avoid duplicate if already added.
        if (!site_done.count({11, kSharedSmolgenBlock})) {
          AddInt8SiteV2(cal, kSharedSmolgenBlock,
                         pblczero::Weights::Int8Site::SMOLGEN_GLOBAL,
                         it->second.flags, it->second.in_channels, ap);
          site_done[{11, kSharedSmolgenBlock}] = true;
        }
      }
    }
    // Optional heads for transformer (kinds 14,15,16,19,20) if present.
    for (const auto& kv : preps) {
      uint8_t kind = std::get<1>(kv.first);
      uint8_t sub = std::get<2>(kv.first);
      uint16_t blk = std::get<3>(kv.first);
      const V2Prep& pr = kv.second;
      if (kind == 14 && blk == 0 && sub == 0) {
        commit_mat(w->mutable_ip_pol_w(), w->mutable_ip_pol_b(), pr);
        add_site_once(blk,
                       pblczero::Weights::Int8Site::ATTN_POL_EMB, pr);
      } else if (kind == 15 && blk == 0) {
        if (sub == 1) {
          commit_mat(w->mutable_ip2_pol_w(), w->mutable_ip2_pol_b(), pr);
        } else if (sub == 2) {
          commit_mat(w->mutable_ip3_pol_w(), w->mutable_ip3_pol_b(), pr);
        } else if (sub == 3) {
          SetLayerInt8(w->mutable_ip4_pol_w(), pr.w_i8, pr.w_scales);
        } else {
          throw Exception("QCAL bad sub kind15");
        }
        // One site for QK (sub1/2 share input, sub0 ACT) with promo (sub3)
        // merged when flags agree. Q/K share one input tensor; promotion
        // reads a different tensor (K slice) so static promo would need its
        // own ACT (sub 3). Dynamic promo (FLAG_DYNAMIC_ACT, no ACT, as in
        // the Task-1 reference where all three subs are dynamic) merges
        // cleanly. Mixed static/dynamic or mismatched static ACTs are
        // rejected below to avoid silent loss of the promo scale.
        if (!site_done.count({15, 0})) {
          // Validate all kind15 blk0 preps share the same dynamic flag.
          bool ref_dyn = pr.dynamic;
          uint16_t ref_flags_dyn = (pr.flags & kFlagDynamicAct);
          for (const auto& kv2 : preps) {
            if (std::get<1>(kv2.first) == 15 && std::get<3>(kv2.first) == 0) {
              if (kv2.second.dynamic != ref_dyn) {
                throw Exception(
                    "QCAL kind15 mixed static/dynamic across subs (QK vs "
                    "promo); per-sub sites required");
              }
              if ((kv2.second.flags & kFlagDynamicAct) != ref_flags_dyn) {
                throw Exception("QCAL kind15 flag mismatch across subs");
              }
            }
          }
          add_site_once(0, pblczero::Weights::Int8Site::ATTN_POL_QK, pr);
        }
      } else if (kind == 16) {
        commit_mat(w->mutable_ip_emb_w(), w->mutable_ip_emb_b(), pr);
        add_site_once(blk, pblczero::Weights::Int8Site::IP_EMB, pr);
      } else if (kind == 19 || kind == 20) {
        // Value/MLH heads: each sub reads a different tensor
        // (embed -> dense1 -> dense2), so each sub gets its own site with
        // block=sub to preserve per-layer ACT/flags (static subs have
        // distinct scales, dynamic subs carry FLAG_DYNAMIC_ACT).
        pblczero::Weights::Layer* wl = nullptr;
        pblczero::Weights::Layer* bl = nullptr;
        if (kind == 19) {
          if (sub == 0) {
            wl = w->mutable_ip_val_w();
            bl = w->mutable_ip_val_b();
          } else if (sub == 1) {
            wl = w->mutable_ip1_val_w();
            bl = w->mutable_ip1_val_b();
          } else if (sub == 2) {
            wl = w->mutable_ip2_val_w();
            bl = w->mutable_ip2_val_b();
          }
        } else {
          if (sub == 0) {
            wl = w->mutable_ip_mov_w();
            bl = w->mutable_ip_mov_b();
          } else if (sub == 1) {
            wl = w->mutable_ip1_mov_w();
            bl = w->mutable_ip1_mov_b();
          } else if (sub == 2) {
            wl = w->mutable_ip2_mov_w();
            bl = w->mutable_ip2_mov_b();
          }
        }
        if (wl == nullptr) throw Exception("QCAL bad head sub");
        commit_mat(wl, bl, pr);
        // Per-sub site (block=sub) to avoid merging distinct ACTs.
        uint16_t site_blk = sub;
        uint8_t kb = kind;
        // Use (kind, sub+100) as dedup key to avoid colliding with resnet
        // block0 sites; site.block itself carries sub for Index routing.
        if (!site_done.count({kb, static_cast<uint16_t>(100 + sub)})) {
          auto sk = (kind == 19
                         ? pblczero::Weights::Int8Site::VALUE_HEAD
                         : pblczero::Weights::Int8Site::MLH_HEAD);
          add_site_once(site_blk, sk, pr);
          site_done[{kb, static_cast<uint16_t>(100 + sub)}] = true;
        }
      }
    }
    stats.sites_applied = sidecar.site_count;
    stats.layers_quantized = preps.size();
  } else {
    // resnet
    const size_t num_res = w->residual_size();
    if (num_res == 0) {
      throw Exception("QCAL arch=resnet but network has 0 residual blocks");
    }
    for (size_t b = 0; b < num_res; ++b) {
      uint16_t blk = static_cast<uint16_t>(b);
      auto* res = w->mutable_residual(static_cast<int>(b));
      SectionKey k1{static_cast<uint16_t>(QcalTag::kWeightScales), 5, 0, blk};
      SectionKey k2{static_cast<uint16_t>(QcalTag::kWeightScales), 6, 0, blk};
      auto it1 = preps.find(k1);
      auto it2 = preps.find(k2);
      if (it1 == preps.end() || it2 == preps.end()) {
        throw Exception("QCAL missing resnet trunk prep");
      }
      auto apply_cb = [](pblczero::Weights::ConvBlock* dst, const V2Prep& pr) {
        dst->Clear();
        SetLayerInt8(dst->mutable_weights(), pr.w_i8, pr.w_scales);
        SetLayerFloat32(dst->mutable_biases(), pr.biases);
      };
      // Stage 6B: Winograd sites keep FP32 spatial weights (graceful
      // fallback for backends without Winograd F2); only biases (with FBC
      // delta) are updated. U_q + scales ride on the Int8Site record.
      auto apply_cb_wino = [](pblczero::Weights::ConvBlock* dst,
                              const V2Prep& pr) {
        SetLayerFloat32(dst->mutable_biases(), pr.biases);
      };
      if (it1->second.winograd_f2) {
        apply_cb_wino(res->mutable_conv1(), it1->second);
      } else {
        apply_cb(res->mutable_conv1(), it1->second);
      }
      if (it2->second.winograd_f2) {
        apply_cb_wino(res->mutable_conv2(), it2->second);
      } else {
        apply_cb(res->mutable_conv2(), it2->second);
      }
      add_site_once(blk, pblczero::Weights::Int8Site::RESIDUAL_CONV1,
                    it1->second);
      add_site_once(blk, pblczero::Weights::Int8Site::RESIDUAL_CONV2,
                    it2->second);
    }
    // Input / policy / value / moves_left convs + matmul heads.
    for (const auto& kv : preps) {
      uint8_t kind = std::get<1>(kv.first);
      uint8_t sub = std::get<2>(kv.first);
      uint16_t blk = std::get<3>(kv.first);
      const V2Prep& pr = kv.second;
      if (kind == 5 || kind == 6) continue;  // already committed
      if (kind == 7 && sub == 0 && blk == 0) {
        auto* cb = w->mutable_input();
        cb->Clear();
        SetLayerInt8(cb->mutable_weights(), pr.w_i8, pr.w_scales);
        SetLayerFloat32(cb->mutable_biases(), pr.biases);
        add_site_once(blk, pblczero::Weights::Int8Site::INPUT_CONV, pr);
      } else if (kind == 12 && sub == 0 && blk == 0) {
        auto* cb = w->mutable_policy1();
        cb->Clear();
        SetLayerInt8(cb->mutable_weights(), pr.w_i8, pr.w_scales);
        SetLayerFloat32(cb->mutable_biases(), pr.biases);
        add_site_once(blk, pblczero::Weights::Int8Site::POLICY_CONV1, pr);
      } else if (kind == 13 && sub == 0 && blk == 0) {
        auto* cb = w->mutable_policy();
        cb->Clear();
        SetLayerInt8(cb->mutable_weights(), pr.w_i8, pr.w_scales);
        SetLayerFloat32(cb->mutable_biases(), pr.biases);
        add_site_once(blk, pblczero::Weights::Int8Site::POLICY_CONV2, pr);
      } else if (kind == 14 && sub == 0 && blk == 0) {
        commit_mat(w->mutable_ip_pol_w(), w->mutable_ip_pol_b(), pr);
        add_site_once(blk, pblczero::Weights::Int8Site::ATTN_POL_EMB, pr);
      } else if (kind == 15 && blk == 0) {
        if (sub == 1) {
          commit_mat(w->mutable_ip2_pol_w(), w->mutable_ip2_pol_b(), pr);
        } else if (sub == 2) {
          commit_mat(w->mutable_ip3_pol_w(), w->mutable_ip3_pol_b(), pr);
        } else {
          throw Exception("QCAL bad sub kind15 resnet");
        }
        if (!site_done.count({15, 0})) {
          add_site_once(0, pblczero::Weights::Int8Site::ATTN_POL_QK, pr);
        }
      } else if (kind == 19 || kind == 20) {
        if (sub == 0) {
          auto* cb = (kind == 19 ? w->mutable_value() : w->mutable_moves_left());
          // Only treat as conv if row_len divisible by 9; otherwise matmul path below.
          // Our prep already validated; commit as conv.
          cb->Clear();
          SetLayerInt8(cb->mutable_weights(), pr.w_i8, pr.w_scales);
          SetLayerFloat32(cb->mutable_biases(), pr.biases);
          auto sk = (kind == 19
                         ? pblczero::Weights::Int8Site::VALUE_HEAD
                         : pblczero::Weights::Int8Site::MLH_HEAD);
          // Per-sub site (block=sub) to preserve per-layer ACT/flags.
          if (!site_done.count({kind, static_cast<uint16_t>(100 + sub)})) {
            add_site_once(sub, sk, pr);
            site_done[{kind, static_cast<uint16_t>(100 + sub)}] = true;
          }
        } else {
          pblczero::Weights::Layer* wl = nullptr;
          pblczero::Weights::Layer* bl = nullptr;
          if (kind == 19) {
            wl = w->mutable_ip1_val_w();
            bl = w->mutable_ip1_val_b();
          } else {
            wl = w->mutable_ip1_mov_w();
            bl = w->mutable_ip1_mov_b();
          }
          commit_mat(wl, bl, pr);
          auto sk = (kind == 19
                         ? pblczero::Weights::Int8Site::VALUE_HEAD
                         : pblczero::Weights::Int8Site::MLH_HEAD);
          if (!site_done.count({kind, static_cast<uint16_t>(100 + sub)})) {
            add_site_once(sub, sk, pr);
            site_done[{kind, static_cast<uint16_t>(100 + sub)}] = true;
          }
        }
      } else if (kind == 11 || kind == 8 || kind == 9 || kind == 10 ||
                 kind == 1 || kind == 2 || kind == 3 || kind == 4) {
        throw Exception("QCAL transformer kind in resnet arch");
      }
    }
    stats.sites_applied = sidecar.site_count;
    stats.layers_quantized = preps.size();
  }
  return stats;
}


QcalApplyStats ApplyQcalToWeights(const QcalSidecar& sidecar,
                                  std::string_view expected_proto_sha256,
                                  WeightsFile* weights) {
  if (weights == nullptr || !weights->has_weights()) {
    throw Exception("QCAL cannot apply to empty WeightsFile");
  }
  if (!IsValidHex(expected_proto_sha256, 64)) {
    throw Exception("QCAL expected_proto_sha256 is invalid");
  }
  const std::string expected_lower = ToLowerAscii(expected_proto_sha256);
  if (sidecar.source_proto_sha256 != expected_lower) {
    throw Exception("QCAL source_proto_sha256 mismatch (sidecar=" +
                    sidecar.source_proto_sha256.substr(0, 12) +
                    "... net=" + expected_lower.substr(0, 12) + "...)");
  }
  if (sidecar.format_version == 2u) {
    if ((sidecar.tiers_mask & (kTier1Mask | kTierWinogradF2)) == 0u) {
      throw Exception("QCAL sidecar does not contain Tier 1 W8A8 data");
    }
    if ((sidecar.tiers_mask & ~kKnownTiersMask) != 0u) {
      throw Exception("QCAL sidecar requires unsupported tiers_mask=" +
                      std::to_string(sidecar.tiers_mask));
    }
    const auto t0 = std::chrono::steady_clock::now();
    ScopedRoundNearestEven round_guard;
    std::map<SectionKey, const QcalSection*> index2;
    for (const auto& sec : sidecar.sections) {
      const SectionKey key{sec.tag, sec.site_kind, sec.sub_op, sec.block_idx};
      if (!index2.emplace(key, &sec).second) {
        throw Exception(
            "QCAL duplicate TLV section for tag/site/sub_op/block");
      }
    }
    auto find_sec2 = [&](QcalTag tag, uint8_t kind, uint8_t sub_op,
                         uint16_t block) -> const QcalSection* {
      const auto it =
          index2.find({static_cast<uint16_t>(tag), kind, sub_op, block});
      return it == index2.end() ? nullptr : it->second;
    };
    std::function<const QcalSection*(QcalTag, uint8_t, uint8_t, uint16_t)>
        find_fn = find_sec2;
    auto require_sec2 = [&](QcalTag tag, uint8_t kind, uint8_t sub_op,
                            uint16_t block,
                            const char* desc) -> const QcalSection* {
      const auto* sec = find_sec2(tag, kind, sub_op, block);
      if (sec == nullptr) {
        throw Exception(std::string("QCAL missing required section ") + desc +
                        " at block " + std::to_string(block));
      }
      return sec;
    };
    std::function<const QcalSection*(QcalTag, uint8_t, uint8_t, uint16_t,
                                     const char*)>
        require_fn = require_sec2;
    QcalApplyStats st = ApplyV2Body(sidecar, weights, index2, find_fn,
                                    require_fn);
    const auto t1 = std::chrono::steady_clock::now();
    st.elapsed_ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count();
    return st;
  }
  if ((sidecar.tiers_mask & kTier1Mask) == 0u) {
    throw Exception("QCAL sidecar does not contain Tier 1 W8A8 data");
  }
  if ((sidecar.tiers_mask & ~kTier1Mask) != 0u) {
    throw Exception("QCAL sidecar requires unsupported tiers_mask=" +
                    std::to_string(sidecar.tiers_mask));
  }

  const auto t0 = std::chrono::steady_clock::now();
  ScopedRoundNearestEven round_guard;

  // Index all sections by (tag, site_kind, sub_op, block_idx).
  std::map<SectionKey, const QcalSection*> index;
  for (const auto& sec : sidecar.sections) {
    const SectionKey key{sec.tag, sec.site_kind, sec.sub_op, sec.block_idx};
    if (!index.emplace(key, &sec).second) {
      throw Exception("QCAL duplicate TLV section for tag/site/sub_op/block");
    }
  }

  auto find_sec = [&](QcalTag tag, uint8_t kind, uint8_t sub_op,
                      uint16_t block) -> const QcalSection* {
    const auto it =
        index.find({static_cast<uint16_t>(tag), kind, sub_op, block});
    return it == index.end() ? nullptr : it->second;
  };
  auto require_sec = [&](QcalTag tag, uint8_t kind, uint8_t sub_op,
                         uint16_t block,
                         const char* desc) -> const QcalSection* {
    const auto* sec = find_sec(tag, kind, sub_op, block);
    if (sec == nullptr) {
      throw Exception(std::string("QCAL missing required section ") + desc +
                      " at block " + std::to_string(block));
    }
    return sec;
  };

  QcalApplyStats stats;
  auto* w = weights->mutable_weights();

  if (sidecar.arch == "resnet") {
    const size_t num_res = w->residual_size();
    if (num_res == 0) {
      throw Exception("QCAL arch=resnet but network has 0 residual blocks");
    }

    // Prepare and validate all blocks before mutating `weights`.
    std::vector<std::pair<PreparedConv, PreparedConv>> prepared(num_res);
    auto prepare_conv = [&](const pblczero::Weights::ConvBlock& cb,
                            uint8_t site_kind, uint16_t blk,
                            const char* label) -> PreparedConv {
      PreparedConv pc;
      pc.act = DecodeActParams(
          *require_sec(QcalTag::kActParams, site_kind, 0, blk, "ACT_PARAMS"));
      pc.w_scales = DecodeFloatVector(
          *require_sec(QcalTag::kWeightScales, site_kind, 0, blk, "W_SCALES"),
          "TAG_W_SCALES");

      std::vector<float> fp_w;
      FoldConvBlockBatchNorm(cb, &fp_w, &pc.biases);
      if (pc.biases.size() != pc.w_scales.size()) {
        throw Exception(std::string("QCAL bias/scale count mismatch on ") +
                        label);
      }
      if (const auto* bd =
              find_sec(QcalTag::kBiasDelta, site_kind, 0, blk)) {
        const auto delta = DecodeFloatVector(*bd, "TAG_BIAS_DELTA");
        if (delta.size() != pc.biases.size()) {
          throw Exception(std::string("QCAL bias_delta size mismatch on ") +
                          label);
        }
        for (size_t i = 0; i < pc.biases.size(); ++i) {
          pc.biases[i] += delta[i];
        }
      }

      const size_t row_size = fp_w.size() / pc.w_scales.size();
      if (row_size < 9 || row_size % 9 != 0) {
        throw Exception(std::string("QCAL conv row_size not divisible by 9 on ") +
                        label);
      }
      pc.in_channels = row_size / 9;

      std::vector<QcalTieFix> fixes;
      const std::vector<QcalTieFix>* fixes_ptr = nullptr;
      if (const auto* tf = find_sec(QcalTag::kTieFix, site_kind, 0, blk)) {
        fixes = DecodeTieFixes(*tf);
        fixes_ptr = &fixes;
      }
      pc.w_i8 = QuantizePerRowInt8(fp_w, pc.w_scales, fixes_ptr,
                                   &stats.tie_fixes_applied, label);
      return pc;
    };

    for (size_t b = 0; b < num_res; ++b) {
      const auto& res = w->residual(b);
      prepared[b].first = prepare_conv(
          res.conv1(),
          static_cast<uint8_t>(pblczero::Weights::Int8Site::RESIDUAL_CONV1),
          static_cast<uint16_t>(b), "residual.conv1");
      prepared[b].second = prepare_conv(
          res.conv2(),
          static_cast<uint8_t>(pblczero::Weights::Int8Site::RESIDUAL_CONV2),
          static_cast<uint16_t>(b), "residual.conv2");
    }

    // Commit atomically to WeightsFile.
    auto* cal = w->mutable_int8_calibration();
    cal->Clear();
    cal->set_recipe("qcal:" + sidecar.recipe_id);
    if (!sidecar.source_file_sha256.empty()) {
      cal->set_source(sidecar.source_file_sha256);
    }
    for (size_t b = 0; b < num_res; ++b) {
      auto* res = w->mutable_residual(b);
      auto apply_cb = [](pblczero::Weights::ConvBlock* dst,
                         const PreparedConv& pc) {
        dst->Clear();
        SetLayerInt8(dst->mutable_weights(), pc.w_i8, pc.w_scales);
        SetLayerFloat32(dst->mutable_biases(), pc.biases);
      };
      apply_cb(res->mutable_conv1(), prepared[b].first);
      apply_cb(res->mutable_conv2(), prepared[b].second);
      AddInt8Site(cal, static_cast<uint32_t>(b),
                  pblczero::Weights::Int8Site::RESIDUAL_CONV1,
                  prepared[b].first.in_channels, prepared[b].first.act);
      AddInt8Site(cal, static_cast<uint32_t>(b),
                  pblczero::Weights::Int8Site::RESIDUAL_CONV2,
                  prepared[b].second.in_channels, prepared[b].second.act);
    }
    stats.sites_applied = num_res * 2;
    stats.layers_quantized = num_res * 2;
  } else if (sidecar.arch == "transformer") {
    const size_t num_enc = w->encoder_size();
    if (num_enc == 0) {
      throw Exception("QCAL arch=transformer but network has 0 encoders");
    }

    std::vector<PreparedEncoder> prepared(num_enc);
    auto prepare_mat = [&](std::vector<float> fp_w, std::vector<float> fp_b,
                           uint8_t site_kind, uint8_t sub_op, uint16_t blk,
                           const char* label) -> PreparedMatrix {
      PreparedMatrix pm;
      pm.w_scales = DecodeFloatVector(
          *require_sec(QcalTag::kWeightScales, site_kind, sub_op, blk,
                       "W_SCALES"),
          "TAG_W_SCALES");
      pm.biases = std::move(fp_b);
      if (pm.biases.size() != pm.w_scales.size()) {
        throw Exception(std::string("QCAL bias/scale count mismatch on ") +
                        label);
      }
      if (const auto* bd =
              find_sec(QcalTag::kBiasDelta, site_kind, sub_op, blk)) {
        const auto delta = DecodeFloatVector(*bd, "TAG_BIAS_DELTA");
        if (delta.size() != pm.biases.size()) {
          throw Exception(std::string("QCAL bias_delta size mismatch on ") +
                          label);
        }
        for (size_t i = 0; i < pm.biases.size(); ++i) {
          pm.biases[i] += delta[i];
        }
      }
      if (fp_w.empty() || fp_w.size() % pm.w_scales.size() != 0) {
        throw Exception(std::string("QCAL matmul weight/scale mismatch on ") +
                        label);
      }
      const size_t n_out = pm.w_scales.size();
      pm.in_channels = fp_w.size() / n_out;

      std::vector<QcalTieFix> fixes;
      const std::vector<QcalTieFix>* fixes_ptr = nullptr;
      if (const auto* tf =
              find_sec(QcalTag::kTieFix, site_kind, sub_op, blk)) {
        fixes = DecodeTieFixes(*tf);
        fixes_ptr = &fixes;
      }
      pm.w_i8 = QuantizePerRowInt8(fp_w, pm.w_scales, fixes_ptr,
                                   &stats.tie_fixes_applied, label);
      return pm;
    };

    constexpr uint8_t kAttnIn =
        static_cast<uint8_t>(pblczero::Weights::Int8Site::ATTN_IN);
    constexpr uint8_t kAttnOut =
        static_cast<uint8_t>(pblczero::Weights::Int8Site::ATTN_OUT);
    constexpr uint8_t kFfnIn =
        static_cast<uint8_t>(pblczero::Weights::Int8Site::FFN_IN);
    constexpr uint8_t kFfnMid =
        static_cast<uint8_t>(pblczero::Weights::Int8Site::FFN_MID);

    for (size_t b = 0; b < num_enc; ++b) {
      const uint16_t blk = static_cast<uint16_t>(b);
      const auto& enc = w->encoder(b);
      PreparedEncoder& pe = prepared[b];

      pe.attn_in_act = DecodeActParams(
          *require_sec(QcalTag::kActParams, kAttnIn, 0, blk, "ATTN_IN ACT"));
      pe.attn_out_act = DecodeActParams(
          *require_sec(QcalTag::kActParams, kAttnOut, 0, blk, "ATTN_OUT ACT"));
      pe.ffn_in_act = DecodeActParams(
          *require_sec(QcalTag::kActParams, kFfnIn, 0, blk, "FFN_IN ACT"));
      pe.ffn_mid_act = DecodeActParams(
          *require_sec(QcalTag::kActParams, kFfnMid, 0, blk, "FFN_MID ACT"));

      pe.q = prepare_mat(LayerAdapter(enc.mha().q_w()).as_vector(),
                         LayerAdapter(enc.mha().q_b()).as_vector(), kAttnIn, 1,
                         blk, "mha.q_w");
      pe.k = prepare_mat(LayerAdapter(enc.mha().k_w()).as_vector(),
                         LayerAdapter(enc.mha().k_b()).as_vector(), kAttnIn, 2,
                         blk, "mha.k_w");
      pe.v = prepare_mat(LayerAdapter(enc.mha().v_w()).as_vector(),
                         LayerAdapter(enc.mha().v_b()).as_vector(), kAttnIn, 3,
                         blk, "mha.v_w");
      if (pe.q.in_channels != pe.k.in_channels ||
          pe.q.in_channels != pe.v.in_channels) {
        throw Exception("QCAL mismatched Q/K/V input channels at encoder " +
                        std::to_string(b));
      }

      pe.dense = prepare_mat(LayerAdapter(enc.mha().dense_w()).as_vector(),
                             LayerAdapter(enc.mha().dense_b()).as_vector(),
                             kAttnOut, 0, blk, "mha.dense_w");

      std::vector<float> ffn1_w =
          LayerAdapter(enc.ffn().dense1_w()).as_vector();
      std::vector<float> ffn1_b =
          LayerAdapter(enc.ffn().dense1_b()).as_vector();
      std::vector<float> ffn2_w =
          LayerAdapter(enc.ffn().dense2_w()).as_vector();
      std::vector<float> ffn2_b =
          LayerAdapter(enc.ffn().dense2_b()).as_vector();

      // Optional Zero-Op SmoothQuant on FFN_MID (ReLU^2 identity):
      //   dense1_w[c, :] *= 1/sqrt(s[c]), dense1_b[c] *= 1/sqrt(s[c]),
      //   dense2_w[:, c] *= s[c]
      if (const auto* sm = find_sec(QcalTag::kSmoothS, kFfnMid, 0, blk)) {
        const std::vector<float> s = DecodeFloatVector(*sm, "TAG_SMOOTH_S");
        const size_t dff = ffn1_b.size();
        if (s.size() != dff || dff == 0 || ffn1_w.size() % dff != 0 ||
            ffn2_b.empty() || ffn2_w.size() != ffn2_b.size() * dff) {
          throw Exception("QCAL TAG_SMOOTH_S dimension mismatch at encoder " +
                          std::to_string(b));
        }
        const size_t d_in = ffn1_w.size() / dff;
        const size_t d_out = ffn2_b.size();
        std::vector<float> inv_sqrt_s(dff);
        for (size_t c = 0; c < dff; ++c) {
          if (s[c] <= 0.0f) {
            throw Exception("QCAL TAG_SMOOTH_S contains non-positive scale");
          }
          inv_sqrt_s[c] = 1.0f / std::sqrt(s[c]);
        }
        for (size_t c = 0; c < dff; ++c) {
          const float inv = inv_sqrt_s[c];
          float* row = ffn1_w.data() + c * d_in;
          for (size_t k = 0; k < d_in; ++k) {
            row[k] *= inv;
          }
          ffn1_b[c] *= inv;
        }
        for (size_t o = 0; o < d_out; ++o) {
          float* row = ffn2_w.data() + o * dff;
          for (size_t c = 0; c < dff; ++c) {
            row[c] *= s[c];
          }
        }
      }

      pe.ffn1 = prepare_mat(std::move(ffn1_w), std::move(ffn1_b), kFfnIn, 0,
                            blk, "ffn.dense1_w");
      pe.ffn2 = prepare_mat(std::move(ffn2_w), std::move(ffn2_b), kFfnMid, 0,
                            blk, "ffn.dense2_w");
    }

    // Commit atomically to WeightsFile.
    auto* cal = w->mutable_int8_calibration();
    cal->Clear();
    cal->set_recipe("qcal:" + sidecar.recipe_id);
    if (!sidecar.source_file_sha256.empty()) {
      cal->set_source(sidecar.source_file_sha256);
    }
    for (size_t b = 0; b < num_enc; ++b) {
      auto* enc = w->mutable_encoder(b);
      auto* mha = enc->mutable_mha();
      auto* ffn = enc->mutable_ffn();
      const auto& pe = prepared[b];

      SetLayerInt8(mha->mutable_q_w(), pe.q.w_i8, pe.q.w_scales);
      SetLayerFloat32(mha->mutable_q_b(), pe.q.biases);
      SetLayerInt8(mha->mutable_k_w(), pe.k.w_i8, pe.k.w_scales);
      SetLayerFloat32(mha->mutable_k_b(), pe.k.biases);
      SetLayerInt8(mha->mutable_v_w(), pe.v.w_i8, pe.v.w_scales);
      SetLayerFloat32(mha->mutable_v_b(), pe.v.biases);
      SetLayerInt8(mha->mutable_dense_w(), pe.dense.w_i8, pe.dense.w_scales);
      SetLayerFloat32(mha->mutable_dense_b(), pe.dense.biases);

      SetLayerInt8(ffn->mutable_dense1_w(), pe.ffn1.w_i8, pe.ffn1.w_scales);
      SetLayerFloat32(ffn->mutable_dense1_b(), pe.ffn1.biases);
      SetLayerInt8(ffn->mutable_dense2_w(), pe.ffn2.w_i8, pe.ffn2.w_scales);
      SetLayerFloat32(ffn->mutable_dense2_b(), pe.ffn2.biases);

      AddInt8Site(cal, static_cast<uint32_t>(b),
                  pblczero::Weights::Int8Site::ATTN_IN, pe.q.in_channels,
                  pe.attn_in_act);
      AddInt8Site(cal, static_cast<uint32_t>(b),
                  pblczero::Weights::Int8Site::ATTN_OUT, pe.dense.in_channels,
                  pe.attn_out_act);
      AddInt8Site(cal, static_cast<uint32_t>(b),
                  pblczero::Weights::Int8Site::FFN_IN, pe.ffn1.in_channels,
                  pe.ffn_in_act);
      AddInt8Site(cal, static_cast<uint32_t>(b),
                  pblczero::Weights::Int8Site::FFN_MID, pe.ffn2.in_channels,
                  pe.ffn_mid_act);
    }
    stats.sites_applied = num_enc * 4;
    stats.layers_quantized = num_enc * 6;
  } else {
    throw Exception("QCAL unsupported arch: " + sidecar.arch);
  }

  const auto t1 = std::chrono::steady_clock::now();
  stats.elapsed_ms =
      std::chrono::duration<double, std::milli>(t1 - t0).count();
  return stats;
}

bool MaybeApplyQcalSidecar(WeightsFile* weights,
                           const std::string& resolved_weights_path,
                           std::string_view proto_sha256,
                           const OptionsDict* backend_options) {
  std::string qcal_opt;
  if (backend_options != nullptr) {
    qcal_opt = backend_options->GetOrDefault<std::string>("qcal", "");
  }

  if (weights == nullptr || !weights->has_weights()) {
    return false;
  }

  const std::string qcal_opt_lower = ToLowerAscii(qcal_opt);
  if (qcal_opt_lower == "none" || qcal_opt_lower == "off" ||
      qcal_opt_lower == "false") {
    return false;
  }

  const bool is_explicit = !qcal_opt.empty();
  std::string sidecar_path;
  if (is_explicit) {
    sidecar_path = qcal_opt;
  } else {
    if (resolved_weights_path.empty()) return false;
    sidecar_path = resolved_weights_path + ".qcal";
    std::ifstream probe(sidecar_path, std::ios::binary);
    if (!probe.good()) return false;
  }

  if (WeightsHaveAnyInt8Layer(weights->weights())) {
    const std::string msg =
        "Weights file already contains INT8-encoded layers; QCAL sidecar '" +
        sidecar_path + "' requires an unmodified FP32 source weights file.";
    if (is_explicit) {
      throw Exception(msg);
    }
    CERR << "WARNING: Ignoring auto-discovered QCAL sidecar (" << msg << ")";
    return false;
  }

  try {
    const QcalSidecar sidecar = LoadQcalFile(sidecar_path);
    const QcalApplyStats stats =
        ApplyQcalToWeights(sidecar, proto_sha256, weights);
    CERR << "Loaded QCALv" << sidecar.format_version << " sidecar '" << sidecar_path
         << "' (recipe=" << sidecar.recipe_id << ", " << stats.sites_applied
         << " sites, " << stats.layers_quantized << " layers, "
         << stats.tie_fixes_applied << " tie-fixes) in "
         << static_cast<int>(std::llround(stats.elapsed_ms)) << " ms.";
    return true;
  } catch (const std::exception& e) {
    if (is_explicit) {
      throw;
    }
    CERR << "WARNING: Ignoring auto-discovered QCAL sidecar '" << sidecar_path
         << "' (" << e.what() << "); falling back to base weights.";
    return false;
  }
}

}  // namespace lczero
