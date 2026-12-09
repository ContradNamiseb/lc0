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
      if (line != "QCALv1") {
        throw Exception("QCAL invalid magic banner (expected QCALv1)");
      }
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
  if (!has_format_version || sc.format_version != 1u) {
    throw Exception("QCAL unsupported format_version");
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

bool WeightsHaveAnyInt8Layer(const pblczero::Weights& weights) {
  for (const auto& res : weights.residual()) {
    if (res.conv1().weights().encoding() == pblczero::Weights::Layer::INT8 ||
        res.conv2().weights().encoding() == pblczero::Weights::Layer::INT8) {
      return true;
    }
  }
  for (const auto& enc : weights.encoder()) {
    if (enc.mha().q_w().encoding() == pblczero::Weights::Layer::INT8 ||
        enc.mha().k_w().encoding() == pblczero::Weights::Layer::INT8 ||
        enc.mha().v_w().encoding() == pblczero::Weights::Layer::INT8 ||
        enc.mha().dense_w().encoding() == pblczero::Weights::Layer::INT8 ||
        enc.ffn().dense1_w().encoding() == pblczero::Weights::Layer::INT8 ||
        enc.ffn().dense2_w().encoding() == pblczero::Weights::Layer::INT8) {
      return true;
    }
  }
  return false;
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
    CERR << "Loaded QCALv1 sidecar '" << sidecar_path
         << "' (recipe=" << sidecar.recipe_id << ", " << stats.sites_applied
         << " sites, " << stats.layers_quantized << " layers, "
         << stats.tie_fixes_applied << " tie-fixes) in "
         << static_cast<int>(std::llround(stats.elapsed_ms)) << " ms.";
    return true;
  } catch (const Exception& e) {
    if (is_explicit) {
      throw;
    }
    CERR << "WARNING: Ignoring auto-discovered QCAL sidecar '" << sidecar_path
         << "' (" << e.what() << "); falling back to base weights.";
    return false;
  }
}

}  // namespace lczero
