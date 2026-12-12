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

#include <gtest/gtest.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "neural/loader.h"
#include "neural/network_legacy.h"
#include "utils/exception.h"
#include "utils/optionsdict.h"
#include "utils/weights_adapter.h"

namespace lczero {
namespace {

using Int8Site = pblczero::Weights::Int8Site;
using Layer = pblczero::Weights::Layer;

void SetFloats(Layer* layer, const std::vector<float>& vals) {
  layer->set_encoding(Layer::FLOAT32);
  layer->set_params(std::string_view(
      reinterpret_cast<const char*>(vals.data()), vals.size() * sizeof(float)));
}

void AppendU16LE(std::string* out, uint16_t v) {
  out->push_back(static_cast<char>(v & 0xFF));
  out->push_back(static_cast<char>((v >> 8) & 0xFF));
}

void AppendU32LE(std::string* out, uint32_t v) {
  out->push_back(static_cast<char>(v & 0xFF));
  out->push_back(static_cast<char>((v >> 8) & 0xFF));
  out->push_back(static_cast<char>((v >> 16) & 0xFF));
  out->push_back(static_cast<char>((v >> 24) & 0xFF));
}

void AppendF32LE(std::string* out, float f) {
  uint32_t bits = 0;
  std::memcpy(&bits, &f, sizeof(float));
  AppendU32LE(out, bits);
}

void Pad8(std::string* out) {
  while (out->size() % 8 != 0) out->push_back('\0');
}

struct SectionSpec {
  QcalTag tag;
  uint8_t site_kind;
  uint8_t sub_op;
  uint16_t block_idx;
  uint32_t elem_count;
  std::string data;
};

SectionSpec MakeActSection(uint8_t site_kind, uint16_t blk, float a_scale,
                           uint8_t a_zp) {
  const float r = static_cast<float>(1.0 / static_cast<double>(a_scale));
  const float m = static_cast<float>((128.0 - static_cast<double>(a_zp)) *
                                     static_cast<double>(a_scale));
  std::string d;
  AppendF32LE(&d, r);
  AppendF32LE(&d, m);
  d.push_back(static_cast<char>(a_zp));
  d.push_back('\0');
  d.push_back('\0');
  d.push_back('\0');
  return {QcalTag::kActParams, site_kind, 0, blk, 1, std::move(d)};
}

SectionSpec MakeFloatSection(QcalTag tag, uint8_t site_kind, uint8_t sub_op,
                             uint16_t blk, const std::vector<float>& vals) {
  std::string d;
  d.reserve(vals.size() * 4);
  for (float v : vals) AppendF32LE(&d, v);
  return {tag, site_kind, sub_op, blk, static_cast<uint32_t>(vals.size()),
          std::move(d)};
}

SectionSpec MakeTieFixSection(uint8_t site_kind, uint8_t sub_op, uint16_t blk,
                              const std::vector<QcalTieFix>& fixes) {
  std::string d;
  for (const auto& f : fixes) {
    AppendU32LE(&d, f.flat_idx);
    d.push_back(static_cast<char>(f.delta));
    d.push_back('\0');
    d.push_back('\0');
    d.push_back('\0');
  }
  return {QcalTag::kTieFix, site_kind, sub_op, blk,
          static_cast<uint32_t>(fixes.size()), std::move(d)};
}

std::string HexU32(uint32_t v) {
  char buf[16];
  std::snprintf(buf, sizeof(buf), "%08x", v);
  return std::string(buf);
}

std::string BuildQcalBytes(const std::string& proto_sha256,
                           const std::string& arch,
                           const std::string& recipe_id, uint32_t site_count,
                           const std::vector<SectionSpec>& sections,
                           uint32_t tiers_mask = 1u) {
  std::string payload;
  for (const auto& s : sections) {
    AppendU16LE(&payload, static_cast<uint16_t>(s.tag));
    payload.push_back(static_cast<char>(s.site_kind));
    payload.push_back(static_cast<char>(s.sub_op));
    AppendU16LE(&payload, s.block_idx);
    AppendU16LE(&payload, 0);
    AppendU32LE(&payload, s.elem_count);
    AppendU32LE(&payload, static_cast<uint32_t>(s.data.size()));
    payload.append(s.data);
    Pad8(&payload);
  }

  const uint32_t crc = ComputeCrc32(payload);
  std::ostringstream hdr;
  hdr << "QCALv1\n"
      << "format_version=1\n"
      << "source_proto_sha256=" << proto_sha256 << "\n"
      << "source_file_sha256=" << proto_sha256 << "\n"
      << "arch=" << arch << "\n"
      << "recipe_id=" << recipe_id << "\n"
      << "tiers_mask=" << tiers_mask << "\n"
      << "site_count=" << site_count << "\n"
      << "section_count=" << sections.size() << "\n"
      << "payload_bytes=" << payload.size() << "\n"
      << "payload_crc32=" << HexU32(crc) << "\n"
      << "future_ignored_key=hello\n"
      << "---\n";

  std::string out = hdr.str();
  Pad8(&out);
  out.append(payload);
  return out;
}

TEST(QcalLoader, Sha256AndCrc32Vectors) {
  EXPECT_EQ(ComputeSha256Hex(""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
  EXPECT_EQ(ComputeSha256Hex("abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  EXPECT_EQ(ComputeCrc32(""), 0x00000000u);
  EXPECT_EQ(ComputeCrc32("123456789"), 0xCBF43926u);
}

TEST(QcalLoader, ParseRejectsCorruptionAndTruncation) {
  const std::string sha = ComputeSha256Hex("dummy");
  const auto valid = BuildQcalBytes(
      sha, "resnet", "t74-e05", 1,
      {MakeActSection(Int8Site::RESIDUAL_CONV1, 0, 0.05f, 128)});

  const auto parsed = ParseQcalBuffer(valid);
  EXPECT_EQ(parsed.format_version, 1u);
  EXPECT_EQ(parsed.source_proto_sha256, sha);
  EXPECT_EQ(parsed.sections.size(), 1u);

  // Flip 1 bit in binary payload -> CRC32 must reject.
  std::string bad_crc = valid;
  bad_crc.back() ^= 0x01;
  EXPECT_THROW(ParseQcalBuffer(bad_crc), Exception);

  // Truncate payload -> payload_bytes check must reject.
  std::string trunc = valid.substr(0, valid.size() - 4);
  EXPECT_THROW(ParseQcalBuffer(trunc), Exception);

  // Bad magic -> must reject.
  std::string bad_magic = valid;
  bad_magic[0] = 'X';
  EXPECT_THROW(ParseQcalBuffer(bad_magic), Exception);
}

TEST(QcalLoader, ApplyResnetBnFoldBiasDeltaAndTieFix) {
  WeightsFile net;
  auto* res = net.mutable_weights()->add_residual();

  auto populate_conv = [](pblczero::Weights::ConvBlock* cb, float w_val) {
    // 2 output channels, 1 input channel, 3x3 = 18 weights.
    std::vector<float> w(18, w_val);
    w[0] = 0.25f;  // Will sit right on 0.5 tie when scale = 0.5 after BN=1.
    SetFloats(cb->mutable_weights(), w);
    SetFloats(cb->mutable_biases(), {0.1f, -0.2f});
    SetFloats(cb->mutable_bn_gammas(), {1.0f, 2.0f});
    SetFloats(cb->mutable_bn_betas(), {0.5f, -0.5f});
    SetFloats(cb->mutable_bn_means(), {0.1f, -0.2f});
    // stddiv = 1.0 - 1e-5 so sqrt(stddiv + 1e-5) == 1.0 exactly.
    SetFloats(cb->mutable_bn_stddivs(), {1.0f - 1e-5f, 1.0f - 1e-5f});
  };
  populate_conv(res->mutable_conv1(), 1.0f);
  populate_conv(res->mutable_conv2(), -0.5f);

  const std::string proto_bytes = net.OutputAsString();
  const std::string sha = ComputeSha256Hex(proto_bytes);

  const std::vector<SectionSpec> sections = {
      MakeActSection(Int8Site::RESIDUAL_CONV1, 0, 0.04f, 0),
      MakeFloatSection(QcalTag::kWeightScales, Int8Site::RESIDUAL_CONV1, 0, 0,
                       {0.5f, 0.5f}),
      MakeFloatSection(QcalTag::kBiasDelta, Int8Site::RESIDUAL_CONV1, 0, 0,
                       {0.25f, -0.25f}),
      MakeTieFixSection(Int8Site::RESIDUAL_CONV1, 0, 0, {{0, 1}}),
      MakeActSection(Int8Site::RESIDUAL_CONV2, 0, 0.05f, 128),
      MakeFloatSection(QcalTag::kWeightScales, Int8Site::RESIDUAL_CONV2, 0, 0,
                       {0.25f, 0.25f}),
  };

  const auto raw = BuildQcalBytes(sha, "resnet", "t74-e05", 2, sections);
  const auto sidecar = ParseQcalBuffer(raw);
  const auto stats = ApplyQcalToWeights(sidecar, sha, &net);

  EXPECT_EQ(stats.sites_applied, 2u);
  EXPECT_EQ(stats.layers_quantized, 2u);
  EXPECT_EQ(stats.tie_fixes_applied, 1u);
  EXPECT_TRUE(WeightsHaveAnyInt8Layer(net.weights()));

  // Verify BaseWeights accepts the patched proto cleanly!
  BaseWeights bw(net.weights());
  ASSERT_EQ(bw.residual.size(), 1u);
  EXPECT_TRUE(bw.residual[0].conv1.has_int8);
  EXPECT_TRUE(bw.residual[0].conv2.has_int8);
  EXPECT_EQ(bw.residual[0].conv1.act_zp, 0);
  EXPECT_EQ(bw.residual[0].conv2.act_zp, 128);
  // 0.25 / 0.5 = 0.5 -> nearbyint = 0 -> tie-fix +1 = 1.
  EXPECT_EQ(bw.residual[0].conv1.weights_i8[0], 1);
  // Row 0 remaining elements: 1.0 / 0.5 = 2; Row 1 (gamma=2): 2.0 / 0.5 = 4.
  EXPECT_EQ(bw.residual[0].conv1.weights_i8[1], 2);
  EXPECT_EQ(bw.residual[0].conv1.weights_i8[9], 4);
  // Folded bias: beta + delta = 0.5 + 0.25 = 0.75, -0.5 - 0.25 = -0.75.
  EXPECT_NEAR(bw.residual[0].conv1.biases[0], 0.75f, 1e-5f);
  EXPECT_NEAR(bw.residual[0].conv1.biases[1], -0.75f, 1e-5f);
}

TEST(QcalLoader, ApplyTransformerSmoothQuantAndBitExactInt8) {
  WeightsFile net;
  auto* enc = net.mutable_weights()->add_encoder();
  auto* mha = enc->mutable_mha();
  auto* ffn = enc->mutable_ffn();

  // D = 2, Dff = 2.
  SetFloats(mha->mutable_q_w(), {1.0f, -1.0f, 0.5f, 0.5f});
  SetFloats(mha->mutable_q_b(), {0.0f, 0.0f});
  SetFloats(mha->mutable_k_w(), {0.5f, 0.5f, -1.0f, 1.0f});
  SetFloats(mha->mutable_k_b(), {0.0f, 0.0f});
  SetFloats(mha->mutable_v_w(), {1.0f, 0.0f, 0.0f, 1.0f});
  SetFloats(mha->mutable_v_b(), {0.0f, 0.0f});
  SetFloats(mha->mutable_dense_w(), {1.0f, 0.0f, 0.0f, 1.0f});
  SetFloats(mha->mutable_dense_b(), {0.1f, 0.2f});

  // SmoothQuant s = [4.0, 1.0] -> inv_sqrt_s = [0.5, 1.0].
  // dense1_w row 0 *= 0.5 -> [2.0, -1.0]; dense1_b[0] *= 0.5 -> 0.5.
  // dense2_w col 0 *= 4.0 -> [2.0, 1.0; -2.0, 1.0].
  SetFloats(ffn->mutable_dense1_w(), {4.0f, -2.0f, 1.0f, 1.0f});
  SetFloats(ffn->mutable_dense1_b(), {1.0f, 0.5f});
  SetFloats(ffn->mutable_dense2_w(), {0.5f, 1.0f, -0.5f, 1.0f});
  SetFloats(ffn->mutable_dense2_b(), {0.0f, 0.0f});

  const std::string sha = ComputeSha256Hex(net.OutputAsString());
  const std::vector<SectionSpec> sections = {
      MakeActSection(Int8Site::ATTN_IN, 0, 0.05f, 128),
      MakeActSection(Int8Site::ATTN_OUT, 0, 0.05f, 128),
      MakeActSection(Int8Site::FFN_IN, 0, 0.05f, 128),
      MakeActSection(Int8Site::FFN_MID, 0, 0.05f, 0),
      MakeFloatSection(QcalTag::kWeightScales, Int8Site::ATTN_IN, 1, 0,
                       {0.5f, 0.5f}),
      MakeFloatSection(QcalTag::kWeightScales, Int8Site::ATTN_IN, 2, 0,
                       {0.5f, 0.5f}),
      MakeFloatSection(QcalTag::kWeightScales, Int8Site::ATTN_IN, 3, 0,
                       {0.5f, 0.5f}),
      MakeFloatSection(QcalTag::kWeightScales, Int8Site::ATTN_OUT, 0, 0,
                       {0.5f, 0.5f}),
      MakeFloatSection(QcalTag::kSmoothS, Int8Site::FFN_MID, 0, 0, {4.0f, 1.0f}),
      MakeFloatSection(QcalTag::kWeightScales, Int8Site::FFN_IN, 0, 0,
                       {0.5f, 0.5f}),
      MakeFloatSection(QcalTag::kBiasDelta, Int8Site::FFN_IN, 0, 0,
                       {0.25f, 0.0f}),
      MakeFloatSection(QcalTag::kWeightScales, Int8Site::FFN_MID, 0, 0,
                       {0.5f, 0.5f}),
  };

  const auto sidecar =
      ParseQcalBuffer(BuildQcalBytes(sha, "transformer", "t1-e01", 4, sections));
  const auto stats = ApplyQcalToWeights(sidecar, sha, &net);
  EXPECT_EQ(stats.sites_applied, 4u);
  EXPECT_EQ(stats.layers_quantized, 6u);

  BaseWeights bw(net.weights());
  ASSERT_EQ(bw.encoder.size(), 1u);
  EXPECT_TRUE(bw.encoder[0].mha.has_qkv_int8);
  EXPECT_TRUE(bw.encoder[0].mha.has_dense_int8);
  EXPECT_TRUE(bw.encoder[0].ffn.has_dense1_int8);
  EXPECT_TRUE(bw.encoder[0].ffn.has_dense2_int8);

  // dense1_w smoothed: [2.0, -1.0, 1.0, 1.0] / 0.5 = [4, -2, 2, 2].
  EXPECT_EQ(bw.encoder[0].ffn.dense1_w_i8, (std::vector<int8_t>{4, -2, 2, 2}));
  // dense1_b smoothed + delta: [0.5 + 0.25, 0.5] = [0.75, 0.5].
  EXPECT_NEAR(bw.encoder[0].ffn.dense1_b[0], 0.75f, 1e-6f);
  EXPECT_NEAR(bw.encoder[0].ffn.dense1_b[1], 0.5f, 1e-6f);
  // dense2_w smoothed: [2.0, 1.0, -2.0, 1.0] / 0.5 = [4, 2, -4, 2].
  EXPECT_EQ(bw.encoder[0].ffn.dense2_w_i8, (std::vector<int8_t>{4, 2, -4, 2}));
}

TEST(QcalLoader, RejectsUnsupportedHigherTiersMask) {
  WeightsFile net;
  auto* res = net.mutable_weights()->add_residual();
  SetFloats(res->mutable_conv1()->mutable_weights(), std::vector<float>(18, 1.0f));
  SetFloats(res->mutable_conv1()->mutable_biases(), {0.0f, 0.0f});
  SetFloats(res->mutable_conv2()->mutable_weights(), std::vector<float>(18, 1.0f));
  SetFloats(res->mutable_conv2()->mutable_biases(), {0.0f, 0.0f});

  const std::string sha = ComputeSha256Hex(net.OutputAsString());
  const std::vector<SectionSpec> sections = {
      MakeActSection(Int8Site::RESIDUAL_CONV1, 0, 0.05f, 128),
      MakeFloatSection(QcalTag::kWeightScales, Int8Site::RESIDUAL_CONV1, 0, 0,
                       {0.5f, 0.5f}),
      MakeActSection(Int8Site::RESIDUAL_CONV2, 0, 0.05f, 128),
      MakeFloatSection(QcalTag::kWeightScales, Int8Site::RESIDUAL_CONV2, 0, 0,
                       {0.5f, 0.5f}),
  };
  const auto sidecar = ParseQcalBuffer(
      BuildQcalBytes(sha, "resnet", "unsupported-tier3", 2, sections, 5u));
  EXPECT_THROW(ApplyQcalToWeights(sidecar, sha, &net), Exception);
  EXPECT_FALSE(WeightsHaveAnyInt8Layer(net.weights()));
}

TEST(QcalLoader, SafetyFallbackVsExplicitHardErrorAndNoneToggle) {
  namespace fs = std::filesystem;
  const fs::path tmp_dir = fs::temp_directory_path() / "lc0_qcal_loader_test";
  fs::create_directories(tmp_dir);
  const fs::path net_path = tmp_dir / "fake_net.pb.gz";
  const fs::path qcal_path = tmp_dir / "fake_net.pb.gz.qcal";

  WeightsFile net;
  auto* res = net.mutable_weights()->add_residual();
  SetFloats(res->mutable_conv1()->mutable_weights(), std::vector<float>(18, 1.0f));
  SetFloats(res->mutable_conv1()->mutable_biases(), {0.0f, 0.0f});
  SetFloats(res->mutable_conv2()->mutable_weights(), std::vector<float>(18, 1.0f));
  SetFloats(res->mutable_conv2()->mutable_biases(), {0.0f, 0.0f});

  const std::string good_sha = ComputeSha256Hex("good-net-bytes");
  const std::string wrong_sha = ComputeSha256Hex("different-net-bytes");

  const std::vector<SectionSpec> sections = {
      MakeActSection(Int8Site::RESIDUAL_CONV1, 0, 0.05f, 128),
      MakeFloatSection(QcalTag::kWeightScales, Int8Site::RESIDUAL_CONV1, 0, 0,
                       {0.5f, 0.5f}),
      MakeActSection(Int8Site::RESIDUAL_CONV2, 0, 0.05f, 128),
      MakeFloatSection(QcalTag::kWeightScales, Int8Site::RESIDUAL_CONV2, 0, 0,
                       {0.5f, 0.5f}),
  };

  {
    std::ofstream f(qcal_path, std::ios::binary);
    const auto bytes = BuildQcalBytes(good_sha, "resnet", "test", 2, sections);
    f.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  }

  // 1. Auto-discovered sibling with mismatched SHA -> warns & falls back safely.
  {
    WeightsFile copy = net;
    OptionsDict opts;
    EXPECT_FALSE(MaybeApplyQcalSidecar(&copy, net_path.string(), wrong_sha, &opts));
    EXPECT_FALSE(WeightsHaveAnyInt8Layer(copy.weights()));
  }

  // 2. Explicit qcal=<path> with mismatched SHA -> hard-errors.
  {
    WeightsFile copy = net;
    OptionsDict opts;
    opts.AddSubdictFromString("qcal=\"" + qcal_path.generic_string() + "\"");
    EXPECT_THROW(
        MaybeApplyQcalSidecar(&copy, net_path.string(), wrong_sha, &opts),
        Exception);
  }

  // 3. Explicit qcal=none -> skips even when sibling matches.
  {
    WeightsFile copy = net;
    OptionsDict opts;
    opts.AddSubdictFromString("qcal=none");
    EXPECT_FALSE(MaybeApplyQcalSidecar(&copy, net_path.string(), good_sha, &opts));
    EXPECT_FALSE(WeightsHaveAnyInt8Layer(copy.weights()));
    EXPECT_NO_THROW(opts.CheckAllOptionsRead("blas"));
  }

  // 4. Auto-discovered sibling with matching SHA -> applies cleanly.
  {
    WeightsFile copy = net;
    OptionsDict opts;
    EXPECT_TRUE(MaybeApplyQcalSidecar(&copy, net_path.string(), good_sha, &opts));
    EXPECT_TRUE(WeightsHaveAnyInt8Layer(copy.weights()));

    // 5. Re-applying onto already-INT8 net: auto warns/skips, explicit throws.
    OptionsDict opts2;
    EXPECT_FALSE(MaybeApplyQcalSidecar(&copy, net_path.string(), good_sha, &opts2));
    OptionsDict opts3;
    opts3.AddSubdictFromString("qcal=\"" + qcal_path.generic_string() + "\"");
    EXPECT_THROW(
        MaybeApplyQcalSidecar(&copy, net_path.string(), good_sha, &opts3),
        Exception);
  }

  fs::remove_all(tmp_dir);
}

std::string GetEnvString(const char* name) {
#ifdef _WIN32
  char* buf = nullptr;
  size_t len = 0;
  if (_dupenv_s(&buf, &len, name) != 0 || buf == nullptr) return {};
  std::string out(buf);
  std::free(buf);
  return out;
#else
  const char* val = std::getenv(name);
  return val ? std::string(val) : std::string();
#endif
}

TEST(QcalLoader, RealNetBitExactComparisonIfConfigured) {
  const std::string src_env = GetEnvString("LC0_QCAL_TEST_SRC");
  const std::string qcal_env = GetEnvString("LC0_QCAL_TEST_QCAL");
  const std::string packed_env = GetEnvString("LC0_QCAL_TEST_PACKED");
  if (src_env.empty() || qcal_env.empty() || packed_env.empty()) GTEST_SKIP();

  auto loaded = LoadWeightsFromFileWithMetadata(src_env);
  const auto sidecar = LoadQcalFile(qcal_env);
  ApplyQcalToWeights(sidecar, loaded.proto_sha256, &loaded.weights);
  const auto packed = LoadWeightsFromFile(packed_env);

  MultiHeadWeights wq(loaded.weights.weights());
  MultiHeadWeights wp(packed.weights());
  ASSERT_EQ(wq.residual.size(), wp.residual.size());
  ASSERT_EQ(wq.encoder.size(), wp.encoder.size());

  auto check_i8 = [](const char* name, size_t b,
                     const std::vector<int8_t>& a,
                     const std::vector<int8_t>& bb) {
    ASSERT_EQ(a.size(), bb.size()) << name << " blk=" << b;
    size_t mism = 0;
    size_t first_idx = 0;
    for (size_t i = 0; i < a.size(); ++i) {
      if (a[i] != bb[i]) {
        if (mism == 0) first_idx = i;
        ++mism;
      }
    }
    EXPECT_EQ(mism, 0u) << name << " blk=" << b << " first_idx=" << first_idx
                        << " a=" << int(a[first_idx])
                        << " b=" << int(bb[first_idx]);
  };
  auto check_f32 = [](const char* name, size_t b,
                      const std::vector<float>& a,
                      const std::vector<float>& bb) {
    ASSERT_EQ(a.size(), bb.size()) << name << " blk=" << b;
    float max_diff = 0.0f;
    size_t first_idx = 0;
    for (size_t i = 0; i < a.size(); ++i) {
      float d = std::fabs(a[i] - bb[i]);
      if (d > max_diff) {
        max_diff = d;
        first_idx = i;
      }
    }
    EXPECT_LE(max_diff, 1e-6f) << name << " blk=" << b
                               << " idx=" << first_idx << " a=" << a[first_idx]
                               << " b=" << bb[first_idx];
  };

  for (size_t b = 0; b < wq.encoder.size(); ++b) {
    const auto& eq = wq.encoder[b];
    const auto& ep = wp.encoder[b];
    check_i8("q_w_i8", b, eq.mha.q_w_i8, ep.mha.q_w_i8);
    check_i8("k_w_i8", b, eq.mha.k_w_i8, ep.mha.k_w_i8);
    check_i8("v_w_i8", b, eq.mha.v_w_i8, ep.mha.v_w_i8);
    check_i8("dense_w_i8", b, eq.mha.dense_w_i8, ep.mha.dense_w_i8);
    check_i8("ffn1_w_i8", b, eq.ffn.dense1_w_i8, ep.ffn.dense1_w_i8);
    check_i8("ffn2_w_i8", b, eq.ffn.dense2_w_i8, ep.ffn.dense2_w_i8);
    check_f32("q_b", b, eq.mha.q_b, ep.mha.q_b);
    check_f32("k_b", b, eq.mha.k_b, ep.mha.k_b);
    check_f32("v_b", b, eq.mha.v_b, ep.mha.v_b);
    check_f32("dense_b", b, eq.mha.dense_b, ep.mha.dense_b);
    check_f32("ffn1_b", b, eq.ffn.dense1_b, ep.ffn.dense1_b);
    check_f32("ffn2_b", b, eq.ffn.dense2_b, ep.ffn.dense2_b);
    check_f32("q_sc", b, eq.mha.q_w_scales, ep.mha.q_w_scales);
    check_f32("k_sc", b, eq.mha.k_w_scales, ep.mha.k_w_scales);
    check_f32("v_sc", b, eq.mha.v_w_scales, ep.mha.v_w_scales);
    check_f32("dense_sc", b, eq.mha.dense_w_scales, ep.mha.dense_w_scales);
    check_f32("ffn1_sc", b, eq.ffn.dense1_w_scales, ep.ffn.dense1_w_scales);
    check_f32("ffn2_sc", b, eq.ffn.dense2_w_scales, ep.ffn.dense2_w_scales);
    EXPECT_FLOAT_EQ(eq.mha.qkv_act_scale, ep.mha.qkv_act_scale) << b;
    EXPECT_EQ(eq.mha.qkv_act_zp, ep.mha.qkv_act_zp) << b;
    EXPECT_FLOAT_EQ(eq.mha.dense_act_scale, ep.mha.dense_act_scale) << b;
    EXPECT_EQ(eq.mha.dense_act_zp, ep.mha.dense_act_zp) << b;
    EXPECT_FLOAT_EQ(eq.ffn.dense1_act_scale, ep.ffn.dense1_act_scale) << b;
    EXPECT_EQ(eq.ffn.dense1_act_zp, ep.ffn.dense1_act_zp) << b;
    EXPECT_FLOAT_EQ(eq.ffn.dense2_act_scale, ep.ffn.dense2_act_scale) << b;
    EXPECT_EQ(eq.ffn.dense2_act_zp, ep.ffn.dense2_act_zp) << b;
  }
}

namespace QcalV2Gate {
const char* kT1Src = "C:/Users/Contrad/Documents/Code/repos/lc0/qcal-staging/t1-src.pb.gz";
const char* kT74Src = "C:/Users/Contrad/Documents/Code/repos/lc0/qcal-staging/t74-src.pb.gz";
const char* kT79Src = "C:/Users/Contrad/Documents/Code/repos/lc0/qcal-staging/t79-src.pb.gz";
const char* kT1Qcal = "C:/Users/Contrad/Documents/Code/repos/lc0/qcal-staging/qcalv2/results/t1_p1_dyn_final.qcal";
const char* kT74Qcal = "C:/Users/Contrad/Documents/Code/repos/lc0/qcal-staging/qcalv2/results/t74_p2_dyn_fix.qcal";
const char* kT79Qcal = "C:/Users/Contrad/Documents/Code/repos/lc0/qcal-staging/qcalv2/results/t79_p2_dyn_fix.qcal";
// Task-1 reference: full 111-site sidecar (verbatim, 629,200 B, test 0.02091).
// Biasless-Smolgen variant (strip dead TAG_BIAS_DELTA for biasless kinds 8/11,
// same trick as t1_p1_dyn_final.qcal) was checked and found numerically
// identical (those deltas are never committed: kind 8/11 have no bias layer),
// so the verbatim file is kept as the Task-1 reference for traceability.
const char* kT1FullQcal =
    "C:/Users/Contrad/Documents/Code/repos/lc0/qcal-staging/qcalv2/results/"
    "t1_full_dyn_fix.qcal";
// Stage 6B: per-point Winograd F(2x2,3x3) dynamic trunk sidecars.
const char* kT74WinoQcal =
    "C:/Users/Contrad/Documents/Code/repos/lc0/qcal-staging/winograd_int8/"
    "results/t74_wino_f2_dyn.qcal";
const char* kT79WinoQcal =
    "C:/Users/Contrad/Documents/Code/repos/lc0/qcal-staging/winograd_int8/"
    "results/t79_wino_f2_dyn.qcal";

bool FilesExistForGate() {
  std::ifstream f1(kT1Src, std::ios::binary);
  std::ifstream f2(kT74Src, std::ios::binary);
  std::ifstream f3(kT79Src, std::ios::binary);
  std::ifstream q1(kT1Qcal, std::ios::binary);
  std::ifstream q2(kT74Qcal, std::ios::binary);
  std::ifstream q3(kT79Qcal, std::ios::binary);
  return f1.good() && f2.good() && f3.good() && q1.good() && q2.good() &&
         q3.good();
}

const QcalSection* FindSec(const QcalSidecar& sc, uint16_t tag, uint8_t kind,
                           uint8_t sub, uint16_t blk) {
  for (const auto& s : sc.sections) {
    if (s.tag == tag && s.site_kind == kind && s.sub_op == sub &&
        s.block_idx == blk) {
      return &s;
    }
  }
  return nullptr;
}

std::vector<float> DecodeF32Vec(const QcalSection& sec) {
  EXPECT_EQ(sec.data.size(),
            static_cast<size_t>(sec.elem_count) * 4u);
  std::vector<float> out(sec.elem_count);
  std::memcpy(out.data(), sec.data.data(), sec.data.size());
  return out;
}

float MaxAbsDiff(const std::vector<float>& a, const std::vector<float>& b) {
  EXPECT_EQ(a.size(), b.size());
  float mx = 0.0f;
  for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
    mx = std::max(mx, std::fabs(a[i] - b[i]));
  }
  return mx;
}

size_t CountInt8Diffs(const std::vector<int8_t>& a,
                      const std::vector<int8_t>& b) {
  if (a.size() != b.size()) return static_cast<size_t>(-1);
  size_t n = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    if (a[i] != b[i]) ++n;
  }
  return n;
}

// Reproduce BN fold exactly (same as loader, float32).
void TestFoldConv(const pblczero::Weights::ConvBlock& cb,
                 std::vector<float>* w, std::vector<float>* b) {
  *w = LayerAdapter(cb.weights()).as_vector();
  *b = LayerAdapter(cb.biases()).as_vector();
  auto g = LayerAdapter(cb.bn_gammas()).as_vector();
  auto be = LayerAdapter(cb.bn_betas()).as_vector();
  auto m = LayerAdapter(cb.bn_means()).as_vector();
  auto s = LayerAdapter(cb.bn_stddivs()).as_vector();
  if (w->empty()) return;
  if (be.empty()) {
    be.assign(m.size(), 0.0f);
    g.assign(m.size(), 1.0f);
  }
  if (b->empty()) b->assign(m.size(), 0.0f);
  if (!m.empty()) {
    for (size_t i = 0; i < s.size(); ++i) {
      g[i] *= 1.0f / std::sqrt(s[i] + 1e-5f);
      m[i] -= (*b)[i];
    }
    size_t out = b->size();
    size_t inp = w->size() / out;
    for (size_t o = 0; o < out; ++o) {
      for (size_t c = 0; c < inp; ++c) (*w)[o * inp + c] *= g[o];
      (*b)[o] = -g[o] * m[o] + be[o];
    }
  }
}

std::vector<int8_t> TestQuant(const std::vector<float>& w,
                              const std::vector<float>& scales) {
  size_t nout = scales.size();
  size_t per = w.size() / nout;
  std::vector<int8_t> out(w.size());
  for (size_t o = 0; o < nout; ++o) {
    for (size_t k = 0; k < per; ++k) {
      float q = std::nearbyint(w[o * per + k] / scales[o]);
      if (q > 127.0f) q = 127.0f;
      if (q < -127.0f) q = -127.0f;
      out[o * per + k] = static_cast<int8_t>(q);
    }
  }
  return out;
}

}  // namespace QcalV2Gate
TEST(QcalLoaderV2, T1_P1_DynFinal_BitExact) {
  using namespace QcalV2Gate;
  if (!FilesExistForGate()) GTEST_SKIP();
  auto loaded = LoadWeightsFromFileWithMetadata(kT1Src);
  const auto sidecar = LoadQcalFile(kT1Qcal);
  EXPECT_EQ(sidecar.format_version, 2u);
  EXPECT_EQ(sidecar.tiers_mask, 0x11u);
  EXPECT_EQ(sidecar.arch, "transformer");
  EXPECT_EQ(sidecar.site_count, 100u);
  EXPECT_EQ(sidecar.section_count, 241u);
  // Keep pristine copy for reference folds.
  WeightsFile ref = loaded.weights;
  QcalApplyStats st =
      ApplyQcalToWeights(sidecar, loaded.proto_sha256, &loaded.weights);
  EXPECT_EQ(st.sites_applied, 100u);
  // Index W sections.
  size_t w_count = 0;
  for (const auto& s : sidecar.sections) {
    if (s.tag == 0x0002) ++w_count;
  }
  EXPECT_EQ(w_count, 91u);
  EXPECT_EQ(st.layers_quantized, w_count);
  // Verify BaseWeights wiring for trunk + smolgen.
  BaseWeights bw(loaded.weights.weights());
  ASSERT_EQ(bw.encoder.size(), 10u);
  for (size_t b = 0; b < 10; ++b) {
    EXPECT_TRUE(bw.encoder[b].mha.has_qkv_int8) << b;
    EXPECT_FALSE(bw.encoder[b].mha.qkv_dynamic_act) << b;
    EXPECT_TRUE(bw.encoder[b].mha.has_dense_int8) << b;
    EXPECT_TRUE(bw.encoder[b].ffn.has_dense1_int8) << b;
    EXPECT_TRUE(bw.encoder[b].ffn.has_dense2_int8) << b;
    EXPECT_TRUE(bw.encoder[b].mha.smolgen.has_compress_int8) << b;
    EXPECT_TRUE(bw.encoder[b].mha.smolgen.has_dense1_int8) << b;
    EXPECT_TRUE(bw.encoder[b].mha.smolgen.has_dense2_int8) << b;
    EXPECT_TRUE(bw.encoder[b].mha.smolgen.compress_dynamic_act) << b;
    EXPECT_TRUE(bw.encoder[b].mha.smolgen.dense1_dynamic_act) << b;
    EXPECT_TRUE(bw.encoder[b].mha.smolgen.dense2_dynamic_act) << b;
  }
  EXPECT_TRUE(bw.has_smolgen_w_int8);
  EXPECT_TRUE(bw.smolgen_w_dynamic_act);
  // Flags preserved: Int8Calibration sites must carry DYNAMIC for smolgen.
  {
    bool found_dyn = false;
    bool found_static = false;
    for (const auto& site : loaded.weights.weights().int8_calibration().site()) {
      if (site.kind() == pblczero::Weights::Int8Site::SMOLGEN_COMPRESS) {
        EXPECT_TRUE(site.has_flags());
        EXPECT_EQ(site.flags() & 0x0001u, 0x0001u);
        found_dyn = true;
      }
      if (site.kind() == pblczero::Weights::Int8Site::ATTN_IN) {
        // Trunk static sites have no dynamic flag.
        EXPECT_TRUE(!site.has_flags() || (site.flags() & 0x0001u) == 0u);
        found_static = true;
      }
    }
    EXPECT_TRUE(found_dyn);
    EXPECT_TRUE(found_static);
  }
  // Bit-exact INT8 reconstruction vs sidecar scales + source folds.
  // For each W section, recompute ref independently and compare to loader output.
  size_t total_int_diffs = 0;
  float max_ln_diff = 0.0f;
  float max_bias_diff = 0.0f;
  // Collect smooth vectors from sidecar for ref.
  std::map<uint16_t, std::vector<float>> ffn_s, ln1_s, ln2_s;
  for (const auto& s : sidecar.sections) {
    if (s.tag != 0x0004) continue;
    if (s.site_kind == 4) ffn_s[s.block_idx] = DecodeF32Vec(s);
    if (s.site_kind == 10) ln1_s[s.block_idx] = DecodeF32Vec(s);
    if (s.site_kind == 11) ln2_s[s.block_idx] = DecodeF32Vec(s);
  }
  EXPECT_EQ(ffn_s.size(), 10u);
  EXPECT_EQ(ln1_s.size(), 10u);
  EXPECT_EQ(ln2_s.size(), 10u);
  for (const auto& sec : sidecar.sections) {
    if (sec.tag != 0x0002) continue;
    uint8_t kind = sec.site_kind;
    uint8_t sub = sec.sub_op;
    uint16_t blk = sec.block_idx;
    std::vector<float> scales = DecodeF32Vec(sec);
    // Source FP.
    std::vector<float> fp_w, fp_b;
    bool is_smolgen_ln = false;
    if (kind == 1) {
      const auto& enc = ref.weights().encoder(blk);
      const auto* lw = (sub == 1 ? &enc.mha().q_w()
                                 : (sub == 2 ? &enc.mha().k_w() : &enc.mha().v_w()));
      const auto* lb = (sub == 1 ? &enc.mha().q_b()
                                 : (sub == 2 ? &enc.mha().k_b() : &enc.mha().v_b()));
      fp_w = LayerAdapter(*lw).as_vector();
      fp_b = LayerAdapter(*lb).as_vector();
    } else if (kind == 2) {
      const auto& enc = ref.weights().encoder(blk);
      fp_w = LayerAdapter(enc.mha().dense_w()).as_vector();
      fp_b = LayerAdapter(enc.mha().dense_b()).as_vector();
    } else if (kind == 3) {
      const auto& enc = ref.weights().encoder(blk);
      fp_w = LayerAdapter(enc.ffn().dense1_w()).as_vector();
      fp_b = LayerAdapter(enc.ffn().dense1_b()).as_vector();
      const auto& s = ffn_s[blk];
      size_t dff = s.size();
      size_t din = fp_w.size() / dff;
      for (size_t c = 0; c < dff; ++c) {
        float inv = 1.0f / static_cast<float>(std::sqrt(static_cast<double>(s[c])));
        for (size_t k = 0; k < din; ++k) fp_w[c * din + k] *= inv;
        fp_b[c] *= inv;
      }
    } else if (kind == 4) {
      const auto& enc = ref.weights().encoder(blk);
      fp_w = LayerAdapter(enc.ffn().dense2_w()).as_vector();
      fp_b = LayerAdapter(enc.ffn().dense2_b()).as_vector();
      const auto& s = ffn_s[blk];
      size_t dff = s.size();
      size_t dout = fp_w.size() / dff;
      for (size_t o = 0; o < dout; ++o) {
        for (size_t c = 0; c < dff; ++c) fp_w[o * dff + c] *= s[c];
      }
    } else if (kind == 8) {
      const auto& enc = ref.weights().encoder(blk);
      fp_w = LayerAdapter(enc.mha().smolgen().compress()).as_vector();
    } else if (kind == 9) {
      const auto& enc = ref.weights().encoder(blk);
      fp_w = LayerAdapter(enc.mha().smolgen().dense1_w()).as_vector();
      fp_b = LayerAdapter(enc.mha().smolgen().dense1_b()).as_vector();
    } else if (kind == 10) {
      const auto& enc = ref.weights().encoder(blk);
      fp_w = LayerAdapter(enc.mha().smolgen().dense2_w()).as_vector();
      fp_b = LayerAdapter(enc.mha().smolgen().dense2_b()).as_vector();
      const auto& s = ln1_s[blk];
      size_t in_ch = s.size();
      size_t nout = fp_w.size() / in_ch;
      for (size_t o = 0; o < nout; ++o) {
        for (size_t j = 0; j < in_ch; ++j) fp_w[o * in_ch + j] *= s[j];
      }
      is_smolgen_ln = true;
    } else if (kind == 11) {
      fp_w = LayerAdapter(ref.weights().smolgen_w()).as_vector();
      const auto& s = ln2_s.begin()->second;
      size_t in_ch = s.size();
      size_t nout = fp_w.size() / in_ch;
      for (size_t o = 0; o < nout; ++o) {
        for (size_t j = 0; j < in_ch; ++j) fp_w[o * in_ch + j] *= s[j];
      }
    } else {
      FAIL() << "unexpected kind " << (int)kind;
    }
    // Bias delta.
    const QcalSection* bd = FindSec(sidecar, 0x0003, kind, sub, blk);
    std::vector<float> bias_exp = fp_b;
    if (bias_exp.empty() && (kind == 8 || kind == 11)) {
      bias_exp.assign(scales.size(), 0.0f);
    }
    ASSERT_EQ(bias_exp.size(), scales.size());
    if (bd != nullptr) {
      auto d = DecodeF32Vec(*bd);
      ASSERT_EQ(d.size(), bias_exp.size());
      for (size_t i = 0; i < bias_exp.size(); ++i) bias_exp[i] += d[i];
    } else {
      EXPECT_TRUE(kind == 8 || kind == 11);
    }
    // Loader output.
    const pblczero::Weights::Layer* out_w = nullptr;
    const pblczero::Weights::Layer* out_b = nullptr;
    const auto& wout = loaded.weights.weights();
    if (kind == 1) {
      const auto& enc = wout.encoder(blk);
      out_w = (sub == 1 ? &enc.mha().q_w() : (sub == 2 ? &enc.mha().k_w() : &enc.mha().v_w()));
      out_b = (sub == 1 ? &enc.mha().q_b() : (sub == 2 ? &enc.mha().k_b() : &enc.mha().v_b()));
    } else if (kind == 2) {
      out_w = &wout.encoder(blk).mha().dense_w();
      out_b = &wout.encoder(blk).mha().dense_b();
    } else if (kind == 3) {
      out_w = &wout.encoder(blk).ffn().dense1_w();
      out_b = &wout.encoder(blk).ffn().dense1_b();
    } else if (kind == 4) {
      out_w = &wout.encoder(blk).ffn().dense2_w();
      out_b = &wout.encoder(blk).ffn().dense2_b();
    } else if (kind == 8) {
      out_w = &wout.encoder(blk).mha().smolgen().compress();
    } else if (kind == 9) {
      out_w = &wout.encoder(blk).mha().smolgen().dense1_w();
      out_b = &wout.encoder(blk).mha().smolgen().dense1_b();
    } else if (kind == 10) {
      out_w = &wout.encoder(blk).mha().smolgen().dense2_w();
      out_b = &wout.encoder(blk).mha().smolgen().dense2_b();
    } else if (kind == 11) {
      out_w = &wout.smolgen_w();
    }
    ASSERT_NE(out_w, nullptr);
    EXPECT_EQ(out_w->encoding(), pblczero::Weights::Layer::INT8);
    std::vector<int8_t> got_i8 = LayerAdapter(*out_w).as_int8_vector();
    std::vector<int8_t> ref_i8 = TestQuant(fp_w, scales);
    size_t diffs = CountInt8Diffs(got_i8, ref_i8);
    EXPECT_EQ(diffs, 0u) << "kind " << (int)kind << " sub " << (int)sub << " blk " << blk;
    total_int_diffs += diffs;
    if (out_b != nullptr) {
      std::vector<float> got_b = LayerAdapter(*out_b).as_vector();
      max_bias_diff = std::max(max_bias_diff, MaxAbsDiff(got_b, bias_exp));
    }
    (void)is_smolgen_ln;
  }
  // LN1/LN2 reconstruction.
  for (uint16_t b = 0; b < 10; ++b) {
    const auto& ref_enc = ref.weights().encoder(b);
    const auto& out_enc = loaded.weights.weights().encoder(b);
    std::vector<float> ref_g1 = LayerAdapter(ref_enc.mha().smolgen().ln1_gammas()).as_vector();
    std::vector<float> got_g1 = LayerAdapter(out_enc.mha().smolgen().ln1_gammas()).as_vector();
    const auto& s1 = ln1_s[b];
    for (size_t i = 0; i < ref_g1.size(); ++i) ref_g1[i] /= s1[i];
    max_ln_diff = std::max(max_ln_diff, MaxAbsDiff(got_g1, ref_g1));
    std::vector<float> ref_g2 = LayerAdapter(ref_enc.mha().smolgen().ln2_gammas()).as_vector();
    std::vector<float> got_g2 = LayerAdapter(out_enc.mha().smolgen().ln2_gammas()).as_vector();
    const auto& s2 = ln2_s[b];
    for (size_t i = 0; i < ref_g2.size(); ++i) ref_g2[i] /= s2[i % 256];
    max_ln_diff = std::max(max_ln_diff, MaxAbsDiff(got_g2, ref_g2));
  }
  EXPECT_EQ(total_int_diffs, 0u);
  EXPECT_LE(max_bias_diff, 1e-6f) << max_bias_diff;
  EXPECT_LE(max_ln_diff, 1e-6f) << max_ln_diff;
}

TEST(QcalLoaderV2, T74_P2_DynFix_BitExact) {
  using namespace QcalV2Gate;
  if (!FilesExistForGate()) GTEST_SKIP();
  auto loaded = LoadWeightsFromFileWithMetadata(kT74Src);
  const auto sidecar = LoadQcalFile(kT74Qcal);
  EXPECT_EQ(sidecar.format_version, 2u);
  EXPECT_EQ(sidecar.tiers_mask, 0x11u);
  EXPECT_EQ(sidecar.arch, "resnet");
  EXPECT_EQ(sidecar.site_count, 22u);
  EXPECT_EQ(sidecar.section_count, 64u);
  WeightsFile ref = loaded.weights;
  QcalApplyStats st =
      ApplyQcalToWeights(sidecar, loaded.proto_sha256, &loaded.weights);
  EXPECT_EQ(st.sites_applied, 22u);
  size_t w_count = 0;
  for (const auto& s : sidecar.sections) {
    if (s.tag == 0x0002) ++w_count;
  }
  EXPECT_EQ(w_count, 22u);
  EXPECT_EQ(st.layers_quantized, w_count);
  BaseWeights bw(loaded.weights.weights());
  LegacyWeights lw(loaded.weights.weights());
  ASSERT_EQ(bw.residual.size(), 10u);
  for (size_t b = 0; b < 10; ++b) {
    EXPECT_TRUE(bw.residual[b].conv1.has_int8) << b;
    EXPECT_FALSE(bw.residual[b].conv1.dynamic_act) << b;
    EXPECT_TRUE(bw.residual[b].conv2.has_int8) << b;
  }
  EXPECT_TRUE(lw.policy1.has_int8);
  EXPECT_TRUE(lw.policy1.dynamic_act);
  EXPECT_TRUE(lw.policy.has_int8);
  EXPECT_TRUE(lw.policy.dynamic_act);
  // Flags preserved.
  for (const auto& site : loaded.weights.weights().int8_calibration().site()) {
    if (site.kind() == pblczero::Weights::Int8Site::POLICY_CONV1) {
      EXPECT_EQ(site.flags() & 0x0001u, 0x0001u);
    }
    if (site.kind() == pblczero::Weights::Int8Site::RESIDUAL_CONV1) {
      EXPECT_TRUE(!site.has_flags() || (site.flags() & 0x0001u) == 0u);
    }
  }
  // Bit-exact INT8 + bias <=1e-6.
  size_t total_diffs = 0;
  float max_bias = 0.0f;
  for (const auto& sec : sidecar.sections) {
    if (sec.tag != 0x0002) continue;
    uint8_t kind = sec.site_kind;
    uint8_t sub = sec.sub_op;
    uint16_t blk = sec.block_idx;
    std::vector<float> scales = DecodeF32Vec(sec);
    std::vector<float> fp_w, fp_b;
    if (kind == 5) {
      TestFoldConv(ref.weights().residual(blk).conv1(), &fp_w, &fp_b);
    } else if (kind == 6) {
      TestFoldConv(ref.weights().residual(blk).conv2(), &fp_w, &fp_b);
    } else if (kind == 12) {
      TestFoldConv(ref.weights().policy1(), &fp_w, &fp_b);
    } else if (kind == 13) {
      TestFoldConv(ref.weights().policy(), &fp_w, &fp_b);
    } else {
      FAIL() << "unexpected kind " << (int)kind;
    }
    const QcalSection* bd = FindSec(sidecar, 0x0003, kind, sub, blk);
    ASSERT_NE(bd, nullptr);
    auto d = DecodeF32Vec(*bd);
    ASSERT_EQ(d.size(), fp_b.size());
    for (size_t i = 0; i < fp_b.size(); ++i) fp_b[i] += d[i];
    const pblczero::Weights::Layer* out_w = nullptr;
    const pblczero::Weights::Layer* out_b = nullptr;
    const auto& wout = loaded.weights.weights();
    if (kind == 5) {
      out_w = &wout.residual(blk).conv1().weights();
      out_b = &wout.residual(blk).conv1().biases();
    } else if (kind == 6) {
      out_w = &wout.residual(blk).conv2().weights();
      out_b = &wout.residual(blk).conv2().biases();
    } else if (kind == 12) {
      out_w = &wout.policy1().weights();
      out_b = &wout.policy1().biases();
    } else if (kind == 13) {
      out_w = &wout.policy().weights();
      out_b = &wout.policy().biases();
    }
    ASSERT_NE(out_w, nullptr);
    auto got_i8 = LayerAdapter(*out_w).as_int8_vector();
    auto ref_i8 = TestQuant(fp_w, scales);
    size_t diffs = CountInt8Diffs(got_i8, ref_i8);
    EXPECT_EQ(diffs, 0u) << "kind " << (int)kind << " blk " << blk;
    total_diffs += diffs;
    auto got_b = LayerAdapter(*out_b).as_vector();
    max_bias = std::max(max_bias, MaxAbsDiff(got_b, fp_b));
  }
  EXPECT_EQ(total_diffs, 0u);
  EXPECT_LE(max_bias, 1e-6f);
}
TEST(QcalLoaderV2, T79_P2_DynFix_BitExact) {
  using namespace QcalV2Gate;
  if (!FilesExistForGate()) GTEST_SKIP();
  auto loaded = LoadWeightsFromFileWithMetadata(kT79Src);
  const auto sidecar = LoadQcalFile(kT79Qcal);
  EXPECT_EQ(sidecar.format_version, 2u);
  EXPECT_EQ(sidecar.tiers_mask, 0x11u);
  EXPECT_EQ(sidecar.arch, "resnet");
  EXPECT_EQ(sidecar.site_count, 33u);
  EXPECT_EQ(sidecar.section_count, 96u);
  WeightsFile ref = loaded.weights;
  QcalApplyStats st =
      ApplyQcalToWeights(sidecar, loaded.proto_sha256, &loaded.weights);
  EXPECT_EQ(st.sites_applied, 33u);
  size_t w_count = 0;
  for (const auto& s : sidecar.sections) {
    if (s.tag == 0x0002) ++w_count;
  }
  EXPECT_EQ(w_count, 33u);
  BaseWeights bw(loaded.weights.weights());
  LegacyWeights lw(loaded.weights.weights());
  ASSERT_EQ(bw.residual.size(), 15u);
  for (size_t b = 0; b < 15; ++b) {
    EXPECT_TRUE(bw.residual[b].conv1.has_int8) << b;
    EXPECT_TRUE(bw.residual[b].conv2.has_int8) << b;
  }
  EXPECT_TRUE(lw.has_attn_pol_int8);
  EXPECT_TRUE(lw.attn_pol_dynamic_act);
  EXPECT_FALSE(lw.ip_pol_w_i8.empty());
  EXPECT_FALSE(lw.ip2_pol_w_i8.empty());
  EXPECT_FALSE(lw.ip3_pol_w_i8.empty());
  // Bit-exact for trunk + attn_pol.
  size_t total_diffs = 0;
  float max_bias = 0.0f;
  for (const auto& sec : sidecar.sections) {
    if (sec.tag != 0x0002) continue;
    uint8_t kind = sec.site_kind;
    uint8_t sub = sec.sub_op;
    uint16_t blk = sec.block_idx;
    std::vector<float> scales = DecodeF32Vec(sec);
    std::vector<float> fp_w, fp_b;
    if (kind == 5) {
      TestFoldConv(ref.weights().residual(blk).conv1(), &fp_w, &fp_b);
    } else if (kind == 6) {
      TestFoldConv(ref.weights().residual(blk).conv2(), &fp_w, &fp_b);
    } else if (kind == 14) {
      fp_w = LayerAdapter(ref.weights().ip_pol_w()).as_vector();
      fp_b = LayerAdapter(ref.weights().ip_pol_b()).as_vector();
    } else if (kind == 15 && sub == 1) {
      fp_w = LayerAdapter(ref.weights().ip2_pol_w()).as_vector();
      fp_b = LayerAdapter(ref.weights().ip2_pol_b()).as_vector();
    } else if (kind == 15 && sub == 2) {
      fp_w = LayerAdapter(ref.weights().ip3_pol_w()).as_vector();
      fp_b = LayerAdapter(ref.weights().ip3_pol_b()).as_vector();
    } else {
      FAIL() << "unexpected kind " << (int)kind << " sub " << (int)sub;
    }
    const QcalSection* bd = FindSec(sidecar, 0x0003, kind, sub, blk);
    ASSERT_NE(bd, nullptr);
    auto d = DecodeF32Vec(*bd);
    ASSERT_EQ(d.size(), fp_b.size());
    for (size_t i = 0; i < fp_b.size(); ++i) fp_b[i] += d[i];
    const pblczero::Weights::Layer* out_w = nullptr;
    const pblczero::Weights::Layer* out_b = nullptr;
    const auto& wout = loaded.weights.weights();
    if (kind == 5) {
      out_w = &wout.residual(blk).conv1().weights();
      out_b = &wout.residual(blk).conv1().biases();
    } else if (kind == 6) {
      out_w = &wout.residual(blk).conv2().weights();
      out_b = &wout.residual(blk).conv2().biases();
    } else if (kind == 14) {
      out_w = &wout.ip_pol_w();
      out_b = &wout.ip_pol_b();
    } else if (kind == 15 && sub == 1) {
      out_w = &wout.ip2_pol_w();
      out_b = &wout.ip2_pol_b();
    } else if (kind == 15 && sub == 2) {
      out_w = &wout.ip3_pol_w();
      out_b = &wout.ip3_pol_b();
    }
    ASSERT_NE(out_w, nullptr);
    auto got_i8 = LayerAdapter(*out_w).as_int8_vector();
    auto ref_i8 = TestQuant(fp_w, scales);
    size_t diffs = CountInt8Diffs(got_i8, ref_i8);
    EXPECT_EQ(diffs, 0u) << "kind " << (int)kind << " sub " << (int)sub;
    total_diffs += diffs;
    auto got_b = LayerAdapter(*out_b).as_vector();
    max_bias = std::max(max_bias, MaxAbsDiff(got_b, fp_b));
  }
  EXPECT_EQ(total_diffs, 0u);
  EXPECT_LE(max_bias, 1e-6f);
}
TEST(QcalLoaderV2, T1_FullDynFix_BitExact) {
  using namespace QcalV2Gate;
  {
    std::ifstream f1(kT1Src, std::ios::binary);
    std::ifstream q1(kT1FullQcal, std::ios::binary);
    if (!f1.good() || !q1.good()) GTEST_SKIP();
  }
  auto loaded = LoadWeightsFromFileWithMetadata(kT1Src);
  const auto sidecar = LoadQcalFile(kT1FullQcal);
  EXPECT_EQ(sidecar.format_version, 2u);
  EXPECT_EQ(sidecar.tiers_mask, 0x11u);
  EXPECT_EQ(sidecar.arch, "transformer");
  EXPECT_EQ(sidecar.site_count, 111u);
  EXPECT_EQ(sidecar.section_count, 288u);
  WeightsFile ref = loaded.weights;
  QcalApplyStats st =
      ApplyQcalToWeights(sidecar, loaded.proto_sha256, &loaded.weights);
  EXPECT_EQ(st.sites_applied, 111u);
  size_t w_count = 0;
  for (const auto& s : sidecar.sections) {
    if (s.tag == 0x0002) ++w_count;
  }
  EXPECT_EQ(w_count, 102u);
  EXPECT_EQ(st.layers_quantized, w_count);
  // Wire check: trunk + smolgen + heads.
  BaseWeights bw(loaded.weights.weights());
  LegacyWeights lw(loaded.weights.weights());
  MultiHeadWeights mw(loaded.weights.weights());
  ASSERT_EQ(bw.encoder.size(), 10u);
  for (size_t b = 0; b < 10; ++b) {
    EXPECT_TRUE(bw.encoder[b].mha.has_qkv_int8) << b;
    EXPECT_FALSE(bw.encoder[b].mha.qkv_dynamic_act) << b;
    EXPECT_TRUE(bw.encoder[b].mha.has_dense_int8) << b;
    EXPECT_TRUE(bw.encoder[b].ffn.has_dense1_int8) << b;
    EXPECT_TRUE(bw.encoder[b].ffn.has_dense2_int8) << b;
    EXPECT_TRUE(bw.encoder[b].mha.smolgen.has_compress_int8) << b;
    EXPECT_TRUE(bw.encoder[b].mha.smolgen.has_dense1_int8) << b;
    EXPECT_TRUE(bw.encoder[b].mha.smolgen.has_dense2_int8) << b;
    EXPECT_TRUE(bw.encoder[b].mha.smolgen.compress_dynamic_act) << b;
    EXPECT_TRUE(bw.encoder[b].mha.smolgen.dense1_dynamic_act) << b;
    EXPECT_TRUE(bw.encoder[b].mha.smolgen.dense2_dynamic_act) << b;
  }
  EXPECT_TRUE(bw.has_smolgen_w_int8);
  EXPECT_TRUE(bw.smolgen_w_dynamic_act);
  // ip_emb SQ109, static.
  EXPECT_TRUE(bw.has_ip_emb_int8);
  EXPECT_TRUE(bw.ip_emb_sq109);
  EXPECT_FALSE(bw.ip_emb_dynamic_act);
  EXPECT_FALSE(bw.ip_emb_w_i8.empty());
  EXPECT_EQ(bw.ip_emb_w_scales.size(), 256u);
  // attn_pol: all dynamic in the reference.
  EXPECT_TRUE(lw.has_attn_pol_int8);
  EXPECT_TRUE(lw.attn_pol_dynamic_act);
  EXPECT_TRUE(lw.has_ip4_pol_int8);
  EXPECT_TRUE(lw.ip4_pol_dynamic_act);
  EXPECT_FALSE(lw.ip_pol_w_i8.empty());
  EXPECT_FALSE(lw.ip2_pol_w_i8.empty());
  EXPECT_FALSE(lw.ip3_pol_w_i8.empty());
  EXPECT_FALSE(lw.ip4_pol_w_i8.empty());
  // Value head: sub0/1 static, sub2 dynamic.
  EXPECT_TRUE(lw.has_ip_val_int8);
  EXPECT_FALSE(lw.ip_val_dynamic_act);
  EXPECT_TRUE(lw.has_ip1_val_int8);
  EXPECT_FALSE(lw.ip1_val_dynamic_act);
  EXPECT_TRUE(lw.has_ip2_val_int8);
  EXPECT_TRUE(lw.ip2_val_dynamic_act);
  // MLH head (BaseWeights): sub0/1 static, sub2 dynamic.
  EXPECT_TRUE(bw.has_ip_mov_int8);
  EXPECT_FALSE(bw.ip_mov_dynamic_act);
  EXPECT_TRUE(bw.has_ip1_mov_int8);
  EXPECT_FALSE(bw.ip1_mov_dynamic_act);
  EXPECT_TRUE(bw.has_ip2_mov_int8);
  EXPECT_TRUE(bw.ip2_mov_dynamic_act);
  // MultiHead mirror (single-head fallback).
  {
    auto it = mw.policy_heads.find("vanilla");
    ASSERT_NE(it, mw.policy_heads.end());
    EXPECT_TRUE(it->second.has_attn_pol_int8);
    EXPECT_TRUE(it->second.has_ip4_pol_int8);
    auto jt = mw.value_heads.find("winner");
    ASSERT_NE(jt, mw.value_heads.end());
    EXPECT_TRUE(jt->second.has_ip_val_int8);
    EXPECT_TRUE(jt->second.has_ip1_val_int8);
    EXPECT_TRUE(jt->second.has_ip2_val_int8);
  }
  // Flags preserved in proto sites.
  {
    bool found_sq109 = false;
    bool found_smolgen_dyn = false;
    bool found_trunk_static = false;
    bool found_qk_dyn = false;
    bool found_val_static = false;
    bool found_val_dyn = false;
    bool found_mlh_static = false;
    bool found_mlh_dyn = false;
    for (const auto& site : loaded.weights.weights().int8_calibration().site()) {
      if (site.kind() == pblczero::Weights::Int8Site::IP_EMB) {
        EXPECT_TRUE(site.has_flags());
        EXPECT_EQ(site.flags() & 0x0002u, 0x0002u);
        found_sq109 = true;
      }
      if (site.kind() == pblczero::Weights::Int8Site::SMOLGEN_COMPRESS) {
        EXPECT_EQ(site.flags() & 0x0001u, 0x0001u);
        found_smolgen_dyn = true;
      }
      if (site.kind() == pblczero::Weights::Int8Site::ATTN_IN) {
        EXPECT_TRUE(!site.has_flags() || (site.flags() & 0x0001u) == 0u);
        found_trunk_static = true;
      }
      if (site.kind() == pblczero::Weights::Int8Site::ATTN_POL_QK) {
        EXPECT_EQ(site.flags() & 0x0001u, 0x0001u);
        found_qk_dyn = true;
      }
      if (site.kind() == pblczero::Weights::Int8Site::VALUE_HEAD) {
        if (site.block() == 2) {
          EXPECT_EQ(site.flags() & 0x0001u, 0x0001u);
          found_val_dyn = true;
        } else {
          EXPECT_TRUE(!site.has_flags() || (site.flags() & 0x0001u) == 0u);
          found_val_static = true;
        }
      }
      if (site.kind() == pblczero::Weights::Int8Site::MLH_HEAD) {
        if (site.block() == 2) {
          EXPECT_EQ(site.flags() & 0x0001u, 0x0001u);
          found_mlh_dyn = true;
        } else {
          EXPECT_TRUE(!site.has_flags() || (site.flags() & 0x0001u) == 0u);
          found_mlh_static = true;
        }
      }
    }
    EXPECT_TRUE(found_sq109);
    EXPECT_TRUE(found_smolgen_dyn);
    EXPECT_TRUE(found_trunk_static);
    EXPECT_TRUE(found_qk_dyn);
    EXPECT_TRUE(found_val_static);
    EXPECT_TRUE(found_val_dyn);
    EXPECT_TRUE(found_mlh_static);
    EXPECT_TRUE(found_mlh_dyn);
  }
  // Bit-exact INT8 reconstruction vs sidecar + source folds.
  std::map<uint16_t, std::vector<float>> ffn_s, ln1_s, ln2_s;
  for (const auto& s : sidecar.sections) {
    if (s.tag != 0x0004) continue;
    if (s.site_kind == 4) ffn_s[s.block_idx] = DecodeF32Vec(s);
    if (s.site_kind == 10) ln1_s[s.block_idx] = DecodeF32Vec(s);
    if (s.site_kind == 11) ln2_s[s.block_idx] = DecodeF32Vec(s);
  }
  EXPECT_EQ(ffn_s.size(), 10u);
  EXPECT_EQ(ln1_s.size(), 10u);
  EXPECT_EQ(ln2_s.size(), 10u);
  size_t total_int_diffs = 0;
  float max_bias_diff = 0.0f;
  float max_ln_diff = 0.0f;
  bool saw_ip_emb_sq109 = false;
  for (const auto& sec : sidecar.sections) {
    if (sec.tag != 0x0002) continue;
    uint8_t kind = sec.site_kind;
    uint8_t sub = sec.sub_op;
    uint16_t blk = sec.block_idx;
    std::vector<float> scales = DecodeF32Vec(sec);
    std::vector<float> fp_w, fp_b;
    if (kind == 1) {
      const auto& enc = ref.weights().encoder(blk);
      const auto* lw_ptr = (sub == 1 ? &enc.mha().q_w()
                                     : (sub == 2 ? &enc.mha().k_w() : &enc.mha().v_w()));
      const auto* lb_ptr = (sub == 1 ? &enc.mha().q_b()
                                     : (sub == 2 ? &enc.mha().k_b() : &enc.mha().v_b()));
      fp_w = LayerAdapter(*lw_ptr).as_vector();
      fp_b = LayerAdapter(*lb_ptr).as_vector();
    } else if (kind == 2) {
      const auto& enc = ref.weights().encoder(blk);
      fp_w = LayerAdapter(enc.mha().dense_w()).as_vector();
      fp_b = LayerAdapter(enc.mha().dense_b()).as_vector();
    } else if (kind == 3) {
      const auto& enc = ref.weights().encoder(blk);
      fp_w = LayerAdapter(enc.ffn().dense1_w()).as_vector();
      fp_b = LayerAdapter(enc.ffn().dense1_b()).as_vector();
      const auto& s = ffn_s[blk];
      size_t dff = s.size();
      size_t din = fp_w.size() / dff;
      for (size_t c = 0; c < dff; ++c) {
        float inv = 1.0f / static_cast<float>(std::sqrt(static_cast<double>(s[c])));
        for (size_t k = 0; k < din; ++k) fp_w[c * din + k] *= inv;
        fp_b[c] *= inv;
      }
    } else if (kind == 4) {
      const auto& enc = ref.weights().encoder(blk);
      fp_w = LayerAdapter(enc.ffn().dense2_w()).as_vector();
      fp_b = LayerAdapter(enc.ffn().dense2_b()).as_vector();
      const auto& s = ffn_s[blk];
      size_t dff = s.size();
      size_t dout = fp_w.size() / dff;
      for (size_t o = 0; o < dout; ++o) {
        for (size_t c = 0; c < dff; ++c) fp_w[o * dff + c] *= s[c];
      }
    } else if (kind == 8) {
      const auto& enc = ref.weights().encoder(blk);
      fp_w = LayerAdapter(enc.mha().smolgen().compress()).as_vector();
    } else if (kind == 9) {
      const auto& enc = ref.weights().encoder(blk);
      fp_w = LayerAdapter(enc.mha().smolgen().dense1_w()).as_vector();
      fp_b = LayerAdapter(enc.mha().smolgen().dense1_b()).as_vector();
    } else if (kind == 10) {
      const auto& enc = ref.weights().encoder(blk);
      fp_w = LayerAdapter(enc.mha().smolgen().dense2_w()).as_vector();
      fp_b = LayerAdapter(enc.mha().smolgen().dense2_b()).as_vector();
      const auto& s = ln1_s[blk];
      size_t in_ch = s.size();
      size_t nout = fp_w.size() / in_ch;
      for (size_t o = 0; o < nout; ++o) {
        for (size_t j = 0; j < in_ch; ++j) fp_w[o * in_ch + j] *= s[j];
      }
    } else if (kind == 11) {
      fp_w = LayerAdapter(ref.weights().smolgen_w()).as_vector();
      const auto& s = ln2_s.begin()->second;
      size_t in_ch = s.size();
      size_t nout = fp_w.size() / in_ch;
      for (size_t o = 0; o < nout; ++o) {
        for (size_t j = 0; j < in_ch; ++j) fp_w[o * in_ch + j] *= s[j];
      }
    } else if (kind == 14) {
      fp_w = LayerAdapter(ref.weights().ip_pol_w()).as_vector();
      fp_b = LayerAdapter(ref.weights().ip_pol_b()).as_vector();
    } else if (kind == 15) {
      if (sub == 1) {
        fp_w = LayerAdapter(ref.weights().ip2_pol_w()).as_vector();
        fp_b = LayerAdapter(ref.weights().ip2_pol_b()).as_vector();
      } else if (sub == 2) {
        fp_w = LayerAdapter(ref.weights().ip3_pol_w()).as_vector();
        fp_b = LayerAdapter(ref.weights().ip3_pol_b()).as_vector();
      } else if (sub == 3) {
        // Promotion is weight-only (no ip4_pol_b in proto).
        // Proto flat is already [out=4,in=256] row-major, matching the
        // loader (which quantizes per proto row). No transpose.
        fp_w = LayerAdapter(ref.weights().ip4_pol_w()).as_vector();
        ASSERT_EQ(fp_w.size(), 1024u);
        fp_b.assign(4, 0.0f);
      } else {
        FAIL() << "bad sub kind15";
      }
    } else if (kind == 16) {
      // Proto flat [out=256,in=176]; ONNX [in=176,out=256].
      // Source flat is proto order; SQ109 scales proto column 109.
      fp_w = LayerAdapter(ref.weights().ip_emb_w()).as_vector();
      fp_b = LayerAdapter(ref.weights().ip_emb_b()).as_vector();
      ASSERT_EQ(fp_w.size(), 256u * 176u);
      const QcalSection* ws = FindSec(sidecar, 0x0002, kind, sub, blk);
      ASSERT_NE(ws, nullptr);
      if ((ws->flags & 0x0002u) != 0u) {
        for (size_t o = 0; o < 256; ++o) fp_w[o * 176u + 109u] *= 100.0f;
        saw_ip_emb_sq109 = true;
      }
    } else if (kind == 19) {
      if (sub == 0) {
        fp_w = LayerAdapter(ref.weights().ip_val_w()).as_vector();
        fp_b = LayerAdapter(ref.weights().ip_val_b()).as_vector();
      } else if (sub == 1) {
        fp_w = LayerAdapter(ref.weights().ip1_val_w()).as_vector();
        fp_b = LayerAdapter(ref.weights().ip1_val_b()).as_vector();
      } else if (sub == 2) {
        fp_w = LayerAdapter(ref.weights().ip2_val_w()).as_vector();
        fp_b = LayerAdapter(ref.weights().ip2_val_b()).as_vector();
      } else {
        FAIL() << "bad sub kind19";
      }
    } else if (kind == 20) {
      if (sub == 0) {
        fp_w = LayerAdapter(ref.weights().ip_mov_w()).as_vector();
        fp_b = LayerAdapter(ref.weights().ip_mov_b()).as_vector();
      } else if (sub == 1) {
        fp_w = LayerAdapter(ref.weights().ip1_mov_w()).as_vector();
        fp_b = LayerAdapter(ref.weights().ip1_mov_b()).as_vector();
      } else if (sub == 2) {
        fp_w = LayerAdapter(ref.weights().ip2_mov_w()).as_vector();
        fp_b = LayerAdapter(ref.weights().ip2_mov_b()).as_vector();
      } else {
        FAIL() << "bad sub kind20";
      }
    } else {
      FAIL() << "unexpected kind " << (int)kind;
    }
    std::vector<float> bias_exp = fp_b;
    if (bias_exp.empty() && (kind == 8 || kind == 11 || (kind == 15 && sub == 3))) {
      bias_exp.assign(scales.size(), 0.0f);
    }
    ASSERT_EQ(bias_exp.size(), scales.size())
        << "kind " << (int)kind << " sub " << (int)sub;
    // Bias deltas for biasless kinds 8/11 (and promo sub3) are dead on commit
    // (no bias layer); the biasless variant strips them with no numeric effect.
    // For the verbatim reference they are present but ignored for INT8.
    const QcalSection* bd = FindSec(sidecar, 0x0003, kind, sub, blk);
    if (bd != nullptr && !(kind == 8 || kind == 11 || (kind == 15 && sub == 3))) {
      auto d = DecodeF32Vec(*bd);
      ASSERT_EQ(d.size(), bias_exp.size());
      for (size_t i = 0; i < bias_exp.size(); ++i) bias_exp[i] += d[i];
    } else if (bd == nullptr) {
      EXPECT_TRUE(kind == 8 || kind == 11 || (kind == 15 && sub == 3) ||
                  (kind == 11 && blk == 0xFFFF))
          << "missing bias_delta kind " << (int)kind;
    }
    const pblczero::Weights::Layer* out_w = nullptr;
    const pblczero::Weights::Layer* out_b = nullptr;
    const auto& wout = loaded.weights.weights();
    if (kind == 1) {
      const auto& enc = wout.encoder(blk);
      out_w = (sub == 1 ? &enc.mha().q_w() : (sub == 2 ? &enc.mha().k_w() : &enc.mha().v_w()));
      out_b = (sub == 1 ? &enc.mha().q_b() : (sub == 2 ? &enc.mha().k_b() : &enc.mha().v_b()));
    } else if (kind == 2) {
      out_w = &wout.encoder(blk).mha().dense_w();
      out_b = &wout.encoder(blk).mha().dense_b();
    } else if (kind == 3) {
      out_w = &wout.encoder(blk).ffn().dense1_w();
      out_b = &wout.encoder(blk).ffn().dense1_b();
    } else if (kind == 4) {
      out_w = &wout.encoder(blk).ffn().dense2_w();
      out_b = &wout.encoder(blk).ffn().dense2_b();
    } else if (kind == 8) {
      out_w = &wout.encoder(blk).mha().smolgen().compress();
    } else if (kind == 9) {
      out_w = &wout.encoder(blk).mha().smolgen().dense1_w();
      out_b = &wout.encoder(blk).mha().smolgen().dense1_b();
    } else if (kind == 10) {
      out_w = &wout.encoder(blk).mha().smolgen().dense2_w();
      out_b = &wout.encoder(blk).mha().smolgen().dense2_b();
    } else if (kind == 11) {
      out_w = &wout.smolgen_w();
    } else if (kind == 14) {
      out_w = &wout.ip_pol_w();
      out_b = &wout.ip_pol_b();
    } else if (kind == 15) {
      if (sub == 1) {
        out_w = &wout.ip2_pol_w();
        out_b = &wout.ip2_pol_b();
      } else if (sub == 2) {
        out_w = &wout.ip3_pol_w();
        out_b = &wout.ip3_pol_b();
      } else if (sub == 3) {
        out_w = &wout.ip4_pol_w();
      }
    } else if (kind == 16) {
      out_w = &wout.ip_emb_w();
      out_b = &wout.ip_emb_b();
    } else if (kind == 19) {
      if (sub == 0) {
        out_w = &wout.ip_val_w();
        out_b = &wout.ip_val_b();
      } else if (sub == 1) {
        out_w = &wout.ip1_val_w();
        out_b = &wout.ip1_val_b();
      } else if (sub == 2) {
        out_w = &wout.ip2_val_w();
        out_b = &wout.ip2_val_b();
      }
    } else if (kind == 20) {
      if (sub == 0) {
        out_w = &wout.ip_mov_w();
        out_b = &wout.ip_mov_b();
      } else if (sub == 1) {
        out_w = &wout.ip1_mov_w();
        out_b = &wout.ip1_mov_b();
      } else if (sub == 2) {
        out_w = &wout.ip2_mov_w();
        out_b = &wout.ip2_mov_b();
      }
    }
    ASSERT_NE(out_w, nullptr);
    EXPECT_EQ(out_w->encoding(), pblczero::Weights::Layer::INT8);
    std::vector<int8_t> got_i8 = LayerAdapter(*out_w).as_int8_vector();
    // For promo sub3 the proto flat is transposed vs ONNX program order;
    // loader quantizes in proto order, so recompute ref in proto order too.
    std::vector<int8_t> ref_i8 = TestQuant(fp_w, scales);
    size_t diffs = CountInt8Diffs(got_i8, ref_i8);
    EXPECT_EQ(diffs, 0u) << "kind " << (int)kind << " sub " << (int)sub << " blk " << blk;
    total_int_diffs += diffs;
    if (out_b != nullptr) {
      std::vector<float> got_b = LayerAdapter(*out_b).as_vector();
      max_bias_diff = std::max(max_bias_diff, MaxAbsDiff(got_b, bias_exp));
    }
  }
  EXPECT_TRUE(saw_ip_emb_sq109);
  for (uint16_t b = 0; b < 10; ++b) {
    const auto& ref_enc = ref.weights().encoder(b);
    const auto& out_enc = loaded.weights.weights().encoder(b);
    std::vector<float> ref_g1 = LayerAdapter(ref_enc.mha().smolgen().ln1_gammas()).as_vector();
    std::vector<float> got_g1 = LayerAdapter(out_enc.mha().smolgen().ln1_gammas()).as_vector();
    const auto& s1 = ln1_s[b];
    for (size_t i = 0; i < ref_g1.size(); ++i) ref_g1[i] /= s1[i];
    max_ln_diff = std::max(max_ln_diff, MaxAbsDiff(got_g1, ref_g1));
    std::vector<float> ref_g2 = LayerAdapter(ref_enc.mha().smolgen().ln2_gammas()).as_vector();
    std::vector<float> got_g2 = LayerAdapter(out_enc.mha().smolgen().ln2_gammas()).as_vector();
    const auto& s2 = ln2_s[b];
    for (size_t i = 0; i < ref_g2.size(); ++i) ref_g2[i] /= s2[i % 256];
    max_ln_diff = std::max(max_ln_diff, MaxAbsDiff(got_g2, ref_g2));
  }
  EXPECT_EQ(total_int_diffs, 0u);
  EXPECT_LE(max_bias_diff, 1e-6f) << max_bias_diff;
  EXPECT_LE(max_ln_diff, 1e-6f) << max_ln_diff;
  // Explicit rule50>=10 guard: SQ109 must not blow up 100x.
  // FP32 fallback (BaseWeights ip_emb_w divided back by 100) must match the
  // pristine source, and INT8 math with divided input must also match.
  {
    std::vector<float> ref_w = LayerAdapter(ref.weights().ip_emb_w()).as_vector();
    ASSERT_EQ(ref_w.size(), 256u * 176u);
    ASSERT_EQ(bw.ip_emb_w.size(), ref_w.size());
    float max_fp_diff = 0.0f;
    for (size_t i = 0; i < ref_w.size(); ++i) {
      max_fp_diff = std::max(max_fp_diff, std::fabs(bw.ip_emb_w[i] - ref_w[i]));
    }
    // Dequantized+divided weights carry quantization noise but must be far
    // from a 100x blowup (tolerance generous to cover INT8 rounding).
    EXPECT_LT(max_fp_diff, 0.5f) << max_fp_diff;
    // Column 109 specifically must be restored, not 100x.
    for (size_t o = 0; o < 256; ++o) {
      float r = ref_w[o * 176u + 109u];
      float q = bw.ip_emb_w[o * 176u + 109u];
      EXPECT_NEAR(q, r, 0.5f) << "o=" << o;
      EXPECT_LT(std::fabs(q), std::fabs(r) * 2.0f + 1.0f) << "o=" << o;
    }
    // Synthetic rule50>=10 input: plane 109 = 50, others = 1.
    // Ref output (original weights, original input) vs qcal FP32 (divided
    // weights, original input) vs INT8 (x100 weights, divided input).
    std::vector<float> in(176, 1.0f);
    in[109] = 50.0f;
    std::vector<float> ref_out(256, 0.0f), q_out(256, 0.0f);
    for (size_t o = 0; o < 256; ++o) {
      double acc_r = 0.0, acc_q = 0.0;
      for (size_t k = 0; k < 176; ++k) {
        acc_r += static_cast<double>(in[k]) * ref_w[o * 176 + k];
        acc_q += static_cast<double>(in[k]) * bw.ip_emb_w[o * 176 + k];
      }
      ref_out[o] = static_cast<float>(acc_r);
      q_out[o] = static_cast<float>(acc_q);
    }
    float max_out_diff = 0.0f;
    float max_out_abs = 0.0f;
    for (size_t o = 0; o < 256; ++o) {
      max_out_diff = std::max(max_out_diff, std::fabs(q_out[o] - ref_out[o]));
      max_out_abs = std::max(max_out_abs, std::fabs(ref_out[o]));
    }
    // Must not be 100x: diff must be << 99x output magnitude.
    EXPECT_LT(max_out_diff, max_out_abs * 0.05f + 5.0f)
        << "diff=" << max_out_diff << " abs=" << max_out_abs;
    // INT8 path: x100 weights (dequant from INT8) with input/100.
    ASSERT_EQ(bw.ip_emb_w_i8.size(), 256u * 176u);
    std::vector<float> w_x100(256 * 176, 0.0f);
    for (size_t o = 0; o < 256; ++o) {
      float sc = bw.ip_emb_w_scales[o];
      for (size_t k = 0; k < 176; ++k) {
        w_x100[o * 176 + k] =
            static_cast<float>(bw.ip_emb_w_i8[o * 176 + k]) * sc;
      }
    }
    std::vector<float> in_div = in;
    in_div[109] /= 100.0f;
    float max_i8_diff = 0.0f;
    for (size_t o = 0; o < 256; ++o) {
      double acc = 0.0;
      for (size_t k = 0; k < 176; ++k) acc += in_div[k] * w_x100[o * 176 + k];
      max_i8_diff =
          std::max(max_i8_diff, static_cast<float>(std::fabs(acc - ref_out[o])));
    }
    EXPECT_LT(max_i8_diff, max_out_abs * 0.10f + 10.0f)
        << "i8diff=" << max_i8_diff;
  }
}
TEST(QcalLoaderV2, RejectsHashMismatchAndCorruptPayload) {
  using namespace QcalV2Gate;
  if (!FilesExistForGate()) GTEST_SKIP();
  auto loaded = LoadWeightsFromFileWithMetadata(kT74Src);
  const auto sidecar = LoadQcalFile(kT74Qcal);
  // Hash mismatch must abort without mutating.
  {
    WeightsFile copy = loaded.weights;
    std::string bad_sha(64, '0');
    EXPECT_THROW(ApplyQcalToWeights(sidecar, bad_sha, &copy), Exception);
    EXPECT_FALSE(WeightsHaveAnyInt8Layer(copy.weights()));
  }
  // Corrupt payload (flip bit) must be rejected at parse time (CRC).
  {
    std::string raw;
    {
      std::ifstream f(kT74Qcal, std::ios::binary);
      std::ostringstream ss;
      ss << f.rdbuf();
      raw = ss.str();
    }
    ASSERT_GT(raw.size(), 500u);
    raw[raw.size() - 10] ^= 0x01;
    EXPECT_THROW(ParseQcalBuffer(raw), Exception);
  }
  // Truncated payload must be rejected.
  {
    std::string raw;
    {
      std::ifstream f(kT79Qcal, std::ios::binary);
      std::ostringstream ss;
      ss << f.rdbuf();
      raw = ss.str();
    }
    std::string trunc = raw.substr(0, raw.size() - 8);
    EXPECT_THROW(ParseQcalBuffer(trunc), Exception);
  }
}

// Stage 6B: per-point Winograd F(2x2,3x3) dynamic trunk gate.
namespace WinoGate {
// Exact F(2x2,3x3) G, binary fractions (matches Python float64 emitter).
constexpr double kWinoG[4][3] = {{1.0, 0.0, 0.0},
                                 {0.5, 0.5, 0.5},
                                 {0.5, -0.5, 0.5},
                                 {0.0, 0.0, 1.0}};

// U = G W G^T in double, row-major [16, C_out, C_in], from folded FP32 conv.
std::vector<float> WinogradU(const std::vector<float>& fp_w, size_t n_out,
                             size_t in_ch) {
  std::vector<double> wd(fp_w.size());
  for (size_t i = 0; i < fp_w.size(); ++i) wd[i] = fp_w[i];
  std::vector<float> out(16u * n_out * in_ch);
  for (size_t a = 0; a < 4u; ++a)
    for (size_t b = 0; b < 4u; ++b) {
      const size_t p = a * 4u + b;
      for (size_t o = 0; o < n_out; ++o)
        for (size_t c = 0; c < in_ch; ++c) {
          double acc = 0.0;
          for (size_t e = 0; e < 3u; ++e)
            for (size_t f = 0; f < 3u; ++f)
              acc += kWinoG[a][e] * wd[(o * in_ch + c) * 9u + e * 3u + f] *
                     kWinoG[b][f];
          out[(p * n_out + o) * in_ch + c] = static_cast<float>(acc);
        }
    }
  return out;
}

const pblczero::Weights::Int8Site* FindSite(
    const pblczero::Weights& w, int kind, uint32_t block) {
  for (const auto& s : w.int8_calibration().site()) {
    if (static_cast<int>(s.kind()) == kind && s.block() == block) return &s;
  }
  return nullptr;
}

void WinoF2DynGate(const char* src, const char* qcal, size_t nblocks,
                   size_t nch) {
  using namespace QcalV2Gate;
  auto loaded = LoadWeightsFromFileWithMetadata(src);
  const auto sidecar = LoadQcalFile(qcal);
  EXPECT_EQ(sidecar.format_version, 2u);
  EXPECT_EQ(sidecar.tiers_mask, 0x80u);
  EXPECT_EQ(sidecar.arch, "resnet");
  EXPECT_EQ(sidecar.site_count, nblocks * 2u);
  WeightsFile ref = loaded.weights;
  QcalApplyStats st =
      ApplyQcalToWeights(sidecar, loaded.proto_sha256, &loaded.weights);
  EXPECT_EQ(st.sites_applied, nblocks * 2u);
  size_t w_count = 0, b_count = 0, t_count = 0;
  for (const auto& s : sidecar.sections) {
    if (s.tag == 0x0002) ++w_count;
    if (s.tag == 0x0003) ++b_count;
    if (s.tag == 0x0005) ++t_count;
    // Every Winograd site section carries 0x0009 (DYNAMIC_ACT|WINOGRAD_F2).
    EXPECT_EQ(s.flags & 0x0009u, 0x0009u);
    EXPECT_EQ(s.flags & ~0x0009u, 0u);
  }
  EXPECT_EQ(w_count, nblocks * 2u);
  EXPECT_EQ(b_count, nblocks * 2u);
  BaseWeights bw(loaded.weights.weights());
  ASSERT_EQ(bw.residual.size(), nblocks);
  size_t total_diffs = 0;
  float max_bias = 0.0f;
  float max_wdiff = 0.0f;
  for (size_t b = 0; b < nblocks; ++b) {
    for (int k = 0; k < 2; ++k) {
      const uint8_t kind = k == 0 ? 5 : 6;
      const auto& cb = k == 0 ? bw.residual[b].conv1 : bw.residual[b].conv2;
      EXPECT_TRUE(cb.has_int8) << b << "/" << k;
      EXPECT_TRUE(cb.dynamic_act) << b << "/" << k;
      EXPECT_TRUE(cb.winograd_f2) << b << "/" << k;
      EXPECT_EQ(cb.weights_i8.size(), 16u * nch * nch);
      EXPECT_EQ(cb.w_scales.size(), 16u * nch);
      // FP32 spatial fallback intact (source encoding untouched by loader).
      EXPECT_EQ(cb.weights.size(), nch * nch * 9u);
      EXPECT_NE(LayerAdapter(k == 0 ? loaded.weights.weights()
                                              .residual((int)b)
                                              .conv1()
                                              .weights()
                                    : loaded.weights.weights()
                                              .residual((int)b)
                                              .conv2()
                                              .weights())
                    .encoding(),
                Layer::INT8);
      // Reference recompute from pristine source.
      std::vector<float> fp_w, fp_b;
      TestFoldConv(k == 0 ? ref.weights().residual((int)b).conv1()
                          : ref.weights().residual((int)b).conv2(),
                   &fp_w, &fp_b);
      const QcalSection* ws = FindSec(sidecar, 0x0002, kind, 0, (uint16_t)b);
      const QcalSection* bd = FindSec(sidecar, 0x0003, kind, 0, (uint16_t)b);
      const QcalSection* tf = FindSec(sidecar, 0x0005, kind, 0, (uint16_t)b);
      ASSERT_NE(ws, nullptr);
      ASSERT_NE(bd, nullptr);
      auto scales = DecodeF32Vec(*ws);
      ASSERT_EQ(scales.size(), 16u * nch);
      auto U = WinogradU(fp_w, nch, nch);
      // BaseWeights FP32 spatial weights match the pristine folded source.
      max_wdiff =
          std::max(max_wdiff, MaxAbsDiff(cb.weights, fp_w));
      auto ref_q = TestQuant(U, scales);
      if (tf != nullptr) {
        EXPECT_EQ(tf->data.size(),
                  static_cast<size_t>(tf->elem_count) * 8u);
        for (uint32_t i = 0; i < tf->elem_count; ++i) {
          uint32_t idx = 0;
          std::memcpy(&idx, tf->data.data() + i * 8u, 4);
          int8_t d = static_cast<int8_t>(tf->data[i * 8u + 4]);
          ASSERT_LT(idx, ref_q.size());
          int v = static_cast<int>(ref_q[idx]) + static_cast<int>(d);
          if (v > 127) v = 127;
          if (v < -127) v = -127;
          ref_q[idx] = static_cast<int8_t>(v);
        }
      }
      const auto* site = FindSite(loaded.weights.weights(),
                                  kind == 5 ? Int8Site::RESIDUAL_CONV1
                                            : Int8Site::RESIDUAL_CONV2,
                                  (uint32_t)b);
      ASSERT_NE(site, nullptr);
      EXPECT_EQ(site->flags() & 0x0009u, 0x0009u);
      ASSERT_TRUE(site->has_winograd_f2_weights());
      const auto& wl = site->winograd_f2_weights();
      EXPECT_EQ(wl.encoding(), Layer::INT8);
      EXPECT_EQ(wl.scales_size(), (int)(16u * nch));
      auto site_q = LayerAdapter(wl).as_int8_vector();
      size_t diffs = CountInt8Diffs(site_q, ref_q);
      EXPECT_EQ(diffs, 0u) << "kind " << (int)kind << " blk " << b;
      total_diffs += diffs;
      auto d = DecodeF32Vec(*bd);
      ASSERT_EQ(d.size(), fp_b.size());
      for (size_t i = 0; i < fp_b.size(); ++i) fp_b[i] += d[i];
      const auto& bl = k == 0 ? loaded.weights.weights()
                                        .residual((int)b)
                                        .conv1()
                                        .biases()
                                : loaded.weights.weights()
                                        .residual((int)b)
                                        .conv2()
                                        .biases();
      max_bias = std::max(max_bias, MaxAbsDiff(LayerAdapter(bl).as_vector(),
                                               fp_b));
      // Stage 6B follow-up: the backend consumes BaseWeights (post-fold),
      // not the proto. The proto biases arrive BN-folded (loader applied
      // folding + FBC delta); BaseWeights must not refold them (double-fold
      // silently scaled biases ~5x and saturated the trunk).
      const auto& cbb = k == 0 ? bw.residual[b].conv1 : bw.residual[b].conv2;
      EXPECT_LE(MaxAbsDiff(cbb.biases, fp_b), 1e-6f)
          << "double-folded biases " << b << "/" << k;
    }
  }
  EXPECT_EQ(total_diffs, 0u);
  EXPECT_LE(max_bias, 1e-6f);
  EXPECT_LE(max_wdiff, 1e-6f);
}

// Stage 6B-2: Winograd F(2x2,3x3) dynamic INT8 numerical parity vs direct
// FP32 spatial conv (CPU reference, no GPU needed). Validates the 3-pass
// contract the SYCL kernels implement: fused input-transform + per-point-
// per-tile dynamic quantize, per-point GEMM, fused dequant + inverse +
// bias + activation. Uses the exact F(2,3) G/Bt/At fractions from the
// loader/emitter so a math/transcription bug misses by orders of magnitude
// more than INT8 noise.
TEST(QcalLoaderV2, WinoF2DynamicParityCpu) {
  using namespace QcalV2Gate;
  using namespace WinoGate;
  std::mt19937 rng(1234);
  std::uniform_real_distribution<float> dval(-1.0f, 1.0f);
  std::uniform_real_distribution<float> wval(-0.2f, 0.2f);
  for (int trial = 0; trial < 3; ++trial) {
    const int C = (trial == 2) ? 32 : 16;
    const int N = (trial == 0) ? 1 : 2;
    const bool mish = (trial == 1);
    std::vector<float> input(static_cast<size_t>(N) * C * 64);
    for (auto& v : input) v = dval(rng);
    std::vector<float> wspatial(static_cast<size_t>(C) * C * 9);
    for (auto& v : wspatial) v = wval(rng);
    std::vector<float> bias(C);
    for (auto& v : bias) v = dval(rng) * 0.1f;
    // Exact U = G W G^T in double (matches loader).
    std::vector<float> U = WinogradU(wspatial, C, C);
    // Per-point-per-out scales from absmax (like emitter, no tie-fix).
    std::vector<float> wscales(16u * C);
    std::vector<int8_t> Uq(U.size());
    for (size_t p = 0; p < 16u; ++p) {
      for (int o = 0; o < C; ++o) {
        float mx = 0.0f;
        for (int ci = 0; ci < C; ++ci) {
          mx = std::max(
              mx, std::fabs(U[(p * C + o) * C + ci]));
        }
        float sc = std::max(mx, 1e-6f) / 127.0f;
        wscales[p * C + o] = sc;
        for (int ci = 0; ci < C; ++ci) {
          float q = std::nearbyint(U[(p * C + o) * C + ci] / sc);
          q = std::clamp(q, -127.0f, 127.0f);
          Uq[(p * C + o) * C + ci] = static_cast<int8_t>(q);
        }
      }
    }
    auto cpu_wino = [&](bool do_act) {
      std::vector<float> out(static_cast<size_t>(N) * C * 64, 0.0f);
      auto at = [&](int n, int c, int y, int x) -> float {
        return input[((static_cast<size_t>(n) * C + c) * 8 + y) * 8 + x];
      };
      for (int n = 0; n < N; ++n) {
        for (int t = 0; t < 16; ++t) {
          const int ti = t / 4, tj = t % 4;
          for (int co = 0; co < C; ++co) {
            float Mp[4][4] = {};
            for (int p = 0; p < 16; ++p) {
              const int a = p / 4, b = p % 4;
              float amax = 0.0f;
              for (int ci = 0; ci < C; ++ci) {
                float dd[4][4];
                for (int y = 0; y < 4; ++y)
                  for (int xx = 0; xx < 4; ++xx) {
                    int py = 2 * ti + y - 1, px = 2 * tj + xx - 1;
                    dd[y][xx] = (py >= 0 && py < 8 && px >= 0 && px < 8)
                                    ? at(n, ci, py, px)
                                    : 0.0f;
                  }
                float e[4][4];
                for (int y = 0; y < 4; ++y) {
                  e[y][0] = dd[y][0] - dd[y][2];
                  e[y][1] = dd[y][1] + dd[y][2];
                  e[y][2] = dd[y][2] - dd[y][1];
                  e[y][3] = dd[y][1] - dd[y][3];
                }
                float v = (a == 0)   ? (e[0][b] - e[2][b])
                          : (a == 1) ? (e[1][b] + e[2][b])
                          : (a == 2) ? (e[2][b] - e[1][b])
                                     : (e[1][b] - e[3][b]);
                amax = std::max(amax, std::fabs(v));
              }
              const float sc = std::max(amax, 1e-6f) / 127.0f;
              double acc = 0.0;
              for (int ci = 0; ci < C; ++ci) {
                float dd[4][4];
                for (int y = 0; y < 4; ++y)
                  for (int xx = 0; xx < 4; ++xx) {
                    int py = 2 * ti + y - 1, px = 2 * tj + xx - 1;
                    dd[y][xx] = (py >= 0 && py < 8 && px >= 0 && px < 8)
                                    ? at(n, ci, py, px)
                                    : 0.0f;
                  }
                float e[4][4];
                for (int y = 0; y < 4; ++y) {
                  e[y][0] = dd[y][0] - dd[y][2];
                  e[y][1] = dd[y][1] + dd[y][2];
                  e[y][2] = dd[y][2] - dd[y][1];
                  e[y][3] = dd[y][1] - dd[y][3];
                }
                float v = (a == 0)   ? (e[0][b] - e[2][b])
                          : (a == 1) ? (e[1][b] + e[2][b])
                          : (a == 2) ? (e[2][b] - e[1][b])
                                     : (e[1][b] - e[3][b]);
                int q = static_cast<int>(std::nearbyint(v / sc));
                q = std::clamp(q, -127, 127);
                int8_t w8 = Uq[(static_cast<size_t>(p) * C + co) * C + ci];
                acc += static_cast<double>(q) * static_cast<double>(w8);
              }
              Mp[a][b] = static_cast<float>(
                  acc * static_cast<double>(sc) *
                  static_cast<double>(wscales[static_cast<size_t>(p) * C + co]));
            }
            const float At[2][4] = {{1, 1, 1, 0}, {0, 1, -1, -1}};
            for (int x = 0; x < 2; ++x)
              for (int yy = 0; yy < 2; ++yy) {
                double s = 0.0;
                for (int a = 0; a < 4; ++a)
                  for (int bb = 0; bb < 4; ++bb)
                    s += static_cast<double>(At[x][a]) * Mp[a][bb] *
                         At[yy][bb];
                float v = static_cast<float>(s) + bias[co];
                if (do_act) {
                  if (!mish) {
                    v = v > 0.0f ? v : 0.0f;
                  } else {
                    float sp = (v > 0.0f ? v : 0.0f) +
                               std::log(1.0f + std::exp(-std::fabs(v)));
                    v = v * std::tanh(sp);
                  }
                }
                out[((static_cast<size_t>(n) * C + co) * 8 + (2 * ti + x)) * 8 +
                    (2 * tj + yy)] = v;
              }
          }
        }
      }
      return out;
    };
    auto cpu_direct = [&](bool do_act) {
      std::vector<float> out(static_cast<size_t>(N) * C * 64, 0.0f);
      for (int n = 0; n < N; ++n)
        for (int co = 0; co < C; ++co)
          for (int y = 0; y < 8; ++y)
            for (int x = 0; x < 8; ++x) {
              double acc = bias[co];
              for (int ci = 0; ci < C; ++ci)
                for (int ky = 0; ky < 3; ++ky)
                  for (int kx = 0; kx < 3; ++kx) {
                    int iy = y + ky - 1, ix = x + kx - 1;
                    float iv = (iy >= 0 && iy < 8 && ix >= 0 && ix < 8)
                                   ? input[((static_cast<size_t>(n) * C + ci) *
                                            8 +
                                            iy) *
                                               8 +
                                           ix]
                                   : 0.0f;
                    acc += static_cast<double>(iv) *
                           wspatial[((static_cast<size_t>(co) * C + ci) * 3 +
                                     ky) *
                                        3 +
                                    kx];
                  }
              float v = static_cast<float>(acc);
              if (do_act) {
                if (!mish) {
                  v = v > 0.0f ? v : 0.0f;
                } else {
                  float sp = (v > 0.0f ? v : 0.0f) +
                             std::log(1.0f + std::exp(-std::fabs(v)));
                  v = v * std::tanh(sp);
                }
              }
              out[((static_cast<size_t>(n) * C + co) * 8 + y) * 8 + x] = v;
            }
      return out;
    };
    for (bool do_act : {false, true}) {
      auto w = cpu_wino(do_act);
      auto d = cpu_direct(do_act);
      ASSERT_EQ(w.size(), d.size());
      double sse = 0.0, ref = 0.0;
      float mx = 0.0f;
      for (size_t i = 0; i < w.size(); ++i) {
        float diff = std::fabs(w[i] - d[i]);
        mx = std::max(mx, diff);
        sse += static_cast<double>(diff) * diff;
        ref += static_cast<double>(d[i]) * d[i];
      }
      float rms = static_cast<float>(std::sqrt(sse / w.size()));
      float rel = ref > 0 ? static_cast<float>(std::sqrt(sse / ref)) : 0.0f;
      EXPECT_LE(mx, 0.35f) << "trial " << trial << " act " << do_act
                           << " max " << mx;
      EXPECT_LE(rms, 0.06f) << "trial " << trial << " act " << do_act;
      EXPECT_LE(rel, 0.06f) << "trial " << trial << " act " << do_act;
    }
  }
}
}  // namespace WinoGate

TEST(QcalLoaderV2, T74_WinoF2Dyn_BitExact) {
  using namespace QcalV2Gate;
  if (!FilesExistForGate()) GTEST_SKIP();
  std::ifstream q(kT74WinoQcal, std::ios::binary);
  if (!q.good()) GTEST_SKIP();
  WinoGate::WinoF2DynGate(kT74Src, kT74WinoQcal, 10u, 128u);
}

TEST(QcalLoaderV2, T79_WinoF2Dyn_BitExact) {
  using namespace QcalV2Gate;
  if (!FilesExistForGate()) GTEST_SKIP();
  std::ifstream q(kT79WinoQcal, std::ios::binary);
  if (!q.good()) GTEST_SKIP();
  WinoGate::WinoF2DynGate(kT79Src, kT79WinoQcal, 15u, 192u);
}

}  // namespace
}  // namespace lczero

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
