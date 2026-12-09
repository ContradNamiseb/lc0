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
#include <filesystem>
#include <fstream>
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

}  // namespace
}  // namespace lczero

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
