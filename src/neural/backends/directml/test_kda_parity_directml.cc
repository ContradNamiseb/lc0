/*
  This file is part of Leela Chess Zero.
  Copyright (C) 2026 The LCZero Authors

  This program is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.

  This program is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with this program.  If not, see <https://www.gnu.org/licenses/>.
*/

// DirectML parity test: runs synthetic KDA-hybrid networks through the
// BLAS/CPU reference and the DirectML backend and asserts the outputs
// agree -- the same harness and tolerance the SYCL kda_parity_test uses
// (src/neural/kda_parity_test.cc), with three nets:
//
//  1. the identical net the SYCL parity test builds (one KDA encoder with
//     qkv_silu, attention policy, WDL, no moves-left), so all three
//     backends are compared against the same reference;
//  2. a wider net adding an MHA encoder and the moves-left head, covering
//     the multi-head attention path and the head the first net omits;
//  3. a no-encoder net, bisecting embedding/head divergence from the
//     encoder stacks.
//
// Skipped when no DirectML backend is compiled in or no hardware D3D12
// adapter exists (the same skip-with-reason convention as the SYCL test).

#include <gtest/gtest.h>

#include <cmath>
#include <random>
#include <vector>

#include "chess/board.h"
#include "chess/position.h"
#include "neural/encoder.h"
#include "neural/factory.h"
#include "neural/loader.h"
#include "utils/weights_adapter.h"
#include "neural/network.h"
#include "proto/net.pb.h"
#include "neural/network_legacy.h"
#include "utils/exception.h"
#include "utils/files.h"
#include <cstdlib>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <algorithm>
#include <iterator>
#include "utils/optionsdict.h"
#include "neural/backends/directml/dml_common.h"
#include "neural/backends/directml/layers.h"
#include <thread>

namespace lczero {
namespace {

// Every synthetic net here stores weights as FLOAT32 while every real
// trained net is LINEAR16 (min/max plus uint16 thetas, decoded by
// LayerAdapter as min * (1 - theta) + max * theta). Set LC0_TEST_LINEAR16=1
// to quantise instead, so the same nets can be run through the encoding real
// nets actually use.
void FillLayer(pblczero::Weights::Layer* layer,
               const std::vector<float>& values) {
  if (getenv("LC0_TEST_LINEAR16") && !values.empty()) {
    float mn = values[0], mx = values[0];
    for (float v : values) {
      mn = std::min(mn, v);
      mx = std::max(mx, v);
    }
    if (mx == mn) mx = mn + 1.0f;  // avoid a zero range
    layer->set_min_val(mn);
    layer->set_max_val(mx);
    layer->set_encoding(pblczero::Weights::Layer::LINEAR16);
    std::string params(values.size() * sizeof(uint16_t), '\0');
    uint16_t* q = reinterpret_cast<uint16_t*>(&params[0]);
    for (size_t i = 0; i < values.size(); ++i) {
      const float theta = (values[i] - mn) / (mx - mn);
      q[i] = static_cast<uint16_t>(std::lround(theta * 65535.0f));
    }
    layer->set_params(params);
    return;
  }
  layer->set_encoding(pblczero::Weights::Layer::FLOAT32);
  layer->set_params(std::string(reinterpret_cast<const char*>(values.data()),
                                values.size() * sizeof(float)));
}

struct NetDims {
  int embedding = 32;   // ip_emb_b
  int heads = 8;        // encoder headcount
  int key_dim = 4;      // per-head KDA key rank
  int value_dim = 4;    // per-head KDA value rank
  int gate_rank = 4;    // KDA decay/gate rank
  int dff = 64;         // encoder FFN width
  int pol_emb = 32;     // policy head embedding (ip_pol_b)
  int pol_dmodel = 32;  // policy attention d_model
  int val_planes = 32;  // value head embedding (ip_val_b)
  int val_channels = 32;  // ip1_val_b
  int mlh_hidden = 8;     // ip1_mov_b
};

std::vector<float> RandomVec(std::mt19937& rng, size_t n, float scale) {
  // Synthetic weights are tiny (0.05-0.1) next to trained ones, and the KDA
  // decay and the softmax both exponentiate, so magnitude is its own axis.
  if (const char* mul = getenv("LC0_TEST_WEIGHT_SCALE")) {
    scale *= static_cast<float>(atof(mul));
  }
  std::uniform_real_distribution<float> dist(-scale, scale);
  std::vector<float> v(n);
  for (auto& x : v) x = dist(rng);
  return v;
}

// Trained LayerNorm gammas cluster near 1.0; every synthetic gamma here is
// uniform around ZERO. That is the one distribution axis the parity suite
// never varied -- shape, encoding and magnitude are all matched to real
// nets, but not the distribution -- and a near-zero gamma scales a
// normalisation's output toward zero, which would mask an indexing or
// broadcast bug inside it. LC0_TEST_GAMMA_ONE=1 centres them on 1.0.
std::vector<float> GammaVec(std::mt19937& rng, size_t n) {
  std::vector<float> v = RandomVec(rng, n, 0.1f);
  if (getenv("LC0_TEST_GAMMA_ONE")) {
    for (auto& x : v) x += 1.0f;
  }
  return v;
}

// Behavioural switches for the KDA encoder, kept SEPARATE from NetDims.
// Dimensions and feature flags are different axes: a width is a number to
// vary, a flag is a branch that has to be taken both ways somewhere in the
// suite. Keeping them in one struct is how four of these came to be
// hardcoded to a single value in every net in this file.
//
// The defaults reproduce exactly what every existing net already used, so
// introducing this changes no existing test.
struct KdaFeatures {
  bool output_gate = true;
  bool output_rms_norm = true;
  bool local_conv = false;
  bool qkv_silu = true;
};

void FillKdaEncoder(pblczero::Net* net, std::mt19937& rng, const NetDims& d,
                    const KdaFeatures& feat = KdaFeatures()) {
  const int key_depth = d.heads * d.key_dim;
  const int value_depth = d.heads * d.value_dim;
  auto* enc = net->mutable_weights()->add_encoder();
  enc->set_mixer(pblczero::Weights::EncoderLayer::MIXER_KDA);
  auto* kda = enc->mutable_kda();
  FillLayer(kda->mutable_q_w(), RandomVec(rng, d.embedding * key_depth, 0.1f));
  FillLayer(kda->mutable_q_b(), RandomVec(rng, key_depth, 0.05f));
  FillLayer(kda->mutable_k_w(), RandomVec(rng, d.embedding * key_depth, 0.1f));
  FillLayer(kda->mutable_k_b(), RandomVec(rng, key_depth, 0.05f));
  FillLayer(kda->mutable_v_w(), RandomVec(rng, d.embedding * value_depth, 0.1f));
  FillLayer(kda->mutable_v_b(), RandomVec(rng, value_depth, 0.05f));
  FillLayer(kda->mutable_decay_a_w(),
            RandomVec(rng, d.embedding * d.gate_rank, 0.1f));
  FillLayer(kda->mutable_decay_a_b(), RandomVec(rng, d.gate_rank, 0.05f));
  FillLayer(kda->mutable_decay_b_w(),
            RandomVec(rng, d.gate_rank * key_depth, 0.1f));
  FillLayer(kda->mutable_decay_b_b(), RandomVec(rng, key_depth, 0.05f));
  FillLayer(kda->mutable_beta_w(), RandomVec(rng, d.embedding * d.heads, 0.1f));
  FillLayer(kda->mutable_beta_b(), RandomVec(rng, d.heads, 0.05f));
  FillLayer(kda->mutable_a_log(), RandomVec(rng, d.heads, 0.05f));
  FillLayer(kda->mutable_dt_bias(), RandomVec(rng, key_depth, 0.05f));
  FillLayer(kda->mutable_gate_a_w(),
            RandomVec(rng, d.embedding * d.gate_rank, 0.1f));
  FillLayer(kda->mutable_gate_a_b(), RandomVec(rng, d.gate_rank, 0.05f));
  FillLayer(kda->mutable_gate_b_w(),
            RandomVec(rng, d.gate_rank * value_depth, 0.1f));
  FillLayer(kda->mutable_gate_b_b(), RandomVec(rng, value_depth, 0.05f));
  FillLayer(kda->mutable_out_norm_gammas(), GammaVec(rng, value_depth));
  FillLayer(kda->mutable_dense_w(), RandomVec(rng, value_depth * d.embedding, 0.1f));
  FillLayer(kda->mutable_dense_b(), RandomVec(rng, d.embedding, 0.05f));
  kda->set_key_dim(d.key_dim);
  kda->set_value_dim(d.value_dim);
  kda->set_gate_rank(d.gate_rank);
  kda->set_rms_norm_epsilon(1e-6f);
  kda->set_output_gate(feat.output_gate);
  kda->set_output_rms_norm(feat.output_rms_norm);
  kda->set_local_conv(feat.local_conv);
  kda->set_qkv_silu(feat.qkv_silu);
  // Setting the flag alone would prove nothing: BOTH backends additionally
  // guard execution on the weights being non-empty (network_blas.cc:323
  // requires local_conv && !local_conv_w.empty(); the DirectML layer uploads
  // local_conv_w/b at layers.cc:1718-1719 before dispatching). A flag-only
  // net would run the same code as local_conv=false and pass trivially.
  //
  // local_conv_w is [emb, 1, 3, 3] flattened, read as
  // local_conv_w[c * 9 + kr * 3 + kf] (network_blas.cc:339). The values must
  // vary ACROSS THE KERNEL, not merely across channels: a spatially uniform
  // 3x3 kernel is a scaled blur whose output barely depends on the row/file
  // indexing, and the board-edge clamping and per-sample batch_base in the
  // HLSL path are exactly what these tests exist to check.
  if (feat.local_conv) {
    std::vector<float> w(static_cast<size_t>(d.embedding) * 9);
    for (size_t i = 0; i < w.size(); ++i) {
      const size_t c = i / 9, tap = i % 9;
      // Deliberately STRONG and sign-varying, and fixture-specific: these
      // values exist only on this net. A gentle kernel was measurably
      // insufficient -- bypassing the dispatch moved q by 3% relative but
      // only 1.07e-04 absolute, under the suite's 2e-4 absolute floor, so
      // the tests exercised the feature without protecting it.
      //
      // Uniform scaling would not have fixed that: the KDA mixer's output
      // RMS norm is scale-invariant, so inflating the kernel uniformly is
      // normalised straight back out. What has to change is the spatial
      // PATTERN, so that removing the convolution alters the direction of
      // the mixer input rather than only its length. Hence taps that change
      // sign across the 3x3 and a channel term that shifts the pattern
      // rather than merely rescaling it.
      const float tap_term = 0.9f * (static_cast<float>(tap % 3) - 1.0f);
      const float chan_term = 0.35f * (static_cast<float>(c % 5) - 2.0f) *
                              (static_cast<float>(tap / 3) - 1.0f);
      w[i] = tap_term + chan_term;
    }
    FillLayer(kda->mutable_local_conv_w(), w);
    // Non-zero bias too: network_blas.cc:343 guards the bias separately, so
    // leaving it empty would keep that branch untested even with weights.
    std::vector<float> b(static_cast<size_t>(d.embedding));
    for (size_t i = 0; i < b.size(); ++i) {
      b[i] = 0.25f * (static_cast<float>(i % 7) - 3.0f);
    }
    FillLayer(kda->mutable_local_conv_b(), b);
  }
  FillLayer(enc->mutable_ln1_gammas(), GammaVec(rng, d.embedding));
  FillLayer(enc->mutable_ln1_betas(), RandomVec(rng, d.embedding, 0.05f));
  FillLayer(enc->mutable_ffn()->mutable_dense1_w(),
            RandomVec(rng, d.embedding * d.dff, 0.1f));
  FillLayer(enc->mutable_ffn()->mutable_dense1_b(), RandomVec(rng, d.dff, 0.05f));
  FillLayer(enc->mutable_ffn()->mutable_dense2_w(),
            RandomVec(rng, d.dff * d.embedding, 0.1f));
  FillLayer(enc->mutable_ffn()->mutable_dense2_b(), RandomVec(rng, d.embedding, 0.05f));
  FillLayer(enc->mutable_ln2_gammas(), GammaVec(rng, d.embedding));
  FillLayer(enc->mutable_ln2_betas(), RandomVec(rng, d.embedding, 0.05f));
}

void FillMhaEncoder(pblczero::Net* net, std::mt19937& rng, const NetDims& d) {
  auto* enc = net->mutable_weights()->add_encoder();
  enc->set_mixer(pblczero::Weights::EncoderLayer::MIXER_MHA);
  auto* mha = enc->mutable_mha();
  FillLayer(mha->mutable_q_w(), RandomVec(rng, d.embedding * d.embedding, 0.1f));
  FillLayer(mha->mutable_q_b(), RandomVec(rng, d.embedding, 0.05f));
  FillLayer(mha->mutable_k_w(), RandomVec(rng, d.embedding * d.embedding, 0.1f));
  FillLayer(mha->mutable_k_b(), RandomVec(rng, d.embedding, 0.05f));
  FillLayer(mha->mutable_v_w(), RandomVec(rng, d.embedding * d.embedding, 0.1f));
  FillLayer(mha->mutable_v_b(), RandomVec(rng, d.embedding, 0.05f));
  FillLayer(mha->mutable_dense_w(),
            RandomVec(rng, d.embedding * d.embedding, 0.1f));
  FillLayer(mha->mutable_dense_b(), RandomVec(rng, d.embedding, 0.05f));
  FillLayer(enc->mutable_ln1_gammas(), GammaVec(rng, d.embedding));
  FillLayer(enc->mutable_ln1_betas(), RandomVec(rng, d.embedding, 0.05f));
  FillLayer(enc->mutable_ffn()->mutable_dense1_w(),
            RandomVec(rng, d.embedding * d.dff, 0.1f));
  FillLayer(enc->mutable_ffn()->mutable_dense1_b(), RandomVec(rng, d.dff, 0.05f));
  FillLayer(enc->mutable_ffn()->mutable_dense2_w(),
            RandomVec(rng, d.dff * d.embedding, 0.1f));
  FillLayer(enc->mutable_ffn()->mutable_dense2_b(), RandomVec(rng, d.embedding, 0.05f));
  FillLayer(enc->mutable_ln2_gammas(), GammaVec(rng, d.embedding));
  FillLayer(enc->mutable_ln2_betas(), RandomVec(rng, d.embedding, 0.05f));
}

// Adds one MHA encoder to the POLICY head. Every other net here leaves
// pol_encoder empty, so AttentionPolicyHead's encoder path and the scratch
// terms that must cover it were entirely untested: the head's q/k/v need
// 3 * pol_d_model per token and its buffer1 carve-up another 5, none of which
// the wq/wk/scores term (2 * ip2_pol_b + 64) accounts for once pol_d_model
// exceeds 64.
void FillPolicyEncoder(pblczero::Net* net, std::mt19937& rng, int pol_emb,
                       int pol_d_model, int heads, int dff) {
  // pol_encoder and pol_headcount live on the individual head (proto
  // PolicyHead fields 8 and 9), not on the PolicyHeads container.
  auto* ph = net->mutable_weights()->mutable_policy_heads()->mutable_vanilla();
  ph->set_pol_headcount(heads);
  auto* enc = ph->add_pol_encoder();
  enc->set_mixer(pblczero::Weights::EncoderLayer::MIXER_MHA);
  auto* mha = enc->mutable_mha();
  // q_w is [pol_emb, pol_d_model]: the sizing derives d_model from
  // q_w.size() / pol_emb, so this is what sets the requirement under test.
  FillLayer(mha->mutable_q_w(), RandomVec(rng, pol_emb * pol_d_model, 0.1f));
  FillLayer(mha->mutable_q_b(), RandomVec(rng, pol_d_model, 0.05f));
  FillLayer(mha->mutable_k_w(), RandomVec(rng, pol_emb * pol_d_model, 0.1f));
  FillLayer(mha->mutable_k_b(), RandomVec(rng, pol_d_model, 0.05f));
  FillLayer(mha->mutable_v_w(), RandomVec(rng, pol_emb * pol_d_model, 0.1f));
  FillLayer(mha->mutable_v_b(), RandomVec(rng, pol_d_model, 0.05f));
  FillLayer(mha->mutable_dense_w(),
            RandomVec(rng, pol_d_model * pol_emb, 0.1f));
  FillLayer(mha->mutable_dense_b(), RandomVec(rng, pol_emb, 0.05f));
  FillLayer(enc->mutable_ln1_gammas(), GammaVec(rng, pol_emb));
  FillLayer(enc->mutable_ln1_betas(), RandomVec(rng, pol_emb, 0.05f));
  FillLayer(enc->mutable_ffn()->mutable_dense1_w(),
            RandomVec(rng, pol_emb * dff, 0.1f));
  FillLayer(enc->mutable_ffn()->mutable_dense1_b(), RandomVec(rng, dff, 0.05f));
  FillLayer(enc->mutable_ffn()->mutable_dense2_w(),
            RandomVec(rng, dff * pol_emb, 0.1f));
  FillLayer(enc->mutable_ffn()->mutable_dense2_b(),
            RandomVec(rng, pol_emb, 0.05f));
  FillLayer(enc->mutable_ln2_gammas(), GammaVec(rng, pol_emb));
  FillLayer(enc->mutable_ln2_betas(), RandomVec(rng, pol_emb, 0.05f));
}

// head_scale is a FIXTURE-SPECIFIC amplifier, default 1.0 so every existing
// net is untouched. It scales only the three projections that set OUTPUT
// magnitude -- the policy Q/K and the WDL logits.
//
// It was introduced under the OLD additive bar, where it was necessary for
// detectability: at this fixture's unamplified policy peak of 0.0374 that bar
// was 2.019e-4, i.e. 0.54% relative, and the measured local-conv control
// defect of 1.278e-4 (0.34% relative) fell under it and passed.
//
// Under the calibrated rule it is NO LONGER required for detectability. The
// floor at that same peak is 5e-5, i.e. 0.134% relative, and the same 0.34%
// control defect is rejected without any amplification. What the amplifier
// still buys is margin: it moves the fixture from a 2.6x rejection to 86x,
// which is worth keeping so the test is not sitting just over the line. It
// does NOT change the bar.
void FillPolicyAndValueHeads(pblczero::Net* net, std::mt19937& rng,
                             const NetDims& d, bool moves_left, int mlh,
                             float head_scale = 1.0f) {
  auto* weights = net->mutable_weights();
  auto* ph = weights->mutable_policy_heads();
  FillLayer(ph->mutable_ip_pol_w(),
            RandomVec(rng, d.pol_emb * d.embedding, 0.1f));
  FillLayer(ph->mutable_ip_pol_b(), RandomVec(rng, d.pol_emb, 0.05f));
  auto* vanilla = ph->mutable_vanilla();
  FillLayer(vanilla->mutable_ip2_pol_w(),
            RandomVec(rng, d.pol_dmodel * d.pol_emb, 0.1f * head_scale));
  FillLayer(vanilla->mutable_ip2_pol_b(),
            RandomVec(rng, d.pol_dmodel, 0.05f));
  FillLayer(vanilla->mutable_ip3_pol_w(),
            RandomVec(rng, d.pol_dmodel * d.pol_emb, 0.1f * head_scale));
  FillLayer(vanilla->mutable_ip3_pol_b(),
            RandomVec(rng, d.pol_dmodel, 0.05f));
  FillLayer(vanilla->mutable_ip4_pol_w(),
            RandomVec(rng, 4 * d.pol_dmodel, 0.1f));

  auto* winner = weights->mutable_value_heads()->mutable_winner();
  FillLayer(winner->mutable_ip_val_w(),
            RandomVec(rng, d.val_planes * d.embedding, 0.1f));
  FillLayer(winner->mutable_ip_val_b(), RandomVec(rng, d.val_planes, 0.05f));
  FillLayer(winner->mutable_ip1_val_w(),
            RandomVec(rng, d.val_channels * d.val_planes * 64, 0.05f));
  FillLayer(winner->mutable_ip1_val_b(),
            RandomVec(rng, d.val_channels, 0.05f));
  FillLayer(winner->mutable_ip2_val_w(),
            RandomVec(rng, 3 * d.val_channels, 0.05f * head_scale));
  FillLayer(winner->mutable_ip2_val_b(), RandomVec(rng, 3, 0.05f));

  if (moves_left) {
    FillLayer(weights->mutable_ip_mov_w(),
              RandomVec(rng, mlh * d.embedding, 0.1f));
    FillLayer(weights->mutable_ip_mov_b(), RandomVec(rng, mlh, 0.05f));
    FillLayer(weights->mutable_ip1_mov_w(),
              RandomVec(rng, d.mlh_hidden * mlh * 64, 0.05f));
    FillLayer(weights->mutable_ip1_mov_b(),
              RandomVec(rng, d.mlh_hidden, 0.05f));
    FillLayer(weights->mutable_ip2_mov_w(),
              RandomVec(rng, d.mlh_hidden, 0.05f));
    FillLayer(weights->mutable_ip2_mov_b(), RandomVec(rng, 1, 0.05f));
  }
}

// Net 1: byte-for-byte the SYCL parity test's MakeKdaHybridNet() so the
// DirectML numbers land on exactly the same reference.
pblczero::Net MakeKdaHybridNet() {
  const NetDims d;
  const int input_size = kInputPlanes + 64;
  std::mt19937 rng(42);
  pblczero::Net file;
  auto* weights = file.mutable_weights();
  auto* nf = file.mutable_format()->mutable_network_format();
  using NF = pblczero::NetworkFormat;
  nf->set_input(NF::INPUT_CLASSICAL_112_PLANE);
  nf->set_network(NF::NETWORK_KDA_HYBRID_WITH_MULTIHEADFORMAT);
  nf->set_policy(NF::POLICY_ATTENTION);
  nf->set_value(NF::VALUE_WDL);
  nf->set_moves_left(NF::MOVES_LEFT_NONE);
  nf->set_input_embedding(NF::INPUT_EMBEDDING_NONE);
  nf->set_default_activation(NF::DEFAULT_ACTIVATION_RELU);
  nf->set_ffn_activation(NF::ACTIVATION_DEFAULT);
  nf->set_smolgen_activation(NF::ACTIVATION_DEFAULT);
  for (int dir : {1, 2, 3, 4}) {
    nf->add_kda_directions(static_cast<NF::KdaDirection>(dir));
  }

  FillLayer(weights->mutable_ip_emb_w(),
            RandomVec(rng, d.embedding * input_size, 0.05f));
  FillLayer(weights->mutable_ip_emb_b(), RandomVec(rng, d.embedding, 0.05f));
  weights->set_headcount(d.heads);

  FillKdaEncoder(&file, rng, d);
  FillPolicyAndValueHeads(&file, rng, d, false, 0);
  return file;
}

// Net 2: one KDA encoder + one MHA encoder + moves-left head.
pblczero::Net MakeKdaMhaNet() {
  const NetDims d;
  const int input_size = kInputPlanes + 64;
  const int mlh = 4;
  std::mt19937 rng(1234);
  pblczero::Net file;
  auto* weights = file.mutable_weights();
  auto* nf = file.mutable_format()->mutable_network_format();
  using NF = pblczero::NetworkFormat;
  nf->set_input(NF::INPUT_CLASSICAL_112_PLANE);
  nf->set_network(NF::NETWORK_KDA_HYBRID_WITH_MULTIHEADFORMAT);
  nf->set_policy(NF::POLICY_ATTENTION);
  nf->set_value(NF::VALUE_WDL);
  nf->set_moves_left(NF::MOVES_LEFT_V1);
  nf->set_input_embedding(NF::INPUT_EMBEDDING_NONE);
  nf->set_default_activation(NF::DEFAULT_ACTIVATION_RELU);
  nf->set_ffn_activation(NF::ACTIVATION_DEFAULT);
  nf->set_smolgen_activation(NF::ACTIVATION_DEFAULT);
  for (int dir : {1, 2}) {
    nf->add_kda_directions(static_cast<NF::KdaDirection>(dir));
  }

  FillLayer(weights->mutable_ip_emb_w(),
            RandomVec(rng, d.embedding * input_size, 0.05f));
  FillLayer(weights->mutable_ip_emb_b(), RandomVec(rng, d.embedding, 0.05f));
  weights->set_headcount(d.heads);

  FillKdaEncoder(&file, rng, d);
  FillMhaEncoder(&file, rng, d);
  FillPolicyAndValueHeads(&file, rng, d, true, mlh);
  return file;
}

// Net 3: no encoders at all -- bisects divergence between the
// embedding/heads and the encoder stacks.
pblczero::Net MakeNoEncoderNet() {
  const NetDims d;
  const int input_size = kInputPlanes + 64;
  std::mt19937 rng(7);
  pblczero::Net file;
  auto* weights = file.mutable_weights();
  auto* nf = file.mutable_format()->mutable_network_format();
  using NF = pblczero::NetworkFormat;
  nf->set_input(NF::INPUT_CLASSICAL_112_PLANE);
  nf->set_network(NF::NETWORK_KDA_HYBRID_WITH_MULTIHEADFORMAT);
  nf->set_policy(NF::POLICY_ATTENTION);
  nf->set_value(NF::VALUE_WDL);
  nf->set_moves_left(NF::MOVES_LEFT_NONE);
  nf->set_input_embedding(NF::INPUT_EMBEDDING_NONE);
  nf->set_default_activation(NF::DEFAULT_ACTIVATION_RELU);
  nf->set_ffn_activation(NF::ACTIVATION_DEFAULT);
  nf->set_smolgen_activation(NF::ACTIVATION_DEFAULT);
  nf->add_kda_directions(static_cast<NF::KdaDirection>(1));

  FillLayer(weights->mutable_ip_emb_w(),
            RandomVec(rng, d.embedding * input_size, 0.05f));
  FillLayer(weights->mutable_ip_emb_b(), RandomVec(rng, d.embedding, 0.05f));
  weights->set_headcount(d.heads);
  FillPolicyAndValueHeads(&file, rng, d, false, 0);
  return file;
}

// Net 3b: classical (non-WDL) value head -- the only net in the suite that
// exercises the non-WDL GetQVal branch (value_mapped_[sample] instead of the
// WDL triplet), the single-output value GEMM, and the no-softmax finishEval
// path. Every other net is VALUE_WDL, so without this the classical branch
// is dead under test -- the same one-sided-coverage shape as the input gates
// and the disabled KDA branches before it.
pblczero::Net MakeClassicalValueNet() {
  const NetDims d;
  const int input_size = kInputPlanes + 64;
  std::mt19937 rng(8);
  pblczero::Net file;
  auto* weights = file.mutable_weights();
  auto* nf = file.mutable_format()->mutable_network_format();
  using NF = pblczero::NetworkFormat;
  nf->set_input(NF::INPUT_CLASSICAL_112_PLANE);
  nf->set_network(NF::NETWORK_KDA_HYBRID_WITH_MULTIHEADFORMAT);
  nf->set_policy(NF::POLICY_ATTENTION);
  nf->set_value(NF::VALUE_CLASSICAL);
  nf->set_moves_left(NF::MOVES_LEFT_NONE);
  nf->set_input_embedding(NF::INPUT_EMBEDDING_NONE);
  nf->set_default_activation(NF::DEFAULT_ACTIVATION_RELU);
  nf->set_ffn_activation(NF::ACTIVATION_DEFAULT);
  nf->set_smolgen_activation(NF::ACTIVATION_DEFAULT);
  nf->add_kda_directions(static_cast<NF::KdaDirection>(1));

  FillLayer(weights->mutable_ip_emb_w(),
            RandomVec(rng, d.embedding * input_size, 0.05f));
  FillLayer(weights->mutable_ip_emb_b(), RandomVec(rng, d.embedding, 0.05f));
  weights->set_headcount(d.heads);
  FillPolicyAndValueHeads(&file, rng, d, false, 0);
  // FillPolicyAndValueHeads always writes the 3-output WDL ip2_val; a
  // classical head is a single tanh output, so shrink both tensors -- both
  // backends read ip2_val as [1, C] for VALUE_CLASSICAL.
  auto* winner = weights->mutable_value_heads()->mutable_winner();
  FillLayer(winner->mutable_ip2_val_w(),
            RandomVec(rng, 1 * d.val_channels, 0.05f));
  FillLayer(winner->mutable_ip2_val_b(), RandomVec(rng, 1, 0.05f));
  return file;
}


// Distinct positions. A batch of identical inputs would hide any per-sample
// indexing bug, because every row would hold the same numbers.
std::vector<InputPlanes> EncodeDistinctPositions(int count) {
  static const char* kFens[] = {
      ChessBoard::kStartposFen,
      "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
      "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 0 1",
      "8/8/8/4k3/8/4K3/4P3/8 w - - 0 1",
      "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
      "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
      "rnbq1rk1/pp2bppp/4pn2/2pp4/2PP4/2N1PN2/PP2BPPP/R1BQ1RK1 w - - 0 1",
      "4rrk1/pp1n1ppp/2pb4/q2p4/3P4/1QPB1N2/PP3PPP/R4RK1 w - - 0 1",
      "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
      "8/8/8/8/8/4k3/4p3/4K3 w - - 0 1",
      "rnbqkbnr/pp1ppppp/2p5/7P/3P4/8/PPP1PPP1/RNBQKBNR b KQkq - 0 3",
      "2r1k3/1p2bppp/pP1p4/4p3/2B1P3/5N2/P4PPP/R3K2R w KQ - 0 1",
      "q7/8/1k6/1b5p/6p1/P7/1P6/1K6 w - - 0 1",
      "8/p6k/1qp2p2/2p1p3/4P3/2P2P1P/P4P2/2K1R3 b - - 0 1",
      "r4rk1/1b1qbppp/ppp1p3/4P3/8/2NB1N2/PP3PPP/R2Q1RK1 w - - 0 1",
      "3r1k2/pppb1ppp/2n5/8/3QN3/8/PPP2PPP/2KR1B1R w - - 0 1",
  };
  const int kCount = static_cast<int>(sizeof(kFens) / sizeof(kFens[0]));
  std::vector<InputPlanes> out;
  for (int i = 0; i < count; ++i) {
    ChessBoard board;
    PositionHistory history;
    board.SetFromFen(kFens[i % kCount]);
    history.Reset(board, 0, 1);
    out.push_back(EncodePositionForNN(
        pblczero::NetworkFormat::INPUT_CLASSICAL_112_PLANE, history, 8,
        FillEmptyHistory::NO, nullptr));
  }
  return out;
}

InputPlanes EncodeStartPos() {
  ChessBoard board;
  PositionHistory history;
  board.SetFromFen(ChessBoard::kStartposFen);
  history.Reset(board, 0, 1);
  return EncodePositionForNN(
      pblczero::NetworkFormat::INPUT_CLASSICAL_112_PLANE, history, 8,
      FillEmptyHistory::NO, nullptr);
}

struct Outputs {
  float q = 0.0f;
  float d = 0.0f;
  float m = 0.0f;
  std::vector<float> policy;
};

Outputs RunNetwork(const std::string& backend, const WeightsFile& weights,
                   const InputPlanes& planes,
                   const OptionsDict* backend_options = nullptr) {
  OptionsDict local_options;
  const OptionsDict& options =
      backend_options ? *backend_options : local_options;
  auto network = NetworkFactory::Get()->Create(backend, weights, options);
  auto computation = network->NewComputation();
  computation->AddInput(InputPlanes(planes));
  computation->ComputeBlocking();
  Outputs out;
  out.q = computation->GetQVal(0);
  out.d = computation->GetDVal(0);
  out.m = computation->GetMVal(0);
  out.policy.reserve(1858);
  for (int i = 0; i < 1858; ++i) {
    out.policy.push_back(computation->GetPVal(0, i));
  }
  return out;
}

// Runs a whole batch and returns EVERY sample, not just the first.
std::vector<Outputs> RunNetworkBatch(
    const std::string& backend, const WeightsFile& weights,
    const std::vector<InputPlanes>& planes,
    const OptionsDict* backend_options = nullptr) {
  OptionsDict local_options;
  const OptionsDict& options =
      backend_options ? *backend_options : local_options;
  auto network = NetworkFactory::Get()->Create(backend, weights, options);
  auto computation = network->NewComputation();
  for (const auto& p : planes) computation->AddInput(InputPlanes(p));
  computation->ComputeBlocking();
  std::vector<Outputs> out(planes.size());
  for (size_t n = 0; n < planes.size(); ++n) {
    out[n].q = computation->GetQVal(static_cast<int>(n));
    out[n].d = computation->GetDVal(static_cast<int>(n));
    out[n].m = computation->GetMVal(static_cast<int>(n));
    out[n].policy.reserve(1858);
    for (int i = 0; i < 1858; ++i) {
      out[n].policy.push_back(computation->GetPVal(static_cast<int>(n), i));
    }
  }
  return out;
}

bool HasBackend(const std::string& name) {
  const auto& backends = NetworkFactory::Get()->GetBackendsList();
  return std::find(backends.begin(), backends.end(), name) != backends.end();
}

// Hardware availability, decided ONCE and independently of any net.
//
// This used to be a catch-to-GTEST_SKIP wrapped around the whole subject
// network's Create/Compute path, which conflated two unrelated things: "this
// machine has no DirectML device" and "the backend REJECTED this net". The
// second is a defect, and folding it into a skip made every such defect exit
// the suite green -- the policy-encoder scratch guard fired for both new
// wide-encoder tests and the run still reported success, which is how a
// regression test that never bit shipped as if it had.
//
// Availability is a property of the MACHINE, so it is settled here, by
// bringing the device up on its own with no weights involved. Deliberately
// NOT a known-good probe network: a regression in the probe would put backend
// defects straight back into suite-wide skips, which is the failure this
// replaces.
struct DmlAvailability {
  bool available = false;
  std::string reason;
};

const DmlAvailability& DirectMlAvailability() {
  static const DmlAvailability cached = [] {
    DmlAvailability r;
    try {
      OptionsDict options;
      // The skip path has to be testable on a machine whose DirectML works,
      // or it is itself untested -- the same one-sided-coverage trap this
      // whole change exists to close. Point this at an adapter index that
      // does not resolve and Init throws before any net exists.
      if (const char* gpu = getenv("LC0_TEST_DML_GPU")) {
        options.Set<int>("gpu", std::atoi(gpu));
      }
      directml_backend::DmlDeviceContext ctx;
      ctx.Init(options);
      r.available = true;
    } catch (const Exception& e) {
      r.reason = e.what();
    }
    return r;
  }();
  return cached;
}

// Comparison bounds, calibrated by MEASUREMENT rather than by the size of
// bugs already caught. The previous rationale claimed real divergences run
// ~1e-1+; that is false by three orders of magnitude, and believing it cost
// real coverage. Under the old additive rule (2e-4 + 5e-5*|ref|), removing
// the KDA local convolution outright moved policy by 1.278e-4 on a net whose
// policy peaks at 0.037 -- 3.4e-3 relative -- and PASSED. The feature shipped
// with a test that exercised it and could not fail.
//
// MEASURED NOISE, 2026-09-05, this machine:
//   synthetic single-position, 12 fixtures, blas~eigen and dml~blas:
//     q, d and policy absolute max 2.98e-08. That is exactly one float32 ULP
//     at ~0.33, the magnitude the WDL probabilities sit at; the floor is one
//     last-bit rounding difference, not a distribution with a tail.
//   synthetic batch, 5 fixtures, every sample: same 2.98e-08 ceiling, and
//     m max 9.3e-10.
//   real nets kda-native-935532 and kda-native-825532, dml~blas:
//     q 7.86781e-06, d 8.00192e-06, m 1.421e-05 relative, policy 9.408e-06
//     relative. Real nets are two orders looser than synthetic ones, which
//     is why a bound calibrated only on synthetic fixtures would reject
//     healthy real nets.
//   DirectML is bit-identical run to run over the complete 1858-element
//     policy vector, single and batch, so none of the above is
//     nondeterminism. (That rules out nondeterminism as a source; it does
//     not by itself prove every remaining delta is accumulation order.)
//
// SHAPE OF THE BOUND. q and d are bounded in [-1,1] and get a pure ABSOLUTE
// bar. A relative bar is meaningless for them: one measured batch sample has
// q = 0.00015, where a single ULP is already 2e-4 relative. m and policy are
// unbounded -- m is a ply count reaching 34.6, policy logits reach 6.5 -- so
// their bars scale with the reference's own magnitude.
//
// max(), NOT addition. The old rule added the absolute and relative terms,
// which makes it looser than a pure relative bar at every scale above 4: at
// m=17.4553 it allowed 1.073e-3 where 5e-5*|ref| allows 8.728e-4. Taking the
// max is uniformly tighter and still never falls below the absolute floor.
//
// MARGINS over the measured maxima: q 6.4x, d 6.2x, policy 5.3x, m 3.5x.
// The m margin is the WEAKEST of the four, it rests on two real nets alone,
// and it has no rejection evidence behind it at all -- every synthetic
// fixture here returns m=0, so no control defect has ever moved m. It is
// justified by noise headroom only, and it is the first number to revisit
// when more real nets are available. Nothing here is proof about other
// devices or drivers; it is this machine, today.
constexpr float kAbsTol = 5e-5f;
constexpr float kScaleTol = 5e-5f;

// q and d: bounded in [-1,1], so absolute only. Deliberately takes no
// reference value -- passing one would invite reintroducing relative scaling.
inline float BoundedOutputBound() { return kAbsTol; }

// m and policy: unbounded, so the bar scales with the reference's own
// magnitude and never drops below the absolute floor.
inline float ScaledOutputBound(float reference_scale) {
  return std::max(kAbsTol, kScaleTol * std::fabs(reference_scale));
}

// Every sample of a multi-position batch, against BLAS.
//
// The single-position CompareBackends validates exactly one (batch, sample) =
// (1, 0), and every HLSL kernel here indexes by sample. A wrong per-row stride
// is invisible at batch 1, because row 0 starts at offset 0 whichever stride
// is used -- which is exactly how policy_finalize shipped ROW_STRIDE 4168
// against a 4288-wide reader, scrambling the policy of every sample after the
// first in every real search.
void CompareBackendsBatch(const pblczero::Net& net, int batch,
                          const OptionsDict* test_options = nullptr) {
  const std::vector<InputPlanes> planes = EncodeDistinctPositions(batch);

  ASSERT_TRUE(HasBackend("blas"))
      << "blas backend not compiled into the test binary";
  const std::vector<Outputs> reference =
      RunNetworkBatch("blas", net, planes);

  const char* backend_env = getenv("LC0_TEST_BACKEND");
  const std::string test_backend = backend_env ? backend_env : "directml";
  if (!HasBackend(test_backend)) {
    GTEST_SKIP() << test_backend << " backend not compiled in";
  }
  // Availability was settled above, for the machine. Past this point every
  // backend exception -- CreateOperator, a sizing guard, dispatch, output --
  // is a real failure and must fail the test, not skip it. eigen is CPU, so
  // no hardware preflight applies to it.
  if (test_backend == "directml" && !DirectMlAvailability().available) {
    GTEST_SKIP() << "no usable directml device: "
                 << DirectMlAvailability().reason;
  }
  const std::vector<Outputs> dml =
      RunNetworkBatch(test_backend, net, planes, test_options);

  for (int n = 0; n < batch; ++n) {
    EXPECT_NEAR(dml[n].q, reference[n].q, BoundedOutputBound())
        << "sample " << n << ": WDL value Q diverges";
    EXPECT_NEAR(dml[n].d, reference[n].d, BoundedOutputBound())
        << "sample " << n << ": WDL draw probability diverges";
    EXPECT_NEAR(dml[n].m, reference[n].m, ScaledOutputBound(reference[n].m))
        << "sample " << n << ": moves-left diverges";

    float ref_absmax = 0.0f, worst = 0.0f;
    int worst_move = -1;
    for (int i = 0; i < 1858; ++i) {
      ref_absmax = std::max(ref_absmax, std::fabs(reference[n].policy[i]));
      const float diff =
          std::fabs(dml[n].policy[i] - reference[n].policy[i]);
      if (diff > worst) {
        worst = diff;
        worst_move = i;
      }
    }
    EXPECT_LT(worst, ScaledOutputBound(ref_absmax))
        << "sample " << n << ": policy diverges (worst move " << worst_move
        << ", diff " << worst << ")";

    // Decision parity per SAMPLE, not only for sample 0. A wrong per-sample
    // stride can leave sample 0 correct and flip the move played in every
    // other position of the batch, which is exactly how the policy_finalize
    // ROW_STRIDE bug presented.
    int dml_best = 0, ref_best = 0;
    for (int i = 1; i < 1858; ++i) {
      if (dml[n].policy[i] > dml[n].policy[dml_best]) dml_best = i;
      if (reference[n].policy[i] > reference[n].policy[ref_best]) ref_best = i;
    }
    EXPECT_EQ(dml_best, ref_best)
        << "sample " << n << ": policy argmax differs, directml picks "
        << dml_best << " (logit " << dml[n].policy[dml_best] << "), blas picks "
        << ref_best << " (logit " << reference[n].policy[ref_best] << ")";
  }
}

void CompareBackends(const pblczero::Net& net,
                     const OptionsDict* test_options = nullptr) {
  const InputPlanes planes = EncodeStartPos();

  ASSERT_TRUE(HasBackend("blas"))
      << "blas backend not compiled into the test binary";
  const Outputs reference = RunNetwork("blas", net, planes);

  // LC0_TEST_BACKEND swaps what is compared against the BLAS reference.
  // Setting it to "eigen" measures the reference against ITSELF: eigen runs
  // the same network_blas.cc code with a different GEMM, so the difference is
  // purely accumulation order. That is the noise floor this suite's tolerance
  // should sit just above -- a bar derived from a measurement rather than
  // from the size of the bugs already caught, which is survivorship.
  const char* backend_env = getenv("LC0_TEST_BACKEND");
  const std::string test_backend = backend_env ? backend_env : "directml";
  if (!HasBackend(test_backend)) {
    GTEST_SKIP() << test_backend << " backend not compiled in";
  }
  // Availability was settled above, for the machine. Past this point every
  // backend exception -- CreateOperator, a sizing guard, dispatch, output --
  // is a real failure and must fail the test, not skip it. eigen is CPU, so
  // no hardware preflight applies to it.
  if (test_backend == "directml" && !DirectMlAvailability().available) {
    GTEST_SKIP() << "no usable directml device: "
                 << DirectMlAvailability().reason;
  }
  const Outputs dml = RunNetwork(test_backend, net, planes, test_options);

  // Bounds and their calibration live with the constants above.
  EXPECT_NEAR(dml.q, reference.q, BoundedOutputBound())
      << "WDL value Q diverges between directml and blas";
  EXPECT_NEAR(dml.d, reference.d, BoundedOutputBound())
      << "WDL draw probability diverges between directml and blas";
  EXPECT_NEAR(dml.m, reference.m, ScaledOutputBound(reference.m))
      << "moves-left diverges between directml and blas";

  if (getenv("LC0_DIAG_OUTPUTS")) {
    float dml_absmax = 0.0f, ref_absmax = 0.0f;
    for (int i = 0; i < 1858; ++i) {
      dml_absmax = std::max(dml_absmax, std::fabs(dml.policy[i]));
      ref_absmax = std::max(ref_absmax, std::fabs(reference.policy[i]));
    }
    CERR << "[diag] dml q=" << dml.q << " d=" << dml.d << " m=" << dml.m
         << " policy|max|=" << dml_absmax;
    CERR << "[diag] ref q=" << reference.q << " d=" << reference.d
         << " m=" << reference.m << " policy|max|=" << ref_absmax;
    float pol_worst = 0.0f;
    for (int i = 0; i < 1858; ++i) {
      pol_worst =
          std::max(pol_worst, std::fabs(dml.policy[i] - reference.policy[i]));
    }
    auto rel = [](float diff, float ref) {
      return ref != 0.0f ? diff / std::fabs(ref) : 0.0f;
    };
    const float mdiff = std::fabs(dml.m - reference.m);
    const float qdiff = std::fabs(dml.q - reference.q);
    // d was missing here, which meant an output the suite ASSERTS on was
    // never reported by its own diagnostic; the tolerance study had to infer
    // it by subtracting rounded text.
    const float ddiff = std::fabs(dml.d - reference.d);
    CERR << std::scientific << std::setprecision(3)
         << "[diff] q " << qdiff << " (rel " << rel(qdiff, reference.q)
         << ")  d " << ddiff << " (rel " << rel(ddiff, reference.d)
         << ")  m " << mdiff << " (rel " << rel(mdiff, reference.m)
         << ")  policy " << pol_worst << " (rel "
         << rel(pol_worst, ref_absmax) << ")";
  }
  // Policy logits are unbounded too -- 6.5 on a real net, and hundreds once
  // weights are scaled up -- so scale the bar by the largest reference logit
  // rather than comparing each move against a flat 2e-4.
  float ref_absmax = 0.0f;
  for (int i = 0; i < 1858; ++i) {
    ref_absmax = std::max(ref_absmax, std::fabs(reference.policy[i]));
  }
  float worst = 0.0f;
  int worst_move = -1;
  for (int i = 0; i < 1858; ++i) {
    const float diff = std::fabs(dml.policy[i] - reference.policy[i]);
    if (diff > worst) {
      worst = diff;
      worst_move = i;
    }
  }
  EXPECT_LT(worst, ScaledOutputBound(ref_absmax))
      << "policy diverges between directml and blas (worst move "
      << worst_move << ", diff " << worst << ")";

  // Parity of decisions, not just of tensors: a net a little off everywhere
  // that never changes its best move is a better result than one closer in
  // norm that flips the move it plays. Nearly free once both outputs are in
  // hand, and it is the property the engine actually depends on.
  int dml_best = 0, ref_best = 0;
  for (int i = 1; i < 1858; ++i) {
    if (dml.policy[i] > dml.policy[dml_best]) dml_best = i;
    if (reference.policy[i] > reference.policy[ref_best]) ref_best = i;
  }
  EXPECT_EQ(dml_best, ref_best)
      << "policy argmax differs: directml picks move index " << dml_best
      << " (logit " << dml.policy[dml_best] << "), blas picks " << ref_best
      << " (logit " << reference.policy[ref_best] << ")";
}

// KDA + moves-left head, no MHA encoder: covers the MLH path
// against the BLAS reference.
pblczero::Net MakeKdaMlhNet() {
  const NetDims d;
  const int input_size = kInputPlanes + 64;
  const int mlh = 4;
  std::mt19937 rng(55);
  pblczero::Net file;
  auto* weights = file.mutable_weights();
  auto* nf = file.mutable_format()->mutable_network_format();
  using NF = pblczero::NetworkFormat;
  nf->set_input(NF::INPUT_CLASSICAL_112_PLANE);
  nf->set_network(NF::NETWORK_KDA_HYBRID_WITH_MULTIHEADFORMAT);
  nf->set_policy(NF::POLICY_ATTENTION);
  nf->set_value(NF::VALUE_WDL);
  nf->set_moves_left(NF::MOVES_LEFT_V1);
  nf->set_input_embedding(NF::INPUT_EMBEDDING_NONE);
  nf->set_default_activation(NF::DEFAULT_ACTIVATION_RELU);
  nf->set_ffn_activation(NF::ACTIVATION_DEFAULT);
  nf->set_smolgen_activation(NF::ACTIVATION_DEFAULT);
  for (int dir : {1, 2, 3, 4}) nf->add_kda_directions(static_cast<NF::KdaDirection>(dir));
  FillLayer(weights->mutable_ip_emb_w(), RandomVec(rng, d.embedding * input_size, 0.05f));
  FillLayer(weights->mutable_ip_emb_b(), RandomVec(rng, d.embedding, 0.05f));
  weights->set_headcount(d.heads);
  FillKdaEncoder(&file, rng, d);
  FillPolicyAndValueHeads(&file, rng, d, true, mlh);
  return file;
}

TEST(DirectMlKdaParity, MatchesBlasOnKdaMlhNet) { CompareBackends(MakeKdaMlhNet()); }

// Smolgen dimensions, named as the BLAS reference names them
// (network_blas.cc EncodeLayer): compress is [hidden_channels, embedding],
// dense1 is [hidden_sz, 64 * hidden_channels], dense2 is
// [gen_outputs, hidden_sz], and the shared global table is
// [64 * 64, gen_outputs / heads].
struct SmolgenDims {
  int hidden_channels = 8;
  int hidden_sz = 16;
  int gen_outputs = 64;  // heads * per-head generated width
};

// Adds smolgen to the net's last encoder plus the shared global table.
//
// No parity net had smolgen before, which is why two bugs lived in that path
// unnoticed: the attention graph added an unbound bias tensor whenever a
// block had NO smolgen, and the generated-bias matmul ran as a hand-written
// kernel that was never checked against BLAS.
void FillSmolgen(pblczero::Net* net, std::mt19937& rng, const NetDims& d,
                 const SmolgenDims& sd) {
  auto* weights = net->mutable_weights();
  auto* enc = weights->mutable_encoder(weights->encoder_size() - 1);
  auto* smol = enc->mutable_mha()->mutable_smolgen();
  FillLayer(smol->mutable_compress(),
            RandomVec(rng, sd.hidden_channels * d.embedding, 0.1f));
  FillLayer(smol->mutable_dense1_w(),
            RandomVec(rng, sd.hidden_sz * 64 * sd.hidden_channels, 0.05f));
  FillLayer(smol->mutable_dense1_b(), RandomVec(rng, sd.hidden_sz, 0.05f));
  FillLayer(smol->mutable_ln1_gammas(), GammaVec(rng, sd.hidden_sz));
  FillLayer(smol->mutable_ln1_betas(), RandomVec(rng, sd.hidden_sz, 0.05f));
  FillLayer(smol->mutable_dense2_w(),
            RandomVec(rng, sd.gen_outputs * sd.hidden_sz, 0.05f));
  FillLayer(smol->mutable_dense2_b(), RandomVec(rng, sd.gen_outputs, 0.05f));
  FillLayer(smol->mutable_ln2_gammas(), GammaVec(rng, sd.gen_outputs));
  FillLayer(smol->mutable_ln2_betas(), RandomVec(rng, sd.gen_outputs, 0.05f));
  FillLayer(weights->mutable_smolgen_w(),
            RandomVec(rng, 64 * 64 * (sd.gen_outputs / d.heads), 0.05f));
}

// The same net at a real net's dimensions. Every other synthetic net here is
// tiny (embedding 32, 8 heads, policy d_model 32) while every trained net is
// embedding 128 with 16 heads and policy d_model 128, and the backend is
// wrong on real nets while passing all the small ones -- so the dimensions
// are the variable worth isolating.
pblczero::Net MakeNetWithDims(const NetDims& d, unsigned seed,
                              const KdaFeatures& feat = KdaFeatures(),
                              float head_scale = 1.0f) {
  const int input_size = kInputPlanes + 64;
  const int mlh = 4;
  std::mt19937 rng(seed);
  pblczero::Net file;
  auto* weights = file.mutable_weights();
  auto* nf = file.mutable_format()->mutable_network_format();
  using NF = pblczero::NetworkFormat;
  nf->set_input(NF::INPUT_CLASSICAL_112_PLANE);
  nf->set_network(NF::NETWORK_KDA_HYBRID_WITH_MULTIHEADFORMAT);
  nf->set_policy(NF::POLICY_ATTENTION);
  nf->set_value(NF::VALUE_WDL);
  nf->set_moves_left(NF::MOVES_LEFT_V1);
  nf->set_input_embedding(NF::INPUT_EMBEDDING_NONE);
  nf->set_default_activation(NF::DEFAULT_ACTIVATION_RELU);
  nf->set_ffn_activation(NF::ACTIVATION_DEFAULT);
  nf->set_smolgen_activation(NF::ACTIVATION_DEFAULT);
  nf->add_kda_directions(static_cast<NF::KdaDirection>(1));
  FillLayer(weights->mutable_ip_emb_w(),
            RandomVec(rng, d.embedding * input_size, 0.05f));
  FillLayer(weights->mutable_ip_emb_b(), RandomVec(rng, d.embedding, 0.05f));
  weights->set_headcount(d.heads);
  FillKdaEncoder(&file, rng, d, feat);
  FillPolicyAndValueHeads(&file, rng, d, true, mlh, head_scale);
  return file;
}

// Matches kda-native-935532: embedding 128, 16 heads, KDA key/value dim 32,
// gate rank 32, encoder DFF 256, policy d_model 128.
NetDims RealisticDims() {
  NetDims d;
  d.embedding = 128;
  d.heads = 16;
  d.key_dim = 32;
  d.value_dim = 32;
  d.gate_rank = 32;
  d.dff = 256;
  d.pol_emb = 128;
  d.pol_dmodel = 128;
  d.val_planes = 128;
  d.val_channels = 128;
  d.mlh_hidden = 128;
  return d;
}

// Input gating populated, in the [channels][64] layout real nets use. Every
// other synthetic net here leaves ip_mult_gate/ip_add_gate empty, so
// has_gating_ is false and the gating path is dead under test -- which is
// exactly how a per-channel broadcast of a per-square matrix survived 36
// passing tests and was only caught by a real net.
//
// The general rule, and worth applying to the other optional features: a
// feature flag should be exercised in BOTH states somewhere in the suite. A
// guard that is always true hides its else-branch just as thoroughly as one
// that is always false.
pblczero::Net MakeGatedNet(const NetDims& d, unsigned seed) {
  pblczero::Net file = MakeNetWithDims(d, seed);
  std::mt19937 rng(seed ^ 0x9e37u);
  auto* w = file.mutable_weights();
  // Values must vary across squares, or a per-channel broadcast would still
  // agree with a per-square read and the test would prove nothing.
  FillLayer(w->mutable_ip_mult_gate(),
            RandomVec(rng, static_cast<size_t>(d.embedding) * 64, 0.3f));
  FillLayer(w->mutable_ip_add_gate(),
            RandomVec(rng, static_cast<size_t>(d.embedding) * 64, 0.1f));
  return file;
}

// Batch tests. These are the ones that cover per-sample indexing in every
// HLSL kernel; the single-position cases above cannot.
TEST(DirectMlKdaParity, MatchesBlasOnBatchOfTwo) {
  CompareBackendsBatch(MakeKdaMlhNet(), 2);
}

TEST(DirectMlKdaParity, MatchesBlasOnBatchOfEight) {
  CompareBackendsBatch(MakeKdaMlhNet(), 8);
}

TEST(DirectMlKdaParity, MatchesBlasOnBatchOfEightRealisticDims) {
  CompareBackendsBatch(MakeNetWithDims(RealisticDims(), 8001), 8);
}

// Batches that land on rungs the 8-rung ladder never had. Every size here is
// a rung in its own right, so each compiles a graph at load that no other
// test exercises, and each is a size the OLD ladder would have padded away
// to 16/32/64 -- meaning these paths ran in production under a padded graph
// and are only now evaluated at their true width.
//
// Distinct positions per slot, as always: a batch of identical inputs makes
// every row hold the same numbers, so any per-sample indexing error hides
// behind a green checkmark.
TEST(DirectMlKdaParity, MatchesBlasOnNewLadderRungTwelve) {
  CompareBackendsBatch(MakeKdaMlhNet(), 12);
}

TEST(DirectMlKdaParity, MatchesBlasOnNewLadderRungTwentyFour) {
  CompareBackendsBatch(MakeKdaMlhNet(), 24);
}

// One size BETWEEN two new rungs, so the padding path itself is covered: 20
// rounds up to 24, and the extra four rows must not disturb the twenty real
// ones.
TEST(DirectMlKdaParity, MatchesBlasOnBatchPaddedToNewRung) {
  CompareBackendsBatch(MakeKdaMlhNet(), 20);
}


TEST(DirectMlKdaParity, MatchesBlasOnGatedEmbeddingNet) {
  CompareBackends(MakeGatedNet(NetDims(), 6001));
}

TEST(DirectMlKdaParity, MatchesBlasOnGatedEmbeddingRealisticDims) {
  CompareBackends(MakeGatedNet(RealisticDims(), 6002));
}

// A policy encoder wide enough that its own scratch requirement dominates.
//
// The shape matters: the body must stay SMALL. A realistic KDA body pushes
// scratch_elems to ~2720, which would swamp a policy encoder's 3 * d_model and
// prove nothing. With the default tiny body the old sizing offered 320
// elements per token -- max(2 * ip2_pol_b + 64, 2 * ip_pol_b, KDA terms) --
// against the 3 * d_model = 384 the encoder's q/k/v actually need.
//
// 128 is the smallest power-of-two width that trips it: at 64 the encoder
// needs 3 * 64 = 192, which still fits under the ~196 the KDA body reserves
// anyway, so a narrower net would pass with or without the fix and prove
// nothing. Verified as a real regression test by disabling the policy fold in
// network_directml.cc: the guard then fires with "needs 25165824 bytes of
// scratch for q/k/v but only 20971520 are sized (policy d_model 128)", and
// both tests below pass with it restored.
pblczero::Net MakeWidePolicyEncoderNet(int pol_d_model) {
  NetDims d;
  // The encoder's embedding and d_model must match: every encoder in this
  // backend projects q/k/v from the embedding width, and DirectML rejects
  // the graph outright (CreateOperator throws) when they differ.
  d.pol_emb = pol_d_model;
  d.pol_dmodel = pol_d_model;
  std::mt19937 rng(9100 + pol_d_model);
  pblczero::Net file = MakeNetWithDims(d, 9100 + pol_d_model);
  FillPolicyEncoder(&file, rng, d.pol_emb, pol_d_model, /*heads=*/8,
                    /*dff=*/64);
  return file;
}

TEST(DirectMlKdaParity, MatchesBlasOnWidePolicyEncoderNet) {
  CompareBackends(MakeWidePolicyEncoderNet(128));
}

TEST(DirectMlKdaParity, MatchesBlasOnWidePolicyEncoderBatch) {
  CompareBackendsBatch(MakeWidePolicyEncoderNet(128), 4);
}

// Wide policy-encoder FFN. Every other fixture in this file leaves the policy
// encoder's dff at 64; this drives it to 384, a geometry nothing else here
// reaches. What it checks is that DirectML's graph creation and binding agree
// numerically with BLAS's ForwardEncoderLayer at that width, at batch 1 and
// batch 4.
//
// It does NOT guard a buffer-sizing invariant, and an earlier version of this
// comment wrongly claimed it did. ForwardEncoderLayer sizes its own scratch
// from dff before the FFN runs (network_blas.cc:513-514,
// `vec_adjust(encoder_buffer4, batch * kSquares * max(kSquares * heads,
// dff_size))`), so the FFN write is covered by construction and there is no
// gap for a test to protect.
//
// pol_emb must equal pol_dmodel, for the same reason MakeWidePolicyEncoderNet
// states: DirectML rejects the graph outright when they differ.
pblczero::Net MakeWideFfnPolicyEncoderNet(int dff) {
  NetDims d;
  d.pol_emb = 128;
  d.pol_dmodel = 128;
  std::mt19937 rng(9400 + dff);
  pblczero::Net file = MakeNetWithDims(d, 9400 + dff);
  FillPolicyEncoder(&file, rng, d.pol_emb, d.pol_dmodel, /*heads=*/8,
                    /*dff=*/dff);
  return file;
}

TEST(DirectMlKdaParity, MatchesBlasOnWideFfnPolicyEncoder) {
  CompareBackends(MakeWideFfnPolicyEncoderNet(384));
}

TEST(DirectMlKdaParity, MatchesBlasOnWideFfnPolicyEncoderBatch) {
  CompareBackendsBatch(MakeWideFfnPolicyEncoderNet(384), 4);
}

// The local 3x3 depthwise convolution before the KDA mixer (added in b3bc1c5)
// had ZERO parity coverage in either direction: every net in this suite
// hardcoded local_conv=false, so the feature was live in production and never
// once compared against BLAS. Same shape as the input-gating bug, whose guard
// was likewise false in all 36 tests of the day.
//
// It is its own handwritten HLSL path with board-edge clamping and an explicit
// per-sample batch_base, so a batch > 1 case is required as well: at batch 1
// every batch_base is 0 and a wrong sample stride cannot be seen.
pblczero::Net MakeLocalConvNet(unsigned seed) {
  KdaFeatures feat;
  feat.local_conv = true;
  // Measured, not guessed: at the default scale this net's policy peaks at
  // 0.037 and q at 0.0036, so bypassing the convolution moved policy by only
  // 1.9e-4 -- under the 2e-4 absolute floor, and the test passed while the
  // feature was demonstrably absent. This amplifier lifts the outputs into
  // the range the bar discriminates in.
  constexpr float kLocalConvHeadScale = 12.0f;
  return MakeNetWithDims(NetDims(), seed, feat, kLocalConvHeadScale);
}

TEST(DirectMlKdaParity, MatchesBlasOnLocalConvNet) {
  CompareBackends(MakeLocalConvNet(9401));
}

TEST(DirectMlKdaParity, MatchesBlasOnLocalConvBatch) {
  CompareBackendsBatch(MakeLocalConvNet(9402), 4);
}

// The other three KDA feature switches were pinned to a single value in every
// net in this file: output_gate and output_rms_norm always true, qkv_silu
// always true. Their disabled branches were therefore dead under test while
// live in production -- the same one-sided-coverage shape as the input-gating
// bug and the local convolution, found by auditing the switches rather than by
// anything failing.
//
// One flag per net, deliberately. A single all-off net would be cheaper but
// worse: combined toggles can cancel or mask an isolated branch defect, and
// when such a net failed it would not say which branch broke.
//
// Dimensions are RealisticDims() throughout, and every feature setting except
// the named toggle matches the existing passing MatchesBlasOnRealisticDimsNet.
// The WEIGHTS differ from it: that fixture seeds 2024 and these seed 9501-9504,
// which is deliberate seed diversity rather than an oversight. So these are not
// a controlled A/B against that fixture, and nothing here should be read as
// isolating the flag's effect on OUTPUT. What each parity comparison isolates
// is the flag's effect on AGREEMENT: BLAS and DirectML are handed byte-identical
// weights, so any divergence is an implementation difference in the branch the
// toggle selects, whatever the weights happen to be.
pblczero::Net MakeOutputGateDisabledNet(unsigned seed) {
  KdaFeatures feat;
  feat.output_gate = false;
  return MakeNetWithDims(RealisticDims(), seed, feat);
}

pblczero::Net MakeOutputRmsNormDisabledNet(unsigned seed) {
  KdaFeatures feat;
  feat.output_rms_norm = false;
  return MakeNetWithDims(RealisticDims(), seed, feat);
}

pblczero::Net MakeQkvSiluDisabledNet(unsigned seed) {
  KdaFeatures feat;
  feat.qkv_silu = false;
  return MakeNetWithDims(RealisticDims(), seed, feat);
}

TEST(DirectMlKdaParity, MatchesBlasOnOutputGateDisabled) {
  CompareBackends(MakeOutputGateDisabledNet(9501));
}

TEST(DirectMlKdaParity, MatchesBlasOnOutputRmsNormDisabled) {
  CompareBackends(MakeOutputRmsNormDisabledNet(9502));
}

TEST(DirectMlKdaParity, MatchesBlasOnQkvSiluDisabled) {
  CompareBackends(MakeQkvSiluDisabledNet(9503));
}

// Batch > 1 on one of the three. The disabled branches sit inside the KDA
// mixer, which indexes per sample, so a batch case covers strides the
// single-position tests cannot reach. Kept on one fixture rather than all
// three: the per-sample indexing is shared, so repeating it would add runtime
// without adding coverage.
TEST(DirectMlKdaParity, MatchesBlasOnOutputGateDisabledBatch) {
  CompareBackendsBatch(MakeOutputGateDisabledNet(9504), 4);
}

// The BLAS reference sizes buffer1/buffer2/buffer3 from max_channels, a BODY
// quantity, but the attention policy head writes into all three with its OWN
// widths. Either width crossing max_channels overruns the allocation and
// smashes the process heap; the fault then surfaces at some later unrelated
// allocation, pointing nowhere near the cause. This is a defect in the
// REFERENCE, so it takes the whole parity harness down with it rather than
// failing the backend under test.
//
// max_channels for these synthetic nets is the input width, kInputPlanes(112)
// + 64 positional-encoding channels = 176, which is why 192 is the trip width
// and 128 the safe one.
//
// The two hazards are separated deliberately. MakeWidePolicyEncoderNet above
// ties pol_emb == pol_dmodel, because an encoder projects q/k/v from the
// embedding width and DirectML rejects the graph when they differ -- but that
// coupling would leave it unknown WHICH of the two writes overflowed. These
// nets carry no policy encoder, so the widths are free, and each one isolates
// a single write:
//
//   embedding-wide: exercises the policy-embedding Forward1D into buffer2
//   d_model-wide:   exercises the Q/K writes into buffer1/buffer3 and the
//                   policy_d_model strides that index them afterwards
pblczero::Net MakePolicyEmbeddingWiderThanBodyNet() {
  NetDims d;
  d.pol_emb = 192;     // > max_channels 176
  d.pol_dmodel = 128;  // <= max_channels, so only the embedding write trips
  return MakeNetWithDims(d, 9301);
}

pblczero::Net MakePolicyDModelWiderThanBodyNet() {
  NetDims d;
  d.pol_emb = 128;     // <= max_channels, so the embedding write is safe
  d.pol_dmodel = 192;  // > max_channels 176
  return MakeNetWithDims(d, 9302);
}

TEST(DirectMlKdaParity, MatchesBlasOnPolicyEmbeddingWiderThanBody) {
  CompareBackends(MakePolicyEmbeddingWiderThanBodyNet());
}

// Batch > 1 on at least one of the pair: the Q/K path is indexed per sample
// with a policy_d_model stride, so a batch case covers strides the
// single-position case cannot reach.
TEST(DirectMlKdaParity, MatchesBlasOnPolicyDModelWiderThanBodyBatch) {
  CompareBackendsBatch(MakePolicyDModelWiderThanBodyNet(), 4);
}

TEST(DirectMlKdaParity, MatchesBlasOnPolicyDModelWiderThanBody) {
  CompareBackends(MakePolicyDModelWiderThanBodyNet());
}

TEST(DirectMlKdaParity, MatchesBlasOnRealisticDimsNet) {
  CompareBackends(MakeNetWithDims(RealisticDims(), 2024));
}

// Same, but with only the policy head widened, to separate a policy-head
// size problem from a body/encoder one.
TEST(DirectMlKdaParity, MatchesBlasOnWidePolicyHeadNet) {
  NetDims d;
  d.pol_emb = 128;
  d.pol_dmodel = 128;
  CompareBackends(MakeNetWithDims(d, 2025));
}

// One dimension at a time, to name the one that breaks it.
TEST(DirectMlKdaParity, DimBisect_Embedding128) {
  NetDims d; d.embedding = 128;
  CompareBackends(MakeNetWithDims(d, 3001));
}
TEST(DirectMlKdaParity, DimBisect_Heads16) {
  NetDims d; d.heads = 16;
  CompareBackends(MakeNetWithDims(d, 3002));
}
TEST(DirectMlKdaParity, DimBisect_KeyValue32) {
  NetDims d; d.key_dim = 32; d.value_dim = 32;
  CompareBackends(MakeNetWithDims(d, 3003));
}
TEST(DirectMlKdaParity, DimBisect_GateRank32) {
  NetDims d; d.gate_rank = 32;
  CompareBackends(MakeNetWithDims(d, 3004));
}
TEST(DirectMlKdaParity, DimBisect_Dff256) {
  NetDims d; d.dff = 256;
  CompareBackends(MakeNetWithDims(d, 3005));
}
// Pairs. KD = heads * key_dim and VD = heads * value_dim scale
// multiplicatively, so those are the ones that can blow a per-token budget
// while each factor alone looks harmless.
TEST(DirectMlKdaParity, DimBisect_Heads16_KeyValue32) {
  NetDims d; d.heads = 16; d.key_dim = 32; d.value_dim = 32;
  CompareBackends(MakeNetWithDims(d, 3006));
}
TEST(DirectMlKdaParity, DimBisect_Emb128_Heads16) {
  NetDims d; d.embedding = 128; d.heads = 16;
  CompareBackends(MakeNetWithDims(d, 3007));
}
TEST(DirectMlKdaParity, DimBisect_Emb128_KeyValue32) {
  NetDims d; d.embedding = 128; d.key_dim = 32; d.value_dim = 32;
  CompareBackends(MakeNetWithDims(d, 3008));
}
TEST(DirectMlKdaParity, DimBisect_Heads16_Key32Only) {
  NetDims d; d.heads = 16; d.key_dim = 32;
  CompareBackends(MakeNetWithDims(d, 3009));
}
TEST(DirectMlKdaParity, DimBisect_Heads16_Value32Only) {
  NetDims d; d.heads = 16; d.value_dim = 32;
  CompareBackends(MakeNetWithDims(d, 3010));
}
// Delta-debug from the failing side: RealisticDims with one field put back
// to its small default. Whichever revert makes it pass is required for the
// bug.
TEST(DirectMlKdaParity, DeltaRevert_Embedding) {
  NetDims d = RealisticDims(); d.embedding = 32;
  CompareBackends(MakeNetWithDims(d, 4001));
}
TEST(DirectMlKdaParity, DeltaRevert_Heads) {
  NetDims d = RealisticDims(); d.heads = 8;
  CompareBackends(MakeNetWithDims(d, 4002));
}
TEST(DirectMlKdaParity, DeltaRevert_KeyValue) {
  NetDims d = RealisticDims(); d.key_dim = 4; d.value_dim = 4;
  CompareBackends(MakeNetWithDims(d, 4003));
}
TEST(DirectMlKdaParity, DeltaRevert_GateRank) {
  NetDims d = RealisticDims(); d.gate_rank = 4;
  CompareBackends(MakeNetWithDims(d, 4004));
}
TEST(DirectMlKdaParity, DeltaRevert_Dff) {
  NetDims d = RealisticDims(); d.dff = 64;
  CompareBackends(MakeNetWithDims(d, 4005));
}
TEST(DirectMlKdaParity, DeltaRevert_HeadSizes) {
  NetDims d = RealisticDims();
  d.pol_emb = 32; d.pol_dmodel = 32; d.val_planes = 32; d.val_channels = 32;
  CompareBackends(MakeNetWithDims(d, 4006));
}
// Head sizes are the necessary ingredient; split policy from value.
TEST(DirectMlKdaParity, DeltaRevert_PolicyHeadOnly) {
  NetDims d = RealisticDims(); d.pol_emb = 32; d.pol_dmodel = 32;
  CompareBackends(MakeNetWithDims(d, 4007));
}
TEST(DirectMlKdaParity, DeltaRevert_ValueHeadOnly) {
  NetDims d = RealisticDims(); d.val_planes = 32; d.val_channels = 32;
  CompareBackends(MakeNetWithDims(d, 4008));
}
TEST(DirectMlKdaParity, WideValueHeadSmallBody) {
  NetDims d; d.val_planes = 128; d.val_channels = 128;
  CompareBackends(MakeNetWithDims(d, 4009));
}

// The full shape of a real trained net at real dimensions: PE_DENSE input
// embedding, three KDA encoders plus one MHA encoder carrying smolgen, MLH,
// and 128-wide heads. Everything a real net has except LINEAR16 weights.
pblczero::Net MakeFullRealisticNet(bool pe_dense, bool smolgen, bool mha) {
  const NetDims d = RealisticDims();
  const int dense_size = 32;
  const int input_size =
      kInputPlanes + (pe_dense ? dense_size : 64);
  std::mt19937 rng(5150);
  pblczero::Net file;
  auto* weights = file.mutable_weights();
  auto* nf = file.mutable_format()->mutable_network_format();
  using NF = pblczero::NetworkFormat;
  nf->set_input(NF::INPUT_CLASSICAL_112_PLANE);
  nf->set_network(NF::NETWORK_KDA_HYBRID_WITH_MULTIHEADFORMAT);
  nf->set_policy(NF::POLICY_ATTENTION);
  nf->set_value(NF::VALUE_WDL);
  nf->set_moves_left(NF::MOVES_LEFT_V1);
  nf->set_input_embedding(pe_dense ? NF::INPUT_EMBEDDING_PE_DENSE
                                   : NF::INPUT_EMBEDDING_NONE);
  nf->set_default_activation(NF::DEFAULT_ACTIVATION_MISH);
  nf->set_ffn_activation(NF::ACTIVATION_DEFAULT);
  nf->set_smolgen_activation(NF::ACTIVATION_SWISH);
  for (int dir : {9, 10, 11, 12}) {
    nf->add_kda_directions(static_cast<NF::KdaDirection>(dir));
  }

  FillLayer(weights->mutable_ip_emb_w(),
            RandomVec(rng, d.embedding * input_size, 0.05f));
  FillLayer(weights->mutable_ip_emb_b(), RandomVec(rng, d.embedding, 0.05f));
  if (pe_dense) {
    FillLayer(weights->mutable_ip_emb_preproc_w(),
              RandomVec(rng, 64 * dense_size * 64 * 12, 0.05f));
    FillLayer(weights->mutable_ip_emb_preproc_b(),
              RandomVec(rng, 64 * dense_size, 0.05f));
    FillLayer(weights->mutable_ip_emb_ln_gammas(),
              GammaVec(rng, d.embedding));
    FillLayer(weights->mutable_ip_emb_ln_betas(),
              RandomVec(rng, d.embedding, 0.05f));
    auto* ffn = weights->mutable_ip_emb_ffn();
    FillLayer(ffn->mutable_dense1_w(),
              GammaVec(rng, d.embedding * d.embedding));
    FillLayer(ffn->mutable_dense1_b(), RandomVec(rng, d.embedding, 0.05f));
    FillLayer(ffn->mutable_dense2_w(),
              GammaVec(rng, d.embedding * d.embedding));
    FillLayer(ffn->mutable_dense2_b(), RandomVec(rng, d.embedding, 0.05f));
    FillLayer(weights->mutable_ip_emb_ffn_ln_gammas(),
              GammaVec(rng, d.embedding));
    FillLayer(weights->mutable_ip_emb_ffn_ln_betas(),
              RandomVec(rng, d.embedding, 0.05f));
  }
  weights->set_headcount(d.heads);
  FillKdaEncoder(&file, rng, d);
  FillKdaEncoder(&file, rng, d);
  FillKdaEncoder(&file, rng, d);
  if (mha) {
    FillMhaEncoder(&file, rng, d);
    if (smolgen) {
      SmolgenDims sd;
      sd.hidden_channels = 32;
      sd.hidden_sz = 256;
      sd.gen_outputs = d.heads * 16;
      FillSmolgen(&file, rng, d, sd);
    }
  }
  FillPolicyAndValueHeads(&file, rng, d, true, 32);
  return file;
}

TEST(DirectMlKdaParity, FullRealistic_NoPeDenseNoMha) {
  CompareBackends(MakeFullRealisticNet(false, false, false));
}
TEST(DirectMlKdaParity, FullRealistic_PeDenseOnly) {
  CompareBackends(MakeFullRealisticNet(true, false, false));
}
TEST(DirectMlKdaParity, FullRealistic_MhaNoSmolgen) {
  CompareBackends(MakeFullRealisticNet(false, false, true));
}
TEST(DirectMlKdaParity, FullRealistic_MhaSmolgen) {
  CompareBackends(MakeFullRealisticNet(false, true, true));
}
TEST(DirectMlKdaParity, FullRealistic_Everything) {
  CompareBackends(MakeFullRealisticNet(true, true, true));
}

// The same KDA encoder driven by the four serpentine (boustrophedon)
// traversals, directions 13/14/15/16 alongside 9 and 11.
//
// These were not covered anywhere, and the DirectML recurrence kernel used to
// resolve the square order with a branch chain that stopped at direction 8.
// Anything above it fell through to `square = token`, so a net trained with a
// serpentine direction loaded, ran, and returned quietly wrong evaluations --
// no error, no warning. The kernel now indexes the shared table from
// neural/kda_directions.h, and the backend rejects anything outside 1-16 at
// load rather than guessing.
pblczero::Net MakeKdaSerpentineNet() {
  const NetDims d;
  const int input_size = kInputPlanes + 64;
  const int mlh = 4;
  std::mt19937 rng(99);
  pblczero::Net file;
  auto* weights = file.mutable_weights();
  auto* nf = file.mutable_format()->mutable_network_format();
  using NF = pblczero::NetworkFormat;
  nf->set_input(NF::INPUT_CLASSICAL_112_PLANE);
  nf->set_network(NF::NETWORK_KDA_HYBRID_WITH_MULTIHEADFORMAT);
  nf->set_policy(NF::POLICY_ATTENTION);
  nf->set_value(NF::VALUE_WDL);
  nf->set_moves_left(NF::MOVES_LEFT_V1);
  nf->set_input_embedding(NF::INPUT_EMBEDDING_NONE);
  nf->set_default_activation(NF::DEFAULT_ACTIVATION_RELU);
  nf->set_ffn_activation(NF::ACTIVATION_DEFAULT);
  nf->set_smolgen_activation(NF::ACTIVATION_DEFAULT);
  for (int dir : {9, 11, 13, 15}) {
    nf->add_kda_directions(static_cast<NF::KdaDirection>(dir));
  }
  FillLayer(weights->mutable_ip_emb_w(),
            RandomVec(rng, d.embedding * input_size, 0.05f));
  FillLayer(weights->mutable_ip_emb_b(), RandomVec(rng, d.embedding, 0.05f));
  weights->set_headcount(d.heads);
  FillKdaEncoder(&file, rng, d);
  FillPolicyAndValueHeads(&file, rng, d, true, mlh);
  return file;
}

TEST(DirectMlKdaParity, MatchesBlasOnKdaSerpentineNet) {
  CompareBackends(MakeKdaSerpentineNet());
}

// The reverse serpentine traversals, directions 10/12/14/16.
pblczero::Net MakeKdaSerpentineReverseNet() {
  pblczero::Net file = MakeKdaSerpentineNet();
  auto* nf = file.mutable_format()->mutable_network_format();
  nf->mutable_kda_directions()->clear();
  using NF = pblczero::NetworkFormat;
  for (int dir : {10, 12, 14, 16}) {
    nf->add_kda_directions(static_cast<NF::KdaDirection>(dir));
  }
  return file;
}

TEST(DirectMlKdaParity, MatchesBlasOnKdaSerpentineReverseNet) {
  CompareBackends(MakeKdaSerpentineReverseNet());
}

// End-to-end check against a real trained net, if one is pointed at. Set
// LC0_TEST_REAL_NET to a .pb.gz path to run it; skipped otherwise so the
// suite stays self-contained and hermetic.
TEST(DirectMlKdaParity, MatchesBlasOnRealNetFromEnv) {
  const char* path = getenv("LC0_TEST_REAL_NET");
  if (!path) GTEST_SKIP() << "set LC0_TEST_REAL_NET to a .pb.gz to run";
  pblczero::Net net = LoadWeightsFromFile(path);
  // Bisection knob: keep only the first N encoders. Both backends see the
  // same truncated net, so the comparison stays fair.
  if (const char* keep = getenv("LC0_TEST_REAL_NET_ENCODERS")) {
    const int n = atoi(keep);
    auto* w = net.mutable_weights();
    while (w->encoder_size() > n) w->mutable_encoder()->pop_back();
    CERR << "[bisect] encoders kept: " << w->encoder_size();
  }
  // Keep only encoders of one mixer type, to see which diverges.
  if (const char* mixer = getenv("LC0_TEST_KEEP_MIXER")) {
    const bool want_kda = std::string(mixer) == "kda";
    auto* w = net.mutable_weights();
    std::vector<pblczero::Weights::EncoderLayer> kept;
    for (size_t i = 0; i < w->encoder_size(); ++i) {
      const auto& enc = w->encoder(i);
      const bool is_kda =
          enc.mixer() == pblczero::Weights::EncoderLayer::MIXER_KDA;
      if (is_kda == want_kda) kept.push_back(enc);
    }
    w->mutable_encoder()->clear();
    for (const auto& e : kept) *w->add_encoder() = e;
    CERR << "[bisect] kept " << w->encoder_size() << " " << mixer
         << " encoders";
  }
  // Replace one group of a real net's weights with random values of the same
  // length. Both backends see the same mutated net, so the comparison stays
  // fair; if a group's real values are what trigger a divergence, replacing
  // that group makes the test pass.
  if (const char* group = getenv("LC0_TEST_RANDOMIZE")) {
    std::mt19937 rng(7777);
    const std::string g = group;
    auto* w = net.mutable_weights();
    auto reroll = [&](pblczero::Weights::Layer* layer) {
      const size_t n = LayerAdapter(*layer).size();
      if (n == 0) return;
      FillLayer(layer, RandomVec(rng, n, 0.05f));
    };
    if (g == "all" || g == "embedding") {
      reroll(w->mutable_ip_emb_w());
      reroll(w->mutable_ip_emb_b());
      reroll(w->mutable_ip_emb_preproc_w());
      reroll(w->mutable_ip_emb_preproc_b());
      reroll(w->mutable_ip_emb_ln_gammas());
      reroll(w->mutable_ip_emb_ln_betas());
      reroll(w->mutable_ip_emb_ffn()->mutable_dense1_w());
      reroll(w->mutable_ip_emb_ffn()->mutable_dense1_b());
      reroll(w->mutable_ip_emb_ffn()->mutable_dense2_w());
      reroll(w->mutable_ip_emb_ffn()->mutable_dense2_b());
      reroll(w->mutable_ip_emb_ffn_ln_gammas());
      reroll(w->mutable_ip_emb_ffn_ln_betas());
    }
    if (g == "all" || g == "encoders") {
      for (size_t i = 0; i < w->encoder_size(); ++i) {
        auto* e = w->mutable_encoder(i);
        reroll(e->mutable_ln1_gammas());
        reroll(e->mutable_ln1_betas());
        reroll(e->mutable_ln2_gammas());
        reroll(e->mutable_ln2_betas());
        reroll(e->mutable_ffn()->mutable_dense1_w());
        reroll(e->mutable_ffn()->mutable_dense1_b());
        reroll(e->mutable_ffn()->mutable_dense2_w());
        reroll(e->mutable_ffn()->mutable_dense2_b());
        auto* m = e->mutable_mha();
        reroll(m->mutable_q_w());
        reroll(m->mutable_q_b());
        reroll(m->mutable_k_w());
        reroll(m->mutable_k_b());
        reroll(m->mutable_v_w());
        reroll(m->mutable_v_b());
        reroll(m->mutable_dense_w());
        reroll(m->mutable_dense_b());
      }
    }
    // Narrower than "kda": only the two parameters the decay path
    // exponentiates. decay_scale = exp(a_log[head]) turns a trained value
    // into a multiplier directly, so a large trained a_log lands somewhere a
    // near-zero synthetic one never reaches.
    if (g == "decay") {
      for (size_t i = 0; i < w->encoder_size(); ++i) {
        auto* k = w->mutable_encoder(i)->mutable_kda();
        reroll(k->mutable_a_log());
        reroll(k->mutable_dt_bias());
      }
    }
    if (g == "beta") {
      for (size_t i = 0; i < w->encoder_size(); ++i) {
        auto* k = w->mutable_encoder(i)->mutable_kda();
        reroll(k->mutable_beta_w());
        reroll(k->mutable_beta_b());
      }
    }
    if (g == "all" || g == "kda") {
      for (size_t i = 0; i < w->encoder_size(); ++i) {
        auto* k = w->mutable_encoder(i)->mutable_kda();
        reroll(k->mutable_q_w());
        reroll(k->mutable_q_b());
        reroll(k->mutable_k_w());
        reroll(k->mutable_k_b());
        reroll(k->mutable_v_w());
        reroll(k->mutable_v_b());
        reroll(k->mutable_a_log());
        reroll(k->mutable_dt_bias());
        reroll(k->mutable_beta_w());
        reroll(k->mutable_beta_b());
        reroll(k->mutable_dense_w());
        reroll(k->mutable_dense_b());
      }
    }
    if (g == "all" || g == "heads") {
      auto* ph = w->mutable_policy_heads();
      reroll(ph->mutable_ip_pol_w());
      reroll(ph->mutable_ip_pol_b());
      auto* v = ph->mutable_vanilla();
      reroll(v->mutable_ip2_pol_w());
      reroll(v->mutable_ip2_pol_b());
      reroll(v->mutable_ip3_pol_w());
      reroll(v->mutable_ip3_pol_b());
      reroll(v->mutable_ip4_pol_w());
      // The value and moves-left heads, which this group used to miss.
      auto* vh = w->mutable_value_heads()->mutable_winner();
      reroll(vh->mutable_ip_val_w());
      reroll(vh->mutable_ip_val_b());
      reroll(vh->mutable_ip1_val_w());
      reroll(vh->mutable_ip1_val_b());
      reroll(vh->mutable_ip2_val_w());
      reroll(vh->mutable_ip2_val_b());
      reroll(w->mutable_ip_mov_w());
      reroll(w->mutable_ip_mov_b());
      reroll(w->mutable_ip1_mov_w());
      reroll(w->mutable_ip1_mov_b());
      reroll(w->mutable_ip2_mov_w());
      reroll(w->mutable_ip2_mov_b());
    }
    CERR << "[bisect] randomized group: " << g;
  }
  if (getenv("LC0_TEST_STRIP_MLH")) {
    net.mutable_format()->mutable_network_format()->set_moves_left(
        pblczero::NetworkFormat::MOVES_LEFT_NONE);
    CERR << "[bisect] mlh stripped";
  }
  CompareBackends(net);
}

// MHA + moves-left head, no KDA encoder: covers the MHA encoder and
// MLH paths together against the BLAS reference.
pblczero::Net MakeMhaMlhNet() {
  const NetDims d;
  const int input_size = kInputPlanes + 64;
  const int mlh = 4;
  std::mt19937 rng(66);
  pblczero::Net file;
  auto* weights = file.mutable_weights();
  auto* nf = file.mutable_format()->mutable_network_format();
  using NF = pblczero::NetworkFormat;
  nf->set_input(NF::INPUT_CLASSICAL_112_PLANE);
  nf->set_network(NF::NETWORK_KDA_HYBRID_WITH_MULTIHEADFORMAT);
  nf->set_policy(NF::POLICY_ATTENTION);
  nf->set_value(NF::VALUE_WDL);
  nf->set_moves_left(NF::MOVES_LEFT_V1);
  nf->set_input_embedding(NF::INPUT_EMBEDDING_NONE);
  nf->set_default_activation(NF::DEFAULT_ACTIVATION_RELU);
  nf->set_ffn_activation(NF::ACTIVATION_DEFAULT);
  nf->set_smolgen_activation(NF::ACTIVATION_DEFAULT);
  nf->add_kda_directions(static_cast<NF::KdaDirection>(1));
  FillLayer(weights->mutable_ip_emb_w(), RandomVec(rng, d.embedding * input_size, 0.05f));
  FillLayer(weights->mutable_ip_emb_b(), RandomVec(rng, d.embedding, 0.05f));
  weights->set_headcount(d.heads);
  FillMhaEncoder(&file, rng, d);
  FillPolicyAndValueHeads(&file, rng, d, true, mlh);
  return file;
}

TEST(DirectMlKdaParity, MatchesBlasOnMhaMlhNet) { CompareBackends(MakeMhaMlhNet()); }

pblczero::Net MakeSmolgenMhaNet() {
  const NetDims d;
  const SmolgenDims sd;
  const int input_size = kInputPlanes + 64;
  const int mlh = 4;
  std::mt19937 rng(4242);
  pblczero::Net file;
  auto* weights = file.mutable_weights();
  auto* nf = file.mutable_format()->mutable_network_format();
  using NF = pblczero::NetworkFormat;
  nf->set_input(NF::INPUT_CLASSICAL_112_PLANE);
  nf->set_network(NF::NETWORK_KDA_HYBRID_WITH_MULTIHEADFORMAT);
  nf->set_policy(NF::POLICY_ATTENTION);
  nf->set_value(NF::VALUE_WDL);
  nf->set_moves_left(NF::MOVES_LEFT_V1);
  nf->set_input_embedding(NF::INPUT_EMBEDDING_NONE);
  nf->set_default_activation(NF::DEFAULT_ACTIVATION_RELU);
  nf->set_ffn_activation(NF::ACTIVATION_DEFAULT);
  nf->set_smolgen_activation(NF::ACTIVATION_SWISH);
  nf->add_kda_directions(static_cast<NF::KdaDirection>(1));
  FillLayer(weights->mutable_ip_emb_w(),
            RandomVec(rng, d.embedding * input_size, 0.05f));
  FillLayer(weights->mutable_ip_emb_b(), RandomVec(rng, d.embedding, 0.05f));
  weights->set_headcount(d.heads);
  FillMhaEncoder(&file, rng, d);
  FillSmolgen(&file, rng, d, sd);
  FillPolicyAndValueHeads(&file, rng, d, true, mlh);
  return file;
}

// T1-like Smolgen MHA net: RELU_2 FFN activation (relu(x)^2), which the
// fused-activation path must express as one Relu + a square.
pblczero::Net MakeSmolgenMhaRelu2Net() {
  pblczero::Net file = MakeSmolgenMhaNet();
  file.mutable_format()->mutable_network_format()->set_ffn_activation(
      pblczero::NetworkFormat::ACTIVATION_RELU_2);
  return file;
}

// Exercises smolgen end to end: the compress GEMM, both MLP stages with
// their LayerNorms and activations, the shared-table bias GEMM, and the bias
// reaching the attention logits. Nothing covered any of that before, which
// is why several defects lived there -- including a graph input that was
// bound with a byte count computed from the wrong strides, so the bias was
// read as though it were absent.
TEST(DirectMlKdaParity, MatchesBlasOnSmolgenMhaNet) {
  CompareBackends(MakeSmolgenMhaNet());
}

TEST(DirectMlKdaParity, MatchesBlasOnSmolgenMhaNetBatched) {
  CompareBackendsBatch(MakeSmolgenMhaNet(), 4);
}

// ---------------------------------------------------------------------------
// Conv-tower (NETWORK_SE) fixtures: T74-like conv policy and T79-like
// attention policy on an NCHW SE-ResNet body.
// ---------------------------------------------------------------------------

void FillConvBlock(pblczero::Weights::ConvBlock* block, int out_c, int in_c,
                   int kernel, std::mt19937& rng) {
  FillLayer(block->mutable_weights(),
            RandomVec(rng, (size_t)out_c * in_c * kernel * kernel, 0.1f));
  FillLayer(block->mutable_biases(), RandomVec(rng, out_c, 0.05f));
}

void FillSeResidual(pblczero::Weights* weights, int C, int se_k,
                    std::mt19937& rng) {
  auto* res = weights->add_residual();
  FillConvBlock(res->mutable_conv1(), C, C, 3, rng);
  FillConvBlock(res->mutable_conv2(), C, C, 3, rng);
  auto* se = res->mutable_se();
  FillLayer(se->mutable_w1(), RandomVec(rng, (size_t)se_k * C, 0.1f));
  FillLayer(se->mutable_b1(), RandomVec(rng, se_k, 0.05f));
  FillLayer(se->mutable_w2(), RandomVec(rng, (size_t)2 * C * se_k, 0.1f));
  FillLayer(se->mutable_b2(), RandomVec(rng, 2 * C, 0.05f));
}

void FillConvValueAndMlh(pblczero::Weights* weights, int C, int val_c,
                         int mlh_c, std::mt19937& rng) {
  auto* vh = weights->mutable_value_heads()->mutable_winner();
  FillConvBlock(vh->mutable_value(), val_c, C, 1, rng);
  FillLayer(vh->mutable_ip1_val_w(),
            RandomVec(rng, (size_t)val_c * 64 * val_c, 0.05f));
  FillLayer(vh->mutable_ip1_val_b(), RandomVec(rng, val_c, 0.05f));
  FillLayer(vh->mutable_ip2_val_w(), RandomVec(rng, (size_t)3 * val_c, 0.05f));
  FillLayer(vh->mutable_ip2_val_b(), RandomVec(rng, 3, 0.05f));

  auto* mlh = weights->mutable_moves_left();
  FillConvBlock(mlh, mlh_c, C, 1, rng);
  FillLayer(weights->mutable_ip1_mov_w(),
            RandomVec(rng, (size_t)8 * 64 * mlh_c, 0.05f));
  FillLayer(weights->mutable_ip1_mov_b(), RandomVec(rng, 8, 0.05f));
  FillLayer(weights->mutable_ip2_mov_w(), RandomVec(rng, 8, 0.05f));
  FillLayer(weights->mutable_ip2_mov_b(), RandomVec(rng, 1, 0.05f));
}

pblczero::Net MakeSeResNetConvPolicy(int blocks = 2) {
  constexpr int C = 32;
  constexpr int kSeK = 8;
  constexpr int kPolCh = 80;  // > 73 used, like T74
  constexpr int kValC = 16;
  constexpr int kMlhC = 8;
  std::mt19937 rng(20261204);
  pblczero::Net file;
  auto* weights = file.mutable_weights();
  auto* nf = file.mutable_format()->mutable_network_format();
  using NF = pblczero::NetworkFormat;
  nf->set_input(NF::INPUT_CLASSICAL_112_PLANE);
  nf->set_network(NF::NETWORK_SE_WITH_HEADFORMAT);
  nf->set_policy(NF::POLICY_CONVOLUTION);
  nf->set_value(NF::VALUE_WDL);
  nf->set_moves_left(NF::MOVES_LEFT_V1);
  nf->set_input_embedding(NF::INPUT_EMBEDDING_NONE);
  nf->set_default_activation(NF::DEFAULT_ACTIVATION_RELU);
  nf->set_ffn_activation(NF::ACTIVATION_DEFAULT);
  nf->set_smolgen_activation(NF::ACTIVATION_DEFAULT);

  FillConvBlock(weights->mutable_input(), C, kInputPlanes, 3, rng);
  for (int i = 0; i < blocks; ++i) {
    FillSeResidual(weights, C, kSeK, rng);
  }
  auto* ph = weights->mutable_policy_heads()->mutable_vanilla();
  FillConvBlock(ph->mutable_policy1(), C, C, 3, rng);
  FillConvBlock(ph->mutable_policy(), kPolCh, C, 3, rng);
  FillConvValueAndMlh(weights, C, kValC, kMlhC, rng);
  return file;
}

pblczero::Net MakeMishSeResNetAttnPolicy(int blocks = 2) {
  constexpr int C = 32;
  constexpr int kSeK = 8;
  constexpr int kPolEmb = 32;
  constexpr int kPolD = 32;
  constexpr int kValC = 16;
  constexpr int kMlhC = 8;
  std::mt19937 rng(20261205);
  pblczero::Net file;
  auto* weights = file.mutable_weights();
  auto* nf = file.mutable_format()->mutable_network_format();
  using NF = pblczero::NetworkFormat;
  nf->set_input(NF::INPUT_CLASSICAL_112_PLANE);
  nf->set_network(NF::NETWORK_SE_WITH_HEADFORMAT);
  nf->set_policy(NF::POLICY_ATTENTION);
  nf->set_value(NF::VALUE_WDL);
  nf->set_moves_left(NF::MOVES_LEFT_V1);
  nf->set_input_embedding(NF::INPUT_EMBEDDING_NONE);
  nf->set_default_activation(NF::DEFAULT_ACTIVATION_MISH);
  nf->set_ffn_activation(NF::ACTIVATION_DEFAULT);
  nf->set_smolgen_activation(NF::ACTIVATION_DEFAULT);

  FillConvBlock(weights->mutable_input(), C, kInputPlanes, 3, rng);
  for (int i = 0; i < blocks; ++i) {
    FillSeResidual(weights, C, kSeK, rng);
  }

  auto* ph = weights->mutable_policy_heads();
  FillLayer(ph->mutable_ip_pol_w(), RandomVec(rng, (size_t)kPolEmb * C, 0.1f));
  FillLayer(ph->mutable_ip_pol_b(), RandomVec(rng, kPolEmb, 0.05f));
  auto* vanilla = ph->mutable_vanilla();
  FillLayer(vanilla->mutable_ip2_pol_w(),
            RandomVec(rng, (size_t)kPolD * kPolEmb, 0.1f));
  FillLayer(vanilla->mutable_ip2_pol_b(), RandomVec(rng, kPolD, 0.05f));
  FillLayer(vanilla->mutable_ip3_pol_w(),
            RandomVec(rng, (size_t)kPolD * kPolEmb, 0.1f));
  FillLayer(vanilla->mutable_ip3_pol_b(), RandomVec(rng, kPolD, 0.05f));
  FillLayer(vanilla->mutable_ip4_pol_w(),
            RandomVec(rng, (size_t)4 * kPolD, 0.1f));
  FillConvValueAndMlh(weights, C, kValC, kMlhC, rng);
  return file;
}

TEST(DirectMlKdaParity, MatchesBlasOnSeResNetConvPolicy) {
  CompareBackends(MakeSeResNetConvPolicy());
  CompareBackendsBatch(MakeSeResNetConvPolicy(), 4);
}

TEST(DirectMlKdaParity, MatchesBlasOnMishSeResNetAttnPolicy) {
  CompareBackends(MakeMishSeResNetAttnPolicy());
  CompareBackendsBatch(MakeMishSeResNetAttnPolicy(), 4);
}

TEST(DirectMlKdaParity, MatchesBlasWithPackedWeights) {
  OptionsDict options;
  options.Set<bool>("pack_weights", true);
  options.Set<bool>("capture", true);
  CompareBackends(MakeSeResNetConvPolicy(), &options);
  CompareBackendsBatch(MakeSeResNetConvPolicy(), 4, &options);
  CompareBackends(MakeMishSeResNetAttnPolicy(), &options);
  CompareBackendsBatch(MakeMishSeResNetAttnPolicy(), 4, &options);
  CompareBackends(MakeSmolgenMhaNet(), &options);
  CompareBackendsBatch(MakeSmolgenMhaNet(), 4, &options);
}

TEST(DirectMlKdaParity, MatchesBlasWithFusedMha) {
  OptionsDict options;
  options.Set<bool>("fused_mha", true);
  options.Set<bool>("capture", true);
  CompareBackends(MakeMhaMlhNet(), &options);
  CompareBackendsBatch(MakeMhaMlhNet(), 4, &options);
  CompareBackends(MakeSmolgenMhaNet(), &options);
  CompareBackendsBatch(MakeSmolgenMhaNet(), 4, &options);

  OptionsDict packed;
  packed.Set<bool>("fused_mha", true);
  packed.Set<bool>("pack_weights", true);
  packed.Set<bool>("capture", true);
  CompareBackendsBatch(MakeSmolgenMhaNet(), 4, &packed);
}

TEST(DirectMlKdaParity, MatchesReferenceWithInt8FlashAttnD32) {
  if (!HasBackend("directml") || !DirectMlAvailability().available) {
    GTEST_SKIP() << "no usable directml device";
  }
  auto make_d32_net = [](bool with_smolgen) {
    NetDims d;
    d.embedding = 64;
    d.heads = 2;  // head_dim = 32 -> exercises Int8FlashAttnD32
    d.dff = 128;
    d.pol_emb = 32;
    const SmolgenDims sd;
    const int input_size = kInputPlanes + 64;
    const int mlh = 4;
    std::mt19937 rng(with_smolgen ? 7331 : 7332);
    pblczero::Net file;
    auto* weights = file.mutable_weights();
    auto* nf = file.mutable_format()->mutable_network_format();
    using NF = pblczero::NetworkFormat;
    nf->set_input(NF::INPUT_CLASSICAL_112_PLANE);
    nf->set_network(NF::NETWORK_KDA_HYBRID_WITH_MULTIHEADFORMAT);
    nf->set_policy(NF::POLICY_ATTENTION);
    nf->set_value(NF::VALUE_WDL);
    nf->set_moves_left(NF::MOVES_LEFT_V1);
    nf->set_input_embedding(NF::INPUT_EMBEDDING_NONE);
    nf->set_default_activation(NF::DEFAULT_ACTIVATION_RELU);
    nf->set_ffn_activation(NF::ACTIVATION_RELU_2);
    nf->set_smolgen_activation(NF::ACTIVATION_SWISH);
    nf->add_kda_directions(static_cast<NF::KdaDirection>(1));
    FillLayer(weights->mutable_ip_emb_w(),
              RandomVec(rng, d.embedding * input_size, 0.05f));
    FillLayer(weights->mutable_ip_emb_b(), RandomVec(rng, d.embedding, 0.05f));
    weights->set_headcount(d.heads);
    FillMhaEncoder(&file, rng, d);
    if (with_smolgen) FillSmolgen(&file, rng, d, sd);
    FillPolicyAndValueHeads(&file, rng, d, true, mlh);
    return file;
  };

  OptionsDict ref_opts;
  ref_opts.Set<bool>("capture", true);
  OptionsDict int8_flash_opts;
  int8_flash_opts.Set<bool>("int8_flash_attn", true);
  int8_flash_opts.Set<bool>("capture", true);
  OptionsDict legacy_alias_opts;
  legacy_alias_opts.Set<bool>("sage_attn", true);
  legacy_alias_opts.Set<bool>("capture", true);

  for (bool with_smolgen : {false, true}) {
    const pblczero::Net net = make_d32_net(with_smolgen);
    for (int batch : {1, 4}) {
      const std::vector<InputPlanes> planes = EncodeDistinctPositions(batch);
      const std::vector<Outputs> ref =
          RunNetworkBatch("directml", net, planes, &ref_opts);
      const std::vector<Outputs> got =
          RunNetworkBatch("directml", net, planes, &int8_flash_opts);
      const std::vector<Outputs> alias =
          RunNetworkBatch("directml", net, planes, &legacy_alias_opts);
      for (int n = 0; n < batch; ++n) {
        EXPECT_NEAR(got[n].q, ref[n].q, 0.015f)
            << "smolgen=" << with_smolgen << " batch=" << batch << " n=" << n;
        EXPECT_NEAR(got[n].d, ref[n].d, 0.015f)
            << "smolgen=" << with_smolgen << " batch=" << batch << " n=" << n;
        EXPECT_FLOAT_EQ(alias[n].q, got[n].q)
            << "legacy sage_attn alias mismatch";
        EXPECT_FLOAT_EQ(alias[n].d, got[n].d)
            << "legacy sage_attn alias mismatch";
        float worst = 0.0f;
        for (int i = 0; i < 1858; ++i) {
          worst = std::max(worst, std::fabs(got[n].policy[i] - ref[n].policy[i]));
        }
        EXPECT_LT(worst, 0.025f)
            << "smolgen=" << with_smolgen << " batch=" << batch << " n=" << n;
      }
    }
  }
}

TEST(DirectMlKdaParity, MatchesReferenceWithInt8ValueAndMlhHeads) {
  if (!HasBackend("directml") || !DirectMlAvailability().available) {
    GTEST_SKIP() << "no usable directml device";
  }
  auto quantize_layer_i8 = [](pblczero::Weights::Layer* layer,
                              const std::vector<float>& vals, size_t rows,
                              size_t cols) {
    layer->Clear();
    layer->set_encoding(pblczero::Weights::Layer::INT8);
    std::string params(rows * cols, '\0');
    for (size_t r = 0; r < rows; ++r) {
      float mx = 0.0f;
      for (size_t c = 0; c < cols; ++c) {
        mx = std::max(mx, std::fabs(vals[r * cols + c]));
      }
      const float sc = std::max(mx, 1e-6f) / 127.0f;
      layer->add_scales(sc);
      for (size_t c = 0; c < cols; ++c) {
        int q = static_cast<int>(std::nearbyint(vals[r * cols + c] / sc));
        q = std::clamp(q, -127, 127);
        params[r * cols + c] = static_cast<char>(static_cast<int8_t>(q));
      }
    }
    layer->set_params(std::move(params));
  };
  auto add_static_site = [](pblczero::Weights::Int8Calibration* cal,
                            pblczero::Weights::Int8Site::Kind kind,
                            uint32_t block, size_t in_ch, float r_val,
                            float m_val) {
    auto* site = cal->add_site();
    site->set_kind(kind);
    site->set_block(block);
    FillLayer(site->mutable_r(), std::vector<float>(in_ch, r_val));
    FillLayer(site->mutable_m(), std::vector<float>(in_ch, m_val));
  };
  auto add_dyn_site = [](pblczero::Weights::Int8Calibration* cal,
                         pblczero::Weights::Int8Site::Kind kind,
                         uint32_t block) {
    auto* site = cal->add_site();
    site->set_kind(kind);
    site->set_block(block);
    site->set_flags(1u);
  };

  NetDims d;
  d.embedding = 64;
  d.heads = 2;
  d.dff = 128;
  d.pol_emb = 32;
  d.pol_dmodel = 32;
  d.val_planes = 32;
  d.val_channels = 32;
  d.mlh_hidden = 32;
  const int mlh = 4;
  const int input_size = kInputPlanes + 64;

  std::mt19937 rng(9102);
  pblczero::Net ref_net;
  auto* rw = ref_net.mutable_weights();
  auto* nf = ref_net.mutable_format()->mutable_network_format();
  using NF = pblczero::NetworkFormat;
  nf->set_input(NF::INPUT_CLASSICAL_112_PLANE);
  nf->set_network(NF::NETWORK_KDA_HYBRID_WITH_MULTIHEADFORMAT);
  nf->set_policy(NF::POLICY_ATTENTION);
  nf->set_value(NF::VALUE_WDL);
  nf->set_moves_left(NF::MOVES_LEFT_V1);
  nf->set_input_embedding(NF::INPUT_EMBEDDING_NONE);
  nf->set_default_activation(NF::DEFAULT_ACTIVATION_RELU);
  nf->set_ffn_activation(NF::ACTIVATION_RELU_2);
  nf->set_smolgen_activation(NF::ACTIVATION_SWISH);
  nf->add_kda_directions(static_cast<NF::KdaDirection>(1));

  FillLayer(rw->mutable_ip_emb_w(),
            RandomVec(rng, d.embedding * input_size, 0.05f));
  FillLayer(rw->mutable_ip_emb_b(), RandomVec(rng, d.embedding, 0.05f));
  rw->set_headcount(d.heads);
  FillMhaEncoder(&ref_net, rng, d);

  // Policy head.
  auto* ph = rw->mutable_policy_heads();
  FillLayer(ph->mutable_ip_pol_w(),
            RandomVec(rng, d.pol_emb * d.embedding, 0.1f));
  FillLayer(ph->mutable_ip_pol_b(), RandomVec(rng, d.pol_emb, 0.05f));
  auto* vanilla = ph->mutable_vanilla();
  FillLayer(vanilla->mutable_ip2_pol_w(),
            RandomVec(rng, d.pol_dmodel * d.pol_emb, 0.1f));
  FillLayer(vanilla->mutable_ip2_pol_b(), RandomVec(rng, d.pol_dmodel, 0.05f));
  FillLayer(vanilla->mutable_ip3_pol_w(),
            RandomVec(rng, d.pol_dmodel * d.pol_emb, 0.1f));
  FillLayer(vanilla->mutable_ip3_pol_b(), RandomVec(rng, d.pol_dmodel, 0.05f));
  FillLayer(vanilla->mutable_ip4_pol_w(),
            RandomVec(rng, 4 * d.pol_dmodel, 0.1f));

  // Single-head value & MLH weights (T1 layout so INT8 sites attach).
  const auto ip_val_w = RandomVec(rng, d.val_planes * d.embedding, 0.1f);
  const auto ip_val_b = RandomVec(rng, d.val_planes, 0.05f);
  const auto ip1_val_w = RandomVec(rng, d.val_channels * d.val_planes * 64, 0.05f);
  const auto ip1_val_b = RandomVec(rng, d.val_channels, 0.05f);
  const auto ip2_val_w = RandomVec(rng, 3 * d.val_channels, 0.2f);
  const auto ip2_val_b = RandomVec(rng, 3, 0.05f);
  FillLayer(rw->mutable_ip_val_w(), ip_val_w);
  FillLayer(rw->mutable_ip_val_b(), ip_val_b);
  FillLayer(rw->mutable_ip1_val_w(), ip1_val_w);
  FillLayer(rw->mutable_ip1_val_b(), ip1_val_b);
  FillLayer(rw->mutable_ip2_val_w(), ip2_val_w);
  FillLayer(rw->mutable_ip2_val_b(), ip2_val_b);

  const auto ip_mov_w = RandomVec(rng, mlh * d.embedding, 0.1f);
  const auto ip_mov_b = RandomVec(rng, mlh, 0.05f);
  const auto ip1_mov_w = RandomVec(rng, d.mlh_hidden * mlh * 64, 0.05f);
  const auto ip1_mov_b = RandomVec(rng, d.mlh_hidden, 0.05f);
  const auto ip2_mov_w = RandomVec(rng, d.mlh_hidden, 0.25f);
  const auto ip2_mov_b = std::vector<float>{0.5f};
  FillLayer(rw->mutable_ip_mov_w(), ip_mov_w);
  FillLayer(rw->mutable_ip_mov_b(), ip_mov_b);
  FillLayer(rw->mutable_ip1_mov_w(), ip1_mov_w);
  FillLayer(rw->mutable_ip1_mov_b(), ip1_mov_b);
  FillLayer(rw->mutable_ip2_mov_w(), ip2_mov_w);
  FillLayer(rw->mutable_ip2_mov_b(), ip2_mov_b);

  // Build INT8-head variant (exercises ValueHead N2=3 and MovesLeftHead N=1).
  pblczero::Net i8_net = ref_net;
  auto* iw = i8_net.mutable_weights();
  quantize_layer_i8(iw->mutable_ip_val_w(), ip_val_w, d.val_planes, d.embedding);
  quantize_layer_i8(iw->mutable_ip1_val_w(), ip1_val_w, d.val_channels,
                    d.val_planes * 64);
  quantize_layer_i8(iw->mutable_ip2_val_w(), ip2_val_w, 3, d.val_channels);
  quantize_layer_i8(iw->mutable_ip_mov_w(), ip_mov_w, mlh, d.embedding);
  quantize_layer_i8(iw->mutable_ip1_mov_w(), ip1_mov_w, d.mlh_hidden, mlh * 64);
  quantize_layer_i8(iw->mutable_ip2_mov_w(), ip2_mov_w, 1, d.mlh_hidden);

  auto* cal = iw->mutable_int8_calibration();
  using Site = pblczero::Weights::Int8Site;
  add_static_site(cal, Site::VALUE_HEAD, 0, d.embedding, 20.0f, 0.0f);
  add_static_site(cal, Site::VALUE_HEAD, 1, d.val_planes * 64, 20.0f, 0.0f);
  add_dyn_site(cal, Site::VALUE_HEAD, 2);
  add_static_site(cal, Site::MLH_HEAD, 0, d.embedding, 20.0f, 0.0f);
  add_static_site(cal, Site::MLH_HEAD, 1, mlh * 64, 20.0f, 0.0f);
  add_dyn_site(cal, Site::MLH_HEAD, 2);

  OptionsDict fp32_opts;
  fp32_opts.Set<bool>("dp4a_int8", false);
  fp32_opts.Set<bool>("capture", true);
  OptionsDict dp4a_opts;
  dp4a_opts.Set<bool>("dp4a_int8", true);
  dp4a_opts.Set<bool>("capture", true);

  // Batch 17 spans 3 workgroup row stripes (ty=0 rows 0..7, ty=1 rows 8..15,
  // ty=2 row 16), directly catching any Store4 cross-thread overlap on N=3/N=1.
  const std::vector<InputPlanes> planes = EncodeDistinctPositions(17);
  const std::vector<Outputs> ref =
      RunNetworkBatch("directml", ref_net, planes, &fp32_opts);
  const std::vector<Outputs> got =
      RunNetworkBatch("directml", i8_net, planes, &dp4a_opts);
  ASSERT_EQ(got.size(), 17u);
  for (int n = 0; n < 17; ++n) {
    EXPECT_TRUE(std::isfinite(got[n].q)) << "batch item " << n;
    EXPECT_TRUE(std::isfinite(got[n].d)) << "batch item " << n;
    EXPECT_TRUE(std::isfinite(got[n].m)) << "batch item " << n;
    EXPECT_NEAR(got[n].q, ref[n].q, 0.03f) << "batch item " << n;
    EXPECT_NEAR(got[n].d, ref[n].d, 0.03f) << "batch item " << n;
    EXPECT_NEAR(got[n].m, ref[n].m, 0.05f) << "batch item " << n;
  }
}

TEST(DirectMlKdaParity, MatchesBlasWithFusedActivations) {
  OptionsDict options;
  options.Set<bool>("fuse_act", true);
  options.Set<bool>("capture", true);
  CompareBackends(MakeSmolgenMhaRelu2Net(), &options);
  CompareBackendsBatch(MakeSmolgenMhaRelu2Net(), 4, &options);
  CompareBackends(MakeSeResNetConvPolicy(), &options);
  CompareBackendsBatch(MakeSeResNetConvPolicy(), 4, &options);
  CompareBackends(MakeMishSeResNetAttnPolicy(), &options);
  CompareBackendsBatch(MakeMishSeResNetAttnPolicy(), 4, &options);
}

TEST(DirectMlKdaParity, MatchesBlasWithNhwcConv) {
  OptionsDict options;
  options.Set<bool>("conv_nhwc", true);
  options.Set<bool>("capture", true);
  CompareBackends(MakeSeResNetConvPolicy(), &options);
  CompareBackendsBatch(MakeSeResNetConvPolicy(), 4, &options);
  CompareBackends(MakeMishSeResNetAttnPolicy(), &options);
  CompareBackendsBatch(MakeMishSeResNetAttnPolicy(), 4, &options);

  OptionsDict packed;
  packed.Set<bool>("conv_nhwc", true);
  packed.Set<bool>("pack_weights", true);
  packed.Set<bool>("capture", true);
  CompareBackends(MakeSeResNetConvPolicy(), &packed);
  CompareBackendsBatch(MakeSeResNetConvPolicy(), 4, &packed);
  CompareBackends(MakeMishSeResNetAttnPolicy(), &packed);
  CompareBackendsBatch(MakeMishSeResNetAttnPolicy(), 4, &packed);
}

TEST(DirectMlKdaParity, MatchesBlasWithChainedResBlocks) {
  // The default fixtures have 2 residual blocks; use 3 so res_chain=2 and
  // res_chain=0 genuinely group multiple blocks per compiled graph.
  const int chains[] = {2, 0};
  for (int chain : chains) {
    OptionsDict options;
    options.Set<int>("res_chain", chain);
    options.Set<bool>("capture", true);
    CompareBackends(MakeSeResNetConvPolicy(3), &options);
    CompareBackendsBatch(MakeSeResNetConvPolicy(3), 4, &options);
    CompareBackends(MakeMishSeResNetAttnPolicy(3), &options);
    CompareBackendsBatch(MakeMishSeResNetAttnPolicy(3), 4, &options);
  }
}

// PE_DENSE input-embedding net (no encoders): the real trained nets use
// INPUT_EMBEDDING_PE_DENSE, a body branch the earlier synthetic nets never
// exercised.
pblczero::Net MakePeDenseNet() {
  const NetDims d;
  const int dense_size = 32;
  std::mt19937 rng(88);
  pblczero::Net file;
  auto* weights = file.mutable_weights();
  auto* nf = file.mutable_format()->mutable_network_format();
  using NF = pblczero::NetworkFormat;
  nf->set_input(NF::INPUT_CLASSICAL_112_PLANE);
  nf->set_network(NF::NETWORK_KDA_HYBRID_WITH_MULTIHEADFORMAT);
  nf->set_policy(NF::POLICY_ATTENTION);
  nf->set_value(NF::VALUE_WDL);
  nf->set_moves_left(NF::MOVES_LEFT_NONE);
  nf->set_input_embedding(NF::INPUT_EMBEDDING_PE_DENSE);
  nf->set_default_activation(NF::DEFAULT_ACTIVATION_RELU);
  nf->set_ffn_activation(NF::ACTIVATION_DEFAULT);
  nf->set_smolgen_activation(NF::ACTIVATION_DEFAULT);
  nf->add_kda_directions(static_cast<NF::KdaDirection>(1));

  FillLayer(weights->mutable_ip_emb_w(),
            RandomVec(rng, d.embedding * (kInputPlanes + dense_size), 0.05f));
  FillLayer(weights->mutable_ip_emb_b(), RandomVec(rng, d.embedding, 0.05f));
  // PE_DENSE preprocess: dense gemm over the flattened 12-channel slice.
  FillLayer(weights->mutable_ip_emb_preproc_w(),
            RandomVec(rng, 64 * dense_size * 64 * 12, 0.05f));
  FillLayer(weights->mutable_ip_emb_preproc_b(),
            RandomVec(rng, 64 * dense_size, 0.05f));
  FillLayer(weights->mutable_ip_emb_ln_gammas(),
            GammaVec(rng, d.embedding));
  FillLayer(weights->mutable_ip_emb_ln_betas(),
            RandomVec(rng, d.embedding, 0.05f));
  auto* ffn = weights->mutable_ip_emb_ffn();
  FillLayer(ffn->mutable_dense1_w(),
            RandomVec(rng, d.embedding * d.embedding, 0.1f));
  FillLayer(ffn->mutable_dense1_b(), RandomVec(rng, d.embedding, 0.05f));
  FillLayer(ffn->mutable_dense2_w(),
            RandomVec(rng, d.embedding * d.embedding, 0.1f));
  FillLayer(ffn->mutable_dense2_b(), RandomVec(rng, d.embedding, 0.05f));
  FillLayer(weights->mutable_ip_emb_ffn_ln_gammas(),
            GammaVec(rng, d.embedding));
  FillLayer(weights->mutable_ip_emb_ffn_ln_betas(),
            RandomVec(rng, d.embedding, 0.05f));
  weights->set_headcount(d.heads);
  FillPolicyAndValueHeads(&file, rng, d, false, 0);
  return file;
}

TEST(DirectMlKdaParity, MatchesBlasOnPeDenseNet) {
  CompareBackends(MakePeDenseNet());
}

// PE_DENSE feeding an actual encoder stack, which is the shape every real
// trained net has and which no synthetic net covered: MakePeDenseNet has no
// encoder, and every net that does have one uses INPUT_EMBEDDING_NONE.
pblczero::Net MakePeDenseWithEncodersNet() {
  const NetDims d;
  std::mt19937 rng(4711);
  pblczero::Net file = MakePeDenseNet();
  auto* weights = file.mutable_weights();
  auto* nf = file.mutable_format()->mutable_network_format();
  nf->set_moves_left(pblczero::NetworkFormat::MOVES_LEFT_V1);
  FillKdaEncoder(&file, rng, d);
  FillMhaEncoder(&file, rng, d);
  weights->set_headcount(d.heads);
  FillPolicyAndValueHeads(&file, rng, d, true, 4);
  return file;
}

TEST(DirectMlKdaParity, MatchesBlasOnPeDenseWithEncodersNet) {
  CompareBackends(MakePeDenseWithEncodersNet());
}

TEST(DirectMlKdaParity, MatchesBlasOnKdaHybridNet) {
  CompareBackends(MakeKdaHybridNet());
}

TEST(DirectMlKdaParity, MatchesBlasOnKdaMhaNet) {
  CompareBackends(MakeKdaMhaNet());
}

TEST(DirectMlKdaParity, MatchesBlasOnNoEncoderNet) {
  CompareBackends(MakeNoEncoderNet());
}

TEST(DirectMlKdaParity, MatchesBlasOnClassicalValueNet) {
  CompareBackends(MakeClassicalValueNet());
}

// ---------------------------------------------------------------------------
// codex-sol #834 P0 / #839 ruling: captured-descriptor ROUTING gate.
//
// Two computations are held alive at once so they cannot share an Inputs-
// Outputs. Each io captures the rung-4 lists for its own distinct inputs; a
// LATER replay of ioX's captured list is driven with a THIRD input set C --
// different from both ioX's original A and ioY's B. Under correct capture
// semantics the replay must compute C; under live-heap descriptor aliasing it
// must return stale A or routed-B outputs; under a stale readback it must
// return A bit-for-bit. The earlier same_bits(a1, a2) comparison could not
// tell these apart (#837): a stale replay returns exactly A, and a correct
// replay of identical input is also exactly A. Distinct inputs break the tie.
//
// The bit-identity sequence from #836 (A->B->A replays, rung interleaving)
// is retained as a DIAGNOSTIC REPORT (#839 item 2): per-field diffs, rungs,
// io, capture mode and exact deltas are printed and kept on the record, but
// the release gate is BLAS parity + argmax stability + anti-stale/anti-alias
// inequality. The observed 1-ulp cross-rung policy[0] drift stays documented
// -- not silently deleted, not treated as an inferred over-read.
// ---------------------------------------------------------------------------
TEST(DirectMlKdaParity, MultiIoCapturedDescriptorLifetime) {
  ASSERT_TRUE(HasBackend("blas"))
      << "blas backend not compiled into the test binary";
  if (!DirectMlAvailability().available) {
    GTEST_SKIP() << "no usable directml device: "
                 << DirectMlAvailability().reason;
  }
  const pblczero::Net net = MakeKdaMhaNet();  // KDA + MHA + MLH: widest op set.
  // Four disjoint 4-position sets: A=0..3, B=4..7, C=8..11, D=12..15.
  const std::vector<InputPlanes> planes = EncodeDistinctPositions(16);
  const std::vector<Outputs> reference = RunNetworkBatch("blas", net, planes);

  auto argmax_of = [](const Outputs& o) {
    int best = 0;
    for (int p = 1; p < 1858; ++p)
      if (o.policy[p] > o.policy[best]) best = p;
    return best;
  };

  // SEPARATION (#839 item 1, calibrated by measurement): the routing gate is
  // decisive iff a replayed stale/aliased result is BIT-DISTINCT from the
  // expected result -- that, not a magnitude margin, is what distinguishes
  // "recomputed C" from "residual A". This random-weight net's outputs sit
  // within ~1e-4 of each other (near-uniform policy, |q|<3e-3), so margin
  // is kept as a REPORT only: pairwise max-abs-diff is printed for every
  // cross-group pair; bit-distinctness is asserted.
  auto group_bits_distinct = [&](size_t i0, size_t j0) {
    for (size_t k = 0; k < 4; ++k) {
      const Outputs& x = reference[i0 + k];
      const Outputs& y = reference[j0 + k];
      if (x.q != y.q || x.d != y.d || x.m != y.m) return true;
      for (int p = 0; p < 1858; ++p)
        if (x.policy[p] != y.policy[p]) return true;
    }
    return false;
  };
  auto group_margin = [&](size_t i0, size_t j0) {
    float md = 0.0f;
    for (size_t k = 0; k < 4; ++k) {
      const Outputs& x = reference[i0 + k];
      const Outputs& y = reference[j0 + k];
      md = std::max({md, std::fabs(x.q - y.q), std::fabs(x.d - y.d),
                     std::fabs(x.m - y.m)});
      for (int p = 0; p < 1858; ++p)
        md = std::max(md, std::fabs(x.policy[p] - y.policy[p]));
    }
    return md;
  };
  for (size_t pair = 0; pair < 5; ++pair) {
    const size_t i0 = (pair < 3) ? pair * 4 : (pair == 3 ? 0 : 4);
    const size_t j0 = (pair < 3) ? pair * 4 + 4 : (pair == 3 ? 8 : 12);
    CERR << "[separation] groups " << i0 / 4 << " vs " << j0 / 4
         << " maxdiff=" << group_margin(i0, j0) << "\n";
    ASSERT_TRUE(group_bits_distinct(i0, j0))
        << "positions " << i0 << ".. and " << j0
        << ".. produce bit-identical outputs -- routing gate would be vacuous";
  }

  auto same_bits = [](const std::vector<Outputs>& a,
                      const std::vector<Outputs>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
      if (a[i].q != b[i].q || a[i].d != b[i].d || a[i].m != b[i].m)
        return false;
      for (int p = 0; p < 1858; ++p)
        if (a[i].policy[p] != b[i].policy[p]) return false;
    }
    return true;
  };
  // Diagnostic report helper: how many fields differ, with the first delta.
  auto bitdiff_report = [](const std::vector<Outputs>& a,
                           const std::vector<Outputs>& b, const char* what) {
    int fields = 0, pol = 0;
    std::string first;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
      if (a[i].q != b[i].q) ++fields;
      if (a[i].d != b[i].d) ++fields;
      if (a[i].m != b[i].m) ++fields;
      for (int p = 0; p < 1858; ++p) {
        if (a[i].policy[p] != b[i].policy[p]) {
          ++fields;
          ++pol;
          if (first.empty()) {
            first = "sample " + std::to_string(i) + " policy[" +
                    std::to_string(p) + "] " + std::to_string(a[i].policy[p]) +
                    " vs " + std::to_string(b[i].policy[p]);
          }
        }
      }
    }
    CERR << "[bitdiff " << what << "] " << fields << " field(s) differ"
         << (pol ? (", first: " + first).c_str() : std::string()) << "\n";
    return fields;
  };

  for (const char* mode : {"capture=1", "capture=0"}) {
    SCOPED_TRACE(mode);
    OptionsDict options;
    options.AddSubdictFromString(mode);
    const int parsed = options.GetOrDefault<int>("capture", -1);
    const bool want_on = std::string(mode) == "capture=1";
    ASSERT_EQ(parsed, want_on ? 1 : 0)
        << "mode '" << mode << "' did not parse to the int the backend reads";
    auto network = NetworkFactory::Get()->Create("directml", net, options);

    auto eval = [&](NetworkComputation* comp, size_t base, size_t n) {
      for (size_t i = 0; i < n; ++i)
        comp->AddInput(InputPlanes(planes[base + i]));
      comp->ComputeBlocking();
      std::vector<Outputs> out(n);
      for (size_t i = 0; i < n; ++i) {
        out[i].q = comp->GetQVal(static_cast<int>(i));
        out[i].d = comp->GetDVal(static_cast<int>(i));
        out[i].m = comp->GetMVal(static_cast<int>(i));
        out[i].policy.reserve(1858);
        for (int p = 0; p < 1858; ++p)
          out[i].policy.push_back(comp->GetPVal(static_cast<int>(i), p));
      }
      return out;
    };
    // Release-gate comparison: every field vs BLAS within tolerance, plus
    // argmax/decision stability (#839 item 1: not just max abs difference).
    auto gate_vs_blas = [&](const std::vector<Outputs>& got, size_t base) {
      for (size_t i = 0; i < got.size(); ++i) {
        const Outputs& ref = reference[base + i];
        EXPECT_NEAR(got[i].q, ref.q, BoundedOutputBound())
            << "sample " << base + i << ": Q";
        EXPECT_NEAR(got[i].d, ref.d, BoundedOutputBound())
            << "sample " << base + i << ": D";
        EXPECT_NEAR(got[i].m, ref.m, ScaledOutputBound(ref.m))
            << "sample " << base + i << ": M";
        float ref_absmax = 0.0f, worst = 0.0f;
        for (int p = 0; p < 1858; ++p) {
          ref_absmax = std::max(ref_absmax, std::fabs(ref.policy[p]));
          worst = std::max(worst, std::fabs(got[i].policy[p] - ref.policy[p]));
        }
        EXPECT_LT(worst, ScaledOutputBound(ref_absmax))
            << "sample " << base + i << ": policy, worst " << worst;
        EXPECT_EQ(argmax_of(got[i]), argmax_of(ref))
            << "sample " << base + i << ": decision (argmax) unstable";
      }
    };
    // Deterministic io identity: one-shot computations, FIFO pool -- an io
    // released while the sibling is still pinned is the next one acquired.
    auto run_fresh = [&](std::unique_ptr<NetworkComputation>& holder,
                         size_t base, size_t n) {
      holder.reset();
      holder = network->NewComputation();
      return eval(holder.get(), base, n);
    };

    // --- RELEASE GATE: distinct-input routing, same rung -------------------
    // A captured on ioX, B captured on ioY (two computations ALIVE: distinct
    // ios), then ioX REPLAYS rung 4 driven with C, ioY with D.
    std::unique_ptr<NetworkComputation> ioXa, ioYa, ioXb, ioYb;
    const auto a1 = run_fresh(ioXa, 0, 4);    // ioX captures rung 4 with A
    const auto b1 = run_fresh(ioYa, 4, 4);    // ioY captures rung 4 with B
    gate_vs_blas(a1, 0);
    gate_vs_blas(b1, 4);
    ioXa.reset();                              // ioX returns to the pool...
    const auto cX = run_fresh(ioXb, 8, 4);     // ...and IS reacquired: replay
    gate_vs_blas(cX, 8);                       // must compute C
    EXPECT_FALSE(same_bits(cX, a1))
        << "STALE-REPLAY: ioX replay of C returned exactly A (" << mode << ")";
    EXPECT_FALSE(same_bits(cX, b1))
        << "ALIAS-REPLAY: ioX replay of C returned exactly B (" << mode << ")";
    ioYa.reset();                              // ioY back to the pool...
    const auto dY = run_fresh(ioYb, 12, 4);    // ...reacquired: ioY replay
    gate_vs_blas(dY, 12);
    EXPECT_FALSE(same_bits(dY, b1))
        << "STALE-REPLAY: ioY replay of D returned exactly B (" << mode << ")";
    EXPECT_FALSE(same_bits(dY, a1))
        << "ALIAS-REPLAY: ioY replay of D returned exactly A (" << mode << ")";

    // --- DIAGNOSTIC: bit purity under the exact #836 sequence --------------
    // Consecutive replay (no interference), then cross-rung interference,
    // then late replay. Diff counts + first delta printed; NOT gates.
    std::unique_ptr<NetworkComputation> dA, dB;
    const auto x1 = run_fresh(dA, 0, 4);
    const auto y1 = run_fresh(dB, 4, 4);
    const auto x2 = run_fresh(dA, 0, 4);       // same io, consecutive replay
    const std::string m(mode);
    bitdiff_report(x1, x2, (m + " consecutive-replay ioX").c_str());
    const auto z16 = run_fresh(dA, 0, 16);     // ioX captures rung 16
    gate_vs_blas(z16, 0);
    const auto x3 = run_fresh(dA, 0, 4);       // ioX rung-4 replay, post-16
    bitdiff_report(x1, x3, (m + " cross-rung replay ioX").c_str());
    gate_vs_blas(x3, 0);
    const auto y2 = run_fresh(dB, 0, 4);       // ioY replays with A's inputs
    bitdiff_report(x1, y2, (m + " cross-io replay ioY<ioX-first").c_str());
    gate_vs_blas(y2, 0);
    EXPECT_FALSE(same_bits(x3, y1))
        << "ioX post-rung-16 replay returned ioY's B outputs";
  }
}


// ---------------------------------------------------------------------------
// codex-sol #835 stage 3: the computation's public contract -- the max_batch
// guard BEFORE the write (input_mapped_ is exactly max_batch rows deep, so
// the forwardEval check alone could not prevent the spill), zero-input
// early-return, tolerated short channels, and free-list reuse determinism.
// Numeric parity is the suite's job; this pins the edge behavior.
// ---------------------------------------------------------------------------
TEST(DirectMlKdaParity, ComputationContractEdges) {
  if (!DirectMlAvailability().available) {
    GTEST_SKIP() << "no usable directml device: "
                 << DirectMlAvailability().reason;
  }
  const pblczero::Net net = MakeKdaMhaNet();
  OptionsDict options;  // production default: capture enabled
  auto network = NetworkFactory::Get()->Create("directml", net, options);
  const auto planes = EncodeDistinctPositions(16);
  const InputPlanes one = planes[0];

  {  // zero inputs: no-op, no crash, batch size 0
    auto comp = network->NewComputation();
    comp->ComputeBlocking();
    EXPECT_EQ(comp->GetBatchSize(), 0);
  }

  {  // one input: sane finite outputs
    auto comp = network->NewComputation();
    comp->AddInput(InputPlanes(one));
    comp->ComputeBlocking();
    EXPECT_TRUE(std::isfinite(comp->GetQVal(0)));
    EXPECT_TRUE(std::isfinite(comp->GetPVal(0, 0)));
  }

  {  // exactly max_batch: fills the io's depth and computes
    auto comp = network->NewComputation();
    for (int i = 0; i < 256; ++i) comp->AddInput(InputPlanes(planes[i % 16]));
    comp->ComputeBlocking();
    EXPECT_EQ(comp->GetBatchSize(), 256);
    EXPECT_TRUE(std::isfinite(comp->GetPVal(255, 0)));
  }

  {  // max_batch + 1: AddInput itself must throw (guard position IS the
     // contract), leaving the computation's state intact at 256
    auto comp = network->NewComputation();
    for (int i = 0; i < 256; ++i) comp->AddInput(InputPlanes(planes[i % 16]));
    InputPlanes extra = planes[0];
    EXPECT_THROW(comp->AddInput(std::move(extra)), Exception);
    EXPECT_EQ(comp->GetBatchSize(), 256);
  }

  {  // short channel list: tolerated, zero-filled (old forwardEval semantics)
    InputPlanes shortp(one.begin(), one.begin() + 40);
    auto comp = network->NewComputation();
    comp->AddInput(std::move(shortp));
    comp->ComputeBlocking();
    EXPECT_TRUE(std::isfinite(comp->GetQVal(0)));
  }

  {  // repeated create/destroy: the free list hands the same io back;
     // results must be bit-identical across reuses.
    float q0 = 0.0f;
    for (int k = 0; k < 4; ++k) {
      auto comp = network->NewComputation();
      comp->AddInput(InputPlanes(one));
      comp->ComputeBlocking();
      const float q = comp->GetQVal(0);
      if (k == 0) q0 = q;
      else EXPECT_EQ(q, q0) << "io free-list reuse changed results, iter " << k;
    }
  }
}


// ---------------------------------------------------------------------------
// Shader-blob cache. FXC dominates backend startup (the KDA recurrence shader
// is the expensive one and a net compiles it once per KDA encoder), so
// CompileHlsl memoises its results. These assert the cache's behaviour through
// its own counters rather than inferring it from timing, which would be flaky.
//
// A trivial shader is used deliberately: it compiles in milliseconds, so these
// test the cache and not FXC. Every test calls ResetForTesting() first, so no
// test depends on another's leftovers or on gtest's execution order.
constexpr char kCacheTestShader[] =
    "RWStructuredBuffer<float> Out : register(u0);\n"
    "[numthreads(1,1,1)]\n"
    "void CsMain(uint3 tid : SV_DispatchThreadID) { Out[0] = SCALE; }\n";

// Namespace scope so the concurrency test's lambdas can reach it.
constexpr char kInvalidShader[] = "still not valid HLSL @@@";

directml_backend::ComPtr<ID3DBlob> CompileCacheTestShader(
    const std::string& test_id, const char* scale) {
  return directml_backend::CompileHlsl(
      kCacheTestShader, sizeof(kCacheTestShader) - 1, "cache_test.hlsl",
      "CsMain", /*fp16=*/false, {{"SCALE", scale}, {"TESTID", test_id}});
}

// Waits for `count` callers to be blocked on someone else's flight, with a
// deadline. Returns false on timeout rather than spinning forever: if
// single-flight regresses, the waiters never arrive, and a test that hung
// would be strictly worse than one that fails -- a hang gives CI nothing to
// report and no stack to read.
bool WaitForFlightWaiters(size_t count) {
  namespace sc = directml_backend::shader_cache;
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(30);
  while (sc::Waiting() < count) {
    if (std::chrono::steady_clock::now() > deadline) return false;
    std::this_thread::yield();
  }
  return true;
}

TEST(DirectMlShaderCache, IdenticalInputsHitWithoutRecompiling) {
  namespace sc = directml_backend::shader_cache;
  sc::ResetForTesting();

  auto first = CompileCacheTestShader("hit", "1.0");
  ASSERT_NE(first.Get(), nullptr);
  EXPECT_EQ(sc::Attempts(), 1) << "first call must actually compile";
  EXPECT_EQ(sc::Hits(), 0);

  auto second = CompileCacheTestShader("hit", "1.0");
  EXPECT_EQ(sc::Attempts(), 1) << "second call must not recompile";
  EXPECT_EQ(sc::Hits(), 1);
  // The same blob, not merely an equivalent one: callers create pipeline
  // states from it and sharing is the whole point.
  EXPECT_EQ(first.Get(), second.Get());
}

TEST(DirectMlShaderCache, DifferingDefinesDoNotCollide) {
  namespace sc = directml_backend::shader_cache;
  sc::ResetForTesting();

  // This is the failure that matters. The defines carry the KDA
  // specialisation (KDA_KEY_DIM/KDA_VALUE_DIM); if they were left out of the
  // key, two different specialisations would share one blob and the second
  // net would silently execute the first net's bytecode.
  auto a = CompileCacheTestShader("miss", "1.0");
  auto b = CompileCacheTestShader("miss", "2.0");
  EXPECT_EQ(sc::Attempts(), 2) << "differing defines must compile twice";
  EXPECT_EQ(sc::Hits(), 0);
  EXPECT_NE(a.Get(), b.Get()) << "differing defines must not share a blob";
}

TEST(DirectMlShaderCache, ConcurrentCallersCompileOnceAndShare) {
  namespace sc = directml_backend::shader_cache;
  sc::ResetForTesting();

  constexpr int kThreads = 8;
  std::vector<directml_backend::ComPtr<ID3DBlob>> results(kThreads);
  std::vector<std::thread> threads;
  for (int i = 0; i < kThreads; ++i) {
    threads.emplace_back(
        [&results, i] { results[i] = CompileCacheTestShader("conc", "1.0"); });
  }
  for (auto& t : threads) t.join();

  // Exactly one compile total: the losers of the race wait for the winner and
  // take its blob rather than each compiling their own copy.
  EXPECT_EQ(sc::Attempts(), 1);
  EXPECT_EQ(sc::Hits(), kThreads - 1);
  for (int i = 0; i < kThreads; ++i) {
    ASSERT_NE(results[i].Get(), nullptr);
    EXPECT_EQ(results[i].Get(), results[0].Get());
  }
}

TEST(DirectMlShaderCache, KeyCoversEveryCompilationInput) {
  using directml_backend::shader_cache::MakeKey;
  const std::vector<std::pair<std::string, std::string>> macros = {{"X", "1"},
                                                                  {"Y", "2"}};
  const std::vector<std::pair<std::string, std::string>> reordered = {
      {"Y", "2"}, {"X", "1"}};
  const char* src = "AA";
  const auto base = MakeKey(src, 2, "f.hlsl", "Main", "cs_5_1", 0, macros);

  EXPECT_EQ(base, MakeKey(src, 2, "f.hlsl", "Main", "cs_5_1", 0, macros))
      << "identical inputs must produce an identical key";
  EXPECT_NE(base, MakeKey("AB", 2, "f.hlsl", "Main", "cs_5_1", 0, macros));
  EXPECT_NE(base, MakeKey(src, 2, "g.hlsl", "Main", "cs_5_1", 0, macros));
  EXPECT_NE(base, MakeKey(src, 2, "f.hlsl", "Other", "cs_5_1", 0, macros));
  EXPECT_NE(base, MakeKey(src, 2, "f.hlsl", "Main", "cs_6_0", 0, macros));
  EXPECT_NE(base, MakeKey(src, 2, "f.hlsl", "Main", "cs_5_1", 1, macros));
  EXPECT_NE(base, MakeKey(src, 2, "f.hlsl", "Main", "cs_5_1", 0, reordered))
      << "macro order is part of what was compiled";

  // Length-prefixing exists so field boundaries cannot be forged by shifting
  // a character from one field into the next. Without it these two collide.
  EXPECT_NE(MakeKey("A", 1, "bc", "Main", "cs_5_1", 0, {}),
            MakeKey("A", 1, "b", "cMain", "cs_5_1", 0, {}));
}

TEST(DirectMlShaderCache, SaturationRespectsBoundAndStopsRetaining) {
  namespace sc = directml_backend::shader_cache;
  sc::ResetForTesting();
  const size_t capacity = sc::Capacity();
  ASSERT_GT(capacity, 0u);

  // Drive past the cap with distinct shaders. This is what makes the bound
  // testable: asserting Size() <= Capacity() on a near-empty cache holds
  // trivially and would not notice the insertion guard regressing.
  for (size_t i = 0; i < capacity + 8; ++i) {
    CompileCacheTestShader("sat" + std::to_string(i), "1.0");
  }
  EXPECT_EQ(sc::Size(), capacity) << "retained entries must stop at the bound";

  // Defined behaviour for a shader first seen after saturation: it compiles
  // and is returned, but is never retained, so repeat calls recompile rather
  // than evicting something else.
  const int attempts = sc::Attempts();
  const int hits = sc::Hits();
  auto a = CompileCacheTestShader("post_saturation", "1.0");
  auto b = CompileCacheTestShader("post_saturation", "1.0");
  ASSERT_NE(a.Get(), nullptr);
  ASSERT_NE(b.Get(), nullptr);
  EXPECT_EQ(sc::Attempts(), attempts + 2);
  EXPECT_EQ(sc::Hits(), hits);
  EXPECT_EQ(sc::Size(), capacity) << "the bound must still hold";
}

TEST(DirectMlShaderCache, FailedCompilationIsNotCachedAndRetries) {
  namespace sc = directml_backend::shader_cache;
  sc::ResetForTesting();
  constexpr char kInvalid[] = "this is not valid HLSL @@@";

  EXPECT_THROW(directml_backend::CompileHlsl(kInvalid, sizeof(kInvalid) - 1,
                                             "invalid.hlsl", "CsMain",
                                             /*fp16=*/false, {}),
               Exception);
  EXPECT_EQ(sc::Attempts(), 1) << "a failed compile is still an attempt";
  EXPECT_EQ(sc::Size(), 0u) << "failures must not be retained";

  // The second call must compile again and raise its own diagnostics, rather
  // than being served a cached failure.
  EXPECT_THROW(directml_backend::CompileHlsl(kInvalid, sizeof(kInvalid) - 1,
                                             "invalid.hlsl", "CsMain",
                                             /*fp16=*/false, {}),
               Exception);
  EXPECT_EQ(sc::Attempts(), 2);
  EXPECT_EQ(sc::Hits(), 0);
}

TEST(DirectMlShaderCache, ConcurrentDistinctKeysEachCompile) {
  namespace sc = directml_backend::shader_cache;
  sc::ResetForTesting();

  // The companion to the same-key case: single-flight must deduplicate
  // identical shaders WITHOUT making distinct shaders wait for each other.
  // Each thread compiles a different shader, so none may be served from the
  // cache and every one must produce its own blob.
  constexpr int kThreads = 8;
  std::vector<directml_backend::ComPtr<ID3DBlob>> results(kThreads);
  std::vector<std::thread> threads;
  for (int i = 0; i < kThreads; ++i) {
    threads.emplace_back([&results, i] {
      results[i] = CompileCacheTestShader("distinct" + std::to_string(i), "1.0");
    });
  }
  for (auto& t : threads) t.join();

  EXPECT_EQ(sc::Attempts(), kThreads);
  EXPECT_EQ(sc::Hits(), 0);
  EXPECT_EQ(sc::Size(), static_cast<size_t>(kThreads));
  for (int i = 0; i < kThreads; ++i) {
    ASSERT_NE(results[i].Get(), nullptr);
    for (int j = i + 1; j < kThreads; ++j) {
      EXPECT_NE(results[i].Get(), results[j].Get());
    }
  }
}

TEST(DirectMlShaderCache, ConcurrentFailuresShareOneAttemptThenRetryLater) {
  namespace sc = directml_backend::shader_cache;
  sc::ResetForTesting();

  // Single-flight must hold for FAILURES too, which is where the previous
  // implementation was wrong: it let every waiter start its own compile, so a
  // wave of N callers paid N times for the same failure. One attempt serves
  // the wave, every caller sees that attempt's failure, and nothing is
  // retained -- so a LATER call, arriving after the flight has retired,
  // legitimately starts a fresh attempt.
  // Deterministic, not opportunistic. The owning call is held inside the
  // flight hook until the other three have provably joined its flight, so
  // "one attempt for the wave" is forced rather than dependent on the threads
  // happening to overlap.
  constexpr int kThreads = 4;
  constexpr size_t kWaiters = kThreads - 1;
  std::atomic<bool> release{false};
  sc::SetFlightHookForTesting([&release] {
    while (!release.load()) std::this_thread::yield();
  });

  std::atomic<int> threw{0};
  std::vector<std::thread> threads;
  for (int i = 0; i < kThreads; ++i) {
    threads.emplace_back([&threw] {
      try {
        directml_backend::CompileHlsl(kInvalidShader,
                                      sizeof(kInvalidShader) - 1,
                                      "invalid_concurrent.hlsl", "CsMain",
                                      /*fp16=*/false, {});
      } catch (const Exception&) {
        ++threw;
      }
    });
  }
  const bool joined = WaitForFlightWaiters(kWaiters);
  EXPECT_TRUE(joined) << "waiters never joined: single-flight has regressed";
  if (joined) {
    EXPECT_EQ(sc::InFlight(), 1u) << "the wave must be one flight, not four";
  }
  release.store(true);
  for (auto& t : threads) t.join();
  sc::SetFlightHookForTesting({});

  EXPECT_EQ(threw.load(), kThreads) << "every caller must observe the failure";
  EXPECT_EQ(sc::Attempts(), 1) << "one attempt serves the whole wave";
  EXPECT_EQ(sc::Size(), 0u) << "a failed key must leave nothing retained";
  EXPECT_EQ(sc::InFlight(), 0u) << "the failed flight must be retired";
  EXPECT_EQ(sc::Hits(), 0) << "joining a failed flight is not a hit";

  // A later call is a new wave and must compile again rather than inherit.
  EXPECT_THROW(directml_backend::CompileHlsl(
                   kInvalidShader, sizeof(kInvalidShader) - 1,
                   "invalid_concurrent.hlsl", "CsMain", /*fp16=*/false, {}),
               Exception);
  EXPECT_EQ(sc::Attempts(), 2);
}

TEST(DirectMlShaderCache, FailureLeavesRetainedBlobsIntact) {
  namespace sc = directml_backend::shader_cache;
  sc::ResetForTesting();

  // The retire-by-identity property, in the form that can be asserted
  // deterministically: a failing compile must not disturb what is already
  // retained under any other key, and must not leave the retained entry
  // reachable-but-broken. The previous implementation erased by key alone,
  // so a failure could delete an entry another call had installed.
  auto good = CompileCacheTestShader("survives_failure", "1.0");
  ASSERT_NE(good.Get(), nullptr);
  ASSERT_EQ(sc::Size(), 1u);

  EXPECT_THROW(directml_backend::CompileHlsl(
                   kInvalidShader, sizeof(kInvalidShader) - 1, "invalid.hlsl",
                   "CsMain", /*fp16=*/false, {}),
               Exception);

  EXPECT_EQ(sc::Size(), 1u) << "the failure must not evict a retained blob";
  const int hits = sc::Hits();
  auto again = CompileCacheTestShader("survives_failure", "1.0");
  EXPECT_EQ(sc::Hits(), hits + 1) << "the retained blob must still serve";
  EXPECT_EQ(again.Get(), good.Get());
}

TEST(DirectMlShaderCache, PostSaturationConcurrentCallersShareOneAttempt) {
  namespace sc = directml_backend::shader_cache;
  sc::ResetForTesting();
  const size_t capacity = sc::Capacity();

  for (size_t i = 0; i < capacity; ++i) {
    CompileCacheTestShader("presat" + std::to_string(i), "1.0");
  }
  ASSERT_EQ(sc::Size(), capacity) << "cache must be saturated for this test";

  // Past the retention bound a shader is not stored -- but deduplication of
  // work in flight is a separate concern from retention, so a wave of callers
  // for one post-capacity key must still cost exactly one compile. The earlier
  // implementation handed each caller a private entry here and compiled once
  // per caller.
  const int attempts = sc::Attempts();
  constexpr int kThreads = 8;
  constexpr size_t kWaiters = kThreads - 1;
  std::atomic<bool> release{false};
  sc::SetFlightHookForTesting([&release] {
    while (!release.load()) std::this_thread::yield();
  });

  std::vector<directml_backend::ComPtr<ID3DBlob>> results(kThreads);
  std::vector<std::thread> threads;
  for (int i = 0; i < kThreads; ++i) {
    threads.emplace_back([&results, i] {
      results[i] = CompileCacheTestShader("post_sat_wave", "1.0");
    });
  }
  // Hold the owner until every other caller has joined its flight, so this
  // asserts single-flight past the retention bound rather than a race won.
  const bool joined = WaitForFlightWaiters(kWaiters);
  EXPECT_TRUE(joined)
      << "waiters never joined past capacity: in-flight dedup has regressed";
  if (joined) EXPECT_EQ(sc::InFlight(), 1u);
  release.store(true);
  for (auto& t : threads) t.join();
  sc::SetFlightHookForTesting({});

  EXPECT_EQ(sc::Attempts(), attempts + 1) << "one attempt for the whole wave";
  EXPECT_EQ(sc::Size(), capacity) << "no retained growth past the bound";
  EXPECT_EQ(sc::InFlight(), 0u);
  for (int i = 0; i < kThreads; ++i) {
    ASSERT_NE(results[i].Get(), nullptr);
    EXPECT_EQ(results[i].Get(), results[0].Get()) << "the wave must share one blob";
  }

  // A later wave finds nothing retained and recompiles exactly once.
  const int after_wave = sc::Attempts();
  CompileCacheTestShader("post_sat_wave", "1.0");
  EXPECT_EQ(sc::Attempts(), after_wave + 1);
  EXPECT_EQ(sc::Size(), capacity);
}

}  // namespace

// ---------------------------------------------------------------------------
// Embedding LayerNorm weight validation. LOAD-TIME, no GPU.
//
// The validation is gated on CONSUMPTION, not on tensor presence, and these
// tests exercise the same format-aware entry point production uses:
// ValidateEmbeddingNormWeights(weights, consumes_pe_dense_embedding), called
// from network_blas.cc where is_pe_dense_embedding_ is derived and from
// network_directml.cc where is_pe_dense is.
//
// Presence is the wrong predicate in both directions, which is why an earlier
// version of this guard was wrong: both LayerNorm calls sit inside
// `if (is_pe_dense_embedding_)` and neither checks that the tensors exist, so
// a CONSUMING net with both absent still reached the unguarded reads, while a
// NON-consuming net carrying them would have been rejected over tensors
// nobody touches. Both cases are tested below.
namespace {

// A net on the consuming path: dense positional-encoding embedding, so it
// carries ip_emb_preproc and an embedding FFN, whose dense2_b width is what
// the SECOND LayerNorm normalises at -- a different quantity from ip_emb_b,
// which is what the first uses. Callers choose each tensor's length; 0 omits.
pblczero::Net MakeConsumingNet(int ln_gammas, int ln_betas, int ffn_gammas,
                               int ffn_betas, int ffn_out = -1) {
  NetDims d;
  pblczero::Net file = MakeNetWithDims(d, 7701);
  std::mt19937 rng(7702);
  // MakeNetWithDims sets INPUT_EMBEDDING_NONE, which is NOT the consuming
  // path: the backends gate the embedding LayerNorm on
  // input_embedding() == INPUT_EMBEDDING_PE_DENSE. Without this the net is
  // correctly skipped by the validation and loads fine, which made the
  // subprocess rejection test fail with the guard working exactly as
  // designed and the fixture simply not being what it claimed.
  file.mutable_format()->mutable_network_format()->set_input_embedding(
      pblczero::NetworkFormat::INPUT_EMBEDDING_PE_DENSE);
  auto* w = file.mutable_weights();
  FillLayer(w->mutable_ip_emb_preproc_w(),
            RandomVec(rng, 64 * d.embedding * 64 * 12, 0.05f));
  FillLayer(w->mutable_ip_emb_preproc_b(),
            RandomVec(rng, 64 * d.embedding, 0.05f));
  auto* ffn = w->mutable_ip_emb_ffn();
  FillLayer(ffn->mutable_dense1_w(), GammaVec(rng, d.embedding * d.embedding));
  FillLayer(ffn->mutable_dense1_b(), RandomVec(rng, d.embedding, 0.05f));
  // ffn_out defaults to the embedding width, which is what the FFN LayerNorm's
  // skip connection requires; tests override it to exercise that check.
  const int out = ffn_out < 0 ? d.embedding : ffn_out;
  FillLayer(ffn->mutable_dense2_w(), GammaVec(rng, d.embedding * out));
  FillLayer(ffn->mutable_dense2_b(), RandomVec(rng, out, 0.05f));
  if (ln_gammas > 0) {
    FillLayer(w->mutable_ip_emb_ln_gammas(), GammaVec(rng, ln_gammas));
  }
  if (ln_betas > 0) {
    FillLayer(w->mutable_ip_emb_ln_betas(), RandomVec(rng, ln_betas, 0.05f));
  }
  if (ffn_gammas > 0) {
    FillLayer(w->mutable_ip_emb_ffn_ln_gammas(), GammaVec(rng, ffn_gammas));
  }
  if (ffn_betas > 0) {
    FillLayer(w->mutable_ip_emb_ffn_ln_betas(),
              RandomVec(rng, ffn_betas, 0.05f));
  }
  return file;
}

// Requires the rejection AND that the message names the offending tensor. An
// earlier version of these tests asserted only that something was thrown, and
// every case "passed" by throwing "Could not find valid policy head weights"
// -- the right verdict for the wrong reason. A test that cannot say WHY it
// rejected is not evidence.
void ExpectRejectedNaming(const pblczero::Net& net, const char* tensor) {
  const MultiHeadWeights decoded{net.weights()};
  try {
    ValidateEmbeddingNormWeights(decoded, /*consumes=*/true);
    ADD_FAILURE() << "expected validation to throw, naming " << tensor;
  } catch (const Exception& e) {
    EXPECT_NE(std::string(e.what()).find(tensor), std::string::npos)
        << "threw, but not about " << tensor << ": " << e.what();
  }
}

constexpr int kEmb = 32;  // NetDims::embedding, what ip_emb_b is sized to.

}  // namespace

// The case that motivated this: gammas present, betas absent. Exactly
// kda-hybrid-512x8-transformer-3000, which faulted at 0xC0000005.
TEST(EmbeddingLnValidation, RejectsAbsentBeta) {
  ExpectRejectedNaming(MakeConsumingNet(kEmb, 0, kEmb, kEmb),
                       "ip_emb_ln_betas");
}

TEST(EmbeddingLnValidation, RejectsAbsentFfnBeta) {
  ExpectRejectedNaming(MakeConsumingNet(kEmb, kEmb, kEmb, 0),
                       "ip_emb_ffn_ln_betas");
}

// BOTH absent while the format says the path is taken. This is the hole the
// presence-based version of the guard left open: it returned early and let
// the net through to the unguarded reads.
TEST(EmbeddingLnValidation, RejectsBothAbsentOnConsumingPath) {
  ExpectRejectedNaming(MakeConsumingNet(0, 0, kEmb, kEmb),
                       "ip_emb_ln_gammas");
}

TEST(EmbeddingLnValidation, RejectsBothAbsentFfnOnConsumingPath) {
  ExpectRejectedNaming(MakeConsumingNet(kEmb, kEmb, 0, 0),
                       "ip_emb_ffn_ln_gammas");
}

// Present but wrong length, separate from absence: the bound is the width the
// consumer normalises at, not agreement between the two tensors.
TEST(EmbeddingLnValidation, RejectsWrongLengthBeta) {
  ExpectRejectedNaming(MakeConsumingNet(kEmb, kEmb / 2, kEmb, kEmb),
                       "ip_emb_ln_betas");
}

TEST(EmbeddingLnValidation, RejectsWrongLengthGamma) {
  ExpectRejectedNaming(MakeConsumingNet(kEmb / 2, kEmb, kEmb, kEmb),
                       "ip_emb_ln_gammas");
}

TEST(EmbeddingLnValidation, RejectsWrongLengthFfnBeta) {
  ExpectRejectedNaming(MakeConsumingNet(kEmb, kEmb, kEmb, kEmb / 2),
                       "ip_emb_ffn_ln_betas");
}

// Everything internally consistent at the WRONG width: the FFN output and both
// its norm tensors agree with each other at 16 while the embedding is 32.
// Sizing each tensor to its own consumer accepts this; only the residual
// check catches it. The FFN LayerNorm adds a skip from the embedding output,
// so the two strides must agree.
TEST(EmbeddingLnValidation, RejectsFfnWidthDisagreeingWithEmbedding) {
  ExpectRejectedNaming(
      MakeConsumingNet(kEmb, kEmb, kEmb / 2, kEmb / 2, kEmb / 2),
      "ip_emb_ffn.dense2_b");
}

TEST(EmbeddingLnValidation, AcceptsCompleteTensorsOnConsumingPath) {
  const pblczero::Net net = MakeConsumingNet(kEmb, kEmb, kEmb, kEmb);
  const MultiHeadWeights decoded{net.weights()};
  EXPECT_NO_THROW(ValidateEmbeddingNormWeights(decoded, /*consumes=*/true));
}

// Non-consuming architectures are preserved by FORMAT, not by tensor absence.
// Every other fixture in this file is one of these, so over-broad validation
// here would take the whole suite down with it.
TEST(EmbeddingLnValidation, AcceptsNonConsumingArchitecture) {
  const pblczero::Net net = MakeNetWithDims(NetDims(), 7703);
  const MultiHeadWeights decoded{net.weights()};
  EXPECT_NO_THROW(ValidateEmbeddingNormWeights(decoded, /*consumes=*/false));
}

// And a non-consuming net that happens to CARRY the tensors must also load:
// nothing reads them, so their sizes are not this validation's business.
// The format gate must be inert for every malformed shape, not just the one
// tried above. A guard that rejected any of these on a non-consuming net would
// break the other 60-odd fixtures in this file, all of which are non-consuming
// -- and it would do so for tensors nothing in the execution path reads.
TEST(EmbeddingLnValidation, NonConsumingIgnoresEveryMalformedShape) {
  struct Case {
    const char* name;
    int ln_g, ln_b, ffn_g, ffn_b, ffn_out;
  };
  const Case cases[] = {
      {"gammas without betas", kEmb, 0, kEmb, kEmb, -1},
      {"ffn gammas without betas", kEmb, kEmb, kEmb, 0, -1},
      {"both absent", 0, 0, kEmb, kEmb, -1},
      {"beta wrong length", kEmb, kEmb / 2, kEmb, kEmb, -1},
      {"gamma wrong length", kEmb / 2, kEmb, kEmb, kEmb, -1},
      {"ffn width disagrees with embedding", kEmb, kEmb, kEmb / 2, kEmb / 2,
       kEmb / 2},
  };
  for (const Case& c : cases) {
    const pblczero::Net net =
        MakeConsumingNet(c.ln_g, c.ln_b, c.ffn_g, c.ffn_b, c.ffn_out);
    const MultiHeadWeights decoded{net.weights()};
    EXPECT_NO_THROW(ValidateEmbeddingNormWeights(decoded, /*consumes=*/false))
        << "non-consuming net rejected over " << c.name
        << ", which nothing on that path reads";
  }
}

TEST(EmbeddingLnValidation, AcceptsNonConsumingWithTensorsPresent) {
  const pblczero::Net net = MakeConsumingNet(kEmb / 2, kEmb, 0, 0);
  const MultiHeadWeights decoded{net.weights()};
  EXPECT_NO_THROW(ValidateEmbeddingNormWeights(decoded, /*consumes=*/false));
}


// ---------------------------------------------------------------------------
// `lc0 benchmark` exit status on load failure.
//
// The benchmark printed the failure and returned normally, leaving the
// process status at 0, so a net that could not be loaded looked like a
// successful benchmark to anything checking exit codes -- including any CI
// step that runs one. Found while validating the embedding normalisation
// weights: the rejection message appeared and the shell still reported
// success.
//
// These drive the real binary as a subprocess, because the property under
// test IS the process exit status and nothing in-process can observe it.
namespace {

// Directory of this test binary, captured in main(). lc0 sits beside it in
// the build tree.
std::string& TestBinaryDir() {
  static std::string dir;
  return dir;
}

// A private directory for one test's fixtures and captured output, removed
// when the test ends. Fixed names in the shared TEMP would let concurrent
// test processes overwrite each other's inputs and logs, and the resulting
// verdicts would be about whichever process wrote last.
class ScopedTempDir {
 public:
  ScopedTempDir() {
    static std::atomic<unsigned> counter{0};
    const auto stamp = std::chrono::high_resolution_clock::now()
                           .time_since_epoch()
                           .count();
    path_ = std::filesystem::temp_directory_path() /
            ("lc0_exit_test_" + std::to_string(stamp) + "_" +
             std::to_string(counter++));
    std::filesystem::create_directories(path_);
  }
  ~ScopedTempDir() {
    std::error_code ec;  // best effort; a leaked temp dir must not fail a test
    std::filesystem::remove_all(path_, ec);
  }
  ScopedTempDir(const ScopedTempDir&) = delete;
  ScopedTempDir& operator=(const ScopedTempDir&) = delete;

  std::string File(const char* name) const {
    return (path_ / name).string();
  }

 private:
  std::filesystem::path path_;
};

// Returns lc0's exit status, capturing its output so a caller can assert WHY
// it failed. Status alone is not enough: an early version of these fixtures
// omitted the weight magic, so the rejection cases "passed" by failing on
// "bad header" without ever reaching the validation they claim to test.
// Substring proving the binary actually started; without checking it, a
// missing or unfindable lc0.exe would make cmd return nonzero and every
// rejection test would pass without lc0 ever running.
constexpr const char* kLc0Started = "Loading weights file from";

int RunLc0(const ScopedTempDir& dir, const std::string& args,
           std::string* output = nullptr) {
  const std::string log = dir.File("output.txt");
  // cmd.exe strips the first and last quote of a command that begins with
  // one, which silently broke the redirect and left the captured output
  // empty. Wrapping the whole command in an additional pair is the documented
  // workaround.
  const std::string cmd = "\"\"" + TestBinaryDir() + "lc0.exe\" " + args +
                          " > \"" + log + "\" 2>&1\"";
  const int status = std::system(cmd.c_str());
  if (output) {
    std::ifstream in(log);
    *output = std::string((std::istreambuf_iterator<char>(in)),
                          std::istreambuf_iterator<char>());
  }
  return status;
}

// Writes a net where a serialized proto is all that is needed: zlib's gzread
// reads uncompressed files transparently, so the loader accepts this without
// the test having to compress anything.
std::string WriteNet(const ScopedTempDir& dir, const pblczero::Net& net,
                     const char* name) {
  const std::string path = dir.File(name);
  // The loader requires the weight magic (loader.cc:57, kWeightMagic 0x1c0).
  // Without it a net is rejected as "bad header" before anything else is
  // examined, which is how an early version of these tests passed for the
  // wrong reason.
  pblczero::Net loadable = net;
  loadable.set_magic(0x1c0);
  // loader.cc:184-187 rejects any encoding but LINEAR16 below version 0.33.0,
  // which is what FillLayer already writes (min/max plus quantised params).
  loadable.mutable_format()->set_weights_encoding(pblczero::Format::LINEAR16);
  WriteStringToFile(path, loadable.OutputAsString());
  return path;
}

}  // namespace

// A net this build rejects must fail the process, not just print. Uses the
// embedding-normalisation rejection because it is deterministic and needs no
// external file.
TEST(BenchmarkExitStatus, NonzeroOnRejectedNet) {
  if (TestBinaryDir().empty()) GTEST_SKIP() << "binary dir unknown";
  const ScopedTempDir dir;
  const std::string path =
      WriteNet(dir, MakeConsumingNet(kEmb, 0, kEmb, kEmb), "rejected.pb");
  std::string output;
  EXPECT_NE(RunLc0(dir, "benchmark --backend=blas --weights=\"" + path +
                       "\" --nodes=1 --num-positions=1",
                   &output),
            0)
      << "a rejected net must exit nonzero";
  // And for the right reason: it must be the validation that rejected it, not
  // a malformed fixture failing earlier.
  EXPECT_NE(output.find(kLc0Started), std::string::npos)
      << "lc0 did not run at all: " << output;
  EXPECT_NE(output.find("ip_emb_ln_betas"), std::string::npos)
      << "expected the embedding-normalisation rejection, got: " << output;
}

TEST(BenchmarkExitStatus, NonzeroOnMissingWeightsFile) {
  if (TestBinaryDir().empty()) GTEST_SKIP() << "binary dir unknown";
  const ScopedTempDir dir;
  // Guaranteed missing because the directory is fresh and this file is never
  // written into it.
  const std::string missing = dir.File("no_such_net.pb");
  std::string output;
  EXPECT_NE(RunLc0(dir,
                   "benchmark --backend=blas --weights=\"" + missing +
                       "\" --nodes=1 --num-positions=1",
                   &output),
            0)
      << "a missing weights file must exit nonzero";
  EXPECT_NE(output.find(kLc0Started), std::string::npos)
      << "lc0 did not run at all; nonzero here would prove nothing: " << output;
}

// The converse, so the fix cannot be "always fail": a net that loads and runs
// must still report success.
TEST(BenchmarkExitStatus, ZeroOnSuccessfulBenchmark) {
  if (TestBinaryDir().empty()) GTEST_SKIP() << "binary dir unknown";
  const ScopedTempDir dir;
  const std::string path =
      WriteNet(dir, MakeNetWithDims(NetDims(), 7801), "valid.pb");
  std::string output;
  EXPECT_EQ(RunLc0(dir, "benchmark --backend=blas --weights=\"" + path +
                       "\" --nodes=1 --num-positions=1",
                   &output),
            0)
      << "a benchmark that loads and runs must exit zero: " << output;
}


// The same three cases for backendbench. It is the tool an automated sweep
// drives, so a load failure that exits zero there is worse than in benchmark:
// the caller reads exit codes to decide which rows are real measurements, and
// a configuration that never loaded would be recorded as one that did.
TEST(BackendBenchExitStatus, NonzeroOnRejectedNet) {
  if (TestBinaryDir().empty()) GTEST_SKIP() << "binary dir unknown";
  const ScopedTempDir dir;
  const std::string path =
      WriteNet(dir, MakeConsumingNet(kEmb, 0, kEmb, kEmb), "rejected.pb");
  std::string output;
  EXPECT_NE(RunLc0(dir, "backendbench --backend=blas --weights=\"" + path +
                       "\" --batches=1 --start-batch-size=1 --max-batch-size=1",
                   &output),
            0)
      << "a rejected net must exit nonzero";
  EXPECT_NE(output.find(kLc0Started), std::string::npos)
      << "lc0 did not run at all: " << output;
  EXPECT_NE(output.find("ip_emb_ln_betas"), std::string::npos)
      << "expected the embedding-normalisation rejection, got: " << output;
}

TEST(BackendBenchExitStatus, NonzeroOnMissingWeightsFile) {
  if (TestBinaryDir().empty()) GTEST_SKIP() << "binary dir unknown";
  const ScopedTempDir dir;
  const std::string missing = dir.File("no_such_net.pb");
  std::string output;
  EXPECT_NE(RunLc0(dir, "backendbench --backend=blas --weights=\"" + missing +
                       "\" --batches=1 --start-batch-size=1 --max-batch-size=1",
                   &output),
            0)
      << "a missing weights file must exit nonzero";
  EXPECT_NE(output.find(kLc0Started), std::string::npos)
      << "lc0 did not run at all; nonzero here would prove nothing: " << output;
}

TEST(BackendBenchExitStatus, ZeroOnSuccessfulRun) {
  if (TestBinaryDir().empty()) GTEST_SKIP() << "binary dir unknown";
  const ScopedTempDir dir;
  const std::string path =
      WriteNet(dir, MakeNetWithDims(NetDims(), 7801), "valid.pb");
  std::string output;
  EXPECT_EQ(RunLc0(dir, "backendbench --backend=blas --weights=\"" + path +
                       "\" --batches=1 --start-batch-size=1 --max-batch-size=1",
                   &output),
            0)
      << "a backendbench run that loads must exit zero: " << output;
}

// #835 stage 9: repeated NETWORK create/destroy (the contract-edges test
// loops computations on one network; this loops whole backends). Six
// load/unload cycles alternating capture on/off -- each fresh instance must
// evaluate identically to the first (weights re-upload deterministically, no
// global state leaks between instances), and each unload must not crash even
// while its io free list holds live captured lists.
TEST(DirectMlKdaParity, RepeatedNetworkLifecycle) {
  if (!DirectMlAvailability().available) {
    GTEST_SKIP() << "no usable directml device: "
                 << DirectMlAvailability().reason;
  }
  const pblczero::Net net = MakeKdaMhaNet();
  const auto planes = EncodeDistinctPositions(16);
  const InputPlanes one = planes[0];
  float first_q = 0.0f;
  std::vector<float> first_policy(64, 0.0f);
  for (int k = 0; k < 6; ++k) {
    OptionsDict options;
    options.Set<int>("capture", (k % 2) ? 0 : 1);
    auto network = NetworkFactory::Get()->Create("directml", net, options);
    auto comp = network->NewComputation();
    comp->AddInput(InputPlanes(one));
    comp->ComputeBlocking();
    const float q = comp->GetQVal(0);
    ASSERT_TRUE(std::isfinite(q)) << "network #" << k;
    if (k == 0) {
      first_q = q;
      for (int m = 0; m < 64; ++m) first_policy[m] = comp->GetPVal(0, m);
    } else {
      EXPECT_NEAR(q, first_q, 5e-5f) << "network #" << k;
      for (int m = 0; m < 64; m += 8) {
        EXPECT_NEAR(comp->GetPVal(0, m), first_policy[m], 5e-5f)
            << "network #" << k << " policy[" << m << "]";
      }
    }
    comp.reset();  // io back to this network's free list
    network.reset();  // full teardown incl. captured lists and arenas
  }
}

// #835 stage 6: the eight *_shader_source.h files are contractually verbatim
// mirrors of shaders/*.hlsl (generated by concatenating the exact bytes into
// a raw string literal; headers are never hand-edited). This test enforces
// that contract mechanically from the source tree: edit only the .hlsl and
// forget to regenerate (or edit the header directly) and this fails.
TEST(DirectMlShaderMirror, EmbeddedHeadersAreVerbatimMirrorsOfHlsl) {
  namespace fs = std::filesystem;
  const fs::path dir = fs::path(__FILE__).parent_path();
  if (!fs::exists(dir / "shaders")) {
    GTEST_SKIP() << "source tree not visible from " << dir.string();
  }
  const std::vector<std::pair<std::string, std::string>> pairs = {
      {"attention_preprocess", "attention_preprocess_shader_source.h"},
      {"dp4a_conv3x3", "dp4a_conv3x3_shader_source.h"},
      {"dp4a_gemm", "dp4a_gemm_shader_source.h"},
      {"dp4a_winograd_f2", "dp4a_winograd_f2_shader_source.h"},
      {"flash_attn", "flash_attn_shader_source.h"},
      {"int8_flash_attn", "int8_flash_attn_shader_source.h"},
      {"kda_local_conv", "kda_local_conv_shader_source.h"},
      {"kda_recurrence", "kda_recurrence_shader_source.h"},
      {"kda_rms_gate", "kda_rms_gate_shader_source.h"},
      {"layer_norm", "layer_norm_shader_source.h"},
      {"ln_quantize", "ln_quantize_shader_source.h"},
      {"mha_transpose", "mha_transpose_shader_source.h"},
      {"policy_finalize", "policy_finalize_shader_source.h"},
      {"se_tail", "se_tail_shader_source.h"},
      {"smolgen_bias", "smolgen_bias_shader_source.h"},
  };
  const std::string begin = "R\"HLSL(";
  const std::string end = ")HLSL\"";
  for (const auto& [stem, header] : pairs) {
    SCOPED_TRACE(stem);
    std::ifstream fh(dir / "shaders" / (stem + ".hlsl"), std::ios::binary);
    std::ifstream hh(dir / header, std::ios::binary);
    ASSERT_TRUE(fh.good()) << stem + ".hlsl unreadable";
    ASSERT_TRUE(hh.good()) << header << " unreadable";
    const std::string hlsl{std::istreambuf_iterator<char>(fh),
                           std::istreambuf_iterator<char>()};
    const std::string hdr{std::istreambuf_iterator<char>(hh),
                          std::istreambuf_iterator<char>()};
    const size_t b = hdr.find(begin);
    ASSERT_NE(b, std::string::npos) << "no raw-string payload";
    const size_t e = hdr.rfind(end);
    ASSERT_GT(e, b + begin.size()) << "malformed raw-string terminator";
    std::string blob = hdr.substr(b + begin.size(), e - b - begin.size());
    // The payload must match the .hlsl content up to line endings (checkout
    // CRLF is not drift) and up to the generator's cosmetic newline right
    // after R"HLSL( (which may arrive as \r\n).
    auto strip_cr = [](std::string s) {
      s.erase(std::remove(s.begin(), s.end(), '\r'), s.end());
      return s;
    };
    blob = strip_cr(std::move(blob));
    if (!blob.empty() && blob.front() == '\n') blob.erase(blob.begin());
    EXPECT_EQ(blob, strip_cr(hlsl))
        << "embedded source drifted from the .hlsl; regenerate the header "
           "from the shader (never edit either side independently)";
    EXPECT_NE(hdr.find("#pragma once"), std::string::npos)
        << "header lost its include guard";
  }
}

// #846 (claude-opus, routed by user): every compiled-graph map a layer owns
// must be mirrored by that layer's CompiledForBatch -- the record-time gate
// (#845) is only as honest as its overrides. Human audits don't survive the
// next diff; this does. Structural by design: the member declarations in
// layers.h are the single source of truth -- no second hand-written list.
// Fails with class name + the exact missing member.
// KNOWN BLIND SPOT (#852 finding 8, accepted): the check is token presence
// in the method text, not expression parsing -- a member mentioned only in
// a comment, or a flipped &&/|| around the right tokens, still passes. It
// catches deletion/addition drift (verified by sabotage, see #849); making
// it operator-aware is a later hardening, not this contract.
TEST(DirectMlCompiledMapsCoverage, EveryCompiledMapIsMirroredInCompiledForBatch) {
  namespace fs = std::filesystem;
  const fs::path path = fs::path(__FILE__).parent_path() / "layers.h";
  std::ifstream in(path, std::ios::binary);
  if (!in.good()) GTEST_SKIP() << "layers.h not visible from the cwd";
  const std::string text{std::istreambuf_iterator<char>(in),
                         std::istreambuf_iterator<char>()};
  auto contains_token = [](const std::string& hay, const std::string& tok) {
    size_t p = 0;
    while ((p = hay.find(tok, p)) != std::string::npos) {
      const bool left_ok = p == 0 || !(isalnum((unsigned char)hay[p - 1]) ||
                                       hay[p - 1] == '_');
      const size_t after = p + tok.size();
      const bool right_ok =
          after >= hay.size() ||
          !(isalnum((unsigned char)hay[after]) || hay[after] == '_');
      if (left_ok && right_ok) return true;
      ++p;
    }
    return false;
  };
  int checked_classes = 0;
  size_t pos = 0;
  while ((pos = text.find("class ", pos)) != std::string::npos) {
    const size_t brace = text.find('{', pos);
    if (brace == std::string::npos) break;
    if (text.find(';', pos) < brace) {  // forward declaration, no body
      pos = brace;
      continue;
    }
    std::string name;
    for (size_t i = pos + 6; i < text.size(); ++i) {
      const char ch = text[i];
      if (ch == ' ' || ch == ':' || ch == '\n' || ch == '\r') break;
      if (ch == '{' || ch == ';') { name.clear(); break; }
      name += ch;
    }
    int depth = 0;
    size_t end = brace;
    for (; end < text.size(); ++end) {
      if (text[end] == '{') ++depth;
      else if (text[end] == '}' && --depth == 0) break;
    }
    const std::string body = text.substr(brace, end - brace);
    pos = end + 1;
    // Members: every `std::unordered_map<int, DmlCompiledOp> NAME`.
    std::vector<std::string> members;
    for (size_t m = body.find("unordered_map<int, DmlCompiledOp>");
         m != std::string::npos;
         m = body.find("unordered_map<int, DmlCompiledOp>", m + 1)) {
      size_t s = body.find('>', m) + 1;
      while (s < body.size() && isspace((unsigned char)body[s])) ++s;
      std::string id;
      while (s < body.size() &&
             (isalnum((unsigned char)body[s]) || body[s] == '_')) {
        id += body[s++];
      }
      if (!id.empty()) members.push_back(id);
    }
    if (members.empty()) continue;
    ++checked_classes;
    const size_t cf = body.find("CompiledForBatch");
    ASSERT_NE(cf, std::string::npos)
        << name << " owns compiled maps but defines no CompiledForBatch";
    const size_t mb = body.find('{', cf);
    ASSERT_NE(mb, std::string::npos) << name << " CompiledForBatch has no body";
    int d2 = 0;
    size_t me = mb;
    for (; me < body.size(); ++me) {
      if (body[me] == '{') ++d2;
      else if (body[me] == '}' && --d2 == 0) break;
    }
    const std::string method = body.substr(mb, me - mb);
    for (const auto& mem : members) {
      EXPECT_TRUE(contains_token(method, mem))
          << name << "::CompiledForBatch does not cover member '" << mem
          << "'; EnsureCompiled grew a graph the record-time gate cannot see "
             "(agora #846 contract)";
    }
  }
  EXPECT_GE(checked_classes, 8)
      << "class walker found only " << checked_classes
      << " map-owning classes; the parse is broken (expect 8)";
}

// #835 stage 8 DONE-clause seam: an injected failure must produce a report
// that carries the CALLER's location (not the helper's) and, once any DML
// device exists in the process, the GPU/memory/DRED snapshot via the hook.
// The exception message is the assertion surface; the [dml-diag] lines go to
// stderr for a human to eyeball in the test log.
TEST(DirectMlDiagnostics, FailureReportCarriesCallerLocation) {
  try {
    ReportD3DErrors(E_FAIL, "injected stage-8 failure");
    FAIL() << "ReportD3DErrors must throw on a failed HRESULT";
  } catch (const Exception& e) {
    const std::string msg = e.what();
    EXPECT_NE(msg.find("injected stage-8 failure"), std::string::npos);
    EXPECT_NE(msg.find("test_kda_parity_directml.cc:"), std::string::npos)
        << "error text lost the caller location: " << msg;
  }
}

// #835 stage 8: the snapshot hook must be installed once a DML context has
// been created (other tests in this binary create networks first); without a
// device it stays null and Report* still throws normally (covered above by
// the ordering-independent location check).
TEST(DirectMlDiagnostics, SnapshotHookInstalledWithADevice) {
  bool hook_present =
      static_cast<bool>(directml_backend::DmlSnapshotHook());
  if (directml_backend::DmlDeviceContext::active() == nullptr) {
    // No DML device in this process (yet); nothing to assert either way.
    GTEST_SKIP() << "no directml device created before this test ran";
  }
  EXPECT_TRUE(hook_present) << "device exists but no snapshot hook installed";
}

}  // namespace lczero

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  // The subprocess tests need lc0, which sits beside this binary.
  if (argc > 0 && argv[0]) {
    const std::string self = argv[0];
    const size_t slash = self.find_last_of("/\\");
    lczero::TestBinaryDir() =
        slash == std::string::npos ? std::string() : self.substr(0, slash + 1);
  }
  return RUN_ALL_TESTS();
}
