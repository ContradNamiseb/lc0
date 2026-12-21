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

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "chess/board.h"
#include "chess/gamestate.h"
#include "chess/position.h"
#include "neural/encoder.h"
#include "neural/factory.h"
#include "neural/loader.h"
#include "neural/network.h"
#include "utils/optionsdict.h"
#include "vulkan_common.h"

namespace lczero {
namespace {

constexpr int kVkNumOutputPolicy = 1858;

struct Sample {
  std::string fen;
  InputPlanes planes;
  int transform = 0;
  std::vector<Move> legal_moves;
};

Sample MakeSample(const std::string& fen,
                  pblczero::NetworkFormat::InputFormat input_format) {
  Sample sample;
  sample.fen = fen;
  GameState state;
  state.startpos = Position::FromFen(fen);
  ChessBoard board;
  int rule50 = 0;
  int gameply = 0;
  board.SetFromFen(fen, &rule50, &gameply);
  const MoveList legal = board.GenerateLegalMoves();
  sample.legal_moves.assign(legal.begin(), legal.end());
  const std::vector<Position> positions = state.GetPositions();
  sample.planes =
      EncodePositionForNN(input_format, positions, 8,
                          FillEmptyHistory::FEN_ONLY, &sample.transform);
  return sample;
}

std::vector<std::string> ReadFens(const std::string& path) {
  std::ifstream file(path);
  if (!file) throw Exception("Cannot open FEN file: " + path);
  std::vector<std::string> fens;
  std::string line;
  while (std::getline(file, line)) {
    while (!line.empty() &&
           (line.back() == '\r' || line.back() == ' ' || line.back() == '\t')) {
      line.pop_back();
    }
    if (!line.empty()) fens.push_back(line);
  }
  return fens;
}

struct BatchResult {
  double max_q = 0.0;
  double max_d = 0.0;
  double max_m = 0.0;
  double max_raw_policy = 0.0;
  double max_softmax_policy = 0.0;
  double max_kl = 0.0;
  int top1_mismatches = 0;
  int samples = 0;
  int samples_with_legal = 0;
  int worst_m_sample = 0;
  double worst_m_vk = 0.0;
  double worst_m_ref = 0.0;
  int worst_raw_sample = 0;
  int worst_raw_move = 0;
  double worst_raw_vk = 0.0;
  double worst_raw_ref = 0.0;
  int worst_kl_sample = 0;
  bool finite = true;
  bool wdl_sum_ok = true;
  bool illegal_ok = true;
  bool kl_negative = false;
};

bool CheckWdlConsistency(const NetworkComputation& comp, int sample,
                         double* max_sum_error) {
  const double q = comp.GetQVal(sample);
  const double d = comp.GetDVal(sample);
  if (!std::isfinite(q) || !std::isfinite(d)) return false;
  if (q < -1.001 || q > 1.001 || d < -0.001 || d > 1.001) return false;
  const double w = (1.0 - d + q) / 2.0;
  const double l = (1.0 - d - q) / 2.0;
  if (w < -1e-3 || l < -1e-3 || w > 1.001 || l > 1.001) return false;
  const double sum = w + d + l;
  *max_sum_error = std::max(*max_sum_error, std::abs(sum - 1.0));
  return std::abs(sum - 1.0) <= 1e-3;
}

BatchResult RunBatch(Network* vulkan, Network* eigen,
                     const std::vector<Sample>& samples) {
  BatchResult result;
  result.samples = static_cast<int>(samples.size());
  auto vk_comp = vulkan->NewComputation();
  auto ref_comp = eigen->NewComputation();
  for (const Sample& sample : samples) {
    InputPlanes a = sample.planes;
    InputPlanes b = sample.planes;
    vk_comp->AddInput(std::move(a));
    ref_comp->AddInput(std::move(b));
  }
  vk_comp->ComputeBlocking();
  ref_comp->ComputeBlocking();

  for (int i = 0; i < result.samples; ++i) {
    const double vk_q = vk_comp->GetQVal(i);
    const double vk_d = vk_comp->GetDVal(i);
    const double vk_m = vk_comp->GetMVal(i);
    const double ref_q = ref_comp->GetQVal(i);
    const double ref_d = ref_comp->GetDVal(i);
    const double ref_m = ref_comp->GetMVal(i);
    if (!std::isfinite(vk_q) || !std::isfinite(vk_d) || !std::isfinite(vk_m) ||
        !std::isfinite(ref_q) || !std::isfinite(ref_d) ||
        !std::isfinite(ref_m)) {
      result.finite = false;
    }
    result.max_q = std::max(result.max_q, std::abs(vk_q - ref_q));
    result.max_d = std::max(result.max_d, std::abs(vk_d - ref_d));
    const double m_diff = std::abs(vk_m - ref_m);
    if (m_diff > result.max_m) {
      result.max_m = m_diff;
      result.worst_m_sample = i;
      result.worst_m_vk = vk_m;
      result.worst_m_ref = ref_m;
    }

    double sum_error = 0.0;
    if (!CheckWdlConsistency(*vk_comp, i, &sum_error)) {
      result.wdl_sum_ok = false;
    }

    for (int m = 0; m < kVkNumOutputPolicy; ++m) {
      const double a = vk_comp->GetPVal(i, m);
      const double b = ref_comp->GetPVal(i, m);
      if (!std::isfinite(a) || !std::isfinite(b)) {
        result.finite = false;
      } else {
        const double diff = std::abs(a - b);
        if (diff > result.max_raw_policy) {
          result.max_raw_policy = diff;
          result.worst_raw_sample = i;
          result.worst_raw_move = m;
          result.worst_raw_vk = a;
          result.worst_raw_ref = b;
        }
      }
    }

    const Sample& sample = samples[i];
    std::vector<int> legal_indices;
    std::vector<double> vk_logits;
    std::vector<double> ref_logits;
    for (const Move& move : sample.legal_moves) {
      const int idx = MoveToNNIndex(move, sample.transform);
      if (idx < 0 || idx >= kVkNumOutputPolicy) {
        result.illegal_ok = false;
        continue;
      }
      if (std::find(legal_indices.begin(), legal_indices.end(), idx) !=
          legal_indices.end()) {
        result.illegal_ok = false;
        continue;
      }
      legal_indices.push_back(idx);
      vk_logits.push_back(vk_comp->GetPVal(i, idx));
      ref_logits.push_back(ref_comp->GetPVal(i, idx));
    }
    if (legal_indices.empty()) continue;
    result.samples_with_legal++;
    const auto softmax = [](const std::vector<double>& logits) {
      const double max_logit = *std::max_element(logits.begin(), logits.end());
      std::vector<double> probs(logits.size());
      double sum = 0.0;
      for (size_t k = 0; k < logits.size(); ++k) {
        probs[k] = std::exp(logits[k] - max_logit);
        sum += probs[k];
      }
      for (double& p : probs) p /= sum;
      return probs;
    };
    const std::vector<double> vk_probs = softmax(vk_logits);
    const std::vector<double> ref_probs = softmax(ref_logits);
    double prob_sum = 0.0;
    double ref_prob_sum = 0.0;
    double kl = 0.0;
    size_t vk_best = 0;
    size_t ref_best = 0;
    for (size_t k = 0; k < vk_probs.size(); ++k) {
      if (!std::isfinite(vk_probs[k]) || !std::isfinite(ref_probs[k])) {
        result.finite = false;
      }
      prob_sum += vk_probs[k];
      ref_prob_sum += ref_probs[k];
      result.max_softmax_policy = std::max(
          result.max_softmax_policy, std::abs(vk_probs[k] - ref_probs[k]));
      if (ref_probs[k] > 0.0) {
        const double q = std::max(vk_probs[k], 1e-300);
        kl += ref_probs[k] * std::log(ref_probs[k] / q);
      }
      if (vk_probs[k] > vk_probs[vk_best]) vk_best = k;
      if (ref_probs[k] > ref_probs[ref_best]) ref_best = k;
    }
    if (!std::isfinite(kl)) {
      result.finite = false;
    } else {
      if (kl < -1e-12) {
        result.kl_negative = true;
      } else if (kl < 0.0) {
        kl = 0.0;
      }
      if (kl > result.max_kl) {
        result.max_kl = kl;
        result.worst_kl_sample = i;
      }
    }
    if (!std::isfinite(prob_sum) || std::abs(prob_sum - 1.0) > 1e-6 ||
        !std::isfinite(ref_prob_sum) || std::abs(ref_prob_sum - 1.0) > 1e-6) {
      result.illegal_ok = false;
    }
    if (vk_best != ref_best) {
      result.top1_mismatches++;
    }
  }
  return result;
}

}  // namespace
}  // namespace lczero

int main(int argc, char** argv) {
  using namespace lczero;
  InitializeMagicBitboards();
  std::cout << std::unitbuf;
  std::string weights_path;
  std::string fens_path;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg.rfind("--weights=", 0) == 0) {
      weights_path = arg.substr(10);
    } else if (arg.rfind("--fens=", 0) == 0) {
      fens_path = arg.substr(7);
    } else {
      std::cerr << "Unknown argument: " << arg << "\n";
      return 2;
    }
  }
  if (weights_path.empty() || fens_path.empty()) {
    std::cerr << "Usage: vk_extended_check --weights=<net.pb.gz> "
                 "--fens=<fens.txt>\n";
    return 2;
  }
  try {
    std::optional<WeightsFile> weights = LoadWeightsFromFile(weights_path);
    const auto input_format = weights->format().network_format().input();
    const std::vector<std::string> fens = ReadFens(fens_path);
    if (fens.empty()) throw Exception("No FENs found.");
    std::vector<Sample> single_samples;
    single_samples.reserve(fens.size());
    for (const std::string& fen : fens) {
      single_samples.push_back(MakeSample(fen, input_format));
    }

    OptionsDict eigen_options;
    OptionsDict vk_options;
    vk_options.Set<int>("max_batch", 256);
    vk_options.Set<int>("min_batch", 1);
    vk_options.Set<int>("opt_batch", 1);
    vk_options.Set<bool>("debug_checks", true);
    auto eigen = NetworkFactory::Get()->Create("eigen", weights, eigen_options);
    auto vulkan =
        NetworkFactory::Get()->Create("vulkan-fp16", weights, vk_options);
    OptionsDict default_vk_options;
    default_vk_options.Set<int>("max_batch", 256);
    default_vk_options.Set<bool>("debug_checks", true);
    auto default_vulkan = NetworkFactory::Get()->Create("vulkan-fp16", weights,
                                                        default_vk_options);

    bool failed = false;
    const double value_gate = 2e-2;
    const double policy_gate = 1e-2;
    const auto report = [&](const std::string& prefix, int batch, int fen_index,
                            const BatchResult& r) {
      const bool pass = r.finite && r.wdl_sum_ok && r.illegal_ok &&
                        !r.kl_negative && r.top1_mismatches == 0 &&
                        r.max_q <= value_gate && r.max_d <= value_gate &&
                        r.max_softmax_policy <= policy_gate;
      failed = failed || !pass;
      if (fen_index > 0) {
        std::cout << prefix << "fen=" << fen_index << " batch=1"
                  << " legal_samples=" << r.samples_with_legal
                  << " q=" << r.max_q << " d=" << r.max_d << " m=" << r.max_m
                  << " raw_pol=" << r.max_raw_policy
                  << " soft_pol=" << r.max_softmax_policy << " kl=" << r.max_kl
                  << " top1_mismatch=" << r.top1_mismatches
                  << " raw_at=(s=" << r.worst_raw_sample
                  << ",m=" << r.worst_raw_move << ",vk=" << r.worst_raw_vk
                  << ",ref=" << r.worst_raw_ref << ")"
                  << " kl_at=(s=" << r.worst_kl_sample << ")"
                  << " m_at=(s=" << r.worst_m_sample << ",vk=" << r.worst_m_vk
                  << ",ref=" << r.worst_m_ref << ")"
                  << " finite=" << (r.finite ? 1 : 0)
                  << " wdl_sum=" << (r.wdl_sum_ok ? 1 : 0)
                  << " legal=" << (r.illegal_ok ? 1 : 0)
                  << " kl_neg=" << (r.kl_negative ? 1 : 0)
                  << " pass=" << (pass ? 1 : 0) << "\n";
      } else {
        std::cout << prefix << "batch=" << batch << " samples=" << r.samples
                  << " legal_samples=" << r.samples_with_legal
                  << " q=" << r.max_q << " d=" << r.max_d << " m=" << r.max_m
                  << " raw_pol=" << r.max_raw_policy
                  << " soft_pol=" << r.max_softmax_policy << " kl=" << r.max_kl
                  << " top1_mismatch=" << r.top1_mismatches
                  << " raw_at=(s=" << r.worst_raw_sample
                  << ",m=" << r.worst_raw_move << ",vk=" << r.worst_raw_vk
                  << ",ref=" << r.worst_raw_ref << ")"
                  << " kl_at=(s=" << r.worst_kl_sample << ")"
                  << " m_at=(s=" << r.worst_m_sample << ",vk=" << r.worst_m_vk
                  << ",ref=" << r.worst_m_ref << ")"
                  << " finite=" << (r.finite ? 1 : 0)
                  << " wdl_sum=" << (r.wdl_sum_ok ? 1 : 0)
                  << " legal=" << (r.illegal_ok ? 1 : 0)
                  << " kl_neg=" << (r.kl_negative ? 1 : 0)
                  << " pass=" << (pass ? 1 : 0) << "\n";
      }
    };
    const auto run_single_fens = [&](Network* network,
                                     const std::string& prefix) {
      for (size_t f = 0; f < single_samples.size(); ++f) {
        const BatchResult r =
            RunBatch(network, eigen.get(), {single_samples[f]});
        report(prefix, 1, static_cast<int>(f + 1), r);
      }
    };
    const auto run_batch = [&](Network* network, int batch,
                               const std::string& prefix) {
      std::vector<Sample> samples;
      for (int i = 0; i < batch; ++i) {
        samples.push_back(single_samples[i % single_samples.size()]);
      }
      const BatchResult r = RunBatch(network, eigen.get(), samples);
      report(prefix, batch, 0, r);
    };

    run_single_fens(vulkan.get(), "");
    for (int batch : {2, 7, 32, 256}) {
      run_batch(vulkan.get(), batch, "");
    }
    // Default options use min_batch=4; verify B=1 and B=2 through it too.
    run_single_fens(default_vulkan.get(), "default_min_batch=4 ");
    run_batch(default_vulkan.get(), 2, "default_min_batch=4 ");
    return failed ? 1 : 0;
  } catch (const std::exception& e) {
    std::cerr << "vk_extended_check failed: " << e.what() << "\n";
    return 1;
  }
}
