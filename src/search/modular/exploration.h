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

  Additional permission under GNU GPL version 3 section 7

  If you modify this Program, or any covered work, by linking or
  combining it with NVIDIA Corporation's libraries from the NVIDIA CUDA
  Toolkit and the NVIDIA CUDA Deep Neural Network library (or a
  modified version of those libraries), containing parts covered by the
  terms of the respective license agreement, the licensors of this
  Program grant you additional permission to convey the resulting work.
*/

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <string_view>

#include "search/classic/node.h"
#include "search/classic/params.h"
#include "utils/exception.h"
#include "utils/fastmath.h"
#include "utils/random.h"

namespace lczero {
namespace modular {

using classic::Node;
using classic::SearchParams;

inline float ComputeFpu(const SearchParams& params, const Node* node,
                        bool is_root_node, float draw_score) {
  const auto value = params.GetFpuValue(is_root_node);
  return params.GetFpuAbsolute(is_root_node)
             ? value
             : -node->GetQ(-draw_score) -
                   value * std::sqrt(node->GetVisitedPolicy());
}

inline float ComputeFpu(const SearchParams& params, const Node* node,
                        bool is_root_node, float draw_score,
                        float visited_pol) {
  const auto value = params.GetFpuValue(is_root_node);
  return params.GetFpuAbsolute(is_root_node)
             ? value
             : -node->GetQ(-draw_score) - value * std::sqrt(visited_pol);
}

inline float ComputeCpuct(const SearchParams& params, uint32_t n,
                          bool is_root_node) {
  const float init = params.GetCpuct(is_root_node);
  const float k = params.GetCpuctFactor(is_root_node);
  const float base = params.GetCpuctBase(is_root_node);
  return init + (k ? k * FastLog((n + base) / base) : 0.0f);
}

// Per-parent cached quantities computed once before multigather loops.
struct ExplorationParentContext {
  float cpuct = 0.0f;
  float puct_mult = 0.0f;
  float fpu = 0.0f;
  float default_m_utility = 0.0f;
  float draw_score = 0.0f;
  uint32_t parent_n = 0;
  int num_edges = 1;
  bool is_root = false;
};

// Abstraction #2 from issue #1734: scoring edges and estimating multigather
// visit counts during tree exploration.
class ExplorationPolicy {
 public:
  virtual ~ExplorationPolicy() = default;

  virtual std::string_view GetName() const = 0;

  // Whether PickNodesToExtendTask may stop scanning after two unvisited edges
  // (valid only when unvisited edge scores are monotonic in policy order).
  virtual bool UsesPolicyOrderEarlyExit() const = 0;

  virtual ExplorationParentContext PrepareParent(
      const SearchParams& params, const Node* node, bool is_root,
      float draw_score, float visited_pol, float default_m_utility) const = 0;

  virtual float DefaultUtility(const ExplorationParentContext& ctx) const {
    return ctx.fpu + ctx.default_m_utility;
  }

  virtual float ScoreEdge(float prior, float util, int n_started,
                          const ExplorationParentContext& ctx) const = 0;

  // Batched edge scoring (1 virtual call per parent instead of 1 per edge).
  // Subclasses may override for tight inner loops or per-parent Gumbel draws.
  virtual void ScoreEdges(int count, const float* priors, const float* utils,
                          const int* n_started,
                          const ExplorationParentContext& ctx,
                          float* out_scores) const {
    for (int i = 0; i < count; ++i) {
      out_scores[i] = ScoreEdge(priors[i], utils[i], n_started[i], ctx);
    }
  }

  // Replacement for GetVisitsToReachU(): estimates how many visits can be
  // assigned to the best edge before its score drops below @second_best.
  virtual int EstimatedVisitsToChangeBest(
      float prior, float util, int n_started, float second_best,
      const ExplorationParentContext& ctx) const = 0;
};

// Default strategy: matches classic PUCT and multigather jump math exactly.
class PuctExploration : public ExplorationPolicy {
 public:
  std::string_view GetName() const override { return "puct"; }

  bool UsesPolicyOrderEarlyExit() const override { return true; }

  ExplorationParentContext PrepareParent(
      const SearchParams& params, const Node* node, bool is_root,
      float draw_score, float visited_pol,
      float default_m_utility) const override {
    ExplorationParentContext ctx;
    ctx.is_root = is_root;
    ctx.draw_score = draw_score;
    ctx.default_m_utility = default_m_utility;
    ctx.parent_n = node->GetN();
    ctx.num_edges = std::max(1, static_cast<int>(node->GetNumEdges()));
    ctx.fpu = ComputeFpu(params, node, is_root, draw_score, visited_pol);
    ctx.cpuct = ComputeCpuct(params, node->GetN(), is_root);
    ctx.puct_mult =
        ctx.cpuct * static_cast<float>(
                        std::sqrt(std::max(node->GetChildrenVisits(), 1u)));
    return ctx;
  }

  float ScoreEdge(float prior, float util, int n_started,
                  const ExplorationParentContext& ctx) const override {
    return prior * ctx.puct_mult / (1 + n_started) + util;
  }

  void ScoreEdges(int count, const float* priors, const float* utils,
                  const int* n_started, const ExplorationParentContext& ctx,
                  float* out_scores) const override {
    const float mult = ctx.puct_mult;
    for (int i = 0; i < count; ++i) {
      out_scores[i] = priors[i] * mult / (1 + n_started[i]) + utils[i];
    }
  }

  int EstimatedVisitsToChangeBest(
      float prior, float util, int n_started, float second_best,
      const ExplorationParentContext& ctx) const override {
    if (util >= second_best) return std::numeric_limits<int>::max();
    const auto n1 = n_started + 1;
    return static_cast<int>(
        std::max(1.0f, std::min(prior * ctx.puct_mult / (second_best - util) -
                                    n1 + 1,
                                1e9f)));
  }
};

// PUCT with root breadth floor (PR #2522 V3a concept) and optional uniform
// policy decay at high visits (#1173/#2093). Prevents PUCT from starving
// low-prior tactical sacrifices at the root.
class PuctFloorExploration : public PuctExploration {
 public:
  static constexpr float kFloorBonus = 10.0f;

  PuctFloorExploration(int root_floor_visits, float policy_decay)
      : root_floor_visits_(std::max(0, root_floor_visits)),
        policy_decay_(std::clamp(policy_decay, 0.0f, 1.0f)) {}

  std::string_view GetName() const override { return "puct-floor"; }

  bool UsesPolicyOrderEarlyExit() const override {
    return root_floor_visits_ == 0 && policy_decay_ <= 0.0f;
  }

  float ScoreEdge(float prior, float util, int n_started,
                  const ExplorationParentContext& ctx) const override {
    const float eff_prior = EffectivePrior(prior, ctx);
    float score = eff_prior * ctx.puct_mult / (1 + n_started) + util;
    if (ctx.is_root && n_started < root_floor_visits_) {
      score += kFloorBonus;
    }
    return score;
  }

  void ScoreEdges(int count, const float* priors, const float* utils,
                  const int* n_started, const ExplorationParentContext& ctx,
                  float* out_scores) const override {
    const float mult = ctx.puct_mult;
    const float alpha = DecayAlpha(ctx);
    const float inv_k = 1.0f / static_cast<float>(std::max(1, ctx.num_edges));
    const bool apply_floor = ctx.is_root && root_floor_visits_ > 0;
    for (int i = 0; i < count; ++i) {
      const float eff_p =
          alpha > 0.0f ? (1.0f - alpha) * priors[i] + alpha * inv_k : priors[i];
      float s = eff_p * mult / (1 + n_started[i]) + utils[i];
      if (apply_floor && n_started[i] < root_floor_visits_) {
        s += kFloorBonus;
      }
      out_scores[i] = s;
    }
  }

  int EstimatedVisitsToChangeBest(
      float prior, float util, int n_started, float second_best,
      const ExplorationParentContext& ctx) const override {
    // Spread floor visits cleanly one at a time so multigather expands every
    // floored root move without dumping a full batch onto a single unvisited
    // sacrifice.
    if (ctx.is_root && n_started < root_floor_visits_) {
      return 1;
    }
    return PuctExploration::EstimatedVisitsToChangeBest(
        EffectivePrior(prior, ctx), util, n_started, second_best, ctx);
  }

 private:
  float DecayAlpha(const ExplorationParentContext& ctx) const {
    if (policy_decay_ <= 0.0f) return 0.0f;
    const float n = static_cast<float>(ctx.parent_n);
    return policy_decay_ * (n / (n + 100.0f));
  }

  float EffectivePrior(float prior, const ExplorationParentContext& ctx) const {
    const float alpha = DecayAlpha(ctx);
    if (alpha <= 0.0f) return prior;
    const float inv_k = 1.0f / static_cast<float>(std::max(1, ctx.num_edges));
    return (1.0f - alpha) * prior + alpha * inv_k;
  }

  int root_floor_visits_;
  float policy_decay_;
};

// Uncertainty-scaled Gumbel-Thompson exploration (#1734 comment 2): adds
// Gumbel(0, 1) noise scaled by prior/visit uncertainty in ScoreEdges so a
// randomized exploration strategy works directly with multigather batches and
// can be paired with SoftMinimaxRecalculation (#4).
class GumbelThompsonExploration : public PuctExploration {
 public:
  explicit GumbelThompsonExploration(float gumbel_scale)
      : gumbel_scale_(std::max(0.0f, gumbel_scale)) {}

  std::string_view GetName() const override { return "gumbel-thompson"; }

  bool UsesPolicyOrderEarlyExit() const override {
    return gumbel_scale_ <= 0.0f;
  }

  void ScoreEdges(int count, const float* priors, const float* utils,
                  const int* n_started, const ExplorationParentContext& ctx,
                  float* out_scores) const override {
    const float mult = ctx.puct_mult;
    if (gumbel_scale_ <= 0.0f) {
      PuctExploration::ScoreEdges(count, priors, utils, n_started, ctx,
                                  out_scores);
      return;
    }
    auto& rng = Random::Get();
    for (int i = 0; i < count; ++i) {
      const float u = std::clamp(rng.GetFloat(1.0f), 1e-6f, 1.0f - 1e-6f);
      const float gumbel = -std::log(-std::log(u));
      const float sigma =
          gumbel_scale_ / std::sqrt(static_cast<float>(1 + n_started[i]));
      out_scores[i] =
          priors[i] * mult / (1 + n_started[i]) + utils[i] + sigma * gumbel;
    }
  }

  int EstimatedVisitsToChangeBest(
      float prior, float util, int n_started, float second_best,
      const ExplorationParentContext& ctx) const override {
    if (gumbel_scale_ <= 0.0f) {
      return PuctExploration::EstimatedVisitsToChangeBest(
          prior, util, n_started, second_best, ctx);
    }
    // Cap batch step modestly so stochastic draws can redistribute within a
    // minibatch without overshooting a noisy sample.
    const int puct_est = PuctExploration::EstimatedVisitsToChangeBest(
        prior, util, n_started, second_best, ctx);
    return std::min(puct_est, 4);
  }

 private:
  float gumbel_scale_;
};

inline std::unique_ptr<ExplorationPolicy> MakeExplorationPolicy(
    const std::string& name, int root_floor_visits = 16,
    float policy_decay = 0.0f, float gumbel_scale = 0.15f) {
  if (name == "puct") return std::make_unique<PuctExploration>();
  if (name == "puct-floor") {
    return std::make_unique<PuctFloorExploration>(root_floor_visits,
                                                  policy_decay);
  }
  if (name == "gumbel-thompson") {
    return std::make_unique<GumbelThompsonExploration>(gumbel_scale);
  }
  throw Exception("Unknown modular exploration policy: " + name);
}

}  // namespace modular
}  // namespace lczero
