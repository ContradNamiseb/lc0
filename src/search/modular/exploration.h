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

#include "search/modular/bounds.h"
#include "search/modular/node.h"
#include "search/modular/params.h"
#include "utils/exception.h"
#include "utils/fastmath.h"

namespace lczero {
namespace modular {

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
  // Bound-aware steering metadata populated by PuctBoundAwareExploration.
  bool has_proven_soft_win = false;
  bool has_leader = false;
  bool expand_soft_children = false;
  uint32_t effective_root_floor_visits = 0;
  Move leader_move;
};

struct BoundAwareExplorationConfig {
  float tb_tier_bonus = 0.10f;
  uint32_t tb_novelty_visits = 8;
  uint32_t root_floor_visits = 256;
  uint32_t deep_floor_visits = 1;
  uint32_t prove_first_cap_visits = 2000;
  float leader_commit_bonus = 1.0f;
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

  // Per-parent override allowing strategies like puct-bound-aware to keep
  // policy-order early exit on ordinary interior nodes while scanning all
  // moves at root or exact-soft-bounded parents.
  virtual bool UsesPolicyOrderEarlyExitForParent(
      const ExplorationParentContext& /*ctx*/) const {
    return UsesPolicyOrderEarlyExit();
  }

  // Whether PickNodesToExtendTask must copy/scan all edges of @node instead of
  // capping to node->GetNStarted() + cur_limit + 2.
  virtual bool NeedsFullEdgeScan(const Node* /*node*/, bool /*is_root*/) const {
    return !UsesPolicyOrderEarlyExit();
  }

  // Fast flag allowing PickNodesToExtendTask to skip per-edge dynamic hooks
  // completely for standard policies.
  virtual bool UsesBoundAwareHooks() const { return false; }

  virtual ExplorationParentContext PrepareParent(
      const SearchParams& params, const Node* node, bool is_root,
      float draw_score, float visited_pol, float default_m_utility,
      const MoveList* root_move_filter = nullptr,
      bool allow_bound_root_floor = true) const = 0;

  virtual float DefaultUtility(const ExplorationParentContext& ctx) const {
    return ctx.fpu + ctx.default_m_utility;
  }

  // Optional utility bonus added to visited children (e.g., exact soft TB
  // tier bonus). Also consulted by PrefetchIntoCache when active.
  virtual float ChildUtilityBonus(const Node* /*child*/,
                                  bool /*is_root*/) const {
    return 0.0f;
  }

  // Optional per-edge skip predicate evaluated inside the selection loop
  // (e.g., prove-first cap on unproven root moves).
  virtual bool ShouldSkipEdge(const EdgeAndNode& /*edge*/, int /*n_started*/,
                              const ExplorationParentContext& /*ctx*/) const {
    return false;
  }

  // Optional sustained score bonus that remains constant as @n_started grows
  // within a multigather batch (e.g., leader commit). Included in
  // best_without_u so EstimatedVisitsToChangeBest can jump in a single step.
  virtual float SustainedEdgeBonus(
      const EdgeAndNode& /*edge*/,
      const ExplorationParentContext& /*ctx*/) const {
    return 0.0f;
  }

  // Optional transient dynamic score bonus evaluated inside the selection loop
  // using live @n_started vs completed GetN() (e.g., deep floor, collision-free
  // root breadth floor).
  virtual float DynamicEdgeBonus(
      const EdgeAndNode& /*edge*/, int /*n_started*/,
      const ExplorationParentContext& /*ctx*/) const {
    return 0.0f;
  }

  // Whether @edge is exempt from the root smart-pruning catch-up guard
  // (e.g., the soft-win leader commit move).
  virtual bool IsCatchUpExempt(const EdgeAndNode& /*edge*/,
                               const ExplorationParentContext& /*ctx*/) const {
    return false;
  }

  virtual float ScoreEdge(float prior, float util, int n_started,
                          const ExplorationParentContext& ctx) const = 0;

  // Batched edge scoring (1 virtual call per parent instead of 1 per edge).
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

// Default strategy: standard PUCT and multigather jump math.
class PuctExploration : public ExplorationPolicy {
 public:
  std::string_view GetName() const override { return "puct"; }

  bool UsesPolicyOrderEarlyExit() const override { return true; }

  ExplorationParentContext PrepareParent(
      const SearchParams& params, const Node* node, bool is_root,
      float draw_score, float visited_pol, float default_m_utility,
      const MoveList* /*root_move_filter*/ = nullptr,
      bool /*allow_bound_root_floor*/ = true) const override {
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

// PUCT with root breadth floor and optional uniform policy decay at high
// visits. Prevents PUCT from starving low-prior tactical sacrifices at root.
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

  bool UsesPolicyOrderEarlyExitForParent(
      const ExplorationParentContext& ctx) const override {
    if (policy_decay_ > 0.0f) return false;
    return !ctx.is_root || root_floor_visits_ == 0;
  }

  bool NeedsFullEdgeScan(const Node* /*node*/, bool is_root) const override {
    return policy_decay_ > 0.0f || (is_root && root_floor_visits_ > 0);
  }

  bool UsesBoundAwareHooks() const override { return root_floor_visits_ > 0; }

  float ScoreEdge(float prior, float util, int n_started,
                  const ExplorationParentContext& ctx) const override {
    const float eff_prior = EffectivePrior(prior, ctx);
    return eff_prior * ctx.puct_mult / (1 + n_started) + util;
  }

  void ScoreEdges(int count, const float* priors, const float* utils,
                  const int* n_started, const ExplorationParentContext& ctx,
                  float* out_scores) const override {
    const float mult = ctx.puct_mult;
    const float alpha = DecayAlpha(ctx);
    const float inv_k = 1.0f / static_cast<float>(std::max(1, ctx.num_edges));
    for (int i = 0; i < count; ++i) {
      const float eff_p =
          alpha > 0.0f ? (1.0f - alpha) * priors[i] + alpha * inv_k : priors[i];
      out_scores[i] = eff_p * mult / (1 + n_started[i]) + utils[i];
    }
  }

  float DynamicEdgeBonus(const EdgeAndNode& edge, int n_started,
                         const ExplorationParentContext& ctx) const override {
    if (ctx.is_root && root_floor_visits_ > 0) {
      const uint32_t completed_n = edge.GetN();
      if (completed_n < static_cast<uint32_t>(root_floor_visits_) &&
          n_started == static_cast<int>(completed_n)) {
        return kFloorBonus;
      }
    }
    return 0.0f;
  }

  int EstimatedVisitsToChangeBest(
      float prior, float util, int n_started, float second_best,
      const ExplorationParentContext& ctx) const override {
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

// Phase 4 (PR #2522: 94e518df + 16293d31): bound-aware PUCT steering for
// Syzygy soft-bounded search trees:
// - Tier bonus (+0.10 / -0.10) for exact soft-bounded edges, sustained at root
//   and gated by a below-root novelty limit (8 visits) so deep steering
//   releases once bounds propagate.
// - Collision-free root breadth floor (256 completed visits) and 1-visit deep
//   floor under exact soft-bounded parents so sacrifices and zero-policy
//   mating replies expand.
// - Prove-first visit cap (2000 visits) on unproven root moves once any root
//   move proves an exact soft win.
// - Leader commit (+1.0 bonus and root catch-up exemption) on the shortest-M
//   mature soft-proven root win.
class PuctBoundAwareExploration : public PuctExploration {
 public:
  static constexpr float kFloorBonus = 10.0f;

  explicit PuctBoundAwareExploration(BoundAwareExplorationConfig config = {})
      : config_(config) {}

  std::string_view GetName() const override { return "puct-bound-aware"; }

  bool UsesPolicyOrderEarlyExit() const override { return false; }

  bool UsesPolicyOrderEarlyExitForParent(
      const ExplorationParentContext& ctx) const override {
    // At root (breadth floor / prove-first cap / leader commit) or exact soft
    // parents (deep floor), scan all edges; at ordinary interior nodes keep
    // fast policy-order early exit.
    return !ctx.is_root && !ctx.expand_soft_children;
  }

  bool NeedsFullEdgeScan(const Node* node, bool is_root) const override {
    return is_root || (config_.deep_floor_visits > 0 && IsExactSoftTbNode(node));
  }

  bool UsesBoundAwareHooks() const override { return true; }

  ExplorationParentContext PrepareParent(
      const SearchParams& params, const Node* node, bool is_root,
      float draw_score, float visited_pol, float default_m_utility,
      const MoveList* root_move_filter = nullptr,
      bool allow_bound_root_floor = true) const override {
    ExplorationParentContext ctx = PuctExploration::PrepareParent(
        params, node, is_root, draw_score, visited_pol, default_m_utility,
        root_move_filter, allow_bound_root_floor);
    ctx.expand_soft_children =
        config_.deep_floor_visits > 0 && IsExactSoftTbNode(node);

    if (is_root) {
      if (allow_bound_root_floor && config_.root_floor_visits > 0) {
        // Reserve at least half of root playouts for PUCT best-line deepening
        // in low-budget searches while reaching full root_floor_visits on
        // deeper searches.
        const uint32_t budget_cap = std::max<uint32_t>(
            1u, ctx.parent_n / (2u * static_cast<uint32_t>(ctx.num_edges)));
        ctx.effective_root_floor_visits =
            std::min(config_.root_floor_visits, budget_cap);
      }
      float best_m = std::numeric_limits<float>::infinity();
      for (const auto& edge : node->Edges()) {
        if (root_move_filter != nullptr && !root_move_filter->empty() &&
            std::find(root_move_filter->begin(), root_move_filter->end(),
                      edge.GetMove()) == root_move_filter->end()) {
          continue;
        }
        if (!IsSoftTbProvenWin(edge)) continue;
        ctx.has_proven_soft_win = true;
        if (IsFinalSoftMReady(edge) && edge.GetM(0.0f) < best_m) {
          best_m = edge.GetM(0.0f);
          ctx.leader_move = edge.GetMove();
          ctx.has_leader = true;
        }
      }
    }
    return ctx;
  }

  float ChildUtilityBonus(const Node* child, bool is_root) const override {
    if (config_.tb_tier_bonus <= 0.0f || child == nullptr ||
        child->GetN() == 0 || child->IsTerminal()) {
      return 0.0f;
    }
    if (!is_root && config_.tb_novelty_visits > 0 &&
        child->GetN() >= config_.tb_novelty_visits) {
      return 0.0f;
    }
    const auto [lower, upper] = child->GetBounds();
    if (lower != upper || lower == GameResult::DRAW) return 0.0f;
    return lower == GameResult::WHITE_WON ? config_.tb_tier_bonus
                                          : -config_.tb_tier_bonus;
  }

  bool ShouldSkipEdge(const EdgeAndNode& edge, int n_started,
                      const ExplorationParentContext& ctx) const override {
    if (!ctx.is_root || !ctx.has_proven_soft_win ||
        config_.prove_first_cap_visits == 0) {
      return false;
    }
    if (IsSoftTbProvenWin(edge)) return false;
    const uint32_t completed_n = edge.GetN();
    return completed_n >= config_.prove_first_cap_visits &&
           n_started == static_cast<int>(completed_n);
  }

  float SustainedEdgeBonus(
      const EdgeAndNode& edge,
      const ExplorationParentContext& ctx) const override {
    if (ctx.is_root && ctx.has_leader && config_.leader_commit_bonus > 0.0f &&
        edge.GetMove() == ctx.leader_move) {
      return config_.leader_commit_bonus;
    }
    return 0.0f;
  }

  float DynamicEdgeBonus(const EdgeAndNode& edge, int n_started,
                         const ExplorationParentContext& ctx) const override {
    float bonus = 0.0f;
    const uint32_t completed_n = edge.GetN();
    if (ctx.expand_soft_children &&
        completed_n < config_.deep_floor_visits &&
        n_started == static_cast<int>(completed_n)) {
      bonus += kFloorBonus;
    }
    if (ctx.is_root && ctx.effective_root_floor_visits > 0 &&
        completed_n < ctx.effective_root_floor_visits &&
        n_started == static_cast<int>(completed_n)) {
      bonus += kFloorBonus;
    }
    return bonus;
  }

  bool IsCatchUpExempt(const EdgeAndNode& edge,
                       const ExplorationParentContext& ctx) const override {
    if (!ctx.is_root) return false;
    if (ctx.has_leader && edge.GetMove() == ctx.leader_move) return true;
    // Exempt all soft-proven wins (including immature N == 1 soft wins) so
    // smart-pruning catch-up never starves them or combines with ShouldSkipEdge
    // to skip every root edge.
    return IsSoftTbProvenWin(edge);
  }

  int EstimatedVisitsToChangeBest(
      float prior, float util, int n_started, float second_best,
      const ExplorationParentContext& ctx) const override {
    // Spread floor visits one at a time so multigather expands every floored
    // edge cleanly without dumping a batch into collisions on an unvisited
    // leaf.
    if (ctx.is_root && ctx.effective_root_floor_visits > 0 &&
        n_started < static_cast<int>(ctx.effective_root_floor_visits)) {
      return 1;
    }
    if (ctx.expand_soft_children &&
        n_started < static_cast<int>(config_.deep_floor_visits)) {
      return 1;
    }
    return PuctExploration::EstimatedVisitsToChangeBest(
        prior, util, n_started, second_best, ctx);
  }

 private:
  BoundAwareExplorationConfig config_;
};

inline std::unique_ptr<ExplorationPolicy> MakeExplorationPolicy(
    const std::string& name, int root_floor_visits = 16,
    float policy_decay = 0.0f, BoundAwareExplorationConfig bound_config = {}) {
  if (name == "puct") return std::make_unique<PuctExploration>();
  if (name == "puct-floor") {
    return std::make_unique<PuctFloorExploration>(root_floor_visits,
                                                  policy_decay);
  }
  if (name == "puct-bound-aware") {
    return std::make_unique<PuctBoundAwareExploration>(bound_config);
  }
  throw Exception("Unknown modular exploration policy: " + name);
}

}  // namespace modular
}  // namespace lczero
