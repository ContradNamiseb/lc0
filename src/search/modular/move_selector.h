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
#include <cassert>
#include <cmath>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "search/modular/bounds.h"
#include "search/modular/node.h"
#include "utils/exception.h"
#include "utils/random.h"

namespace lczero {
namespace modular {

// Abstraction #1 from issue #1734: ordering children and selecting the move
// to play at the root.
class MoveSelector {
 public:
  virtual ~MoveSelector() = default;

  virtual std::string_view GetName() const = 0;

  // Whether non-terminal root ordering is monotonic in visit count N (required
  // for visit-difference smart pruning and visit-gated current_best_edge_
  // updates).
  virtual bool OrdersByVisitCount() const { return false; }

  // Optional custom smart-pruning overtake gap (in remaining playouts) for
  // selectors that do not order strictly by visits (e.g., LCB). Returns
  // std::nullopt to disable smart pruning for this selector, or the minimum
  // remaining playouts below which no other move can plausibly overtake the
  // current best move. Not consulted when OrdersByVisitCount() is true.
  virtual std::optional<uint64_t> SmartPruningOvertakeGap(
      Node* /*root*/, float /*draw_score*/,
      const MoveList& /*root_move_filter*/) const {
    return std::nullopt;
  }

  // Returns up to @count ordered child edges of @parent. Used for live PV,
  // verbosemovestats, ponder move selection, and best-child queries.
  virtual std::vector<EdgeAndNode> OrderChildren(
      Node* parent, int count, bool is_root, float draw_score,
      const MoveList& root_move_filter) const = 0;

  // Final root-move ordering (used at search end and GetBestEval). When
  // @prefer_soft_tb_wins is true and at least one allowed root edge has exact
  // winning bounds, prefers:
  //   Tier 2: verified EndOfGame winning terminals (shortest M first)
  //   Tier 1: proven soft/TB wins (shortest backed-up M when N >= 2, then
  //           visits, Q, prior)
  //   Tier 0: non-winning fallback (non-terminal > TB loss > terminal loss).
  virtual std::vector<EdgeAndNode> OrderFinalRootChildren(
      Node* root, int count, float draw_score,
      const MoveList& root_move_filter, bool prefer_soft_tb_wins) const {
    if (!prefer_soft_tb_wins) {
      return OrderChildren(root, count, /*is_root=*/true, draw_score,
                           root_move_filter);
    }
    if (root->GetN() == 0) return {};
    std::vector<EdgeAndNode> edges;
    bool has_proven_win = false;
    for (auto& edge : root->Edges()) {
      if (!PassesRootFilter(edge, /*is_root=*/true, root_move_filter)) continue;
      if (IsProvenRootWin(edge)) has_proven_win = true;
      edges.push_back(edge);
    }
    if (!has_proven_win) {
      return OrderChildren(root, count, /*is_root=*/true, draw_score,
                           root_move_filter);
    }
    const auto middle = (static_cast<int>(edges.size()) > count)
                            ? edges.begin() + count
                            : edges.end();
    std::partial_sort(
        edges.begin(), middle, edges.end(),
        [draw_score](const EdgeAndNode& a, const EdgeAndNode& b) {
          auto FinalTier = [](const EdgeAndNode& edge) {
            if (!IsProvenRootWin(edge)) return 0;
            return (edge.IsTerminal() && !edge.IsTbTerminal()) ? 2 : 1;
          };
          const int a_tier = FinalTier(a);
          const int b_tier = FinalTier(b);
          if (a_tier != b_tier) return a_tier > b_tier;

          if (a_tier == 2) {
            if (a.GetM(0.0f) != b.GetM(0.0f)) {
              return a.GetM(0.0f) < b.GetM(0.0f);
            }
          }
          if (a_tier >= 1) {
            if (a_tier == 1) {
              const bool a_ready = IsFinalSoftMReady(a);
              const bool b_ready = IsFinalSoftMReady(b);
              if (a_ready != b_ready) return a_ready;
              if (a_ready && a.GetM(0.0f) != b.GetM(0.0f)) {
                return a.GetM(0.0f) < b.GetM(0.0f);
              }
            }
            if (a.GetN() != b.GetN()) return a.GetN() > b.GetN();
            const float a_q = a.GetQ(0.0f, draw_score);
            const float b_q = b.GetQ(0.0f, draw_score);
            if (a_q != b_q) return a_q > b_q;
            return a.GetP() > b.GetP();
          }

          enum FallbackRank {
            kFallbackTerminalLoss,
            kFallbackTablebaseLoss,
            kFallbackNonTerminal,
          };
          auto GetFallbackRank = [](const EdgeAndNode& edge) {
            const auto wl = edge.GetWL(0.0f);
            if (edge.GetN() == 0 || !edge.IsTerminal() || !wl) {
              return kFallbackNonTerminal;
            }
            return edge.IsTbTerminal() ? kFallbackTablebaseLoss
                                       : kFallbackTerminalLoss;
          };
          const auto a_rank = GetFallbackRank(a);
          const auto b_rank = GetFallbackRank(b);
          if (a_rank != b_rank) return a_rank > b_rank;
          if (a_rank == kFallbackNonTerminal) {
            if (a.GetN() != b.GetN()) return a.GetN() > b.GetN();
            const float a_q = a.GetQ(0.0f, draw_score);
            const float b_q = b.GetQ(0.0f, draw_score);
            if (a_q != b_q) return a_q > b_q;
            return a.GetP() > b.GetP();
          }
          return a.GetM(0.0f) > b.GetM(0.0f);
        });
    if (count < static_cast<int>(edges.size())) {
      edges.resize(count);
    }
    return edges;
  }

  // Selects a single root move to play, respecting @temperature,
  // @root_move_filter, and @prefer_soft_tb_wins.
  virtual EdgeAndNode SelectRootMove(
      Node* root, float temperature, float fpu, float draw_score,
      float visit_offset, float winpct_cutoff,
      const MoveList& root_move_filter,
      bool prefer_soft_tb_wins = false) const = 0;

 protected:
  enum EdgeRank {
    kTerminalLoss,
    kTablebaseLoss,
    kNonTerminal,  // Non-terminal or terminal draw.
    kTablebaseWin,
    kTerminalWin,
  };

  static bool PassesRootFilter(const EdgeAndNode& edge, bool is_root,
                               const MoveList& root_move_filter) {
    if (!is_root || root_move_filter.empty()) return true;
    return std::find(root_move_filter.begin(), root_move_filter.end(),
                     edge.GetMove()) != root_move_filter.end();
  }

  static EdgeRank GetEdgeRank(const EdgeAndNode& edge) {
    const auto wl = edge.GetWL(0.0f);
    // Not safe to access IsTerminal if GetN is 0.
    if (edge.GetN() == 0 || !edge.IsTerminal() || !wl) {
      return kNonTerminal;
    }
    if (edge.IsTbTerminal()) {
      return wl < 0.0f ? kTablebaseLoss : kTablebaseWin;
    }
    return wl < 0.0f ? kTerminalLoss : kTerminalWin;
  }

  // Compares terminal rank and terminal draws. Returns > 0 if a is preferred,
  // < 0 if b is preferred, or 0 if both are regular non-terminal edges.
  static int CompareTerminalState(const EdgeAndNode& a, const EdgeAndNode& b) {
    const auto a_rank = GetEdgeRank(a);
    const auto b_rank = GetEdgeRank(b);
    if (a_rank != b_rank) return a_rank > b_rank ? 1 : -1;

    // Both are terminal draws.
    if (a_rank == kNonTerminal && a.GetN() != 0 && b.GetN() != 0 &&
        a.IsTerminal() && b.IsTerminal()) {
      if (a.IsTbTerminal() != b.IsTbTerminal()) {
        // Prefer non-tablebase draws.
        return a.IsTbTerminal() < b.IsTbTerminal() ? 1 : -1;
      }
      const float a_m = a.GetM(0.0f);
      const float b_m = b.GetM(0.0f);
      if (a_m != b_m) return a_m < b_m ? 1 : -1;
      return 0;
    }

    if (a_rank > kNonTerminal) {
      // Winning: prefer shorter win.
      const float a_m = a.GetM(0.0f);
      const float b_m = b.GetM(0.0f);
      if (a_m != b_m) return a_m < b_m ? 1 : -1;
      return 0;
    }
    if (a_rank < kNonTerminal) {
      // Losing: prefer longer loss.
      const float a_m = a.GetM(0.0f);
      const float b_m = b.GetM(0.0f);
      if (a_m != b_m) return a_m > b_m ? 1 : -1;
      return 0;
    }
    return 0;
  }

  static std::vector<EdgeAndNode> CollectFilteredEdges(
      Node* parent, bool is_root, const MoveList& root_move_filter) {
    std::vector<EdgeAndNode> edges;
    for (auto& edge : parent->Edges()) {
      if (!PassesRootFilter(edge, is_root, root_move_filter)) continue;
      edges.push_back(edge);
    }
    return edges;
  }

  EdgeAndNode SelectWithTemperature(
      Node* root, float temperature, float fpu, float draw_score,
      float visit_offset, float winpct_cutoff,
      const MoveList& root_move_filter, bool prefer_soft_tb_wins) const {
    std::vector<float> cumulative_sums;
    float sum = 0.0f;
    float max_n = 0.0f;
    float max_eval = -1.0f;

    bool has_proven_win = false;
    if (prefer_soft_tb_wins) {
      for (auto& edge : root->Edges()) {
        if (!PassesRootFilter(edge, /*is_root=*/true, root_move_filter)) {
          continue;
        }
        if (IsProvenRootWin(edge)) has_proven_win = true;
      }
    }

    for (auto& edge : root->Edges()) {
      if (!PassesRootFilter(edge, /*is_root=*/true, root_move_filter)) continue;
      if (has_proven_win && !IsProvenRootWin(edge)) continue;
      if (edge.GetN() + visit_offset > max_n) {
        max_n = edge.GetN() + visit_offset;
        max_eval = edge.GetQ(fpu, draw_score);
      }
    }

    const float min_eval = max_eval - winpct_cutoff / 50.0f;
    for (auto& edge : root->Edges()) {
      if (!PassesRootFilter(edge, /*is_root=*/true, root_move_filter)) continue;
      if (has_proven_win && !IsProvenRootWin(edge)) continue;
      if (edge.GetQ(fpu, draw_score) < min_eval) continue;
      sum += std::pow(
          std::max(0.0f,
                   (max_n <= 0.0f
                        ? edge.GetP()
                        : ((static_cast<float>(edge.GetN()) + visit_offset) /
                           max_n))),
          1.0f / temperature);
      cumulative_sums.push_back(sum);
    }
    if (cumulative_sums.empty() || sum <= 0.0f) {
      // Matches TempVisitOffset contract: if no moves can be picked with
      // temperature, fall back to deterministic ordering.
      auto fallback = OrderFinalRootChildren(
          root, 1, draw_score, root_move_filter, prefer_soft_tb_wins);
      return fallback.empty() ? EdgeAndNode() : fallback.front();
    }

    const float toss = Random::Get().GetFloat(cumulative_sums.back());
    int idx = static_cast<int>(
        std::lower_bound(cumulative_sums.begin(), cumulative_sums.end(), toss) -
        cumulative_sums.begin());

    for (auto& edge : root->Edges()) {
      if (!PassesRootFilter(edge, /*is_root=*/true, root_move_filter)) continue;
      if (has_proven_win && !IsProvenRootWin(edge)) continue;
      if (edge.GetQ(fpu, draw_score) < min_eval) continue;
      if (idx-- == 0) return edge;
    }
    assert(false);
    return {};
  }
};

// Default strategy: terminal rank, then most visits, then highest Q, then
// highest prior.
class VisitsMoveSelector : public MoveSelector {
 public:
  std::string_view GetName() const override { return "visits"; }
  bool OrdersByVisitCount() const override { return true; }

  std::vector<EdgeAndNode> OrderChildren(
      Node* parent, int count, bool is_root, float draw_score,
      const MoveList& root_move_filter) const override {
    if (parent->GetN() == 0) return {};
    std::vector<EdgeAndNode> edges =
        CollectFilteredEdges(parent, is_root, root_move_filter);
    const auto middle = (static_cast<int>(edges.size()) > count)
                            ? edges.begin() + count
                            : edges.end();
    std::partial_sort(
        edges.begin(), middle, edges.end(),
        [draw_score](const auto& a, const auto& b) {
          const auto a_rank = GetEdgeRank(a);
          const auto b_rank = GetEdgeRank(b);
          const bool both_non_terminal =
              (a_rank == kNonTerminal && b_rank == kNonTerminal &&
               !(a.GetN() != 0 && b.GetN() != 0 && a.IsTerminal() &&
                 b.IsTerminal()));
          if (!both_non_terminal) {
            return CompareTerminalState(a, b) > 0;
          }
          if (a.GetN() != b.GetN()) return a.GetN() > b.GetN();
          const float a_q = a.GetQ(0.0f, draw_score);
          const float b_q = b.GetQ(0.0f, draw_score);
          if (a_q != b_q) return a_q > b_q;
          return a.GetP() > b.GetP();
        });
    if (count < static_cast<int>(edges.size())) {
      edges.resize(count);
    }
    return edges;
  }

  EdgeAndNode SelectRootMove(Node* root, float temperature, float fpu,
                             float draw_score, float visit_offset,
                             float winpct_cutoff,
                             const MoveList& root_move_filter,
                             bool prefer_soft_tb_wins = false) const override {
    if (temperature > 0.0f) {
      return SelectWithTemperature(root, temperature, fpu, draw_score,
                                   visit_offset, winpct_cutoff,
                                   root_move_filter, prefer_soft_tb_wins);
    }
    auto res = OrderFinalRootChildren(root, 1, draw_score, root_move_filter,
                                      prefer_soft_tb_wins);
    return res.empty() ? EdgeAndNode() : res.front();
  }
};

// Lower-confidence-bound ordering for non-terminal edges:
// score = Q - z / sqrt(N) for visited edges (unvisited edges fall back behind
// visited ones ordered by prior).
class LcbMoveSelector : public MoveSelector {
 public:
  explicit LcbMoveSelector(float z) : z_(z) {}

  std::string_view GetName() const override { return "lcb"; }

  std::vector<EdgeAndNode> OrderChildren(
      Node* parent, int count, bool is_root, float draw_score,
      const MoveList& root_move_filter) const override {
    if (parent->GetN() == 0 || count <= 0) return {};
    const float z = z_;
    if (count == 1) {
      // Zero-allocation single-pass fast path for GetBestChildNoTemperature.
      EdgeAndNode best;
      bool has_best = false;
      float best_lcb = std::numeric_limits<float>::lowest();
      for (auto& edge : parent->Edges()) {
        if (!PassesRootFilter(edge, is_root, root_move_filter)) continue;
        const uint32_t n = edge.GetN();
        const float lcb =
            n > 0 ? edge.GetQ(0.0f, draw_score) -
                        z / std::sqrt(static_cast<float>(n))
                  : std::numeric_limits<float>::lowest();
        if (!has_best) {
          best = edge;
          best_lcb = lcb;
          has_best = true;
          continue;
        }
        const auto a_rank = GetEdgeRank(edge);
        const auto b_rank = GetEdgeRank(best);
        const bool both_non_terminal =
            (a_rank == kNonTerminal && b_rank == kNonTerminal &&
             !(n != 0 && best.GetN() != 0 && edge.IsTerminal() &&
               best.IsTerminal()));
        bool better = false;
        if (!both_non_terminal) {
          better = CompareTerminalState(edge, best) > 0;
        } else {
          const bool a_visited = n > 0;
          const bool b_visited = best.GetN() > 0;
          if (a_visited != b_visited) {
            better = a_visited;
          } else if (!a_visited) {
            better = edge.GetP() > best.GetP();
          } else if (lcb != best_lcb) {
            better = lcb > best_lcb;
          } else if (n != best.GetN()) {
            better = n > best.GetN();
          } else {
            better = edge.GetP() > best.GetP();
          }
        }
        if (better) {
          best = edge;
          best_lcb = lcb;
        }
      }
      if (!has_best) return {};
      return {best};
    }

    std::vector<EdgeAndNode> edges =
        CollectFilteredEdges(parent, is_root, root_move_filter);
    const auto middle = (static_cast<int>(edges.size()) > count)
                            ? edges.begin() + count
                            : edges.end();
    std::partial_sort(
        edges.begin(), middle, edges.end(),
        [draw_score, z](const auto& a, const auto& b) {
          const auto a_rank = GetEdgeRank(a);
          const auto b_rank = GetEdgeRank(b);
          const bool both_non_terminal =
              (a_rank == kNonTerminal && b_rank == kNonTerminal &&
               !(a.GetN() != 0 && b.GetN() != 0 && a.IsTerminal() &&
                 b.IsTerminal()));
          if (!both_non_terminal) {
            return CompareTerminalState(a, b) > 0;
          }
          const bool a_visited = a.GetN() > 0;
          const bool b_visited = b.GetN() > 0;
          if (a_visited != b_visited) return a_visited;
          if (!a_visited) return a.GetP() > b.GetP();
          const float a_lcb =
              a.GetQ(0.0f, draw_score) -
              z / std::sqrt(static_cast<float>(a.GetN()));
          const float b_lcb =
              b.GetQ(0.0f, draw_score) -
              z / std::sqrt(static_cast<float>(b.GetN()));
          if (a_lcb != b_lcb) return a_lcb > b_lcb;
          if (a.GetN() != b.GetN()) return a.GetN() > b.GetN();
          return a.GetP() > b.GetP();
        });
    if (count < static_cast<int>(edges.size())) {
      edges.resize(count);
    }
    return edges;
  }

  std::optional<uint64_t> SmartPruningOvertakeGap(
      Node* root, float draw_score,
      const MoveList& root_move_filter) const override {
    if (!root || root->GetN() == 0 || !root->HasChildren()) return std::nullopt;
    auto best_vec =
        OrderChildren(root, 1, /*is_root=*/true, draw_score, root_move_filter);
    if (best_vec.empty()) return std::nullopt;
    const EdgeAndNode& best = best_vec.front();
    const uint32_t best_n = best.GetN();
    if (best_n == 0) return std::nullopt;

    uint32_t largest_n = 0;
    uint32_t second_largest_n = 0;
    for (auto& edge : root->Edges()) {
      if (!PassesRootFilter(edge, /*is_root=*/true, root_move_filter)) continue;
      const uint32_t n = edge.GetN();
      if (n > largest_n) {
        second_largest_n = largest_n;
        largest_n = n;
      } else if (n > second_largest_n) {
        second_largest_n = n;
      }
    }
    // Never smart-prune while a lower-visit move leads LCB (active flip).
    if (best_n < largest_n) return std::nullopt;

    uint64_t gap = static_cast<uint64_t>(largest_n - second_largest_n);
    const double best_lcb =
        static_cast<double>(best.GetQ(0.0f, draw_score)) -
        static_cast<double>(z_) / std::sqrt(static_cast<double>(best_n));

    for (auto& edge : root->Edges()) {
      if (!PassesRootFilter(edge, /*is_root=*/true, root_move_filter)) continue;
      if (edge == best) continue;
      const uint32_t n = edge.GetN();
      if (n == 0) continue;
      if (edge.IsTerminal() && edge.GetWL(0.0f) < 0.0f) continue;
      const double q = static_cast<double>(edge.GetQ(0.0f, draw_score));
      if (q > best_lcb) {
        // Minimum additional visits needed for @edge to reach best_lcb if its
        // current mean Q holds: q - z / sqrt(n + extra) >= best_lcb.
        const double diff = q - best_lcb;
        const double needed_total =
            (static_cast<double>(z_) / diff) * (static_cast<double>(z_) / diff);
        const uint64_t needed_extra =
            needed_total <= static_cast<double>(n)
                ? 0ULL
                : static_cast<uint64_t>(std::ceil(
                      std::min(needed_total - static_cast<double>(n), 1e15)));
        gap = std::min(gap, needed_extra);
      }
    }
    return gap;
  }

  EdgeAndNode SelectRootMove(Node* root, float temperature, float fpu,
                             float draw_score, float visit_offset,
                             float winpct_cutoff,
                             const MoveList& root_move_filter,
                             bool prefer_soft_tb_wins = false) const override {
    if (temperature > 0.0f) {
      return SelectWithTemperature(root, temperature, fpu, draw_score,
                                   visit_offset, winpct_cutoff,
                                   root_move_filter, prefer_soft_tb_wins);
    }
    auto res = OrderFinalRootChildren(root, 1, draw_score, root_move_filter,
                                      prefer_soft_tb_wins);
    return res.empty() ? EdgeAndNode() : res.front();
  }

 private:
  float z_;
};

// Issue #1732 / #1734 policy-weighted root move sampling. Moves below
// @min_prob are excluded; if all filtered moves fall below @min_prob, falls
// back to the highest-prior legal move passing @root_move_filter.
class PolicySamplingMoveSelector : public VisitsMoveSelector {
 public:
  explicit PolicySamplingMoveSelector(float min_prob) : min_prob_(min_prob) {}

  std::string_view GetName() const override { return "policy"; }
  bool OrdersByVisitCount() const override { return false; }

  EdgeAndNode SelectRootMove(
      Node* root, float /*temperature*/, float /*fpu*/, float /*draw_score*/,
      float /*visit_offset*/, float /*winpct_cutoff*/,
      const MoveList& root_move_filter,
      bool /*prefer_soft_tb_wins*/ = false) const override {
    std::vector<EdgeAndNode> candidates;
    float sum = 0.0f;
    EdgeAndNode fallback;
    float best_p = -1.0f;

    for (auto& edge : root->Edges()) {
      if (!PassesRootFilter(edge, /*is_root=*/true, root_move_filter)) continue;
      const float p = edge.GetP();
      if (p > best_p) {
        best_p = p;
        fallback = edge;
      }
      if (p >= min_prob_ && p > 0.0f) {
        candidates.push_back(edge);
        sum += p;
      }
    }

    if (candidates.empty() || sum <= 0.0f) return fallback;

    float toss = Random::Get().GetFloat(sum);
    for (const auto& edge : candidates) {
      toss -= edge.GetP();
      if (toss <= 0.0f) return edge;
    }
    return candidates.back();
  }

 private:
  float min_prob_;
};

inline std::unique_ptr<MoveSelector> MakeMoveSelector(
    const std::string& name, float lcb_z, float policy_min_prob) {
  if (name == "visits") return std::make_unique<VisitsMoveSelector>();
  if (name == "lcb") return std::make_unique<LcbMoveSelector>(lcb_z);
  if (name == "policy") {
    return std::make_unique<PolicySamplingMoveSelector>(policy_min_prob);
  }
  throw Exception("Unknown modular move selector: " + name);
}

}  // namespace modular
}  // namespace lczero
