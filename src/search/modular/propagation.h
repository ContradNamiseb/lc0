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
#include <limits>
#include <memory>
#include <string>
#include <string_view>

#include "search/modular/bounds.h"
#include "search/modular/node.h"
#include "utils/exception.h"

namespace lczero {
namespace modular {

// Abstraction #3 from issue #1734: propagating evaluation results and terminal
// delta adjustments along the root -> leaf path.
class PropagationPolicy {
 public:
  virtual ~PropagationPolicy() = default;

  virtual std::string_view GetName() const = 0;

  virtual void FinalizeScoreUpdate(Node* node, float v, float d, float m,
                                   int multivisit) const = 0;

  virtual void AdjustForTerminal(Node* node, float v_delta, float d_delta,
                                 float m_delta, int multivisit) const = 0;
};

// Default strategy: incremental subtree averaging.
class IncrementalAveragePropagation : public PropagationPolicy {
 public:
  std::string_view GetName() const override { return "average"; }

  void FinalizeScoreUpdate(Node* node, float v, float d, float m,
                           int multivisit) const override {
    node->FinalizeScoreUpdate(v, d, m, multivisit);
  }

  void AdjustForTerminal(Node* node, float v_delta, float d_delta,
                         float m_delta, int multivisit) const override {
    node->AdjustForTerminal(v_delta, d_delta, m_delta, multivisit);
  }
};

// Phase 1 (PR #2521: 807fd807 + 856fe980) & Phase 4 (PR #2522: 3a6b5548):
// Sets bounds / collapses @p to terminal from its children.
// - When @refine_terminal or @syzygy_soft_bounds is true:
//   * Ignores unvisited children (GetN() == 0) whose first visit is still in
//     ExtendNode on another thread so GetM(0.0f) == 0 cannot corrupt M.
//   * Picks the shortest EndOfGame winning child (falling back to shortest
//     Tablebase win) instead of short-circuiting on the triggering backup's m.
// - When @syzygy_soft_bounds is true:
//   * Only hard-collapses @p when proven by hard terminals (at least one hard
//     win child for a winning parent, or all-hard children for draw/loss).
//   * Otherwise propagates non-terminal soft bounds with 1-bit tb_bound_
//     provenance without widening tighter existing bounds (while still
//     accepting disjoint overrides such as path-local 3-fold draws).
inline bool MaybeSetBoundsModular(Node* p, float m, bool refine_terminal,
                                  bool syzygy_soft_bounds, int* n_to_fix,
                                  float* v_delta, float* d_delta,
                                  float* m_delta) {
  const bool use_unvisited_guard = refine_terminal || syzygy_soft_bounds;
  float losing_m = 0.0f;
  float best_eog_win_m = std::numeric_limits<float>::infinity();
  float best_tb_win_m = std::numeric_limits<float>::infinity();
  bool has_hard_eog_win = false;
  bool has_hard_tb_win = false;
  bool has_non_tb_win = false;
  bool has_non_tb_draw_or_win = false;
  bool all_hard = true;
  bool any_tb = false;
  bool prefer_tb = false;

  GameResult lower = GameResult::BLACK_WON;
  GameResult upper = GameResult::BLACK_WON;
  for (const auto& edge : p->Edges()) {
    if (use_unvisited_guard && edge.GetN() == 0) {
      upper = GameResult::WHITE_WON;
      all_hard = false;
      continue;
    }
    const auto [edge_lower, edge_upper] = edge.GetBounds();
    lower = std::max(edge_lower, lower);
    upper = std::max(edge_upper, upper);

    const bool is_hard = edge.IsTerminal();
    const bool is_tb =
        syzygy_soft_bounds ? edge.HasTbProvenance() : edge.IsTbTerminal();
    all_hard = all_hard && is_hard;
    any_tb = any_tb || is_tb;

    if (edge_lower >= GameResult::DRAW && !is_tb) {
      has_non_tb_draw_or_win = true;
    }
    if (edge_lower == GameResult::WHITE_WON) {
      if (!use_unvisited_guard) {
        if (!is_tb) {
          prefer_tb = false;
          break;
        }
      } else {
        if (!is_tb) has_non_tb_win = true;
        if (!syzygy_soft_bounds || is_hard) {
          if (!is_tb) {
            has_hard_eog_win = true;
            best_eog_win_m = std::min(best_eog_win_m, edge.GetM(m));
          } else {
            has_hard_tb_win = true;
            best_tb_win_m = std::min(best_tb_win_m, edge.GetM(m));
          }
        }
      }
    } else if (edge_upper == GameResult::BLACK_WON) {
      losing_m = std::max(losing_m, edge.GetM(0.0f));
    }
    prefer_tb = prefer_tb || is_tb;
  }

  if (lower == GameResult::BLACK_WON && upper == GameResult::WHITE_WON) {
    // If @p held a child-propagated (not directly TB-seeded) soft bound and
    // its children no longer support any bound (e.g. after a descendant GHI
    // 3-fold draw override), clear @p's stale bound and propagate upward.
    if (syzygy_soft_bounds && p->HasTightenedBounds() && !p->IsTbSeeded()) {
      p->ClearBounds();
      return true;
    }
    return false;
  }

  const bool hard_collapse =
      (lower == upper) &&
      (!syzygy_soft_bounds ||
       (upper == GameResult::WHITE_WON &&
        (has_hard_eog_win || has_hard_tb_win)) ||
       (upper != GameResult::WHITE_WON && all_hard));

  if (hard_collapse) {
    *n_to_fix = static_cast<int>(p->GetN());
    assert(*n_to_fix > 0);
    const float cur_v = p->GetWL();
    const float cur_d = p->GetD();
    const float cur_m = p->GetM();
    float terminal_m = m;
    bool terminal_is_tb = syzygy_soft_bounds ? any_tb : prefer_tb;
    if (use_unvisited_guard) {
      if (upper == GameResult::WHITE_WON) {
        terminal_is_tb = !has_hard_eog_win;
        terminal_m = has_hard_eog_win ? best_eog_win_m : best_tb_win_m;
      } else if (upper == GameResult::BLACK_WON) {
        terminal_m = std::max(losing_m, m);
      }
    } else if (upper == GameResult::BLACK_WON) {
      terminal_m = std::max(losing_m, m);
    }
    p->MakeTerminal(
        -upper, terminal_m + 1.0f,
        terminal_is_tb ? Node::Terminal::Tablebase : Node::Terminal::EndOfGame);
    *v_delta = -(p->GetWL() - cur_v);
    *d_delta = p->GetD() - cur_d;
    *m_delta = p->GetM() - cur_m;
    return true;
  }

  if (!syzygy_soft_bounds) {
    p->SetBounds(-upper, -lower);
    return true;
  }

  // Soft-bound propagation: either partial bounds or exact bounds backed only
  // by soft-bounded non-terminal children.
  const GameResult new_lower = -upper;
  const GameResult new_upper = -lower;
  bool bound_is_tb = any_tb;
  if (lower == GameResult::WHITE_WON) {
    bound_is_tb = !has_non_tb_win;
  } else if (lower == GameResult::DRAW && upper == GameResult::WHITE_WON) {
    bound_is_tb = !has_non_tb_draw_or_win;
  }

  const auto [old_lower, old_upper] = p->GetBounds();
  const bool old_tb = p->IsTbBound();
  const bool old_seeded = p->IsTbSeeded();
  if (old_seeded) {
    // Never widen a directly TB-seeded soft bound on @p when unvisited
    // children only prove a looser partial bound. Disjoint bounds (e.g. a
    // path-local 3-fold draw overriding a history-blind TB loss) are accepted.
    if (new_lower <= old_lower && new_upper >= old_upper) {
      if (new_lower < old_lower || new_upper > old_upper) return false;
      if (!old_tb || bound_is_tb) return false;
    }
  } else if (new_lower == old_lower && new_upper == old_upper &&
             bound_is_tb == old_tb) {
    return false;
  }

  p->SetBounds(new_lower, new_upper, bound_is_tb, /*tb_seeded=*/false);
  return true;
}

// Phase 1 (PR #2521: 807fd807 + 856fe980):
// Refines an already-terminal interior node's moves-left or upgrades
// Tablebase -> EndOfGame (never downgrading EndOfGame -> Tablebase) when a
// child proves a strictly better hard terminal outcome.
inline bool MaybeRefineTerminalModular(Node* p, int* n_to_fix, float* v_delta,
                                       float* d_delta, float* m_delta) {
  if (!p->HasChildren() || p->IsTwoFoldTerminal()) return false;

  const float cur_m = p->GetM();
  const bool cur_is_tb = p->IsTbTerminal();
  float new_m = cur_m;
  Node::Terminal new_type =
      cur_is_tb ? Node::Terminal::Tablebase : Node::Terminal::EndOfGame;
  GameResult result = GameResult::DRAW;

  if (p->GetWL() < 0.0f) {
    // Previous mover lost: p's mover has at least one proven winning child.
    bool has_eog_win = false;
    bool has_tb_win = false;
    float best_eog_m = std::numeric_limits<float>::infinity();
    float best_tb_m = std::numeric_limits<float>::infinity();
    for (const auto& edge : p->Edges()) {
      if (edge.GetN() == 0 || !edge.IsTerminal()) continue;
      if (edge.GetBounds().first != GameResult::WHITE_WON) continue;
      if (!edge.IsTbTerminal()) {
        has_eog_win = true;
        best_eog_m = std::min(best_eog_m, edge.GetM(0.0f));
      } else {
        has_tb_win = true;
        best_tb_m = std::min(best_tb_m, edge.GetM(0.0f));
      }
    }
    if (has_eog_win) {
      const float candidate_m = best_eog_m + 1.0f;
      if (!cur_is_tb && candidate_m >= cur_m) return false;
      new_m = candidate_m;
      new_type = Node::Terminal::EndOfGame;
      result = GameResult::BLACK_WON;
    } else if (has_tb_win && cur_is_tb) {
      const float candidate_m = best_tb_m + 1.0f;
      if (candidate_m >= cur_m) return false;
      new_m = candidate_m;
      new_type = Node::Terminal::Tablebase;
      result = GameResult::BLACK_WON;
    } else {
      return false;
    }
  } else if (p->GetWL() > 0.0f) {
    // Previous mover won: every child of p must be a proven loss for p's mover.
    float losing_m = 0.0f;
    bool prefer_tb = false;
    for (const auto& edge : p->Edges()) {
      if (edge.GetN() == 0 || !edge.IsTerminal() ||
          edge.GetBounds().second != GameResult::BLACK_WON) {
        return false;
      }
      losing_m = std::max(losing_m, edge.GetM(0.0f));
      prefer_tb = prefer_tb || edge.IsTbTerminal();
    }
    const float candidate_m = losing_m + 1.0f;
    const bool upgrade_to_eog = cur_is_tb && !prefer_tb;
    if (!upgrade_to_eog && candidate_m == cur_m) return false;
    new_m = candidate_m;
    new_type = (cur_is_tb && prefer_tb) ? Node::Terminal::Tablebase
                                        : Node::Terminal::EndOfGame;
    result = GameResult::WHITE_WON;
  } else {
    return false;
  }

  p->MakeTerminal(result, new_m, new_type);
  const float delta_m = p->GetM() - cur_m;
  if (delta_m != 0.0f) {
    *n_to_fix = static_cast<int>(p->GetN());
    assert(*n_to_fix > 0);
    *v_delta = 0.0f;
    *d_delta = 0.0f;
    *m_delta = delta_m;
  }
  return true;
}

inline std::unique_ptr<PropagationPolicy> MakePropagationPolicy(
    const std::string& name) {
  if (name == "average") {
    return std::make_unique<IncrementalAveragePropagation>();
  }
  throw Exception("Unknown modular propagation policy: " + name);
}

}  // namespace modular
}  // namespace lczero
