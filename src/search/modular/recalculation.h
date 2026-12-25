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

#include "search/modular/node.h"
#include "utils/exception.h"
#include "utils/fastmath.h"

namespace lczero {
namespace modular {

// Abstraction #4 from issue #1734: non-incremental recalculation of a node's
// value from its children (e.g., for soft minimax or Beta-MCTS hybrids).
// Note from #1734: non-incremental Q jumps generally interact poorly with PUCT
// and should be tested together with a matching ExplorationPolicy.
class RecalculationPolicy {
 public:
  virtual ~RecalculationPolicy() = default;

  virtual std::string_view GetName() const = 0;

  // Fast flag allowing SearchWorker to skip candidate tracking completely when
  // recalculation is disabled.
  virtual bool IsEnabled() const { return false; }

  // Returns true if @node should be recalculated after receiving @multivisit
  // newly finalized visits.
  virtual bool ShouldRecalculate(const Node* node, int multivisit) const = 0;

  // Recomputes @node's (WL, D, M) from its children using @draw_score from
  // @node's side-to-move perspective. When @is_root is true, policies that
  // apply softmax weighting should fall back to visit-weighted averaging so
  // root FPU reduction is not inflated (root has no parent reading its WL).
  virtual void Recalculate(Node* node, float draw_score,
                           bool is_root = false) const = 0;
};

// Default strategy: no recalculation (matches baseline MCTS behavior).
class NoRecalculation : public RecalculationPolicy {
 public:
  std::string_view GetName() const override { return "none"; }

  bool ShouldRecalculate(const Node* /*node*/,
                         int /*multivisit*/) const override {
    return false;
  }

  void Recalculate(Node* /*node*/, float /*draw_score*/,
                   bool /*is_root*/ = false) const override {}
};

// Soft-minimax recalculation inspired by PR #963 / #1543 and issue #1734:
// - Below @min_visits, leaves standard incremental averaging untouched.
// - Once @node reaches @min_visits, triggers every @interval visits (robust
//   to multivisit > 1 jumps).
// - Recomputes WL/D/M as a softmax-weighted average of visited children:
//     weight_i = N_i * exp((Q_i - Q_max) / temperature)   (for temperature > 0)
//     weight_i = N_i                                      (for temperature == 0)
//   Shifting by Q_max guarantees weight_i / N_i in (0, 1] with zero overflow.
//   As temperature -> 0+, weights concentrate on the maximum-Q child(ren)
//   (minimax). Writes back into modular::Node via AdjustForTerminal without
//   expanding Node beyond 64 bytes.
class SoftMinimaxRecalculation : public RecalculationPolicy {
 public:
  SoftMinimaxRecalculation(float temperature, uint32_t min_visits,
                           uint32_t interval)
      : temperature_(std::max(0.0f, temperature)),
        min_visits_(std::max<uint32_t>(1u, min_visits)),
        interval_(std::max<uint32_t>(1u, interval)) {}

  std::string_view GetName() const override { return "soft-minimax"; }

  bool IsEnabled() const override { return true; }

  bool ShouldRecalculate(const Node* node, int multivisit) const override {
    if (!node || node->IsTerminal() || !node->HasChildren()) return false;
    const auto [lo, hi] = node->GetBounds();
    if (lo == hi && lo != GameResult::DRAW) return false;
    const uint32_t n = node->GetN();
    if (n < min_visits_) return false;
    if (interval_ <= 1u) return true;
    const uint32_t mv = multivisit > 0 ? static_cast<uint32_t>(multivisit) : 1u;
    const uint32_t old_n = n > mv ? n - mv : 0u;
    if (old_n < min_visits_) return true;
    return (n - min_visits_) / interval_ != (old_n - min_visits_) / interval_;
  }

  void Recalculate(Node* node, float draw_score,
                   bool is_root = false) const override {
    if (!node || node->IsTerminal() || !node->HasChildren()) return;
    const auto [lo, hi] = node->GetBounds();
    if (lo == hi && lo != GameResult::DRAW) return;
    const uint32_t node_n = node->GetN();
    if (node_n == 0 ||
        node_n > static_cast<uint32_t>(std::numeric_limits<int>::max())) {
      return;
    }

    // Smoothly ramp inverse temperature from 0 at min_visits_ toward
    // 1 / temperature_ as node_n matures, avoiding a one-sided cliff at
    // N == min_visits_ before depth+1 children have matured.
    // At the root node (is_root == true), keep inv_temp == 0 (pure
    // visit-weighted averaging) so root's Q tracks its children without
    // softmax-inflating root FPU for unvisited root moves.
    float inv_temp = 0.0f;
    if (!is_root && temperature_ > 0.0f) {
      const float maturity =
          (min_visits_ <= 1u)
              ? 1.0f
              : (node_n > min_visits_
                     ? static_cast<float>(node_n - min_visits_) /
                           static_cast<float>(node_n)
                     : 0.0f);
      inv_temp = maturity / temperature_;
    }

    float max_q = std::numeric_limits<float>::lowest();
    if (inv_temp > 0.0f) {
      bool has_visited = false;
      for (const Node* child : node->VisitedNodes()) {
        if (child->GetN() == 0) continue;
        has_visited = true;
        max_q = std::max(max_q, child->GetQ(draw_score));
      }
      if (!has_visited) return;
    }

    double weight_sum = 0.0;
    double wl_sum = 0.0;
    double d_sum = 0.0;
    double m_sum = 0.0;

    for (const Node* child : node->VisitedNodes()) {
      const uint32_t cn = child->GetN();
      if (cn == 0) continue;
      float r = 1.0f;
      if (inv_temp > 0.0f) {
        const float diff = child->GetQ(draw_score) - max_q;
        r = FastExp(diff * inv_temp);
      }
      const double w = static_cast<double>(r) * static_cast<double>(cn);
      weight_sum += w;
      wl_sum += w * static_cast<double>(child->GetWL());
      d_sum += w * static_cast<double>(child->GetD());
      m_sum += w * static_cast<double>(child->GetM());
    }
    if (weight_sum <= 0.0) return;

    // Children store WL from @node's side-to-move perspective; @node stores WL
    // from @node's parent's perspective, so negate WL and add 1 ply to M.
    const float new_wl = static_cast<float>(-(wl_sum / weight_sum));
    const float new_d = static_cast<float>(d_sum / weight_sum);
    const float new_m = static_cast<float>(m_sum / weight_sum + 1.0);

    // AdjustForTerminal adds (multivisit * delta / n_). Passing multivisit = n_
    // sets (wl_, d_, m_) directly to (new_wl, new_d, new_m) without altering
    // modular::Node's 64-byte layout.
    node->AdjustForTerminal(new_wl - node->GetWL(), new_d - node->GetD(),
                            new_m - node->GetM(), static_cast<int>(node_n));
  }

 private:
  float temperature_;
  uint32_t min_visits_;
  uint32_t interval_;
};

inline std::unique_ptr<RecalculationPolicy> MakeRecalculationPolicy(
    const std::string& name, float temperature = 0.07f,
    uint32_t min_visits = 100, uint32_t interval = 10) {
  if (name == "none") return std::make_unique<NoRecalculation>();
  if (name == "soft-minimax") {
    return std::make_unique<SoftMinimaxRecalculation>(temperature, min_visits,
                                                      interval);
  }
  throw Exception("Unknown modular recalculation policy: " + name);
}

}  // namespace modular
}  // namespace lczero
