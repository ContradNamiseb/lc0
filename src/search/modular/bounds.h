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
#include <cstdint>

#include "search/modular/node.h"

namespace lczero {
namespace modular {

// Minimum backed-up visit count for a soft-proven winning root edge's M
// estimate to be treated as mature enough for shortest-M ordering.
inline constexpr uint32_t kFinalSoftMMinVisits = 2;

// Default half-width for banded tablebase value shaping near +-1.0.
inline constexpr float kDefaultTbBandEpsilon = 0.02f;

// True when @edge is visited and has exact winning bounds for the parent.
inline bool IsProvenRootWin(const EdgeAndNode& edge) {
  if (edge.GetN() == 0) return false;
  const auto [lower, upper] = edge.GetBounds();
  return lower == GameResult::WHITE_WON && upper == GameResult::WHITE_WON;
}

// True when @edge is visited, non-terminal, and carries exact decisive
// soft bounds (win or loss for the parent).
inline bool IsSoftTbProvenOutcome(const EdgeAndNode& edge) {
  if (edge.GetN() == 0 || edge.IsTerminal()) return false;
  const auto [lower, upper] = edge.GetBounds();
  return lower == upper && lower != GameResult::DRAW;
}

inline bool IsSoftTbProvenOutcome(const Node* node) {
  if (node == nullptr || node->GetN() == 0 || node->IsTerminal()) return false;
  const auto [lower, upper] = node->GetBounds();
  return lower == upper && lower != GameResult::DRAW;
}

// True when @edge is visited, non-terminal, and has exact soft winning bounds
// for the parent (e.g., a Syzygy-proven winning root move).
inline bool IsSoftTbProvenWin(const EdgeAndNode& edge) {
  if (edge.GetN() == 0 || edge.IsTerminal()) return false;
  const auto [lower, upper] = edge.GetBounds();
  return lower == GameResult::WHITE_WON && upper == GameResult::WHITE_WON;
}

// True when @node is non-terminal with exact decisive tablebase-proven soft
// bounds (even before its first backup completes).
inline bool IsExactSoftTbNode(const Node* node) {
  if (node == nullptr || node->IsTerminal() || !node->IsTbBound()) {
    return false;
  }
  const auto [lower, upper] = node->GetBounds();
  return lower == upper && lower != GameResult::DRAW;
}

// True when a soft-proven edge has enough backed-up visits for its M mean to
// rank candidate wins reliably.
inline bool IsFinalSoftMReady(const EdgeAndNode& edge) {
  return edge.GetN() >= kFinalSoftMMinVisits;
}

// Order-preserving banded value shaping for exact decisive soft-bounded TB
// nodes: maps raw NN q in [-1, 1] into [1 - 2*eps, 1] for wins and
// [-1, -1 + 2*eps] for losses, with d = 0.0, keeping NN gradient intact while
// staying clearly below hard-terminal scale.
inline void ApplyBandedTbValueShaping(const Node* node, float band_epsilon,
                                      float* eval_q, float* eval_d) {
  if (band_epsilon <= 0.0f || node == nullptr || !node->IsTbBound()) return;
  const auto [tb_lower, tb_upper] = node->GetBounds();
  if (tb_lower != tb_upper || tb_lower == GameResult::DRAW) return;
  const float q_nn = std::clamp(*eval_q, -1.0f, 1.0f);
  *eval_q = (tb_lower == GameResult::WHITE_WON)
                ? 1.0f - band_epsilon * (1.0f - q_nn)
                : -1.0f + band_epsilon * (1.0f + q_nn);
  *eval_d = 0.0f;
}

}  // namespace modular
}  // namespace lczero
