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

#include <memory>
#include <string>
#include <string_view>

#include "search/classic/node.h"
#include "utils/exception.h"

namespace lczero {
namespace modular {

using classic::Node;

// Abstraction #4 from issue #1734: non-incremental recalculation of a node's
// value from its children (e.g., for soft minimax or Beta-MCTS hybrids).
// Note from #1734: non-incremental Q jumps generally interact poorly with PUCT
// and should be tested together with a matching ExplorationPolicy.
class RecalculationPolicy {
 public:
  virtual ~RecalculationPolicy() = default;

  virtual std::string_view GetName() const = 0;

  virtual bool ShouldRecalculate(const Node* node) const = 0;

  virtual void Recalculate(Node* node) const = 0;
};

// Default strategy: no recalculation (matches classic search exactly).
class NoRecalculation : public RecalculationPolicy {
 public:
  std::string_view GetName() const override { return "none"; }

  bool ShouldRecalculate(const Node* /*node*/) const override { return false; }

  void Recalculate(Node* /*node*/) const override {}
};

inline std::unique_ptr<RecalculationPolicy> MakeRecalculationPolicy(
    const std::string& name) {
  if (name == "none") return std::make_unique<NoRecalculation>();
  throw Exception("Unknown modular recalculation policy: " + name);
}

}  // namespace modular
}  // namespace lczero
