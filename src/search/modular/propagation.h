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

// Default strategy: matches classic incremental subtree averaging exactly.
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

inline std::unique_ptr<PropagationPolicy> MakePropagationPolicy(
    const std::string& name) {
  if (name == "average") {
    return std::make_unique<IncrementalAveragePropagation>();
  }
  throw Exception("Unknown modular propagation policy: " + name);
}

}  // namespace modular
}  // namespace lczero
