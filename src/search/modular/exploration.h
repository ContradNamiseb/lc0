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
#include <limits>
#include <memory>
#include <string>
#include <string_view>

#include "search/classic/node.h"
#include "search/classic/params.h"
#include "utils/exception.h"
#include "utils/fastmath.h"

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

inline std::unique_ptr<ExplorationPolicy> MakeExplorationPolicy(
    const std::string& name) {
  if (name == "puct") return std::make_unique<PuctExploration>();
  throw Exception("Unknown modular exploration policy: " + name);
}

}  // namespace modular
}  // namespace lczero
