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

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <memory>
#include <vector>

#include "chess/board.h"
#include "search/classic/node.h"
#include "search/modular/exploration.h"
#include "search/modular/move_selector.h"
#include "search/modular/propagation.h"
#include "search/modular/recalculation.h"
#include "search/register.h"

namespace lczero {
namespace modular {
namespace {

using classic::NodeTree;

std::unique_ptr<NodeTree> MakeRootWithMoves(
    const std::vector<std::pair<std::string, float>>& moves) {
  auto tree = std::make_unique<NodeTree>();
  tree->ResetToPosition(ChessBoard::kStartposFen, {});
  Node* root = tree->GetCurrentHead();
  const ChessBoard& board = tree->HeadPosition().GetBoard();
  MoveList list;
  for (const auto& [uci, _] : moves) {
    list.push_back(board.ParseMove(uci));
  }
  root->CreateEdges(list);
  int idx = 0;
  for (auto& edge : root->Edges()) {
    edge.edge()->SetP(moves[idx++].second);
  }
  root->TryStartScoreUpdate();
  root->FinalizeScoreUpdate(0.0f, 0.0f, 1.0f, 1);
  return tree;
}

void AddVisits(Node* parent, int edge_idx, float child_v, float d, float m,
               int count) {
  Node* child = nullptr;
  int idx = 0;
  for (auto& edge : parent->Edges()) {
    if (idx++ == edge_idx) {
      child = edge.GetOrSpawnNode(parent);
      break;
    }
  }
  ASSERT_NE(child, nullptr);
  // Classic Node stores wl_/q from its parent's perspective.
  for (int i = 0; i < count; ++i) {
    ASSERT_TRUE(child->TryStartScoreUpdate());
    child->FinalizeScoreUpdate(child_v, d, m, 1);
  }
}

TEST(ModularSearchTest, VisitsMoveSelectorPrefersMostVisits) {
  auto tree = MakeRootWithMoves({{"e2e4", 0.5f}, {"d2d4", 0.5f}});
  Node* root = tree->GetCurrentHead();
  AddVisits(root, 0, 0.2f, 0.0f, 1.0f, 10);
  AddVisits(root, 1, 0.8f, 0.0f, 1.0f, 3);

  VisitsMoveSelector selector;
  auto ordered = selector.OrderChildren(root, 2, /*is_root=*/true, 0.0f, {});
  ASSERT_EQ(ordered.size(), 2u);
  EXPECT_EQ(ordered[0].GetN(), 10u);
  EXPECT_EQ(ordered[1].GetN(), 3u);
}

TEST(ModularSearchTest, VisitsMoveSelectorRespectsTerminalRank) {
  auto tree = MakeRootWithMoves({{"e2e4", 0.5f}, {"d2d4", 0.5f}});
  Node* root = tree->GetCurrentHead();
  AddVisits(root, 0, 0.2f, 0.0f, 1.0f, 20);
  AddVisits(root, 1, 1.0f, 0.0f, 1.0f, 1);
  int idx = 0;
  for (auto& edge : root->Edges()) {
    if (idx++ == 1) {
      edge.node()->MakeTerminal(GameResult::WHITE_WON, 1.0f,
                                Node::Terminal::EndOfGame);
    }
  }

  VisitsMoveSelector selector;
  auto ordered = selector.OrderChildren(root, 2, /*is_root=*/true, 0.0f, {});
  ASSERT_EQ(ordered.size(), 2u);
  EXPECT_TRUE(ordered[0].IsTerminal());
  EXPECT_EQ(ordered[0].GetN(), 1u);
}

TEST(ModularSearchTest, LcbMoveSelectorPrefersHigherConfidenceBound) {
  auto tree = MakeRootWithMoves({{"e2e4", 0.5f}, {"d2d4", 0.5f}});
  Node* root = tree->GetCurrentHead();
  // Edge 0: Q = 0.25, N = 100 -> LCB = 0.25 - 4 / 10 = -0.15
  // Edge 1: Q = 1.00, N = 1   -> LCB = 1.00 - 4 / 1  = -3.00
  AddVisits(root, 0, 0.25f, 0.0f, 1.0f, 100);
  AddVisits(root, 1, 1.00f, 0.0f, 1.0f, 1);

  LcbMoveSelector selector(4.0f);
  auto ordered = selector.OrderChildren(root, 2, /*is_root=*/true, 0.0f, {});
  ASSERT_EQ(ordered.size(), 2u);
  EXPECT_EQ(ordered[0].GetN(), 100u);
  EXPECT_EQ(ordered[1].GetN(), 1u);
}

TEST(ModularSearchTest, PolicySamplingMoveSelectorRespectsMinProb) {
  auto tree =
      MakeRootWithMoves({{"e2e4", 0.8f}, {"d2d4", 0.15f}, {"c2c4", 0.05f}});
  Node* root = tree->GetCurrentHead();
  PolicySamplingMoveSelector selector(0.5f);

  for (int i = 0; i < 32; ++i) {
    EdgeAndNode chosen =
        selector.SelectRootMove(root, 0.0f, 0.0f, 0.0f, 0.0f, 100.0f, {});
    EXPECT_EQ(chosen.GetMove().ToString(false), "e2e4");
  }
}

TEST(ModularSearchTest, PolicySamplingFallsBackToHighestPrior) {
  auto tree = MakeRootWithMoves({{"e2e4", 0.3f}, {"d2d4", 0.7f}});
  Node* root = tree->GetCurrentHead();
  PolicySamplingMoveSelector selector(0.95f);

  EdgeAndNode chosen =
      selector.SelectRootMove(root, 0.0f, 0.0f, 0.0f, 0.0f, 100.0f, {});
  EXPECT_EQ(chosen.GetMove().ToString(false), "d2d4");
}

TEST(ModularSearchTest, PuctExplorationMathAndMultigatherEstimate) {
  PuctExploration puct;
  EXPECT_TRUE(puct.UsesPolicyOrderEarlyExit());

  ExplorationParentContext ctx;
  ctx.cpuct = 2.0f;
  ctx.puct_mult = 10.0f;
  ctx.fpu = -0.2f;
  ctx.default_m_utility = 0.0f;

  // Score = prior * puct_mult / (1 + n_started) + util
  EXPECT_NEAR(puct.ScoreEdge(0.4f, 0.1f, 0, ctx), 4.1f, 1e-6f);
  EXPECT_NEAR(puct.ScoreEdge(0.4f, 0.1f, 3, ctx), 1.1f, 1e-6f);

  // Best edge has util = 0.1, prior = 0.4, n_started = 0 (score = 4.1).
  // Second best = 2.1 -> drops below 2.1 when 4.0 / (1 + n) < 2.0 -> n > 1.
  EXPECT_EQ(puct.EstimatedVisitsToChangeBest(0.4f, 0.1f, 0, 2.1f, ctx), 2);
  // If util >= second_best, never drops below second_best.
  EXPECT_EQ(puct.EstimatedVisitsToChangeBest(0.4f, 0.5f, 0, 0.4f, ctx),
            std::numeric_limits<int>::max());
}

TEST(ModularSearchTest, IncrementalAveragePropagationUpdatesNode) {
  auto tree = MakeRootWithMoves({{"e2e4", 1.0f}});
  Node* root = tree->GetCurrentHead();
  IncrementalAveragePropagation prop;

  ASSERT_TRUE(root->TryStartScoreUpdate());
  prop.FinalizeScoreUpdate(root, 0.5f, 0.2f, 3.0f, 1);
  EXPECT_EQ(root->GetN(), 2u);
  EXPECT_NEAR(root->GetWL(), 0.25f, 1e-6f);
  EXPECT_NEAR(root->GetD(), 0.1f, 1e-6f);
  EXPECT_NEAR(root->GetM(), 2.0f, 1e-6f);
}

TEST(ModularSearchTest, NoRecalculationLeavesNodeUntouched) {
  auto tree = MakeRootWithMoves({{"e2e4", 1.0f}});
  Node* root = tree->GetCurrentHead();
  NoRecalculation recalc;
  EXPECT_FALSE(recalc.ShouldRecalculate(root, 1));
  recalc.Recalculate(root, 0.0f);
  EXPECT_EQ(root->GetN(), 1u);
  EXPECT_FLOAT_EQ(root->GetWL(), 0.0f);
}

TEST(ModularSearchTest, SoftMinimaxTriggerThresholdAndMultivisitCrossing) {
  auto tree = MakeRootWithMoves({{"e2e4", 0.5f}, {"d2d4", 0.5f}});
  Node* root = tree->GetCurrentHead();
  // Root currently has N=1.
  SoftMinimaxRecalculation recalc(/*temperature=*/0.07f, /*min_visits=*/10,
                                  /*interval=*/5);
  EXPECT_FALSE(recalc.ShouldRecalculate(root, 1));

  // Bring root to N=9 (still below min_visits=10).
  for (int i = 0; i < 8; ++i) {
    ASSERT_TRUE(root->TryStartScoreUpdate());
    root->FinalizeScoreUpdate(0.0f, 0.0f, 1.0f, 1);
  }
  EXPECT_EQ(root->GetN(), 9u);
  EXPECT_FALSE(recalc.ShouldRecalculate(root, 1));

  // Jump across min_visits=10 via multivisit=3 (N=9 -> N=12): must trigger!
  root->IncrementNInFlight(3);
  root->FinalizeScoreUpdate(0.0f, 0.0f, 1.0f, 3);
  EXPECT_EQ(root->GetN(), 12u);
  EXPECT_TRUE(recalc.ShouldRecalculate(root, 3));

  // N=12 -> N=14 stays in bucket 0 ([10, 14]): should not trigger.
  root->IncrementNInFlight(2);
  root->FinalizeScoreUpdate(0.0f, 0.0f, 1.0f, 2);
  EXPECT_EQ(root->GetN(), 14u);
  EXPECT_FALSE(recalc.ShouldRecalculate(root, 2));

  // N=14 -> N=16 crosses bucket boundary at 15: must trigger!
  root->IncrementNInFlight(2);
  root->FinalizeScoreUpdate(0.0f, 0.0f, 1.0f, 2);
  EXPECT_EQ(root->GetN(), 16u);
  EXPECT_TRUE(recalc.ShouldRecalculate(root, 2));
}

TEST(ModularSearchTest, SoftMinimaxConvergesTowardBestChildAtLowTemp) {
  auto tree = MakeRootWithMoves({{"e2e4", 0.5f}, {"d2d4", 0.5f}});
  Node* root = tree->GetCurrentHead();
  // Edge 0 (good for root): WL = +0.6, D = 0.2, M = 10, N = 20
  // Edge 1 (bad for root):  WL = -0.4, D = 0.3, M = 40, N = 80
  // Plain visit average would be (-0.4*80 + 0.6*20)/100 = -0.20 (root WL +0.20).
  // Soft-minimax at sharp temp=0.02 concentrates weight on Edge 0 (WL +0.6)
  // so root (parent perspective) becomes ~ -0.6, D ~ 0.2, M ~ 11.
  AddVisits(root, 0, 0.6f, 0.2f, 10.0f, 20);
  AddVisits(root, 1, -0.4f, 0.3f, 40.0f, 80);
  root->IncrementNInFlight(100);
  root->FinalizeScoreUpdate(0.2f, 0.28f, 35.0f, 100);

  SoftMinimaxRecalculation recalc(/*temperature=*/0.02f, /*min_visits=*/10,
                                  /*interval=*/1);
  recalc.Recalculate(root, 0.0f);
  EXPECT_NEAR(root->GetWL(), -0.6f, 1e-4f);
  EXPECT_NEAR(root->GetD(), 0.2f, 1e-4f);
  EXPECT_NEAR(root->GetM(), 11.0f, 1e-3f);
}

TEST(ModularSearchTest, SoftMinimaxUniformChildAverageAtZeroTemp) {
  auto tree = MakeRootWithMoves({{"e2e4", 0.5f}, {"d2d4", 0.5f}});
  Node* root = tree->GetCurrentHead();
  // Edge 0: WL = +0.6, D = 0.2, M = 10, N = 20
  // Edge 1: WL = -0.4, D = 0.4, M = 30, N = 80
  // Visit-weighted child avg: WL = -0.20 -> root WL = +0.20, D = 0.36, M = 26 + 1 = 27.
  AddVisits(root, 0, 0.6f, 0.2f, 10.0f, 20);
  AddVisits(root, 1, -0.4f, 0.4f, 30.0f, 80);
  root->IncrementNInFlight(100);
  root->FinalizeScoreUpdate(-0.9f, 0.0f, 99.0f, 100);

  SoftMinimaxRecalculation recalc(/*temperature=*/0.0f, /*min_visits=*/10,
                                  /*interval=*/1);
  recalc.Recalculate(root, 0.0f);
  EXPECT_NEAR(root->GetWL(), 0.20f, 1e-5f);
  EXPECT_NEAR(root->GetD(), 0.36f, 1e-5f);
  EXPECT_NEAR(root->GetM(), 27.0f, 1e-4f);
}

TEST(ModularSearchTest, SoftMinimaxRespectsDrawScore) {
  auto tree = MakeRootWithMoves({{"e2e4", 0.5f}, {"d2d4", 0.5f}});
  Node* root = tree->GetCurrentHead();
  // Edge 0: WL = 0.0, D = 1.0 (pure draw)
  // Edge 1: WL = 0.1, D = 0.0 (slight advantage, no draw)
  // With draw_score = +0.5, Edge 0 has Q = +0.5 > Edge 1 Q = +0.1 -> dominates.
  // With draw_score = -0.5, Edge 1 has Q = +0.1 > Edge 0 Q = -0.5 -> dominates.
  AddVisits(root, 0, 0.0f, 1.0f, 20.0f, 50);
  AddVisits(root, 1, 0.1f, 0.0f, 20.0f, 50);
  root->IncrementNInFlight(100);
  root->FinalizeScoreUpdate(0.0f, 0.5f, 21.0f, 100);

  SoftMinimaxRecalculation recalc(/*temperature=*/0.02f, /*min_visits=*/10,
                                  /*interval=*/1);
  recalc.Recalculate(root, /*draw_score=*/0.5f);
  EXPECT_NEAR(root->GetD(), 1.0f, 1e-4f);
  EXPECT_NEAR(root->GetWL(), 0.0f, 1e-4f);

  recalc.Recalculate(root, /*draw_score=*/-0.5f);
  EXPECT_NEAR(root->GetD(), 0.0f, 1e-4f);
  EXPECT_NEAR(root->GetWL(), -0.1f, 1e-4f);
}

TEST(ModularSearchTest, FactoriesRejectUnknownNames) {
  EXPECT_THROW(MakeMoveSelector("bogus", 4.0f, 0.0f), Exception);
  EXPECT_THROW(MakeExplorationPolicy("bogus"), Exception);
  EXPECT_THROW(MakePropagationPolicy("bogus"), Exception);
  EXPECT_THROW(MakeRecalculationPolicy("bogus"), Exception);
  EXPECT_EQ(MakeRecalculationPolicy("soft-minimax")->GetName(), "soft-minimax");
}

}  // namespace
}  // namespace modular
}  // namespace lczero

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  lczero::InitializeMagicBitboards();
  return RUN_ALL_TESTS();
}
