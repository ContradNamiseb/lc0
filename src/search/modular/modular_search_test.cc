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

#include <chrono>
#include <cmath>
#include <limits>
#include <memory>
#include <string_view>
#include <vector>

#include "chess/board.h"
#include "neural/backend.h"
#include "neural/shared_params.h"
#include "search/modular/bounds.h"
#include "search/modular/exploration.h"
#include "search/modular/mate_proof.h"
#include "search/modular/move_selector.h"
#include "search/modular/node.h"
#include "search/modular/params.h"
#include "search/modular/propagation.h"
#include "search/modular/recalculation.h"
#include "search/modular/search.h"
#include "search/modular/stoppers/stoppers.h"
#include "search/register.h"
#include "utils/optionsparser.h"

namespace lczero {
namespace modular {

struct ModularSearchTestPeer {
  static void Backup(SearchWorker& worker, Node* leaf, float q, float d,
                     float m, uint16_t depth, int multivisit = 1) {
    SearchWorker::NodeToProcess ntp =
        SearchWorker::NodeToProcess::Visit(leaf, depth);
    ntp.eval->q = q;
    ntp.eval->d = d;
    ntp.eval->m = m;
    ntp.multivisit = multivisit;
    SharedMutex::Lock lock(worker.search_->nodes_mutex_);
    worker.DoBackupUpdateSingleNode(ntp);
  }

  static void EnsureTwoFoldCorrect(SearchWorker& worker, Node* child,
                                   int depth) {
    worker.EnsureNodeTwoFoldCorrectForDepth(child, depth);
  }

  static void FinalSendUciInfo(Search& search) {
    SharedMutex::Lock nodes_lock(search.nodes_mutex_);
    Mutex::Lock counters_lock(search.counters_mutex_);
    search.SendUciInfo(/*is_final=*/true);
  }

  static EvalResult Fetch(SearchWorker& worker, Node* node,
                          float q_parent_perspective, float d, float m,
                          uint16_t depth) {
    SearchWorker::NodeToProcess ntp =
        SearchWorker::NodeToProcess::Visit(node, depth);
    ntp.nn_queried = true;
    ntp.eval->q = -q_parent_perspective;
    ntp.eval->d = d;
    ntp.eval->m = m;
    ntp.eval->p.assign(node->GetNumEdges(), 0.0f);
    worker.FetchSingleNodeResult(&ntp);
    return *ntp.eval;
  }

  static void SetCurrentBestAndRemainingPlayouts(Search& search,
                                                 SearchWorker& worker,
                                                 EdgeAndNode best_edge,
                                                 int64_t remaining_playouts) {
    SharedMutex::Lock lock(search.nodes_mutex_);
    search.current_best_edge_ = best_edge;
    worker.latest_time_manager_hints_.UpdateEstimatedRemainingPlayouts(
        remaining_playouts);
  }

  static Node* FirstPick(SearchWorker& worker, Node* parent,
                         int collision_limit = 1) {
    std::vector<SearchWorker::NodeToProcess> receiver;
    SearchWorker::TaskWorkspace workspace;
    const std::vector<Move> no_moves;
    worker.PickNodesToExtendTask(parent, 0, collision_limit, no_moves,
                                 &receiver, &workspace);
    for (auto& ntp : receiver) {
      if (!ntp.IsCollision()) return ntp.node;
    }
    return nullptr;
  }
};

namespace {

class DummyComputation : public BackendComputation {
 public:
  AddInputResult AddInput(const EvalPosition&, EvalResultPtr) override {
    return ENQUEUED_FOR_EVAL;
  }
  size_t UsedBatchSize() const override { return 0; }
  void ComputeBlocking() override {}
};

class DummyBackend : public Backend {
 public:
  BackendAttributes GetAttributes() const override {
    BackendAttributes attrs{};
    attrs.recommended_batch_size = 1;
    attrs.maximum_batch_size = 1;
    attrs.has_wdl = true;
    attrs.has_mlh = true;
    return attrs;
  }
  std::unique_ptr<BackendComputation> CreateComputation() override {
    return std::make_unique<DummyComputation>();
  }
};

class NullUciResponder : public UciResponder {
 public:
  void OutputBestMove(BestMoveInfo*) override {}
  void OutputThinkingInfo(std::vector<ThinkingInfo>*) override {}
};

class CapturingUciResponder : public UciResponder {
 public:
  explicit CapturingUciResponder(std::vector<ThinkingInfo>* out) : out_(out) {}
  void OutputBestMove(BestMoveInfo*) override {}
  void OutputThinkingInfo(std::vector<ThinkingInfo>* info) override {
    if (info) *out_ = *info;
  }

 private:
  std::vector<ThinkingInfo>* out_;
};

struct ModularOptions {
  OptionsParser parser;
  ModularOptions() {
    SharedBackendParams::Populate(&parser);
    SearchParams::Populate(&parser);
    PopulateModularParams(&parser);
    parser.GetMutableOptions()->Set<int>(
        BaseSearchParams::kTaskWorkersPerSearchWorkerId, 0);
    parser.GetMutableOptions()->Set<bool>(
        BaseSearchParams::kStickyEndgamesId, true);
  }
  OptionsDict* Mutable() { return parser.GetMutableOptions(); }
  const OptionsDict& Get() { return parser.GetOptionsDict(); }
};

Move MakeWhiteMove(std::string_view uci) {
  return Move::White(Square::Parse(uci.substr(0, 2)),
                     Square::Parse(uci.substr(2, 2)));
}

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
  // Node stores wl_/q from its parent's perspective.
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

  EXPECT_NEAR(puct.ScoreEdge(0.4f, 0.1f, 0, ctx), 4.1f, 1e-6f);
  EXPECT_NEAR(puct.ScoreEdge(0.4f, 0.1f, 3, ctx), 1.1f, 1e-6f);

  EXPECT_EQ(puct.EstimatedVisitsToChangeBest(0.4f, 0.1f, 0, 2.1f, ctx), 2);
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
  SoftMinimaxRecalculation recalc(/*temperature=*/0.07f, /*min_visits=*/10,
                                  /*interval=*/5);
  EXPECT_FALSE(recalc.ShouldRecalculate(root, 1));

  for (int i = 0; i < 8; ++i) {
    ASSERT_TRUE(root->TryStartScoreUpdate());
    root->FinalizeScoreUpdate(0.0f, 0.0f, 1.0f, 1);
  }
  EXPECT_EQ(root->GetN(), 9u);
  EXPECT_FALSE(recalc.ShouldRecalculate(root, 1));

  root->IncrementNInFlight(3);
  root->FinalizeScoreUpdate(0.0f, 0.0f, 1.0f, 3);
  EXPECT_EQ(root->GetN(), 12u);
  EXPECT_TRUE(recalc.ShouldRecalculate(root, 3));

  root->IncrementNInFlight(2);
  root->FinalizeScoreUpdate(0.0f, 0.0f, 1.0f, 2);
  EXPECT_EQ(root->GetN(), 14u);
  EXPECT_FALSE(recalc.ShouldRecalculate(root, 2));

  root->IncrementNInFlight(2);
  root->FinalizeScoreUpdate(0.0f, 0.0f, 1.0f, 2);
  EXPECT_EQ(root->GetN(), 16u);
  EXPECT_TRUE(recalc.ShouldRecalculate(root, 2));
}

TEST(ModularSearchTest, SoftMinimaxConvergesTowardBestChildAtLowTemp) {
  auto tree = MakeRootWithMoves({{"e2e4", 0.5f}, {"d2d4", 0.5f}});
  Node* root = tree->GetCurrentHead();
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
  EXPECT_THROW(ParseMateProofMode("bogus"), Exception);
  EXPECT_EQ(MakeRecalculationPolicy("soft-minimax")->GetName(), "soft-minimax");
  EXPECT_EQ(MakeExplorationPolicy("puct-floor")->GetName(), "puct-floor");
  EXPECT_EQ(MakeExplorationPolicy("puct-bound-aware")->GetName(),
            "puct-bound-aware");
}

// --- Phase 1 (#2521) terminal refinement & unvisited child guard tests ---

TEST(ModularSearchTest, RefineTerminalShortensWinningM) {
  auto tree = MakeRootWithMoves({{"e2e4", 0.5f}, {"d2d4", 0.5f}});
  Node* root = tree->GetCurrentHead();
  AddVisits(root, 0, 1.0f, 0.0f, 9.0f, 5);
  AddVisits(root, 1, 1.0f, 0.0f, 3.0f, 5);
  int idx = 0;
  for (auto& edge : root->Edges()) {
    if (idx == 0) {
      edge.node()->MakeTerminal(GameResult::WHITE_WON, 9.0f,
                                Node::Terminal::EndOfGame);
    } else if (idx == 1) {
      edge.node()->MakeTerminal(GameResult::WHITE_WON, 3.0f,
                                Node::Terminal::EndOfGame);
    }
    ++idx;
  }
  root->MakeTerminal(GameResult::BLACK_WON, 10.0f, Node::Terminal::EndOfGame);

  int n_to_fix = 0;
  float v_delta = 0.0f, d_delta = 0.0f, m_delta = 0.0f;
  EXPECT_TRUE(MaybeRefineTerminalModular(root, &n_to_fix, &v_delta, &d_delta,
                                         &m_delta));
  EXPECT_FALSE(root->IsTbTerminal());
  EXPECT_FLOAT_EQ(root->GetM(), 4.0f);
  EXPECT_FLOAT_EQ(m_delta, -6.0f);
  EXPECT_EQ(n_to_fix, static_cast<int>(root->GetN()));
}

TEST(ModularSearchTest, RefineTerminalUpgradesTbAndNeverDowngradesEog) {
  auto tree = MakeRootWithMoves({{"e2e4", 0.5f}, {"d2d4", 0.5f}});
  Node* root = tree->GetCurrentHead();
  AddVisits(root, 0, 1.0f, 0.0f, 5.0f, 2);
  AddVisits(root, 1, 1.0f, 0.0f, 9.0f, 2);
  int idx = 0;
  for (auto& edge : root->Edges()) {
    if (idx == 0) {
      edge.node()->MakeTerminal(GameResult::WHITE_WON, 5.0f,
                                Node::Terminal::Tablebase);
    } else if (idx == 1) {
      edge.node()->MakeTerminal(GameResult::WHITE_WON, 9.0f,
                                Node::Terminal::EndOfGame);
    }
    ++idx;
  }
  root->MakeTerminal(GameResult::BLACK_WON, 6.0f, Node::Terminal::Tablebase);

  int n_to_fix = 0;
  float v_delta = 0.0f, d_delta = 0.0f, m_delta = 0.0f;
  EXPECT_TRUE(MaybeRefineTerminalModular(root, &n_to_fix, &v_delta, &d_delta,
                                         &m_delta));
  EXPECT_FALSE(root->IsTbTerminal());
  EXPECT_FLOAT_EQ(root->GetM(), 10.0f);

  EXPECT_FALSE(MaybeRefineTerminalModular(root, &n_to_fix, &v_delta, &d_delta,
                                          &m_delta));
  EXPECT_FALSE(root->IsTbTerminal());
  EXPECT_FLOAT_EQ(root->GetM(), 10.0f);
}

TEST(ModularSearchTest, RefineTerminalWaitsForUnvisitedCheckmate) {
  auto tree = MakeRootWithMoves({{"e2e4", 0.5f}, {"d2d4", 0.5f}});
  Node* root = tree->GetCurrentHead();
  AddVisits(root, 0, 1.0f, 0.0f, 9.0f, 3);
  int idx = 0;
  for (auto& edge : root->Edges()) {
    if (idx == 0) {
      edge.node()->MakeTerminal(GameResult::WHITE_WON, 9.0f,
                                Node::Terminal::EndOfGame);
    } else if (idx == 1) {
      Node* unvisited = edge.GetOrSpawnNode(root);
      unvisited->MakeTerminal(GameResult::WHITE_WON, 1.0f,
                              Node::Terminal::EndOfGame);
    }
    ++idx;
  }
  root->MakeTerminal(GameResult::BLACK_WON, 10.0f, Node::Terminal::EndOfGame);

  int n_to_fix = 0;
  float v_delta = 0.0f, d_delta = 0.0f, m_delta = 0.0f;
  EXPECT_FALSE(MaybeRefineTerminalModular(root, &n_to_fix, &v_delta, &d_delta,
                                          &m_delta));
  EXPECT_FLOAT_EQ(root->GetM(), 10.0f);
}

TEST(ModularSearchTest, MaybeSetBoundsFirstCollapsePicksShortestEogWin) {
  auto tree = MakeRootWithMoves({{"e2e4", 0.5f}, {"d2d4", 0.5f}});
  Node* root = tree->GetCurrentHead();
  AddVisits(root, 0, 1.0f, 0.0f, 9.0f, 2);
  AddVisits(root, 1, 1.0f, 0.0f, 3.0f, 2);
  int idx = 0;
  for (auto& edge : root->Edges()) {
    if (idx == 0) {
      edge.node()->MakeTerminal(GameResult::WHITE_WON, 9.0f,
                                Node::Terminal::EndOfGame);
    } else if (idx == 1) {
      edge.node()->MakeTerminal(GameResult::WHITE_WON, 3.0f,
                                Node::Terminal::EndOfGame);
    }
    ++idx;
  }
  int n_to_fix = 0;
  float v_delta = 0.0f, d_delta = 0.0f, m_delta = 0.0f;
  EXPECT_TRUE(MaybeSetBoundsModular(root, /*m=*/9.0f, /*refine_terminal=*/true,
                                    /*syzygy_soft_bounds=*/false, &n_to_fix,
                                    &v_delta, &d_delta, &m_delta));
  EXPECT_TRUE(root->IsTerminal());
  EXPECT_FALSE(root->IsTbTerminal());
  EXPECT_FLOAT_EQ(root->GetM(), 4.0f);
}

// --- Phase 2 batched exploration & recalculation safety tests ---

TEST(ModularSearchTest, PuctBatchedScoreEdgesMatchesScalarScoreEdge) {
  PuctExploration puct;
  ExplorationParentContext ctx;
  ctx.cpuct = 1.75f;
  ctx.puct_mult = 12.5f;
  ctx.fpu = -0.3f;
  const float priors[4] = {0.45f, 0.30f, 0.15f, 0.10f};
  const float utils[4] = {0.20f, -0.10f, -0.30f, -0.30f};
  const int nstarted[4] = {15, 4, 0, 0};
  float batched[4] = {};

  puct.ScoreEdges(4, priors, utils, nstarted, ctx, batched);
  for (int i = 0; i < 4; ++i) {
    EXPECT_FLOAT_EQ(batched[i],
                    puct.ScoreEdge(priors[i], utils[i], nstarted[i], ctx));
  }
}

TEST(ModularSearchTest, SoftMinimaxSkipsTightProvenBounds) {
  auto tree = MakeRootWithMoves({{"e2e4", 0.5f}, {"d2d4", 0.5f}});
  Node* root = tree->GetCurrentHead();
  AddVisits(root, 0, 0.5f, 0.0f, 10.0f, 20);
  root->IncrementNInFlight(20);
  root->FinalizeScoreUpdate(-0.5f, 0.0f, 11.0f, 20);
  root->SetBounds(GameResult::WHITE_WON, GameResult::WHITE_WON);

  SoftMinimaxRecalculation recalc(0.05f, 10, 1);
  EXPECT_FALSE(recalc.ShouldRecalculate(root, 1));
}

// --- Phase 3 mate proof & exploration strategy tests ---

TEST(ModularSearchTest, ProveForcedMateIn1DetectsCheckmate) {
  ChessBoard board;
  board.SetFromFen("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1");
  MoveList legal_moves = board.GenerateLegalMoves();
  EXPECT_EQ(ProveForcedMate(board, legal_moves, MateProofMode::kOff), 0);
  EXPECT_EQ(ProveForcedMate(board, legal_moves, MateProofMode::kMateIn1), 1);
  EXPECT_EQ(ProveForcedMate(board, legal_moves, MateProofMode::kMateIn2), 1);
}

TEST(ModularSearchTest, ProveForcedMateIn2DetectsOperaMateAfterQueenSac) {
  ChessBoard board;
  board.SetFromFen("1Q2kb1r/p2n1ppp/4q3/4p1B1/4P3/8/PPP2PPP/2KR4 b k - 2 16");
  MoveList legal_moves = board.GenerateLegalMoves();
  EXPECT_EQ(ProveForcedMate(board, legal_moves, MateProofMode::kMateIn1), 0);
  EXPECT_EQ(ProveForcedMate(board, legal_moves, MateProofMode::kMateIn2), 2);
}

TEST(ModularSearchTest, ProveForcedMateIn2SeesQueensideCastleMate) {
  // Position after 1.Qe4 where 1...Bxe4 allows 2.O-O-O#.
  ChessBoard board;
  board.SetFromFen("8/8/8/8/4Q3/8/5Rb1/R3K2k b Q - 0 1");
  const MoveList legal_moves = board.GenerateLegalMoves();
  ASSERT_EQ(legal_moves.size(), 4u);
  EXPECT_EQ(ProveForcedMate(board, legal_moves, MateProofMode::kMateIn2), 2);
}

TEST(ModularSearchTest, ProveForcedMateIn2RejectsStalemateAndQuietWin) {
  ChessBoard stalemate;
  stalemate.SetFromFen("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1");
  EXPECT_EQ(ProveForcedMate(stalemate, stalemate.GenerateLegalMoves(),
                            MateProofMode::kMateIn2),
            0);

  ChessBoard quiet_win;
  quiet_win.SetFromFen("8/8/8/4k3/8/8/5Q2/4K3 w - - 0 1");
  EXPECT_EQ(ProveForcedMate(quiet_win, quiet_win.GenerateLegalMoves(),
                            MateProofMode::kMateIn2),
            0);
}

TEST(ModularSearchTest, PuctFloorGuaranteesRootFloorAndPolicyDecay) {
  PuctFloorExploration floor_exp(/*root_floor_visits=*/8, /*policy_decay=*/0.5f);
  EXPECT_FALSE(floor_exp.UsesPolicyOrderEarlyExit());

  ExplorationParentContext ctx;
  ctx.is_root = true;
  ctx.puct_mult = 5.0f;
  ctx.parent_n = 100;
  ctx.num_edges = 4;

  const float floored = floor_exp.ScoreEdge(0.001f, -0.5f, 0, ctx);
  const float non_floored = floor_exp.ScoreEdge(0.9f, 0.5f, 10, ctx);
  EXPECT_GT(floored, non_floored);
  EXPECT_EQ(floor_exp.EstimatedVisitsToChangeBest(0.001f, -0.5f, 0, 1.0f, ctx),
            1);

  ctx.is_root = false;
  PuctExploration plain_puct;
  const float decayed_s = floor_exp.ScoreEdge(0.0f, 0.0f, 0, ctx);
  const float plain_s = plain_puct.ScoreEdge(0.0f, 0.0f, 0, ctx);
  EXPECT_GT(decayed_s, plain_s);
}

// --- Phase 4 (#2522) standalone Node, soft bounds, GHI, shaping, final pick,
//     and bound-aware PUCT tests ---

TEST(ModularSearchTest, NodeTbBoundProvenanceAndClearOnMakeNotTerminal) {
  auto tree = MakeRootWithMoves({{"e2e4", 1.0f}});
  Node* root = tree->GetCurrentHead();
  Node* child = root->Edges().GetOrSpawnNode(root);

  EXPECT_FALSE(child->IsTbBound());
  EXPECT_FALSE(child->HasTbProvenance());
  EXPECT_FALSE(child->HasTightenedBounds());

  child->SetBounds(GameResult::WHITE_WON, GameResult::WHITE_WON,
                   /*tb_bound=*/true);
  EXPECT_TRUE(child->IsTbBound());
  EXPECT_TRUE(child->HasTbProvenance());
  EXPECT_TRUE(child->HasTightenedBounds());
  EXPECT_FALSE(child->IsTerminal());

  child->ClearBounds();
  EXPECT_FALSE(child->IsTbBound());
  EXPECT_FALSE(child->HasTightenedBounds());

  child->MakeTerminal(GameResult::WHITE_WON, 5.0f, Node::Terminal::Tablebase);
  EXPECT_TRUE(child->IsTbTerminal());
  EXPECT_TRUE(child->HasTbProvenance());

  child->MakeNotTerminal();
  EXPECT_FALSE(child->IsTerminal());
  EXPECT_FALSE(child->IsTbBound());
  EXPECT_FALSE(child->HasTightenedBounds());
}

TEST(ModularSearchTest, MakeMoveClearsNonTerminalSoftBounds) {
  auto tree = MakeRootWithMoves({{"e2e4", 0.5f}, {"d2d4", 0.5f}});
  Node* root = tree->GetCurrentHead();
  Node* e4 = root->Edges().GetOrSpawnNode(root);
  e4->SetBounds(GameResult::WHITE_WON, GameResult::WHITE_WON,
                /*tb_bound=*/true);
  ASSERT_TRUE(e4->HasTightenedBounds());
  ASSERT_TRUE(e4->IsTbBound());

  tree->MakeMove(tree->HeadPosition().GetBoard().ParseMove("e2e4"));
  Node* new_head = tree->GetCurrentHead();
  EXPECT_FALSE(new_head->IsTerminal());
  EXPECT_FALSE(new_head->IsTbBound());
  EXPECT_FALSE(new_head->HasTightenedBounds());
}

TEST(ModularSearchTest, SoftBoundedTbWinPropagatesWithoutHardCollapsingParent) {
  auto tree = MakeRootWithMoves({{"e2e4", 0.5f}, {"d2d4", 0.5f}});
  Node* root = tree->GetCurrentHead();
  AddVisits(root, 0, 0.98f, 0.0f, 12.0f, 3);
  AddVisits(root, 1, 0.10f, 0.5f, 20.0f, 2);
  auto it = root->Edges();
  it.node()->SetBounds(GameResult::WHITE_WON, GameResult::WHITE_WON,
                       /*tb_bound=*/true);

  int n_to_fix = 0;
  float v_delta = 0.0f, d_delta = 0.0f, m_delta = 0.0f;
  EXPECT_TRUE(MaybeSetBoundsModular(root, /*m=*/12.0f, /*refine_terminal=*/true,
                                    /*syzygy_soft_bounds=*/true, &n_to_fix,
                                    &v_delta, &d_delta, &m_delta));
  // Soft win must NOT hard-collapse the parent; it propagates exact soft bounds
  // with tb_bound_ = true.
  EXPECT_FALSE(root->IsTerminal());
  EXPECT_EQ(root->GetBounds(),
            (Node::Bounds{GameResult::BLACK_WON, GameResult::BLACK_WON}));
  EXPECT_TRUE(root->IsTbBound());
  EXPECT_EQ(n_to_fix, 0);
}

TEST(ModularSearchTest, SeededSoftBoundNotWidenedByLooserPartialBound) {
  auto tree = MakeRootWithMoves({{"e2e4", 0.5f}, {"d2d4", 0.5f}});
  Node* root = tree->GetCurrentHead();
  // Seed exact soft TB loss on root; child 0 is a hard draw, child 1 unvisited.
  root->SetBounds(GameResult::BLACK_WON, GameResult::BLACK_WON,
                  /*tb_bound=*/true);
  AddVisits(root, 0, 0.0f, 1.0f, 4.0f, 2);
  root->Edges().node()->MakeTerminal(GameResult::DRAW, 4.0f,
                                     Node::Terminal::EndOfGame);
  // Child 0 (DRAW) + child 1 (unvisited -> WHITE_WON) yields parent partial
  // bound (BLACK_WON, DRAW), which is strictly wider than (BLACK_WON, BLACK_WON).
  int n_to_fix = 0;
  float v_delta = 0.0f, d_delta = 0.0f, m_delta = 0.0f;
  EXPECT_FALSE(MaybeSetBoundsModular(root, /*m=*/4.0f, /*refine_terminal=*/true,
                                     /*syzygy_soft_bounds=*/true, &n_to_fix,
                                     &v_delta, &d_delta, &m_delta));
  EXPECT_EQ(root->GetBounds(),
            (Node::Bounds{GameResult::BLACK_WON, GameResult::BLACK_WON}));
  EXPECT_TRUE(root->IsTbBound());
}

TEST(ModularSearchTest, DisjointDrawOverridesHistoryBlindTbLoss) {
  auto tree = MakeRootWithMoves({{"e2e4", 1.0f}});
  Node* root = tree->GetCurrentHead();
  // Root was seeded as WHITE_WON (loss for root's mover) by history-blind TB,
  // but its only child is a hard EndOfGame draw -> parent is DRAW, disjoint
  // from (WHITE_WON, WHITE_WON), and must collapse to hard DRAW!
  root->SetBounds(GameResult::WHITE_WON, GameResult::WHITE_WON,
                  /*tb_bound=*/true);
  AddVisits(root, 0, 0.0f, 1.0f, 2.0f, 2);
  root->Edges().node()->MakeTerminal(GameResult::DRAW, 2.0f,
                                     Node::Terminal::EndOfGame);

  int n_to_fix = 0;
  float v_delta = 0.0f, d_delta = 0.0f, m_delta = 0.0f;
  EXPECT_TRUE(MaybeSetBoundsModular(root, /*m=*/2.0f, /*refine_terminal=*/true,
                                    /*syzygy_soft_bounds=*/true, &n_to_fix,
                                    &v_delta, &d_delta, &m_delta));
  EXPECT_TRUE(root->IsTerminal());
  EXPECT_EQ(root->GetBounds(),
            (Node::Bounds{GameResult::DRAW, GameResult::DRAW}));
  EXPECT_FALSE(root->IsTbTerminal());
}

TEST(ModularSearchTest, RevertTwoFoldClearsAncestorSoftBounds) {
  NodeTree tree;
  tree.ResetToPosition(ChessBoard::kStartposFen, {});
  Node* root = tree.GetCurrentHead();
  root->CreateEdges({MakeWhiteMove("e2e4")});
  ASSERT_TRUE(root->TryStartScoreUpdate());
  root->FinalizeScoreUpdate(0.0f, 0.0f, 10.0f, 1);

  Node* mid = root->Edges().GetOrSpawnNode(root);
  mid->CreateEdges({MakeWhiteMove("e7e5")});
  mid->SetBounds(GameResult::BLACK_WON, GameResult::DRAW, /*tb_bound=*/false);
  ASSERT_TRUE(mid->TryStartScoreUpdate());
  mid->FinalizeScoreUpdate(0.0f, 0.5f, 8.0f, 1);

  Node* leaf = mid->Edges().GetOrSpawnNode(mid);
  leaf->MakeTerminal(GameResult::DRAW, 4.0f, Node::Terminal::TwoFold);
  ASSERT_TRUE(leaf->TryStartScoreUpdate());
  leaf->FinalizeScoreUpdate(0.0f, 1.0f, 4.0f, 1);
  ASSERT_TRUE(mid->HasTightenedBounds());

  DummyBackend backend;
  ModularOptions opts;
  opts.Mutable()->Set<bool>(kSyzygySoftBoundsId, true);
  Search search(tree, &backend, std::make_unique<NullUciResponder>(), {},
                std::chrono::steady_clock::now(),
                std::make_unique<ChainedSearchStopper>(), false, false,
                opts.Get(), nullptr);
  SearchWorker worker(&search, search.GetParams());

  // Depth 2 < cycle length 4 -> reverts TwoFold and clears ancestor soft bound.
  ModularSearchTestPeer::EnsureTwoFoldCorrect(worker, leaf, /*depth=*/2);
  EXPECT_FALSE(leaf->IsTerminal());
  EXPECT_FALSE(mid->HasTightenedBounds());
}

TEST(ModularSearchTest, BandedTbShapingPreservesOrderingForWinsAndLosses) {
  NodeTree tree;
  tree.ResetToPosition(ChessBoard::kStartposFen, {});
  Node* root = tree.GetCurrentHead();
  root->CreateEdges({MakeWhiteMove("e2e4"), MakeWhiteMove("d2d4")});

  auto it = root->Edges();
  Node* win_node = it.GetOrSpawnNode(root);
  win_node->CreateEdges({MakeWhiteMove("e7e5")});
  win_node->SetBounds(GameResult::WHITE_WON, GameResult::WHITE_WON,
                      /*tb_bound=*/true);
  ++it;
  Node* loss_node = it.GetOrSpawnNode(root);
  loss_node->CreateEdges({MakeWhiteMove("e7e5")});
  loss_node->SetBounds(GameResult::BLACK_WON, GameResult::BLACK_WON,
                       /*tb_bound=*/true);

  DummyBackend backend;
  ModularOptions opts;
  opts.Mutable()->Set<bool>(kSyzygySoftBoundsId, true);
  Search search(tree, &backend, std::make_unique<NullUciResponder>(), {},
                std::chrono::steady_clock::now(),
                std::make_unique<ChainedSearchStopper>(), false, false,
                opts.Get(), nullptr);
  SearchWorker worker(&search, search.GetParams());

  const auto w_lo =
      ModularSearchTestPeer::Fetch(worker, win_node, -1.0f, 0.0f, 10.0f, 1);
  const auto w_mid =
      ModularSearchTestPeer::Fetch(worker, win_node, 0.0f, 0.5f, 10.0f, 1);
  const auto w_hi =
      ModularSearchTestPeer::Fetch(worker, win_node, 1.0f, 0.0f, 10.0f, 1);
  EXPECT_FLOAT_EQ(w_lo.q, 0.96f);
  EXPECT_FLOAT_EQ(w_mid.q, 0.98f);
  EXPECT_FLOAT_EQ(w_hi.q, 1.00f);
  EXPECT_FLOAT_EQ(w_mid.d, 0.0f);

  const auto l_lo =
      ModularSearchTestPeer::Fetch(worker, loss_node, -1.0f, 0.0f, 10.0f, 1);
  const auto l_mid =
      ModularSearchTestPeer::Fetch(worker, loss_node, 0.0f, 0.5f, 10.0f, 1);
  const auto l_hi =
      ModularSearchTestPeer::Fetch(worker, loss_node, 1.0f, 0.0f, 10.0f, 1);
  EXPECT_FLOAT_EQ(l_lo.q, -1.00f);
  EXPECT_FLOAT_EQ(l_mid.q, -0.98f);
  EXPECT_FLOAT_EQ(l_hi.q, -0.96f);
  EXPECT_FLOAT_EQ(l_mid.d, 0.0f);
}

TEST(ModularSearchTest, FinalRootSelectionOrdersProvenWinsAndRespectsMinVisits) {
  auto tree =
      MakeRootWithMoves({{"e2e4", 0.5f}, {"d2d4", 0.3f}, {"c2c4", 0.2f}});
  Node* root = tree->GetCurrentHead();
  // e2e4: unproven rival with 500 visits
  AddVisits(root, 0, 0.95f, 0.0f, 8.0f, 500);
  // d2d4: soft TB win, N=10, M=12
  AddVisits(root, 1, 0.97f, 0.0f, 12.0f, 10);
  // c2c4: soft TB win, N=3, M=6 (shorter M and N >= 2 -> must win!)
  AddVisits(root, 2, 0.96f, 0.0f, 6.0f, 3);
  int idx = 0;
  for (auto& edge : root->Edges()) {
    if (idx == 1 || idx == 2) {
      edge.node()->SetBounds(GameResult::WHITE_WON, GameResult::WHITE_WON,
                             /*tb_bound=*/true);
    }
    ++idx;
  }

  VisitsMoveSelector selector;
  // Live ordering still picks unproven e2e4 by visits.
  auto live = selector.OrderChildren(root, 3, /*is_root=*/true, 0.0f, {});
  ASSERT_EQ(live.size(), 3u);
  EXPECT_EQ(live[0].GetMove().ToString(false), "e2e4");

  // Final ordering prefers shortest-M mature soft TB win (c2c4), then d2d4.
  auto final_order = selector.OrderFinalRootChildren(
      root, 3, 0.0f, {}, /*prefer_soft_tb_wins=*/true);
  ASSERT_EQ(final_order.size(), 3u);
  EXPECT_EQ(final_order[0].GetMove().ToString(false), "c2c4");
  EXPECT_EQ(final_order[1].GetMove().ToString(false), "d2d4");
  EXPECT_EQ(final_order[2].GetMove().ToString(false), "e2e4");

  // Immature soft M (N == 1) must fall back to visits instead of M!
  auto tree2 = MakeRootWithMoves({{"e2e4", 0.5f}, {"d2d4", 0.5f}});
  Node* root2 = tree2->GetCurrentHead();
  AddVisits(root2, 0, 0.97f, 0.0f, 20.0f, 10);
  AddVisits(root2, 1, 0.97f, 0.0f, 2.0f, 1);  // N == 1 (immature)
  for (auto& edge : root2->Edges()) {
    edge.node()->SetBounds(GameResult::WHITE_WON, GameResult::WHITE_WON,
                           /*tb_bound=*/true);
  }
  auto immature_order = selector.OrderFinalRootChildren(
      root2, 2, 0.0f, {}, /*prefer_soft_tb_wins=*/true);
  EXPECT_EQ(immature_order[0].GetMove().ToString(false), "e2e4");
}

TEST(ModularSearchTest, FinalSendUciInfoSaturatesSoftTbWinWithoutFakeMate) {
  NodeTree tree;
  tree.ResetToPosition(ChessBoard::kStartposFen, {});
  Node* root = tree.GetCurrentHead();
  root->CreateEdges({MakeWhiteMove("e2e4"), MakeWhiteMove("d2d4")});
  ASSERT_TRUE(root->TryStartScoreUpdate());
  root->FinalizeScoreUpdate(0.0f, 0.0f, 15.0f, 1);

  auto it = root->Edges();
  Node* unproven = it.GetOrSpawnNode(root);
  for (int i = 0; i < 50; ++i) {
    ASSERT_TRUE(unproven->TryStartScoreUpdate());
    unproven->FinalizeScoreUpdate(0.3f, 0.4f, 20.0f, 1);
  }
  ++it;
  Node* soft_win = it.GetOrSpawnNode(root);
  soft_win->SetBounds(GameResult::WHITE_WON, GameResult::WHITE_WON,
                      /*tb_bound=*/true);
  for (int i = 0; i < 5; ++i) {
    ASSERT_TRUE(soft_win->TryStartScoreUpdate());
    soft_win->FinalizeScoreUpdate(0.97f, 0.0f, 10.0f, 1);
  }

  std::vector<ThinkingInfo> captured;
  DummyBackend backend;
  ModularOptions opts;
  opts.Mutable()->Set<bool>(kSyzygySoftBoundsId, true);
  Search search(tree, &backend,
                std::make_unique<CapturingUciResponder>(&captured), {},
                std::chrono::steady_clock::now(),
                std::make_unique<ChainedSearchStopper>(), false, false,
                opts.Get(), nullptr);

  ModularSearchTestPeer::FinalSendUciInfo(search);
  ASSERT_EQ(captured.size(), 1u);
  EXPECT_EQ(captured[0].pv.front().ToString(false), "d2d4");
  EXPECT_FALSE(captured[0].mate.has_value());
  ASSERT_TRUE(captured[0].score.has_value());
  EXPECT_GE(*captured[0].score, 12000);
  ASSERT_TRUE(captured[0].wdl.has_value());
  EXPECT_EQ(captured[0].wdl->w, 1000);
  EXPECT_EQ(captured[0].wdl->d, 0);
  EXPECT_EQ(captured[0].wdl->l, 0);
}

TEST(ModularSearchTest, PuctBoundAwareRootSustainAndDeepNoveltyRelease) {
  // Root: tier bonus is sustained past novelty visits (N=64 vs N=64).
  NodeTree root_tree;
  root_tree.ResetToPosition(ChessBoard::kStartposFen, {});
  Node* root = root_tree.GetCurrentHead();
  root->CreateEdges({MakeWhiteMove("e2e4"), MakeWhiteMove("d2d4")});
  auto pit = root->Edges();
  pit.edge()->SetP(0.5f);
  ++pit;
  pit.edge()->SetP(0.5f);
  root->SortEdges();
  for (int i = 0; i < 601; ++i) {
    ASSERT_TRUE(root->TryStartScoreUpdate());
    root->FinalizeScoreUpdate(0.0f, 0.0f, 15.0f, 1);
  }

  auto rit = root->Edges();
  Node* rival = rit.GetOrSpawnNode(root);
  rival->CreateEdges({MakeWhiteMove("e7e5")});
  for (int i = 0; i < 300; ++i) {
    ASSERT_TRUE(rival->TryStartScoreUpdate());
    rival->FinalizeScoreUpdate(0.99f, 0.0f, 14.0f, 1);
  }
  ++rit;
  Node* soft = rit.GetOrSpawnNode(root);
  soft->SetBounds(GameResult::WHITE_WON, GameResult::WHITE_WON,
                  /*tb_bound=*/true);
  soft->CreateEdges({MakeWhiteMove("e7e5")});
  for (int i = 0; i < 300; ++i) {
    ASSERT_TRUE(soft->TryStartScoreUpdate());
    soft->FinalizeScoreUpdate(0.97f, 0.0f, 12.0f, 1);
  }

  DummyBackend backend;
  ModularOptions opts;
  opts.Mutable()->Set<bool>(kSyzygySoftBoundsId, true);
  opts.Mutable()->Set<std::string>(kExplorationId, "puct-bound-aware");
  opts.Mutable()->Set<float>(kLeaderCommitBonusId, 0.0f);  // Isolate tier bonus.
  Search search(root_tree, &backend, std::make_unique<NullUciResponder>(), {},
                std::chrono::steady_clock::now(),
                std::make_unique<ChainedSearchStopper>(), false, false,
                opts.Get(), nullptr);
  SearchWorker worker(&search, search.GetParams());

  Node* picked = ModularSearchTestPeer::FirstPick(worker, root);
  ASSERT_NE(picked, nullptr);
  EXPECT_EQ(picked->GetParent(), soft);

  // Below root: tier bonus active at N=5 < 8, released at N=10 >= 8.
  NodeTree deep_tree;
  deep_tree.ResetToPosition(ChessBoard::kStartposFen, {});
  Node* droot = deep_tree.GetCurrentHead();
  droot->CreateEdges({MakeWhiteMove("e2e4")});
  Node* x = droot->Edges().GetOrSpawnNode(droot);
  x->CreateEdges({MakeWhiteMove("d7d5"), MakeWhiteMove("c7c5")});
  auto xpit = x->Edges();
  xpit.edge()->SetP(0.8f);
  ++xpit;
  xpit.edge()->SetP(0.2f);
  x->SortEdges();
  for (int i = 0; i < 51; ++i) {
    ASSERT_TRUE(x->TryStartScoreUpdate());
    x->FinalizeScoreUpdate(0.0f, 0.0f, 15.0f, 1);
  }
  auto xit = x->Edges();
  Node* d_rival = xit.GetOrSpawnNode(x);
  d_rival->CreateEdges({MakeWhiteMove("e4e5")});
  for (int i = 0; i < 40; ++i) {
    ASSERT_TRUE(d_rival->TryStartScoreUpdate());
    d_rival->FinalizeScoreUpdate(0.99f, 0.0f, 14.0f, 1);
  }
  ++xit;
  Node* d_soft = xit.GetOrSpawnNode(x);
  d_soft->SetBounds(GameResult::WHITE_WON, GameResult::WHITE_WON,
                    /*tb_bound=*/true);
  d_soft->CreateEdges({MakeWhiteMove("e4e5")});
  for (int i = 0; i < 5; ++i) {
    ASSERT_TRUE(d_soft->TryStartScoreUpdate());
    d_soft->FinalizeScoreUpdate(0.97f, 0.0f, 12.0f, 1);
  }

  Search deep_search(deep_tree, &backend, std::make_unique<NullUciResponder>(),
                     {}, std::chrono::steady_clock::now(),
                     std::make_unique<ChainedSearchStopper>(), false, false,
                     opts.Get(), nullptr);
  SearchWorker deep_worker(&deep_search, deep_search.GetParams());

  Node* p1 = ModularSearchTestPeer::FirstPick(deep_worker, x);
  ASSERT_NE(p1, nullptr);
  EXPECT_EQ(p1->GetParent(), d_soft);

  for (int i = 0; i < 5; ++i) {
    ASSERT_TRUE(d_soft->TryStartScoreUpdate());
    d_soft->FinalizeScoreUpdate(0.97f, 0.0f, 12.0f, 1);
  }
  Node* p2 = ModularSearchTestPeer::FirstPick(deep_worker, x);
  ASSERT_NE(p2, nullptr);
  EXPECT_EQ(p2->GetParent(), d_rival);
}

TEST(ModularSearchTest, PuctBoundAwareRootAndDeepFloorAndRelease) {
  NodeTree tree;
  tree.ResetToPosition(ChessBoard::kStartposFen, {});
  Node* root = tree.GetCurrentHead();
  root->CreateEdges(
      {MakeWhiteMove("e2e4"), MakeWhiteMove("d2d4"), MakeWhiteMove("c2c4")});
  auto pit = root->Edges();
  pit.edge()->SetP(0.45f);
  ++pit;
  pit.edge()->SetP(0.45f);
  ++pit;
  pit.edge()->SetP(0.10f);
  root->SortEdges();
  for (int i = 0; i < 604; ++i) {
    ASSERT_TRUE(root->TryStartScoreUpdate());
    root->FinalizeScoreUpdate(0.0f, 0.0f, 15.0f, 1);
  }
  auto rit = root->Edges();
  Node* hot1 = rit.GetOrSpawnNode(root);
  hot1->CreateEdges({MakeWhiteMove("e7e5")});
  for (int i = 0; i < 300; ++i) {
    ASSERT_TRUE(hot1->TryStartScoreUpdate());
    hot1->FinalizeScoreUpdate(0.6f, 0.0f, 14.0f, 1);
  }
  ++rit;
  Node* hot2 = rit.GetOrSpawnNode(root);
  hot2->CreateEdges({MakeWhiteMove("e7e5")});
  for (int i = 0; i < 300; ++i) {
    ASSERT_TRUE(hot2->TryStartScoreUpdate());
    hot2->FinalizeScoreUpdate(0.5f, 0.0f, 14.0f, 1);
  }
  ++rit;
  Node* neglected = rit.GetOrSpawnNode(root);
  neglected->CreateEdges({MakeWhiteMove("e7e5")});
  for (int i = 0; i < 3; ++i) {
    ASSERT_TRUE(neglected->TryStartScoreUpdate());
    neglected->FinalizeScoreUpdate(-0.5f, 0.0f, 12.0f, 1);
  }

  DummyBackend backend;
  ModularOptions opts;
  opts.Mutable()->Set<bool>(kSyzygySoftBoundsId, true);
  opts.Mutable()->Set<std::string>(kExplorationId, "puct-bound-aware");
  Search search(tree, &backend, std::make_unique<NullUciResponder>(), {},
                std::chrono::steady_clock::now(),
                std::make_unique<ChainedSearchStopper>(), false, false,
                opts.Get(), nullptr);
  SearchWorker worker(&search, search.GetParams());

  Node* p1 = ModularSearchTestPeer::FirstPick(worker, root);
  ASSERT_NE(p1, nullptr);
  EXPECT_EQ(p1->GetParent(), neglected);

  for (int i = 0; i < 253; ++i) {
    ASSERT_TRUE(neglected->TryStartScoreUpdate());
    neglected->FinalizeScoreUpdate(-0.5f, 0.0f, 12.0f, 1);
  }
  Node* p2 = ModularSearchTestPeer::FirstPick(worker, root);
  ASSERT_NE(p2, nullptr);
  EXPECT_EQ(p2->GetParent(), hot1);

  // Deep floor under an exact soft-bounded node expands unvisited child first.
  NodeTree dtree;
  dtree.ResetToPosition(ChessBoard::kStartposFen, {});
  Node* droot = dtree.GetCurrentHead();
  droot->CreateEdges({MakeWhiteMove("e2e4")});
  Node* soft_parent = droot->Edges().GetOrSpawnNode(droot);
  soft_parent->SetBounds(GameResult::WHITE_WON, GameResult::WHITE_WON,
                         /*tb_bound=*/true);
  ASSERT_TRUE(soft_parent->TryStartScoreUpdate());
  soft_parent->FinalizeScoreUpdate(0.9f, 0.0f, 11.0f, 1);
  soft_parent->CreateEdges({MakeWhiteMove("d7d5"), MakeWhiteMove("c7c5")});
  auto spit = soft_parent->Edges();
  spit.edge()->SetP(0.99f);
  ++spit;
  spit.edge()->SetP(0.01f);
  soft_parent->SortEdges();
  auto sit = soft_parent->Edges();
  Node* hot_child = sit.GetOrSpawnNode(soft_parent);
  hot_child->CreateEdges({MakeWhiteMove("e4e5")});
  for (int i = 0; i < 100; ++i) {
    ASSERT_TRUE(hot_child->TryStartScoreUpdate());
    hot_child->FinalizeScoreUpdate(0.9f, 0.0f, 14.0f, 1);
  }
  ++sit;
  Node* cold_child = sit.GetOrSpawnNode(soft_parent);
  cold_child->CreateEdges({MakeWhiteMove("e4e5")});

  Search dsearch(dtree, &backend, std::make_unique<NullUciResponder>(), {},
                 std::chrono::steady_clock::now(),
                 std::make_unique<ChainedSearchStopper>(), false, false,
                 opts.Get(), nullptr);
  SearchWorker dworker(&dsearch, dsearch.GetParams());

  EXPECT_EQ(ModularSearchTestPeer::FirstPick(dworker, soft_parent), cold_child);
  // FirstPick started the visit on cold_child (n_in_flight == 1); finalize it
  // so cold_child reaches N == 1 and the deep floor releases.
  cold_child->FinalizeScoreUpdate(0.0f, 0.0f, 12.0f, 1);
  ASSERT_EQ(cold_child->GetN(), 1u);
  Node* after_visit = ModularSearchTestPeer::FirstPick(dworker, soft_parent);
  ASSERT_NE(after_visit, nullptr);
  EXPECT_EQ(after_visit->GetParent(), hot_child);
}

TEST(ModularSearchTest, PuctBoundAwareProveFirstCapIgnoresSoftLossAndCapsRival) {
  NodeTree tree;
  tree.ResetToPosition(ChessBoard::kStartposFen, {});
  Node* root = tree.GetCurrentHead();
  root->CreateEdges({MakeWhiteMove("e2e4"), MakeWhiteMove("d2d4")});
  auto pit = root->Edges();
  pit.edge()->SetP(0.9f);
  ++pit;
  pit.edge()->SetP(0.1f);
  root->SortEdges();
  for (int i = 0; i < 2301; ++i) {
    ASSERT_TRUE(root->TryStartScoreUpdate());
    root->FinalizeScoreUpdate(0.0f, 0.0f, 15.0f, 1);
  }
  auto rit = root->Edges();
  Node* rival = rit.GetOrSpawnNode(root);
  rival->CreateEdges({MakeWhiteMove("e7e5")});
  for (int i = 0; i < 2000; ++i) {
    ASSERT_TRUE(rival->TryStartScoreUpdate());
    rival->FinalizeScoreUpdate(0.99f, 0.0f, 14.0f, 1);
  }
  ++rit;
  Node* second = rit.GetOrSpawnNode(root);
  second->CreateEdges({MakeWhiteMove("e7e5")});
  for (int i = 0; i < 300; ++i) {
    ASSERT_TRUE(second->TryStartScoreUpdate());
    second->FinalizeScoreUpdate(0.10f, 0.0f, 12.0f, 1);
  }

  DummyBackend backend;
  ModularOptions opts;
  opts.Mutable()->Set<bool>(kSyzygySoftBoundsId, true);
  opts.Mutable()->Set<std::string>(kExplorationId, "puct-bound-aware");
  Search search(tree, &backend, std::make_unique<NullUciResponder>(), {},
                std::chrono::steady_clock::now(),
                std::make_unique<ChainedSearchStopper>(), false, false,
                opts.Get(), nullptr);
  SearchWorker worker(&search, search.GetParams());

  // Soft LOSS on second must NOT arm prove-first cap or leader commit!
  second->SetBounds(GameResult::BLACK_WON, GameResult::BLACK_WON,
                    /*tb_bound=*/true);
  Node* pick_loss = ModularSearchTestPeer::FirstPick(worker, root);
  ASSERT_NE(pick_loss, nullptr);
  EXPECT_EQ(pick_loss->GetParent(), rival);

  // Soft WIN on second DOES arm prove-first cap and skips capped rival.
  second->SetBounds(GameResult::WHITE_WON, GameResult::WHITE_WON,
                    /*tb_bound=*/true);
  Node* pick_win = ModularSearchTestPeer::FirstPick(worker, root);
  ASSERT_NE(pick_win, nullptr);
  EXPECT_EQ(pick_win->GetParent(), second);
}

TEST(ModularSearchTest, PuctBoundAwareLeaderCommitAndCatchUpExemption) {
  NodeTree tree;
  tree.ResetToPosition(ChessBoard::kStartposFen, {});
  Node* root = tree.GetCurrentHead();
  root->CreateEdges({MakeWhiteMove("e2e4"), MakeWhiteMove("d2d4")});
  auto pit = root->Edges();
  pit.edge()->SetP(0.8f);
  ++pit;
  pit.edge()->SetP(0.1f);
  root->SortEdges();
  for (int i = 0; i < 651; ++i) {
    ASSERT_TRUE(root->TryStartScoreUpdate());
    root->FinalizeScoreUpdate(0.0f, 0.0f, 15.0f, 1);
  }
  auto rit = root->Edges();
  EdgeAndNode rival_edge = rit;
  Node* rival = rit.GetOrSpawnNode(root);
  rival->SetBounds(GameResult::WHITE_WON, GameResult::WHITE_WON,
                   /*tb_bound=*/true);
  rival->CreateEdges({MakeWhiteMove("e7e5")});
  for (int i = 0; i < 400; ++i) {
    ASSERT_TRUE(rival->TryStartScoreUpdate());
    rival->FinalizeScoreUpdate(0.99f, 0.0f, 14.0f, 1);
  }
  ++rit;
  Node* leader = rit.GetOrSpawnNode(root);
  leader->SetBounds(GameResult::WHITE_WON, GameResult::WHITE_WON,
                    /*tb_bound=*/true);
  leader->CreateEdges({MakeWhiteMove("e7e5")});
  for (int i = 0; i < 260; ++i) {
    ASSERT_TRUE(leader->TryStartScoreUpdate());
    leader->FinalizeScoreUpdate(0.90f, 0.0f, 4.0f, 1);
  }

  DummyBackend backend;
  ModularOptions opts;
  opts.Mutable()->Set<bool>(kSyzygySoftBoundsId, true);
  opts.Mutable()->Set<std::string>(kExplorationId, "puct-bound-aware");
  Search search(tree, &backend, std::make_unique<NullUciResponder>(), {},
                std::chrono::steady_clock::now(),
                std::make_unique<ChainedSearchStopper>(), false, false,
                opts.Get(), nullptr);
  SearchWorker worker(&search, search.GetParams());

  // Even when remaining playouts (10) < (400 - 260), leader is exempt from the
  // root catch-up guard and still gets picked via leader commit!
  ModularSearchTestPeer::SetCurrentBestAndRemainingPlayouts(
      search, worker, EdgeAndNode(rival_edge.edge(), rival),
      /*remaining_playouts=*/10);
  Node* picked = ModularSearchTestPeer::FirstPick(worker, root);
  ASSERT_NE(picked, nullptr);
  EXPECT_EQ(picked->GetParent(), leader);
}

}  // namespace
}  // namespace modular
}  // namespace lczero

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  lczero::InitializeMagicBitboards();
  return RUN_ALL_TESTS();
}
