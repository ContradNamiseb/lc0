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
                     float m, uint16_t depth, int multivisit = 1,
                     bool defer_recalc = false) {
    SearchWorker::NodeToProcess ntp =
        SearchWorker::NodeToProcess::Visit(leaf, depth);
    ntp.eval->q = q;
    ntp.eval->d = d;
    ntp.eval->m = m;
    ntp.multivisit = multivisit;
    SharedMutex::Lock lock(worker.search_->nodes_mutex_);
    worker.DoBackupUpdateSingleNode(ntp, defer_recalc);
  }

  static void FlushRecalc(SearchWorker& worker) {
    SharedMutex::Lock lock(worker.search_->nodes_mutex_);
    worker.FlushRecalculationCandidates();
  }

  static EdgeAndNode CurrentBestEdge(const Search& search) {
    SharedMutex::SharedLock lock(search.nodes_mutex_);
    return search.current_best_edge_;
  }

  static IterationStats PopulateStats(Search& search) {
    IterationStats stats;
    search.PopulateCommonIterationStats(&stats);
    return stats;
  }

  static std::vector<Node*> MultiPick(SearchWorker& worker, Node* parent,
                                      int collision_limit) {
    std::vector<SearchWorker::NodeToProcess> receiver;
    SearchWorker::TaskWorkspace workspace;
    const std::vector<Move> no_moves;
    worker.PickNodesToExtendTask(parent, 0, collision_limit, no_moves,
                                 &receiver, &workspace);
    std::vector<Node*> picked;
    for (auto& ntp : receiver) {
      if (!ntp.IsCollision()) picked.push_back(ntp.node);
    }
    return picked;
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
  EXPECT_TRUE(floor_exp.UsesBoundAwareHooks());

  auto tree = MakeRootWithMoves({{"e2e4", 0.9f}, {"d2d4", 0.1f}});
  Node* root = tree->GetCurrentHead();
  AddVisits(root, 0, 0.5f, 0.0f, 1.0f, 10);

  ExplorationParentContext ctx;
  ctx.is_root = true;
  ctx.puct_mult = 5.0f;
  ctx.parent_n = 100;
  ctx.num_edges = 4;

  auto it = root->Edges();
  EdgeAndNode visited_edge = it;
  ++it;
  EdgeAndNode unvisited_edge = it;
  const float floored =
      floor_exp.ScoreEdge(0.001f, -0.5f, 0, ctx) +
      floor_exp.DynamicEdgeBonus(unvisited_edge, /*n_started=*/0, ctx);
  const float non_floored =
      floor_exp.ScoreEdge(0.9f, 0.5f, 10, ctx) +
      floor_exp.DynamicEdgeBonus(visited_edge, /*n_started=*/10, ctx);
  EXPECT_GT(floored, non_floored);
  // Once 1 visit is in flight on an unvisited edge, collision-free bonus drops.
  EXPECT_FLOAT_EQ(
      floor_exp.DynamicEdgeBonus(unvisited_edge, /*n_started=*/1, ctx), 0.0f);
  EXPECT_EQ(floor_exp.EstimatedVisitsToChangeBest(0.001f, -0.5f, 0, 1.0f, ctx),
            1);

  ctx.is_root = false;
  PuctExploration plain_puct;
  const float decayed_s = floor_exp.ScoreEdge(0.0f, 0.0f, 0, ctx);
  const float plain_s = plain_puct.ScoreEdge(0.0f, 0.0f, 0, ctx);
  EXPECT_GT(decayed_s, plain_s);

  // With policy_decay == 0, interior nodes do not need a full edge scan.
  PuctFloorExploration no_decay(/*root_floor_visits=*/8, /*policy_decay=*/0.0f);
  EXPECT_TRUE(no_decay.NeedsFullEdgeScan(root, /*is_root=*/true));
  EXPECT_FALSE(no_decay.NeedsFullEdgeScan(root, /*is_root=*/false));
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
                  /*tb_bound=*/true, /*tb_seeded=*/true);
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
  EXPECT_TRUE(root->IsTbSeeded());
}

TEST(ModularSearchTest, DisjointDrawOverridesHistoryBlindTbLoss) {
  auto tree = MakeRootWithMoves({{"e2e4", 1.0f}});
  Node* root = tree->GetCurrentHead();
  // Root was seeded as WHITE_WON (loss for root's mover) by history-blind TB,
  // but its only child is a hard EndOfGame draw -> parent is DRAW, disjoint
  // from (WHITE_WON, WHITE_WON), and must collapse to hard DRAW!
  root->SetBounds(GameResult::WHITE_WON, GameResult::WHITE_WON,
                  /*tb_bound=*/true, /*tb_seeded=*/true);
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

// --- Audit solidification regression tests (Patches 1-5) ---

TEST(ModularSearchTest, MakeNotTerminalResetsLeafAccumulatorsAndInteriorM) {
  auto tree = MakeRootWithMoves({{"e2e4", 0.5f}, {"d2d4", 0.5f}});
  Node* root = tree->GetCurrentHead();
  Node* leaf = root->Edges().GetOrSpawnNode(root);
  leaf->MakeTerminal(GameResult::WHITE_WON, 7.0f, Node::Terminal::EndOfGame);
  leaf->MakeNotTerminal();
  EXPECT_FALSE(leaf->IsTerminal());
  EXPECT_EQ(leaf->GetN(), 0u);
  EXPECT_FLOAT_EQ(leaf->GetWL(), 0.0f);
  EXPECT_FLOAT_EQ(leaf->GetD(), 0.0f);
  EXPECT_FLOAT_EQ(leaf->GetM(), 0.0f);

  // Interior node with visited children recomputes wl, d, and m.
  AddVisits(root, 0, 0.5f, 0.2f, 11.0f, 3);
  root->MakeTerminal(GameResult::WHITE_WON, 2.0f, Node::Terminal::EndOfGame);
  root->MakeNotTerminal();
  EXPECT_EQ(root->GetN(), 4u);
  // (2.0 + 3 * (11.0 + 1.0)) / 4 = 38 / 4 = 9.5
  EXPECT_NEAR(root->GetM(), 9.5f, 1e-5f);
}

TEST(ModularSearchTest, ReleaseChildrenClearsSolidFlagAndFlushesCleanly) {
  auto tree = MakeRootWithMoves({{"e2e4", 0.6f}, {"d2d4", 0.4f}});
  Node* root = tree->GetCurrentHead();
  AddVisits(root, 0, 0.2f, 0.4f, 10.0f, 5);
  AddVisits(root, 1, 0.1f, 0.5f, 12.0f, 5);
  ASSERT_TRUE(root->MakeSolid());
  ASSERT_TRUE(root->IsSolid());

  root->ReleaseChildren();
  EXPECT_FALSE(root->IsSolid());
  // Synchronous drain exercises solid_size != 0 deallocation path cleanly.
  FlushNodeGc();
}

TEST(ModularSearchTest, PropagatedSoftBoundClearedOnDescendantGhiOverride) {
  // root -> r_fake (propagated WHITE_WON) -> p1 (propagated BLACK_WON, has
  // q1 + unvisited q_other) -> q1 (directly TB-seeded WHITE_WON).
  // When q1 discovers a path-local 3-fold DRAW child while another child is
  // unvisited, q1 updates to (BLACK_WON, DRAW); p1 and r_fake MUST clear their
  // stale propagated soft bounds instead of staying frozen as proven root win.
  NodeTree tree;
  tree.ResetToPosition(ChessBoard::kStartposFen, {});
  Node* root = tree.GetCurrentHead();
  root->CreateEdges({MakeWhiteMove("e2e4")});
  ASSERT_TRUE(root->TryStartScoreUpdate());
  root->FinalizeScoreUpdate(0.0f, 0.0f, 20.0f, 1);

  Node* r_fake = root->Edges().GetOrSpawnNode(root);
  r_fake->CreateEdges({MakeWhiteMove("e7e5")});
  ASSERT_TRUE(r_fake->TryStartScoreUpdate());
  r_fake->FinalizeScoreUpdate(0.9f, 0.0f, 18.0f, 1);

  Node* p1 = r_fake->Edges().GetOrSpawnNode(r_fake);
  p1->CreateEdges({MakeWhiteMove("g1f3"), MakeWhiteMove("b1c3")});
  ASSERT_TRUE(p1->TryStartScoreUpdate());
  p1->FinalizeScoreUpdate(-0.9f, 0.0f, 16.0f, 1);

  auto p1_it = p1->Edges();
  Node* q1 = p1_it.GetOrSpawnNode(p1);
  q1->CreateEdges({MakeWhiteMove("b8c6"), MakeWhiteMove("g8f6")});
  q1->SetBounds(GameResult::WHITE_WON, GameResult::WHITE_WON,
                /*tb_bound=*/true, /*tb_seeded=*/true);
  ASSERT_TRUE(q1->TryStartScoreUpdate());
  q1->FinalizeScoreUpdate(0.98f, 0.0f, 14.0f, 1);

  int n_to_fix = 0;
  float v_delta = 0.0f, d_delta = 0.0f, m_delta = 0.0f;
  ASSERT_TRUE(MaybeSetBoundsModular(p1, 14.0f, /*refine_terminal=*/true,
                                    /*syzygy_soft_bounds=*/true, &n_to_fix,
                                    &v_delta, &d_delta, &m_delta));
  EXPECT_EQ(p1->GetBounds(),
            (Node::Bounds{GameResult::BLACK_WON, GameResult::BLACK_WON}));
  EXPECT_FALSE(p1->IsTbSeeded());

  ASSERT_TRUE(MaybeSetBoundsModular(r_fake, 15.0f, /*refine_terminal=*/true,
                                    /*syzygy_soft_bounds=*/true, &n_to_fix,
                                    &v_delta, &d_delta, &m_delta));
  EXPECT_EQ(r_fake->GetBounds(),
            (Node::Bounds{GameResult::WHITE_WON, GameResult::WHITE_WON}));
  EXPECT_FALSE(r_fake->IsTbSeeded());

  // Now q1's first child proves a hard path-local 3-fold DRAW while its second
  // child remains unvisited.
  Node* b_rep = q1->Edges().GetOrSpawnNode(q1);
  b_rep->MakeTerminal(GameResult::DRAW, 0.0f, Node::Terminal::EndOfGame);
  ASSERT_TRUE(b_rep->TryStartScoreUpdate());
  b_rep->FinalizeScoreUpdate(0.0f, 1.0f, 0.0f, 1);

  EXPECT_TRUE(MaybeSetBoundsModular(q1, 0.0f, /*refine_terminal=*/true,
                                    /*syzygy_soft_bounds=*/true, &n_to_fix,
                                    &v_delta, &d_delta, &m_delta));
  EXPECT_EQ(q1->GetBounds(),
            (Node::Bounds{GameResult::BLACK_WON, GameResult::DRAW}));
  EXPECT_FALSE(q1->IsTbSeeded());

  // p1's children are now q1=(BLACK_WON, DRAW) and q_other=unvisited -> clears!
  EXPECT_TRUE(MaybeSetBoundsModular(p1, 1.0f, /*refine_terminal=*/true,
                                    /*syzygy_soft_bounds=*/true, &n_to_fix,
                                    &v_delta, &d_delta, &m_delta));
  EXPECT_FALSE(p1->HasTightenedBounds());

  // r_fake's only child p1 is now unbounded -> r_fake clears too!
  EXPECT_TRUE(MaybeSetBoundsModular(r_fake, 2.0f, /*refine_terminal=*/true,
                                    /*syzygy_soft_bounds=*/true, &n_to_fix,
                                    &v_delta, &d_delta, &m_delta));
  EXPECT_FALSE(r_fake->HasTightenedBounds());
}

TEST(ModularSearchTest, ProveForcedMateIn2RespectsRule50AndRepetitions) {
  // 1) Opera mate position: Black's only legal move is Nxb8 (a capture ->
  //    resets rule50 to 0!), so even at rule50 == 99 it IS still forced mate-2!
  {
    PositionHistory hist;
    ChessBoard board;
    board.SetFromFen("1Q2kb1r/p2n1ppp/4q3/4p1B1/4P3/8/PPP2PPP/2KR4 b k - 99 16");
    hist.Reset(board, /*rule50_ply=*/99, /*game_ply=*/31);
    EXPECT_EQ(ProveForcedMate(&hist, board.GenerateLegalMoves(),
                              MateProofMode::kMateIn2),
              2);
    EXPECT_EQ(hist.GetLength(), 1);
  }

  // 2) Forced mate-in-2 where defender's only legal move is non-zeroing (...Kg8
  //    in 7k/8/6K1/8/8/8/8/R7 b): at rule50 == 0 White mates with Ra8#; at
  //    rule50 == 99, ...Kg8 reaches rule50 == 100 DRAW before Ra8#!
  {
    PositionHistory hist;
    ChessBoard board;
    board.SetFromFen("7k/8/6K1/8/8/8/8/R7 b - - 99 1");
    const MoveList legal = board.GenerateLegalMoves();
    ASSERT_EQ(legal.size(), 1u);
    hist.Reset(board, /*rule50_ply=*/0, /*game_ply=*/1);
    EXPECT_EQ(ProveForcedMate(&hist, legal, MateProofMode::kMateIn2), 2);

    hist.Reset(board, /*rule50_ply=*/99, /*game_ply=*/1);
    EXPECT_EQ(ProveForcedMate(&hist, legal, MateProofMode::kMateIn2), 0);
    EXPECT_EQ(hist.GetLength(), 1);
  }

  // 3) Immediate mate-in-1 at rule50 == 99 is STILL valid checkmate!
  {
    PositionHistory hist;
    ChessBoard board;
    board.SetFromFen("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 99 1");
    hist.Reset(board, /*rule50_ply=*/99, /*game_ply=*/0);
    EXPECT_EQ(ProveForcedMate(&hist, board.GenerateLegalMoves(),
                              MateProofMode::kMateIn2),
              1);
  }

  // 4) 3-fold and tree 2-fold repetition on defender's quiet move preempts
  //    mate-in-2. Start with Black on g8 (White Kg6, Ra2):
  //    1...Kh8 2.Ra1 Kg8 3.Ra2 Kh8 4.Ra1 -> Black's only move ...Kg8 repeats!
  {
    PositionHistory hist;
    ChessBoard start;
    start.SetFromFen("6k1/8/6K1/8/8/8/R7/8 b - - 0 1");
    hist.Reset(start, /*rule50_ply=*/0, /*game_ply=*/1);
    auto play = [&](std::string_view uci) {
      hist.Append(hist.Last().GetBoard().ParseMove(std::string(uci)));
    };
    play("g8h8");  // idx 1
    play("a2a1");  // idx 2
    play("h8g8");  // idx 3: (Kg8, Ra1, w)
    play("a1a2");  // idx 4
    play("g8h8");  // idx 5
    play("a2a1");  // idx 6: (Kh8, Ra1, b) -> only legal move is h8g8 (cycle=4)
    const MoveList legal = hist.Last().GetBoard().GenerateLegalMoves();
    ASSERT_EQ(legal.size(), 1u);
    // With two_fold_draws=true and depth=6 (>= 4 and >= cycle 4), 2-fold
    // preempts mate-in-2!
    EXPECT_EQ(ProveForcedMate(&hist, legal, MateProofMode::kMateIn2,
                              /*two_fold_draws=*/true, /*depth=*/6),
              0);
    // With two_fold_draws=false, 1 repetition is not yet 3-fold -> still mate2.
    EXPECT_EQ(ProveForcedMate(&hist, legal, MateProofMode::kMateIn2,
                              /*two_fold_draws=*/false, /*depth=*/6),
              2);
    // Add one more cycle so h8g8 hits repetitions == 2 (3-fold draw!).
    play("h8g8");  // idx 7: (Kg8, Ra1, w) repetitions=1
    play("a1a2");  // idx 8
    play("g8h8");  // idx 9
    play("a2a1");  // idx 10
    EXPECT_EQ(ProveForcedMate(&hist, hist.Last().GetBoard().GenerateLegalMoves(),
                              MateProofMode::kMateIn2,
                              /*two_fold_draws=*/false, /*depth=*/10),
              0);
  }
}

TEST(ModularSearchTest, PuctBoundAwareImmatureSoftWinExemptFromCatchUpNoCrash) {
  // Reproducer for P0-1: Move A is current_best_edge_ with N=2500 >= cap(2000),
  // Move B just discovered a soft TB win on N=1 (< kFinalSoftMMinVisits=2),
  // remaining_playouts=10 < 2500 - 1. Previously Move A was skipped by
  // ShouldSkipEdge and Move B was skipped by smart pruning, leaving best_idx=-1.
  NodeTree tree;
  tree.ResetToPosition(ChessBoard::kStartposFen, {});
  Node* root = tree.GetCurrentHead();
  root->CreateEdges({MakeWhiteMove("e2e4"), MakeWhiteMove("d2d4")});
  auto pit = root->Edges();
  pit.edge()->SetP(0.9f);
  ++pit;
  pit.edge()->SetP(0.1f);
  root->SortEdges();
  for (int i = 0; i < 2502; ++i) {
    ASSERT_TRUE(root->TryStartScoreUpdate());
    root->FinalizeScoreUpdate(0.0f, 0.0f, 15.0f, 1);
  }

  auto rit = root->Edges();
  EdgeAndNode rival_edge = rit;
  Node* rival = rit.GetOrSpawnNode(root);
  rival->CreateEdges({MakeWhiteMove("e7e5")});
  for (int i = 0; i < 2500; ++i) {
    ASSERT_TRUE(rival->TryStartScoreUpdate());
    rival->FinalizeScoreUpdate(0.90f, 0.0f, 14.0f, 1);
  }
  ++rit;
  Node* immature_soft = rit.GetOrSpawnNode(root);
  immature_soft->SetBounds(GameResult::WHITE_WON, GameResult::WHITE_WON,
                           /*tb_bound=*/true, /*tb_seeded=*/true);
  immature_soft->CreateEdges({MakeWhiteMove("e7e5")});
  ASSERT_TRUE(immature_soft->TryStartScoreUpdate());
  immature_soft->FinalizeScoreUpdate(0.98f, 0.0f, 8.0f, 1);
  ASSERT_EQ(immature_soft->GetN(), 1u);

  DummyBackend backend;
  ModularOptions opts;
  opts.Mutable()->Set<bool>(kSyzygySoftBoundsId, true);
  opts.Mutable()->Set<std::string>(kExplorationId, "puct-bound-aware");
  Search search(tree, &backend, std::make_unique<NullUciResponder>(), {},
                std::chrono::steady_clock::now(),
                std::make_unique<ChainedSearchStopper>(), false, false,
                opts.Get(), nullptr);
  SearchWorker worker(&search, search.GetParams());

  ModularSearchTestPeer::SetCurrentBestAndRemainingPlayouts(
      search, worker, EdgeAndNode(rival_edge.edge(), rival),
      /*remaining_playouts=*/10);
  Node* picked = ModularSearchTestPeer::FirstPick(worker, root);
  ASSERT_NE(picked, nullptr);
  EXPECT_EQ(picked->GetParent(), immature_soft);

  // Also verify PopulateCommonIterationStats suppresses visit-gap SmartPruning
  // while soft TB win trails unproven visit leader.
  IterationStats stats = ModularSearchTestPeer::PopulateStats(search);
  EXPECT_FALSE(stats.allow_visit_smart_pruning);
  EXPECT_FALSE(stats.custom_smart_pruning_gap.has_value());
}

TEST(ModularSearchTest, PuctBoundAwareRootFloorScalesWithBudgetAndGating) {
  auto tree = MakeRootWithMoves(
      {{"e2e4", 0.4f}, {"d2d4", 0.3f}, {"c2c4", 0.2f}, {"g1f3", 0.1f}});
  Node* root = tree->GetCurrentHead();
  for (int i = 0; i < 60; ++i) {
    ASSERT_TRUE(root->TryStartScoreUpdate());
    root->FinalizeScoreUpdate(0.0f, 0.0f, 20.0f, 1);
  }

  DummyBackend backend;
  ModularOptions opts;
  SearchParams params(opts.Get());
  PuctBoundAwareExploration exp;

  // When gated off (e.g., 32-piece middlegame with Syzygy loaded), floor is 0.
  auto ctx_gated = exp.PrepareParent(params, root, /*is_root=*/true, 0.0f, 0.0f,
                                     0.0f, nullptr,
                                     /*allow_bound_root_floor=*/false);
  EXPECT_EQ(ctx_gated.effective_root_floor_visits, 0u);

  // When enabled at N=61 with 4 edges, floor caps at 61 / (2 * 4) = 7 (< 256).
  auto ctx_low_n = exp.PrepareParent(params, root, /*is_root=*/true, 0.0f, 0.0f,
                                     0.0f, nullptr,
                                     /*allow_bound_root_floor=*/true);
  EXPECT_EQ(ctx_low_n.effective_root_floor_visits, 7u);
}

TEST(ModularSearchTest, PuctFloorMultigatherExpandsDistinctRootChildren) {
  auto tree = MakeRootWithMoves(
      {{"e2e4", 0.70f}, {"d2d4", 0.15f}, {"c2c4", 0.10f}, {"g1f3", 0.05f}});
  Node* root = tree->GetCurrentHead();

  DummyBackend backend;
  ModularOptions opts;
  opts.Mutable()->Set<std::string>(kExplorationId, "puct-floor");
  opts.Mutable()->Set<int>(kRootFloorVisitsId, 8);
  Search search(*tree, &backend, std::make_unique<NullUciResponder>(), {},
                std::chrono::steady_clock::now(),
                std::make_unique<ChainedSearchStopper>(), false, false,
                opts.Get(), nullptr);
  SearchWorker worker(&search, search.GetParams());

  // With collision_limit = 4, all 4 distinct unexpanded root children must be
  // picked in a single multigather pass instead of colliding on edge 0.
  auto picked = ModularSearchTestPeer::MultiPick(worker, root, 4);
  ASSERT_EQ(picked.size(), 4u);
  for (size_t i = 0; i < picked.size(); ++i) {
    EXPECT_EQ(picked[i]->GetParent(), root);
    for (size_t j = i + 1; j < picked.size(); ++j) {
      EXPECT_NE(picked[i], picked[j]);
    }
  }
}

TEST(ModularSearchTest, LcbUpdatesBestEdgeWithFewerVisitsAndDisablesPruning) {
  auto tree = MakeRootWithMoves({{"e2e4", 0.6f}, {"d2d4", 0.4f}});
  Node* root = tree->GetCurrentHead();
  AddVisits(root, 0, 0.05f, 0.0f, 15.0f, 80);
  AddVisits(root, 1, 0.85f, 0.0f, 15.0f, 49);
  auto it = root->Edges();
  EdgeAndNode edge_a = it;
  ++it;
  Node* node_b = it.node();

  DummyBackend backend;
  ModularOptions opts;
  opts.Mutable()->Set<std::string>(kMoveSelectorId, "lcb");
  opts.Mutable()->Set<float>(kLcbZId, 2.0f);
  Search search(*tree, &backend, std::make_unique<NullUciResponder>(), {},
                std::chrono::steady_clock::now(),
                std::make_unique<ChainedSearchStopper>(), false, false,
                opts.Get(), nullptr);
  SearchWorker worker(&search, search.GetParams());

  // Seed stale current_best_edge_ on higher-visit lower-Q edge A (N=80).
  ModularSearchTestPeer::SetCurrentBestAndRemainingPlayouts(
      search, worker, edge_a, /*remaining_playouts=*/5);

  // Backup 1 visit to lower-visit higher-LCB node B (N=50 < 80):
  // LCB(B) = 0.85 - 2/sqrt(50) = +0.567 >> LCB(A) = 0.05 - 2/sqrt(80) = -0.174.
  ASSERT_TRUE(node_b->TryStartScoreUpdate());
  ASSERT_TRUE(root->TryStartScoreUpdate());
  ModularSearchTestPeer::Backup(worker, node_b, 0.85f, 0.0f, 15.0f,
                                /*depth=*/2);
  EXPECT_EQ(ModularSearchTestPeer::CurrentBestEdge(search).node(), node_b);

  IterationStats stats = ModularSearchTestPeer::PopulateStats(search);
  EXPECT_FALSE(stats.allow_visit_smart_pruning);
  EXPECT_FALSE(stats.custom_smart_pruning_gap.has_value());
}

TEST(ModularSearchTest, LcbSmartPruningAllowsObviousMoveAndGuardsHigherQChallenger) {
  // 1) Obvious move: LCB leader A is also visit leader (N=1000, Q=+0.50) and
  //    challenger B has much lower Q (N=100, Q=-0.20 <= LCB(A)). Smart pruning
  //    is enabled with overtake gap == visit_gap (900).
  {
    auto tree = MakeRootWithMoves({{"e2e4", 0.7f}, {"d2d4", 0.3f}});
    Node* root = tree->GetCurrentHead();
    AddVisits(root, 0, 0.50f, 0.0f, 15.0f, 1000);
    AddVisits(root, 1, -0.20f, 0.0f, 15.0f, 100);
    root->IncrementNInFlight(1100);
    root->FinalizeScoreUpdate(-0.43f, 0.0f, 16.0f, 1100);

    DummyBackend backend;
    ModularOptions opts;
    opts.Mutable()->Set<std::string>(kMoveSelectorId, "lcb");
    opts.Mutable()->Set<float>(kLcbZId, 2.0f);
    Search search(*tree, &backend, std::make_unique<NullUciResponder>(), {},
                  std::chrono::steady_clock::now(),
                  std::make_unique<ChainedSearchStopper>(), false, false,
                  opts.Get(), nullptr);

    IterationStats stats = ModularSearchTestPeer::PopulateStats(search);
    EXPECT_TRUE(stats.allow_visit_smart_pruning);
    ASSERT_TRUE(stats.custom_smart_pruning_gap.has_value());
    EXPECT_EQ(*stats.custom_smart_pruning_gap, 900u);

    SmartPruningStopper stopper(/*smart_pruning_factor=*/1.0f,
                                /*minimum_batches=*/0);
    StoppersHints hints;
    stats.nodes_since_movestart = 1100;
    stats.time_since_movestart = 10;
    EXPECT_FALSE(stopper.ShouldStop(stats, &hints));  // sets first_eval_time_
    stats.time_since_movestart = 500;
    hints.UpdateEstimatedNps(1000.0f);
    hints.UpdateEstimatedRemainingTimeMs(500);  // ~500 < 900 playouts left
    EXPECT_TRUE(stopper.ShouldStop(stats, &hints));
  }

  // 2) Higher-Q challenger: A (N=1000, Q=0.10 -> LCB=0.0368) leads LCB & visits,
  //    but B (N=100, Q=0.20 -> LCB=0.0000) has Q > LCB(A) and only needs
  //    ceil((2 / (0.20 - 0.03675))^2) - 100 = 150 - 100 = 50 extra playouts!
  //    SmartPruningStopper must refuse to stop with 200 playouts remaining
  //    even though visit_gap is 900, and stop only when remaining < ~50.
  {
    auto tree = MakeRootWithMoves({{"e2e4", 0.7f}, {"d2d4", 0.3f}});
    Node* root = tree->GetCurrentHead();
    AddVisits(root, 0, 0.10f, 0.0f, 15.0f, 1000);
    AddVisits(root, 1, 0.20f, 0.0f, 15.0f, 100);
    root->IncrementNInFlight(1100);
    root->FinalizeScoreUpdate(-0.11f, 0.0f, 16.0f, 1100);

    DummyBackend backend;
    ModularOptions opts;
    opts.Mutable()->Set<std::string>(kMoveSelectorId, "lcb");
    opts.Mutable()->Set<float>(kLcbZId, 2.0f);
    Search search(*tree, &backend, std::make_unique<NullUciResponder>(), {},
                  std::chrono::steady_clock::now(),
                  std::make_unique<ChainedSearchStopper>(), false, false,
                  opts.Get(), nullptr);

    IterationStats stats = ModularSearchTestPeer::PopulateStats(search);
    EXPECT_TRUE(stats.allow_visit_smart_pruning);
    ASSERT_TRUE(stats.custom_smart_pruning_gap.has_value());
    EXPECT_GE(*stats.custom_smart_pruning_gap, 49u);
    EXPECT_LE(*stats.custom_smart_pruning_gap, 52u);

    SmartPruningStopper stopper(/*smart_pruning_factor=*/1.0f,
                                /*minimum_batches=*/0);
    StoppersHints hints;
    stats.nodes_since_movestart = 1100;
    stats.time_since_movestart = 10;
    EXPECT_FALSE(stopper.ShouldStop(stats, &hints));
    stats.time_since_movestart = 500;
    hints.UpdateEstimatedNps(1000.0f);
    hints.UpdateEstimatedRemainingTimeMs(200);  // 200 >= 51 -> do NOT stop!
    EXPECT_FALSE(stopper.ShouldStop(stats, &hints));
    hints.Reset();
    hints.UpdateEstimatedNps(1000.0f);
    hints.UpdateEstimatedRemainingTimeMs(20);  // 20 < 50 -> SAFE to stop!
    EXPECT_TRUE(stopper.ShouldStop(stats, &hints));
  }
}

TEST(ModularSearchTest, SelectWithTemperatureZeroSumFallsBackDeterministically) {
  auto tree = MakeRootWithMoves({{"e2e4", 0.6f}, {"d2d4", 0.4f}});
  Node* root = tree->GetCurrentHead();
  AddVisits(root, 0, -1.0f, 0.0f, 3.0f, 2);
  AddVisits(root, 1, -1.0f, 0.0f, 9.0f, 2);
  int idx = 0;
  for (auto& edge : root->Edges()) {
    // MakeTerminal(BLACK_WON) zeroes edge prior P = 0.0f.
    edge.node()->MakeTerminal(GameResult::BLACK_WON, idx == 0 ? 3.0f : 9.0f,
                              Node::Terminal::EndOfGame);
    ++idx;
  }

  VisitsMoveSelector selector;
  // 1) Negative visit_offset forces max_n == 0 and SetP(0.0f) -> GetP() ==
  //    2^-31; at temperature = 0.1f, pow(2^-31, 10) underflows to 0.0f ->
  //    sum == 0.0f -> must fall back deterministically (longest loss: d2d4).
  EdgeAndNode chosen = selector.SelectRootMove(
      root, /*temperature=*/0.1f, /*fpu=*/0.0f, /*draw_score=*/0.0f,
      /*visit_offset=*/-10.0f, /*winpct_cutoff=*/100.0f, {});
  ASSERT_TRUE(static_cast<bool>(chosen));
  EXPECT_EQ(chosen.GetMove().ToString(false), "d2d4");

  // 2) Negative draw_score with winpct_cutoff == 0.0f filters all moves below
  //    min_eval (-1.0f) -> cumulative_sums empty -> deterministic fallback.
  auto tree2 = MakeRootWithMoves({{"e2e4", 0.6f}, {"d2d4", 0.4f}});
  Node* root2 = tree2->GetCurrentHead();
  AddVisits(root2, 0, -0.5f, 0.6f, 10.0f, 3);
  AddVisits(root2, 1, -0.5f, 0.6f, 10.0f, 5);
  EdgeAndNode chosen2 = selector.SelectRootMove(
      root2, /*temperature=*/1.0f, /*fpu=*/0.0f, /*draw_score=*/-1.0f,
      /*visit_offset=*/-10.0f, /*winpct_cutoff=*/0.0f, {});
  ASSERT_TRUE(static_cast<bool>(chosen2));
  EXPECT_EQ(chosen2.GetMove().ToString(false), "d2d4");
}

TEST(ModularSearchTest, SoftMinimaxBackupDrawScoreParityAndBottomUpBatchSync) {
  // Verify P0-3 (1-based cur_depth parity for DrawScore != 0), P1-1
  // (batch-deferred bottom-up recalculation updates child then parent), and
  // root FPU invariance (root uses pure visit-weighted averaging, not softmax).
  NodeTree tree;
  tree.ResetToPosition(ChessBoard::kStartposFen, {});  // White to move (even).
  Node* root = tree.GetCurrentHead();
  root->CreateEdges({MakeWhiteMove("e2e4"), MakeWhiteMove("d2d4")});
  ASSERT_TRUE(root->TryStartScoreUpdate());
  root->FinalizeScoreUpdate(0.0f, 0.0f, 20.0f, 1);

  // Give root two children: e2e4 (expanded with 2 replies) and d2d4 (leaf).
  // Depth 1 = root (White to move, even -> draw_score = +0.5).
  // Depth 2 = e2e4 (Black to move, odd  -> draw_score = -0.5).
  // Under e2e4 (Black to move, draw_score = -0.5):
  //   Reply 0 (c7c5): WL=0.0, D=1.0 -> Q = 0.0 + (-0.5)*1.0 = -0.5
  //   Reply 1 (e7e5): WL=0.1, D=0.0 -> Q = +0.1
  // With correct odd-depth draw_score (-0.5), e2e4 (Black) strongly prefers
  // Reply 1 (D -> 0.0, WL -> -0.1 from parent White's perspective).
  // Previously (inverted parity), e2e4 used +0.5 and preferred Reply 0 (D->1).
  auto root_it = root->Edges();
  Node* child_e2e4 = root_it.GetOrSpawnNode(root);
  child_e2e4->CreateEdges({MakeWhiteMove("c2c4"), MakeWhiteMove("e2e4")});
  ASSERT_TRUE(child_e2e4->TryStartScoreUpdate());
  child_e2e4->FinalizeScoreUpdate(0.0f, 0.0f, 20.0f, 1);
  AddVisits(child_e2e4, 0, 0.0f, 1.0f, 20.0f, 60);
  AddVisits(child_e2e4, 1, 0.1f, 0.0f, 20.0f, 59);
  child_e2e4->IncrementNInFlight(119);
  child_e2e4->FinalizeScoreUpdate(-0.05f, 0.5f, 21.0f, 119);

  // Also add d2d4 with high Q (WL=+0.5, D=0.0, 20 visits) so softmax at root
  // would pull root's WL sharply toward -0.5, while pure visit-weighted
  // averaging at root keeps root proportional to visits (~121 vs 20).
  AddVisits(root, 1, 0.5f, 0.0f, 20.0f, 20);
  root->IncrementNInFlight(140);
  root->FinalizeScoreUpdate(0.0f, 0.4f, 22.0f, 140);

  auto c_it = child_e2e4->Edges();
  ++c_it;
  Node* reply_e7e5 = c_it.node();

  DummyBackend backend;
  ModularOptions opts;
  opts.Mutable()->Set<std::string>(kRecalculationId, "soft-minimax");
  opts.Mutable()->Set<float>(kRecalcTempId, 0.02f);
  opts.Mutable()->Set<int>(kRecalcMinVisitsId, 10);
  opts.Mutable()->Set<int>(kRecalcIntervalId, 1);
  opts.Mutable()->Set<float>(BaseSearchParams::kDrawScoreId, 0.5f);
  Search search(tree, &backend, std::make_unique<NullUciResponder>(), {},
                std::chrono::steady_clock::now(),
                std::make_unique<ChainedSearchStopper>(), false, false,
                opts.Get(), nullptr);
  SearchWorker worker(&search, search.GetParams());

  ASSERT_TRUE(reply_e7e5->TryStartScoreUpdate());
  ASSERT_TRUE(child_e2e4->TryStartScoreUpdate());
  ASSERT_TRUE(root->TryStartScoreUpdate());
  ModularSearchTestPeer::Backup(worker, reply_e7e5, 0.1f, 0.0f, 20.0f,
                                /*depth=*/3, /*multivisit=*/1,
                                /*defer_recalc=*/true);
  ModularSearchTestPeer::FlushRecalc(worker);

  // Depth-2 child_e2e4 (Black to move) used draw_score=-0.5 and selected
  // reply_e7e5 (D ~= 0.0, WL ~= -0.1 from White's perspective).
  EXPECT_NEAR(child_e2e4->GetD(), 0.0f, 1e-3f);
  EXPECT_NEAR(child_e2e4->GetWL(), -0.1f, 1e-3f);

  // Root absorbed child_e2e4's updated WL/D in the same batch using pure
  // visit-weighted averaging (NO softmax inflation toward d2d4's +0.5):
  //   expected_child_avg_wl = (121 * (-0.1) + 20 * 0.5) / 141 = -2.1 / 141
  //   root->GetWL() = -expected_child_avg_wl ~= +0.0149
  // (Had root used softmax at temp=0.02, root->GetWL() would have jumped to
  //  ~-0.50, inflating root FPU by > +0.50!)
  EXPECT_NEAR(root->GetD(), 0.0f, 1e-3f);
  EXPECT_NEAR(root->GetWL(), 2.1f / 141.0f, 2e-3f);
}

TEST(ModularSearchTest, SoftMinimaxResistsOneVisitOutlierAndScalesInterval) {
  auto tree =
      MakeRootWithMoves({{"e2e4", 0.5f}, {"d2d4", 0.3f}, {"c2c4", 0.2f}});
  Node* root = tree->GetCurrentHead();
  // Deep verified PV (9,500 visits, WL=+0.10), secondary line (499 visits,
  // WL=+0.05), and a 1-visit unverified horizon outlier (WL=+0.85).
  AddVisits(root, 0, 0.10f, 0.0f, 20.0f, 9500);
  AddVisits(root, 1, 0.05f, 0.0f, 20.0f, 499);
  AddVisits(root, 2, 0.85f, 0.0f, 20.0f, 1);
  root->IncrementNInFlight(10000);
  root->FinalizeScoreUpdate(-0.098f, 0.0f, 21.0f, 10000);

  SoftMinimaxRecalculation recalc(/*temperature=*/0.07f, /*min_visits=*/100,
                                  /*interval=*/10);
  // Proportional interval scaling: at N=10,001, eff_interval = max(10, 500)
  // = 500, so a 10-visit increment does not trigger redundant scans every batch.
  EXPECT_FALSE(recalc.ShouldRecalculate(root, 10));

  // Non-root softmax must NOT let the 1-visit +0.85 outlier hijack the 9,500-
  // visit +0.10 PV (previously WL jumped toward -0.85).
  recalc.Recalculate(root, /*draw_score=*/0.0f, /*is_root=*/false);
  EXPECT_NEAR(root->GetWL(), -0.10f, 0.01f);

  // Conversely, a proven EndOfGame terminal winning child (even with N=1) has
  // zero estimation variance and is not shrunk toward the mean.
  auto it = root->Edges();
  ++it;
  ++it;
  it.node()->MakeTerminal(GameResult::WHITE_WON, 1.0f,
                          Node::Terminal::EndOfGame);
  recalc.Recalculate(root, /*draw_score=*/0.0f, /*is_root=*/false);
  EXPECT_LT(root->GetWL(), -0.50f);
}

}  // namespace
}  // namespace modular
}  // namespace lczero

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  lczero::InitializeMagicBitboards();
  return RUN_ALL_TESTS();
}
