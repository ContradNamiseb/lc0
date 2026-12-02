/*
  This file is part of Leela Chess Zero.
  Copyright (C) 2024 The LCZero Authors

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
*/

#include <gtest/gtest.h>

#include <algorithm>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

#include "neural/backend.h"
#include "neural/shared_params.h"
#include "search/classic/params.h"
#include "search/classic/search.h"
#include "search/classic/stoppers/stoppers.h"
#ifdef HAVE_DAG_CLASSIC
#include "search/dag_classic/params.h"
#include "search/dag_classic/search.h"
#endif
#include "utils/optionsparser.h"

namespace lczero {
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
  void OutputBestMove(BestMoveInfo* info) override {
    if (info) bestmove = info->bestmove;
  }
  void OutputThinkingInfo(std::vector<ThinkingInfo>* info) override {
    if (!info) return;
    for (const auto& ti : *info) {
      infos.push_back(ti);
    }
  }
  Move bestmove;
  std::vector<ThinkingInfo> infos;
};

// Lightweight CPU test backend with simple material evaluation and
// check/capture/promotion policy guidance (every legal move keeps strictly
// positive prior so MCTS must genuinely prove every reply).
class GuidedEvalComputation : public BackendComputation {
 public:
  explicit GuidedEvalComputation(const std::unordered_set<std::string>& boosted)
      : boosted_(boosted) {}

  static float MaterialEval(const ChessBoard& b) {
    const auto ours = b.ours();
    const auto theirs = b.theirs();
    auto score = [&](BitBoard side) {
      return 1 * (side & b.pawns()).count() +
             3 * (side & b.knights()).count() +
             3 * (side & b.bishops()).count() +
             5 * (side & b.rooks()).count() +
             9 * (side & b.queens()).count();
    };
    const int diff = score(ours) - score(theirs);
    return std::clamp(diff / 12.0f, -0.95f, 0.95f);
  }

  AddInputResult AddInput(const EvalPosition& pos,
                          EvalResultPtr result) override {
    const bool black_to_move = pos.pos.back().IsBlackToMove();
    const auto& board = pos.pos.back().GetBoard();
    if (result.q) *result.q = MaterialEval(board);
    if (result.d) *result.d = 0.0f;
    if (result.m) *result.m = 10.0f;
    if (!result.p.empty()) {
      const BitBoard theirs = board.theirs();
      float sum = 0.0f;
      for (size_t i = 0; i < pos.legal_moves.size(); ++i) {
        Move m = pos.legal_moves[i];
        Move uci_m = m;
        if (black_to_move) uci_m.Flip();
        float w = 0.25f;
        if (boosted_.count(uci_m.ToString(false))) {
          w = 20.0f;
        } else if (m.is_promotion()) {
          w = 12.0f;
        } else {
          const bool is_capture = theirs.get(m.to());
          ChessBoard next = board;
          next.ApplyMove(m);
          next.Mirror();
          const bool is_check = next.IsUnderCheck();
          if (is_check && is_capture) {
            w = 10.0f;
          } else if (is_check) {
            w = 6.0f;
          } else if (is_capture) {
            w = 4.0f;
          }
        }
        result.p[i] = w;
        sum += w;
      }
      if (sum > 0.0f) {
        for (size_t i = 0; i < pos.legal_moves.size(); ++i) {
          result.p[i] /= sum;
        }
      }
    }
    return FETCHED_IMMEDIATELY;
  }

  size_t UsedBatchSize() const override { return 0; }
  void ComputeBlocking() override {}

 private:
  const std::unordered_set<std::string>& boosted_;
};

class GuidedEvalBackend : public Backend {
 public:
  explicit GuidedEvalBackend(std::vector<std::string> boosted_uci = {})
      : boosted_(boosted_uci.begin(), boosted_uci.end()) {}

  BackendAttributes GetAttributes() const override {
    BackendAttributes attrs{};
    attrs.has_mlh = true;
    attrs.has_wdl = true;
    attrs.runs_on_cpu = true;
    attrs.recommended_batch_size = 1;
    attrs.maximum_batch_size = 1;
    return attrs;
  }

  std::unique_ptr<BackendComputation> CreateComputation() override {
    return std::make_unique<GuidedEvalComputation>(boosted_);
  }

 private:
  std::unordered_set<std::string> boosted_;
};

// Replays a reported UCI PV from `fen` and verifies:
// 1. Every move is legal.
// 2. The final position is checkmate.
// 3. The PV length matches the reported mate score (2N-1 for +N, 2N for -N),
//    or if `exact_length` is false, does not exceed that bound.
void VerifyMatePvEndsInCheckmate(const std::string& fen,
                                 const ThinkingInfo& info,
                                 bool exact_length = true) {
  ASSERT_TRUE(info.mate.has_value());
  const int mate = *info.mate;
  ASSERT_NE(mate, 0);
  ASSERT_LT(std::abs(mate), 100);
  ASSERT_FALSE(info.pv.empty());

  PositionHistory history;
  ChessBoard start_board;
  int rule50 = 0;
  int gameply = 1;
  start_board.SetFromFen(fen, &rule50, &gameply);
  history.Reset(start_board, rule50, gameply);

  for (size_t i = 0; i < info.pv.size(); ++i) {
    Move m = info.pv[i];
    if (history.IsBlackToMove()) m.Flip();
    const auto legal = history.Last().GetBoard().GenerateLegalMoves();
    EXPECT_NE(std::find(legal.begin(), legal.end(), m), legal.end())
        << "Illegal PV move at ply " << i << ": " << info.pv[i].ToString(false);
    history.Append(m);
  }

  const auto& final_board = history.Last().GetBoard();
  EXPECT_TRUE(final_board.IsUnderCheck()) << "PV did not end in check";
  EXPECT_TRUE(final_board.GenerateLegalMoves().empty())
      << "PV did not end in checkmate (legal replies remain)";

  const size_t expected_len =
      mate > 0 ? static_cast<size_t>(2 * mate - 1)
               : static_cast<size_t>(2 * (-mate));
  if (exact_length) {
    EXPECT_EQ(info.pv.size(), expected_len);
  } else {
    EXPECT_LE(info.pv.size(), expected_len);
  }
}

Move ParseUciMoveOnBoard(const ChessBoard& board, bool black_to_move,
                         const std::string& uci) {
  for (Move m : board.GenerateLegalMoves()) {
    Move disp = m;
    if (black_to_move) disp.Flip();
    if (disp.ToString(false) == uci) return m;
  }
  ADD_FAILURE() << "Move not legal on board: " << uci;
  return Move();
}

struct ClassicOptions {
  OptionsParser parser;
  ClassicOptions() {
    SharedBackendParams::Populate(&parser);
    classic::SearchParams::Populate(&parser);
    parser.GetMutableOptions()->Set<int>(
        classic::BaseSearchParams::kTaskWorkersPerSearchWorkerId, 0);
    parser.GetMutableOptions()->Set<bool>(
        classic::BaseSearchParams::kStickyEndgamesId, true);
  }
  const OptionsDict& Get() { return parser.GetOptionsDict(); }
};

#ifdef HAVE_DAG_CLASSIC
struct DagClassicOptions {
  OptionsParser parser;
  DagClassicOptions() {
    SharedBackendParams::Populate(&parser);
    dag_classic::SearchParams::Populate(&parser);
    parser.GetMutableOptions()->Set<int>(
        classic::BaseSearchParams::kTaskWorkersPerSearchWorkerId, 0);
    parser.GetMutableOptions()->Set<bool>(
        classic::BaseSearchParams::kStickyEndgamesId, true);
  }
  const OptionsDict& Get() { return parser.GetOptionsDict(); }
};
#endif

Move MakeMove(std::string_view uci) {
  return Move::White(Square::Parse(uci.substr(0, 2)),
                     Square::Parse(uci.substr(2, 2)));
}

}  // namespace

namespace classic {

struct SearchBoundsTestPeer {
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

  static EdgeAndNode CurrentBestEdge(const Search& search) {
    return search.current_best_edge_;
  }

  static void EnsureTwoFoldCorrect(SearchWorker& worker, Node* child,
                                   int depth) {
    worker.EnsureNodeTwoFoldCorrectForDepth(child, depth);
  }
};

TEST(ClassicBoundsTest, RefineTerminalShorterMateUpdatesParentAndGrandparent) {
  NodeTree tree;
  tree.ResetToPosition(ChessBoard::kStartposFen, {});
  Node* root = tree.GetCurrentHead();

  // root -> gp -> p -> {c1 (M=9 EoG), c2 (M=2 EoG)}
  root->CreateEdges({MakeMove("e2e4")});
  root->TryStartScoreUpdate();
  root->FinalizeScoreUpdate(0.0f, 0.0f, 12.0f, 1);

  auto root_it = root->Edges();
  Node* gp = root_it.GetOrSpawnNode(root);
  gp->CreateEdges({MakeMove("e7e5"), MakeMove("d7d5")});
  gp->TryStartScoreUpdate();
  gp->FinalizeScoreUpdate(0.0f, 0.0f, 11.0f, 1);

  auto gp_it = gp->Edges();
  Node* p = gp_it.GetOrSpawnNode(gp);
  p->CreateEdges({MakeMove("d1h5"), MakeMove("f1c4")});
  p->MakeTerminal(GameResult::BLACK_WON, 10.0f, Node::Terminal::EndOfGame);
  // Simulate 5 prior visits to p (m = 10) already averaged into gp and root.
  for (int i = 0; i < 5; ++i) {
    p->TryStartScoreUpdate();
    p->FinalizeScoreUpdate(-1.0f, 0.0f, 10.0f, 1);
    gp->TryStartScoreUpdate();
    gp->FinalizeScoreUpdate(1.0f, 0.0f, 11.0f, 1);
    root->TryStartScoreUpdate();
    root->FinalizeScoreUpdate(-1.0f, 0.0f, 12.0f, 1);
  }
  ASSERT_EQ(p->GetN(), 5u);
  ASSERT_EQ(gp->GetN(), 6u);
  ASSERT_NEAR(gp->GetM(), 11.0f, 1e-4f);

  auto p_it = p->Edges();
  Node* c1 = p_it.GetOrSpawnNode(p);
  c1->MakeTerminal(GameResult::WHITE_WON, 9.0f, Node::Terminal::EndOfGame);
  c1->TryStartScoreUpdate();
  c1->FinalizeScoreUpdate(1.0f, 0.0f, 9.0f, 1);

  ++p_it;
  Node* c2 = p_it.GetOrSpawnNode(p);
  c2->MakeTerminal(GameResult::WHITE_WON, 2.0f, Node::Terminal::EndOfGame);

  // Start in-flight visit along path root -> gp -> p -> c2.
  ASSERT_TRUE(root->TryStartScoreUpdate());
  ASSERT_TRUE(gp->TryStartScoreUpdate());
  ASSERT_TRUE(p->TryStartScoreUpdate());
  ASSERT_TRUE(c2->TryStartScoreUpdate());

  DummyBackend backend;
  ClassicOptions opts;
  Search search(tree, &backend, std::make_unique<NullUciResponder>(), {},
                std::chrono::steady_clock::now(),
                std::make_unique<ChainedSearchStopper>(), false, false,
                opts.Get(), nullptr);
  SearchWorker worker(&search, search.GetParams());

  SearchBoundsTestPeer::Backup(worker, c2, 1.0f, 0.0f, 2.0f, 3);

  EXPECT_TRUE(p->IsTerminal());
  EXPECT_FALSE(p->IsTbTerminal());
  EXPECT_FLOAT_EQ(p->GetWL(), -1.0f);
  EXPECT_FLOAT_EQ(p->GetM(), 3.0f);
  EXPECT_EQ(p->GetN(), 6u);

  // gp had 1 initial visit (m=11) + 5 visits through p (shifted from 11 to 4)
  // + 1 new visit (m=4) => (11 + 6 * 4) / 7 = 35 / 7 = 5.0.
  EXPECT_EQ(gp->GetN(), 7u);
  EXPECT_NEAR(gp->GetM(), 5.0f, 1e-4f);
  EXPECT_FALSE(gp->IsTerminal());
}

TEST(ClassicBoundsTest, UpgradeTbToEndOfGamePropagatesThroughLosingParent) {
  NodeTree tree;
  tree.ResetToPosition(ChessBoard::kStartposFen, {});
  Node* root = tree.GetCurrentHead();

  // root -> rc (WHITE_WON losing for opp, TB, m=12) -> p (BLACK_WON, TB, m=11)
  //      -> {c1 (WHITE_WON, TB, m=10), c2 (WHITE_WON, EoG, m=4)}
  root->CreateEdges({MakeMove("e2e4")});
  root->TryStartScoreUpdate();
  root->FinalizeScoreUpdate(0.0f, 0.0f, 13.0f, 1);

  auto root_it = root->Edges();
  Node* rc = root_it.GetOrSpawnNode(root);
  rc->CreateEdges({MakeMove("e7e5")});
  rc->MakeTerminal(GameResult::WHITE_WON, 12.0f, Node::Terminal::Tablebase);
  rc->TryStartScoreUpdate();
  rc->FinalizeScoreUpdate(1.0f, 0.0f, 12.0f, 1);

  auto rc_it = rc->Edges();
  Node* p = rc_it.GetOrSpawnNode(rc);
  p->CreateEdges({MakeMove("d1h5"), MakeMove("f1c4")});
  p->MakeTerminal(GameResult::BLACK_WON, 11.0f, Node::Terminal::Tablebase);
  p->TryStartScoreUpdate();
  p->FinalizeScoreUpdate(-1.0f, 0.0f, 11.0f, 1);

  auto p_it = p->Edges();
  Node* c1 = p_it.GetOrSpawnNode(p);
  c1->MakeTerminal(GameResult::WHITE_WON, 10.0f, Node::Terminal::Tablebase);
  c1->TryStartScoreUpdate();
  c1->FinalizeScoreUpdate(1.0f, 0.0f, 10.0f, 1);

  ++p_it;
  Node* c2 = p_it.GetOrSpawnNode(p);
  c2->MakeTerminal(GameResult::WHITE_WON, 4.0f, Node::Terminal::EndOfGame);

  ASSERT_TRUE(root->TryStartScoreUpdate());
  ASSERT_TRUE(rc->TryStartScoreUpdate());
  ASSERT_TRUE(p->TryStartScoreUpdate());
  ASSERT_TRUE(c2->TryStartScoreUpdate());

  DummyBackend backend;
  ClassicOptions opts;
  Search search(tree, &backend, std::make_unique<NullUciResponder>(), {},
                std::chrono::steady_clock::now(),
                std::make_unique<ChainedSearchStopper>(), false, false,
                opts.Get(), nullptr);
  SearchWorker worker(&search, search.GetParams());

  SearchBoundsTestPeer::Backup(worker, c2, 1.0f, 0.0f, 4.0f, 3);

  EXPECT_TRUE(p->IsTerminal());
  EXPECT_FALSE(p->IsTbTerminal());
  EXPECT_FLOAT_EQ(p->GetM(), 5.0f);

  // rc only had child p, so upgrading p upgrades rc to EndOfGame with m = 6.
  EXPECT_TRUE(rc->IsTerminal());
  EXPECT_FALSE(rc->IsTbTerminal());
  EXPECT_FLOAT_EQ(rc->GetWL(), 1.0f);
  EXPECT_FLOAT_EQ(rc->GetM(), 6.0f);
  EXPECT_EQ(SearchBoundsTestPeer::CurrentBestEdge(search).node(), rc);
}

TEST(ClassicBoundsTest, NeverDowngradesEndOfGameToTablebase) {
  NodeTree tree;
  tree.ResetToPosition(ChessBoard::kStartposFen, {});
  Node* root = tree.GetCurrentHead();

  root->CreateEdges({MakeMove("e2e4")});
  root->TryStartScoreUpdate();
  root->FinalizeScoreUpdate(0.0f, 0.0f, 10.0f, 1);

  auto root_it = root->Edges();
  Node* p = root_it.GetOrSpawnNode(root);
  p->CreateEdges({MakeMove("e7e5"), MakeMove("d7d5")});
  p->MakeTerminal(GameResult::BLACK_WON, 8.0f, Node::Terminal::EndOfGame);
  p->TryStartScoreUpdate();
  p->FinalizeScoreUpdate(-1.0f, 0.0f, 8.0f, 1);

  auto p_it = p->Edges();
  Node* c1 = p_it.GetOrSpawnNode(p);
  c1->MakeTerminal(GameResult::WHITE_WON, 7.0f, Node::Terminal::EndOfGame);
  c1->TryStartScoreUpdate();
  c1->FinalizeScoreUpdate(1.0f, 0.0f, 7.0f, 1);

  ++p_it;
  Node* c2 = p_it.GetOrSpawnNode(p);
  c2->MakeTerminal(GameResult::WHITE_WON, 1.0f, Node::Terminal::Tablebase);

  ASSERT_TRUE(root->TryStartScoreUpdate());
  ASSERT_TRUE(p->TryStartScoreUpdate());
  ASSERT_TRUE(c2->TryStartScoreUpdate());

  DummyBackend backend;
  ClassicOptions opts;
  Search search(tree, &backend, std::make_unique<NullUciResponder>(), {},
                std::chrono::steady_clock::now(),
                std::make_unique<ChainedSearchStopper>(), false, false,
                opts.Get(), nullptr);
  SearchWorker worker(&search, search.GetParams());

  SearchBoundsTestPeer::Backup(worker, c2, 1.0f, 0.0f, 1.0f, 2);

  EXPECT_TRUE(p->IsTerminal());
  EXPECT_FALSE(p->IsTbTerminal());
  EXPECT_FLOAT_EQ(p->GetM(), 8.0f);
}

TEST(ClassicBoundsTest, SoftBoundedTbWinPropagatesWithoutHardCollapsingParent) {
  NodeTree tree;
  tree.ResetToPosition(ChessBoard::kStartposFen, {});
  Node* root = tree.GetCurrentHead();

  // root -> gp (single child p) -> p -> {c1 (soft TB WHITE_WON), c2 (unvisited)}
  root->CreateEdges({MakeMove("e2e4")});
  root->TryStartScoreUpdate();
  root->FinalizeScoreUpdate(0.0f, 0.0f, 20.0f, 1);

  Node* gp = root->Edges().GetOrSpawnNode(root);
  gp->CreateEdges({MakeMove("e7e5")});
  gp->TryStartScoreUpdate();
  gp->FinalizeScoreUpdate(0.0f, 0.0f, 19.0f, 1);

  Node* p = gp->Edges().GetOrSpawnNode(gp);
  p->CreateEdges({MakeMove("d1h5"), MakeMove("f1c4")});
  p->TryStartScoreUpdate();
  p->FinalizeScoreUpdate(0.0f, 0.0f, 18.0f, 1);

  auto p_it = p->Edges();
  Node* c1 = p_it.GetOrSpawnNode(p);
  c1->SetBounds(GameResult::WHITE_WON, GameResult::WHITE_WON,
                /*tb_bound=*/true);
  ASSERT_FALSE(c1->IsTerminal());
  ASSERT_TRUE(c1->IsTbBound());
  ASSERT_TRUE(c1->HasTightenedBounds());

  ++p_it;
  Node* c2 = p_it.GetOrSpawnNode(p);

  DummyBackend backend;
  ClassicOptions opts;
  Search search(tree, &backend, std::make_unique<NullUciResponder>(), {},
                std::chrono::steady_clock::now(),
                std::make_unique<ChainedSearchStopper>(), false, false,
                opts.Get(), nullptr);
  SearchWorker worker(&search, search.GetParams());

  // 1. First visit to soft-bounded TB win c1 propagates soft bounds upward
  // without hard-collapsing p or gp into childless terminals.
  ASSERT_TRUE(root->TryStartScoreUpdate());
  ASSERT_TRUE(gp->TryStartScoreUpdate());
  ASSERT_TRUE(p->TryStartScoreUpdate());
  ASSERT_TRUE(c1->TryStartScoreUpdate());
  SearchBoundsTestPeer::Backup(worker, c1, 0.8f, 0.1f, 17.0f, 3);

  EXPECT_FALSE(p->IsTerminal());
  EXPECT_EQ(p->GetBounds(),
            (Node::Bounds{GameResult::BLACK_WON, GameResult::BLACK_WON}));
  EXPECT_TRUE(p->IsTbBound());
  EXPECT_TRUE(p->HasTbProvenance());

  EXPECT_FALSE(gp->IsTerminal());
  EXPECT_EQ(gp->GetBounds(),
            (Node::Bounds{GameResult::WHITE_WON, GameResult::WHITE_WON}));
  EXPECT_TRUE(gp->IsTbBound());
  EXPECT_TRUE(gp->HasTbProvenance());

  // 2. Later, c2 proves a real EndOfGame mate: p and gp hard-collapse to EoG.
  c2->MakeTerminal(GameResult::WHITE_WON, 2.0f, Node::Terminal::EndOfGame);
  ASSERT_TRUE(root->TryStartScoreUpdate());
  ASSERT_TRUE(gp->TryStartScoreUpdate());
  ASSERT_TRUE(p->TryStartScoreUpdate());
  ASSERT_TRUE(c2->TryStartScoreUpdate());
  SearchBoundsTestPeer::Backup(worker, c2, 1.0f, 0.0f, 2.0f, 3);

  EXPECT_TRUE(p->IsTerminal());
  EXPECT_FALSE(p->IsTbTerminal());
  EXPECT_FALSE(p->IsTbBound());
  EXPECT_FLOAT_EQ(p->GetM(), 3.0f);

  EXPECT_TRUE(gp->IsTerminal());
  EXPECT_FALSE(gp->IsTbTerminal());
  EXPECT_FALSE(gp->IsTbBound());
  EXPECT_FLOAT_EQ(gp->GetM(), 4.0f);
}

TEST(ClassicBoundsTest, TbProvenanceSurvivesPartialBoundsAndClearsOnRevert) {
  NodeTree tree;
  tree.ResetToPosition(ChessBoard::kStartposFen, {});
  Node* root = tree.GetCurrentHead();

  root->CreateEdges({MakeMove("e2e4")});
  root->TryStartScoreUpdate();
  root->FinalizeScoreUpdate(0.0f, 0.0f, 10.0f, 1);

  Node* p = root->Edges().GetOrSpawnNode(root);
  p->CreateEdges({MakeMove("e7e5"), MakeMove("d7d5")});
  p->TryStartScoreUpdate();
  p->FinalizeScoreUpdate(0.0f, 0.0f, 9.0f, 1);

  auto p_it = p->Edges();
  Node* c1 = p_it.GetOrSpawnNode(p);
  c1->MakeTerminal(GameResult::DRAW, 5.0f, Node::Terminal::Tablebase);
  ++p_it;
  Node* c2 = p_it.GetOrSpawnNode(p);

  DummyBackend backend;
  ClassicOptions opts;
  Search search(tree, &backend, std::make_unique<NullUciResponder>(), {},
                std::chrono::steady_clock::now(),
                std::make_unique<ChainedSearchStopper>(), false, false,
                opts.Get(), nullptr);
  SearchWorker worker(&search, search.GetParams());

  // c1 is a TB draw -> p gets partial Can't Win [-1, 0] with tb_bound=true.
  ASSERT_TRUE(root->TryStartScoreUpdate());
  ASSERT_TRUE(p->TryStartScoreUpdate());
  ASSERT_TRUE(c1->TryStartScoreUpdate());
  SearchBoundsTestPeer::Backup(worker, c1, 0.0f, 1.0f, 5.0f, 2);

  EXPECT_FALSE(p->IsTerminal());
  EXPECT_EQ(p->GetBounds(),
            (Node::Bounds{GameResult::BLACK_WON, GameResult::DRAW}));
  EXPECT_TRUE(p->IsTbBound());

  // c2 is a hard EoG loss -> p collapses to hard DRAW, retaining Tablebase
  // provenance because the drawing child c1 came from TB.
  c2->MakeTerminal(GameResult::BLACK_WON, 3.0f, Node::Terminal::EndOfGame);
  ASSERT_TRUE(root->TryStartScoreUpdate());
  ASSERT_TRUE(p->TryStartScoreUpdate());
  ASSERT_TRUE(c2->TryStartScoreUpdate());
  SearchBoundsTestPeer::Backup(worker, c2, -1.0f, 0.0f, 3.0f, 2);

  EXPECT_TRUE(p->IsTerminal());
  EXPECT_TRUE(p->IsTbTerminal());
  EXPECT_TRUE(p->HasTbProvenance());

  // MakeNotTerminal must reset bounds and tb_bound_.
  p->MakeNotTerminal();
  EXPECT_FALSE(p->IsTerminal());
  EXPECT_FALSE(p->IsTbBound());
  EXPECT_FALSE(p->HasTbProvenance());
  EXPECT_EQ(p->GetBounds(),
            (Node::Bounds{GameResult::BLACK_WON, GameResult::WHITE_WON}));
}

TEST(ClassicBoundsTest, SeededSoftBoundNotWidenedByLooserChildPartialBound) {
  NodeTree tree;
  tree.ResetToPosition(ChessBoard::kStartposFen, {});
  Node* root = tree.GetCurrentHead();

  root->CreateEdges({MakeMove("e2e4")});
  root->TryStartScoreUpdate();
  root->FinalizeScoreUpdate(0.0f, 0.0f, 10.0f, 1);

  Node* p = root->Edges().GetOrSpawnNode(root);
  p->CreateEdges({MakeMove("e7e5"), MakeMove("d7d5")});
  p->SetBounds(GameResult::BLACK_WON, GameResult::BLACK_WON, /*tb_bound=*/true);
  p->TryStartScoreUpdate();
  p->FinalizeScoreUpdate(-0.9f, 0.05f, 9.0f, 1);

  auto p_it = p->Edges();
  Node* c1 = p_it.GetOrSpawnNode(p);
  c1->MakeTerminal(GameResult::DRAW, 2.0f, Node::Terminal::EndOfGame);

  DummyBackend backend;
  ClassicOptions opts;
  Search search(tree, &backend, std::make_unique<NullUciResponder>(), {},
                std::chrono::steady_clock::now(),
                std::make_unique<ChainedSearchStopper>(), false, false,
                opts.Get(), nullptr);
  SearchWorker worker(&search, search.GetParams());

  // Children of p only prove [DRAW, WHITE_WON] -> flipped [BLACK_WON, DRAW],
  // which is looser than p's seeded TB bound [BLACK_WON, BLACK_WON].
  ASSERT_TRUE(root->TryStartScoreUpdate());
  ASSERT_TRUE(p->TryStartScoreUpdate());
  ASSERT_TRUE(c1->TryStartScoreUpdate());
  SearchBoundsTestPeer::Backup(worker, c1, 0.0f, 1.0f, 2.0f, 2);

  EXPECT_FALSE(p->IsTerminal());
  EXPECT_EQ(p->GetBounds(),
            (Node::Bounds{GameResult::BLACK_WON, GameResult::BLACK_WON}));
  EXPECT_TRUE(p->IsTbBound());
}

TEST(ClassicBoundsTest, RefineTerminalWaitsForUnvisitedTablebaseWin) {
  NodeTree tree;
  tree.ResetToPosition(ChessBoard::kStartposFen, {});
  Node* root = tree.GetCurrentHead();

  // root -> p (BLACK_WON, TB, m=9) -> {c1 (WHITE_WON, TB, m=8, visited),
  //   c2 (WHITE_WON, TB, m=6, extended but not backed up yet),
  //   c3 (draw, first visit)}
  root->CreateEdges({MakeMove("e2e4")});
  root->TryStartScoreUpdate();
  root->FinalizeScoreUpdate(0.0f, 0.0f, 10.0f, 1);

  auto root_it = root->Edges();
  Node* p = root_it.GetOrSpawnNode(root);
  p->CreateEdges({MakeMove("d1h5"), MakeMove("f1c4"), MakeMove("g1f3")});
  p->MakeTerminal(GameResult::BLACK_WON, 9.0f, Node::Terminal::Tablebase);
  p->TryStartScoreUpdate();
  p->FinalizeScoreUpdate(-1.0f, 0.0f, 9.0f, 1);
  root->TryStartScoreUpdate();
  root->FinalizeScoreUpdate(1.0f, 0.0f, 10.0f, 1);

  auto p_it = p->Edges();
  Node* c1 = p_it.GetOrSpawnNode(p);
  c1->MakeTerminal(GameResult::WHITE_WON, 8.0f, Node::Terminal::Tablebase);
  c1->TryStartScoreUpdate();
  c1->FinalizeScoreUpdate(1.0f, 0.0f, 8.0f, 1);

  ++p_it;
  Node* c2 = p_it.GetOrSpawnNode(p);
  c2->MakeTerminal(GameResult::WHITE_WON, 6.0f, Node::Terminal::Tablebase);
  ASSERT_TRUE(c2->TryStartScoreUpdate());

  ++p_it;
  Node* c3 = p_it.GetOrSpawnNode(p);
  c3->MakeTerminal(GameResult::DRAW);

  DummyBackend backend;
  ClassicOptions opts;
  Search search(tree, &backend, std::make_unique<NullUciResponder>(), {},
                std::chrono::steady_clock::now(),
                std::make_unique<ChainedSearchStopper>(), false, false,
                opts.Get(), nullptr);
  SearchWorker worker(&search, search.GetParams());

  // c2 has N == 0, so its moves-left is not known yet and p keeps m = 9.
  ASSERT_TRUE(root->TryStartScoreUpdate());
  ASSERT_TRUE(p->TryStartScoreUpdate());
  ASSERT_TRUE(c3->TryStartScoreUpdate());
  SearchBoundsTestPeer::Backup(worker, c3, 0.0f, 1.0f, 0.0f, 2);
  EXPECT_TRUE(p->IsTbTerminal());
  EXPECT_FLOAT_EQ(p->GetM(), 9.0f);

  // Once c2 is backed up, p takes its shorter win.
  ASSERT_TRUE(root->TryStartScoreUpdate());
  ASSERT_TRUE(p->TryStartScoreUpdate());
  SearchBoundsTestPeer::Backup(worker, c2, 1.0f, 0.0f, 6.0f, 2);
  EXPECT_TRUE(p->IsTbTerminal());
  EXPECT_FLOAT_EQ(p->GetM(), 7.0f);
}

TEST(ClassicBoundsTest, MateIn1LeafPvEndsInCheckmate) {
  // 1. Winning mate-in-2 (7k/6p1/5K2/8/8/8/8/6R1 w - - 0 1: 1. Kf7 Kh7 2. Rh1#
  //    or 1. Rxg7 Kh8 2. Kg6 ...; fastest is M2 = 3 plies).
  {
    const std::string fen = "7k/6p1/5K2/8/8/8/8/6R1 w - - 0 1";
    NodeTree tree;
    tree.ResetToPosition(fen, {});
    GuidedEvalBackend backend;
    ClassicOptions opts;
    auto responder = std::make_unique<CapturingUciResponder>();
    auto* responder_ptr = responder.get();
    auto stopper = std::make_unique<ChainedSearchStopper>();
    stopper->AddStopper(std::make_unique<MateStopper>(2));
    stopper->AddStopper(std::make_unique<VisitsStopper>(5000, false));

    Search search(tree, &backend, std::move(responder), {},
                  std::chrono::steady_clock::now(), std::move(stopper), false,
                  false, opts.Get(), nullptr);
    search.RunBlocking(1);

    ASSERT_FALSE(responder_ptr->infos.empty());
    const auto& last = responder_ptr->infos.back();
    ASSERT_TRUE(last.mate.has_value());
    EXPECT_EQ(*last.mate, 2);
    VerifyMatePvEndsInCheckmate(fen, last, /*exact_length=*/true);
  }

  // 2. Losing mate-in-1 (6k1/5Q2/6K1/8/8/8/8/8 b - - 0 1: 1... Kh8 2. Qg7#).
  {
    const std::string fen = "6k1/5Q2/6K1/8/8/8/8/8 b - - 0 1";
    NodeTree tree;
    tree.ResetToPosition(fen, {});
    GuidedEvalBackend backend;
    ClassicOptions opts;
    auto responder = std::make_unique<CapturingUciResponder>();
    auto* responder_ptr = responder.get();
    auto stopper = std::make_unique<ChainedSearchStopper>();
    stopper->AddStopper(std::make_unique<VisitsStopper>(200, false));

    Search search(tree, &backend, std::move(responder), {},
                  std::chrono::steady_clock::now(), std::move(stopper), false,
                  false, opts.Get(), nullptr);
    search.RunBlocking(1);

    ASSERT_FALSE(responder_ptr->infos.empty());
    const auto& last = responder_ptr->infos.back();
    ASSERT_TRUE(last.mate.has_value());
    EXPECT_EQ(*last.mate, -1);
    VerifyMatePvEndsInCheckmate(fen, last, /*exact_length=*/true);
  }
}

TEST(ClassicBoundsTest, BothMate6PositionsPvEndsInCheckmate) {
  struct Case {
    std::string fen;
    std::vector<std::string> boosted;
    std::string expected_last_move;
  };
  const std::vector<Case> cases = {
      {"8/8/8/5N2/5Np1/6P1/7k/5K2 w - - 0 1",
       {"f1f2", "f5e3", "e3f1", "f4h3", "g3g4", "f1g3"},
       "f1g3"},
      {"6k1/rP2b1p1/8/1K5R/8/8/8/3R4 w - - 0 50",
       {"b7b8q", "b8a7", "d1d6", "h5h7", "h7e7", "d6d8", "d1d8", "d8f8",
        "h5h8", "b8h8", "b8e8", "b8f8", "d1f1", "a7f2", "d1d7", "b5a5",
        "b8b7", "a7b7", "d6d7", "f1f8", "h5f5", "a7a8", "d1h1", "a7e7"},
       ""},
  };

  for (const auto& tc : cases) {
    NodeTree tree;
    tree.ResetToPosition(tc.fen, {});
    GuidedEvalBackend backend(tc.boosted);
    ClassicOptions opts;
    auto responder = std::make_unique<CapturingUciResponder>();
    auto* responder_ptr = responder.get();
    auto stopper = std::make_unique<ChainedSearchStopper>();
    stopper->AddStopper(std::make_unique<MateStopper>(6));
    stopper->AddStopper(std::make_unique<VisitsStopper>(60000, false));

    Search search(tree, &backend, std::move(responder), {},
                  std::chrono::steady_clock::now(), std::move(stopper), false,
                  false, opts.Get(), nullptr);
    search.RunBlocking(1);

    ASSERT_FALSE(responder_ptr->infos.empty());
    int mate_info_count = 0;
    for (const auto& info : responder_ptr->infos) {
      if (info.mate.has_value() && std::abs(*info.mate) < 100) {
        ++mate_info_count;
        VerifyMatePvEndsInCheckmate(tc.fen, info, /*exact_length=*/true);
      }
    }
    EXPECT_GT(mate_info_count, 0);
    const auto& last = responder_ptr->infos.back();
    ASSERT_TRUE(last.mate.has_value());
    EXPECT_EQ(*last.mate, 6);
    if (!tc.expected_last_move.empty()) {
      ASSERT_FALSE(last.pv.empty());
      EXPECT_EQ(last.pv.back().ToString(false), tc.expected_last_move);
    }
  }
}

TEST(ClassicBoundsTest, MakeMoveClearsNonTerminalSoftBounds) {
  NodeTree tree;
  tree.ResetToPosition(ChessBoard::kStartposFen, {});
  Node* root = tree.GetCurrentHead();
  root->CreateEdges({MakeMove("e2e4")});
  Node* child = root->Edges().GetOrSpawnNode(root);
  child->SetBounds(GameResult::WHITE_WON, GameResult::WHITE_WON,
                   /*tb_bound=*/true);
  ASSERT_TRUE(child->HasTightenedBounds());

  tree.MakeMove(MakeMove("e2e4"));
  Node* new_head = tree.GetCurrentHead();
  EXPECT_EQ(new_head, child);
  EXPECT_FALSE(new_head->HasTightenedBounds());
  EXPECT_FALSE(new_head->IsTbBound());
}

TEST(ClassicBoundsTest, RevertTwoFoldClearsAncestorSoftBounds) {
  NodeTree tree;
  tree.ResetToPosition(ChessBoard::kStartposFen, {});
  Node* root = tree.GetCurrentHead();
  root->CreateEdges({MakeMove("e2e4")});
  root->TryStartScoreUpdate();
  root->FinalizeScoreUpdate(0.0f, 0.0f, 10.0f, 1);

  Node* gp = root->Edges().GetOrSpawnNode(root);
  gp->CreateEdges({MakeMove("e7e5")});
  gp->SetBounds(GameResult::WHITE_WON, GameResult::WHITE_WON,
                /*tb_bound=*/true);
  gp->TryStartScoreUpdate();
  gp->FinalizeScoreUpdate(0.0f, 1.0f, 10.0f, 1);

  Node* p = gp->Edges().GetOrSpawnNode(gp);
  p->CreateEdges({MakeMove("g1f3")});
  p->SetBounds(GameResult::BLACK_WON, GameResult::BLACK_WON,
               /*tb_bound=*/true);
  p->TryStartScoreUpdate();
  p->FinalizeScoreUpdate(0.0f, 1.0f, 10.0f, 1);

  Node* c = p->Edges().GetOrSpawnNode(p);
  c->MakeTerminal(GameResult::DRAW, 4.0f, Node::Terminal::TwoFold);
  c->TryStartScoreUpdate();
  c->FinalizeScoreUpdate(0.0f, 1.0f, 4.0f, 1);

  DummyBackend backend;
  ClassicOptions opts;
  Search search(tree, &backend, std::make_unique<NullUciResponder>(), {},
                std::chrono::steady_clock::now(),
                std::make_unique<ChainedSearchStopper>(), false, false,
                opts.Get(), nullptr);
  SearchWorker worker(&search, search.GetParams());

  // Depth 3 < cycle length 4: revert twofold and clear non-terminal ancestor
  // soft bounds along the reverted chain.
  SearchBoundsTestPeer::EnsureTwoFoldCorrect(worker, c, 3);
  EXPECT_FALSE(c->IsTerminal());
  EXPECT_FALSE(p->HasTightenedBounds());
  EXPECT_FALSE(gp->HasTightenedBounds());
}

}  // namespace classic

#ifdef HAVE_DAG_CLASSIC
namespace dag_classic {

struct SearchBoundsTestPeer {
  static void Backup(SearchWorker& worker, const BackupPath& path,
                     const PositionHistory& history, int multivisit = 1) {
    SearchWorker::NodeToProcess ntp =
        SearchWorker::NodeToProcess::Visit(path, history);
    ntp.multivisit = multivisit;
    SharedMutex::Lock lock(worker.search_->nodes_mutex_);
    worker.DoBackupUpdateSingleNode(ntp);
  }

  static bool ShouldStop(SearchWorker& worker, Node* node, bool is_root = false,
                         int repetitions = 0) {
    return worker.ShouldStopPickingHere(node, is_root, repetitions);
  }

  static void StoreMateProof(Search& search, uint64_t board_hash,
                             GameResult res, int plies_left, Move best_move) {
    search.mate_proof_cache_.Store(board_hash, res, plies_left, best_move);
  }

  static void SendInfo(Search& search) {
    SharedMutex::Lock nodes_lock(search.nodes_mutex_);
    Mutex::Lock counters_lock(search.counters_mutex_);
    classic::IterationStats stats;
    search.SendUciInfo(stats);
  }
};

TEST(DagClassicBoundsTest, RefineTerminalAndSyncAcrossTransposition) {
  NodeTree tree;
  tree.ResetToPosition(ChessBoard::kStartposFen, {});
  Node* root = tree.GetCurrentHead();
  auto root_ln = std::make_shared<LowNode>(
      MoveList{MakeMove("e2e4"), MakeMove("d2d4")});
  root_ln->FinalizeScoreUpdate(0.0f, 0.0f, 12.0f, 1);
  root->SetLowNode(root_ln);
  root->TryStartScoreUpdate();
  root->FinalizeScoreUpdate(0.0f, 0.0f, 13.0f, 1);

  auto root_it = root->Edges();
  Node* gp1 = root_it.GetOrSpawnNode(root);
  ++root_it;
  Node* gp2 = root_it.GetOrSpawnNode(root);

  auto gp1_ln = std::make_shared<LowNode>(
      MoveList{MakeMove("e7e5"), MakeMove("c7c5")});
  gp1_ln->FinalizeScoreUpdate(0.0f, 0.0f, 10.0f, 1);
  gp1->SetLowNode(gp1_ln);
  gp1->TryStartScoreUpdate();
  gp1->FinalizeScoreUpdate(0.0f, 0.0f, 11.0f, 1);

  auto gp2_ln = std::make_shared<LowNode>(
      MoveList{MakeMove("d7d5"), MakeMove("g8f6")});
  gp2_ln->FinalizeScoreUpdate(0.0f, 0.0f, 10.0f, 1);
  gp2->SetLowNode(gp2_ln);
  gp2->TryStartScoreUpdate();
  gp2->FinalizeScoreUpdate(0.0f, 0.0f, 11.0f, 1);

  // Shared transposition LowNode pl reached via both p1 (under gp1) and p2
  // (under gp2).
  auto pl = std::make_shared<LowNode>(
      MoveList{MakeMove("d1h5"), MakeMove("f1c4")});
  pl->MakeTerminal(GameResult::WHITE_WON, 9.0f, Terminal::Tablebase);
  pl->FinalizeScoreUpdate(1.0f, 0.0f, 9.0f, 2);

  Node* p1 = gp1->Edges().GetOrSpawnNode(gp1);
  p1->SetLowNode(pl);
  p1->MakeTerminal(GameResult::BLACK_WON, 10.0f, Terminal::Tablebase);
  p1->TryStartScoreUpdate();
  p1->FinalizeScoreUpdate(-1.0f, 0.0f, 10.0f, 1);
  gp1_ln->FinalizeScoreUpdate(-1.0f, 0.0f, 10.0f, 1);
  gp1->TryStartScoreUpdate();
  gp1->FinalizeScoreUpdate(1.0f, 0.0f, 11.0f, 1);
  root_ln->FinalizeScoreUpdate(1.0f, 0.0f, 11.0f, 1);
  root->TryStartScoreUpdate();
  root->FinalizeScoreUpdate(-1.0f, 0.0f, 12.0f, 1);

  Node* p2 = gp2->Edges().GetOrSpawnNode(gp2);
  p2->SetLowNode(pl);
  p2->MakeTerminal(GameResult::BLACK_WON, 10.0f, Terminal::Tablebase);
  p2->TryStartScoreUpdate();
  p2->FinalizeScoreUpdate(-1.0f, 0.0f, 10.0f, 1);
  gp2_ln->FinalizeScoreUpdate(-1.0f, 0.0f, 10.0f, 1);
  gp2->TryStartScoreUpdate();
  gp2->FinalizeScoreUpdate(1.0f, 0.0f, 11.0f, 1);
  root_ln->FinalizeScoreUpdate(1.0f, 0.0f, 11.0f, 1);
  root->TryStartScoreUpdate();
  root->FinalizeScoreUpdate(-1.0f, 0.0f, 12.0f, 1);

  ASSERT_TRUE(pl->IsTransposition());

  auto pl_it = p1->Edges();
  Node* c1 = pl_it.GetOrSpawnNode(p1);
  c1->MakeTerminal(GameResult::WHITE_WON, 9.0f, Terminal::Tablebase);
  c1->TryStartScoreUpdate();
  c1->FinalizeScoreUpdate(1.0f, 0.0f, 9.0f, 1);

  ++pl_it;
  Node* c2 = pl_it.GetOrSpawnNode(p1);
  c2->MakeTerminal(GameResult::WHITE_WON, 2.0f, Terminal::EndOfGame);

  DummyBackend backend;
  DagClassicOptions opts;
  TranspositionTable tt;
  Search search(tree, &backend, std::make_unique<NullUciResponder>(), {},
                std::chrono::steady_clock::now(),
                std::make_unique<classic::ChainedSearchStopper>(), false, false,
                opts.Get(), &tt, nullptr);
  SearchWorker worker(&search, search.GetParams());

  // 1. Backup c2 through path root -> gp1 -> p1 -> c2.
  ASSERT_TRUE(root->TryStartScoreUpdate());
  ASSERT_TRUE(gp1->TryStartScoreUpdate());
  ASSERT_TRUE(p1->TryStartScoreUpdate());
  ASSERT_TRUE(c2->TryStartScoreUpdate());
  BackupPath path1 = {{root, 0, 0}, {gp1, 0, 0}, {p1, 0, 0}, {c2, 0, 0}};
  SearchBoundsTestPeer::Backup(worker, path1, tree.GetPositionHistory());

  EXPECT_EQ(pl->GetTerminalType(), Terminal::EndOfGame);
  EXPECT_FLOAT_EQ(pl->GetM(), 2.0f);
  EXPECT_FALSE(p1->IsTbTerminal());
  EXPECT_FLOAT_EQ(p1->GetM(), 3.0f);
  EXPECT_TRUE(pl->WLDMInvariantsHold());
  EXPECT_TRUE(p1->WLDMInvariantsHold());
  EXPECT_TRUE(gp1_ln->WLDMInvariantsHold());
  EXPECT_TRUE(gp1->WLDMInvariantsHold());
  EXPECT_TRUE(root_ln->WLDMInvariantsHold());
  EXPECT_TRUE(root->WLDMInvariantsHold());

  // p2 hasn't been visited yet, so it still holds old TB m=10.
  EXPECT_TRUE(p2->IsTbTerminal());
  EXPECT_FLOAT_EQ(p2->GetM(), 10.0f);

  // 2. Backup a terminal visit through transposition path root -> gp2 -> p2.
  ASSERT_TRUE(root->TryStartScoreUpdate());
  ASSERT_TRUE(gp2->TryStartScoreUpdate());
  ASSERT_TRUE(p2->TryStartScoreUpdate());
  BackupPath path2 = {{root, 0, 0}, {gp2, 0, 0}, {p2, 0, 0}};
  SearchBoundsTestPeer::Backup(worker, path2, tree.GetPositionHistory());

  EXPECT_FALSE(p2->IsTbTerminal());
  EXPECT_FLOAT_EQ(p2->GetM(), 3.0f);
  EXPECT_TRUE(p2->WLDMInvariantsHold());
  EXPECT_TRUE(gp2_ln->WLDMInvariantsHold());
  EXPECT_TRUE(gp2->WLDMInvariantsHold());
  EXPECT_TRUE(root_ln->WLDMInvariantsHold());
  EXPECT_TRUE(root->WLDMInvariantsHold());
}

TEST(DagClassicBoundsTest, LosingParentRecomputesLongestLoss) {
  NodeTree tree;
  tree.ResetToPosition(ChessBoard::kStartposFen, {});
  Node* root = tree.GetCurrentHead();
  auto root_ln = std::make_shared<LowNode>(MoveList{MakeMove("e2e4")});
  root_ln->FinalizeScoreUpdate(0.0f, 0.0f, 12.0f, 1);
  root->SetLowNode(root_ln);
  root->TryStartScoreUpdate();
  root->FinalizeScoreUpdate(0.0f, 0.0f, 13.0f, 1);

  // gp is losing for its mover (gp_ln BLACK_WON, m=10; gp WHITE_WON, m=11).
  // Its two children are p1 (m=10) and p2 (m=4).
  Node* gp = root->Edges().GetOrSpawnNode(root);
  auto gp_ln = std::make_shared<LowNode>(
      MoveList{MakeMove("e7e5"), MakeMove("d7d5")});
  gp_ln->MakeTerminal(GameResult::BLACK_WON, 10.0f, Terminal::EndOfGame);
  gp_ln->FinalizeScoreUpdate(-1.0f, 0.0f, 10.0f, 2);
  gp->SetLowNode(gp_ln);
  gp->MakeTerminal(GameResult::WHITE_WON, 11.0f, Terminal::EndOfGame);
  gp->TryStartScoreUpdate();
  gp->FinalizeScoreUpdate(1.0f, 0.0f, 11.0f, 1);
  root_ln->FinalizeScoreUpdate(1.0f, 0.0f, 11.0f, 1);
  root->TryStartScoreUpdate();
  root->FinalizeScoreUpdate(-1.0f, 0.0f, 12.0f, 1);

  auto gp_it = gp->Edges();
  Node* p1 = gp_it.GetOrSpawnNode(gp);
  ++gp_it;
  Node* p2 = gp_it.GetOrSpawnNode(gp);

  p2->MakeTerminal(GameResult::BLACK_WON, 4.0f, Terminal::EndOfGame);
  p2->TryStartScoreUpdate();
  p2->FinalizeScoreUpdate(-1.0f, 0.0f, 4.0f, 1);

  auto p1_ln = std::make_shared<LowNode>(
      MoveList{MakeMove("d1h5"), MakeMove("f1c4")});
  p1_ln->MakeTerminal(GameResult::WHITE_WON, 9.0f, Terminal::EndOfGame);
  p1_ln->FinalizeScoreUpdate(1.0f, 0.0f, 9.0f, 1);
  p1->SetLowNode(p1_ln);
  p1->MakeTerminal(GameResult::BLACK_WON, 10.0f, Terminal::EndOfGame);
  p1->TryStartScoreUpdate();
  p1->FinalizeScoreUpdate(-1.0f, 0.0f, 10.0f, 1);

  auto p1_it = p1->Edges();
  Node* c1 = p1_it.GetOrSpawnNode(p1);
  c1->MakeTerminal(GameResult::WHITE_WON, 9.0f, Terminal::EndOfGame);
  c1->TryStartScoreUpdate();
  c1->FinalizeScoreUpdate(1.0f, 0.0f, 9.0f, 1);

  ++p1_it;
  Node* c2 = p1_it.GetOrSpawnNode(p1);
  c2->MakeTerminal(GameResult::WHITE_WON, 1.0f, Terminal::EndOfGame);

  DummyBackend backend;
  DagClassicOptions opts;
  TranspositionTable tt;
  Search search(tree, &backend, std::make_unique<NullUciResponder>(), {},
                std::chrono::steady_clock::now(),
                std::make_unique<classic::ChainedSearchStopper>(), false, false,
                opts.Get(), &tt, nullptr);
  SearchWorker worker(&search, search.GetParams());

  ASSERT_TRUE(root->TryStartScoreUpdate());
  ASSERT_TRUE(gp->TryStartScoreUpdate());
  ASSERT_TRUE(p1->TryStartScoreUpdate());
  ASSERT_TRUE(c2->TryStartScoreUpdate());
  BackupPath path = {{root, 0, 0}, {gp, 0, 0}, {p1, 0, 0}, {c2, 0, 0}};
  SearchBoundsTestPeer::Backup(worker, path, tree.GetPositionHistory());

  // p1 shortens from 10 to 2; gp's longest loss among {p1(2), p2(4)} is now 4!
  EXPECT_FLOAT_EQ(p1_ln->GetM(), 1.0f);
  EXPECT_FLOAT_EQ(p1->GetM(), 2.0f);
  EXPECT_FLOAT_EQ(gp_ln->GetM(), 4.0f);
  EXPECT_FLOAT_EQ(gp->GetM(), 5.0f);
  EXPECT_TRUE(gp_ln->WLDMInvariantsHold());
  EXPECT_TRUE(gp->WLDMInvariantsHold());
  EXPECT_TRUE(root_ln->WLDMInvariantsHold());
  EXPECT_TRUE(root->WLDMInvariantsHold());
}

TEST(DagClassicBoundsTest, SoftBoundPropagatesAndSyncsAcrossTransposition) {
  NodeTree tree;
  tree.ResetToPosition(ChessBoard::kStartposFen, {});
  Node* root = tree.GetCurrentHead();
  auto root_ln = std::make_shared<LowNode>(
      MoveList{MakeMove("e2e4"), MakeMove("d2d4")});
  root_ln->FinalizeScoreUpdate(0.0f, 0.0f, 15.0f, 1);
  root->SetLowNode(root_ln);
  root->TryStartScoreUpdate();
  root->FinalizeScoreUpdate(0.0f, 0.0f, 16.0f, 1);

  auto root_it = root->Edges();
  Node* gp1 = root_it.GetOrSpawnNode(root);
  ++root_it;
  Node* gp2 = root_it.GetOrSpawnNode(root);

  auto gp1_ln = std::make_shared<LowNode>(MoveList{MakeMove("e7e5")});
  gp1_ln->FinalizeScoreUpdate(0.0f, 0.0f, 14.0f, 1);
  gp1->SetLowNode(gp1_ln);
  gp1->TryStartScoreUpdate();
  gp1->FinalizeScoreUpdate(0.0f, 0.0f, 15.0f, 1);

  auto gp2_ln = std::make_shared<LowNode>(MoveList{MakeMove("d7d5")});
  gp2_ln->FinalizeScoreUpdate(0.0f, 0.0f, 14.0f, 1);
  gp2->SetLowNode(gp2_ln);
  gp2->TryStartScoreUpdate();
  gp2->FinalizeScoreUpdate(0.0f, 0.0f, 15.0f, 1);

  auto pl = std::make_shared<LowNode>(
      MoveList{MakeMove("d1h5"), MakeMove("f1c4")});
  pl->FinalizeScoreUpdate(0.0f, 0.0f, 13.0f, 2);

  Node* p1 = gp1->Edges().GetOrSpawnNode(gp1);
  p1->SetLowNode(pl);
  p1->TryStartScoreUpdate();
  p1->FinalizeScoreUpdate(0.0f, 0.0f, 14.0f, 1);

  Node* p2 = gp2->Edges().GetOrSpawnNode(gp2);
  p2->SetLowNode(pl);
  p2->TryStartScoreUpdate();
  p2->FinalizeScoreUpdate(0.0f, 0.0f, 14.0f, 1);
  ASSERT_TRUE(pl->IsTransposition());

  // Child c1 under pl is a soft-bounded TB win with its own LowNode.
  Node* c1 = p1->Edges().GetOrSpawnNode(p1);
  auto c1_ln = std::make_shared<LowNode>(MoveList{MakeMove("g7g6")});
  c1_ln->SetBounds(GameResult::BLACK_WON, GameResult::BLACK_WON,
                   /*tb_bound=*/true);
  c1_ln->FinalizeScoreUpdate(-0.8f, 0.1f, 12.0f, 1);
  c1->SetLowNode(c1_ln);
  c1->SetBounds(GameResult::WHITE_WON, GameResult::WHITE_WON,
                /*tb_bound=*/true);

  DagClassicOptions opts;
  DummyBackend backend;
  TranspositionTable tt;
  Search search(tree, &backend, std::make_unique<NullUciResponder>(), {},
                std::chrono::steady_clock::now(),
                std::make_unique<classic::ChainedSearchStopper>(), false, false,
                opts.Get(), &tt, nullptr);
  SearchWorker worker(&search, search.GetParams());

  // 1. Backup c1 via root -> gp1 -> p1 -> c1.
  ASSERT_TRUE(root->TryStartScoreUpdate());
  ASSERT_TRUE(gp1->TryStartScoreUpdate());
  ASSERT_TRUE(p1->TryStartScoreUpdate());
  ASSERT_TRUE(c1->TryStartScoreUpdate());
  BackupPath path1 = {{root, 0, 0}, {gp1, 0, 0}, {p1, 0, 0}, {c1, 0, 0}};
  SearchBoundsTestPeer::Backup(worker, path1, tree.GetPositionHistory());

  EXPECT_FALSE(pl->IsTerminal());
  EXPECT_EQ(pl->GetBounds(),
            (Bounds{GameResult::WHITE_WON, GameResult::WHITE_WON}));
  EXPECT_TRUE(pl->IsTbBound());

  EXPECT_FALSE(p1->IsTerminal());
  EXPECT_EQ(p1->GetBounds(),
            (Bounds{GameResult::BLACK_WON, GameResult::BLACK_WON}));
  EXPECT_TRUE(p1->IsTbBound());

  EXPECT_FALSE(gp1->IsTerminal());
  EXPECT_EQ(gp1->GetBounds(),
            (Bounds{GameResult::WHITE_WON, GameResult::WHITE_WON}));
  EXPECT_TRUE(gp1->IsTbBound());

  // p2 lags behind pl's new soft bounds, so ShouldStopPickingHere must return
  // true on p2 until it syncs!
  EXPECT_TRUE(SearchBoundsTestPeer::ShouldStop(worker, p2));

  // 2. Backup a visit stopping at p2 to sync p2 from pl and propagate to gp2.
  ASSERT_TRUE(root->TryStartScoreUpdate());
  ASSERT_TRUE(gp2->TryStartScoreUpdate());
  ASSERT_TRUE(p2->TryStartScoreUpdate());
  BackupPath path2 = {{root, 0, 0}, {gp2, 0, 0}, {p2, 0, 0}};
  SearchBoundsTestPeer::Backup(worker, path2, tree.GetPositionHistory());

  EXPECT_FALSE(p2->IsTerminal());
  EXPECT_EQ(p2->GetBounds(),
            (Bounds{GameResult::BLACK_WON, GameResult::BLACK_WON}));
  EXPECT_TRUE(p2->IsTbBound());
  EXPECT_FALSE(gp2->IsTerminal());
  EXPECT_EQ(gp2->GetBounds(),
            (Bounds{GameResult::WHITE_WON, GameResult::WHITE_WON}));
  EXPECT_TRUE(gp2->IsTbBound());
  EXPECT_FALSE(SearchBoundsTestPeer::ShouldStop(worker, p2));
  EXPECT_TRUE(pl->WLDMInvariantsHold());
  EXPECT_TRUE(p2->WLDMInvariantsHold());
  EXPECT_TRUE(gp2_ln->WLDMInvariantsHold());
  EXPECT_TRUE(gp2->WLDMInvariantsHold());
}

TEST(DagClassicBoundsTest, RefineTerminalWaitsForUnvisitedCheckmate) {
  NodeTree tree;
  tree.ResetToPosition(ChessBoard::kStartposFen, {});
  Node* root = tree.GetCurrentHead();
  auto root_ln = std::make_shared<LowNode>(MoveList{MakeMove("e2e4")});
  root_ln->FinalizeScoreUpdate(0.0f, 0.0f, 10.0f, 1);
  root->SetLowNode(root_ln);
  root->TryStartScoreUpdate();
  root->FinalizeScoreUpdate(0.0f, 0.0f, 11.0f, 1);

  // p's mover already has a proven win through c1 (pl m = 9). c2 is a
  // checkmate that ExtendNode created but that has not been backed up yet,
  // and c3 is a stalemate on its first visit.
  Node* p = root->Edges().GetOrSpawnNode(root);
  auto pl = std::make_shared<LowNode>(
      MoveList{MakeMove("d1h5"), MakeMove("f1c4"), MakeMove("g1f3")});
  pl->MakeTerminal(GameResult::WHITE_WON, 9.0f, Terminal::EndOfGame);
  pl->FinalizeScoreUpdate(1.0f, 0.0f, 9.0f, 1);
  p->SetLowNode(pl);
  p->MakeTerminal(GameResult::BLACK_WON, 10.0f, Terminal::EndOfGame);
  p->TryStartScoreUpdate();
  p->FinalizeScoreUpdate(-1.0f, 0.0f, 10.0f, 1);
  root_ln->FinalizeScoreUpdate(-1.0f, 0.0f, 10.0f, 1);
  root->TryStartScoreUpdate();
  root->FinalizeScoreUpdate(1.0f, 0.0f, 11.0f, 1);

  auto pl_it = p->Edges();
  Node* c1 = pl_it.GetOrSpawnNode(p);
  c1->MakeTerminal(GameResult::WHITE_WON, 9.0f, Terminal::EndOfGame);
  c1->TryStartScoreUpdate();
  c1->FinalizeScoreUpdate(1.0f, 0.0f, 9.0f, 1);

  ++pl_it;
  Node* c2 = pl_it.GetOrSpawnNode(p);
  c2->MakeTerminal(GameResult::WHITE_WON);
  ASSERT_TRUE(c2->TryStartScoreUpdate());

  ++pl_it;
  Node* c3 = pl_it.GetOrSpawnNode(p);
  c3->MakeTerminal(GameResult::DRAW);

  DummyBackend backend;
  DagClassicOptions opts;
  TranspositionTable tt;
  Search search(tree, &backend, std::make_unique<NullUciResponder>(), {},
                std::chrono::steady_clock::now(),
                std::make_unique<classic::ChainedSearchStopper>(), false, false,
                opts.Get(), &tt, nullptr);
  SearchWorker worker(&search, search.GetParams());

  // c2 has N == 0, so its moves-left is not known yet and pl keeps m = 9.
  ASSERT_TRUE(root->TryStartScoreUpdate());
  ASSERT_TRUE(p->TryStartScoreUpdate());
  ASSERT_TRUE(c3->TryStartScoreUpdate());
  BackupPath path3 = {{root, 0, 0}, {p, 0, 0}, {c3, 0, 0}};
  SearchBoundsTestPeer::Backup(worker, path3, tree.GetPositionHistory());
  EXPECT_FLOAT_EQ(pl->GetM(), 9.0f);
  EXPECT_FLOAT_EQ(p->GetM(), 10.0f);

  // Once c2 is backed up, pl is a mate in one move.
  ASSERT_TRUE(root->TryStartScoreUpdate());
  ASSERT_TRUE(p->TryStartScoreUpdate());
  BackupPath path2 = {{root, 0, 0}, {p, 0, 0}, {c2, 0, 0}};
  SearchBoundsTestPeer::Backup(worker, path2, tree.GetPositionHistory());
  EXPECT_FLOAT_EQ(pl->GetM(), 1.0f);
  EXPECT_FLOAT_EQ(p->GetM(), 2.0f);
  EXPECT_TRUE(pl->WLDMInvariantsHold());
  EXPECT_TRUE(p->WLDMInvariantsHold());
}

TEST(DagClassicBoundsTest, MateProofCacheHitAndEvictionPvEndsInCheckmate) {
  // Position after 1. Kf2 Kh1 2. Ne3 Kh2 in the knights mate-6:
  // White has forced mate in 4 (7 plies: e3f1 h2h1 f4h3 g4h3 g3g4 h3h2 f1g3#).
  PositionHistory setup;
  ChessBoard start_board;
  int rule50 = 0;
  int gameply = 1;
  start_board.SetFromFen("8/8/8/5N2/5Np1/6P1/7k/5K2 w - - 0 1", &rule50,
                         &gameply);
  setup.Reset(start_board, rule50, gameply);
  for (const std::string& uci : {"f1f2", "h2h1", "f5e3", "h1h2"}) {
    Move m = ParseUciMoveOnBoard(setup.Last().GetBoard(),
                                 setup.IsBlackToMove(), uci);
    setup.Append(m);
  }
  const std::string fen_before_e3f1 = PositionToFen(setup.Last());

  // Walk the exact 7-ply winning line e3f1 h2h1 f4h3 g4h3 g3g4 h3h2 f1g3# to
  // collect hashes and STM moves for MateProofCache.
  std::vector<uint64_t> hashes;
  std::vector<Move> stm_moves;
  for (const std::string& uci :
       {"e3f1", "h2h1", "f4h3", "g4h3", "g3g4", "h3h2", "f1g3"}) {
    hashes.push_back(setup.Last().GetBoard().Hash());
    Move m = ParseUciMoveOnBoard(setup.Last().GetBoard(),
                                 setup.IsBlackToMove(), uci);
    stm_moves.push_back(m);
    setup.Append(m);
  }
  ASSERT_TRUE(setup.Last().GetBoard().IsUnderCheck());
  ASSERT_TRUE(setup.Last().GetBoard().GenerateLegalMoves().empty());

  auto run_cache_leaf_test = [&](bool omit_middle_slot) {
    NodeTree tree;
    tree.ResetToPosition(fen_before_e3f1, {});
    Node* root = tree.GetCurrentHead();
    auto root_ln = std::make_shared<LowNode>(MoveList{stm_moves[0]});
    root_ln->FinalizeScoreUpdate(0.0f, 0.0f, 7.0f, 1);
    root->SetLowNode(root_ln);
    root->TryStartScoreUpdate();
    root->FinalizeScoreUpdate(0.0f, 0.0f, 8.0f, 1);

    // Child e3f1 is a childless MateProofCache-hit leaf: Black loses in 6 plies
    // -> Node has WHITE_WON (White wins) with m = 7.0f (score mate +4).
    Node* leaf = root->Edges().GetOrSpawnNode(root);
    leaf->MakeTerminal(GameResult::WHITE_WON, 7.0f, Terminal::EndOfGame);
    leaf->TryStartScoreUpdate();
    leaf->FinalizeScoreUpdate(1.0f, 0.0f, 7.0f, 1);
    ASSERT_FALSE(leaf->HasChildren());

    DummyBackend backend;
    DagClassicOptions opts;
    TranspositionTable tt;
    auto responder = std::make_unique<CapturingUciResponder>();
    auto* responder_ptr = responder.get();
    Search search(tree, &backend, std::move(responder), {},
                  std::chrono::steady_clock::now(),
                  std::make_unique<classic::ChainedSearchStopper>(), false,
                  false, opts.Get(), &tt, nullptr);

    // Populate MateProofCache for plies 6..2 (ply 1 is handled by mate-in-1).
    SearchBoundsTestPeer::StoreMateProof(search, hashes[1],
                                         GameResult::BLACK_WON, 6,
                                         stm_moves[1]);
    SearchBoundsTestPeer::StoreMateProof(search, hashes[2],
                                         GameResult::WHITE_WON, 5,
                                         stm_moves[2]);
    if (!omit_middle_slot) {
      SearchBoundsTestPeer::StoreMateProof(search, hashes[3],
                                           GameResult::BLACK_WON, 4,
                                           stm_moves[3]);
      SearchBoundsTestPeer::StoreMateProof(search, hashes[4],
                                           GameResult::WHITE_WON, 3,
                                           stm_moves[4]);
    }
    SearchBoundsTestPeer::StoreMateProof(search, hashes[5],
                                         GameResult::BLACK_WON, 2,
                                         stm_moves[5]);

    SearchBoundsTestPeer::SendInfo(search);

    ASSERT_EQ(responder_ptr->infos.size(), 1u);
    const auto& info = responder_ptr->infos.front();
    ASSERT_TRUE(info.mate.has_value());
    EXPECT_EQ(*info.mate, 4);
    VerifyMatePvEndsInCheckmate(fen_before_e3f1, info, /*exact_length=*/true);
    EXPECT_EQ(info.pv.back().ToString(false), "f1g3");
  };

  run_cache_leaf_test(/*omit_middle_slot=*/false);
  run_cache_leaf_test(/*omit_middle_slot=*/true);
}

TEST(DagClassicBoundsTest, BothMate6PositionsPvEndsInCheckmate) {
  struct Case {
    std::string fen;
    std::vector<std::string> boosted;
    std::string expected_last_move;
  };
  const std::vector<Case> cases = {
      {"8/8/8/5N2/5Np1/6P1/7k/5K2 w - - 0 1",
       {"f1f2", "f5e3", "e3f1", "f4h3", "g3g4", "f1g3"},
       "f1g3"},
      {"6k1/rP2b1p1/8/1K5R/8/8/8/3R4 w - - 0 50",
       {"b7b8q", "b8a7", "d1d6", "h5h7", "h7e7", "d6d8", "d1d8", "d8f8",
        "h5h8", "b8h8", "b8e8", "b8f8", "d1f1", "a7f2", "d1d7", "b5a5",
        "b8b7", "a7b7", "d6d7", "f1f8", "h5f5", "a7a8", "d1h1", "a7e7"},
       ""},
  };

  for (const auto& tc : cases) {
    NodeTree tree;
    tree.ResetToPosition(tc.fen, {});
    GuidedEvalBackend backend(tc.boosted);
    DagClassicOptions opts;
    TranspositionTable tt;
    auto responder = std::make_unique<CapturingUciResponder>();
    auto* responder_ptr = responder.get();
    auto stopper = std::make_unique<classic::ChainedSearchStopper>();
    stopper->AddStopper(std::make_unique<classic::MateStopper>(6));
    stopper->AddStopper(std::make_unique<classic::VisitsStopper>(60000, false));

    Search search(tree, &backend, std::move(responder), {},
                  std::chrono::steady_clock::now(), std::move(stopper), false,
                  false, opts.Get(), &tt, nullptr);
    search.RunBlocking(1);

    ASSERT_FALSE(responder_ptr->infos.empty());
    int mate_info_count = 0;
    for (const auto& info : responder_ptr->infos) {
      if (info.mate.has_value() && std::abs(*info.mate) < 100) {
        ++mate_info_count;
        VerifyMatePvEndsInCheckmate(tc.fen, info, /*exact_length=*/true);
      }
    }
    EXPECT_GT(mate_info_count, 0);
    const auto& last = responder_ptr->infos.back();
    ASSERT_TRUE(last.mate.has_value());
    EXPECT_EQ(*last.mate, 6);
    if (!tc.expected_last_move.empty()) {
      ASSERT_FALSE(last.pv.empty());
      EXPECT_EQ(last.pv.back().ToString(false), tc.expected_last_move);
    }
  }
}

TEST(DagClassicBoundsTest,
     RepetitionInvalidatesSoftWinWithoutPollutingSharedLowNode) {
  NodeTree tree;
  tree.ResetToPosition(ChessBoard::kStartposFen, {});
  Node* root = tree.GetCurrentHead();
  auto root_ln = std::make_shared<LowNode>(
      MoveList{MakeMove("e2e4"), MakeMove("d2d4")});
  root_ln->FinalizeScoreUpdate(0.0f, 0.0f, 14.0f, 1);
  root->SetLowNode(root_ln);
  root->TryStartScoreUpdate();
  root->FinalizeScoreUpdate(0.0f, 0.0f, 15.0f, 1);

  auto root_it = root->Edges();
  Node* p = root_it.GetOrSpawnNode(root);
  ++root_it;
  Node* other_p = root_it.GetOrSpawnNode(root);

  // Shared LowNode pl initially carries a soft TB win derived earlier.
  auto pl = std::make_shared<LowNode>(
      MoveList{MakeMove("e7e5"), MakeMove("d7d5")});
  pl->SetBounds(GameResult::WHITE_WON, GameResult::WHITE_WON,
                /*tb_bound=*/true);
  pl->FinalizeScoreUpdate(0.8f, 0.1f, 12.0f, 2);

  p->SetLowNode(pl);
  p->SetBounds(GameResult::BLACK_WON, GameResult::BLACK_WON, /*tb_bound=*/true);
  p->TryStartScoreUpdate();
  p->FinalizeScoreUpdate(-0.8f, 0.1f, 13.0f, 1);

  other_p->SetLowNode(pl);
  other_p->SetBounds(GameResult::BLACK_WON, GameResult::BLACK_WON,
                     /*tb_bound=*/true);
  other_p->TryStartScoreUpdate();
  other_p->FinalizeScoreUpdate(-0.8f, 0.1f, 13.0f, 1);
  ASSERT_TRUE(pl->IsTransposition());

  // Child c1 under p had a TB win LowNode, while c2 is unvisited (unknown).
  Node* c1 = p->Edges().GetOrSpawnNode(p);
  auto c1_ln = std::make_shared<LowNode>(MoveList{MakeMove("g1f3")});
  c1_ln->SetBounds(GameResult::BLACK_WON, GameResult::BLACK_WON,
                   /*tb_bound=*/true);
  c1_ln->FinalizeScoreUpdate(-0.8f, 0.1f, 11.0f, 1);
  c1->SetLowNode(c1_ln);
  c1->SetBounds(GameResult::WHITE_WON, GameResult::WHITE_WON,
                /*tb_bound=*/true);
  c1->TryStartScoreUpdate();
  c1->FinalizeScoreUpdate(0.8f, 0.1f, 12.0f, 1);

  DagClassicOptions opts;
  DummyBackend backend;
  TranspositionTable tt;
  Search search(tree, &backend, std::make_unique<NullUciResponder>(), {},
                std::chrono::steady_clock::now(),
                std::make_unique<classic::ChainedSearchStopper>(), false, false,
                opts.Get(), &tt, nullptr);
  SearchWorker worker(&search, search.GetParams());

  // Backing up c1 as a 3-fold repetition overrides its TB win -> invalidates
  // p's stale win bounds, without writing a path-local draw onto c1_ln or
  // stripping the shared pl's TB bounds.
  ASSERT_TRUE(root->TryStartScoreUpdate());
  ASSERT_TRUE(p->TryStartScoreUpdate());
  ASSERT_TRUE(c1->TryStartScoreUpdate());
  BackupPath path = {{root, 0, 0}, {p, 0, 0}, {c1, 2, 0}};
  SearchBoundsTestPeer::Backup(worker, path, tree.GetPositionHistory());

  EXPECT_TRUE(c1->IsRepetition());
  EXPECT_EQ(c1_ln->GetBounds(),
            (Bounds{GameResult::BLACK_WON, GameResult::BLACK_WON}));
  // The path node is invalidated, but the shared LowNode keeps its TB bound:
  // clearing it would disable the 0.95 Q band for every other path through pl.
  EXPECT_EQ(pl->GetBounds(),
            (Bounds{GameResult::WHITE_WON, GameResult::WHITE_WON}));
  EXPECT_TRUE(pl->IsTbBound());
  EXPECT_EQ(p->GetBounds(),
            (Bounds{GameResult::BLACK_WON, GameResult::WHITE_WON}));
  EXPECT_FALSE(p->IsTbBound());
  EXPECT_EQ(other_p->GetBounds(),
            (Bounds{GameResult::BLACK_WON, GameResult::BLACK_WON}));
  EXPECT_TRUE(other_p->IsTbBound());

  // A later non-repeating backup through the same shared pl must not re-sync
  // p's history-blind TB bounds from pl.
  auto p_it = p->Edges();
  ++p_it;
  Node* c2 = p_it.GetOrSpawnNode(p);
  auto c2_ln = std::make_shared<LowNode>(MoveList{MakeMove("d7d5")});
  c2_ln->FinalizeScoreUpdate(0.0f, 0.0f, 10.0f, 1);
  c2->SetLowNode(c2_ln);
  c2->TryStartScoreUpdate();
  c2->FinalizeScoreUpdate(0.0f, 0.0f, 10.0f, 1);

  ASSERT_TRUE(root->TryStartScoreUpdate());
  ASSERT_TRUE(p->TryStartScoreUpdate());
  ASSERT_TRUE(c2->TryStartScoreUpdate());
  BackupPath path2 = {{root, 0, 0}, {p, 0, 0}, {c2, 0, 0}};
  SearchBoundsTestPeer::Backup(worker, path2, tree.GetPositionHistory());
  EXPECT_EQ(p->GetBounds(),
            (Bounds{GameResult::BLACK_WON, GameResult::WHITE_WON}));
  EXPECT_FALSE(p->IsTbBound());
}

TEST(DagClassicBoundsTest, MakeNotTerminalDetachesSharedLowNode) {
  NodeTree tree;
  tree.ResetToPosition(ChessBoard::kStartposFen, {});
  Node* root = tree.GetCurrentHead();
  auto root_ln = std::make_shared<LowNode>(
      MoveList{MakeMove("e2e4"), MakeMove("d2d4")});
  root->SetLowNode(root_ln);

  auto root_it = root->Edges();
  Node* p1 = root_it.GetOrSpawnNode(root);
  ++root_it;
  Node* p2 = root_it.GetOrSpawnNode(root);

  auto shared_ln = std::make_shared<LowNode>(MoveList{MakeMove("e7e5")});
  shared_ln->MakeTerminal(GameResult::WHITE_WON, 5.0f, Terminal::Tablebase);
  shared_ln->FinalizeScoreUpdate(1.0f, 0.0f, 5.0f, 2);

  p1->SetLowNode(shared_ln);
  p1->MakeTerminal(GameResult::BLACK_WON, 6.0f, Terminal::Tablebase);
  p2->SetLowNode(shared_ln);
  p2->MakeTerminal(GameResult::BLACK_WON, 6.0f, Terminal::Tablebase);
  ASSERT_TRUE(shared_ln->IsTransposition());

  p1->MakeNotTerminal();
  EXPECT_FALSE(p1->IsTerminal());
  EXPECT_EQ(p1->GetLowNode(), nullptr);
  EXPECT_EQ(p1->GetN(), 0u);
  // Shared LowNode and other parent remain completely intact.
  EXPECT_TRUE(shared_ln->IsTerminal());
  EXPECT_EQ(shared_ln->GetN(), 2u);
  EXPECT_FLOAT_EQ(shared_ln->GetM(), 5.0f);
  EXPECT_FALSE(shared_ln->IsTransposition());
  EXPECT_TRUE(p2->IsTerminal());
}

TEST(DagClassicBoundsTest, MakeMoveClearsNonTerminalSoftBounds) {
  NodeTree tree;
  tree.ResetToPosition(ChessBoard::kStartposFen, {});
  Node* root = tree.GetCurrentHead();
  auto root_ln = std::make_shared<LowNode>(MoveList{MakeMove("e2e4")});
  root->SetLowNode(root_ln);

  Node* child = root->Edges().GetOrSpawnNode(root);
  auto child_ln = std::make_shared<LowNode>(MoveList{MakeMove("e7e5")});
  child_ln->SetBounds(GameResult::BLACK_WON, GameResult::BLACK_WON,
                      /*tb_bound=*/true);
  child->SetLowNode(child_ln);
  child->SetBounds(GameResult::WHITE_WON, GameResult::WHITE_WON,
                   /*tb_bound=*/true);
  child->SetRepetition();

  tree.MakeMove(MakeMove("e2e4"));
  Node* new_head = tree.GetCurrentHead();
  EXPECT_EQ(new_head, child);
  EXPECT_FALSE(new_head->HasTightenedBounds());
  EXPECT_FALSE(new_head->IsTbBound());
  EXPECT_FALSE(new_head->IsRepetition());
  EXPECT_FALSE(child_ln->HasTightenedBounds());
  EXPECT_FALSE(child_ln->IsTbBound());
}

}  // namespace dag_classic
#endif
}  // namespace lczero

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  lczero::InitializeMagicBitboards();
  return RUN_ALL_TESTS();
}
