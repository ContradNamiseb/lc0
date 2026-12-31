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
*/

#include <chrono>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "chess/board.h"
#include "gtest/gtest.h"
#include "neural/backend.h"
#include "neural/shared_params.h"
#include "search/classic/node.h"
#include "search/classic/params.h"
#include "search/classic/search.h"
#include "search/classic/stoppers/stoppers.h"
#include "utils/optionsparser.h"

namespace lczero {
namespace classic {
namespace {

using EvalCallback =
    std::function<void(const EvalPosition& pos, EvalResultPtr result)>;

class ScriptedBackendComputation final : public BackendComputation {
 public:
  explicit ScriptedBackendComputation(EvalCallback callback)
      : callback_(std::move(callback)) {}

  size_t UsedBatchSize() const override { return batch_size_; }

  AddInputResult AddInput(const EvalPosition& pos,
                          EvalResultPtr result) override {
    callback_(pos, result);
    ++batch_size_;
    return ENQUEUED_FOR_EVAL;
  }

  void ComputeBlocking() override {}

 private:
  EvalCallback callback_;
  size_t batch_size_ = 0;
};

class ScriptedBackend final : public Backend {
 public:
  explicit ScriptedBackend(EvalCallback callback)
      : callback_(std::move(callback)) {}

  BackendAttributes GetAttributes() const override {
    return BackendAttributes{
        .has_mlh = false,
        .has_wdl = true,
        .runs_on_cpu = true,
        .suggested_num_search_threads = 1,
        .recommended_batch_size = 1,
        .maximum_batch_size = 1,
    };
  }

  std::unique_ptr<BackendComputation> CreateComputation() override {
    return std::make_unique<ScriptedBackendComputation>(callback_);
  }

 private:
  EvalCallback callback_;
};

class CapturingUciResponder final : public UciResponder {
 public:
  void OutputBestMove(BestMoveInfo* /*info*/) override {}
  void OutputThinkingInfo(std::vector<ThinkingInfo>* infos) override {
    for (const auto& info : *infos) {
      if (!info.comment.empty()) {
        comments_.push_back(info.comment);
      }
    }
  }

  const std::vector<std::string>& comments() const { return comments_; }

 private:
  std::vector<std::string> comments_;
};

Node* FindChildByUci(Node* parent, std::string_view uci,
                     bool is_black_to_move) {
  for (const auto& edge : parent->Edges()) {
    if (edge.GetMove(is_black_to_move).ToString(false) == uci) {
      return edge.node();
    }
  }
  return nullptr;
}

TEST(CheckBoostingTest, NodeCheckFlagsAndMakeSolid) {
  NodeTree tree;
  tree.ResetToPosition("4k3/8/8/8/8/8/1R6/4K3 w - - 0 1", {});
  Node* root = tree.GetCurrentHead();
  ASSERT_NE(root, nullptr);
  EXPECT_FALSE(root->GetCheck());
  EXPECT_FALSE(root->HasCheckTactic());

  const ChessBoard board = tree.HeadPosition().GetBoard();
  const MoveList legal_moves = board.GenerateLegalMoves();
  root->CreateEdges(legal_moves);

  const Move check_move = board.ParseMove("b2b8");
  const Move quiet_move = board.ParseMove("e1f1");
  Node* check_child = nullptr;
  Node* quiet_child = nullptr;
  for (auto& edge : root->Edges()) {
    if (edge.GetMove(false) == check_move) {
      EXPECT_TRUE(edge.GetCheck());
      check_child = edge.GetOrSpawnNode(root);
    } else if (edge.GetMove(false) == quiet_move) {
      EXPECT_FALSE(edge.GetCheck());
      quiet_child = edge.GetOrSpawnNode(root);
    }
  }
  ASSERT_NE(check_child, nullptr);
  ASSERT_NE(quiet_child, nullptr);
  EXPECT_TRUE(check_child->GetCheck());
  EXPECT_FALSE(quiet_child->GetCheck());

  quiet_child->SetHasCheckTactic(true);
  EXPECT_TRUE(quiet_child->HasCheckTactic());
  ASSERT_TRUE(root->MakeSolid());

  Node* solid_check_child = FindChildByUci(root, "b2b8", false);
  Node* solid_quiet_child = FindChildByUci(root, "e1f1", false);
  ASSERT_NE(solid_check_child, nullptr);
  ASSERT_NE(solid_quiet_child, nullptr);
  EXPECT_TRUE(solid_check_child->GetCheck());
  EXPECT_FALSE(solid_quiet_child->GetCheck());
  EXPECT_TRUE(solid_quiet_child->HasCheckTactic());
}

void RunThreePlyCheckSearch(bool use_check_boosting, float check_leaf_q,
                            NodeTree* tree,
                            std::vector<std::string>* verbose_comments) {
  // Depth 0 (White): Rb2-a2 (quiet, p=0.95)
  // Depth 1 (Black): Kh8-g8 (quiet, p=0.95)
  // Depth 2 (White): Ra2-a8+ (check, p=0.95) -> evaluated at depth 3 (Black).
  tree->ResetToPosition("7k/8/8/8/8/8/1R6/K7 w - - 0 1", {});

  ScriptedBackend backend([&](const EvalPosition& eval_pos,
                              EvalResultPtr result) {
    const Position& last_pos = eval_pos.pos.back();
    const bool is_black = last_pos.IsBlackToMove();
    const size_t ply = eval_pos.pos.size() - 1;
    if (result.d) *result.d = 0.0f;
    if (result.m) *result.m = 20.0f;
    if (result.q) {
      if (ply == 3) {
        *result.q = check_leaf_q;
      } else if (ply > 3) {
        *result.q = ((ply - 3) % 2 == 0) ? check_leaf_q : -check_leaf_q;
      } else {
        *result.q = 0.0f;
      }
    }

    std::string preferred_uci;
    if (ply == 0) {
      preferred_uci = "b2a2";
    } else if (ply == 1) {
      preferred_uci = "h8g8";
    } else if (ply == 2) {
      preferred_uci = "a2a8";
    }

    const size_t num_moves =
        std::min(eval_pos.legal_moves.size(), result.p.size());
    for (size_t i = 0; i < num_moves; ++i) {
      Move move = eval_pos.legal_moves[i];
      if (is_black) move.Flip();
      if (!preferred_uci.empty() && move.ToString(false) == preferred_uci) {
        result.p[i] = 0.95f;
      } else {
        result.p[i] =
            0.05f / static_cast<float>(std::max<size_t>(1, num_moves - 1));
      }
    }
  });

  OptionsParser parser;
  SharedBackendParams::Populate(&parser);
  SearchParams::Populate(&parser);
  OptionsDict* options = parser.GetMutableOptions();
  options->Set<bool>(SearchParams::kUseCheckBoostingId, use_check_boosting);
  options->Set<bool>(BaseSearchParams::kVerboseStatsId, true);
  options->Set<int>(BaseSearchParams::kMiniBatchSizeId, 1);
  options->Set<int>(BaseSearchParams::kTaskWorkersPerSearchWorkerId, 0);
  options->Set<int>(SearchParams::kMaxPrefetchBatchId, 0);

  auto responder = std::make_unique<CapturingUciResponder>();
  CapturingUciResponder* responder_ptr = responder.get();
  auto stopper = std::make_unique<VisitsStopper>(8, false);

  Search search(*tree, &backend, std::move(responder), {},
                std::chrono::steady_clock::now(), std::move(stopper), false,
                false, *options, nullptr);
  search.RunBlocking(1);
  *verbose_comments = responder_ptr->comments();
}

TEST(CheckBoostingTest, SurpriseCheckBackupSetsTwoPlyFlagAndGatesVerboseStats) {
  // With check_leaf_q = -0.80f (bad for Black at depth 3 -> v = +0.80f for
  // White), Ra2-a8+ beats parent Kg8's WL (0.0f) by +0.80 > +0.10.
  NodeTree boosted_tree;
  std::vector<std::string> boosted_comments;
  RunThreePlyCheckSearch(/*use_check_boosting=*/true, /*check_leaf_q=*/-0.80f,
                         &boosted_tree, &boosted_comments);

  Node* root = boosted_tree.GetCurrentHead();
  ASSERT_NE(root, nullptr);
  Node* depth1_ra2 = FindChildByUci(root, "b2a2", false);
  ASSERT_NE(depth1_ra2, nullptr);

  Node* depth2_kg8 = FindChildByUci(depth1_ra2, "h8g8", true);
  ASSERT_NE(depth2_kg8, nullptr);

  Node* depth3_ra8_check = FindChildByUci(depth2_kg8, "a2a8", false);
  ASSERT_NE(depth3_ra8_check, nullptr);
  EXPECT_TRUE(depth3_ra8_check->GetCheck());

  // 2-ply backup sets parent (Kg8) and grandparent (Ra2), NOT root (3 plies).
  EXPECT_TRUE(depth2_kg8->HasCheckTactic());
  EXPECT_TRUE(depth1_ra2->HasCheckTactic());
  EXPECT_FALSE(root->HasCheckTactic());

  bool saw_check_column = false;
  for (const std::string& comment : boosted_comments) {
    if (comment.find("C: ") != std::string::npos &&
        comment.find("(Check: ") != std::string::npos) {
      saw_check_column = true;
      break;
    }
  }
  EXPECT_TRUE(saw_check_column);

  // With --use-check-boosting=false, zero nodes are tagged and verbose stats
  // omit both C: and (Check:).
  NodeTree disabled_tree;
  std::vector<std::string> disabled_comments;
  RunThreePlyCheckSearch(/*use_check_boosting=*/false, /*check_leaf_q=*/-0.80f,
                         &disabled_tree, &disabled_comments);

  Node* disabled_root = disabled_tree.GetCurrentHead();
  Node* disabled_ra2 = FindChildByUci(disabled_root, "b2a2", false);
  ASSERT_NE(disabled_ra2, nullptr);
  Node* disabled_kg8 = FindChildByUci(disabled_ra2, "h8g8", true);
  ASSERT_NE(disabled_kg8, nullptr);
  EXPECT_FALSE(disabled_kg8->HasCheckTactic());
  EXPECT_FALSE(disabled_ra2->HasCheckTactic());
  EXPECT_FALSE(disabled_root->HasCheckTactic());

  ASSERT_FALSE(disabled_comments.empty());
  for (const std::string& comment : disabled_comments) {
    EXPECT_EQ(comment.find("C: "), std::string::npos) << comment;
    EXPECT_EQ(comment.find("(Check: "), std::string::npos) << comment;
  }
}

TEST(CheckBoostingTest, NonSurpriseCheckDoesNotSetFlag) {
  // With check_leaf_q = +0.50f (good for Black at depth 3 -> v = -0.50f for
  // White), Ra2-a8+ is worse than parent Kg8's WL (0.0f), so no flag is set.
  NodeTree tree;
  std::vector<std::string> comments;
  RunThreePlyCheckSearch(/*use_check_boosting=*/true, /*check_leaf_q=*/0.50f,
                         &tree, &comments);

  Node* root = tree.GetCurrentHead();
  Node* depth1_ra2 = FindChildByUci(root, "b2a2", false);
  ASSERT_NE(depth1_ra2, nullptr);

  Node* depth2_kg8 = FindChildByUci(depth1_ra2, "h8g8", true);
  ASSERT_NE(depth2_kg8, nullptr);

  EXPECT_FALSE(depth2_kg8->HasCheckTactic());
  EXPECT_FALSE(depth1_ra2->HasCheckTactic());
  EXPECT_FALSE(root->HasCheckTactic());
}

}  // namespace
}  // namespace classic
}  // namespace lczero

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  lczero::InitializeMagicBitboards();
  return RUN_ALL_TESTS();
}
