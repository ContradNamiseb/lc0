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

#include "chess/gamestate.h"
#include "neural/shared_params.h"
#include "search/modular/params.h"
#include "search/modular/search.h"
#include "search/modular/stoppers/factory.h"
#include "search/register.h"
#include "search/search.h"
#include "utils/trace.h"

namespace lczero {
namespace modular {
namespace {

const OptionId kThreadsOptionId{
    {.long_flag = "threads",
     .uci_option = "Threads",
     .help_text =
         "Number of (CPU) worker threads to use, 0 for the backend default.",
     .short_flag = 't',
     .visibility = OptionId::kAlwaysVisible}};
const OptionId kClearTree{
    {.long_flag = "",
     .uci_option = "ClearTree",
     .help_text = "Clear the tree before the next search.",
     .visibility = OptionId::kProOnly}};

class ModularSearch : public SearchBase {
 public:
  ModularSearch(UciResponder* responder, const OptionsDict* options)
      : SearchBase(responder), options_(options) {}

 private:
  void NewGame() override;
  void SetPosition(const GameState& pos) override;
  void StartSearch(const GoParams&) override;
  void StartClock() override {
    move_start_time_ = std::chrono::steady_clock::now();
  }
  void WaitSearch() override {
    if (search_) search_->Wait();
  }
  void StopSearch() override {
    if (search_) search_->Stop();
  }
  void AbortSearch() override {
    if (search_) search_->Abort();
  }

  const OptionsDict* options_;
  std::unique_ptr<TimeManager> time_manager_;
  std::unique_ptr<Search> search_;
  std::unique_ptr<NodeTree> tree_;
  std::optional<std::chrono::steady_clock::time_point> move_start_time_;
};

MoveList StringsToMovelist(const std::vector<std::string>& moves,
                           const ChessBoard& board) {
  MoveList result;
  if (!moves.empty()) {
    result.reserve(moves.size());
    const auto legal_moves = board.GenerateLegalMoves();
    for (const auto& move : moves) {
      const Move m = board.ParseMove(move);
      if (std::find(legal_moves.begin(), legal_moves.end(), m) !=
          legal_moves.end()) {
        result.emplace_back(m);
      }
    }
    if (result.empty()) throw Exception("No legal searchmoves.");
  }
  return result;
}

void ModularSearch::NewGame() {
  LCTRACE_FUNCTION_SCOPE;
  search_.reset();
  tree_.reset();
  time_manager_ = MakeTimeManager(*options_);
}

void ModularSearch::SetPosition(const GameState& pos) {
  LCTRACE_FUNCTION_SCOPE;
  if (!tree_) tree_ = std::make_unique<NodeTree>();
  const bool is_same_game = tree_->ResetToPosition(pos);
  if (!is_same_game) time_manager_ = MakeTimeManager(*options_);
}

void ModularSearch::StartSearch(const GoParams& params) {
  LCTRACE_FUNCTION_SCOPE;
  // Destroy any previous Search before mutating or inspecting tree_ so old
  // worker threads cannot race with ClearTree / TrimTreeAtHead().
  search_.reset();
  if (!tree_) tree_ = std::make_unique<NodeTree>();
  auto forwarder =
      std::make_unique<NonOwningUciRespondForwarder>(uci_responder_);
  if (options_->Get<Button>(kClearTree).TestAndReset()) tree_->TrimTreeAtHead();

  const auto cache_size =
      options_->Get<int>(SharedBackendParams::kNNCacheSizeId);
  const size_t kAvgNodeSize =
      sizeof(Node) +
      MemoryWatchingStopper::kAvgMovesPerPosition * sizeof(Edge);
  const size_t kAvgCacheItemSize =
      3 * sizeof(float) + sizeof(std::unique_ptr<float[]>) +
      sizeof(float[MemoryWatchingStopper::kAvgMovesPerPosition]);
  size_t total_memory = tree_->GetCurrentHead()->GetN() * kAvgNodeSize +
                        cache_size * kAvgCacheItemSize;
  auto stopper = time_manager_->GetStopper(
      params, tree_->HeadPosition(), total_memory, kAvgNodeSize,
      tree_->GetCurrentHead()->GetN());
  const auto start_time =
      move_start_time_.value_or(std::chrono::steady_clock::now());
  search_ = std::make_unique<Search>(
      *tree_, backend_, std::move(forwarder),
      StringsToMovelist(params.searchmoves, tree_->HeadPosition().GetBoard()),
      start_time, std::move(stopper), params.infinite, params.ponder, *options_,
      syzygy_tb_);

  LOGFILE << "Timer started at "
          << FormatTime(SteadyClockToSystemClock(start_time));
  search_->StartThreads(options_->Get<int>(kThreadsOptionId));
}

class ModularSearchFactory : public SearchFactory {
  std::string_view GetName() const override { return "modular"; }
  std::unique_ptr<SearchBase> CreateSearch(
      UciResponder* responder, const OptionsDict* options) const override {
    LCTRACE_FUNCTION_SCOPE;
    return std::make_unique<ModularSearch>(responder, options);
  }

  void PopulateParams(OptionsParser* parser) const override {
    parser->Add<IntOption>(kThreadsOptionId, 0, 128) = 0;
    SearchParams::Populate(parser);
    PopulateModularParams(parser);
    PopulateTimeManagementOptions(RunType::kUci, parser);

    parser->Add<ButtonOption>(kClearTree);
  }
};

REGISTER_SEARCH(ModularSearchFactory);

}  // namespace
}  // namespace modular
}  // namespace lczero
