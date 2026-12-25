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

#include <string>

#include "chess/board.h"
#include "chess/position.h"
#include "utils/exception.h"

namespace lczero {
namespace modular {

enum class MateProofMode { kOff, kMateIn1, kMateIn2 };

inline MateProofMode ParseMateProofMode(const std::string& name) {
  if (name == "off") return MateProofMode::kOff;
  if (name == "mate1") return MateProofMode::kMateIn1;
  if (name == "mate2") return MateProofMode::kMateIn2;
  throw Exception("Unknown modular mate proof mode: " + name);
}

// Returns true if playing legal @candidate_move on @board_before immediately
// checkmates the opponent. Mirrors after ApplyMove so the board stays
// side-to-move normalized.
inline bool DeliversCheckmate(const ChessBoard& board_before,
                              Move candidate_move) {
  ChessBoard board_after = board_before;
  board_after.ApplyMove(candidate_move);
  board_after.Mirror();
  return board_after.GenerateLegalMoves().empty() && board_after.IsUnderCheck();
}

// Exact mate-in-1 / mate-in-2 proof at node expansion time:
// - Returns 1 if the side to move at history->Last() has an immediate mate in
//   1 (terminal loss for the player who just moved: BLACK_WON, M=1). Sound even
//   at rule50 == 99 or on a repeated position because checkmate immediately ends
//   the game.
// - If mode == kMateIn2 and no mate in 1 exists, returns 2 iff every legal
//   defense_move leaves the game undecided (not stalemate, not 50-move draw
//   rule50 >= 100, not 3-fold repetition, and not tree 2-fold repetition when
//   @two_fold_draws is enabled at @depth >= 4) AND allows the opponent to
//   deliver immediate mate in 1 (terminal win for previous mover: WHITE_WON,
//   M=2).
// - Returns 0 otherwise.
// Note: @history is restored to its exact entry state before returning.
inline int ProveForcedMate(PositionHistory* history,
                           const MoveList& legal_moves, MateProofMode mode,
                           bool two_fold_draws = false, int depth = 0) {
  if (mode == MateProofMode::kOff || history == nullptr ||
      legal_moves.empty()) {
    return 0;
  }

  const ChessBoard& board = history->Last().GetBoard();
  for (Move candidate_move : legal_moves) {
    if (DeliversCheckmate(board, candidate_move)) return 1;
  }
  if (mode == MateProofMode::kMateIn1) return 0;

  for (Move defense_move : legal_moves) {
    history->Append(defense_move);
    const Position& after_defense = history->Last();
    const ChessBoard& board_after_defense = after_defense.GetBoard();
    const MoveList attacker_replies = board_after_defense.GenerateLegalMoves();
    // Stalemate, 50-move draw, 3-fold repetition, or tree 2-fold repetition on
    // the defender's reply preempts any mate-in-1 by the attacker.
    const bool defense_draws =
        attacker_replies.empty() || after_defense.GetRule50Ply() >= 100 ||
        after_defense.GetRepetitions() >= 2 ||
        (two_fold_draws && after_defense.GetRepetitions() == 1 && depth >= 4 &&
         depth >= after_defense.GetPliesSincePrevRepetition());
    if (defense_draws) {
      history->Pop();
      return 0;
    }
    bool defense_refuted = false;
    for (Move reply_move : attacker_replies) {
      if (DeliversCheckmate(board_after_defense, reply_move)) {
        defense_refuted = true;
        break;
      }
    }
    history->Pop();
    if (!defense_refuted) return 0;
  }
  return 2;
}

// Convenience overload for history-free board-only callers (rule50 = 0, no
// prior repetition history).
inline int ProveForcedMate(const ChessBoard& board,
                           const MoveList& legal_moves, MateProofMode mode) {
  if (mode == MateProofMode::kOff || legal_moves.empty()) return 0;
  PositionHistory history;
  history.Reset(board, /*rule50_ply=*/0, /*game_ply=*/0);
  return ProveForcedMate(&history, legal_moves, mode);
}

}  // namespace modular
}  // namespace lczero
