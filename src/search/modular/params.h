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
#include <vector>

#include "search/classic/params.h"
#include "utils/optionsparser.h"

namespace lczero {
namespace modular {

using classic::ContemptMode;
using classic::SearchParams;

// Modular search strategy selection options (issue #1734, PR #2521/#2522).
// All defaults reproduce classic search behavior bit-for-bit.
inline const OptionId kMoveSelectorId{
    {.long_flag = "modular-move-selector",
     .uci_option = "ModularMoveSelector",
     .help_text =
         "Strategy for ordering children and choosing the root move to play "
         "in the modular search (visits, lcb, policy)."}};

inline const OptionId kExplorationId{
    {.long_flag = "modular-exploration",
     .uci_option = "ModularExploration",
     .help_text =
         "Strategy for selecting child edges to explore during tree descent "
         "in the modular search (puct, puct-floor, gumbel-thompson)."}};

inline const OptionId kPropagationId{
    {.long_flag = "modular-propagation",
     .uci_option = "ModularPropagation",
     .help_text =
         "Strategy for propagating backed-up evaluation results along the "
         "search path in the modular search (average)."}};

inline const OptionId kRecalculationId{
    {.long_flag = "modular-recalculation",
     .uci_option = "ModularRecalculation",
     .help_text =
         "Strategy for recalculating node values from children during backup "
         "in the modular search (none, soft-minimax)."}};

inline const OptionId kLcbZId{
    {.long_flag = "modular-lcb-z",
     .uci_option = "ModularLcbZ",
     .help_text =
         "Confidence width multiplier z used by the lcb move selector "
         "(scores non-terminal visited edges as Q - z / sqrt(N))."}};

inline const OptionId kPolicyMinProbId{
    {.long_flag = "modular-policy-min-prob",
     .uci_option = "ModularPolicyMinProb",
     .help_text =
         "Minimum prior policy probability required for a root move to be "
         "sampled by the policy move selector."}};

inline const OptionId kRecalcTempId{
    {.long_flag = "modular-recalc-temp",
     .uci_option = "ModularRecalcTemp",
     .help_text =
         "Softmax temperature for soft-minimax recalculation. Smaller positive "
         "values approach hard minimax; 0.0 computes a pure visit-weighted "
         "average of children."}};

inline const OptionId kRecalcMinVisitsId{
    {.long_flag = "modular-recalc-min-visits",
     .uci_option = "ModularRecalcMinVisits",
     .help_text =
         "Minimum node visit count before soft-minimax recalculation activates "
         "(nodes below this use standard incremental averaging)."}};

inline const OptionId kRecalcIntervalId{
    {.long_flag = "modular-recalc-interval",
     .uci_option = "ModularRecalcInterval",
     .help_text =
         "Recalculate node values every N visits once above "
         "ModularRecalcMinVisits."}};

// Phase 1 (#2521): terminal M refinement & unvisited child guard.
inline const OptionId kRefineTerminalId{
    {.long_flag = "modular-refine-terminal",
     .uci_option = "ModularRefineTerminal",
     .help_text =
         "Refine already-terminal interior nodes to shorter mates / upgrade "
         "Tablebase terminals to EndOfGame, and ignore unvisited children "
         "when setting or refining terminal bounds (PR #2521)."}};

// Phase 3 (#2522 V5): expand-time exact mate-in-1 / mate-in-2 proof.
inline const OptionId kMateProofId{
    {.long_flag = "modular-mate-proof",
     .uci_option = "ModularMateProof",
     .help_text =
         "Expand-time exact forced-mate proof shortcut for non-root nodes: "
         "off (disabled), mate1 (mate-in-1), or mate2 (mate-in-1 and "
         "mate-in-2)."}};

inline const OptionId kMateProofMaxDepthId{
    {.long_flag = "modular-mate-proof-max-depth",
     .uci_option = "ModularMateProofMaxDepth",
     .help_text =
         "Maximum search depth at which expand-time forced-mate proof runs."}};

inline const OptionId kMateProofMaxMovesId{
    {.long_flag = "modular-mate-proof-max-moves",
     .uci_option = "ModularMateProofMaxMoves",
     .help_text =
         "Maximum legal move count at a node for expand-time forced-mate "
         "proof to run."}};

// Phase 3 (#2 exploration): puct-floor and gumbel-thompson tuning parameters.
inline const OptionId kRootFloorVisitsId{
    {.long_flag = "modular-root-floor",
     .uci_option = "ModularRootFloor",
     .help_text =
         "Minimum started visits guaranteed for every legal root move when "
         "using the puct-floor exploration policy."}};

inline const OptionId kPolicyDecayId{
    {.long_flag = "modular-policy-decay",
     .uci_option = "ModularPolicyDecay",
     .help_text =
         "Maximum uniform-prior blending factor at high parent visits for the "
         "puct-floor exploration policy (0.0 disables decay)."}};

inline const OptionId kGumbelScaleId{
    {.long_flag = "modular-gumbel-scale",
     .uci_option = "ModularGumbelScale",
     .help_text =
         "Uncertainty-scaled Gumbel noise multiplier used by the "
         "gumbel-thompson exploration policy."}};

inline void PopulateModularParams(OptionsParser* parser) {
  parser->Add<ChoiceOption>(
      kMoveSelectorId, std::vector<std::string>{"visits", "lcb", "policy"}) =
      "visits";
  parser->Add<ChoiceOption>(
      kExplorationId,
      std::vector<std::string>{"puct", "puct-floor", "gumbel-thompson"}) =
      "puct";
  parser->Add<ChoiceOption>(kPropagationId,
                            std::vector<std::string>{"average"}) = "average";
  parser->Add<ChoiceOption>(
      kRecalculationId, std::vector<std::string>{"none", "soft-minimax"}) =
      "none";
  parser->Add<FloatOption>(kLcbZId, 0.0f, 100.0f) = 4.0f;
  parser->Add<FloatOption>(kPolicyMinProbId, 0.0f, 1.0f) = 0.0f;
  parser->Add<FloatOption>(kRecalcTempId, 0.0f, 10.0f) = 0.07f;
  parser->Add<IntOption>(kRecalcMinVisitsId, 1, 1000000) = 100;
  parser->Add<IntOption>(kRecalcIntervalId, 1, 100000) = 10;
  parser->Add<BoolOption>(kRefineTerminalId) = false;
  parser->Add<ChoiceOption>(
      kMateProofId, std::vector<std::string>{"off", "mate1", "mate2"}) = "off";
  parser->Add<IntOption>(kMateProofMaxDepthId, 1, 32) = 4;
  parser->Add<IntOption>(kMateProofMaxMovesId, 1, 256) = 40;
  parser->Add<IntOption>(kRootFloorVisitsId, 0, 10000) = 16;
  parser->Add<FloatOption>(kPolicyDecayId, 0.0f, 1.0f) = 0.0f;
  parser->Add<FloatOption>(kGumbelScaleId, 0.0f, 2.0f) = 0.15f;
}

}  // namespace modular
}  // namespace lczero
