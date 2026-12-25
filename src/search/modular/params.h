/*
  This file is part of Leela Chess Zero.
  Copyright (C) 2018-2026 The LCZero Authors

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

#include <cassert>
#include <string>
#include <vector>

#include "neural/encoder.h"
#include "utils/optionsdict.h"
#include "utils/optionsparser.h"

namespace lczero {
namespace modular {

enum class ContemptMode { PLAY, WHITE, BLACK, NONE };

class BaseSearchParams {
 public:
  BaseSearchParams(const OptionsDict& options);
  BaseSearchParams(const BaseSearchParams&) = delete;

  struct WDLRescaleParams {
    WDLRescaleParams(float r, float d) {
      ratio = r;
      diff = d;
    }
    float ratio;
    float diff;
  };

  // Populates UCI options with search parameters.
  static void Populate(OptionsParser* options);

  // Parameter getters.
  int GetMiniBatchSize() const { return kMiniBatchSize; }
  float GetCpuct(bool at_root) const { return at_root ? kCpuctAtRoot : kCpuct; }
  float GetCpuctBase(bool at_root) const {
    return at_root ? kCpuctBaseAtRoot : kCpuctBase;
  }
  float GetCpuctFactor(bool at_root) const {
    return at_root ? kCpuctFactorAtRoot : kCpuctFactor;
  }
  bool GetTwoFoldDraws() const { return kTwoFoldDraws; }
  float GetTemperature() const { return options_.Get<float>(kTemperatureId); }
  float GetTemperatureVisitOffset() const {
    return options_.Get<float>(kTemperatureVisitOffsetId);
  }
  int GetTempDecayMoves() const { return options_.Get<int>(kTempDecayMovesId); }
  int GetTempDecayDelayMoves() const {
    return options_.Get<int>(kTempDecayDelayMovesId);
  }
  int GetTemperatureCutoffMove() const {
    return options_.Get<int>(kTemperatureCutoffMoveId);
  }
  float GetTemperatureEndgame() const {
    return options_.Get<float>(kTemperatureEndgameId);
  }
  float GetTemperatureWinpctCutoff() const {
    return options_.Get<float>(kTemperatureWinpctCutoffId);
  }
  float GetNoiseEpsilon() const { return kNoiseEpsilon; }
  float GetNoiseAlpha() const { return kNoiseAlpha; }
  bool GetVerboseStats() const { return options_.Get<bool>(kVerboseStatsId); }
  bool GetLogLiveStats() const { return options_.Get<bool>(kLogLiveStatsId); }
  bool GetFpuAbsolute(bool at_root) const {
    return at_root ? kFpuAbsoluteAtRoot : kFpuAbsolute;
  }
  float GetFpuValue(bool at_root) const {
    return at_root ? kFpuValueAtRoot : kFpuValue;
  }
  int GetCacheHistoryLength() const { return kCacheHistoryLength; }
  float GetPolicySoftmaxTemp() const { return kPolicySoftmaxTemp; }
  int GetMaxCollisionEvents() const { return kMaxCollisionEvents; }
  int GetMaxCollisionVisits() const { return kMaxCollisionVisits; }
  bool GetOutOfOrderEval() const { return kOutOfOrderEval; }
  bool GetStickyEndgames() const { return kStickyEndgames; }
  bool GetSyzygyFastPlay() const { return kSyzygyFastPlay; }
  int GetMultiPv() const { return options_.Get<int>(kMultiPvId); }
  bool GetPerPvCounters() const { return options_.Get<bool>(kPerPvCountersId); }
  std::string GetScoreType() const {
    return options_.Get<std::string>(kScoreTypeId);
  }
  FillEmptyHistory GetHistoryFill() const { return kHistoryFill; }
  float GetMovesLeftMaxEffect() const { return kMovesLeftMaxEffect; }
  float GetMovesLeftThreshold() const { return kMovesLeftThreshold; }
  float GetMovesLeftSlope() const { return kMovesLeftSlope; }
  float GetMovesLeftConstantFactor() const { return kMovesLeftConstantFactor; }
  float GetMovesLeftScaledFactor() const { return kMovesLeftScaledFactor; }
  float GetMovesLeftQuadraticFactor() const {
    return kMovesLeftQuadraticFactor;
  }
  int GetMaxConcurrentSearchers() const { return kMaxConcurrentSearchers; }
  float GetDrawScore() const { return kDrawScore; }
  ContemptMode GetContemptMode() const {
    std::string mode = options_.Get<std::string>(kContemptModeId);
    if (mode == "play") return ContemptMode::PLAY;
    if (mode == "white_side_analysis") return ContemptMode::WHITE;
    if (mode == "black_side_analysis") return ContemptMode::BLACK;
    assert(mode == "disable");
    return ContemptMode::NONE;
  }
  float GetWDLRescaleRatio() const { return kWDLRescaleParams.ratio; }
  float GetWDLRescaleDiff() const { return kWDLRescaleParams.diff; }
  float GetWDLMaxS() const { return kWDLMaxS; }
  float GetWDLEvalObjectivity() const { return kWDLEvalObjectivity; }
  float GetMaxOutOfOrderEvalsFactor() const {
    return kMaxOutOfOrderEvalsFactor;
  }
  float GetNpsLimit() const { return kNpsLimit; }

  int GetTaskWorkersPerSearchWorker() const {
    return kTaskWorkersPerSearchWorker;
  }
  int GetMinimumWorkSizeForProcessing() const {
    return kMinimumWorkSizeForProcessing;
  }
  int GetMinimumWorkSizeForPicking() const {
    return kMinimumWorkSizeForPicking;
  }
  int GetMinimumRemainingWorkSizeForPicking() const {
    return kMinimumRemainingWorkSizeForPicking;
  }
  int GetMinimumWorkPerTaskForProcessing() const {
    return kMinimumWorkPerTaskForProcessing;
  }
  int GetIdlingMinimumWork() const { return kIdlingMinimumWork; }
  int GetThreadIdlingThreshold() const { return kThreadIdlingThreshold; }
  int GetMaxCollisionVisitsScalingStart() const {
    return kMaxCollisionVisitsScalingStart;
  }
  int GetMaxCollisionVisitsScalingEnd() const {
    return kMaxCollisionVisitsScalingEnd;
  }
  float GetMaxCollisionVisitsScalingPower() const {
    return kMaxCollisionVisitsScalingPower;
  }
  bool GetSearchSpinBackoff() const { return kSearchSpinBackoff; }

  float GetGarbageCollectionDelay() const { return kGarbageCollectionDelay; }

  // Search parameter IDs.
  static const OptionId kMiniBatchSizeId;
  static const OptionId kCpuctId;
  static const OptionId kCpuctAtRootId;
  static const OptionId kCpuctBaseId;
  static const OptionId kCpuctBaseAtRootId;
  static const OptionId kCpuctFactorId;
  static const OptionId kCpuctFactorAtRootId;
  static const OptionId kRootHasOwnCpuctParamsId;
  static const OptionId kTwoFoldDrawsId;
  static const OptionId kTemperatureId;
  static const OptionId kTempDecayMovesId;
  static const OptionId kTempDecayDelayMovesId;
  static const OptionId kTemperatureCutoffMoveId;
  static const OptionId kTemperatureEndgameId;
  static const OptionId kTemperatureWinpctCutoffId;
  static const OptionId kTemperatureVisitOffsetId;
  static const OptionId kNoiseEpsilonId;
  static const OptionId kNoiseAlphaId;
  static const OptionId kVerboseStatsId;
  static const OptionId kLogLiveStatsId;
  static const OptionId kFpuStrategyId;
  static const OptionId kFpuValueId;
  static const OptionId kFpuStrategyAtRootId;
  static const OptionId kFpuValueAtRootId;
  static const OptionId kCacheHistoryLengthId;
  static const OptionId kMaxCollisionEventsId;
  static const OptionId kMaxCollisionVisitsId;
  static const OptionId kOutOfOrderEvalId;
  static const OptionId kStickyEndgamesId;
  static const OptionId kSyzygyFastPlayId;
  static const OptionId kMultiPvId;
  static const OptionId kPerPvCountersId;
  static const OptionId kScoreTypeId;
  static const OptionId kMovesLeftMaxEffectId;
  static const OptionId kMovesLeftThresholdId;
  static const OptionId kMovesLeftConstantFactorId;
  static const OptionId kMovesLeftScaledFactorId;
  static const OptionId kMovesLeftQuadraticFactorId;
  static const OptionId kMovesLeftSlopeId;
  static const OptionId kMaxConcurrentSearchersId;
  static const OptionId kDrawScoreId;
  static const OptionId kContemptModeId;
  static const OptionId kContemptId;
  static const OptionId kContemptMaxValueId;
  static const OptionId kWDLCalibrationEloId;
  static const OptionId kWDLContemptAttenuationId;
  static const OptionId kWDLMaxSId;
  static const OptionId kWDLEvalObjectivityId;
  static const OptionId kWDLDrawRateTargetId;
  static const OptionId kWDLDrawRateReferenceId;
  static const OptionId kWDLBookExitBiasId;
  static const OptionId kMaxOutOfOrderEvalsFactorId;
  static const OptionId kNpsLimitId;
  static const OptionId kTaskWorkersPerSearchWorkerId;
  static const OptionId kMinimumWorkSizeForProcessingId;
  static const OptionId kMinimumWorkSizeForPickingId;
  static const OptionId kMinimumRemainingWorkSizeForPickingId;
  static const OptionId kMinimumWorkPerTaskForProcessingId;
  static const OptionId kIdlingMinimumWorkId;
  static const OptionId kThreadIdlingThresholdId;
  static const OptionId kMaxCollisionVisitsScalingStartId;
  static const OptionId kMaxCollisionVisitsScalingEndId;
  static const OptionId kMaxCollisionVisitsScalingPowerId;
  static const OptionId kUCIOpponentId;
  static const OptionId kUCIRatingAdvId;
  static const OptionId kSearchSpinBackoffId;
  static const OptionId kGarbageCollectionDelayId;

 protected:
  const OptionsDict& options_;

 private:
  const float kCpuct;
  const float kCpuctAtRoot;
  const float kCpuctBase;
  const float kCpuctBaseAtRoot;
  const float kCpuctFactor;
  const float kCpuctFactorAtRoot;
  const bool kTwoFoldDraws;
  const float kNoiseEpsilon;
  const float kNoiseAlpha;
  const bool kFpuAbsolute;
  const float kFpuValue;
  const bool kFpuAbsoluteAtRoot;
  const float kFpuValueAtRoot;
  const int kCacheHistoryLength;
  const float kPolicySoftmaxTemp;
  const int kMaxCollisionEvents;
  const int kMaxCollisionVisits;
  const bool kOutOfOrderEval;
  const bool kStickyEndgames;
  const bool kSyzygyFastPlay;
  const FillEmptyHistory kHistoryFill;
  const int kMiniBatchSize;
  const float kMovesLeftMaxEffect;
  const float kMovesLeftThreshold;
  const float kMovesLeftSlope;
  const float kMovesLeftConstantFactor;
  const float kMovesLeftScaledFactor;
  const float kMovesLeftQuadraticFactor;
  const int kMaxConcurrentSearchers;
  const float kDrawScore;
  const float kContempt;
  const WDLRescaleParams kWDLRescaleParams;
  const float kWDLMaxS;
  const float kWDLEvalObjectivity;
  const float kMaxOutOfOrderEvalsFactor;
  const float kNpsLimit;
  const int kTaskWorkersPerSearchWorker;
  const int kMinimumWorkSizeForProcessing;
  const int kMinimumWorkSizeForPicking;
  const int kMinimumRemainingWorkSizeForPicking;
  const int kMinimumWorkPerTaskForProcessing;
  const int kIdlingMinimumWork;
  const int kThreadIdlingThreshold;
  const int kMaxCollisionVisitsScalingStart;
  const int kMaxCollisionVisitsScalingEnd;
  const float kMaxCollisionVisitsScalingPower;
  const bool kSearchSpinBackoff;
  const float kGarbageCollectionDelay;
};

class SearchParams : public BaseSearchParams {
 public:
  SearchParams(const OptionsDict& options);
  SearchParams(const SearchParams&) = delete;

  static void Populate(OptionsParser* options);

  int GetMaxPrefetchBatch() const {
    return options_.Get<int>(kMaxPrefetchBatchId);
  }
  int GetSolidTreeThreshold() const { return kSolidTreeThreshold; }

  static const OptionId kMaxPrefetchBatchId;
  static const OptionId kSolidTreeThresholdId;

 private:
  const int kSolidTreeThreshold;
};

// Modular search strategy selection options (issue #1734, PR #2521/#2522).
// All defaults preserve standard baseline MCTS behavior bit-for-bit.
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
         "in the modular search (puct, puct-floor, puct-bound-aware)."}};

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

// Phase 3 (#2522): expand-time exact mate-in-1 / mate-in-2 proof.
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

// Phase 3 (#2 exploration): puct-floor tuning parameters.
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

// Phase 4 (#2522): Syzygy soft bounds, banded value shaping, and bound-aware
// PUCT exploration tuning parameters.
inline const OptionId kSyzygySoftBoundsId{
    {.long_flag = "modular-syzygy-soft-bounds",
     .uci_option = "ModularSyzygySoftBounds",
     .help_text =
         "Keep Syzygy interior wins/losses as non-terminal soft bounds with "
         "1-bit provenance, repetition/reuse invalidation, banded value "
         "shaping, soft-win final root selection, and UCI score saturation "
         "(PR #2522)."}};

inline const OptionId kTbBandEpsilonId{
    {.long_flag = "modular-tb-band-epsilon",
     .uci_option = "ModularTbBandEpsilon",
     .help_text =
         "Half-width epsilon for banded tablebase value shaping on exact "
         "soft-bounded nodes (0.0 disables value shaping)."}};

inline const OptionId kTbTierBonusId{
    {.long_flag = "modular-tb-tier-bonus",
     .uci_option = "ModularTbTierBonus",
     .help_text =
         "PUCT utility tier bonus added to exact soft-bounded edges by the "
         "puct-bound-aware exploration policy."}};

inline const OptionId kTbNoveltyVisitsId{
    {.long_flag = "modular-tb-novelty-visits",
     .uci_option = "ModularTbNoveltyVisits",
     .help_text =
         "Below-root visit limit for applying ModularTbTierBonus in "
         "puct-bound-aware (0 keeps the bonus active at all visit counts)."}};

inline const OptionId kBoundRootFloorVisitsId{
    {.long_flag = "modular-bound-root-floor",
     .uci_option = "ModularBoundRootFloor",
     .help_text =
         "Minimum completed visits guaranteed for every legal root move "
         "(without forcing collisions) in the puct-bound-aware policy."}};

inline const OptionId kDeepFloorVisitsId{
    {.long_flag = "modular-deep-floor",
     .uci_option = "ModularDeepFloor",
     .help_text =
         "Minimum completed visits guaranteed for every child of an exact "
         "soft-bounded node in the puct-bound-aware policy."}};

inline const OptionId kProveFirstCapVisitsId{
    {.long_flag = "modular-prove-first-cap",
     .uci_option = "ModularProveFirstCap",
     .help_text =
         "Per-move visit cap applied to unproven root moves once any root "
         "move has an exact soft-proven win in puct-bound-aware (0 disables)."}};

inline const OptionId kLeaderCommitBonusId{
    {.long_flag = "modular-leader-bonus",
     .uci_option = "ModularLeaderBonus",
     .help_text =
         "Extra PUCT bonus for the root soft-proven win with the shortest "
         "backed-up mate-distance estimate in puct-bound-aware."}};

inline void PopulateModularParams(OptionsParser* parser) {
  parser->Add<ChoiceOption>(
      kMoveSelectorId, std::vector<std::string>{"visits", "lcb", "policy"}) =
      "visits";
  parser->Add<ChoiceOption>(
      kExplorationId,
      std::vector<std::string>{"puct", "puct-floor", "puct-bound-aware"}) =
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
  parser->Add<BoolOption>(kSyzygySoftBoundsId) = false;
  parser->Add<FloatOption>(kTbBandEpsilonId, 0.0f, 0.5f) = 0.02f;
  parser->Add<FloatOption>(kTbTierBonusId, 0.0f, 2.0f) = 0.10f;
  parser->Add<IntOption>(kTbNoveltyVisitsId, 0, 10000) = 8;
  parser->Add<IntOption>(kBoundRootFloorVisitsId, 0, 10000) = 256;
  parser->Add<IntOption>(kDeepFloorVisitsId, 0, 100) = 1;
  parser->Add<IntOption>(kProveFirstCapVisitsId, 0, 1000000) = 2000;
  parser->Add<FloatOption>(kLeaderCommitBonusId, 0.0f, 10.0f) = 1.0f;
}

}  // namespace modular
}  // namespace lczero
