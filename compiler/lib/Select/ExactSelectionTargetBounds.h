#pragma once

#include "ExactSelectionBounds.h"

namespace marble::select::exact_selection {

// Bound a request's completions all the way to the target. A use can
// multiply the operand's alpha and add the normalization of a sibling.
class TargetCompletionBounds {
public:
  TargetCompletionBounds(TargetPricing &prices, const Plan &plan) : prices_(prices), plan_(plan) {}

  void begin(std::size_t requests, bool enabled, bool fewestGates);
  void recordWitnesses(const OptionRequest &root);
  void addUse(llvm::ArrayRef<OptionRequest> requests, RequestId child, const UseSource &source);
  bool beaten(llvm::ArrayRef<OptionRequest> requests, RequestId request, const Price &floor);

private:
  struct Completion {
    math::XId multiplier;
    Price other;
  };

  // Lower bounds on a completion's coordinates, each exact or rounded down; none where a value it reads has no
  // enclosure (an estimate with none schedules no exact check).
  using Bound = std::optional<math::Dyadic>;
  struct Estimate {
    Bound multiplier = math::Dyadic(1);
    Bound alpha = math::Dyadic(0);
    Bound cost = math::Dyadic(0);
    Bound gates = math::Dyadic(0);
    Bound ancillas = math::Dyadic(0);
    Bound peak = math::Dyadic(0);
  };

  // α's lower end; a count's place (countPlace); none where there is none.
  Bound alphaFloor(math::XId value);
  Bound countFloor(const math::OpenInteger &count);
  bool couldBeBeaten(const OptionRequest &root, const Estimate &estimate, const Price &floor);
  bool spendStep();
  void completeUses(llvm::ArrayRef<OptionRequest> requests, RequestId request);
  void combineUse(llvm::ArrayRef<OptionRequest> requests, RequestId child, const UseSource &source);

  TargetPricing &prices_;
  const Plan &plan_;
  bool fewestGates_ = false;
  bool haveWitnesses_ = false;
  llvm::SmallVector<std::optional<Estimate>, 0> estimates_;
  llvm::SmallVector<std::optional<Completion>, 0> completed_;
};

} // namespace marble::select::exact_selection
