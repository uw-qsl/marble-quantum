#pragma once

#include "Construct/ComparisonParity.h"
#include "Construct/IntervalBounds.h"

namespace marble::construct {

// For each factor, compute its literal flags, compute its conjunctions in order,
// copy the rejection bit and uncompute in the same workspace.
struct PredicatePlan {
  struct Answer {
    std::size_t bit;
    bool value;
  };
  struct ConjunctionStep {
    Answer left;
    Answer right;
  };
  struct Factor {
    std::vector<Literal> literals;
    std::vector<ConjunctionStep> conjunctions;
    Answer answer{};
    std::optional<ComparisonParity> parity;
  };
  std::vector<Factor> factors;
  std::size_t held = 0;
  // Every factor is one comparison or a conjunction of comparisons.
  bool onlyComparisonConjunctions = true;
};

// The varying factors of a diagonal's weight as Boolean tests of comparisons of the coordinates with closed thresholds,
// one plan factor each; none where a factor is no such test.
mlir::FailureOr<std::optional<PredicatePlan>> readPredicatePlan(MatchContext &match, const normalize::Term &entry,
                                                                const normalize::Env &env,
                                                                llvm::ArrayRef<math::ExprId> factors);
// Whether a factor is a test the comparisons decide on every value of the coordinate (comparisons of its components
// with closed thresholds joined by and, or, not, as the plan reads them): its truth there; none where it is no such
// test or a comparison varies.
mlir::FailureOr<std::optional<bool>> decidedOnEveryValue(MatchContext &match, const normalize::Term &entry,
                                                         const normalize::Env &env, math::ExprId factor);

} // namespace marble::construct
