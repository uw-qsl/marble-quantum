// A phase's exponent read as a signed product of shifted copies of one index, for the phase polynomial of the diagonal.
// The phase itself is read by its value through the one reading of a phase, normalize::integerPhaseOf
// (Normalize/IntegerPhase.h).

#ifndef MARBLE_CONSTRUCT_PHASEFORMS_H
#define MARBLE_CONSTRUCT_PHASEFORMS_H

#include "Construct/Construction.h"
#include "Normalize/IntegerPhase.h"

namespace marble::construct {

// A signed product (x + a)·(x + b)·… with nonnegative integer-polynomial offsets,
// plus any part independent of x. Retains the closed part as exact operations.
struct FactoredPhaseExponent {
  std::vector<math::XId> offsets;
  math::XId atZero;
  std::size_t zeroOffsets = 0;
  bool negative = false;
};
mlir::FailureOr<std::optional<FactoredPhaseExponent>> factoredPhaseExponent(MatchContext &cx, math::ExprId exponent,
                                                                            const math::Axis &axis);

} // namespace marble::construct

#endif // MARBLE_CONSTRUCT_PHASEFORMS_H
