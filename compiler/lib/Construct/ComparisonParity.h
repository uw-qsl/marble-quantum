#pragma once

#include "Construct/Construction.h"
#include "marble/math/ParityView.h"

namespace marble::construct {

// A comparison's parity on the diagonal's register. Each reading names a
// coordinate and the bits of that coordinate that enter the parity.
struct ComparisonParity {
  struct Reading {
    std::size_t component;
    std::optional<math::Integer> position;
    std::optional<math::Integer> mask;
  };

  std::vector<Reading> readings;
  bool failsOnOdd;

  [[nodiscard]] math::XId operations(math::ExactExprs &x, llvm::ArrayRef<math::PolyId> extents) const;
  void toggle(circuit::CircuitBuilder &builder, circuit::Qubit parity,
              llvm::ArrayRef<std::vector<circuit::Qubit>> components) const;
};

// The value of a comparison fails a parity check when its coordinate bits
// have the stated parity, including the constant part of the exponent.
struct ParityComparison {
  std::vector<math::CoordinateParity> readings;
  bool failsOnOdd;
};

mlir::FailureOr<std::optional<ParityComparison>> readSignedParity(MatchContext &cx, const normalize::Term &comp,
                                                                  const normalize::Env &env, math::ExprId entry);

mlir::FailureOr<std::optional<ComparisonParity>> readComparisonParity(MatchContext &cx, const normalize::Term &comp,
                                                                      const normalize::Env &env, math::ExprId entry);

} // namespace marble::construct
