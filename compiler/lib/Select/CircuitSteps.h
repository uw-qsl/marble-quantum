#pragma once

// A blocks node from a block family's header (Construct/BlockSumTerms.h writes the plan): Σ_k E(r_k, s_k) ⊗ X_k with
// the term register prepared on the column level, the header's steps on the data register, and the term register
// unprepared on the row level (Lower/LowerSteps.cpp writes it).

#include "Combinators.h"

namespace marble::select {

// The codes' levels (code k at row level rows[k] and column level cols[k]) of a level register of `levels` values,
// α = alpha with the weights' squares a_k² (left, by row) and b_k² (right, by column), each row's and each column's sum
// at most 1, and the steps on a data register of `dataWidth` qubits.
struct StepsPlan {
  std::vector<unsigned> rows;
  std::vector<unsigned> cols;
  unsigned levels = 0;
  math::XId alpha;
  std::vector<math::XId> leftSquares;
  std::vector<math::XId> rightSquares;
  math::XId dataWidth;
  std::vector<CircuitStep> steps;
};

// The node, its parts in the order the part steps name them; failure() after a diagnostic.
mlir::FailureOr<RealizationRef> stepsNode(Combine &c, saturate::ClassId cls, MatrixType type, StepsPlan plan,
                                          const std::vector<RealizationRef> &parts);

} // namespace marble::select
