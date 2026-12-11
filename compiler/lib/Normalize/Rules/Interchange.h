#pragma once

#include "Normalize/Declarations/MatrixLanguage.h"
#include "Normalize/Declarations/Rule.h"
#include "Normalize/Rules/IdentityRemoval.h"
#include "Normalize/Rules/MatrixDistribution.h"
#include "Normalize/Rules/ScaleFloating.h"
#include "Normalize/Rules/SelectorPushing.h"
#include "Normalize/Rules/SumNarrowing.h"

namespace marble::declaration {

// Align consecutive Kronecker factors across a product before multiplying the aligned groups.

struct Interchange
    : Rule<"interchange", WaitsFor<MatrixDistribution, SumNarrowing, SelectorPushing, IdentityRemoval, ScaleFloating>> {
  Each<Matrix> before;
  Matched<Matrix> leftRest;
  Matched<Matrix> rightRest;
  Each<Matrix> leftFactor;
  Each<Matrix> rightFactor;
  Each<Matrix> after;
  const AlignedKroneckerGroups groups = aligned_kronecker_groups(leftFactor, rightFactor);

  [[nodiscard]] Pattern lhs() const {
    return before *
           leftmost(product_ending_in(leftRest, kronecker_over(leftFactor, leftFactor)) *
                    product_starting_with(kronecker_over(rightFactor, rightFactor), rightRest)) *
           after;
  }

  [[nodiscard]] Matrix rhs() const {
    const Each<Matrix> leftGroup = groups.left();
    return before * leftRest * kronecker_over(leftGroup, leftGroup * groups.right()) * rightRest * after;
  }

  [[nodiscard]] Condition when() const { return groups.left().size() >= 2; }
};

} // namespace marble::declaration

namespace marble::normalize {
using ::marble::declaration::Interchange;
} // namespace marble::normalize
