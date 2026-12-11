#pragma once

#include "Normalize/Declarations/MatrixLanguage.h"
#include "Normalize/Declarations/Rule.h"
#include "Normalize/Rules/MatrixDistribution.h"

namespace marble::declaration {

// The product keeps one identity when all of its factors are identities.

struct IdentityRemoval : Rule<"identity removal", WaitsFor<MatrixDistribution>> {
  Each<Matrix> factor;

  [[nodiscard]] Pattern lhs() const { return product_over(factor, factor); }
  [[nodiscard]] Matrix rhs() const {
    const Each<Matrix> kept = those_where(factor, !is_identity(factor));
    return product_of(kept, first_of(factor));
  }
  [[nodiscard]] Condition when() const { return sum_over(factor, bracket(is_identity(factor))) >= 1; }
};

} // namespace marble::declaration

namespace marble::normalize {
using ::marble::declaration::IdentityRemoval;
} // namespace marble::normalize
