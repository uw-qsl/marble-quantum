#pragma once

#include "Normalize/Declarations/Rule.h"

namespace marble::declaration {

// c₁·X + … + cₖ·X + others = (c₁ + … + cₖ)·X + others, for every group of at least two multiples of one matrix X, all
// groups at once, where the coefficients read no index and add up to a rational number or a value of known sign:
// X + 2·X is also tried as 3·X.
struct LikeTerms : Rule<"like terms"> {
  Each<Formula> coefficient{does_not_read(any_index)};
  Matched<Matrix> base;
  Each<Matrix> others;

  [[nodiscard]] Pattern lhs() const { return each_group(sum_over(coefficient, coefficient * base)) + others; }
  [[nodiscard]] Matrix rhs() const {
    return each_group(exact_value(sum_over(coefficient, coefficient)) * base) + others;
  }
  [[nodiscard]] Condition when() const {
    const Formula total = sum_over(coefficient, coefficient);
    return is_rational(total) || sign_is_known(total);
  }
};

} // namespace marble::declaration

namespace marble::saturate::exploration {
using ::marble::declaration::LikeTerms;
} // namespace marble::saturate::exploration
