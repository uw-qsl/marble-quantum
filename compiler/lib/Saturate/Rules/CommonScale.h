#pragma once

#include "Normalize/Declarations/MatrixLanguage.h"
#include "Normalize/Declarations/Rule.h"

namespace marble::declaration {

// factor·A₁ + … + factor·Aₖ + others = factor·(A₁ + … + Aₖ) + others, for every group of at least two summands scaled
// by one factor, all groups at once, on a matrix whose size reads a parameter: 3·A + 3·B is also tried as 3·(A + B).
struct CommonScale : Rule<"common scale"> {
  Matched<Formula> factor{!matches(1)};
  Each<Matrix> scaled{!has_fixed_size()};
  Each<Matrix> others;

  [[nodiscard]] Pattern lhs() const { return each_group(sum_over(scaled, factor * scaled)) + others; }
  [[nodiscard]] Matrix rhs() const { return each_group(factor * sum_over(scaled, scaled)) + others; }
  [[nodiscard]] Condition when() const { return true; }
};

} // namespace marble::declaration

namespace marble::saturate::exploration {
using ::marble::declaration::CommonScale;
} // namespace marble::saturate::exploration
