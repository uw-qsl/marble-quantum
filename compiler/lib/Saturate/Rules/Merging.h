#pragma once

#include "Normalize/Declarations/MatrixLanguage.h"
#include "Normalize/Declarations/Rule.h"

namespace marble::declaration {

// s₁·R₁·C + … + sₖ·Rₖ·C + others = (s₁·R₁ + … + sₖ·Rₖ)·C + others, for every group of at least two summands that end in
// the same factors C, all groups at once, where no R's size reads a parameter. Every rule is also offered for the
// transposed matrix, which takes common leading factors out of matrix products (L·R₁ + L·R₂ is also tried as
// L·(R₁ + R₂)); a Kronecker product keeps its order under transpose, so its leading and trailing factors are two cases.
struct MergingOfTrailingFactors : Case {
  Each<Formula> scale;
  Each<Matrix> rest{has_fixed_size()};
  Matched<Matrix> common;
  Each<Matrix> others;

  [[nodiscard]] Pattern lhs() const { return each_group(sum_over(rest, scale * (rest * common))) + others; }
  [[nodiscard]] Matrix rhs() const { return each_group(sum_over(rest, scale * rest) * common) + others; }
  [[nodiscard]] Condition when() const { return true; }
};

struct MergingOfLeadingKroneckerFactors : Case {
  Each<Formula> scale;
  Each<Matrix> rest{has_fixed_size()};
  Matched<Matrix> common;
  Each<Matrix> others;

  [[nodiscard]] Pattern lhs() const { return each_group(sum_over(rest, scale * kronecker(common, rest))) + others; }
  [[nodiscard]] Matrix rhs() const { return each_group(kronecker(common, sum_over(rest, scale * rest))) + others; }
  [[nodiscard]] Condition when() const { return true; }
};

struct MergingOfTrailingKroneckerFactors : Case {
  Each<Formula> scale;
  Each<Matrix> rest{has_fixed_size()};
  Matched<Matrix> common;
  Each<Matrix> others;

  [[nodiscard]] Pattern lhs() const { return each_group(sum_over(rest, scale * kronecker(rest, common))) + others; }
  [[nodiscard]] Matrix rhs() const { return each_group(kronecker(sum_over(rest, scale * rest), common)) + others; }
  [[nodiscard]] Condition when() const { return true; }
};

struct Merging
    : Rule<"merging",
           Cases<MergingOfTrailingFactors, MergingOfLeadingKroneckerFactors, MergingOfTrailingKroneckerFactors>> {};

} // namespace marble::declaration

namespace marble::saturate::exploration {
using ::marble::declaration::Merging;
} // namespace marble::saturate::exploration
