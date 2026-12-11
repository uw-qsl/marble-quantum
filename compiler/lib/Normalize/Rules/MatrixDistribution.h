#pragma once

#include "Normalize/Declarations/MatrixLanguage.h"
#include "Normalize/Declarations/Rule.h"

namespace marble::declaration {

struct MatrixDistributionInProduct : Case {
  Each<Matrix> before;
  Each<Matrix> summand;
  Any<Matrix> sum{matches(sum_over(summand, summand))};
  Each<Matrix> after;

  [[nodiscard]] Pattern lhs() const { return before * sum * after; }
  [[nodiscard]] Matrix rhs() const { return sum_over(summand, before * summand * after); }
  [[nodiscard]] Condition when() const { return true; }
};

struct MatrixDistributionInKroneckerProduct : Case {
  Each<Matrix> before;
  Each<Matrix> summand;
  Any<Matrix> sum{matches(sum_over(summand, summand))};
  Each<Matrix> after;

  [[nodiscard]] Pattern lhs() const { return kronecker(before, kronecker(sum, after)); }
  [[nodiscard]] Matrix rhs() const { return sum_over(summand, kronecker(before, kronecker(summand, after))); }
  [[nodiscard]] Condition when() const { return true; }
};

struct MatrixDistributionInSum : Case {
  Matched<Index> index;
  Each<Matrix> summand;

  [[nodiscard]] Pattern lhs() const { return sum_over(index, sum_over(summand, summand)); }
  [[nodiscard]] Matrix rhs() const { return sum_over(summand, sum_over(index, summand)); }
  [[nodiscard]] Condition when() const { return true; }
};

struct MatrixDistributionInDirectSum : Case {
  Matched<Index> index;
  Each<Matrix> summand;

  [[nodiscard]] Pattern lhs() const { return direct_sum_over(index, sum_over(summand, summand)); }
  [[nodiscard]] Matrix rhs() const { return sum_over(summand, direct_sum_over(index, summand)); }
  [[nodiscard]] Condition when() const { return true; }
};

struct MatrixDistribution
    : Rule<"matrix distribution", Cases<MatrixDistributionInProduct, MatrixDistributionInKroneckerProduct,
                                        MatrixDistributionInSum, MatrixDistributionInDirectSum>> {};

} // namespace marble::declaration

namespace marble::normalize {
using ::marble::declaration::MatrixDistribution;
} // namespace marble::normalize
