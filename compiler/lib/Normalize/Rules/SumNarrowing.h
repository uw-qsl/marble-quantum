#pragma once

#include "Normalize/Declarations/MatrixLanguage.h"
#include "Normalize/Declarations/Rule.h"

namespace marble::declaration {

struct SumNarrowingOfAnUnreadBody : Case {
  Matched<Index> index;
  Matched<Matrix> body{does_not_read(index)};

  [[nodiscard]] Pattern lhs() const { return sum_over(index, body); }
  [[nodiscard]] Matrix rhs() const { return index.range().size() * body; }
  [[nodiscard]] Condition when() const {
    return !matches_and_notes<"N">(body, Matrix{} + Matrix{}) && !is_sum_through_scales(body);
  }
};

struct SumNarrowingOfAnUnreadBodyInADirectSum : Case {
  Matched<Index> index;
  Matched<Matrix> body{does_not_read(index)};

  [[nodiscard]] Pattern lhs() const { return direct_sum_over(index, body); }
  [[nodiscard]] Matrix rhs() const { return kronecker(identity(index.range()), body); }
  [[nodiscard]] Condition when() const { return true; }
};

struct SumNarrowingOfAProduct : Case {
  Matched<Index> index;
  Each<Matrix> before{does_not_read(index)};
  Each<Matrix> middle;
  Each<Matrix> after{does_not_read(index)};

  [[nodiscard]] Pattern lhs() const { return sum_over(index, before * middle * after); }
  [[nodiscard]] Matrix rhs() const { return before * sum_over(index, middle) * after; }
  [[nodiscard]] Condition when() const { return before.size() + after.size() >= 1; }
};

struct SumNarrowingOfAKroneckerProduct : Case {
  Matched<Index> index;
  Each<Matrix> before{does_not_read(index)};
  Each<Matrix> middle;
  Each<Matrix> after{does_not_read(index)};

  [[nodiscard]] Pattern lhs() const { return sum_over(index, kronecker(before, kronecker(middle, after))); }
  [[nodiscard]] Matrix rhs() const { return kronecker(before, kronecker(sum_over(index, middle), after)); }
  [[nodiscard]] Condition when() const { return before.size() + after.size() >= 1; }
};

struct SumNarrowingOfAKroneckerProductInADirectSum : Case {
  Matched<Index> index;
  Each<Matrix> middle;
  Each<Matrix> after{does_not_read(index)};

  [[nodiscard]] Pattern lhs() const { return direct_sum_over(index, kronecker(middle, after)); }
  [[nodiscard]] Matrix rhs() const { return kronecker(direct_sum_over(index, middle), after); }
  [[nodiscard]] Condition when() const { return after.size() >= 1; }
};

struct SumNarrowing
    : Rule<"sum narrowing",
           Cases<SumNarrowingOfAnUnreadBody, SumNarrowingOfAnUnreadBodyInADirectSum, SumNarrowingOfAProduct,
                 SumNarrowingOfAKroneckerProduct, SumNarrowingOfAKroneckerProductInADirectSum>> {};

} // namespace marble::declaration

namespace marble::normalize {
using ::marble::declaration::SumNarrowing;
} // namespace marble::normalize
