#pragma once

// A deliberately wrong rule, for the tests of the both-ways check only: sum
// narrowing with its left side marked written(...), so that its condition reads the body as the program wrote it. It
// is sound (both sides are the same matrix), but on Σ x : Range 3. (A @ (B + C)) the body as written is a product, not
// a sum, so the rule applies at once and gives 3·((A @ B) + (A @ C)), where reduction, which reads the body in normal
// form, gives 3·(A @ B) + 3·(A @ C). No reduction rule marks its left side written(...).

#include "Normalize/Declarations/LegacyRule.h"
#include "Normalize/Rules/SumNarrowing.h"

namespace marble::normalize::declaration {

struct SumNarrowingOfAWrittenBody : Rule<"sum narrowing of a written body"> {
  Index x;
  Matrix body{does_not_read(x)};

  [[nodiscard]] auto lhs() const { return written(sum_over(x, body)); }
  [[nodiscard]] auto rhs() const { return x.range().size() * body; }
  [[nodiscard]] bool when() const {
    Matched<Matrix> scaledSum;
    scaledSum = Any(Matrix{} + Matrix{}, Formula{} * scaledSum);
    return !matches(body, scaledSum);
  }
};

} // namespace marble::normalize::declaration
