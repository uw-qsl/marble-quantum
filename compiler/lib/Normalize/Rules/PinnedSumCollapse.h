#pragma once

#include "Normalize/Declarations/Rule.h"

namespace marble::declaration {

// The sum over x of [x == value] · rest, where value does not read x, keeps only its term at x = value:
// [value lies in the range of x] · rest with value in place of x. Once for a sum that is a factor of an entry, once
// for a sum of matrices.
struct PinnedSumCollapseInAnEntry : Case {
  Matched<Index> x;
  Matched<Formula> value{does_not_read(x)};
  Each<Formula> rest;

  [[nodiscard]] Pattern lhs() const { return sum_over(x, bracket(x == value) * rest); }
  [[nodiscard]] Formula rhs() const { return bracket(value.in(x.range())) * substitute(rest, x, value); }
  [[nodiscard]] Condition when() const { return true; }
};

struct PinnedSumCollapseOfMatrices : Case {
  Matched<Index> x;
  Matched<Formula> value{does_not_read(x)};
  Each<Formula> rest;

  [[nodiscard]] Pattern lhs() const { return sum_over(x, entry_comprehension(bracket(x == value) * rest)); }
  [[nodiscard]] Matrix rhs() const {
    return entry_comprehension(bracket(value.in(x.range())) * substitute(rest, x, value));
  }
  [[nodiscard]] Condition when() const { return true; }
};

struct PinnedSumCollapse : Rule<"pinned-sum collapse", Cases<PinnedSumCollapseInAnEntry, PinnedSumCollapseOfMatrices>> {
};

} // namespace marble::declaration

namespace marble::normalize {
using ::marble::declaration::PinnedSumCollapse;
} // namespace marble::normalize
