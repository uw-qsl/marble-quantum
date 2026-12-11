#pragma once

#include "Normalize/Declarations/Rule.h"
#include "Normalize/Rules/InnerSumProduct.h"
#include "Normalize/Rules/PinnedSumCollapse.h"

namespace marble::declaration {

// An entry rest · (the sum over x of summed), where summed reads the row and the column, is the sum over x of the
// matrices whose entry is rest · summed. An entry with several such sums lifts the first of them by value, then the
// next inside it, so every order of the factors nests the lifted sums in one order.
struct SumLifting : Rule<"sum lifting", WaitsFor<PinnedSumCollapse, InnerSumProduct>> {
  Matched<Index> x;
  Matched<Formula> summed{reads(row), reads(column)};
  Each<Formula> rest;

  [[nodiscard]] Pattern lhs() const { return entry_comprehension(rest * first_in_fixed_order(sum_over(x, summed))); }
  [[nodiscard]] Matrix rhs() const { return sum_over(x, entry_comprehension(as_written(rest * summed))); }
  [[nodiscard]] Condition when() const { return true; }
};

} // namespace marble::declaration

namespace marble::normalize {
using ::marble::declaration::SumLifting;
} // namespace marble::normalize
