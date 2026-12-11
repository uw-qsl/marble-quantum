#pragma once

#include "Normalize/Declarations/Rule.h"
#include "Normalize/Rules/InnerSumProduct.h"
#include "Normalize/Rules/PinnedSumCollapse.h"
#include "Normalize/Rules/SumLifting.h"

namespace marble::declaration {

// An entry sum · rest, where sum is a sum reading the row and the column, is the sum over its summands of the entry
// with the summand in place of the sum: the other factors move into the sum. Of several such sums the first by value
// is multiplied out, whatever order the factors are written in. Not where rest is one sum that reads the row or the
// column but not both and some summand reads neither.
struct Distribution : Rule<"distribution", WaitsFor<PinnedSumCollapse, InnerSumProduct, SumLifting>> {
  Each<Formula> summand;
  Any<Formula> sum{matches(sum_over(summand, summand)), reads(row), reads(column)};
  Each<Formula> rest;

  [[nodiscard]] Pattern lhs() const { return entry_comprehension(first_in_fixed_order(sum) * rest); }
  [[nodiscard]] Matrix rhs() const {
    return entry_comprehension(sum_over(summand, substitute(sum * rest, sum, summand)));
  }
  [[nodiscard]] Condition when() const {
    const Condition restReadsTheRow = reads(rest, row);
    const Condition restReadsTheColumn = reads(rest, column);
    const Condition everySummandReadsTheRowOrTheColumn =
        product_over(summand, bracket(reads(summand, row) || reads(summand, column))) == 1;
    return rest.size() >= 1 && (!matches(rest, Formula{} + Formula{}) || (restReadsTheRow && restReadsTheColumn) ||
                                (!restReadsTheRow && !restReadsTheColumn) || everySummandReadsTheRowOrTheColumn);
  }
};

} // namespace marble::declaration

namespace marble::normalize {
using ::marble::declaration::Distribution;
} // namespace marble::normalize
