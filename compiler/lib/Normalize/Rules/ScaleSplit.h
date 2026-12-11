#pragma once

#include "Normalize/Declarations/FormulaViews.h"
#include "Normalize/Declarations/Rule.h"
#include "Normalize/Rules/ConstantExtraction.h"

namespace marble::declaration {

[[nodiscard]] inline Condition is_a_one_sided_sum(Formula value) {
  const Condition readsRow = reads(value, row);
  const Condition readsColumn = reads(value, column);
  return is_a_sum(value) && ((readsRow && !readsColumn) || (readsColumn && !readsRow));
}

// Split one occurrence at a time. Splitting at every eligible factor would try every
// subset and order of partial expansions. The first scaled-bracket sum has priority.
struct ScaleSplit : Rule<"scale split"> {
  Any<Formula> selected{(reads(row) && does_not_read(column)) || (reads(column) && does_not_read(row))};
  Each<Formula> rest;
  const Each<Formula> factors = factors_of(as_written(selected * rest));
  const Each<Formula> oneSidedSums = those_where(factors, is_a_one_sided_sum(factors));
  const Each<Formula> scaledBracketSums = those_where(oneSidedSums, is_a_sum_of_scaled_brackets(oneSidedSums));
  const Formula firstSum = if_(scaledBracketSums.size() >= 1, first_of(scaledBracketSums), first_of(oneSidedSums));

  [[nodiscard]] Pattern lhs() const { return entry_comprehension(selected * rest); }
  [[nodiscard]] Matrix rhs() const {
    const Each<Formula> summand = summands_of(as_written(selected));
    const Formula replaced = substitute(selected * rest, selected, summand);
    return sum_over(summand, rewritten_by<ConstantExtraction>(entry_comprehension(replaced), without_waiting));
  }
  [[nodiscard]] Condition when() const {
    return matches(firstSum, selected) &&
           ((scaledBracketSums.size() >= 1 && multiplies_out_into_few_terms(scaledBracketSums)) ||
            (scaledBracketSums.size() == 0 && oneSidedSums.size() >= 1 && multiplies_out_into_few_terms(oneSidedSums)));
  }
};

} // namespace marble::declaration

namespace marble::normalize {
using ::marble::declaration::ScaleSplit;
} // namespace marble::normalize
