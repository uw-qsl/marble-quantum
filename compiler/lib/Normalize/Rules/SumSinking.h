#pragma once

#include "Normalize/Declarations/Rule.h"
#include "Normalize/Rules/PinnedSumCollapse.h"
#include "Normalize/Rules/ScaleExtraction.h"

namespace marble::declaration {

// The sum over x of the matrices whose entry is summed · rowScale · columnScale · rest, where only summed reads x, is
// the matrix whose entry is (the sum over x of summed) · rowScale · columnScale · rest. Not while scale extraction
// could still take a row or column scale out of the summand.
struct SumSinking : Rule<"sum sinking", WaitsFor<PinnedSumCollapse, ScaleExtraction>> {
  Matched<Index> x;
  Each<Formula> summed{reads(x)};
  Each<Formula> rowScale{reads(row), does_not_read(column), does_not_read(x)};
  Each<Formula> columnScale{reads(column), does_not_read(row), does_not_read(x)};
  Each<Formula> rest;

  [[nodiscard]] Pattern lhs() const { return sum_over(x, entry_comprehension(summed * rowScale * columnScale * rest)); }
  [[nodiscard]] Matrix rhs() const {
    return entry_comprehension(sum_over(x, summed) * as_written(rowScale * columnScale * rest));
  }
  [[nodiscard]] Condition when() const {
    const Matrix summand = entry_comprehension(summed * rowScale * columnScale * rest);
    return summed.size() >= 1 && !(reads(summed, row) && reads(summed, column)) &&
           (rowScale.size() + columnScale.size() == 0 || !applies<ScaleExtraction>(summand));
  }
};

} // namespace marble::declaration

namespace marble::normalize {
using ::marble::declaration::SumSinking;
} // namespace marble::normalize
