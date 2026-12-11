#pragma once

#include "Normalize/Declarations/Rule.h"
#include "Normalize/Rules/PinnedSumCollapse.h"

namespace marble::declaration {

// The sum over k of rowScale · columnScale · constant, where rowScale reads the row and k and columnScale reads the
// column and k, is a matrix product over k: the matrix of rowScale on (row, k) times the matrix of
// columnScale · constant on (k, column). Factors of the same three kinds beside the sum join their own side.
struct InnerSumProductInAnEntry : Case {
  Matched<Index> k;
  Each<Formula> rowScale{reads(row), does_not_read(column)};
  Each<Formula> columnScale{reads(column), does_not_read(row)};
  Each<Formula> constant{does_not_read(row), does_not_read(column)};
  Each<Formula> rowScaleBeside{reads(row), does_not_read(column)};
  Each<Formula> columnScaleBeside{reads(column), does_not_read(row)};
  Each<Formula> constantBeside{does_not_read(row), does_not_read(column)};

  [[nodiscard]] Pattern lhs() const {
    return entry_comprehension(rowScaleBeside * columnScaleBeside * constantBeside *
                               sum_over(k, rowScale * columnScale * constant));
  }
  [[nodiscard]] Matrix rhs() const {
    return entry_comprehension(rowScale * rowScaleBeside, row, k) *
           entry_comprehension(columnScale * constant * columnScaleBeside * constantBeside, k, column);
  }
  [[nodiscard]] Condition when() const { return reads(rowScale, k) && reads(columnScale, k); }
};

struct InnerSumProductOfMatrices : Case {
  Matched<Index> k;
  Each<Formula> rowScale{reads(row), does_not_read(column)};
  Each<Formula> columnScale{reads(column), does_not_read(row)};
  Each<Formula> constant{does_not_read(row), does_not_read(column)};

  [[nodiscard]] Pattern lhs() const { return sum_over(k, entry_comprehension(rowScale * columnScale * constant)); }
  [[nodiscard]] Matrix rhs() const {
    return entry_comprehension(rowScale, row, k) * entry_comprehension(columnScale * constant, k, column);
  }
  [[nodiscard]] Condition when() const { return reads(rowScale, k) && reads(columnScale, k); }
};

struct InnerSumProduct : Rule<"inner-sum product", Cases<InnerSumProductInAnEntry, InnerSumProductOfMatrices>,
                              WaitsFor<PinnedSumCollapse>> {};

} // namespace marble::declaration

namespace marble::normalize {
using ::marble::declaration::InnerSumProduct;
} // namespace marble::normalize
