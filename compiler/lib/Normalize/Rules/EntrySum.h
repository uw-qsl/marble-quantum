#pragma once

#include "Normalize/Declarations/Rule.h"

namespace marble::declaration {

// An entry that is a sum, reading the row and the column, is a sum of matrices: of its terms that read only the row,
// of those that read only the column, of those that read neither, and one for each term that reads both.
struct EntrySum : Rule<"entry sum"> {
  Each<Formula> rowScaleTerms{reads(row), does_not_read(column)};
  Each<Formula> columnScaleTerms{reads(column), does_not_read(row)};
  Each<Formula> constantTerms{does_not_read(row), does_not_read(column)};
  Each<Formula> mixedTerms{reads(row), reads(column)};

  [[nodiscard]] Pattern lhs() const {
    return entry_comprehension(rowScaleTerms + columnScaleTerms + constantTerms + mixedTerms);
  }
  [[nodiscard]] Matrix rhs() const {
    return entry_comprehension(rowScaleTerms) + entry_comprehension(columnScaleTerms) +
           entry_comprehension(constantTerms) + sum_over(mixedTerms, entry_comprehension(mixedTerms));
  }
  [[nodiscard]] Condition when() const {
    const Formula entry = rowScaleTerms + columnScaleTerms + constantTerms + mixedTerms;
    return reads(entry, row) && reads(entry, column);
  }
};

} // namespace marble::declaration

namespace marble::normalize {
using ::marble::declaration::EntrySum;
} // namespace marble::normalize
