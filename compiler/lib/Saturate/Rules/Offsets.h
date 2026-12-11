#pragma once

#include "Normalize/Declarations/MatrixLanguage.h"
#include "Normalize/Declarations/Rule.h"

namespace marble::declaration {

// The shared guard: a square matrix on one axis of at least two points that reads the row and the column, is neither a
// matrix of a function nor diagonal, and reads no other index.
[[nodiscard]] inline Condition offsets_apply_to(Formula entry) {
  return row.axes().size() == 1 && column.axes().size() == 1 && row.range().size() == column.range().size() &&
         row.range().size() >= 2 && !is_matrix_of_a_function(entry_comprehension(entry)) &&
         !is_diagonal(entry_comprehension(entry)) && reads(entry, row) && reads(entry, column) &&
         does_not_read(substitute(substitute(entry, row, 0), column, 0), any_index);
}

// A circulant: the entry reads the row and the column only through (row - column) mod N; the matrix is the sum over d
// of the cyclic shift by d, weighted by the entry at difference d.
struct OffsetsOfACirculant : Case {
  Matched<Formula> entry;

  [[nodiscard]] Pattern lhs() const { return entry_comprehension(entry); }
  [[nodiscard]] Matrix rhs() const {
    const Index size = row.range().size();
    const Index d{Range(size)};
    const Formula weight = substitute(substitute(substitute(entry, mod(row - column, size), d), row, 0), column, 0);
    return sum_over(d, weight * entry_comprehension(bracket(row == mod(column + d, size))));
  }
  [[nodiscard]] Condition when() const {
    const Index size = row.range().size();
    const Formula remainder = substitute(entry, mod(row - column, size), Index{Range(size)});
    return offsets_apply_to(entry) && does_not_read(remainder, row) && does_not_read(remainder, column);
  }
};

// A Toeplitz matrix: the entry is unchanged when 1 is added to the row and to the column; the matrix is the sum of its
// diagonals, each weighted by the entry on it.
struct OffsetsOfAToeplitzMatrix : Case {
  Matched<Formula> entry;

  [[nodiscard]] Pattern lhs() const { return entry_comprehension(entry); }
  [[nodiscard]] Matrix rhs() const {
    const Index size = row.range().size();
    const Index d{Range(size)};
    const Index e{Range(size - 1)};
    return sum_over(d, substitute(substitute(entry, row, d), column, 0) *
                           entry_comprehension(bracket(row == column + d))) +
           sum_over(e, substitute(substitute(entry, row, 0), column, e + 1) *
                           entry_comprehension(bracket(row == column - e - 1)));
  }
  [[nodiscard]] Condition when() const {
    return offsets_apply_to(entry) && substitute(substitute(entry, row, row + 1), column, column + 1) == entry;
  }
};

struct Offsets : Rule<"offsets", Cases<OffsetsOfACirculant, OffsetsOfAToeplitzMatrix>> {};

} // namespace marble::declaration

namespace marble::saturate::exploration {
using ::marble::declaration::Offsets;
using ::marble::declaration::OffsetsOfACirculant;
} // namespace marble::saturate::exploration
