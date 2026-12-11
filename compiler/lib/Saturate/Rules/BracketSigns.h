#pragma once

#include "Normalize/Declarations/MatrixLanguage.h"
#include "Normalize/Declarations/Rule.h"
#include "Normalize/Rules/IdentityRemoval.h"

namespace marble::declaration {

// A comparison bracket read as the half sum of a sign: [a < b] = 1/2 + (-1)^e / 2.
[[nodiscard]] inline Formula comparison_as_a_sign() { return Formula(1) / 2 + power(-1, Formula{}) / 2; }

// The sizes hold a parameter: the rule leaves matrices of fixed sizes alone.
[[nodiscard]] inline Condition sizes_hold_a_parameter() {
  return reads(row.range().size(), any_parameter) || reads(column.range().size(), any_parameter);
}

// The comparisons that read only the row, and those that read only the column, as diagonals around the rest.
struct BracketSignsAsDiagonals : Case {
  Each<Formula> rowComparison{reads(row), does_not_read(column), matches(comparison_as_a_sign())};
  Each<Formula> columnComparison{reads(column), does_not_read(row), matches(comparison_as_a_sign())};
  Each<Formula> rest{!matches(comparison_as_a_sign())};

  [[nodiscard]] Pattern lhs() const { return entry_comprehension(rowComparison * columnComparison * rest); }
  [[nodiscard]] Matrix rhs() const {
    return rewritten_by<normalize::IdentityRemoval>(
        product_over(rowComparison, diagonal_with_entry(rowComparison, row.range())) * entry_comprehension(rest) *
        product_over(columnComparison, diagonal_with_entry(columnComparison, column.range())));
  }
  [[nodiscard]] Condition when() const {
    return sizes_hold_a_parameter() && rowComparison.size() + columnComparison.size() >= 2 &&
           ((rowComparison.size() >= 1 && columnComparison.size() >= 1) || !is_diagonal(entry_comprehension(rest)) ||
            !(entry_comprehension(rest) == identity(row.range())));
  }
};

// A diagonal whose comparisons each read one side: one diagonal for each comparison.
struct BracketSignsOnTheDiagonal : Case {
  Each<Formula> comparison{matches(comparison_as_a_sign()),
                           (reads(row) && does_not_read(column)) || (reads(column) && does_not_read(row))};

  [[nodiscard]] Pattern lhs() const { return entry_comprehension(bracket(row == column) * comparison); }
  [[nodiscard]] Matrix rhs() const {
    return product_over(comparison, if_(reads(comparison, row), diagonal_with_entry(comparison, row.range()),
                                        diagonal_with_entry(comparison, column.range())));
  }
  [[nodiscard]] Condition when() const { return sizes_hold_a_parameter() && comparison.size() >= 2; }
};

// One comparison as its half sum: the rest times one half, plus the rest times the sign over two.
struct BracketSignsAsHalfSums : Case {
  Matched<Formula> exponent;
  Any<Formula> comparison{matches(Formula(1) / 2 + power(-1, exponent) / 2)};
  Each<Formula> rest{!matches(comparison_as_a_sign())};

  [[nodiscard]] Pattern lhs() const { return entry_comprehension(comparison * rest); }
  [[nodiscard]] Matrix rhs() const {
    return entry_comprehension(Formula(1) / 2 * rest) + entry_comprehension(power(-1, exponent) / 2 * rest);
  }
  [[nodiscard]] Condition when() const { return sizes_hold_a_parameter(); }
};

struct BracketSigns
    : Rule<"bracket signs", Cases<BracketSignsAsDiagonals, BracketSignsOnTheDiagonal, BracketSignsAsHalfSums>> {};

} // namespace marble::declaration

namespace marble::saturate::exploration {
using ::marble::declaration::BracketSigns;
} // namespace marble::saturate::exploration
