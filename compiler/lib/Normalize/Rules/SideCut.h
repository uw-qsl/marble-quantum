#pragma once

#include "Normalize/Declarations/FormulaViews.h"
#include "Normalize/Declarations/MatrixLanguage.h"
#include "Normalize/Declarations/Rule.h"
#include "Normalize/Rules/Distribution.h"

namespace marble::declaration {

[[nodiscard]] inline Condition reads_both_sides(Formula value) { return reads(value, row) && reads(value, column); }

[[nodiscard]] inline Condition has_a_term_reading_both_sides(const Each<Formula> &parts) {
  return sum_over(parts, bracket(reads_both_sides(parts))) >= 1;
}

[[nodiscard]] inline Condition mixed_summands_are_linear_on_each_side(Formula exponent) {
  const Each<Formula> written = summands_of(as_written(exponent));
  const Each<Formula> distributed = summands_of(exponent);
  return !has_a_term_reading_both_sides(written) ||
         product_over(distributed,
                      bracket(!reads_both_sides(distributed) ||
                              (degree_in(distributed, row) <= 1 && degree_in(distributed, column) <= 1))) == 1;
}

// Split a phase into the product of phases of its parts by the sides they read.
struct SideCutOfPhase : Case {
  Matched<Formula> exponent;
  Matched<Formula> modulus;
  const Each<Formula> part = parts_by_sides_read(exponent);

  [[nodiscard]] Pattern lhs() const { return phase(exponent, modulus); }
  [[nodiscard]] Formula rhs() const { return product_over(part, phase(part, modulus)); }
  [[nodiscard]] Condition when() const {
    return !has_fixed_size(enclosing_matrix()) && mixed_summands_are_linear_on_each_side(exponent) && part.size() >= 2;
  }
};

// Split a sign into the product of the signs of its parts by the sides they read.
struct SideCutOfSign : Case {
  Matched<Formula> exponent;
  const Each<Formula> part = parts_by_sides_read(exponent);

  [[nodiscard]] Pattern lhs() const { return power(-1, exponent); }
  [[nodiscard]] Formula rhs() const { return product_over(part, power(-1, part)); }
  [[nodiscard]] Condition when() const {
    const Each<Formula> written = summands_of(as_written(exponent));
    const Each<Formula> distributed = summands_of(exponent);
    const Each<Formula> closedPart = those_where(part, does_not_read(part, row) && does_not_read(part, column));
    const Each<Formula> closedFactors = factors_of(summands_of(as_written(first_of(closedPart))));
    const Condition closedPartIsWhole = product_over(closedFactors, bracket(is_a_whole_number(closedFactors))) == 1;
    const Condition readsOneSide =
        (reads(exponent, row) && !reads(exponent, column)) || (reads(exponent, column) && !reads(exponent, row));
    return !has_fixed_size(enclosing_matrix()) && mixed_summands_are_linear_on_each_side(exponent) &&
           (!applies<normalize::Distribution>(enclosing_matrix(), without_waiting) ||
            (has_a_term_reading_both_sides(written) && has_a_term_reading_both_sides(distributed))) &&
           part.size() >= 2 && (part.size() >= 3 || !readsOneSide || !closedPartIsWhole);
  }
};

struct SideCut : Rule<"side cut", Cases<SideCutOfPhase, SideCutOfSign>> {};

} // namespace marble::declaration

namespace marble::normalize {
using ::marble::declaration::SideCut;
} // namespace marble::normalize
