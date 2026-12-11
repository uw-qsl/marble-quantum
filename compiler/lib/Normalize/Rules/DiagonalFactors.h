#pragma once

#include "Normalize/Declarations/MatrixLanguage.h"
#include "Normalize/Declarations/Rule.h"

namespace marble::declaration {

[[nodiscard]] inline Condition reads_a_coordinate(Formula weight) {
  return reads(weight, row) || reads(weight, column);
}

[[nodiscard]] inline Formula first_coordinate_weight(const Each<Formula> &weights) {
  return first_of(those_where(weights, reads_a_coordinate(weights)));
}

[[nodiscard]] inline Condition can_split_power_in_halves(Formula weight) {
  const Index exponent = integer_exponent_of_power(weight);
  return is_rational(exponent) && exponent >= 2;
}

[[nodiscard]] inline Matrix split_off_as_a_diagonal(Formula weight, Formula remainingEntry, Formula leading) {
  const Matrix remainder = entry_comprehension(remainingEntry);
  return if_(reads(leading, row) && does_not_read(leading, column),
             diagonal_with_entry(weight, row.range()) * remainder,
             remainder * diagonal_with_entry(weight, column.range()));
}

// Split the first coordinate-dependent power into two powers with exponents that differ by at most one.
struct HalvesOfAPower : Case {
  Matched<Formula> entry;
  const Each<Formula> weights = diagonal_weight_factors(entry);
  const Formula leading = first_coordinate_weight(weights);

  [[nodiscard]] Pattern lhs() const { return entry_comprehension(entry); }
  [[nodiscard]] Matrix rhs() const {
    const Formula base = base_of_power(leading);
    const Index exponent = integer_exponent_of_power(leading);
    const Index low = exact_value((exponent - mod(exponent, 2)) / 2);
    const Index high = exact_value(exponent - low);
    const Each<Formula> constant = those_where(weights, !reads_a_coordinate(weights));
    const Each<Formula> first = those_where(weights, !reads_a_coordinate(weights) || matches(leading));
    const Each<Formula> remaining = without_factors(factors_of(entry, with_solved_comparisons), constant);
    const Each<Formula> leftWeight = substitute(first, leading, if_(high == 1, base, power(base, high)));
    const Each<Formula> rightEntry = substitute(remaining, leading, if_(low == 1, base, power(base, low)));
    return split_off_as_a_diagonal(product_over(leftWeight, leftWeight), product_over(rightEntry, rightEntry),
                                   first_of(first));
  }
  [[nodiscard]] Condition when() const { return weights.size() >= 1 && can_split_power_in_halves(leading); }
};

// Split off one group of weights. Peeling one group per term gives a linear sequence of remaining diagonals.
struct FirstFactorApart : Case {
  Matched<Formula> entry;
  const Each<Formula> weights = diagonal_weight_factors(entry);
  const Formula leading = first_coordinate_weight(weights);
  const Each<Formula> first =
      those_where(weights, !reads_a_coordinate(weights) || matches(leading) ||
                               (matches(leading, bracket(Formula{})) && matches(weights, bracket(Formula{})) &&
                                index_images(weights, row) == index_images(leading, row) &&
                                index_images(weights, column) == index_images(leading, column)));

  [[nodiscard]] Pattern lhs() const { return entry_comprehension(entry); }
  [[nodiscard]] Matrix rhs() const {
    const Each<Formula> remaining = without_factors(factors_of(entry, with_solved_comparisons), first);
    return split_off_as_a_diagonal(product_over(first, first), product_over(remaining, remaining), first_of(first));
  }
  [[nodiscard]] Condition when() const {
    const Each<Formula> remaining = without_factors(weights, first);
    const Each<Formula> remainingOnCoordinates = those_where(remaining, reads_a_coordinate(remaining));
    return first.size() >= 1 && remainingOnCoordinates.size() >= 1 && !can_split_power_in_halves(leading);
  }
};

struct DiagonalFactors : Rule<"diagonal factors", Cases<HalvesOfAPower, FirstFactorApart>> {};

} // namespace marble::declaration

namespace marble::normalize {
using ::marble::declaration::DiagonalFactors;
} // namespace marble::normalize
