#pragma once

#include "Construct/Declaration.h"
#include "Construct/EntryReaders.h"

namespace marble::declaration {

// A closed coefficient times Boolean predicates of the coordinates,
// for example 2 · [row < a || row ≥ b] · [row = column].
struct PredicateDiagonal : Construction<{.family = "diagonal", .name = "predicate"}> {
  Matched<Formula> weight;

  struct Prepared {
    Formula weight;      // the matched weight, whose varying factors are the predicates
    Range tests;         // one position for each varying factor
    Formula coefficient; // the closed product of the constant factors
  };

  [[nodiscard]] Pattern lhs() const { return as_written(diagonal_with_entry(weight, row.range())); }

  [[nodiscard]] Accepted<Prepared> when() const {
    const auto factors = closed_and_varying_factors(weight);
    // Comparisons joined by and on one coordinate keep one range: the interval diagonal builds that.
    const Condition keepsOneRange = row.axes().size() == 1 && all_tests_are_conjunctions(factors);
    return accept_if(
        all_tests_are_comparisons(factors) && !keepsOneRange,
        Prepared{.weight = weight, .tests = varying_range(factors), .coefficient = factors.closed_product()});
  }

  [[nodiscard]] Formula subnormalization(const Prepared &prepared) const { return abs(prepared.coefficient); }

  // The coordinate's padding is postselected away; each test that fails sets its own flag, and the flags are
  // postselected to zero, so only the stored values on which every test holds are kept.
  [[nodiscard]] Circuit circuit(const Prepared &prepared) const {
    return sequence({
        postselect(row.in(row.range())),
        with_fresh_qubits(prepared.tests.size(),
                          [&](Qubits rejected) {
                            return sequence({
                                repeat(prepared.tests,
                                       [&](Index f) { return compute(!test(prepared, f), rejected.bit(f)); }),
                                postselect_zero(rejected),
                            });
                          }),
        phase(arg(prepared.coefficient)),
    });
  }

private:
  // The Boolean test of the f-th varying factor of the weight.
  [[nodiscard]] static Condition test(const Prepared &prepared, Index f) {
    return test_of(varying_factor(closed_and_varying_factors(prepared.weight), f));
  }
};

} // namespace marble::declaration
