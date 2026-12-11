#pragma once

#include "Construct/Declaration.h"
#include "Construct/EntryReaders.h"

namespace marble::declaration {

// A product of at least two factors that each take one value below a cut of the coordinate and another from it,
// for example ([row < a] + 2 · [row ≥ a]) · (3 · [row < b] + [row ≥ b]) · [row = column].
struct IntervalProductDiagonal : Construction<{.family = "diagonal", .name = "interval product"}> {
  Matched<Formula> weight;

  struct Prepared {
    Formula product; // the varying factors' product, a step function of row
    Formula maximum; // max |product| over the coordinate's values
  };

  [[nodiscard]] Pattern lhs() const { return as_written(diagonal_with_entry(weight, row.range())); }

  [[nodiscard]] Accepted<Prepared> when() const {
    const auto factors = closed_and_varying_factors(weight);
    return accept_if(row.axes().size() == 1 && factors.closed_count() == 0 && factors.varying_count() >= 2 &&
                         steps_of(varying_product(factors), row).has_value(),
                     Prepared{.product = varying_product(factors),
                              .maximum = maximum_over(row.range(), abs(varying_product(factors)))});
  }

  [[nodiscard]] Formula subnormalization(const Prepared &prepared) const { return prepared.maximum; }

  [[nodiscard]] Circuit circuit(const Prepared &prepared) const {
    const auto angle = [&](Formula value) { return 2 * acos(value / prepared.maximum); };
    return sequence({
        uncontrolled(postselect(row.in(row.range()))), // on the untouched input: tolerant of the branch controls
        with_fresh_qubits(1,
                          [&](Qubits flag) {
                            return sequence({
                                rotate_y(flag.bit(0), angle(first(prepared))),
                                repeat(changes(prepared),
                                       [&](Index change) {
                                         return controlled_by(
                                             row.qubits() >= cut(prepared, change),
                                             rotate_y(flag.bit(0), angle(value(prepared, change)) -
                                                                       angle(value_before(prepared, change))));
                                       }),
                                postselect_zero(flag),
                            });
                          }),
    });
  }

private:
  // The product as a function of row that is constant between cuts: its value at 0, and at each change its position
  // (the cut), its value from there on and its value just before.
  [[nodiscard]] static StepFunction steps(const Prepared &prepared) { return steps_of(prepared.product, row); }
  [[nodiscard]] static Formula first(const Prepared &prepared) { return steps(prepared).first(); }
  [[nodiscard]] static Range changes(const Prepared &prepared) { return steps(prepared).changes(); }
  [[nodiscard]] static Index cut(const Prepared &prepared, Index change) { return steps(prepared).cut(change); }
  [[nodiscard]] static Formula value(const Prepared &prepared, Index change) { return steps(prepared).value(change); }
  [[nodiscard]] static Formula value_before(const Prepared &prepared, Index change) {
    return steps(prepared).value_before(change);
  }
};

} // namespace marble::declaration
