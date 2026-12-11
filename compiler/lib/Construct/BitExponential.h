#pragma once

#include "Construct/BitExponentialTerms.h"
#include "Construct/CircuitWords.h"

namespace marble::declaration {

// A closed coefficient times base^(step · row) on a single-coordinate diagonal.
// exp(step · row) uses Euler's number as the base. Bit k of the row weighs 1 when it is 0 and base^(step · 2^k) when it
// is 1: each bit's weight is a rotation of a fresh qubit that is postselected, so the weights multiply.
struct BitExponential : Construction<{.family = "diagonal", .name = "bit product"}> {
  struct Prepared {
    Formula scale;
    Formula base;
    Formula step;
    Formula norm; // the product over the bits of max(1, |weight of the bit|): the part of the subnormalization
  };

  [[nodiscard]] EntryPattern lhs() const { return diagonal_entries(); }
  [[nodiscard]] Accepted<Prepared> when(EntryRegisters registers) const {
    const auto terms = bit_exponential_terms(registers);
    if (!terms)
      return {};
    return Prepared{.scale = terms->scale, .base = terms->base, .step = terms->step, .norm = terms->norm};
  }

  [[nodiscard]] Formula subnormalization(const Prepared &prepared) const { return abs(prepared.scale) * prepared.norm; }
  [[nodiscard]] Circuit circuit(const Prepared &prepared) const {
    const Qubits bits = column.qubits();
    return sequence({
        postselect(column.qubits().in(row.range())),
        repeat(Range(bits.width()),
               [&](Index k) {
                 const Formula one = power(prepared.base, prepared.step * power(Formula(2), Formula(k)));
                 const Formula largest = maximum(1, abs(one));
                 return with_fresh_qubits(1, [&](Qubits scaling) {
                   return sequence({
                       for_each_value_of(bits.slice(k, 1),
                                         [&](Index value) {
                                           return rotate_y(scaling.bit(0),
                                                           2 * acos((Formula(1) - value + value * one) / largest));
                                         }),
                       postselect_zero(scaling),
                   });
                 });
               }),
        phase(arg(prepared.scale)),
    });
  }
};

} // namespace marble::declaration
