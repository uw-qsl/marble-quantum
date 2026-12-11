#pragma once

#include <algorithm>
#include <vector>

#include "Construct/ComputedRegisterTerms.h"

namespace marble::declaration {

// A diagonal whose weight reads its index only through a few coordinates, such as some bits or a residue: compute
// those into a small register, apply a circuit for the weight as a diagonal on that register, and uncompute.
struct RegisterDiagonal : Construction<{.family = "diagonal", .name = "register"}> {
  struct Prepared {
    // x's own qubits at the small register's low end (bits at places, the low bits).
    Qubits low;
    // Or x's component whose residue (coefficient·x + offset) mod modulus is computed into fresh qubits there (one,
    // or none).
    std::vector<Qubits> residue_of;
    Index coefficient;
    Index offset;
    Index modulus;
    // The components read whole above the low end (x's, and families' indices), the first highest.
    Qubits wholes;
    // The weight as a diagonal on the small register, held as its admitted circuits, best first.
    Matrix weight;
    // The product of the weight's closed factors.
    Formula scalar;
  };

  [[nodiscard]] EntryPattern lhs() const { return diagonal_entries(); }

  [[nodiscard]] Accepted<Prepared> when(EntryRegisters registers) const {
    const auto diagonal = diagonal_on_coordinates(registers, column.qubits());
    if (!diagonal)
      return {};
    return Prepared{.low = diagonal->low,
                    .residue_of = diagonal->residue_of,
                    .coefficient = diagonal->coefficient,
                    .offset = diagonal->offset,
                    .modulus = diagonal->modulus,
                    .wholes = diagonal->wholes,
                    .weight = diagonal->weight,
                    .scalar = diagonal->scalar};
  }

  [[nodiscard]] Formula subnormalization(const Prepared &prepared) const {
    return abs(prepared.scalar) * subnormalization_of(prepared.weight);
  }

  // Keep x's values (the padding), then the weight on the small register: x's own qubits, or r ← (a·x + b) mod M by
  // controlled modular adds of a·2^j under each bit j and the add of b, uncomputed after the weight and r kept at 0.
  [[nodiscard]] Circuit circuit(const Prepared &prepared) const {
    const auto padding = postselect(column.qubits().in(column.range()));
    const auto weight_on = [&](Qubits low) {
      return uncontrolled(circuit_of(prepared.weight, joined({low, prepared.wholes})));
    };
    if (prepared.residue_of.empty())
      return sequence({padding, weight_on(prepared.low), phase(arg(prepared.scalar))});
    const Qubits x = prepared.residue_of.front();
    return sequence(
        {padding,
         with_fresh_qubits(width_of(Range(prepared.modulus)),
                           [&](Qubits r) {
                             const auto residue = sequence({
                                 repeat(Range(x.width()),
                                        [&](Index j) {
                                          return controlled_by(x.bit(j), add(r, prepared.coefficient * power_of_two(j),
                                                                             prepared.modulus, 0));
                                        }),
                                 add(r, prepared.offset, prepared.modulus, 0),
                             });
                             return sequence({compute_use_uncompute(residue, weight_on(r)), postselect_zero(r)});
                           }),
         phase(arg(prepared.scalar))});
  }
};

} // namespace marble::declaration
