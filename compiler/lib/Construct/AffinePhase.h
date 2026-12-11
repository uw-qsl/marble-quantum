#pragma once

#include "Construct/CircuitWords.h"
#include "Construct/DiagonalEntryTerms.h"

namespace marble::declaration {

// A closed coefficient times phase(slope · row + offset, modulus) on the diagonal.
// The sign (-1)^(slope · row + offset) is the phase with modulus 2.
// On every bit k of the row, a phase turned by slope · 2^k / modulus.
struct AffinePhase : Construction<{.family = "diagonal", .name = "phase"}> {
  struct Prepared {
    Formula scale;
    Formula slope;
    Formula offset;
    Formula modulus;
  };

  [[nodiscard]] EntryPattern lhs() const { return diagonal_entries(); }
  [[nodiscard]] Accepted<Prepared> when(EntryRegisters registers) const {
    const auto terms = affine_phase_terms(registers);
    if (!terms)
      return {};
    return Prepared{.scale = terms->scale, .slope = terms->slope, .offset = terms->offset, .modulus = terms->modulus};
  }

  [[nodiscard]] Formula subnormalization(const Prepared &prepared) const { return abs(prepared.scale); }
  [[nodiscard]] Circuit circuit(const Prepared &prepared) const {
    const Qubits bits = column.qubits();
    return sequence({
        postselect(column.qubits().in(row.range())),
        repeat(Range(bits.width()),
               [&](Index k) {
                 return controlled_by(
                     bits.bit(k),
                     phase(fraction_of_turn(prepared.slope * power(Formula(2), Formula(k)), prepared.modulus)));
               }),
        phase(arg(prepared.scale) + fraction_of_turn(prepared.offset, prepared.modulus)),
    });
  }
};

} // namespace marble::declaration
