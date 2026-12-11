#pragma once

#include "Construct/CircuitWords.h"
#include "Construct/DiagonalEntryTerms.h"

namespace marble::declaration {

// A closed coefficient times phase(P(row), modulus) on the diagonal, with degree at least two.
// The exponent can also be written in a sign (-1)^P(row).
struct PhasePolynomial : Construction<{.family = "diagonal", .name = "phase polynomial"}> {
  struct Prepared {
    Formula scale;
    Formula modulus;
    Formula constantTerm;            // the numerator at row 0: the global angle's share
    std::vector<Formula> polynomial; // the numerator's coefficients (bit_phase_arguments), read by bit_monomials
  };

  [[nodiscard]] EntryPattern lhs() const { return diagonal_entries(); }
  [[nodiscard]] Accepted<Prepared> when(EntryRegisters registers) const {
    auto terms = polynomial_phase_terms(registers);
    if (!terms)
      return {};
    return Prepared{.scale = terms->scale,
                    .modulus = terms->modulus,
                    .constantTerm = terms->constant_term,
                    .polynomial = std::move(terms->polynomial)};
  }

  [[nodiscard]] Formula subnormalization(const Prepared &prepared) const { return abs(prepared.scale); }
  [[nodiscard]] Circuit circuit(const Prepared &prepared) const {
    const Range terms = bit_monomials(column.qubits(), prepared.polynomial);
    return sequence({
        postselect(column.qubits().in(row.range())),
        repeat(terms,
               [&](Index term) {
                 return controlled_by(bits_of(terms, term),
                                      phase(fraction_of_turn(coefficient_of(terms, term), prepared.modulus)));
               }),
        phase(arg(prepared.scale) + fraction_of_turn(prepared.constantTerm, prepared.modulus)),
    });
  }
};

} // namespace marble::declaration
