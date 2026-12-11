#pragma once

#include "Construct/TransformTerms.h"

namespace marble::declaration {

// A circulant stencil diagonalized by the Fourier transform.
struct SymbolConstruction : Construction<{.family = "symbol", .name = "circulant"}>, OfferedBySelection {
  struct FromSelection {
    Stencil stencil;
    RegisterWidth width;
  };
  struct Prepared {
    // The circulant acts on Range modulus = 2^width.
    Index width;
    Index modulus;
    // The largest magnitude of the symbol.
    Formula supremum;
    // The L + 1 rotations of the ancilla that make the symbol's diagonal: the first, then one after each layer.
    Formula firstAngle;
    std::vector<Formula> laterAngles;
    // The symbol's lowest power of the shift, written as a phase on each bit, or none where it is 0.
    std::vector<Index> lowestPower;
  };

  [[nodiscard]] Accepted<Prepared> when(EntryRegisters registers, const FromSelection &input) const {
    const auto signal = polynomial_signal(registers, input.stencil, input.width);
    if (!signal)
      return {};
    return Prepared{.width = signal->width,
                    .modulus = signal->modulus,
                    .supremum = signal->supremum,
                    .firstAngle = signal->firstAngle,
                    .laterAngles = signal->laterAngles,
                    .lowestPower = signal->lowestPower};
  }

  [[nodiscard]] Formula subnormalization(const Prepared &prepared) const { return prepared.supremum; }

  [[nodiscard]] Circuit circuit(const Prepared &prepared) const {
    const Index n = prepared.width;
    const Qubits q = column.qubits().lowest(n);
    // Bit j of the register adds 2 pi 2^j / N = pi / 2^(n - 1 - j) to the phase of the shift.
    const auto bit_turn = [&](Index j, Formula multiple) { return multiple * pi() / power(2, n - 1 - j); };
    return sequence({
        fourier_transform(q, prepared.modulus, 1),
        with_fresh_qubits(1,
                          [&](Qubits ancilla) {
                            return sequence({
                                rotate_y(ancilla.bit(0), prepared.firstAngle),
                                repeat(prepared.laterAngles,
                                       [&](const Formula &angle) {
                                         return sequence({
                                             repeat(Range(n),
                                                    [&](Index j) {
                                                      return controlled_by(
                                                          ancilla.bit(0) == 0,
                                                          controlled_by(q.bit(j), phase(bit_turn(j, Formula(1)))));
                                                    }),
                                             rotate_y(ancilla.bit(0), angle),
                                         });
                                       }),
                                repeat(prepared.lowestPower,
                                       [&](Index power_of_shift) {
                                         return repeat(Range(n), [&](Index j) {
                                           return controlled_by(q.bit(j), phase(bit_turn(j, Formula(power_of_shift))));
                                         });
                                       }),
                                fourier_transform(q, prepared.modulus, -1),
                                move(q, row.qubits().lowest(n)),
                                postselect_zero(ancilla),
                            });
                          }),
    });
  }
};

} // namespace marble::declaration
