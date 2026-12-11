#pragma once

// The words of RegisterDiagonal's when(): the coordinates its weight reads (registerOf), the qubits of the input that
// hold them, the weight's closed factor, and the children described within those coordinates.

#include "Construct/DiagonalRegister.h"
#include "Construct/EntryLoadTerms.h"

namespace marble::declaration {

using CoordinateRegisterReading = construct::RegisterRead;

// The weight read through a small register of coordinates (bits at closed places, the low bits, one residue mod M, the
// components read whole); nothing where the compilation loads no child circuit.
[[nodiscard]] std::optional<CoordinateRegisterReading>
diagonal_read_through_coordinates(const EntryRegisters &registers);

// Where the small register's coordinates are on the input: x's own qubits at its low end (bits at places, the low
// bits), or a residue (coefficient·part + offset) mod modulus to compute into fresh qubits; and the components read
// whole above them, the first highest.
struct CoordinateQubits {
  Qubits low;
  // The component whose residue is computed (one, or none).
  std::vector<Qubits> residue_of;
  Index coefficient;
  Index offset;
  Index modulus;
  Qubits wholes;
};
[[nodiscard]] std::optional<CoordinateQubits>
coordinate_qubits(const EntryRegisters &registers, const CoordinateRegisterReading &coordinates, Qubits input);

// A diagonal read through a small register of coordinates, in the nouns a header writes with: where the coordinates are
// on the input (see CoordinateQubits), the weight as a diagonal on the small register (held as its admitted circuits,
// best first, a tied circuit with a proved diagonal norm first) and the product of the weight's closed factors.
struct DiagonalOnCoordinates {
  Qubits low;
  std::vector<Qubits> residue_of;
  Index coefficient;
  Index offset;
  Index modulus;
  Qubits wholes;
  Matrix weight;
  Formula scalar;
};
// None where the weight is not read through coordinates, no circuit is offered for it, or the entry has no row width.
[[nodiscard]] std::optional<DiagonalOnCoordinates> diagonal_on_coordinates(const EntryRegisters &registers,
                                                                           Qubits input);

// The product of the weight's closed factors as one exact number.
[[nodiscard]] std::optional<Formula> closed_factor(const EntryRegisters &registers,
                                                   llvm::ArrayRef<math::ExprId> factors);

// The children's circuits described within the coordinates they read ("mod 3⟨table⟩").
[[nodiscard]] std::vector<construct::ChildCircuit> described_within(const CoordinateRegisterReading &coordinates,
                                                                    std::vector<construct::ChildCircuit> children);

} // namespace marble::declaration
