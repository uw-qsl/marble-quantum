#pragma once

#include "Construct/ExactTerms.h"
#include "Construct/FixedMatrixTerms.h"
#include "Construct/FusedSupport.h"
#include "Construct/Loader.h"
#include "Construct/SparseDiagonal.h"

namespace marble::declaration {

using construct::Flip;
using construct::TwoLevel;
// A transposition of two codes of a register, and a rotation between two of its basis states.
using CodeTransposition = Flip;
using BasisTurn = TwoLevel;
using BasisTurns = std::vector<std::vector<BasisTurn>>;

// Tuple codes and their amplitudes, with zero on all unlisted codes.
struct KeyedAmplitudes {
  std::vector<std::vector<std::size_t>> keys;
  std::vector<math::XId> values;
  bool complex;
  friend bool operator==(const KeyedAmplitudes &, const KeyedAmplitudes &) = default;
};

// ---- The selection's records as circuits written in the verbs (CircuitWords.h) ----
// A header's when() turns what selection solved (a basis as two-level rotations, code transpositions) into the
// Circuit values its Prepared holds; circuit() then writes inverse(basis), the middle, basis.

// The condition that the qubits of q at `bits` hold `values`, one qubit test each in the order given; none for no bits.
[[nodiscard]] std::optional<Condition> bits_hold(Qubits q, llvm::ArrayRef<Index> bits, llvm::ArrayRef<Index> values);
// body where the condition holds, else body.
template <detail::CircuitTerm T> [[nodiscard]] T controlled_if(const std::optional<Condition> &condition, T body) {
  return condition ? controlled_by(*condition, body) : body;
}
// The qubits of q at the listed positions, in the order given.
[[nodiscard]] Qubits qubits_at(Qubits q, llvm::ArrayRef<unsigned> positions);
[[nodiscard]] Qubits qubits_at(Qubits q, llvm::ArrayRef<Index> positions);
// A reduction (two-level rotations that take a basis's columns to the first columns of the identity) as the found
// value of that basis: a Matrix whose circuit, under unitary_circuit_of, writes the reduction inverted (its turns last
// first at the negated angles); inverse(unitary_circuit_of(basis, q)) writes the reduction in order. `width` qubits.
[[nodiscard]] Matrix found_basis(const EntryRegisters &registers, llvm::ArrayRef<TwoLevel> reduction, unsigned width);
// A side's change of basis, one component of the side's shape at a time: the component's qubits `part` of the side and
// the found bases of its reduction. The first shared rotations of the reduction (those the two sides of a sum share)
// are a basis of their own, `head`, which the circuit writes under no control in force; the rest is `tail`.
struct ComponentBasis {
  Matrix tail;
  Matrix head;
  Qubits part;
};
[[nodiscard]] std::vector<ComponentBasis> side_basis(const EntryRegisters &registers, Qubits side,
                                                     const std::vector<math::Integer> &extents,
                                                     const BasisTurns &reductions,
                                                     llvm::ArrayRef<std::size_t> sharedPrefix = {});
// A transposition of two codes of a register that differ in one bit: X on `bit` where every other qubit of the
// register (`others`, by position) holds its bit of the codes (`values`).
struct Transposition {
  Index bit;
  std::vector<Index> others;
  std::vector<Index> values;
};
// The transpositions of codes of a register of `width` qubits, in the order given or last first.
[[nodiscard]] std::vector<Transposition> transpositions_of(llvm::ArrayRef<CodeTransposition> flips, unsigned width,
                                                           bool lastFirst = false);
// How a fused core's dense core sits on the register: `used` of its data qubits are the sides' own (the lower ones of
// the wider side), `fresh` more are allocated, `unusedHigh` of the input's qubits above its bits are swapped out.
struct FusedCoreWindow {
  std::size_t used = 0;
  std::size_t fresh = 0;
  std::size_t unusedHigh = 0;
  bool rowsWider = false;
};
[[nodiscard]] FusedCoreWindow fused_core_window(const DenseCore &core, unsigned rowWidth, unsigned columnWidth,
                                                unsigned inputBits);
// What a fused sum's core is read as, in the nouns its header writes with: the bases selection solved on both sides
// (found values), the transpositions of each side's codes (the output's last first), the core's unitary and its
// normalization, and how the core sits on the registers (see FusedCoreWindow): its data qubits (the sides' own and the
// fresh ones), the fresh ones, the input's bits, and the input's qubits above them.
struct FusedCoreBases {
  std::vector<ComponentBasis> input;
  std::vector<ComponentBasis> output;
  std::vector<Transposition> input_order;
  std::vector<Transposition> output_order;
  Matrix core;
  Formula normalization;
  Qubits data;
  Index fresh_data;
  Index input_bits;
  Index unused_high;
};
[[nodiscard]] FusedCoreBases fused_core_bases(const EntryRegisters &registers, Qubits columns, Qubits rows,
                                              const std::vector<math::Integer> &row_extents,
                                              const std::vector<math::Integer> &column_extents, unsigned row_width,
                                              unsigned column_width, unsigned input_bits, const BasisTurns &row_turns,
                                              const BasisTurns &column_turns,
                                              llvm::ArrayRef<CodeTransposition> row_order,
                                              llvm::ArrayRef<CodeTransposition> column_order, const DenseCore &core);
// What a coupling is read as, in the nouns its header writes with: the two spaces as bases found by their reductions
// (the rotations that take a space onto the lowest codes), their dimensions, and the core between them completed to
// a unitary, with its subnormalization and the qubits of the register it acts on.
struct CouplingSpaces {
  Matrix inputs;
  Matrix outputs;
  Index input_dimension;
  Index output_dimension;
  Matrix core;
  Formula core_normalization;
  Index core_width;
};
[[nodiscard]] CouplingSpaces coupling_spaces(const EntryRegisters &registers, unsigned width,
                                             llvm::ArrayRef<TwoLevel> input_reduction,
                                             llvm::ArrayRef<TwoLevel> output_reduction, std::uint64_t input_dimension,
                                             std::uint64_t output_dimension, const DenseCore &core,
                                             unsigned core_width);
// What an orthogonal fused sum L^T D R is read as, in the nouns its header writes with: the bases of R and L (found
// values, their first `sharedPrefix` rotations shared), D / A one found matrix for each way of writing it, and A.
struct OrthogonalSumBases {
  std::vector<ComponentBasis> right;
  std::vector<ComponentBasis> left;
  std::vector<Matrix> diagonals;
  Formula maximum;
};
// None where the loader's work for the diagonal is refused.
[[nodiscard]] std::optional<OrthogonalSumBases>
orthogonal_sum_bases(const EntryRegisters &registers, Qubits side, const std::vector<math::Integer> &extents,
                     const BasisTurns &right, const BasisTurns &left, const KeyedAmplitudes &diagonal,
                     llvm::ArrayRef<std::size_t> sharedPrefix, math::XId maximum);
// A fused sum's diagonal D/A on the keys' register, one found matrix for each way of writing it: the loader's
// multiplexed rotations first, then each sparse decision tree (selection prices each). None where the loader's work is
// refused (the refusal reported).
[[nodiscard]] std::optional<std::vector<Matrix>> keyed_diagonals(const EntryRegisters &registers,
                                                                 const std::vector<math::Integer> &extents,
                                                                 const KeyedAmplitudes &amplitudes, math::XId bound);

} // namespace marble::declaration
