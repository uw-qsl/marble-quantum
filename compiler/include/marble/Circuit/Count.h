#pragma once

// The cost conventions for a circuit: one counting that the lemmas' gate counts are checked against and that the
// report gives for a circuit as built, so a lemma's bound and the built circuit are measured alike.
//
// - the temporary AND: 4 T, its uncompute 0 T;
// - a rotation (Ry, Rz, P) by the angle it applies: Clifford at a multiple of π/2, 1 T at an odd multiple of π/4,
//   otherwise 1 R, decided exactly or conservatively (an angle not proved a multiple of π/4 counts R);
// - with one control: X and Z free (CNOT, CZ); H 2 T; S, S†, T, T† as the controlled phase they are; a controlled Ry or
//   Rz two rotations at ±θ/2; a controlled P three, at θ/2, −θ/2 and θ/2; a controlled global phase a P on the
//   control; a controlled SWAP 1 AND (a CNOT under a control);
// - with c ≥ 2 controls: c − 1 temporary ANDs into one qubit, then the gate with that single control, its c − 1
//   temporaries live while it runs;
// - qubits: the persistent ones (the data input, every register allocated not as a temporary), plus the peak number of
//   live temporaries;
// - depth: the circuit's layers as built, each operation (a gate, an AND, its uncompute) one layer on every qubit it
//   reads or writes, its controls included, scheduled as early as its qubits allow; a global phase with no control
//   takes none.
//
// The Clifford gates of each operation's Clifford+T expansion, by the same rows (the cost models' C):
// a Pauli is free (the Pauli frame tracks it, so a control on |0⟩ costs nothing); CNOT and CZ are one gate
// each; within one expansion a run of single-qubit Cliffords on one qubit is one gate. X and Z are Paulis alone and a
// CNOT or CZ under one control; H alone one gate; a SWAP three CNOTs; the constants below the rest. A rotation, a
// single-qubit operator: about Z (P, S, S†, T, T†, each rotation of a controlled phase, a controlled global phase's P)
// exactly by its residue (zRotationCliffords: an S or S† one, a T, T†, Z or I none); about another axis (Ry, and Rz,
// which the lemma prices with Ry in one kind) by its normal form's bound (rotationCliffords: one at a multiple of π/2,
// two at an odd multiple of π/4); one counted R none here (its Cliffords are its synthesis's, which a cost model adds:
// Select/CostModel.h).

#include <cstddef>
#include <cstdint>
#include <string>

#include "marble/Dialect/Circuit/CircuitOps.h"

namespace marble::circuit {

// The temporary AND's T, and so its unitary inverse's, the uncompute the unitary file writes (Qasm.h).
inline constexpr std::uint64_t kAndT = 4;

// The temporary AND's Cliffords: its target |0⟩ by H, T, CNOT from a, T†, CNOT from b, T, CNOT from a, T†, CNOT from b,
// then H and S: the phase polynomial of a·b·t on the parities t, a ⊕ t, a ⊕ b ⊕ t, b ⊕ t (its 4 T), and S correcting
// the phase i^(−a·b) left on the target, which holds a·b by then. Two runs of single-qubit Cliffords and four CNOTs
// (checked by simulation in CircuitCostTest). A control on |0⟩ turns T into T† on its parities: no gate.
inline constexpr std::uint64_t kAndCliffords = 6;
// Its uncompute, measured (Qasm.cpp): H on the target, the measurement, and on a 1 a CZ of the controls (counted
// whether or not it runs) and the target's X, a Pauli.
inline constexpr std::uint64_t kUnandCliffords = 2;
// H under one control: S†·H, T†, the CNOT, T, H·S on the target (its 2 T): two runs and the CNOT.
inline constexpr std::uint64_t kControlledHCliffords = 3;
// A controlled Ry, Rz or P: its rotations about the two CNOTs that turn the second's sign.
inline constexpr std::uint64_t kControlledRotationCliffords = 2;
// A SWAP: three CNOTs; under a control, three CNOTs about the Fredkin's AND (Qasm.cpp's Fredkin).
inline constexpr std::uint64_t kSwapCliffords = 3;
// A single-qubit Clifford+T operator of T-count n in its normal form, (T | ε)(HT | SHT)* C, alternates each T after the
// first with a Clifford (H or S·H, one gate) and ends in one: at most n + 1 Cliffords, the count each rotation takes
// (a rotation at a multiple of π/2 n = 0, at an odd multiple of π/4 n = 1, a synthesized one its synthesis's T: a count
// or a math::Integer).
template <class Count> constexpr Count rotationCliffords(const Count &n) { return n + Count(1); }
// A phase about Z at k·π/4 (P(kπ/4); an Rz is counted by the other-axis bound, as the lemma's one kind prices Ry and
// Rz): S or S† at an odd multiple of π/2, one Clifford; I or Z at a multiple of π and T or T† up to Z at an odd
// multiple of π/4, none (Z a Pauli). Exact, not a bound.
constexpr std::uint64_t zRotationCliffords(std::uint64_t quartersModFour) { return quartersModFour == 2 ? 1 : 0; }
// The most Cliffords a rotation takes that is not counted R, about Z and about another axis: what the lemma counts for
// a rotation it does not classify (its angle not one expression), so that a bound's C bounds its circuit's.
inline constexpr std::uint64_t kZRotationMostCliffords = 1;
inline constexpr std::uint64_t kRotationMostCliffords = 2;

struct Counts {
  std::uint64_t t = 0;
  std::uint64_t r = 0;
  std::uint64_t ands = 0;              // temporary ANDs computed, the implied ones of multi-controlled gates included
  std::uint64_t cliffordRotations = 0; // rotations that are Clifford
  std::uint64_t cliffords = 0;         // the Clifford gates of its Clifford+T expansion (above)
  std::uint64_t gates = 0;             // operations that are gates
  std::uint64_t qubits = 0;
  std::uint64_t depth = 0;
  // Rotations counted R only because their angle was not decided (the safe branch).
  std::uint64_t undecided = 0;
  friend bool operator==(const Counts &, const Counts &) = default;
};

// Counts of the lowered operations, for checking the selection price.
Counts count(CircuitOp circuit);

// The temporary qubits a gate holds beside the registers allocated while it runs: the c − 1 ANDs that bring c ≥ 2
// controls to one, and a controlled SWAP's Fredkin one more (what the file's ladders are written on: Qasm.cpp).
std::size_t impliedTemporaries(mlir::Operation *op);

} // namespace marble::circuit
