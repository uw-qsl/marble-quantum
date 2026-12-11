#pragma once

// The circuit passes, which simplify a circuit lowering has built and checked against its lemma (selection prices the
// circuit before them). Each is an identity of the circuit's unitary on every input and every ancilla, so ⟦C⟧ and α
// are unchanged, and none adds T + R, an AND, or a gate, counting a multi-controlled gate's implied ANDs and their
// uncomputes as the gates they are. T alone may grow: dropping a rotation's last control turns its three R at ±θ/2
// into one rotation, a T where θ is an odd multiple of π/4. Move 3 may add qubits, since a span's ladder stays live
// across the span beside whatever else is live there.

#include <cstdint>

#include "marble/Dialect/Circuit/CircuitOps.h"

namespace marble::circuit {

struct PassCounts {
  std::uint64_t uncontrolled = 0; // pairs a control was dropped from (moves 1 and 2)
  std::uint64_t shared = 0;       // control sets computed once for several gates (move 3)
};

// Moves 1 and 2, hoisting what every branch runs and controlling only what differs, as one identity: a gate G
// and its inverse, both under a control c, with every gate between them under c (c among its controls, or implied by
// one: an AND's target is 0 wherever an input of it is false, while that input is not written) or commuting with G,
// drop c: c(G)·M·c(G⁻¹) = G·M·G⁻¹. With c off, M's gates under c are the identity and the others commute with G; with
// c on, both sides are G·M·G⁻¹. Repeated until no pair drops a control (PassesUncontrol.cpp).
// The pass's counted work: a literal looked up, added or scanned is one visit, and so is each pair of subtrees opened
// by the union or the intersection of two qubits' implications (each at most a walk of a set's tree, logarithmic in
// the literals).
struct UncontrolWork {
  std::uint64_t literalVisits = 0;
};
std::uint64_t uncontrolConjugations(CircuitOp circuit);
std::uint64_t uncontrolConjugationsWithWork(CircuitOp circuit, UncontrolWork &work);

// Move 3, computing each control once: gates under one set S of two or more controls, S's values at each of
// them those at the first (a gate between may change a qubit of S where CNOTs restore it: PassValues.h), share one
// AND ladder of S into a temporary, computed before the first and uncomputed after the last, each gate then under the
// temporary alone: |S| − 1 ANDs once in place of |S| − 1 a gate (PassesShare.cpp).
std::uint64_t shareControls(CircuitOp circuit);

// Both, in that order.
PassCounts runPasses(CircuitOp circuit);

} // namespace marble::circuit
