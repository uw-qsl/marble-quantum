#pragma once

// A basis as steps: circuit_of(basis, q), the two-level rotations that carry a basis (orthonormal columns) onto the
// lowest codes of a register, held as a found value that selection supplies; inverse(circuit_of(basis, q)) turns the
// basis's space onto the lowest codes. Any
// header may use it.

#include "Construct/Dense.h"
#include "Construct/StepList.h"

namespace marble::construct::steps {

// The rotations of a basis (Dense.h's reduction: V's columns to the first columns of the identity) on a register of
// `width` qubits. A Matrix term that holds one as its found value (FoundValue::of(BasisRotations{...})) is a basis;
// circuit_of(basis, q) writes them in order, inverse(circuit_of(basis, q)) each negated, last first.
struct BasisRotations {
  std::vector<TwoLevel> rotations;
  unsigned width = 0;
  friend bool operator==(const BasisRotations &, const BasisRotations &) = default;
};

// circuit_of(matrix, q) and unitary_circuit_of(matrix, q) of a matrix held as BasisRotations.
[[nodiscard]] bool acceptsBasis(const StepBuilder &builder, Term node);
mlir::LogicalResult emitBasis(StepBuilder &builder, Term node);

// unitary_circuit_of(matrix, q): the same form for a matrix that is unitary. A matrix that holds no basis is not a
// unitary's circuit under this verb: a stop naming the header and the line (the general form, which only stops).
mlir::LogicalResult stopNotBasis(StepBuilder &builder, Term node);

// basisRotations   wires[0] = q (`width` qubits), payload = BasisRotations
//                  gates: one Ry (Rz where its gate says) per rotation controlled on the other qubits of q (basesLemma:
//                  the angle, negated where the step is inverted), under the controls in force as select::controlled;
//                  written by writeRotations, in order or each inverted, last first. Its inverse is the same kind
//                  with `inverse` flipped.
extern const StepKind basisRotations;

} // namespace marble::construct::steps
