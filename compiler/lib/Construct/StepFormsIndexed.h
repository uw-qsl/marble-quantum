#pragma once

// The step kinds and verb forms of a family of operators indexed by a tuple: a sum over the tuple's values of one
// operator at qubits the tuple names. The index registers are prepared by the general state verbs; here are the
// stages that read the registers as positions.

#include <memory>
#include <optional>

#include "Construct/AnchoredPlan.h"
#include "Construct/StepList.h"

namespace marble::construct::steps {

// The dense window of an indexed family, held by a Matrix term as its found value: the family's operands with their
// window (its anchors, the index registers' shifts before each pass, the dense core of the monomials' sum), whether
// its indices were translated for a smaller window, and how many index tuples it sums where the indices are
// prepared uniformly (the certificate's product state reads it).
struct IndexedWindow {
  std::shared_ptr<const IndexedOperatorOperands> family;
  bool reindexed = false;
  std::optional<math::XId> multiplicity;
  friend bool operator==(const IndexedWindow &left, const IndexedWindow &right) {
    return *left.family == *right.family && left.reindexed == right.reindexed &&
           left.multiplicity == right.multiplicity;
  }
};

// The words of an indexed family, held by a Matrix term as its found value: a table of a word for each monomial, a
// word a table of its operator at each value of the indices (the family's operands: each word's steps, planned with
// the index registers' shifts between them, and its coefficient).
struct IndexedWords {
  std::shared_ptr<const IndexedOperatorOperands> family;
  friend bool operator==(const IndexedWords &left, const IndexedWords &right) { return *left.family == *right.family; }
};

// The weight an indexed family's indices carry, held by a Matrix term as its found value (the diagonal of the weight
// over the index tuples): the family's operands with their weight.
struct IndexedWeight {
  std::shared_ptr<const IndexedOperatorOperands> family;
  friend bool operator==(const IndexedWeight &left, const IndexedWeight &right) {
    return *left.family == *right.family;
  }
};

// ---- kinds (operand layouts) ----
//   windowGather   wires[0] = the system's qubits, wires[1] = one qubit an anchor, wires[2..] = the index registers
//                  (one an index, the first index first); payload = IndexedWindow; written under one qubit, the one
//                  that holds the controls in force
//                  gates: per anchor the registers' shifts, then a unary iteration over the positions the anchor
//                  visits with a swap of the system's qubit there and the anchor's (the inverse: the anchors last
//                  first); a bound
//   wordsIteration wires[0] = the system's qubits, wires[1] = the choice register (no qubit: one word), wires[2..] =
//                  the index registers; payload = IndexedWords; written under the qubit that holds the controls in
//                  force and, with more than one word, under a copy of it after that (the monomials' tree toggles
//                  the control it is given while it runs)
//                  gates: the monomials' tree over the choice register; at word m its steps (a sweep or a pass of
//                  unary iteration over the index registers, after the registers' shifts) and its phase; a bound
//                  With a weight, the index registers are brought back to their own values after the last word
//                  (the weighted state they are unprepared from reads them); without, they stay as the last word's
//                  steps hold them (the uniform state is the same under those shifts).
//   weightedIndexState wires[0..] = the index registers; payload = IndexedWeight
//                  gates: the table state of the square roots of the weight's magnitudes over the registers' joint
//                  code (0 at padding codes), its inverse the same levels backwards; a bound
//   weightSign     wires[0..] = the index registers; payload = IndexedWeight; written under the qubit that holds the
//                  controls in force
//                  gates: one unary iteration over the index tuples with a phase pi where the weight is negative;
//                  nothing where no weight can be negative
extern const StepKind windowGather, wordsIteration, weightedIndexState, weightSign;

namespace indexed {
// gather(q, pointers, anchor_positions(window), places) of a matrix found as an indexed family's window -> windowGather
bool acceptsWindowGather(const StepBuilder &builder, Term node);
mlir::LogicalResult emitWindowGather(StepBuilder &builder, Term node);
// unitary_completion(window, alpha, q) of such a matrix -> the unitary completion of its dense core
bool acceptsWindowCompletion(const StepBuilder &builder, Term node);
mlir::LogicalResult emitWindowCompletion(StepBuilder &builder, Term node);
// controlled_by(root, [controlled_by(copy,] for_each_value_of(choice, Range(M), m -> sequence(for_each_value_of(
// joined(indices), t -> pauli_word(value_at(value_at(words, m), t), q)), phase(arg(value_at(coefficients, m)))))[)]),
// or with one word controlled_by(root, sequence(for_each_value_of(joined(indices), t -> pauli_word(value_at(value_at(
// words, 0), t), q)), phase(arg(coefficient)))), of a matrix found as an indexed family's words -> wordsIteration
bool acceptsWordsIteration(const StepBuilder &builder, Term node);
mlir::LogicalResult emitWordsIteration(StepBuilder &builder, Term node);
// prepare_state(t -> power(abs(diagonal_entry(weight, t)), 1/2), joined(indices)) of a matrix found as an indexed
// family's weight -> weightedIndexState
bool acceptsWeightedIndexState(const StepBuilder &builder, Term node);
mlir::LogicalResult emitWeightedIndexState(StepBuilder &builder, Term node);
// controlled_by(root, for_each_value_of(joined(indices), t -> phase(arg(diagonal_entry(weight, t))))) -> weightSign
bool acceptsWeightSign(const StepBuilder &builder, Term node);
mlir::LogicalResult emitWeightSign(StepBuilder &builder, Term node);
} // namespace indexed

} // namespace marble::construct::steps
