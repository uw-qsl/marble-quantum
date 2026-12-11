#pragma once

// The forms and kinds of the phases-bits group on the one step list (StepList.h): the realisations of the verbs
// that AffinePhase, PhasePolynomial, BitExponential, BitProduct, DiagonalBitProduct and WalshSumDiagonal write their
// circuits with, each calling its gadget. Forms name the general shape of a verb's arguments (a phase on
// listed qubits, a rotation multiplexed on one qubit), never a family.

#include "Construct/StepList.h"

namespace marble::construct::steps {

// controlled_by(a bit, phase(fraction_of_turn(c * 2^k, m))) with k the binder of the enclosing repeat: priced by the
// summation lemma of the classes of 2 pi (c 2^k mod m) / m, written by residues or the 2-adic form.
extern const StepKind phaseOnBinaryWeight;
// repeat over the bit_monomials of a polynomial of a register's value: one phase on the last bit of each set of bits
// under the others, in the order of PhasePolynomialTerms; priced by classes without walking.
extern const StepKind bitMonomialPhases;
// for_each_value_of(one qubit, rotate_y(target, angle)): the Gray-code multiplexed rotation (circuit::multiplexedRy).
extern const StepKind multiplexedRotation;
// prepare_state(geometric(count, ratio), q): circuit::geometric, backwards for its inverse.
extern const StepKind geometricState;
// circuit_of(a fixed 2 x 2 matrix, one qubit): the one-qubit decomposition (BitMatrix.cpp), its gates in order.
extern const StepKind oneQubitMatrix;

// The forms of these verbs, in the phases-bits block of the core's table (StepVerbs.cpp), and the summation lemmas,
// in that block of summationLemmas() (StepList.cpp).
namespace phases_bits {
bool acceptsBinaryWeight(const StepBuilder &b, Term node);
mlir::LogicalResult emitBinaryWeight(StepBuilder &b, Term node);
bool acceptsBitMonomials(const StepBuilder &b, Term node);
mlir::LogicalResult emitBitMonomials(StepBuilder &b, Term node);
bool acceptsMultiplexed(const StepBuilder &b, Term node);
mlir::LogicalResult emitMultiplexed(StepBuilder &b, Term node);
bool acceptsGeometric(const StepBuilder &b, Term node);
mlir::LogicalResult emitGeometric(StepBuilder &b, Term node);
bool acceptsOneQubit(const StepBuilder &b, Term node);
mlir::LogicalResult emitOneQubit(StepBuilder &b, Term node);
// Bit weight phases: the classes of 2 pi (c 2^k mod m) / m over a range of bits k.
std::optional<std::vector<select::GateGroup>> sumBinaryWeights(PriceContext &ctx, const Step &body,
                                                               const select::GateGroup &group, const Binder &binder,
                                                               Value count, Value first);
// The angles of a rotation multiplexed on bits by a power of two scaled exponent.
std::optional<std::vector<select::GateGroup>> sumMultiplexed(PriceContext &ctx, const Step &body,
                                                             const select::GateGroup &group, const Binder &binder,
                                                             Value count, Value first);
} // namespace phases_bits

} // namespace marble::construct::steps
