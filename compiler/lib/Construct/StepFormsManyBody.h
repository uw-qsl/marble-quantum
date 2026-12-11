#pragma once

// The verb forms and step kinds of the many-body constructions (Anchored, Stars, Diagonalization, Boundary, Phases):
// each realisation as a general shape of a verb (never a family's name), each kind calling its gadget and pricing
// with its lemma.

#include <optional>
#include <vector>

#include "Construct/AnchoredStars.h"
#include "Construct/Dense.h"
#include "Construct/Diagonalization.h"
#include "Construct/StepList.h"

namespace marble::construct::steps {

// ---- found values a Matrix term holds (FoundValue), read by the forms below ----

// What the record says of the blocks a held completion is listed with: the inside
// block of a box ("a box, A ≥ ‖B_p‖"), or the first of N classes at the regime of the free components ("N classes at
// = m, ≥ m0, A ≥ ‖k + Z_c‖": per free component its exact size or its least one).
struct BlockListing {
  enum class Kind : std::uint8_t { box, classes } kind = Kind::box;
  std::size_t classes = 0;
  std::vector<bool> exact;
  std::vector<math::Integer> least;
  friend bool operator==(const BlockListing &, const BlockListing &) = default;
};
// A held completion (UnitaryCompletion) listed with its blocks. The completion is held by pointer, made once with the
// listing: the form that reads it notes a found value sharing it (FoundValue::sharing).
struct ListedCompletion {
  std::shared_ptr<const UnitaryCompletion> completion;
  BlockListing listing;
  friend bool operator==(const ListedCompletion &left, const ListedCompletion &right) {
    return *left.completion == *right.completion && left.listing == right.listing;
  }
};

// The Fourier basis of a torus's two coordinates of `side` values each (the identity on its lanes); the modes are
// lane * side^2 + x * side + y; change_mode_basis by it leaves each coordinate's bits reversed (the transform omits
// the swaps; DiagonalizationTransform.cpp).
struct TorusFourier {
  std::int64_t lanes = 1;
  math::XId side;
  friend bool operator==(const TorusFourier &, const TorusFourier &) = default;
};
// The one-body matrix of translated hops is held as construct::FourierEnergyOperands (its stencil, the found sum).

// A Pauli word of a star's window (Stars): a rotation's generator -i P_b P_a, the carrier member, or -i times the
// head's Majorana, in the window's frame (the anchor at the site (1, 1)); the modes lane * L^2 + x * L + y.
struct TorusPauli {
  std::shared_ptr<const TranslatedPauliOperands> star;
  TorusPauliRole role = TorusPauliRole::carrier;
  std::size_t rotation = 0;
  friend bool operator==(const TorusPauli &left, const TorusPauli &right) {
    return *left.star == *right.star && left.role == right.role && left.rotation == right.rotation;
  }
};

// The window's sites the network brings to fixed places (the anchor at (1, 1)), read from a gather's positions.
struct TorusWindow {
  std::vector<Site> targets;
  friend bool operator==(const TorusWindow &, const TorusWindow &) = default;
};

// ---- kinds (operand layouts) ----
//   compareConstant  wires[0] = q, wires[1] = flag (one qubit), values[0] = k
//                    gates: comparatorLemma(w, k, 2 for a compute pair); circuit::compareAtLeast(q, k, flag); its own
//                    inverse; without the outer controls where written uncontrolled (cancels)
//   andChain         condition = qubit literals joined by && (at least two), wires[0] = the chain (one qubit fewer)
//                    gates: one andGate per chain qubit (2 for a compute pair); builder.andGate(chain[s], previous,
//                    literal s + 1) in order, inverse builder.unand in reverse order; the conjunction on the last
//   unitaryCompletion wires[0] = q (its last qubit the added one), values[0] = alpha, payload = UnitaryCompletion
//                    gates: coreLemma (the zero matrix: one x); writeCore(q) (the zero matrix: x on the last qubit)
//   gate             wires[0] = q; one kind per gate (xGate, yGate, zGate, sGate, hGate)
//                    gates: one group of the gate, one per qubit; builder.x / z / h / s (inverse sdg) / y on each
//   modeFourier      wires[0] = modes, wires[1] = workspace (one qubit at 0), values[0] = side, payload TorusFourier
//                    gates: the transform's lemma (1 pass, 2 for a compute pair); transform(modes, side, workspace,
//                    inverse)
//   diagonalWeights  wires[0] = q, values[0] = side, payload = FourierEnergyOperands
//                    gates: an ry and an x per tree node (side^2 - 1 each; a bound), 2 for a compute pair;
//                    circuit::weightState(q, |eigenvalues| at the bit-reversed momenta, inverse)
//   rootedIteration  wires[0] = the root (one qubit), wires[1] = modes, wires[2] = the iterated register (spans lowest
//                    first; each a digit of 2^width values, the highest of what is left of values[0]), values[0] =
//                    how many values, values[1] = side, payload = FourierEnergyOperands
//                    gates: andGate n - 1, z (1 control) n, x (1 control) 2(n - 1), gphase (1 control) n at pi (a
//                    bound); circuit::iterate(digits highest first, the root, z on mode p [gphase pi where the
//                    eigenvalue at p mod side^2 is positive])
// compareConstant, unitaryCompletion and the gates are the core's kinds and forms (StepList.h).
//   torusNetwork     wires[0] = modes, wires[1] = lane (one qubit), wires[2] = x, wires[3] = y; values[0] = L,
//   values[1..3]
//                    = the strides of lane, x, y; payload = TorusWindow
//                    gates: StarsNetwork's lemma (ANDs 2 sites + lanes a pass and the chains' ANDs; its Cliffords a
//                    pass), 2 passes for a compute pair; StarsNetwork::forSide(L, targets).forward / backward
//   torusRotation    wires[0] = modes; values[0] = L, values[1] = the angle (-sign theta); payload = TorusPauli
//                    gates: the rotation's basis changes and ladder, one ry at theta; the old pair_rotation, verbatim
//   torusPauli       wires[0] = modes (under the root's control); values[0] = L; payload = TorusPauli
//                    gates: the word's Cliffords, a gphase where its phase is not 1; the old pauli(p, own), verbatim
extern const StepKind andChain, modeFourier, diagonalWeights, rootedIteration, torusNetwork, torusRotation, torusPauli;

// ---- the forms: each listed in the many-body block of verbForms() (StepVerbs.cpp's table) ----
namespace manybody {
// The record's text of a held completion's listing.
std::string blockListingDescription(const BlockListing &listing);
bool always(const StepBuilder &builder, Term node);
// controlled_by(a qubit, for_each_value_of below a bound of z and a sign) -> rootedIteration
bool acceptsRootedIteration(const StepBuilder &builder, Term node);
mlir::LogicalResult emitRootedIteration(StepBuilder &builder, Term node);
// prepare_state of the magnitudes of a diagonal in a basis -> diagonalWeights
bool acceptsDiagonalWeights(const StepBuilder &builder, Term node);
mlir::LogicalResult emitDiagonalWeights(StepBuilder &builder, Term node);
// compute a conjunction of qubit literals into qubits -> andChain
bool acceptsAndChain(const StepBuilder &builder, Term node);
mlir::LogicalResult emitAndChain(StepBuilder &builder, Term node);
// change_mode_basis by a torus's Fourier basis with a workspace -> modeFourier
bool acceptsModeFourier(const StepBuilder &builder, Term node);
mlir::LogicalResult emitModeFourier(StepBuilder &builder, Term node);
// unitary_completion of a matrix held as its completion listed with its blocks -> unitaryCompletion (the core's kind)
bool acceptsListedCompletion(const StepBuilder &builder, Term node);
mlir::LogicalResult emitListedCompletion(StepBuilder &builder, Term node);
// gather(modes, pointers, positions, places) whose positions are sums of stride * mod(pointer + offset, extent) over
// a torus of two lanes and a side (the anchor's window brought to fixed sites) -> torusNetwork
bool acceptsTorusGather(const StepBuilder &builder, Term node);
mlir::LogicalResult emitTorusGather(StepBuilder &builder, Term node);
// rotate_about(a Pauli word of a torus's window held as found, modes, angle) -> torusRotation
bool acceptsTorusRotation(const StepBuilder &builder, Term node);
mlir::LogicalResult emitTorusRotation(StepBuilder &builder, Term node);
// pauli_word(a Pauli word of a torus's window held as found, modes) -> torusPauli
bool acceptsTorusPauli(const StepBuilder &builder, Term node);
mlir::LogicalResult emitTorusPauli(StepBuilder &builder, Term node);
} // namespace manybody

} // namespace marble::construct::steps
