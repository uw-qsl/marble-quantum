#pragma once

// The register layout every construction's lowering shares: Range m on w(m) = ⌈log₂ m⌉ qubits, little-endian, and a
// product concatenated with its first component highest; with the helpers that size registers at a target size and
// write and count padding flags, comparators and global phases.

#include <variant>
#include <vector>

#include "Construct/Construction.h"
#include "marble/Circuit/Gadgets.h"

namespace marble::construct {

// An expression's integer value at the target size (a size or a constant that a construction's lowering reads before
// it builds), or failure() where it is not read there: a budget's refusal declines the circuit at this size, any other
// error is reported as the compiler's fault, naming `what` (LowerContext::declineOrReportFault).
mlir::FailureOr<math::Integer> countAt(LowerContext &lx, math::XId e, llvm::StringRef what);
// A count that indexes the circuit being written (a width, a bit position, a shift, a size the gates loop over), as a
// nonnegative 64-bit value at the target. Past 64 bits it fails with "<what>'s size is past a circuit's" (a circuit
// that large exceeds Budget::circuit_gates first), and it fails where countAt does. indexOf takes a value already
// counted.
mlir::FailureOr<std::uint64_t> indexAt(LowerContext &lx, math::XId e, llvm::StringRef what);
mlir::FailureOr<std::uint64_t> indexOf(const LowerContext &lx, const math::Integer &v, llvm::StringRef what);
// The same for a value: the closed expression at the target size.
mlir::FailureOr<math::XId> valueAt(LowerContext &lx, math::XId e, llvm::StringRef what);
// A shape's extents at the target size.
mlir::FailureOr<std::vector<math::Integer>> extentsAt(LowerContext &lx, ShapeType shape);
// The register's qubits split into its components' (component 1 first), each little-endian.
std::vector<std::vector<circuit::Qubit>> components(llvm::ArrayRef<circuit::Qubit> reg,
                                                    llvm::ArrayRef<math::Integer> extents);
// Each value of the shape, in row-major order (the last component fastest), and its code on the register. Its callers
// enumerate fixed data within Budget::value_size values, so Σ w(m) is below 64 bits and each code fits.
struct Stored {
  std::vector<math::Integer> value; // one per component
  std::uint64_t code = 0;
};
std::expected<std::vector<Stored>, math::Error> storedValuesIfEncodable(llvm::ArrayRef<math::Integer> extents);
// The same, or failure after the compiler fault is reported at `where` with `stage`: for a caller that has checked the
// shape's width against its limit, so that a code that does not fit is the compiler's own fault.
mlir::FailureOr<std::vector<Stored>> storedValuesOrReportedFault(mlir::Location where, std::string_view stage,
                                                                 llvm::ArrayRef<math::Integer> extents);
// The register's width, Σ w(m): unnarrowed (saturated at 2^64 − 1), what a construction compares with its width limit
// (MatchContext::permitsWidth) before it narrows it; and narrowed for a circuit, the builder rejecting a register past
// 2^32 − 1 qubits.
std::uint64_t unnarrowedWidthOf(llvm::ArrayRef<math::Integer> extents);
mlir::FailureOr<unsigned> widthOf(circuit::CircuitBuilder &builder, llvm::ArrayRef<math::Integer> extents);
// Narrows a computed width to the circuit's representation, recording a fault if it cannot fit.
mlir::FailureOr<unsigned> registerWidthIfRepresentable(circuit::CircuitBuilder &builder, const math::Integer &width);
// The narrowed width where no builder is at hand, or failure after the compiler fault is reported at `where` with
// `stage`: for a caller whose shapes are already within its limits, so that a register past 2^32 − 1 qubits is the
// compiler's own fault.
mlir::FailureOr<unsigned> widthOrReportedFault(mlir::Location where, std::string_view stage,
                                               llvm::ArrayRef<math::Integer> extents);
// A flag [reg ≥ m], a persistent qubit postselected (the comparator, w − 1 − tz(m) ANDs; 0 < m < 2^w).
void flagAtLeast(circuit::CircuitBuilder &b, llvm::ArrayRef<circuit::Qubit> reg, const math::Integer &m);
// A flag [x_i ≥ m_i] for each padded component (flagAtLeast): zero on padding. `tolerant` where `reg` is the piece's
// input and nothing of the piece has written it yet: the flags are written without the square sums' branch controls
// in force (LowerContext::branches; Inventory.h's tolerant).
void paddingFlags(LowerContext &lx, llvm::ArrayRef<circuit::Qubit> reg, llvm::ArrayRef<math::Integer> extents,
                  bool tolerant = false);
// The same as a lemma: the flags' gates (an AND group of Σ (w_i − 1 − tz(m_i)) over the padded components) and their
// qubits (one each, and the comparators' temporaries, the largest's); their groups tolerant where the flags are.
mlir::LogicalResult paddingLemma(math::ExactExprs &x, normalize::Queries &queries, ShapeType shape,
                                 select::Inventory &inventory, bool tolerant = false);
// The same on the components of these extents (some of a shape's).
void paddingLemma(math::ExactExprs &x, llvm::ArrayRef<math::PolyId> extents, select::Inventory &inventory,
                  bool tolerant = false);
// The same on components of these sizes (exact values).
void paddingLemma(math::ExactExprs &x, llvm::ArrayRef<math::XId> sizes, select::Inventory &inventory,
                  bool tolerant = false);
// The comparator flag ⊕= [x ≥ k] on w bits, `times` over (an indicator, or a count of runs one after
// another): w − 1 − tz(k) ANDs, 2(w − tz(k) − popcount(k)) X (its De Morgan steps) and one CNOT each; its temporaries,
// one comparator's ANDs (none where `times` is 0), returned.
math::XId comparatorLemma(math::ExactExprs &x, math::XId w, math::XId k, math::XId times, select::Inventory &inventory);
// A grid's two ends on a register v: lo ⊕= [v ≥ 1], hi ⊕= [v ≥ high]; run twice, computed and uncomputed around what
// reads them (the identity, under no control). And its lemma for both runs on w bits: each comparator twice, the
// pairs cancelling; the peak temporaries returned.
void endFlags(circuit::CircuitBuilder &b, llvm::ArrayRef<circuit::Qubit> v, const math::Integer &high,
              circuit::Qubit lo, circuit::Qubit hi);
math::XId endFlagsLemma(math::ExactExprs &x, math::XId w, math::XId high, select::Inventory &inventory);
// A global phase at `angle`, as a lemma counts it and lowering writes it: one gate exactly where the angle is not 0
// by its form in the parameters, written at its value at the target even where that value is 0, so the circuit
// matches the lemma under any controls (a global phase is free alone but is a phase on the control under a branch).
std::optional<math::XId> phaseOf(math::ExactExprs &x, math::XId angle);
void phaseLemma(math::ExactExprs &x, std::optional<math::XId> phase, select::Inventory &inventory);
mlir::LogicalResult writePhase(LowerContext &lx, std::optional<math::XId> phase);
// A scale's factor, read once for its lemma and for its circuit: its value as its factored arithmetic reads it
// (math::factored_scalar) and that value's angle, the scale's global phase, nullopt where the angle is 0 by its form.
// The lemma counts one gate exactly where the phase has a value (a scale's in Combinators.cpp, a leaf's outside scale
// in SelectionLeaves.cpp) and writeScalePhase writes it there, so the count and the written circuit read the same
// form of the factor.
struct ScaleFactor {
  math::XId value;
  std::optional<math::XId> phase;
};
ScaleFactor readScaleFactor(math::ExactExprs &x, math::ExprId factor);
mlir::LogicalResult writeScalePhase(LowerContext &lx, math::ExprId factor, bool recoveredFromEntry);
// a·x + b from a canonical form p in the variable x, a and b free of x; nullopt where p is not of that form.
struct Linear {
  math::PolyId a;
  math::PolyId b;
};
std::expected<std::optional<Linear>, math::Error> linear(math::Context &ctx, math::PolyId p, math::SymbolId variable);
// The exponent of a power of two, as an exact expression.
std::optional<math::XId> powerOf2(math::ExactExprs &x, const math::Context &ctx, math::PolyId p);
} // namespace marble::construct
