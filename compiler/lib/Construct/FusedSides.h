#pragma once

// The fused sum's sides (OrthogonalSum.h): each summand's vectors at each component, evaluated exactly from its
// diagonal pieces (fixed data), listed per component with each summand's places, and a component's change of basis.

#include <optional>
#include <span>
#include <vector>

#include "Construct/Dense.h"
#include "Construct/FusedSum.h"
#include "marble/math/Vectors.h"

namespace marble::construct {

using Vector = std::vector<math::XId>; // a component's values at its codes, 0 at padding

// One side's components: the distinct vectors used, and each summand's places and norm. Norms and orthogonality are
// over the complex numbers (math::squared_norm, math::inner_product): (1, i/2, 1) has the norm 3/2, and (1, i) and
// (1, −i) are orthogonal.
struct Side {
  std::vector<std::vector<Vector>> lists;     // per component: the distinct vectors (as written)
  std::vector<std::vector<std::size_t>> keys; // per summand, per component
  std::vector<math::XId> norms;               // per summand: Π_c ‖its vector‖ (a one-value component's: its value)
  bool orthogonal = true;                     // each list's vectors mutually orthogonal
};
// One side's lists, keys and norms: none where a vector is 0 or not fixed data; nullopt after a diagnostic.
std::optional<std::optional<Side>> sideOf(MatchContext &cx, std::span<const RankOneSummand> summands, bool rows,
                                          const std::vector<math::Integer> &extents, const normalize::Env &env,
                                          FusedDataCache *vectors);
// A list's vector as its change of basis takes it: as written, or, where it is not real but one phase times a real
// vector, that real direction, its phase left to the middle (math::as_phase_times_real: i·(1, 1/2, 1) leaves i and
// gives (1, 1/2, 1), whose basis then takes Ry rotations alone, as a real vector's does). A real vector, and a complex
// one of no common phase (its basis takes Rz rotations too), are taken as written; so is a one-value component's value
// (width 0), which is its norm already (Side::norms).
struct Direction {
  std::optional<math::PhaseTimesReal> phased; // none: the vector as written, no phase left
};
std::vector<Direction> directionsOf(math::ExactExprs &x, const std::vector<Vector> &list, unsigned width);
// The vectors a side's change of basis takes at a component, where they are not its list as written: each vector's
// direction, conjugated on the columns' side (W's columns are conj(v)/‖v‖); none where no vector leaves a phase and,
// on the columns' side, every vector is real: the list is taken as written.
std::optional<std::vector<Vector>> basisVectors(math::ExactExprs &x, const std::vector<Vector> &list,
                                                const std::vector<Direction> &directions, bool columns);

// A summand's scale λ, its value from fixed data (im, π, tables), so that its modulus folds; none where it reads a
// parameter or a const, whose symbolic value would otherwise reach the loader at lowering.
std::optional<math::XId> lambdaOf(MatchContext &cx, const RankOneSummand &summand);

std::optional<Basis> gramSchmidt(const math::Context &ctx, const math::ExactExprs &x, const std::vector<Vector> &list,
                                 FusedDataCache *cache);

// The general fused sum (FusedCore.h): rational scales and vectors, either side's lists not orthogonal or its keys
// not a diagonal's; its leaf at α = σ₁ of the sum (or a certified A ≥ σ₁ within 2^−τ), or none.
mlir::FailureOr<std::optional<Leaf>> fuseCore(MatchContext &cx, MatrixType type, std::span<const math::XId> lambdas,
                                              const Side &u, const Side &v, const std::vector<math::Integer> &rows,
                                              const std::vector<math::Integer> &cols, FusedDataCache *cache);
// U's reduction at one component: the list normalized, the first columns of a unitary on the component's register
// (complex vectors' by Rz and Ry rotations, Dense.h's reduce); none where a sign it needs is not decided.
ScaledReduction basisOf(math::ExactExprs &x, const std::vector<Vector> &list, unsigned width,
                        FusedDataCache *cache = nullptr);
// Ry (Rz where its gate says) at each two-level rotation's angle on `reg`, controlled on every other bit holding its
// row's: in order, or each inverted, last first.
void writeRotations(circuit::CircuitBuilder &b, llvm::ArrayRef<circuit::Qubit> reg, llvm::ArrayRef<TwoLevel> rotations,
                    bool inverted);
// A side's change of basis on `reg` (its components by `extents`): each component's reduction as it is (W†, the
// columns'), or each inverted, last first (U_u, the rows'); each rotation a (w − 1)-controlled Ry or Rz on its
// component.
// The first `shared[c]` rotations of component c take none of the controls in force (the factor both sides share,
// OrthogonalSum.h).
void writeBases(circuit::CircuitBuilder &b, llvm::ArrayRef<circuit::Qubit> reg,
                const std::vector<math::Integer> &extents, const std::vector<std::vector<TwoLevel>> &reductions,
                bool inverted, llvm::ArrayRef<std::size_t> shared = {});
// Their lemma: a (w − 1)-controlled Ry or Rz per rotation (one kind of gate, Inventory's ry), at its angle, or its
// negation where inverted; the first `shared` cancelling (Inventory's cancels: they take no control in force).
void basesLemma(math::ExactExprs &x, const std::vector<TwoLevel> &reduction, unsigned width, bool inverted,
                select::Inventory &inventory, std::size_t shared = 0);

} // namespace marble::construct
