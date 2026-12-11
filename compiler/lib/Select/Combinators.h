#pragma once

// The combinators: how a realization of each matrix operator is built from realizations of its parts, with its
// normalization α and its gates. Each rule is a block-encoding identity:
// - p @ p′, α·α′: the gates of both; the data register the wider; ancillas side by side.
// - p ⊗ p′, α·α′: the gates of both on disjoint registers.
// - p + p′, α + α′: both in their controlled forms (one more control each), a branch qubit, its prepare
//   Ry(2·arccos(√(α/S))) and its inverse, S = α + α′.
// - Σ x:σ. p, |σ|·α: p controlled on x, the uniform prepare over σ and its inverse (α does not read x: a leaf under a
//   family takes the maximum over it).
// - ⊕ x:σ. p, α: p reading x as a register; no scale, since α does not read x.
// - Σ_k E(r_k, s_k) ⊗ X_k, A: each X_k under [T = k] (one more control), both weight preparations on a term register,
//   the level moved from s_k to r_k.
// - the same with each piece once and the slots of each term moved onto it by swaps.
// - s · p, |s|·α: diag⟨s·[x = y]⟩ @ p: its phase as a global phase, no flag (p is 0 on padding).

#include <set>
#include <string>

#include "CostModel.h"
#include "Realization.h"
#include "Skyline.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"

namespace marble::select {

// a ⊗ b's shape: a's components, then b's.
ShapeType concat(ShapeType a, ShapeType b);

struct Combine;
} // namespace marble::select
namespace marble::construct {
struct MatchContext;
} // namespace marble::construct
namespace marble::select {
// Counts the swaps that move a ⊗'s, ⊕'s or blocks node's rows onto the caller's qubits (as Lower.cpp writes them):
// added to the node's own gates where a part is not square, and marking the node inexact where the count is a bound.
void moved(Combine &c, Realization &out, llvm::ArrayRef<RealizationRef> parts);

struct Combine {
  math::ExactExprs &exact;
  normalize::Queries &queries;
  // The parameters the program's sizes read only in exponents (Qubits n's n): a polynomial in them is polylog in N.
  const std::set<std::string, std::less<>> &logParams;
  // The frontier filter's indexes of the sets being built, and the work it has counted (Skyline.h).
  Skylines skylines = {};
  // The gate cost that ranks the second headline and enters dominance beside α and qubits (CostModel.h); t+r unless
  // the request names another.
  CostModel model = {};
  // A test switch (Request::boundSums): when off, no partial sum is bounded and every sum candidate is priced.
  bool boundSums = true;
  // A shape has one symbolic width throughout selection, including across the different products that use the same
  // pieces: its axes' widths summed, or, for a shape that is `parts` side by side (a ⊗'s), their widths summed, so that
  // a ⊗ made one factor at a time reads each axis once.
  llvm::DenseMap<ShapeType, math::XId> widths{};
  // The parts read in carrying whether a fallback lies below a join (a growth test reads it).
  std::uint64_t fallbackWork = 0;
  mlir::FailureOr<math::XId> widthOf(ShapeType shape, llvm::ArrayRef<ShapeType> parts = {});
};

// L @ R, with R's circuit first. Where the middle is narrower than both the columns and the rows, R leaves what it
// postselects on column qubits past the middle, which lie among the product's rows; L writes its rows on fresh qubits
// instead, and min(w_in, w_out) − w_mid swaps move them onto the caller's (Lower.cpp). The fresh qubits are ancillas
// that end holding what R postselects. The count is exact at any widths. failure() after a diagnostic (a refused
// query).
mlir::FailureOr<RealizationRef> matmul(Combine &c, saturate::ClassId cls, MatrixType type, const RealizationRef &left,
                                       const RealizationRef &right);
// The count of swaps for factor (input, output) register widths. The total fits an unsigned register width.
std::uint64_t kronSwaps(llvm::ArrayRef<std::pair<std::uint64_t, std::uint64_t>> widths, std::uint64_t &work);

mlir::FailureOr<RealizationRef> kron(Combine &c, saturate::ClassId cls, MatrixType type,
                                     const std::vector<RealizationRef> &parts);
RealizationRef lcu(Combine &c, saturate::ClassId cls, MatrixType type, const RealizationRef &a,
                   const RealizationRef &b);
// Both operands take part in the sum. Selection at a target has already considered bypasses.
RealizationRef lcuWithBothOperands(Combine &c, saturate::ClassId cls, MatrixType type, const RealizationRef &a,
                                   const RealizationRef &b);
// Σ_k E(r_k, s_k) ⊗ X_k at α = A (BlocksCombinator.cpp): the parts are the X_k, `levels` the selectors' extent, and
// the weights' squares a_k² (rows) and b_k² (columns) are expressions, each row's and each column's sum at most 1.
struct BlockWeights {
  math::XId alpha;
  std::vector<math::XId> leftSquares;
  std::vector<math::XId> rightSquares;
};
// `low`: the selector is the last factor (X_k ⊗ E(r_k, s_k)), so its level register is the lowest component.
mlir::FailureOr<RealizationRef> blocksNode(Combine &c, saturate::ClassId cls, MatrixType type, unsigned levels,
                                           std::vector<unsigned> rows, std::vector<unsigned> cols,
                                           const std::vector<RealizationRef> &parts, const BlockWeights &weights,
                                           bool low);
// X = D + E as a coupling on a reducing subspace of D: `rest` realizes D and runs under the flag f = 1;
// α = max(α_C, α_D).
mlir::FailureOr<RealizationRef> coupled(Combine &c, construct::MatchContext &match, saturate::ClassId cls,
                                        MatrixType type, std::shared_ptr<const construct::Coupling> plan,
                                        const RealizationRef &rest);
// A family's sum or direct sum over `body`, the index `var` ranging over `shape`. A Σ whose body is scaled by a
// loadable weight w(x) (Construct/Prepare.h) takes its `plan`: the plan's state replaces the uniform one and
// α = S·α(body) with S = Σ|w|; σ then has one component.
mlir::FailureOr<RealizationRef> family(Combine &c, saturate::ClassId cls, MatrixType type, bool sum,
                                       const std::string &var, ShapeType shape, const RealizationRef &body,
                                       std::shared_ptr<const construct::StatePlan> plan = nullptr);
// s·p, where s is a closed formula in the parameters and consts (a factor that reads a family's index is a diagonal
// instead: Selector::scaled).
mlir::FailureOr<RealizationRef> scale(Combine &c, saturate::ClassId cls, MatrixType type, math::ExprId factor,
                                      const RealizationRef &body, bool phaseFollowsBody = false);
// A leaf as a realization: `piece`, the comprehension it builds, of type `type`.
// Instantiate an ordinary join prepared with placeholder operands of these
// types. Its own inventory and layout depend on the types and operation.
RealizationRef withOrdinaryOperands(const Realization &shape, llvm::ArrayRef<RealizationRef> operands);

// An LCU's branch angle θ = 2·arccos(√(α_a/S)), α_a its first part's α and S the sum's.
math::XId branchAngle(math::ExactExprs &x, math::XId a, math::XId total);
// Whether α_a/S (S = α_a + α_b) certainly avoids every cos²(jπ/8), j = 0 to 4. Then θ is no multiple of π/4, nor is
// θ/2 (a controlled Ry's half angle), so each branch rotation is an R rather than a Clifford (θ ∈ πℤ/2) or a T
// (θ ∈ π/4 + πℤ/2), and pricing need not build θ (Pricing.cpp). The test is conservative: the enclosure's ends are
// rounded outward and each point is matched within a double epsilon. Positivity of the two weights excludes the
// endpoints and their inequality excludes 1/2 even when the enclosure includes that ratio. False where no
// enclosure exists.
bool genericBranch(math::ExactExprs &x, math::XId a, math::XId b, math::XId total);
// An LCU's branch rotations, Ry(θ) and Ry(−θ) on its branch qubit (θ from angleOf), as gate groups: the one source
// its inventory, costs, peak and tally all read. With no θ each counts as an R.
std::vector<GateGroup> branchRotations(math::ExactExprs &x, std::optional<math::XId> theta, math::XId copies);
math::XId branchCopies(math::ExactExprs &x, const Realization &p, unsigned extra, unsigned branches);
enum class LeafCosts : std::uint8_t { symbolic, fixed };
RealizationRef leaf(Combine &c, saturate::ClassId cls, normalize::TermId piece, MatrixType type, construct::Leaf leaf,
                    LeafCosts costs = LeafCosts::symbolic);
// The leaves and loads built by a fallback below p (p itself where it is one), each once, in the order a walk of the
// parts from the left first meets them: one walk of p's realization, each node once. `visits`, if given, counts the
// nodes walked.
std::vector<const Realization *> fallbacksOf(const Realization &p, std::uint64_t *visits = nullptr);

// The width of a shape's register, Σ w(size) over its axes, as an expression in the parameters; and its number of
// values, Π size.
mlir::FailureOr<math::XId> widthOf(math::ExactExprs &x, normalize::Queries &queries, ShapeType shape);
mlir::FailureOr<math::XId> valuesOf(math::ExactExprs &x, normalize::Queries &queries, ShapeType shape);

} // namespace marble::select
