#pragma once

// The diagonalization: a matrix H = V·D·V†, D diagonal and V a change of basis that is cheap to write, built as V†,
// then D, then V, at α the largest |D| entry, which is the norm exactly. Here H is a one-body fermion operator on a
// torus's mode register, read from its products of gates (ProductsOfGatesWithEarlierQubitSigns.h; physicists: Majorana
// words, Jordan–Wigner's γ0(p) = Z below p · X on p and γ1(p) the same with Y). Being translation invariant, it is
// diagonal in momentum: H = Σ_{s,x,y} Σ_T c·γ0(s,x,y)·γ1(s,x+dx,y+dy) is R(V)·(−½·Σ_k ε(k)·Z_k)·R(V)†, V the Fourier
// transform on each coordinate of the site register, ε(k) = Σ_T h_T·cos(k·(dx,dy)), h_T = −2i·c, at α = (lanes/2)·Σ_k
// |ε(k)| = σ₁ exactly (DiagonalizationRead.cpp reads the plan, DiagonalizationTarget.cpp the leaf, its lemma and α,
// DiagonalizationTransform.cpp writes R(V); DiagonalizationConstruction.h states the circuit in the verbs).

#include <expected>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "Construct/ProductsOfGatesWithEarlierQubitSigns.h"
#include "Construct/RegisterCircuit.h"

namespace marble::construct {

// One term of the stencil: the hop from (x, y) to (x + dx, y + dy), h = −2i·c (real at the consts), times its
// product's weight where it has one (`whichWeight`, its place in FourierStencil::weights).
struct DiagonalizationTerm {
  std::int64_t dx = 0;
  std::int64_t dy = 0;
  math::XId h;
  std::optional<std::size_t> whichWeight;
  friend bool operator==(const DiagonalizationTerm &, const DiagonalizationTerm &) = default;
};

// A product's weight, and the indices of its product (the extents the weight's indices range over).
struct DiagonalizationWeight {
  Weight weight;
  std::vector<IndexSlot> slots;
  friend bool operator==(const DiagonalizationWeight &, const DiagonalizationWeight &) = default;
};

struct FourierStencil {
  std::int64_t lanes = 1; // the register's lanes (spins): the digit above the sites, of a constant extent
  math::PolyId side;      // L: both sites' axes
  std::vector<DiagonalizationTerm> terms;
  // The products' weights: the diagonalization applies only at a size where each is one value over its indices (asked
  // by planIfApplicableAt)
  std::vector<DiagonalizationWeight> weights;
  friend bool operator==(const FourierStencil &, const FourierStencil &) = default;
};

// Read the real coefficients and translated X/Y hops over a common torus.
mlir::FailureOr<std::optional<FourierStencil>>
readTranslatedHops(MatchContext &cx, const WeightedProductsOfGatesWithEarlierQubitSigns &term);

// Whether the stencil is symmetric under d → −d with equal coefficients h (exactly decided; a term is its own mirror
// only at d = 0).
math::Truth stencilIsSymmetric(math::ExactExprs &x, const std::vector<DiagonalizationTerm> &terms);

// The plan at a size: each term's h times its weight's one value there (weightIfConstantAt, the math library's
// answer), the plan as it is where it has no weight. A decided zero or asymmetric stencil excludes this size.
// An unresolved weight or mirror comparison leaves the price unknown.
std::expected<FourierStencil, MissingPrice> planIfApplicableAt(math::ExactExprs &x, const FourierStencil &plan,
                                                               const math::Names &names);

// The stencil's terms the plan is allowed to have: the enumeration of an inner index's values and the symmetric
// matching are quadratic in them.
inline constexpr std::size_t kMostDiagonalizationTerms = 64;

// One momentum's energy ε(k), decided exactly: |ε(k)| as an exact sum (the terms' coefficients h times cosines of
// rational multiples of π, signed so that the sum is |ε|, 0 for an exact zero), and whether ε(k) is positive (the
// coefficient −ε/2 of the mode's Z is then negative).
struct Energy {
  math::XId weight;
  bool positive = false;
};
// The momenta's energies at the side L, in the order of the register after R(V)† (the bit-reversed order the transform
// leaves: ε(rev(a), rev(c)) at the mode (a, c)). Each is zero by its exact form first, its sign then by balls; an
// error text where a sign is not decided.
std::expected<std::vector<Energy>, std::string> energies(math::ExactExprs &x, const FourierStencil &plan,
                                                         std::uint64_t side);

// Σ_k |ε(k)| over the momenta of the side 2^sideBits in closed form (DiagonalizationClosed.cpp): an exact expression of
// O(1) nodes at any side, for a stencil of one class of offsets ±d, of two with equal |coefficients| whose offsets'
// determinant is odd (the nearest neighbours' case), or of two whose determinant is 2 (mod 4) with d₁ ≡ d₂ (mod 2) (the
// diagonals' case); scaled by a common power of 2 where L / 2^s ≥ 4. nullopt for any other stencil, whose per-size sum
// (`energies`) is then the only way.
std::optional<math::XId> closedSum(math::ExactExprs &x, const FourierStencil &plan, const math::Integer &sideBits);
// The same at a side L, an exact value read by its exponent (ExactExprs::two_power), of any size: nullopt where it is
// no power of 2 too.
std::optional<math::XId> closedAt(math::ExactExprs &x, const FourierStencil &plan, math::XId side);

// Reserve term-indexed found sums above the range of arena node counts.
[[nodiscard]] inline std::uint32_t foundEnergySum(normalize::TermId term) {
  constexpr std::uint32_t firstFoundTerm = std::uint32_t{1} << 30U;
  return firstFoundTerm + term.value;
}

// Only completed target decisions are shared across the price, bound and circuit readers.
struct DiagonalizationEnergies {
  using Made = std::expected<std::shared_ptr<const std::vector<Energy>>, std::string>;
  std::map<std::pair<std::uint64_t, std::vector<math::XId>>, Made> atTarget;
};

struct FourierEnergyOperands {
  FourierStencil plan;
  math::XId width;
  std::uint32_t found = 0;
  std::shared_ptr<DiagonalizationEnergies> energies;

  // The memoized target decisions are derived from these inputs.
  friend bool operator==(const FourierEnergyOperands &a, const FourierEnergyOperands &b) {
    return a.plan == b.plan && a.width == b.width && a.found == b.found;
  }

  [[nodiscard]] std::optional<MissingPrice> missingPrice(math::ExactExprs &exact, const math::Names &names) const;
  [[nodiscard]] std::optional<std::string> refusal(math::ExactExprs &exact, normalize::Queries &queries,
                                                   const math::Names &names) const;
  [[nodiscard]] std::optional<std::string> foundRefusal(math::ExactExprs &exact, normalize::Queries &queries,
                                                        const math::Names &names) const;
  [[nodiscard]] mlir::LogicalResult foundBound(LowerContext &lower, math::Names &bound) const;
};

// Share the result for one side and exact coefficients. A budget cut is specific to its scope.
DiagonalizationEnergies::Made energiesOf(math::ExactExprs &x, const normalize::Queries &queries,
                                         const FourierEnergyOperands &data, const FourierStencil &atSize,
                                         std::uint64_t side);
// How many times `energies` has been made on this thread (a test counts them: once a leaf and a size).
std::uint64_t energiesMade();

// R(V) on the mode register `system` (lanes·L² qubits, mode = lane·L² + x·L + y), or its inverse, with the parity
// accumulator `parity` |0⟩ before and after (DiagonalizationTransform.cpp).
void transform(circuit::CircuitBuilder &b, llvm::ArrayRef<circuit::Qubit> system, std::uint64_t side,
               circuit::Qubit parity, bool inverse);

} // namespace marble::construct
