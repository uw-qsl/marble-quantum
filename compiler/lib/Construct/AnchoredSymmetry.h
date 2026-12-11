#pragma once

// The dense route's reindexing of a cyclic family (AnchoredPlan.h's symmetrized): Σ_idx m(idx) = Σ_idx m(idx + τ) for a
// translation τ of the indices (each digit a residue mod its extent), so a bond shared by two plaquettes can be written
// half in each: Σ_idx m(idx) = Σ_idx (m(idx) + m(idx + τ))/2. AnchoredSymmetry.cpp finds the classes and the choices
// and builds the one chosen, exactly (its α is the dense core's σ₁); AnchoredSymmetryRank.cpp ranks the choices on an
// estimate of σ₁ in complex balls, its work charged to the meter.

#include <map>

#include "Construct/AnchoredPlan.h"
#include "marble/math/ComplexBall.h"

namespace marble::construct {

class Symmetry {
public:
  Symmetry(MatchContext &cx, const FamilyGroup &g) : cx_(cx), x_(cx.exact), g_(g), ctx_(cx.queries.context()) {}

  mlir::FailureOr<std::optional<FamilyGroup>> best();

  // τ: a translation, slot → residue; the identity is empty
  using Translation = std::map<std::size_t, std::int64_t>;
  using Cx = math::ComplexBall;
  using Mat = std::vector<std::vector<Cx>>;
  // An operator on the qubits at `anchors`, as balls of its entries.
  struct Window {
    std::vector<Anchor> anchors;
    Mat matrix;
  };

private:
  [[nodiscard]] bool translatable(std::vector<std::size_t> &slots) const;
  mlir::FailureOr<Anchor> shifted(const Anchor &a, const Translation &t);
  // AnchoredSymmetryRank.cpp: for each class the choice (an index into `choices`) whose fused window, no larger than
  // `plain` qubits, has the least estimated σ₁; none where no choice has a window or the meter cannot afford the
  // ranking.
  mlir::FailureOr<std::optional<std::vector<std::size_t>>> rank(const std::vector<std::vector<std::size_t>> &classes,
                                                                const std::vector<std::vector<Translation>> &choices,
                                                                std::size_t plain, std::uint64_t combos);
  [[nodiscard]] Cx number(math::XId e) const;
  mlir::FailureOr<std::optional<Window>> windowOf(const std::vector<std::size_t> &monomials,
                                                  const std::vector<Translation> &set);
  // `count` products of the ranking's balls charged; false past the limit, the recipe stopped (the meter refused).
  [[nodiscard]] bool spend(std::uint64_t count) const;

  MatchContext &cx_;
  math::ExactExprs &x_;
  const FamilyGroup &g_;
  math::Context &ctx_;
};

// The precision of the ranking's balls: the most bits a product the meter prices at one limb holds (Cost.h's limbs:
// 1 + bits/64), as the doubles' 53 were.
inline constexpr long kRankBits = 63;

// The estimate of the largest singular value used to rank translated windows, enclosed (AnchoredSymmetryRank.cpp).
math::RealBall estimateWindowNorm(const Symmetry::Mat &matrix);

} // namespace marble::construct
