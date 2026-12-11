#pragma once

// An anchored family's weight that changes from index to index, Σ_idx w(idx)·P_idx: PREP loads √|w| over the indices'
// register, SELECT adds the sign by one unary iteration over the indices, and α = Σ|c|·Σ_idx |w(idx)|. The total is
// exact, the formula's sum over the extents, written in a few terms whatever the sizes.

#include "Construct/Anchored.h"

namespace marble::construct {

// The weight a scale's formula is: real by its form, reading only the indices of the sums around it (`scope`); none
// otherwise.
std::optional<Weight> weightOf(const MatchContext &cx, const Scope &scope, math::ExprId formula);
// m's weight times `by`; false where a name is read at two indices.
bool weigh(MatchContext &cx, Monomial &m, const Weight &by);

// On [first, past) the weight equals value. An absent endpoint imposes no bound on that side.
// For [p != 3] (p + 1), the pieces are p < 3 and p >= 4.
struct WeightInterval {
  std::optional<math::PolyId> first;
  std::optional<math::PolyId> past;
  math::ExprId value;
};

// Split a weight at the ordered integer bounds of comparisons on its index. Zero pieces are omitted.
// None if the weight has no such comparisons or their order is undecided.
mlir::FailureOr<std::optional<std::vector<WeightInterval>>>
weightIntervals(MatchContext &cx, const normalize::Term &comp, const normalize::Env &env, math::ExprId weight,
                std::string_view index);

// A group's weight priced: the weight, and the exact totals over the indices.
struct IndexWeight {
  Weight weight;
  math::XId total;     // Σ_idx |w(idx)|, over every slot of the group
  math::XId negatives; // the indices with w(idx) < 0
  friend bool operator==(const IndexWeight &, const IndexWeight &) = default;
};

// The plan of the group's weight, under the families `env`; none where the group has no weight or the total costs more
// than a few terms whatever the sizes are (see planWeight's strategies in AnchoredWeight.cpp): the weighted leaf is
// then not made. failure() after a diagnostic that is no refusal of the totals' own work.
mlir::FailureOr<std::optional<IndexWeight>> planWeight(MatchContext &cx, const normalize::Env &env,
                                                       const FamilyGroup &g);

// w at the index tuple `at` (one value for each slot of the group), exactly, at the target.
mlir::FailureOr<math::XId> weightAt(LowerContext &lx, const IndexWeight &w, llvm::ArrayRef<std::uint64_t> at);

} // namespace marble::construct
