#pragma once

// The Walsh angles that have a short flat form (GadgetsWalshForms.cpp), for circuit::walshAngles.

#include <map>
#include <optional>
#include <utility>
#include <vector>

#include "llvm/ADT/ArrayRef.h"

#include "marble/math/ExactExpr.h"

namespace marble::circuit {

// W[m] in flat form: a rational multiple of π, a rational, and the few other values (arccos(1/3), …) whose
// coefficients did not cancel, each with its weight, in the order of the values' nodes. Example: π/3 + 1/2·arccos(1/3)
// is {pi = 1/3, rational = 0, terms = {(arccos(1/3), 1/2)}}.
struct KnownWalshAngle {
  math::Rational pi{0};
  math::Rational rational{0};
  std::vector<std::pair<math::XId, math::Rational>> terms;
};

// The flat forms of the Walsh angles (`known`, for each m < n), and the θ's values other than numbers and π, in the
// order of their nodes (`others`), which relatedValues relates.
struct WalshAngleForms {
  std::vector<std::optional<KnownWalshAngle>> known;
  std::vector<math::XId> others;
};
// For each m < n, W[m] = Σ_j (−1)^popcount(j & m)·θ_j / n in flat form where at most bit_width(n) values other than
// numbers and π survive in it, and at most bit_width(n) denominators of its multiples of π and of its rationals;
// nullopt for each other W[m]. Exact: a value or a denominator survives exactly where its coefficients' sum is not 0.
// In n·log₂ n operations plus the work of the shapes (GadgetsWalshForms.cpp), each on the meter; nullopt where the
// meter refused.
std::optional<WalshAngleForms> walshAnglesKnownByForm(math::ExactExprs &x, llvm::ArrayRef<math::XId> thetas);
// The same for the m of `at` with the values related exactly among `others` (relatedValues, within `credit` steps of
// questions it does not prove) read as one, so that the zeros those relations hide cancel by their form: for the
// angles whose balls leave their class open. nullopt where the meter refused.
std::optional<std::vector<std::optional<KnownWalshAngle>>>
walshAnglesKnownAfterRelating(math::ExactExprs &x, llvm::ArrayRef<math::XId> thetas, llvm::ArrayRef<math::XId> others,
                              llvm::ArrayRef<std::uint64_t> at, std::uint64_t credit);

// A value b of the θ (no number, not π) related exactly to another: b = sign·root + piMultiple·π, sign ±1 and
// piMultiple a multiple of 1/4, or b = piMultiple·π where root is absent. Example: arg(2 + 2i) is arg(1 + i) (sign 1,
// piMultiple 0), arctan(3/4) is −arctan(4/3) + π/2, arg(1 + i) is π/4.
struct RelatedValue {
  std::optional<math::XId> root;
  int sign = 1;
  math::Rational piMultiple{0};
};
// The values among `values` related so, each with its root among them, found by their balls (residues mod π/4 that
// agree, or that add to a whole, and b ∓ a's ball holding a multiple of π/4) and proved by the rotation class of b ∓ a
// (x.rotation: a multiple of π/4), each question within its share of decision_steps, the questions it does not prove
// within `credit` steps in all, in GadgetsWalshRelations.cpp: by b's node; nullopt where the meter refused. A relation
// the balls do not show, or the class does not prove within those, is not found.
std::optional<std::map<std::uint32_t, RelatedValue>>
relatedValues(math::ExactExprs &x, llvm::ArrayRef<math::XId> values, std::uint64_t credit);

} // namespace marble::circuit
