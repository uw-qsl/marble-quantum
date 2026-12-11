#pragma once

#include "Normalize/Declarations/Rule.h"

namespace marble::declaration {

// Σ_f B(f), where B holds a comprehension ⟦w(f)·rest⟧ whose factors w read the family index f and no other index, is
// Σ_f B(f) with w(f)·⟦rest⟧ in that comprehension's place: the weights come out as a scale inside the sum.
struct FamilyWeights : Rule<"family weights"> {
  Matched<Index> family;
  Each<Formula> weight{reads_only(family)};
  Each<Formula> rest;
  const Matrix weighted = entry_comprehension(weight * rest);
  Matched<Matrix> body{contains(weighted)};

  [[nodiscard]] Pattern lhs() const { return sum_over(family, body); }
  [[nodiscard]] Matrix rhs() const {
    return sum_over(family, substitute(body, weighted, weight * entry_comprehension(rest)));
  }
  [[nodiscard]] Condition when() const { return weight.size() >= 1; }
};

} // namespace marble::declaration

namespace marble::saturate::exploration {
using ::marble::declaration::FamilyWeights;
} // namespace marble::saturate::exploration
